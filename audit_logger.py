"""
audit_logger.py
Persistent audit trail for every agent action, ArmorIQ verdict, and trade execution.
Writes to audit_log.jsonl (one JSON object per line) and keeps an in-memory log
for the current session. Safely uses /tmp on read-only serverless environments (e.g. Vercel).
"""

import json
import os
from datetime import datetime, timezone
from typing import List, Optional, Tuple
from pydantic import BaseModel


def _default_log_path() -> str:
    env_path = os.getenv("AUDIT_LOG_PATH")
    if env_path:
        return env_path
    if os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        return "/tmp/triguard_audit/audit_log.jsonl"
    return os.path.join(os.path.dirname(__file__), "data", "audit", "audit_log.jsonl")


AUDIT_LOG_PATH = _default_log_path()


# ── Schema ────────────────────────────────────────────────────────────────────

class AuditEntry(BaseModel):
    entry_id: str
    timestamp: str
    stage: str                          # "intent_parsed" | "armoriq_check" | "risk_check" | "delegation_check" | "trade_executed" | "trade_blocked"
    agent: str                          # "analyst" | "risk" | "trader" | "armoriq"
    action: str                         # short description
    verdict: str                        # "ALLOWED" | "APPROVED" | "BLOCKED" | "INFO"
    intent_snapshot: Optional[dict] = None
    violations: Optional[list] = None
    order_id: Optional[str] = None
    details: Optional[dict] = None


# ── Logger ────────────────────────────────────────────────────────────────────

class AuditLogger:
    """
    Write-once audit log. Every entry is immutable once written.
    Falls back cleanly to in-memory storage if the filesystem is read-only.
    """

    def __init__(self, log_path: str = AUDIT_LOG_PATH):
        self.log_path = log_path
        self._session_log: List[AuditEntry] = []
        self._disk_writable = True
        try:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
        except OSError:
            self._disk_writable = False

    def log(self, entry: AuditEntry):
        """Keep entry in session memory and append to disk when writable."""
        self._session_log.append(entry)
        if not self._disk_writable:
            return
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(entry.model_dump_json() + "\n")
        except OSError:
            self._disk_writable = False

    def log_intent_parsed(self, intent: dict, session_id: str):
        self.log(AuditEntry(
            entry_id=f"{session_id}-intent",
            timestamp=_now(),
            stage="intent_parsed",
            agent="analyst",
            action=f"Parsed instruction: {intent.get('raw_instruction', '')[:60]}",
            verdict="INFO",
            intent_snapshot=intent,
        ))

    def log_armoriq_check(self, result: dict, session_id: str, gate: str = "gate1"):
        self.log(AuditEntry(
            entry_id=f"{session_id}-armoriq-{gate}",
            timestamp=_now(),
            stage="armoriq_check",
            agent="armoriq",
            action=f"Intent & policy validation ({gate})",
            verdict=result.get("verdict", "UNKNOWN"),
            intent_snapshot=result.get("intent_snapshot"),
            violations=result.get("violations"),
            details={"policy_version": result.get("policy_version"), "gate": gate},
        ))

    def log_risk_check(self, risk_score: float, exposure_ok: bool, session_id: str):
        self.log(AuditEntry(
            entry_id=f"{session_id}-risk",
            timestamp=_now(),
            stage="risk_check",
            agent="risk",
            action="Exposure and risk scoring",
            verdict="APPROVED" if exposure_ok else "BLOCKED",
            details={"risk_score": risk_score, "exposure_ok": exposure_ok},
        ))

    def log_delegation_check(self, token_id: str, valid: bool, violations: list, session_id: str):
        self.log(AuditEntry(
            entry_id=f"{session_id}-delegation",
            timestamp=_now(),
            stage="delegation_check",
            agent="armoriq",
            action=f"Delegation token validation ({token_id})",
            verdict="APPROVED" if valid else "BLOCKED",
            violations=violations or None,
            details={"token_id": token_id},
        ))

    def log_trade_executed(self, order: dict, session_id: str):
        self.log(AuditEntry(
            entry_id=f"{session_id}-trade",
            timestamp=_now(),
            stage="trade_executed",
            agent="trader",
            action=f"Order ({order.get('mode', 'dev_mode')}): {order.get('side', '').upper()} {order.get('qty', '')} {order.get('symbol', '')}",
            verdict="ALLOWED",
            order_id=order.get("order_id") or order.get("id"),
            details=order,
        ))

    def log_trade_blocked(self, reason: str, violations: list, session_id: str):
        self.log(AuditEntry(
            entry_id=f"{session_id}-blocked",
            timestamp=_now(),
            stage="trade_blocked",
            agent="armoriq",
            action=f"Trade blocked: {reason}",
            verdict="BLOCKED",
            violations=violations,
        ))

    def get_session_log(self) -> List[dict]:
        return [e.model_dump() for e in self._session_log]

    def get_recent_entries(self, n: int = 50) -> List[dict]:
        """Read last n entries from disk log, falling back to session memory."""
        if self._disk_writable and os.path.exists(self.log_path):
            try:
                with open(self.log_path, encoding="utf-8") as f:
                    lines = f.readlines()
                entries = []
                for line in lines[-n:]:
                    try:
                        entries.append(json.loads(line.strip()))
                    except json.JSONDecodeError:
                        pass
                return entries
            except OSError:
                pass
        return [e.model_dump() for e in self._session_log[-n:]]

    def get_daily_trade_stats(self) -> Tuple[int, float]:
        """Return (executed_order_count, executed_spend_usd) for the current UTC day."""
        today = datetime.now(timezone.utc).date().isoformat()
        count = 0
        spend = 0.0
        for entry in self.get_recent_entries(n=500):
            if entry.get("stage") != "trade_executed":
                continue
            ts = str(entry.get("timestamp", ""))
            if not ts.startswith(today):
                continue
            count += 1
            details = entry.get("details") or {}
            est = details.get("estimated_value_usd")
            if est is None:
                qty = details.get("qty") or 0
                price = details.get("filled_price") or 0
                est = float(qty) * float(price)
            spend += float(est or 0.0)
        return count, spend


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# Singleton for import
audit_logger = AuditLogger()
