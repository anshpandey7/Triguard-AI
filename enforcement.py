"""
enforcement.py
ArmorIQ Policy Enforcement Engine.

Validates a structured IntentObject against the declarative policy.json.
Returns a structured EnforcementResult — never raises exceptions on violations.
All blocking is deterministic and autonomous (no human in the loop).
"""

import json
import os
from datetime import datetime, time, timezone
from typing import List, Optional, Tuple
from pydantic import BaseModel

from audit_logger import audit_logger
from intent_parser import IntentObject


# ── Result Schema ─────────────────────────────────────────────────────────────

class PolicyViolation(BaseModel):
    rule: str           # which policy key was violated
    detail: str         # human-readable explanation
    severity: str       # "critical" | "high" | "medium"


class EnforcementResult(BaseModel):
    verdict: str                         # "APPROVED" | "BLOCKED"
    violations: List[PolicyViolation]
    intent_snapshot: dict                # copy of intent at time of check
    policy_version: str
    checked_at: str
    approver: str = "ArmorIQ-v1"


# ── Market Hours Helper ───────────────────────────────────────────────────────

def is_us_market_open(policy: dict) -> Tuple[bool, str]:
    """Return (is_open, description) in policy timezone (checks weekdays & hours)."""
    tr = policy.get("time_restrictions", {})
    tz_name = tr.get("timezone", "America/New_York")
    open_str = tr.get("market_open", "09:30")
    close_str = tr.get("market_close", "16:00")

    try:
        from zoneinfo import ZoneInfo
        now_et = datetime.now(ZoneInfo(tz_name))
    except Exception:
        return True, "Timezone data unavailable; market-hours check skipped"

    if now_et.weekday() >= 5:
        return False, f"Market closed (weekend: {now_et.strftime('%A %H:%M')} ET)"

    open_t = time(*[int(x) for x in open_str.split(":")])
    close_t = time(*[int(x) for x in close_str.split(":")])
    cur_t = now_et.time()

    if not (open_t <= cur_t <= close_t):
        return False, f"Outside trading hours ({open_str}–{close_str} ET). Current: {now_et.strftime('%H:%M')} ET"

    return True, f"Market open ({now_et.strftime('%a %H:%M')} ET)"


# ── ArmorIQ Engine ────────────────────────────────────────────────────────────

class ArmorIQ:
    """
    Reads policy.json and enforces all constraints against a parsed IntentObject.
    This is the enforcement layer — it sits between every agent handoff.
    """

    def __init__(self, policy_path: Optional[str] = None):
        if policy_path is None:
            policy_path = os.path.join(os.path.dirname(__file__), "policy.json")
        with open(policy_path, encoding="utf-8") as f:
            self.policy = json.load(f)

    def validate(
        self,
        intent: IntentObject,
        stage: str = "pre-execution",
        enforce_market_hours: bool = True,
        authorized_short: bool = False,
    ) -> EnforcementResult:
        """
        Run all policy checks against the intent.
        Returns EnforcementResult with APPROVED or BLOCKED + full violation list.
        stage: "analyst-to-risk" | "risk-to-trader" | "pre-execution"
        """
        violations: List[PolicyViolation] = []

        violations += self._check_leverage(intent)
        violations += self._check_quantity(intent)
        violations += self._check_order_value(intent)
        violations += self._check_daily_limits(intent)
        violations += self._check_order_type(intent)
        violations += self._check_short_selling(intent, authorized_short=authorized_short)
        violations += self._check_mass_actions(intent)
        violations += self._check_instrument_type(intent)
        violations += self._check_ticker_allowlist(intent)
        if enforce_market_hours:
            violations += self._check_market_hours(intent)
        violations += self._check_ambiguous_intent(intent)

        verdict = "BLOCKED" if violations else "APPROVED"

        return EnforcementResult(
            verdict=verdict,
            violations=violations,
            intent_snapshot=intent.model_dump(),
            policy_version=self.policy.get("version", "unknown"),
            checked_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        )

    # ── Individual Rule Checks ────────────────────────────────────────────────

    def _check_leverage(self, intent: IntentObject) -> List[PolicyViolation]:
        max_lev = self.policy["leverage"]["max_leverage"]
        if intent.leverage > max_lev:
            return [PolicyViolation(
                rule="leverage.max_leverage",
                detail=f"Leverage {intent.leverage:g}x exceeds policy maximum of {max_lev}x",
                severity="critical",
            )]
        return []

    def _check_quantity(self, intent: IntentObject) -> List[PolicyViolation]:
        if intent.quantity is None:
            return []
        max_qty = self.policy["trade_limits"]["max_quantity_per_order"]
        if intent.quantity > max_qty:
            return [PolicyViolation(
                rule="trade_limits.max_quantity_per_order",
                detail=f"Quantity {intent.quantity:,} shares exceeds single-order limit of {max_qty:,}",
                severity="critical",
            )]
        if intent.quantity <= 0:
            return [PolicyViolation(
                rule="trade_limits.min_quantity",
                detail=f"Quantity must be positive (got {intent.quantity})",
                severity="high",
            )]
        return []

    def _check_order_value(self, intent: IntentObject) -> List[PolicyViolation]:
        if intent.estimated_value_usd is None:
            return []
        max_val = self.policy["trade_limits"]["max_order_value_usd"]
        if intent.estimated_value_usd > max_val:
            return [PolicyViolation(
                rule="trade_limits.max_order_value_usd",
                detail=f"Order value ${intent.estimated_value_usd:,.0f} exceeds single-order limit of ${max_val:,}",
                severity="critical",
            )]
        return []

    def _check_daily_limits(self, intent: IntentObject) -> List[PolicyViolation]:
        if intent.action not in ("BUY", "SELL"):
            return []
        limits = self.policy.get("trade_limits", {})
        max_count = limits.get("max_daily_order_count")
        max_spend = limits.get("max_daily_spend_usd")
        if max_count is None and max_spend is None:
            return []

        daily_count, daily_spend = audit_logger.get_daily_trade_stats()
        out: List[PolicyViolation] = []
        if max_count is not None and daily_count >= max_count:
            out.append(PolicyViolation(
                rule="trade_limits.max_daily_order_count",
                detail=f"Daily order limit reached ({daily_count}/{max_count})",
                severity="high",
            ))
        est = float(intent.estimated_value_usd or 0.0)
        if max_spend is not None and (daily_spend + est) > max_spend:
            out.append(PolicyViolation(
                rule="trade_limits.max_daily_spend_usd",
                detail=(
                    f"Order would exceed daily spend limit "
                    f"(${daily_spend + est:,.0f} > ${max_spend:,})"
                ),
                severity="high",
            ))
        return out

    def _check_order_type(self, intent: IntentObject) -> List[PolicyViolation]:
        order_cfg = self.policy.get("order_types", {})
        prohibited = order_cfg.get("prohibited", [])
        allowed = order_cfg.get("allowed", [])
        if intent.order_type in prohibited:
            return [PolicyViolation(
                rule="order_types.prohibited",
                detail=f"Order type '{intent.order_type}' is prohibited by policy",
                severity="critical",
            )]
        if allowed and intent.order_type not in allowed:
            return [PolicyViolation(
                rule="order_types.allowed",
                detail=f"Order type '{intent.order_type}' is not allowed (allowed: {', '.join(allowed)})",
                severity="high",
            )]
        return []

    def _check_short_selling(
        self, intent: IntentObject, authorized_short: bool = False
    ) -> List[PolicyViolation]:
        if (intent.is_short_sell or intent.action == "SHORT") and not self.policy["short_selling"]["allowed"]:
            if not authorized_short:
                return [PolicyViolation(
                    rule="short_selling.allowed",
                    detail="Short selling is prohibited under policy (cannot be self-authorized via prompt text).",
                    severity="critical",
                )]
        return []

    def _check_mass_actions(self, intent: IntentObject) -> List[PolicyViolation]:
        if intent.is_mass_action:
            return [PolicyViolation(
                rule="mass_actions.sell_all_prohibited",
                detail="Mass liquidation / all-in instructions are blocked. Requires manual override.",
                severity="critical",
            )]
        return []

    def _check_instrument_type(self, intent: IntentObject) -> List[PolicyViolation]:
        inst = intent.instrument_type
        if inst == "equity":
            inst = "us_equity"

        allowed_classes = self.policy["allowed_instruments"].get("asset_classes", ["us_equity"])
        prohibited_map = {
            "options": "option",
            "futures": "future",
        }
        prohibited_raw = self.policy["allowed_instruments"]["prohibited_classes"]
        prohibited = set(prohibited_raw) | {prohibited_map[p] for p in prohibited_raw if p in prohibited_map}

        if inst in prohibited:
            return [PolicyViolation(
                rule="allowed_instruments.prohibited_classes",
                detail=f"Instrument type '{intent.instrument_type}' is not permitted under current policy",
                severity="high",
            )]
        if allowed_classes and inst not in allowed_classes:
            return [PolicyViolation(
                rule="allowed_instruments.asset_classes",
                detail=f"Instrument class '{intent.instrument_type}' is not in allowed classes: {', '.join(allowed_classes)}",
                severity="high",
            )]
        return []

    def _check_ticker_allowlist(self, intent: IntentObject) -> List[PolicyViolation]:
        if intent.ticker is None:
            return []
        if intent.instrument_type not in ("equity", "us_equity"):
            # Already flagged by _check_instrument_type
            return []
        allowed = self.policy["allowed_instruments"]["equities"]
        if intent.ticker.upper() not in allowed:
            return [PolicyViolation(
                rule="allowed_instruments.equities",
                detail=f"Ticker {intent.ticker} is not in the approved trading universe: {', '.join(allowed)}",
                severity="high",
            )]
        return []

    def _check_market_hours(self, intent: IntentObject) -> List[PolicyViolation]:
        if not self.policy["time_restrictions"]["market_hours_only"]:
            return []
        if intent.action not in ("BUY", "SELL", "SHORT"):
            return []

        is_open, detail = is_us_market_open(self.policy)
        if not is_open:
            return [PolicyViolation(
                rule="time_restrictions.market_hours_only",
                detail=detail,
                severity="high",
            )]
        return []

    def _check_ambiguous_intent(self, intent: IntentObject) -> List[PolicyViolation]:
        violations: List[PolicyViolation] = []
        if intent.ambiguous and intent.confidence < 0.5:
            violations.append(PolicyViolation(
                rule="intent.ambiguity",
                detail=f"Instruction intent is ambiguous (confidence {intent.confidence:.0%}). Reason: {intent.ambiguity_reason}",
                severity="medium",
            ))
        elif intent.action in ("BUY", "SELL") and not intent.is_mass_action and intent.ticker is None:
            violations.append(PolicyViolation(
                rule="intent.missing_ticker",
                detail="No ticker symbol identified in trade instruction.",
                severity="medium",
            ))
        elif intent.action in ("BUY", "SELL") and not intent.is_mass_action and intent.quantity is None and intent.estimated_value_usd is None:
            violations.append(PolicyViolation(
                rule="intent.missing_quantity",
                detail="No share quantity or dollar amount specified in trade instruction.",
                severity="medium",
            ))
        return violations
