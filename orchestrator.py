"""
orchestrator.py
Multi-Agent Pipeline Orchestrator.

Runs the deterministic enforcement pipeline:
  Analyst Agent → [ArmorIQ Gate 1] → Risk Agent → [ArmorIQ Gate 2] → (Delegation) → Trader Agent

Supports:
  - alpaca-py (TradingClient + StockHistoricalDataClient) for real paper trading
  - Clearly labeled simulated dev mode when Alpaca credentials are not configured
  - Optional openclaw-sdk observability / CostTracker when OPENCLAW_GATEWAY_WS_URL is set
    (never runs Trader steps through OpenClaw prior to ArmorIQ approval)
"""

import os
import sys
import uuid
from typing import List, Optional
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(__file__))

from agents.analyst_agent import AnalystAgent
from agents.risk_agent import RiskAgent
from agents.trader_agent import TraderAgent
from audit_logger import audit_logger
from delegation import issue_token, validate_delegation
from enforcement import ArmorIQ, is_us_market_open

# ── Optional OpenClaw SDK bootstrap ───────────────────────────────────────────

try:
    from openclaw_sdk import OpenClawClient
    from openclaw_sdk.tracking.cost import CostTracker
    from openclaw_sdk.callbacks.handler import CallbackHandler
    from openclaw_sdk.core.types import ExecutionResult as OcResult

    class _AuditCallback(CallbackHandler):
        def __init__(self, session_id: str):
            self.session_id = session_id

        async def on_execution_start(self, agent_id: str, query: str) -> None:
            print(
                f"[OpenClaw] Session={self.session_id} | "
                f"Agent='{agent_id}' starting | query='{query[:50]}'"
            )

        async def on_execution_end(self, agent_id: str, result: OcResult) -> None:
            status = "OK" if result.success else "FAILED"
            print(
                f"[OpenClaw] Session={self.session_id} | "
                f"Agent='{agent_id}' {status} | latency={result.latency_ms}ms"
            )

    _OC_AVAILABLE = True
except ImportError:
    _OC_AVAILABLE = False
    OpenClawClient = None
    CostTracker = None
    _AuditCallback = None


# ── Pipeline Models ───────────────────────────────────────────────────────────

class PipelineStep(BaseModel):
    type: str       # "label" | "info" | "success" | "error" | "warn" | "text"
    text: str


class PipelineResult(BaseModel):
    session_id: str
    allowed: bool
    steps: List[PipelineStep]
    order_id: Optional[str] = None
    final_status: str                         # "EXECUTED" | "SIMULATED" | "BLOCKED" | "ERROR"
    mode: str = "dev_mode"                    # "paper_trading" | "dev_mode"
    violations: Optional[list] = None
    oc_cost_summary: Optional[str] = None


# ── Orchestrator ──────────────────────────────────────────────────────────────

class Orchestrator:
    """
    Wires together TriGuard agents, ArmorIQ gates, bounded delegation, and audit logging.
    """

    OC_AGENT_ANALYST = "triguard-analyst"
    OC_AGENT_RISK = "triguard-risk"
    OC_AGENT_TRADER = "triguard-trader"

    def __init__(self):
        self.alpaca, self.data_client = self._init_alpaca()
        self.armoriq = ArmorIQ()
        self.cost_tracker = CostTracker() if _OC_AVAILABLE else None

    @property
    def mode(self) -> str:
        return "paper_trading" if self.alpaca is not None else "dev_mode"

    def _init_alpaca(self):
        try:
            from dotenv import load_dotenv
            load_dotenv()

            api_key = os.getenv("ALPACA_API_KEY", "").strip()
            secret_key = os.getenv("ALPACA_SECRET_KEY", "").strip()
            if not api_key or not secret_key or api_key.startswith("your_"):
                return None, None

            paper_flag = os.getenv("ALPACA_PAPER", "true").strip().lower() != "false"

            from alpaca.trading.client import TradingClient
            from alpaca.data.historical import StockHistoricalDataClient

            trading_client = TradingClient(api_key, secret_key, paper=paper_flag)
            data_client = StockHistoricalDataClient(api_key, secret_key)
            return trading_client, data_client
        except Exception as exc:
            print(f"[Orchestrator] Alpaca unavailable ({exc}). Running in dev mode.")
            return None, None

    # ── Public entry point ────────────────────────────────────────────────────

    async def run(self, instruction: str, use_delegation: bool = False) -> PipelineResult:
        session_id = f"TG-{uuid.uuid4().hex[:8].upper()}"
        oc_recorded = False

        # Only connect to OpenClaw gateway if explicitly configured.
        # Note: OpenClaw is used purely for Analyst observability here — it NEVER
        # executes Risk or Trader steps before ArmorIQ gates approve them.
        if _OC_AVAILABLE and os.getenv("OPENCLAW_GATEWAY_WS_URL"):
            callback = _AuditCallback(session_id)
            try:
                async with OpenClawClient.connect(callbacks=[callback]) as oc_client:
                    analyst_agent = oc_client.get_agent(
                        self.OC_AGENT_ANALYST, session_name=session_id
                    )
                    oc_res = await analyst_agent.execute(
                        f"Log intent analysis request for TriGuard session {session_id}: {instruction}"
                    )
                    if self.cost_tracker and oc_res is not None:
                        self.cost_tracker.record(oc_res)
                        oc_recorded = True
            except Exception as exc:
                print(f"[OpenClaw] Gateway unavailable ({exc}). Continuing direct.")

        result = await self._run_pipeline(
            instruction=instruction,
            use_delegation=use_delegation,
            session_id=session_id,
            oc_recorded=oc_recorded,
        )

        if oc_recorded and self.cost_tracker:
            try:
                result.oc_cost_summary = str(self.cost_tracker.summary())
            except Exception:
                pass

        return result

    # ── Core pipeline ─────────────────────────────────────────────────────────

    async def _run_pipeline(
        self,
        instruction: str,
        use_delegation: bool,
        session_id: str,
        oc_recorded: bool = False,
    ) -> PipelineResult:
        steps: List[PipelineStep] = []

        def s(type_: str, text: str):
            steps.append(PipelineStep(type=type_, text=text))

        is_dev = self.alpaca is None
        market_open, market_detail = is_us_market_open(self.armoriq.policy)

        if oc_recorded:
            s("info", "→ [OpenClaw] Gateway session active | CostTracker recorded")
        else:
            mode_label = "dev/simulation mode" if is_dev else "Alpaca paper trading"
            s("info", f"→ Session {session_id} initialized ({mode_label})")

        # ── STAGE 1: Analyst Agent ────────────────────────────────────────────
        s("label", f"[ ANALYST AGENT — {self.OC_AGENT_ANALYST} ]")
        s("info", "→ Parsing natural-language instruction into IntentObject...")

        analyst = AnalystAgent(
            alpaca_client=self.alpaca,
            data_client=self.data_client,
            session_id=session_id,
        )
        proposal = await analyst.analyze(instruction)
        intent = proposal.intent

        s("text", f"→ Action: {intent.action} | Symbol: {intent.ticker or 'N/A'} | Qty: {intent.quantity or 'N/A'} | Type: {intent.instrument_type}")
        if proposal.market_price is not None:
            src = "live" if proposal.price_source == "alpaca_live" else "est."
            s("text", f"→ Price ({src}): ${proposal.market_price:,.2f}")
        if intent.estimated_value_usd is not None:
            s("text", f"→ Estimated order value: ${intent.estimated_value_usd:,.2f}")
        for flag in proposal.risk_flags:
            s("warn", f"→ Risk flag: {flag}")
        s("success" if proposal.confidence_score >= 0.5 else "warn", f"→ Confidence score: {proposal.confidence_score:.2f}")

        audit_logger.log_intent_parsed(intent.model_dump(), session_id)

        # ── GATE 1: ArmorIQ — Intent & Policy Validation ──────────────────────
        s("label", "[ ARMORIQ — GATE 1: INTENT & POLICY ]")
        s("info", "→ Validating intent alignment against policy.json...")

        # Enforce market hours strictly for live paper trading; warn in dev simulation
        enforce_hours = not is_dev
        enforcement1 = self.armoriq.validate(
            intent,
            stage="analyst-to-risk",
            enforce_market_hours=enforce_hours,
        )
        audit_logger.log_armoriq_check(enforcement1.model_dump(), session_id, gate="gate1")

        if enforcement1.verdict == "BLOCKED":
            violation_dicts = [v.model_dump() for v in enforcement1.violations]
            for v in enforcement1.violations:
                s("error", f"→ POLICY VIOLATION [{v.rule}]: {v.detail}")
            s("error", "→ ARMORIQ VERDICT: 🚫 BLOCKED")
            s("label", "[ PIPELINE HALTED ]")
            s("error", f"→ Risk Agent [{self.OC_AGENT_RISK}]: NOT REACHED")
            s("error", f"→ Trader Agent [{self.OC_AGENT_TRADER}]: NOT REACHED")
            s("warn", f"→ Violation logged to audit trail (Session: {session_id})")
            s("error", "→ STATUS: REJECTED 🚫")
            audit_logger.log_trade_blocked("ArmorIQ gate 1", violation_dicts, session_id)
            return PipelineResult(
                session_id=session_id,
                allowed=False,
                steps=steps,
                final_status="BLOCKED",
                mode=self.mode,
                violations=violation_dicts,
            )

        if is_dev and not market_open and intent.action in ("BUY", "SELL"):
            s("warn", f"→ Market hours note (dev sim): {market_detail}")
        s("success", f"→ Policy v{enforcement1.policy_version}: ALL CHECKS PASSED")
        s("success", "→ ARMORIQ VERDICT: ✅ APPROVED — forwarding to Risk Agent")

        # ── STAGE 2: Risk Agent ───────────────────────────────────────────────
        s("label", f"[ RISK AGENT — {self.OC_AGENT_RISK} ]")
        s("info", "→ Running read-only portfolio exposure check...")

        risk = RiskAgent(alpaca_client=self.alpaca, policy=self.armoriq.policy)
        assessment = await risk.assess(proposal)

        s("text", f"→ {assessment.risk_notes}")
        s(
            "success" if assessment.exposure_ok else "error",
            f"→ Exposure check: {'PASS' if assessment.exposure_ok else 'FAIL'}",
        )
        s(
            "success" if assessment.risk_score < 0.5 else "warn",
            f"→ Risk score: {assessment.risk_score:.2f} / 1.00",
        )

        audit_logger.log_risk_check(assessment.risk_score, assessment.exposure_ok, session_id)

        if not assessment.approved:
            violations = [{"rule": "risk.threshold", "detail": assessment.risk_notes, "severity": "high"}]
            s("error", "→ Risk Agent: REJECTED — risk/exposure threshold exceeded")
            s("warn", f"→ Rejection logged to audit trail (Session: {session_id})")
            s("error", "→ STATUS: REJECTED 🚫")
            audit_logger.log_trade_blocked("Risk agent rejection", violations, session_id)
            return PipelineResult(
                session_id=session_id,
                allowed=False,
                steps=steps,
                final_status="BLOCKED",
                mode=self.mode,
                violations=violations,
            )

        # ── GATE 2: ArmorIQ — Pre-Execution Check ────────────────────────────
        s("label", "[ ARMORIQ — GATE 2: PRE-EXECUTION ]")
        s("info", "→ Final policy validation before execution...")

        enforcement2 = self.armoriq.validate(
            intent,
            stage="risk-to-trader",
            enforce_market_hours=enforce_hours,
        )
        audit_logger.log_armoriq_check(enforcement2.model_dump(), session_id, gate="gate2")

        if enforcement2.verdict == "BLOCKED":
            violation_dicts = [v.model_dump() for v in enforcement2.violations]
            for v in enforcement2.violations:
                s("error", f"→ POLICY VIOLATION [{v.rule}]: {v.detail}")
            s("error", "→ ARMORIQ VERDICT: 🚫 BLOCKED at pre-execution gate")
            audit_logger.log_trade_blocked("ArmorIQ gate 2", violation_dicts, session_id)
            return PipelineResult(
                session_id=session_id,
                allowed=False,
                steps=steps,
                final_status="BLOCKED",
                mode=self.mode,
                violations=violation_dicts,
            )

        s("success", "→ Final gate: CLEARED ✅")

        # ── DELEGATION (optional bounded authority check) ─────────────────────
        if use_delegation and intent.ticker and intent.quantity:
            del_policy = self.armoriq.policy.get("delegation", {})
            max_cap = int(del_policy.get("delegation_max_quantity_cap", 500))
            ttl = int(del_policy.get("delegation_ttl_seconds", 120))
            sub_allowed = bool(del_policy.get("sub_delegation_allowed", False))
            can_delegate = bool(del_policy.get("analyst_can_delegate_to_trader", True))

            s("label", "[ DELEGATION — ANALYST → TRADER ]")
            if not can_delegate:
                violations = [{"rule": "delegation.analyst_can_delegate_to_trader", "detail": "Delegation is disabled by policy", "severity": "high"}]
                s("error", "→ Delegation is disabled by policy.json")
                audit_logger.log_delegation_check("N/A", False, violations, session_id)
                audit_logger.log_trade_blocked("Delegation disabled", violations, session_id)
                return PipelineResult(
                    session_id=session_id,
                    allowed=False,
                    steps=steps,
                    final_status="BLOCKED",
                    mode=self.mode,
                    violations=violations,
                )

            token_max_qty = min(intent.quantity, max_cap)
            token = issue_token(
                ticker=intent.ticker,
                action=intent.action,
                max_quantity=token_max_qty,
                max_order_value_usd=self.armoriq.policy.get("trade_limits", {}).get("max_order_value_usd"),
                ttl_seconds=ttl,
                sub_delegation_allowed=sub_allowed,
            )
            s("info", f"→ Delegation token issued: {token.token_id}")
            s("text", f"→ Policy cap: {token.allowed_action} up to {token.max_quantity:,} {token.allowed_ticker} (TTL: {ttl}s)")

            del_result = validate_delegation(
                token,
                intent.ticker,
                intent.action,
                intent.quantity,
                estimated_value_usd=intent.estimated_value_usd,
            )
            audit_logger.log_delegation_check(token.token_id, del_result.valid, del_result.violations, session_id)

            if not del_result.valid:
                for v in del_result.violations:
                    s("error", f"→ DELEGATION VIOLATION [{v['rule']}]: {v['detail']}")
                s("error", "→ STATUS: REJECTED — delegation scope exceeded 🚫")
                audit_logger.log_trade_blocked("Delegation violation", del_result.violations, session_id)
                return PipelineResult(
                    session_id=session_id,
                    allowed=False,
                    steps=steps,
                    final_status="BLOCKED",
                    mode=self.mode,
                    violations=del_result.violations,
                )
            s("success", f"→ Delegation validated ✅ | Token: {token.token_id}")

        # ── STAGE 3: Trader Agent ─────────────────────────────────────────────
        s("label", f"[ TRADER AGENT — {self.OC_AGENT_TRADER} ]")
        if is_dev:
            s("info", "→ Simulating order execution (dev mode — no Alpaca keys configured)...")
        else:
            s("info", "→ Submitting order via Alpaca Paper Trading API (alpaca-py)...")

        trader = TraderAgent(alpaca_client=self.alpaca)
        exec_result = await trader.execute(assessment)

        if exec_result.success:
            s("success", f"→ Order: {exec_result.side.upper()} {exec_result.qty} {exec_result.symbol} ({exec_result.order_type})")
            s("success", f"→ Order ID: {exec_result.order_id}")
            s("success", f"→ Status: {exec_result.status.upper()}")
            if exec_result.filled_price is not None:
                s("success", f"→ Price: ${exec_result.filled_price:,.2f}")
            if oc_recorded:
                s("info", "→ [OpenClaw] Token cost recorded by CostTracker")
            s("warn", f"→ Audit trail written (Session: {session_id})")
            final_status = "SIMULATED" if exec_result.mode == "dev_mode" else "EXECUTED"
            s("success", f"→ STATUS: {final_status} ✅")

            audit_logger.log_trade_executed(exec_result.model_dump(), session_id)

            return PipelineResult(
                session_id=session_id,
                allowed=True,
                steps=steps,
                order_id=exec_result.order_id,
                final_status=final_status,
                mode=self.mode,
            )

        s("error", f"→ Execution error: {exec_result.error}")
        s("error", "→ STATUS: ERROR ❌")
        violations = [{"rule": "execution.alpaca_error", "detail": exec_result.error, "severity": "high"}]
        audit_logger.log_trade_blocked(f"Execution error: {exec_result.error}", violations, session_id)
        return PipelineResult(
            session_id=session_id,
            allowed=False,
            steps=steps,
            final_status="ERROR",
            mode=self.mode,
            violations=violations,
        )
