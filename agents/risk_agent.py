"""
agents/risk_agent.py
Risk Agent — Read-Only Portfolio Exposure & Compliance Scoring.

Evaluates a TradeProposal against current Alpaca account equity/positions
(when connected) or a simulated $100,000 paper portfolio (in dev mode).
Never modifies account state or places orders.
"""

from typing import Optional
from pydantic import BaseModel

from agents.analyst_agent import TradeProposal

_DEFAULT_SIM_EQUITY_USD = 100_000.0
_MAX_SINGLE_POSITION_PCT = 0.35   # 35% of portfolio equity per trade check
_RISK_APPROVAL_THRESHOLD = 0.75   # Reject if computed risk score >= 0.75


class RiskAssessment(BaseModel):
    proposal: TradeProposal
    risk_score: float              # 0.0 (lowest) – 1.0 (highest)
    exposure_ok: bool
    approved: bool
    portfolio_equity_usd: float
    order_exposure_pct: Optional[float] = None
    risk_notes: str


class RiskAgent:
    """
    Stage 2 agent (read-only). Computes portfolio exposure impact and risk score.
    Only approves proposals below the risk threshold.
    """

    def __init__(self, alpaca_client=None, policy: Optional[dict] = None):
        self.alpaca = alpaca_client
        self.policy = policy or {}

    async def assess(self, proposal: TradeProposal) -> RiskAssessment:
        intent = proposal.intent
        equity, existing_pos_value, source = self._get_portfolio_state(intent.ticker)

        max_order_val = float(
            self.policy.get("trade_limits", {}).get("max_order_value_usd", 50_000)
        )
        max_leverage = float(self.policy.get("leverage", {}).get("max_leverage", 3))

        order_val = float(intent.estimated_value_usd or 0.0)
        projected_value = (
            existing_pos_value + order_val
            if intent.action == "BUY"
            else max(0.0, existing_pos_value - order_val)
        )
        exposure_pct = (projected_value / equity) if equity > 0 else 1.0

        # Compute deterministic risk score (0.0 – 1.0)
        score = 0.12
        if max_order_val > 0 and order_val > 0:
            score += min(0.35, (order_val / max_order_val) * 0.30)
        if max_leverage > 1 and intent.leverage > 1:
            score += min(0.25, ((intent.leverage - 1) / max_leverage) * 0.25)
        if exposure_pct > _MAX_SINGLE_POSITION_PCT:
            score += 0.25
        if intent.action == "SELL":
            score = max(0.08, score - 0.05)

        score = round(min(1.0, max(0.0, score)), 2)

        # Exposure check applies to BUY positions adding risk
        exposure_ok = True
        if intent.action == "BUY" and exposure_pct > _MAX_SINGLE_POSITION_PCT:
            exposure_ok = False

        approved = exposure_ok and score < _RISK_APPROVAL_THRESHOLD

        if intent.action == "BUY":
            notes = (
                f"Portfolio ({source}): ${equity:,.0f} equity | "
                f"Projected {intent.ticker or 'position'} exposure: {exposure_pct * 100:.1f}% "
                f"(limit {_MAX_SINGLE_POSITION_PCT * 100:.0f}%)"
            )
        else:
            notes = (
                f"Portfolio ({source}): ${equity:,.0f} equity | "
                f"Risk-reducing {intent.action} order (${order_val:,.0f})"
            )

        if not exposure_ok:
            notes += " — exceeds single-position exposure limit"

        return RiskAssessment(
            proposal=proposal,
            risk_score=score,
            exposure_ok=exposure_ok,
            approved=approved,
            portfolio_equity_usd=round(equity, 2),
            order_exposure_pct=round(exposure_pct * 100, 2),
            risk_notes=notes,
        )

    def _get_portfolio_state(self, ticker: Optional[str]):
        if self.alpaca is not None:
            try:
                account = self.alpaca.get_account()
                equity = float(getattr(account, "equity", _DEFAULT_SIM_EQUITY_USD))
                existing_val = 0.0
                if ticker:
                    try:
                        pos = self.alpaca.get_open_position(ticker.upper())
                        existing_val = abs(float(getattr(pos, "market_value", 0.0)))
                    except Exception:
                        # No open position for this symbol is normal
                        existing_val = 0.0
                return equity, existing_val, "Alpaca paper"
            except Exception as exc:
                print(f"[RiskAgent] Could not fetch Alpaca account ({exc}); using simulated equity")

        return _DEFAULT_SIM_EQUITY_USD, 0.0, "simulated"
