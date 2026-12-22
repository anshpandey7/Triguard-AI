"""
agents/trader_agent.py
Trader Agent — Order Execution via alpaca-py (Paper Trading) or Dev Mode.

Only invoked after BOTH ArmorIQ gates and the Risk Agent approve an order.
Never executes real orders when Alpaca credentials are missing; in dev mode,
returns a clearly labeled simulated execution result.
"""

import uuid
from typing import Optional
from pydantic import BaseModel

from agents.risk_agent import RiskAssessment


class ExecutionResult(BaseModel):
    success: bool
    order_id: Optional[str] = None
    symbol: str = ""
    side: str = ""
    qty: int = 0
    order_type: str = "market"
    status: str = "unknown"
    filled_price: Optional[float] = None
    estimated_value_usd: Optional[float] = None
    mode: str = "dev_mode"          # "paper_trading" | "dev_mode"
    error: Optional[str] = None


class TraderAgent:
    """
    Stage 3 agent. Submits approved orders to Alpaca Paper Trading via alpaca-py,
    or returns a clearly marked simulated fill when running in dev mode.
    """

    def __init__(self, alpaca_client=None):
        self.alpaca = alpaca_client

    async def execute(self, assessment: RiskAssessment) -> ExecutionResult:
        proposal = assessment.proposal
        intent = proposal.intent

        symbol = (intent.ticker or "").upper()
        side = intent.action.lower()
        qty = int(intent.quantity or 0)

        if not symbol or side not in ("buy", "sell") or qty <= 0:
            return ExecutionResult(
                success=False,
                symbol=symbol,
                side=side,
                qty=qty,
                order_type=intent.order_type,
                status="rejected",
                mode="paper_trading" if self.alpaca else "dev_mode",
                error=f"Invalid order parameters (symbol={symbol!r}, side={side!r}, qty={qty})",
            )

        # Live Alpaca paper trading via alpaca-py
        if self.alpaca is not None:
            return self._submit_alpaca_order(
                symbol=symbol,
                side=side,
                qty=qty,
                order_type=intent.order_type,
                limit_price=intent.limit_price,
                fallback_price=proposal.market_price,
            )

        # Clearly labeled simulated dev-mode execution (no brokerage call)
        sim_price = proposal.market_price
        est_value = (
            round(qty * sim_price, 2)
            if sim_price is not None
            else intent.estimated_value_usd
        )
        return ExecutionResult(
            success=True,
            order_id=f"SIM-{uuid.uuid4().hex[:8].upper()}",
            symbol=symbol,
            side=side,
            qty=qty,
            order_type=intent.order_type,
            status="simulated",
            filled_price=sim_price,
            estimated_value_usd=est_value,
            mode="dev_mode",
        )

    def _submit_alpaca_order(
        self,
        symbol: str,
        side: str,
        qty: int,
        order_type: str,
        limit_price: Optional[float],
        fallback_price: Optional[float],
    ) -> ExecutionResult:
        try:
            from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
            from alpaca.trading.enums import OrderSide, TimeInForce

            order_side = OrderSide.BUY if side == "buy" else OrderSide.SELL

            if order_type == "limit" and limit_price is not None:
                req = LimitOrderRequest(
                    symbol=symbol,
                    qty=qty,
                    side=order_side,
                    time_in_force=TimeInForce.DAY,
                    limit_price=limit_price,
                )
            else:
                req = MarketOrderRequest(
                    symbol=symbol,
                    qty=qty,
                    side=order_side,
                    time_in_force=TimeInForce.DAY,
                )

            order = self.alpaca.submit_order(order_data=req)
            raw_fill = getattr(order, "filled_avg_price", None)
            fill_price = float(raw_fill) if raw_fill is not None else fallback_price
            est_val = round(qty * fill_price, 2) if fill_price is not None else None
            raw_status = getattr(order, "status", "submitted")
            status_str = getattr(raw_status, "value", str(raw_status))

            return ExecutionResult(
                success=True,
                order_id=str(getattr(order, "id", "")),
                symbol=symbol,
                side=side,
                qty=qty,
                order_type=order_type,
                status=status_str,
                filled_price=fill_price,
                estimated_value_usd=est_val,
                mode="paper_trading",
            )
        except Exception as exc:
            return ExecutionResult(
                success=False,
                symbol=symbol,
                side=side,
                qty=qty,
                order_type=order_type,
                status="error",
                mode="paper_trading",
                error=str(exc),
            )
