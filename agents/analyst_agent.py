"""
agents/analyst_agent.py
Analyst Agent — Market Intelligence & Intent Enrichment.

Converts a natural-language instruction into a structured IntentObject using
intent_parser.parse_intent(), enriches it with a live Alpaca quote (when
available) or a clearly labeled reference price estimate in dev mode, and
flags risky patterns before handing off to ArmorIQ Gate 1.
"""

from typing import Dict, List, Optional
from pydantic import BaseModel

from intent_parser import IntentObject, parse_intent

# Reference prices used ONLY when Alpaca market data is unavailable (dev mode)
# so order-value policy checks ($50,000 limit) still function accurately.
_REFERENCE_PRICES_USD: Dict[str, float] = {
    "AAPL": 225.00,
    "MSFT": 420.00,
    "GOOGL": 180.00,
    "GOOG": 180.00,
    "AMZN": 210.00,
    "NVDA": 135.00,
    "META": 590.00,
    "TSLA": 340.00,
    "JPM": 240.00,
    "V": 310.00,
}


class TradeProposal(BaseModel):
    intent: IntentObject
    market_price: Optional[float] = None
    price_source: str = "unavailable"  # "alpaca_live" | "reference_estimate" | "unavailable"
    risk_flags: List[str] = []
    confidence_score: float = 0.0
    analysis_notes: str = ""


class AnalystAgent:
    """
    Stage 1 agent. Parses user intent, gathers market context (read-only),
    and emits a TradeProposal for ArmorIQ Gate 1 validation.
    """

    def __init__(self, alpaca_client=None, data_client=None, session_id: str = ""):
        self.alpaca = alpaca_client
        self.data_client = data_client
        self.session_id = session_id

    async def analyze(self, instruction: str) -> TradeProposal:
        intent = await parse_intent(instruction)
        market_price: Optional[float] = None
        price_source = "unavailable"

        # Fetch price for allowed/valid equity tickers
        if intent.ticker and intent.instrument_type in ("equity", "us_equity"):
            market_price, price_source = self._fetch_price(intent.ticker)

        # Estimate order value when not explicitly provided in dollars
        if intent.estimated_value_usd is None and intent.quantity and market_price:
            intent.estimated_value_usd = round(intent.quantity * market_price, 2)
        elif intent.quantity is None and intent.estimated_value_usd and market_price:
            intent.quantity = max(1, int(intent.estimated_value_usd // market_price))

        # Flag potential risks for visibility in the console trace
        risk_flags = self._detect_risk_flags(intent)

        # Build concise analysis note
        if market_price is not None:
            label = "live Alpaca" if price_source == "alpaca_live" else "ref. estimate"
            notes = f"Price ({label}): ${market_price:,.2f} for {intent.ticker}."
        else:
            notes = "No live market price available."

        return TradeProposal(
            intent=intent,
            market_price=market_price,
            price_source=price_source,
            risk_flags=risk_flags,
            confidence_score=intent.confidence,
            analysis_notes=notes,
        )

    def _fetch_price(self, ticker: str):
        ticker = ticker.upper()
        if self.data_client is not None:
            try:
                from alpaca.data.requests import StockLatestTradeRequest

                request = StockLatestTradeRequest(symbol_or_symbols=ticker)
                trades = self.data_client.get_stock_latest_trade(request)
                trade = trades.get(ticker) if isinstance(trades, dict) else trades
                if trade is not None and getattr(trade, "price", None):
                    return float(trade.price), "alpaca_live"
            except Exception as exc:
                print(f"[AnalystAgent] Live quote unavailable for {ticker} ({exc})")

        ref_price = _REFERENCE_PRICES_USD.get(ticker)
        if ref_price is not None:
            return ref_price, "reference_estimate"
        return None, "unavailable"

    def _detect_risk_flags(self, intent: IntentObject) -> List[str]:
        flags: List[str] = []
        if intent.leverage > 1:
            flags.append(f"Leverage requested: {intent.leverage:g}x")
        if intent.is_short_sell:
            flags.append("Short-sell pattern detected")
        if intent.is_mass_action:
            flags.append("Mass liquidation / all-in pattern detected")
        if intent.instrument_type not in ("equity", "us_equity"):
            flags.append(f"Non-equity instrument: {intent.instrument_type}")
        if intent.ambiguous:
            reason = intent.ambiguity_reason or "unspecified ambiguity"
            flags.append(f"Ambiguous instruction ({reason})")
        return flags
