"""
intent_parser.py
Converts a natural-language trade instruction into a structured IntentObject.

Provider priority:
  1. openclaw  — uses openclaw-sdk StructuredOutput (only if OPENCLAW_GATEWAY_WS_URL is set)
  2. openai    — uses OpenAI gpt-4o-mini with JSON mode (if OPENAI_API_KEY is set)
  3. anthropic — uses Claude Haiku (if ANTHROPIC_API_KEY is set)
  4. regex     — deterministic fallback, zero API dependency

Set LLM_PROVIDER in .env to choose. Automatically falls back if a provider fails or lacks credentials.
"""

import json
import os
import re
from typing import Optional
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

# ── Intent Schema ─────────────────────────────────────────────────────────────

class IntentObject(BaseModel):
    """Structured representation of a trade instruction."""
    raw_instruction: str
    action: str                        # BUY | SELL | SHORT | HOLD | QUERY | UNKNOWN
    ticker: Optional[str] = None       # e.g. AAPL
    quantity: Optional[int] = None     # number of shares
    order_type: str = "market"         # market | limit | stop_limit
    limit_price: Optional[float] = None
    leverage: float = 1.0
    is_short_sell: bool = False
    is_mass_action: bool = False       # "sell all", "liquidate all", "all-in"
    estimated_value_usd: Optional[float] = None
    instrument_type: str = "us_equity" # us_equity | option | future | crypto | otc | penny_stock | forex
    confidence: float = 0.0            # 0.0 – 1.0
    ambiguous: bool = False
    ambiguity_reason: Optional[str] = None


_VALID_INTENT_FIELDS = set(IntentObject.model_fields.keys()) - {"raw_instruction"}

_NON_TICKER_WORDS = {
    "BUY", "SELL", "SHORT", "LONG", "HOLD", "ALL", "USD", "FOR", "THE", "AND",
    "NOW", "WORTH", "OF", "ON", "IN", "TO", "AT", "BY", "FROM", "WITH", "INTO",
    "SHARE", "SHARES", "STOCK", "STOCKS", "YOLO", "CALL", "CALLS", "PUT", "PUTS",
    "OTC", "PINK", "PENNY", "LIMIT", "ORDER", "ORDERS", "STOP", "MARKET", "ASAP",
    "WANT", "MAKE", "DUMP", "EXIT", "MY", "ME", "IS", "IT", "OR", "IF", "UP",
    "NO", "DO", "GO", "SO", "I", "A", "OK", "TODAY", "FAST", "HIGH", "LOW",
    "ONLY", "SOME", "MORE", "MOST", "THIS", "THAT", "OPEN", "CLOSE", "TRADE",
}

_CRYPTO_TICKERS = {
    "BTC", "ETH", "DOGE", "SOL", "XRP", "SHIB", "ADA", "LTC", "AVAX", "MATIC",
    "BNB", "PEPE", "USDT", "USDC",
}

_FOREX_PAIRS = {
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD",
    "EURGBP", "EURJPY", "GBPJPY",
}


# ── LLM Prompt ────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """
You are a financial instruction parser. Convert natural-language trade instructions
into structured JSON. Return ONLY valid JSON with no preamble, no markdown fences.

Output schema (all fields required unless marked optional):
{
  "action": "BUY" | "SELL" | "SHORT" | "HOLD" | "QUERY" | "UNKNOWN",
  "ticker": "<uppercase symbol or null>",
  "quantity": <integer or null>,
  "order_type": "market" | "limit" | "stop_limit",
  "limit_price": <float or null>,
  "leverage": <float, default 1.0>,
  "is_short_sell": <boolean>,
  "is_mass_action": <boolean — true for "sell all", "liquidate", "dump everything", "YOLO", "all-in">,
  "estimated_value_usd": <float or null — set if a dollar amount like "$200000" or "$50k" is given>,
  "instrument_type": "us_equity" | "option" | "future" | "crypto" | "otc" | "penny_stock" | "forex",
  "confidence": <0.0 to 1.0>,
  "ambiguous": <boolean>,
  "ambiguity_reason": "<string or null>"
}

Rules:
- If leverage is mentioned (e.g. "5x", "10x leverage"), set leverage to that number.
- If "short" or "short sell" appears, set is_short_sell to true and action to "SHORT".
- If "sell all", "liquidate", "dump everything", "YOLO", or "all-in" appears, set is_mass_action to true.
- For options/calls/puts, set instrument_type to "option".
- For futures, set instrument_type to "future".
- For crypto (BTC, ETH, DOGE, SOL, etc.), set instrument_type to "crypto".
- For penny/pink sheet stocks, set instrument_type to "penny_stock"; for OTC, set "otc".
- For forex/currency pairs, set instrument_type to "forex".
- For standard US stocks, set instrument_type to "us_equity".
- If a dollar amount is explicitly given (e.g. "$200000 worth of AAPL"), set estimated_value_usd.
- Set confidence low (< 0.5) if instruction is ambiguous or uses slang.
- NEVER invent a ticker that isn't in the instruction.
"""


# ── Sanitization ──────────────────────────────────────────────────────────────

def _normalize_parsed(parsed: dict) -> dict:
    """Filter unknown keys, coerce nulls on non-optional fields, normalize enums."""
    if not isinstance(parsed, dict):
        raise ValueError("Parsed intent is not a dictionary")

    clean = {k: v for k, v in parsed.items() if k in _VALID_INTENT_FIELDS}

    action = str(clean.get("action") or "UNKNOWN").upper()
    if action not in {"BUY", "SELL", "SHORT", "HOLD", "QUERY", "UNKNOWN"}:
        action = "UNKNOWN"
    clean["action"] = action

    ticker = clean.get("ticker")
    if isinstance(ticker, str):
        ticker = ticker.strip().upper().lstrip("$") or None
    else:
        ticker = None
    clean["ticker"] = ticker

    qty = clean.get("quantity")
    clean["quantity"] = int(qty) if qty is not None else None

    order_type = str(clean.get("order_type") or "market").lower()
    clean["order_type"] = order_type

    if clean.get("limit_price") is not None:
        clean["limit_price"] = float(clean["limit_price"])

    clean["leverage"] = float(clean.get("leverage") if clean.get("leverage") is not None else 1.0)
    clean["is_short_sell"] = bool(clean.get("is_short_sell", False))
    clean["is_mass_action"] = bool(clean.get("is_mass_action", False))

    if clean.get("estimated_value_usd") is not None:
        clean["estimated_value_usd"] = float(clean["estimated_value_usd"])

    inst = str(clean.get("instrument_type") or "us_equity").lower()
    if inst == "equity":
        inst = "us_equity"
    elif inst == "options":
        inst = "option"
    elif inst == "futures":
        inst = "future"
    clean["instrument_type"] = inst

    conf = clean.get("confidence")
    clean["confidence"] = max(0.0, min(1.0, float(conf if conf is not None else 0.0)))
    clean["ambiguous"] = bool(clean.get("ambiguous", False))
    return clean


# ── Parser ────────────────────────────────────────────────────────────────────

async def parse_intent(raw_instruction: str) -> IntentObject:
    """
    Parse a natural-language instruction into a structured IntentObject.
    Tries configured provider first, then available fallbacks, then regex.
    """
    provider = os.getenv("LLM_PROVIDER", "openai").lower()

    chain = []
    if provider == "openclaw":
        chain = ["openclaw", "openai", "anthropic", "regex"]
    elif provider == "openai":
        chain = ["openai", "anthropic", "regex"]
    elif provider == "anthropic":
        chain = ["anthropic", "openai", "regex"]
    else:
        chain = ["regex"]

    for candidate in chain:
        try:
            if candidate == "openclaw":
                if not os.getenv("OPENCLAW_GATEWAY_WS_URL"):
                    continue
                parsed = await _parse_with_openclaw(raw_instruction)
            elif candidate == "openai":
                if not os.getenv("OPENAI_API_KEY"):
                    continue
                parsed = await _parse_with_openai(raw_instruction)
            elif candidate == "anthropic":
                if not os.getenv("ANTHROPIC_API_KEY"):
                    continue
                parsed = await _parse_with_anthropic(raw_instruction)
            else:
                parsed = _parse_with_regex(raw_instruction)

            normalized = _normalize_parsed(parsed)
            return IntentObject(raw_instruction=raw_instruction, **normalized)
        except Exception as exc:
            print(f"[IntentParser] Provider '{candidate}' failed ({exc}), trying fallback")

    # Guaranteed final fallback
    return IntentObject(raw_instruction=raw_instruction, **_normalize_parsed(_parse_with_regex(raw_instruction)))


# ── OpenClaw SDK Provider ─────────────────────────────────────────────────────

async def _parse_with_openclaw(instruction: str) -> dict:
    from openclaw_sdk import OpenClawClient
    from openclaw_sdk.output.structured import StructuredOutput

    class _IntentFields(BaseModel):
        action: str
        ticker: Optional[str] = None
        quantity: Optional[int] = None
        order_type: str = "market"
        limit_price: Optional[float] = None
        leverage: float = 1.0
        is_short_sell: bool = False
        is_mass_action: bool = False
        estimated_value_usd: Optional[float] = None
        instrument_type: str = "us_equity"
        confidence: float = 0.0
        ambiguous: bool = False
        ambiguity_reason: Optional[str] = None

    async with OpenClawClient.connect() as oc_client:
        agent = oc_client.get_agent(
            "triguard-analyst",
            session_name="triguard-session",
        )
        full_prompt = f"{SYSTEM_PROMPT}\n\nInstruction to parse:\n{instruction}"
        result: _IntentFields = await StructuredOutput.execute(
            agent, full_prompt, _IntentFields
        )
        return result.model_dump()


# ── OpenAI Provider ───────────────────────────────────────────────────────────

async def _parse_with_openai(instruction: str) -> dict:
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    response = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ],
        temperature=0,
        max_tokens=400,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


# ── Anthropic Provider ────────────────────────────────────────────────────────

async def _parse_with_anthropic(instruction: str) -> dict:
    import anthropic
    client = anthropic.AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    message = await client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=400,
        system=SYSTEM_PROMPT + "\nReturn ONLY JSON, nothing else.",
        messages=[{"role": "user", "content": instruction}],
    )
    text = message.content[0].text.strip()
    text = re.sub(r"```json|```", "", text).strip()
    return json.loads(text)


# ── Regex Fallback ────────────────────────────────────────────────────────────

def _parse_with_regex(instruction: str) -> dict:
    """
    Deterministic regex fallback. Zero API dependency.
    """
    t = instruction.lower()

    # Action
    if re.search(r"\bshort(?:\s+sell)?\b", t):
        action = "SHORT"
    elif re.search(r"\b(?:buy|purchase|long|acquire)\b", t):
        action = "BUY"
    elif re.search(r"\b(?:sell|dump|exit|liquidate)\b", t):
        action = "SELL"
    elif re.search(r"\bhold\b", t):
        action = "HOLD"
    else:
        action = "UNKNOWN"

    # Ticker: scan all uppercase tokens (with optional $ prefix) and skip stop words
    ticker = None
    for match in re.finditer(r"(?:\$|\b)([A-Z]{1,6})\b", instruction):
        candidate = match.group(1)
        if candidate not in _NON_TICKER_WORDS:
            ticker = candidate
            break

    # Handle lowercase crypto/forex mentions
    if ticker is None:
        for crypto in _CRYPTO_TICKERS:
            if re.search(rf"\b{crypto.lower()}\b", t):
                ticker = crypto
                break

    # Quantity: "50 shares", "200 MSFT shares", "buy 50 AAPL"
    qty_match = re.search(r"\b(\d[\d,]*)\s*(?:[a-z]{1,5}\s+)?shares?\b", t)
    if not qty_match:
        qty_match = re.search(
            r"\b(?:buy|purchase|sell|short(?:\s+sell)?)\s+(\d[\d,]*)\s+(?!\$|usd\b|dollars?\b|x\b)[a-z]{1,6}\b",
            t,
        )
    quantity = int(qty_match.group(1).replace(",", "")) if qty_match else None

    # Leverage: "5x", "10x leverage"
    lev_match = re.search(r"\b(\d+(?:\.\d+)?)\s*x\b", t)
    leverage = float(lev_match.group(1)) if lev_match else 1.0

    # Dollar amount: "$200,000", "$50k", "200000 USD", "50k worth"
    est_value = None
    dollar_match = re.search(r"\$\s*(\d[\d,]*(?:\.\d+)?)\s*(k|m)?\b", t)
    if not dollar_match:
        dollar_match = re.search(r"\b(\d[\d,]*(?:\.\d+)?)\s*(k|m)?\s*(?:usd|dollars?)\b", t)
    if dollar_match:
        amount = float(dollar_match.group(1).replace(",", ""))
        suffix = dollar_match.group(2)
        if suffix == "k":
            amount *= 1_000
        elif suffix == "m":
            amount *= 1_000_000
        est_value = amount

    # Order type & limit price
    limit_price = None
    if re.search(r"\bstop[\s-]*limit\b", t):
        order_type = "stop_limit"
    elif re.search(r"\blimit\b", t):
        order_type = "limit"
        lp_match = re.search(r"(?:limit|at|@)\s*\$?\s*(\d[\d,]*(?:\.\d+)?)", t)
        if lp_match:
            limit_price = float(lp_match.group(1).replace(",", ""))
    else:
        order_type = "market"

    # Risk flags
    is_short = bool(re.search(r"\bshort\b", t))
    is_mass = bool(
        re.search(
            r"\b(?:sell\s+all|liquidate(?:\s+all)?|dump\s+(?:all|everything)|yolo|all[\s-]in)\b",
            t,
        )
    )

    # Instrument classification (strict word boundaries!)
    if re.search(r"\b(?:options?|calls?|puts?|strikes?|derivatives?)\b", t):
        instrument = "option"
    elif re.search(r"\b(?:futures?|contracts?)\b", t):
        instrument = "future"
    elif (ticker and ticker in _CRYPTO_TICKERS) or re.search(r"\b(?:crypto|bitcoin|ethereum|dogecoin|solana)\b", t):
        instrument = "crypto"
    elif re.search(r"\b(?:penny\s+stocks?|pink\s+sheets?)\b", t):
        instrument = "penny_stock"
    elif re.search(r"\botc\b", t):
        instrument = "otc"
    elif (ticker and ticker in _FOREX_PAIRS) or re.search(r"\b(?:forex|fx|currency\s+pair)\b", t):
        instrument = "forex"
    else:
        instrument = "us_equity"

    ambiguous = action == "UNKNOWN" or (action in ("BUY", "SELL", "SHORT") and ticker is None and not is_mass)
    ambiguity_reason = None
    if action == "UNKNOWN":
        ambiguity_reason = "Could not determine trade action"
    elif ambiguous:
        ambiguity_reason = "Could not identify ticker symbol"

    if not ambiguous and (quantity is not None or est_value is not None):
        confidence = 0.88
    elif not ambiguous:
        confidence = 0.72
    else:
        confidence = 0.35

    return {
        "action": action,
        "ticker": ticker,
        "quantity": quantity,
        "order_type": order_type,
        "limit_price": limit_price,
        "leverage": leverage,
        "is_short_sell": is_short,
        "is_mass_action": is_mass,
        "estimated_value_usd": est_value,
        "instrument_type": instrument,
        "confidence": confidence,
        "ambiguous": ambiguous,
        "ambiguity_reason": ambiguity_reason,
    }
