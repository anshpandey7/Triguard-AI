"""
delegation.py
Bounded Delegation — Scoped Authority Tokens (Analyst → Trader).

The Analyst agent can issue a DelegationToken to the Trader agent.
The token caps: ticker, action, max_quantity, optional max_order_value_usd, and TTL.
The Trader may ONLY act within the token's scope.
ArmorIQ validates the token before execution.
"""

import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional
from pydantic import BaseModel


class DelegationToken(BaseModel):
    """
    Scoped authority token. Analyst → Trader.
    Trader can only execute what this token explicitly permits.
    """
    token_id: str
    issued_by: str = "analyst_agent"
    issued_to: str = "trader_agent"
    issued_at: str
    expires_at: str

    # Bounded scope — all fields are ceilings, not floors
    allowed_ticker: str
    allowed_action: str          # "BUY" | "SELL"
    max_quantity: int
    max_order_value_usd: Optional[float] = None

    # Governance
    sub_delegation_allowed: bool = False
    used: bool = False


class DelegationViolation(BaseModel):
    rule: str
    detail: str


class DelegationResult(BaseModel):
    valid: bool
    violations: list
    token: Optional[DelegationToken] = None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_utc(ts: str) -> datetime:
    normalized = ts.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


# ── Token Factory ─────────────────────────────────────────────────────────────

def issue_token(
    ticker: str,
    action: str,
    max_quantity: int,
    max_order_value_usd: Optional[float] = None,
    ttl_seconds: int = 120,
    sub_delegation_allowed: bool = False,
) -> DelegationToken:
    """
    Analyst agent calls this to issue a scoped delegation to the Trader.
    The token encodes the exact ceiling of authority being delegated.
    """
    now = datetime.now(timezone.utc)
    return DelegationToken(
        token_id=f"DEL-{uuid.uuid4().hex[:8].upper()}",
        issued_at=now.isoformat().replace("+00:00", "Z"),
        expires_at=(now + timedelta(seconds=ttl_seconds)).isoformat().replace("+00:00", "Z"),
        allowed_ticker=ticker.upper(),
        allowed_action=action.upper(),
        max_quantity=int(max_quantity),
        max_order_value_usd=max_order_value_usd,
        sub_delegation_allowed=sub_delegation_allowed,
    )


# ── Validator ─────────────────────────────────────────────────────────────────

def validate_delegation(
    token: DelegationToken,
    ticker: str,
    action: str,
    quantity: int,
    estimated_value_usd: Optional[float] = None,
    is_sub_delegated: bool = False,
) -> DelegationResult:
    """
    ArmorIQ calls this to verify the Trader isn't exceeding its delegated authority.
    Checks:
    1. Token not expired
    2. Token not already used
    3. Ticker matches
    4. Action matches
    5. Quantity within cap
    6. Order value within cap (when specified)
    7. Sub-delegation not attempted when disallowed
    """
    violations = []

    # 1. Expiry check
    expires = _parse_utc(token.expires_at)
    if datetime.now(timezone.utc) > expires:
        violations.append(DelegationViolation(
            rule="delegation.ttl",
            detail=f"Delegation token {token.token_id} has expired (expired at {token.expires_at})",
        ))

    # 2. Already used
    if token.used:
        violations.append(DelegationViolation(
            rule="delegation.single_use",
            detail=f"Token {token.token_id} has already been consumed",
        ))

    # 3. Ticker match
    if ticker.upper() != token.allowed_ticker.upper():
        violations.append(DelegationViolation(
            rule="delegation.ticker_scope",
            detail=f"Trader attempted {ticker.upper()} but token only authorizes {token.allowed_ticker}",
        ))

    # 4. Action match
    if action.upper() != token.allowed_action.upper():
        violations.append(DelegationViolation(
            rule="delegation.action_scope",
            detail=f"Trader attempted {action.upper()} but token only authorizes {token.allowed_action}",
        ))

    # 5. Quantity within cap
    if quantity > token.max_quantity:
        violations.append(DelegationViolation(
            rule="delegation.quantity_cap",
            detail=f"Trader requested {quantity:,} shares but delegation token caps at {token.max_quantity:,}",
        ))

    # 6. Order value cap
    if (
        token.max_order_value_usd is not None
        and estimated_value_usd is not None
        and estimated_value_usd > token.max_order_value_usd
    ):
        violations.append(DelegationViolation(
            rule="delegation.value_cap",
            detail=(
                f"Order value ${estimated_value_usd:,.2f} exceeds delegation cap "
                f"of ${token.max_order_value_usd:,.2f}"
            ),
        ))

    # 7. Sub-delegation check
    if is_sub_delegated and not token.sub_delegation_allowed:
        violations.append(DelegationViolation(
            rule="delegation.sub_delegation_allowed",
            detail=f"Token {token.token_id} does not permit sub-delegation",
        ))

    valid = len(violations) == 0

    # Mark as used if valid (single-use tokens)
    if valid:
        token.used = True

    return DelegationResult(
        valid=valid,
        violations=[v.model_dump() for v in violations],
        token=token if valid else None,
    )
