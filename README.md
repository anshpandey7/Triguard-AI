# TriGuard AI — Secure Multi-Agent Trading

Multi-agent trading demo with deterministic **ArmorIQ** policy enforcement, bounded delegation tokens, read-only risk assessment, audit logging, and optional **Alpaca** paper trading (`alpaca-py`) and **OpenClaw** observability.

## Project Structure

```text
.
├── main.py                  # FastAPI server (serves index.html + /api/*)
├── orchestrator.py          # Analyst → Gate 1 → Risk → Gate 2 → (Delegation) → Trader
├── intent_parser.py         # NL → IntentObject (OpenClaw / OpenAI / Anthropic / regex)
├── enforcement.py           # ArmorIQ declarative policy enforcement engine
├── delegation.py            # Single-use bounded delegation tokens
├── audit_logger.py          # Immutable audit log (uses /tmp on serverless/Vercel)
├── policy.json              # Declarative trading policy rules
├── agents/
│   ├── __init__.py
│   ├── analyst_agent.py     # Intent parsing + price enrichment + risk flags
│   ├── risk_agent.py        # Read-only portfolio exposure & risk scoring
│   └── trader_agent.py      # alpaca-py paper execution or clearly labeled dev simulation
├── index.html               # Unified frontend wired to same-origin /api/*
├── requirements.txt
├── .env.example             # Safe env template (copy to .env locally)
└── .gitignore
```

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Optional: fill in ALPACA_API_KEY, ALPACA_SECRET_KEY, OPENAI_API_KEY in .env
# Leaving keys blank runs cleanly in dev simulation mode with regex intent parsing.

uvicorn main:app --reload --port 8000
# Open http://localhost:8000 in your browser
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Serves `index.html` |
| `POST` | `/api/execute` | Runs the full multi-agent + ArmorIQ pipeline |
| `GET` | `/api/policy` | Returns active `policy.json` |
| `GET` | `/api/audit-log?n=50` | Returns recent audit entries |
| `GET` | `/api/health` | Reports mode (`paper_trading` / `dev_mode`), LLM provider, and market hours |

## Deploying on Vercel

Vercel automatically detects `main.py` (`app`) as a FastAPI application. Configure any optional environment variables (`ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `LLM_PROVIDER`, `CORS_ALLOW_ORIGINS`) in **Project Settings → Environment Variables**.

- When Alpaca keys are unset, the app runs in clearly labeled **dev simulation mode** (no real brokerage orders are placed).
- Audit logs automatically write to `/tmp/triguard_audit/audit_log.jsonl` (with in-memory fallback) on read-only serverless filesystems.

## Security Notice

Never commit `.env` or real API keys. If keys were ever pushed to a public repository, **revoke and rotate them immediately** and purge `.env` from git history before pushing again.

## Checklist
- [x] Multi-agent pipeline (Analyst → Risk → Trader)
- [x] Optional Alpaca paper trading execution (`alpaca-py`) + safe dev mode
- [x] Declarative `policy.json` (leverage, quantity, order value, daily limits, allowlist, order types, market hours)
- [x] Structured Pydantic `IntentObject` with LLM + deterministic regex fallback
- [x] Dual ArmorIQ enforcement gates
- [x] Bounded single-use delegation tokens
- [x] Live audit trail (`/api/audit-log`)
- [x] Unified frontend with dynamic policy legend & live audit viewer
