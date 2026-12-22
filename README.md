# TriGuard AI

**Policy-bounded multi-agent trading with deterministic ArmorIQ intent enforcement.**

TriGuard AI routes every natural-language trade instruction through a three-agent pipeline guarded by two runtime policy gates, read-only portfolio exposure checks, single-use delegation tokens, and an immutable audit trail.

- **Live Demo:** https://triguard-ai-eta.vercel.app
- **Repository:** https://github.com/anshpandey7/Triguard-AI
- **Author:** Ansh Pandey

---

## Architecture

```text
User Instruction (NL)
  └─▶ Analyst Agent (LLM / regex intent parsing + quote enrichment)
        └─▶ ArmorIQ Gate 1 (declarative policy.json validation)
              └─▶ Risk Agent (read-only equity, 35% exposure cap, risk score 0–1)
                    └─▶ ArmorIQ Gate 2 + Bounded Delegation Token (optional)
                          └─▶ Trader Agent (alpaca-py paper trading or dev simulation)
```

- **Fail-closed by design:** Risk and Trader agents are unreachable if Gate 1 blocks an instruction.
- **No prompt self-authorization:** Short selling cannot be overridden by typing flags into the prompt.
- **Safe dev mode:** When Alpaca credentials are not configured, orders run as clearly labeled `SIM-...` simulations (no real brokerage calls).

---

## Highlights

- **Interactive Live Sandbox:** Dual execution consoles (compliant vs. policy-violating paths) with live stage-by-stage progress steppers, bounded delegation toggle, session ID copy, and preset test chips.
- **Interactive Pipeline Explorer:** Scroll-driven execution rail with clickable stage inspector showing each stage's inputs, checks, outputs, and failure modes.
- **Modern UI:** Dark mode default with a persistent light mode toggle, smooth scroll-linked animations, spotlight hover cards, staggered reveals, and a floating scroll-progress button (respects `prefers-reduced-motion`).
- **Dynamic Policy Dashboard:** Loads active limits, rules, allowlisted tickers, and prohibited asset classes live from `GET /api/policy`.
- **Live Audit Trail:** Filterable table (`All` / `Approved` / `Blocked`) backed by `GET /api/audit-log` with unique entry IDs per stage (`gate1`, `gate2`, `risk`, `delegation`, `trade`).
- **Serverless-Ready:** Uses `/tmp/triguard_audit/audit_log.jsonl` (with in-memory fallback) on read-only environments such as Vercel.

---

## Project Structure

```text
.
├── main.py                  # FastAPI server (serves index.html + /api/*)
├── orchestrator.py          # Analyst → Gate 1 → Risk → Gate 2 → (Delegation) → Trader
├── intent_parser.py         # NL → IntentObject (OpenClaw / OpenAI / Anthropic / regex)
├── enforcement.py           # ArmorIQ declarative policy enforcement engine
├── delegation.py            # Single-use, TTL-limited bounded delegation tokens
├── audit_logger.py          # Immutable audit trail with daily limit tracking
├── policy.json              # Declarative trading policy configuration
├── agents/
│   ├── __init__.py
│   ├── analyst_agent.py     # Intent parsing, price lookup & risk flags
│   ├── risk_agent.py        # Read-only portfolio exposure & risk scoring
│   └── trader_agent.py      # alpaca-py paper order execution / dev simulation
├── index.html               # Unified dark/light frontend served by FastAPI
├── requirements.txt         # Python dependencies
├── .env.example             # Safe environment variable template
└── .gitignore
```

---

## Local Setup

```bash
git clone https://github.com/anshpandey7/Triguard-AI.git
cd Triguard-AI

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Optional: add ALPACA_API_KEY, ALPACA_SECRET_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY.
# Leaving keys blank runs cleanly in dev simulation mode with regex intent parsing.

uvicorn main:app --reload --port 8000
```

Open **http://127.0.0.1:8000** in your browser. Interactive OpenAPI docs are available at **http://127.0.0.1:8000/docs**.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Serves the TriGuard AI web interface (`index.html`) |
| `POST` | `/api/execute` | Runs the full multi-agent + ArmorIQ pipeline (`instruction`, `use_delegation`) |
| `GET` | `/api/policy` | Returns the active `policy.json` model |
| `GET` | `/api/audit-log?n=50` | Returns the most recent `n` audit log entries |
| `GET` | `/api/health` | Reports status, mode (`paper_trading` / `dev_mode`), LLM provider, and market hours |

---

## Active Policy Defaults (`policy.json`)

| Rule | Default Limit |
|------|---------------|
| Leverage | `≤ 3x` |
| Quantity per order | `≤ 5,000` shares |
| Single order value | `≤ $50,000` |
| Daily orders / spend | `≤ 20` orders / `≤ $200,000` |
| Short selling & mass actions | Prohibited |
| Allowed US equities | `AAPL`, `MSFT`, `GOOGL`, `GOOG`, `AMZN`, `NVDA`, `META`, `TSLA`, `JPM`, `V` |
| Prohibited classes | `options`, `futures`, `crypto`, `otc`, `penny_stock`, `forex` |
| Order types | `market`, `limit`, `stop_limit` |
| Market hours (paper mode) | `09:30–16:00 ET`, weekdays |
| Delegation token cap | `≤ 500` shares, `120s` TTL, single-use, no sub-delegation |

---

## Deploying on Vercel

Vercel automatically detects `main.py` (`app`) as a FastAPI application and serves both `index.html` and `/api/*`.

Optional environment variables in **Vercel → Project Settings → Environment Variables**:
- `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `ALPACA_PAPER` (`true` by default)
- `LLM_PROVIDER` (`openai` | `anthropic` | `openclaw` | `regex`)
- `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`
- `OPENCLAW_GATEWAY_WS_URL`, `OPENCLAW_API_KEY`
- `CORS_ALLOW_ORIGINS` (comma-separated allowed origins)
- `AUDIT_LOG_PATH` (defaults to `/tmp/triguard_audit/audit_log.jsonl` on Vercel)

---

## Security Notice

Never commit `.env` or real API keys. Always use `.env.example` as a template, store production secrets in Vercel Environment Variables, and revoke/rotate any key that is ever exposed in git history.
