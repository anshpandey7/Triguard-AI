"""
main.py
FastAPI backend server for TriGuard AI.
Serves both the web UI (index.html) and the API:
  GET  /                — serves the TriGuard AI web interface
  POST /api/execute     — runs the full agent + ArmorIQ pipeline
  GET  /api/audit-log   — returns recent audit entries
  GET  /api/policy      — returns declarative policy.json
  GET  /api/health      — health & mode check
"""

import json
import os
import pathlib
import sys
from typing import List, Optional

sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from audit_logger import audit_logger
from enforcement import is_us_market_open
from orchestrator import Orchestrator, _OC_AVAILABLE

BASE_DIR = pathlib.Path(__file__).parent

app = FastAPI(title="TriGuard AI", version="1.1.0")

# Configure CORS via CORS_ALLOW_ORIGINS env var (comma-separated)
_raw_origins = os.getenv(
    "CORS_ALLOW_ORIGINS",
    "http://localhost:8000,http://127.0.0.1:8000,http://localhost:3000,https://triguard-ai-eta.vercel.app",
)
_allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# Single orchestrator instance
orchestrator = Orchestrator()


# ── Request / Response Models ─────────────────────────────────────────────────

class ExecuteRequest(BaseModel):
    instruction: str
    use_delegation: bool = False


class ExecuteResponse(BaseModel):
    session_id: str
    allowed: bool
    steps: List[dict]
    order_id: Optional[str] = None
    final_status: str
    mode: str = "dev_mode"
    violations: Optional[List[dict]] = None
    oc_cost_summary: Optional[str] = None


# ── Frontend Route ────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the unified TriGuard AI web interface."""
    index_path = BASE_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>TriGuard AI</h1><p>index.html not found.</p>", status_code=404)
    return FileResponse(index_path, media_type="text/html")


# ── API Routes ────────────────────────────────────────────────────────────────

@app.post("/api/execute", response_model=ExecuteResponse)
async def execute(request: ExecuteRequest):
    """
    Runs the full Analyst → ArmorIQ Gate 1 → Risk → ArmorIQ Gate 2 → (Delegation) → Trader pipeline.
    """
    instruction = request.instruction.strip()
    if not instruction:
        raise HTTPException(status_code=400, detail="Instruction cannot be empty")
    if len(instruction) > 500:
        raise HTTPException(status_code=400, detail="Instruction must be 500 characters or fewer")

    result = await orchestrator.run(
        instruction=instruction,
        use_delegation=request.use_delegation,
    )

    return ExecuteResponse(
        session_id=result.session_id,
        allowed=result.allowed,
        steps=[s.model_dump() for s in result.steps],
        order_id=result.order_id,
        final_status=result.final_status,
        mode=result.mode,
        violations=result.violations,
        oc_cost_summary=result.oc_cost_summary,
    )


@app.get("/api/audit-log")
async def get_audit_log(n: int = Query(default=50, ge=1, le=200)):
    """Return the most recent n audit log entries."""
    return {"entries": audit_logger.get_recent_entries(n)}


@app.get("/api/health")
async def health():
    """Health check — reports Alpaca connection, LLM provider, and market hours."""
    alpaca_ok = orchestrator.alpaca is not None
    market_open, market_detail = is_us_market_open(orchestrator.armoriq.policy)
    return {
        "status": "ok",
        "alpaca_connected": alpaca_ok,
        "mode": orchestrator.mode,
        "llm_provider": os.getenv("LLM_PROVIDER", "openai").lower(),
        "openclaw_installed": _OC_AVAILABLE,
        "market_open": market_open,
        "market_status": market_detail,
    }


@app.get("/api/policy")
async def get_policy():
    """Return the active declarative policy model."""
    policy_path = BASE_DIR / "policy.json"
    with open(policy_path, encoding="utf-8") as f:
        return json.load(f)


# ── Local Dev Runner ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
