"""
server/app.py — SelfEvo OpenEnv Server

This is the required server entrypoint for OpenEnv multi-mode deployment.
Exposes the standard OpenEnv REST endpoints:
  POST /reset    — start a new episode
  POST /step     — apply one action
  GET  /state    — read current state
  GET  /health   — liveness probe
  GET  /tasks    — list available tasks
"""

import sys
import os

# Ensure the project root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import logging
from typing import Any, Dict, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from env.environment import SelfImprovingAgentEnv
from env.tasks import ALL_TASKS, TASK_REGISTRY
from env.actions import parse_action

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Session store ─────────────────────────────────────────────────────────────
_sessions: Dict[str, SelfImprovingAgentEnv] = {}

# ── Request models ────────────────────────────────────────────────────────────
class ResetRequest(BaseModel):
    task_id: Optional[str] = None
    seed: int = 42
    session_id: str = "default"


class StepRequest(BaseModel):
    action_type: str
    # MODIFY_STRATEGY
    prompt_style: Optional[str] = None
    reasoning_depth: Optional[int] = None
    tool_policy: Optional[str] = None
    # USE_TOOL
    tool_name: Optional[str] = None
    tool_input: Optional[str] = None
    # SUBMIT_ANSWER
    answer: Optional[str] = None
    session_id: str = "default"


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="SelfEvo OpenEnv Server",
    description="Self-Improving Agent Environment — OpenEnv REST protocol",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    """Liveness probe."""
    return {"status": "ok", "service": "SelfEvo"}


@app.post("/reset")
def openenv_reset(req: ResetRequest = None):
    """POST /reset — start a new episode, return initial state."""
    if req is None:
        req = ResetRequest()
    try:
        env   = SelfImprovingAgentEnv(seed=req.seed, task_id=req.task_id)
        state = env.reset(task_id=req.task_id)
        _sessions[req.session_id] = env
        logger.info("POST /reset  session=%s task=%s", req.session_id, state.task_id)
        return JSONResponse(content=state.to_dict(), status_code=200)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Error in /reset")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/step")
def openenv_step(req: StepRequest):
    """POST /step — apply one action, return (state, reward, done, info)."""
    env = _sessions.get(req.session_id)
    if env is None:
        raise HTTPException(400, f"No session '{req.session_id}'. Call POST /reset first.")

    d: Dict[str, Any] = {"action_type": req.action_type}
    if req.action_type == "MODIFY_STRATEGY":
        d.update({
            "prompt_style": req.prompt_style,
            "reasoning_depth": req.reasoning_depth,
            "tool_policy": req.tool_policy,
        })
    elif req.action_type == "USE_TOOL":
        d.update({"tool_name": req.tool_name or "", "tool_input": req.tool_input or ""})
    elif req.action_type == "SUBMIT_ANSWER":
        d["answer"] = req.answer or ""
    else:
        raise HTTPException(400, f"Unknown action_type: {req.action_type}")

    try:
        action = parse_action(d)
        state, reward, done, info = env.step(action)
        return JSONResponse({
            "state": state.to_dict(),
            "reward": round(reward, 6),
            "done": done,
            "info": info,
        })
    except (ValueError, RuntimeError) as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.exception("Error in /step")
        raise HTTPException(500, str(e))


@app.get("/state")
def openenv_state(session_id: str = "default"):
    """GET /state — return the current environment state."""
    env = _sessions.get(session_id)
    if env is None:
        raise HTTPException(400, f"No session '{session_id}'. Call POST /reset first.")
    return JSONResponse(env.state().to_dict())


@app.get("/tasks")
def list_tasks():
    """GET /tasks — list all available task IDs."""
    return [
        {
            "task_id": t.task_id,
            "task_type": t.task_type.value,
            "difficulty": t.difficulty.value,
            "budget": t.budget,
            "description": t.description[:120],
        }
        for t in ALL_TASKS
    ]


def main():
    """Entry point used by [project.scripts] server = 'server.app:main'"""
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("server.app:app", host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()
