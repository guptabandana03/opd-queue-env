"""
app.py
======
FastAPI server exposing the OPD Queue Optimization Environment via REST API.
Required endpoints:
  POST /reset  → resets environment, returns initial observation
  POST /step   → steps environment with action, returns (obs, reward, done, info)

Additional endpoints:
  GET  /       → health check + task list
  GET  /state  → current environment state snapshot
  POST /score  → compute graded score for current state

Run locally:
  uvicorn app:app --host 0.0.0.0 --port 7860 --reload

HuggingFace Spaces will auto-expose port 7860.
"""

import os
import sys
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from envs.opd_env import OPDQueueEnv
from envs.opd_env.models import Action, Observation
from tasks import grade, list_tasks

# ─────────────────────────── App Setup ────────────────────────────────────────

app = FastAPI(
    title="OPD Queue Optimization Environment",
    description=(
        "OpenEnv-compliant REST API for the Healthcare OPD Queue Optimization System. "
        "Simulate hospital outpatient department management with dynamic patient arrivals, "
        "doctor fatigue, emergency escalation, and surge events."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global environment instance (single-user for demo; use sessions for multi-user)
_env: Optional[OPDQueueEnv] = None


def get_env() -> OPDQueueEnv:
    global _env
    if _env is None:
        _env = OPDQueueEnv(seed=42)
    return _env


# ─────────────────────────── Request / Response Models ────────────────────────

class ResetRequest(BaseModel):
    task_id: str = "easy"
    seed: Optional[int] = 42

    class Config:
        json_schema_extra = {"example": {"task_id": "medium", "seed": 42}}


class StepRequest(BaseModel):
    patient_id: Optional[str] = None
    doctor_id: Optional[str] = None
    priority_override: bool = False

    class Config:
        json_schema_extra = {
            "example": {"patient_id": "P0003", "doctor_id": "D01", "priority_override": False}
        }


class StepResponse(BaseModel):
    observation: Dict[str, Any]
    reward: float
    done: bool
    info: Dict[str, Any]


# ─────────────────────────── Endpoints ────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, tags=["health"])
async def root():
    """Health check and interactive dashboard."""
    tasks_html = "".join(
        f"<li><b>{tid}</b>: {info['name']} ({info['difficulty']}) — {info['description']}</li>"
        for tid, info in list_tasks().items()
    )
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>OPD Queue Optimization Environment</title>
        <style>
            body {{ font-family: 'Segoe UI', sans-serif; max-width: 800px; margin: 40px auto;
                    background: #0f172a; color: #e2e8f0; padding: 20px; }}
            h1 {{ color: #38bdf8; }} h2 {{ color: #7dd3fc; }}
            a {{ color: #38bdf8; }} ul {{ line-height: 1.8; }}
            .badge {{ background: #1e3a5f; padding: 2px 8px; border-radius: 4px;
                      font-size: 0.85em; color: #93c5fd; }}
        </style>
    </head>
    <body>
        <h1>🏥 OPD Queue Optimization Environment</h1>
        <p>OpenEnv-compliant hospital simulation API. <span class="badge">v1.0.0</span></p>
        <h2>Available Tasks</h2>
        <ul>{tasks_html}</ul>
        <h2>API Endpoints</h2>
        <ul>
            <li><a href="/docs">Interactive API Docs (Swagger UI)</a></li>
            <li><code>POST /reset</code> — Start a new episode</li>
            <li><code>POST /step</code> — Take an action</li>
            <li><code>GET /state</code> — View current environment state</li>
            <li><code>POST /score</code> — Get graded score</li>
        </ul>
    </body>
    </html>
    """


@app.post("/reset", response_model=Dict[str, Any], tags=["openenv"])
async def reset(request: ResetRequest):
    """
    Reset the environment for a new episode.

    Args:
        task_id: 'easy', 'medium', or 'hard'
        seed: Random seed for reproducibility

    Returns:
        Initial observation as JSON
    """
    valid_tasks = ["easy", "medium", "hard"]
    if request.task_id not in valid_tasks:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid task_id '{request.task_id}'. Must be one of: {valid_tasks}",
        )
    env = get_env()
    obs = env.reset(task_id=request.task_id, seed=request.seed)
    return obs.dict()


@app.post("/step", response_model=StepResponse, tags=["openenv"])
async def step(request: StepRequest):
    """
    Take one step in the environment.

    Args:
        patient_id: Patient to assign (null = idle)
        doctor_id:  Doctor to assign (null = auto-pick)
        priority_override: Emergency escalation flag

    Returns:
        observation, reward, done, info
    """
    env = get_env()
    action = Action(
        patient_id=request.patient_id,
        doctor_id=request.doctor_id,
        priority_override=request.priority_override,
    )
    obs, reward, done, info = env.step(action)
    return StepResponse(
        observation=obs.dict(),
        reward=round(reward, 6),
        done=done,
        info=info,
    )


@app.get("/state", response_model=Dict[str, Any], tags=["debug"])
async def state():
    """Return full serialised environment state."""
    env = get_env()
    return env.state()


@app.post("/score", tags=["grading"])
async def score():
    """
    Compute the deterministic graded score for the current episode.
    Returns a float in [0.0, 1.0].
    """
    env = get_env()
    current_state = env.state()
    task_id = current_state.get("task_id", "easy")
    graded = grade(task_id, current_state)
    return {
        "task_id": task_id,
        "graded_score": graded,
        "env_score": current_state.get("score", 0.0),
        "treated_count": current_state.get("treated_count", 0),
        "cumulative_reward": current_state.get("cumulative_reward", 0.0),
    }


@app.get("/tasks", tags=["info"])
async def tasks():
    """List all available tasks."""
    return list_tasks()


# ─────────────────────────── Entry Point ─────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
