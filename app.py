import os
import sys
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from envs.opd_env import OPDQueueEnv
from envs.opd_env.models import Action
from tasks import grade, list_tasks

# ---------------- APP SETUP ----------------

app = FastAPI(
    title="OPD Queue Optimization Environment",
    description="OpenEnv-compliant Healthcare OPD simulation",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_env: Optional[OPDQueueEnv] = None


def get_env() -> OPDQueueEnv:
    global _env
    if _env is None:
        _env = OPDQueueEnv(seed=42)
    return _env


# ---------------- ROOT ----------------

@app.get("/", response_class=HTMLResponse)
async def root():
    tasks_html = "".join(
        f"<li><b>{tid}</b>: {info['name']} ({info['difficulty']})</li>"
        for tid, info in list_tasks().items()
    )
    return f"""
    <html>
    <body>
        <h1>🏥 OPD Queue Optimization Environment</h1>
        <ul>{tasks_html}</ul>
    </body>
    </html>
    """


# ---------------- RESET (FIXED) ----------------

@app.post("/reset")
async def reset():
    """
    OpenEnv-compliant reset endpoint.
    MUST accept empty request body.
    """
    env = get_env()
    obs = env.reset()

    return {
        "observation": obs.dict(),
        "reward": 0.0,
        "done": False,
        "info": {}
    }


# ---------------- STEP ----------------

@app.post("/step")
async def step(request: Dict[str, Any]):
    env = get_env()

    action = Action(**request)

    obs, reward, done, info = env.step(action)

    return {
        "observation": obs.dict(),
        "reward": round(reward, 6),
        "done": done,
        "info": info
    }


# ---------------- STATE ----------------

@app.get("/state")
async def state():
    env = get_env()
    return env.state()


# ---------------- SCORE ----------------

@app.post("/score")
async def score():
    env = get_env()
    current_state = env.state()

    task_id = current_state.get("task_id", "easy")
    graded = grade(task_id, current_state)

    return {
        "task_id": task_id,
        "graded_score": graded,
        "env_score": current_state.get("score", 0.0),
    }


# ---------------- TASKS ----------------

@app.get("/tasks")
async def tasks():
    return list_tasks()


# ---------------- ENTRY ----------------

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("app:app", host="0.0.0.0", port=port)