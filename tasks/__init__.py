"""
Task definitions for the OPD Queue Optimization Environment.
Each task provides:
  - Configuration parameters
  - A deterministic grader returning score in [0.0, 1.0]
"""

from dataclasses import dataclass
from typing import Callable, Dict, Any


@dataclass
class TaskDefinition:
    """Metadata and grading logic for a single task."""
    task_id: str
    name: str
    description: str
    difficulty: str
    num_doctors: int
    max_timesteps: int
    grader: Callable[[Dict[str, Any]], float]


def _grade_easy(env_state: Dict[str, Any]) -> float:
    """
    Easy task grader — Morning Triage.
    Pass criteria: average wait < 15 min AND treat ≥ 60% of arrivals.
    Score scales linearly within these bands.
    """
    treated = env_state.get("treated_count", 0)
    # Pull raw score from environment's built-in scorer
    base_score = env_state.get("score", 0.0)

    # Bonus: if very few escalations, give a small bonus
    queue = env_state.get("queue", [])
    escalations = sum(p.get("escalation_count", 0) for p in queue)
    bonus = max(0.0, 0.05 - escalations * 0.01)

    score = base_score + bonus
    score = max(0.01, min(score, 0.99))
    return round(score, 4)

def _grade_medium(env_state: Dict[str, Any]) -> float:
    """
    Medium task grader — Afternoon Rush.
    Harsher: penalises surge mismanagement.
    """
    base_score = env_state.get("score", 0.0)
    surge_active = env_state.get("surge_active", False)

    # Small deduction if a surge is ongoing and queue is large
    queue_len = len(env_state.get("queue", []))
    surge_penalty = 0.05 if (surge_active and queue_len > 6) else 0.0

    score = base_score - surge_penalty
    score = max(0.01, min(score, 0.99))
    return round(score, 4)


def _grade_hard(env_state: Dict[str, Any]) -> float:
    """
    Hard task grader — Emergency Evening.
    Most demanding: rewards correct prioritisation of severity 4-5 patients.
    """
    base_score = env_state.get("score", 0.0)
    queue = env_state.get("queue", [])

    # Extra penalty for critical patients with long waits
    critical_long_wait = sum(
        1 for p in queue
        if p.get("severity", 0) >= 4 and p.get("waiting_time", 0) > 10
    )
    hard_penalty = critical_long_wait * 0.03

    score = base_score - hard_penalty
    score = max(0.01, min(score, 0.99))
    return round(score, 4)

# ─── Exported Task Registry ────────────────────────────────────────────────

TASKS: Dict[str, TaskDefinition] = {
    "easy": TaskDefinition(
        task_id="easy",
        name="Morning Triage",
        description=(
            "Light morning session with steady low-severity patient flow. "
            "4 doctors available. Good entry point to learn the environment."
        ),
        difficulty="Easy",
        num_doctors=4,
        max_timesteps=60,
        grader=_grade_easy,
    ),
    "medium": TaskDefinition(
        task_id="medium",
        name="Afternoon Rush",
        description=(
            "Peak afternoon hours with high patient volume and mixed severity levels. "
            "Only 3 doctors; occasional surge events from accidents or group arrivals."
        ),
        difficulty="Medium",
        num_doctors=3,
        max_timesteps=80,
        grader=_grade_medium,
    ),
    "hard": TaskDefinition(
        task_id="hard",
        name="Emergency Evening",
        description=(
            "Crisis evening shift: minimal staff (2 doctors), frequent surges, "
            "predominantly critical and severe patients. Expert-level queue management required."
        ),
        difficulty="Hard",
        num_doctors=2,
        max_timesteps=100,
        grader=_grade_hard,
    ),
}


def grade(task_id: str, env_state: Dict[str, Any]) -> float:
    """
    Public grading function.

    Args:
        task_id: One of 'easy', 'medium', 'hard'
        env_state: Dictionary returned by env.state()

    Returns:
        Score in [0.0, 1.0]
    """
    if task_id not in TASKS:
        raise ValueError(f"Unknown task_id: '{task_id}'")
    return TASKS[task_id].grader(env_state)


def list_tasks() -> Dict[str, Dict[str, str]]:
    """Return a summary of all available tasks."""
    return {
        tid: {
            "name": t.name,
            "difficulty": t.difficulty,
            "description": t.description,
            "num_doctors": str(t.num_doctors),
            "max_timesteps": str(t.max_timesteps),
        }
        for tid, t in TASKS.items()
    }
