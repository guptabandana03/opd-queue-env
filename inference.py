"""
inference.py
============
Mandatory inference script for OpenEnv hackathon submission.
Uses OpenAI client to drive the OPD Queue Optimization Environment.

Stdout format (EXACT):
  [START] <description>
  [STEP]  <step info>
  ...
  [END]   <final score>

Usage:
  python inference.py [--task easy|medium|hard] [--steps 20] [--model gpt-4o-mini]
"""

import os
import sys
import json
import argparse
from typing import Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from envs.opd_env import OPDQueueEnv
from envs.opd_env.models import Action
from tasks import grade

# ─── OpenAI client (falls back gracefully if key not set) ────────────────────
try:
    from openai import OpenAI
    _openai_available = True
except ImportError:
    _openai_available = False


def build_system_prompt() -> str:
    return """You are an expert hospital OPD queue manager AI.
You control patient assignments in a real hospital Outpatient Department simulation.

At each step you receive a JSON observation of the current queue state and must return
a JSON action object with the following fields:
  - patient_id (string or null): ID of the patient to treat next
  - doctor_id  (string or null): ID of the doctor to assign (null = auto-assign)
  - priority_override (boolean): true only for severity-5 emergencies

Rules:
1. Prioritise high-severity patients (severity 4-5) above all others.
2. Never leave doctors idle when critical patients are waiting.
3. For equal severity, choose the patient who has waited longest.
4. Return ONLY a valid JSON object — no explanation, no markdown fences.

Example output:
{"patient_id": "P0012", "doctor_id": "D01", "priority_override": false}
"""


def call_llm(client, model: str, observation_json: str, history: list) -> dict:
    """
    Call the LLM with current observation and return parsed Action dict.
    Falls back to rule-based decision if API call fails.
    """
    history.append({"role": "user", "content": observation_json})

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": build_system_prompt()}] + history[-10:],
            temperature=0.0,
            max_tokens=100,
        )
        raw = response.choices[0].message.content.strip()
        history.append({"role": "assistant", "content": raw})

        # Strip accidental markdown fences
        if raw.startswith("```"):
            raw = raw.split("```")[1].lstrip("json").strip()

        return json.loads(raw)

    except Exception as e:
        # Rule-based fallback
        return {"patient_id": None, "doctor_id": None, "priority_override": False}


def rule_based_action(obs_dict: dict) -> dict:
    """Simple rule-based fallback (no LLM required)."""
    waiting = obs_dict.get("waiting_patients", [])
    doctors = obs_dict.get("active_doctors", [])
    available = [d for d in doctors if d.get("is_available")]

    if not waiting or not available:
        return {"patient_id": None, "doctor_id": None, "priority_override": False}

    best = max(waiting, key=lambda p: p["severity"] * 10 + p["waiting_time"] * 0.5)
    best_doc = min(available, key=lambda d: d.get("fatigue_factor", 1.0))

    return {
        "patient_id": best["patient_id"],
        "doctor_id": best_doc["doctor_id"],
        "priority_override": best["severity"] == 5,
    }


def run_inference(
    task_id: str = "easy",
    max_steps: int = 30,
    model: str = "gpt-4o-mini",
    api_key: Optional[str] = None,
    use_llm: bool = True,
    seed: int = 42,
):
    """
    Main inference loop.
    Prints to stdout in the mandatory [START] / [STEP] / [END] format.
    """
    # Initialise environment
    env = OPDQueueEnv(seed=seed)
    obs = env.reset(task_id=task_id, seed=seed)

    print(f"[START] OPD Queue Optimization | Task: {task_id.upper()} | "
          f"Doctors: {obs.available_doctor_count} | Model: {model if use_llm else 'rule-based'}")

    # Initialise LLM client
    client = None
    if use_llm and _openai_available:
        key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if key:
            client = OpenAI(api_key=key)
        else:
            print("[STEP] WARNING: OPENAI_API_KEY not set — using rule-based fallback")

    history = []
    step = 0
    done = False
    total_reward = 0.0

    while not done and step < max_steps:
        step += 1

        # Build observation summary for LLM
        obs_summary = {
            "timestep": obs.timestep,
            "queue_length": len(obs.waiting_patients),
            "waiting_patients": [
                {
                    "patient_id": p.patient_id,
                    "severity": p.severity,
                    "waiting_time": round(p.waiting_time, 1),
                }
                for p in sorted(obs.waiting_patients, key=lambda x: -x.severity)[:8]
            ],
            "active_doctors": [
                {
                    "doctor_id": d.doctor_id,
                    "is_available": d.is_available,
                    "fatigue_factor": round(d.fatigue_factor, 2),
                }
                for d in obs.active_doctors
            ],
            "available_doctors": obs.available_doctor_count,
            "critical_waiting": obs.critical_patients_waiting,
            "surge_active": obs.surge_active,
        }
        obs_json = json.dumps(obs_summary)

        # Get action
        if client is not None:
            action_dict = call_llm(client, model, obs_json, history)
        else:
            action_dict = rule_based_action(obs_summary)

        # Construct Action model (safe fallback on bad LLM output)
        try:
            action = Action(
                patient_id=action_dict.get("patient_id"),
                doctor_id=action_dict.get("doctor_id"),
                priority_override=bool(action_dict.get("priority_override", False)),
            )
        except Exception:
            action = Action(patient_id=None, doctor_id=None)

        # Step environment
        obs, reward, done, info = env.step(action)
        total_reward += reward

        # Print mandatory [STEP] line
        print(
            f"[STEP] step={step:03d} | "
            f"queue={info['queue_length']:2d} | "
            f"treated={info['total_treated']:3d} | "
            f"reward={reward:+.3f} | "
            f"action={action.patient_id or 'idle'} → {action.doctor_id or 'n/a'} | "
            f"score={info['score']:.4f}"
        )

    # Final grading
    final_state = env.state()
    final_score = grade(task_id, final_state)

    print(
        f"[END] Task={task_id} | Steps={step} | "
        f"Treated={final_state['treated_count']} | "
        f"TotalReward={total_reward:.4f} | "
        f"FinalScore={final_score:.4f}"
    )

    return final_score


# ─────────────────────────── Entry Point ─────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="OPD Queue Env — Inference Script")
    parser.add_argument("--task", choices=["easy", "medium", "hard"], default="easy")
    parser.add_argument("--steps", type=int, default=30, help="Max steps per episode")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI model name")
    parser.add_argument("--no-llm", action="store_true", help="Use rule-based fallback (no API key needed)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_inference(
        task_id=args.task,
        max_steps=args.steps,
        model=args.model,
        use_llm=not args.no_llm,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
