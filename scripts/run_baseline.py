"""
scripts/run_baseline.py
=======================
Rule-based baseline agent for the OPD Queue Optimization Environment.

Strategy:
  Priority score = severity * 10 + waiting_time * 0.5
  Always assign the highest-priority waiting patient to the first available doctor.

Run:
  python scripts/run_baseline.py

Output:
  Reproducible scores for all 3 tasks (easy / medium / hard)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from envs.opd_env import OPDQueueEnv
from envs.opd_env.models import Action
from tasks import grade

SEED = 42  # Fixed seed for reproducibility


def priority_score(patient) -> float:
    """Compute priority for a waiting patient."""
    return patient.severity * 10.0 + patient.waiting_time * 0.5


def run_baseline_episode(task_id: str, verbose: bool = False) -> dict:
    """
    Run one complete episode with the rule-based agent.

    Returns a dict with performance metrics.
    """
    env = OPDQueueEnv(seed=SEED)
    obs = env.reset(task_id=task_id, seed=SEED)

    total_reward = 0.0
    step_count = 0
    done = False
    episode_info = []

    print(f"\n{'='*60}")
    print(f"  Task: {task_id.upper()} — {obs.task_id}")
    print(f"{'='*60}")

    while not done:
        # ── Rule-based decision ──────────────────────────────────────
        if obs.waiting_patients and obs.available_doctor_count > 0:
            # Sort queue by priority score (highest first)
            sorted_patients = sorted(
                obs.waiting_patients,
                key=priority_score,
                reverse=True,
            )
            chosen_patient = sorted_patients[0]

            # Pick the least-fatigued available doctor
            available_doctors = [d for d in obs.active_doctors if d.is_available]
            best_doctor = min(available_doctors, key=lambda d: d.fatigue_factor)

            action = Action(
                patient_id=chosen_patient.patient_id,
                doctor_id=best_doctor.doctor_id,
                priority_override=chosen_patient.severity == 5,
            )
        else:
            # No action possible (no patients or no doctors)
            action = Action(patient_id=None, doctor_id=None)

        obs, reward, done, info = env.step(action)
        total_reward += reward
        step_count += 1

        if verbose and step_count % 10 == 0:
            print(
                f"  Step {step_count:3d} | Queue: {info['queue_length']:2d} | "
                f"Treated: {info['total_treated']:3d} | "
                f"Step reward: {reward:+.3f} | "
                f"Surge: {'YES' if obs.surge_active else ' no'}"
            )

    # Final grading
    final_state = env.state()
    graded_score = grade(task_id, final_state)

    result = {
        "task_id": task_id,
        "total_reward": round(total_reward, 4),
        "total_steps": step_count,
        "patients_treated": final_state["treated_count"],
        "final_score": graded_score,
        "env_score": final_state["score"],
    }

    print(f"\n  Results for '{task_id}':")
    print(f"    Total reward    : {result['total_reward']:+.4f}")
    print(f"    Steps taken     : {result['total_steps']}")
    print(f"    Patients treated: {result['patients_treated']}")
    print(f"    Env score       : {result['env_score']:.4f}")
    print(f"    Graded score    : {result['final_score']:.4f}  (0.0 → 1.0)")

    return result


def main():
    print("\n" + "█" * 60)
    print("  OPD Queue Env — Rule-Based Baseline Agent")
    print("  Seed:", SEED)
    print("█" * 60)

    results = {}
    for task_id in ["easy", "medium", "hard"]:
        results[task_id] = run_baseline_episode(task_id, verbose=True)

    print("\n" + "=" * 60)
    print("  SUMMARY — Baseline Scores")
    print("=" * 60)
    print(f"  {'Task':<10} {'Score':>8} {'Reward':>12} {'Treated':>10}")
    print(f"  {'-'*40}")
    for tid, r in results.items():
        print(
            f"  {tid:<10} {r['final_score']:>8.4f} "
            f"{r['total_reward']:>12.4f} {r['patients_treated']:>10}"
        )
    print("=" * 60)

    overall = sum(r["final_score"] for r in results.values()) / len(results)
    print(f"\n  Overall average score: {overall:.4f}")
    print("\nDone. ✅\n")


if __name__ == "__main__":
    main()
