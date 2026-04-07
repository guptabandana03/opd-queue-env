"""
scripts/train_rl_agent.py
==========================
Q-Learning reinforcement learning agent for the OPD Queue Optimization Environment.

Features:
  - Discrete state abstraction (queue length × severity × doctor availability)
  - Epsilon-greedy exploration with decay
  - Q-table persisted to JSON for inference reuse
  - Learning curve printed to stdout

Run:
  python scripts/train_rl_agent.py [--task easy|medium|hard] [--episodes 500]

Output:
  - Printed learning curve every 50 episodes
  - q_table_<task>.json saved to scripts/
"""

import sys
import os
import json
import argparse
import random
import math
from typing import Tuple, Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from envs.opd_env import OPDQueueEnv
from envs.opd_env.models import Action, Observation
from tasks import grade


# ─────────────────────────── State Abstraction ──────────────────────────────

def discretize_state(obs: Observation) -> Tuple:
    """
    Convert continuous observation to discrete state tuple for Q-table lookup.

    State dimensions:
      1. Queue length bucket     : 0=empty, 1=1-3, 2=4-6, 3=7-10, 4=10+
      2. Max severity in queue   : 0-5
      3. Available doctors       : 0, 1, 2, 3, 4+
      4. Critical patients bucket: 0=none, 1=1-2, 2=3+
      5. Surge flag              : 0 or 1
    """
    q_len = len(obs.waiting_patients)
    queue_bucket = min(4, q_len // 3)  # 0..4

    max_severity = max(
        (p.severity for p in obs.waiting_patients), default=0
    )

    avail_docs = min(4, obs.available_doctor_count)

    critical_bucket = min(2, obs.critical_patients_waiting)

    surge = int(obs.surge_active)

    return (queue_bucket, max_severity, avail_docs, critical_bucket, surge)


def choose_action_index(obs: Observation) -> int:
    """
    Map action index to actual Action.
    Actions:
      0 = idle (no assignment)
      1 = assign highest severity patient to least-fatigued doctor
      2 = assign longest-waiting patient to least-fatigued doctor
      3 = assign highest composite (severity + wait) patient to least-fatigued doctor
    """
    # Return an integer index; actual execution happens in apply_action_index
    return 0  # placeholder


def apply_action_index(action_idx: int, obs: Observation) -> Action:
    """Convert discrete action index to Action object."""
    if not obs.waiting_patients or obs.available_doctor_count == 0:
        return Action(patient_id=None, doctor_id=None)

    available_doctors = [d for d in obs.active_doctors if d.is_available]
    if not available_doctors:
        return Action(patient_id=None, doctor_id=None)

    best_doc = min(available_doctors, key=lambda d: d.fatigue_factor)

    if action_idx == 0:
        # Idle
        return Action(patient_id=None, doctor_id=None)
    elif action_idx == 1:
        # Highest severity
        patient = max(obs.waiting_patients, key=lambda p: p.severity)
    elif action_idx == 2:
        # Longest waiting
        patient = max(obs.waiting_patients, key=lambda p: p.waiting_time)
    else:
        # Composite score: severity * 10 + wait * 0.5
        patient = max(obs.waiting_patients, key=lambda p: p.severity * 10 + p.waiting_time * 0.5)

    return Action(patient_id=patient.patient_id, doctor_id=best_doc.doctor_id)


# ─────────────────────────── Q-Learning Agent ───────────────────────────────

class QLearningAgent:
    """
    Tabular Q-Learning agent with epsilon-greedy exploration.

    Parameters:
        alpha  : learning rate
        gamma  : discount factor
        epsilon: initial exploration rate
        epsilon_min: minimum exploration rate
        epsilon_decay: multiplicative decay per episode
        num_actions: size of action space (4 discrete actions)
    """

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        num_actions: int = 4,
        seed: int = 42,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.num_actions = num_actions
        self.rng = random.Random(seed)

        # Q-table: state → [Q(s,a0), Q(s,a1), ...]
        self.q_table: Dict[Tuple, List[float]] = {}

    def _get_q(self, state: Tuple) -> List[float]:
        """Return Q-values for state, initialising to 0 if unseen."""
        if state not in self.q_table:
            self.q_table[state] = [0.0] * self.num_actions
        return self.q_table[state]

    def select_action(self, obs: Observation) -> int:
        """Epsilon-greedy action selection."""
        state = discretize_state(obs)
        if self.rng.random() < self.epsilon:
            return self.rng.randint(0, self.num_actions - 1)
        q_vals = self._get_q(state)
        return q_vals.index(max(q_vals))

    def update(
        self,
        obs: Observation,
        action_idx: int,
        reward: float,
        next_obs: Observation,
        done: bool,
    ):
        """Bellman Q-update."""
        state = discretize_state(obs)
        next_state = discretize_state(next_obs)

        q_vals = self._get_q(state)
        next_q_vals = self._get_q(next_state)

        td_target = reward + (0.0 if done else self.gamma * max(next_q_vals))
        td_error = td_target - q_vals[action_idx]
        q_vals[action_idx] += self.alpha * td_error

    def decay_epsilon(self):
        """Decay exploration rate after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str):
        """Persist Q-table to JSON."""
        serialisable = {str(k): v for k, v in self.q_table.items()}
        with open(path, "w") as f:
            json.dump({"q_table": serialisable, "epsilon": self.epsilon}, f, indent=2)
        print(f"  Q-table saved → {path}")

    def load(self, path: str):
        """Load Q-table from JSON."""
        with open(path) as f:
            data = json.load(f)
        self.q_table = {eval(k): v for k, v in data["q_table"].items()}
        self.epsilon = data.get("epsilon", self.epsilon_min)
        print(f"  Q-table loaded ← {path}")


# ─────────────────────────── Training Loop ──────────────────────────────────

def train(
    task_id: str = "easy",
    num_episodes: int = 300,
    seed: int = 42,
    verbose: bool = True,
) -> QLearningAgent:
    """
    Train a Q-learning agent on the specified task.

    Returns the trained agent.
    """
    env = OPDQueueEnv(seed=seed)
    agent = QLearningAgent(seed=seed)

    print(f"\n{'='*60}")
    print(f"  Training Q-Learning Agent on task: '{task_id}'")
    print(f"  Episodes: {num_episodes}  |  Seed: {seed}")
    print(f"{'='*60}")
    print(f"  {'Ep':>5} | {'ε':>6} | {'TotalRew':>10} | {'Score':>7} | {'Treated':>8}")
    print(f"  {'-'*48}")

    episode_rewards = []
    episode_scores = []

    for episode in range(1, num_episodes + 1):
        obs = env.reset(task_id=task_id)
        total_reward = 0.0
        done = False

        while not done:
            action_idx = agent.select_action(obs)
            action = apply_action_index(action_idx, obs)
            next_obs, reward, done, info = env.step(action)
            agent.update(obs, action_idx, reward, next_obs, done)
            obs = next_obs
            total_reward += reward

        agent.decay_epsilon()
        final_score = grade(task_id, env.state())
        episode_rewards.append(total_reward)
        episode_scores.append(final_score)

        # Print progress every 50 episodes
        if episode % 50 == 0 or episode == 1:
            avg_rew = sum(episode_rewards[-50:]) / len(episode_rewards[-50:])
            avg_score = sum(episode_scores[-50:]) / len(episode_scores[-50:])
            treated = env.state()["treated_count"]
            print(
                f"  {episode:>5} | {agent.epsilon:>6.4f} | {avg_rew:>10.3f} | "
                f"{avg_score:>7.4f} | {treated:>8}"
            )

    print(f"\n  Training complete. Q-table states explored: {len(agent.q_table)}")
    return agent


# ─────────────────────────── Evaluation ──────────────────────────────────────

def evaluate(agent: QLearningAgent, task_id: str, seed: int = 99) -> dict:
    """Evaluate trained agent with no exploration (ε=0)."""
    original_epsilon = agent.epsilon
    agent.epsilon = 0.0  # Greedy

    env = OPDQueueEnv(seed=seed)
    obs = env.reset(task_id=task_id)
    total_reward = 0.0
    done = False

    while not done:
        action_idx = agent.select_action(obs)
        action = apply_action_index(action_idx, obs)
        obs, reward, done, _ = env.step(action)
        total_reward += reward

    final_state = env.state()
    graded_score = grade(task_id, final_state)

    agent.epsilon = original_epsilon

    return {
        "task_id": task_id,
        "total_reward": round(total_reward, 4),
        "graded_score": graded_score,
        "patients_treated": final_state["treated_count"],
    }


# ─────────────────────────── Entry Point ─────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train Q-Learning agent on OPD Queue Env")
    parser.add_argument("--task", choices=["easy", "medium", "hard", "all"], default="easy")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tasks = ["easy", "medium", "hard"] if args.task == "all" else [args.task]

    print("\n" + "█" * 60)
    print("  OPD Queue Env — Q-Learning Training")
    print("█" * 60)

    for task_id in tasks:
        agent = train(task_id=task_id, num_episodes=args.episodes, seed=args.seed)

        # Save Q-table
        save_path = os.path.join(os.path.dirname(__file__), f"q_table_{task_id}.json")
        agent.save(save_path)

        # Evaluate
        print(f"\n  Evaluating greedy policy on '{task_id}' (seed=99)...")
        eval_result = evaluate(agent, task_id)
        print(f"  → Graded score: {eval_result['graded_score']:.4f}")
        print(f"  → Total reward: {eval_result['total_reward']:.4f}")
        print(f"  → Patients treated: {eval_result['patients_treated']}")

    print("\nAll done. ✅\n")


if __name__ == "__main__":
    main()
