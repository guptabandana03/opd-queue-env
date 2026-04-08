"""
FINAL HACKATHON-COMPLIANT INFERENCE SCRIPT
"""

import os
import sys
import json
from typing import List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from openai import OpenAI
from envs.opd_env import OPDQueueEnv
from envs.opd_env.models import Action
from tasks import grade

# 🔥 MUST use injected variables (NO fallback)
API_BASE_URL = os.environ["API_BASE_URL"]
API_KEY = os.environ["API_KEY"]
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")

MAX_STEPS = 30


def build_prompt(obs_json: str) -> str:
    return f"""
You are an expert hospital OPD queue manager.

Observation:
{obs_json}

Return ONLY JSON:
{{"patient_id": "...", "doctor_id": "...", "priority_override": false}}
"""


def get_action(client, obs_json: str) -> dict:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": build_prompt(obs_json)}
        ],
        temperature=0.0,
        max_tokens=100,
    )

    text = response.choices[0].message.content.strip()

    if text.startswith("```"):
        text = text.split("```")[1].strip()

    return json.loads(text)


def main():
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    env = OPDQueueEnv(seed=42)
    obs = env.reset(task_id="easy", seed=42)

    rewards: List[float] = []
    steps = 0

    print(f"[START] task=opd_queue env=custom model={MODEL_NAME}")

    for step in range(1, MAX_STEPS + 1):
        obs_dict = {
            "waiting_patients": [
                {
                    "patient_id": p.patient_id,
                    "severity": p.severity,
                    "waiting_time": p.waiting_time,
                }
                for p in obs.waiting_patients
            ],
            "available_doctors": obs.available_doctor_count,
        }

        obs_json = json.dumps(obs_dict)

        try:
            action_dict = get_action(client, obs_json)
            error = None
        except Exception as e:
            action_dict = {"patient_id": None, "doctor_id": None, "priority_override": False}
            error = str(e)

        action = Action(
            patient_id=action_dict.get("patient_id"),
            doctor_id=action_dict.get("doctor_id"),
            priority_override=bool(action_dict.get("priority_override", False)),
        )

        obs, reward, done, _ = env.step(action)

        rewards.append(reward)
        steps = step

        print(
            f"[STEP] step={step} action={action.patient_id or 'idle'} "
            f"reward={reward:.2f} done={str(done).lower()} error={error or 'null'}"
        )

        if done:
            break

    final_state = env.state()
    score = grade("easy", final_state)

    print(
        f"[END] success={str(score > 0.1).lower()} steps={steps} "
        f"score={score:.3f} rewards={','.join(f'{r:.2f}' for r in rewards)}"
    )


if __name__ == "__main__":
    main()