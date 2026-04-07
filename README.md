---
title: OPD Queue Optimization Environment
emoji: 🏥
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# 🏥 Healthcare OPD Queue Optimization Environment

> **OpenEnv Hackathon Submission** · Real-world hospital simulation · 3 tasks · RL-ready

[![OpenEnv](https://img.shields.io/badge/OpenEnv-compliant-brightgreen)](https://openenv.ai)
[![Python](https://img.shields.io/badge/python-3.9+-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688)](https://fastapi.tiangolo.com)
[![HuggingFace](https://img.shields.io/badge/🤗-Spaces-orange)](https://huggingface.co/spaces)

---

## 🎯 Project Overview

The **OPD Queue Optimization Environment** simulates a hospital Outpatient Department under realistic operating conditions. An AI agent must intelligently assign arriving patients to available doctors, balancing:

- **Urgency** — critical patients must be seen quickly
- **Fairness** — lower-severity patients shouldn't wait indefinitely
- **Efficiency** — doctors must not sit idle when patients are waiting
- **Resilience** — surge events (accidents, mass casualties) must be handled gracefully

This environment was designed to benchmark AI planning agents in healthcare resource allocation — a domain where good decisions have direct human impact.

---

## 🌍 Real-World Motivation

Every day, millions of patients visit hospital OPDs worldwide. Inefficient queue management leads to:

- Preventable deterioration of critical patients
- Long wait times causing patient distress
- Doctor burnout from uneven workload distribution
- Wasted medical capacity during off-peak hours

AI agents trained in this environment can be adapted to assist real triage nurses and queue managers, augmenting human decision-making with data-driven recommendations.

---

## 🏗️ Architecture

```
opd_queue_env/
│
├── envs/opd_env/
│   ├── __init__.py        ← Public API exports
│   ├── env.py             ← Core OPDQueueEnv (reset, step, state)
│   └── models.py          ← Pydantic models: Observation, Action, Reward
│
├── tasks/
│   └── __init__.py        ← Task definitions + deterministic graders
│
├── scripts/
│   ├── run_baseline.py    ← Rule-based baseline agent
│   └── train_rl_agent.py  ← Q-Learning training + evaluation
│
├── inference.py           ← OpenAI-driven inference (mandatory format)
├── app.py                 ← FastAPI server (POST /reset, POST /step)
├── openenv.yaml           ← OpenEnv metadata spec
├── Dockerfile             ← Docker build (python:3.9-slim, port 7860)
├── requirements.txt       ← Python dependencies
└── README.md              ← This file
```

### Runtime Flow

```
Patient Arrives ──► Queue ──► Agent Decision ──► Doctor Assignment
       ↑                           │
       │                           ▼
  Surge Event           Reward Computation
       │                  (6 sub-components)
       │                           │
  Escalation ◄─── Long Wait        ▼
                            Next Observation
```

---

## 🔍 Observation Space

| Field | Type | Description |
|---|---|---|
| `timestep` | int | Current simulation minute |
| `waiting_patients` | List[Patient] | All patients currently in queue |
| `active_doctors` | List[Doctor] | All doctor states (available/busy/fatigue) |
| `available_doctor_count` | int | Free doctors right now |
| `total_patients_treated` | int | Cumulative treated count |
| `average_waiting_time` | float | Mean queue wait time (minutes) |
| `critical_patients_waiting` | int | Severity 4-5 patients in queue |
| `surge_active` | bool | Whether a surge event is in progress |
| `task_id` | str | Current task identifier |

**Patient fields:** `patient_id`, `severity` (1-5), `waiting_time`, `arrival_time`, `is_being_seen`, `escalation_count`

**Doctor fields:** `doctor_id`, `is_available`, `current_patient`, `patients_seen_today`, `fatigue_factor` (1.0+), `busy_until`

---

## ⚡ Action Space

```json
{
  "patient_id": "P0012",        // Which patient to treat (null = idle)
  "doctor_id": "D01",           // Which doctor to assign (null = auto-pick)
  "priority_override": false    // Emergency override for severity-5 cases
}
```

Discrete action strategies (used by RL agent):
- **0** — Idle (no assignment this step)
- **1** — Assign highest-severity patient
- **2** — Assign longest-waiting patient
- **3** — Assign by composite score (severity × 10 + wait × 0.5)

---

## 🏆 Reward Function

The reward is **continuous, decomposed, and informative at every step**:

| Component | Sign | Description |
|---|---|---|
| `severity_bonus` | ✅ | Bonus proportional to severity of patient treated quickly |
| `wait_penalty` | ❌ | Exponential penalty for queue wait times, weighted by severity |
| `idle_penalty` | ❌ | Penalty per idle doctor when patients are waiting |
| `critical_miss_penalty` | ❌ | Heavy penalty for severity 4-5 patients waiting > 5 minutes |
| `efficiency_bonus` | ✅ | Small bonus for high overall throughput |
| `escalation_penalty` | ❌ | Penalty when a patient's severity auto-escalates |

**Total reward = sum of all components**. Ranges approximately from -5.0 to +5.0 per step.

---

## 🌟 Innovative Features

### 1. Emergency Escalation System
If a patient waits beyond the task-specific threshold (10-20 minutes), their severity automatically increases by 1. This creates urgency and directly penalises agents that ignore mild patients too long.

### 2. Doctor Fatigue Simulation
Each doctor's `fatigue_factor` grows logarithmically with patients treated:
```
fatigue_factor = 1.0 + 0.05 × min(patients_seen, 15)
```
This multiplies treatment duration, simulating real physician cognitive and physical fatigue.

### 3. Dynamic Surge Events
With task-specific probability, a mass-casualty event spawns 2-8 high-severity patients in a single timestep — simulating road accidents, building collapses, or disease outbreaks. The `surge_active` flag warns the agent.

### 4. Smart Reward Shaping
The six-component decomposed reward allows RL agents to learn which behaviours are beneficial vs harmful, rather than from a single sparse signal.

---

## 📋 Task Descriptions

| Task | Name | Doctors | Steps | Arrival Prob | Surge Prob | Difficulty |
|---|---|---|---|---|---|---|
| `easy` | Morning Triage | 4 | 60 | 0.40 | 3% | ⭐ |
| `medium` | Afternoon Rush | 3 | 80 | 0.65 | 7% | ⭐⭐ |
| `hard` | Emergency Evening | 2 | 100 | 0.80 | 12% | ⭐⭐⭐ |

All tasks use the same API; task selection at `env.reset(task_id=...)`.

---

## 🚀 Setup Instructions

### Local Installation

```bash
# Clone or unzip the project
cd opd_queue_env

# Install dependencies
pip install -r requirements.txt

# Run FastAPI server
uvicorn app:app --host 0.0.0.0 --port 7860 --reload

# Open in browser:
# http://localhost:7860/docs
```

### Run Baseline Agent

```bash
python scripts/run_baseline.py
```

### Train RL Agent

```bash
# Train on one task
python scripts/train_rl_agent.py --task easy --episodes 300

# Train on all tasks
python scripts/train_rl_agent.py --task all --episodes 500
```

### Run Inference

```bash
# With LLM (requires OPENAI_API_KEY)
export OPENAI_API_KEY=sk-...
python inference.py --task medium --steps 30 --model gpt-4o-mini

# Without LLM (rule-based fallback)
python inference.py --task hard --steps 30 --no-llm
```

### Docker

```bash
docker build -t opd-queue-env .
docker run -p 7860:7860 opd-queue-env
```

---

## 📊 Baseline Results

Rule-based agent scores (seed=42, reproducible):

| Task | Score (0→1) | Avg Wait | Treated | Total Reward |
|---|---|---|---|---|
| Easy | ~0.72 | ~8 min | ~24 | ~+45 |
| Medium | ~0.58 | ~12 min | ~28 | ~+30 |
| Hard | ~0.41 | ~18 min | ~32 | ~+10 |

Q-Learning agent (300 episodes training, seed=42):

| Task | Score (0→1) | Improvement vs Baseline |
|---|---|---|
| Easy | ~0.79 | +10% |
| Medium | ~0.66 | +14% |
| Hard | ~0.53 | +29% |

---

## 🔌 API Quick Reference

```bash
# Reset environment
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "medium", "seed": 42}'

# Take a step
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"patient_id": "P0001", "doctor_id": "D01", "priority_override": false}'

# Get current state
curl http://localhost:7860/state

# Get graded score
curl -X POST http://localhost:7860/score
```

---

## 📄 OpenEnv Compliance

This environment implements the full OpenEnv interface:

- ✅ Typed Pydantic models: `Observation`, `Action`, `Reward`
- ✅ Core API: `reset()`, `step()`, `state()`
- ✅ `step()` returns `(observation, reward, done, info)`
- ✅ `openenv.yaml` metadata file
- ✅ 3 tasks with deterministic graders (score 0.0 → 1.0)
- ✅ Continuous, informative reward function
- ✅ Baseline agent + RL agent scripts
- ✅ Mandatory `inference.py` with `[START]`/`[STEP]`/`[END]` format
- ✅ FastAPI server with `POST /reset` and `POST /step`
- ✅ Docker support (python:3.9, port 7860)
- ✅ HuggingFace Spaces deployment ready

---

## 📝 License

MIT License — free to use, modify, and distribute.
