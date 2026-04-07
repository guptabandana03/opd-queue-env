"""
OPD Queue Optimization Environment — Core Engine
Implements the full OpenEnv interface: reset(), step(), state()
with innovative features:
  1. Emergency escalation: patients auto-escalate if waiting too long
  2. Doctor fatigue: doctors slow down after treating many patients
  3. Dynamic surge: random accident/mass-casualty events
  4. Smart reward shaping: decomposed, informative reward signal
"""

import random
import uuid
from typing import Any, Dict, List, Optional, Tuple

from .models import Action, Doctor, Observation, Patient, Reward


# ─────────────────────────── Task Configurations ────────────────────────────

TASK_CONFIGS = {
    "easy": {
        "name": "Morning Triage",
        "num_doctors": 4,
        "max_timesteps": 60,
        "base_arrival_prob": 0.4,       # Probability of a new patient each step
        "severity_weights": [0.35, 0.30, 0.20, 0.10, 0.05],  # Biased to low severity
        "surge_probability": 0.03,
        "surge_size": (2, 4),
        "treatment_time_base": 5,       # Base minutes per patient
        "escalation_wait_threshold": 20, # Minutes before severity escalates
        "description": "Light morning session: steady low-acuity flow, 4 doctors available.",
    },
    "medium": {
        "name": "Afternoon Rush",
        "num_doctors": 3,
        "max_timesteps": 80,
        "base_arrival_prob": 0.65,      # More patients per step
        "severity_weights": [0.20, 0.25, 0.25, 0.20, 0.10],  # More balanced severity
        "surge_probability": 0.07,
        "surge_size": (3, 6),
        "treatment_time_base": 6,
        "escalation_wait_threshold": 15,
        "description": "Peak afternoon hours: high volume, mixed severity, 3 doctors.",
    },
    "hard": {
        "name": "Emergency Evening",
        "num_doctors": 2,
        "max_timesteps": 100,
        "base_arrival_prob": 0.80,      # Very busy
        "severity_weights": [0.10, 0.15, 0.20, 0.30, 0.25],  # Biased to high severity
        "surge_probability": 0.12,
        "surge_size": (4, 8),
        "treatment_time_base": 7,
        "escalation_wait_threshold": 10, # Patients escalate faster
        "description": "Crisis evening: few doctors, many critical patients, frequent surges.",
    },
}


class OPDQueueEnv:
    """
    Healthcare OPD Queue Optimization Environment.

    Simulates a real hospital outpatient department with:
    - Dynamic patient arrivals with varying severity
    - Limited doctor resources with fatigue modeling
    - Emergency escalation for long-waiting patients
    - Surge events (accidents, mass casualty incidents)

    OpenEnv API:
        obs = env.reset(task_id="easy")
        obs, reward, done, info = env.step(action)
        current_state = env.state()
    """

    def __init__(self, seed: Optional[int] = None):
        self.seed = seed
        self._rng = random.Random(seed)
        self._task_id: str = "easy"
        self._config: Dict[str, Any] = TASK_CONFIGS["easy"]

        # Runtime state
        self._timestep: int = 0
        self._patients: Dict[str, Patient] = {}         # All known patients
        self._queue: List[str] = []                     # Ordered list of patient_ids waiting
        self._doctors: Dict[str, Doctor] = {}
        self._treated_history: List[Dict[str, Any]] = []
        self._cumulative_reward: float = 0.0
        self._surge_active: bool = False
        self._patient_counter: int = 0

    # ─────────────────────────── Public API ─────────────────────────────────

    def reset(self, task_id: str = "easy", seed: Optional[int] = None) -> Observation:
        """
        Reset the environment to initial state for the specified task.

        Args:
            task_id: One of 'easy', 'medium', 'hard'
            seed: Optional RNG seed for reproducibility

        Returns:
            Initial Observation
        """
        if task_id not in TASK_CONFIGS:
            raise ValueError(f"Unknown task_id '{task_id}'. Choose from: {list(TASK_CONFIGS)}")

        # Re-seed if requested
        if seed is not None:
            self.seed = seed
        self._rng = random.Random(self.seed)

        self._task_id = task_id
        self._config = TASK_CONFIGS[task_id]
        self._timestep = 0
        self._patients = {}
        self._queue = []
        self._treated_history = []
        self._cumulative_reward = 0.0
        self._surge_active = False
        self._patient_counter = 0

        # Initialise doctors
        self._doctors = {
            f"D{i+1:02d}": Doctor(
                doctor_id=f"D{i+1:02d}",
                is_available=True,
                patients_seen_today=0,
                fatigue_factor=1.0,
                busy_until=0.0,
            )
            for i in range(self._config["num_doctors"])
        }

        # Seed the queue with a handful of patients already waiting
        initial_count = max(1, self._config["num_doctors"] - 1)
        for _ in range(initial_count):
            self._spawn_patient()

        return self._build_observation()

    def step(self, action: Action) -> Tuple[Observation, float, bool, Dict[str, Any]]:
        """
        Advance simulation by one timestep.

        Args:
            action: Action specifying patient+doctor assignment (or None/idle)

        Returns:
            (observation, reward_scalar, done, info_dict)
        """
        self._timestep += 1
        reward_breakdown = Reward(total=0.0)

        # ── 1. Free doctors whose treatment has finished ──────────────────
        self._update_doctor_availability()

        # ── 2. Apply chosen action ────────────────────────────────────────
        action_info = self._apply_action(action, reward_breakdown)

        # ── 3. Tick waiting times & apply escalation ──────────────────────
        self._tick_waiting_patients(reward_breakdown)

        # ── 4. New patient arrivals (including surges) ────────────────────
        new_arrivals = self._handle_arrivals()

        # ── 5. Idle-doctor penalty ────────────────────────────────────────
        idle_penalty = self._compute_idle_penalty()
        reward_breakdown.idle_penalty = idle_penalty
        reward_breakdown.total += idle_penalty

        # ── 6. Efficiency bonus for throughput ───────────────────────────
        efficiency_bonus = len(self._treated_history) * 0.005
        reward_breakdown.efficiency_bonus = efficiency_bonus
        reward_breakdown.total += efficiency_bonus

        self._cumulative_reward += reward_breakdown.total

        done = (
            self._timestep >= self._config["max_timesteps"]
            and len(self._queue) == 0
            and all(not p.is_being_seen for p in self._patients.values())
        ) or self._timestep >= self._config["max_timesteps"] + 20

        observation = self._build_observation()

        info = {
            "timestep": self._timestep,
            "reward_breakdown": reward_breakdown.dict(),
            "cumulative_reward": self._cumulative_reward,
            "new_arrivals": new_arrivals,
            "action_result": action_info,
            "total_treated": len(self._treated_history),
            "queue_length": len(self._queue),
            "score": self._compute_score(),
        }

        return observation, reward_breakdown.total, done, info

    def state(self) -> Dict[str, Any]:
        """
        Return full serialisable state snapshot (for debugging / API).
        """
        return {
            "task_id": self._task_id,
            "task_name": self._config["name"],
            "timestep": self._timestep,
            "max_timesteps": self._config["max_timesteps"],
            "queue": [self._patients[pid].dict() for pid in self._queue],
            "doctors": [d.dict() for d in self._doctors.values()],
            "treated_count": len(self._treated_history),
            "cumulative_reward": self._cumulative_reward,
            "score": self._compute_score(),
            "surge_active": self._surge_active,
        }

    def get_valid_actions(self) -> List[Action]:
        """Return list of valid actions for current state (useful for RL agent)."""
        actions = [Action(patient_id=None, doctor_id=None)]  # idle
        available_docs = [d.doctor_id for d in self._doctors.values() if d.is_available]
        for pid in self._queue:
            for did in available_docs:
                actions.append(Action(patient_id=pid, doctor_id=did))
        return actions

    def score(self) -> float:
        """Deterministic score in [0, 1] for the grader."""
        return self._compute_score()

    # ─────────────────────────── Private Helpers ─────────────────────────────

    def _spawn_patient(self, force_severity: Optional[int] = None) -> Patient:
        """Create and enqueue a new patient."""
        self._patient_counter += 1
        pid = f"P{self._patient_counter:04d}"
        severity = force_severity or self._rng.choices(
            [1, 2, 3, 4, 5],
            weights=self._config["severity_weights"],
        )[0]
        patient = Patient(
            patient_id=pid,
            severity=severity,
            original_severity=severity,
            waiting_time=0.0,
            arrival_time=float(self._timestep),
            is_being_seen=False,
            escalation_count=0,
        )
        self._patients[pid] = patient
        self._queue.append(pid)
        return patient

    def _update_doctor_availability(self):
        """Release doctors whose current patient treatment has finished."""
        for doc in self._doctors.values():
            if not doc.is_available and doc.busy_until <= self._timestep:
                # Mark treatment complete
                if doc.current_patient and doc.current_patient in self._patients:
                    patient = self._patients[doc.current_patient]
                    self._treated_history.append({
                        "patient_id": patient.patient_id,
                        "severity": patient.severity,
                        "wait_time": patient.waiting_time,
                        "doctor_id": doc.doctor_id,
                        "treated_at": self._timestep,
                    })
                    del self._patients[doc.current_patient]

                # Update doctor fatigue (innovative feature #2)
                doc.patients_seen_today += 1
                # Fatigue grows logarithmically; resets aren't simulated here
                doc.fatigue_factor = 1.0 + 0.05 * min(doc.patients_seen_today, 15)

                doc.is_available = True
                doc.current_patient = None

    def _apply_action(self, action: Action, reward: Reward) -> Dict[str, Any]:
        """
        Assign patient to doctor based on the action.
        Returns a dict describing what happened.
        """
        result = {"assigned": False, "reason": "no_action"}

        if not action.patient_id or not self._queue:
            result["reason"] = "idle_or_empty_queue"
            return result

        # Validate patient exists and is waiting
        if action.patient_id not in self._queue:
            result["reason"] = "patient_not_in_queue"
            return result

        # Resolve doctor
        doctor_id = action.doctor_id
        if doctor_id is None:
            # Auto-assign: pick first available doctor
            available = [d for d in self._doctors.values() if d.is_available]
            if not available:
                result["reason"] = "no_doctors_available"
                return result
            doctor_id = available[0].doctor_id

        doc = self._doctors.get(doctor_id)
        if doc is None or not doc.is_available:
            result["reason"] = "doctor_unavailable"
            return result

        patient = self._patients[action.patient_id]

        # Remove from queue
        self._queue.remove(action.patient_id)
        patient.is_being_seen = True

        # Compute treatment duration (modulated by doctor fatigue)
        base_time = self._config["treatment_time_base"]
        treatment_duration = int(base_time * doc.fatigue_factor * (0.8 + self._rng.random() * 0.4))
        treatment_duration = max(1, treatment_duration)

        doc.is_available = False
        doc.current_patient = patient.patient_id
        doc.busy_until = self._timestep + treatment_duration

        # ── Reward: severity bonus ──
        # High severity + low wait → big bonus; low severity → small bonus
        severity_bonus = patient.severity * 1.0 - patient.waiting_time * 0.05
        severity_bonus = max(-2.0, min(5.0, severity_bonus))
        reward.severity_bonus = severity_bonus
        reward.total += severity_bonus

        result = {
            "assigned": True,
            "patient_id": patient.patient_id,
            "doctor_id": doctor_id,
            "severity": patient.severity,
            "wait_time": patient.waiting_time,
            "treatment_duration": treatment_duration,
        }
        return result

    def _tick_waiting_patients(self, reward: Reward):
        """
        Increment waiting times and apply emergency escalation.
        Innovative Feature #1: patients auto-escalate if waiting too long.
        """
        escalation_threshold = self._config["escalation_wait_threshold"]
        total_wait_penalty = 0.0
        total_escalation_penalty = 0.0
        total_critical_miss = 0.0

        for pid in self._queue:
            patient = self._patients[pid]
            patient.waiting_time += 1.0  # each step = 1 minute

            # Wait penalty: exponential for critical patients
            severity_weight = patient.severity / 5.0
            wait_penalty = -0.05 * severity_weight * (1 + patient.waiting_time / 30.0)
            total_wait_penalty += wait_penalty

            # Critical patient penalty (severity 4-5 waiting > 5 mins)
            if patient.severity >= 4 and patient.waiting_time > 5:
                total_critical_miss -= 0.2

            # Emergency escalation: bump severity if waiting too long
            if (
                patient.waiting_time > 0
                and patient.waiting_time % escalation_threshold == 0
                and patient.severity < 5
            ):
                patient.severity = min(5, patient.severity + 1)
                patient.escalation_count += 1
                escalation_penalty = -0.5 * patient.escalation_count
                total_escalation_penalty += escalation_penalty

        reward.wait_penalty = total_wait_penalty
        reward.critical_miss_penalty = total_critical_miss
        reward.escalation_penalty = total_escalation_penalty
        reward.total += total_wait_penalty + total_critical_miss + total_escalation_penalty

    def _handle_arrivals(self) -> List[str]:
        """
        Spawn new patients each step.
        Innovative Feature #3: random surge events.
        Returns list of new patient IDs.
        """
        new_ids = []

        # Check for surge event
        if self._rng.random() < self._config["surge_probability"]:
            surge_min, surge_max = self._config["surge_size"]
            surge_count = self._rng.randint(surge_min, surge_max)
            self._surge_active = True
            for _ in range(surge_count):
                # Surge patients tend to be more severe
                patient = self._spawn_patient(
                    force_severity=self._rng.choices([3, 4, 5], weights=[0.3, 0.4, 0.3])[0]
                )
                new_ids.append(patient.patient_id)
        else:
            self._surge_active = False
            # Normal arrival
            if self._rng.random() < self._config["base_arrival_prob"]:
                patient = self._spawn_patient()
                new_ids.append(patient.patient_id)

        return new_ids

    def _compute_idle_penalty(self) -> float:
        """Penalise idle doctors when patients are waiting."""
        idle_docs = sum(1 for d in self._doctors.values() if d.is_available)
        if idle_docs > 0 and len(self._queue) > 0:
            # Penalty scales with how many critical patients are waiting
            critical = sum(1 for pid in self._queue if self._patients[pid].severity >= 4)
            return -0.1 * idle_docs * (1 + critical * 0.5)
        return 0.0

    def _build_observation(self) -> Observation:
        """Construct the current Observation object."""
        waiting = [self._patients[pid] for pid in self._queue]
        avg_wait = (
            sum(p.waiting_time for p in waiting) / len(waiting)
            if waiting else 0.0
        )
        critical_count = sum(1 for p in waiting if p.severity >= 4)
        available_count = sum(1 for d in self._doctors.values() if d.is_available)

        return Observation(
            timestep=self._timestep,
            waiting_patients=waiting,
            active_doctors=list(self._doctors.values()),
            available_doctor_count=available_count,
            total_patients_treated=len(self._treated_history),
            average_waiting_time=round(avg_wait, 2),
            critical_patients_waiting=critical_count,
            surge_active=self._surge_active,
            task_id=self._task_id,
        )

    def _compute_score(self) -> float:
        """
        Deterministic score in [0.0, 1.0] for task grader.
        Considers:
          - Average wait time of treated patients
          - Critical patient response speed
          - Doctor utilisation
          - Escalation events (penalised)
        """
        if not self._treated_history:
            return 0.0

        # Metric 1: Average wait time (lower is better)
        avg_wait = sum(r["wait_time"] for r in self._treated_history) / len(self._treated_history)
        max_possible_wait = self._config["max_timesteps"]
        wait_score = max(0.0, 1.0 - avg_wait / max_possible_wait)

        # Metric 2: Critical patient priority
        critical_treated = [r for r in self._treated_history if r["severity"] >= 4]
        if critical_treated:
            avg_critical_wait = sum(r["wait_time"] for r in critical_treated) / len(critical_treated)
            critical_score = max(0.0, 1.0 - avg_critical_wait / 20.0)
        else:
            critical_score = 0.5  # Neutral if no critical patients

        # Metric 3: Throughput
        expected_throughput = self._config["max_timesteps"] * self._config["base_arrival_prob"]
        throughput_score = min(1.0, len(self._treated_history) / max(1.0, expected_throughput))

        # Metric 4: Escalation penalty
        all_escalations = sum(
            p.escalation_count
            for p in self._patients.values()
        ) + sum(
            self._treated_history[i].get("escalation_count", 0)
            for i in range(len(self._treated_history))
        )
        escalation_penalty = min(0.3, all_escalations * 0.02)

        # Weighted composite
        score = (
            0.35 * wait_score
            + 0.30 * critical_score
            + 0.35 * throughput_score
            - escalation_penalty
        )
        return round(max(0.0, min(1.0, score)), 4)
