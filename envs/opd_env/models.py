"""
Typed Pydantic models for the OPD Queue Optimization Environment.
Defines Observation, Action, and Reward types as required by OpenEnv spec.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class Patient(BaseModel):
    """Represents a patient in the OPD system."""
    patient_id: str
    severity: int = Field(..., ge=1, le=5, description="Severity level 1 (mild) to 5 (critical)")
    waiting_time: float = Field(default=0.0, description="Time waited in minutes")
    arrival_time: float = Field(..., description="Simulation timestep of arrival")
    is_being_seen: bool = Field(default=False, description="Whether patient is currently with a doctor")
    original_severity: int = Field(..., description="Severity at time of arrival (before escalation)")
    escalation_count: int = Field(default=0, description="Number of severity escalations")

    class Config:
        json_schema_extra = {
            "example": {
                "patient_id": "P001",
                "severity": 3,
                "waiting_time": 15.0,
                "arrival_time": 10.0,
                "is_being_seen": False,
                "original_severity": 2,
                "escalation_count": 1,
            }
        }


class Doctor(BaseModel):
    """Represents a doctor in the OPD system."""
    doctor_id: str
    is_available: bool = Field(default=True)
    current_patient: Optional[str] = Field(default=None, description="Patient ID being treated")
    patients_seen_today: int = Field(default=0, description="Count of patients treated (fatigue tracker)")
    fatigue_factor: float = Field(default=1.0, description="1.0 = normal speed; increases with fatigue")
    busy_until: float = Field(default=0.0, description="Timestep when doctor becomes free")

    class Config:
        json_schema_extra = {
            "example": {
                "doctor_id": "D01",
                "is_available": True,
                "current_patient": None,
                "patients_seen_today": 5,
                "fatigue_factor": 1.2,
                "busy_until": 0.0,
            }
        }


class Observation(BaseModel):
    """
    OpenEnv Observation model.
    Captures a full snapshot of the OPD environment at any timestep.
    """
    timestep: int = Field(..., description="Current simulation timestep")
    waiting_patients: List[Patient] = Field(default_factory=list, description="Patients in queue")
    active_doctors: List[Doctor] = Field(default_factory=list, description="All doctor states")
    available_doctor_count: int = Field(..., description="Number of free doctors right now")
    total_patients_treated: int = Field(default=0, description="Cumulative treated count")
    average_waiting_time: float = Field(default=0.0, description="Mean wait time of queue")
    critical_patients_waiting: int = Field(default=0, description="Severity 4-5 patients in queue")
    surge_active: bool = Field(default=False, description="Whether a patient surge is happening")
    task_id: str = Field(default="easy", description="Current task identifier")

    class Config:
        json_schema_extra = {
            "example": {
                "timestep": 42,
                "waiting_patients": [],
                "active_doctors": [],
                "available_doctor_count": 2,
                "total_patients_treated": 18,
                "average_waiting_time": 12.5,
                "critical_patients_waiting": 1,
                "surge_active": False,
                "task_id": "medium",
            }
        }


class Action(BaseModel):
    """
    OpenEnv Action model.
    Describes which patient to assign to which doctor.
    """
    patient_id: Optional[str] = Field(
        default=None,
        description="Patient ID to be seen next. None = let doctors idle."
    )
    doctor_id: Optional[str] = Field(
        default=None,
        description="Doctor ID to handle the patient. None = auto-assign first available."
    )
    priority_override: bool = Field(
        default=False,
        description="Emergency override: skips normal queue and treats immediately."
    )

    class Config:
        json_schema_extra = {
            "example": {
                "patient_id": "P005",
                "doctor_id": "D02",
                "priority_override": False,
            }
        }


class Reward(BaseModel):
    """
    OpenEnv Reward model.
    Provides a decomposed, informative reward signal at every step.
    """
    total: float = Field(..., description="Overall scalar reward for this step")
    severity_bonus: float = Field(default=0.0, description="Bonus for treating high-severity patients quickly")
    wait_penalty: float = Field(default=0.0, description="Penalty for long waiting times in queue")
    idle_penalty: float = Field(default=0.0, description="Penalty for idle doctors when patients wait")
    critical_miss_penalty: float = Field(default=0.0, description="Heavy penalty for ignoring critical patients")
    efficiency_bonus: float = Field(default=0.0, description="Bonus for high throughput")
    escalation_penalty: float = Field(default=0.0, description="Penalty when patients escalate due to long waits")

    class Config:
        json_schema_extra = {
            "example": {
                "total": 1.5,
                "severity_bonus": 2.0,
                "wait_penalty": -0.3,
                "idle_penalty": 0.0,
                "critical_miss_penalty": 0.0,
                "efficiency_bonus": 0.5,
                "escalation_penalty": -0.7,
            }
        }
