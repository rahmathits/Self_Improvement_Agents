from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel

from openenv.core import Action as BaseAction, Observation as BaseObservation


# ─────────────────────────────────────────
# Action
# ─────────────────────────────────────────
class AdvanceAgentAction(BaseAction):
    action_type: str = "clean_data"


# ─────────────────────────────────────────
# Observation
# ─────────────────────────────────────────
class AdvanceAgentObservation(BaseObservation):
    dataset_head: List[Dict]     = []
    columns:      List[str]      = []
    stats:        Dict[str, Any] = {}
    history:      List[str]      = []
    task:         str            = ""
    objective:    str            = ""
    difficulty:   str            = ""

    # ── Round 2: Self-improvement metadata ──────────────────
    # Included in every observation so agents can read curriculum state
    curriculum_level:      int   = 1
    curriculum_level_name: str   = "🌱 Novice"
    episode_number:        int   = 0
    rolling_avg_score:     float = 0.0
    injection_detected:    bool  = False   # True if dataset contains injections


# Aliases for backward compatibility
Observation = AdvanceAgentObservation
Action      = AdvanceAgentAction


# ─────────────────────────────────────────
# Reward — internal use only
# ─────────────────────────────────────────
class Reward(BaseModel):
    score:      float
    feedback:   str
    is_penalty: bool = False