"""
expert.py

Simulated Expert-in-the-Loop for EDA OpenEnv Self-Improvement.
Targets the Snorkel AI bonus prize theme:
"Simulated Experts-in-the-Loop: Environment that simulates interactions
with real subject-matter experts, with changing requirements / preferences."

The expert:
    - Evaluates the agent's EDA work each episode
    - Gives specific, actionable feedback
    - Changes requirements dynamically (simulating real expert behaviour)
    - Has a "preference profile" that shifts over time
    - Can be skeptical, encouraging, or demanding depending on history
"""

import random
import json
import os
from typing import Dict, Any, List
from dataclasses import dataclass, field, asdict

import pandas as pd


# ─────────────────────────────────────────
# Expert Personas — each has different
# preferences and feedback styles
# ─────────────────────────────────────────
EXPERT_PERSONAS = {
    "strict_statistician": {
        "name":       "Dr. Chen (Statistician)",
        "style":      "strict",
        "priorities": ["correlation", "statistical_significance", "distribution"],
        "phrases": {
            "good":  ["Statistically sound.", "The correlation analysis is rigorous.", "Well-structured pipeline."],
            "bad":   ["Insufficient statistical evidence.", "You skipped correlation analysis.", "Pipeline order matters."],
            "improve": ["Show me p-values.", "Check for multicollinearity.", "Validate your assumptions."],
        }
    },
    "pragmatic_engineer": {
        "name":       "Alex (Data Engineer)",
        "style":      "pragmatic",
        "priorities": ["missing_values", "data_quality", "efficiency"],
        "phrases": {
            "good":  ["Clean and efficient.", "Good data quality checks.", "Pipeline ran smoothly."],
            "bad":   ["Missing value handling is incomplete.", "Too many repeated steps.", "Data quality check failed."],
            "improve": ["Handle NaNs before analysis.", "Reduce redundant steps.", "Validate dtypes first."],
        }
    },
    "curious_analyst": {
        "name":       "Maya (Business Analyst)",
        "style":      "curious",
        "priorities": ["insights", "business_value", "storytelling"],
        "phrases": {
            "good":  ["Great insight!", "This tells a clear story.", "Business-relevant findings."],
            "bad":   ["The insight lacks business context.", "What does this mean for the business?", "Too technical, not actionable."],
            "improve": ["Quantify the business impact.", "Tell me what this means in plain English.", "Focus on actionable findings."],
        }
    },
}


@dataclass
class ExpertRequirement:
    episode:     int
    persona:     str
    task:        str
    requirement: str
    bonus_hint:  str


@dataclass
class ExpertFeedback:
    episode:       int
    persona:       str
    score_modifier: float    # -0.1 to +0.1 adjustment to final score
    feedback:      str
    new_requirement: str
    satisfied:     bool


class SimulatedExpert:
    """
    Simulates a subject-matter expert who evaluates EDA work,
    gives feedback, and dynamically changes requirements.

    This implements the Snorkel AI bonus:
    'Simulated Experts-in-the-Loop with changing requirements/preferences'
    """

    def __init__(self, save_path: str = "expert_state.json"):
        self.save_path     = save_path
        self.episode_count = 0
        self.current_persona_key = "pragmatic_engineer"
        self.feedback_history: List[ExpertFeedback] = []
        self.requirement_history: List[ExpertRequirement] = []
        self._load()

    # ─────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────
    def get_requirement(self, task: str, episode: int) -> ExpertRequirement:
        """
        Get the expert's requirement for this episode.
        Requirements change dynamically based on history.
        """
        self._maybe_switch_persona(episode)

        persona   = EXPERT_PERSONAS[self.current_persona_key]
        priority  = self._current_priority(task)
        req_text  = self._generate_requirement(task, priority, episode)
        hint      = self._generate_hint(task, priority)

        req = ExpertRequirement(
            episode     = episode,
            persona     = persona["name"],
            task        = task,
            requirement = req_text,
            bonus_hint  = hint,
        )
        self.requirement_history.append(req)
        self._save()
        return req

    def evaluate(self, episode: int, task: str, actions: List[str],
                 score: float, df: pd.DataFrame) -> ExpertFeedback:
        """
        Expert evaluates the agent's work and gives feedback.
        May adjust the score slightly based on expert priorities.
        """
        persona      = EXPERT_PERSONAS[self.current_persona_key]
        priority     = self._current_priority(task)
        satisfied    = self._check_satisfied(task, actions, priority, score, df)
        modifier     = self._score_modifier(satisfied, score)
        feedback_txt = self._generate_feedback(task, actions, priority, satisfied, score, persona)
        next_req     = self._generate_next_requirement(task, satisfied, priority)

        fb = ExpertFeedback(
            episode          = episode,
            persona          = persona["name"],
            score_modifier   = modifier,
            feedback         = feedback_txt,
            new_requirement  = next_req,
            satisfied        = satisfied,
        )
        self.feedback_history.append(fb)
        self.episode_count += 1
        self._save()
        return fb

    def current_expert_name(self) -> str:
        return EXPERT_PERSONAS[self.current_persona_key]["name"]

    def expert_prompt(self, task: str, episode: int) -> str:
        """
        Returns the expert's requirement as a prompt string
        to inject into the agent's context.
        """
        req = self.get_requirement(task, episode)
        recent_fb = self.feedback_history[-2:] if self.feedback_history else []

        lines = [
            f"## 👨‍🔬 Expert-in-the-Loop: {req.persona}",
            f"",
            f"**This episode's requirement:** {req.requirement}",
            f"**Bonus hint:** {req.bonus_hint}",
        ]

        if recent_fb:
            lines.append("\n**Expert's recent feedback:**")
            for fb in recent_fb:
                icon = "✅" if fb.satisfied else "❌"
                lines.append(f"  {icon} Episode {fb.episode}: {fb.feedback}")
            lines.append(f"\n**Expert now expects:** {recent_fb[-1].new_requirement}")

        return "\n".join(lines)

    # ─────────────────────────────────────────
    # Internal Logic
    # ─────────────────────────────────────────
    def _maybe_switch_persona(self, episode: int):
        """Switch expert persona every 5 episodes to simulate changing requirements."""
        if episode > 0 and episode % 5 == 0:
            personas      = list(EXPERT_PERSONAS.keys())
            current_idx   = personas.index(self.current_persona_key)
            self.current_persona_key = personas[(current_idx + 1) % len(personas)]

    def _current_priority(self, task: str) -> str:
        persona   = EXPERT_PERSONAS[self.current_persona_key]
        priorities = persona["priorities"]
        # Pick priority based on task
        if task == "detect_missing":
            return next((p for p in priorities if "missing" in p or "quality" in p), priorities[0])
        elif task == "find_correlation":
            return next((p for p in priorities if "correlation" in p or "statistical" in p), priorities[0])
        else:
            return next((p for p in priorities if "insight" in p or "story" in p or "business" in p), priorities[0])

    def _check_satisfied(self, task: str, actions: List[str],
                         priority: str, score: float, df: pd.DataFrame) -> bool:
        """Check if expert requirements were met."""
        task_actions = {"detect_missing": "missing", "find_correlation": "correlation", "generate_insight": "insight"}
        task_action  = task_actions.get(task, "")

        pipeline_done = all(a in actions for a in ["clean_data", "eda", "feature_engineering", "train_model"])
        task_done     = task_action in actions

        if not pipeline_done or not task_done:
            return False
        if score < 0.35:
            return False
        return True

    def _score_modifier(self, satisfied: bool, score: float) -> float:
        """Expert adjusts score slightly based on satisfaction."""
        if satisfied and score >= 0.6:
            return round(random.uniform(0.02, 0.06), 4)   # bonus for good work
        elif not satisfied:
            return round(random.uniform(-0.06, -0.02), 4)  # penalty for poor work
        return 0.0

    def _generate_requirement(self, task: str, priority: str, episode: int) -> str:
        reqs = {
            "detect_missing": [
                "Identify ALL columns with missing values and report exact counts.",
                "Focus on missing value patterns — are they random or systematic?",
                "Report the percentage of missing data per column.",
                "Check if missing values correlate with any other feature.",
            ],
            "find_correlation": [
                "Find the strongest correlation pair and report the exact coefficient.",
                "Identify ALL correlation pairs above 0.5.",
                "Check for negative correlations as well as positive ones.",
                "Focus on correlations relevant to the 'salary' or 'score' column.",
            ],
            "generate_insight": [
                "Generate an insight that mentions at least 3 specific numeric values.",
                "The insight must reference at least 2 column names explicitly.",
                "Focus the insight on business implications, not just statistics.",
                "Identify the most surprising pattern in the data.",
            ],
        }
        options = reqs.get(task, ["Complete the task thoroughly."])
        # Cycle through requirements based on episode
        return options[episode % len(options)]

    def _generate_hint(self, task: str, priority: str) -> str:
        hints = {
            "detect_missing": "Run 'missing' action after completing the full pipeline for best results.",
            "find_correlation": "The 'correlation' action returns a full matrix — focus on the highest absolute value.",
            "generate_insight": "A good insight references actual column names and specific numbers from the data.",
        }
        return hints.get(task, "Follow the pipeline, then execute the task-specific action.")

    def _generate_feedback(self, task: str, actions: List[str], priority: str,
                           satisfied: bool, score: float, persona: dict) -> str:
        if satisfied:
            phrase = random.choice(persona["phrases"]["good"])
            return f"{phrase} Score: {score:.4f}. Pipeline was {'complete' if all(a in actions for a in ['clean_data','eda','feature_engineering','train_model']) else 'incomplete'}."
        else:
            phrase = random.choice(persona["phrases"]["bad"])
            improve = random.choice(persona["phrases"]["improve"])
            return f"{phrase} {improve} Score: {score:.4f}."

    def _generate_next_requirement(self, task: str, satisfied: bool, priority: str) -> str:
        if satisfied:
            return f"Good work. Next time, go deeper — provide more specific analysis for '{task}'."
        else:
            return f"For '{task}': complete the full pipeline first, then execute the task-specific action."

    # ─────────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────────
    def _save(self):
        state = {
            "episode_count":       self.episode_count,
            "current_persona_key": self.current_persona_key,
            "feedback_history":    [asdict(f) for f in self.feedback_history[-20:]],
        }
        with open(self.save_path, "w") as f:
            json.dump(state, f, indent=2)

    def _load(self):
        if not os.path.exists(self.save_path):
            return
        try:
            with open(self.save_path) as f:
                state = json.load(f)
            self.episode_count       = state.get("episode_count", 0)
            self.current_persona_key = state.get("current_persona_key", "pragmatic_engineer")
            self.feedback_history    = [ExpertFeedback(**f) for f in state.get("feedback_history", [])]
        except Exception:
            pass

    def reset(self):
        self.episode_count       = 0
        self.current_persona_key = "pragmatic_engineer"
        self.feedback_history    = []
        self.requirement_history = []
        if os.path.exists(self.save_path):
            os.remove(self.save_path)