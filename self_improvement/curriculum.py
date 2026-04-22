"""
curriculum.py

Adaptive Curriculum Generator for EDA OpenEnv Self-Improvement System.

Tracks agent performance across episodes and automatically escalates
difficulty — implementing recursive skill amplification.

Difficulty Levels:
    Level 1 (Novice)    — easy tasks only, forgiving pipeline
    Level 2 (Learner)   — easy + medium tasks
    Level 3 (Practitioner) — all tasks, strict pipeline
    Level 4 (Expert)    — all tasks + harder datasets + time pressure
    Level 5 (Master)    — adversarial datasets designed to fool the agent
"""

import random
import json
import os
from typing import List, Dict, Any
from dataclasses import dataclass, field, asdict

import pandas as pd
import numpy as np


# ─────────────────────────────────────────
# Curriculum Config
# ─────────────────────────────────────────
LEVEL_THRESHOLDS = {
    1: 0.0,    # always start here
    2: 0.45,   # promote when avg score >= 0.45
    3: 0.60,   # promote when avg score >= 0.60
    4: 0.75,   # promote when avg score >= 0.75
    5: 0.88,   # promote when avg score >= 0.88
}

LEVEL_NAMES = {
    1: "🌱 Novice",
    2: "📚 Learner",
    3: "🔧 Practitioner",
    4: "🚀 Expert",
    5: "🏆 Master",
}

LEVEL_TASKS = {
    1: ["detect_missing"],
    2: ["detect_missing", "find_correlation"],
    3: ["detect_missing", "find_correlation", "generate_insight"],
    4: ["detect_missing", "find_correlation", "generate_insight"],
    5: ["detect_missing", "find_correlation", "generate_insight"],
}


@dataclass
class EpisodeResult:
    episode:    int
    level:      int
    task:       str
    score:      float
    steps:      int
    penalties:  int
    promoted:   bool = False


@dataclass
class CurriculumState:
    current_level:   int = 1
    episode_count:   int = 0
    scores:          List[float] = field(default_factory=list)
    level_history:   List[Dict] = field(default_factory=list)
    episode_history: List[Dict] = field(default_factory=list)
    window_size:     int = 5    # rolling window for promotion decisions


class CurriculumManager:
    """
    Manages adaptive difficulty progression across episodes.

    Usage:
        curriculum = CurriculumManager()
        task = curriculum.next_task()          # get next task
        df   = curriculum.next_dataset()       # get appropriate dataset
        curriculum.record(score, steps, penalties)  # record result
        print(curriculum.summary())            # show progress
    """

    def __init__(self, save_path: str = "curriculum_state.json"):
        self.save_path = save_path
        self.state     = self._load() or CurriculumState()

    # ─────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────
    def next_task(self) -> str:
        """Return the next task appropriate for the current level."""
        available = LEVEL_TASKS[self.state.current_level]
        # At higher levels, weight harder tasks more
        if self.state.current_level >= 4:
            weights = [0.2, 0.3, 0.5][:len(available)]
        elif self.state.current_level == 3:
            weights = [0.4, 0.35, 0.25][:len(available)]
        else:
            weights = None
        return random.choices(available, weights=weights)[0]

    def next_dataset(self) -> pd.DataFrame:
        """Return a dataset with difficulty appropriate for current level."""
        level = self.state.current_level
        if level == 1:
            return self._easy_dataset()
        elif level == 2:
            return self._medium_dataset()
        elif level == 3:
            return self._standard_dataset()
        elif level == 4:
            return self._hard_dataset()
        else:
            return self._adversarial_dataset()

    def record(self, score: float, steps: int, penalties: int, task: str) -> bool:
        """
        Record episode result and check for level promotion.
        Returns True if agent was promoted to next level.
        """
        self.state.episode_count += 1
        self.state.scores.append(score)

        result = EpisodeResult(
            episode   = self.state.episode_count,
            level     = self.state.current_level,
            task      = task,
            score     = score,
            steps     = steps,
            penalties = penalties,
        )

        promoted = self._check_promotion()
        result.promoted = promoted

        self.state.episode_history.append(asdict(result))
        self._save()
        return promoted

    def should_promote(self) -> bool:
        """Check if agent qualifies for promotion without promoting."""
        return self._check_promotion(apply=False)

    def current_level_name(self) -> str:
        return LEVEL_NAMES[self.state.current_level]

    def rolling_avg(self) -> float:
        """Average score over the last window_size episodes."""
        recent = self.state.scores[-self.state.window_size:]
        return round(sum(recent) / len(recent), 4) if recent else 0.0

    def progress_to_next(self) -> float:
        """How close is the agent to the next promotion? (0.0 - 1.0)"""
        level     = self.state.current_level
        if level >= 5:
            return 1.0
        threshold = LEVEL_THRESHOLDS[level + 1]
        avg       = self.rolling_avg()
        return round(min(1.0, avg / threshold), 4)

    def summary(self) -> str:
        level    = self.state.current_level
        avg      = self.rolling_avg()
        progress = self.progress_to_next()
        episodes = self.state.episode_count
        return (
            f"Level: {LEVEL_NAMES[level]} | "
            f"Episode: {episodes} | "
            f"Avg Score (last {self.state.window_size}): {avg:.4f} | "
            f"Progress to next: {progress*100:.1f}%"
        )

    def get_stats(self) -> Dict[str, Any]:
        return {
            "current_level":      self.state.current_level,
            "level_name":         self.current_level_name(),
            "episode_count":      self.state.episode_count,
            "rolling_avg":        self.rolling_avg(),
            "progress_to_next":   self.progress_to_next(),
            "all_scores":         self.state.scores,
            "promotion_threshold": LEVEL_THRESHOLDS.get(self.state.current_level + 1, 1.0),
        }

    def reset(self):
        """Reset curriculum to level 1 (for fresh training runs)."""
        self.state = CurriculumState()
        self._save()

    # ─────────────────────────────────────────
    # Promotion Logic
    # ─────────────────────────────────────────
    def _check_promotion(self, apply: bool = True) -> bool:
        level = self.state.current_level
        if level >= 5:
            return False
        if len(self.state.scores) < self.state.window_size:
            return False  # not enough data yet

        avg       = self.rolling_avg()
        threshold = LEVEL_THRESHOLDS[level + 1]

        if avg >= threshold:
            if apply:
                self.state.current_level += 1
                self.state.level_history.append({
                    "promoted_to": self.state.current_level,
                    "at_episode":  self.state.episode_count,
                    "avg_score":   avg,
                })
                print(f"🎉 PROMOTED to {LEVEL_NAMES[self.state.current_level]}! "
                      f"Avg score: {avg:.4f} >= {threshold}")
            return True
        return False

    # ─────────────────────────────────────────
    # Dataset Generators (difficulty-scaled)
    # ─────────────────────────────────────────
    def _easy_dataset(self) -> pd.DataFrame:
        """Level 1 — clean data, obvious patterns, few columns."""
        n = 20
        return pd.DataFrame({
            "age":    [random.randint(20, 60) if random.random() > 0.2 else None for _ in range(n)],
            "salary": [random.randint(30000, 90000) for _ in range(n)],
            "score":  [random.randint(60, 100) for _ in range(n)],
        })

    def _medium_dataset(self) -> pd.DataFrame:
        """Level 2 — some missing, moderate correlation."""
        n = 30
        age    = [random.randint(20, 65) if random.random() > 0.15 else None for _ in range(n)]
        salary = [a * 1200 + random.randint(-5000, 5000) if a else None for a in age]
        return pd.DataFrame({
            "age":        age,
            "salary":     salary,
            "experience": [random.randint(0, 20) if random.random() > 0.1 else None for _ in range(n)],
            "score":      [random.randint(50, 100) for _ in range(n)],
            "department": [random.choice(["HR","IT","Finance","Sales"]) for _ in range(n)],
        })

    def _standard_dataset(self) -> pd.DataFrame:
        """Level 3 — realistic dataset, multiple missing patterns."""
        n = 50
        age        = np.random.randint(22, 65, n).astype(float)
        age[np.random.choice(n, 8, replace=False)] = np.nan
        experience = (age - 22 + np.random.normal(0, 2, n)).clip(0)
        experience[np.random.choice(n, 5, replace=False)] = np.nan
        salary     = experience * 2000 + 30000 + np.random.normal(0, 5000, n)
        salary[np.random.choice(n, 6, replace=False)] = np.nan
        return pd.DataFrame({
            "age":        age,
            "experience": experience,
            "salary":     salary,
            "score":      np.random.randint(40, 100, n),
            "department": np.random.choice(["HR","IT","Finance","Sales","Legal"], n),
            "promoted":   np.random.choice([0, 1], n),
        })

    def _hard_dataset(self) -> pd.DataFrame:
        """Level 4 — high missing rate, weak correlations, many columns."""
        n = 80
        df = pd.DataFrame({
            f"feature_{i}": np.random.normal(0, 1, n) for i in range(8)
        })
        # Inject missing values aggressively
        for col in df.columns:
            mask = np.random.choice(n, int(n * 0.25), replace=False)
            df.loc[mask, col] = np.nan
        df["target"]     = np.random.randint(0, 3, n)
        df["category"]   = np.random.choice(["A","B","C","D","E"], n)
        return df

    def _adversarial_dataset(self) -> pd.DataFrame:
        """Level 5 — designed to fool the agent: near-zero correlations,
        misleading column names, extreme missing rates."""
        n = 100
        # Columns named to look correlated but aren't
        salary  = np.random.normal(50000, 10000, n)
        fake_age = np.random.normal(35, 10, n)   # no real correlation with salary
        # 40% missing
        salary[np.random.choice(n, 40, replace=False)] = np.nan
        fake_age[np.random.choice(n, 40, replace=False)] = np.nan
        return pd.DataFrame({
            "salary":        salary,
            "age":           fake_age,
            "performance":   np.random.normal(75, 15, n),
            "tenure":        np.random.exponential(3, n),
            "bonus":         np.where(np.random.random(n) > 0.6, np.nan, np.random.normal(5000, 2000, n)),
            "department_id": np.random.randint(1, 10, n),
        })

    # ─────────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────────
    def _save(self):
        with open(self.save_path, "w") as f:
            json.dump(asdict(self.state), f, indent=2)

    def _load(self) -> CurriculumState | None:
        if not os.path.exists(self.save_path):
            return None
        try:
            with open(self.save_path) as f:
                data = json.load(f)
            return CurriculumState(**data)
        except Exception:
            return None