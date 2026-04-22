"""
memory.py

Episode Memory & Reflection System for EDA OpenEnv Self-Improvement.

The agent reads its past performance before each episode and uses
it to adjust its strategy — implementing genuine self-improvement.

Memory stores:
    - What actions were taken
    - What mistakes were made (out-of-order, wrong task action)
    - What score was achieved
    - What lessons can be extracted
"""

import json
import os
from typing import List, Dict, Any
from dataclasses import dataclass, field, asdict


@dataclass
class EpisodeMemory:
    episode:         int
    task:            str
    level:           int
    score:           float
    steps:           int
    penalties:       int
    actions:         List[str]
    mistakes:        List[str]
    lesson:          str
    expert_feedback: str = ""


class MemoryBank:
    """
    Stores episode memories and generates reflection prompts
    for the agent to learn from past mistakes.

    Usage:
        memory = MemoryBank()
        memory.store(episode_result)
        prompt = memory.reflection_prompt(current_task)
    """

    def __init__(self, save_path: str = "memory_bank.json", max_memories: int = 20):
        self.save_path    = save_path
        self.max_memories = max_memories
        self.memories: List[EpisodeMemory] = self._load()

    # ─────────────────────────────────────────
    # Store & Retrieve
    # ─────────────────────────────────────────
    def store(self, episode: int, task: str, level: int, score: float,
              steps: int, penalties: int, actions: List[str],
              expert_feedback: str = "") -> EpisodeMemory:
        """Analyse episode results, extract lesson, store memory."""
        mistakes = self._extract_mistakes(actions, task, penalties)
        lesson   = self._extract_lesson(mistakes, score, task)

        mem = EpisodeMemory(
            episode=episode, task=task, level=level, score=score,
            steps=steps, penalties=penalties, actions=actions,
            mistakes=mistakes, lesson=lesson, expert_feedback=expert_feedback
        )
        self.memories.append(mem)

        # Keep only the most recent memories
        if len(self.memories) > self.max_memories:
            self.memories = self.memories[-self.max_memories:]

        self._save()
        return mem

    def recent(self, n: int = 5) -> List[EpisodeMemory]:
        """Return n most recent memories."""
        return self.memories[-n:]

    def task_memories(self, task: str, n: int = 3) -> List[EpisodeMemory]:
        """Return n most recent memories for a specific task."""
        filtered = [m for m in self.memories if m.task == task]
        return filtered[-n:]

    def best_score(self, task: str) -> float:
        """Return best score ever achieved for a task."""
        scores = [m.score for m in self.memories if m.task == task]
        return max(scores) if scores else 0.0

    def avg_score(self, task: str, last_n: int = 5) -> float:
        """Return average score for a task over last n attempts."""
        scores = [m.score for m in self.memories if m.task == task][-last_n:]
        return round(sum(scores) / len(scores), 4) if scores else 0.0

    def improving(self, task: str) -> bool:
        """Is the agent improving on this task?"""
        scores = [m.score for m in self.memories if m.task == task]
        if len(scores) < 2:
            return True
        return scores[-1] > scores[-2]

    # ─────────────────────────────────────────
    # Reflection Prompt Generation
    # ─────────────────────────────────────────
    def reflection_prompt(self, current_task: str, current_level: int) -> str:
        """
        Generate a reflection prompt for the agent to read before
        starting a new episode. Summarises past mistakes and lessons.
        """
        recent_all   = self.recent(3)
        task_mems    = self.task_memories(current_task, 3)
        best         = self.best_score(current_task)
        avg          = self.avg_score(current_task)
        is_improving = self.improving(current_task)

        lines = ["## 🧠 Your Memory & Self-Reflection\n"]

        # Overall performance
        lines.append(f"**Current Level:** {current_level} | "
                     f"**Best score on '{current_task}':** {best:.4f} | "
                     f"**Avg score:** {avg:.4f} | "
                     f"**Trend:** {'📈 Improving' if is_improving else '📉 Declining'}\n")

        # Recent mistakes
        all_mistakes = []
        for m in recent_all:
            all_mistakes.extend(m.mistakes)

        if all_mistakes:
            unique_mistakes = list(dict.fromkeys(all_mistakes))[:5]
            lines.append("**Recent mistakes to avoid:**")
            for mistake in unique_mistakes:
                lines.append(f"  ❌ {mistake}")
            lines.append("")

        # Lessons from task-specific memories
        if task_mems:
            lines.append(f"**Your lessons from past '{current_task}' episodes:**")
            for m in task_mems[-2:]:
                if m.lesson:
                    lines.append(f"  💡 Episode {m.episode} (score={m.score:.4f}): {m.lesson}")
            lines.append("")

        # Expert feedback if available
        expert_feedbacks = [m.expert_feedback for m in task_mems if m.expert_feedback]
        if expert_feedbacks:
            lines.append("**Expert feedback from previous attempts:**")
            for fb in expert_feedbacks[-2:]:
                lines.append(f"  👨‍🔬 {fb}")
            lines.append("")

        # Strategy recommendation
        lines.append("**Recommended strategy for this episode:**")
        lines.append(self._strategy_recommendation(current_task, all_mistakes, avg))

        return "\n".join(lines)

    # ─────────────────────────────────────────
    # Mistake & Lesson Extraction
    # ─────────────────────────────────────────
    PIPELINE = ["clean_data", "eda", "feature_engineering", "train_model"]
    TASK_ACTIONS = {
        "detect_missing":   "missing",
        "find_correlation": "correlation",
        "generate_insight": "insight",
    }

    def _extract_mistakes(self, actions: List[str], task: str, penalties: int) -> List[str]:
        mistakes = []
        completed = []

        for i, action in enumerate(actions):
            if action in self.PIPELINE:
                expected_idx = len([a for a in completed if a in self.PIPELINE])
                actual_idx   = self.PIPELINE.index(action)
                if actual_idx > expected_idx:
                    skipped = self.PIPELINE[expected_idx:actual_idx]
                    mistakes.append(f"Skipped {skipped} before running '{action}'")
                completed.append(action)
            elif action == actions.count(action) > 1:
                mistakes.append(f"Repeated action '{action}' unnecessarily")

        task_action = self.TASK_ACTIONS.get(task)
        if task_action and task_action not in actions:
            mistakes.append(f"Never ran task-specific action '{task_action}' for task '{task}'")

        pipeline_done = all(p in actions for p in self.PIPELINE)
        if not pipeline_done:
            missing_steps = [p for p in self.PIPELINE if p not in actions]
            mistakes.append(f"Did not complete pipeline — missing: {missing_steps}")

        if penalties > 0:
            mistakes.append(f"Received {penalties} out-of-order penalty/penalties")

        return mistakes

    def _extract_lesson(self, mistakes: List[str], score: float, task: str) -> str:
        if not mistakes and score >= 0.7:
            return f"Good execution on '{task}' — maintain this strategy."
        if not mistakes and score < 0.5:
            return f"Pipeline followed correctly but task score was low — improve '{self.TASK_ACTIONS.get(task)}' action quality."
        if mistakes:
            primary = mistakes[0]
            if "Skipped" in primary:
                return f"Always follow the full pipeline order before attempting task actions."
            if "Never ran" in primary:
                return f"After completing the pipeline, always run the task-specific action."
            if "Repeated" in primary:
                return f"Avoid repeating the same action — each step should be taken once."
        return f"Focus on completing the pipeline in order, then the task-specific action."

    def _strategy_recommendation(self, task: str, mistakes: List[str], avg: float) -> str:
        task_action = self.TASK_ACTIONS.get(task, "unknown")
        base = (f"  1. Follow pipeline: clean_data → eda → feature_engineering → train_model\n"
                f"  2. Then run: {task_action}\n"
                f"  3. Do not repeat actions or skip steps")

        if avg < 0.3:
            return base + "\n  4. Focus on getting the pipeline right — don't rush to the task action"
        elif avg < 0.6:
            return base + f"\n  4. You're getting the pipeline right — focus on quality of '{task_action}'"
        else:
            return base + "\n  4. Excellent — maintain precision and avoid penalties"

    # ─────────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────────
    def _save(self):
        with open(self.save_path, "w") as f:
            json.dump([asdict(m) for m in self.memories], f, indent=2)

    def _load(self) -> List[EpisodeMemory]:
        if not os.path.exists(self.save_path):
            return []
        try:
            with open(self.save_path) as f:
                data = json.load(f)
            return [EpisodeMemory(**d) for d in data]
        except Exception:
            return []

    def clear(self):
        self.memories = []
        if os.path.exists(self.save_path):
            os.remove(self.save_path)