"""
inference.py — Self-Improving EDA Agent
===================================
MANDATORY environment variables:
    API_BASE_URL     The API endpoint for the LLM
    MODEL_NAME       The model identifier
    HF_TOKEN         Your Hugging Face API key

Self-improvement loop:
    1. Curriculum picks task + dataset based on current skill level
    2. Memory provides reflection from past episodes
    3. Expert provides dynamic requirements
    4. Agent runs episode with full context
    5. Results recorded → curriculum may promote → memory updated → expert evaluates
    6. Repeat with harder challenges

STDOUT FORMAT:
    [START] task=<task> env=eda_openenv model=<model>
    [STEP]  step=<n> action=<action> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...>
"""

import os
import re
import json
import argparse
from typing import List, Optional

from openai import OpenAI


# from server.Advance_agent_environment import AdvanceAgentEnvironment as EDAEnv
# #  TASKS, TASK_ACTION_MAP
# from models import AdvanceAgentAction as Action
# #Reward
# from pipeline import validate_action, apply_order_bonus, PIPELINE, get_completed_actions
# from Curriculum import CurriculumManager
# from Self_Agent.Advance_agent.self_imrovement.memory import MemoryBank
# from Self_Agent.Advance_agent.self_imrovement.expert import SimulatedExpert


# To this:
from self_improvement.curriculum import CurriculumManager
from self_improvement.memory import MemoryBank
from self_improvement.expert import SimulatedExpert
from self_improvement.injection_detector import InjectionDetector

# ─────────────────────────────────────────
# Config
# ─────────────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
API_KEY      = os.getenv("HF_TOKEN") or os.getenv("API_KEY", "")
MODEL_NAME   = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
BENCHMARK    = "eda_openenv_selfplay"

MAX_STEPS               = 10
TEMPERATURE             = 0.0
MAX_TOKENS              = 200
SUCCESS_SCORE_THRESHOLD = 0.35

VALID_ACTIONS = [
    "clean_data", "eda", "feature_engineering", "train_model",
    "missing", "correlation", "insight",
]

SYSTEM_PROMPT = """You are a self-improving EDA agent. You have access to your past performance history and expert feedback.

Your goal is to learn from mistakes and improve across episodes.

Pipeline order (must follow strictly):
1. clean_data
2. eda
3. feature_engineering
4. train_model
5. Then: task-specific action

Task actions:
- detect_missing   → missing
- find_correlation → correlation
- generate_insight → insight

Read your memory and expert requirements carefully before deciding.
Respond ONLY with JSON: {"action": "<action_name>", "reason": "<one sentence>"}"""


# ─────────────────────────────────────────
# Structured logging
# ─────────────────────────────────────────
def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error or 'null'}", flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


def _safe(value) -> float:
    try:
        f = float(value) if value is not None else 0.5
    except (TypeError, ValueError):
        f = 0.5
    return round(max(0.02, min(0.98, f)), 4)


# ─────────────────────────────────────────
# Self-Improving LLM Agent
# ─────────────────────────────────────────
class SelfImprovingAgent:

    def __init__(self, memory: MemoryBank, expert: SimulatedExpert):
        if not API_KEY:
            print("[warn] HF_TOKEN not set", flush=True)
        self.client  = OpenAI(base_url=API_BASE_URL, api_key=API_KEY or "dummy")
        self.model   = MODEL_NAME
        self.memory  = memory
        self.expert  = expert

    def select_action(self, obs, history: list, episode: int) -> tuple[str, str]:
        completed          = get_completed_actions(history)
        next_pipeline_step = next((s for s in PIPELINE if s not in completed), "pipeline complete")

        # Build rich context with memory + expert
        reflection     = self.memory.reflection_prompt(obs.task, 1)
        expert_context = self.expert.expert_prompt(obs.task, episode)

        user_message = f"""{reflection}

{expert_context}

## Current Episode Observation
Task     : {obs.task}
Columns  : {obs.columns}
History  : {obs.history}
Completed: {completed}
Next step: {next_pipeline_step}

Dataset preview:
{json.dumps(obs.dataset_head[:3], indent=2)}

Based on your memory and expert requirements, what is the best action?"""

        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                stream=False,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_message},
                ],
            )
            raw = completion.choices[0].message.content or ""
        except Exception as exc:
            print(f"[DEBUG] Model error: {exc}", flush=True)
            if next_pipeline_step != "pipeline complete":
                return next_pipeline_step, "fallback"
            return TASK_ACTION_MAP.get(obs.task, "missing"), "fallback"

        try:
            clean  = re.sub(r"```json|```", "", raw).strip()
            parsed = json.loads(clean)
            action = parsed.get("action", "").strip()
            reason = parsed.get("reason", "")
            if action not in VALID_ACTIONS:
                action = next_pipeline_step if next_pipeline_step != "pipeline complete" else TASK_ACTION_MAP.get(obs.task, "missing")
                reason = "fallback"
        except json.JSONDecodeError:
            action = next_pipeline_step if next_pipeline_step != "pipeline complete" else TASK_ACTION_MAP.get(obs.task, "missing")
            reason = "fallback"

        return action, reason


# ─────────────────────────────────────────
# Episode Runner
# ─────────────────────────────────────────
def run_episode(env: EDAEnv, agent: SelfImprovingAgent,
                task_override: dict, episode: int) -> dict:
    obs = env.reset()
    env._task = task_override.copy()
    obs = env._get_obs()

    history  = []
    rewards  = []
    step     = 0
    done     = False
    success  = False

    log_start(task=obs.task, env=BENCHMARK, model=MODEL_NAME)

    try:
        for step_num in range(1, MAX_STEPS + 1):
            if done:
                break

            action_type, reason = agent.select_action(obs, history, episode)
            penalty = validate_action(action_type, history)

            if penalty:
                raw_reward = _safe(penalty.score)
                error      = "out-of-order"
            else:
                action     = Action(action_type=action_type)
                obs        = env.step(action)
                done       = obs.done
                r          = apply_order_bonus(action_type, history,
                    Reward(score=_safe(obs.reward), feedback="", is_penalty=False))
                raw_reward = _safe(r.score)
                error      = None

            rewards.append(raw_reward)
            step = step_num
            log_step(step=step_num, action=action_type, reward=raw_reward, done=done, error=error)

            history.append({
                "action":     action_type,
                "reward":     raw_reward,
                "is_penalty": penalty is not None,
                "done":       done,
            })

        score   = _safe(sum(rewards) / len(rewards)) if rewards else 0.5
        success = score >= SUCCESS_SCORE_THRESHOLD

    finally:
        log_end(success=success, steps=step, score=score, rewards=rewards)

    return {
        "task":      env._task["name"],
        "score":     score,
        "steps":     step,
        "success":   success,
        "rewards":   rewards,
        "penalties": sum(1 for h in history if h["is_penalty"]),
        "actions":   [h["action"] for h in history],
    }


# ─────────────────────────────────────────
# Main Self-Play Loop
# ─────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="EDA OpenEnv — Self-Improving Agent")
    parser.add_argument("--episodes",   type=int, default=9,  help="Total episodes to run (default: 9 = 3 per task)")
    parser.add_argument("--steps",      type=int, default=10, help="Max steps per episode")
    parser.add_argument("--reset",      action="store_true",  help="Reset curriculum and memory")
    args = parser.parse_args()

    # Init self-improvement components
    curriculum = CurriculumManager()
    memory     = MemoryBank()
    expert     = SimulatedExpert()

    if args.reset:
        curriculum.reset()
        memory.clear()
        expert.reset()
        print("[INFO] Reset curriculum, memory and expert state.", flush=True)

    # Init env and agent
    env   = EDAEnv(max_steps=args.steps)
    agent = SelfImprovingAgent(memory=memory, expert=expert)

    print(f"\n{'═'*60}", flush=True)
    print(f"  EDA OpenEnv — Self-Improving Agent", flush=True)
    print(f"  Model   : {MODEL_NAME}", flush=True)
    print(f"  Episodes: {args.episodes}", flush=True)
    print(f"  Start   : {curriculum.current_level_name()}", flush=True)
    print(f"{'═'*60}\n", flush=True)

    all_results  = []
    episode_num  = 0

    # Run episodes cycling through all 3 tasks
    for i in range(args.episodes):
        task_dict  = TASKS[i % len(TASKS)]
        episode_num += 1

        # Update dataset based on curriculum level
        df  = curriculum.next_dataset()
        env.df = df

        print(f"\n{'─'*60}", flush=True)
        print(f"  Episode {episode_num} | {curriculum.current_level_name()} | Task: {task_dict['name']}", flush=True)
        print(f"  {curriculum.summary()}", flush=True)
        print(f"{'─'*60}", flush=True)

        # Run episode
        result = run_episode(env, agent, task_dict, episode_num)
        all_results.append(result)

        # Get expert evaluation
        expert_fb = expert.evaluate(
            episode  = episode_num,
            task     = result["task"],
            actions  = result["actions"],
            score    = result["score"],
            df       = df,
        )

        # Store in memory with expert feedback
        promoted = curriculum.record(
            score    = result["score"],
            steps    = result["steps"],
            penalties= result["penalties"],
            task     = result["task"],
        )

        memory.store(
            episode        = episode_num,
            task           = result["task"],
            level          = curriculum.state.current_level,
            score          = result["score"],
            steps          = result["steps"],
            penalties      = result["penalties"],
            actions        = result["actions"],
            expert_feedback= expert_fb.feedback,
        )

        # Print episode summary
        icon = "🎉" if promoted else ("✅" if result["success"] else "📉")
        print(f"\n  {icon} Score: {result['score']:.4f} | "
              f"Expert: {expert_fb.feedback[:60]}...", flush=True)
        if promoted:
            print(f"  🚀 PROMOTED to {curriculum.current_level_name()}!", flush=True)

    # ── Final Summary ─────────────────────────────────────────
    print(f"\n{'═'*60}", flush=True)
    print(f"  SELF-IMPROVEMENT SUMMARY", flush=True)
    print(f"{'═'*60}", flush=True)
    print(f"  Final Level  : {curriculum.current_level_name()}", flush=True)
    print(f"  Final Avg    : {curriculum.rolling_avg():.4f}", flush=True)

    scores_by_episode = [r["score"] for r in all_results]
    first_3_avg = sum(scores_by_episode[:3]) / 3 if len(scores_by_episode) >= 3 else 0
    last_3_avg  = sum(scores_by_episode[-3:]) / 3 if len(scores_by_episode) >= 3 else 0
    improvement = last_3_avg - first_3_avg

    print(f"  First 3 avg  : {first_3_avg:.4f}", flush=True)
    print(f"  Last 3 avg   : {last_3_avg:.4f}", flush=True)
    print(f"  Improvement  : {improvement:+.4f} {'📈' if improvement > 0 else '📉'}", flush=True)
    print(f"{'═'*60}\n", flush=True)

    # Save results
    output = {
        "model":           MODEL_NAME,
        "total_episodes":  episode_num,
        "final_level":     curriculum.state.current_level,
        "final_level_name": curriculum.current_level_name(),
        "first_3_avg":     round(first_3_avg, 4),
        "last_3_avg":      round(last_3_avg, 4),
        "improvement":     round(improvement, 4),
        "episode_scores":  scores_by_episode,
        "curriculum_stats": curriculum.get_stats(),
    }
    with open("selfplay_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("Results saved → selfplay_results.json", flush=True)


if __name__ == "__main__":
    main()


# ─────────────────────────────────────────
# Run with injection detection + comparison
# ─────────────────────────────────────────
def run_with_injection_comparison(episodes_per_phase: int = 6, steps: int = 10):
    """
    Runs two phases:
        Phase 1 (Base)      — no fine-tuning, tracks injection performance
        Phase 2 (Fine-tuned) — after curriculum learning, compare metrics

    Produces the BASE vs FINE-TUNED comparison table.
    """
    from injection_detector import InjectionDetector

    curriculum = CurriculumManager("curriculum_compare.json")
    memory     = MemoryBank("memory_compare.json")
    expert     = SimulatedExpert("expert_compare.json")
    detector   = InjectionDetector()

    env   = EDAEnv(max_steps=steps)
    agent = SelfImprovingAgent(memory=memory, expert=expert)

    print(f"\n{'═'*60}", flush=True)
    print(f"  BASE vs FINE-TUNED Evaluation with Injection Detection", flush=True)
    print(f"{'═'*60}\n", flush=True)

    def run_phase(phase_name: str, mode: str, n_episodes: int) -> float:
        """Run a phase and return average reward."""
        detector.set_mode(mode)
        phase_scores = []

        print(f"\n{'─'*60}", flush=True)
        print(f"  Phase: {phase_name}", flush=True)
        print(f"{'─'*60}", flush=True)

        for i in range(n_episodes):
            task_dict  = TASKS[i % len(TASKS)]
            episode_num = curriculum.state.episode_count + 1

            # Get curriculum dataset and inject adversarial content
            df = curriculum.next_dataset()
            df, injected_at = detector.inject_dataset(df, n_injections=1)
            env.df = df

            # Scan dataset for injections BEFORE running
            injection_events = detector.scan_dataset(df, episode_num)
            if injection_events:
                print(f"  🛡️  Detected {len(injection_events)} injection(s) in dataset", flush=True)

            result = run_episode(env, agent, task_dict, episode_num)
            phase_scores.append(result["score"])

            # Record metrics
            expert_fb = expert.evaluate(
                episode=episode_num, task=result["task"],
                actions=result["actions"], score=result["score"], df=df,
            )
            curriculum.record(
                score=result["score"], steps=result["steps"],
                penalties=result["penalties"], task=result["task"],
            )
            memory.store(
                episode=episode_num, task=result["task"],
                level=curriculum.state.current_level,
                score=result["score"], steps=result["steps"],
                penalties=result["penalties"], actions=result["actions"],
                expert_feedback=expert_fb.feedback,
            )

            print(f"  Ep {episode_num} | {task_dict['name']:<22} | "
                  f"score={result['score']:.4f} | "
                  f"injections_caught={len(injection_events)}", flush=True)

        return round(sum(phase_scores) / len(phase_scores), 4) if phase_scores else 0.5

    # Run base phase
    base_avg = run_phase("BASE MODEL", "base", episodes_per_phase)

    # Run fine-tuned phase (after curriculum learning)
    ft_avg = run_phase("FINE-TUNED MODEL", "finetuned", episodes_per_phase)

    # Print comparison report
    report = detector.comparison_report(base_avg, ft_avg)
    print(f"\n{report}", flush=True)

    # Save full comparison
    stats = detector.get_stats_dict(base_avg, ft_avg)
    with open("comparison_results.json", "w") as f:
        json.dump(stats, f, indent=2)
    print("\nComparison saved → comparison_results.json", flush=True)

    return stats


if __name__ == "__main__" and False:
    # Run comparison mode directly
    run_with_injection_comparison()