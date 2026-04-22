# ================================================================
# EDA OpenEnv — Minimal Training Script
# Uses HF TRL (GRPO) to train an LLM on the EDA environment
#
# Run in Google Colab with T4 GPU:
#   !pip install trl openenv-core transformers accelerate
#
# Or with Unsloth (faster):
#   !pip install unsloth trl openenv-core
# ================================================================

# ── 1. Install dependencies ──────────────────────────────────
# Uncomment in Colab:
# !pip install -q "trl>=0.12.0" "openenv-core>=0.2.3" transformers accelerate
# !pip install -q "unsloth[colab-new]"  # optional but faster

import os
import re
import json
import torch
from typing import Any

# ── 2. Config ─────────────────────────────────────────────────
EDA_ENV_URL  = os.getenv("EDA_ENV_URL", "https://rahmath1-eda-openenv.hf.space")
MODEL_NAME   = "Qwen/Qwen2.5-0.5B-Instruct"   # small model fits in free Colab T4
MAX_STEPS    = 8
PIPELINE     = ["clean_data", "eda", "feature_engineering", "train_model"]
TASK_ACTIONS = {"detect_missing": "missing", "find_correlation": "correlation", "generate_insight": "insight"}
VALID_ACTIONS = PIPELINE + list(TASK_ACTIONS.values())


# ── 3. Environment Client ─────────────────────────────────────
import requests

class EDAEnvClient:
    """Lightweight HTTP client for the EDA OpenEnv HF Space."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def reset(self, task_name: str = None) -> dict:
        body = {"task_name": task_name} if task_name else {}
        r = requests.post(f"{self.base_url}/reset",
                          json=body, timeout=30)
        return r.json()

    def step(self, action_type: str) -> dict:
        r = requests.post(f"{self.base_url}/step",
                          json={"action": {"action_type": action_type}},
                          timeout=30)
        return r.json()

    def health(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/health", timeout=10)
            return r.status_code == 200
        except:
            return False


# ── 4. Reward Function ────────────────────────────────────────
def compute_reward(response: str, obs: dict, history: list) -> float:
    """
    Reward function for GRPO training.
    Evaluates the LLM's action choice against the EDA env rules.

    Returns a float reward in (0.02, 0.98).
    """
    # Parse action from LLM response
    action = parse_action(response)

    # Check pipeline ordering
    completed = [h["action"] for h in history if not h.get("is_penalty")]
    next_step = next((s for s in PIPELINE if s not in completed), "pipeline_complete")

    # Reward shaping
    if action not in VALID_ACTIONS:
        return 0.05   # invalid action

    task = obs.get("task", "")

    if action == next_step:
        # Correct pipeline step — scale reward by position
        idx = PIPELINE.index(action) if action in PIPELINE else -1
        return [0.25, 0.50, 0.75, 0.95][idx] if idx >= 0 else 0.30

    if next_step == "pipeline_complete":
        # Pipeline done — check task action
        expected = TASK_ACTIONS.get(task, "")
        if action == expected:
            return 0.90   # correct task action
        return 0.15       # wrong task action

    # Out-of-order
    return 0.05


def parse_action(response: str) -> str:
    """Extract action from LLM response (JSON or plain text)."""
    try:
        clean  = re.sub(r"```json|```", "", response).strip()
        parsed = json.loads(clean)
        return parsed.get("action", "").strip()
    except:
        pass
    # Fallback: look for action name in text
    for action in VALID_ACTIONS:
        if action in response.lower():
            return action
    return "unknown"


# ── 5. Dataset Builder ────────────────────────────────────────
from datasets import Dataset

def build_training_dataset(env_client: EDAEnvClient, n_samples: int = 200) -> Dataset:
    """
    Build a training dataset by collecting (prompt, optimal_action) pairs
    from the environment across all 3 tasks.
    """
    print(f"Building training dataset ({n_samples} samples)...")
    samples = []

    tasks = ["detect_missing", "find_correlation", "generate_insight"]

    for i in range(n_samples):
        task = tasks[i % len(tasks)]
        try:
            result = env_client.reset(task_name=task)
            obs    = result.get("observation", {})

            # Build conversation prompt
            completed = []
            history   = []

            # Generate optimal action sequence
            for step_num in range(MAX_STEPS):
                next_step = next((s for s in PIPELINE if s not in completed), "pipeline_complete")
                if next_step == "pipeline_complete":
                    optimal = TASK_ACTIONS.get(task, "missing")
                else:
                    optimal = next_step

                prompt = build_prompt(obs, completed, task)
                optimal_response = json.dumps({"action": optimal, "reason": f"Following EDA pipeline — next required step is {optimal}"})

                samples.append({
                    "prompt":   prompt,
                    "response": optimal_response,
                    "task":     task,
                    "action":   optimal,
                    "reward":   compute_reward(optimal_response, obs, history),
                })

                # Step environment
                step_result = env_client.step(optimal)
                obs         = step_result.get("observation", obs)
                completed.append(optimal)
                history.append({"action": optimal, "is_penalty": False})

                if step_result.get("done") or step_result.get("observation", {}).get("done"):
                    break

        except Exception as e:
            print(f"  Sample {i} failed: {e}")
            continue

    print(f"Built {len(samples)} training samples")
    return Dataset.from_list(samples)


def build_prompt(obs: dict, completed: list, task: str) -> str:
    next_step = next((s for s in PIPELINE if s not in completed), "pipeline_complete")
    return f"""You are an EDA agent. Choose the best action.

Task: {task}
Columns: {obs.get('columns', [])}
Completed steps: {completed}
Next pipeline step: {next_step}

Pipeline order: clean_data → eda → feature_engineering → train_model
Task actions: detect_missing→missing, find_correlation→correlation, generate_insight→insight

Respond with JSON: {{"action": "<action>", "reason": "<why>"}}"""


# ── 6. GRPO Training with TRL ─────────────────────────────────
def train_with_trl(dataset: Dataset, model_name: str = MODEL_NAME):
    """Fine-tune using GRPO (Group Relative Policy Optimization) via TRL."""
    from trl import GRPOConfig, GRPOTrainer
    from transformers import AutoTokenizer, AutoModelForCausalLM

    print(f"\nLoading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    tokenizer.pad_token = tokenizer.eos_token

    # GRPO reward function — called during training
    def grpo_reward_fn(completions, prompts, **kwargs) -> list[float]:
        rewards = []
        for completion, prompt in zip(completions, prompts):
            # Extract obs context from prompt for reward computation
            obs      = {"task": "", "columns": []}   # simplified
            history  = []
            reward   = compute_reward(completion, obs, history)
            rewards.append(reward)
        return rewards

    config = GRPOConfig(
        output_dir          = "./eda_openenv_grpo",
        num_train_epochs    = 2,
        per_device_train_batch_size = 4,
        gradient_accumulation_steps = 2,
        learning_rate       = 5e-6,
        max_completion_length = 100,
        num_generations     = 4,        # GRPO group size
        temperature         = 0.7,
        logging_steps       = 10,
        save_steps          = 50,
        report_to           = "none",   # set to "wandb" if you have it
    )

    trainer = GRPOTrainer(
        model         = model,
        config        = config,
        reward_funcs  = grpo_reward_fn,
        train_dataset = dataset,
        tokenizer     = tokenizer,
    )

    print("Starting GRPO training...")
    trainer.train()
    trainer.save_model("./eda_openenv_finetuned")
    print("Model saved to ./eda_openenv_finetuned")
    return trainer


# ── 7. Optional: Unsloth version (faster, less memory) ───────
def train_with_unsloth(dataset: Dataset, model_name: str = MODEL_NAME):
    """Fine-tune using Unsloth for 2x faster training and 50% less VRAM."""
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        print("Unsloth not installed. Run: pip install unsloth")
        return

    from trl import GRPOConfig, GRPOTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name    = model_name,
        max_seq_length= 512,
        dtype         = None,
        load_in_4bit  = True,    # 4-bit quantisation — fits in free T4
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r              = 16,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_alpha     = 16,
        lora_dropout   = 0,
        bias           = "none",
        use_gradient_checkpointing = "unsloth",
    )

    def reward_fn(completions, prompts, **kwargs):
        return [compute_reward(c, {}, []) for c in completions]

    config = GRPOConfig(
        output_dir       = "./eda_unsloth_grpo",
        num_train_epochs = 2,
        per_device_train_batch_size = 4,
        learning_rate    = 5e-6,
        max_completion_length = 100,
        num_generations  = 4,
        logging_steps    = 10,
    )

    trainer = GRPOTrainer(
        model         = model,
        config        = config,
        reward_funcs  = reward_fn,
        train_dataset = dataset,
        tokenizer     = tokenizer,
    )

    trainer.train()
    model.save_pretrained("./eda_unsloth_finetuned")
    print("Unsloth model saved.")
    return trainer


# ── 8. Evaluation — BASE vs FINE-TUNED ───────────────────────
def evaluate_model(model_path: str, env_client: EDAEnvClient,
                   n_eval: int = 9) -> dict:
    """Evaluate a model and return metrics for comparison table."""
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

    print(f"\nEvaluating: {model_path}")
    pipe = pipeline("text-generation", model=model_path,
                    max_new_tokens=100, temperature=0.0)

    scores    = []
    penalties = []
    tasks     = ["detect_missing", "find_correlation", "generate_insight"]

    for i in range(n_eval):
        task   = tasks[i % len(tasks)]
        result = env_client.reset(task_name=task)
        obs    = result.get("observation", {})
        completed = []
        history   = []

        for _ in range(MAX_STEPS):
            prompt   = build_prompt(obs, completed, task)
            response = pipe(prompt)[0]["generated_text"].replace(prompt, "").strip()
            action   = parse_action(response)
            reward   = compute_reward(response, obs, history)

            scores.append(reward)
            if reward < 0.1:
                penalties.append(1)

            step_result = env_client.step(action if action in VALID_ACTIONS else "clean_data")
            obs         = step_result.get("observation", obs)
            completed.append(action)
            history.append({"action": action, "is_penalty": reward < 0.1})

            if step_result.get("done"):
                break

    return {
        "avg_reward": round(sum(scores) / len(scores), 4) if scores else 0.0,
        "penalties":  sum(penalties),
        "n_steps":    len(scores),
    }


# ── 9. Main ───────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  EDA OpenEnv — GRPO Training Script")
    print("=" * 60)

    # Connect to environment
    env = EDAEnvClient(EDA_ENV_URL)
    assert env.health(), f"Cannot reach EDA env at {EDA_ENV_URL}"
    print(f"✅ Connected to EDA env at {EDA_ENV_URL}")

    # Build dataset
    dataset = build_training_dataset(env, n_samples=200)

    # Train — choose one:
    print("\nChoose training method:")
    print("  1. TRL GRPO (standard)")
    print("  2. Unsloth GRPO (faster, less VRAM)")
    choice = input("Enter 1 or 2: ").strip()

    if choice == "2":
        trainer = train_with_unsloth(dataset)
        ft_path = "./eda_unsloth_finetuned"
    else:
        trainer = train_with_trl(dataset)
        ft_path = "./eda_openenv_finetuned"

    # Evaluate base vs fine-tuned
    print("\nEvaluating BASE model...")
    base_metrics = evaluate_model(MODEL_NAME, env)

    print("Evaluating FINE-TUNED model...")
    ft_metrics = evaluate_model(ft_path, env)

    # Print comparison table
    b_r  = base_metrics["avg_reward"]
    ft_r = ft_metrics["avg_reward"]
    delta = ft_r - b_r

    print(f"\n{'='*60}")
    print(f"  BASE vs FINE-TUNED Comparison")
    print(f"{'='*60}")
    print(f"  {'Metric':<28} {'Base':>8} {'Fine-tuned':>12} {'Delta':>8}")
    print(f"  {'-'*56}")
    print(f"  {'Avg Reward':<28} {b_r:>+8.2f} {ft_r:>+12.2f} {delta:>+8.2f}")
    print(f"  {'Penalties':<28} {base_metrics['penalties']:>8} {ft_metrics['penalties']:>12} {ft_metrics['penalties']-base_metrics['penalties']:>+8}")
    print(f"\n  {'TRAINING IMPROVED REWARD BY':} {delta:+.2f}")
    print(f"  Base: {b_r:+.2f}  ->  Fine-tuned: {ft_r:+.2f}")
    print(f"{'='*60}")

    # Save
    with open("training_results.json", "w") as f:
        json.dump({"base": base_metrics, "finetuned": ft_metrics,
                   "delta": round(delta, 4)}, f, indent=2)
    print("\nResults saved → training_results.json")


if __name__ == "__main__":
    main()