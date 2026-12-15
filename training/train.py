"""GRPO with LoRA, using the sandboxed judge as the reward.

    bash scripts/gpu.sh python -m training.train --out runs/grpo/main --hours 5

Run the same command again to resume from the last checkpoint.
"""

import argparse
import json
import os
import time
from pathlib import Path

from eval.baseline import MODEL, PROBLEMS, REVISION
from eval.prompting import messages
from training.pool import POOL


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hours", type=float, help="stop and save after this much wall-clock time")
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--max-completion-length", type=int, default=1024)
    ap.add_argument("--learning-rate", type=float, default=5e-6)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--binary-reward", action="store_true")
    ap.add_argument("--no-format-reward", action="store_true")
    ap.add_argument("--use-vllm", action="store_true")
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--pool-size", type=int, default=24)
    args = ap.parse_args()

    os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///runs/mlflow.db")
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "cp-agent-grpo")

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer

    from judge.pool import Pool
    from judge.problems import ProblemStore
    from training.rewards import format_reward, judge_reward_fn

    class StopAfter(TrainerCallback):
        def __init__(self, hours: float):
            self.deadline = time.time() + hours * 3600

        def on_step_end(self, args, state, control, **kwargs):
            if time.time() >= self.deadline:
                control.should_save = True
                control.should_training_stop = True
            return control

    store = ProblemStore(PROBLEMS)
    ids = [json.loads(line)["id"] for line in POOL.read_text(encoding="utf-8").splitlines()]
    dataset = Dataset.from_dict({
        "prompt": [messages(store.get(i)["statement"]) for i in ids],
        "problem_id": ids,
    })
    print(f"{len(ids)} training problems", flush=True)

    per_step = args.prompts_per_step * args.num_generations
    config = GRPOConfig(
        output_dir=str(args.out),
        run_name=args.out.name,
        # Batch sizes count completions. One optimiser step covers prompts_per_step prompts.
        per_device_train_batch_size=args.num_generations,
        gradient_accumulation_steps=args.prompts_per_step,
        generation_batch_size=per_step,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=0.8,
        learning_rate=args.learning_rate,
        lr_scheduler_type="constant",
        max_steps=args.max_steps,
        bf16=True,
        gradient_checkpointing=True,
        use_vllm=args.use_vllm,
        vllm_gpu_memory_utilization=0.35,
        vllm_max_model_length=4096,
        logging_steps=1,
        save_steps=args.save_steps,
        log_completions=True,
        num_completions_to_print=1,
        report_to="mlflow",
        seed=0,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation="sdpa")

    with Pool(size=args.pool_size, store=store) as pool:
        rewards = [judge_reward_fn(pool, binary=args.binary_reward)]
        weights = [1.0]
        if not args.no_format_reward:
            rewards.append(format_reward)
            weights.append(0.1)
        config.reward_weights = weights
        trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=rewards,
            args=config,
            train_dataset=dataset,
            peft_config=LoraConfig(r=args.lora_rank, lora_alpha=2 * args.lora_rank,
                                   target_modules="all-linear", task_type="CAUSAL_LM"),
            callbacks=[StopAfter(args.hours)] if args.hours else None,
        )
        args.out.mkdir(parents=True, exist_ok=True)
        checkpoint = get_last_checkpoint(str(args.out))
        if checkpoint:
            print(f"resuming from {checkpoint}", flush=True)
        t0 = time.time()
        trainer.train(resume_from_checkpoint=checkpoint)
        trainer.save_model(str(args.out / "final"))
        (args.out / "settings.json").write_text(
            json.dumps({**{k: str(v) for k, v in vars(args).items()},
                        "model": MODEL, "revision": REVISION,
                        "training_problems": len(ids), "steps": trainer.state.global_step,
                        "seconds_this_session": round(time.time() - t0),
                        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)},
                       indent=2))
    print(f"saved {args.out / 'final'} at step {trainer.state.global_step}", flush=True)


if __name__ == "__main__":
    main()
