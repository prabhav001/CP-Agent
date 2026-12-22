#!/usr/bin/env bash
# Everything after training: the final configuration on the held-out sets, the agent against
# best-of-k with and without training, and the 7B baseline. Waits for the ablations to finish
# first, runs one stage after another (the GPU fits one), and carries on if a stage fails.
# Safe to run again: every stage skips what it has already done.
#
#   setsid -w bash scripts/final_evaluation.sh > runs/final_evaluation.log 2>&1
#
# Stop it with: bash scripts/stop.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/prabhav/venvs/cp-agent/bin/python}
export HF_HUB_OFFLINE=1
mkdir -p runs
echo $$ > runs/final_evaluation.pid

until grep -q "ablations done" runs/ablations.log 2>/dev/null; do sleep 60; done

FINAL=runs/grpo/pool396/merged   # the final configuration, fixed before the ablations (decision 56)
BASE=Qwen/Qwen2.5-Coder-1.5B-Instruct
SEVEN=Qwen/Qwen2.5-Coder-7B-Instruct

stage() {
    echo "=== $(date '+%F %T') $*"
    bash scripts/gpu.sh "$PY" -u -m "$@" || echo "=== FAILED: $*"
}

# Scores of the final model: held-out once, and the Codeforces set.
stage eval.baseline --split heldout --model "$FINAL" --name grpo-pool396-full
stage eval.baseline --split codeforces --model "$FINAL" --name grpo-pool396-full

# Agent and best-of-k, each with 4 attempts, with and without training. Dev first, then held-out.
for split in dev heldout; do
    for mode in repair best_of_k; do
        stage agent.run --backend vllm --mode "$mode" --turns 4 --split "$split" \
            --model "$FINAL" --name "agent-trained-$mode"
        stage agent.run --backend vllm --mode "$mode" --turns 4 --split "$split" \
            --model "$BASE" --name "agent-base-$mode"
    done
done

# The 7B model, before any training.
stage eval.baseline --split dev --seed 1 --model "$SEVEN" --name qwen2.5-coder-7b
stage eval.baseline --split heldout --model "$SEVEN" --name qwen2.5-coder-7b

echo "=== $(date '+%F %T') final evaluation done"
