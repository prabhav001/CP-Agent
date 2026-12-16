#!/usr/bin/env bash
# Rest of Step 2, then a GRPO run, unattended (WSL). Safe to run again: every stage resumes.
#
#   LIMIT=2000 setsid -w bash scripts/pipeline.sh > runs/pipeline.log 2>&1
#   OUT=runs/grpo/pool396 NAME=grpo-pool396 bash scripts/pipeline.sh   # a second run
#
# Stop it with: bash scripts/stop.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/prabhav/venvs/cp-agent/bin/python}
LIMIT=${LIMIT:-2000}      # training candidates to sample
TRAIN_ARGS=${TRAIN_ARGS:---use-vllm --save-steps 50}
OUT=${OUT:-runs/grpo/main}
NAME=${NAME:-grpo-main}  # results folder prefix under runs/baseline/
export HF_HUB_OFFLINE=1   # the model is already cached; a network timeout must not stop the run
mkdir -p runs
[ -n "${KEEP_PID:-}" ] || echo $$ > runs/pipeline.pid   # a wrapper that sets KEEP_PID writes its own

run() {
    echo "=== $(date '+%F %T') $*"
    bash scripts/gpu.sh "$PY" -u -m "$@"
}

run eval.baseline --split train --limit "$LIMIT" --batch 32
run training.pool
run eval.baseline --split dev --seed 1 --name base-dev

# Training runs to --max-steps (no time limit). If it crashes, resume from the last checkpoint.
for attempt in 1 2 3; do
    # shellcheck disable=SC2086
    run training.train --out "$OUT" $TRAIN_ARGS && break
    echo "=== training attempt $attempt failed"
    [ "$attempt" = 3 ] && exit 1
    sleep 30
done

run training.merge "$OUT/final" "$OUT/merged"
run eval.baseline --split dev --seed 1 --model "$OUT/merged" --name "$NAME-dev"
echo "=== $(date '+%F %T') done"
