#!/usr/bin/env bash
# The two reward ablations, one after the other (the GPU fits one run at a time). Both use the
# same settings as runs/grpo/pool396 except for one change. Each runs to 3,000 steps and is scored
# on the dev split. Safe to run again: finished stages are skipped and training resumes.
#
#   setsid -w bash scripts/ablations.sh > runs/ablations.log 2>&1
#
# Stop it with: bash scripts/stop.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
echo $$ > runs/pipeline.pid
export KEEP_PID=1

BASE="--use-vllm --save-steps 50"
OUT=runs/grpo/binary NAME=grpo-binary TRAIN_ARGS="$BASE --binary-reward" bash scripts/pipeline.sh
OUT=runs/grpo/no-format NAME=grpo-no-format TRAIN_ARGS="$BASE --no-format-reward" bash scripts/pipeline.sh
echo "=== $(date '+%F %T') ablations done"
