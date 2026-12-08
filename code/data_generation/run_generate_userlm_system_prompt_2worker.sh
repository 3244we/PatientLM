#!/usr/bin/env bash
# Generate paper-style UserLM system prompts with 2 workers on GPUs 4-7.
# Logs are written to data_generation/log.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
LOG_DIR="${SCRIPT_DIR}/log"
OUTPUT_DIR="${PROJECT_DIR}/generated_data/healthchat_userlm_system_prompt_full"
GPU_GROUPS="${GPU_GROUPS:-4,5;6,7}"
NUM_WORKERS="${NUM_WORKERS:-2}"

mkdir -p "$LOG_DIR"

TS="$(date +%Y%m%d_%H%M%S)"
LOG="${LOG_DIR}/generate_userlm_system_prompt_2worker_${TS}.log"

setsid nohup env PYTHONUNBUFFERED=1 "$PYTHON_BIN" -u generate_userlm_system_prompt.py \
  --num-workers "$NUM_WORKERS" \
  --gpu-groups "$GPU_GROUPS" \
  "$@" >"$LOG" 2>&1 < /dev/null &

echo "Started PID=$!"
echo "Log: $LOG"
echo "Output: ${OUTPUT_DIR}/userlm_system_prompts.jsonl"
