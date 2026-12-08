#!/usr/bin/env bash
# Build HealthBench PatientLM records from A/B annotations in the background.
# Defaults to the last four GPUs as two 27B workers: 4,5 and 6,7.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
LOG_DIR="${SCRIPT_DIR}/log"
OUTPUT_DIR="${PROJECT_DIR}/generated_data/healthbench_patientlm_multiturn"
GPU_GROUPS="${GPU_GROUPS:-4,5;6,7}"
NUM_WORKERS="${NUM_WORKERS:-2}"

mkdir -p "$LOG_DIR" "$OUTPUT_DIR"

TS="$(date +%Y%m%d_%H%M%S)"
LOG="${LOG_DIR}/generate_healthbench_patientlm_records_${TS}.log"

setsid nohup env PYTHONUNBUFFERED=1 "$PYTHON_BIN" -u generate_healthbench_patientlm_records.py \
  --num-workers "$NUM_WORKERS" \
  --gpu-groups "$GPU_GROUPS" \
  --write-raw \
  "$@" >"$LOG" 2>&1 < /dev/null &

echo "Started PID=$!"
echo "Log: $LOG"
echo "Output: ${OUTPUT_DIR}/patientlm_dataset.jsonl"
echo "Raw: ${OUTPUT_DIR}/healthbench_multiturn_raw.jsonl"
