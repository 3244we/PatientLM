#!/usr/bin/env bash
# One-command nohup launcher for the full raw-filtered PatientLM generation pipeline.
# Stage 1: generate PatientLM records from full raw HealthChat with should_skip() filtering.
# Stage 2: generate per-node controller prompts and terminal controller prompts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_DIR="${PROJECT_DIR}/generated_data/healthchat_patientlm_raw_filtered"
LOG_DIR="${SCRIPT_DIR}/log"
GPU_GROUPS="${GPU_GROUPS:-0,1;2,3;4,5;6,7}"
NUM_WORKERS="${NUM_WORKERS:-4}"

mkdir -p "$LOG_DIR"

if [[ "${_PATIENTLM_PIPELINE_WORKER:-0}" == "1" ]]; then
  echo "[$(date '+%F %T')] Stage 1/2: generate PatientLM data"
  "$PYTHON_BIN" -u generate_patientlm_data_4.py \
    --num-workers "$NUM_WORKERS" \
    --gpu-groups "$GPU_GROUPS"

  echo "[$(date '+%F %T')] Stage 2/2: generate node and terminal controller prompts"
  "$PYTHON_BIN" -u generate_controller_prompt_4.py \
    --num-workers "$NUM_WORKERS" \
    --gpu-groups "$GPU_GROUPS"

  echo "[$(date '+%F %T')] Pipeline completed"
  exit 0
fi

if [[ -d "$OUTPUT_DIR" ]]; then
  shopt -s nullglob dotglob
  existing=("$OUTPUT_DIR"/*)
  shopt -u nullglob dotglob
  if (( ${#existing[@]} > 0 )); then
    echo "Refusing to start: output directory is not empty:"
    echo "  $OUTPUT_DIR"
    echo "Move or remove existing files before launching a fresh run."
    exit 1
  fi
else
  mkdir -p "$OUTPUT_DIR"
fi

TS="$(date +%Y%m%d_%H%M%S)"
LOG="${LOG_DIR}/generate_raw_filtered_pipeline_4_${TS}.log"

nohup env PYTHONUNBUFFERED=1 _PATIENTLM_PIPELINE_WORKER=1 \
  bash "$0" >"$LOG" 2>&1 &

echo "Started PID=$!"
echo "Log: $LOG"
echo "Output: $OUTPUT_DIR"
