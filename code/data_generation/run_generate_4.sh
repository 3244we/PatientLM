#!/usr/bin/env bash
# Run generate_patientlm_data_4.py in the background. Log: log/generate_data_4_YYYYMMDD_HHMMSS.log
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
mkdir -p log

TS="$(date +%Y%m%d_%H%M%S)"
LOG="${SCRIPT_DIR}/log/generate_data_4_${TS}.log"
# Use the environment Python directly.
PYTHON_BIN="${PYTHON_BIN:-python}"

# Disable block buffering so the log can be followed.
nohup env PYTHONUNBUFFERED=1 "$PYTHON_BIN" -u generate_patientlm_data_4.py \
  >"$LOG" 2>&1 &

echo "Started PID=$!"
echo "Log: $LOG"
