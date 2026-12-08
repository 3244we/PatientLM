#!/usr/bin/env bash
# Run generate_controller_prompt_4.py in the background. Log: log/generate_controller_prompt_4_YYYYMMDD_HHMMSS.log
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
mkdir -p log

TS="$(date +%Y%m%d_%H%M%S)"
LOG="${SCRIPT_DIR}/log/generate_controller_prompt_4_${TS}.log"
PYTHON_BIN="${PYTHON_BIN:-python}"

nohup env PYTHONUNBUFFERED=1 "$PYTHON_BIN" -u generate_controller_prompt_4.py \
  "$@" >"$LOG" 2>&1 &

echo "Started PID=$!"
echo "Log: $LOG"
