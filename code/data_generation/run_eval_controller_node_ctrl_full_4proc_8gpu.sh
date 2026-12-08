#!/usr/bin/env bash
# Full eval launcher: 4 processes on 8 GPUs (2 GPUs per process), detached by nohup.
# Logs are written to data_generation/log, and outputs remain in the existing output root.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
LOG_DIR="${SCRIPT_DIR}/log"
TEST_DATA_PATH="${PROJECT_DIR}/generated_data/healthchat_patientlm_raw_filtered/patientlm_dataset.jsonl"
SHARD_DIR_BASE="/tmp/patientlm_eval_node_ctrl_full_4proc_8gpu"
RUN_PREFIX="eval_controller_node_ctrl_raw_filtered_qwen36_full_4proc8gpu"

mkdir -p "$LOG_DIR"

TS="$(date +%Y%m%d_%H%M%S)"
SHARD_DIR="${SHARD_DIR_BASE}_${TS}"
mkdir -p "${SHARD_DIR}"

echo "[$(date '+%F %T')] building shards into ${SHARD_DIR}"
"$PYTHON_BIN" - <<'PY' "${TEST_DATA_PATH}" "${SHARD_DIR}"
import sys
from pathlib import Path

test_path = Path(sys.argv[1])
shard_dir = Path(sys.argv[2])
paths = [shard_dir / f"test_shard_{i}.jsonl" for i in range(4)]
writers = [p.open("w", encoding="utf-8") for p in paths]
counts = [0, 0, 0, 0]

try:
    with test_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            shard = idx % 4
            writers[shard].write(line)
            counts[shard] += 1
finally:
    for w in writers:
        w.close()

for i, c in enumerate(counts):
    print(f"shard_{i}: {c}")
PY

GPU_GROUPS=("0,1" "2,3" "4,5" "6,7")
LAUNCH_LOG="${LOG_DIR}/${RUN_PREFIX}_launcher_nohup_${TS}.log"

{
  echo "[$(date '+%F %T')] launch begin"
  echo "shard_dir=${SHARD_DIR}"
  for i in 0 1 2 3; do
    RUN_NAME="${RUN_PREFIX}_s${i}"
    WORKER_LOG="${LOG_DIR}/${RUN_NAME}_nohup_${TS}.log"
    WORKER_PID_FILE="${LOG_DIR}/${RUN_NAME}_nohup_${TS}.pid"
    SHARD_PATH="${SHARD_DIR}/test_shard_${i}.jsonl"

    echo "[$(date '+%F %T')] start shard=${i} gpus=${GPU_GROUPS[$i]}"
    echo "[$(date '+%F %T')] shard_file=${SHARD_PATH}"
    echo "[$(date '+%F %T')] worker_log=${WORKER_LOG}"

    setsid nohup env PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="${GPU_GROUPS[$i]}" \
      "$PYTHON_BIN" -u "${SCRIPT_DIR}/eval_controller_node_ctrl.py" \
      --test-data-path "${SHARD_PATH}" \
      --run-name "${RUN_NAME}" \
      >"${WORKER_LOG}" 2>&1 < /dev/null &
    echo "$!" > "${WORKER_PID_FILE}"
    echo "[$(date '+%F %T')] worker_pid=$(cat "${WORKER_PID_FILE}")"
  done
  echo "[$(date '+%F %T')] launch submitted"
} > "${LAUNCH_LOG}" 2>&1

echo "Started 4 workers for full eval."
echo "Launcher log: ${LAUNCH_LOG}"
echo "Shard dir    : ${SHARD_DIR}"
echo "Worker pid files:"
echo "  ${LOG_DIR}/${RUN_PREFIX}_s0_nohup_${TS}.pid"
echo "  ${LOG_DIR}/${RUN_PREFIX}_s1_nohup_${TS}.pid"
echo "  ${LOG_DIR}/${RUN_PREFIX}_s2_nohup_${TS}.pid"
echo "  ${LOG_DIR}/${RUN_PREFIX}_s3_nohup_${TS}.pid"
