#!/bin/bash
# Launch UserLM SFT on Qwen3.5-9B with the patched qwen35 environment.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd -P)"
TRAIN_DIR="${PROJECT_DIR}/code/training"
LOG_DIR="${TRAIN_DIR}/log"

N_GPUS=${N_GPUS:-8}
MASTER_PORT=${MASTER_PORT:-29659}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}

export CUDA_VISIBLE_DEVICES
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export QWEN35_FORCE_TORCH_LINEAR_ATTENTION="${QWEN35_FORCE_TORCH_LINEAR_ATTENTION:-1}"
export PYTHONPATH="${TRAIN_DIR}:${PYTHONPATH:-}"

mkdir -p "${LOG_DIR}"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/train_userlm_qwen35_8gpu_${TIMESTAMP}.log"

echo "==> Starting Qwen3.5 UserLM training on ${N_GPUS} GPUs"
echo "==> CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "==> Log: ${LOG_FILE}"

setsid nohup "${TORCHRUN_BIN:-torchrun}" \
    --nproc_per_node="${N_GPUS}" \
    --nnodes=1 \
    --master_port="${MASTER_PORT}" \
    "${TRAIN_DIR}/patientlm_sft_trainer.py" \
    --config-name userlm_sft_qwen35 \
    "$@" \
    > "${LOG_FILE}" 2>&1 < /dev/null &

TRAIN_PID=$!
echo "==> Training started. PID: ${TRAIN_PID}"
echo "==> Monitor log: tail -f ${LOG_FILE}"
