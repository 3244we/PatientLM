#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="."
TRAIN_DIR="${PROJECT_DIR}/code/training"
LOG_DIR="${TRAIN_DIR}/log"

N_GPUS="${N_GPUS:-8}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-29840}"
RUN_STAMP="${RUN_STAMP:-$(date +"%Y%m%d_%H%M%S")}"
LR_VALUES=(${LR_VALUES:-5e-6 2e-5})

PY="${PY:-python3}"
TORCHRUN="${TORCHRUN:-torchrun}"
TMP_ROOT="${TMP_ROOT:-/tmp/pl_lr2ep_${RUN_STAMP}}"
CHAIN_LOG="${LOG_DIR}/qwen35_lr_ablation_2epoch_8gpu_${RUN_STAMP}.log"

export CUDA_VISIBLE_DEVICES
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export QWEN35_FORCE_TORCH_LINEAR_ATTENTION="${QWEN35_FORCE_TORCH_LINEAR_ATTENTION:-1}"
export PYTHONPATH="${TRAIN_DIR}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TMPDIR="${TMP_ROOT}"

mkdir -p "${LOG_DIR}" "${TMP_ROOT}"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${CHAIN_LOG}"
}

lr_label() {
  printf '%s' "$1" | sed 's/-/m/g; s/+//g; s/e/E/g; s/\.//g'
}

run_train() {
  local label="$1"
  local config_name="$2"
  local experiment_name="$3"
  local lr="$4"
  local port="$5"
  local ckpt_root="${TRAIN_DIR}/checkpoints/PatientLM/${experiment_name}"
  local step_log="${LOG_DIR}/train_${label}_${RUN_STAMP}.log"

  if [ -d "${ckpt_root}/global_step_492" ]; then
    log "SKIP train ${label}; two-epoch checkpoint exists: ${ckpt_root}/global_step_492"
    return
  fi

  log "START train ${label} lr=${lr} total_epochs=2 exp=${experiment_name}"
  log "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} N_GPUS=${N_GPUS} train_batch_size=32 micro_batch_size_per_gpu=2 save_freq=after_each_epoch"
  "${TORCHRUN}" \
    --nproc_per_node="${N_GPUS}" \
    --nnodes=1 \
    --master_port="${port}" \
    "${TRAIN_DIR}/patientlm_sft_trainer.py" \
    --config-name "${config_name}" \
    "optim.lr=${lr}" \
    "trainer.experiment_name=${experiment_name}" \
    "trainer.total_epochs=2" \
    "trainer.n_gpus_per_node=${N_GPUS}" \
    "trainer.save_freq=after_each_epoch" \
    "trainer.max_ckpt_to_keep=3" \
    "data.train_batch_size=32" \
    "data.micro_batch_size_per_gpu=2" \
    > "${step_log}" 2>&1
  log "DONE  train ${label}"
}

log "CHAIN START patientlm_only lr_values=${LR_VALUES[*]} GPUs=${CUDA_VISIBLE_DEVICES} N_GPUS=${N_GPUS}"
idx=0
for lr in "${LR_VALUES[@]}"; do
  label="$(lr_label "${lr}")"
  patient_exp="PatientLM-Qwen3.5-9B-patient-only-v1-${label}-epoch2-8gpu"

  run_train "patientlm_qwen35_${label}_epoch2" "patientlm_sft_qwen35" "${patient_exp}" "${lr}" "$((MASTER_PORT_BASE + idx * 10 + 1))"

  idx=$((idx + 1))
done

log "CHAIN DONE"
