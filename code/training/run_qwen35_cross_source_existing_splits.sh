#!/usr/bin/env bash
set -euo pipefail

PY="${PY:-python3}"
TORCHRUN="${TORCHRUN:-torchrun}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd -P)"
TRAIN_DIR="${PROJECT_DIR}/code/training"
CONFIG_NAME="patientlm_sft_qwen35"

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-${TRAIN_DIR}/outputs/qwen35_cross_source_${RUN_ID}}"
DATA_ROOT="${RUN_ROOT}/data"
LOG_ROOT="${RUN_ROOT}/logs"
CKPT_ROOT="${RUN_ROOT}/checkpoints"
MERGED_ROOT="${RUN_ROOT}/merged"
TMP_ROOT="/tmp/q35cs_${RUN_ID}"
SUMMARY_TSV="${RUN_ROOT}/ppl_summary.tsv"

N_GPUS="${N_GPUS:-8}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-29710}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-4}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3.5-9B}"

export CUDA_VISIBLE_DEVICES
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export PYTHONPATH="${TRAIN_DIR}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=true
export WANDB_MODE="${WANDB_MODE:-disabled}"
export QWEN35_FORCE_TORCH_LINEAR_ATTENTION="${QWEN35_FORCE_TORCH_LINEAR_ATTENTION:-1}"
export TMPDIR="${TMPDIR:-${TMP_ROOT}}"

mkdir -p "${LOG_ROOT}" "${CKPT_ROOT}" "${MERGED_ROOT}" "${TMP_ROOT}"

log() {
    printf '[%s] %s\n' "$(date '+%F %T')" "$*"
}

combine_shards() {
    local label="$1"
    local model_path="$2"
    local val_file="$3"
    local log_prefix="$4"

    "${PY}" - "$label" "$model_path" "$val_file" "$log_prefix" "$SUMMARY_TSV" <<'PY'
import math
import re
import sys
from pathlib import Path

label, model_path, val_file, log_prefix, summary_tsv = sys.argv[1:]
rows = []
for i in range(8):
    path = Path(f"{log_prefix}_shard{i}.log")
    text = path.read_text(errors="replace")
    tokens = int(re.findall(r"^user_tokens=(\d+)", text, re.M)[-1])
    loss = float(re.findall(r"^val_loss_user=([0-9.]+)", text, re.M)[-1])
    ppl = float(re.findall(r"^val_ppl_user=([0-9.]+)", text, re.M)[-1])
    rows.append((tokens, loss, ppl))

total_tokens = sum(tokens for tokens, _, _ in rows)
loss = sum(tokens * shard_loss for tokens, shard_loss, _ in rows) / total_tokens
ppl = math.exp(loss)
with open(summary_tsv, "a") as f:
    f.write(f"{label}\t{model_path}\t{val_file}\t{total_tokens}\t{loss:.12f}\t{ppl:.12f}\n")

print(f"{label}: user_tokens={total_tokens} val_loss_user={loss:.12f} val_ppl_user={ppl:.12f}", flush=True)
PY
}

eval_model_sharded() {
    local label="$1"
    local model_path="$2"
    local val_file="$3"
    local log_prefix="${LOG_ROOT}/eval_${label//\//_}"

    log "Evaluating ${label}"
    for i in $(seq 0 $((N_GPUS - 1))); do
        CUDA_VISIBLE_DEVICES="${i}" \
        QWEN35_FORCE_TORCH_LINEAR_ATTENTION="${QWEN35_FORCE_TORCH_LINEAR_ATTENTION}" \
        TMPDIR="${TMPDIR}" \
        "${PY}" -u "${TRAIN_DIR}/eval_patientlm_ppl.py" \
            --model "${model_path}" \
            --val_parquet "${val_file}" \
            --batch_size "${EVAL_BATCH_SIZE}" \
            --progress_every 20 \
            --device cuda \
            --num_shards "${N_GPUS}" \
            --shard_index "${i}" \
            > "${log_prefix}_shard${i}.log" 2>&1 &
    done
    wait

    combine_shards "${label}" "${model_path}" "${val_file}" "${log_prefix}"
}

merge_checkpoint() {
    local ckpt="$1"
    local out="$2"
    local merge_log="$3"

    if [[ -f "${out}/config.json" && -f "${out}/model.safetensors" ]]; then
        log "Merged model exists: ${out}"
        return
    fi

    mkdir -p "${out}"
    log "Merging $(basename "${ckpt}")"
    TMPDIR="${TMPDIR}" "${PY}" -u -m verl.model_merger merge \
        --backend fsdp \
        --local_dir "${ckpt}" \
        --target_dir "${out}" \
        --trust-remote-code \
        --use_cpu_initialization \
        > "${merge_log}" 2>&1
}

merge_and_eval_checkpoints() {
    local exp="$1"
    local val_file="$2"
    local ckpt_dir="${CKPT_ROOT}/${exp}"
    local merged_dir="${MERGED_ROOT}/${exp}"

    mkdir -p "${merged_dir}"
    shopt -s nullglob
    local ckpts=("${ckpt_dir}"/global_step_*)
    shopt -u nullglob

    if [[ "${#ckpts[@]}" -eq 0 ]]; then
        log "No checkpoints found for ${exp} under ${ckpt_dir}"
        return 1
    fi

    for ckpt in "${ckpts[@]}"; do
        local step
        step="$(basename "${ckpt}")"
        local out="${merged_dir}/${step}"
        merge_checkpoint "${ckpt}" "${out}" "${LOG_ROOT}/merge_${exp}_${step}.log"
        eval_model_sharded "${exp}/${step}" "${out}" "${val_file}"
    done
}

run_one() {
    local train_source="$1"
    local val_source="$2"
    local idx="$3"

    local exp="${train_source}_train__${val_source}_val"
    local exp_data="${DATA_ROOT}/${exp}"
    local train_file="${exp_data}/train.parquet"
    local val_file="${exp_data}/val.parquet"
    local train_log="${LOG_ROOT}/train_${exp}.log"
    local ckpt_dir="${CKPT_ROOT}/${exp}"
    local port=$((MASTER_PORT_BASE + idx))

    if [[ ! -f "${train_file}" || ! -f "${val_file}" ]]; then
        log "Missing split files for ${exp}: ${exp_data}"
        exit 2
    fi

    eval_model_sharded "${exp}/base_qwen35" "${BASE_MODEL}" "${val_file}"

    log "Training ${exp}"
    "${TORCHRUN}" \
        --nproc_per_node="${N_GPUS}" \
        --nnodes=1 \
        --master_port="${port}" \
        "${TRAIN_DIR}/patientlm_sft_trainer.py" \
        --config-name "${CONFIG_NAME}" \
        "data.train_files=${train_file}" \
        "data.val_files=${val_file}" \
        "trainer.project_name=PatientLM-qwen35-cross-source" \
        "trainer.experiment_name=${exp}" \
        "trainer.default_local_dir=${ckpt_dir}" \
        "trainer.total_epochs=${TOTAL_EPOCHS}" \
        "trainer.test_freq=after_each_epoch" \
        "trainer.save_freq=after_each_epoch" \
        "trainer.max_ckpt_to_keep=${TOTAL_EPOCHS}" \
        "trainer.logger=[console]" \
        "trainer.n_gpus_per_node=${N_GPUS}" \
        "trainer.resume_mode=disable" \
        > "${train_log}" 2>&1

    log "Training finished for ${exp}"
    merge_and_eval_checkpoints "${exp}" "${val_file}"
}

log "Run root: ${RUN_ROOT}"
log "Building cross-source splits from the packaged PatientLM parquet"
"${PY}" "${TRAIN_DIR}/prepare_data_by_source.py" \
    --from-parquet \
    --patientlm-train "${PROJECT_DIR}/data/training/patientlm/train.parquet" \
    --patientlm-val "${PROJECT_DIR}/data/training/patientlm/val.parquet" \
    --source-map "${PROJECT_DIR}/data/training/cross_source/case_source.jsonl" \
    --output_dir "${DATA_ROOT}"
printf 'label\tmodel_path\tval_file\tuser_tokens\tval_loss_user\tval_ppl_user\n' > "${SUMMARY_TSV}"

run_one "lmsys" "wildchat" 0
run_one "wildchat" "lmsys" 1

log "All qwen35 cross-source experiments finished"
log "Summary: ${SUMMARY_TSV}"
cat "${SUMMARY_TSV}"
