#!/usr/bin/env bash
set -euo pipefail

PY="${PY:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd -P)"
TRAIN_DIR="${PROJECT_DIR}/code/training"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-9B}"
CONFIG_NAME="${CONFIG_NAME:-patientlm_sft_qwen35}"
export QWEN35_FORCE_TORCH_LINEAR_ATTENTION="${QWEN35_FORCE_TORCH_LINEAR_ATTENTION:-1}"

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-${TRAIN_DIR}/outputs/cross_source_${RUN_ID}}"
DATA_ROOT="${RUN_ROOT}/data"
LOG_ROOT="${RUN_ROOT}/logs"
CKPT_ROOT="${RUN_ROOT}/checkpoints"
MERGED_ROOT="${RUN_ROOT}/merged"
SUMMARY_TSV="${RUN_ROOT}/ppl_summary.tsv"

N_GPUS="${N_GPUS:-8}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-29610}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-4}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"

mkdir -p "${DATA_ROOT}" "${LOG_ROOT}" "${CKPT_ROOT}" "${MERGED_ROOT}"
export PYTHONPATH="${TRAIN_DIR}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=true
export WANDB_MODE="${WANDB_MODE:-disabled}"
# multiprocessing resource_sharer creates AF_UNIX sockets under TMPDIR; keep
# this path short to avoid "AF_UNIX path too long" during dataloader transfer.
export TMPDIR="${TMPDIR:-/tmp/patientlm_cs_${RUN_ID}}"
mkdir -p "${TMPDIR}"

log() {
    printf '[%s] %s\n' "$(date '+%F %T')" "$*"
}

eval_model() {
    local label="$1"
    local model_path="$2"
    local val_file="$3"
    local out_log="$4"

    log "Evaluating ${label}"
    CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${TRAIN_DIR}/eval_patientlm_ppl.py" \
        --model "${model_path}" \
        --val_parquet "${val_file}" \
        --batch_size "${EVAL_BATCH_SIZE}" \
        --progress_every 20 \
        --device cuda \
        > "${out_log}" 2>&1

    local loss ppl tokens
    loss="$(awk -F= '/^val_loss_user=/{v=$2} END{print v}' "${out_log}")"
    ppl="$(awk -F= '/^val_ppl_user=/{v=$2} END{print v}' "${out_log}")"
    tokens="$(awk -F= '/^user_tokens=/{v=$2} END{print v}' "${out_log}")"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${label}" "${model_path}" "${val_file}" "${tokens}" "${loss}" "${ppl}" \
        >> "${SUMMARY_TSV}"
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
        local merge_log="${LOG_ROOT}/merge_${exp}_${step}.log"
        local eval_log="${LOG_ROOT}/eval_${exp}_${step}.log"

        if [[ ! -f "${out}/config.json" ]]; then
            log "Merging ${exp}/${step}"
            "${PY}" -u -m verl.model_merger merge \
                --backend fsdp \
                --local_dir "${ckpt}" \
                --target_dir "${out}" \
                --trust-remote-code \
                --use_cpu_initialization \
                > "${merge_log}" 2>&1
        else
            log "Merged model exists for ${exp}/${step}; skipping merge"
        fi

        eval_model "${exp}/${step}" "${out}" "${val_file}" "${eval_log}"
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

    log "Base PPL on validation source ${val_source}"
    eval_model "${exp}/base" "${MODEL_PATH}" "${val_file}" "${LOG_ROOT}/eval_${exp}_base.log"

    log "Training ${exp}"
    "${TORCHRUN}" \
        --nproc_per_node="${N_GPUS}" \
        --nnodes=1 \
        --master_port="${port}" \
        "${TRAIN_DIR}/patientlm_sft_trainer.py" \
        --config-name "${CONFIG_NAME}" \
        "data.train_files=${train_file}" \
        "data.val_files=${val_file}" \
        "trainer.project_name=PatientLM-cross-source" \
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

log "All cross-source experiments finished"
log "Summary: ${SUMMARY_TSV}"
cat "${SUMMARY_TSV}"
