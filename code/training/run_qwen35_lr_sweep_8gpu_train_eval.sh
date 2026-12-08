#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="."
TRAIN_DIR="${PROJECT_DIR}/code/training"
EVAL_DIR="${PROJECT_DIR}/code/evaluation"
LOG_DIR="${TRAIN_DIR}/log"

N_GPUS="${N_GPUS:-8}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-29740}"
RUN_STAMP="${RUN_STAMP:-$(date +"%Y%m%d_%H%M%S")}"
RUN_ROOT="${TRAIN_DIR}/outputs/qwen35_lr_sweep_8gpu_${RUN_STAMP}"
MERGED_ROOT="${RUN_ROOT}/merged"
PPL_SUMMARY="${RUN_ROOT}/ppl_summary.tsv"
DOWNSTREAM_ROOT="${PROJECT_DIR}/results/qwen35_lr_sweep_8gpu_${RUN_STAMP}"
DOWNSTREAM_LOG_ROOT="${PROJECT_DIR}/results/log/qwen35_lr_sweep_8gpu_${RUN_STAMP}"
CHAIN_LOG="${LOG_DIR}/qwen35_lr_sweep_8gpu_${RUN_STAMP}.log"

PY="${PY:-python3}"
TORCHRUN="${TORCHRUN:-torchrun}"
TMP_ROOT="${TMP_ROOT:-/tmp/qwen35_lr_sweep_8gpu_${RUN_STAMP}}"

PATIENT_VAL="${PROJECT_DIR}/data/training/patientlm/val.parquet"
USER_VAL="${PROJECT_DIR}/data/training/userlm/val.parquet"
PROMPT_A="${PROJECT_DIR}/data/evaluation/userlm_style_prompts_test.jsonl"
PROMPT_B="${PROJECT_DIR}/data/evaluation/sample_test.jsonl"

LR_VALUES=(${LR_VALUES:-5e-6 2e-6})

export CUDA_VISIBLE_DEVICES
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export QWEN35_FORCE_TORCH_LINEAR_ATTENTION="${QWEN35_FORCE_TORCH_LINEAR_ATTENTION:-1}"
export PYTHONPATH="${TRAIN_DIR}:${EVAL_DIR}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TMPDIR="${TMP_ROOT}"

mkdir -p "${LOG_DIR}" "${RUN_ROOT}" "${MERGED_ROOT}" "${TMP_ROOT}" "${DOWNSTREAM_ROOT}" "${DOWNSTREAM_LOG_ROOT}"
echo "label	model_kind	model_path	val_file	user_tokens	val_loss_user	val_ppl_user" > "${PPL_SUMMARY}"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${CHAIN_LOG}"
}

lr_label() {
  printf '%s' "$1" | sed 's/-/m/g; s/+//g; s/e/E/g; s/\.//g'
}

append_ppl_summary() {
  local label="$1"
  local model_kind="$2"
  local model_path="$3"
  local val_file="$4"
  local log_prefix="$5"
  "${PY}" - "$label" "$model_kind" "$model_path" "$val_file" "$log_prefix" "$PPL_SUMMARY" <<'PY'
import math
import re
import sys
from pathlib import Path

label, model_kind, model, val_file, log_prefix, summary_tsv = sys.argv[1:]
total_tokens = 0
total_nll = 0.0
for path in sorted(Path(log_prefix).parent.glob(Path(log_prefix).name + "_shard*.log")):
    text = path.read_text()
    tokens = int(re.findall(r"^user_tokens=(\d+)", text, re.M)[-1])
    loss = float(re.findall(r"^val_loss_user=([0-9.]+)", text, re.M)[-1])
    total_tokens += tokens
    total_nll += loss * tokens
loss = total_nll / total_tokens
ppl = math.exp(loss)
line = f"{label}\t{model_kind}\t{model}\t{val_file}\t{total_tokens}\t{loss:.12f}\t{ppl:.12f}\n"
with open(summary_tsv, "a", encoding="utf-8") as f:
    f.write(line)
print(line, end="")
PY
}

merge_checkpoint() {
  local ckpt="$1"
  local out="$2"
  local merge_log="$3"
  if [ -f "${out}/config.json" ]; then
    log "SKIP merge exists ${out}"
    return
  fi
  mkdir -p "${out}"
  log "START merge ${ckpt}"
  TMPDIR="${TMP_ROOT}" "${PY}" -u -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "${ckpt}" \
    --target_dir "${out}" \
    --trust-remote-code \
    --use_cpu_initialization \
    > "${merge_log}" 2>&1
  log "DONE  merge ${out}"
}

eval_ppl_sharded() {
  local label="$1"
  local model_kind="$2"
  local model_path="$3"
  local val_file="$4"
  local dataset_path="$5"
  local dataset_name="$6"
  shift 6
  local log_prefix="${RUN_ROOT}/${label}"

  log "START ppl ${label}"
  for shard in $(seq 0 $((N_GPUS - 1))); do
    (
      export CUDA_VISIBLE_DEVICES="${shard}"
      "${PY}" -u "${TRAIN_DIR}/eval_patientlm_ppl.py" \
        --model "${model_path}" \
        --val_parquet "${val_file}" \
        --max_length 4096 \
        --batch_size 1 \
        --dtype bfloat16 \
        --num_shards "${N_GPUS}" \
        --shard_index "${shard}" \
        --dataset_path "${dataset_path}" \
        --dataset_name "${dataset_name}" \
        --progress_every 50 \
        "$@" \
        > "${log_prefix}_shard${shard}.log" 2>&1
    ) &
  done
  wait
  append_ppl_summary "${label}" "${model_kind}" "${model_path}" "${val_file}" "${log_prefix}"
  log "DONE  ppl ${label}"
}

run_train() {
  local label="$1"
  local config_name="$2"
  local experiment_name="$3"
  local lr="$4"
  local port="$5"
  local step_log="${LOG_DIR}/train_${label}_${RUN_STAMP}.log"

  if [ -d "${TRAIN_DIR}/checkpoints/PatientLM/${experiment_name}/global_step_984" ]; then
    log "SKIP train ${label} checkpoint_exists"
    return
  fi

  log "START train ${label} lr=${lr} exp=${experiment_name}"
  log "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} N_GPUS=${N_GPUS} train_batch_size=32 micro_batch_size_per_gpu=2 max_ckpt_to_keep=3"
  "${TORCHRUN}" \
    --nproc_per_node="${N_GPUS}" \
    --nnodes=1 \
    --master_port="${port}" \
    "${TRAIN_DIR}/patientlm_sft_trainer.py" \
    --config-name "${config_name}" \
    "optim.lr=${lr}" \
    "trainer.experiment_name=${experiment_name}" \
    "trainer.n_gpus_per_node=${N_GPUS}" \
    "trainer.max_ckpt_to_keep=3" \
    "data.train_batch_size=32" \
    "data.micro_batch_size_per_gpu=2" \
    > "${step_log}" 2>&1
  log "DONE  train ${label}"
}

merge_all_checkpoints() {
  local label="$1"
  local experiment_name="$2"
  local merged_dir="${MERGED_ROOT}/${label}"
  local ckpt_root="${TRAIN_DIR}/checkpoints/PatientLM/${experiment_name}"

  mkdir -p "${merged_dir}"
  for ckpt in "${ckpt_root}"/global_step_*; do
    [ -d "${ckpt}" ] || continue
    local step
    step="$(basename "${ckpt}")"
    merge_checkpoint "${ckpt}" "${merged_dir}/${step}" "${RUN_ROOT}/merge_${label}_${step}.log"
  done
}

run_step() {
  local name="$1"
  local log_dir="$2"
  shift 2
  log "START ${name}"
  "$@" > "${log_dir}/${name}.log" 2>&1
  log "DONE  ${name}"
}

rollup_downstream() {
  local out_dir="$1"
  "${PY}" -u - "${out_dir}" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])

def read_json(name):
    path = out / name
    return json.loads(path.read_text()) if path.exists() else None

summary = {
    "turn_policy": "nonempty_assistant_pairs_only_217_for_termination_and_ppl",
    "first_turn_termination": read_json("first_turn_termination.summary.json"),
    "ppl": {
        "patientlm": read_json("ppl_patientlm_paper_prompts_1000.json"),
        "userlm": read_json("ppl_userlm_paper_prompts_1000.json"),
    },
    "intent_decomposition": read_json("intent_decomposition_overlap_100_217.summary.json"),
    "naturalness": read_json("naturalness_editlens_llama32_3b_1000.summary.json"),
    "intent_adherence": read_json("intent_adherence_nq_100.summary.json"),
    "role_adherence": read_json("role_adherence_commonsenseqa_100.summary.json"),
    "full_sim_completion": {
        "patientlm": read_json("full_sim_patientlm_1000.summary.json"),
        "userlm": read_json("full_sim_userlm_1000.summary.json"),
    },
    "final_dialogue_success": {
        "patientlm": read_json("final_success_patientlm.summary.json"),
        "userlm": read_json("final_success_userlm.summary.json"),
    },
}
(out / "final_downstream.summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY
}

run_downstream_pair() {
  local pair_label="$1"
  local patient_model="$2"
  local user_model="$3"
  local out_dir="${DOWNSTREAM_ROOT}/${pair_label}"
  local log_dir="${DOWNSTREAM_LOG_ROOT}/${pair_label}"

  mkdir -p "${out_dir}" "${log_dir}" "${out_dir}/split_tasks"
  log "START downstream ${pair_label}"

  cp -f \
    "${PROJECT_DIR}/results/patientlm_controller_eval_paper_prompts_1000.jsonl" \
    "${out_dir}/patientlm_controller_eval_paper_prompts_1000.jsonl"

  run_step "${pair_label}_patientlm_first_turn" "${log_dir}" \
    env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PY}" -u "${EVAL_DIR}/scripts/run_patientlm_first_turn_eval.py \
      --model-path "${patient_model}" \
      --output "${out_dir}/patientlm_first_turn_paper_prompts_1000.jsonl"

  run_step "${pair_label}_patientlm_user_turns" "${log_dir}" \
    env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PY}" -u "${EVAL_DIR}/scripts/run_patientlm_user_turn_eval.py \
      --model-path "${patient_model}" \
      --output "${out_dir}/patientlm_user_turns_paper_prompts_1000.jsonl"

  run_step "${pair_label}_userlm_eval" "${log_dir}" \
    env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PY}" -u "${EVAL_DIR}/scripts/run_userlm_base_eval.py \
      --model-kind userlm \
      --model-path "${user_model}" \
      --max-retries 8 \
      --output "${out_dir}/userlm_eval_paper_prompts_1000.dedup.jsonl"

  run_step "${pair_label}_ppl_patientlm" "${log_dir}" \
    env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PY}" -u "${EVAL_DIR}/scripts/run_user_turn_ppl.py \
      --model-kind patientlm \
      --model-path "${patient_model}" \
      --output "${out_dir}/ppl_patientlm_paper_prompts_1000.json"

  run_step "${pair_label}_ppl_userlm" "${log_dir}" \
    env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PY}" -u "${EVAL_DIR}/scripts/run_user_turn_ppl.py \
      --model-kind userlm \
      --model-path "${user_model}" \
      --output "${out_dir}/ppl_userlm_paper_prompts_1000.json"

  run_step "${pair_label}_first_turn_termination_summary" "${log_dir}" \
    "${PY}" -u "${EVAL_DIR}/scripts/summarize_userlm_base_eval.py \
      "${out_dir}/patientlm_first_turn_paper_prompts_1000.jsonl" \
      "${out_dir}/patientlm_controller_eval_paper_prompts_1000.jsonl" \
      "${out_dir}/userlm_eval_paper_prompts_1000.dedup.jsonl" \
      --out "${out_dir}/first_turn_termination.summary.json"

  run_step "${pair_label}_intent_decomposition" "${log_dir}" \
    "${PY}" -u "${EVAL_DIR}/scripts/eval_intent_decomposition.py \
      --outputs-dir "${out_dir}" \
      --out "${out_dir}/intent_decomposition_overlap_100_217.summary.json"

  run_step "${pair_label}_naturalness_editlens" "${log_dir}" \
    env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PY}" -u "${EVAL_DIR}/scripts/eval_naturalness_editlens.py \
      --outputs-dir "${out_dir}" \
      --output "${out_dir}/naturalness_editlens_llama32_3b_1000.jsonl" \
      --summary-output "${out_dir}/naturalness_editlens_llama32_3b_1000.summary.json" \
      --local-files-only

  run_step "${pair_label}_intent_adherence_patientlm" "${log_dir}" \
    env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PY}" -u "${EVAL_DIR}/scripts/run_intent_adherence_user_eval.py \
      --model-kind patientlm \
      --model-path "${patient_model}" \
      --output "${out_dir}/intent_adherence_user_turns_1000.jsonl"

  run_step "${pair_label}_intent_adherence_userlm" "${log_dir}" \
    env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PY}" -u "${EVAL_DIR}/scripts/run_intent_adherence_user_eval.py \
      --model-kind userlm \
      --model-path "${user_model}" \
      --output "${out_dir}/intent_adherence_user_turns_1000.jsonl"

  run_step "${pair_label}_intent_adherence_judge" "${log_dir}" \
    env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PY}" -u "${EVAL_DIR}/scripts/judge_intent_adherence_qwen.py \
      --generations "${out_dir}/intent_adherence_user_turns_1000.jsonl" \
      --output "${out_dir}/intent_adherence_qwen_judgments_1000.jsonl" \
      --summary "${out_dir}/intent_adherence_nq_100.summary.json"

  run_step "${pair_label}_role_adherence_patientlm" "${log_dir}" \
    env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PY}" -u "${EVAL_DIR}/scripts/run_role_adherence_user_eval.py \
      --model-kind patientlm \
      --model-path "${patient_model}" \
      --output "${out_dir}/role_adherence_user_turns_1000.jsonl"

  run_step "${pair_label}_role_adherence_userlm" "${log_dir}" \
    env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PY}" -u "${EVAL_DIR}/scripts/run_role_adherence_user_eval.py \
      --model-kind userlm \
      --model-path "${user_model}" \
      --output "${out_dir}/role_adherence_user_turns_1000.jsonl"

  run_step "${pair_label}_role_adherence_summary" "${log_dir}" \
    "${PY}" -u "${EVAL_DIR}/scripts/summarize_role_adherence.py \
      --generations "${out_dir}/role_adherence_user_turns_1000.jsonl" \
      --out "${out_dir}/role_adherence_commonsenseqa_100.summary.json"

  run_step "${pair_label}_full_sim_patientlm" "${log_dir}" \
    env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PY}" -u "${EVAL_DIR}/scripts/run_full_sim_completion_eval.py \
      --user-model-kind patientlm \
      --user-model-path "${patient_model}" \
      --max-turns 5 \
      --output "${out_dir}/full_sim_patientlm_1000.jsonl" \
      --summary-output "${out_dir}/full_sim_patientlm_1000.summary.json"

  run_step "${pair_label}_full_sim_userlm" "${log_dir}" \
    env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PY}" -u "${EVAL_DIR}/scripts/run_full_sim_completion_eval.py \
      --user-model-kind userlm \
      --user-model-path "${user_model}" \
      --max-turns 5 \
      --output "${out_dir}/full_sim_userlm_1000.jsonl" \
      --summary-output "${out_dir}/full_sim_userlm_1000.summary.json"

  run_step "${pair_label}_final_success_patientlm" "${log_dir}" \
    env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PY}" -u "${EVAL_DIR}/scripts/judge_final_dialogue_success.py \
      --input "${out_dir}/full_sim_patientlm_1000.jsonl" \
      --output "${out_dir}/final_success_patientlm.jsonl" \
      --summary-output "${out_dir}/final_success_patientlm.summary.json" \
      --prompt-data "${PROMPT_A}" \
      --prompt-data "${PROMPT_B}" \
      --limit 100

  run_step "${pair_label}_final_success_userlm" "${log_dir}" \
    env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PY}" -u "${EVAL_DIR}/scripts/judge_final_dialogue_success.py \
      --input "${out_dir}/full_sim_userlm_1000.jsonl" \
      --output "${out_dir}/final_success_userlm.jsonl" \
      --summary-output "${out_dir}/final_success_userlm.summary.json" \
      --prompt-data "${PROMPT_A}" \
      --prompt-data "${PROMPT_B}" \
      --limit 100

  run_step "${pair_label}_final_rollup" "${log_dir}" rollup_downstream "${out_dir}"
  log "DONE  downstream ${pair_label}"
}

log "CHAIN START run_root=${RUN_ROOT}"
log "GPUs=${CUDA_VISIBLE_DEVICES} N_GPUS=${N_GPUS} lr_values=${LR_VALUES[*]} train_batch_size=32 micro_batch_size_per_gpu=2 max_ckpt_to_keep=3"

idx=0
for lr in "${LR_VALUES[@]}"; do
  label="$(lr_label "${lr}")"
  patient_exp="PatientLM-Qwen3.5-9B-patient-only-v1-${label}-8gpu"
  user_exp="UserLM-Qwen3.5-9B-${label}-8gpu"
  patient_label="patientlm_qwen35_${label}"
  user_label="userlm_qwen35_${label}"
  patient_port=$((MASTER_PORT_BASE + idx * 10 + 1))
  user_port=$((MASTER_PORT_BASE + idx * 10 + 2))

  run_train "${patient_label}" "patientlm_sft_qwen35" "${patient_exp}" "${lr}" "${patient_port}"
  merge_all_checkpoints "${patient_label}" "${patient_exp}"
  for model in "${MERGED_ROOT}/${patient_label}"/global_step_*; do
    [ -d "${model}" ] || continue
    step="$(basename "${model}")"
    eval_ppl_sharded "${patient_label}_${step}" "patientlm" "${model}" "${PATIENT_VAL}" "${TRAIN_DIR}/patientlm_dataset.py" "PatientLMDataset"
  done

  run_train "${user_label}" "userlm_sft_qwen35" "${user_exp}" "${lr}" "${user_port}"
  merge_all_checkpoints "${user_label}" "${user_exp}"
  for model in "${MERGED_ROOT}/${user_label}"/global_step_*; do
    [ -d "${model}" ] || continue
    step="$(basename "${model}")"
    eval_ppl_sharded "${user_label}_${step}" "userlm" "${model}" "${USER_VAL}" "${TRAIN_DIR}/userlm_dataset.py" "UserLMDataset"
  done

  for patient_model in "${MERGED_ROOT}/${patient_label}"/global_step_*; do
    [ -d "${patient_model}" ] || continue
    step="$(basename "${patient_model}")"
    user_model="${MERGED_ROOT}/${user_label}/${step}"
    if [ ! -d "${user_model}" ]; then
      log "WARN missing paired user model ${user_model}; skip downstream ${label}_${step}"
      continue
    fi
    run_downstream_pair "${label}_${step}" "${patient_model}" "${user_model}"
  done

  idx=$((idx + 1))
done

log "CHAIN DONE"
log "ppl_summary=${PPL_SUMMARY}"
log "downstream_root=${DOWNSTREAM_ROOT}"
