#!/usr/bin/env bash
# Interactive KnowMT-Bench evaluation of one assistant checkpoint, as used for
# the assistant-training results table and the matched-budget appendix table.
#
# Protocol (identical for every row of those tables):
#   full-sim : PatientLM + Qwen3.6-27B controller against the assistant on the
#              201 corrected medical KnowMT prompts; at most 5 patient turns,
#              96 new tokens per patient turn, 2,048 per assistant turn
#              (greedy assistant decoding).
#   alignment: Qwen3.6-27B aligns simulated patient turns to the benchmark
#              question (extract_b_relevant_turns_qwen36.py, 192 new tokens).
#   scoring  : the assistant replies of all aligned turns are merged
#              (all_relevant_turns_merged) and scored with the official KnowMT
#              Fact/Hall pipeline (Qwen2.5-32B decomposition, Qwen2.5-14B
#              evaluation); R_f = recall_fact, R_m = recall_hall.
#
# Usage:
#   bash code/experiments/matched_teacher_sft/run_knowmt_eval.sh LABEL MODEL_PATH [KIND]
# KIND is "base" for local Hugging Face assistants (default) or "qwen36_27b" for
# Qwen3.6-27B. Examples:
#   bash .../run_knowmt_eval.sh teacher_sft_epoch1 results/matched_teacher_sft/merged/epoch1
#   bash .../run_knowmt_eval.sh qwen25_7b_base Qwen/Qwen2.5-7B-Instruct
#   bash .../run_knowmt_eval.sh qwen36_27b Qwen/Qwen3.6-27B qwen36_27b
#
# Output: results/matched_teacher_sft/knowmt/facthall_official_fullsim/LABEL_extractive_official_facthall.json
# Every stage is resumable: finished files are skipped on rerun.
#
# GPU layout (all overridable): GPUS lists the visible GPUs (default 0,1,2,3).
# The full-sim process sees all of them and places PatientLM on PATIENT_DEVICES,
# the controller on CONTROLLER_DEVICES and the assistant on ASSISTANT_DEVICES
# (indices into GPUS). Alignment runs on ALIGN_GPUS; Fact/Hall decomposition
# runs one shard per group in DECOMPOSE_GROUPS and evaluation one shard per
# group in EVALUATE_GROUPS. Shard counts only change placement, not outputs.
set -Eeuo pipefail

LABEL="${1:?usage: run_knowmt_eval.sh LABEL MODEL_PATH [KIND]}"
MODEL="${2:?usage: run_knowmt_eval.sh LABEL MODEL_PATH [KIND]}"
KIND="${3:-base}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${ROOT}"
PY="${PYTHON:-python}"
S=code/evaluation/scripts

PATIENTLM_MODEL="${PATIENTLM_MODEL:-code/training/merged/patientlm}"
QWEN36="${QWEN36:-Qwen/Qwen3.6-27B}"
QWEN25_32B="${QWEN25_32B:-Qwen/Qwen2.5-32B-Instruct}"
QWEN25_14B="${QWEN25_14B:-Qwen/Qwen2.5-14B-Instruct}"
PROMPT_DATA="${PROMPT_DATA:-data/evaluation/knowmt_kqa_medical_all_corrected.jsonl}"
SOURCE="${SOURCE:-code/benchmarks/KnowMT-Bench/data/KnowMT_QA.json}"
EXPECTED_ROWS=201

OUT_DIR="${OUT_DIR:-results/matched_teacher_sft/knowmt}"
WORK_DIR="${OUT_DIR}/work"
FACTHALL_DIR="${OUT_DIR}/facthall_official_fullsim"
LOG_DIR="${OUT_DIR}/logs"

GPUS="${GPUS:-0,1,2,3}"
if [[ "${KIND}" == "base" ]]; then
  PATIENT_DEVICES="${PATIENT_DEVICES:-2}"
  CONTROLLER_DEVICES="${CONTROLLER_DEVICES:-0,1,3}"
  ASSISTANT_DEVICES="${ASSISTANT_DEVICES:-3}"
  PATIENT_MEMORY="${PATIENT_MEMORY:-auto}"
  RESERVE_MEMORY="${RESERVE_MEMORY:-3GiB}"
else
  # Qwen3.6-27B as assistant: the controller model instance is reused.
  PATIENT_DEVICES="${PATIENT_DEVICES:-0,1}"
  CONTROLLER_DEVICES="${CONTROLLER_DEVICES:-0,1}"
  ASSISTANT_DEVICES="${ASSISTANT_DEVICES:-0,1}"
  PATIENT_MEMORY="${PATIENT_MEMORY:-16GiB}"
  RESERVE_MEMORY="${RESERVE_MEMORY:-4GiB}"
fi
ALIGN_GPUS="${ALIGN_GPUS:-0,1}"
read -r -a DECOMPOSE_GROUPS <<< "${DECOMPOSE_GROUPS:-0,1 2,3}"
read -r -a EVALUATE_GROUPS <<< "${EVALUATE_GROUPS:-0 1 2 3}"

export PYTHONPATH="${ROOT}/code/training:${ROOT}/${S}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export PATIENTLM_MULTI_DEVICE_MAP="${PATIENTLM_MULTI_DEVICE_MAP:-balanced}"

mkdir -p "${WORK_DIR}/${LABEL}" "${FACTHALL_DIR}" "${LOG_DIR}"
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${LOG_DIR}/run.log"; }
rows() { if [[ -s "$1" ]]; then grep -c . "$1" || true; else echo 0; fi; }

# 0. Benchmark-question sample used for alignment (shared by all labels).
ALIGN_SAMPLE="${WORK_DIR}/knowmt_final_question_alignment_sample.jsonl"
if (( $(rows "${ALIGN_SAMPLE}") < EXPECTED_ROWS )); then
  "${PY}" -u "${S}/prepare_knowmt_extractive_eval.py" alignment-sample \
    --prompt-data "${PROMPT_DATA}" --output "${ALIGN_SAMPLE}" \
    --skipped-output "${WORK_DIR}/knowmt_final_question_alignment_sample.skipped.jsonl" \
    --summary-output "${WORK_DIR}/knowmt_final_question_alignment_sample.summary.json"
fi

# 1. Full simulation.
FULL_SIM="${WORK_DIR}/${LABEL}/${LABEL}_full_sim.jsonl"
if (( $(rows "${FULL_SIM}") < EXPECTED_ROWS )); then
  log "START full-sim ${LABEL} model=${MODEL} kind=${KIND} gpus=${GPUS}"
  CUDA_VISIBLE_DEVICES="${GPUS}" "${PY}" -u "${S}/run_patientlm_realtime_controller_assistant_full_sim.py" \
    --prompts "${PROMPT_DATA}" \
    --output "${FULL_SIM}" \
    --summary-output "${WORK_DIR}/${LABEL}/${LABEL}_full_sim.summary.json" \
    --patientlm-model "${PATIENTLM_MODEL}" \
    --controller-model "${QWEN36}" \
    --assistant-model "${MODEL}" \
    --assistant-model-kind "${KIND}" \
    --assistant-model-label "${LABEL}" \
    --patient-devices "${PATIENT_DEVICES}" \
    --controller-devices "${CONTROLLER_DEVICES}" \
    --assistant-devices "${ASSISTANT_DEVICES}" \
    --patient-memory "${PATIENT_MEMORY}" --controller-memory auto --assistant-memory auto \
    --reserve-memory "${RESERVE_MEMORY}" \
    --max-turns 5 --user-max-new-tokens 96 --assistant-max-new-tokens 2048 --limit -1 \
    > "${LOG_DIR}/${LABEL}_full_sim.log" 2>&1
  log "DONE full-sim ${LABEL} rows=$(rows "${FULL_SIM}")"
fi

# 2. Alignment of simulated patient turns to the benchmark question.
ALIGN="${WORK_DIR}/${LABEL}/${LABEL}_alignment.jsonl"
if (( $(rows "${ALIGN}") < EXPECTED_ROWS )); then
  log "START alignment ${LABEL}"
  CUDA_VISIBLE_DEVICES="${ALIGN_GPUS}" "${PY}" -u "${S}/extract_b_relevant_turns_qwen36.py" \
    --official-sample "${ALIGN_SAMPLE}" --full-sim "${FULL_SIM}" \
    --output "${ALIGN}" --summary-output "${WORK_DIR}/${LABEL}/${LABEL}_alignment.summary.json" \
    --model "${QWEN36}" --max-new-tokens 192 \
    > "${LOG_DIR}/${LABEL}_alignment.log" 2>&1
  log "DONE alignment ${LABEL} rows=$(rows "${ALIGN}")"
fi

# 3. Merge the assistant replies of all aligned turns into one completion.
COMPLETIONS="${OUT_DIR}/${LABEL}_extractive_fullsim.completions.jsonl"
"${PY}" -u "${S}/run_knowmt_extractive_facthall_from_fullsim.py" \
  --prompt-data "${PROMPT_DATA}" --full-sim "${FULL_SIM}" --alignment "${ALIGN}" \
  --output "${COMPLETIONS}" --model-label "${LABEL}" \
  --completion-policy all_relevant_turns_merged \
  --skipped-output "${OUT_DIR}/${LABEL}_extractive_fullsim.skipped.jsonl" \
  --summary-output "${OUT_DIR}/${LABEL}_extractive_fullsim.summary.json" \
  > "${LOG_DIR}/${LABEL}_convert.log" 2>&1

# 4. Official KnowMT Fact/Hall scoring.
BASE="${LABEL}_extractive_official_facthall"
SUMMARY="${FACTHALL_DIR}/${BASE}.summary.json"
facthall_done() {
  [[ -s "${SUMMARY}" ]] && "${PY}" -c "import json,sys;d=json.load(open(sys.argv[1]));sys.exit(0 if d.get('n_samples',0)>0 and d.get('n_completed',0)>=d['n_samples'] else 1)" "${SUMMARY}"
}
if facthall_done; then
  log "SKIP Fact/Hall ${LABEL}; summary exists"
else
  COMMON=(--completions "${COMPLETIONS}" --out-dir "${FACTHALL_DIR}" --model-label "${LABEL}"
          --protocol extractive --source "${SOURCE}"
          --decompose-model-path "${QWEN25_32B}" --eval-model-path "${QWEN25_14B}")
  n=${#DECOMPOSE_GROUPS[@]}; pids=(); merge=()
  for i in $(seq 0 $((n - 1))); do
    CUDA_VISIBLE_DEVICES="${DECOMPOSE_GROUPS[$i]}" "${PY}" -u "${S}/run_knowmt_facthall_from_completions.py" "${COMMON[@]}" \
      --stage decompose --resume --sample-shard-index "${i}" --num-sample-shards "${n}" \
      --output-prefix "${BASE}.decompose_shard${i}" --decompose-max-new-tokens 1024 \
      > "${LOG_DIR}/${LABEL}_decompose_shard${i}.log" 2>&1 &
    pids+=("$!"); merge+=(--merge-input "${FACTHALL_DIR}/${BASE}.decompose_shard${i}.json")
  done
  for p in "${pids[@]}"; do wait "${p}"; done
  "${PY}" -u "${S}/run_knowmt_facthall_from_completions.py" "${COMMON[@]}" \
    --stage merge --output-prefix "${BASE}.decomposed" "${merge[@]}"

  n=${#EVALUATE_GROUPS[@]}; pids=(); merge=()
  for i in $(seq 0 $((n - 1))); do
    CUDA_VISIBLE_DEVICES="${EVALUATE_GROUPS[$i]}" "${PY}" -u "${S}/run_knowmt_facthall_from_completions.py" "${COMMON[@]}" \
      --input-unified "${FACTHALL_DIR}/${BASE}.decomposed.json" \
      --stage evaluate --resume --sample-shard-index "${i}" --num-sample-shards "${n}" \
      --output-prefix "${BASE}.eval_shard${i}" \
      > "${LOG_DIR}/${LABEL}_evaluate_shard${i}.log" 2>&1 &
    pids+=("$!"); merge+=(--merge-input "${FACTHALL_DIR}/${BASE}.eval_shard${i}.json")
  done
  for p in "${pids[@]}"; do wait "${p}"; done
  "${PY}" -u "${S}/run_knowmt_facthall_from_completions.py" "${COMMON[@]}" \
    --stage merge --output-prefix "${BASE}" "${merge[@]}"
  facthall_done || { log "Fact/Hall incomplete for ${LABEL}"; exit 3; }
fi
log "DONE ${LABEL}: ${FACTHALL_DIR}/${BASE}.json"
