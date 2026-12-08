#!/usr/bin/env bash
# PatientSim baseline, offline part of the simulator results table: PPL, FTD, ID, End F1, Nat, RA, IA.
# Same procedure as the PWP baseline (baseline_pwp/run_pwp.sh, stage offline). Every stage is resumable.
#
#   bash code/experiments/baseline_patientsim/run_patientsim_offline.sh extract sim offline
#   LIMIT=20 bash code/experiments/baseline_patientsim/run_patientsim_offline.sh extract sim offline   # pilot
#
#   extract  Qwen3.5-27B (one server per entry of EXTRACT_GPUS): PatientSim profiles (official key_extraction +
#            structured fields, official key_modification) for HealthChat / IA probes / RA probes
#   sim      Llama-3.3-70B-Instruct workers (one per LLAMA_GPUS entry): teacher-forced HealthChat replay
#            (first turns, termination decisions, PPL contexts), IA and RA probes
#   offline  PPL (Llama-3.3-70B, one scorer per LLAMA_GPUS entry), Nat (EditLens, NAT_GPU), IA (Qwen3.6-27B judge,
#            IA_JUDGE_GPU), RA, summary table -> results/baseline_patientsim/offline/table_offline.md
#
# Inputs: data/evaluation/sample_test.jsonl and data/evaluation/userlm_style_prompts_test.jsonl (written by
# code/tools/rebuild_healthchat_data.sh), data/evaluation/intent_adherence_nq.jsonl,
# data/evaluation/role_adherence_commonsenseqa.jsonl.
# Env: EXTRACT_GPUS ("0 1 2 3"), LLAMA_GPUS ("0,1 2,3"), NAT_GPU (0), IA_JUDGE_GPU (1), LIMIT, OUT, PY, SERVE_PY,
#      HF_PY (PPL / IA judge / RA), NAT_PY (EditLens; needs peft), EXTRACT_MODEL, LLAMA_MODEL, JUDGE_MODEL.
set -euo pipefail
[[ $# -gt 0 ]] || { sed -n 2,22p "$0"; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../../.." && pwd)"
EVAL="${ROOT}/code/evaluation/scripts"
source "${HERE}/../common/local_servers.sh"
HC_SAMPLE="${ROOT}/data/evaluation/sample_test.jsonl"
HC_PROMPTS="${ROOT}/data/evaluation/userlm_style_prompts_test.jsonl"
IA_DATA="${ROOT}/data/evaluation/intent_adherence_nq.jsonl"
RA_DATA="${ROOT}/data/evaluation/role_adherence_commonsenseqa.jsonl"
PY="${PY:-python}"
HF_PY="${HF_PY:-${PY}}"
NAT_PY="${NAT_PY:-${HF_PY}}"
EXTRACT_MODEL="${EXTRACT_MODEL:-Qwen/Qwen3.5-27B}"
LLAMA_MODEL="${LLAMA_MODEL:-meta-llama/Llama-3.3-70B-Instruct}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen3.6-27B}"
MODEL_KIND=patientsim_llama33_70b
LIMIT="${LIMIT:--1}"
OUT="${OUT:-${ROOT}/results/baseline_patientsim/offline$( [[ ${LIMIT} -gt 0 ]] && echo "_pilot${LIMIT}" || true)}"
PROF="${OUT}/profiles"
LOG="${OUT}/logs"
read -r -a EXTRACT_GPUS <<< "${EXTRACT_GPUS:-0 1 2 3}"
read -r -a LLAMA_GPUS <<< "${LLAMA_GPUS:-0,1 2,3}"
NAT_GPU="${NAT_GPU:-0}"
IA_JUDGE_GPU="${IA_JUDGE_GPU:-1}"
CONCURRENCY="${CONCURRENCY:-32}"
trap stop_servers EXIT
log() { echo "[$(date '+%F %T')] $*"; }
for f in "${HC_SAMPLE}" "${HC_PROMPTS}"; do
  [[ -s "${f}" ]] || { echo "missing ${f}; run code/tools/rebuild_healthchat_data.sh first" >&2; exit 1; }
done
mkdir -p "${PROF}" "${LOG}"
declare -A DATA=([healthchat]="${HC_SAMPLE}" [ia]="${IA_DATA}" [ra]="${RA_DATA}")

phase_extract() {
  local i name pids=() rc=0 ports=()
  for i in "${!EXTRACT_GPUS[@]}"; do
    ports+=($((8150 + i)))
    start_server "${LOG}/server_extract_$((8150 + i)).log" $((8150 + i)) "${EXTRACT_GPUS[$i]}" "${EXTRACT_MODEL}" qwen3.5-27b 32 49152
  done
  wait_ready "${ports[@]}"
  for name in ra ia healthchat; do
    # shellcheck disable=SC2046
    "${PY}" -u "${HERE}/build_offline_profiles.py" --dataset "${name}" --data "${DATA[$name]}" --out-dir "${PROF}" \
      --base-urls $(urls 8150 ${#EXTRACT_GPUS[@]}) --workers $((16 * ${#EXTRACT_GPUS[@]})) --limit "${LIMIT}" \
      > "${LOG}/extract_${name}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  stop_servers
  for name in ra ia healthchat; do log "extract ${name}: $(grep -E '^\[final' "${LOG}/extract_${name}.log" | tail -n 1)"; done
  [[ ${rc} -eq 0 ]] || { log "extract: some cases failed; re-run the stage to retry them"; exit 1; }
}

phase_sim() {
  local i pids=() rc=0 ports=() common
  for i in "${!LLAMA_GPUS[@]}"; do
    ports+=($((8160 + i)))
    start_server "${LOG}/server_llama_$((8160 + i)).log" $((8160 + i)) "${LLAMA_GPUS[$i]}" "${LLAMA_MODEL}" llama-3.3-70b 16 49152
  done
  wait_ready "${ports[@]}"
  # shellcheck disable=SC2207
  common=(--model-label "${MODEL_KIND}" --patient-base-urls $(urls 8160 ${#LLAMA_GPUS[@]}) --limit "${LIMIT}")
  "${PY}" -u "${HERE}/run_patientsim_offline.py" --mode healthchat --data "${HC_SAMPLE}" --profiles "${PROF}/healthchat.final.jsonl" \
    --output "${OUT}/paper_turns.jsonl" --ppl-contexts-output "${OUT}/ppl_contexts.jsonl" \
    --concurrency $((CONCURRENCY * ${#LLAMA_GPUS[@]})) "${common[@]}" > "${LOG}/sim_healthchat.log" 2>&1 &
  pids+=($!)
  "${PY}" -u "${HERE}/run_patientsim_offline.py" --mode probe --probe intent_adherence --data "${IA_DATA}" \
    --profiles "${PROF}/ia.final.jsonl" --output "${OUT}/intent_adherence.jsonl" --concurrency 16 "${common[@]}" \
    > "${LOG}/sim_ia.log" 2>&1 &
  pids+=($!)
  "${PY}" -u "${HERE}/run_patientsim_offline.py" --mode probe --probe role_adherence --data "${RA_DATA}" \
    --profiles "${PROF}/ra.final.jsonl" --output "${OUT}/role_adherence.jsonl" --concurrency 16 "${common[@]}" \
    > "${LOG}/sim_ra.log" 2>&1 &
  pids+=($!)
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  stop_servers
  log "sim: $(grep -c '"first_turn"' "${OUT}/paper_turns.jsonl") first turns, $(grep -c '"termination"' "${OUT}/paper_turns.jsonl")" \
      "termination decisions, $(wc -l < "${OUT}/ppl_contexts.jsonl") PPL contexts, $(wc -l < "${OUT}/intent_adherence.jsonl") IA," \
      "$(wc -l < "${OUT}/role_adherence.jsonl") RA"
  [[ ${rc} -eq 0 ]] || { log "sim: some cases failed; re-run the stage to retry them"; exit 1; }
}

phase_offline() {
  local pids=() i n=${#LLAMA_GPUS[@]} rc=0
  "${PY}" "${HERE}/../common/summarize_offline_metrics.py" prepare --turns "${OUT}/paper_turns.jsonl" --first-turns "${OUT}/first_turns.jsonl"
  for i in $(seq 0 $((n - 1))); do
    CUDA_VISIBLE_DEVICES="${LLAMA_GPUS[$i]}" "${HF_PY}" -u "${HERE}/score_patientsim_ppl.py" \
      --contexts "${OUT}/ppl_contexts.jsonl" --output "${OUT}/ppl_shard${i}.summary.json" \
      --per-turn-output "${OUT}/ppl_per_turn_shard${i}.jsonl" --num-shards "${n}" --shard-index "${i}" \
      --model-path "${LLAMA_MODEL}" --model-label "${MODEL_KIND}" > "${LOG}/ppl_${i}.log" 2>&1 &
    pids+=($!)
  done
  CUDA_VISIBLE_DEVICES="${NAT_GPU}" "${NAT_PY}" -u "${EVAL}/eval_naturalness_editlens.py" \
    --input-jsonl "${OUT}/first_turns.jsonl" --output "${OUT}/naturalness_editlens.jsonl" \
    --summary-output "${OUT}/naturalness_editlens.summary.json" > "${LOG}/nat.log" 2>&1 &
  pids+=($!)
  CUDA_VISIBLE_DEVICES="${IA_JUDGE_GPU}" "${HF_PY}" -u "${EVAL}/judge_intent_adherence_qwen.py" \
    --data "${IA_DATA}" --generations "${OUT}/intent_adherence.jsonl" --judge-model "${JUDGE_MODEL}" \
    --output "${OUT}/intent_adherence_qwen_judgments.jsonl" --summary "${OUT}/intent_adherence.summary.json" \
    > "${LOG}/ia_judge.log" 2>&1 &
  pids+=($!)
  "${HF_PY}" -u "${EVAL}/summarize_role_adherence.py" --data "${RA_DATA}" \
    --generations "${OUT}/role_adherence.jsonl" --out "${OUT}/role_adherence.summary.json" > "${LOG}/ra.log" 2>&1
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  "${PY}" "${HERE}/score_patientsim_ppl.py" --summarize-only --contexts "${OUT}/ppl_contexts.jsonl" \
    --per-turn-glob "${OUT}/ppl_per_turn_shard*.jsonl" --output "${OUT}/ppl.summary.json" \
    --model-path "${LLAMA_MODEL}" --model-label "${MODEL_KIND}"
  "${PY}" "${HERE}/../common/summarize_offline_metrics.py" table --turns "${OUT}/paper_turns.jsonl" --prompts "${HC_PROMPTS}" \
    --ppl-summary "${OUT}/ppl.summary.json" --nat-summary "${OUT}/naturalness_editlens.summary.json" \
    --ra-summary "${OUT}/role_adherence.summary.json" --ia-summary "${OUT}/intent_adherence.summary.json" \
    --model-label "${MODEL_KIND}" --output "${OUT}/table_offline.json" | tee "${OUT}/table_offline.md"
  [[ ${rc} -eq 0 ]] || { log "offline: a scorer exited non-zero; see ${LOG}"; exit 1; }
}

for phase in "$@"; do
  log "=== ${phase} (OUT=${OUT}, LIMIT=${LIMIT})"
  "phase_${phase}"
done
