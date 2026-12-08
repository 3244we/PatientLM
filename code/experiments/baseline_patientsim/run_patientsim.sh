#!/usr/bin/env bash
# PatientSim baseline, closed-loop part of the simulator results table: DCS on the 1,000 HealthBench cases with
# GPT-5.4 as the assistant. Run from anywhere; every stage is resumable (re-run it to retry failed cases).
#
#   bash code/experiments/baseline_patientsim/run_patientsim.sh extract sim dcs
#   LIMIT=20 bash code/experiments/baseline_patientsim/run_patientsim.sh extract sim dcs   # pilot (first 20 cases)
#
#   extract  Qwen3.5-27B (one server per entry of EXTRACT_GPUS): PatientSim profiles (official key_extraction +
#            structured fields, then official key_modification) -> results/baseline_patientsim/profiles.jsonl
#   sim      Llama-3.3-70B-Instruct patient (one server per entry of LLAMA_GPUS) x GPT-5.4 assistant
#            -> results/baseline_patientsim/full_sim.jsonl
#   dcs      Qwen3.6-27B DCS judge, paper protocol (pop-only, 2,616 items on 1,000 cases), one judge per JUDGE_GPUS
#            entry -> results/baseline_patientsim/dcs/final_success.summary.json (final_success_mean = DCS)
#
# Env: EXTRACT_GPUS ("0 1 2 3"), LLAMA_GPUS ("0,1 2,3"; one worker per comma-separated group), JUDGE_GPUS
#      ("0 1 2 3"), BUDGET_USD (60), CONCURRENCY (32 dialogues per Llama worker), LIMIT, OUT,
#      PY (python with PatientSim's requirements, clients), SERVE_PY (model servers), JUDGE_PY (DCS judge),
#      EXTRACT_MODEL, LLAMA_MODEL, JUDGE_MODEL (Hugging Face ids or local directories), OPENAI_API_KEY.
set -euo pipefail
[[ $# -gt 0 ]] || { sed -n 2,20p "$0"; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../../.." && pwd)"
EVAL="${ROOT}/code/evaluation/scripts"
source "${HERE}/../common/local_servers.sh"
PROMPTS="${ROOT}/data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl"
PY="${PY:-python}"
JUDGE_PY="${JUDGE_PY:-${PY}}"
EXTRACT_MODEL="${EXTRACT_MODEL:-Qwen/Qwen3.5-27B}"
LLAMA_MODEL="${LLAMA_MODEL:-meta-llama/Llama-3.3-70B-Instruct}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen3.6-27B}"
LIMIT="${LIMIT:--1}"
OUT="${OUT:-${ROOT}/results/baseline_patientsim$( [[ ${LIMIT} -gt 0 ]] && echo "_pilot${LIMIT}" || true)}"
LOG="${OUT}/logs"
read -r -a EXTRACT_GPUS <<< "${EXTRACT_GPUS:-0 1 2 3}"
read -r -a LLAMA_GPUS <<< "${LLAMA_GPUS:-0,1 2,3}"
read -r -a JUDGE_GPUS <<< "${JUDGE_GPUS:-0 1 2 3}"
mkdir -p "${OUT}/profiles" "${LOG}"
trap stop_servers EXIT
log() { echo "[$(date '+%F %T')] $*"; }

phase_extract() {
  local i n=${#EXTRACT_GPUS[@]} pids=() rc=0 ports=()
  for i in "${!EXTRACT_GPUS[@]}"; do
    ports+=($((8131 + i)))
    start_server "${LOG}/server_extract_$((8131 + i)).log" $((8131 + i)) "${EXTRACT_GPUS[$i]}" "${EXTRACT_MODEL}" qwen3.5-27b 32 49152
  done
  wait_ready "${ports[@]}"
  for i in $(seq 0 $((n - 1))); do
    "${PY}" -u "${HERE}/build_patientsim_profiles.py" --prompts "${PROMPTS}" --limit "${LIMIT}" \
      --out "${OUT}/profiles/extracted.s${i}.jsonl" --num-shards "${n}" --shard-index "${i}" \
      --done-glob "${OUT}/profiles/extracted.s*.jsonl" --base-url "http://127.0.0.1:$((8131 + i))/v1" \
      > "${LOG}/extract_s${i}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  if [[ "${LIMIT}" -gt 0 ]]; then
    head -n "${LIMIT}" "${PROMPTS}" > "${OUT}/profiles/prompts_subset.jsonl"
    "${PY}" "${HERE}/merge_profiles.py" "${OUT}/profiles/extracted.jsonl" "${OUT}/profiles/extracted.s*.jsonl" \
      --prompts "${OUT}/profiles/prompts_subset.jsonl" || rc=1
  else
    "${PY}" "${HERE}/merge_profiles.py" "${OUT}/profiles/extracted.jsonl" "${OUT}/profiles/extracted.s*.jsonl" \
      --prompts "${PROMPTS}" || rc=1
  fi
  # shellcheck disable=SC2046
  "${PY}" -u "${HERE}/augment_profiles.py" --profiles "${OUT}/profiles/extracted.jsonl" \
    --out "${OUT}/profiles/augmented.jsonl" --base-urls $(urls 8131 "${n}") --workers 64 > "${LOG}/augment.log" 2>&1 || rc=1
  stop_servers
  tail -n 1 "${LOG}/augment.log"
  [[ ${rc} -eq 0 ]] || { log "extract: some cases failed; re-run the stage to retry them"; exit 1; }
  cp "${OUT}/profiles/augmented.jsonl" "${OUT}/profiles.jsonl"
  log "extract: $(wc -l < "${OUT}/profiles.jsonl") profiles"
}

phase_sim() {
  [[ -n "${OPENAI_API_KEY:-}" ]] || { echo "set OPENAI_API_KEY" >&2; exit 1; }
  local i n=${#LLAMA_GPUS[@]} pids=() rc=0 ports=()
  for i in "${!LLAMA_GPUS[@]}"; do
    ports+=($((8132 + 4 * i)))
    start_server "${LOG}/server_llama_$((8132 + 4 * i)).log" $((8132 + 4 * i)) "${LLAMA_GPUS[$i]}" "${LLAMA_MODEL}" llama-3.3-70b 16 49152
  done
  wait_ready "${ports[@]}"
  for i in $(seq 0 $((n - 1))); do
    "${PY}" -u "${HERE}/run_patientsim_full_sim.py" --prompts "${PROMPTS}" --profiles "${OUT}/profiles.jsonl" \
      --output "${OUT}/full_sim_s${i}.jsonl" --summary-output "${OUT}/full_sim_s${i}.summary.json" \
      --num-shards "${n}" --shard-index "${i}" --limit "${LIMIT}" --patient-base-url "http://127.0.0.1:$((8132 + 4 * i))/v1" \
      --budget-usd "${BUDGET_USD:-60}" --budget-ledger "${OUT}/openai_budget_ledger.json" \
      --concurrency "${CONCURRENCY:-32}" > "${LOG}/sim_s${i}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  stop_servers
  cat "${OUT}"/full_sim_s*.jsonl > "${OUT}/full_sim.jsonl"
  "${PY}" - "${OUT}/full_sim.jsonl" <<'PY'
import json, sys
ids = [json.loads(l)['id'] for l in open(sys.argv[1]) if l.strip()]
print(f'trajectories: {len(ids)} rows, {len(set(ids))} unique ids')
sys.exit(0 if len(ids) == len(set(ids)) else 1)
PY
  [[ ${rc} -eq 0 ]] || { log "sim: some dialogues failed; re-run the stage to retry them"; exit 1; }
}

phase_dcs() {
  local d="${OUT}/dcs" i n=${#JUDGE_GPUS[@]} pids=()
  mkdir -p "${d}/work"
  # resumable: skip ids already judged in any shard
  cat "${d}"/work/final_success_*.jsonl 2> /dev/null > "${d}/work/judged_before.jsonl" || true
  "${PY}" "${EVAL}/parallel_eval_helpers.py" split-jsonl --input "${OUT}/full_sim.jsonl" --out-dir "${d}/work" \
    --prefix input --num-shards "${n}" --limit -1 --key-mode id --skip-output "${d}/work/judged_before.jsonl"
  for i in $(seq 0 $((n - 1))); do
    [[ -s "${d}/work/input_${i}.jsonl" ]] || continue
    CUDA_VISIBLE_DEVICES="${JUDGE_GPUS[$i]}" "${JUDGE_PY}" -u "${EVAL}/judge_final_dialogue_success.py" \
      --input "${d}/work/input_${i}.jsonl" --output "${d}/work/final_success_${i}.jsonl" \
      --summary-output "${d}/work/final_success_${i}.summary.json" --invalid-pending-output "${d}/work/invalid_${i}.jsonl" \
      --prompt-data "${PROMPTS}" --judge-model "${JUDGE_MODEL}" --node-policy pop-only --max-new-tokens 256 \
      > "${LOG}/dcs_${i}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  cat "${d}"/work/final_success_*.jsonl > "${d}/final_success.jsonl"
  "${PY}" "${EVAL}/parallel_eval_helpers.py" summarize-final-success --input "${d}/final_success.jsonl" \
    --summary "${d}/final_success.summary.json"
  log "dcs: $("${PY}" -c "import json,sys; s=json.load(open(sys.argv[1])); print(s['n_scored_dialogues'], 'dialogues,', s['n_scored_nodes'], 'items, DCS', round(s['final_success_mean'], 3))" "${d}/final_success.summary.json")"
}

for phase in "$@"; do
  log "=== ${phase} (OUT=${OUT}, LIMIT=${LIMIT})"
  "phase_${phase}"
done
