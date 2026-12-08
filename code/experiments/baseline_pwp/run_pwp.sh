#!/usr/bin/env bash
# PatientsWithPersonality (PWP) baseline: all eight columns of its row in the simulator results table.
# Run from anywhere; every stage is resumable, so re-running a stage retries the cases that failed before.
#
#   bash code/experiments/baseline_pwp/run_pwp.sh extract sim dcs offline
#   LIMIT=20 bash code/experiments/baseline_pwp/run_pwp.sh extract sim dcs offline   # pilot (first 20 rows per set)
#
#   extract  Qwen3.5-27B (one server per EXTRACT_GPUS entry) builds PWP cases + HEXACO levels from the original
#            dialogues of HealthBench (DCS), HealthChat (PPL/FTD/ID/End F1/Nat) and the IA / RA probes
#   sim      local servers (Qwen3.5-9B conversational model on CONV_GPUS, Ministral-3-14B meta-model on META_GPUS;
#            one shard per entry) for the closed-loop HealthBench runs with GPT-5.4 and the offline HealthChat /
#            probe replays
#   dcs      Qwen3.6-27B DCS judge, paper protocol (pop-only, 2,616 items on 1,000 cases), one judge per JUDGE_GPUS
#   offline  PPL (Qwen3.5-9B, PPL_GPU), Nat (EditLens, NAT_GPU), IA (Qwen3.6-27B judge, IA_JUDGE_GPU), RA, table
#
# Outputs (results/baseline_pwp/): dcs/final_success.summary.json (final_success_mean = DCS),
# offline/table_offline.md (the seven offline metrics).
# Env: EXTRACT_GPUS / CONV_GPUS / META_GPUS / JUDGE_GPUS ("0 1 2 3"; a comma-separated group gives one server
#      several GPUs), PPL_GPU (0), NAT_GPU (0), IA_JUDGE_GPU (1), BUDGET_USD (70), LIMIT, OUT,
#      PWP_PY (Python with PWP's dependencies; clients), SERVE_PY (model servers), HF_PY (DCS / IA judges, PPL, RA),
#      NAT_PY (EditLens; needs peft), EXTRACT_MODEL, CONV_MODEL, META_MODEL, JUDGE_MODEL, OPENAI_API_KEY.
set -euo pipefail
[[ $# -gt 0 ]] || { sed -n 2,22p "$0"; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../../.." && pwd)"
EVAL="${ROOT}/code/evaluation/scripts"
COMMON="${HERE}/../common"
source "${COMMON}/local_servers.sh"
PROMPTS="${ROOT}/data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl"
HC_SAMPLE="${ROOT}/data/evaluation/sample_test.jsonl"
HC_PROMPTS="${ROOT}/data/evaluation/userlm_style_prompts_test.jsonl"
IA_DATA="${ROOT}/data/evaluation/intent_adherence_nq.jsonl"
RA_DATA="${ROOT}/data/evaluation/role_adherence_commonsenseqa.jsonl"
PY="${PWP_PY:-python}"
HF_PY="${HF_PY:-python}"
NAT_PY="${NAT_PY:-${HF_PY}}"
EXTRACT_MODEL="${EXTRACT_MODEL:-Qwen/Qwen3.5-27B}"
CONV_MODEL="${CONV_MODEL:-Qwen/Qwen3.5-9B}"
META_MODEL="${META_MODEL:-mistralai/Ministral-3-14B-Instruct-2512-BF16}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen3.6-27B}"
LIMIT="${LIMIT:--1}"
MODEL_KIND=pwp_qwen35_9b
OUT="${OUT:-${ROOT}/results/baseline_pwp$( [[ ${LIMIT} -gt 0 ]] && echo "_pilot${LIMIT}" || true)}"
OFF="${OUT}/offline"
CASES="${OUT}/cases"
LOG="${OUT}/logs"
read -r -a EXTRACT_GPUS <<< "${EXTRACT_GPUS:-0 1 2 3}"
read -r -a CONV_GPUS <<< "${CONV_GPUS:-0 1 2 3}"
read -r -a META_GPUS <<< "${META_GPUS:-${CONV_GPUS[*]}}"
read -r -a JUDGE_GPUS <<< "${JUDGE_GPUS:-0 1 2 3}"
PPL_GPU="${PPL_GPU:-0}"
NAT_GPU="${NAT_GPU:-0}"
IA_JUDGE_GPU="${IA_JUDGE_GPU:-1}"
trap stop_servers EXIT
log() { echo "[$(date '+%F %T')] $*"; }
[[ ${#META_GPUS[@]} -eq ${#CONV_GPUS[@]} ]] || { echo "CONV_GPUS and META_GPUS need the same length" >&2; exit 1; }
for f in "${HC_SAMPLE}" "${HC_PROMPTS}"; do
  [[ -s "${f}" ]] || { echo "missing ${f}; run code/tools/rebuild_healthchat_data.sh first" >&2; exit 1; }
done
mkdir -p "${OFF}" "${CASES}" "${LOG}"

# name -> input rows; cases go to ${CASES}/<name>.jsonl
declare -A CASE_INPUT=([healthbench]="${PROMPTS}" [healthchat]="${HC_SAMPLE}" [ia]="${IA_DATA}" [ra]="${RA_DATA}")

phase_extract() {
  local i n=${#EXTRACT_GPUS[@]} name pids=() ports=()
  for i in "${!EXTRACT_GPUS[@]}"; do
    ports+=($((8127 + 10 * i)))
    start_server "${LOG}/server_extract_$((8127 + 10 * i)).log" $((8127 + 10 * i)) "${EXTRACT_GPUS[$i]}" \
      "${EXTRACT_MODEL}" qwen3.5-27b "${EXTRACT_MAX_BATCH:-32}" 16384
  done
  wait_ready "${ports[@]}"
  for name in healthbench healthchat ia ra; do
    for i in $(seq 0 $((n - 1))); do
      "${PY}" -I "${HERE}/build_pwp_cases.py" --input "${CASE_INPUT[$name]}" \
        --output "${CASES}/${name}_shard${i}.jsonl" \
        --base-url "http://127.0.0.1:$((8127 + 10 * i))/v1" --limit "${LIMIT}" --num-shards "${n}" --shard-index "${i}" \
        --done-glob "${CASES}/${name}_shard*.jsonl" > "${LOG}/extract_${name}_shard${i}.log" 2>&1 &
      pids+=($!)
    done
  done
  for p in "${pids[@]}"; do wait "$p"; done
  stop_servers
  for name in healthbench healthchat ia ra; do
    # merge shard files, one row per id (shard counts may differ between runs)
    cat "${CASES}"/${name}_shard*.jsonl | "${PY}" -c 'import sys, json
seen = set()
for l in sys.stdin:
    if l.strip() and json.loads(l)["id"] not in seen:
        seen.add(json.loads(l)["id"]); sys.stdout.write(l)' > "${CASES}/${name}.jsonl"
    log "extract ${name}: $(wc -l < "${CASES}/${name}.jsonl") cases (failed cases are retried when the stage is re-run)"
  done
}

phase_sim() {
  [[ -n "${OPENAI_API_KEY:-}" ]] || { echo "set OPENAI_API_KEY" >&2; exit 1; }
  local i n=${#CONV_GPUS[@]} pids=() ports=()
  for i in "${!CONV_GPUS[@]}"; do
    ports+=($((8128 + 10 * i)) $((8129 + 10 * i)))
    start_server "${LOG}/server_conv_$((8128 + 10 * i)).log" $((8128 + 10 * i)) "${CONV_GPUS[$i]}" "${CONV_MODEL}" \
      qwen3.5-9b "${SIM_MAX_BATCH:-32}" "${SIM_MAX_BATCH_TOKENS:-49152}"
    start_server "${LOG}/server_meta_$((8129 + 10 * i)).log" $((8129 + 10 * i)) "${META_GPUS[$i]}" "${META_MODEL}" \
      ministral-3-14b "${SIM_MAX_BATCH:-32}" "${SIM_MAX_BATCH_TOKENS:-49152}"
  done
  wait_ready "${ports[@]}"
  for i in $(seq 0 $((n - 1))); do
    local shard=(--limit "${LIMIT}" --num-shards "${n}" --shard-index "${i}"
                 --conv-base-url "http://127.0.0.1:$((8128 + 10 * i))/v1" --meta-base-url "http://127.0.0.1:$((8129 + 10 * i))/v1")
    "${PY}" -I "${HERE}/run_pwp_full_sim.py" --prompts "${PROMPTS}" --cases "${CASES}/healthbench.jsonl" \
      --output "${OUT}/full_sim_shard${i}.jsonl" --summary-output "${OUT}/full_sim_shard${i}.summary.json" \
      --model-label "${MODEL_KIND}" --budget-usd "${BUDGET_USD:-70}" \
      --budget-ledger "${OUT}/openai_budget_ledger.json" "${shard[@]}" > "${LOG}/sim_shard${i}.log" 2>&1 &
    pids+=($!)
    "${PY}" -I "${HERE}/run_pwp_offline.py" --mode healthchat --data "${HC_SAMPLE}" --cases "${CASES}/healthchat.jsonl" \
      --output "${OFF}/paper_turns_shard${i}.jsonl" --ppl-contexts-output "${OFF}/ppl_contexts_shard${i}.jsonl" \
      --model-label "${MODEL_KIND}" "${shard[@]}" > "${LOG}/offline_healthchat_shard${i}.log" 2>&1 &
    pids+=($!)
    "${PY}" -I "${HERE}/run_pwp_offline.py" --mode probe --probe intent_adherence --data "${IA_DATA}" \
      --cases "${CASES}/ia.jsonl" --output "${OFF}/intent_adherence_shard${i}.jsonl" \
      --model-label "${MODEL_KIND}" "${shard[@]}" > "${LOG}/offline_ia_shard${i}.log" 2>&1 &
    pids+=($!)
    "${PY}" -I "${HERE}/run_pwp_offline.py" --mode probe --probe role_adherence --data "${RA_DATA}" \
      --cases "${CASES}/ra.jsonl" --output "${OFF}/role_adherence_shard${i}.jsonl" \
      --model-label "${MODEL_KIND}" "${shard[@]}" > "${LOG}/offline_ra_shard${i}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  stop_servers
  cat "${OUT}"/full_sim_shard*.jsonl > "${OUT}/full_sim.jsonl"
  local f
  for f in paper_turns ppl_contexts intent_adherence role_adherence; do cat "${OFF}"/${f}_shard*.jsonl > "${OFF}/${f}.jsonl"; done
  log "sim: $(wc -l < "${OUT}/full_sim.jsonl") dialogues; offline: $(wc -l < "${OFF}/paper_turns.jsonl") paper-turn rows," \
      "$(wc -l < "${OFF}/ppl_contexts.jsonl") PPL contexts, $(wc -l < "${OFF}/intent_adherence.jsonl") IA, $(wc -l < "${OFF}/role_adherence.jsonl") RA" \
      "(failed dialogues are retried when the stage is re-run)"
}

phase_dcs() {
  local d="${OUT}/dcs" pids=() i n=${#JUDGE_GPUS[@]}
  mkdir -p "${d}/work"
  # resumable: skip ids already judged in any shard
  cat "${d}"/work/final_success_*.jsonl 2> /dev/null > "${d}/work/judged_before.jsonl" || true
  "${HF_PY}" "${EVAL}/parallel_eval_helpers.py" split-jsonl --input "${OUT}/full_sim.jsonl" --out-dir "${d}/work" \
    --prefix input --num-shards "${n}" --limit -1 --key-mode id --skip-output "${d}/work/judged_before.jsonl"
  for i in $(seq 0 $((n - 1))); do
    [[ -s "${d}/work/input_${i}.jsonl" ]] || continue
    CUDA_VISIBLE_DEVICES="${JUDGE_GPUS[$i]}" "${HF_PY}" -u "${EVAL}/judge_final_dialogue_success.py" \
      --input "${d}/work/input_${i}.jsonl" --output "${d}/work/final_success_${i}.jsonl" \
      --summary-output "${d}/work/final_success_${i}.summary.json" \
      --invalid-pending-output "${d}/work/invalid_${i}.jsonl" \
      --prompt-data "${PROMPTS}" --judge-model "${JUDGE_MODEL}" --node-policy pop-only --max-new-tokens 256 \
      > "${LOG}/dcs_${i}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  cat "${d}"/work/final_success_*.jsonl > "${d}/final_success.jsonl"
  "${HF_PY}" "${EVAL}/parallel_eval_helpers.py" summarize-final-success \
    --input "${d}/final_success.jsonl" --summary "${d}/final_success.summary.json"
  log "dcs: $("${HF_PY}" -c "import json,sys; s=json.load(open(sys.argv[1])); print(s['n_scored_dialogues'], 'dialogues,', s['n_scored_nodes'], 'items, DCS', round(s['final_success_mean'], 3))" "${d}/final_success.summary.json")"
}

phase_offline() {
  local pids=()
  "${HF_PY}" "${COMMON}/summarize_offline_metrics.py" prepare --turns "${OFF}/paper_turns.jsonl" --first-turns "${OFF}/first_turns.jsonl"
  CUDA_VISIBLE_DEVICES="${PPL_GPU}" "${HF_PY}" -u "${HERE}/score_pwp_ppl.py" --contexts "${OFF}/ppl_contexts.jsonl" \
    --output "${OFF}/ppl.summary.json" --per-turn-output "${OFF}/ppl_per_turn.jsonl" --model-label "${MODEL_KIND}" \
    --model-path "${CONV_MODEL}" > "${LOG}/offline_ppl.log" 2>&1 &
  pids+=($!)
  CUDA_VISIBLE_DEVICES="${NAT_GPU}" "${NAT_PY}" -u "${EVAL}/eval_naturalness_editlens.py" \
    --input-jsonl "${OFF}/first_turns.jsonl" --output "${OFF}/naturalness_editlens.jsonl" \
    --summary-output "${OFF}/naturalness_editlens.summary.json" > "${LOG}/offline_nat.log" 2>&1 &
  pids+=($!)
  CUDA_VISIBLE_DEVICES="${IA_JUDGE_GPU}" "${HF_PY}" -u "${EVAL}/judge_intent_adherence_qwen.py" \
    --data "${IA_DATA}" --generations "${OFF}/intent_adherence.jsonl" --judge-model "${JUDGE_MODEL}" \
    --output "${OFF}/intent_adherence_qwen_judgments.jsonl" --summary "${OFF}/intent_adherence.summary.json" \
    > "${LOG}/offline_ia_judge.log" 2>&1 &
  pids+=($!)
  "${HF_PY}" -u "${EVAL}/summarize_role_adherence.py" --data "${RA_DATA}" \
    --generations "${OFF}/role_adherence.jsonl" --out "${OFF}/role_adherence.summary.json" > "${LOG}/offline_ra.log" 2>&1
  for p in "${pids[@]}"; do wait "$p"; done
  "${HF_PY}" "${COMMON}/summarize_offline_metrics.py" table --turns "${OFF}/paper_turns.jsonl" --prompts "${HC_PROMPTS}" \
    --ppl-summary "${OFF}/ppl.summary.json" --nat-summary "${OFF}/naturalness_editlens.summary.json" \
    --ra-summary "${OFF}/role_adherence.summary.json" --ia-summary "${OFF}/intent_adherence.summary.json" \
    --model-label "${MODEL_KIND}" --output "${OFF}/table_offline.json" | tee "${OFF}/table_offline.md"
}

for phase in "$@"; do
  log "=== ${phase} (OUT=${OUT}, LIMIT=${LIMIT})"
  "phase_${phase}"
done
