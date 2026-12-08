#!/usr/bin/env bash
# Cross-family PatientLM (Llama-3.1-8B patient model + Muse-Glimmer-30B controller): every metric of the
# simulator table with the Qwen3.6-27B judge. One stage at a time on the GPUs in GPUS; every stage skips
# finished work, so the script can be re-run after an interruption.
#
#   OPENAI_API_KEY=... [OPENROUTER_API_KEY=...] bash code/experiments/cross_family/run_cross_family_eval.sh
#
#  S1  F1_end: Muse controller on the 1,000 held-out HealthChat cases (controller_swap.py dump -> gen -> replay)
#  S2  Llama offline generations (first turn, user turns, PPL, IA, RA) on 4 GPUs, then EditLens (Nat)
#  S3  HealthBench interactive simulation (Llama + Muse with the extra rules + GPT-5.4), one worker per GPU
#  S4  Qwen3.6-27B judges: DCS (pop-only) and IA
#  S5  CPU summaries: FTD + F1_end, ID, RA
# The Muse-judge columns (IA and DCS) are computed afterwards by run_muse_judges.sh.
#
# Environment (optional):
#   GPUS            GPU indices (default "0 1 2 3"; the reported run used three GPUs for S3)
#   LLAMA_PATIENTLM merged Llama PatientLM (default code/training/merged/patientlm_llama31)
#   MUSE_MODEL      default meta-models/Muse-Glimmer-30B
#   QWEN36_MODEL    default Qwen/Qwen3.6-27B
#   MUSE_JUDGE_DIR  directory with judge_dcs_muse.py (default code/experiments/judge_robustness)
#   BUDGET_USD      GPT-5.4 budget cap for S3 (default 45)
#   PY / MUSE_PY    Python interpreters (MUSE_PY must support Muse-Glimmer-30B; default python)
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
HERE="${ROOT}/code/experiments/cross_family"
SCRIPTS="${ROOT}/code/evaluation/scripts"
cd "${ROOT}"

OUT="${OUT:-results/cross_family}"
O="${OUT}/offline"
S="${OUT}/dcs_sim"
CS="${OUT}/controller_swap"
LOG="${OUT}/log"
mkdir -p "${O}" "${S}" "${CS}" "${LOG}"

GPUS=(${GPUS:-0 1 2 3})
NG=${#GPUS[@]}
THREADS=${THREADS:-12}
MUSE_BATCH=${MUSE_BATCH:-12}
GEN_BATCH=${GEN_BATCH:-24}

PY="${PY:-python}"
MUSE_PY="${MUSE_PY:-${PY}}"
LLAMA="${LLAMA_PATIENTLM:-code/training/merged/patientlm_llama31}"
MUSE_MODEL="${MUSE_MODEL:-meta-models/Muse-Glimmer-30B}"
QWEN36="${QWEN36_MODEL:-Qwen/Qwen3.6-27B}"
COMPAT="${HERE}/llama31_compat.py"
export MUSE_JUDGE_DIR="${MUSE_JUDGE_DIR:-${ROOT}/code/experiments/judge_robustness}"

SAMPLE=data/evaluation/sample_test.jsonl                       # HealthChat-derived (rebuild_healthchat_data.sh)
UPROMPTS=data/evaluation/userlm_style_prompts_test.jsonl        # HealthChat-derived (rebuild_healthchat_data.sh)
INTENT_DATA=data/evaluation/intent_adherence_nq.jsonl
ROLE_DATA=data/evaluation/role_adherence_commonsenseqa.jsonl
HB_PROMPTS=data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl
EXPECTED=$(awk 'NF{n++}END{print n+0}' "${HB_PROMPTS}")

[[ -n "${OPENAI_API_KEY:-}" ]] || { echo "OPENAI_API_KEY is not set" >&2; exit 2; }
export PYTHONUNBUFFERED=1 PATIENTLM_LLAMA_PATH="${LLAMA}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${LOG}/run.log"; }
rows() { [[ -s "$1" ]] && awk 'NF{n++}END{print n+0}' "$1" || echo 0; }
step() {  # step <name> <done-file> <cmd...>   (failures are logged, not fatal)
  local name=$1 done=$2; shift 2
  if [[ -s "${done}" ]]; then log "SKIP ${name}"; return 0; fi
  log "START ${name}"
  if "$@" > "${LOG}/${name}.log" 2>&1; then log "DONE  ${name}"; else log "FAIL  ${name} (${LOG}/${name}.log)"; fi
}
marked() {  # marked <done-file> <cmd...>: run the command and write the done marker on success
  local done=$1; shift
  "$@" && echo ok > "${done}"
}
muse_gen() {  # muse_gen <label> <controller_swap gen args...>
  local label=$1; shift
  log "START ${label} on GPUs ${GPUS[*]}"
  local i
  for i in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} "${MUSE_PY}" -u "${HERE}/controller_swap.py" gen --model "${MUSE_MODEL}" \
      --prompts "${CS}/prompts.jsonl" --shard "$i" --num-shards "${NG}" --batch-size "${GEN_BATCH}" "$@" \
      > "${LOG}/${label}_${i}.log" 2>&1 &
  done
  wait || true
  log "DONE  ${label}"
}

# ================================================================ S1  F1_end with the Muse controller
if [[ ! -s "${CS}/replay_fix/endf1_summary.json" ]]; then
  [[ -s "${CS}/prompts.jsonl" ]] || "${PY}" "${HERE}/controller_swap.py" dump --sample "${SAMPLE}" \
    --prompts "${CS}/prompts.jsonl" --out-dir "${CS}" > "${LOG}/S1_dump.log" 2>&1
  # terminal-item prompts: original prompt (the extra rules only touch the pending-item prompt)
  muse_gen S1_muse_terminal --only terminal --cache "${CS}/muse_responses.jsonl"
  "${PY}" "${HERE}/controller_swap.py" merge --cache "${CS}/muse_responses.jsonl" >> "${LOG}/S1_merge.log" 2>&1
  # pending-item prompts with the extra rules
  muse_gen S1_muse_pending_fix --variant fix --cache "${CS}/muse_responses_fix.jsonl"
  "${PY}" "${HERE}/controller_swap.py" merge --cache "${CS}/muse_responses_fix.jsonl" >> "${LOG}/S1_merge.log" 2>&1
  step replay_fix "${CS}/replay_fix/endf1_summary.json" \
    "${PY}" -u "${HERE}/controller_swap.py" replay --variant fix --sample "${SAMPLE}" \
      --cache "${CS}/muse_responses_fix.jsonl" --out-dir "${CS}"
fi

# ================================================================ S2  Llama offline generations
log "START S2 Llama offline generations"
(
  export CUDA_VISIBLE_DEVICES=${GPUS[0]}
  step first_turn "${O}/.first_turn.done" marked "${O}/.first_turn.done" \
    "${PY}" -u "${COMPAT}" "${SCRIPTS}/run_patientlm_first_turn_eval.py" --sample "${SAMPLE}" --model-path "${LLAMA}" \
      --output "${O}/patientlm_first_turn_paper_prompts_1000.jsonl"
  step user_turns "${O}/.user_turns.done" marked "${O}/.user_turns.done" \
    "${PY}" -u "${COMPAT}" "${SCRIPTS}/run_patientlm_user_turn_eval.py" --sample "${SAMPLE}" --model-path "${LLAMA}" \
      --output "${O}/patientlm_user_turns_paper_prompts_1000.jsonl"
) &
( export CUDA_VISIBLE_DEVICES=${GPUS[1 % NG]}
  step ppl "${O}/ppl_patientlm_llama31_1000.json" \
    "${PY}" -u "${COMPAT}" "${SCRIPTS}/run_user_turn_ppl.py" --model-kind patientlm --model-path "${LLAMA}" \
      --sample "${SAMPLE}" --prompts "${UPROMPTS}" --output "${O}/ppl_patientlm_llama31_1000.json" ) &
( export CUDA_VISIBLE_DEVICES=${GPUS[2 % NG]}
  step ia_gen "${O}/.ia_gen.done" marked "${O}/.ia_gen.done" \
    "${PY}" -u "${COMPAT}" "${SCRIPTS}/run_intent_adherence_user_eval.py" --model-kind patientlm \
      --model-label patientlm_llama31 --model-path "${LLAMA}" --data "${INTENT_DATA}" \
      --output "${O}/intent_adherence_user_turns_1000.jsonl" ) &
( export CUDA_VISIBLE_DEVICES=${GPUS[3 % NG]}
  step ra_gen "${O}/.ra_gen.done" marked "${O}/.ra_gen.done" \
    "${PY}" -u "${COMPAT}" "${SCRIPTS}/run_role_adherence_user_eval.py" --model-kind patientlm \
      --model-label patientlm_llama31 --model-path "${LLAMA}" --data "${ROLE_DATA}" \
      --output "${O}/role_adherence_user_turns_1000.jsonl" ) &
wait || true
CUDA_VISIBLE_DEVICES=${GPUS[0]} step naturalness "${O}/naturalness_editlens_llama32_3b_1000.summary.json" \
  "${PY}" -u "${SCRIPTS}/eval_naturalness_editlens.py" --outputs-dir "${O}" --human-reference "${SAMPLE}" \
    --output "${O}/naturalness_editlens_llama32_3b_1000.jsonl" \
    --summary-output "${O}/naturalness_editlens_llama32_3b_1000.summary.json"
log "DONE  S2"

# ================================================================ S3  interactive HealthBench simulation
sim_done() { cat "${S}"/full_sim_gpu*.jsonl 2>/dev/null | awk 'NF{n++}END{print n+0}'; }
if [[ "$(sim_done)" -lt "${EXPECTED}" ]]; then
  log "START S3 DCS simulation on GPUs ${GPUS[*]}"
  first=1
  for g in "${GPUS[@]}"; do
    extra=(); [[ ${first} == 1 ]] && extra=(--release-stale) && first=0
    CUDA_VISIBLE_DEVICES=${g} "${MUSE_PY}" -u "${HERE}/run_llama_muse_realtime.py" --prompt-fix \
      --patientlm-model "${LLAMA}" --controller-model "${MUSE_MODEL}" \
      --prompts "${HB_PROMPTS}" --output "${S}/full_sim_gpu${g}.jsonl" \
      --claims-dir "${S}/claims" --partial-dir "${S}/partial" --muse-raw-output "${S}/muse_raw_gpu${g}.jsonl" \
      --budget-ledger "${S}/openai_budget_ledger.json" --budget-usd "${BUDGET_USD:-45}" \
      --threads "${THREADS}" --muse-max-batch "${MUSE_BATCH}" "${extra[@]}" >> "${LOG}/sim_gpu${g}.log" 2>&1 &
    sleep 40   # the first worker releases stale claims before the others start
  done
  wait || true
  log "DONE  S3: $(sim_done)/${EXPECTED}"
fi
"${PY}" "${SCRIPTS}/parallel_eval_helpers.py" merge-jsonl --output "${S}/full_sim.jsonl" --existing "${S}/full_sim.jsonl" \
  --key-mode id "${S}"/full_sim_gpu*.jsonl > /dev/null
if [[ "$(sim_done)" -lt "${EXPECTED}" ]]; then  # budget or API failure: stop for inspection
  log "STOP: S3 incomplete $(sim_done)/${EXPECTED}; see ${LOG}/sim_gpu*.log"; exit 1
fi

# ================================================================ S4  Qwen3.6-27B judges
J=${S}/dcs; mkdir -p "${J}/work"
log "START S4 judges"
NJ=$(( NG > 1 ? NG - 1 : 1 ))
if [[ ! -s "${J}/final_success.summary.json" ]]; then
  "${PY}" - "${S}/full_sim.jsonl" "${J}/work" "${NJ}" <<'PY'
import sys
rows = [l for l in open(sys.argv[1]) if l.strip()]
n = int(sys.argv[3])
for i in range(n):
    open(f"{sys.argv[2]}/input_{i}.jsonl", "w").writelines(rows[i::n])
PY
  for i in $(seq 0 $((NJ - 1))); do
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} "${PY}" -u "${SCRIPTS}/judge_final_dialogue_success.py" \
      --input "${J}/work/input_${i}.jsonl" --output "${J}/work/final_success_${i}.jsonl" \
      --summary-output "${J}/work/final_success_${i}.summary.json" \
      --invalid-pending-output "${J}/work/invalid_${i}.jsonl" \
      --prompt-data "${HB_PROMPTS}" --judge-model "${QWEN36}" \
      --node-policy pop-only --max-new-tokens 256 > "${LOG}/dcs_judge_${i}.log" 2>&1 &
  done
fi
CUDA_VISIBLE_DEVICES=${GPUS[$((NG - 1))]} step ia_judge "${O}/intent_adherence_nq_1000.summary.json" \
  "${PY}" -u "${SCRIPTS}/judge_intent_adherence_qwen.py" --data "${INTENT_DATA}" \
    --generations "${O}/intent_adherence_user_turns_1000.jsonl" --judge-model "${QWEN36}" \
    --output "${O}/intent_adherence_qwen_judgments_1000.jsonl" --summary "${O}/intent_adherence_nq_1000.summary.json" &
wait || true
if [[ ! -s "${J}/final_success.summary.json" ]]; then
  "${PY}" "${SCRIPTS}/parallel_eval_helpers.py" merge-jsonl --output "${J}/final_success.jsonl" \
    --existing "${J}/final_success.jsonl" --key-mode id "${J}"/work/final_success_*.jsonl > /dev/null
  "${PY}" "${SCRIPTS}/parallel_eval_helpers.py" summarize-final-success --input "${J}/final_success.jsonl" \
    --summary "${J}/final_success.summary.json"
fi
log "DONE  S4: DCS rows $(rows "${J}/final_success.jsonl")"

# ================================================================ S5  CPU summaries
cp -f "${CS}/replay_fix/endf1_replay.jsonl" "${O}/patientlm_controller_eval_paper_prompts_1000.jsonl"
step ftd_endf1 "${O}/first_turn_termination_1000.summary.json" \
  "${PY}" -u "${SCRIPTS}/summarize_userlm_base_eval.py" "${O}/patientlm_first_turn_paper_prompts_1000.jsonl" \
    "${O}/patientlm_controller_eval_paper_prompts_1000.jsonl" --out "${O}/first_turn_termination_1000.summary.json"
step intent_decomposition "${O}/intent_decomposition_overlap_1000.summary.json" \
  "${PY}" -u "${SCRIPTS}/eval_intent_decomposition.py" --prompts "${UPROMPTS}" --sample "${SAMPLE}" \
    --outputs-dir "${O}" --out "${O}/intent_decomposition_overlap_1000.summary.json"
step ra_summary "${O}/role_adherence_commonsenseqa_1000.summary.json" \
  "${PY}" -u "${SCRIPTS}/summarize_role_adherence.py" --data "${ROLE_DATA}" \
    --generations "${O}/role_adherence_user_turns_1000.jsonl" --out "${O}/role_adherence_commonsenseqa_1000.summary.json"
log "ALL DONE"
