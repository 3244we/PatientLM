#!/usr/bin/env bash
# Nat, AI (%) and ID columns of the component ablation table, plus the 4-gram copy rate quoted
# in the text, computed on the patient turns of the same interactive trajectories as DCS.
#
#   bash code/experiments/component_ablation/run_three_metrics.sh
#
# Stage 1 (CPU): ID and copy rate per variant + one EditLens input row per patient turn.
# Stage 2 (one GPU, Llama-3.2-3B + EditLens adapter): EditLens human likelihood and AI label.
# Stage 3 (CPU): report with DCS, Nat, AI (%), ID, copy rate.
# No API cost. Stage 2 is skipped when its summary exists.
#
# Inputs (override with environment variables):
#   ABL                 output root of run_ablation_groups.sh (default results/component_ablation)
#   PATIENTLM_TRAJ      PatientLM HealthBench trajectory (run_patientlm_realtime_controller_openai_assistant_full_sim.py)
#   PATIENTLM_DCS       its per-case DCS (judge_final_dialogue_success.py --node-policy pop-only)
#   USERLM9B_TRAJ       matched UserLM-9B trajectory (run_openai_assistant_healthbench_full_sim.py --model-kind userlm)
#   USERLM9B_DCS        its per-case DCS
#   GPU                 GPU for EditLens (default 0)
#   PY / EDITLENS_PY    Python interpreters; EditLens needs peft (default python)
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
HERE="${ROOT}/code/experiments/component_ablation"
SCRIPTS="${ROOT}/code/evaluation/scripts"
cd "${ROOT}"

PY="${PY:-python}"
EDITLENS_PY="${EDITLENS_PY:-${PY}}"
GPU="${GPU:-0}"
ABL="${ABL:-results/component_ablation}"
PROMPTS="${PROMPTS:-data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl}"
PATIENTLM_TRAJ="${PATIENTLM_TRAJ:-results/healthbench_sim/patientlm/full_sim.jsonl}"
PATIENTLM_DCS="${PATIENTLM_DCS:-results/healthbench_sim/patientlm/dcs/final_success.jsonl}"
USERLM9B_TRAJ="${USERLM9B_TRAJ:-results/healthbench_sim/userlm9b/full_sim.jsonl}"
USERLM9B_DCS="${USERLM9B_DCS:-results/healthbench_sim/userlm9b/dcs/final_success.jsonl}"
IDS_FROM="${IDS_FROM:-${PATIENTLM_TRAJ}}"   # all variants cover the same 1,000 cases
OUT="${OUT:-${ABL}/naturalness_overlap}"
mkdir -p "${OUT}"
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

# name | trajectory | DCS per-case file   (table order)
SIMS=(
  "userlm9b|${USERLM9B_TRAJ}|${USERLM9B_DCS}"
  "userlm9b_items|${ABL}/userlm9b_items/full_sim.jsonl|${ABL}/userlm9b_items/dcs/final_success.jsonl"
  "reference_schedule|${ABL}/reference_schedule/full_sim.jsonl|${ABL}/reference_schedule/dcs/final_success.jsonl"
  "one_item_per_turn|${ABL}/one_item_per_turn/full_sim.jsonl|${ABL}/one_item_per_turn/dcs/final_success.jsonl"
  "prompted_generator|${ABL}/prompted_generator/full_sim.jsonl|${ABL}/prompted_generator/dcs/final_success.jsonl"
  "patientlm|${PATIENTLM_TRAJ}|${PATIENTLM_DCS}"
)

sim_args=(); dcs_args=(); order=()
for s in "${SIMS[@]}"; do
  IFS='|' read -r name traj dcs <<<"${s}"
  sim_args+=(--sim "${name}=${traj}"); dcs_args+=(--dcs "${name}=${dcs}"); order+=("${name}")
done

# 1. overlap + EditLens input (CPU)
log "overlap"
"${PY}" "${HERE}/eval_overlap_and_prepare_nat.py" "${sim_args[@]}" --ids-from "${IDS_FROM}" \
  --prompts "${PROMPTS}" --out-dir "${OUT}"

# 2. EditLens utterance naturalness (one GPU, 3B detector)
if [[ ! -s "${OUT}/editlens.summary.json" ]]; then
  log "EditLens on GPU ${GPU}"
  CUDA_VISIBLE_DEVICES="${GPU}" "${EDITLENS_PY}" -u "${SCRIPTS}/eval_naturalness_editlens.py" \
    --input-jsonl "${OUT}/editlens_input.jsonl" --output "${OUT}/editlens.jsonl" \
    --summary-output "${OUT}/editlens.summary.json"
fi

# 3. report
"${PY}" "${HERE}/three_metrics_report.py" --ids-from "${IDS_FROM}" "${dcs_args[@]}" \
  --editlens "${OUT}/editlens.jsonl" --overlap "${OUT}/overlap_summary.json" \
  --order "${order[@]}" --output "${OUT}/report.json" | tee "${OUT}/report.md"
log "done -> ${OUT}/report.md"
