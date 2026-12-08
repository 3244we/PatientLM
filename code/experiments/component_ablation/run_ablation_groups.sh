#!/usr/bin/env bash
# PatientLM component ablations (table "Component ablation on the 1,000 HealthBench cases").
#
# Usage (from anywhere; paths are relative to the repository root):
#   OPENAI_API_KEY=... bash code/experiments/component_ablation/run_ablation_groups.sh <group> [<group> ...]
#
# Groups (trajectory generation + DCS judging on the 1,000 HealthBench cases,
# GPT-5.4 assistant with 2,048 output tokens, 15 patient turns, same settings as the
# simulator table):
#   prep                 build the same-information UserLM-9B prompt file (CPU, no API)
#   reference_schedule   trained PatientLM, items released at the source conversation's release turns
#   one_item_per_turn    trained PatientLM, rule controller: pop one item per turn, no keep
#   prompted_generator   prompted Qwen3.5-9B + plan + Qwen3.6-27B controller
#   userlm9b_items       matched UserLM-9B, high-level intent + ordered disclosure items (run prep first)
#
# Each group is resumable: finished ids are skipped, and DCS is skipped when its
# validated summary exists.
#
# Environment (all optional):
#   PATIENTLM_MODEL  merged PatientLM (default code/training/merged/patientlm)
#   USERLM9B_MODEL   merged matched UserLM-9B (default code/training/merged/userlm)
#   QWEN35_MODEL     prompted backbone (default Qwen/Qwen3.5-9B)
#   QWEN36_MODEL     controller and DCS judge (default Qwen/Qwen3.6-27B)
#   GPU_PAIRS        GPU pairs for workers that load the 27B model (default "0,1 2,3 4,5 6,7")
#   GPU_SINGLES      GPUs for workers that only load a 9B model (default "0 1 2 3")
#   BUDGET_USD       shared GPT-5.4 budget cap across all groups (default 400)
#   PY / JUDGE_PY    Python interpreters (default python)
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
HERE="${ROOT}/code/experiments/component_ablation"
SCRIPTS="${ROOT}/code/evaluation/scripts"
cd "${ROOT}"   # the evaluation scripts resolve code/ and data/ relative to the repository root

PY="${PY:-python}"
JUDGE_PY="${JUDGE_PY:-${PY}}"

PROMPTS="${PROMPTS:-data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl}"
OUT="${OUT:-results/component_ablation}"
SAME_INFO_USERLM_PROMPTS="${OUT}/data/healthbench_same_info_userlm.jsonl"

PATIENTLM_MODEL="${PATIENTLM_MODEL:-code/training/merged/patientlm}"
USERLM9B_MODEL="${USERLM9B_MODEL:-code/training/merged/userlm}"
QWEN35_MODEL="${QWEN35_MODEL:-Qwen/Qwen3.5-9B}"
QWEN36_MODEL="${QWEN36_MODEL:-Qwen/Qwen3.6-27B}"

LOG="${OUT}/log"
LEDGER="${OUT}/openai_budget_ledger.json"
BUDGET_USD="${BUDGET_USD:-400}"
GPU_PAIRS=(${GPU_PAIRS:-0,1 2,3 4,5 6,7})   # 27B controller / judge workers
GPU_SINGLES=(${GPU_SINGLES:-0 1 2 3})      # 9B-only workers
mkdir -p "${OUT}/data" "${LOG}"
EXPECTED=$(awk 'NF{n++}END{print n+0}' "${PROMPTS}")

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${LOG}/launcher.log"; }
rows() { [[ -s "$1" ]] && awk 'NF{n++}END{print n+0}' "$1" || echo 0; }
need_key() { [[ -n "${OPENAI_API_KEY:-}" ]] || { echo "OPENAI_API_KEY is not set" >&2; exit 2; }; }

shard() {  # shard <input> <workdir> <n> <merged-output>
  "${PY}" "${SCRIPTS}/parallel_eval_helpers.py" split-jsonl --input "$1" --out-dir "$2" \
    --prefix input --num-shards "$3" --limit -1 --skip-output "$4" --key-mode id
}

merge() {  # merge <merged-output> <shard files...>
  local merged=$1; shift
  "${PY}" "${SCRIPTS}/parallel_eval_helpers.py" merge-jsonl --output "${merged}" \
    --existing "${merged}" --key-mode id "$@"
}

# ---------------------------------------------------------------- DCS judge
dcs() {  # dcs <name> <trajectory>
  local name=$1 traj=$2
  local dir="${OUT}/${name}/dcs" merged="${OUT}/${name}/dcs/final_success.jsonl"
  local summary="${OUT}/${name}/dcs/final_success.summary.json"
  mkdir -p "${dir}/work"
  if [[ "$(rows "${merged}")" -eq "${EXPECTED}" && -s "${summary}" ]]; then log "DCS done: ${name}"; return; fi
  [[ "$(rows "${traj}")" -ge "${EXPECTED}" ]] || { log "trajectory incomplete for ${name}: $(rows "${traj}")/${EXPECTED}"; exit 3; }
  shard "${traj}" "${dir}/work" "${#GPU_PAIRS[@]}" "${merged}"
  local pids=() i
  for i in "${!GPU_PAIRS[@]}"; do
    [[ -s "${dir}/work/input_${i}.jsonl" ]] || continue
    CUDA_VISIBLE_DEVICES="${GPU_PAIRS[$i]}" "${JUDGE_PY}" -u "${SCRIPTS}/judge_final_dialogue_success.py" \
      --input "${dir}/work/input_${i}.jsonl" \
      --output "${dir}/work/final_success_${i}.jsonl" \
      --summary-output "${dir}/work/final_success_${i}.summary.json" \
      --invalid-pending-output "${dir}/work/invalid_${i}.jsonl" \
      --prompt-data "${PROMPTS}" --judge-model "${QWEN36_MODEL}" \
      --node-policy pop-only --max-new-tokens 256 \
      > "${LOG}/${name}_dcs_${i}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  merge "${merged}" "${dir}"/work/final_success_*.jsonl
  "${PY}" "${SCRIPTS}/parallel_eval_helpers.py" summarize-final-success --input "${merged}" --summary "${summary}"
  "${PY}" - "${merged}" "${summary}" "${EXPECTED}" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
s = json.load(open(sys.argv[2])); n = int(sys.argv[3])
assert len({r["id"] for r in rows}) == n, len(rows)
assert s.get("n_scored_dialogues") == n, s
if n == 1000:
    assert s.get("n_scored_nodes") == 2616, s
print("DCS", {k: s.get(k) for k in ["final_success_mean", "n_scored_nodes"]})
PY
  log "DCS finished: ${name}"
}

# ---------------------------------------------- realtime-controller groups
realtime_group() {  # realtime_group <name> <ablation> <patient-model> <workers: pairs|singles>
  local name=$1 ablation=$2 patient=$3 mode=$4
  local dir="${OUT}/${name}" merged="${OUT}/${name}/full_sim.jsonl"
  mkdir -p "${dir}/work" "${dir}/partial"
  need_key
  local -a gpus; if [[ "${mode}" == pairs ]]; then gpus=("${GPU_PAIRS[@]}"); else gpus=("${GPU_SINGLES[@]}"); fi
  if [[ "$(rows "${merged}")" -lt "${EXPECTED}" ]]; then
    shard "${PROMPTS}" "${dir}/work" "${#gpus[@]}" "${merged}"
    local pids=() i devs
    for i in "${!gpus[@]}"; do
      [[ -s "${dir}/work/input_${i}.jsonl" ]] || continue
      devs=$(seq -s, 0 $(( $(tr -cd , <<<"${gpus[$i]}" | wc -c) )))
      CUDA_VISIBLE_DEVICES="${gpus[$i]}" "${PY}" -u "${HERE}/run_ablation_realtime_full_sim.py" \
        --ablation "${ablation}" \
        --prompts "${dir}/work/input_${i}.jsonl" \
        --output "${dir}/work/full_sim_${i}.jsonl" \
        --summary-output "${dir}/work/full_sim_${i}.summary.json" \
        --patientlm-model "${patient}" --controller-model "${QWEN36_MODEL}" \
        --patient-devices "${devs}" --controller-devices "${devs}" \
        --patient-memory auto --controller-memory auto \
        --model-label "${name}" --limit -1 --max-turns 15 \
        --assistant-max-output-tokens 2048 --user-max-new-tokens 96 --controller-max-new-tokens 512 \
        --budget-usd "${BUDGET_USD}" --budget-ledger "${LEDGER}" \
        --partial-dir "${dir}/partial" \
        > "${LOG}/${name}_sim_${i}.log" 2>&1 &
      pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p"; done
    merge "${merged}" "${dir}"/work/full_sim_*.jsonl
  fi
  "${PY}" "${HERE}/run_ablation_realtime_full_sim.py" --ablation "${ablation}" \
    --prompts "${PROMPTS}" --output "${merged}" --summary-output "${dir}/full_sim.summary.json" --summarize-only
  log "trajectories ${name}: $(rows "${merged}")/${EXPECTED}"
  dcs "${name}" "${merged}"
}

# ------------------------- self-paced / scheduled groups (run_openai_assistant_healthbench_full_sim.py)
baseline_group() {  # baseline_group <name> <model-kind> <model-path> <prompts>
  local name=$1 kind=$2 model=$3 prompts=$4
  local dir="${OUT}/${name}" merged="${OUT}/${name}/full_sim.jsonl"
  mkdir -p "${dir}/work"
  need_key
  [[ -s "${prompts}" ]] || { echo "missing prompts ${prompts}; run prep first" >&2; exit 4; }
  local -a gpus=("${GPU_SINGLES[@]}")
  if [[ "$(rows "${merged}")" -lt "${EXPECTED}" ]]; then
    shard "${prompts}" "${dir}/work" "${#gpus[@]}" "${merged}"
    local pids=() i
    for i in "${!gpus[@]}"; do
      [[ -s "${dir}/work/input_${i}.jsonl" ]] || continue
      CUDA_VISIBLE_DEVICES="${gpus[$i]}" "${PY}" -u "${SCRIPTS}/run_openai_assistant_healthbench_full_sim.py" \
        --prompts "${dir}/work/input_${i}.jsonl" \
        --output "${dir}/work/full_sim_${i}.jsonl" \
        --summary-output "${dir}/work/full_sim_${i}.summary.json" \
        --model-kind "${kind}" --model-label "${name}" --user-model-path "${model}" \
        --openai-assistant-model gpt-5.4 --reasoning-effort none \
        --limit -1 --max-turns 15 --max-retries 8 \
        --user-max-new-tokens 96 --assistant-max-output-tokens 2048 \
        --budget-usd "${BUDGET_USD}" --budget-ledger "${LEDGER}" \
        > "${LOG}/${name}_sim_${i}.log" 2>&1 &
      pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p"; done
    merge "${merged}" "${dir}"/work/full_sim_*.jsonl
  fi
  "${PY}" "${SCRIPTS}/run_openai_assistant_healthbench_full_sim.py" --model-kind "${kind}" \
    --model-label "${name}" --output "${merged}" --summary-output "${dir}/full_sim.summary.json" --summarize-only
  log "trajectories ${name}: $(rows "${merged}")/${EXPECTED}"
  dcs "${name}" "${merged}"
}

prep() {
  "${PY}" "${HERE}/build_same_info_prompts.py" --input "${PROMPTS}" --keys userlm_system_prompt \
    --output "${SAME_INFO_USERLM_PROMPTS}"
}

[[ $# -gt 0 ]] || { sed -n '2,28p' "$0"; exit 1; }
for group in "$@"; do
  log "START ${group}"
  case "${group}" in
    prep)               prep ;;
    # --model-kind patientlm replays the source conversation's pop/keep sequence (scheduled_action)
    reference_schedule) baseline_group reference_schedule patientlm "${PATIENTLM_MODEL}" "${PROMPTS}" ;;
    one_item_per_turn)  realtime_group one_item_per_turn rule_controller "${PATIENTLM_MODEL}" singles ;;
    prompted_generator) realtime_group prompted_generator prompted_patient "${QWEN35_MODEL}" pairs ;;
    userlm9b_items)     baseline_group userlm9b_items userlm "${USERLM9B_MODEL}" "${SAME_INFO_USERLM_PROMPTS}" ;;
    *) echo "unknown group: ${group}" >&2; exit 1 ;;
  esac
  log "DONE ${group}"
done
