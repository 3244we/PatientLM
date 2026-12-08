#!/usr/bin/env bash
# Re-judge DCS and IA with Muse-Glimmer-30B on existing simulator outputs (judge-robustness table).
# Same items, prompts and score parsing as the Qwen3.6-27B judge; only the judge model changes. Resumable.
#
#   DCS: one NAME=TRAJECTORY pair per simulator (closed-loop HealthBench trajectories, 1,000 rows each):
#     bash code/experiments/judge_robustness/run_muse_rejudge.sh dcs \
#       patientlm=results/.../patientlm_full_sim.jsonl userlm_9b=... qwen36_27b=... gpt54=... userlm_8b=... \
#       patient_simulator=...
#     -> results/judge_robustness/muse_dcs/<NAME>/final_success.jsonl (+ .summary.json)
#
#   IA: one MODEL_KIND=GENERATIONS pair per simulator (intent-adherence probe generations; MODEL_KIND is the
#   model_kind written in that file):
#     bash code/experiments/judge_robustness/run_muse_rejudge.sh ia \
#       patientlm_qwen35_246=results/.../intent_adherence_user_turns_1000.jsonl openai_gpt54_user=... ...
#     -> results/judge_robustness/muse_ia/judgments.jsonl and summary.json
#
# Env: GPU_GROUPS ("0,1 2,3"; one judge worker per entry, a 30B model needs about 60 GB), BATCH_SIZE (16),
#      REASONING (low), MAX_PASSES (3, DCS passes that retry dialogues with unparseable judge output),
#      PY (Python with a transformers version that supports Muse-Glimmer), JUDGE_MODEL, OUT.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../../.." && pwd)"
EVAL="${ROOT}/code/evaluation/scripts"
PY="${PY:-python}"
JUDGE_MODEL="${JUDGE_MODEL:-meta-models/Muse-Glimmer-30B}"
PROMPT_DATA="${ROOT}/data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl"
IA_DATA="${ROOT}/data/evaluation/intent_adherence_nq.jsonl"
OUT="${OUT:-${ROOT}/results/judge_robustness}"
REASONING="${REASONING:-low}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MAX_PASSES="${MAX_PASSES:-3}"
read -r -a GPU_GROUPS <<< "${GPU_GROUPS:-0,1 2,3}"
NUM_SHARDS=${#GPU_GROUPS[@]}
log() { echo "===== $(date -Is) $* ====="; }

usage() { sed -n 2,22p "$0"; exit 2; }
[[ $# -ge 2 ]] || usage
MODE=$1; shift
NAMES=(); FILES=()
for pair in "$@"; do
  [[ "${pair}" == *=* ]] || usage
  NAMES+=("${pair%%=*}"); FILES+=("${pair#*=}")
  [[ -s "${pair#*=}" ]] || { echo "missing input: ${pair#*=}" >&2; exit 1; }
done

validate_dcs() {  # merged summary: 1,000 dialogues and 2,616 items, all scored
  MERGED="$1" SUMMARY="$2" "${PY}" - <<'PY'
import json, os
from pathlib import Path
merged, summary = Path(os.environ["MERGED"]), Path(os.environ["SUMMARY"])
rows = [json.loads(l) for l in merged.open(encoding="utf-8") if l.strip()] if merged.exists() else []
ids = [str(r.get("id") or "") for r in rows]
data = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else {}
expected = {"n_dialogues": 1000, "n_scored_dialogues": 1000, "n_unscored_dialogues": 0, "n_scored_nodes": 2616}
ok = len(rows) == 1000 and len(set(ids)) == 1000 and "" not in ids and all(data.get(k) == v for k, v in expected.items())
print(json.dumps({"ok": ok, "rows": len(rows), "unique_ids": len(set(ids)), **{k: data.get(k) for k in expected}}))
raise SystemExit(0 if ok else 1)
PY
}

dcs_one() {  # NAME TRAJECTORY PASS
  local name=$1 input=$2 pass=$3 shard pids=() status=0 remaining=0
  local work="${OUT}/muse_dcs/${name}/work" merged="${OUT}/muse_dcs/${name}/final_success.jsonl"
  local summary="${OUT}/muse_dcs/${name}/final_success.summary.json"
  mkdir -p "${work}" "${OUT}/logs/muse_dcs/${name}"
  if validate_dcs "${merged}" "${summary}" > /dev/null 2>&1; then log "SKIP validated ${name}"; return 0; fi
  "${PY}" "${EVAL}/parallel_eval_helpers.py" split-jsonl --input "${input}" --out-dir "${work}" --prefix input \
    --num-shards "${NUM_SHARDS}" --limit -1 --skip-output "${merged}" --key-mode id
  for ((shard = 0; shard < NUM_SHARDS; shard++)); do
    remaining=$((remaining + $(awk 'NF { n++ } END { print n + 0 }' "${work}/input_${shard}.jsonl")))
    rm -f "${work}/invalid_${shard}.jsonl" "${work}/oom_${shard}.jsonl"  # retry rows deferred in an earlier pass
  done
  if ((remaining > 0)); then
    log "START ${name} pass=${pass} remaining=${remaining}"
    for ((shard = 0; shard < NUM_SHARDS; shard++)); do
      CUDA_VISIBLE_DEVICES="${GPU_GROUPS[$shard]}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "${PY}" -u "${HERE}/judge_dcs_muse.py" --input "${work}/input_${shard}.jsonl" \
        --output "${work}/final_success_${shard}.jsonl" --summary-output "${work}/final_success_${shard}.summary.json" \
        --invalid-pending-output "${work}/invalid_${shard}.jsonl" --oom-output "${work}/oom_${shard}.jsonl" \
        --prompt-data "${PROMPT_DATA}" --judge-model "${JUDGE_MODEL}" --reasoning-strength "${REASONING}" \
        --max-new-tokens 2048 --batch-size "${BATCH_SIZE}" --node-policy pop-only \
        > "${OUT}/logs/muse_dcs/${name}/worker${shard}.pass${pass}.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "${pid}" || status=$?; done
    ((status == 0)) || log "a worker failed for ${name} (pass ${pass}); merging partial progress"
  fi
  local parts=()
  for ((shard = 0; shard < NUM_SHARDS; shard++)); do parts+=("${work}/final_success_${shard}.jsonl"); done
  "${PY}" "${EVAL}/parallel_eval_helpers.py" merge-jsonl --output "${merged}" --existing "${merged}" --key-mode id "${parts[@]}"
  "${PY}" "${EVAL}/parallel_eval_helpers.py" summarize-final-success --input "${merged}" --summary "${summary}"
  validate_dcs "${merged}" "${summary}"
}

run_dcs() {
  local pass i all_ok
  for ((pass = 1; pass <= MAX_PASSES; pass++)); do
    all_ok=1
    for i in "${!NAMES[@]}"; do dcs_one "${NAMES[$i]}" "${FILES[$i]}" "${pass}" || all_ok=0; done
    ((all_ok == 1)) && { log "DCS: all simulators complete"; return 0; }
  done
  echo "some simulators remain incomplete after ${MAX_PASSES} passes" >&2
  return 1
}

run_ia() {
  local d="${OUT}/muse_ia" shard pids=() status=0 gens=() f
  mkdir -p "${d}" "${OUT}/logs/muse_ia"
  # unique generation files; every listed model_kind is judged
  while read -r f; do gens+=(--generations "${f}"); done < <(printf '%s\n' "${FILES[@]}" | sort -u)
  for ((shard = 0; shard < NUM_SHARDS; shard++)); do
    CUDA_VISIBLE_DEVICES="${GPU_GROUPS[$shard]}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "${PY}" -u "${HERE}/judge_ia_muse.py" --data "${IA_DATA}" "${gens[@]}" --model-kinds "${NAMES[@]}" \
      --output "${d}/judgments_shard${shard}.jsonl" --judge-model "${JUDGE_MODEL}" \
      --reasoning-strength "${REASONING}" --max-new-tokens 1024 --batch-size "${BATCH_SIZE}" \
      --shard "${shard}" --num-shards "${NUM_SHARDS}" > "${OUT}/logs/muse_ia/worker${shard}.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "${pid}" || status=$?; done
  ((status == 0)) || log "an IA worker failed; re-run to resume"
  cat "${d}"/judgments_shard*.jsonl > "${d}/judgments.jsonl"
  "${PY}" - "${d}/judgments.jsonl" "${d}/summary.json" "${EVAL}" <<'PY'
import json, sys
sys.path.insert(0, sys.argv[3])
from judge_intent_adherence_qwen import summarize
rows = {}
for l in open(sys.argv[1]):
    if l.strip():
        r = json.loads(l)
        rows[(r["model_kind"], str(r["id"]))] = r  # one judgment per (model_kind, id)
rows = list(rows.values())
s = {"metric": "Intent Adherence", "judge": "Muse-Glimmer-30B (reasoning=low)", "n_rows": len(rows),
     "n_parse_fail": sum(not r.get("judge_parse_ok", True) for r in rows), "models": summarize(rows)}
open(sys.argv[2], "w").write(json.dumps(s, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({k: (v["n"], v["intent_adherence"]) for k, v in s["models"].items()}), "parse_fail", s["n_parse_fail"])
PY
  return "${status}"
}

case "${MODE}" in
  dcs) run_dcs ;;
  ia) run_ia ;;
  *) usage ;;
esac
