#!/usr/bin/env bash
# Muse-judge columns of the cross-family table: re-judge the Llama+Muse HealthBench trajectories (DCS, pop-only)
# and the Llama IA generations (IA) with Muse-Glimmer-30B, with the same settings as the judge-robustness
# re-judging (reasoning strength low; DCS max_new_tokens 2048, batch 16; IA max_new_tokens 1024, batch 16).
# Run after run_cross_family_eval.sh. Resumable per stage.
#
#   bash code/experiments/cross_family/run_muse_judges.sh
#
# Environment (optional): GPUS (default "0 1 2 3"), MUSE_MODEL, MUSE_JUDGE_DIR (directory with
# judge_dcs_muse.py and judge_ia_muse.py; default code/experiments/judge_robustness),
# PY (interpreter that supports Muse-Glimmer-30B; default python), OUT (default results/cross_family).
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCRIPTS="${ROOT}/code/evaluation/scripts"
cd "${ROOT}"

PY="${PY:-python}"
OUT="${OUT:-results/cross_family}"
LOG="${OUT}/log"
MUSE_MODEL="${MUSE_MODEL:-meta-models/Muse-Glimmer-30B}"
MUSE_JUDGE_DIR="${MUSE_JUDGE_DIR:-${ROOT}/code/experiments/judge_robustness}"
HB_PROMPTS=data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl
INTENT_DATA=data/evaluation/intent_adherence_nq.jsonl
GPUS=(${GPUS:-0 1 2 3}); NG=${#GPUS[@]}
export PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${MUSE_JUDGE_DIR}:${SCRIPTS}:${PYTHONPATH:-}"
mkdir -p "${LOG}"
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${LOG}/run.log"; }

# ---- DCS with the Muse judge
D=${OUT}/dcs_sim/dcs_muse; mkdir -p "${D}/work"
if [[ ! -s "${D}/final_success.summary.json" ]]; then
  "${PY}" "${SCRIPTS}/parallel_eval_helpers.py" split-jsonl --input "${OUT}/dcs_sim/full_sim.jsonl" --out-dir "${D}/work" \
    --prefix input --num-shards "${NG}" --limit -1 --skip-output "${D}/final_success.jsonl" --key-mode id
  log "START Muse DCS judge on GPUs ${GPUS[*]}"
  for i in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} "${PY}" -u "${MUSE_JUDGE_DIR}/judge_dcs_muse.py" \
      --input "${D}/work/input_${i}.jsonl" --output "${D}/work/final_success_${i}.jsonl" \
      --summary-output "${D}/work/final_success_${i}.summary.json" \
      --invalid-pending-output "${D}/work/invalid_${i}.jsonl" --oom-output "${D}/work/oom_${i}.jsonl" \
      --prompt-data "${HB_PROMPTS}" --judge-model "${MUSE_MODEL}" \
      --reasoning-strength low --max-new-tokens 2048 --batch-size 16 --node-policy pop-only \
      > "${LOG}/muse_dcs_judge_${i}.log" 2>&1 &
  done
  wait || true
  "${PY}" "${SCRIPTS}/parallel_eval_helpers.py" merge-jsonl --output "${D}/final_success.jsonl" --existing "${D}/final_success.jsonl" \
    --key-mode id "${D}"/work/final_success_*.jsonl > /dev/null
  "${PY}" "${SCRIPTS}/parallel_eval_helpers.py" summarize-final-success --input "${D}/final_success.jsonl" --summary "${D}/final_success.summary.json"
  log "DONE  Muse DCS judge: $(awk 'NF{n++}END{print n+0}' "${D}/final_success.jsonl") rows"
fi

# ---- IA with the Muse judge
I=${OUT}/offline/ia_muse; mkdir -p "${I}"
if [[ ! -s "${I}/summary.json" ]]; then
  log "START Muse IA judge on GPUs ${GPUS[*]}"
  for i in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} "${PY}" -u "${MUSE_JUDGE_DIR}/judge_ia_muse.py" \
      --data "${INTENT_DATA}" --generations "${OUT}/offline/intent_adherence_user_turns_1000.jsonl" \
      --model-kinds patientlm_llama31 --output "${I}/judgments_shard${i}.jsonl" \
      --judge-model "${MUSE_MODEL}" --reasoning-strength low --max-new-tokens 1024 --batch-size 16 \
      --shard "$i" --num-shards "${NG}" > "${LOG}/muse_ia_judge_${i}.log" 2>&1 &
  done
  wait || true
  cat "${I}"/judgments_shard*.jsonl > "${I}/judgments.jsonl"
  "${PY}" - "${I}/judgments.jsonl" "${I}/summary.json" <<'PY'
import json, sys
from judge_intent_adherence_qwen import summarize
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
s = {"metric": "Intent Adherence", "judge": "Muse-Glimmer-30B (reasoning=low)", "n_rows": len(rows),
     "n_unique": len({(r["model_kind"], str(r["id"])) for r in rows}),
     "n_parse_fail": sum(not r.get("judge_parse_ok", True) for r in rows), "models": summarize(rows)}
open(sys.argv[2], "w").write(json.dumps(s, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({k: (v["n"], v["intent_adherence"]) for k, v in s["models"].items()}))
PY
  log "DONE  Muse IA judge"
fi
log "MUSE JUDGES DONE"
