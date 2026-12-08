#!/usr/bin/env bash
# Two-stage Qwen3.5-27B classification of all (assistant turn, patient reaction) pairs.
# One worker per GPU pair; pairs are sharded by crc32(pair_id). Resumable.
#
#   bash code/experiments/adaptivity/run_classify.sh
#
# Environment (optional): GPU_PAIRS (default "0,1 2,3 4,5"), BATCH_SIZE (default 32),
# MODEL (default Qwen/Qwen3.5-27B), PY (default python), OUT (default results/adaptivity),
# SIMS (simulator names in pairs.jsonl to classify).
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
HERE="${ROOT}/code/experiments/adaptivity"
cd "${ROOT}"

PY="${PY:-python}"
MODEL="${MODEL:-Qwen/Qwen3.5-27B}"
OUT="${OUT:-results/adaptivity}"
SIMS="${SIMS:-reference patientlm userlm_9b gpt54_user reference_schedule one_item_per_turn userlm9b_items}"
GPU_PAIRS=(${GPU_PAIRS:-0,1 2,3 4,5})
N=${#GPU_PAIRS[@]}
mkdir -p "${OUT}/log"

pids=()
for i in "${!GPU_PAIRS[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPU_PAIRS[$i]}" "${PY}" -u "${HERE}/classify_pairs.py" \
    --pairs "${OUT}/pairs.jsonl" --out "${OUT}/labels_shard${i}of${N}.jsonl" \
    --done-glob "${OUT}/labels_shard*.jsonl" --model "${MODEL}" --simulators ${SIMS} --stages AB \
    --batch-size "${BATCH_SIZE:-32}" --num-shards "${N}" --shard-index "${i}" \
    > "${OUT}/log/classify_${i}of${N}.log" 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
cat "${OUT}"/labels_shard*.jsonl > "${OUT}/labels.jsonl"
echo "merged -> ${OUT}/labels.jsonl ($(wc -l < "${OUT}/labels.jsonl") lines), rc=${rc}"
exit "${rc}"
