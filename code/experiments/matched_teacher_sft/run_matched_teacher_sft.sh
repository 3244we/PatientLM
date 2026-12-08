#!/usr/bin/env bash
# Teacher-generated SFT under matched budgets.
#
# All three assistant-training regimes use one example per assistant turn, with
# the loss on that turn only, and left truncation. The teacher-generated
# dialogues (written by the README's "One-pass teacher supervision" commands)
# are expanded to that format, split with the same 950/50 case split, and
# Qwen2.5-7B-Instruct is trained for three epochs.
#
# Budget: 6,187 train rows / global batch 32 -> 193 steps per epoch.
# The cosine schedule runs over three epochs; a checkpoint is saved and merged
# after every epoch (steps 193, 386, 579). Other hyper-parameters follow
# code/assistant_training/configs/qwen25_7b_medical_distill_verl_qwen35.yaml
# (lr 5e-6, warmup 3%, global batch 32, micro-batch 1, max length 4,096).
#
# Usage (from anywhere):
#   bash code/experiments/matched_teacher_sft/run_matched_teacher_sft.sh
# Environment overrides: N_GPUS (default 4, as in the paper), CUDA_VISIBLE_DEVICES,
# MASTER_PORT, PYTHON, DIALOGUE_SFT, OUT_ROOT, MODEL_PATH.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${ROOT}"
HERE="code/experiments/matched_teacher_sft"
PY="${PYTHON:-python}"

DIALOGUE_SFT="${DIALOGUE_SFT:-data/assistant_training/teacher_sft.jsonl}"
DATA_DIR="${DATA_DIR:-data/assistant_training}"
SFT_JSONL="${DATA_DIR}/teacher_turn_level_sft.jsonl"
STATS_JSON="${DATA_DIR}/teacher_turn_level_sft.stats.json"
PARQUET_DIR="${DATA_DIR}/teacher_generated_turn_level_sft"
OUT_ROOT="${OUT_ROOT:-results/matched_teacher_sft}"
TRAIN_OUT="${OUT_ROOT}/checkpoints"
MERGED_ROOT="${OUT_ROOT}/merged"
LOG_DIR="${OUT_ROOT}/logs"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"

TOTAL_EPOCHS=3
GLOBAL_BATCH=32
N_GPUS="${N_GPUS:-4}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((N_GPUS - 1)))}"
MASTER_PORT="${MASTER_PORT:-29831}"

mkdir -p "${LOG_DIR}" "${MERGED_ROOT}"
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${LOG_DIR}/run.log"; }

# 1. Turn-level data and case-level 950/50 split.
if [[ ! -s "${PARQUET_DIR}/train.parquet" ]]; then
  [[ -s "${DIALOGUE_SFT}" ]] || { echo "Missing ${DIALOGUE_SFT}; run the README's one-pass teacher commands first."; exit 2; }
  log "Building turn-level teacher SFT data."
  "${PY}" "${HERE}/build_turn_level_teacher_sft.py" \
    --input "${DIALOGUE_SFT}" --output "${SFT_JSONL}" --stats-output "${STATS_JSON}"
  "${PY}" code/assistant_training/scripts/prepare_distill_parquet_case_split.py \
    --input "${SFT_JSONL}" --output-dir "${PARQUET_DIR}" --val-ratio 0.05 --seed 42
fi

# 2. The validation cases must be the same 50 cases as in the other regimes.
"${PY}" - "${PARQUET_DIR}/metadata.json" "${DATA_DIR}" <<'PY'
import json, sys
from pathlib import Path
new = json.load(open(sys.argv[1]))
assert new["train_cases"] == 950 and new["val_cases"] == 50, new
for name in ["teacher_generated_sft", "patientlm_teacher_offline_sft", "patientlm_online_sft"]:
    ref = Path(sys.argv[2]) / name / "metadata.json"
    if ref.exists():
        assert sorted(new["val_case_ids"]) == sorted(json.load(open(ref))["val_case_ids"]), ref
        print(f"validation cases match {ref}")
print(f"split ok: train_rows={new['train_rows']} val_rows={new['val_rows']}")
PY
TRAIN_ROWS="$("${PY}" -c "import json;print(json.load(open('${PARQUET_DIR}/metadata.json'))['train_rows'])")"
STEPS_PER_EPOCH=$((TRAIN_ROWS / GLOBAL_BATCH))
FINAL_STEP=$((STEPS_PER_EPOCH * TOTAL_EPOCHS))
log "train_rows=${TRAIN_ROWS} steps_per_epoch=${STEPS_PER_EPOCH} total_steps=${FINAL_STEP}"

# 3. Train (skipped if the final checkpoint already exists).
if [[ ! -d "${TRAIN_OUT}/global_step_${FINAL_STEP}" ]]; then
  log "Training on ${N_GPUS} GPUs (${CUDA_VISIBLE_DEVICES})."
  torchrun --nproc_per_node="${N_GPUS}" --nnodes=1 --master_port="${MASTER_PORT}" \
    code/training/patientlm_sft_trainer.py \
    --config-dir code/assistant_training/configs \
    --config-name qwen25_7b_medical_distill_verl_qwen35 \
    "model.path=${MODEL_PATH}" \
    "data.train_files=${PARQUET_DIR}/train.parquet" \
    "data.val_files=${PARQUET_DIR}/val.parquet" \
    "data.train_batch_size=${GLOBAL_BATCH}" \
    data.micro_batch_size_per_gpu=1 \
    data.truncation=left \
    "trainer.total_epochs=${TOTAL_EPOCHS}" \
    "trainer.n_gpus_per_node=${N_GPUS}" \
    trainer.experiment_name=matched_teacher_sft \
    "trainer.default_local_dir=${TRAIN_OUT}" \
    trainer.max_ckpt_to_keep=10 \
    'trainer.logger=[console]' \
    2>&1 | tee "${LOG_DIR}/train.log"
fi
for e in $(seq 1 "${TOTAL_EPOCHS}"); do
  test -d "${TRAIN_OUT}/global_step_$((STEPS_PER_EPOCH * e))" || { log "missing epoch ${e} checkpoint"; exit 1; }
done

# 4. Merge every epoch to Hugging Face format: results/matched_teacher_sft/merged/epoch{1,2,3}.
for e in $(seq 1 "${TOTAL_EPOCHS}"); do
  step=$((STEPS_PER_EPOCH * e))
  target="${MERGED_ROOT}/epoch${e}"
  if [[ -s "${target}/config.json" ]]; then
    log "merge exists: ${target}"; continue
  fi
  log "Merging epoch ${e} (step ${step}) -> ${target}"
  mkdir -p "${target}"
  "${PY}" -m verl.model_merger merge --backend fsdp \
    --local_dir "${TRAIN_OUT}/global_step_${step}" --target_dir "${target}" \
    --trust-remote-code --use_cpu_initialization > "${LOG_DIR}/merge_epoch${e}.log" 2>&1
  test -s "${target}/config.json"
done
log "Done. Merged models under ${MERGED_ROOT}"
