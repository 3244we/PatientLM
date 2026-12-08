#!/usr/bin/env bash
# Generate KnowMT K-QA medical evaluation assets with 4 workers on 8 GPUs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

BASE_DIR="${PROJECT_DIR}/generated_data/knowmt_kqa_medical_eval"
OUT_DIR="${PROJECT_DIR}/generated_data/knowmt_kqa_medical_llm_generated"
LOG_DIR="${SCRIPT_DIR}/log"
GPU_GROUPS="${GPU_GROUPS:-0,1;2,3;4,5;6,7}"
NUM_WORKERS="${NUM_WORKERS:-4}"

KNOWMT_SOURCE="${PROJECT_DIR}/code/benchmarks/KnowMT-Bench/data/KnowMT_QA.json"
PATIENTLM_BASE="${OUT_DIR}/patientlm_dataset.jsonl"
PATIENTLM_CTRL="${OUT_DIR}/patientlm_dataset_with_controller_prompt.jsonl"
USERLM_OUT="${OUT_DIR}/userlm_system_prompts.jsonl"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

TS="$(date +%Y%m%d_%H%M%S)"
LOG="${LOG_DIR}/generate_knowmt_kqa_medical_8gpu_${TS}.log"

cd "${SCRIPT_DIR}"

{
  echo "[$(date '+%F %T')] START KnowMT K-QA medical generation"
  echo "BASE_DIR=${BASE_DIR}"
  echo "OUT_DIR=${OUT_DIR}"
  echo "GPU_GROUPS=${GPU_GROUPS}"
  echo "NUM_WORKERS=${NUM_WORKERS}"
  echo "SOURCE=${KNOWMT_SOURCE}"

  echo "[$(date '+%F %T')] Stage 1/3: PatientLM system prompts and nodes"
  "${PYTHON_BIN}" -u generate_knowmt_kqa_medical_assets.py \
    --stage patientlm \
    --source "${KNOWMT_SOURCE}" \
    --output "${PATIENTLM_BASE}" \
    --num-workers "${NUM_WORKERS}" \
    --gpu-groups "${GPU_GROUPS}"

  echo "[$(date '+%F %T')] Stage 2/3: controller prompts"
  "${PYTHON_BIN}" -u generate_controller_prompt_4_cut.py \
    --data "${PATIENTLM_BASE}" \
    --output "${PATIENTLM_CTRL}" \
    --num-workers "${NUM_WORKERS}" \
    --gpu-groups "${GPU_GROUPS}"

  echo "[$(date '+%F %T')] Stage 3/3: UserLM system prompts"
  "${PYTHON_BIN}" -u generate_knowmt_kqa_medical_assets.py \
    --stage userlm \
    --source "${KNOWMT_SOURCE}" \
    --patientlm "${PATIENTLM_CTRL}" \
    --output "${USERLM_OUT}" \
    --num-workers "${NUM_WORKERS}" \
    --gpu-groups "${GPU_GROUPS}"

  echo "[$(date '+%F %T')] DONE"
} >"${LOG}" 2>&1
