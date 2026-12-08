#!/usr/bin/env bash
# Tables and paired tests for teacher-generated SFT under matched budgets.
#
# 1. R_f / R_m means on the samples valid for all seven models
#    (assistant-training results table and the matched-budget appendix table).
# 2. Paired permutation tests with Holm correction over the 15 pairwise
#    comparisons of Qwen2.5-7B, the two PatientLM regimes and the three
#    teacher-generated SFT epochs, for recall_fact and recall_hall
#    (10,000 sign-flip permutations, 5,000 bootstrap resamples, seed 20260813).
#
# Result files default to the labels used in this directory's README; override
# any of them with the environment variables below.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${ROOT}"
PY="${PYTHON:-python}"
FH="${FACTHALL_DIR:-results/matched_teacher_sft/knowmt/facthall_official_fullsim}"
OUT="${OUT:-results/matched_teacher_sft}"
f() { echo "${FH}/$1_extractive_official_facthall.json"; }

QWEN36_RESULT="${QWEN36_RESULT:-$(f qwen36_27b)}"
BASE_RESULT="${BASE_RESULT:-$(f qwen25_7b_base)}"
OFFLINE_RESULT="${OFFLINE_RESULT:-$(f patientlm_offline_sft)}"
ONLINE_RESULT="${ONLINE_RESULT:-$(f patientlm_online_sft)}"
TEACHER_E1_RESULT="${TEACHER_E1_RESULT:-$(f teacher_sft_epoch1)}"
TEACHER_E2_RESULT="${TEACHER_E2_RESULT:-$(f teacher_sft_epoch2)}"
TEACHER_E3_RESULT="${TEACHER_E3_RESULT:-$(f teacher_sft_epoch3)}"

"${PY}" code/experiments/matched_teacher_sft/common_sample_means.py \
  --result "Qwen3.6-27B=${QWEN36_RESULT}" \
  --result "Qwen2.5-7B=${BASE_RESULT}" \
  --result "Teacher-generated SFT, epoch 1=${TEACHER_E1_RESULT}" \
  --result "Teacher-generated SFT, epoch 2=${TEACHER_E2_RESULT}" \
  --result "Teacher-generated SFT, epoch 3=${TEACHER_E3_RESULT}" \
  --result "PatientLM--teacher offline=${OFFLINE_RESULT}" \
  --result "Student-in-the-loop online=${ONLINE_RESULT}" \
  --output "${OUT}/common_sample_means.json"

# The paired-stats script reads <base-dir>/<facthall-dir>/<model>_<protocol>_official_facthall.json,
# so the six inputs are linked into one directory. The model order fixes the RNG stream.
STAGE="${OUT}/paired_stats_inputs/facthall_official_fullsim"
mkdir -p "${STAGE}"
link() { ln -sfn "$(realpath "$2")" "${STAGE}/$1_extractive_official_facthall.json"; }
link qwen25_7b_base "${BASE_RESULT}"
link patientlm_online_sft "${ONLINE_RESULT}"
link patientlm_offline_sft "${OFFLINE_RESULT}"
link teacher_sft_epoch1 "${TEACHER_E1_RESULT}"
link teacher_sft_epoch2 "${TEACHER_E2_RESULT}"
link teacher_sft_epoch3 "${TEACHER_E3_RESULT}"

"${PY}" code/evaluation/scripts/run_knowmt_facthall_paired_stats.py \
  --base-dir "${OUT}/paired_stats_inputs" --facthall-dir facthall_official_fullsim \
  --models qwen25_7b_base patientlm_online_sft patientlm_offline_sft \
           teacher_sft_epoch1 teacher_sft_epoch2 teacher_sft_epoch3 \
  --protocols extractive --metrics recall_fact recall_hall \
  --output "${OUT}/knowmt_recall_paired_stats.json" \
  --md-output "${OUT}/knowmt_recall_paired_stats.md"
