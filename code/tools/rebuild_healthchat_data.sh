#!/usr/bin/env bash
# Rebuild the HealthChat-derived data that is not redistributed in this repository.
#
#   bash code/tools/rebuild_healthchat_data.sh
#   STAGES="prepare eval" bash code/tools/rebuild_healthchat_data.sh   # run selected stages only
#
# Stages (in order):
#   download    HealthChat-11K annotations at the revision used in the paper
#   merge       join each annotation with its source conversation (LMSYS-Chat-1M, WildChat-1M)
#   export      ShareGPT export, restricted to the case ids in data/healthchat/splits.json
#   annotate    structured patient intents and disclosure items (Qwen3.5-27B)
#   controller  per-item controller instructions (Qwen3.5-27B)
#   prepare     data/training/patientlm/{train,val}.parquet in the released splits
#   userlm      data/training/userlm/system_prompts.jsonl (high-level intents for the UserLM baseline)
#   eval        data/evaluation/sample_test.jsonl and userlm_style_prompts_test.jsonl
#   ctrl_eval   data/controller/patientlm_dataset.jsonl (controller evaluation set)
#
# LMSYS-Chat-1M is gated: accept its license at https://huggingface.co/datasets/lmsys/lmsys-chat-1m
# and run `huggingface-cli login` first. The annotate, controller and ctrl_eval stages sample from
# an LLM, so the rebuilt annotations will differ in wording from the ones used in the paper.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PY="${PYTHON_BIN:-python}"
GPU_GROUPS="${GPU_GROUPS:-0,1;2,3;4,5;6,7}"
NUM_WORKERS="${NUM_WORKERS:-4}"
STAGES="${STAGES:-download merge export annotate controller prepare userlm eval ctrl_eval}"
SPLITS="data/healthchat/splits.json"
SHAREGPT="raw_data/HealthChat-11K_sharegpt/HealthChat-11K_sharegpt.jsonl"
GEN="generated_data/healthchat_rebuild"
mkdir -p "$GEN"

has() { [[ " $STAGES " == *" $1 "* ]]; }
log() { echo "[$(date '+%F %T')] $*"; }

if has download; then
  log "download HealthChat-11K"
  "$PY" code/tools/download_healthchat.py
fi
if has merge; then
  log "join source conversations"
  "$PY" code/tools/merge_healthchat_with_sources.py
fi
if has export; then
  log "ShareGPT export"
  "$PY" code/tools/export_healthchat_sharegpt.py
  "$PY" code/tools/select_healthchat_cases.py --sharegpt "$SHAREGPT" --splits "$SPLITS" \
    --groups train,val --output "$GEN/healthchat_cases.jsonl"
  "$PY" code/tools/select_healthchat_cases.py --sharegpt "$SHAREGPT" --splits "$SPLITS" \
    --groups controller_eval --output "$GEN/healthchat_controller_eval_cases.jsonl"
fi
if has annotate; then
  log "patient intents and disclosure items"
  "$PY" code/data_generation/generate_patientlm_data_4_cut.py \
    --data "$GEN/healthchat_cases.jsonl" --output "$GEN/patientlm_dataset.jsonl" \
    --num-workers "$NUM_WORKERS" --gpu-groups "$GPU_GROUPS"
fi
if has controller; then
  log "controller instructions"
  "$PY" code/data_generation/generate_controller_prompt_4_cut.py \
    --data "$GEN/patientlm_dataset.jsonl" --output "$GEN/patientlm_dataset_with_controller_prompt.jsonl" \
    --num-workers "$NUM_WORKERS" --gpu-groups "$GPU_GROUPS"
fi
if has prepare; then
  log "training parquet"
  "$PY" code/training/prepare_data.py \
    --patientlm "$GEN/patientlm_dataset_with_controller_prompt.jsonl" \
    --healthchat "$SHAREGPT" --output_dir data/training/patientlm --split_ids "$SPLITS"
fi
if has userlm; then
  log "UserLM intents"
  "$PY" code/data_generation/generate_userlm_system_prompt.py \
    --patientlm "$GEN/patientlm_dataset_with_controller_prompt.jsonl" --healthchat "$SHAREGPT" \
    --output "$GEN/userlm_system_prompts.jsonl" --num-workers 2 \
    --gpu-groups "${USERLM_GPU_GROUPS:-0,1;2,3}"
  mkdir -p data/training/userlm
  cp "$GEN/userlm_system_prompts.jsonl" data/training/userlm/system_prompts.jsonl
fi
if has eval; then
  log "evaluation cases"
  "$PY" code/tools/build_healthchat_eval_sample.py --val-parquet data/training/patientlm/val.parquet \
    --splits "$SPLITS" --output data/evaluation/sample_test.jsonl
  "$PY" code/evaluation/scripts/generate_userlm_style_prompts.py \
    --sample data/evaluation/sample_test.jsonl --output data/evaluation/userlm_style_prompts_test.jsonl
fi
if has ctrl_eval; then
  log "controller evaluation set"
  "$PY" code/data_generation/generate_patientlm_data_4.py \
    --data "$GEN/healthchat_controller_eval_cases.jsonl" --output "$GEN/controller_eval_dataset.jsonl" \
    --num-workers "$NUM_WORKERS" --gpu-groups "$GPU_GROUPS"
  mkdir -p data/controller
  cp "$GEN/controller_eval_dataset.jsonl" data/controller/patientlm_dataset.jsonl
fi
log "done"
