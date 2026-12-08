#!/usr/bin/env bash
# Cross-family patient model: train PatientLM on Llama-3.1-8B-Instruct with the same data, split and
# recipe as the Qwen3.5-9B PatientLM (lr 1e-5, cosine, 20 warmup steps, 1 epoch, global batch 32,
# micro batch 2, max length 4096; 246 steps), merge the checkpoint and compute patient-token
# validation PPL with the Llama tokenizer.
#
# Usage (from anywhere):
#   bash code/experiments/cross_family/train_llama31_patientlm.sh
# Overridable: MODEL_PATH, CUDA_VISIBLE_DEVICES, N_GPUS, MASTER_PORT, PY, TORCHRUN, MERGED_DIR
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
HERE="${ROOT}/code/experiments/cross_family"
TRAIN_DIR="${ROOT}/code/training"
cd "${ROOT}"

MODEL_PATH="${MODEL_PATH:-meta-llama/Llama-3.1-8B-Instruct}"
PY="${PY:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
N_GPUS="${N_GPUS:-${#GPU_LIST[@]}}"
MASTER_PORT="${MASTER_PORT:-29781}"

EXP="PatientLM-Llama3.1-8B-Instruct-patient-only-v1-lr1e5-epoch1"
VAL="data/training/patientlm/val.parquet"
CKPT_ROOT="code/training/checkpoints/PatientLM/${EXP}"
MERGED_DIR="${MERGED_DIR:-code/training/merged/patientlm_llama31}"
OUT_DIR="results/cross_family/train"
mkdir -p "${OUT_DIR}"

export CUDA_VISIBLE_DEVICES
export HYDRA_FULL_ERROR=1
export PYTHONPATH="${TRAIN_DIR}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

# ---- 1. train (skipped if a checkpoint already exists) ----
if compgen -G "${CKPT_ROOT}/global_step_*" >/dev/null; then
  log "SKIP train: checkpoint exists in ${CKPT_ROOT}"
else
  log "START train on ${N_GPUS} GPUs"
  "${TORCHRUN}" --nproc_per_node="${N_GPUS}" --nnodes=1 --master_port="${MASTER_PORT}" \
    "${TRAIN_DIR}/patientlm_sft_trainer.py" \
    --config-dir "${HERE}/config" \
    --config-name patientlm_sft_llama31 \
    "model.path=${MODEL_PATH}" \
    "optim.lr=1e-5" \
    "trainer.experiment_name=${EXP}" \
    "trainer.n_gpus_per_node=${N_GPUS}" \
    "trainer.total_epochs=1" \
    "trainer.max_ckpt_to_keep=1" \
    "trainer.logger=[console]" \
    "data.train_batch_size=32" \
    "data.micro_batch_size_per_gpu=2"
  log "DONE train"
fi

# ---- 2. merge the FSDP checkpoint to a Transformers model directory ----
CKPT="$(find "${CKPT_ROOT}" -maxdepth 1 -type d -name 'global_step_*' | sort -V | tail -1)"
[ -n "${CKPT}" ] || { log "ERROR no checkpoint under ${CKPT_ROOT}"; exit 1; }
if [ -f "${MERGED_DIR}/config.json" ]; then
  log "SKIP merge: ${MERGED_DIR} exists"
else
  mkdir -p "${MERGED_DIR}"
  log "START merge ${CKPT}"
  "${PY}" -u -m verl.model_merger merge --backend fsdp --local_dir "${CKPT}" --target_dir "${MERGED_DIR}" \
    --trust-remote-code --use_cpu_initialization
  # the merged directory needs the tokenizer (and generation config) of the base model for inference and
  # evaluation; files the merger already wrote are kept
  "${PY}" - "${MODEL_PATH}" "${MERGED_DIR}" <<'PY'
import sys
from pathlib import Path
from transformers import AutoTokenizer, GenerationConfig
src, dst = sys.argv[1], Path(sys.argv[2])
if not (dst / "tokenizer_config.json").exists():
    AutoTokenizer.from_pretrained(src).save_pretrained(dst)
if not (dst / "generation_config.json").exists():
    GenerationConfig.from_pretrained(src).save_pretrained(dst)
PY
  log "DONE merge -> ${MERGED_DIR}"
fi

# ---- 3. validation PPL on patient tokens (Llama tokenizer; one shard per GPU) ----
log "START validation PPL"
for shard in $(seq 0 $((N_GPUS - 1))); do
  (
    export CUDA_VISIBLE_DEVICES="${GPU_LIST[$shard]}"
    "${PY}" -u "${TRAIN_DIR}/eval_patientlm_ppl.py" \
      --model "${MERGED_DIR}" --val_parquet "${VAL}" --max_length 4096 --batch_size 1 --dtype bfloat16 \
      --num_shards "${N_GPUS}" --shard_index "${shard}" \
      --dataset_path "${HERE}/patientlm_dataset_llama31.py" --dataset_name PatientLMDatasetLlama31 \
      --progress_every 50 > "${OUT_DIR}/val_ppl_shard${shard}.log" 2>&1
  ) &
done
wait
"${PY}" - "${OUT_DIR}" <<'PY'
import math, re, sys
from pathlib import Path
out = Path(sys.argv[1])
tok = nll = 0.0
for p in sorted(out.glob("val_ppl_shard*.log")):
    t = p.read_text()
    n = int(re.findall(r"^user_tokens=(\d+)", t, re.M)[-1])
    l = float(re.findall(r"^val_loss_user=([0-9.]+)", t, re.M)[-1])
    tok += n; nll += l * n
loss = nll / tok
(out / "val_ppl.tsv").write_text(f"user_tokens\tval_loss_user\tval_ppl_user\n{int(tok)}\t{loss:.6f}\t{math.exp(loss):.4f}\n")
print(f"validation patient-token PPL {math.exp(loss):.4f} ({int(tok)} tokens)")
PY
log "DONE; merged model: ${MERGED_DIR}"
