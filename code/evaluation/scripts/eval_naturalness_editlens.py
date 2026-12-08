#!/usr/bin/env python3
"""Score first-turn naturalness with Pangram EditLens."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForSequenceClassification, AutoTokenizer


DEFAULT_OUTPUTS = "./results"
DEFAULT_HUMAN_REFERENCE = (
    "./data/evaluation/"
    "sample_test.jsonl"
)
DEFAULT_BASE_MODEL = "meta-llama/Llama-3.2-3B"
DEFAULT_ADAPTER_MODEL = "pangram/editlens_Llama-3.2-3B"
DEFAULT_CACHE_ROOT = str(Path.home() / ".cache" / "huggingface" / "hub")


class NormedLinear(nn.Module):
    """EditLens Llama checkpoints save a LayerNorm + Linear score head."""

    def __init__(self, hidden_size: int, num_labels: int, device=None, dtype=None):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, device=device, dtype=dtype)
        self.linear = nn.Linear(hidden_size, num_labels, bias=False, device=device, dtype=dtype)

    def forward(self, x):
        return self.linear(self.norm(x))


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def dedupe_first_turns(rows: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for row in rows:
        if row.get("probe") != "first_turn":
            continue
        key = (row.get("model_kind"), str(row.get("id")))
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def completed_score_keys(rows: list[dict], probe: str) -> set[tuple[str | None, str]]:
    return {
        (row.get("model_kind"), str(row.get("id")))
        for row in rows
        if row.get("probe") == probe and row.get("valid_score")
    }


def latest_scores_for_summary(rows: list[dict], probe: str) -> list[dict]:
    latest = {}
    for row in rows:
        if row.get("probe") != probe:
            continue
        key = (row.get("model_kind"), str(row.get("id")))
        old = latest.get(key)
        if old is None or row.get("valid_score") or not old.get("valid_score"):
            latest[key] = row
    return list(latest.values())


def human_reference_rows(path: Path) -> list[dict]:
    rows = []
    for row in load_jsonl(path):
        text = ""
        for turn in row.get("turns", []):
            if turn.get("user_text"):
                text = str(turn["user_text"])
                break
        if not text and row.get("all_questions"):
            text = str(row["all_questions"][0])
        if not text:
            continue
        rows.append(
            {
                "model_kind": "human",
                "probe": "first_turn",
                "id": row["id"],
                "text": text,
            }
        )
    return rows


def input_rows(outputs_dir: Path, human_reference: Path | None) -> list[dict]:
    paths = [
        outputs_dir / "patientlm_first_turn_paper_prompts_1000.jsonl",
        outputs_dir / "userlm_eval_paper_prompts_1000.dedup.jsonl",
        outputs_dir / "base_eval_paper_prompts_1000_maxretry1.jsonl",
        outputs_dir / "qwen36_27b_eval_paper_prompts_1000.jsonl",
    ]
    rows = []
    for path in paths:
        rows.extend(dedupe_first_turns(load_jsonl(path)))
    if human_reference is not None:
        rows.extend(human_reference_rows(human_reference))
    return rows


def cached_snapshot_path(model_name_or_path: str, cache_root: Path) -> Path | None:
    path = Path(model_name_or_path)
    if "/" not in model_name_or_path or path.exists():
        return None
    model_dir = cache_root / f"models--{model_name_or_path.replace('/', '--')}"
    refs_main = model_dir / "refs" / "main"
    if refs_main.exists():
        revision = refs_main.read_text(encoding="utf-8").strip()
        snapshot = model_dir / "snapshots" / revision
        if snapshot.exists():
            return snapshot
    snapshots = sorted((model_dir / "snapshots").glob("*")) if (model_dir / "snapshots").exists() else []
    return snapshots[-1] if snapshots else None


def resolve_model_path(model_name_or_path: str, cache_root: Path, local_files_only: bool) -> str:
    if not local_files_only:
        return model_name_or_path
    snapshot = cached_snapshot_path(model_name_or_path, cache_root)
    return str(snapshot) if snapshot is not None else model_name_or_path


def infer_num_buckets(adapter_path: str) -> int:
    path = Path(adapter_path)
    safetensors_path = path / "adapter_model.safetensors"
    if safetensors_path.exists():
        state_dict = load_file(str(safetensors_path))
        for key, tensor in state_dict.items():
            if "score" in key and "linear.weight" in key:
                return int(tensor.shape[0])
    bin_path = path / "adapter_model.bin"
    if bin_path.exists():
        state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
        for key, tensor in state_dict.items():
            if "score" in key and "linear.weight" in key:
                return int(tensor.shape[0])
    raise ValueError(f"Could not infer EditLens bucket count from {adapter_path}")


def load_detector(
    base_model: str,
    adapter_model: str,
    cache_root: Path,
    local_files_only: bool,
    device_map: str,
) -> tuple[AutoTokenizer, PeftModel, torch.device]:
    base_path = resolve_model_path(base_model, cache_root, local_files_only)
    adapter_path = resolve_model_path(adapter_model, cache_root, local_files_only)
    num_buckets = infer_num_buckets(adapter_path)
    print(f"inferred n_buckets={num_buckets}", flush=True)
    if device_map == "single":
        target_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if target_device.type == "cuda" else torch.float32
        hf_device_map = None
    elif device_map == "auto":
        target_device = None
        dtype = torch.float16
        hf_device_map = "auto"
    else:
        target_device = torch.device("cpu")
        dtype = torch.float32
        hf_device_map = None

    tokenizer = AutoTokenizer.from_pretrained(
        base_path,
        local_files_only=local_files_only,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        base_path,
        torch_dtype=dtype,
        device_map=hf_device_map,
        trust_remote_code=True,
        num_labels=num_buckets,
        local_files_only=local_files_only,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    if hasattr(model, "score") and isinstance(model.score, nn.Linear):
        hidden_size = model.config.hidden_size
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        model.score = NormedLinear(hidden_size, num_buckets, device=device, dtype=dtype)
    model = PeftModel.from_pretrained(
        model,
        adapter_path,
        local_files_only=local_files_only,
    )
    if target_device is not None:
        model = model.to(target_device)
    model.eval()
    device = next(model.parameters()).device
    return tokenizer, model, device


def classify(ai_probability: float, threshold: float) -> str:
    return "ai_generated" if ai_probability >= threshold else "human_written"


def score_batch(
    tokenizer,
    model,
    texts: list[str],
    max_length: int,
) -> tuple[list[float], float]:
    start = time.time()
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    first_device = next(model.parameters()).device
    encoded = {key: value.to(first_device) for key, value in encoded.items()}
    with torch.no_grad():
        outputs = model(**encoded)
        probs = torch.softmax(outputs.logits.float(), dim=-1)
        bucket_values = torch.arange(
            probs.shape[-1],
            dtype=probs.dtype,
            device=probs.device,
        ) / max(probs.shape[-1] - 1, 1)
        ai_scores = probs.matmul(bucket_values).cpu().tolist()
    return ai_scores, time.time() - start


def summarize(rows: list[dict]) -> dict:
    by_model = defaultdict(list)
    for row in rows:
        by_model[row["model_kind"]].append(row)

    summary = {}
    for model, items in sorted(by_model.items()):
        ai_probs = [float(item["ai_probability"]) for item in items]
        human_probs = [float(item["human_likelihood"]) for item in items]
        labels = defaultdict(int)
        valid = 0
        for item in items:
            labels[item["label"]] += 1
            valid += bool(item.get("valid_score"))
        summary[model] = {
            "n": len(items),
            "valid_n": valid,
            "mean_ai_probability": sum(ai_probs) / len(ai_probs) if ai_probs else float("nan"),
            "mean_human_likelihood": sum(human_probs) / len(human_probs) if human_probs else float("nan"),
            "labels": dict(sorted(labels.items())),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", default=DEFAULT_OUTPUTS)
    parser.add_argument("--input-jsonl", default=None)
    parser.add_argument("--human-reference", default=DEFAULT_HUMAN_REFERENCE)
    parser.add_argument("--no-human-reference", action="store_true")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-model", default=DEFAULT_ADAPTER_MODEL)
    parser.add_argument("--cache-root", default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--device-map",
        choices=["single", "auto", "cpu"],
        default="single",
        help=(
            "Device placement for the EditLens detector. The default keeps the "
            "sequence-classification model on one device so the score head and "
            "hidden states do not land on different GPUs."
        ),
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    probe = "naturalness_editlens_llama32_3b"
    done = completed_score_keys(load_jsonl(out_path), probe)

    if args.input_jsonl:
        rows = load_jsonl(Path(args.input_jsonl))
    else:
        human_reference = None if args.no_human_reference else Path(args.human_reference)
        rows = input_rows(Path(args.outputs_dir), human_reference)
    if args.limit > 0:
        rows = rows[: args.limit]

    pending = [
        row
        for row in rows
        if (row.get("model_kind"), str(row.get("id"))) not in done
    ]

    print(f"loading base: {args.base_model}", flush=True)
    print(f"loading adapter: {args.adapter_model}", flush=True)
    tokenizer, model, device = load_detector(
        args.base_model,
        args.adapter_model,
        Path(args.cache_root),
        args.local_files_only,
        args.device_map,
    )
    print(f"detector loaded, first parameter on {device}", flush=True)

    for start in range(0, len(pending), args.batch_size):
        batch = pending[start : start + args.batch_size]
        texts = [str(row.get("text") or "") for row in batch]
        try:
            probabilities, latency = score_batch(tokenizer, model, texts, args.max_length)
            per_item_latency = latency / len(batch) if batch else 0.0
            for offset, (row, text, ai_probability) in enumerate(zip(batch, texts, probabilities), start=1):
                human_likelihood = 1.0 - ai_probability
                result = {
                    "model_kind": row["model_kind"],
                    "probe": probe,
                    "id": row["id"],
                    "text": text,
                    "ai_probability": ai_probability,
                    "human_likelihood": human_likelihood,
                    "score": human_likelihood * 100.0,
                    "label": classify(ai_probability, args.threshold),
                    "threshold": args.threshold,
                    "latency_sec": per_item_latency,
                    "valid_score": True,
                }
                append_jsonl(out_path, result)
                print(
                    f"[{start + offset}/{len(pending)}] {row['model_kind']} id={row['id']} "
                    f"human={human_likelihood:.4f} ai={ai_probability:.4f}",
                    flush=True,
                )
        except Exception as exc:
            for row, text in zip(batch, texts):
                result = {
                    "model_kind": row["model_kind"],
                    "probe": probe,
                    "id": row["id"],
                    "text": text,
                    "ai_probability": 1.0,
                    "human_likelihood": 0.0,
                    "score": 0.0,
                    "label": "detector_error",
                    "threshold": args.threshold,
                    "latency_sec": 0.0,
                    "valid_score": False,
                    "error": str(exc),
                }
                append_jsonl(out_path, result)
                print(f"[error] {row['model_kind']} id={row['id']} {exc}", flush=True)

    scored = latest_scores_for_summary(load_jsonl(out_path), probe)
    summary = {
        "metric": "editlens_llama32_3b_ai_detection_naturalness_proxy",
        "direction": "higher_human_likelihood_is_more_human_like",
        "base_model": args.base_model,
        "adapter_model": args.adapter_model,
        "device": str(device),
        "device_map": args.device_map,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "threshold": args.threshold,
        "max_length": args.max_length,
        "note": (
            "Pangram EditLens is used as an AI-detection naturalness proxy. "
            "Following the official EditLens inference recipe, logits are mapped "
            "with softmax and ai_probability is the expected bucket value in [0, 1]; "
            "human_likelihood is computed as 1 - ai_probability."
        ),
        "models": summarize(scored),
    }
    write_json(Path(args.summary_output), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"out={out_path}", flush=True)
    print(f"summary={args.summary_output}", flush=True)


if __name__ == "__main__":
    main()
