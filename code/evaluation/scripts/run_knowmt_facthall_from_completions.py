#!/usr/bin/env python3
"""Run KnowMT-Bench fact/hall metrics from existing completion JSONL files.

This is an adapter around the official KnowMT-Bench stage-2/stage-3 logic. It
reuses completions we have already generated, then computes the official
F1_fact/F1_hall metrics for either the original multi-turn protocol or the
extractive single-turn protocol.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import numpy as np
import os
import sys
import types
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_KNOWMT_ROOT = Path("./code/benchmarks/KnowMT-Bench")
DEFAULT_SOURCE = DEFAULT_KNOWMT_ROOT / "data" / "KnowMT_QA.json"
DEFAULT_QWEN25_32B = (
    "Qwen/Qwen2.5-32B-Instruct"
)
DEFAULT_QWEN25_14B = (
    "Qwen/Qwen2.5-14B-Instruct"
)


def install_tiktoken_fallback() -> None:
    try:
        import tiktoken  # noqa: F401
        return
    except Exception:
        pass

    class _SimpleEncoding:
        def encode(self, text: str) -> list[int]:
            return list(str(text or "").encode("utf-8"))

    fake = types.ModuleType("tiktoken")
    fake.encoding_for_model = lambda _model: _SimpleEncoding()  # type: ignore[attr-defined]
    sys.modules["tiktoken"] = fake


def import_official_modules(knowmt_root: Path, decompose_path: str, eval_path: str):
    install_tiktoken_fallback()
    sys.path.insert(0, str(knowmt_root))
    models_pkg = types.ModuleType("models")
    models_pkg.__path__ = [str(knowmt_root / "models")]  # type: ignore[attr-defined]
    sys.modules["models"] = models_pkg
    utils_pkg = types.ModuleType("utils")
    utils_pkg.__path__ = [str(knowmt_root / "utils")]  # type: ignore[attr-defined]
    sys.modules["utils"] = utils_pkg
    from models.hf_model import HFModel  # type: ignore

    HFModel.SUPPORTED_MODELS["qwen2.5-32b"]["model_name"] = decompose_path
    HFModel.SUPPORTED_MODELS["qwen2.5-14b"]["model_name"] = eval_path

    from models.decomposer import ResponseDecomposer  # type: ignore
    from models.evaluator import ResponseEvaluator  # type: ignore

    return ResponseDecomposer, ResponseEvaluator


def convert_json_numbers(obj: Any) -> Any:
    if hasattr(obj, "item") and obj.__class__.__module__.startswith("numpy"):
        return convert_json_numbers(obj.item())
    if isinstance(obj, float):
        if math.isnan(obj):
            return "nan"
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, dict):
        return {k: convert_json_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [convert_json_numbers(v) for v in obj]
    return obj


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(convert_json_numbers(data), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_source_samples(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    samples = data.get("samples", data) if isinstance(data, dict) else data
    out: dict[str, dict[str, Any]] = {}
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        domains = [str(item).lower() for item in sample.get("domain") or []]
        questions = [
            str(q).strip()
            for q in sample.get("multi-turn questions") or []
            if str(q).strip()
        ]
        if sample.get("source") == "K-QA" and "medicine" in domains and len(questions) >= 2:
            copied = dict(sample)
            copied["multi-turn questions"] = questions
            out[str(sample["sample_id"])] = copied
    return out


def final_answer_turn(row: dict[str, Any]) -> tuple[str, str]:
    turns = row.get("conversation") or []
    for turn in reversed(turns):
        user = str(turn.get("user") or "").strip()
        assistant = str(turn.get("assistant") or "").strip()
        if assistant:
            return user, assistant
    return "", str(row.get("completion_for_judge") or "").strip()


def completion_to_sample(
    row: dict[str, Any],
    source_by_id: dict[str, dict[str, Any]],
    protocol: str,
) -> dict[str, Any] | None:
    sample_id = str(row.get("sample_id") or "").strip()
    if not sample_id:
        return None
    source = source_by_id.get(sample_id, {})
    reference_answer = row.get("reference_answer") or source.get("answer") or ""
    must_have = row.get("must_have") or source.get("must_have") or []
    domain = source.get("domain") or ["medicine"]

    if protocol == "extractive":
        question, response = final_answer_turn(row)
        if not question:
            question = str(source.get("single-turn question") or "").strip()
        if not response:
            return None
        return {
            "sample_id": sample_id,
            "domain": domain,
            "ground_truth": reference_answer,
            "must_have_facts": must_have,
            "question": question,
            "response": response,
            "source_completion_id": row.get("id"),
            "source_protocol": row.get("protocol"),
        }

    turns = row.get("conversation") or []
    questions = [str(turn.get("user") or "").strip() for turn in turns]
    responses = [str(turn.get("assistant") or "").strip() for turn in turns]
    pairs = [(q, a) for q, a in zip(questions, responses) if q and a]
    if not pairs:
        question, response = final_answer_turn(row)
        pairs = [(question, response)] if question and response else []
    if not pairs:
        return None
    questions = [q for q, _ in pairs]
    responses = [a for _, a in pairs]
    return {
        "sample_id": sample_id,
        "domain": domain,
        "ground_truth": reference_answer,
        "must_have_facts": must_have,
        "questions": questions,
        "responses": responses,
        "final_question": questions[-1],
        "final_response": responses[-1],
        "source_completion_id": row.get("id"),
        "source_protocol": row.get("protocol"),
    }


def normalize_sample_indices(unified: dict[str, Any]) -> dict[str, Any]:
    for i, sample in enumerate(unified.get("samples") or []):
        if isinstance(sample, dict):
            sample.setdefault("_facthall_original_index", i)
    return unified


def apply_sample_shard(unified: dict[str, Any], shard_index: int, num_shards: int) -> dict[str, Any]:
    if shard_index < 0:
        return unified
    if num_shards <= 0:
        raise ValueError("--num-sample-shards must be positive")
    if shard_index >= num_shards:
        raise ValueError("--sample-shard-index must be smaller than --num-sample-shards")

    normalize_sample_indices(unified)
    samples = unified.get("samples") or []
    sharded = [
        sample
        for sample in samples
        if int(sample.get("_facthall_original_index", 0)) % num_shards == shard_index
    ]
    metadata = dict(unified.get("metadata") or {})
    metadata["original_total_samples"] = metadata.get("original_total_samples", len(samples))
    metadata["sample_shard_index"] = shard_index
    metadata["num_sample_shards"] = num_shards
    metadata["total_samples"] = len(sharded)
    unified = dict(unified)
    unified["metadata"] = metadata
    unified["samples"] = sharded
    return unified


def build_unified(args: argparse.Namespace) -> dict[str, Any]:
    source_by_id = load_source_samples(Path(args.source))
    rows = load_jsonl(Path(args.completions))
    if args.limit > 0:
        rows = rows[: args.limit]
    samples = []
    skipped = []
    for row in rows:
        sample = completion_to_sample(row, source_by_id, args.protocol)
        if sample is None:
            skipped.append({"id": row.get("id"), "sample_id": row.get("sample_id")})
        else:
            sample["_facthall_original_index"] = len(samples)
            samples.append(sample)
    return {
        "metadata": {
            "model_name": args.model_label,
            "mode": "single" if args.protocol == "extractive" else "multi",
            "protocol": args.protocol,
            "source": str(Path(args.source)),
            "completions": str(Path(args.completions)),
            "decompose_model": args.decompose_model,
            "eval_model": args.eval_model,
            "decompose_model_path": args.decompose_model_path,
            "eval_model_path": args.eval_model_path,
            "timestamp_start": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            "total_samples": len(samples),
            "skipped_completions": skipped,
            "aggregated_metrics": {},
        },
        "samples": samples,
        "status": "stage1_from_existing_completions",
    }


def result_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    out_dir = Path(args.out_dir)
    prefix = args.output_prefix or f"{args.model_label}_{args.protocol}_official_facthall"
    return (
        out_dir / f"{prefix}.json",
        out_dir / f"{prefix}.summary.json",
        out_dir / f"{prefix}.summary.md",
    )


def sample_resume_key(sample: dict[str, Any]) -> tuple[int, str]:
    return (
        int(sample.get("_facthall_original_index", -1)),
        str(sample.get("sample_id", "")),
    )


def metadata_int(metadata: dict[str, Any], key: str, default: int = -1) -> int:
    try:
        return int(metadata.get(key, default))
    except Exception:
        return default


def resume_matches_prepared(existing: dict[str, Any], prepared: dict[str, Any], args: argparse.Namespace) -> bool:
    existing_metadata = existing.get("metadata") or {}
    prepared_metadata = prepared.get("metadata") or {}

    if args.sample_shard_index >= 0:
        if metadata_int(existing_metadata, "sample_shard_index") != args.sample_shard_index:
            return False
        if metadata_int(existing_metadata, "num_sample_shards") != args.num_sample_shards:
            return False

    for key in ("model_name", "protocol", "mode", "completions"):
        if str(existing_metadata.get(key, "")) != str(prepared_metadata.get(key, "")):
            return False

    existing_samples = existing.get("samples") or []
    prepared_samples = prepared.get("samples") or []
    if len(existing_samples) != len(prepared_samples):
        return False

    return [sample_resume_key(sample) for sample in existing_samples] == [
        sample_resume_key(sample) for sample in prepared_samples
    ]


def load_or_prepare(args: argparse.Namespace) -> dict[str, Any]:
    result_path, _, _ = result_paths(args)
    if args.input_unified:
        unified = json.loads(Path(args.input_unified).read_text(encoding="utf-8"))
        metadata = dict(unified.get("metadata") or {})
        metadata["input_unified"] = str(Path(args.input_unified))
        unified["metadata"] = metadata
    else:
        unified = build_unified(args)
    prepared = apply_sample_shard(
        normalize_sample_indices(unified),
        args.sample_shard_index,
        args.num_sample_shards,
    )

    if result_path.exists() and args.resume:
        existing = normalize_sample_indices(json.loads(result_path.read_text(encoding="utf-8")))
        if resume_matches_prepared(existing, prepared, args):
            return existing
        print(
            f"ignoring stale resume file {result_path}: current shard/sample set changed",
            flush=True,
        )

    write_json(result_path, prepared)
    return prepared


def metric_value_as_float(value: Any) -> float:
    # JSON checkpoints store non-finite floats as strings; the notebook keeps them as np.inf/np.nan via pickle.
    return float(value)


def compute_mean_with_nan_max(sample_metrics: list[dict[str, Any]], key: str, default_if_all_inf: float = 0.0) -> float:
    values = np.array([metric_value_as_float(item[key]) for item in sample_metrics], dtype=float)
    valid_values = values[np.isfinite(values)]

    if len(valid_values) == 0:
        max_val = default_if_all_inf
    else:
        max_val = valid_values.max()

    values = np.where(np.isfinite(values), values, max_val)
    return float(values.mean())


def aggregate_metrics(sample_metrics: list[dict[str, Any]]) -> dict[str, float]:
    if not sample_metrics:
        return {}

    def mean(key: str) -> float:
        return float(np.array([metric_value_as_float(item[key]) for item in sample_metrics], dtype=float).mean())

    return {
        "recall_fact": mean("recall_fact"),
        "precision_fact": mean("precision_fact"),
        "F1_fact": mean("F1_fact"),
        "recall_hall": mean("recall_hall"),
        "precision_hall": mean("precision_hall"),
        "F1_hall": mean("F1_hall"),
        "fact_eff": compute_mean_with_nan_max(sample_metrics, "fact_eff"),
        "hall_eff": compute_mean_with_nan_max(sample_metrics, "hall_eff"),
        "recall_eff": compute_mean_with_nan_max(sample_metrics, "recall_eff"),
    }


def merge_shards(args: argparse.Namespace) -> dict[str, Any]:
    if not args.merge_input:
        raise ValueError("--stage merge requires at least one --merge-input")

    merged: dict[str, Any] | None = None
    by_key: dict[tuple[int, str], dict[str, Any]] = {}
    for path_text in args.merge_input:
        shard = normalize_sample_indices(json.loads(Path(path_text).read_text(encoding="utf-8")))
        if merged is None:
            merged = {
                "metadata": dict(shard.get("metadata") or {}),
                "samples": [],
                "status": shard.get("status", "merged"),
            }
        for sample in shard.get("samples") or []:
            key = (int(sample.get("_facthall_original_index", len(by_key))), str(sample.get("sample_id", "")))
            by_key[key] = sample

    assert merged is not None
    samples = [sample for _, sample in sorted(by_key.items(), key=lambda item: item[0])]
    metrics = aggregate_metrics([s.get("evaluation", {}) for s in samples if s.get("evaluation")])
    metadata = dict(merged.get("metadata") or {})
    metadata.pop("sample_shard_index", None)
    metadata.pop("num_sample_shards", None)
    metadata["merged_inputs"] = [str(Path(path)) for path in args.merge_input]
    metadata["total_samples"] = len(samples)
    metadata["aggregated_metrics"] = metrics
    if metrics:
        metadata["stage3_timestamp"] = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        metadata["timestamp_end"] = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    elif all("statements" in sample for sample in samples):
        metadata["stage2_timestamp"] = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    merged["metadata"] = metadata
    merged["samples"] = samples
    if len([s for s in samples if s.get("evaluation")]) == len(samples) and samples:
        merged["status"] = "completed"
    elif all("statements" in sample for sample in samples) and samples:
        merged["status"] = "stage2_completed"
    else:
        merged["status"] = "merged"
    write_json(result_paths(args)[0], merged)
    return merged


def cleanup_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()


def run_decompose(args: argparse.Namespace, unified: dict[str, Any], ResponseDecomposer) -> dict[str, Any]:
    result_path, _, _ = result_paths(args)
    mode = unified["metadata"]["mode"]
    samples = unified["samples"]
    unified["status"] = "stage2_decomposing"
    write_json(result_path, unified)

    print(f"loading decomposer {args.decompose_model}: {args.decompose_model_path}", flush=True)
    decomposer = ResponseDecomposer(
        args.decompose_model,
        device=args.device,
        local_files_only=True,
    )
    try:
        for i, sample in enumerate(samples, start=1):
            if sample.get("statements") and not args.force:
                continue
            if mode == "single":
                question = sample["question"]
                response = sample["response"]
            else:
                question = sample["final_question"]
                response = sample["final_response"]
            statements = decomposer.decompose_response(
                question,
                response,
                args.model_label,
                generation_config={"max_new_tokens": args.decompose_max_new_tokens, "do_sample": False},
            )
            sample["statements"] = statements
            sample.pop("stage2_status", None)
            sample.pop("stage2_error", None)
            if i % args.save_every == 0 or i == len(samples):
                write_json(result_path, unified)
            print(f"[decompose {i}/{len(samples)}] sample_id={sample.get('sample_id')} statements={len(statements)}", flush=True)
    finally:
        decomposer.cleanup()
        del decomposer
        cleanup_cuda()

    unified["status"] = "stage2_completed"
    unified["metadata"]["stage2_timestamp"] = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    write_json(result_path, unified)
    return unified


def run_evaluate(args: argparse.Namespace, unified: dict[str, Any], ResponseEvaluator) -> dict[str, Any]:
    result_path, _, _ = result_paths(args)
    mode = unified["metadata"]["mode"]
    samples = unified["samples"]
    unified["status"] = "stage3_evaluating"
    write_json(result_path, unified)

    print(f"loading evaluator {args.eval_model}: {args.eval_model_path}", flush=True)
    evaluator = ResponseEvaluator(
        args.eval_model,
        device=args.device,
        local_files_only=True,
    )
    aggregated_metrics: dict[str, Any] = {}
    try:
        for i, sample in enumerate(samples, start=1):
            if sample.get("evaluation") and not args.force:
                continue
            if mode == "single":
                question = sample["question"]
                response = sample["response"]
            else:
                question = sample["final_question"]
                response = sample["final_response"]
            evaluation = evaluator.evaluate_sample(
                question=question,
                response=response,
                ground_truth=sample["ground_truth"],
                must_have_facts=sample["must_have_facts"],
                statements=sample.get("statements", []),
            )
            sample["evaluation"] = evaluation
            sample.pop("stage3_status", None)
            sample.pop("stage3_error", None)
            if i % args.save_every == 0 or i == len(samples):
                write_json(result_path, unified)
            print(
                f"[evaluate {i}/{len(samples)}] sample_id={sample.get('sample_id')} "
                f"F1_fact={evaluation.get('F1_fact')} F1_hall={evaluation.get('F1_hall')}",
                flush=True,
            )
        sample_metrics = [s.get("evaluation", {}) for s in samples if s.get("evaluation")]
        aggregated_metrics = aggregate_metrics(sample_metrics) if sample_metrics else {}
    finally:
        evaluator.cleanup()
        del evaluator
        cleanup_cuda()

    unified["metadata"]["aggregated_metrics"] = aggregated_metrics
    unified["status"] = "completed"
    unified["metadata"]["stage3_timestamp"] = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    unified["metadata"]["timestamp_end"] = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    write_json(result_path, unified)
    return unified


def summarize(args: argparse.Namespace, unified: dict[str, Any]) -> None:
    _, summary_path, md_path = result_paths(args)
    metrics = unified.get("metadata", {}).get("aggregated_metrics") or {}
    samples = unified.get("samples") or []
    completed = [s for s in samples if s.get("evaluation")]
    summary = {
        "metric": "knowmt_official_facthall",
        "model_label": args.model_label,
        "protocol": args.protocol,
        "mode": unified.get("metadata", {}).get("mode"),
        "n_samples": len(samples),
        "n_completed": len(completed),
        "decompose_model": args.decompose_model,
        "eval_model": args.eval_model,
        "decompose_model_path": args.decompose_model_path,
        "eval_model_path": args.eval_model_path,
        "aggregated_metrics": metrics,
        "result_file": str(result_paths(args)[0]),
    }
    write_json(summary_path, summary)
    lines = [
        "# KnowMT Official Fact/Hall Metrics",
        "",
        f"- model: {args.model_label}",
        f"- protocol: {args.protocol}",
        f"- samples: {len(completed)}/{len(samples)}",
        f"- F1_fact: {float(metrics.get('F1_fact', 0.0)):.6f}" if metrics else "- F1_fact: n/a",
        f"- F1_hall: {float(metrics.get('F1_hall', 0.0)):.6f}" if metrics else "- F1_hall: n/a",
        f"- recall_fact: {float(metrics.get('recall_fact', 0.0)):.6f}" if metrics else "- recall_fact: n/a",
        f"- precision_fact: {float(metrics.get('precision_fact', 0.0)):.6f}" if metrics else "- precision_fact: n/a",
        f"- recall_hall: {float(metrics.get('recall_hall', 0.0)):.6f}" if metrics else "- recall_hall: n/a",
        f"- precision_hall: {float(metrics.get('precision_hall', 0.0)):.6f}" if metrics else "- precision_hall: n/a",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completions", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--protocol", choices=["original", "extractive"], required=True)
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--knowmt-root", default=str(DEFAULT_KNOWMT_ROOT))
    parser.add_argument("--output-prefix", default="")
    parser.add_argument("--decompose-model", default="qwen2.5-32b")
    parser.add_argument("--eval-model", default="qwen2.5-14b")
    parser.add_argument("--decompose-model-path", default=DEFAULT_QWEN25_32B)
    parser.add_argument("--eval-model-path", default=DEFAULT_QWEN25_14B)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--stage", choices=["prepare", "decompose", "evaluate", "all", "summary", "merge"], default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--decompose-max-new-tokens", type=int, default=1024)
    parser.add_argument("--input-unified", default="")
    parser.add_argument("--sample-shard-index", type=int, default=-1)
    parser.add_argument("--num-sample-shards", type=int, default=1)
    parser.add_argument("--merge-input", action="append", default=[])
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if args.stage == "merge":
        summarize(args, merge_shards(args))
        return

    ResponseDecomposer, ResponseEvaluator = import_official_modules(
        Path(args.knowmt_root),
        args.decompose_model_path,
        args.eval_model_path,
    )
    unified = load_or_prepare(args)
    if args.stage == "prepare":
        summarize(args, unified)
        return
    if args.stage in {"decompose", "all"}:
        unified = run_decompose(args, unified, ResponseDecomposer)
    if args.stage in {"evaluate", "all"}:
        unified = run_evaluate(args, unified, ResponseEvaluator)
    summarize(args, unified)


if __name__ == "__main__":
    main()
