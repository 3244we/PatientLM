#!/usr/bin/env python3
"""Small helpers for sharded downstream evaluation jobs."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import math
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def row_key(row: dict, mode: str) -> tuple:
    if mode == "id":
        return (str(row.get("id")),)
    if mode == "prompt_id":
        return (str(row.get("prompt_id")),)
    if mode == "prompt_id_rubric":
        return (str(row.get("prompt_id")), int(row.get("rubric_index", -1)))
    if mode == "model_kind_id":
        return (row.get("model_kind"), str(row.get("id")))
    if mode == "model_kind_probe_id_decision":
        return (row.get("model_kind"), row.get("probe"), str(row.get("id")), row.get("decision_index"))
    if mode == "intent_judge":
        return (row.get("model_kind"), str(row.get("id")))
    raise ValueError(f"unknown key mode: {mode}")


def dedupe(rows: list[dict], mode: str) -> list[dict]:
    seen = set()
    out = []
    for row in rows:
        key = row_key(row, mode)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def split_jsonl(args: argparse.Namespace) -> None:
    rows = load_jsonl(Path(args.input))
    if args.limit > 0:
        rows = rows[: args.limit]
    if args.skip_output:
        done = {row_key(row, args.key_mode) for row in load_jsonl(Path(args.skip_output))}
        rows = [row for row in rows if row_key(row, args.key_mode) not in done]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = [[] for _ in range(args.num_shards)]
    for index, row in enumerate(rows):
        shards[index % args.num_shards].append(row)
    counts = {}
    for shard_index, shard_rows in enumerate(shards):
        path = out_dir / f"{args.prefix}_{shard_index}.jsonl"
        write_jsonl(path, shard_rows)
        counts[str(shard_index)] = len(shard_rows)
    print(json.dumps({"total": len(rows), "counts": counts}, ensure_ascii=False), flush=True)


def split_naturalness(args: argparse.Namespace) -> None:
    from eval_naturalness_editlens import human_reference_rows, input_rows

    if args.no_human_reference:
        rows = input_rows(Path(args.outputs_dir), None)
    else:
        rows = input_rows(Path(args.outputs_dir), Path(args.human_reference))
    if args.limit > 0:
        rows = rows[: args.limit]
    if args.skip_output:
        done = {row_key(row, "model_kind_id") for row in load_jsonl(Path(args.skip_output))}
        rows = [row for row in rows if row_key(row, "model_kind_id") not in done]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = [[] for _ in range(args.num_shards)]
    for index, row in enumerate(rows):
        shards[index % args.num_shards].append(row)
    counts = {}
    for shard_index, shard_rows in enumerate(shards):
        path = out_dir / f"{args.prefix}_{shard_index}.jsonl"
        write_jsonl(path, shard_rows)
        counts[str(shard_index)] = len(shard_rows)
    print(json.dumps({"total": len(rows), "counts": counts}, ensure_ascii=False), flush=True)


def merge_jsonl(args: argparse.Namespace) -> None:
    rows = []
    if args.existing:
        rows.extend(load_jsonl(Path(args.existing)))
    for item in args.inputs:
        rows.extend(load_jsonl(Path(item)))
    rows = dedupe(rows, args.key_mode)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", delete=False, dir=str(output.parent), encoding="utf-8") as tmp:
        tmp_path = Path(tmp.name)
        for row in rows:
            tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_path, output)
    print(json.dumps({"output": str(output), "rows": len(rows)}, ensure_ascii=False), flush=True)


def summarize_final_success(args: argparse.Namespace) -> None:
    from judge_final_dialogue_success import summarize

    rows = load_jsonl(Path(args.input))
    write_json(Path(args.summary), summarize(rows))


def summarize_full_sim(args: argparse.Namespace) -> None:
    from run_full_sim_completion_eval import summarize

    rows = load_jsonl(Path(args.input))
    write_json(Path(args.summary), summarize(rows))


def summarize_intent_judge(args: argparse.Namespace) -> None:
    from judge_intent_adherence_qwen import DEFAULT_JUDGE, summarize

    rows = [
        row
        for row in load_jsonl(Path(args.input))
        if row.get("probe") == "intent_adherence_qwen_judge"
    ]
    summary = {
        "metric": "Intent Adherence",
        "data": args.data,
        "generations": args.generations,
        "judge_model": args.judge_model or DEFAULT_JUDGE,
        "note": "Qwen3.6-27B local LLM judge. Empty replies are non-adherent.",
        "models": summarize(rows),
    }
    write_json(Path(args.summary), summary)


def summarize_naturalness(args: argparse.Namespace) -> None:
    from eval_naturalness_editlens import summarize

    rows = [
        row
        for row in load_jsonl(Path(args.input))
        if row.get("probe") == "naturalness_editlens_llama32_3b"
    ]
    summary = {
        "metric": "editlens_llama32_3b_ai_detection_naturalness_proxy",
        "direction": "higher_human_likelihood_is_more_human_like",
        "base_model": args.base_model,
        "adapter_model": args.adapter_model,
        "device": "sharded_single_gpu_workers",
        "cuda_visible_devices": args.cuda_visible_devices,
        "threshold": args.threshold,
        "max_length": args.max_length,
        "note": (
            "Pangram EditLens is used as an AI-detection naturalness proxy. "
            "Following the official EditLens inference recipe, logits are mapped "
            "with softmax and ai_probability is the expected bucket value in [0, 1]; "
            "human_likelihood is computed as 1 - ai_probability."
        ),
        "models": summarize(rows),
    }
    write_json(Path(args.summary), summary)


def merge_ppl_json(args: argparse.Namespace) -> None:
    rows = [json.loads(Path(path).read_text(encoding="utf-8")) for path in args.inputs if Path(path).exists()]
    user_tokens = sum(int(row.get("user_tokens", 0)) for row in rows)
    nll = sum(float(row.get("nll", 0.0)) for row in rows)
    loss = nll / user_tokens if user_tokens else None
    summary = {
        "model_kind": args.model_kind or (rows[0].get("model_kind") if rows else None),
        "metric": "user_turn_ppl",
        "turn_policy": rows[0].get("turn_policy") if rows else "nonempty_assistant_pairs_only",
        "n_rows": sum(int(row.get("n_rows", 0)) for row in rows),
        "n_user_turns": sum(int(row.get("n_user_turns", 0)) for row in rows),
        "user_tokens": user_tokens,
        "nll": nll,
        "loss": loss,
        "ppl": math.exp(loss) if loss is not None else None,
    }
    write_json(Path(args.output), summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("split-jsonl")
    p.add_argument("--input", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--prefix", default="shard")
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--limit", type=int, default=-1)
    p.add_argument("--skip-output", default="")
    p.add_argument("--key-mode", default="id")
    p.set_defaults(func=split_jsonl)

    p = sub.add_parser("split-naturalness")
    p.add_argument("--outputs-dir", required=True)
    p.add_argument("--human-reference", required=True)
    p.add_argument("--no-human-reference", action="store_true")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--prefix", default="shard")
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--limit", type=int, default=-1)
    p.add_argument("--skip-output", default="")
    p.set_defaults(func=split_naturalness)

    p = sub.add_parser("merge-jsonl")
    p.add_argument("--output", required=True)
    p.add_argument("--existing", default="")
    p.add_argument("--key-mode", default="id")
    p.add_argument("inputs", nargs="*")
    p.set_defaults(func=merge_jsonl)

    p = sub.add_parser("summarize-final-success")
    p.add_argument("--input", required=True)
    p.add_argument("--summary", required=True)
    p.set_defaults(func=summarize_final_success)

    p = sub.add_parser("summarize-full-sim")
    p.add_argument("--input", required=True)
    p.add_argument("--summary", required=True)
    p.set_defaults(func=summarize_full_sim)

    p = sub.add_parser("summarize-intent-judge")
    p.add_argument("--input", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--generations", required=True)
    p.add_argument("--judge-model", default="")
    p.set_defaults(func=summarize_intent_judge)

    p = sub.add_parser("summarize-naturalness")
    p.add_argument("--input", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--base-model", default="meta-llama/Llama-3.2-3B")
    p.add_argument("--adapter-model", default="pangram/editlens_Llama-3.2-3B")
    p.add_argument("--cuda-visible-devices", default="")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--max-length", type=int, default=768)
    p.set_defaults(func=summarize_naturalness)

    p = sub.add_parser("merge-ppl-json")
    p.add_argument("--output", required=True)
    p.add_argument("--model-kind", default="")
    p.add_argument("inputs", nargs="*")
    p.set_defaults(func=merge_ppl_json)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
