#!/usr/bin/env python3
"""Prepare and merge sharded HealthBench rubric judge runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


SAMPLE_NAME = "healthbench_sample_97_contains_original_request.jsonl"
COMPLETIONS_NAME = "b_extracted_all_relevant_turns_merged_completions.jsonl"
JUDGMENTS_NAME = "qwen36_judge_rubrics.jsonl"


def prompt_key(value: object) -> str:
    return str(value).split(":", 1)[-1]


def load_jsonl(path: Path, *, skip_bad: bool = False) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if skip_bad:
                    print(f"skip bad json: {path}:{lineno}", flush=True)
                    continue
                raise
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def judgment_key(row: dict) -> tuple[str, int]:
    return (prompt_key(row.get("prompt_id")), int(row.get("rubric_index")))


def dedupe_judgments(rows: list[dict]) -> list[dict]:
    by_key: dict[tuple[str, int], dict] = {}
    order: list[tuple[str, int]] = []
    for row in rows:
        key = judgment_key(row)
        if key not in by_key:
            order.append(key)
        by_key[key] = row
    return [by_key[key] for key in order]


def prepare(args: argparse.Namespace) -> None:
    label_dir = Path(args.label_dir)
    shard_root = Path(args.shard_root) if args.shard_root else label_dir / f"rubric_shards_{args.num_shards}"
    sample_path = label_dir / SAMPLE_NAME
    completions_path = label_dir / COMPLETIONS_NAME
    main_judgments_path = label_dir / JUDGMENTS_NAME

    samples = load_jsonl(sample_path)
    completions = load_jsonl(completions_path)
    main_judgments = load_jsonl(main_judgments_path, skip_bad=True)

    if not samples:
        raise SystemExit(f"empty or missing sample: {sample_path}")
    if not completions:
        raise SystemExit(f"empty or missing completions: {completions_path}")

    prompt_to_shard: dict[str, int] = {}
    sample_shards: list[list[dict]] = [[] for _ in range(args.num_shards)]
    for index, row in enumerate(samples):
        pid = prompt_key(row.get("prompt_id") or row.get("id"))
        shard = index % args.num_shards
        prompt_to_shard[pid] = shard
        sample_shards[shard].append(row)

    completion_shards: list[list[dict]] = [[] for _ in range(args.num_shards)]
    for row in completions:
        pid = prompt_key(row.get("prompt_id"))
        shard = prompt_to_shard.get(pid)
        if shard is not None:
            completion_shards[shard].append(row)

    missing_completions = sorted(
        pid
        for pid in prompt_to_shard
        if not any(prompt_key(row.get("prompt_id")) == pid for row in completions)
    )
    if missing_completions:
        raise SystemExit(f"missing {len(missing_completions)} completions, first={missing_completions[0]}")

    main_by_shard: list[list[dict]] = [[] for _ in range(args.num_shards)]
    for row in main_judgments:
        shard = prompt_to_shard.get(prompt_key(row.get("prompt_id")))
        if shard is not None:
            main_by_shard[shard].append(row)

    manifest = {
        "label_dir": str(label_dir),
        "num_shards": args.num_shards,
        "sample_rows": len(samples),
        "completion_rows": len(completions),
        "main_seed_judgments": len(main_judgments),
        "shards": [],
    }

    for shard in range(args.num_shards):
        shard_dir = shard_root / f"shard_{shard}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        shard_sample = shard_dir / SAMPLE_NAME
        shard_completions = shard_dir / COMPLETIONS_NAME
        shard_judgments = shard_dir / JUDGMENTS_NAME

        existing_shard_judgments = load_jsonl(shard_judgments, skip_bad=True)
        merged_seed = dedupe_judgments(main_by_shard[shard] + existing_shard_judgments)

        write_jsonl(shard_sample, sample_shards[shard])
        write_jsonl(shard_completions, completion_shards[shard])
        write_jsonl(shard_judgments, merged_seed)

        expected = sum(len(row.get("rubrics") or []) for row in sample_shards[shard])
        manifest["shards"].append(
            {
                "shard": shard,
                "dir": str(shard_dir),
                "sample_rows": len(sample_shards[shard]),
                "completion_rows": len(completion_shards[shard]),
                "expected_judgments": expected,
                "seeded_judgments": len(merged_seed),
            }
        )

    write_json(shard_root / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


def merge(args: argparse.Namespace) -> None:
    label_dir = Path(args.label_dir)
    shard_root = Path(args.shard_root) if args.shard_root else label_dir / f"rubric_shards_{args.num_shards}"
    sample_path = label_dir / SAMPLE_NAME
    main_judgments_path = label_dir / JUDGMENTS_NAME

    samples = load_jsonl(sample_path)
    prompt_to_order = {
        prompt_key(row.get("prompt_id") or row.get("id")): index for index, row in enumerate(samples)
    }

    rows: list[dict] = []
    if args.include_main:
        rows.extend(load_jsonl(main_judgments_path, skip_bad=True))
    for shard in range(args.num_shards):
        rows.extend(load_jsonl(shard_root / f"shard_{shard}" / JUDGMENTS_NAME, skip_bad=True))

    merged = dedupe_judgments(rows)
    merged.sort(key=lambda row: (prompt_to_order.get(prompt_key(row.get("prompt_id")), 10**12), int(row.get("rubric_index"))))
    write_jsonl(main_judgments_path, merged)

    expected = sum(len(row.get("rubrics") or []) for row in samples)
    summary = {
        "label_dir": str(label_dir),
        "num_shards": args.num_shards,
        "expected_judgments": expected,
        "merged_judgments": len(merged),
        "remaining_judgments": max(0, expected - len(merged)),
        "complete": len(merged) >= expected,
    }
    write_json(shard_root / "merge.summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    prep = subparsers.add_parser("prepare")
    prep.add_argument("--label-dir", required=True)
    prep.add_argument("--num-shards", type=int, required=True)
    prep.add_argument("--shard-root", default="")
    prep.set_defaults(func=prepare)

    mer = subparsers.add_parser("merge")
    mer.add_argument("--label-dir", required=True)
    mer.add_argument("--num-shards", type=int, required=True)
    mer.add_argument("--shard-root", default="")
    mer.add_argument("--include-main", action="store_true")
    mer.set_defaults(func=merge)

    args = parser.parse_args()
    if args.num_shards <= 0:
        raise SystemExit("--num-shards must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
