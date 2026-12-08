#!/usr/bin/env python3
"""Merge HealthBench eval shard outputs and write the matching summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from judge_final_dialogue_success import summarize as summarize_final_success
from run_full_sim_completion_eval import summarize as summarize_full_sim


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--metric", choices=["full_sim", "final_success"], required=True)
    args = parser.parse_args()

    rows = []
    seen = set()
    duplicate_ids = []
    for input_path in args.inputs:
        for row in load_jsonl(Path(input_path)):
            row_id = str(row.get("id"))
            if row_id in seen:
                duplicate_ids.append(row_id)
                continue
            seen.add(row_id)
            rows.append(row)

    write_jsonl(Path(args.output), rows)
    summary = summarize_full_sim(rows) if args.metric == "full_sim" else summarize_final_success(rows)
    summary["duplicate_ids_skipped"] = duplicate_ids
    write_json(Path(args.summary_output), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
