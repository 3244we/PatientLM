#!/usr/bin/env python3
"""Merge resumable A/B judge shards and write the global summary."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from judge_real_vs_sim_dialogues import load_jsonl, summarize


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    args = parser.parse_args()

    sample_ids = [str(row["id"]) for row in load_jsonl(args.sample)]
    sample_order = {sample_id: index for index, sample_id in enumerate(sample_ids)}
    merged = {}
    simulator_order = []
    for path in args.input:
        for row in load_jsonl(path):
            simulator = str(row.get("simulator"))
            if simulator not in simulator_order:
                simulator_order.append(simulator)
            key = (simulator, str(row.get("id")), str(row.get("reference_position")))
            old = merged.get(key)
            if old is None or (old.get("prediction") not in {"A", "B"} and row.get("prediction") in {"A", "B"}):
                merged[key] = row

    rows = sorted(
        merged.values(),
        key=lambda row: (
            sample_order[str(row["id"])],
            simulator_order.index(str(row["simulator"])),
            str(row["reference_position"]),
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, args.output)
    summary = summarize(rows, sample_ids, simulator_order)
    write_json(args.summary_output, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
