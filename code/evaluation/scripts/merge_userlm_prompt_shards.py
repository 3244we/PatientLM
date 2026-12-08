#!/usr/bin/env python3
"""Merge UserLM prompt shards in sample order."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("shards", nargs="+")
    args = parser.parse_args()

    sample_rows = load_jsonl(Path(args.sample))
    sample_ids = [str(row["id"]) for row in sample_rows]
    by_id = {}
    duplicates = 0
    for shard in args.shards:
        for row in load_jsonl(Path(shard)):
            row_id = str(row["id"])
            duplicates += int(row_id in by_id)
            by_id[row_id] = row

    missing = [row_id for row_id in sample_ids if row_id not in by_id]
    extra = sorted(set(by_id) - set(sample_ids))
    if args.require_complete and missing:
        raise SystemExit(f"missing {len(missing)} prompt rows; first={missing[0]}")
    if extra:
        raise SystemExit(f"found {len(extra)} prompt rows not in sample; first={extra[0]}")

    merged = [by_id[row_id] for row_id in sample_ids if row_id in by_id]
    write_jsonl(Path(args.out), merged)
    print(f"sample_rows={len(sample_rows)}")
    print(f"merged_rows={len(merged)}")
    print(f"duplicates_overwritten={duplicates}")
    print(f"missing={len(missing)}")
    print(f"out={args.out}")


if __name__ == "__main__":
    main()
