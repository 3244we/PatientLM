#!/usr/bin/env python3
"""Split a JSONL file into round-robin shards."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    handles = [
        (out_dir / f"{args.prefix}.shard{i}.jsonl").open("w", encoding="utf-8")
        for i in range(args.num_shards)
    ]
    counts = [0] * args.num_shards
    try:
        with in_path.open(encoding="utf-8") as f:
            for line_i, line in enumerate(f):
                if not line.strip():
                    continue
                shard_i = line_i % args.num_shards
                handles[shard_i].write(line)
                counts[shard_i] += 1
    finally:
        for handle in handles:
            handle.close()

    for i, count in enumerate(counts):
        print(f"{args.prefix}.shard{i}.jsonl\t{count}")


if __name__ == "__main__":
    main()
