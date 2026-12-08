#!/usr/bin/env python3
"""
Join each HealthChat-11K record with its source conversation and count turns.

Matching:
- dataset_source == "lmsys": match conversation_id to the LMSYS row
- dataset_source == "wildchat": HealthChat conversation_id matches the WildChat conversation_hash

By default, every parquet shard is read from Hugging Face. The hub split is usually named train.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import statistics
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
_RAW_DATA_DIR = os.path.join(_PROJECT_ROOT, "raw_data")


def _list_parquet(repo_id: str) -> list[str]:
    files = list_repo_files(repo_id, repo_type="dataset")
    return sorted(f for f in files if f.startswith("data/") and f.endswith(".parquet"))


def _parquet_path(repo_id: str, filename: str, local_dir: str | None) -> str:
    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=local_dir,
    )


def _json_safe(obj: object) -> object:
    """Convert datetime and similar values into JSON-serializable structures."""
    if isinstance(obj, datetime.datetime):
        return obj.isoformat()
    if isinstance(obj, datetime.date):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, tuple):
        return [_json_safe(x) for x in obj]
    return obj


def _count_user_turns(messages: list[dict]) -> int:
    if not messages:
        return 0
    return sum(1 for m in messages if (m or {}).get("role") == "user")


def load_healthchat_index(
    path: str,
) -> tuple[list[dict], dict[str, list[int]], dict[str, list[int]]]:
    """Return (records, lmsys_id -> line_indices, wildchat_hash -> line_indices)."""
    records: list[dict] = []
    lmsys_map: dict[str, list[int]] = {}
    wild_map: dict[str, list[int]] = {}
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append(obj)
            cid = obj.get("conversation_id")
            src = obj.get("dataset_source")
            if not cid:
                continue
            if src == "lmsys":
                lmsys_map.setdefault(cid, []).append(line_no)
            elif src == "wildchat":
                wild_map.setdefault(cid, []).append(line_no)
    return records, lmsys_map, wild_map


def _fetch_wildchat_rows(
    needed: set[str],
    repo_id: str,
    local_dir: str | None,
) -> dict[str, dict]:
    found: dict[str, dict] = {}
    remaining = set(needed)
    for fn in _list_parquet(repo_id):
        if not remaining:
            break
        path = _parquet_path(repo_id, fn, local_dir)
        table = pq.read_table(path)
        hashes = table.column("conversation_hash")
        arr = pa.array(list(remaining))
        mask = pc.is_in(hashes, arr)
        m = mask.to_numpy(zero_copy_only=False)
        idx = np.flatnonzero(m)
        if idx.size == 0:
            continue
        sub = table.take(idx)
        rows = sub.to_pylist()
        for rec in rows:
            h = rec["conversation_hash"]
            if h in remaining:
                found[h] = rec
                remaining.discard(h)
    return found


def _fetch_lmsys_rows(
    needed: set[str],
    repo_id: str,
    local_dir: str | None,
) -> dict[str, dict]:
    found: dict[str, dict] = {}
    remaining = set(needed)
    for fn in _list_parquet(repo_id):
        if not remaining:
            break
        path = _parquet_path(repo_id, fn, local_dir)
        table = pq.read_table(path)
        ids = table.column("conversation_id")
        arr = pa.array(list(remaining))
        mask = pc.is_in(ids, arr)
        m = mask.to_numpy(zero_copy_only=False)
        idx = np.flatnonzero(m)
        if idx.size == 0:
            continue
        sub = table.take(idx)
        for rec in sub.to_pylist():
            cid = rec["conversation_id"]
            if cid in remaining:
                found[cid] = rec
                remaining.discard(cid)
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--healthchat",
        default=os.path.join(_RAW_DATA_DIR, "HealthChat-11K", "HealthChat-11K.jsonl"),
        help="HealthChat metadata jsonl (default: raw_data/HealthChat-11K/)",
    )
    parser.add_argument("--wildchat-repo", default="allenai/WildChat-1M")
    # The official LMSYS-Chat-1M repository is gated: accept its license on Hugging Face and
    # log in (`huggingface-cli login`) before running this script.
    parser.add_argument("--lmsys-repo", default="lmsys/lmsys-chat-1m")
    parser.add_argument(
        "--wildchat-local-dir",
        default=os.path.join(_RAW_DATA_DIR, "WildChat-1M"),
        help="Directory of WildChat parquet shards (default: raw_data/WildChat-1M)",
    )
    parser.add_argument(
        "--lmsys-local-dir",
        default=os.path.join(_RAW_DATA_DIR, "lmsys-chat-1m"),
        help="Directory of LMSYS parquet shards (default: raw_data/lmsys-chat-1m)",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(_RAW_DATA_DIR, "HealthChat-11K", "HealthChat-11K_with_sources.jsonl"),
        help="Merged output jsonl",
    )
    parser.add_argument(
        "--stats-output",
        default=os.path.join(_RAW_DATA_DIR, "HealthChat-11K", "HealthChat-11K_turn_stats.json"),
        help="Turn-count statistics json",
    )
    args = parser.parse_args()

    records, lmsys_map, wild_map = load_healthchat_index(args.healthchat)
    lmsys_ids = set(lmsys_map.keys())
    wild_ids = set(wild_map.keys())

    print(f"HealthChat rows: {len(records)}")
    print(f"LMSYS ids to match: {len(lmsys_ids)}")
    print(f"WildChat hashes to match: {len(wild_ids)}")

    print("Scanning all WildChat shards...")
    wild_rows = _fetch_wildchat_rows(wild_ids, args.wildchat_repo, args.wildchat_local_dir)
    print(f"  WildChat matches: {len(wild_rows)} / {len(wild_ids)}")

    print("Scanning all LMSYS shards...")
    lmsys_rows = _fetch_lmsys_rows(lmsys_ids, args.lmsys_repo, args.lmsys_local_dir)
    print(f"  LMSYS matches: {len(lmsys_rows)} / {len(lmsys_ids)}")

    # Write the merged file.
    user_turns_list: list[int] = []
    msg_lens: list[int] = []
    by_source_turns: dict[str, list[int]] = {"lmsys": [], "wildchat": []}
    missing: list[dict] = []

    with open(args.output, "w", encoding="utf-8") as out:
        for i, meta in enumerate(records):
            src = meta.get("dataset_source")
            cid = meta.get("conversation_id")
            raw: dict | None = None
            if src == "lmsys" and cid in lmsys_rows:
                raw = lmsys_rows[cid]
            elif src == "wildchat" and cid in wild_rows:
                raw = wild_rows[cid]

            merged = {
                "healthchat_meta": meta,
                "source_raw": _json_safe(raw) if raw is not None else None,
            }
            out.write(json.dumps(merged, ensure_ascii=False) + "\n")

            if raw is None:
                missing.append({"line": i, "conversation_id": cid, "dataset_source": src})
                continue

            conv = raw.get("conversation") or []
            ut = _count_user_turns(conv)
            user_turns_list.append(ut)
            msg_lens.append(len(conv))
            if src in by_source_turns:
                by_source_turns[src].append(ut)

    def _summarize(xs: list[float]) -> dict[str, float | int]:
        if not xs:
            return {"count": 0}
        xs_sorted = sorted(xs)
        n = len(xs)
        return {
            "count": n,
            "mean": statistics.mean(xs),
            "median": statistics.median(xs),
            "stdev": statistics.stdev(xs) if n > 1 else 0.0,
            "min": xs_sorted[0],
            "max": xs_sorted[-1],
            "p25": xs_sorted[n // 4],
            "p75": xs_sorted[(3 * n) // 4],
        }

    stats = {
        "description": "user_turns counts messages with role==user",
        "healthchat_total_lines": len(records),
        "merged_file": os.path.abspath(args.output),
        "wildchat_repo": args.wildchat_repo,
        "lmsys_repo": args.lmsys_repo,
        "matched_wildchat_unique": len(wild_rows),
        "matched_lmsys_unique": len(lmsys_rows),
        "missing_raw_count": len(missing),
        "user_turns_all": _summarize([float(x) for x in user_turns_list]),
        "message_count_all": _summarize([float(x) for x in msg_lens]),
        "user_turns_by_source": {
            "lmsys": _summarize([float(x) for x in by_source_turns["lmsys"]]),
            "wildchat": _summarize([float(x) for x in by_source_turns["wildchat"]]),
        },
        "user_turns_histogram": dict(Counter(user_turns_list).most_common(50)),
    }
    if missing[:5]:
        stats["missing_examples"] = missing[:5]

    with open(args.stats_output, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: stats[k] for k in ("missing_raw_count", "user_turns_all", "user_turns_by_source")}, ensure_ascii=False, indent=2))
    print(f"Wrote: {args.output}")
    print(f"Wrote stats: {args.stats_output}")
    if missing:
        print(f"Warning: {len(missing)} rows were not found in the source data")


if __name__ == "__main__":
    main()
