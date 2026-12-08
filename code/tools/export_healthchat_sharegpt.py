#!/usr/bin/env python3
"""
Export the merged HealthChat data as ShareGPT-style JSONL, one conversation per line.

- conversations: [{"from": "human"|"gpt", "value": str}, ...]
- healthchat_meta: by default only the v2 annotations are kept (see below); a single dict
- source_meta: fields of the source dataset row other than the conversation itself

Row order follows the HealthChat-11K train split at the pinned revision, which concatenates
the v1 and v2 annotation files:
- rows 11093-22057 (index >= 11092) hold the v2 annotations (10,965 conversations);
- the 127 conversations that exist only in v1 are not exported by default
  (use `--meta-version all` to export every conversation with both annotation sets).

Conversations with invalid taxonomy codes (A, B, A3, B21, B8.0) are dropped by default.
"""

from __future__ import annotations

import argparse
import json
import os

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# This file lives in code/tools/; the repository root is two levels up.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))

# In the yahskapar/HealthChat-11K train split, rows from this index on carry the v2 annotations
_V2_START_LINE_INDEX = 11092

# Invalid taxonomy codes
_INVALID_CODES: set[str] = {"A", "B", "A3", "B21", "B8.0"}


def _role_to_sharegpt(role: str | None) -> str:
    r = (role or "").strip().lower()
    if r in ("user", "human"):
        return "human"
    if r in ("assistant", "gpt", "model"):
        return "gpt"
    if r == "system":
        return "system"
    return r or "human"


def _strip_conversation(raw: dict) -> dict:
    out = {k: v for k, v in raw.items() if k != "conversation"}
    return out


def _has_invalid_codes(meta: dict) -> bool:
    """Return True if healthchat_meta contains an invalid taxonomy code."""
    for msg in meta.get("taxonomy_messages_classified") or []:
        for code in msg.get("taxonomy_codes") or []:
            if code in _INVALID_CODES:
                return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        default=os.path.join(
            _PROJECT_ROOT,
            "raw_data",
            "HealthChat-11K",
            "HealthChat-11K_with_sources.jsonl",
        ),
        help="Output of merge_healthchat_with_sources.py (same row order as HealthChat-11K.jsonl)",
    )
    ap.add_argument(
        "--meta-version",
        choices=("v2", "all"),
        default="v2",
        help="v2: export the 10,965 conversations of the v2 block; all: all 11,092 conversations with both annotation lists",
    )
    ap.add_argument(
        "--output-dir",
        default=os.path.join(_PROJECT_ROOT, "raw_data", "HealthChat-11K_sharegpt"),
        help="Output directory",
    )
    ap.add_argument(
        "--output-name",
        default="HealthChat-11K_sharegpt.jsonl",
        help="Output file name",
    )
    ap.add_argument(
        "--no-filter-invalid-codes",
        action="store_true",
        default=False,
        help="Keep conversations with invalid taxonomy codes (default: drop A, B, A3, B21, B8.0)",
    )
    args = ap.parse_args()

    filter_invalid = not args.no_filter_invalid_codes

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, args.output_name)

    n_skipped = 0

    # conversation_id -> list of {meta, raw}  (all rows)
    if args.meta_version == "all":
        from collections import defaultdict

        groups: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
        with open(args.input, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                meta = d["healthchat_meta"]
                raw = d["source_raw"]
                if raw is None:
                    continue
                if filter_invalid and _has_invalid_codes(meta):
                    n_skipped += 1
                    continue
                cid = meta["conversation_id"]
                groups[cid].append((meta, raw))

        n_out = 0
        with open(out_path, "w", encoding="utf-8") as out:
            for cid in sorted(groups.keys()):
                rows = groups[cid]
                _, first_raw = rows[0]
                messages = first_raw.get("conversation") or []
                conversations = []
                for m in messages:
                    role = m.get("role")
                    content = m.get("content")
                    if content is None:
                        content = ""
                    conversations.append(
                        {
                            "from": _role_to_sharegpt(role),
                            "value": content,
                        }
                    )

                metas = [r[0] for r in rows]
                source_meta = _strip_conversation(first_raw)

                record = {
                    "id": cid,
                    "conversations": conversations,
                    "healthchat_meta": metas,
                    "source_meta": source_meta,
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                n_out += 1
        if filter_invalid:
            print(f"Dropped conversations with invalid codes: {n_skipped}")
        print(f"Wrote {n_out} conversations -> {out_path}")
        return

    # v2: use only the block aligned with the v2 master file (index >= 11092); the 127 v1-only conversations are skipped
    chosen: dict[str, tuple[dict, dict]] = {}
    with open(args.input, encoding="utf-8") as f:
        for line_index, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            meta = d["healthchat_meta"]
            raw = d["source_raw"]
            if raw is None:
                continue
            if filter_invalid and _has_invalid_codes(meta):
                n_skipped += 1
                continue
            cid = meta["conversation_id"]
            if line_index >= _V2_START_LINE_INDEX:
                chosen[cid] = (meta, raw)

    n_out = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for cid in sorted(chosen.keys()):
            meta, first_raw = chosen[cid]
            messages = first_raw.get("conversation") or []
            conversations = []
            for m in messages:
                role = m.get("role")
                content = m.get("content")
                if content is None:
                    content = ""
                conversations.append(
                    {
                        "from": _role_to_sharegpt(role),
                        "value": content,
                    }
                )

            source_meta = _strip_conversation(first_raw)

            record = {
                "id": cid,
                "conversations": conversations,
                "healthchat_meta": meta,
                "source_meta": source_meta,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            n_out += 1

    if filter_invalid:
        print(f"Dropped conversations with invalid codes: {n_skipped}")
    print(f"Wrote {n_out} conversations (meta={args.meta_version}) -> {out_path}")


if __name__ == "__main__":
    main()
