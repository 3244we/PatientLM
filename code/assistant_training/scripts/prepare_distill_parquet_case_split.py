#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

HEALTHBENCH_TURN_RE = re.compile(r"^(healthbench:[^:]+)::turn\d+$")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict) or not isinstance(obj.get("messages"), list):
                raise ValueError(f"{path}:{line_no}: expected object with messages list")
            rows.append(obj)
    return rows


def validate_messages(row: dict[str, Any]) -> None:
    messages = row["messages"]
    if not messages or messages[0].get("role") != "system":
        raise ValueError(f"{row.get('id')}: first message must be system")
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        content = msg.get("content")
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"{row.get('id')}: bad role at message {idx}: {role}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{row.get('id')}: empty content at message {idx}")
    dialogue_roles = [m["role"] for m in messages[1:]]
    for idx, role in enumerate(dialogue_roles):
        expected = "user" if idx % 2 == 0 else "assistant"
        if role != expected:
            raise ValueError(f"{row.get('id')}: expected {expected} at dialogue index {idx}, got {role}")
    loss_indices = row.get("loss_message_indices")
    if loss_indices is None:
        return
    if not isinstance(loss_indices, list) or not loss_indices:
        raise ValueError(f"{row.get('id')}: loss_message_indices must be a non-empty list")
    for msg_idx in loss_indices:
        if not isinstance(msg_idx, int):
            raise ValueError(f"{row.get('id')}: bad loss message index: {msg_idx}")
        if msg_idx < 0 or msg_idx >= len(messages):
            raise ValueError(f"{row.get('id')}: loss message index out of range: {msg_idx}")
        if messages[msg_idx].get("role") != "assistant":
            raise ValueError(f"{row.get('id')}: loss message index {msg_idx} is not assistant")


def case_key(row_id: str) -> str:
    match = HEALTHBENCH_TURN_RE.match(row_id)
    if match:
        return match.group(1)
    return row_id


def to_parquet_row(row: dict[str, Any]) -> dict[str, Any]:
    validate_messages(row)
    row_id = str(row.get("id") or "")
    out = {
        "id": row_id,
        "case_id": case_key(row_id),
        "source": str(row.get("source") or ""),
        "teacher_model": str(row.get("teacher_model") or ""),
        "messages_json": json.dumps(row["messages"], ensure_ascii=False),
    }
    if row.get("loss_message_indices") is not None:
        out["loss_message_indices_json"] = json.dumps(row["loss_message_indices"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare distill SFT parquet with case-level train/val split.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [to_parquet_row(row) for row in load_jsonl(Path(args.input))]
    if not rows:
        raise SystemExit(f"No rows found in {args.input}")

    cases = sorted({row["case_id"] for row in rows})
    rng = random.Random(args.seed)
    rng.shuffle(cases)
    n_val_cases = int(round(len(cases) * args.val_ratio))
    if len(cases) >= 20:
        n_val_cases = max(1, n_val_cases)
    n_val_cases = min(n_val_cases, max(0, len(cases) - 1))
    val_cases = set(cases[:n_val_cases])

    val_rows = [row for row in rows if row["case_id"] in val_cases]
    train_rows = [row for row in rows if row["case_id"] not in val_cases]
    if not train_rows or not val_rows:
        raise SystemExit(f"bad split: train_rows={len(train_rows)} val_rows={len(val_rows)} cases={len(cases)}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.parquet"
    val_path = out_dir / "val.parquet"
    pd.DataFrame(train_rows).to_parquet(train_path, index=False)
    pd.DataFrame(val_rows).to_parquet(val_path, index=False)

    train_cases = sorted({row["case_id"] for row in train_rows})
    val_cases_sorted = sorted(val_cases)
    overlap = sorted(set(train_cases) & val_cases)
    if overlap:
        raise SystemExit(f"case split overlap detected: {overlap[:5]}")

    row_counts = Counter(row["case_id"] for row in rows)
    meta = {
        "input": args.input,
        "split": "case",
        "case_key_rule": "strip ::turnN suffix from healthbench:<uuid>::turnN; otherwise use id",
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "total_rows": len(rows),
        "train_cases": len(train_cases),
        "val_cases": len(val_cases_sorted),
        "total_cases": len(cases),
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "val_case_ids": val_cases_sorted,
        "val_case_row_counts": {case: row_counts[case] for case in val_cases_sorted},
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved train: {train_path} ({len(train_rows)} rows, {len(train_cases)} cases)")
    print(f"Saved val:   {val_path} ({len(val_rows)} rows, {len(val_cases_sorted)} cases)")


if __name__ == "__main__":
    main()
