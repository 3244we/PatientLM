#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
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


def validate_messages(row: Dict[str, Any]) -> None:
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


def to_parquet_row(row: Dict[str, Any]) -> Dict[str, Any]:
    validate_messages(row)
    out = {
        "id": str(row.get("id") or ""),
        "source": str(row.get("source") or ""),
        "teacher_model": str(row.get("teacher_model") or ""),
        "messages_json": json.dumps(row["messages"], ensure_ascii=False),
    }
    if row.get("loss_message_indices") is not None:
        out["loss_message_indices_json"] = json.dumps(row["loss_message_indices"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [to_parquet_row(row) for row in load_jsonl(Path(args.input))]
    if not rows:
        raise SystemExit(f"No rows found in {args.input}")

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    n_val = int(round(len(rows) * args.val_ratio))
    if len(rows) >= 20:
        n_val = max(1, n_val)
    n_val = min(n_val, max(0, len(rows) - 1))

    val_rows = rows[:n_val]
    train_rows = rows[n_val:]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.parquet"
    val_path = out_dir / "val.parquet"
    pd.DataFrame(train_rows).to_parquet(train_path, index=False)
    pd.DataFrame(val_rows).to_parquet(val_path, index=False)

    meta = {
        "input": args.input,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "val_ratio": args.val_ratio,
        "seed": args.seed,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved train: {train_path} ({len(train_rows)} rows)")
    print(f"Saved val:   {val_path} ({len(val_rows)} rows)")


if __name__ == "__main__":
    main()
