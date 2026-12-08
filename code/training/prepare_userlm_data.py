#!/usr/bin/env python3
"""Prepare UserLM system-prompt-only parquet data.

The train/val membership is copied from the current PatientLM parquet split by
ID, so this ablation uses the same examples as the main full-data experiment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare UserLM SFT parquet data")
    parser.add_argument(
        "--userlm",
        default="",
        help="Full UserLM JSONL with turns_json. Omit when using --prompts.",
    )
    parser.add_argument(
        "--prompts",
        default="",
        help="Packaged id-to-prompt map. Turns are copied from the PatientLM parquet.",
    )
    parser.add_argument(
        "--reference_train",
        default="./data/training/patientlm/train.parquet",
    )
    parser.add_argument(
        "--reference_val",
        default="./data/training/patientlm/val.parquet",
    )
    parser.add_argument(
        "--output_dir",
        default="./data/training/userlm",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ref_train = pd.read_parquet(args.reference_train)
    ref_val = pd.read_parquet(args.reference_val)
    train_ids = set(ref_train["id"].astype(str))
    val_ids = set(ref_val["id"].astype(str))
    overlap = train_ids & val_ids
    if overlap:
        raise ValueError(f"Reference train/val split has {len(overlap)} overlapping IDs")

    turns_by_id: dict[str, str] = {}
    if args.prompts:
        for frame in (ref_train, ref_val):
            for record in frame.to_dict(orient="records"):
                turns_by_id[str(record["id"])] = record["turns_json"]
        source_rows = load_jsonl(Path(args.prompts))
    else:
        if not args.userlm:
            raise ValueError("Pass --userlm or --prompts")
        source_rows = load_jsonl(Path(args.userlm))
    by_id: dict[str, dict] = {}
    duplicates = 0
    for row in source_rows:
        sid = str(row["id"])
        if sid in by_id:
            duplicates += 1
            continue
        if args.prompts:
            if sid not in turns_by_id:
                continue
            row = dict(row)
            row["turns_json"] = turns_by_id[sid]
        by_id[sid] = row

    missing_train = sorted(train_ids - set(by_id))
    missing_val = sorted(val_ids - set(by_id))
    if missing_train or missing_val:
        raise ValueError(
            f"Missing UserLM rows: train={len(missing_train)} val={len(missing_val)}"
        )

    def convert(ids_in_order: list[str]) -> list[dict]:
        out = []
        for sid in ids_in_order:
            row = by_id[sid]
            prompt = (row.get("userlm_system_prompt") or "").strip()
            if not prompt:
                raise ValueError(f"Empty userlm_system_prompt for id={sid}")
            out.append(
                {
                    "id": sid,
                    "system_prompt": prompt,
                    "has_natural_ending": bool(row.get("has_natural_ending")),
                    "turns_json": row["turns_json"],
                }
            )
        return out

    train_rows = convert([str(x) for x in ref_train["id"].tolist()])
    val_rows = convert([str(x) for x in ref_val["id"].tolist()])

    pd.DataFrame(train_rows).to_parquet(output_dir / "train.parquet", index=False)
    pd.DataFrame(val_rows).to_parquet(output_dir / "val.parquet", index=False)

    meta = {
        "source": str(args.prompts or args.userlm),
        "reference_train": str(args.reference_train),
        "reference_val": str(args.reference_val),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "source_rows": len(source_rows),
        "duplicate_ids_ignored": duplicates,
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Saved train: {output_dir / 'train.parquet'} ({len(train_rows)} rows)")
    print(f"Saved val:   {output_dir / 'val.parquet'} ({len(val_rows)} rows)")
    print(f"Duplicate IDs ignored: {duplicates}")


if __name__ == "__main__":
    main()
