#!/usr/bin/env python3
"""Build data/evaluation/sample_test.jsonl from the PatientLM validation parquet.

The 1,000 HealthChat evaluation cases are a fixed subset of the validation split. Their ids, in
the order used in the paper, are listed under "test" in data/healthchat/splits.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def load_val_parquet(path: Path) -> dict[str, dict]:
    df = pd.read_parquet(path)
    rows = {}
    for row in df.to_dict(orient="records"):
        turns = json.loads(row["turns_json"])
        user_turns = [turn for turn in turns if turn.get("user_text")]
        rows[str(row["id"])] = {
            "id": row["id"],
            "system_prompt": row["system_prompt"],
            "has_natural_ending": bool(row.get("has_natural_ending")),
            "turns": turns,
            "all_questions": [turn.get("user_text", "") for turn in user_turns],
            "ref_answers": [turn.get("assistant_text", "") for turn in user_turns],
            "source_format": "patientlm_parquet",
        }
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--val-parquet", default="data/training/patientlm/val.parquet")
    ap.add_argument("--splits", default="data/healthchat/splits.json")
    ap.add_argument("--output", default="data/evaluation/sample_test.jsonl")
    args = ap.parse_args()

    rows = load_val_parquet(Path(args.val_parquet))
    test_ids = json.loads(Path(args.splits).read_text(encoding="utf-8"))["test"]
    missing = [i for i in test_ids if i not in rows]
    if missing:
        print(f"WARNING: {len(missing)} test ids are not in the validation parquet (first: {missing[0]})")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for case_id in test_ids:
            if case_id in rows:
                f.write(json.dumps(rows[case_id], ensure_ascii=False) + "\n")
                n += 1
    print(f"Wrote {n} cases -> {out}")


if __name__ == "__main__":
    main()
