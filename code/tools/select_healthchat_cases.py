#!/usr/bin/env python3
"""Keep only the HealthChat conversations used in the paper.

Reads the ShareGPT export of HealthChat-11K and writes the conversations whose ids are listed in
data/healthchat/splits.json, in the order of that file. Ids that cannot be found (for example
because a source conversation is no longer available upstream) are reported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sharegpt", default="raw_data/HealthChat-11K_sharegpt/HealthChat-11K_sharegpt.jsonl")
    ap.add_argument("--splits", default="data/healthchat/splits.json")
    ap.add_argument(
        "--groups",
        default="train,val",
        help="Comma-separated keys of splits.json to keep (train,val for PatientLM training data; "
        "controller_eval for the controller evaluation set)",
    )
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    wanted: list[str] = []
    seen: set[str] = set()
    for group in args.groups.split(","):
        for case_id in splits[group.strip()]:
            if case_id not in seen:
                seen.add(case_id)
                wanted.append(case_id)

    records: dict[str, str] = {}
    with open(args.sharegpt, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            case_id = json.loads(line)["id"]
            if case_id in seen:
                records[case_id] = line if line.endswith("\n") else line + "\n"

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for case_id in wanted:
            if case_id in records:
                f.write(records[case_id])

    missing = [i for i in wanted if i not in records]
    print(f"Requested {len(wanted)} conversations, wrote {len(wanted) - len(missing)} -> {out}")
    if missing:
        print(f"WARNING: {len(missing)} ids not found in {args.sharegpt} (first: {missing[0]})")


if __name__ == "__main__":
    main()
