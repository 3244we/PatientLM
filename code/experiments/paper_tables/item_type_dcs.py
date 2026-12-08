#!/usr/bin/env python3
"""Mean item-level coverage score by disclosure-item type over the 2,616 HealthBench items.

Reproduces the appendix table "Mean item-level coverage score by disclosure-item type over the 2,616
HealthBench items." Each input is the DCS judgment file (final_success.jsonl) written by
code/evaluation/scripts/judge_final_dialogue_success.py for one simulator. Every item judgment
carries the item's turn-function labels (``taxonomy_types``); items are grouped as
  A only  -> clinical information only
  A and B -> information and request
  B only  -> request only
and the 0-5 item scores are averaged within each group (unscored items are skipped, as in the
judge's mean_node_score).

  python code/experiments/paper_tables/item_type_dcs.py \
      --dcs PatientSim=PATH --dcs PWP=PATH --dcs GPT-5.4=PATH --dcs UserLM-9B=PATH --dcs PatientLM=PATH
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

GROUPS = [("A", "Clinical information only"), ("A+B", "Information and request"), ("B", "Request only")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dcs", action="append", required=True, metavar="NAME=FINAL_SUCCESS_JSONL")
    args = ap.parse_args()

    table, counts = {}, {}
    for spec in args.dcs:
        name, path = spec.split("=", 1)
        by_type = defaultdict(list)
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            for node in json.loads(line)["node_judgments"]:
                key = "+".join(sorted(node.get("taxonomy_types") or []))
                if node.get("score") is not None:
                    by_type[key].append(float(node["score"]))
        table[name] = {k: sum(v) / len(v) for k, v in by_type.items()}
        counts[name] = {k: len(v) for k, v in by_type.items()}
        other = {k: n for k, n in counts[name].items() if k not in dict(GROUPS)}
        if other:
            print(f"[note] {name}: items with other labels (not shown): {other}")

    names = list(table)
    print("| Item type (count) | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for key, label in GROUPS:
        n = counts[names[0]].get(key, 0)
        print(f"| {label} ({n:,}) | " + " | ".join(f"{table[m].get(key, float('nan')):.2f}" for m in names) + " |")


if __name__ == "__main__":
    main()
