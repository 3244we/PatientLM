#!/usr/bin/env python3
"""Give the matched UserLM-9B the same clinical information as PatientLM.

The matched UserLM-9B baseline only sees the high-level intent, while PatientLM
additionally sees the ordered disclosure items. This script appends the ordered
disclosure items (exactly the ``pop`` items that the DCS judge scores, 2,616 over
the 1,000 cases) to ``userlm_system_prompt``, the system prompt that UserLM-9B reads.
The items follow one short lead-in written in the tone of UserLM's training
intents and stay verbatim, so the information equals what PatientLM receives.

Nothing else changes: same cases, ids, turns (used only by the DCS judge),
controller fields and decoding. The simulator still decides by itself when to
disclose each item and when to end, so the comparison isolates *information*
from *controller-guided disclosure* ("UserLM-9B + items" in the component
ablation table).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

INTENT_HEADER = "\nOver the conversation, you bring up these points one at a time, in this order:"


def ordered_items(row: dict) -> list[str]:
    items: list[str] = []
    for turn in row.get("turns") or []:
        if str(turn.get("action") or "").lower() != "pop":
            continue
        content = str(turn.get("node_content") or "").strip()
        if content:  # keep duplicates: the DCS judge scores every pop item (2,616 in total)
            items.append(content)
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl")
    parser.add_argument("--output", default="results/component_ablation/data/healthbench_same_info_userlm.jsonl")
    parser.add_argument("--keys", nargs="+", default=["userlm_system_prompt"])
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    n_items = 0
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            items = ordered_items(row)
            if not items:
                raise SystemExit(f"{row['id']}: no disclosure items")
            n_items += len(items)
            block = INTENT_HEADER + "".join(f"\n{i}. {item}" for i, item in enumerate(items, 1))
            new = dict(row)
            for key in args.keys:
                new[key] = str(row[key]).rstrip() + block
            new["same_info_items"] = items
            f.write(json.dumps(new, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), "items": n_items, "output": str(out)}))


if __name__ == "__main__":
    main()
