#!/usr/bin/env python3
"""Coverage, naturalness and overlap side by side on one common case subset.

Columns (all restricted to the ids of --ids-from):
  DCS              mean dialogue-level DCS (2,616-item pop-only judge)
  EditLens_human   mean EditLens human likelihood of the patient turns ("Nat" in the table)
  AI_%             share of patient turns that EditLens labels ai_generated ("AI (%)" in the table)
  turns/dialogue, words/turn, ID, copy_4gram   from eval_overlap_and_prepare_nat.py
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def load_jsonl(path) -> list[dict]:
    p = Path(path)
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()] if p.exists() else []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ids-from", required=True)
    ap.add_argument("--dcs", action="append", default=[], help="NAME=final_success.jsonl")
    ap.add_argument("--editlens", default="")
    ap.add_argument("--overlap", required=True)
    ap.add_argument("--order", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    ids = {str(r["id"]) for r in load_jsonl(args.ids_from)}
    table = {name: {} for name in args.order}

    for spec in args.dcs:
        name, path = spec.split("=", 1)
        s = [r["dialogue_score"] for r in load_jsonl(path) if str(r["id"]) in ids and r.get("dialogue_score") is not None]
        if name in table:
            table[name]["DCS"] = round(statistics.mean(s), 3) if len(s) == len(ids) else f"{len(s)}/{len(ids)}"

    if args.editlens:
        by: dict[str, list[float]] = {}
        ai: dict[str, list[bool]] = {}
        for r in load_jsonl(args.editlens):
            if r.get("valid_score") and str(r["id"]).split("::turn")[0] in ids:
                by.setdefault(r["model_kind"], []).append(float(r["human_likelihood"]))
                ai.setdefault(r["model_kind"], []).append(r.get("label") == "ai_generated")
        for name, v in by.items():
            if name in table:
                table[name]["EditLens_human"] = round(statistics.mean(v), 3)
                table[name]["AI_%"] = round(100 * sum(ai[name]) / len(ai[name]), 1)

    overlap = json.loads(Path(args.overlap).read_text())
    for name in table:
        for k in ["words_per_turn", "ID", "copy_4gram", "turns_per_dialogue"]:
            if name in overlap:
                table[name][k] = overlap[name][k]

    cols = ["DCS", "EditLens_human", "AI_%", "ID", "copy_4gram", "turns_per_dialogue", "words_per_turn"]
    lines = ["| simulator | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name in args.order:
        lines.append(f"| {name} | " + " | ".join(str(table[name].get(c, "-")) for c in cols) + " |")
    text = "\n".join(lines)
    print(text)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({"n_cases": len(ids), "table": table, "markdown": text}, indent=2) + "\n")


if __name__ == "__main__":
    main()
