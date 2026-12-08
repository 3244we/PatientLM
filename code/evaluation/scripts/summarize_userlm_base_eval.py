#!/usr/bin/env python3
"""Summarize first-turn diversity and termination F1 outputs."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def words(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def diversity(rows: list[dict]) -> dict:
    texts = [r.get("text", "") for r in rows if r.get("text")]
    toks = [w for t in texts for w in words(t)]
    unique_rate = len(set(toks)) / len(toks) if toks else math.nan

    diffs = []
    for a, b in combinations(texts, 2):
        sa, sb = set(words(a)), set(words(b))
        if sa or sb:
            diffs.append(1 - len(sa & sb) / len(sa | sb))
    return {
        "n": len(texts),
        "unique_1gram_rate": unique_rate,
        "pairwise_unigram_difference": sum(diffs) / len(diffs) if diffs else math.nan,
    }


def termination(rows: list[dict]) -> dict:
    tp = fp = fn = tn = 0
    for r in rows:
        gold = bool(r["gold_end"])
        pred = bool(r["pred_end"])
        if gold and pred:
            tp += 1
        elif not gold and pred:
            fp += 1
        elif gold and not pred:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": len(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("outputs", nargs="+")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    all_rows = []
    for output in args.outputs:
        all_rows.extend(load_jsonl(Path(output)))

    by_model_probe = defaultdict(list)
    for row in all_rows:
        by_model_probe[(row["model_kind"], row["probe"])].append(row)

    summary = {}
    for (model, probe), rows in sorted(by_model_probe.items()):
        summary.setdefault(model, {})
        if probe == "first_turn":
            summary[model][probe] = diversity(rows)
        elif probe == "termination":
            summary[model][probe] = termination(rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"out={out_path}")


if __name__ == "__main__":
    main()
