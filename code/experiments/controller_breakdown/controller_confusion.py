#!/usr/bin/env python3
"""Per-action breakdown of the controller evaluation on HealthChat.

Reads the Qwen3.6-27B controller replay on all HealthChat dialogues written by
``code/data_generation/run_eval_controller_node_ctrl_full_4proc_8gpu.sh``
(four shards, one ``results.jsonl`` each), skips rows marked
``skipped_evaluation`` exactly as the paper does, reproduces the per-action F1
of the controller table and adds:

- one-vs-rest counts and rates per action (precision, TPR = recall,
  TNR = specificity);
- the 3x3 confusion matrix;
- the same split by controller state, since keep competes with a different
  action in each: an item still pending (``has_controller_prompt``: keep vs pop)
  or all items released (keep vs terminate). Note ``is_terminal_step`` only marks
  the decision after the last reference turn, not the empty-stack state.

Usage (from the repository root):
    python code/experiments/controller_breakdown/controller_confusion.py \
        [--results-glob GLOB] [--output results/controller_breakdown/report.md]
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

DEFAULT_GLOB = (
    "code/data_generation/output/"
    "eval_controller_node_ctrl_raw_filtered_qwen36_full_4proc8gpu_s*/results.jsonl"
)
DEFAULT_OUTPUT = "results/controller_breakdown/report.md"
ACTIONS = ["pop", "keep", "terminate"]


def load(pattern: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(pattern)):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if not r.get("skipped_evaluation"):
                    rows.append(r)
    return rows


def per_action(rows: list[dict]) -> list[dict]:
    out = []
    for a in ACTIONS:
        tp = sum(1 for r in rows if r["gold_action"] == a and r["pred_action"] == a)
        fn = sum(1 for r in rows if r["gold_action"] == a and r["pred_action"] != a)
        fp = sum(1 for r in rows if r["gold_action"] != a and r["pred_action"] == a)
        tn = len(rows) - tp - fn - fp
        prec = tp / (tp + fp) if tp + fp else 0.0
        tpr = tp / (tp + fn) if tp + fn else 0.0
        tnr = tn / (tn + fp) if tn + fp else 0.0
        f1 = 2 * prec * tpr / (prec + tpr) if prec + tpr else 0.0
        out.append({"action": a, "support": tp + fn, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
                    "precision": prec, "TPR": tpr, "TNR": tnr, "F1": f1})
    return out


def table(stats: list[dict]) -> str:
    lines = ["| Action | Count | TP | FN | FP | TN | Precision | TPR (recall) | TNR (specificity) | F1 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in stats:
        if s["support"] == 0 and s["FP"] == 0:
            continue
        lines.append(f"| {s['action']} | {s['support']} | {s['TP']} | {s['FN']} | {s['FP']} | {s['TN']} | "
                     f"{s['precision']:.3f} | {s['TPR']:.3f} | {s['TNR']:.3f} | {s['F1']:.3f} |")
    return "\n".join(lines)


def confusion(rows: list[dict]) -> str:
    c = Counter((r["gold_action"], r["pred_action"]) for r in rows)
    preds = ACTIONS + sorted({p for _, p in c} - set(ACTIONS))
    lines = ["| Gold \\ Predicted | " + " | ".join(preds) + " | Total |", "|---" * (len(preds) + 2) + "|"]
    for g in ACTIONS:
        n = sum(c[(g, p)] for p in preds)
        lines.append(f"| {g} | " + " | ".join(str(c[(g, p)]) for p in preds) + f" | {n} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-glob", default=DEFAULT_GLOB,
                    help="glob matching the results.jsonl of every controller-evaluation shard")
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    args = ap.parse_args()
    pattern = args.results_glob
    out = Path(args.output)

    rows = load(pattern)
    if not rows:
        raise SystemExit(f"no controller results found for {pattern}")
    gold = Counter(r["gold_action"] for r in rows)
    stats = per_action(rows)
    macro = sum(s["F1"] for s in stats) / len(stats)
    invalid = sum(1 for r in rows if not r.get("valid_json", True))
    skipped = Counter()
    for path in sorted(glob.glob(pattern)):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("skipped_evaluation"):
                    skipped[r.get("skip_reason")] += 1
    tax = {a: Counter("+".join(r.get("turn_taxonomy_categories") or []) or "(none, after the conversation ended)"
                      for r in rows if r["gold_action"] == a).most_common(4) for a in ACTIONS}
    pending = [r for r in rows if r.get("has_controller_prompt")]
    terminal = [r for r in rows if not r.get("has_controller_prompt")]
    parts = [
        "# Controller actions: one-vs-rest breakdown",
        "",
        f"Input: `{pattern}`; rows marked `skipped_evaluation` are skipped.",
        f"Decisions: {len(rows)} (" + ", ".join(f"{a} {gold[a]}" for a in ACTIONS) + f"). Invalid JSON: {invalid}.",
        "",
        "Skipped turns: " + ", ".join(f"{k} {v}" for k, v in skipped.items()) + ".",
        "",
        "HealthChat taxonomy categories behind each gold action (top 4):",
        *[f"- {a}: " + ", ".join(f"{k} {v}" for k, v in tax[a]) for a in ACTIONS],
        "",
        "## All decisions (one-vs-rest)",
        "",
        table(stats),
        "",
        f"Macro-F1 = {macro:.3f}",
        "",
        "## Confusion matrix",
        "",
        confusion(rows),
        "",
        f"## Items still pending (keep vs pop), {len(pending)} decisions",
        "",
        table(per_action(pending)),
        "",
        confusion(pending),
        "",
        f"## All items released (keep vs terminate), {len(terminal)} decisions",
        "",
        table(per_action(terminal)),
        "",
        confusion(terminal),
        "",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print("\n".join(parts))


if __name__ == "__main__":
    main()
