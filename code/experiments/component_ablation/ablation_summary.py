#!/usr/bin/env python3
"""DCS columns of the component ablation table.

For every variant (per-case DCS files written by judge_final_dialogue_success.py,
pop-only, 2,616 items over the 1,000 HealthBench cases) this prints:

1. overall DCS, the share of cases with every item scored 5, and the paired
   difference to PatientLM (5,000-resample bootstrap CI, two-sided Wilcoxon
   signed-rank test paired by case);
2. mean DCS by number of disclosure items (1, 2, 3, 4, >=5; the column groups of
   the table), with the per-group case counts;
3. per item group, the paired two-sided Wilcoxon test against PatientLM (the
   single-item comparison of "One item per turn" vs PatientLM is quoted in the text).

Usage (from the repository root):
    python code/experiments/component_ablation/ablation_summary.py \
        --variant "UserLM-9B (no items)=<dcs.jsonl>" --variant "UserLM-9B + items=<dcs.jsonl>" \
        --variant "Reference schedule=<dcs.jsonl>" --variant "One item per turn=<dcs.jsonl>" \
        --variant "Prompted generator=<dcs.jsonl>" --variant "PatientLM=<dcs.jsonl>" \
        --base PatientLM
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter

from scipy.stats import wilcoxon

BINS = ("1", "2", "3", "4", ">=5")


def load(path: str) -> dict[str, dict]:
    out = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("dialogue_score") is not None:
            out[d["id"]] = d
    return out


def boot_ci(diffs, n=5000, seed=0):
    rng = random.Random(seed)
    ms = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n)]


def n_items(row: dict) -> int:
    return len(row["node_judgments"])


def bucket(k: int) -> str:
    return str(k) if k < 5 else ">=5"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", action="append", required=True, help="NAME=final_success.jsonl (in table order)")
    ap.add_argument("--base", default="PatientLM", help="variant that the paired tests compare against")
    args = ap.parse_args()

    order, data = [], {}
    for spec in args.variant:
        name, path = spec.split("=", 1)
        order.append(name)
        data[name] = load(path)
    if args.base not in data:
        raise SystemExit(f"--base {args.base!r} is not one of the variants")
    base = data[args.base]
    ids = sorted(base)
    for name in order:
        g = data[name]
        assert set(g) == set(ids), f"{name}: case ids differ from {args.base}"
        if len(ids) == 1000:
            assert sum(n_items(g[i]) for i in ids) == 2616, f"{name}: expected 2,616 scored items"
    nb = {i: bucket(n_items(base[i])) for i in ids}
    counts = Counter(nb.values())
    print(f"{args.base} cases: {len(ids)}")

    print("\n## Overall DCS (mean dialogue score, 0-5)")
    print("| variant | n | DCS | all items 5 (%) | diff vs base [95% CI] | higher/lower/tie | Wilcoxon p |")
    print("|---|---|---|---|---|---|---|")
    for name in order:
        g = data[name]
        s = [g[i]["dialogue_score"] for i in ids]
        full = 100 * sum(x == 5 for x in s) / len(s)
        if name == args.base:
            print(f"| {name} | {len(ids)} | {statistics.mean(s):.3f} | {full:.1f} | - | - | - |")
            continue
        d = [g[i]["dialogue_score"] - base[i]["dialogue_score"] for i in ids]
        lo, hi = boot_ci(d)
        w, lsr, t = sum(x > 0 for x in d), sum(x < 0 for x in d), sum(x == 0 for x in d)
        p = wilcoxon(d, zero_method="wilcox").pvalue if any(d) else 1.0
        print(f"| {name} | {len(ids)} | {statistics.mean(s):.3f} | {full:.1f} | "
              f"{statistics.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}] | {w}/{lsr}/{t} | {p:.2g} |")

    print("\n## Mean DCS by number of disclosure items")
    print("| variant | " + " | ".join(f"{b} ({counts[b]})" for b in BINS) + " | all |")
    print("|---|" + "---|" * (len(BINS) + 1))
    for name in order:
        g = data[name]
        cells = [f"{statistics.mean(g[i]['dialogue_score'] for i in ids if nb[i] == b):.3f}" for b in BINS]
        cells.append(f"{statistics.mean(g[i]['dialogue_score'] for i in ids):.3f}")
        print(f"| {name} | " + " | ".join(cells) + " |")

    print(f"\n## Paired two-sided Wilcoxon test vs {args.base} within each item group (diff, p)")
    print("| variant | " + " | ".join(f"{b} ({counts[b]})" for b in BINS) + " |")
    print("|---|" + "---|" * len(BINS))
    for name in order:
        if name == args.base:
            continue
        g = data[name]
        cells = []
        for b in BINS:
            d = [g[i]["dialogue_score"] - base[i]["dialogue_score"] for i in ids if nb[i] == b]
            p = wilcoxon(d, zero_method="wilcox").pvalue if any(d) else 1.0
            cells.append(f"{statistics.mean(d):+.3f}, p={p:.2g}")
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
