#!/usr/bin/env python3
"""Position-debiased reference identification for the real-vs-simulated judge.

CPU only; reads the existing judgments written by
code/evaluation/scripts/judge_real_vs_sim_dialogues.py (each pair judged twice,
with the HealthBench reference shown as A and as B).

Model of the judge's choice:
    logit P(judge picks A) = beta + delta * x,  x = +1 if the reference is A, -1 otherwise.
With two orders, delta and beta are the mean and half the difference of the two
order-specific accuracies in logit space. beta is the position bias and
sigma(delta) the accuracy expected without position bias. Confidence intervals
use 2,000 bootstrap resamples of the pairs (seed 0). For pairs with consistent
answers across the two orders, an exact two-sided binomial test against 50% is
reported.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from math import comb


def b(x) -> bool:
    return x is True or str(x) == "True"


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def sig(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def stats(pairs: list[dict]) -> dict:
    n = len(pairs)
    accA = sum(b(p["A"]["correct"]) for p in pairs) / n
    accB = sum(b(p["B"]["correct"]) for p in pairs) / n
    both = sum(b(p["A"]["correct"]) and b(p["B"]["correct"]) for p in pairs)
    neither = sum((not b(p["A"]["correct"])) and (not b(p["B"]["correct"])) for p in pairs)
    one = n - both - neither
    # Pairs answered differently across orders: the judge gave the same letter both times.
    sameA = sum(p["A"]["prediction"] == "A" and p["B"]["prediction"] == "A" for p in pairs)
    sameB = sum(p["A"]["prediction"] == "B" and p["B"]["prediction"] == "B" for p in pairs)
    eps = 0.5 / n
    cA, cB = min(max(accA, eps), 1 - eps), min(max(accB, eps), 1 - eps)
    # P(correct | ref in A) = sig(beta + delta), P(correct | ref in B) = sig(delta - beta)
    delta = (logit(cA) + logit(cB)) / 2
    beta = (logit(cA) - logit(cB)) / 2
    cons = both + neither
    return dict(n=n, acc=(accA + accB) / 2, accA=accA, accB=accB, both=both, one=one, neither=neither,
                inconsistent_pickA=sameA, inconsistent_pickB=sameB,
                consistent=cons, consistent_acc=both / cons if cons else float("nan"),
                delta=delta, beta=beta, debiased_acc=sig(delta))


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test against p = 0.5."""
    pk = [comb(n, i) / 2 ** n for i in range(n + 1)]
    obs = pk[k]
    return min(1.0, sum(p for p in pk if p <= obs + 1e-15))


def boot(pairs: list[dict], B: int = 2000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    keys = ["acc", "consistent_acc", "debiased_acc", "beta", "delta"]
    out = {k: [] for k in keys}
    for _ in range(B):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        st = stats(s)
        for k in keys:
            out[k].append(st[k])
    ci = {}
    for k in keys:
        v = sorted(out[k])
        ci[k] = (v[int(.025 * B)], v[int(.975 * B) - 1])
    return ci


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judgments", required=True, help="judgments.jsonl from judge_real_vs_sim_dialogues.py")
    parser.add_argument("--output", default="results/real_vs_sim_debiased/position_bias.json")
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.judgments, encoding="utf-8") if line.strip()]
    by: dict[str, dict] = defaultdict(dict)  # simulator -> id -> {position: row}
    for r in rows:
        if not b(r["valid"]):
            continue
        by[r["simulator"]].setdefault(r["id"], {})[r["reference_position"]] = r

    res = {}
    for sim, d in by.items():
        pairs = [v for v in d.values() if "A" in v and "B" in v]
        st = stats(pairs)
        st["ci"] = boot(pairs)
        st["consistent_binom_p"] = binom_two_sided(st["both"], st["consistent"])
        res[sim] = st

    from pathlib import Path

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.output, "w"), indent=1)

    print("| Simulator | Balanced acc. | Correct in both orders | Position bias beta | Debiased acc. sigma(delta) |")
    print("|---|---|---|---|---|")
    for sim, st in res.items():
        ci = st["ci"]
        print(f"| {sim} | {100 * st['acc']:.1f} | {100 * st['both'] / st['n']:.1f} | "
              f"{st['beta']:.2f} [{ci['beta'][0]:.2f}, {ci['beta'][1]:.2f}] | "
              f"{100 * st['debiased_acc']:.1f} [{100 * ci['debiased_acc'][0]:.1f}, {100 * ci['debiased_acc'][1]:.1f}] |")
    for sim, st in res.items():
        ci = st["ci"]
        print(f"\n== {sim} (n={st['n']} pairs)")
        print(f"  reference in A {st['accA']:.3f}  reference in B {st['accB']:.3f}")
        print(f"  correct in both {st['both']}  one order {st['one']} "
              f"(same letter A:{st['inconsistent_pickA']} B:{st['inconsistent_pickB']})  neither {st['neither']}")
        print(f"  consistent-pair acc {st['consistent_acc']:.3f} "
              f"[{ci['consistent_acc'][0]:.3f},{ci['consistent_acc'][1]:.3f}]  binomial p={st['consistent_binom_p']:.3g}")


if __name__ == "__main__":
    main()
