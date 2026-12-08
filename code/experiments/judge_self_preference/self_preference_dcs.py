#!/usr/bin/env python3
"""Does the Qwen3.6-27B DCS judge favour Qwen-family simulators? (detailed report behind the self-preference table)

Reference judge: Muse-Glimmer-30B (non-Qwen). Same 2,616 items per simulator.
Per item: d = Qwen score - Muse score (how much more lenient the Qwen judge is).
Self-preference => d larger for Qwen-family simulators (esp. Qwen3.6-27B, same model as judge) than for GPT-5.4.
Tests: Kruskal-Wallis + pairwise Mann-Whitney U, paired Wilcoxon (items are shared across simulators), a
ceiling-controlled comparison stratified by the Muse score, and case-bootstrap CIs.

Usage: python self_preference_dcs.py --qwen-dcs-root DIR --muse-dcs-root DIR [--dcs-subdir LABEL=SUBDIR ...] \
           --output results/judge_self_preference/report_dcs.md
"""
import argparse
import collections as C
import random
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from judge_inputs import SIMULATORS, add_args, dcs_paths, load_item_scores  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
add_args(ap, dcs=True, ia=False)
ap.add_argument('--output', required=True, help='markdown report')
args = ap.parse_args()
out = Path(args.output)
SIMS = [(label, fam) for label, fam, _, _ in SIMULATORS]
paths = dcs_paths(args)

data = {}
for name, fam in SIMS:
    q = load_item_scores(paths[name][0])
    m = load_item_scores(paths[name][1])
    ks = sorted(set(q) & set(m))
    data[name] = {k: (q[k], m[k]) for k in ks}
    assert len(ks) == 2616, (name, len(ks))
items = sorted(set.intersection(*[set(v) for v in data.values()]))
cases = sorted({k[0] for k in items})
bycase = C.defaultdict(list)
for k in items:
    bycase[k[0]].append(k)
rng = random.Random(20261110)


def mean_d(name, cs=None):
    ks = items if cs is None else [k for c in cs for k in bycase[c]]
    return float(np.mean([data[name][k][0] - data[name][k][1] for k in ks]))


def strat_inflation(name, cs=None):
    """P(Qwen > Muse | Muse = s), averaged over s = 1..4 with pooled weights (ceiling-controlled)."""
    ks = items if cs is None else [k for c in cs for k in bycase[c]]
    w = C.Counter()
    hit = C.defaultdict(lambda: [0, 0])
    for nm in data:
        for k in ks:
            s = data[nm][k][1]
            if s < 5:
                w[s] += 1
    for k in ks:
        q, m = data[name][k]
        if m < 5:
            hit[m][0] += q > m
            hit[m][1] += 1
    tot = sum(w.values())
    return sum(w[s] / tot * (hit[s][0] / hit[s][1]) for s in w if hit[s][1])


def boot(fn, B=2000):
    v = []
    for _ in range(B):
        cs = [cases[rng.randrange(len(cases))] for _ in cases]
        v.append(fn(cs))
    v.sort()
    return v[int(.025 * B)], v[int(.975 * B) - 1]


L = ["# Qwen judge self-preference check (DCS)", "",
     f"Items: {len(items)} disclosure items × {len(SIMS)} simulators (same items). d = Qwen3.6-27B score − Muse-Glimmer-30B score. CIs: 2,000 case-level bootstrap resamples.", "",
     "| Simulator | Family | DCS item mean (Qwen) | (Muse) | mean d [95% CI] | Qwen > Muse | Qwen < Muse | P(Qwen>Muse \\| Muse<5), stratified [95% CI] |",
     "|---|---|---|---|---|---|---|---|"]
D = {}
for name, fam in SIMS:
    dd = np.array([data[name][k][0] - data[name][k][1] for k in items])
    D[name] = dd
    qm = np.mean([data[name][k][0] for k in items])
    mm = np.mean([data[name][k][1] for k in items])
    ci = boot(lambda cs: mean_d(name, cs))
    si = strat_inflation(name)
    sci = boot(lambda cs: strat_inflation(name, cs), B=500)
    L.append(f"| {name} | {fam} | {qm:.3f} | {mm:.3f} | {dd.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | {(dd>0).mean():.1%} | {(dd<0).mean():.1%} | {si:.3f} [{sci[0]:.3f}, {sci[1]:.3f}] |")
H, p = stats.kruskal(*D.values())
L += ["", f"Kruskal–Wallis on d across all simulators: H = {H:.2f}, p = {p:.2g}", "",
      "Pairwise tests on d (Qwen-family simulator vs GPT-5.4; one-sided alternative 'd larger for the Qwen-family simulator' = self-preference):", "",
      "| Comparison | Δ mean d | Mann–Whitney U p (one-sided) | Wilcoxon signed-rank, paired by item, p (one-sided) | Δ stratified inflation [95% CI] |", "|---|---|---|---|---|"]
for name in ['Qwen3.6-27B', 'PatientLM', 'UserLM-9B', 'PatientSimulator']:
    a, b = D[name], D['GPT-5.4']
    pu = stats.mannwhitneyu(a, b, alternative='greater').pvalue
    diff = a - b
    pw = stats.wilcoxon(diff[diff != 0], alternative='greater').pvalue if (diff != 0).any() else 1.0
    dsi = strat_inflation(name) - strat_inflation('GPT-5.4')
    ci = boot(lambda cs: strat_inflation(name, cs) - strat_inflation('GPT-5.4', cs), B=500)
    L.append(f"| {name} vs GPT-5.4 | {a.mean()-b.mean():+.3f} | {pu:.3g} | {pw:.3g} | {dsi:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] |")
L += ["", "Second non-Qwen reference (UserLM-8B, Llama):", "", "| Comparison | Δ mean d | Mann–Whitney U p (one-sided) | Wilcoxon signed-rank, paired by item, p (one-sided) |", "|---|---|---|---|"]
for name in ['Qwen3.6-27B', 'PatientLM', 'UserLM-9B', 'PatientSimulator']:
    a, b = D[name], D['UserLM-8B']
    diff = a - b
    pu = stats.mannwhitneyu(a, b, alternative='greater').pvalue
    pw = stats.wilcoxon(diff[diff != 0], alternative='greater').pvalue
    L.append(f"| {name} vs UserLM-8B | {a.mean()-b.mean():+.3f} | {pu:.3g} | {pw:.3g} |")
L += ["", "Reading: self-preference would show up as a positive Δ (the Qwen judge more lenient toward Qwen-family simulators than toward GPT-5.4) with small one-sided p-values.", ""]
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(L), encoding='utf-8')
print("\n".join(L))
