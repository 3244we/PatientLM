#!/usr/bin/env python3
"""Self-preference check for intent adherence (IA): Qwen3.6-27B judge vs Muse-Glimmer-30B reference (detailed
report behind the IA half of the self-preference table).

Per probe: d = 1[Qwen adherent] - 1[Muse adherent]. Same 1,000 NQ probes for all simulators.
Ceiling control: among probes Muse judges non-adherent, how often does Qwen still judge adherent (Fisher exact,
one-sided).

Usage: python self_preference_ia.py --qwen-ia FILE [--qwen-ia FILE ...] --muse-ia FILE [--muse-ia FILE ...] \
           [--ia-kind LABEL=MODEL_KIND ...] --output results/judge_self_preference/report_ia.md
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from judge_inputs import SIMULATORS, adherent_map, add_args, ia_kinds, load_ia_rows  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
add_args(ap, dcs=False, ia=True)
ap.add_argument('--output', required=True, help='markdown report')
args = ap.parse_args()
out = Path(args.output)
kinds = ia_kinds(args)
SIMS = [(kinds[label], label, fam) for label, fam, _, _ in SIMULATORS]
Q = adherent_map(load_ia_rows(args.qwen_ia))
M = adherent_map(load_ia_rows(args.muse_ia))
ids = sorted(set.intersection(*[{i for (k, i) in M if k == key} for key, _, _ in SIMS]))
rng = random.Random(20261110)
D, R = {}, {}
L = ["# Qwen judge self-preference check (intent adherence)", "",
     f"{len(ids)} probes × all simulators (same probes). d = 1[Qwen: adherent] − 1[Muse: adherent]. CIs: 2,000 probe-level bootstrap resamples.", "",
     "| Simulator | Family | IA (Qwen) | IA (Muse) | mean d [95% CI] | Qwen adh. & Muse non | Qwen non & Muse adh. | P(Qwen adh. \\| Muse non) |", "|---|---|---|---|---|---|---|---|"]
for key, name, fam in SIMS:
    q = np.array([Q[(key, i)] for i in ids], int)
    m = np.array([M[(key, i)] for i in ids], int)
    d = q - m
    D[name] = d
    bs = sorted(np.mean(d[[rng.randrange(len(ids)) for _ in ids]]) for _ in range(2000))
    up, dn = int(((q == 1) & (m == 0)).sum()), int(((q == 0) & (m == 1)).sum())
    mn = int((m == 0).sum())
    R[name] = (up, mn)
    L.append(f"| {name} | {fam} | {q.mean():.3f} | {m.mean():.3f} | {d.mean():+.4f} [{bs[50]:+.4f}, {bs[1949]:+.4f}] | {up} | {dn} | {up}/{mn} = {up/mn:.2f} |")
H, p = stats.kruskal(*D.values())
L += ["", f"Kruskal–Wallis on d across all simulators: H = {H:.2f}, p = {p:.2g}", "",
      "Pairwise, Qwen-family simulator vs GPT-5.4 (one-sided alternative: the Qwen judge is more lenient toward the Qwen-family simulator):", "",
      "| Comparison | Δ mean d | Mann–Whitney U p | Wilcoxon signed-rank (paired by probe) p | Fisher exact on P(Qwen adh. \\| Muse non) p |", "|---|---|---|---|---|"]
for name in ['Qwen3.6-27B', 'PatientLM', 'UserLM-9B', 'PatientSimulator']:
    a, b = D[name], D['GPT-5.4']
    pu = stats.mannwhitneyu(a, b, alternative='greater').pvalue
    diff = a - b
    pw = stats.wilcoxon(diff[diff != 0], alternative='greater').pvalue if (diff != 0).any() else 1.0
    (ua, na), (ub, nb) = R[name], R['GPT-5.4']
    pf = stats.fisher_exact([[ua, na - ua], [ub, nb - ub]], alternative='greater').pvalue
    L.append(f"| {name} vs GPT-5.4 | {a.mean()-b.mean():+.4f} | {pu:.3g} | {pw:.3g} | {pf:.3g} |")
L += ["", "Second non-Qwen reference (UserLM-8B, Llama):", "", "| Comparison | Δ mean d | Wilcoxon (paired by probe) p | Fisher on P(Qwen adh. \\| Muse non) p |", "|---|---|---|---|"]
for name in ['Qwen3.6-27B', 'PatientLM', 'UserLM-9B', 'PatientSimulator']:
    a, b = D[name], D['UserLM-8B']
    diff = a - b
    pw = stats.wilcoxon(diff[diff != 0], alternative='greater').pvalue if (diff != 0).any() else 1.0
    (ua, na), (ub, nb) = R[name], R['UserLM-8B']
    pf = stats.fisher_exact([[ua, na - ua], [ub, nb - ub]], alternative='greater').pvalue
    L.append(f"| {name} vs UserLM-8B | {a.mean()-b.mean():+.4f} | {pw:.3g} | {pf:.3g} |")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(L), encoding='utf-8')
print("\n".join(L))
