#!/usr/bin/env python3
"""Self-preference table, columns "Gap vs. GPT-5.4" and "Gap vs. UserLM-8B" (> and <).

For each Qwen-family simulator and each non-Qwen reference, one-sided Wilcoxon signed-rank tests, paired by item
(DCS, 2,616 items) or probe (IA, 1,000 probes), of whether the leniency gap (Qwen-judge score minus Muse score) is
larger (p_greater, self-preference) or smaller (p_less) than the reference's gap. Zero differences are dropped.

Usage: python gap_both_directions.py --qwen-dcs-root DIR --muse-dcs-root DIR --qwen-ia FILE ... --muse-ia FILE ...
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from judge_inputs import (QWEN_FAMILY, REFERENCES, SIMULATORS, adherent_map, add_args, dcs_paths,  # noqa: E402
                          ia_kinds, load_ia_rows, load_item_scores)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
add_args(ap)
args = ap.parse_args()
paths, kinds = dcs_paths(args), ia_kinds(args)

d = {}
for n, *_ in SIMULATORS:
    q = load_item_scores(paths[n][0])
    m = load_item_scores(paths[n][1])
    d[n] = {x: q[x] - m[x] for x in q if x in m}
items = sorted(set.intersection(*[set(v) for v in d.values()]))
print('DCS gap Qwen-family vs ref, paired by item: p_greater / p_less')
for n in QWEN_FAMILY:
    for r in REFERENCES:
        a = np.array([d[n][x] for x in items])
        b = np.array([d[r][x] for x in items])
        df = a - b
        df = df[df != 0]
        print(f'{n:17s} vs {r:9s} {stats.wilcoxon(df, alternative="greater").pvalue:.3g} / '
              f'{stats.wilcoxon(df, alternative="less").pvalue:.3g}')

Q = adherent_map(load_ia_rows(args.qwen_ia))
M = adherent_map(load_ia_rows(args.muse_ia))
key = {n: kinds[n] for n, *_ in SIMULATORS}
ids = sorted(set.intersection(*[{i for (k, i) in M if k == key[n]} for n in key]))
D = {n: np.array([int(Q[(key[n], i)]) - int(M[(key[n], i)]) for i in ids]) for n in key}
print('IA gap: p_greater / p_less')
for n in QWEN_FAMILY:
    for r in REFERENCES:
        a, b = D[n], D[r]
        if np.all(a == b):
            print(n, r, 'all equal')
            continue
        df = a - b
        df = df[df != 0]
        print(f'{n:17s} vs {r:9s} {stats.wilcoxon(df, alternative="greater").pvalue:.3g} / '
              f'{stats.wilcoxon(df, alternative="less").pvalue:.3g}')
