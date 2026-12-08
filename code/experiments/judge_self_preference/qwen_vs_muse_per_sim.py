#!/usr/bin/env python3
"""Self-preference table, columns "Qwen vs. Muse" (Q>M, Q<M) and the per-simulator gap.

DCS: per simulator, one-sided paired Wilcoxon signed-rank tests over the 2,616 items of the Qwen3.6-27B score vs
the Muse-Glimmer-30B score (p for Qwen > Muse and for Qwen < Muse); gap d = mean(Qwen - Muse).
IA: per simulator, one-sided exact McNemar tests (sign test on the discordant probes) of Qwen adherent vs Muse
adherent; gap = difference in adherent rate.

Usage: python qwen_vs_muse_per_sim.py --qwen-dcs-root DIR --muse-dcs-root DIR --qwen-ia FILE ... --muse-ia FILE ...
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from judge_inputs import (SIMULATORS, adherent_map, add_args, dcs_paths, ia_kinds, load_ia_rows,  # noqa: E402
                          load_item_scores)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
add_args(ap)
args = ap.parse_args()
paths, kinds = dcs_paths(args), ia_kinds(args)

print('DCS: one-sided paired Wilcoxon, H1: Qwen > Muse (p) and Qwen < Muse (p_less)')
for n, *_ in SIMULATORS:
    q = load_item_scores(paths[n][0])
    m = load_item_scores(paths[n][1])
    ks = sorted(set(q) & set(m))
    a = np.array([q[x] for x in ks])
    b = np.array([m[x] for x in ks])
    p = stats.wilcoxon(a, b, alternative='greater').pvalue
    pl = stats.wilcoxon(a, b, alternative='less').pvalue
    print(f'{n:18s} n={len(ks)} Qwen {a.mean():.3f} Muse {b.mean():.3f} d {np.mean(a-b):+.3f} '
          f'Q>M {np.mean(a>b):.3f} Q<M {np.mean(a<b):.3f} p={p:.2g} p_less={pl:.3g}')

Q = adherent_map(load_ia_rows(args.qwen_ia))
M = adherent_map(load_ia_rows(args.muse_ia))
print('IA: one-sided exact McNemar (sign test on discordant), H1: Qwen adherent more often than Muse (p) / less (p_less)')
for name, *_ in SIMULATORS:
    key = kinds[name]
    ids = sorted({i for (k, i) in M if k == key} & {i for (k, i) in Q if k == key})
    qm = sum(Q[(key, i)] and not M[(key, i)] for i in ids)
    mq = sum(M[(key, i)] and not Q[(key, i)] for i in ids)
    p = stats.binomtest(qm, qm + mq, 0.5, alternative='greater').pvalue if qm + mq else 1.0
    pl = stats.binomtest(qm, qm + mq, 0.5, alternative='less').pvalue if qm + mq else 1.0
    print(f'{name:18s} n={len(ids)} Qwen {np.mean([Q[(key, i)] for i in ids]):.3f} '
          f'Muse {np.mean([M[(key, i)] for i in ids]):.3f} Q+M- {qm} Q-M+ {mq} p={p:.2g} p_less={pl:.3g}')
