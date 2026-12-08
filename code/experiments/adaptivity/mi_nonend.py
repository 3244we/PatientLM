"""MI column of the reaction table: normalized mutual information between the assistant situation and the
patient's primary reaction, minus its permutation baseline, with a case-bootstrap CI.

Same labels and functions as analyze_labels.py. Reactions that end the conversation are excluded (they never occur
in the original conversations), so the value matches the JS column of the same table.

Usage (from the repository root):
    python code/experiments/adaptivity/mi_nonend.py results/adaptivity/pairs.jsonl \
        results/adaptivity/labels.jsonl results/adaptivity/mi_nonend.md
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_labels as A  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pairs')
    ap.add_argument('labels')
    ap.add_argument('out')
    ap.add_argument('--order', nargs='+', default=A.SIM_ORDER, help='simulator names, in report order')
    args = ap.parse_args()
    rows = A.load(args.pairs, args.labels)
    out = ['| simulator | n (non-END) | raw normalized MI | permutation baseline | MI - baseline [95% CI] |',
           '|---|---|---|---|---|']
    for s in args.order:
        rs = [r for r in rows if r['sim'] == s and r['react'] != 'END']
        if not rs:
            continue
        raw = A.mi(rs)[1]
        base = A.perm_null(rs)[0]
        by = {}
        for r in rs:
            by.setdefault(r['id'], []).append(r)
        ids = list(by)
        rng = random.Random(0)
        vals = []
        for _ in range(300):
            smp = [x for _ in ids for x in by[ids[rng.randrange(len(ids))]]]
            vals.append(A.mi(smp)[1] - base)
        vals.sort()
        out.append(f'| {s} | {len(rs)} | {raw:.3f} | {base:.3f} | {raw - base:.3f} [{vals[7]:.3f}, {vals[292]:.3f}] |')
    Path(args.out).write_text('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
