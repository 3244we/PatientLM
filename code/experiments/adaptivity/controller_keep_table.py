#!/usr/bin/env python3
"""Keep table of the adaptivity analysis: disclosure action (pop / keep / terminate) after each assistant situation.

Each assistant turn gets one primary situation (same priority as the MI analysis: misunderstanding > refusal >
incomplete > clarification > targeted question > offer; otherwise a complete answer without any of these cues).
Rows are normalized to 100%. The keep column for PatientLM (live controller), the reference schedule and the
one-item-per-turn rule gives the table "Share of assistant situations after which the patient stays on the current
item".

Usage (from the repository root):
    python code/experiments/adaptivity/controller_keep_table.py results/adaptivity/pairs.jsonl \
        results/adaptivity/labels.jsonl results/adaptivity/controller_keep_table.md
"""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_labels import load  # noqa: E402

SITS = [('targeted_question', 'Targeted question'), ('clarification_request', 'Clarification request'),
        ('misunderstanding', 'Misunderstanding'), ('incomplete', 'Incomplete answer'),
        ('refusal_deflection', 'Refusal or deflection'), ('offer_or_options', 'Offer of options'),
        ('control', 'Complete answer (no other cue)')]
CTRL = [('patientlm', 'PatientLM controller'), ('reference_schedule', 'Reference schedule'),
        ('one_item_per_turn', 'One item per turn')]
ACTS = ['pop', 'keep', 'terminate']


def matrix(rows, sim):
    cnt = defaultdict(Counter)
    for r in rows:
        if r['sim'] != sim or r['sit'] == 'other':
            continue
        act = (r['ctrl'] or {}).get('action') if isinstance(r['ctrl'], dict) else None
        if act is not None:
            cnt[r['sit']][act] += 1
    M, N = [], []
    for s, _ in SITS:
        n = sum(cnt[s][a] for a in ACTS)
        N.append(n)
        M.append([100 * cnt[s][a] / n if n else float('nan') for a in ACTS])
    return M, N


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pairs')
    ap.add_argument('labels')
    ap.add_argument('out')
    ap.add_argument('--sim', action='append', default=[],
                    help='NAME=LABEL of a simulator with logged disclosure actions (default: the three in CTRL)')
    args = ap.parse_args()
    ctrl = [tuple(s.split('=', 1)) for s in args.sim] or CTRL
    rows = load(args.pairs, args.labels)
    md = ['# Disclosure action given the assistant situation (row %)', '',
          'Situation = single primary label (priority: misunderstanding > refusal > incomplete > clarification > '
          'targeted question > offer; else complete answer). Rows sum to 100%.', '']
    for sim, name in ctrl:
        M, N = matrix(rows, sim)
        md += [f'## {name}', '', '| situation (n) | pop | keep | terminate |', '|---|---|---|---|']
        md += [f'| {s[1]} ({n}) | ' + ' | '.join(f'{v:.1f}' if v == v else '-' for v in m) + ' |'
               for s, n, m in zip(SITS, N, M)] + ['']
    Path(args.out).write_text('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
