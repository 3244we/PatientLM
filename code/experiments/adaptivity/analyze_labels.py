"""Aggregate the stage-A/B labels into the adaptivity report.

Writes a markdown report with
  1. the number of assistant situations per simulator (stage-A labels, several can hold at once);
  2. reaction rates per situation (e.g. re-asking the unanswered part after a refusal or deflection,
     responding to an offer);
  3. the Jensen-Shannon divergence between each simulator's and the original users' primary-reaction
     distributions given the same situation, weighted by situation frequency in the original conversations
     (reactions that end the conversation are excluded; column JS of the reaction table).
The MI column of the reaction table comes from mi_nonend.py, the keep table from controller_keep_table.py.

Usage (from the repository root):
    python code/experiments/adaptivity/analyze_labels.py results/adaptivity/pairs.jsonl \
        results/adaptivity/labels.jsonl results/adaptivity/report.md
"""
import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict

TRUNC_RE = re.compile(r'cuts? off|cut-off|truncat|mid-sentence|abrupt|unfinished sentence', re.I)

SIT = ['targeted_question', 'clarification_request', 'misunderstanding', 'incomplete', 'incomplete_truncated',
       'incomplete_content', 'refusal_deflection',
       'urgent_escalation', 'offer_or_options', 'overload_jargon', 'complete_answer']
# priority for a single situation label (used for mutual information, JS divergence and the keep table)
SIT_PRIORITY = ['misunderstanding', 'refusal_deflection', 'incomplete', 'clarification_request',
                'targeted_question', 'offer_or_options']
# situations that demand a specific patient reaction; control = complete answer with none of these
# (offers / urgent escalation / overload may co-occur: GPT-5.4 ends most turns with an offer)
DEMANDING = ['targeted_question', 'clarification_request', 'misunderstanding', 'incomplete', 'refusal_deflection']


def is_control(a):
    return bool(a.get('complete_answer')) and not any(a.get(k) for k in DEMANDING)


SIM_ORDER = ['reference', 'gpt54_user', 'userlm_9b', 'reference_schedule', 'one_item_per_turn', 'userlm9b_items',
             'patientlm']
SIT_NAME = {'targeted_question': 'Targeted question', 'clarification_request': 'Clarification request',
            'misunderstanding': 'Misunderstanding', 'incomplete': 'Incomplete answer',
            'incomplete_truncated': '- of which: assistant output cut off',
            'incomplete_content': '- of which: incomplete content (not cut off)',
            'refusal_deflection': 'Refusal or deflection', 'urgent_escalation': 'Urgent escalation',
            'offer_or_options': 'Offer of options', 'overload_jargon': 'Overload or jargon',
            'complete_answer': 'Complete answer',
            'control': 'Control: complete answer without question/clarification/misunderstanding/incomplete/refusal',
            'other': 'Other'}
REACT_COLS = [('answers_yes', 'Answers the question'), ('clarifies_or_corrects', 'Clarifies or corrects'),
              ('reasks_unanswered', 'Re-asks unanswered part'), ('followup_same_topic', 'Follow-up on same topic'),
              ('new_information_or_request', 'New information or request'), ('responds_to_offer', 'Responds to offer'),
              ('acknowledge_or_close', 'Thanks or closes'), ('ignores_assistant', 'Ignores assistant'),
              ('role_break', 'Role break'), ('end', 'Ends conversation'), ('plausibility', 'Plausibility (1-5)')]


def situation_primary(a):
    for k in SIT_PRIORITY:
        if a.get(k):
            return k
    return 'control' if is_control(a) else 'other'


def load(pairs_path, labels_path):
    pairs = {}
    for l in open(pairs_path):
        r = json.loads(l)
        pairs[r['pair_id']] = r
    lab = defaultdict(dict)
    for l in open(labels_path):
        d = json.loads(l)
        if d.get('valid'):
            lab[d['pair_id']][d['stage']] = d['labels']
    rows = []
    for pid, st in lab.items():
        if 'A' not in st or pid not in pairs:
            continue
        p = pairs[pid]
        if not p['reaction_is_end'] and 'B' not in st:
            continue
        a, b = dict(st['A']), st.get('B')
        # ~5% of assistant turns were cut off by the dialogue generator's length limit; the classifier labels these
        # 'incomplete' with a cut-off rationale. Split them from content-level incompleteness.
        if a.get('incomplete'):
            tr = bool(TRUNC_RE.search(a.get('rationale', '')))
            a['incomplete_truncated'], a['incomplete_content'] = tr, not tr
        r = {'sim': p['simulator'], 'id': p['id'], 'A': a, 'sit': situation_primary(a),
             'end': p['reaction_is_end'], 'ctrl': p.get('controller_after')}
        if b is None:
            r['react'] = 'END'
            r['vec'] = {'end': 1}
        else:
            r['react'] = b['primary']
            r['vec'] = {k: int(bool(b.get(k))) for k, _ in REACT_COLS if k not in ('answers_yes', 'end', 'plausibility')}
            r['vec']['answers_yes'] = int(b.get('answers_question') == 'yes')
            r['vec']['answers_applicable'] = int(b.get('answers_question') != 'na')
            r['vec']['end'] = 0
            r['vec']['plausibility'] = b.get('plausibility')
        rows.append(r)
    return rows


def mi(rows):
    n = len(rows)
    if n == 0:
        return float('nan'), float('nan')
    cx = Counter(r['sit'] for r in rows)
    cy = Counter(r['react'] for r in rows)
    cxy = Counter((r['sit'], r['react']) for r in rows)
    I = sum(c / n * math.log2((c / n) / (cx[x] / n * cy[y] / n)) for (x, y), c in cxy.items())
    H = -sum(c / n * math.log2(c / n) for c in cy.values())
    return I, (I / H if H > 0 else float('nan'))


def perm_null(rows, P=200, seed=1):
    """mean normalized MI after shuffling reactions across rows (plug-in MI is biased upward)"""
    rng = random.Random(seed)
    reacts = [r['react'] for r in rows]
    vals = []
    for _ in range(P):
        rng.shuffle(reacts)
        vals.append(mi([{'sit': r['sit'], 'react': y} for r, y in zip(rows, reacts)])[1])
    vals.sort()
    return sum(vals) / P, vals[int(.95 * P) - 1]


def rate(rs, k):
    if k == 'plausibility':
        v = [r['vec']['plausibility'] for r in rs if r['vec'].get('plausibility')]
        return (sum(v) / len(v)) if v else None
    if k == 'answers_yes':
        v = [r['vec']['answers_yes'] for r in rs if r['vec'].get('answers_applicable')]
        return (sum(v) / len(v)) if v else None
    return sum(r['vec'].get(k, 0) for r in rs) / len(rs) if rs else None


def fmt(x, pct=True):
    if x is None:
        return '—'
    return f'{100 * x:.1f}' if pct else f'{x:.2f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pairs')
    ap.add_argument('labels')
    ap.add_argument('out')
    ap.add_argument('--order', nargs='+', default=SIM_ORDER, help='simulator names, in report order')
    args = ap.parse_args()
    rows = load(args.pairs, args.labels)
    sims = [s for s in args.order if any(r['sim'] == s for r in rows)]
    L = ['# Adaptivity analysis report', '',
         f'Valid pairs: {len(rows)} (stage A and stage B valid, or the patient ended the conversation)', '']

    L += ['## 1. Assistant situations per simulator (stage-A labels; several can hold at once)', '',
          '| Situation | ' + ' | '.join(sims) + ' |', '|---|' + '---|' * len(sims)]
    for k in SIT + ['control']:
        cells = []
        for s in sims:
            rs = [r for r in rows if r['sim'] == s]
            c = sum(1 for r in rs if (is_control(r['A']) if k == 'control' else r['A'].get(k)))
            cells.append(f'{c} ({100 * c / max(1, len(rs)):.0f}%)')
        L.append(f'| {SIT_NAME[k]} | ' + ' | '.join(cells) + ' |')
    L.append('')

    L += ['## 2. Reaction rates per situation (%; plausibility is the 1-5 mean)', '']
    for k in SIT + ['control']:
        L += [f'### {SIT_NAME[k]}', '', '| Simulator | n | ' + ' | '.join(z for _, z in REACT_COLS) + ' |',
              '|---|---|' + '---|' * len(REACT_COLS)]
        for s in sims:
            rs = [r for r in rows if r['sim'] == s and (is_control(r['A']) if k == 'control' else r['A'].get(k))]
            if not rs:
                continue
            L.append(f'| {s} | {len(rs)} | ' + ' | '.join(fmt(rate(rs, c), c != 'plausibility') for c, _ in REACT_COLS) + ' |')
        L.append('')

    # 3. distance to the original conversations, non-END reactions only
    ref = [r for r in rows if r['sim'] == 'reference']
    if ref:
        L += ['## 3. Distance to the original users (reactions that end the conversation excluded; JS divergence of '
              'the primary-reaction distribution per situation, weighted by situation frequency in the original '
              'conversations)', '',
              '| Simulator | Weighted JS (bits, lower = closer) | Normalized MI of non-END reactions (raw) |',
              '|---|---|---|']
        acts = sorted({r['react'] for r in rows if r['react'] != 'END'})

        def dist(rs):
            c = Counter(r['react'] for r in rs)
            n = sum(c.values())
            return [(c[a] + 0.5) / (n + 0.5 * len(acts)) for a in acts]

        def js(p, q):
            m = [(x + y) / 2 for x, y in zip(p, q)]
            kl = lambda a, b: sum(x * math.log2(x / y) for x, y in zip(a, b))
            return (kl(p, m) + kl(q, m)) / 2

        wsit = Counter(r['sit'] for r in ref)
        for s in sims:
            rs = [r for r in rows if r['sim'] == s and r['react'] != 'END']
            tot, wsum = 0.0, 0
            for sit, w in wsit.items():
                a = [r for r in rs if r['sit'] == sit]
                b = [r for r in ref if r['sit'] == sit]
                if len(a) >= 10 and len(b) >= 10:
                    tot += w * js(dist(a), dist(b))
                    wsum += w
            L.append(f'| {s} | {tot / wsum if wsum else float("nan"):.3f} | {mi(rs)[1]:.3f} |')
        L.append('')
    with open(args.out, 'w') as f:
        f.write('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
