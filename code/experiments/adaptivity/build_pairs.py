"""Build (context, assistant turn, next patient reaction) pairs for the adaptivity analysis.

One row per assistant turn that is followed by a patient decision:
  - next patient utterance (possibly followed by the patient ending the dialogue), or
  - the patient ending the dialogue without speaking ([END]).
Assistant turns cut off by max_turns are dropped (no patient decision observed).

Reference rows come from the original HealthBench conversations (assistant_text[i] -> user_text[i+1]).
The final reference user request is unanswered, so reference rows never contain [END].

Usage (from the repository root; simulator names are free labels used by the later scripts):
    python code/experiments/adaptivity/build_pairs.py --out results/adaptivity/pairs.jsonl \
        --reference data/evaluation/healthbench_sample.jsonl \
        --sim patientlm=<trajectory.jsonl> --sim userlm_9b=<...> --sim gpt54_user=<...> \
        --sim reference_schedule=<...> --sim one_item_per_turn=<...> --sim userlm9b_items=<...>
"""
import argparse
import hashlib
import json
from pathlib import Path

END = '[END]'


def text_of(x):
    if not isinstance(x, dict):
        return ''
    return (x.get('text') or '').strip()


def rows_from_traj(name, path):
    out = []
    for line in open(path):
        d = json.loads(line)
        turns = d.get('turns') or []
        # dialogue as list of (role, text, meta)
        msgs = []
        for t in turns:
            u, a = text_of(t.get('user')), text_of(t.get('assistant'))
            if u:
                msgs.append(('patient', u, {'action': t.get('action'), 'turn_index': t.get('turn_index')}))
            if a:
                msgs.append(('assistant', a, {
                    'turn_index': t.get('turn_index'),
                }))
        # controller decisions are logged on the turn that follows an assistant message
        ctrl_after = {}
        for k, t in enumerate(turns):
            c = t.get('controller') or {}
            # the reference schedule logs its pop/keep sequence as 'scheduled_action' (no live controller)
            act = t.get('action') or c.get('action') or t.get('scheduled_action')
            if k > 0 and act:
                ctrl_after[k - 1] = {
                    'action': act,
                    'last_llm_quality': c.get('last_llm_quality'),
                    'current_topic_unresolved': c.get('current_topic_unresolved'),
                }
        stop = d.get('stop_reason')
        for i, (role, txt, meta) in enumerate(msgs):
            if role != 'assistant':
                continue
            nxt = msgs[i + 1] if i + 1 < len(msgs) else None
            if nxt is not None:
                reaction = nxt[1]
                ends_after = (i + 2 == len(msgs)) and stop != 'max_turns'
            else:
                if stop == 'max_turns':
                    continue
                reaction, ends_after = END, True
            out.append({
                'simulator': name,
                'id': d['id'],
                'assistant_msg_index': sum(1 for r, _, _ in msgs[:i + 1] if r == 'assistant') - 1,
                'context': [{'role': r, 'text': x} for r, x, _ in msgs[:i]],
                'assistant': txt,
                'reaction': reaction,
                'reaction_is_end': reaction == END,
                'ends_after_reaction': ends_after,
                'stop_reason': stop,
                'controller_after': ctrl_after.get(meta.get('turn_index')),
            })
    return out


def rows_from_reference(ref_path):
    out = []
    for line in open(ref_path):
        d = json.loads(line)
        msgs = []
        for t in d['turns']:
            if (t.get('user_text') or '').strip():
                msgs.append(('patient', t['user_text'].strip()))
            if (t.get('assistant_text') or '').strip():
                msgs.append(('assistant', t['assistant_text'].strip()))
        for i, (role, txt) in enumerate(msgs):
            if role != 'assistant' or i + 1 >= len(msgs):
                continue
            out.append({
                'simulator': 'reference',
                'id': d['id'],
                'assistant_msg_index': sum(1 for r, _ in msgs[:i + 1] if r == 'assistant') - 1,
                'context': [{'role': r, 'text': x} for r, x in msgs[:i]],
                'assistant': txt,
                'reaction': msgs[i + 1][1],
                'reaction_is_end': False,
                'ends_after_reaction': False,
                'stop_reason': None,
                'controller_after': None,
            })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--reference', default='data/evaluation/healthbench_sample.jsonl',
                    help="original HealthBench conversations (simulator name 'reference'); '' to skip")
    ap.add_argument('--sim', action='append', default=[], help='NAME=full_sim.jsonl (repeatable)')
    args = ap.parse_args()
    sources = [('reference', args.reference)] if args.reference else []
    sources += [tuple(spec.split('=', 1)) for spec in args.sim]
    rows = []
    for name, path in sources:
        r = rows_from_reference(path) if name == 'reference' else rows_from_traj(name, path)
        print(f'{name:18s} dialogues={len({x["id"] for x in r}):5d} pairs={len(r):6d} end_reactions={sum(x["reaction_is_end"] for x in r)}')
        rows += r
    for r in rows:
        key = f"{r['simulator']}|{r['id']}|{r['assistant_msg_index']}"
        r['pair_id'] = key
        # stage-A cache key: same context + assistant text -> same situation label
        r['situation_key'] = hashlib.sha1(json.dumps([r['context'], r['assistant']]).encode()).hexdigest()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('total', len(rows))


if __name__ == '__main__':
    main()
