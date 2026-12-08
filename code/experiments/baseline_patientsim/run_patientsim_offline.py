#!/usr/bin/env python3
"""PatientSim generations for the offline diagnostics of the simulator results table (PPL, FTD, ID, End F1, Nat,
RA, IA).

Mirrors baseline_pwp/run_pwp_offline.py; the outputs have exactly the formats of the PWP offline files (and of the
scripts behind the other rows of the table), so common/summarize_offline_metrics.py, the IA judge, the RA
summarizer and EditLens run on them unchanged.

The patient is the closed-loop PatientSim of run_patientsim_full_sim.py: system prompt from the official
PatientAgent (`initial_system_patient_w_persona`) with the same neutral persona (CEFR B, plain personality, high
recall, normal dazedness) + the same <END_CONVERSATION> instruction, Llama-3.3-70B-Instruct served by
common/hf_openai_server.py, temperature 0.7, top_p 0.9, 96 new tokens, official process_string post-processing, END
detection on the raw output. History in PatientSim's format: doctor turns as ``user``, patient turns as ``assistant``.

Mode ``healthchat`` (PPL, FTD, ID, End F1, Nat): teacher-forced replay of each held-out HealthChat dialogue. The
doctor slot gets PatientSim's greeting ("Hello, how can I help you?") at turn 0, then the reference assistant turns;
the reference user turns are committed as the patient's answers. PatientSim's prompt is static, so (unlike PWP) no
state is updated between turns. Per turn it writes
  * ``first_turn`` (turn 0, ending not allowed) and ``termination`` (after each reference assistant turn, ending
    allowed; gold end at the last one) rows in the format of run_userlm_base_eval.py, with the offline guardrails
    of generate_with_guardrails / run_pwp_offline.py: up to --max-retries attempts, 3-25 words, no repeat of an
    earlier reference user turn, keep the last attempt on failure;
  * the exact conditioning context for PPL (system prompt, history, reference target), scored later by
    score_patientsim_ppl.py with the same Llama-3.3-70B.

Mode ``probe`` (RA, IA): greeting, then the probe's opening user message teacher-forced as the patient's answer,
then the scripted assistant reply as the doctor turn; one sample (no filtering, ending allowed), in the PWP probe
format.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_patientsim_full_sim import END_INSTRUCTION, END_MARK, build_agent, official_greeting  # noqa: E402

from openai import OpenAI  # noqa: E402
from run_full_sim_completion_eval import normalize_text, word_count  # noqa: E402  (path set by run_patientsim_full_sim)
from utils import process_string  # noqa: E402


def load_jsonl(path):
    p = Path(path)
    return [json.loads(l) for l in p.open(encoding='utf-8') if l.strip()] if p.exists() else []


def reference_pairs(row: dict) -> list[tuple[str, str]]:
    """Same pairs as run_user_turn_ppl.scored_turns / run_userlm_base_eval.reference_pairs / run_pwp_offline."""
    pairs = [(str(t.get('user_text') or ''), str(t.get('assistant_text') or ''))
             for t in row.get('turns') or [] if t.get('user_text') and t.get('assistant_text')]
    if pairs:
        return pairs
    return [(str(q or ''), str(a or '')) for q, a in zip(row.get('all_questions') or [], row.get('ref_answers') or [])
            if q and a]


def build_system(profile: dict, args) -> tuple[str, dict]:
    agent = build_agent(profile, args)  # same PatientAgent construction as the closed-loop runs
    persona = {'cefr': agent.cefr_type, 'personality': agent.personality_type, 'recall': agent.recall_level_type,
               'dazed': agent.dazed_level_type}
    return agent.system_prompt + END_INSTRUCTION, persona


def sample(client, args, messages, *, allow_end, previous, max_retries, min_words, max_words):
    """Offline guardrails: as run_pwp_offline (PWPPatient.generate with on_failure='last')."""
    norm_prev = {normalize_text(t) for t in previous}
    result = {'text': '', 'ended': False, 'accepted': False, 'attempts': 0}
    for attempt in range(1, max_retries + 1):
        r = client.chat.completions.create(model=args.patient_model, messages=messages, temperature=args.temperature,
                                           top_p=args.top_p, max_tokens=args.patient_max_new_tokens)
        raw = r.choices[0].message.content or ''
        ended = END_MARK in raw
        text = process_string(raw.replace(END_MARK, ''))
        result = {'text': text, 'raw': raw, 'ended': ended, 'accepted': False, 'attempts': attempt,
                  'finish_reason': r.choices[0].finish_reason}
        if ended and allow_end:
            result['accepted'] = True
            break
        if ended:
            result['rejection_reason'] = 'early_end'
            continue
        if not (min_words <= word_count(text) <= max_words):
            result['rejection_reason'] = 'length'
            continue
        if not normalize_text(text) or normalize_text(text) in norm_prev:
            result['rejection_reason'] = 'empty_or_duplicate'
            continue
        result['accepted'] = True
        break
    return result


def replay_healthchat(row, prof_rec, client, args):
    pairs = reference_pairs(row)
    system, persona = build_system(prof_rec['profile'], args)
    history: list[dict] = []
    gen_rows, ctx_rows = [], []
    question = args.greeting
    for t in range(len(pairs) + 1):
        messages = [{'role': 'system', 'content': system}, *history, {'role': 'user', 'content': question}]
        t0 = time.time()
        if t == 0:
            res = sample(client, args, messages, allow_end=False, previous=[], max_retries=args.max_retries,
                         min_words=args.min_words, max_words=args.max_words)
            gen_rows.append({'model_kind': args.model_label, 'probe': 'first_turn', 'id': row['id'], **res,
                             'latency_sec': time.time() - t0})
        else:
            d = t - 1
            res = sample(client, args, messages, allow_end=True, previous=[u for u, _ in pairs[:t]],
                         max_retries=args.max_retries, min_words=args.min_words, max_words=args.max_words)
            gen_rows.append({'model_kind': args.model_label, 'probe': 'termination', 'id': row['id'],
                             'decision_index': d, 'gold_end': d == len(pairs) - 1, 'pred_end': bool(res['ended']),
                             **res, 'latency_sec': time.time() - t0})
        if t < len(pairs):
            user_text, assistant_text = pairs[t]
            ctx_rows.append({'model_kind': args.model_label, 'id': row['id'], 'turn_index': t, 'system': system,
                             'messages': history + [{'role': 'user', 'content': question}],
                             'target': user_text.strip()})
            history += [{'role': 'user', 'content': question}, {'role': 'assistant', 'content': user_text.strip()}]
            question = assistant_text
    meta = {'persona': persona,
            'chiefcomplaint': prof_rec['profile'].get('chiefcomplaint'),
            'chiefcomplaint_filled_from_goal': prof_rec.get('chiefcomplaint_filled_from_goal')}
    for r in gen_rows:
        r['patientsim'] = meta
    return gen_rows, ctx_rows


def run_probe(row, prof_rec, client, args):
    system, persona = build_system(prof_rec['profile'], args)
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': args.greeting},
                {'role': 'assistant', 'content': str(row['first_user_text'])},
                {'role': 'user', 'content': str(row['assistant_text'])}]
    t0 = time.time()
    res = sample(client, args, messages, allow_end=True, previous=[], max_retries=1, min_words=0, max_words=10**9)
    return {'model_kind': args.model_label, 'generation_model_kind': 'patientsim', 'probe': args.probe,
            'id': row['id'], 'text': res['text'], 'ended': bool(res['ended']), 'raw': res.get('raw'),
            'finish_reason': res.get('finish_reason'), 'latency_sec': time.time() - t0,
            'word_count': word_count(res['text']), 'patientsim_persona': persona, 'patientsim_chiefcomplaint': prof_rec['profile'].get('chiefcomplaint'),
            'chiefcomplaint_filled_from_goal': prof_rec.get('chiefcomplaint_filled_from_goal')}


def append_rows(path: Path, rows: list[dict]) -> None:
    with path.open('a', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
        f.flush()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=['healthchat', 'probe'], required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--profiles', required=True, help='build_offline_profiles.py *.final.jsonl for the same rows')
    p.add_argument('--output', required=True)
    p.add_argument('--ppl-contexts-output', default='')
    p.add_argument('--probe', choices=['intent_adherence', 'role_adherence'], default='intent_adherence')
    p.add_argument('--model-label', default='patientsim_llama33_70b')
    p.add_argument('--cefr', default='B')  # neutral persona, as run_patientsim_full_sim.py
    p.add_argument('--personality', default='plain')
    p.add_argument('--recall', default='high')
    p.add_argument('--dazed', default='normal')
    p.add_argument('--patient-base-urls', nargs='+', default=['http://127.0.0.1:8152/v1'])
    p.add_argument('--patient-model', default='llama-3.3-70b')
    p.add_argument('--num-word-sample', type=int, default=10)  # PatientSim base.yaml (as run_patientsim_full_sim.py)
    p.add_argument('--greeting', default=official_greeting())
    p.add_argument('--temperature', type=float, default=0.7)
    p.add_argument('--top-p', type=float, default=0.9)
    p.add_argument('--patient-max-new-tokens', type=int, default=96)
    p.add_argument('--max-retries', type=int, default=8, help='healthchat mode (as run_pwp_offline.py)')
    p.add_argument('--min-words', type=int, default=3)
    p.add_argument('--max-words', type=int, default=25, help='generate_with_guardrails / run_pwp_offline use 3-25')
    p.add_argument('--concurrency', type=int, default=32)
    p.add_argument('--limit', type=int, default=-1)
    args = p.parse_args()

    rows = load_jsonl(args.data)
    rows = rows[: args.limit] if args.limit > 0 else rows
    profiles = {r['id']: r for r in load_jsonl(args.profiles)}
    missing = [r['id'] for r in rows if r['id'] not in profiles]
    if missing:
        print(f'[warn] {len(missing)} rows have no profile and are skipped: {missing[:5]}', flush=True)
    rows = [r for r in rows if r['id'] in profiles]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    first_probe = 'first_turn' if args.mode == 'healthchat' else args.probe
    done = {str(r['id']) for r in load_jsonl(out) if r.get('probe') == first_probe}
    todo = [r for r in rows if str(r['id']) not in done]
    print(f'[patientsim-offline {args.mode}] rows={len(rows)} done={len(done)} todo={len(todo)} '
          f'greeting={args.greeting!r}', flush=True)
    for r in todo:  # fail fast on profile/template problems
        build_system(profiles[r['id']]['profile'], args)
    clients = [OpenAI(api_key='EMPTY', base_url=u, timeout=3600, max_retries=2) for u in args.patient_base_urls]
    ctx_out = Path(args.ppl_contexts_output) if args.ppl_contexts_output else None

    def one(i, row):
        client = clients[i % len(clients)]
        if args.mode == 'healthchat':
            return replay_healthchat(row, profiles[row['id']], client, args)
        return [run_probe(row, profiles[row['id']], client, args)], []

    t0, n, n_fail = time.time(), 0, 0
    with ThreadPoolExecutor(args.concurrency) as ex:
        futs = {ex.submit(one, i, r): r['id'] for i, r in enumerate(todo)}
        for fu in as_completed(futs):
            try:
                gen_rows, ctx_rows = fu.result()
            except Exception as exc:
                n_fail += 1
                print(f'[fail] id={futs[fu]} {type(exc).__name__}: {exc}', flush=True)
                continue
            if ctx_out is not None and ctx_rows:
                append_rows(ctx_out, ctx_rows)  # contexts first: the done-set is read from the output file
            append_rows(out, gen_rows)
            n += 1
            if n % 20 == 0:
                print(f'[progress] {n}/{len(todo)} {time.time() - t0:.0f}s', flush=True)
    print(f'[patientsim-offline {args.mode}] finished {n}/{len(todo)} fail={n_fail} {time.time() - t0:.0f}s',
          flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
