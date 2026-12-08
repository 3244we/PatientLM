#!/usr/bin/env python3
"""PatientSim (Kyung et al., NeurIPS 2025 D&B) as a closed-loop baseline in the simulator results table (DCS).

The patient's system prompt is built by PatientSim's own PatientAgent (third_party/PatientSim, pinned commit, source
unchanged) from the official `initial_system_patient_w_persona` template, with the profile from
build_patientsim_profiles.py + augment_profiles.py and the neutral persona (plain, CEFR B, high recall, normal
dazedness), passed explicitly through --cefr/--personality/--recall/--dazed. Backbone:
Llama-3.3-70B-Instruct (PatientSim's default), temperature 0.7 (PatientSim) and top_p 0.9 (the model's
generation_config, which vLLM applies when the request does not set it), served with HF transformers.

The interaction protocol is the one every simulator in the table uses, and the same driver logic as the PWP baseline:
the same 1,000 HealthBench cases, GPT-5.4 as the assistant (`openai_assistant_turn`, 2,048 output tokens),
at most 15 patient turns and 96 new tokens per turn, up to 8 attempts per turn (3-45 words, no exact repeat of an
earlier patient turn, no ending on the first turn, fallback to the last non-empty candidate), loop stop at
difflib similarity >= 0.85, rows in the format judge_final_dialogue_success.py reads.

Adaptations (minimal, same as PWP):
  1. PatientSim's doctor speaks first. Turn 0 answers PatientSim's own doctor greeting ("Hello, how can I help you?");
     afterwards each GPT-5.4 reply is the doctor turn. GPT-5.4 sees only the patient's messages, as for every simulator.
  2. PatientSim's patient cannot end the conversation (its doctor ends it). The system prompt gets the same
     <END_CONVERSATION> instruction as the prompted baselines and PWP.
  3. PatientSim calls the model with a fixed seed=42; a fixed seed would make the 8 attempts identical, so attempts are
     sampled without a fixed seed. The official post-processing (utils.process_string) is applied to every output.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# official PatientSim checkout (fetch_patientsim.sh); override with PATIENTSIM_DIR
PS_SRC = Path(os.environ.get('PATIENTSIM_DIR', HERE / 'third_party' / 'PatientSim')) / 'src'
EVAL_SCRIPTS = ROOT / 'code' / 'evaluation' / 'scripts'
sys.path.insert(0, str(PS_SRC))
sys.path.insert(0, str(EVAL_SCRIPTS))

from openai import OpenAI  # noqa: E402

from agent.patient_agent import PatientAgent  # noqa: E402
from utils import process_string  # noqa: E402
from run_full_sim_completion_eval import normalize_text, word_count  # noqa: E402
from run_openai_assistant_healthbench_full_sim import SharedBudget, cumulative_add, openai_assistant_turn  # noqa: E402

END_MARK = '<END_CONVERSATION>'
END_INSTRUCTION = (
    "\n\nWhen simulating the patient, if the patient's goal has already been satisfied by the "
    f"conversation, output exactly {END_MARK}. Otherwise, write only the next natural patient message."
)  # identical to the PWP baseline


def official_greeting() -> str:
    src = (PS_SRC / 'agent' / 'doctor_agent.py').read_text()
    m = re.search(r'self\.doctor_greet\s*=\s*"([^"]+)"', src)
    return m.group(1) if m else 'Hello, how can I help you?'


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]


def _norm_for_loop(text):
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', '', text.lower())).strip()


def max_similarity(text, earlier):
    t = _norm_for_loop(text)
    return max((SequenceMatcher(None, t, _norm_for_loop(e)).ratio() for e in earlier if e), default=0.0)


def build_agent(profile: dict, args) -> PatientAgent:
    return PatientAgent(
        patient_profile=dict(profile),
        backend_str='vllm-llama3.3-70b-instruct', backend_api_type='vllm',  # only resolves the model name
        prompt_dir=str(PS_SRC / 'prompts' / 'simulation'), prompt_file='initial_system_patient_w_persona',
        num_word_sample=args.num_word_sample,
        cefr_type=args.cefr, personality_type=args.personality,
        recall_level_type=args.recall, dazed_level_type=args.dazed,
    )


def sample_patient(client, args, messages, *, allow_end, previous):
    norm_prev = {normalize_text(t) for t in previous}
    result = {'text': '', 'ended': False, 'accepted': False, 'attempts': 0}
    fallback = None
    for attempt in range(1, args.max_retries + 1):
        r = client.chat.completions.create(model=args.patient_model, messages=messages, temperature=args.temperature,
                                           top_p=args.top_p, max_tokens=args.patient_max_new_tokens)
        raw = r.choices[0].message.content or ''
        ended = END_MARK in raw
        text = process_string(raw.replace(END_MARK, ''))
        result = {'text': text, 'raw': raw, 'ended': ended, 'accepted': False, 'attempts': attempt,
                  'finish_reason': r.choices[0].finish_reason}
        if ended and allow_end:
            result['accepted'] = True
            return result
        if ended:
            result['rejection_reason'] = 'early_end'
            continue
        if text and fallback is None:
            fallback = {**result, 'fallback_for_judging': True}
        if not (args.min_words <= word_count(text) <= args.max_words):
            result['rejection_reason'] = 'length'
            if text:
                fallback = {**result, 'fallback_for_judging': True}
            continue
        if not normalize_text(text) or normalize_text(text) in norm_prev:
            result['rejection_reason'] = 'empty_or_duplicate'
            if text:
                fallback = {**result, 'fallback_for_judging': True}
            continue
        result['accepted'] = True
        return result
    return fallback if fallback is not None else result


def simulate_one(row, prof_rec, *, client, oa_client, budget, args):
    agent = build_agent(prof_rec['profile'], args)
    system = agent.system_prompt + END_INSTRUCTION
    messages = [{'role': 'system', 'content': system}]
    turns, history = [], []
    usage = {'input_tokens': 0, 'output_tokens': 0, 'total_tokens': 0}
    cost, stop_reason = 0.0, 'max_turns'
    doctor = args.greeting
    for turn_index in range(args.max_turns):
        messages.append({'role': 'user', 'content': doctor})
        t0 = time.time()
        user = sample_patient(client, args, messages, allow_end=turn_index > 0,
                              previous=[t['user']['text'] for t in turns])
        user['latency_sec'] = time.time() - t0
        user['patientsim_input'] = doctor
        if user['ended'] and user['accepted']:
            stop_reason = 'user_end'
            turns.append({'turn_index': turn_index, 'user': user, 'assistant': None})
            break
        sim = max_similarity(user['text'], [t['user']['text'] for t in turns])
        if args.loop_threshold > 0 and sim >= args.loop_threshold:
            stop_reason = 'loop'
            user['loop_similarity'] = sim
            turns.append({'turn_index': turn_index, 'user': user, 'assistant': None})
            break
        if not user['text']:
            stop_reason = 'empty_user'
            turns.append({'turn_index': turn_index, 'user': user, 'assistant': None})
            break
        if not budget.can_call():
            stop_reason = 'budget_reached'
            turns.append({'turn_index': turn_index, 'user': user, 'assistant': None})
            break
        messages.append({'role': 'assistant', 'content': user['text']})
        history.append({'role': 'user', 'content': user['text']})
        assistant = openai_assistant_turn(
            client=oa_client, model=args.openai_assistant_model, history=list(history),
            max_output_tokens=args.assistant_max_output_tokens, temperature=args.assistant_temperature,
            top_p=args.assistant_top_p, reasoning_effort=args.reasoning_effort, timeout=args.timeout,
            input_price=args.input_price_per_1m, cached_input_price=args.cached_input_price_per_1m,
            output_price=args.output_price_per_1m)
        cost += float(assistant.get('openai_cost_usd') or 0.0)
        cumulative_add(usage, assistant.get('openai_usage') or {})
        budget.add(float(assistant.get('openai_cost_usd') or 0.0))
        history.append({'role': 'assistant', 'content': assistant['text']})
        turns.append({'turn_index': turn_index, 'user': user, 'assistant': assistant})
        if not assistant['text']:
            stop_reason = 'empty_assistant'
            break
        doctor = assistant['text']
    return {
        'id': row['id'], 'model_label': args.model_label, 'assistant_label': args.assistant_label,
        'turns': turns, 'stop_reason': stop_reason, 'openai_usage': usage, 'openai_cost_usd': cost,
        'patientsim': {'persona': {'cefr': args.cefr, 'personality': args.personality, 'recall': args.recall,
                                   'dazed': args.dazed},
                       'chiefcomplaint': prof_rec['profile'].get('chiefcomplaint'),
                       'chiefcomplaint_filled_from_goal': prof_rec.get('chiefcomplaint_filled_from_goal'),
                       'greeting': args.greeting, 'patient_model': args.patient_model, 'system_prompt': system},
    }


def summarize(rows):
    usage = {'input_tokens': 0, 'output_tokens': 0, 'total_tokens': 0}
    stops, n_user = {}, []
    for r in rows:
        cumulative_add(usage, r.get('openai_usage') or {})
        stops[r['stop_reason']] = stops.get(r['stop_reason'], 0) + 1
        n_user.append(sum(1 for t in r['turns'] if (t.get('user') or {}).get('text')))
    n = len(rows) or 1
    return {'n_dialogues': len(rows), 'mean_user_turns': sum(n_user) / n, 'max_user_turns': max(n_user, default=None),
            'stop_reasons': dict(sorted(stops.items())), 'openai_usage': usage,
            'openai_cost_usd': sum(float(r.get('openai_cost_usd') or 0) for r in rows)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--prompts', default=str(ROOT / 'data' / 'evaluation' / 'healthbench_sample.with_base_controller_prompt.jsonl'))
    p.add_argument('--profiles', required=True, help='augment_profiles.py output')
    p.add_argument('--output', required=True)
    p.add_argument('--summary-output', required=True)
    p.add_argument('--model-label', default='patientsim_llama33_70b')
    p.add_argument('--assistant-label', default='openai_gpt54_assistant')
    p.add_argument('--patient-base-url', default='http://127.0.0.1:8132/v1')
    p.add_argument('--patient-model', default='llama-3.3-70b')
    p.add_argument('--cefr', default='B')
    p.add_argument('--personality', default='plain')
    p.add_argument('--recall', default='high')
    p.add_argument('--dazed', default='normal')
    p.add_argument('--num-word-sample', type=int, default=10)  # PatientSim base.yaml
    p.add_argument('--greeting', default=official_greeting())
    p.add_argument('--temperature', type=float, default=0.7)  # PatientSim base.yaml
    # PatientSim sends only temperature; vLLM then takes the other sampling defaults from the model's
    # generation_config.json (Llama-3.3-70B-Instruct: top_p 0.9), so the same top_p is set here explicitly.
    p.add_argument('--top-p', type=float, default=0.9)
    p.add_argument('--patient-max-new-tokens', type=int, default=96)
    p.add_argument('--max-turns', type=int, default=15)
    p.add_argument('--max-retries', type=int, default=8)
    p.add_argument('--min-words', type=int, default=3)
    p.add_argument('--max-words', type=int, default=45)
    p.add_argument('--loop-threshold', type=float, default=0.85)
    p.add_argument('--openai-assistant-model', default='gpt-5.4')
    p.add_argument('--assistant-max-output-tokens', type=int, default=2048)
    p.add_argument('--assistant-temperature', type=float, default=0.7)
    p.add_argument('--assistant-top-p', type=float, default=0.8)
    p.add_argument('--reasoning-effort', default='none')
    p.add_argument('--timeout', type=int, default=120)
    p.add_argument('--input-price-per-1m', type=float, default=2.5)
    p.add_argument('--cached-input-price-per-1m', type=float, default=0.25)
    p.add_argument('--output-price-per-1m', type=float, default=15.0)
    p.add_argument('--budget-usd', type=float, default=5.0, help='stop calling the API once the ledger reaches this')
    p.add_argument('--budget-ledger', default=str(ROOT / 'results' / 'baseline_patientsim' / 'openai_budget_ledger.json'))
    p.add_argument('--concurrency', type=int, default=16)
    p.add_argument('--limit', type=int, default=-1)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    args = p.parse_args()

    prompts = load_jsonl(args.prompts)
    profiles = {r['id']: r for r in load_jsonl(args.profiles)}
    rows = prompts[: args.limit] if args.limit > 0 else prompts
    if args.num_shards > 1:  # shard on the prompt list, independent of which profiles exist
        rows = [r for r in rows if zlib.crc32(r['id'].encode()) % args.num_shards == args.shard_index]
    missing = [r['id'] for r in rows if r['id'] not in profiles]
    if missing:
        print(f'[warn] {len(missing)} rows have no profile and are skipped', flush=True)
    rows = [r for r in rows if r['id'] in profiles]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r['id'] for r in load_jsonl(out)} if out.exists() else set()
    todo = [r for r in rows if r['id'] not in done]
    print(f'[patientsim] rows={len(rows)} done={len(done)} todo={len(todo)} greeting={args.greeting!r}', flush=True)
    for r in todo:  # fail fast on profile/template problems before any API call
        build_agent(profiles[r['id']]['profile'], args)
    if not os.environ.get('OPENAI_API_KEY'):
        sys.exit('set OPENAI_API_KEY')
    oa_client = OpenAI(api_key=os.environ['OPENAI_API_KEY'], max_retries=3)
    client = OpenAI(api_key='EMPTY', base_url=args.patient_base_url, timeout=1800)
    Path(args.budget_ledger).parent.mkdir(parents=True, exist_ok=True)
    budget = SharedBudget(args.budget_ledger, args.budget_usd)
    t0, n_ok = time.time(), 0
    with out.open('a', encoding='utf-8') as f, ThreadPoolExecutor(args.concurrency) as ex:
        futs = {ex.submit(simulate_one, r, profiles[r['id']], client=client, oa_client=oa_client, budget=budget,
                          args=args): r['id'] for r in todo}
        for fu in as_completed(futs):
            try:
                rec = fu.result()
            except Exception as exc:
                print(f'[fail] id={futs[fu]} {type(exc).__name__}: {exc}', flush=True)
                continue
            if rec['stop_reason'] == 'budget_reached':
                with out.with_suffix('.budget_cut.jsonl').open('a', encoding='utf-8') as g:
                    g.write(json.dumps(rec, ensure_ascii=False) + '\n')
                print(f"[budget] id={rec['id']} cut at spent=${budget.spent():.2f}; not written", flush=True)
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            f.flush()
            n_ok += 1
            if n_ok % 5 == 0:
                print(f'[progress] {n_ok}/{len(todo)} {time.time() - t0:.0f}s spent=${budget.spent():.2f}', flush=True)
    summary = summarize(load_jsonl(out))
    Path(args.summary_output).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
