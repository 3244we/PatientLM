#!/usr/bin/env python3
"""PatientSim's official key_modification step on top of build_patientsim_profiles.py (step 2 of 2).

key_modification (src/data_preprocessing/key_modification.py in PatientSim): its system prompt and user template
verbatim, filled from the profile exactly as the official script does (present_illness as the {positive, negative}
dict); the model fills the 'Not recorded' lifestyle fields with plausible values; keys in its answer overwrite the
profile (official `final_output` rule).

Model: Qwen3.5-27B, thinking off, temperature 0 (retries of unparseable replies: 0.7 + a reminder, as in
build_patientsim_profiles.py). Requests are spread over several common/hf_openai_server.py replicas.

The persona stays the neutral one written by build_patientsim_profiles.py (plain personality, CEFR B, high recall,
normal dazedness); the simulation scripts pass the same neutral persona to PatientSim's PatientAgent explicitly.
"""
import argparse
import ast
import itertools
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

from build_patientsim_profiles import PS, RETRY_REMINDER

MOD_SYSTEM = (PS / 'src/prompts/data_preprocessing/key_modification/initial_system.txt').read_text()
MOD_USER = (PS / 'src/prompts/data_preprocessing/key_modification/initial_user.txt').read_text()
LIFESTYLE = ['occupation', 'living_situation', 'children', 'exercise', 'tobacco', 'alcohol', 'illicit_drug',
             'sexual_history']


def chat(client, model, system, user, tries=3):
    last = ''
    for attempt in range(tries):
        u = user if attempt == 0 else user + RETRY_REMINDER
        r = client.chat.completions.create(
            model=model, temperature=0.0 if attempt == 0 else 0.7, max_tokens=1500,
            messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': u}],
            extra_body={'chat_template_kwargs': {'enable_thinking': False}})
        last = r.choices[0].message.content or ''
        m = re.search(r'\{.*\}', last, re.DOTALL)
        if not m:
            continue
        try:
            try:
                return ast.literal_eval(m.group()), last  # official key_modification parser
            except Exception:
                return json.loads(m.group()), last
        except Exception:
            continue
    raise ValueError(f'unparseable: {last[:200]!r}')


def flatten(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v))
        else:
            out[k] = v
    return out


def augment(rec, client, model):
    prof = dict(rec['profile'])
    fill = {**prof, 'present_illness': str({'positive': prof['present_illness_positive'],
                                            'negative': prof['present_illness_negative']})}
    mod, raw_mod = chat(client, model, MOD_SYSTEM, MOD_USER.format(**fill))
    mod = flatten(mod)
    changed = {}
    for k in LIFESTYLE:
        if k in mod and str(mod[k]).strip():
            v = '; '.join(map(str, mod[k])) if isinstance(mod[k], (list, tuple)) else str(mod[k]).strip()
            if v != prof[k]:
                changed[k] = [prof[k], v]
            prof[k] = v
    return {**rec, 'profile': prof, 'key_modification_changed': changed, 'raw_key_modification': raw_mod}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--profiles', required=True, help='merged output of build_patientsim_profiles.py')
    ap.add_argument('--out', required=True)
    ap.add_argument('--base-urls', nargs='+', default=['http://127.0.0.1:8131/v1'])
    ap.add_argument('--model', default='qwen3.5-27b')
    ap.add_argument('--workers', type=int, default=64)
    ap.add_argument('--limit', type=int, default=-1)
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(args.profiles) if l.strip()]
    recs = recs[: args.limit] if args.limit > 0 else recs
    out = Path(args.out)
    done = {json.loads(l)['id'] for l in open(out) if l.strip()} if out.exists() else set()
    todo = [r for r in recs if r['id'] not in done]
    print(f'profiles={len(recs)} done={len(done)} todo={len(todo)}', flush=True)
    clients = itertools.cycle([OpenAI(api_key='EMPTY', base_url=u, timeout=1800) for u in args.base_urls])
    lock = threading.Lock()
    n_ok = n_fail = 0
    with out.open('a') as f, ThreadPoolExecutor(args.workers) as ex:
        futs = {}
        for r in todo:
            with lock:
                c = next(clients)
            futs[ex.submit(augment, r, c, args.model)] = r['id']
        for fu in as_completed(futs):
            try:
                rec = fu.result()
            except Exception as e:
                n_fail += 1
                print(f'[fail] {futs[fu]} {type(e).__name__}: {e}', flush=True)
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            f.flush()
            n_ok += 1
            if n_ok % 100 == 0:
                print(f'[progress] {n_ok}/{len(todo)}', flush=True)
    print(f'ok={n_ok} fail={n_fail}', flush=True)


if __name__ == '__main__':
    main()
