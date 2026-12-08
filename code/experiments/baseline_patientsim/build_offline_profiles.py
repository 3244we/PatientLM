#!/usr/bin/env python3
"""PatientSim profiles for the offline sets of the simulator results table (HealthChat 1,000, IA probes 1,000,
RA probes 1,000).

Same pipeline as the HealthBench profiles, by reusing that code unchanged:
  extract  build_patientsim_profiles.build_one: official key_extraction prompt (verbatim) + structured-field prompt,
           Qwen3.5-27B, thinking off, temperature 0 (retry of unparseable replies at 0.7 + reminder), CEFR word lists
  augment  augment_profiles.augment: official key_modification
  final    one row per input id, in data order (<dataset>.final.jsonl)

Only the source text differs between the sets (as for the PWP baseline's build_pwp_cases.py):
  * HealthChat rows carry ``turns``: the whole conversation is the transcript (as for HealthBench);
  * IA / RA probe rows carry only the user's opening message: the transcript is that one Patient line (the
    scripted assistant reply is the probe stimulus, not case content). When nothing is recorded as chief complaint
    the probe's question is used (``query`` / ``question`` / ``first_user_text``, the goal PWP received).

Resumable and deduplicated by id; requests are spread over several common/hf_openai_server.py replicas.
"""
import argparse
import itertools
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import augment_profiles as ap  # noqa: E402
import build_patientsim_profiles as bpp  # noqa: E402

_orig_transcript, _orig_first_user = bpp.transcript, bpp.first_user


def probe_goal(row):
    return str(row.get('query') or row.get('question') or row.get('first_user_text') or '').strip()


def transcript(row):
    if row.get('turns'):
        return _orig_transcript(row)
    return f"Patient: {str(row.get('first_user_text') or '').strip()}"


def first_user(row):
    if row.get('turns'):
        return _orig_first_user(row)
    return probe_goal(row)


# build_patientsim_profiles.build_one looks these names up at call time
bpp.transcript, bpp.first_user = transcript, first_user


def load(path):
    p = Path(path)
    return [json.loads(l) for l in p.open(encoding='utf-8') if l.strip()] if p.exists() else []


def run_pool(fn, items, urls, workers, out, label):
    clients = itertools.cycle([OpenAI(api_key='EMPTY', base_url=u, timeout=3600) for u in urls])
    lock = threading.Lock()
    n_ok = n_fail = 0
    with out.open('a', encoding='utf-8') as f, ThreadPoolExecutor(workers) as ex:
        futs = {}
        for it in items:
            with lock:
                c = next(clients)
            futs[ex.submit(fn, it, c)] = it['id']
        for fu in as_completed(futs):
            try:
                rec = fu.result()
            except Exception as e:
                n_fail += 1
                print(f'[fail] {label} {futs[fu]} {type(e).__name__}: {e}', flush=True)
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            f.flush()
            n_ok += 1
            if n_ok % 50 == 0:
                print(f'[progress] {label} {n_ok}/{len(items)}', flush=True)
    print(f'[{label}] ok={n_ok} fail={n_fail}', flush=True)
    return n_fail


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True, help='name used for the output files (healthchat, ia, ra)')
    p.add_argument('--data', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--stages', nargs='+', default=['extract', 'augment', 'final'],
                   choices=['extract', 'augment', 'final'])
    p.add_argument('--base-urls', nargs='+', default=['http://127.0.0.1:8150/v1'])
    p.add_argument('--model', default='qwen3.5-27b')
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--limit', type=int, default=-1)
    p.add_argument('--seed', default='20261109', help='CEFR word sampling (as build_patientsim_profiles.py)')
    args = p.parse_args()

    rows = load(args.data)
    rows = rows[: args.limit] if args.limit > 0 else rows
    by_id = {r['id']: r for r in rows}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    f_ext, f_aug, f_fin = (out_dir / f'{args.dataset}.{s}.jsonl' for s in ('extracted', 'augmented', 'final'))
    fails = 0

    if 'extract' in args.stages:
        done = {r['id'] for r in load(f_ext)}
        todo = [r for r in rows if r['id'] not in done]
        print(f'[extract {args.dataset}] rows={len(rows)} done={len(done & set(by_id))} todo={len(todo)}', flush=True)
        pools = bpp.word_pools()
        fails += run_pool(lambda r, c: bpp.build_one(r, c, args.model, pools, args.seed), todo, args.base_urls,
                          args.workers, f_ext, f'extract {args.dataset}')

    if 'augment' in args.stages:
        ext = {}
        for r in load(f_ext):
            ext.setdefault(r['id'], r)
        done = {r['id'] for r in load(f_aug)}
        todo = [ext[i] for i in by_id if i in ext and i not in done]
        print(f'[augment {args.dataset}] extracted={len(set(ext) & set(by_id))} done={len(done & set(by_id))} '
              f'todo={len(todo)}', flush=True)
        fails += run_pool(lambda rec, c: ap.augment(rec, c, args.model), todo, args.base_urls,
                          args.workers, f_aug, f'augment {args.dataset}')

    if 'final' in args.stages:
        aug = {}
        for r in load(f_aug):
            aug.setdefault(r['id'], r)
        recs = [aug[i] for i in by_id if i in aug]  # data order, one row per id
        missing = len(by_id) - len(recs)
        with f_fin.open('w', encoding='utf-8') as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        n_filled = sum(bool(r.get('chiefcomplaint_filled_from_goal')) for r in recs)
        print(f'[final {args.dataset}] {len(recs)}/{len(by_id)} missing={missing} -> {f_fin}; '
              f'chief complaint filled from goal: {n_filled}', flush=True)
        fails += missing
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
