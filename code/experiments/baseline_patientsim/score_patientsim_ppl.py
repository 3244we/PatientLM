#!/usr/bin/env python3
"""Patient-turn PPL for PatientSim from the contexts recorded by ``run_patientsim_offline.py --mode healthchat``.

Mirrors baseline_pwp/score_pwp_ppl.py. One record per reference user turn of the 1,000 held-out
HealthChat dialogues (the turns run_user_turn_ppl.py scores for every other model). Conditioning:
  * system: PatientSim's system prompt (official PatientAgent, initial_system_patient_w_persona) + the
    <END_CONVERSATION> instruction, exactly as used for generation;
  * history: PatientSim format, doctor turns as ``user`` (greeting, then the reference assistant turns) and the
    reference user turns as ``assistant``;
  * Llama-3.3-70B-Instruct chat template (the patient model itself; its tokenizer differs from the Qwen rows);
  * only the reference user text is scored.
Scoring reuses run_user_turn_ppl.py's load_model (bf16, device_map=auto over the visible GPUs),
prompt_completion_span and score_span (token-weighted NLL).

Sharding: --num-shards/--shard-index split the contexts (crc32 of id); per-turn rows are appended and skipped on
resume. --summarize-only merges all per-turn files into the summary.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'evaluation' / 'scripts'))

LLAMA = 'meta-llama/Llama-3.3-70B-Instruct'


def load_contexts(paths):
    seen, ctxs = set(), []
    for path in paths:
        for line in open(path, encoding='utf-8'):
            if line.strip():
                c = json.loads(line)
                key = (str(c['id']), int(c['turn_index']))
                if key not in seen:  # a crashed case may have been re-run
                    seen.add(key)
                    ctxs.append(c)
    return ctxs


def summarize(args, ctxs):
    rows = {}
    for f in sorted(glob.glob(args.per_turn_glob)):
        for line in open(f, encoding='utf-8'):
            if line.strip():
                r = json.loads(line)
                rows[(str(r['id']), int(r['turn_index']))] = r
    want = {(str(c['id']), int(c['turn_index'])) for c in ctxs}
    ok = [rows[k] for k in want if k in rows and not rows[k].get('error')]
    nll, tok = sum(r['nll'] for r in ok), sum(r['tokens'] for r in ok)
    summary = {
        'model_kind': args.model_label, 'model_path': args.model_path,
        'turns': len(ok), 'errors': len(want) - len(ok), 'nll': nll, 'tokens': tok,
        'loss': nll / max(tok, 1), 'ppl': math.exp(nll / max(tok, 1)),
        'tokenizer': 'Llama-3.3-70B-Instruct (differs from the Qwen rows)',
        'conditioning': 'PatientSim system prompt (official PatientAgent + END instruction), PatientSim-format '
                        'history (doctor=user, patient=assistant), reference user text scored',
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--contexts', required=True, nargs='+')
    p.add_argument('--output', required=True, help='summary json')
    p.add_argument('--per-turn-output', default='', help='this shard\'s per-turn jsonl (appended, resumable)')
    p.add_argument('--per-turn-glob', default='', help='--summarize-only: all per-turn files')
    p.add_argument('--model-path', default=LLAMA)
    p.add_argument('--model-label', default='patientsim_llama33_70b')
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--summarize-only', action='store_true')
    args = p.parse_args()

    ctxs = load_contexts(args.contexts)
    print(f'contexts={len(ctxs)} cases={len({c["id"] for c in ctxs})}', flush=True)
    if args.summarize_only:
        return summarize(args, ctxs)

    from run_user_turn_ppl import load_model, prompt_completion_span, score_span  # noqa: E402
    mine = [c for c in ctxs if zlib.crc32(str(c['id']).encode()) % args.num_shards == args.shard_index]
    out = Path(args.per_turn_output)
    done = set()
    if out.exists():
        done = {(str(r['id']), int(r['turn_index'])) for r in map(json.loads, filter(str.strip, out.open()))
                if not r.get('error')}  # errored turns are retried
    todo = [c for c in mine if (str(c['id']), int(c['turn_index'])) not in done]
    print(f'shard {args.shard_index}/{args.num_shards}: {len(mine)} contexts, todo {len(todo)}', flush=True)
    tokenizer, model = load_model(args.model_path)
    total_nll, total_tokens = 0.0, 0
    with out.open('a', encoding='utf-8') as f:
        for i, c in enumerate(todo, 1):
            messages = [{'role': 'system', 'content': c['system']}, *c['messages']]
            try:
                prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                full_ids, start, end = prompt_completion_span(tokenizer, prompt_text, c['target'])
                nll, n = score_span(model, full_ids, start, end)
            except Exception as exc:
                import torch
                torch.cuda.empty_cache()
                print(f'[{i}] id={c["id"]} turn={c["turn_index"]} ERROR {type(exc).__name__}: {exc}', flush=True)
                f.write(json.dumps({'id': c['id'], 'turn_index': c['turn_index'], 'error': str(exc)[:300]}) + '\n')
                continue
            total_nll += nll
            total_tokens += n
            f.write(json.dumps({'id': c['id'], 'turn_index': c['turn_index'], 'nll': nll, 'tokens': n,
                                'prompt_tokens': start}) + '\n')
            f.flush()
            if i % 100 == 0:
                print(f'[{i}/{len(todo)}] tokens={total_tokens} ppl={math.exp(total_nll / max(total_tokens, 1)):.4f}',
                      flush=True)
    print(f'shard done: tokens={total_tokens}', flush=True)


if __name__ == '__main__':
    main()
