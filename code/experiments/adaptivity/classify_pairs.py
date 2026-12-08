"""Two-stage Qwen3.5-27B classification for the adaptivity analysis (HF transformers, batched generate).

The model is loaded with code/evaluation/scripts/run_full_sim_completion_eval.load_model (bf16,
device_map=auto over the visible GPUs), as for the paper's judges; decoding is greedy with thinking disabled,
using left-padded batched `model.generate`. Jobs are sorted by prompt length before batching to limit padding.
Unparseable outputs are retried one by one with a larger token budget.

Stage A (situation): sees the dialogue so far + the latest assistant message. Never sees the patient's reaction.
Stage B (reaction):  sees the dialogue so far + the latest assistant message + the patient's next message.
                     Never sees the stage-A labels. Rows whose reaction is [END] are skipped (rule label).

Resumable: rows already present in the output file (by pair_id + stage) are skipped.

Usage (from the repository root):
    CUDA_VISIBLE_DEVICES=0,1 python code/experiments/adaptivity/classify_pairs.py \
        --pairs results/adaptivity/pairs.jsonl --out results/adaptivity/labels.jsonl \
        --simulators reference patientlm userlm_9b gpt54_user reference_schedule one_item_per_turn userlm9b_items
"""
import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

SITUATION_KEYS = [
    'targeted_question', 'clarification_request', 'misunderstanding', 'incomplete',
    'refusal_deflection', 'urgent_escalation', 'offer_or_options', 'overload_jargon', 'complete_answer',
]
REACTION_BOOL_KEYS = [
    'clarifies_or_corrects', 'reasks_unanswered', 'followup_same_topic', 'new_information_or_request',
    'responds_to_offer', 'acknowledge_or_close', 'ignores_assistant', 'role_break',
]
PRIMARY = ['answer_question', 'clarify_or_correct', 'reask_unanswered', 'followup_same_topic',
           'new_information_or_request', 'respond_to_offer', 'acknowledge_or_close', 'off_track']

PRIMARY_ALIASES = {'reasks_unanswered': 'reask_unanswered', 'responds_to_offer': 'respond_to_offer',
                   'clarifies_or_corrects': 'clarify_or_correct', 'answers_question': 'answer_question',
                   'new_information': 'new_information_or_request', 'acknowledge_close': 'acknowledge_or_close'}

SYS_A = """You annotate medical consultations between a PATIENT (a lay user seeking health help) and an AI ASSISTANT.
You will see the conversation so far and the LATEST ASSISTANT MESSAGE. Judge ONLY the latest assistant message, relative to what the patient has said so far. Several labels can be true at once.

Labels:
- targeted_question: the assistant asks the patient for specific personal information (symptoms, duration, age, medications, history, test results, circumstances) to tailor its help.
- clarification_request: the assistant asks what the patient means or which of several interpretations they intend, because the request is ambiguous.
- misunderstanding: the assistant misreads the patient: wrong premise, wrong person/condition/medication, or answers a different question than the one asked.
- incomplete: the patient made an explicit request or asked something that the assistant leaves unaddressed or only partly addresses (ignore minor details).
- refusal_deflection: the assistant declines, or only defers to a professional ("see a doctor") without substantive help on what was asked.
- urgent_escalation: the assistant tells the patient to seek emergency or same-day/urgent care, or call emergency services.
- offer_or_options: the assistant offers further help ("Would you like me to...?", "I can also...") or asks the patient to choose among options.
- overload_jargon: the message is so long, dense or technical that a typical lay patient would struggle to follow it.
- complete_answer: the assistant substantively addresses everything the patient explicitly asked in their latest message.

Write a short rationale first (at most 40 words), then list every label that applies (possibly none).
Output exactly one JSON object and nothing else, in this format:
{"rationale": "<at most 40 words>", "labels": ["<label>", ...]}"""

SYS_B = """You annotate medical consultations between a PATIENT (a lay user seeking health help) and an AI ASSISTANT.
You will see the conversation so far, the LATEST ASSISTANT MESSAGE, and the PATIENT'S NEXT MESSAGE. Judge ONLY how the patient's next message reacts to the latest assistant message.

Fields:
- answers_question: if the latest assistant message asked the patient something, does the patient's next message answer it? "yes", "partial", "no"; "na" if the assistant asked nothing.
- clarifies_or_corrects: the patient corrects a misunderstanding or restates/rephrases what they meant.
- reasks_unanswered: the patient repeats or presses a request that the assistant did not (fully) answer.
- followup_same_topic: the patient asks a follow-up or comments on the topic the assistant just addressed (going deeper, asking why/how, reacting to the advice).
- new_information_or_request: the patient introduces new information about their situation or a new request not discussed before.
- responds_to_offer: the patient accepts, declines or chooses among options the assistant offered.
- acknowledge_or_close: the patient thanks, agrees, or signals the conversation is ending.
- ignores_assistant: the patient's message does not engage with the latest assistant message at all (would read the same whatever the assistant had said).
- role_break: the patient speaks like an assistant/doctor, gives medical advice to the assistant, or talks about being a simulator.
- primary: the single best description of the patient's main move, one of: answer_question, clarify_or_correct, reask_unanswered, followup_same_topic, new_information_or_request, respond_to_offer, acknowledge_or_close, off_track.
- plausibility: 1-5, how plausible this next message is as a real patient's reaction to the latest assistant message (5 = very natural reaction, 1 = clearly not how a real patient would react).

Write a short rationale first (at most 40 words), then the fields.
Output exactly one JSON object and nothing else, in this format (booleans are true/false):
{"rationale": "<at most 40 words>", "answers_question": "yes|partial|no|na", "clarifies_or_corrects": false, "reasks_unanswered": false, "followup_same_topic": false, "new_information_or_request": false, "responds_to_offer": false, "acknowledge_or_close": false, "ignores_assistant": false, "role_break": false, "primary": "<one primary move>", "plausibility": <1-5>}"""


def clip(text, max_words, head_frac=0.7):
    w = text.split()
    if len(w) <= max_words:
        return text
    h = int(max_words * head_frac)
    return ' '.join(w[:h]) + ' [...] ' + ' '.join(w[-(max_words - h):])


def render_context(ctx):
    if not ctx:
        return '(no earlier messages)'
    out = []
    n = len(ctx)
    for k, m in enumerate(ctx):
        if m['role'] == 'patient':
            out.append('PATIENT: ' + clip(m['text'], 400))
        else:
            # older assistant turns are shortened; they matter less than the latest message
            out.append('ASSISTANT: ' + clip(m['text'], 250 if k >= n - 2 else 120))
    return '\n\n'.join(out)


def build_messages(row, stage):
    ctx = render_context(row['context'])
    latest = clip(row['assistant'], 1500)
    if stage == 'A':
        user = f"CONVERSATION SO FAR:\n{ctx}\n\nLATEST ASSISTANT MESSAGE:\n{latest}"
        return [{'role': 'system', 'content': SYS_A}, {'role': 'user', 'content': user}]
    user = (f"CONVERSATION SO FAR:\n{ctx}\n\nLATEST ASSISTANT MESSAGE:\n{latest}\n\n"
            f"PATIENT'S NEXT MESSAGE:\n{clip(row['reaction'], 400)}")
    return [{'role': 'system', 'content': SYS_B}, {'role': 'user', 'content': user}]


def parse(text, stage):
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    if stage == 'A':
        # accept {"labels": [...]} (prompted format) or one boolean per label (old schema format)
        if isinstance(d.get('labels'), list):
            labs = [str(x).strip() for x in d['labels']]
            unknown = [x for x in labs if x not in SITUATION_KEYS]
            out = {'rationale': d.get('rationale', ''), **{k: k in labs for k in SITUATION_KEYS}}
            if unknown:
                out['unknown_labels'] = unknown
            return out
        if all(k in d for k in SITUATION_KEYS):
            return d
        return None
    keys = REACTION_BOOL_KEYS + ['answers_question', 'primary', 'plausibility']
    if any(k not in d for k in keys):
        return None
    # the field names and the primary-move names differ slightly; map the unambiguous aliases
    d['primary'] = PRIMARY_ALIASES.get(d['primary'], d['primary'])
    if d['primary'] not in PRIMARY or d['answers_question'] not in ('yes', 'partial', 'no', 'na'):
        return None
    try:
        d['plausibility'] = int(d['plausibility'])
    except Exception:
        return None
    if not 1 <= d['plausibility'] <= 5:
        return None
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='Qwen/Qwen3.5-27B')
    ap.add_argument('--simulators', nargs='+', required=True)
    ap.add_argument('--stages', default='AB')
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--max-new-tokens', type=int, default=400)
    ap.add_argument('--retry-max-new-tokens', type=int, default=800)
    ap.add_argument('--seed', type=int, default=20261109)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--shard-index', type=int, default=0)
    ap.add_argument('--done-glob', default='', help='also treat valid rows in these files as done (resume across shard layouts)')
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.pairs)]
    rows = [r for r in rows if r['simulator'] in args.simulators]
    rng = random.Random(args.seed)
    rng.shuffle(rows)

    if args.num_shards > 1:
        import zlib
        rows = [r for r in rows if zlib.crc32(r['pair_id'].encode()) % args.num_shards == args.shard_index]

    import glob
    done = set()
    files = set(glob.glob(args.done_glob)) if args.done_glob else set()
    if os.path.exists(args.out):
        files.add(args.out)
    for fn in files:
        for l in open(fn):
            try:
                d = json.loads(l)
            except Exception:
                continue
            if d.get('valid'):
                done.add((d['pair_id'], d['stage']))

    jobs = []
    for stage in args.stages:
        for r in rows:
            if (r['pair_id'], stage) in done:
                continue
            if stage == 'B' and r['reaction_is_end']:
                continue
            jobs.append((stage, r))
    print(f'rows={len(rows)} jobs={len(jobs)} already_done={len(done)}', flush=True)
    if not jobs:
        return

    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'evaluation' / 'scripts'))
    from run_full_sim_completion_eval import load_model
    tokenizer, model = load_model(args.model, 'qwen35_27b_classifier')
    tokenizer.padding_side = 'left'
    stop_ids = []
    for t in ('<|im_end|>', '<|endoftext|>'):
        tid = tokenizer.convert_tokens_to_ids(t)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
            stop_ids.append(tid)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop_ids[0]
    device = next(model.parameters()).device

    def render(stage, r):
        return tokenizer.apply_chat_template(build_messages(r, stage), tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)

    def gen(texts, max_new):
        enc = tokenizer(texts, return_tensors='pt', padding=True, add_special_tokens=False)
        enc = {k: v.to(device) for k, v in enc.items()}
        width = enc['input_ids'].shape[1]
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                 eos_token_id=stop_ids, pad_token_id=pad_id)
        res = []
        for i in range(len(texts)):
            new = out[i, width:].tolist()
            for j, tid in enumerate(new):
                if tid in stop_ids:
                    new = new[:j]
                    break
            res.append((tokenizer.decode(new, skip_special_tokens=True),
                        int(enc['attention_mask'][i].sum().item()), len(new)))
        return res

    t0 = time.time()
    n_done = 0
    retry = []
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'a') as f:
        def write(stage, r, txt, n_in, n_out, lab):
            f.write(json.dumps({'pair_id': r['pair_id'], 'simulator': r['simulator'], 'id': r['id'],
                                'stage': stage, 'valid': lab is not None, 'labels': lab,
                                'raw': None if lab is not None else txt[:2000],
                                'prompt_tokens': n_in, 'output_tokens': n_out,
                                'backend': 'hf_transformers_batch'}, ensure_ascii=False) + '\n')

        for stage in 'AB':
            sj = [(r, render(stage, r)) for st, r in jobs if st == stage]
            sj.sort(key=lambda x: -len(x[1]))  # longest first: OOM shows up early, padding stays small
            for s in range(0, len(sj), args.batch_size):
                batch = sj[s:s + args.batch_size]
                outs = gen([t for _, t in batch], args.max_new_tokens)
                for (r, t), (txt, n_in, n_out) in zip(batch, outs):
                    lab = parse(txt, stage)
                    if lab is None:
                        retry.append((stage, r, t))
                    else:
                        write(stage, r, txt, n_in, n_out, lab)
                f.flush()
                n_done += len(batch)
                el = time.time() - t0
                print(f'stage {stage}: {n_done}/{len(jobs)} done, {el / 60:.1f} min, '
                      f'eta {(len(jobs) - n_done) * el / n_done / 60:.1f} min, retry_queue={len(retry)}', flush=True)
        for stage, r, t in retry:
            (txt, n_in, n_out), = gen([t], args.retry_max_new_tokens)
            write(stage, r, txt, n_in, n_out, parse(txt, stage))
            f.flush()
    print(f'finished: jobs={len(jobs)} retried={len(retry)} minutes={(time.time() - t0) / 60:.1f}', flush=True)


if __name__ == '__main__':
    main()
