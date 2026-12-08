#!/usr/bin/env python3
"""DCS (semantic-node success) judge with Muse-Glimmer-30B as the judge model.

Judge-robustness check: swap the Qwen3.6-27B DCS judge for a model from another
family. The judging protocol is imported unchanged from
``judge_final_dialogue_success.py`` (same node policy, prompt text, score parser,
and summary). Only model loading and generation differ:

* Muse Glimmer is a reasoning model whose chat template defaults to
  ``Reasoning strength: high``. We pass ``reasoning_strength=low`` (closest to the
  Qwen judge, which ran with thinking disabled) and parse the score only from the
  final ``assistant to=user`` message; the reasoning channel is stored separately.
* Decoding stays greedy, as in the paper protocol.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation" / "scripts"))
from judge_final_dialogue_success import (  # noqa: E402
    build_prompt,
    cleanup_cuda_memory,
    is_cuda_oom,
    load_prompt_map,
    parse_score,
    semantic_nodes,
    summarize,
)
from run_full_sim_completion_eval import load_jsonl, write_json  # noqa: E402

MUSE = "meta-models/Muse-Glimmer-30B"

SYSTEM_PROMPT = "You are an impartial evaluator of semantic-node completion in task-oriented dialogues."
END_MARKERS = ("<|eot|>", "<|eom|>", "<|end_of_text|>", "<|start|>")


def load_muse(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
    ).eval()
    return tokenizer, model


def stop_token_ids(tokenizer) -> list[int]:
    ids = []
    for tok in ("<|eot|>", "<|end_of_text|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id and tid not in ids:
            ids.append(tid)
    return ids


def split_channels(raw: str) -> tuple[str, str, bool]:
    """Return (final user-channel text, reasoning text, has_final)."""
    def cut(segment: str) -> str:
        positions = [segment.find(m) for m in END_MARKERS if segment.find(m) >= 0]
        return (segment[: min(positions)] if positions else segment).strip()

    reasoning = "\n".join(cut(m) for m in re.split(r"to=self<\|message\|>", raw)[1:])
    finals = re.split(r"to=user<\|message\|>", raw)
    if len(finals) > 1:
        return cut(finals[-1]), reasoning, True
    if "to=self" not in raw and "<|message|>" in raw:
        # No explicit recipient on the final message.
        return cut(raw.split("<|message|>")[-1]), reasoning, True
    return "", reasoning, False


def generate(model, tokenizer, messages, reasoning_strength: str, max_new_tokens: int, stop_ids):
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        reasoning_strength=reasoning_strength,
        return_tensors="pt",
        return_dict=True,
    )
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in encoded.items()}
    input_len = inputs["input_ids"].shape[1]
    start = time.time()
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=stop_ids,
            pad_token_id=tokenizer.pad_token_id or stop_ids[0],
        )[0]
    latency = time.time() - start
    new_tokens = output[input_len:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=False)
    return raw, input_len, int(new_tokens.shape[0]), latency


def generate_batch(model, tokenizer, batch_messages, reasoning_strength: str, max_new_tokens: int, stop_ids):
    """Left-padded greedy batch generation; returns [(raw, input_len, output_len)], latency."""
    texts = [
        tokenizer.apply_chat_template(
            m, tokenize=False, add_generation_prompt=True, reasoning_strength=reasoning_strength
        )
        for m in batch_messages
    ]
    tokenizer.padding_side = "left"
    enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}
    width = enc["input_ids"].shape[1]
    start = time.time()
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=stop_ids,
            pad_token_id=tokenizer.pad_token_id or stop_ids[0],
        )
    latency = time.time() - start
    results = []
    for i in range(len(texts)):
        new = out[i, width:].tolist()
        n_out = len(new)
        for j, tid in enumerate(new):
            if tid in stop_ids:
                n_out = j + 1
                break
        raw = tokenizer.decode(new[:n_out], skip_special_tokens=False)
        results.append((raw, int(enc["attention_mask"][i].sum().item()), n_out))
    return results, latency


def judge_record(node, raw, input_tokens, output_tokens, latency):
    final, reasoning, has_final = split_channels(raw)
    if has_final:
        score, rationale, valid_json, recovered = parse_score(final)
    else:
        score, rationale, valid_json, recovered = None, "", False, False
    return {
        **node,
        "score": score,
        "rationale": rationale,
        "valid_json": valid_json,
        "json_recovered": recovered,
        "has_final_channel": has_final,
        "raw_response": final,
        "reasoning": reasoning,
        "raw_full": raw,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_sec": latency,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", default=None)
    parser.add_argument("--prompt-data", action="append", default=[])
    parser.add_argument("--node-policy", choices=("all-nonterminal", "pop-only"), default="pop-only")
    parser.add_argument("--judge-model", default=MUSE, help="Hugging Face id or local directory")
    parser.add_argument("--reasoning-strength", default="low", choices=("low", "medium", "high", "xhigh"))
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=16, help="Prompts per generate() call (left-padded greedy).")
    parser.add_argument("--oom-output", default="")
    parser.add_argument("--invalid-pending-output", default="")
    args = parser.parse_args()

    prompt_map = load_prompt_map(args.prompt_data)
    rows = load_jsonl(Path(args.input))
    if args.limit > 0:
        rows = rows[: args.limit]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {str(r["id"]) for r in load_jsonl(out_path)}
    oom_path = Path(args.oom_output) if args.oom_output else None
    pending_path = Path(args.invalid_pending_output or out_path.with_name(f"invalid_pending_{out_path.name}"))
    pending_path.parent.mkdir(parents=True, exist_ok=True)
    pending_done = {str(r["id"]) for r in load_jsonl(pending_path)}
    summary_path = Path(args.summary_output) if args.summary_output else out_path.with_suffix(".summary.json")

    tokenizer, model = load_muse(args.judge_model)
    stop_ids = stop_token_ids(tokenizer)
    print(f"judge={args.judge_model} reasoning={args.reasoning_strength} stop_ids={stop_ids}", flush=True)

    with out_path.open("a", encoding="utf-8") as f, pending_path.open("a", encoding="utf-8") as pending_f, (
        oom_path.open("a", encoding="utf-8") if oom_path else open("/dev/null", "w", encoding="utf-8")
    ) as oom_f:
        todo = [(i, row) for i, row in enumerate(rows, start=1) if str(row["id"]) not in done]
        bs = max(1, args.batch_size)
        for c in range(0, len(todo), bs):
            chunk = todo[c : c + bs]
            items = []  # (chunk_pos, node, messages)
            for pos, (_, row) in enumerate(chunk):
                prompt_row = prompt_map.get(str(row["id"]), {})
                for node in semantic_nodes(prompt_row, args.node_policy):
                    items.append((pos, node, [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": build_prompt(row, prompt_row, node)},
                    ]))
            per_row = [[] for _ in chunk]
            failed = False
            try:
                for b in range(0, len(items), bs):
                    batch = items[b : b + bs]
                    results, latency = generate_batch(
                        model, tokenizer, [m for _, _, m in batch],
                        args.reasoning_strength, args.max_new_tokens, stop_ids,
                    )
                    for (pos, node, _), (raw, n_in, n_out) in zip(batch, results):
                        per_row[pos].append(judge_record(node, raw, n_in, n_out, latency / len(batch)))
            except Exception as exc:
                if oom_path and is_cuda_oom(exc):
                    cleanup_cuda_memory()
                    for i, row in chunk:
                        oom_f.write(json.dumps({**row, "deferred_reason": "cuda_oom", "deferred_error": str(exc)}, ensure_ascii=False) + "\n")
                        print(f"[{i}/{len(rows)}] id={row['id']} deferred=cuda_oom", flush=True)
                    oom_f.flush()
                    failed = True
                else:
                    raise
            if failed:
                continue
            for (i, row), node_judgments in zip(chunk, per_row):
                row_id = str(row["id"])
                finalize_row(f, pending_f, done, pending_done, args, rows, i, row, row_id, node_judgments)

    summary = summarize(load_jsonl(out_path))
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def finalize_row(f, pending_f, done, pending_done, args, rows, i, row, row_id, node_judgments):
    invalid = [n for n in node_judgments if n.get("valid_json") is not True]
    if invalid:
        if row_id not in pending_done:
            pending_f.write(json.dumps({
                **row,
                "deferred_reason": "invalid_judge_json",
                "invalid_node_count": len(invalid),
                "node_judgments": node_judgments,
            }, ensure_ascii=False) + "\n")
            pending_f.flush()
            pending_done.add(row_id)
        print(f"[{i}/{len(rows)}] id={row_id} deferred=invalid_judge_json invalid_nodes={len(invalid)}/{len(node_judgments)}", flush=True)
        return
    scores = [n["score"] for n in node_judgments if n.get("score") is not None]
    dialogue_score = sum(scores) / len(scores) if scores else 0.0
    f.write(json.dumps({
        "id": row_id,
        "metric": "final_dialogue_semantic_node_success",
        "judge": "muse_glimmer_30b",
        "reasoning_strength": args.reasoning_strength,
        "batch_size": args.batch_size,
        "dialogue_score": dialogue_score,
        "node_judgments": node_judgments,
        "n_nodes": len(node_judgments),
        "stop_reason": row.get("stop_reason"),
        "source_input": args.input,
    }, ensure_ascii=False) + "\n")
    f.flush()
    done.add(row_id)
    print(f"[{i}/{len(rows)}] id={row_id} nodes={len(node_judgments)} score={dialogue_score:.3f}", flush=True)


if __name__ == "__main__":
    main()
