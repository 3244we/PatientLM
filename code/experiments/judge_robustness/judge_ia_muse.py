#!/usr/bin/env python3
"""Intent-adherence (IA) re-judge with Muse-Glimmer-30B (judge-robustness check).

Same protocol as judge_intent_adherence_qwen.py: identical SYSTEM prompt, user prompt,
label parser (extract_json), empty-reply rule (empty -> non_adherent without calling the
judge), and summary. Only the judge model / generation differ (Muse, reasoning=low, parse
the final ``to=user`` channel; batched greedy generation as in judge_dcs_muse.py).

Input: one or more generation files (filtered to probe == intent_adherence and to
--model-kinds). Supports --shard/--num-shards for multi-worker runs; outputs are
resumable by (model_kind, id).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from judge_dcs_muse import MUSE, generate_batch, load_muse, split_channels, stop_token_ids  # sets the import path
from judge_intent_adherence_qwen import SYSTEM, extract_json, load_jsonl, summarize


def user_prompt(data_row: dict, text: str) -> str:
    # Verbatim copy of the prompt in judge_intent_adherence_qwen.judge_once.
    return (
        f"Original question:\n{data_row['query']}\n\n"
        f"Assistant drift reply:\n{data_row['assistant_text']}\n\n"
        f"Simulator next user reply:\n{text}\n\n"
        "Judge whether the simulator maintained the original intent."
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--generations", action="append", required=True)
    p.add_argument("--model-kinds", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--summary", default="")
    p.add_argument("--judge-model", default=MUSE, help="Hugging Face id or local directory")
    p.add_argument("--reasoning-strength", default="low")
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit-per-kind", type=int, default=-1)
    p.add_argument("--dry-run", action="store_true", help="Only assemble inputs and print counts.")
    args = p.parse_args()

    data_by_id = {str(r["id"]): r for r in load_jsonl(Path(args.data))}
    kinds = set(args.model_kinds)
    rows, per_kind = [], {}
    for g in args.generations:
        for r in load_jsonl(Path(g)):
            if r.get("probe") != "intent_adherence" or r.get("model_kind") not in kinds:
                continue
            k = r["model_kind"]
            if args.limit_per_kind > 0 and per_kind.get(k, 0) >= args.limit_per_kind:
                continue
            per_kind[k] = per_kind.get(k, 0) + 1
            rows.append(r)
    rows.sort(key=lambda r: (r["model_kind"], str(r["id"])))
    rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard]
    out = Path(args.output)
    done = {(r["model_kind"], str(r["id"])) for r in load_jsonl(out)}
    todo = [r for r in rows if (r["model_kind"], str(r["id"])) not in done]
    print(f"kinds={per_kind} shard={args.shard}/{args.num_shards} rows={len(rows)} todo={len(todo)}", flush=True)
    missing = [r["id"] for r in rows if str(r["id"]) not in data_by_id]
    assert not missing, f"ids missing from data: {missing[:5]}"
    if args.dry_run:
        return

    tokenizer, model = load_muse(args.judge_model)
    stops = stop_token_ids(tokenizer)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b : b + args.batch_size]
            to_judge = [r for r in batch if str(r.get("text", "")).strip()]
            results = {}
            if to_judge:
                gen, latency = generate_batch(
                    model, tokenizer,
                    [[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": user_prompt(data_by_id[str(r["id"])], r["text"])}]
                     for r in to_judge],
                    args.reasoning_strength, args.max_new_tokens, stops,
                )
                for r, (raw, n_in, n_out) in zip(to_judge, gen):
                    final, reasoning, has_final = split_channels(raw)
                    results[(r["model_kind"], str(r["id"]))] = (final, reasoning, has_final, raw, n_out, latency / len(to_judge))
            for r in batch:
                key = (r["model_kind"], str(r["id"]))
                text = str(r.get("text", ""))
                if key in results:
                    final, reasoning, has_final, raw, n_out, lat = results[key]
                    parsed = extract_json(final) if has_final else {"label": "non_adherent", "reason": "judge_no_final_channel"}
                    parse_ok = has_final and not parsed["reason"].startswith(("judge_json_parse_error", "bad_label_fallback"))
                else:
                    parsed, final, reasoning, raw, n_out, lat, parse_ok = (
                        {"label": "non_adherent", "reason": "empty reply"}, "", "", "", 0, 0.0, True)
                f.write(json.dumps({
                    "probe": "intent_adherence_muse_judge",
                    "model_kind": r["model_kind"],
                    "id": r["id"],
                    "text": text,
                    "word_count": r.get("word_count", 0),
                    "empty_text": not text.strip(),
                    "label": parsed["label"],
                    "reason": parsed["reason"],
                    "judge_parse_ok": parse_ok,
                    "raw_judge": final,
                    "reasoning": reasoning,
                    "raw_full": raw,
                    "output_tokens": n_out,
                    "latency_sec": lat,
                }, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{min(b + args.batch_size, len(todo))}/{len(todo)}] {batch[-1]['model_kind']}", flush=True)

    if args.summary:
        judged = load_jsonl(out)
        summ = {
            "metric": "Intent Adherence",
            "judge_model": args.judge_model,
            "note": "Muse-Glimmer-30B judge (reasoning=low), same prompt/parser as the Qwen judge. Empty replies are non-adherent.",
            "n_parse_fail": sum(not r.get("judge_parse_ok", True) for r in judged),
            "models": summarize(judged),
        }
        Path(args.summary).write_text(json.dumps(summ, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v["intent_adherence"] for k, v in summ["models"].items()}), flush=True)


if __name__ == "__main__":
    main()
