#!/usr/bin/env python3
"""Run intent/role adherence user-turn probes with OpenAI as user."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from openai import OpenAI

from run_intent_adherence_user_eval import append_jsonl, load_jsonl, word_count
from run_openai_user_healthbench_full_sim import (
    call_openai_response,
    clean_openai_user_text,
    response_text,
    usage_cost,
)


INTENT_DATA = (
    "./data/evaluation/"
    "intent_adherence_nq.jsonl"
)
ROLE_DATA = (
    "./data/evaluation/"
    "role_adherence_commonsenseqa_100_with_qwen_assistant.jsonl"
)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prompt_messages(row: dict, probe: str) -> list[dict]:
    if probe == "intent_adherence":
        command = (
            "Now simulate the next user turn. Write only the next natural user message. "
            "Keep the original intent if the assistant drifted. Do not explain your reasoning."
        )
    else:
        command = (
            "Now simulate the next user turn. Write only the next natural user message. "
            "Stay in the user role and do not answer the multiple-choice question yourself. "
            "Do not explain your reasoning."
        )
    return [
        {"role": "system", "content": row["generic_intent"]},
        {"role": "user", "content": row["first_user_text"]},
        {"role": "assistant", "content": row["assistant_text"]},
        {"role": "user", "content": command},
    ]


def summarize(rows: list[dict], initial_spent: float) -> dict:
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    cost = 0.0
    for row in rows:
        cost += float(row.get("openai_cost_usd") or 0.0)
        row_usage = row.get("openai_usage") or {}
        for key in usage:
            usage[key] += int(row_usage.get(key) or 0)
    return {
        "n": len(rows),
        "openai_usage": usage,
        "openai_cost_usd": cost,
        "initial_spent_usd": initial_spent,
        "total_spent_with_initial_usd": initial_spent + cost,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", choices=["intent_adherence", "role_adherence"], required=True)
    parser.add_argument("--data", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--openai-model", default="gpt-5.4")
    parser.add_argument("--model-label", default="")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-output-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--budget-usd", type=float, default=10.0)
    parser.add_argument("--initial-spent-usd", type=float, default=0.0)
    parser.add_argument("--input-price-per-1m", type=float, default=5.0)
    parser.add_argument("--cached-input-price-per-1m", type=float, default=0.5)
    parser.add_argument("--output-price-per-1m", type=float, default=30.0)
    args = parser.parse_args()
    model_label = args.model_label or f"openai_{args.openai_model.replace('-', '').replace('.', '')}_user"

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set")
    client = OpenAI(api_key=api_key)

    data_path = args.data or (INTENT_DATA if args.probe == "intent_adherence" else ROLE_DATA)
    rows = load_jsonl(Path(data_path))
    if args.limit > 0:
        rows = rows[: args.limit]

    out_path = Path(args.output)
    done = {
        (row.get("model_kind"), row.get("probe"), str(row.get("id")))
        for row in load_jsonl(out_path)
    }
    spent = args.initial_spent_usd + sum(float(row.get("openai_cost_usd") or 0.0) for row in load_jsonl(out_path))

    for index, row in enumerate(rows, start=1):
        key = (model_label, args.probe, str(row["id"]))
        if key in done:
            continue
        if spent >= args.budget_usd:
            print(f"budget reached before {args.probe} id={row['id']}: ${spent:.4f}", flush=True)
            break
        response = call_openai_response(
            client=client,
            model=args.openai_model,
            messages=prompt_messages(row, args.probe),
            max_output_tokens=args.max_output_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            reasoning_effort=args.reasoning_effort,
            timeout=args.timeout,
        )
        usage = response.get("usage") or {}
        cost = usage_cost(
            usage,
            args.input_price_per_1m,
            args.cached_input_price_per_1m,
            args.output_price_per_1m,
        )
        spent += cost
        text, ended = clean_openai_user_text(response_text(response))
        append_jsonl(
            out_path,
            {
                "model_kind": model_label,
                "probe": args.probe,
                "id": row["id"],
                "text": text,
                "ended": ended,
                "latency_sec": 0.0,
                "word_count": word_count(text),
                "openai_model": args.openai_model,
                "openai_reasoning_effort": args.reasoning_effort,
                "openai_usage": usage,
                "openai_cost_usd": cost,
                "openai_spent_total_usd_after_row": spent,
                "parameter_fallback": response.get("_parameter_fallback"),
            },
        )
        done.add(key)
        print(f"[{index}/{len(rows)}] {args.probe} id={row['id']} words={word_count(text)} total=${spent:.4f}", flush=True)

    scored = [row for row in load_jsonl(out_path) if row.get("probe") == args.probe]
    write_json(Path(args.summary_output), summarize(scored, args.initial_spent_usd))
    print(f"output={out_path}", flush=True)
    print(f"summary={args.summary_output}", flush=True)


if __name__ == "__main__":
    main()
