#!/usr/bin/env python3
"""Run paper-prompt first-turn and termination probes with OpenAI as user."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from openai import OpenAI

from run_openai_user_healthbench_full_sim import (
    generate_openai_user_turn,
)
from run_userlm_base_eval import (
    append_jsonl,
    build_history,
    dedupe_by_id,
    load_jsonl,
    prompt_system_key,
    reference_pairs,
)


DEFAULT_PROMPTS = (
    "./data/evaluation/"
    "userlm_style_prompts_test.jsonl"
)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cumulative_usage_add(dst: dict, src: dict) -> None:
    for key in ["input_tokens", "output_tokens", "total_tokens"]:
        dst[key] = int(dst.get(key) or 0) + int(src.get(key) or 0)


def summarize(rows: list[dict], initial_spent: float) -> dict:
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    cost = 0.0
    for row in rows:
        cumulative_usage_add(usage, row.get("openai_usage") or {})
        cost += float(row.get("openai_cost_usd") or 0.0)
    return {
        "n_rows": len(rows),
        "n_first_turn": sum(1 for row in rows if row.get("probe") == "first_turn"),
        "n_termination": sum(1 for row in rows if row.get("probe") == "termination"),
        "openai_usage": usage,
        "openai_cost_usd": cost,
        "initial_spent_usd": initial_spent,
        "total_spent_with_initial_usd": initial_spent + cost,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", default=DEFAULT_PROMPTS)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--openai-model", default="gpt-5.4")
    parser.add_argument("--model-label", default=None)
    parser.add_argument("--model-kind", default="userlm")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-retries", type=int, default=8)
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

    rows = dedupe_by_id(load_jsonl(Path(args.prompts)))
    if args.limit > 0:
        rows = rows[: args.limit]

    out_path = Path(args.output)
    done = {
        (row.get("model_kind"), row.get("probe"), str(row.get("id")), row.get("decision_index"))
        for row in load_jsonl(out_path)
    }
    spent = args.initial_spent_usd + sum(float(row.get("openai_cost_usd") or 0.0) for row in load_jsonl(out_path))

    for row_i, row in enumerate(rows, start=1):
        system_prompt = row[prompt_system_key(args.model_kind)]
        first_key = (model_label, "first_turn", str(row["id"]), None)
        if first_key not in done and spent < args.budget_usd:
            result = generate_openai_user_turn(
                client=client,
                model=args.openai_model,
                system_prompt=system_prompt,
                history=[],
                previous_user_texts=[],
                allow_end=False,
                max_retries=args.max_retries,
                max_output_tokens=args.max_output_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                reasoning_effort=args.reasoning_effort,
                timeout=args.timeout,
                input_price=args.input_price_per_1m,
                cached_input_price=args.cached_input_price_per_1m,
                output_price=args.output_price_per_1m,
            )
            call_cost = float(result.get("openai_cumulative_cost_usd") or result.get("openai_cost_usd") or 0.0)
            spent += call_cost
            append_jsonl(
                out_path,
                {
                    "model_kind": model_label,
                    "probe": "first_turn",
                    "id": row["id"],
                    **result,
                    "openai_cost_usd": call_cost,
                    "openai_usage": result.get("openai_cumulative_usage") or result.get("openai_usage") or {},
                },
            )
            done.add(first_key)
            print(f"[{row_i}/{len(rows)}] first_turn id={row['id']} total=${spent:.4f}", flush=True)

        pairs = reference_pairs(row)
        for decision_index in range(len(pairs)):
            key = (model_label, "termination", str(row["id"]), decision_index)
            if key in done:
                continue
            if spent >= args.budget_usd:
                print(f"budget reached before termination id={row['id']} d={decision_index}: ${spent:.4f}", flush=True)
                break
            result = generate_openai_user_turn(
                client=client,
                model=args.openai_model,
                system_prompt=system_prompt,
                history=build_history(row, system_prompt, decision_index)[1:],
                previous_user_texts=[question for question, _ in pairs[: decision_index + 1]],
                allow_end=True,
                max_retries=args.max_retries,
                max_output_tokens=args.max_output_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                reasoning_effort=args.reasoning_effort,
                timeout=args.timeout,
                input_price=args.input_price_per_1m,
                cached_input_price=args.cached_input_price_per_1m,
                output_price=args.output_price_per_1m,
            )
            call_cost = float(result.get("openai_cumulative_cost_usd") or result.get("openai_cost_usd") or 0.0)
            spent += call_cost
            gold_end = decision_index == len(pairs) - 1
            append_jsonl(
                out_path,
                {
                    "model_kind": model_label,
                    "probe": "termination",
                    "id": row["id"],
                    "decision_index": decision_index,
                    "gold_end": gold_end,
                    "pred_end": bool(result["ended"]),
                    **result,
                    "openai_cost_usd": call_cost,
                    "openai_usage": result.get("openai_cumulative_usage") or result.get("openai_usage") or {},
                },
            )
            done.add(key)
            print(
                f"[{row_i}/{len(rows)}] termination id={row['id']} d={decision_index} "
                f"gold_end={gold_end} pred_end={result['ended']} total=${spent:.4f}",
                flush=True,
            )

    write_json(Path(args.summary_output), summarize(load_jsonl(out_path), args.initial_spent_usd))
    print(f"output={out_path}", flush=True)
    print(f"summary={args.summary_output}", flush=True)


if __name__ == "__main__":
    main()
