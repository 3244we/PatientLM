#!/usr/bin/env python3
"""Run zhaocheng/patient_simulator against a GPT assistant API for full-sim trajectories."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from openai import OpenAI

from run_openai_assistant_healthbench_full_sim import (
    SharedBudget,
    cumulative_add,
    openai_assistant_turn,
)
from run_zhaocheng_patient_simulator_eval import (
    MODEL_KIND,
    append_jsonl,
    dedupe_by_id,
    generate_patient_guarded,
    load_jsonl,
    load_patient_simulator,
    messages_for_first_turn,
    patient_profile,
    write_json,
)

DEFAULT_PROMPTS = (
    "./data/evaluation/"
    "userlm_style_prompts_test.jsonl"
)


def summarize(rows: list[dict]) -> dict:
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    stop_reasons: dict[str, int] = {}
    costs = []
    n_turns = []
    for row in rows:
        cumulative_add(usage, row.get("openai_usage") or {})
        costs.append(float(row.get("openai_cost_usd") or 0.0))
        stop_reasons[row.get("stop_reason")] = stop_reasons.get(row.get("stop_reason"), 0) + 1
        n_turns.append(len([turn for turn in row.get("turns") or [] if (turn.get("user") or {}).get("text")]))
    return {
        "model_kind": MODEL_KIND,
        "metric": "full_sim_openai_assistant_trajectory",
        "n_dialogues": len(rows),
        "mean_user_calls_per_dialogue": sum(n_turns) / len(n_turns) if n_turns else None,
        "max_user_calls_per_dialogue": max(n_turns) if n_turns else None,
        "stop_reasons": dict(sorted(stop_reasons.items(), key=lambda kv: str(kv[0]))),
        "openai_usage": usage,
        "openai_cost_usd": sum(costs),
        "tag_policy": "zhaocheng raw strategy tags are stripped before sending patient text to GPT assistant; stop-like tags map to user_end",
    }


def simulate(row: dict, patient_model, patient_tokenizer, client: OpenAI, args, budget: SharedBudget):
    patient_messages = messages_for_first_turn(row)
    history: list[dict] = []
    previous_patients: list[str] = []
    turns: list[dict] = []
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    row_cost = 0.0
    shared_spent = budget.spent()
    stop_reason = "max_turns"

    for turn_index in range(args.max_turns):
        user_result = generate_patient_guarded(
            patient_model,
            patient_tokenizer,
            patient_messages,
            previous_texts=previous_patients,
            allow_end=turn_index > 0,
            max_retries=args.max_retries,
            max_new_tokens=args.user_max_new_tokens,
        )
        if user_result.get("ended") and user_result.get("accepted"):
            stop_reason = "user_end"
            turns.append({"turn_index": turn_index, "user": user_result, "assistant": None})
            break
        if not user_result.get("text"):
            stop_reason = "empty_user"
            turns.append({"turn_index": turn_index, "user": user_result, "assistant": None})
            break
        if not budget.can_call():
            stop_reason = "budget_reached"
            turns.append({"turn_index": turn_index, "user": user_result, "assistant": None})
            break

        clean_user_text = user_result["text"]
        patient_messages.append({"role": "assistant", "content": clean_user_text})
        history.append({"role": "user", "content": clean_user_text})
        previous_patients.append(clean_user_text)

        assistant_result = openai_assistant_turn(
            client=client,
            model=args.openai_assistant_model,
            history=history,
            max_output_tokens=args.assistant_max_output_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            reasoning_effort=args.reasoning_effort,
            timeout=args.timeout,
            input_price=args.input_price_per_1m,
            cached_input_price=args.cached_input_price_per_1m,
            output_price=args.output_price_per_1m,
        )
        row_cost += float(assistant_result.get("openai_cost_usd") or 0.0)
        cumulative_add(usage, assistant_result.get("openai_usage") or {})
        shared_spent = budget.add(float(assistant_result.get("openai_cost_usd") or 0.0))
        history.append({"role": "assistant", "content": assistant_result["text"]})
        patient_messages.append({"role": "user", "content": assistant_result["text"]})
        turns.append({"turn_index": turn_index, "user": user_result, "assistant": assistant_result})
        if not assistant_result.get("text"):
            stop_reason = "empty_assistant"
            break

    return turns, stop_reason, usage, row_cost, shared_spent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", default=DEFAULT_PROMPTS)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--base-model-id", required=True)
    parser.add_argument("--adapter-id", required=True)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--user-max-new-tokens", type=int, default=96)
    parser.add_argument("--assistant-max-output-tokens", type=int, default=512)
    parser.add_argument("--openai-assistant-model", default="gpt-5.4")
    parser.add_argument("--assistant-label", default="openai_gpt54_assistant")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--budget-usd", type=float, default=100.0)
    parser.add_argument("--budget-ledger", default=None)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--input-price-per-1m", type=float, default=2.5)
    parser.add_argument("--cached-input-price-per-1m", type=float, default=0.25)
    parser.add_argument("--output-price-per-1m", type=float, default=15.0)
    args = parser.parse_args()

    out_path = Path(args.output)
    if args.summarize_only:
        write_json(Path(args.summary_output), summarize(load_jsonl(out_path)))
        print(f"summary={args.summary_output}", flush=True)
        return

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set")
    base_url = os.environ.get("OPENAI_BASE_URL") or None
    client = OpenAI(api_key=api_key, base_url=base_url)
    budget = SharedBudget(args.budget_ledger, args.budget_usd)

    rows = dedupe_by_id(load_jsonl(Path(args.prompts)))
    if args.limit > 0:
        rows = rows[: args.limit]
    done_ids = {str(row["id"]) for row in load_jsonl(out_path)}

    patient_tokenizer, patient_model = load_patient_simulator(args.base_model_id, args.adapter_id)
    for row_i, row in enumerate(rows, start=1):
        if str(row["id"]) in done_ids:
            continue
        if not budget.can_call():
            print(f"budget reached before row id={row['id']}: spent=${budget.spent():.4f}", flush=True)
            break
        turns, stop_reason, usage, row_cost, shared_spent = simulate(row, patient_model, patient_tokenizer, client, args, budget)
        result = {
            "id": row["id"],
            "model_kind": MODEL_KIND,
            "assistant_model_kind": args.assistant_label,
            "metric": "full_sim_openai_assistant_trajectory",
            "intent_text": row.get("intent_text") or patient_profile(row),
            "stop_reason": stop_reason,
            "turns": turns,
            "max_turns": args.max_turns,
            "openai_assistant_model": args.openai_assistant_model,
            "openai_reasoning_effort": args.reasoning_effort,
            "openai_cost_usd": row_cost,
            "openai_usage": usage,
            "openai_shared_spent_total_usd_after_row": shared_spent,
        }
        append_jsonl(out_path, result)
        done_ids.add(str(row["id"]))
        print(
            f"[{row_i}/{len(rows)}] id={row['id']} stop={stop_reason} "
            f"turns={len(turns)} row_cost=${row_cost:.4f} shared=${shared_spent:.4f}",
            flush=True,
        )

    write_json(Path(args.summary_output), summarize(load_jsonl(out_path)))
    print(f"output={out_path}", flush=True)
    print(f"summary={args.summary_output}", flush=True)


if __name__ == "__main__":
    main()
