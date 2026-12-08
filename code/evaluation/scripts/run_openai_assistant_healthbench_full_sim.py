#!/usr/bin/env python3
"""Run HealthBench closed-loop simulation with OpenAI as the assistant."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from pathlib import Path

from openai import OpenAI

from run_full_sim_completion_eval import (
    ASSISTANT_SYSTEM_PROMPT,
    append_jsonl,
    build_patientlm_prompt,
    clean_user_text,
    dedupe_by_id,
    generate_patientlm_turn,
    generate_user_turn,
    load_jsonl,
    load_model,
    patientlm_scored_turns,
    prompt_system_key,
    write_json,
)
from run_openai_user_healthbench_full_sim import (
    clean_openai_user_text,
    call_openai_response,
    generate_openai_user_turn,
    response_text,
    usage_cost,
)


DEFAULT_SAMPLE = (
    "./data/evaluation/"
    "healthbench_sample.jsonl"
)


def cumulative_add(dst: dict, src: dict) -> None:
    for key in ["input_tokens", "output_tokens", "total_tokens"]:
        dst[key] = int(dst.get(key) or 0) + int(src.get(key) or 0)


class SharedBudget:
    def __init__(self, path: str | None, limit: float):
        self.path = Path(path) if path else None
        self.limit = limit
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.path.exists():
                self.path.write_text(json.dumps({"spent_usd": 0.0}) + "\n", encoding="utf-8")

    def spent(self) -> float:
        if not self.path:
            return 0.0
        with self.path.open("r+", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                try:
                    data = json.loads(f.read() or "{}")
                except json.JSONDecodeError:
                    data = {}
                return float(data.get("spent_usd") or 0.0)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def can_call(self) -> bool:
        return self.spent() < self.limit

    def add(self, cost: float) -> float:
        if not self.path:
            return cost
        with self.path.open("r+", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                try:
                    data = json.loads(f.read() or "{}")
                except json.JSONDecodeError:
                    data = {}
                spent = float(data.get("spent_usd") or 0.0) + float(cost)
                f.seek(0)
                f.truncate()
                f.write(json.dumps({"spent_usd": spent}, ensure_ascii=False) + "\n")
                return spent
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)


def openai_assistant_turn(
    client: OpenAI,
    model: str,
    history: list[dict],
    max_output_tokens: int,
    temperature: float,
    top_p: float,
    reasoning_effort: str,
    timeout: int,
    input_price: float,
    cached_input_price: float,
    output_price: float,
) -> dict:
    messages = [{"role": "system", "content": ASSISTANT_SYSTEM_PROMPT}, *history]
    start = time.time()
    data = call_openai_response(
        client=client,
        model=model,
        messages=messages,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        top_p=top_p,
        reasoning_effort=reasoning_effort,
        timeout=timeout,
    )
    latency = time.time() - start
    usage = data.get("usage") or {}
    return {
        "text": response_text(data).strip(),
        "latency_sec": latency,
        "openai_response_id": data.get("id"),
        "openai_usage": usage,
        "openai_cost_usd": usage_cost(usage, input_price, cached_input_price, output_price),
        "parameter_fallback": data.get("_parameter_fallback"),
    }


def simulate_local_user(
    row: dict,
    user_model,
    user_tokenizer,
    user_model_kind: str,
    client: OpenAI,
    args: argparse.Namespace,
    budget: SharedBudget,
) -> tuple[list[dict], str, dict, float, float]:
    turns: list[dict] = []
    history: list[dict] = []
    previous_users: list[str] = []
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    row_cost = 0.0
    shared_spent = budget.spent()
    stop_reason = "max_turns"

    if user_model_kind == "patientlm":
        scheduled_turns = patientlm_scored_turns(row)
        if not scheduled_turns:
            return [], "no_patientlm_turns", usage, 0.0, shared_spent
        n_turns = min(args.max_turns, len(scheduled_turns))
        stop_reason = "planned_end" if n_turns == len(scheduled_turns) else "max_turns"
    else:
        scheduled_turns = []
        n_turns = args.max_turns
        user_messages = [{"role": "system", "content": row[prompt_system_key(user_model_kind)]}]

    for turn_index in range(n_turns):
        if user_model_kind == "patientlm":
            prompt = build_patientlm_prompt(row, scheduled_turns, turns, turn_index)
            user_result = generate_patientlm_turn(
                user_model,
                user_tokenizer,
                prompt,
                max_retries=args.max_retries,
                max_new_tokens=args.user_max_new_tokens,
            )
        else:
            user_result = generate_user_turn(
                user_model,
                user_tokenizer,
                user_messages,
                model_kind=user_model_kind,
                previous_user_texts=previous_users,
                allow_end=turn_index > 0,
                max_retries=args.max_retries,
                max_new_tokens=args.user_max_new_tokens,
            )

        # For PatientLM, "ended" only means the current <|im_start|>user block
        # closed with <|im_end|>; it is not a conversation-level stop signal.
        if user_model_kind != "patientlm" and user_result.get("ended") and user_result.get("accepted"):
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

        history.append({"role": "user", "content": user_result["text"]})
        if user_model_kind != "patientlm":
            user_messages.append({"role": "user", "content": user_result["text"]})
        previous_users.append(user_result["text"])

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
        if user_model_kind != "patientlm":
            user_messages.append({"role": "assistant", "content": assistant_result["text"]})
        turn = {"turn_index": turn_index, "user": user_result, "assistant": assistant_result}
        if user_model_kind == "patientlm":
            turn["scheduled_action"] = scheduled_turns[turn_index].get("action")
            turn["scheduled_node_content"] = scheduled_turns[turn_index].get("node_content")
        turns.append(turn)
        if not assistant_result["text"]:
            stop_reason = "empty_assistant"
            break

    return turns, stop_reason, usage, row_cost, shared_spent


def simulate_openai_user(
    row: dict,
    client: OpenAI,
    args: argparse.Namespace,
    budget: SharedBudget,
) -> tuple[list[dict], str, dict, float, float]:
    turns: list[dict] = []
    history: list[dict] = []
    previous_users: list[str] = []
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    row_cost = 0.0
    shared_spent = budget.spent()
    stop_reason = "max_turns"

    for turn_index in range(args.max_turns):
        if not budget.can_call():
            stop_reason = "budget_reached"
            break
        user_result = generate_openai_user_turn(
            client=client,
            model=args.openai_user_model,
            system_prompt=row["userlm_system_prompt"],
            history=history,
            previous_user_texts=previous_users,
            allow_end=turn_index > 0,
            max_retries=args.max_retries,
            max_output_tokens=args.user_max_output_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            reasoning_effort=args.reasoning_effort,
            timeout=args.timeout,
            input_price=args.input_price_per_1m,
            cached_input_price=args.cached_input_price_per_1m,
            output_price=args.output_price_per_1m,
        )
        user_cost = float(user_result.get("openai_cumulative_cost_usd") or user_result.get("openai_cost_usd") or 0.0)
        row_cost += user_cost
        cumulative_add(usage, user_result.get("openai_cumulative_usage") or user_result.get("openai_usage") or {})
        shared_spent = budget.add(user_cost)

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

        history.append({"role": "user", "content": user_result["text"]})
        previous_users.append(user_result["text"])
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
        turns.append({"turn_index": turn_index, "user": user_result, "assistant": assistant_result})
        if not assistant_result["text"]:
            stop_reason = "empty_assistant"
            break

    return turns, stop_reason, usage, row_cost, shared_spent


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
        "n_dialogues": len(rows),
        "mean_user_calls_per_dialogue": sum(n_turns) / len(n_turns) if n_turns else None,
        "max_user_calls_per_dialogue": max(n_turns) if n_turns else None,
        "stop_reasons": dict(sorted(stop_reasons.items())),
        "openai_usage": usage,
        "openai_cost_usd": sum(costs),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", default=DEFAULT_SAMPLE)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--model-kind", choices=["base", "userlm", "patientlm", "qwen36_27b", "openai"], required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--user-model-path", default=None)
    parser.add_argument("--openai-user-model", default="gpt-5.4")
    parser.add_argument("--openai-assistant-model", default="gpt-5.4")
    parser.add_argument("--assistant-label", default="openai_gpt54_assistant")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--user-max-new-tokens", type=int, default=96)
    parser.add_argument("--user-max-output-tokens", type=int, default=96)
    parser.add_argument("--assistant-max-output-tokens", type=int, default=512)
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

    if args.summarize_only:
        write_json(Path(args.summary_output), summarize(load_jsonl(Path(args.output))))
        print(f"summary={args.summary_output}", flush=True)
        return

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set")
    client = OpenAI(api_key=api_key)
    budget = SharedBudget(args.budget_ledger, args.budget_usd)

    rows = dedupe_by_id(load_jsonl(Path(args.prompts)))
    if args.limit > 0:
        rows = rows[: args.limit]

    out_path = Path(args.output)
    summary_path = Path(args.summary_output)
    done_ids = {str(row["id"]) for row in load_jsonl(out_path)}

    user_model = None
    user_tokenizer = None
    if args.model_kind != "openai":
        if not args.user_model_path:
            raise SystemExit("--user-model-path is required for local user models")
        print(f"loading user model: {args.user_model_path}", flush=True)
        user_tokenizer, user_model = load_model(args.user_model_path, args.model_kind)
        print("user model loaded", flush=True)

    for row_i, row in enumerate(rows, start=1):
        if str(row["id"]) in done_ids:
            continue
        if not budget.can_call():
            print(f"budget reached before row id={row['id']}: spent=${budget.spent():.4f}", flush=True)
            break

        if args.model_kind == "openai":
            turns, stop_reason, usage, row_cost, shared_spent = simulate_openai_user(row, client, args, budget)
        else:
            turns, stop_reason, usage, row_cost, shared_spent = simulate_local_user(
                row,
                user_model,
                user_tokenizer,
                args.model_kind,
                client,
                args,
                budget,
            )

        result = {
            "id": row["id"],
            "model_kind": args.model_label,
            "assistant_model_kind": args.assistant_label,
            "metric": "healthbench_full_sim_openai_assistant",
            "intent_text": row.get("intent_text"),
            "stop_reason": stop_reason,
            "turns": turns,
            "max_turns": args.max_turns,
            "openai_user_model": args.openai_user_model if args.model_kind == "openai" else None,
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

    write_json(summary_path, summarize(load_jsonl(out_path)))
    print(f"output={out_path}", flush=True)
    print(f"summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
