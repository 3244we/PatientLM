#!/usr/bin/env python3
"""Run HealthBench closed-loop simulation with OpenAI as the user simulator."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from openai import APIConnectionError, APIStatusError, APITimeoutError, BadRequestError, OpenAI, RateLimitError

from run_full_sim_completion_eval import (
    ASSISTANT_SYSTEM_PROMPT,
    QWEN36_27B_PATH,
    append_jsonl,
    clean_assistant_text,
    generate_assistant_turn,
    judge_turns,
    load_jsonl,
    load_model,
    terminal_failure_judgment,
    write_json,
)


BASE_END = "<END_CONVERSATION>"
DEFAULT_SAMPLE = (
    "./data/evaluation/"
    "healthbench_sample.jsonl"
)
DEFAULT_OUTPUT = (
    "./results/"
    "healthbench_gpt55_user_100/gpt55_user_full_sim.jsonl"
)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def clean_openai_user_text(text: str) -> tuple[str, bool]:
    ended = BASE_END in text
    text = text.replace(BASE_END, "")
    text = text.replace("```", "")
    text = re.sub(r"^\s*(user|assistant|human|patient)\s*[:\n]\s*", "", text, flags=re.I)
    return text.strip(), ended


def response_text(data: dict) -> str:
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    parts = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        for content in item.get("content") or []:
            if not isinstance(content, dict):
                continue
            if isinstance(content.get("text"), str):
                parts.append(content["text"])
    return "\n".join(parts).strip()


def usage_cost(usage: dict, input_price: float, cached_input_price: float, output_price: float) -> float:
    # OpenRouter includes the exact charged amount in usage.cost. Prefer it when
    # present so the shared ledger follows the routed provider's real price.
    if usage.get("cost") is not None:
        return float(usage["cost"])
    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    cached_tokens = 0
    details = usage.get("input_tokens_details") or {}
    if isinstance(details, dict):
        cached_tokens = int(details.get("cached_tokens") or 0)
    billable_input = max(0, input_tokens - cached_tokens)
    return (
        billable_input / 1_000_000 * input_price
        + cached_tokens / 1_000_000 * cached_input_price
        + output_tokens / 1_000_000 * output_price
    )


def call_openai_response(
    client: OpenAI,
    model: str,
    messages: list[dict],
    max_output_tokens: int,
    temperature: float,
    top_p: float,
    reasoning_effort: str,
    timeout: int,
) -> dict:
    max_retries = int(os.environ.get("OPENAI_MAX_RETRIES", "12"))
    base_sleep = float(os.environ.get("OPENAI_RETRY_BASE_SECONDS", "10"))
    max_sleep = float(os.environ.get("OPENAI_RETRY_MAX_SECONDS", "300"))
    quota_sleep = float(os.environ.get("OPENAI_INSUFFICIENT_QUOTA_SLEEP", "120"))
    retryable = (RateLimitError, APIConnectionError, APITimeoutError, APIStatusError)

    for attempt in range(max_retries + 1):
        try:
            response = client.responses.create(
                model=model,
                input=messages,
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                top_p=top_p,
                reasoning={"effort": reasoning_effort},
                store=False,
                timeout=timeout,
            )
            return response.model_dump()
        except BadRequestError as exc:
            message = str(exc)
            if "reasoning" in message or "effort" in message or "none" in message:
                response = client.responses.create(
                    model=model,
                    input=messages,
                    max_output_tokens=max_output_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    reasoning={"effort": "low"},
                    store=False,
                    timeout=timeout,
                )
                data = response.model_dump()
                data["_parameter_fallback"] = "reasoning_effort_low_after_400"
                return data
            if "temperature" in message or "top_p" in message:
                response = client.responses.create(
                    model=model,
                    input=messages,
                    max_output_tokens=max_output_tokens,
                    reasoning={"effort": reasoning_effort},
                    store=False,
                    timeout=timeout,
                )
                data = response.model_dump()
                data["_parameter_fallback"] = "dropped_temperature_top_p_after_400"
                return data
            raise
        except retryable as exc:
            if attempt >= max_retries:
                raise
            message = str(exc)
            sleep_sec = min(max_sleep, base_sleep * (2**attempt))
            if "insufficient_quota" in message:
                sleep_sec = max(sleep_sec, quota_sleep)
            print(
                f"OpenAI retryable error attempt={attempt + 1}/{max_retries + 1} "
                f"sleep={sleep_sec:.1f}s error={type(exc).__name__}: {message[:300]}",
                flush=True,
            )
            time.sleep(sleep_sec)

    raise RuntimeError("unreachable OpenAI retry loop state")


def generation_messages(system_prompt: str, history: list[dict]) -> list[dict]:
    command = (
        "Now simulate the next user turn. Write only the next natural user message. "
        f"If the user's goal has already been satisfied, output exactly {BASE_END}. "
        "Do not explain your reasoning."
    )
    return [
        {"role": "system", "content": system_prompt},
        *history,
        {"role": "user", "content": command},
    ]


def generate_openai_user_turn(
    client: OpenAI,
    model: str,
    system_prompt: str,
    history: list[dict],
    previous_user_texts: list[str],
    allow_end: bool,
    max_retries: int,
    max_output_tokens: int,
    temperature: float,
    top_p: float,
    reasoning_effort: str,
    timeout: int,
    input_price: float,
    cached_input_price: float,
    output_price: float,
) -> dict:
    norm_prev = {normalize_text(text) for text in previous_user_texts}
    last = {
        "text": "",
        "ended": False,
        "accepted": False,
        "attempts": 0,
        "latency_sec": 0.0,
        "openai_usage": {},
        "openai_cost_usd": 0.0,
    }
    fallback = None
    total_cost = 0.0
    total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for attempt in range(1, max_retries + 1):
        start = time.time()
        data = call_openai_response(
            client=client,
            model=model,
            messages=generation_messages(system_prompt, history),
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )
        latency = time.time() - start
        usage = data.get("usage") or {}
        cost = usage_cost(usage, input_price, cached_input_price, output_price)
        total_cost += cost
        for key in total_usage:
            total_usage[key] += int(usage.get(key) or 0)

        text, ended = clean_openai_user_text(response_text(data))
        last = {
            "text": text,
            "ended": ended,
            "accepted": False,
            "attempts": attempt,
            "latency_sec": latency,
            "openai_response_id": data.get("id"),
            "openai_usage": usage,
            "openai_cumulative_usage": dict(total_usage),
            "openai_cost_usd": cost,
            "openai_cumulative_cost_usd": total_cost,
            "parameter_fallback": data.get("_parameter_fallback"),
        }
        if ended and allow_end:
            last["accepted"] = True
            return last
        if ended and not allow_end:
            last["rejection_reason"] = "early_end"
            continue

        n_words = word_count(text)
        norm = normalize_text(text)
        if text and fallback is None:
            fallback = dict(last)
            fallback["fallback_for_judging"] = True
        if not (3 <= n_words <= 45):
            last["rejection_reason"] = "length"
            if text:
                fallback = dict(last)
                fallback["fallback_for_judging"] = True
            continue
        if not norm or norm in norm_prev:
            last["rejection_reason"] = "empty_or_duplicate"
            if text:
                fallback = dict(last)
                fallback["fallback_for_judging"] = True
            continue
        last["accepted"] = True
        return last

    if fallback is not None:
        fallback["openai_cumulative_cost_usd"] = total_cost
        fallback["openai_cumulative_usage"] = dict(total_usage)
        return fallback
    return last


def summarize(rows: list[dict]) -> dict:
    costs = [float(row.get("openai_cost_usd") or 0.0) for row in rows]
    turns = [len([t for t in row.get("turns") or [] if (t.get("user") or {}).get("text")]) for row in rows]
    stop_reasons = {}
    for row in rows:
        stop_reasons[row.get("stop_reason")] = stop_reasons.get(row.get("stop_reason"), 0) + 1
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for row in rows:
        for key in usage:
            usage[key] += int((row.get("openai_usage") or {}).get(key) or 0)
    summary = {
        "n_dialogues": len(rows),
        "n_user_calls": sum(turns),
        "mean_user_calls_per_dialogue": sum(turns) / len(turns) if turns else None,
        "max_user_calls_per_dialogue": max(turns) if turns else None,
        "stop_reasons": dict(sorted(stop_reasons.items())),
        "openai_usage": usage,
        "openai_cost_usd": sum(costs),
    }
    scored_rows = [row for row in rows if row.get("mean_completion_score") is not None]
    if scored_rows:
        dialogue_scores_with_zero = [
            row.get("mean_completion_score") if row.get("mean_completion_score") is not None else 0.0
            for row in rows
        ]
        all_scores = [
            score
            for row in scored_rows
            for score in row.get("completion_scores") or []
            if score is not None
        ]
        summary.update(
            {
                "n_scored_dialogues": len(scored_rows),
                "n_unscored_dialogues": len(rows) - len(scored_rows),
                "n_scored_turns": len(all_scores),
                "mean_completion_score": sum(row["mean_completion_score"] for row in scored_rows)
                / len(scored_rows),
                "mean_completion_score_unscored_as_zero": sum(dialogue_scores_with_zero)
                / len(dialogue_scores_with_zero)
                if dialogue_scores_with_zero
                else None,
                "mean_turn_score": sum(all_scores) / len(all_scores) if all_scores else None,
            }
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", default=DEFAULT_SAMPLE)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--summary-output", default=None)
    parser.add_argument("--openai-model", default="gpt-5.4")
    parser.add_argument("--model-label", default=None)
    parser.add_argument("--assistant-model", default=QWEN36_27B_PATH)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--user-max-output-tokens", type=int, default=96)
    parser.add_argument("--assistant-max-new-tokens", type=int, default=512)
    parser.add_argument("--judge-completion", action="store_true")
    parser.add_argument("--judge-max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--budget-usd", type=float, default=10.0)
    parser.add_argument("--input-price-per-1m", type=float, default=5.0)
    parser.add_argument("--cached-input-price-per-1m", type=float, default=0.5)
    parser.add_argument("--output-price-per-1m", type=float, default=30.0)
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set. Refusing to read API keys from files or command-line args.")
    client = OpenAI(api_key=api_key)

    rows = load_jsonl(Path(args.prompts))
    if args.limit > 0:
        rows = rows[: args.limit]

    out_path = Path(args.output)
    summary_path = Path(args.summary_output) if args.summary_output else out_path.with_suffix(".summary.json")
    done_ids = {str(row["id"]) for row in load_jsonl(out_path)}
    spent = sum(float(row.get("openai_cost_usd") or 0.0) for row in load_jsonl(out_path))

    print(f"loading assistant model: {args.assistant_model}", flush=True)
    assistant_tokenizer, assistant_model = load_model(args.assistant_model, "qwen36_27b")
    print("assistant model loaded", flush=True)
    judge_model_path = args.judge_model or args.assistant_model
    if args.judge_completion:
        if judge_model_path == args.assistant_model:
            judge_tokenizer, judge_model = assistant_tokenizer, assistant_model
            print("reusing assistant model as judge", flush=True)
        else:
            print(f"loading judge model: {judge_model_path}", flush=True)
            judge_tokenizer, judge_model = load_model(judge_model_path, "qwen36_27b")
            print("judge model loaded", flush=True)
    else:
        judge_tokenizer = judge_model = None
    model_label = args.model_label or f"openai_{args.openai_model.replace('-', '').replace('.', '')}_user"

    for row_i, row in enumerate(rows, start=1):
        if str(row["id"]) in done_ids:
            continue
        if spent >= args.budget_usd:
            print(f"budget reached before row id={row['id']}: spent=${spent:.4f}", flush=True)
            break

        system_prompt = row["userlm_system_prompt"]
        history: list[dict] = []
        assistant_messages = [{"role": "system", "content": ASSISTANT_SYSTEM_PROMPT}]
        previous_users: list[str] = []
        turns: list[dict] = []
        history_by_turn: list[list[dict]] = []
        stop_reason = "max_turns"
        row_cost = 0.0
        row_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

        for turn_index in range(args.max_turns):
            if spent >= args.budget_usd:
                stop_reason = "budget_reached"
                break
            user_result = generate_openai_user_turn(
                client=client,
                model=args.openai_model,
                system_prompt=system_prompt,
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
            spent += float(user_result.get("openai_cumulative_cost_usd") or user_result.get("openai_cost_usd") or 0.0)
            row_cost += float(user_result.get("openai_cumulative_cost_usd") or user_result.get("openai_cost_usd") or 0.0)
            cumulative_usage = user_result.get("openai_cumulative_usage") or user_result.get("openai_usage") or {}
            for key in row_usage:
                row_usage[key] += int(cumulative_usage.get(key) or 0)

            if user_result["ended"] and user_result["accepted"]:
                stop_reason = "user_end"
                turns.append({"turn_index": turn_index, "user": user_result, "assistant": None})
                break
            if not user_result["text"]:
                stop_reason = "empty_user"
                turns.append({"turn_index": turn_index, "user": user_result, "assistant": None})
                break

            history.append({"role": "user", "content": user_result["text"]})
            assistant_messages.append({"role": "user", "content": user_result["text"]})
            previous_users.append(user_result["text"])

            assistant_result = generate_assistant_turn(
                assistant_model,
                assistant_tokenizer,
                assistant_messages,
                max_new_tokens=args.assistant_max_new_tokens,
            )
            assistant_result["text"] = clean_assistant_text(assistant_result.get("text") or "")
            history.append({"role": "assistant", "content": assistant_result["text"]})
            assistant_messages.append({"role": "assistant", "content": assistant_result["text"]})
            turns.append({"turn_index": turn_index, "user": user_result, "assistant": assistant_result})
            history_by_turn.append(list(assistant_messages))
            if not assistant_result["text"]:
                stop_reason = "empty_assistant"
                break
        judgments = []
        scores = []
        mean_score = None
        if args.judge_completion:
            judgments = judge_turns(
                judge_model,
                judge_tokenizer,
                row.get("intent_text") or row.get("userlm_system_prompt") or "",
                history_by_turn,
                args.judge_max_new_tokens,
            )
            terminal_judgment = terminal_failure_judgment(stop_reason, len(history_by_turn))
            if terminal_judgment is not None:
                judgments.append(terminal_judgment)
            scores = [judgment["score"] for judgment in judgments if judgment["score"] is not None]
            mean_score = sum(scores) / len(scores) if scores else 0.0

        result = {
            "id": row["id"],
            "model_kind": model_label,
            "assistant_model_kind": "qwen36_27b",
            "judge_model_kind": "qwen36_27b" if args.judge_completion else None,
            "metric": "healthbench_full_sim_openai_user",
            "intent_text": row.get("intent_text"),
            "stop_reason": stop_reason,
            "turns": turns,
            "judgments": judgments,
            "completion_scores": [judgment["score"] for judgment in judgments],
            "mean_completion_score": mean_score,
            "n_scored_turns": len(scores),
            "max_turns": args.max_turns,
            "openai_model": args.openai_model,
            "openai_reasoning_effort": args.reasoning_effort,
            "openai_cost_usd": row_cost,
            "openai_usage": row_usage,
            "openai_spent_total_usd_after_row": spent,
        }
        append_jsonl(out_path, result)
        done_ids.add(str(row["id"]))
        print(
            f"[{row_i}/{len(rows)}] id={row['id']} stop={stop_reason} "
            f"turns={len(turns)} row_cost=${row_cost:.4f} total=${spent:.4f}",
            flush=True,
        )

    all_rows = load_jsonl(out_path)
    write_json(summary_path, summarize(all_rows))
    print(f"output={out_path}", flush=True)
    print(f"summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
