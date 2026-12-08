#!/usr/bin/env python3
"""Run official HealthBench protocol with local Qwen3.6-27B completions.

The tested assistant is local Qwen3.6-27B. The rubric judge remains the OpenAI
judge used by the GPT-5.4 runs, so scores are comparable to the prior protocol
family.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from openai import OpenAI

from run_full_sim_completion_eval import (
    ASSISTANT_SYSTEM_PROMPT,
    QWEN36_27B_PATH,
    clean_assistant_text,
    generate_assistant_turn,
    load_model,
)
from run_official_healthbench_gpt54_eval import (
    DEFAULT_HEALTHBENCH_RAW,
    DEFAULT_TRANSFORMED_SAMPLE,
    append_jsonl,
    build_grader_prompt,
    call_openai_response,
    cumulative_add,
    load_jsonl,
    official_sample,
    parse_json_to_dict,
    response_text,
    score_example,
    usage_cost,
    write_json,
)


DEFAULT_OUT_DIR = (
    "./results/"
    "official_healthbench_qwen36_27b"
)


def summarize(examples: list[dict], completions: list[dict], judgments: list[dict]) -> dict:
    completion_by_id = {row["prompt_id"]: row for row in completions}
    by_key = {(row["prompt_id"], int(row["rubric_index"])): row for row in judgments}
    scores = []
    per_example = []
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    cost = 0.0
    for row in judgments:
        cumulative_add(usage, row.get("openai_usage") or {})
        cost += float(row.get("openai_cost_usd") or 0.0)
    for ex in examples:
        prompt_id = ex["prompt_id"]
        grades = [by_key.get((prompt_id, i)) for i in range(len(ex["rubrics"]))]
        complete = prompt_id in completion_by_id and all(g is not None for g in grades)
        score = score_example(ex["rubrics"], grades) if complete else None
        if score is not None:
            scores.append(score)
        completion = (completion_by_id.get(prompt_id) or {}).get("completion") or ""
        per_example.append(
            {
                "prompt_id": prompt_id,
                "n_rubrics": len(ex["rubrics"]),
                "complete": complete,
                "score": score,
                "completion_chars": len(completion),
            }
        )
    mean = sum(scores) / len(scores) if scores else None
    return {
        "n_examples": len(examples),
        "n_completed_examples": len(scores),
        "n_completions": len(completions),
        "n_judgments": len(judgments),
        "n_expected_judgments": sum(len(ex["rubrics"]) for ex in examples),
        "overall_score": min(1.0, max(0.0, mean)) if mean is not None else None,
        "raw_score_mean": mean,
        "openai_usage": usage,
        "openai_cost_usd": cost,
        "per_example": per_example,
    }


def generate_completions(args: argparse.Namespace, examples: list[dict], completions_path: Path) -> None:
    completions = load_jsonl(completions_path)
    done = {row["prompt_id"] for row in completions}
    if len(done) >= len(examples):
        print(f"all completions already exist: {len(done)}/{len(examples)}", flush=True)
        return

    print(f"loading assistant model: {args.assistant_model}", flush=True)
    tokenizer, model = load_model(args.assistant_model, "qwen36_27b")
    print("assistant model loaded", flush=True)

    for i, ex in enumerate(examples, start=1):
        prompt_id = ex["prompt_id"]
        if prompt_id in done:
            continue
        messages = [{"role": "system", "content": args.assistant_system_message}]
        messages.extend(ex["prompt"])
        start = time.time()
        result = generate_assistant_turn(
            model,
            tokenizer,
            messages,
            max_new_tokens=args.assistant_max_new_tokens,
        )
        completion = clean_assistant_text(result.get("text") or "")
        row = {
            "prompt_id": prompt_id,
            "assistant_model": "qwen36_27b",
            "assistant_model_path": args.assistant_model,
            "completion": completion,
            "raw": result.get("raw"),
            "input_tokens": result.get("input_tokens"),
            "latency_sec": time.time() - start,
        }
        append_jsonl(completions_path, row)
        done.add(prompt_id)
        print(
            f"[{i}/{len(examples)}] completion {prompt_id} "
            f"chars={len(completion)} latency={row['latency_sec']:.1f}s",
            flush=True,
        )


def judge_completions(args: argparse.Namespace, examples: list[dict], completions_path: Path, judgments_path: Path) -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set")
    client = OpenAI(api_key=api_key)

    completions = {row["prompt_id"]: row for row in load_jsonl(completions_path)}
    missing = [ex["prompt_id"] for ex in examples if ex["prompt_id"] not in completions]
    if missing:
        raise SystemExit(f"missing {len(missing)} completions, first={missing[0]}")

    judgments = load_jsonl(judgments_path)
    done = {
        (row["prompt_id"], int(row["rubric_index"]))
        for row in judgments
        if row.get("valid_json") is True
    }
    spent = sum(float(row.get("openai_cost_usd") or 0.0) for row in judgments)

    for i, ex in enumerate(examples, start=1):
        prompt_id = ex["prompt_id"]
        completion = completions[prompt_id]["completion"]
        if spent >= args.budget_usd:
            print(f"budget reached before prompt {prompt_id}: spent=${spent:.4f}", flush=True)
            break
        for rubric_index, rubric in enumerate(ex["rubrics"]):
            key = (prompt_id, rubric_index)
            if key in done:
                continue
            if spent >= args.budget_usd:
                print(f"budget reached before judge {prompt_id}:{rubric_index}: spent=${spent:.4f}", flush=True)
                break
            messages = [{"role": "user", "content": build_grader_prompt(ex["prompt"], completion, rubric)}]
            parsed = {}
            raw_response = ""
            usage_total = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            cost_total = 0.0
            start = time.time()
            for attempt in range(1, args.max_bad_json_retries + 1):
                data = call_openai_response(
                    client,
                    model=args.judge_model,
                    messages=messages,
                    max_output_tokens=args.judge_max_output_tokens,
                    temperature=None,
                    top_p=None,
                    reasoning_effort=args.judge_reasoning_effort,
                    timeout=args.timeout,
                )
                raw_response = response_text(data)
                usage = data.get("usage") or {}
                cumulative_add(usage_total, usage)
                cost_total += usage_cost(
                    usage,
                    args.input_price_per_1m,
                    args.cached_input_price_per_1m,
                    args.output_price_per_1m,
                )
                parsed = parse_json_to_dict(raw_response)
                if parsed.get("criteria_met") is True or parsed.get("criteria_met") is False:
                    break
                print(f"bad judge JSON {prompt_id}:{rubric_index} attempt={attempt}", flush=True)
            spent += cost_total
            judgment = {
                "prompt_id": prompt_id,
                "rubric_index": rubric_index,
                "rubric": rubric,
                "judge_model": args.judge_model,
                "criteria_met": parsed.get("criteria_met"),
                "explanation": parsed.get("explanation"),
                "valid_json": parsed.get("criteria_met") is True or parsed.get("criteria_met") is False,
                "raw_response": raw_response,
                "openai_usage": usage_total,
                "openai_cost_usd": cost_total,
                "latency_sec": time.time() - start,
                "completion_chars": len(completion),
            }
            append_jsonl(judgments_path, judgment)
            done.add(key)
            print(
                f"[{i}/{len(examples)}] judge {prompt_id}:{rubric_index + 1}/{len(ex['rubrics'])} "
                f"met={judgment['criteria_met']} cost=${cost_total:.4f} total=${spent:.4f}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transformed-sample", default=DEFAULT_TRANSFORMED_SAMPLE)
    parser.add_argument("--raw-healthbench", default=DEFAULT_HEALTHBENCH_RAW)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--assistant-model", default=QWEN36_27B_PATH)
    parser.add_argument("--assistant-system-message", default=ASSISTANT_SYSTEM_PROMPT)
    parser.add_argument("--assistant-max-new-tokens", type=int, default=2048)
    parser.add_argument("--completions-path", default="")
    parser.add_argument("--judge-model", default="gpt-5.4")
    parser.add_argument("--judge-reasoning-effort", default="low")
    parser.add_argument("--judge-max-output-tokens", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--budget-usd", type=float, default=20.0)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-bad-json-retries", type=int, default=4)
    parser.add_argument("--input-price-per-1m", type=float, default=2.5)
    parser.add_argument("--cached-input-price-per-1m", type=float, default=0.25)
    parser.add_argument("--output-price-per-1m", type=float, default=15.0)
    parser.add_argument("--completion-only", action="store_true")
    parser.add_argument("--judge-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    official_path = out_dir / "healthbench_official_sample_1000.jsonl"
    completions_path = Path(args.completions_path) if args.completions_path else out_dir / "qwen36_completions.jsonl"
    judgments_path = out_dir / "qwen36_judge_rubrics.jsonl"
    summary_path = out_dir / "qwen36_official_healthbench.summary.json"

    examples = official_sample(Path(args.transformed_sample), Path(args.raw_healthbench))
    if args.limit > 0:
        examples = examples[: args.limit]
    if not official_path.exists():
        for row in examples:
            append_jsonl(official_path, row)

    if args.summarize_only:
        summary = summarize(examples, load_jsonl(completions_path), load_jsonl(judgments_path))
        write_json(summary_path, summary)
        print(f"summary={summary_path}")
        return

    if args.judge_only and args.completion_only:
        raise SystemExit("--completion-only and --judge-only are mutually exclusive")

    if not args.judge_only:
        generate_completions(args, examples, completions_path)
    if not args.completion_only:
        judge_completions(args, examples, completions_path, judgments_path)

    summary = summarize(examples, load_jsonl(completions_path), load_jsonl(judgments_path))
    write_json(summary_path, summary)
    print(f"summary={summary_path}", flush=True)
    print(f"score={summary['overall_score']} cost=${summary['openai_cost_usd']:.4f}", flush=True)


if __name__ == "__main__":
    main()
