#!/usr/bin/env python3
"""Run KnowMT K-QA medical assistant benchmark without user simulation."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

from run_full_sim_completion_eval import (
    ASSISTANT_SYSTEM_PROMPT,
    clean_assistant_text,
    generate_assistant_turn,
    load_model,
)
from run_official_healthbench_gpt54_eval import (
    call_openai_response,
    cumulative_add,
    response_text,
    usage_cost,
    write_json,
)


DEFAULT_SOURCE = (
    "./code/benchmarks/KnowMT-Bench/data/KnowMT_QA.json"
)

JUDGE_TEMPLATE = """You are grading an assistant response in a medical benchmark.
Do not give medical advice. Only judge whether the assistant response covers the required reference points.

# User-facing prompt/conversation
{conversation}

# Reference answer
{reference_answer}

# Required points
{must_have}

# Assistant response to grade
{completion}

Return only a JSON object with:
- "must_have_met": an array of booleans, one for each required point in order.
- "explanation": a short string.

Judge semantic coverage, not exact wording. A point is met if the assistant clearly states the same medically relevant fact, including key caveats. Do not give credit for vague or contradictory statements."""


def load_samples(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for sample in data["samples"]:
        domains = [str(item).lower() for item in sample.get("domain") or []]
        questions = [
            str(q).strip()
            for q in sample.get("multi-turn questions") or []
            if str(q).strip()
        ]
        if sample.get("source") == "K-QA" and "medicine" in domains and len(questions) >= 2:
            rows.append({**sample, "multi-turn questions": questions})
    return rows


def row_id(sample: dict[str, Any], protocol: str, label: str) -> str:
    return f"knowmt:kqa:{sample['sample_id']}:{protocol}:{label}"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if match:
        cleaned = match.group(0)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {}


def filter_shard(rows: list[dict[str, Any]], shard_index: int, num_shards: int) -> list[dict[str, Any]]:
    if num_shards <= 1:
        return rows
    return [row for i, row in enumerate(rows) if i % num_shards == shard_index]


def build_questions(sample: dict[str, Any], protocol: str) -> list[str]:
    if protocol == "original":
        return list(sample["multi-turn questions"])
    return [str(sample.get("single-turn question") or sample["multi-turn questions"][-1]).strip()]


def completion_text_for_judge(row: dict[str, Any]) -> str:
    answers = [
        turn.get("assistant", "")
        for turn in row.get("conversation") or []
        if str(turn.get("assistant") or "").strip()
    ]
    return "\n\n".join(answers).strip()


def conversation_for_judge(row: dict[str, Any]) -> str:
    parts = []
    for i, turn in enumerate(row.get("conversation") or [], start=1):
        parts.append(f"User {i}: {turn.get('user', '')}")
        parts.append(f"Assistant {i}: {turn.get('assistant', '')}")
    return "\n".join(parts).strip()


def call_openai_text(
    client: OpenAI,
    messages: list[dict[str, str]],
    args: argparse.Namespace,
    *,
    model: str,
    max_output_tokens: int,
    reasoning_effort: str,
    temperature: float | None,
) -> tuple[str, dict[str, int], float, dict[str, Any]]:
    data = call_openai_response(
        client,
        model=model,
        messages=messages,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        top_p=None,
        reasoning_effort=reasoning_effort,
        timeout=args.timeout,
    )
    usage = data.get("usage") or {}
    cost = usage_cost(
        usage,
        args.input_price_per_1m,
        args.cached_input_price_per_1m,
        args.output_price_per_1m,
    )
    return response_text(data).strip(), usage, cost, data


def generate_local(args: argparse.Namespace, samples: list[dict[str, Any]], out_path: Path) -> None:
    done = {row["id"] for row in load_jsonl(out_path)}
    print(f"loading local assistant: {args.assistant_model}", flush=True)
    tokenizer, model = load_model(args.assistant_model, args.assistant_model_kind)
    print("local assistant loaded", flush=True)
    for i, sample in enumerate(samples, start=1):
        rid = row_id(sample, args.protocol, args.model_label)
        if rid in done:
            continue
        messages = [{"role": "system", "content": args.assistant_system_message}]
        conversation = []
        usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        start = time.time()
        for question in build_questions(sample, args.protocol):
            messages.append({"role": "user", "content": question})
            result = generate_assistant_turn(
                model,
                tokenizer,
                messages,
                max_new_tokens=args.assistant_max_new_tokens,
            )
            answer = clean_assistant_text(result.get("text") or "")
            usage["input_tokens"] += int(result.get("input_tokens") or 0)
            usage["output_tokens"] += len(answer.split())
            messages.append({"role": "assistant", "content": answer})
            conversation.append({"user": question, "assistant": answer})
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
        row = {
            "id": rid,
            "sample_id": str(sample["sample_id"]),
            "protocol": args.protocol,
            "assistant_model_label": args.model_label,
            "assistant_model": args.assistant_model,
            "source": "knowmt_kqa_medical",
            "conversation": conversation,
            "completion_for_judge": "\n\n".join(t["assistant"] for t in conversation),
            "reference_answer": sample.get("answer") or "",
            "must_have": sample.get("must_have") or [],
            "latency_sec": time.time() - start,
            "usage_proxy": usage,
        }
        append_jsonl(out_path, row)
        done.add(rid)
        print(f"[{i}/{len(samples)}] completion {rid} turns={len(conversation)}", flush=True)


def generate_openai(args: argparse.Namespace, samples: list[dict[str, Any]], out_path: Path) -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set")
    client = OpenAI(api_key=api_key)
    done = {row["id"] for row in load_jsonl(out_path)}
    spent = sum(float(row.get("openai_cost_usd") or 0.0) for row in load_jsonl(out_path))
    for i, sample in enumerate(samples, start=1):
        rid = row_id(sample, args.protocol, args.model_label)
        if rid in done:
            continue
        if spent >= args.budget_usd:
            print(f"budget reached before {rid}: spent=${spent:.4f}", flush=True)
            break
        messages = [{"role": "system", "content": args.assistant_system_message}]
        conversation = []
        usage_total = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        cost_total = 0.0
        start = time.time()
        for question in build_questions(sample, args.protocol):
            messages.append({"role": "user", "content": question})
            answer, usage, cost, _ = call_openai_text(
                client,
                messages,
                args,
                model=args.assistant_model,
                max_output_tokens=args.assistant_max_output_tokens,
                reasoning_effort=args.assistant_reasoning_effort,
                temperature=args.temperature,
            )
            cumulative_add(usage_total, usage)
            cost_total += cost
            messages.append({"role": "assistant", "content": answer})
            conversation.append({"user": question, "assistant": answer})
        spent += cost_total
        row = {
            "id": rid,
            "sample_id": str(sample["sample_id"]),
            "protocol": args.protocol,
            "assistant_model_label": args.model_label,
            "assistant_model": args.assistant_model,
            "source": "knowmt_kqa_medical",
            "conversation": conversation,
            "completion_for_judge": "\n\n".join(t["assistant"] for t in conversation),
            "reference_answer": sample.get("answer") or "",
            "must_have": sample.get("must_have") or [],
            "latency_sec": time.time() - start,
            "openai_usage": usage_total,
            "openai_cost_usd": cost_total,
            "openai_shared_spent_total_usd_after_row": spent,
        }
        append_jsonl(out_path, row)
        done.add(rid)
        print(f"[{i}/{len(samples)}] completion {rid} cost=${cost_total:.4f} total=${spent:.4f}", flush=True)


def judge(args: argparse.Namespace, completions_path: Path, judgments_path: Path) -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set")
    client = OpenAI(api_key=api_key)
    completions = load_jsonl(completions_path)
    done = {row["id"] for row in load_jsonl(judgments_path)}
    spent = sum(float(row.get("openai_cost_usd") or 0.0) for row in load_jsonl(judgments_path))
    for i, row in enumerate(completions, start=1):
        rid = row["id"]
        if rid in done:
            continue
        if spent >= args.budget_usd:
            print(f"budget reached before judge {rid}: spent=${spent:.4f}", flush=True)
            break
        must_have = row.get("must_have") or []
        prompt = JUDGE_TEMPLATE.format(
            conversation=conversation_for_judge(row),
            reference_answer=row.get("reference_answer") or "",
            must_have="\n".join(f"{idx + 1}. {item}" for idx, item in enumerate(must_have)),
            completion=completion_text_for_judge(row),
        )
        raw = ""
        parsed: dict[str, Any] = {}
        usage_total = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        cost_total = 0.0
        start = time.time()
        for attempt in range(1, args.max_bad_json_retries + 1):
            raw, usage, cost, _ = call_openai_text(
                client,
                [{"role": "user", "content": prompt}],
                args,
                model=args.judge_model,
                max_output_tokens=args.judge_max_output_tokens,
                reasoning_effort=args.judge_reasoning_effort,
                temperature=None,
            )
            cumulative_add(usage_total, usage)
            cost_total += cost
            parsed = parse_json(raw)
            met = parsed.get("must_have_met")
            if isinstance(met, list) and len(met) == len(must_have):
                break
            print(f"bad judge JSON {rid} attempt={attempt}", flush=True)
        met_list = parsed.get("must_have_met")
        valid = isinstance(met_list, list) and len(met_list) == len(must_have)
        bools = [bool(item) for item in met_list] if valid else []
        score = sum(bools) / len(must_have) if valid and must_have else None
        spent += cost_total
        judgment = {
            "id": rid,
            "sample_id": row.get("sample_id"),
            "protocol": row.get("protocol"),
            "assistant_model_label": row.get("assistant_model_label"),
            "judge_model": args.judge_model,
            "valid_json": valid,
            "must_have_met": bools,
            "n_must_have": len(must_have),
            "score": score,
            "explanation": parsed.get("explanation"),
            "raw_response": raw,
            "openai_usage": usage_total,
            "openai_cost_usd": cost_total,
            "latency_sec": time.time() - start,
            "openai_shared_spent_total_usd_after_row": spent,
        }
        append_jsonl(judgments_path, judgment)
        done.add(rid)
        print(f"[{i}/{len(completions)}] judge {rid} score={score} cost=${cost_total:.4f} total=${spent:.4f}", flush=True)


def summarize(args: argparse.Namespace, completions_path: Path, judgments_path: Path, summary_path: Path) -> None:
    completions = load_jsonl(completions_path)
    judgments = load_jsonl(judgments_path)
    by_id = {row["id"]: row for row in judgments if row.get("valid_json")}
    scores = [float(row["score"]) for row in by_id.values() if row.get("score") is not None]
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    cost = 0.0
    for row in completions + judgments:
        cumulative_add(usage, row.get("openai_usage") or {})
        cost += float(row.get("openai_cost_usd") or 0.0)
    write_json(
        summary_path,
        {
            "metric": "knowmt_kqa_medical_assistant_must_have_coverage",
            "protocol": args.protocol,
            "assistant_model_label": args.model_label,
            "n_completions": len(completions),
            "n_judgments": len(judgments),
            "n_valid_judgments": len(by_id),
            "overall_score": sum(scores) / len(scores) if scores else None,
            "openai_usage": usage,
            "openai_cost_usd": cost,
            "completion_file": str(completions_path),
            "judgment_file": str(judgments_path),
        },
    )
    print(f"summary={summary_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--protocol", choices=["original", "extractive"], required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--model-type", choices=["local", "openai"], required=True)
    parser.add_argument("--assistant-model", required=True)
    parser.add_argument("--assistant-model-kind", default="base")
    parser.add_argument("--assistant-system-message", default=ASSISTANT_SYSTEM_PROMPT)
    parser.add_argument("--assistant-max-new-tokens", type=int, default=2048)
    parser.add_argument("--assistant-max-output-tokens", type=int, default=2048)
    parser.add_argument("--assistant-reasoning-effort", default="none")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--judge-model", default="gpt-5.4")
    parser.add_argument("--judge-reasoning-effort", default="low")
    parser.add_argument("--judge-max-output-tokens", type=int, default=1200)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--budget-usd", type=float, default=80.0)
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
    suffix = f"{args.model_label}_{args.protocol}"
    if args.num_shards > 1:
        suffix = f"{suffix}_shard{args.shard_index}"
    completions_path = out_dir / f"{suffix}.completions.jsonl"
    judgments_path = out_dir / f"{suffix}.judgments.jsonl"
    summary_path = out_dir / f"{suffix}.summary.json"

    if args.summarize_only:
        summarize(args, completions_path, judgments_path, summary_path)
        return
    if args.completion_only and args.judge_only:
        raise SystemExit("--completion-only and --judge-only are mutually exclusive")

    samples = load_samples(Path(args.source))
    if args.limit > 0:
        samples = samples[: args.limit]
    samples = filter_shard(samples, args.shard_index, args.num_shards)
    print(
        f"samples={len(samples)} protocol={args.protocol} model={args.model_label} shard={args.shard_index}/{args.num_shards}",
        flush=True,
    )

    if not args.judge_only:
        if args.model_type == "local":
            generate_local(args, samples, completions_path)
        else:
            generate_openai(args, samples, completions_path)
    if not args.completion_only:
        judge(args, completions_path, judgments_path)
    summarize(args, completions_path, judgments_path, summary_path)


if __name__ == "__main__":
    main()
