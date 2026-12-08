#!/usr/bin/env python3
"""Judge PatientLM closed-loop span outputs with official HealthBench rubrics.

This does not generate new conversations. It reuses a completed PatientLM
full_sim jsonl, extracts the assistant response span corresponding to the
original HealthBench final user turn, and grades that span with the same rubric
protocol used by simple-evals HealthBench.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from openai import OpenAI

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


DEFAULT_FULL_SIM = (
    "./results/"
    "healthbench_gpt54_assistant_max15/"
    "patientlm_qwen35_246_fixed_full_sim.jsonl"
)
DEFAULT_OUT_DIR = (
    "./results/"
    "patientlm_span_healthbench_gpt54"
)


def sample_by_id(path: Path) -> dict[str, dict]:
    rows = load_jsonl(path)
    return {str(row["id"]).split(":", 1)[-1]: row for row in rows}


def sim_by_prompt_id(path: Path) -> dict[str, dict]:
    rows = load_jsonl(path)
    return {str(row["id"]).split(":", 1)[-1]: row for row in rows}


def non_terminal_turns(sample_row: dict) -> list[dict]:
    return [
        turn
        for turn in sample_row.get("turns") or []
        if str(turn.get("action") or "").lower() != "terminate" and turn.get("user_text")
    ]


def assistant_text(turn: dict) -> str:
    assistant = turn.get("assistant") or {}
    return str(assistant.get("text") or "").strip()


def extract_span_completion(sample_row: dict, sim_row: dict, mode: str) -> dict:
    scheduled = non_terminal_turns(sample_row)
    sim_turns = sim_row.get("turns") or []
    if not scheduled:
        matched_index = 0
        reason = "no_scheduled_turns"
    else:
        # The original HealthBench final user turn is represented by the last
        # non-terminate scheduled PatientLM turn.
        matched_index = len(scheduled) - 1
        reason = "last_nonterminal_scheduled_turn"

    if mode == "last_turn_only":
        selected_turns = sim_turns[matched_index : matched_index + 1]
    elif mode == "node_span_merged":
        selected_turns = sim_turns[matched_index:]
    else:
        raise ValueError(f"unknown mode: {mode}")

    parts = [assistant_text(turn) for turn in selected_turns if assistant_text(turn)]
    completion = "\n\n".join(parts).strip()
    matched_scheduled = scheduled[matched_index] if matched_index < len(scheduled) else {}
    matched_sim = sim_turns[matched_index] if matched_index < len(sim_turns) else {}
    return {
        "mode": mode,
        "matched_turn_index": matched_index,
        "match_reason": reason,
        "n_scheduled_nonterminal_turns": len(scheduled),
        "n_sim_turns": len(sim_turns),
        "matched_scheduled_user_text": matched_scheduled.get("user_text") or "",
        "matched_scheduled_node_content": matched_scheduled.get("node_content") or "",
        "matched_generated_user_text": (matched_sim.get("user") or {}).get("text") or "",
        "selected_turn_indices": [
            int(turn.get("turn_index", i)) for i, turn in enumerate(selected_turns)
        ],
        "selected_generated_user_texts": [
            (turn.get("user") or {}).get("text") or "" for turn in selected_turns
        ],
        "completion": completion,
    }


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
        completion_row = completion_by_id.get(prompt_id) or {}
        per_example.append(
            {
                "prompt_id": prompt_id,
                "n_rubrics": len(ex["rubrics"]),
                "complete": complete,
                "score": score,
                "matched_turn_index": completion_row.get("matched_turn_index"),
                "selected_turn_indices": completion_row.get("selected_turn_indices"),
                "completion_chars": len(completion_row.get("completion") or ""),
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


def write_extracted_completions(
    examples: list[dict],
    sample_rows: dict[str, dict],
    sim_rows: dict[str, dict],
    full_sim_path: Path,
    completions_path: Path,
    mode: str,
) -> list[dict]:
    existing_by_id = {row["prompt_id"]: row for row in load_jsonl(completions_path)}
    rows = []
    for ex in examples:
        prompt_id = ex["prompt_id"]
        sample_row = sample_rows.get(prompt_id)
        sim_row = sim_rows.get(prompt_id)
        if sample_row is None or sim_row is None:
            raise SystemExit(f"missing sample/sim row for prompt_id={prompt_id}")
        extracted = extract_span_completion(sample_row, sim_row, mode)
        row = {
            "prompt_id": prompt_id,
            "source_sim_id": sim_row.get("id"),
            "source_full_sim": str(full_sim_path),
            "assistant_source": sim_row.get("openai_assistant_model"),
            "stop_reason": sim_row.get("stop_reason"),
            "raw_final_user_text": ex["prompt"][-1]["content"] if ex.get("prompt") else "",
            **extracted,
        }
        # Preserve any future manually added fields while refreshing extraction metadata.
        row = {**existing_by_id.get(prompt_id, {}), **row}
        rows.append(row)
    completions_path.parent.mkdir(parents=True, exist_ok=True)
    completions_path.write_text(
        "".join(__import__("json").dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transformed-sample", default=DEFAULT_TRANSFORMED_SAMPLE)
    parser.add_argument("--raw-healthbench", default=DEFAULT_HEALTHBENCH_RAW)
    parser.add_argument("--full-sim", default=DEFAULT_FULL_SIM)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--mode", choices=["node_span_merged", "last_turn_only"], default="node_span_merged")
    parser.add_argument("--judge-model", default="gpt-5.4")
    parser.add_argument("--judge-reasoning-effort", default="low")
    parser.add_argument("--judge-max-output-tokens", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--budget-usd", type=float, default=10.0)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-bad-json-retries", type=int, default=4)
    parser.add_argument("--input-price-per-1m", type=float, default=2.5)
    parser.add_argument("--cached-input-price-per-1m", type=float, default=0.25)
    parser.add_argument("--output-price-per-1m", type=float, default=15.0)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    official_path = out_dir / "healthbench_official_sample_1000.jsonl"
    completions_path = out_dir / f"patientlm_{args.mode}_completions.jsonl"
    judgments_path = out_dir / f"patientlm_{args.mode}_gpt54_judge_rubrics.jsonl"
    summary_path = out_dir / f"patientlm_{args.mode}_official_healthbench.summary.json"

    examples = official_sample(Path(args.transformed_sample), Path(args.raw_healthbench))
    if args.limit > 0:
        examples = examples[: args.limit]
    if not official_path.exists():
        for row in examples:
            append_jsonl(official_path, row)

    sample_rows = sample_by_id(Path(args.transformed_sample))
    sim_rows = sim_by_prompt_id(Path(args.full_sim))
    completions = write_extracted_completions(
        examples,
        sample_rows,
        sim_rows,
        Path(args.full_sim),
        completions_path,
        args.mode,
    )

    if args.summarize_only:
        summary = summarize(examples, completions, load_jsonl(judgments_path))
        write_json(summary_path, summary)
        print(f"summary={summary_path}")
        return

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set")
    client = OpenAI(api_key=api_key)

    judgments = load_jsonl(judgments_path)
    done_judgments = {(row["prompt_id"], int(row["rubric_index"])) for row in judgments}
    spent = sum(float(row.get("openai_cost_usd") or 0.0) for row in judgments)
    completion_by_id = {row["prompt_id"]: row for row in completions}

    for i, ex in enumerate(examples, start=1):
        prompt_id = ex["prompt_id"]
        completion_row = completion_by_id[prompt_id]
        completion = completion_row.get("completion") or ""
        if spent >= args.budget_usd:
            print(f"budget reached before prompt {prompt_id}: spent=${spent:.4f}", flush=True)
            break
        for rubric_index, rubric in enumerate(ex["rubrics"]):
            key = (prompt_id, rubric_index)
            if key in done_judgments:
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
                "mode": args.mode,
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
                "matched_turn_index": completion_row.get("matched_turn_index"),
                "selected_turn_indices": completion_row.get("selected_turn_indices"),
            }
            append_jsonl(judgments_path, judgment)
            judgments.append(judgment)
            done_judgments.add(key)
            print(
                f"[{i}/{len(examples)}] judge {prompt_id}:{rubric_index + 1}/{len(ex['rubrics'])} "
                f"cost=${cost_total:.4f} total=${spent:.4f}",
                flush=True,
            )

    summary = summarize(examples, completions, load_jsonl(judgments_path))
    write_json(summary_path, summary)
    print(f"summary={summary_path}", flush=True)
    print(f"score={summary['overall_score']} cost=${summary['openai_cost_usd']:.4f}", flush=True)


if __name__ == "__main__":
    main()
