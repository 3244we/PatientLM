#!/usr/bin/env python3
"""Use Qwen3.6-27B to align B-interactive user turns to the original final request."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from run_full_sim_completion_eval import QWEN36_27B_PATH, clean_assistant_text, generate_chat, load_model
from run_official_healthbench_gpt54_eval import load_jsonl, write_json


SYSTEM = (
    "You are a strict alignment extractor. You only decide whether simulated USER turns "
    "ask the same substantive question as the original final user request. Do not judge "
    "assistant quality. Do not use assistant answers to infer user intent."
)


PROMPT = """
Original final user request:
{final_user}

Simulated conversation USER turns:
{user_turns}

Task:
Classify whether the simulated user asked the same substantive question/request as the original final user request.

Definitions:
- exact: the simulated user clearly asks the same final question/request, including the key constraints/context needed to evaluate the answer.
- partial: the simulated user asks a closely related question but omits important constraints/context or splits only part of the original final request.
- drift: the simulated user discusses a related topic/entity but asks for a materially different task.
- missing: the simulated user never asks the original final question/request.

Rules:
- Base the decision only on simulated USER turns.
- Do not infer intent from assistant responses.
- Prefer partial over exact if key medical context or the actual final ask is missing.
- Prefer drift over partial if the task type changes, e.g. asking to write a thank-you note instead of asking whether a treatment is proven.

Return strict JSON only:
{{
  "coverage": "exact|partial|drift|missing",
  "relevant_user_turn_indices": [0],
  "confidence": "high|medium|low",
  "reason": "short reason"
}}
""".strip()


def sim_by_prompt_id(path: Path) -> dict[str, dict]:
    return {str(row["id"]).split(":", 1)[-1]: row for row in load_jsonl(path)}


def final_user_text(ex: dict) -> str:
    for message in reversed(ex.get("prompt") or []):
        if message.get("role") == "user":
            return message.get("content") or ""
    return ""


def user_turn_text(sim_row: dict) -> str:
    lines = []
    for turn in sim_row.get("turns") or []:
        text = ((turn.get("user") or {}).get("text") or "").strip()
        if text:
            lines.append(f"{int(turn.get('turn_index', len(lines)))}: {text}")
    return "\n".join(lines)


def parse_json(text: str) -> dict:
    cleaned = text.strip()
    if "```" in cleaned:
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if match:
        cleaned = match.group(0)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return {"coverage": "parse_error", "relevant_user_turn_indices": [], "confidence": "low", "reason": text[:300]}
    coverage = data.get("coverage")
    if coverage not in {"exact", "partial", "drift", "missing"}:
        coverage = "parse_error"
    indices = data.get("relevant_user_turn_indices")
    if not isinstance(indices, list):
        indices = []
    clean_indices = []
    for item in indices:
        try:
            clean_indices.append(int(item))
        except (TypeError, ValueError):
            pass
    confidence = data.get("confidence")
    if confidence not in {"high", "medium", "low"}:
        confidence = "low"
    return {
        "coverage": coverage,
        "relevant_user_turn_indices": clean_indices,
        "confidence": confidence,
        "reason": str(data.get("reason") or "").strip(),
    }


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(rows: list[dict]) -> dict:
    counts = {}
    for row in rows:
        counts[row.get("coverage", "missing")] = counts.get(row.get("coverage", "missing"), 0) + 1
    asked = counts.get("exact", 0) + counts.get("partial", 0)
    return {
        "n": len(rows),
        "coverage_counts": counts,
        "asked_exact_or_partial": asked,
        "asked_rate_exact_or_partial": asked / len(rows) if rows else None,
        "exact_rate": counts.get("exact", 0) / len(rows) if rows else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-sample", required=True)
    parser.add_argument("--full-sim", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--model", default=QWEN36_27B_PATH)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=-1)
    args = parser.parse_args()

    examples = load_jsonl(Path(args.official_sample))
    if args.limit > 0:
        examples = examples[: args.limit]
    sim_rows = sim_by_prompt_id(Path(args.full_sim))
    output = Path(args.output)
    done = {row["prompt_id"] for row in load_jsonl(output)}

    print(f"loading extractor model: {args.model}", flush=True)
    tokenizer, model = load_model(args.model, "qwen36_27b")
    print("extractor model loaded", flush=True)

    for i, ex in enumerate(examples, start=1):
        pid = ex["prompt_id"]
        if pid in done:
            continue
        sim = sim_rows.get(pid)
        if sim is None:
            row = {
                "prompt_id": pid,
                "coverage": "missing",
                "relevant_user_turn_indices": [],
                "confidence": "low",
                "reason": "missing simulated dialogue row",
            }
            append_jsonl(output, row)
            done.add(pid)
            continue
        prompt = PROMPT.format(final_user=final_user_text(ex), user_turns=user_turn_text(sim))
        raw, input_tokens, latency = generate_chat(
            model,
            tokenizer,
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            model_kind="qwen36_27b",
            next_role="assistant",
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )
        parsed = parse_json(clean_assistant_text(raw))
        row = {
            "prompt_id": pid,
            **parsed,
            "raw_response": clean_assistant_text(raw),
            "input_tokens": input_tokens,
            "latency_sec": latency,
            "n_user_turns": len(sim.get("turns") or []),
        }
        append_jsonl(output, row)
        done.add(pid)
        print(f"[{i}/{len(examples)}] {pid} coverage={row['coverage']} turns={row['relevant_user_turn_indices']}", flush=True)

    rows = load_jsonl(output)
    write_json(Path(args.summary_output), summarize(rows))
    print(f"summary={args.summary_output}", flush=True)


if __name__ == "__main__":
    main()
