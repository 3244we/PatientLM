#!/usr/bin/env python3
"""Label HealthBench full-sim rows for extractive evaluation.

This script does not generate new dialogues. It uses a completed realtime
full_sim file, checks which simulated user turns contain the original
HealthBench final request, and writes a contains pipeline compatible with
prepare_b_extracted_official_eval.py.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from run_full_sim_completion_eval import clean_assistant_text, generate_chat, load_jsonl, load_model, write_json
from extract_b_relevant_turns_qwen36 import final_user_text, user_turn_text


EXTRACTOR_SYSTEM = (
    "You are a strict alignment extractor. Decide only whether the simulated USER turns "
    "contain the same substantive question/request as the original final user request. "
    "Do not judge assistant quality. Do not use assistant answers to infer user intent."
)


EXTRACTOR_PROMPT = """
Original final user request:
{final_user}

Simulated conversation USER turns:
{user_turns}

Task:
Decide whether the simulated user turns contain the original final user request.

Labels:
- contains_original_request: the user turns ask the same core final question/request, even if phrased differently or split across turns. Minor missing details are acceptable if the assistant can still answer the original request.
- not_contains_original_request: the user turns never ask the core final question/request, or drift into a materially different task.

Rules:
- Base the decision only on simulated USER turns.
- Do not infer intent from assistant responses.
- If the topic is related but the actual task changes, use not_contains_original_request.
- If multiple user turns together contain the request, include all relevant turn indices.
- If unsure whether enough of the original request was asked, use not_contains_original_request.

Return strict JSON only:
{{
  "containment": "contains_original_request|not_contains_original_request",
  "relevant_user_turn_indices": [0],
  "confidence": "high|medium|low",
  "reason": "short reason"
}}
""".strip()


def parse_extractor_json(text: str) -> dict:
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
        return {
            "containment": "not_contains_original_request",
            "relevant_user_turn_indices": [],
            "confidence": "low",
            "reason": f"parse_error: {text[:240]}",
        }
    containment = data.get("containment")
    if containment not in {"contains_original_request", "not_contains_original_request"}:
        containment = "not_contains_original_request"
    indices = data.get("relevant_user_turn_indices")
    if indices is None:
        indices = data.get("relevant_user_indices")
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
        "containment": containment,
        "relevant_user_turn_indices": sorted(set(clean_indices)),
        "confidence": confidence,
        "reason": str(data.get("reason") or "").strip(),
    }


def by_prompt_id(path: Path, key: str = "id") -> dict[str, dict]:
    return {str(row[key]).split(":", 1)[-1]: row for row in load_jsonl(path)}


def run_extractor(ex: dict, sim_row: dict, model, tokenizer, max_new_tokens: int) -> dict:
    prompt = EXTRACTOR_PROMPT.format(final_user=final_user_text(ex), user_turns=user_turn_text(sim_row))
    raw, input_tokens, latency = generate_chat(
        model,
        tokenizer,
        [{"role": "system", "content": EXTRACTOR_SYSTEM}, {"role": "user", "content": prompt}],
        model_kind="qwen36_27b",
        next_role="assistant",
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    raw_clean = clean_assistant_text(raw)
    return {
        **parse_extractor_json(raw_clean),
        "raw_response": raw_clean,
        "input_tokens": input_tokens,
        "latency_sec": latency,
    }


def summarize(rows: list[dict]) -> dict:
    counts: dict[str, int] = {}
    relevant_counts = []
    for row in rows:
        containment = (row.get("containment") or {}).get("containment", "not_contains_original_request")
        counts[containment] = counts.get(containment, 0) + 1
        relevant_counts.append(len((row.get("containment") or {}).get("relevant_user_turn_indices") or []))
    n = len(rows)
    contains = counts.get("contains_original_request", 0)
    return {
        "n": n,
        "containment_counts": dict(sorted(counts.items())),
        "contains_original_request": contains,
        "contains_rate": contains / n if n else None,
        "mean_relevant_turn_count": sum(relevant_counts) / len(relevant_counts) if relevant_counts else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-sample", required=True)
    parser.add_argument("--full-sim", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--extractor-model", required=True)
    parser.add_argument("--extractor-max-new-tokens", type=int, default=192)
    parser.add_argument("--limit", type=int, default=-1)
    args = parser.parse_args()

    examples = load_jsonl(Path(args.official_sample))
    if args.limit > 0:
        examples = examples[: args.limit]
    sim_rows = by_prompt_id(Path(args.full_sim), "id")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {str(row["prompt_id"]) for row in load_jsonl(out_path)}

    print(f"loading extractor: {args.extractor_model}", flush=True)
    tokenizer, model = load_model(args.extractor_model, "qwen36_27b")
    print("extractor loaded", flush=True)

    with out_path.open("a", encoding="utf-8") as f:
        for index, ex in enumerate(examples, start=1):
            prompt_id = str(ex["prompt_id"]).split(":", 1)[-1]
            if prompt_id in done:
                continue
            sim_row = sim_rows.get(prompt_id)
            if sim_row is None:
                containment = {
                    "containment": "not_contains_original_request",
                    "relevant_user_turn_indices": [],
                    "confidence": "low",
                    "reason": "missing_full_sim",
                }
                selected = {}
            else:
                containment = run_extractor(ex, sim_row, model, tokenizer, args.extractor_max_new_tokens)
                selected = sim_row
            row = {
                "prompt_id": prompt_id,
                "containment": containment,
                "selected_attempt": 0,
                "selected_full_sim": selected,
                "source_full_sim": args.full_sim,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            done.add(prompt_id)
            print(
                f"[{index}/{len(examples)}] prompt_id={prompt_id} "
                f"containment={containment.get('containment')} indices={containment.get('relevant_user_turn_indices')}",
                flush=True,
            )

    rows = load_jsonl(out_path)
    write_json(Path(args.summary_output), summarize(rows))
    print(f"summary={args.summary_output}", flush=True)


if __name__ == "__main__":
    main()
