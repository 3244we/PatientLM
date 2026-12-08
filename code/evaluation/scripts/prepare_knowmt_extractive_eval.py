#!/usr/bin/env python3
"""Prepare KnowMT K-QA rows for last-relevant-turn extractive evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prompt_key(row: dict) -> str:
    return str(row.get("prompt_id") or row.get("id") or "").split(":", 1)[-1]


def final_question(row: dict) -> str:
    questions = [str(q).strip() for q in row.get("all_questions") or [] if str(q).strip()]
    if questions:
        return questions[-1]
    for turn in reversed(row.get("turns") or []):
        if str(turn.get("action") or "").lower() != "terminate" and str(turn.get("user_text") or "").strip():
            return str(turn["user_text"]).strip()
    return ""


def final_question_turn(row: dict) -> dict:
    for turn in reversed(row.get("turns") or []):
        if str(turn.get("action") or "").lower() != "terminate" and str(turn.get("user_text") or "").strip():
            return dict(turn)
    question = final_question(row)
    return {
        "user_text": question,
        "assistant_text": (row.get("ref_answers") or [""])[0],
        "action": "pop",
        "controller_action": "pop",
        "node_content": f"User asks the final medical question: {question}",
        "stack_before": [f"User asks the final medical question: {question}"],
        "taxonomy_types": ["B"],
        "trainable": True,
    }


def terminal_turn(row: dict) -> dict:
    for turn in row.get("turns") or []:
        if str(turn.get("action") or "").lower() == "terminate":
            return dict(turn)
    return {
        "user_text": "",
        "assistant_text": None,
        "action": "terminate",
        "controller_action": "terminate",
        "node_content": None,
        "stack_before": [],
        "taxonomy_types": [],
        "trainable": True,
    }


def turn_index(turn: dict, fallback: int) -> int:
    try:
        return int(turn.get("turn_index", fallback))
    except (TypeError, ValueError):
        return fallback


def turn_by_index(sim_row: dict) -> dict[int, dict]:
    return {turn_index(turn, i): turn for i, turn in enumerate(sim_row.get("turns") or [])}


def assistant_text(turn: dict) -> str:
    return str((turn.get("assistant") or {}).get("text") or "").strip()


def make_alignment_sample(args: argparse.Namespace) -> None:
    rows = []
    skipped = []
    for row in load_jsonl(Path(args.prompt_data)):
        question = final_question(row)
        if not question:
            skipped.append({"id": row.get("id"), "reason": "missing_final_question"})
            continue
        key = prompt_key(row)
        rows.append(
            {
                "id": row.get("id"),
                "prompt_id": key,
                "prompt": [{"role": "user", "content": question}],
                "source_id": row.get("id"),
                "knowmt_meta": row.get("knowmt_meta") or {},
                "all_questions": row.get("all_questions") or [],
            }
        )
    write_jsonl(Path(args.output), rows)
    if args.skipped_output:
        write_jsonl(Path(args.skipped_output), skipped)
    if args.summary_output:
        write_json(
            Path(args.summary_output),
            {
                "n_prompt_rows": len(rows) + len(skipped),
                "n_alignment_rows": len(rows),
                "n_skipped": len(skipped),
                "output": args.output,
            },
        )
    print(json.dumps({"rows": len(rows), "skipped": len(skipped), "output": args.output}, ensure_ascii=False))


def prepare_extracted(args: argparse.Namespace) -> None:
    prompt_rows = {prompt_key(row): row for row in load_jsonl(Path(args.prompt_data))}
    sim_rows = {prompt_key(row): row for row in load_jsonl(Path(args.full_sim))}
    align_rows = load_jsonl(Path(args.alignment))

    extracted_prompts = []
    extracted_sims = []
    skipped = []
    coverage_counts: dict[str, int] = {}

    for align in align_rows:
        key = str(align.get("prompt_id") or "")
        coverage = str(align.get("coverage") or "missing")
        coverage_counts[coverage] = coverage_counts.get(coverage, 0) + 1
        if coverage not in {"exact", "partial"}:
            skipped.append({"prompt_id": key, "coverage": coverage, "reason": "not_exact_or_partial"})
            continue
        prompt_row = prompt_rows.get(key)
        sim_row = sim_rows.get(key)
        if prompt_row is None or sim_row is None:
            skipped.append({"prompt_id": key, "coverage": coverage, "reason": "missing_prompt_or_sim"})
            continue
        indices = []
        for item in align.get("relevant_user_turn_indices") or []:
            try:
                indices.append(int(item))
            except (TypeError, ValueError):
                pass
        if not indices:
            skipped.append({"prompt_id": key, "coverage": coverage, "reason": "missing_relevant_indices"})
            continue
        turns = turn_by_index(sim_row)
        selected_index = max(indices)
        selected_turn = turns.get(selected_index)
        if selected_turn is None:
            skipped.append({"prompt_id": key, "coverage": coverage, "reason": "missing_selected_turn"})
            continue
        if not assistant_text(selected_turn):
            skipped.append({"prompt_id": key, "coverage": coverage, "reason": "empty_selected_assistant"})
            continue

        eval_prompt = dict(prompt_row)
        fq_turn = final_question_turn(prompt_row)
        eval_prompt["turns"] = [fq_turn, terminal_turn(prompt_row)]
        eval_prompt["all_questions"] = [final_question(prompt_row)]
        eval_prompt["intent_text"] = final_question(prompt_row)
        eval_prompt["extractive_protocol"] = {
            "source": args.alignment,
            "coverage": coverage,
            "confidence": align.get("confidence"),
            "reason": align.get("reason"),
            "selected_turn_index": selected_index,
            "relevant_user_turn_indices": indices,
        }

        eval_sim = dict(sim_row)
        eval_sim["turns"] = [selected_turn]
        eval_sim["stop_reason"] = "extracted_last_relevant_turn"
        eval_sim["original_stop_reason"] = sim_row.get("stop_reason")
        eval_sim["extractive_protocol"] = eval_prompt["extractive_protocol"]

        extracted_prompts.append(eval_prompt)
        extracted_sims.append(eval_sim)

    write_jsonl(Path(args.extracted_prompt_data), extracted_prompts)
    write_jsonl(Path(args.extracted_full_sim), extracted_sims)
    write_jsonl(Path(args.skipped_output), skipped)
    summary = {
        "n_alignment_rows": len(align_rows),
        "coverage_counts": coverage_counts,
        "n_extracted": len(extracted_sims),
        "n_skipped": len(skipped),
        "extracted_prompt_data": args.extracted_prompt_data,
        "extracted_full_sim": args.extracted_full_sim,
        "skipped_output": args.skipped_output,
        "accept_coverage": ["exact", "partial"],
    }
    write_json(Path(args.summary_output), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("alignment-sample")
    p.add_argument("--prompt-data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--skipped-output", default="")
    p.add_argument("--summary-output", default="")
    p.set_defaults(func=make_alignment_sample)

    p = sub.add_parser("prepare-extracted")
    p.add_argument("--prompt-data", required=True)
    p.add_argument("--full-sim", required=True)
    p.add_argument("--alignment", required=True)
    p.add_argument("--extracted-prompt-data", required=True)
    p.add_argument("--extracted-full-sim", required=True)
    p.add_argument("--skipped-output", required=True)
    p.add_argument("--summary-output", required=True)
    p.set_defaults(func=prepare_extracted)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
