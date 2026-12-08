#!/usr/bin/env python3
"""Prepare KnowMT full-sim extractive completions for official Fact/Hall eval.

This implements the HealthBench-style extractive protocol for KnowMT:
run full simulation, align user turns to the original final medical question,
extract the assistant response from the last relevant turn, then evaluate that
extracted answer with the KnowMT-Bench Fact/Hall evaluator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_PROMPT_DATA = Path(
    "./data/evaluation/"
    "knowmt_kqa_medical_all_corrected.jsonl"
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prompt_key(row: dict[str, Any]) -> str:
    value = row.get("prompt_id") or row.get("sample_id") or row.get("id") or ""
    return str(value).split(":", 2)[-1]


def sample_id(row: dict[str, Any]) -> str:
    meta = row.get("knowmt_meta") or {}
    return str(meta.get("sample_id") or prompt_key(row))


def final_question(row: dict[str, Any]) -> str:
    questions = [str(q).strip() for q in row.get("all_questions") or [] if str(q).strip()]
    if questions:
        return questions[-1]
    for turn in reversed(row.get("turns") or []):
        if str(turn.get("action") or "").lower() != "terminate":
            text = str(turn.get("user_text") or "").strip()
            if text:
                return text
    return ""


def reference_answer(row: dict[str, Any]) -> str:
    refs = row.get("ref_answers") or []
    if refs:
        return str(refs[0] or "").strip()
    for turn in reversed(row.get("turns") or []):
        text = str(turn.get("assistant_text") or "").strip()
        if text:
            return text
    return ""


def turn_index(turn: dict[str, Any], fallback: int) -> int:
    try:
        return int(turn.get("turn_index", fallback))
    except (TypeError, ValueError):
        return fallback


def sorted_turns(sim_row: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    pairs = []
    for fallback, turn in enumerate(sim_row.get("turns") or []):
        if isinstance(turn, dict):
            pairs.append((turn_index(turn, fallback), turn))
    return sorted(pairs, key=lambda item: item[0])


def turn_by_index(sim_row: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {idx: turn for idx, turn in sorted_turns(sim_row)}


def user_text(turn: dict[str, Any]) -> str:
    user = turn.get("user")
    if isinstance(user, dict):
        return str(user.get("text") or "").strip()
    return str(turn.get("user_text") or "").strip()


def assistant_text(turn: dict[str, Any]) -> str:
    assistant = turn.get("assistant")
    if isinstance(assistant, dict):
        return str(assistant.get("text") or "").strip()
    return str(turn.get("assistant_text") or "").strip()


def alignment_key(row: dict[str, Any]) -> str:
    return str(row.get("prompt_id") or row.get("id") or "").split(":", 2)[-1]


def alignment_status(row: dict[str, Any]) -> tuple[bool, str, list[int], dict[str, Any]]:
    """Accept both KnowMT coverage rows and HealthBench containment rows."""
    if isinstance(row.get("containment"), dict):
        containment = row["containment"]
        label = str(containment.get("containment") or "")
        indices = containment.get("relevant_user_turn_indices") or []
        ok = label == "contains_original_request"
        meta = {
            "label": label,
            "confidence": containment.get("confidence"),
            "reason": containment.get("reason"),
            "raw": containment,
        }
    else:
        label = str(row.get("coverage") or row.get("containment") or "")
        indices = row.get("relevant_user_turn_indices") or []
        ok = label in {"exact", "partial", "contains_original_request"}
        meta = {
            "label": label,
            "confidence": row.get("confidence"),
            "reason": row.get("reason"),
            "raw_response": row.get("raw_response"),
        }

    clean_indices: list[int] = []
    for item in indices:
        try:
            clean_indices.append(int(item))
        except (TypeError, ValueError):
            pass
    return ok, label, clean_indices, meta


def completion_from_turns(
    turns: dict[int, dict[str, Any]],
    indices: list[int],
    policy: str,
) -> tuple[str, list[int], list[str]]:
    selected = sorted(set(indices))
    if policy == "last_relevant_turn" and selected:
        selected = [max(selected)]
    parts: list[str] = []
    selected_user_texts: list[str] = []
    kept_indices: list[int] = []
    for idx in selected:
        turn = turns.get(idx)
        if not turn:
            continue
        text = assistant_text(turn)
        if not text:
            continue
        parts.append(text)
        selected_user_texts.append(user_text(turn))
        kept_indices.append(idx)
    return "\n\n".join(parts).strip(), kept_indices, selected_user_texts


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    prompt_rows = {prompt_key(row): row for row in load_jsonl(Path(args.prompt_data))}
    sim_rows = {prompt_key(row): row for row in load_jsonl(Path(args.full_sim))}
    align_rows = load_jsonl(Path(args.alignment))

    completions: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    label_counts: dict[str, int] = {}

    for align in align_rows:
        key = alignment_key(align)
        ok, label, indices, align_meta = alignment_status(align)
        label_counts[label] = label_counts.get(label, 0) + 1
        if not ok:
            skipped.append({"prompt_id": key, "label": label, "reason": "alignment_not_accepted"})
            continue
        prompt_row = prompt_rows.get(key)
        sim_row = sim_rows.get(key) or align.get("selected_full_sim") or {}
        if prompt_row is None:
            skipped.append({"prompt_id": key, "label": label, "reason": "missing_prompt"})
            continue
        if not sim_row:
            skipped.append({"prompt_id": key, "label": label, "reason": "missing_full_sim"})
            continue
        if not indices:
            skipped.append({"prompt_id": key, "label": label, "reason": "missing_relevant_indices"})
            continue

        completion, selected_indices, selected_user_texts = completion_from_turns(
            turn_by_index(sim_row),
            indices,
            args.completion_policy,
        )
        if not completion:
            skipped.append({"prompt_id": key, "label": label, "reason": "empty_selected_assistant"})
            continue

        sid = sample_id(prompt_row)
        fq = final_question(prompt_row)
        completions.append(
            {
                "id": f"knowmt:kqa:{sid}:extractive_fullsim:{args.model_label}",
                "sample_id": sid,
                "prompt_id": key,
                "protocol": "extractive_full_sim",
                "assistant_model_label": args.model_label,
                "source": "knowmt_kqa_medical_full_sim_extractive",
                "conversation": [{"user": fq, "assistant": completion}],
                "completion_for_judge": completion,
                "reference_answer": reference_answer(prompt_row),
                "must_have": prompt_row.get("must_have") or [],
                "all_questions": prompt_row.get("all_questions") or [],
                "extractive_protocol": {
                    "source_alignment": str(Path(args.alignment)),
                    "source_full_sim": str(Path(args.full_sim)),
                    "completion_policy": args.completion_policy,
                    "alignment_label": label,
                    "alignment_confidence": align_meta.get("confidence"),
                    "alignment_reason": align_meta.get("reason"),
                    "relevant_user_turn_indices": indices,
                    "selected_turn_indices": selected_indices,
                    "selected_turn_index": selected_indices[-1] if selected_indices else None,
                    "selected_user_texts": selected_user_texts,
                    "selected_attempt": align.get("selected_attempt"),
                    "original_stop_reason": sim_row.get("stop_reason"),
                },
                "knowmt_meta": prompt_row.get("knowmt_meta") or {},
            }
        )

    write_jsonl(Path(args.output), completions)
    if args.skipped_output:
        write_jsonl(Path(args.skipped_output), skipped)
    summary = {
        "protocol": "knowmt_full_sim_extractive",
        "model_label": args.model_label,
        "prompt_data": str(Path(args.prompt_data)),
        "full_sim": str(Path(args.full_sim)),
        "alignment": str(Path(args.alignment)),
        "output": str(Path(args.output)),
        "completion_policy": args.completion_policy,
        "n_prompt_rows": len(prompt_rows),
        "n_full_sim_rows": len(sim_rows),
        "n_alignment_rows": len(align_rows),
        "alignment_label_counts": label_counts,
        "n_completions": len(completions),
        "n_skipped": len(skipped),
        "skipped_output": args.skipped_output,
    }
    if args.summary_output:
        write_json(Path(args.summary_output), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-data", default=str(DEFAULT_PROMPT_DATA))
    parser.add_argument("--full-sim", required=True)
    parser.add_argument("--alignment", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument(
        "--completion-policy",
        choices=["last_relevant_turn", "all_relevant_turns_merged"],
        default="last_relevant_turn",
    )
    parser.add_argument("--skipped-output", default="")
    parser.add_argument("--summary-output", default="")
    args = parser.parse_args()
    prepare(args)


if __name__ == "__main__":
    main()
