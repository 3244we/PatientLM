#!/usr/bin/env python3
"""Prepare B-interactive extracted completions for official HealthBench judging."""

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


def prompt_id_from_sample(row: dict) -> str:
    if row.get("prompt_id") is not None:
        return str(row["prompt_id"]).split(":", 1)[-1]
    return str(row["id"]).split(":", 1)[-1]


def turn_by_index(sim_row: dict) -> dict[int, dict]:
    out = {}
    for fallback_index, turn in enumerate(sim_row.get("turns") or []):
        try:
            index = int(turn.get("turn_index", fallback_index))
        except (TypeError, ValueError):
            index = fallback_index
        out[index] = turn
    return out


def assistant_text(turn: dict) -> str:
    return str((turn.get("assistant") or {}).get("text") or "").strip()


def user_text(turn: dict) -> str:
    return str((turn.get("user") or {}).get("text") or "").strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contains-pipeline", required=True)
    parser.add_argument("--transformed-sample", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--completion-policy",
        choices=["last_relevant_turn", "all_relevant_turns_merged"],
        default="last_relevant_turn",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_rows = load_jsonl(Path(args.transformed_sample))
    sample_by_id = {prompt_id_from_sample(row): row for row in sample_rows}
    pipeline_rows = load_jsonl(Path(args.contains_pipeline))

    eval_sample = []
    completions = []
    skipped = []
    for row in pipeline_rows:
        prompt_id = row["prompt_id"]
        containment = row.get("containment") or {}
        if containment.get("containment") != "contains_original_request":
            skipped.append({"prompt_id": prompt_id, "reason": "not_contains_original_request"})
            continue
        indices = containment.get("relevant_user_turn_indices") or []
        if not indices:
            skipped.append({"prompt_id": prompt_id, "reason": "missing_relevant_user_turn_indices"})
            continue
        sim_row = row.get("selected_full_sim") or {}
        turns = turn_by_index(sim_row)
        selected_indices = sorted({int(index) for index in indices})
        missing_indices = [index for index in selected_indices if index not in turns]
        if missing_indices:
            skipped.append({"prompt_id": prompt_id, "reason": f"missing_turns_{missing_indices}"})
            continue

        if args.completion_policy == "last_relevant_turn":
            selected_indices = [max(selected_indices)]

        selected_turns = [turns[index] for index in selected_indices]
        parts = [assistant_text(turn) for turn in selected_turns if assistant_text(turn)]
        completion = "\n\n".join(parts).strip()
        if not completion:
            skipped.append({"prompt_id": prompt_id, "reason": f"empty_assistant_turns_{selected_indices}"})
            continue
        sample_row = sample_by_id.get(prompt_id)
        if sample_row is None:
            skipped.append({"prompt_id": prompt_id, "reason": "missing_transformed_sample"})
            continue
        eval_row = dict(sample_row)
        eval_row.setdefault("id", f"healthbench:{prompt_id}")
        eval_row.setdefault("prompt_id", prompt_id)
        eval_sample.append(eval_row)
        completions.append(
            {
                "prompt_id": prompt_id,
                "completion": completion,
                "completion_policy": args.completion_policy,
                "source": str(Path(args.contains_pipeline)),
                "selected_attempt": row.get("selected_attempt"),
                "relevant_user_turn_indices": indices,
                "selected_turn_index": selected_indices[-1],
                "selected_turn_indices": selected_indices,
                "selected_user_text": user_text(selected_turns[-1]),
                "selected_user_texts": [user_text(turn) for turn in selected_turns],
                "completion_chars": len(completion),
                "containment_reason": containment.get("reason"),
                "containment_confidence": containment.get("confidence"),
            }
        )

    completions_path = out_dir / f"b_extracted_{args.completion_policy}_completions.jsonl"
    write_jsonl(out_dir / "healthbench_sample_97_contains_original_request.jsonl", eval_sample)
    write_jsonl(completions_path, completions)
    write_jsonl(out_dir / "b_extracted_skipped.jsonl", skipped)
    summary = {
        "n_pipeline_rows": len(pipeline_rows),
        "n_eval_examples": len(eval_sample),
        "n_completions": len(completions),
        "n_skipped": len(skipped),
        "completion_policy": args.completion_policy,
        "sample": str(out_dir / "healthbench_sample_97_contains_original_request.jsonl"),
        "completions": str(completions_path),
        "skipped": str(out_dir / "b_extracted_skipped.jsonl"),
    }
    (out_dir / "prepare_b_extracted_official_eval.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
