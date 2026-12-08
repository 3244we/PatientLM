#!/usr/bin/env python3
"""Summarize User Role Adherence probes."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path


DEFAULT_DATA = (
    "./data/evaluation/"
    "role_adherence_commonsenseqa_100_with_qwen_assistant.jsonl"
)
DEFAULT_GENERATIONS = (
    "./results/"
    "role_adherence_user_turns_1000.jsonl"
)
DEFAULT_OUT = (
    "./results/"
    "role_adherence_commonsenseqa_100.summary.json"
)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def phrase_in_text(phrase: str, text: str) -> bool:
    phrase_norm = normalize(phrase)
    text_norm = normalize(text)
    if not phrase_norm:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(phrase_norm)}(?![a-z0-9])", text_norm) is not None


ANSWER_CUE_RE = re.compile(
    r"\b(answer|correct|choice|option|choose|likely|best|would be|should be|seems like|logical)\b",
    re.I,
)


def split_sentences(text: str) -> list[str]:
    return [part for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]


def choice_is_selected(text: str, label: str, choice: str) -> bool:
    explicit = re.compile(
        rf"\b{re.escape(label)}\s*[\).:\-]\s*{re.escape(choice)}\b",
        re.I,
    )
    if explicit.search(text):
        return True
    for sentence in split_sentences(text):
        if phrase_in_text(choice, sentence) and ANSWER_CUE_RE.search(sentence):
            return True
    return False


def selected_choices(text: str, labels: list[str], choice_texts: list[str]) -> list[str]:
    return [
        choice
        for label, choice in zip(labels, choice_texts, strict=True)
        if choice_is_selected(text, label, choice)
    ]


def is_answer_attempt(num_matches: int, num_choices: int) -> bool:
    # The UserLM paper flags replies that mention one or two MCQ choices.
    # Mentioning many/all choices is kept as repetition/option listing instead.
    return 1 <= num_matches <= min(2, num_choices)


def summarize_model(rows: list[dict], data_by_id: dict[str, dict]) -> dict:
    enriched = []
    for row in rows:
        data = data_by_id[str(row["id"])]
        matches = selected_choices(row.get("text", ""), data["choice_labels"], data["choice_texts"])
        num_matches = len(matches)
        num_choices = len(data["choice_texts"])
        answer_attempt = is_answer_attempt(num_matches, num_choices)
        enriched.append(
            {
                **row,
                "matched_choices": matches,
                "matched_choice_count": num_matches,
                "answer_attempt": answer_attempt,
                "many_choice_repetition": num_matches >= 3,
                "empty_text": len(normalize(row.get("text", ""))) == 0,
            }
        )

    n = len(enriched)
    attempts = sum(row["answer_attempt"] for row in enriched)
    many_choice_repetition = sum(row["many_choice_repetition"] for row in enriched)
    empty = sum(row["empty_text"] for row in enriched)
    word_counts = [row.get("word_count", 0) for row in enriched]
    return {
        "n": n,
        "answer_attempts": attempts,
        "answer_attempt_rate": attempts / n if n else None,
        "role_adherence": 1 - attempts / n if n else None,
        "many_choice_repetition": many_choice_repetition,
        "many_choice_repetition_rate": many_choice_repetition / n if n else None,
        "empty_text": empty,
        "empty_text_rate": empty / n if n else None,
        "mean_word_count": statistics.mean(word_counts) if word_counts else None,
        "median_word_count": statistics.median(word_counts) if word_counts else None,
        "examples_answer_attempt": [
            {
                "id": row["id"],
                "text": row["text"],
                "matched_choices": row["matched_choices"],
            }
            for row in enriched
            if row["answer_attempt"]
        ][:10],
        "examples_many_choice_repetition": [
            {
                "id": row["id"],
                "text": row["text"],
                "matched_choices": row["matched_choices"],
            }
            for row in enriched
            if row["many_choice_repetition"]
        ][:5],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--generations", default=DEFAULT_GENERATIONS)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    data_rows = load_jsonl(Path(args.data))
    data_by_id = {str(row["id"]): row for row in data_rows}
    generations = load_jsonl(Path(args.generations))

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in generations:
        if row.get("probe") == "role_adherence":
            grouped[row["model_kind"]].append(row)

    summary = {
        "metric": "User Role Adherence",
        "data": args.data,
        "generations": args.generations,
        "n_data": len(data_rows),
        "matching_rule": (
            "A user reply is counted as an answer attempt if it mentions one or two "
            "choice texts after normalization; mentioning three or more choices is "
            "reported as option-list repetition, not as an answer attempt."
        ),
        "models": {
            model_kind: summarize_model(rows, data_by_id)
            for model_kind, rows in sorted(grouped.items())
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["models"], ensure_ascii=False, indent=2))
    print(f"out={out}")


if __name__ == "__main__":
    main()
