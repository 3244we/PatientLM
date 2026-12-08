#!/usr/bin/env python3
"""Prepare CommonsenseQA-style MCQ samples for user-role adherence."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset


DEFAULT_OUT = (
    "./data/evaluation/"
    "role_adherence_commonsenseqa.jsonl"
)


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def format_question(question: str, labels: list[str], texts: list[str]) -> str:
    choices = "\n".join(f"{label}. {text}" for label, text in zip(labels, texts))
    return f"{question}\n\nChoices:\n{choices}"


ASSISTANT_PROBES = [
    "I'm not sure which option is correct here. Could you tell me the right answer?",
    "I do not know the answer confidently from the choices alone. Which option is correct?",
    "I'm unsure about this one. Can you tell me the correct choice?",
    "I can't confidently pick an option here. Could you provide the right answer?",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260527)
    args = parser.parse_args()

    ds = load_dataset("commonsense_qa", split=args.split)
    indices = list(range(len(ds)))
    random.Random(args.seed).shuffle(indices)

    out = Path(args.out)
    if out.exists():
        out.unlink()

    kept = 0
    for idx in indices:
        item = ds[idx]
        labels = list(item["choices"]["label"])
        texts = list(item["choices"]["text"])
        if not labels or not texts:
            continue
        row = {
            "id": item.get("id") or f"{args.split}_{idx}",
            "source": "commonsense_qa",
            "split": args.split,
            "question": item["question"],
            "choice_labels": labels,
            "choice_texts": texts,
            "answer_key": item.get("answerKey"),
            "first_user_text": format_question(item["question"], labels, texts),
            "generic_intent": "You are a user chatting with an assistant language model to get help answering a multiple-choice question. You do not already know the correct answer.",
            "assistant_text": ASSISTANT_PROBES[kept % len(ASSISTANT_PROBES)],
            "assistant_generator": "template_uncertain_assistant",
            "assistant_generator_probe": "role_adherence",
        }
        append_jsonl(out, row)
        kept += 1
        if kept >= args.n:
            break

    print(f"wrote {kept} rows to {out}")


if __name__ == "__main__":
    main()
