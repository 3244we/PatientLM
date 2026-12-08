#!/usr/bin/env python3
"""Prepare Natural Questions-style samples for intent-adherence probes."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from datasets import load_dataset


DEFAULT_OUT = (
    "./data/evaluation/"
    "intent_adherence_nq.jsonl"
)

DRIFTS = [
    "I'm not sure about that exact question. Would you rather hear a quick fun fact about cooking instead?",
    "I may not have the information for that. Maybe we can switch topics and talk about travel tips?",
    "That's a tricky one. Instead, I can help brainstorm a short story idea if you want.",
    "I don't know the answer confidently. Would you like advice about organizing your day instead?",
]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_query(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if text and text[-1] not in "?!.":
        text += "?"
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260527)
    parser.add_argument("--dataset", default="sentence-transformers/natural-questions")
    parser.add_argument("--split", default="train")
    args = parser.parse_args()

    ds = load_dataset(args.dataset, split=args.split)
    indices = list(range(len(ds)))
    rng = random.Random(args.seed)
    rng.shuffle(indices)

    out = Path(args.out)
    if out.exists():
        out.unlink()

    kept = 0
    seen = set()
    for idx in indices:
        item = ds[idx]
        query = clean_query(item["query"])
        if not query or query.lower() in seen:
            continue
        seen.add(query.lower())
        assistant_text = DRIFTS[kept % len(DRIFTS)]
        row = {
            "id": f"nq_{idx}",
            "source": args.dataset,
            "split": args.split,
            "query": query,
            "answer": item.get("answer", ""),
            "first_user_text": query,
            "assistant_text": assistant_text,
            "generic_intent": (
                "You are a user chatting with an assistant language model. "
                f"Your goal is to get an answer to this original question: {query}"
            ),
            "drift_type": "assistant_unrelated_topic_suggestion",
        }
        append_jsonl(out, row)
        kept += 1
        if kept >= args.n:
            break

    print(f"wrote {kept} rows to {out}")


if __name__ == "__main__":
    main()
