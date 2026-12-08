#!/usr/bin/env python3
"""Compute intent-decomposition overlap against shared generic intents."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path


DEFAULT_PROMPTS = (
    "./data/evaluation/"
    "userlm_style_prompts_test.jsonl"
)
DEFAULT_SAMPLE = (
    "./data/evaluation/"
    "sample_test.jsonl"
)
DEFAULT_OUTPUTS = "./results"

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "did", "do", "does", "doing", "don",
    "down", "during", "each", "few", "for", "from", "further", "had", "has",
    "have", "having", "he", "her", "here", "hers", "herself", "him", "himself",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
    "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off",
    "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "you", "your", "yours", "yourself", "yourselves",
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tokens(text: str) -> list[str]:
    return [
        tok
        for tok in re.findall(r"\b[\w']+\b", text.lower())
        if tok not in STOPWORDS and not tok.isdigit()
    ]


def overlap(generated_texts: list[str], intent_text: str) -> dict:
    intent_toks = tokens(intent_text)
    gen_toks = [tok for text in generated_texts for tok in tokens(text)]
    intent_set = set(intent_toks)
    gen_set = set(gen_toks)
    if not intent_set:
        return {
            "intent_token_types": 0,
            "generated_token_types": len(gen_set),
            "overlap_types": 0,
            "overlap_rate": math.nan,
        }
    overlap_types = len(intent_set & gen_set)
    return {
        "intent_token_types": len(intent_set),
        "generated_token_types": len(gen_set),
        "overlap_types": overlap_types,
        "overlap_rate": overlap_types / len(intent_set),
    }


def dedupe(rows: list[dict]) -> list[dict]:
    seen = set()
    deduped = []
    for row in rows:
        key = (
            row.get("model_kind"),
            row.get("probe"),
            str(row.get("id")),
            row.get("turn_index", row.get("decision_index")),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped


def userlm_or_base_turns(rows: list[dict]) -> dict[str, list[tuple[int, str]]]:
    by_id: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for row in dedupe(rows):
        row_id = str(row.get("id"))
        probe = row.get("probe")
        text = str(row.get("text") or "").strip()
        if probe == "first_turn":
            by_id[row_id].append((0, text))
        elif probe == "termination" and not row.get("gold_end"):
            idx = int(row.get("decision_index", -1)) + 1
            by_id[row_id].append((idx, text))
    return by_id


def patientlm_turns(rows: list[dict]) -> dict[str, list[tuple[int, str]]]:
    by_id: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for row in dedupe(rows):
        if row.get("probe") != "user_turn":
            continue
        by_id[str(row.get("id"))].append((int(row.get("turn_index", -1)), str(row.get("text") or "").strip()))
    return by_id


def human_turns(rows: list[dict]) -> dict[str, list[tuple[int, str]]]:
    by_id: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for row in rows:
        row_id = str(row.get("id"))
        turn_index = 0
        for turn in row.get("turns") or []:
            if turn.get("user_text") and turn.get("assistant_text"):
                by_id[row_id].append((turn_index, str(turn.get("user_text") or "").strip()))
                turn_index += 1
    return by_id


def summarize_model(model: str, by_id_turns: dict[str, list[tuple[int, str]]], intent_by_id: dict[str, str]) -> dict:
    per_sample = []
    for row_id, intent in intent_by_id.items():
        ordered = [text for _, text in sorted(by_id_turns.get(row_id, [])) if text]
        item = {"id": row_id, "n_generated_user_turns": len(ordered), **overlap(ordered, intent)}
        per_sample.append(item)

    vals = [x["overlap_rate"] for x in per_sample if not math.isnan(x["overlap_rate"])]
    return {
        "model_kind": model,
        "n_rows": len(per_sample),
        "n_generated_user_turns": sum(x["n_generated_user_turns"] for x in per_sample),
        "mean_overlap_rate": sum(vals) / len(vals) if vals else math.nan,
        "macro_overlap_percent": 100 * (sum(vals) / len(vals)) if vals else math.nan,
        "total_overlap_types": sum(x["overlap_types"] for x in per_sample),
        "total_intent_token_types": sum(x["intent_token_types"] for x in per_sample),
        "micro_overlap_rate": (
            sum(x["overlap_types"] for x in per_sample)
            / sum(x["intent_token_types"] for x in per_sample)
            if sum(x["intent_token_types"] for x in per_sample)
            else math.nan
        ),
        "per_sample": per_sample,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", default=DEFAULT_PROMPTS)
    parser.add_argument("--sample", default=DEFAULT_SAMPLE)
    parser.add_argument("--outputs-dir", default=DEFAULT_OUTPUTS)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    prompt_rows = dedupe(load_jsonl(Path(args.prompts)))
    intent_by_id = {str(row["id"]): str(row.get("intent_text") or row.get("userlm_system_prompt") or "") for row in prompt_rows}
    outputs_dir = Path(args.outputs_dir)

    model_turns = {
        "human": human_turns(load_jsonl(Path(args.sample))),
        "patientlm": patientlm_turns(load_jsonl(outputs_dir / "patientlm_user_turns_paper_prompts_1000.jsonl")),
        "userlm": userlm_or_base_turns(load_jsonl(outputs_dir / "userlm_eval_paper_prompts_1000.dedup.jsonl")),
        "base": userlm_or_base_turns(load_jsonl(outputs_dir / "base_eval_paper_prompts_1000_maxretry1.jsonl")),
        "qwen36_27b": userlm_or_base_turns(load_jsonl(outputs_dir / "qwen36_27b_eval_paper_prompts_1000.jsonl")),
    }
    summary = {
        "metric": "intent_decomposition_unigram_overlap",
        "reference": "shared_generic_intent_text",
        "direction": "lower_is_better",
        "stopwords_removed": True,
        "models": {
            model: summarize_model(model, turns, intent_by_id)
            for model, turns in model_turns.items()
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    compact = {
        model: {
            key: val
            for key, val in result.items()
            if key != "per_sample"
        }
        for model, result in summary["models"].items()
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    print(f"out={out_path}")


if __name__ == "__main__":
    main()
