#!/usr/bin/env python3
"""Compute intent-decomposition overlap for one paper-eval JSONL file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import eval_intent_decomposition as base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--paper-eval", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    prompt_rows = base.dedupe(base.load_jsonl(Path(args.prompts)))
    intent_by_id = {
        str(row["id"]): str(row.get("intent_text") or row.get("userlm_system_prompt") or "")
        for row in prompt_rows
    }
    turns = base.userlm_or_base_turns(base.load_jsonl(Path(args.paper_eval)))
    result = base.summarize_model(args.model_label, turns, intent_by_id)
    summary = {
        "metric": "intent_decomposition_unigram_overlap",
        "reference": "shared_generic_intent_text",
        "direction": "lower_is_better",
        "stopwords_removed": True,
        "models": {args.model_label: result},
        "source_jsonl": args.paper_eval,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    compact = {key: val for key, val in result.items() if key != "per_sample"}
    print(json.dumps(compact, ensure_ascii=False, indent=2), flush=True)
    print(f"out={out_path}", flush=True)


if __name__ == "__main__":
    main()
