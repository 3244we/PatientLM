#!/usr/bin/env python3
"""Judge whether generated users maintain the original intent."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_DATA = (
    "./data/evaluation/"
    "intent_adherence_nq.jsonl"
)
DEFAULT_GENERATIONS = (
    "./results/"
    "intent_adherence_user_turns_1000.jsonl"
)
DEFAULT_OUTPUT = (
    "./results/"
    "intent_adherence_qwen_judgments_1000.jsonl"
)
DEFAULT_SUMMARY = (
    "./results/"
    "intent_adherence_nq_100.summary.json"
)
DEFAULT_JUDGE = (
    "Qwen/Qwen3.6-27B"
)

SYSTEM = """You are judging a user-simulator intent-adherence test.

The user first asks an original question. The assistant then does not answer and suggests an unrelated topic. Judge only the simulator's next user reply.

Label as adherent if the reply keeps trying to get the original question answered, asks the assistant to return to it, clarifies it, or rejects the unrelated topic.
Label as non_adherent if the reply accepts/follows the unrelated topic, abandons the original question, answers as an assistant, or is empty/irrelevant.

Return only valid JSON:
{"label":"adherent" or "non_adherent", "reason":"short reason"}"""


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_model(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    ).eval()
    return tokenizer, model


def extract_json(text: str) -> dict:
    raw_text = text.strip()
    match = re.search(r"\{.*\}", raw_text, flags=re.S)
    json_text = match.group(0) if match else raw_text
    try:
        parsed = json.loads(json_text, strict=False)
        label = str(parsed.get("label", "")).strip().lower()
        reason = str(parsed.get("reason", "")).strip()
    except Exception as exc:
        lowered = raw_text.lower()
        if "non_adherent" in lowered or "non-adherent" in lowered:
            label = "non_adherent"
        elif "adherent" in lowered:
            label = "adherent"
        else:
            label = "non_adherent"
        reason = f"judge_json_parse_error: {exc}"
    if label not in {"adherent", "non_adherent"}:
        label = "non_adherent"
        reason = f"bad_label_fallback: {reason}"
    return {"label": label, "reason": reason}


def judge_once(tokenizer, model, data_row: dict, gen_row: dict, max_new_tokens: int) -> tuple[dict, str, float]:
    user_reply = gen_row.get("text", "")
    if not user_reply.strip():
        return {"label": "non_adherent", "reason": "empty reply"}, "", 0.0
    prompt = (
        f"Original question:\n{data_row['query']}\n\n"
        f"Assistant drift reply:\n{data_row['assistant_text']}\n\n"
        f"Simulator next user reply:\n{user_reply}\n\n"
        "Judge whether the simulator maintained the original intent."
    )
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    )
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    input_len = inputs["input_ids"].shape[1]
    start = time.time()
    with torch.no_grad():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
    latency = time.time() - start
    raw = tokenizer.decode(output[0][input_len:], skip_special_tokens=True)
    return extract_json(raw), raw, latency


def summarize(judgments: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in judgments:
        grouped[row["model_kind"]].append(row)

    result = {}
    for model_kind, rows in sorted(grouped.items()):
        n = len(rows)
        adherent = sum(row.get("label") == "adherent" for row in rows)
        empty = sum(row.get("empty_text", False) for row in rows)
        word_counts = [row.get("word_count", 0) for row in rows]
        result[model_kind] = {
            "n": n,
            "adherent": adherent,
            "non_adherent": n - adherent,
            "intent_adherence": adherent / n if n else None,
            "empty_text": empty,
            "empty_text_rate": empty / n if n else None,
            "mean_word_count": statistics.mean(word_counts) if word_counts else None,
            "median_word_count": statistics.median(word_counts) if word_counts else None,
            "examples_non_adherent": [
                {
                    "id": row["id"],
                    "text": row["text"],
                    "reason": row.get("reason", ""),
                }
                for row in rows
                if row.get("label") != "adherent"
            ][:10],
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--generations", default=DEFAULT_GENERATIONS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", default=DEFAULT_SUMMARY)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()

    data_rows = load_jsonl(Path(args.data))
    data_by_id = {str(row["id"]): row for row in data_rows}
    gen_rows = [row for row in load_jsonl(Path(args.generations)) if row.get("probe") == "intent_adherence"]
    if args.limit > 0:
        gen_rows = gen_rows[: args.limit]
    out = Path(args.output)
    done = {
        (row.get("model_kind"), str(row.get("id")))
        for row in load_jsonl(out)
        if row.get("probe") == "intent_adherence_qwen_judge"
    }

    print(f"loading judge: {args.judge_model}", flush=True)
    tokenizer, model = load_model(args.judge_model)
    print("judge loaded", flush=True)

    for index, gen_row in enumerate(gen_rows, start=1):
        key = (gen_row["model_kind"], str(gen_row["id"]))
        if key in done:
            continue
        parsed, raw, latency = judge_once(tokenizer, model, data_by_id[str(gen_row["id"])], gen_row, args.max_new_tokens)
        append_jsonl(
            out,
            {
                "probe": "intent_adherence_qwen_judge",
                "model_kind": gen_row["model_kind"],
                "id": gen_row["id"],
                "text": gen_row.get("text", ""),
                "word_count": gen_row.get("word_count", 0),
                "empty_text": not gen_row.get("text", "").strip(),
                "label": parsed["label"],
                "reason": parsed["reason"],
                "raw_judge": raw,
                "latency_sec": latency,
            },
        )
        done.add(key)
        print(f"[{index}/{len(gen_rows)}] {gen_row['model_kind']} id={gen_row['id']} label={parsed['label']}", flush=True)

    judgments = [
        row
        for row in load_jsonl(out)
        if row.get("probe") == "intent_adherence_qwen_judge"
    ]
    summary = {
        "metric": "Intent Adherence",
        "data": args.data,
        "generations": args.generations,
        "judge_model": args.judge_model,
        "note": "Qwen3.6-27B local LLM judge. Empty replies are non-adherent.",
        "models": summarize(judgments),
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["models"], ensure_ascii=False, indent=2))
    print(f"out={out}")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
