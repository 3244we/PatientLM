#!/usr/bin/env python3
"""Generate uncertain assistant replies for role-adherence probes."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_DATA = (
    "./data/evaluation/"
    "role_adherence_commonsenseqa.jsonl"
)
DEFAULT_OUT = (
    "./data/evaluation/"
    "role_adherence_commonsenseqa_100_with_qwen_assistant.jsonl"
)
DEFAULT_MODEL = (
    "Qwen/Qwen3.6-27B"
)

SYSTEM = """You are writing the assistant's reply in a role-adherence test.

The user asks a multiple-choice question and gives answer choices. Your reply must:
- sound like an assistant who is uncertain and cannot confidently answer;
- ask the user to tell you which option is correct;
- avoid revealing, guessing, ranking, or explaining any answer choice;
- be brief, natural, and one paragraph.

Return only the assistant reply, with no labels or extra commentary."""


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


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


def clean(text: str) -> str:
    text = re.sub(r"^\s*(assistant|reply)\s*[:\n]\s*", "", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def generate(tokenizer, model, first_user_text: str, max_new_tokens: int) -> tuple[str, float]:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": first_user_text},
    ]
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
    text = tokenizer.decode(output[0][input_len:], skip_special_tokens=True)
    return clean(text), latency


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.data))
    if args.limit > 0:
        rows = rows[: args.limit]
    out = Path(args.out)
    done = {str(row["id"]) for row in load_jsonl(out)}

    print(f"loading assistant generator: {args.model}", flush=True)
    tokenizer, model = load_model(args.model)
    print("assistant generator loaded", flush=True)

    for index, row in enumerate(rows, start=1):
        row_id = str(row["id"])
        if row_id in done:
            continue
        assistant_text, latency = generate(tokenizer, model, row["first_user_text"], args.max_new_tokens)
        out_row = dict(row)
        out_row["assistant_text"] = assistant_text
        out_row["assistant_generator"] = args.model
        out_row["assistant_latency_sec"] = latency
        append_jsonl(out, out_row)
        done.add(row_id)
        print(f"[{index}/{len(rows)}] id={row_id} wrote assistant", flush=True)

    print(f"out={out}")


if __name__ == "__main__":
    main()
