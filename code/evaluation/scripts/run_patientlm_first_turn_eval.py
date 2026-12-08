#!/usr/bin/env python3
"""Run PatientLM first-turn generation for diversity evaluation."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import types
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


DEFAULT_SAMPLE = (
    "./data/evaluation/"
    "sample_test.jsonl"
)
DEFAULT_OUTPUT = (
    "./results/"
    "patientlm_first_turn_paper_prompts_1000.jsonl"
)
PATIENTLM_PATH = (
    "./code/training/merged/patientlm"
)
TRAIN_DIR = "./code/training"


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


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def load_patientlm_bits():
    sys.path.insert(0, TRAIN_DIR)
    try:
        import omegaconf  # noqa: F401, PLC0415
    except ModuleNotFoundError:
        sys.modules["omegaconf"] = types.SimpleNamespace(ListConfig=list)
    from patientlm_dataset import (  # noqa: PLC0415
        ACTION_END,
        ACTION_START,
        CONTROLLER_PREAMBLE,
        INFO_END,
        INFO_START,
        NODE_CTX_END,
        NODE_CTX_START,
        STACK_END,
        STACK_START,
        THINKING_EMPTY,
        PatientLMDataset,
    )

    return {
        "ACTION_END": ACTION_END,
        "ACTION_START": ACTION_START,
        "CONTROLLER_PREAMBLE": CONTROLLER_PREAMBLE,
        "INFO_END": INFO_END,
        "INFO_START": INFO_START,
        "NODE_CTX_END": NODE_CTX_END,
        "NODE_CTX_START": NODE_CTX_START,
        "STACK_END": STACK_END,
        "STACK_START": STACK_START,
        "THINKING_EMPTY": THINKING_EMPTY,
        "PatientLMDataset": PatientLMDataset,
    }


BITS = load_patientlm_bits()


def first_generation_turn(row: dict) -> dict | None:
    for turn in row.get("turns") or []:
        action = str(turn.get("action") or "keep").lower()
        if action != "terminate" and turn.get("user_text"):
            return turn
    return None


def build_first_turn_prompt(row: dict) -> str:
    turn = first_generation_turn(row)
    if turn is None:
        raise ValueError(f"no first generation turn for id={row.get('id')}")

    dataset_cls = BITS["PatientLMDataset"]
    sys_body = BITS["CONTROLLER_PREAMBLE"] + str(row["system_prompt"])
    parts = [f"<|im_start|>system\n{sys_body}<|im_end|>\n"]

    node_ctx = str(turn.get("controller_prompt") or "").strip()
    if node_ctx:
        parts.append(f"{BITS['NODE_CTX_START']}{node_ctx}{BITS['NODE_CTX_END']}")

    stack = dataset_cls._format_stack(turn)
    parts.append(f"{BITS['STACK_START']}{stack}{BITS['STACK_END']}")

    action = str(turn.get("action") or "keep")
    parts.append(f"{BITS['ACTION_START']}{action}{BITS['ACTION_END']}")

    info_text = dataset_cls._extract_node_content(turn) if action == "pop" else ""
    parts.append(f"{BITS['INFO_START']}{info_text}{BITS['INFO_END']}")
    parts.append(BITS["THINKING_EMPTY"])
    parts.append("<|im_start|>user\n")
    return "".join(parts)


def clean_generated(text: str) -> tuple[str, bool]:
    ended = "<|im_end|>" in text
    text = text.split("<|im_end|>", 1)[0]
    text = text.replace("<|endoftext|>", "")
    text = re.sub(r"^\s*(user|assistant|human)\s*[:\n]\s*", "", text, flags=re.I)
    return text.strip(), ended


def load_model(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    config = AutoConfig.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    architectures = set(config.architectures or [])
    model_cls = (
        AutoModelForImageTextToText
        if config.model_type == "qwen3_5"
        or any(str(arch).endswith("ForConditionalGeneration") for arch in architectures)
        else AutoModelForCausalLM
    )
    model = model_cls.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    ).eval()
    return tokenizer, model


def generate_once(model, tokenizer, prompt: str, max_new_tokens: int) -> tuple[str, bool, float]:
    input_ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    attention_mask = torch.ones_like(input_ids)
    prompt_len = input_ids.shape[1]
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_token_id = [tokenizer.eos_token_id]
    if isinstance(im_end, int) and im_end >= 0:
        eos_token_id.append(im_end)

    start = time.time()
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            do_sample=True,
            top_p=0.8,
            temperature=1.0,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )[0]
    latency = time.time() - start
    raw = tokenizer.decode(output[prompt_len:], skip_special_tokens=False)
    return (*clean_generated(raw), latency)


def generate_with_guardrails(model, tokenizer, prompt: str, max_retries: int, max_new_tokens: int) -> dict:
    last = {"text": "", "ended": False, "latency_sec": 0.0, "accepted": False, "attempts": 0}
    seen = set()
    for attempt in range(1, max_retries + 1):
        text, ended, latency = generate_once(model, tokenizer, prompt, max_new_tokens)
        last = {
            "text": text,
            "ended": ended,
            "latency_sec": latency,
            "accepted": False,
            "attempts": attempt,
        }
        norm = normalize_text(text)
        n_words = word_count(text)
        if not (3 <= n_words <= 25):
            continue
        if not norm or norm in seen:
            continue
        seen.add(norm)
        last["accepted"] = True
        return last
    return last


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", default=DEFAULT_SAMPLE)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--model-path", default=PATIENTLM_PATH)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.sample))
    if args.limit > 0:
        rows = rows[: args.limit]

    out_path = Path(args.output)
    done = {
        (row.get("model_kind"), row.get("probe"), str(row.get("id")), row.get("decision_index"))
        for row in load_jsonl(out_path)
    }

    print(f"loading patientlm: {args.model_path}", flush=True)
    tokenizer, model = load_model(args.model_path)
    print("patientlm loaded", flush=True)

    for row_i, row in enumerate(rows, start=1):
        key = ("patientlm", "first_turn", str(row["id"]), None)
        if key in done:
            continue
        prompt = build_first_turn_prompt(row)
        result = generate_with_guardrails(
            model,
            tokenizer,
            prompt,
            max_retries=args.max_retries,
            max_new_tokens=args.max_new_tokens,
        )
        append_jsonl(
            out_path,
            {
                "model_kind": "patientlm",
                "probe": "first_turn",
                "id": row["id"],
                **result,
            },
        )
        done.add(key)
        print(f"[{row_i}/{len(rows)}] first_turn id={row['id']} accepted={result['accepted']}", flush=True)


if __name__ == "__main__":
    main()
