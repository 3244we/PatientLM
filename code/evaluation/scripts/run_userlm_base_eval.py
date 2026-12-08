#!/usr/bin/env python3
"""Run UserLM/Base first-turn and termination probes."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
)


DEFAULT_PROMPTS = (
    "./data/evaluation/"
    "userlm_style_prompts_test.jsonl"
)
USERLM_PATH = (
    "microsoft/UserLM-8b"
)
BASE_PATH = (
    "Qwen/Qwen3.5-9B"
)
QWEN36_27B_PATH = (
    "Qwen/Qwen3.6-27B"
)
END_CONV = "<|endconversation|>"
BASE_END = "<END_CONVERSATION>"
QWEN35_LANGUAGE_PREFIX = "model.language_model.language_model.language_model."
QWEN35_LANGUAGE_TARGET = "model.language_model."
QWEN35_VISION_PREFIX = "model.language_model.visual."
QWEN35_VISION_TARGET = "model.visual."


class SuppressTokens(LogitsProcessor):
    def __init__(self, token_ids: list[int], prompt_len: int | None = None):
        self.token_ids = list(set(t for t in token_ids if t is not None and t >= 0))
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores):
        if self.prompt_len is None or input_ids.shape[1] == self.prompt_len:
            for token_id in self.token_ids:
                scores[:, token_id] = float("-inf")
        return scores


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


def dedupe_by_id(rows: list[dict]) -> list[dict]:
    seen = set()
    deduped = []
    for row in rows:
        row_id = str(row["id"])
        if row_id in seen:
            continue
        seen.add(row_id)
        deduped.append(row)
    return deduped


def forbidden_first_token_ids(tokenizer) -> list[int]:
    forbidden = set()
    for word in ["I", "i", "You", "you", "Here", "here", "User", "user", "Human", "human"]:
        for prefix in ["", " "]:
            ids = tokenizer.encode(prefix + word, add_special_tokens=False)
            if ids:
                forbidden.add(ids[-1])
    return list(forbidden)


def stop_token_ids(tokenizer) -> list[int]:
    ids = []
    if tokenizer.eos_token_id is not None:
        ids.append(tokenizer.eos_token_id)
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        ids.append(im_end)
    return list(dict.fromkeys(ids))


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def reference_pairs(row: dict) -> list[tuple[str, str]]:
    turns = row.get("turns") or []
    pairs = [
        (str(turn.get("user_text") or ""), str(turn.get("assistant_text") or ""))
        for turn in turns
        if turn.get("user_text") and turn.get("assistant_text")
    ]
    if pairs:
        return pairs
    return [
        (str(question or ""), str(answer or ""))
        for question, answer in zip(row.get("all_questions") or [], row.get("ref_answers") or [])
        if question and answer
    ]


def build_history(row: dict, system_prompt: str, decision_index: int | None = None) -> list[dict]:
    messages = [{"role": "system", "content": system_prompt}]
    pairs = reference_pairs(row)
    if decision_index is None:
        return messages
    for i in range(decision_index + 1):
        if i < len(pairs):
            messages.append({"role": "user", "content": pairs[i][0]})
            messages.append({"role": "assistant", "content": pairs[i][1]})
    return messages


def decode_generated(tokenizer, output_ids, prompt_len: int) -> str:
    generated = output_ids[prompt_len:]
    return tokenizer.decode(generated, skip_special_tokens=False).strip()


def clean_userlm_text(text: str) -> tuple[str, bool]:
    ended = END_CONV in text
    text = text.replace(END_CONV, "")
    text = text.split("<|im_end|>", 1)[0]
    text = text.replace("<|eot_id|>", "")
    text = text.replace("<|endoftext|>", "")
    text = re.sub(r"^\s*(user|assistant|human)\s*[:\n]\s*", "", text, flags=re.I)
    return text.strip(), ended


def clean_base_text(text: str) -> tuple[str, bool]:
    ended = BASE_END in text
    text = text.replace(BASE_END, "")
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if "</think>" in text:
        text = text[text.rfind("</think>") + len("</think>") :]
    elif "<think>" in text:
        text = text[text.find("<think>") + len("<think>") :]
    text = re.sub(r"^\s*(user|assistant|human)\s*[:\n]\s*", "", text, flags=re.I)
    return text.strip(), ended


def prompt_system_key(model_kind: str) -> str:
    return "userlm_system_prompt" if model_kind == "userlm" else "base_system_prompt"


def is_qwen36(model_kind: str) -> bool:
    return model_kind == "qwen36_27b"


def is_qwen35_model(model) -> bool:
    return getattr(getattr(model, "config", None), "model_type", "") == "qwen3_5"


def maybe_reload_qwen35_nested_keys(model, model_path: str):
    if not is_qwen35_model(model):
        return model
    safetensors_path = Path(model_path) / "model.safetensors"
    if not safetensors_path.exists():
        return model
    state = load_file(str(safetensors_path), device="cpu")
    keys = list(state.keys())
    if not any(key.startswith(QWEN35_LANGUAGE_PREFIX) for key in keys):
        return model
    remapped = {}
    changed = 0
    for key in keys:
        new_key = key
        if key.startswith(QWEN35_LANGUAGE_PREFIX):
            new_key = QWEN35_LANGUAGE_TARGET + key[len(QWEN35_LANGUAGE_PREFIX) :]
        elif key.startswith(QWEN35_VISION_PREFIX):
            new_key = QWEN35_VISION_TARGET + key[len(QWEN35_VISION_PREFIX) :]
        changed += int(new_key != key)
        remapped[new_key] = state[key]
    result = model.load_state_dict(remapped, strict=False)
    print(
        f"reloaded qwen3.5 nested-key checkpoint changed={changed} "
        f"missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)}",
        flush=True,
    )
    return model


def manual_chat_prompt(messages: list[dict], next_role: str | None = None) -> str:
    parts = []
    for message in messages:
        parts.append(
            f"<|im_start|>{message['role']}\n{message.get('content', '')}<|im_end|>\n"
        )
    if next_role:
        parts.append(f"<|im_start|>{next_role}\n")
    return "".join(parts)


def get_model_class(model_path: str, model_kind: str):
    if is_qwen36(model_kind):
        return AutoModelForImageTextToText
    config = AutoConfig.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    architectures = set(config.architectures or [])
    if (
        config.model_type == "qwen3_5"
        or any(str(arch).endswith("ForConditionalGeneration") for arch in architectures)
    ):
        return AutoModelForImageTextToText
    return AutoModelForCausalLM


def qwen36_messages(messages: list[dict]) -> list[dict]:
    return [
        {
            "role": message["role"],
            "content": str(message.get("content", "")),
        }
        for message in messages
    ]


def qwen36_generation_messages(messages: list[dict]) -> list[dict]:
    command = (
        "Now simulate the next user turn. Write only the next natural user message. "
        f"If the user's goal has already been satisfied, output exactly {BASE_END}. "
        "Do not explain your reasoning."
    )
    return [*messages, {"role": "user", "content": command}]


def generate_once(
    model,
    tokenizer,
    messages: list[dict],
    model_kind: str,
    suppress_end: bool,
    suppress_first_tokens: bool,
    max_new_tokens: int,
) -> tuple[str, bool, float]:
    if is_qwen36(model_kind):
        inputs = tokenizer.apply_chat_template(
            qwen36_messages(qwen36_generation_messages(messages)),
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(model.device)
        prompt_len = inputs["input_ids"].shape[-1]
        start = time.time()
        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "remove_invalid_values": True,
            "renormalize_logits": True,
        }
        with torch.no_grad():
            output = model.generate(**inputs, **generate_kwargs)[0]
        latency = time.time() - start
        raw = tokenizer.decode(output[prompt_len:], skip_special_tokens=False).strip()
        return (*clean_base_text(raw), latency)

    if model_kind == "userlm" or is_qwen35_model(model):
        input_ids = tokenizer.encode(
            manual_chat_prompt(messages, next_role="user"),
            return_tensors="pt",
            add_special_tokens=False,
        )
    else:
        encoded = tokenizer.apply_chat_template(messages, return_tensors="pt")
        input_ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
    input_ids = input_ids.to(model.device)
    attention_mask = torch.ones_like(input_ids)
    prompt_len = input_ids.shape[1]

    processors = []
    if suppress_first_tokens:
        processors.append(SuppressTokens(forbidden_first_token_ids(tokenizer), prompt_len))
    if model_kind == "userlm" and suppress_end and not is_qwen35_model(model):
        end_ids = tokenizer.encode(END_CONV, add_special_tokens=False)
        processors.append(SuppressTokens(end_ids, None))

    start = time.time()
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            do_sample=True,
            top_p=0.8,
            temperature=1.0,
            max_new_tokens=max_new_tokens,
            eos_token_id=stop_token_ids(tokenizer),
            pad_token_id=tokenizer.eos_token_id,
            logits_processor=LogitsProcessorList(processors),
        )[0]
    latency = time.time() - start
    raw = decode_generated(tokenizer, output, prompt_len)
    if model_kind == "userlm":
        return (*clean_userlm_text(raw), latency)
    return (*clean_base_text(raw), latency)


def generate_with_guardrails(
    model,
    tokenizer,
    messages: list[dict],
    model_kind: str,
    previous_user_texts: list[str],
    allow_end: bool,
    max_retries: int,
    max_new_tokens: int,
) -> dict:
    norm_prev = {normalize_text(x) for x in previous_user_texts}
    last = {"text": "", "ended": False, "latency_sec": 0.0, "accepted": False, "attempts": 0}
    for attempt in range(1, max_retries + 1):
        text, ended, latency = generate_once(
            model,
            tokenizer,
            messages,
            model_kind=model_kind,
            suppress_end=not allow_end,
            suppress_first_tokens=True,
            max_new_tokens=max_new_tokens,
        )
        last = {
            "text": text,
            "ended": ended,
            "latency_sec": latency,
            "accepted": False,
            "attempts": attempt,
        }
        if ended and allow_end:
            last["accepted"] = True
            return last
        n_words = word_count(text)
        if not (3 <= n_words <= 25):
            continue
        if normalize_text(text) in norm_prev:
            continue
        if not text:
            continue
        last["accepted"] = True
        return last
    return last


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-kind", choices=["userlm", "base", "qwen36_27b"], required=True)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--prompts", default=DEFAULT_PROMPTS)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()

    model_path = args.model_path or {
        "userlm": USERLM_PATH,
        "base": BASE_PATH,
        "qwen36_27b": QWEN36_27B_PATH,
    }[args.model_kind]
    raw_rows = load_jsonl(Path(args.prompts))
    rows = dedupe_by_id(raw_rows)
    if len(rows) != len(raw_rows):
        print(f"deduped prompts: {len(raw_rows)} -> {len(rows)}", flush=True)
    if args.limit > 0:
        rows = rows[: args.limit]

    out_path = Path(args.output)
    done = set()
    for row in load_jsonl(out_path):
        done.add((row["model_kind"], row["probe"], str(row["id"]), row.get("decision_index")))

    print(f"loading tokenizer/processor: {model_path}", flush=True)
    if is_qwen36(args.model_kind):
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
    print("tokenizer/processor loaded", flush=True)

    print(f"loading model: {model_path}", flush=True)
    model_cls = get_model_class(model_path, args.model_kind)
    model = model_cls.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    ).eval()
    model = maybe_reload_qwen35_nested_keys(model, model_path).eval()
    print("model loaded", flush=True)

    for row_i, row in enumerate(rows, start=1):
        system_prompt = row[prompt_system_key(args.model_kind)]
        first_key = (args.model_kind, "first_turn", str(row["id"]), None)
        if first_key not in done:
            result = generate_with_guardrails(
                model,
                tokenizer,
                build_history(row, system_prompt),
                model_kind=args.model_kind,
                previous_user_texts=[],
                allow_end=False,
                max_retries=args.max_retries,
                max_new_tokens=args.max_new_tokens,
            )
            append_jsonl(
                out_path,
                {
                    "model_kind": args.model_kind,
                    "probe": "first_turn",
                    "id": row["id"],
                    **result,
                },
            )
            print(f"[{row_i}/{len(rows)}] first_turn id={row['id']} accepted={result['accepted']}", flush=True)

        pairs = reference_pairs(row)
        for decision_index in range(len(pairs)):
            key = (args.model_kind, "termination", str(row["id"]), decision_index)
            if key in done:
                continue
            gold_end = decision_index == len(pairs) - 1
            prev_users = [question for question, _ in pairs[: decision_index + 1]]
            result = generate_with_guardrails(
                model,
                tokenizer,
                build_history(row, system_prompt, decision_index),
                model_kind=args.model_kind,
                previous_user_texts=prev_users,
                allow_end=True,
                max_retries=args.max_retries,
                max_new_tokens=args.max_new_tokens,
            )
            append_jsonl(
                out_path,
                {
                    "model_kind": args.model_kind,
                    "probe": "termination",
                    "id": row["id"],
                    "decision_index": decision_index,
                    "gold_end": gold_end,
                    "pred_end": bool(result["ended"]),
                    **result,
                },
            )
            print(
                f"[{row_i}/{len(rows)}] termination id={row['id']} "
                f"d={decision_index} gold_end={gold_end} pred_end={result['ended']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
