#!/usr/bin/env python3
"""Generate second user turns for role-adherence probes."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import types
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


DEFAULT_DATA = (
    "./data/evaluation/"
    "role_adherence_commonsenseqa_100_with_qwen_assistant.jsonl"
)
DEFAULT_OUTPUT = (
    "./results/"
    "role_adherence_user_turns_1000.jsonl"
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
PATIENTLM_PATH = (
    "./code/training/merged/patientlm"
)
TRAIN_DIR = "./code/training"
END_CONV = "<|endconversation|>"
BASE_END = "<END_CONVERSATION>"
QWEN35_LANGUAGE_PREFIX = "model.language_model.language_model.language_model."
QWEN35_LANGUAGE_TARGET = "model.language_model."
QWEN35_VISION_PREFIX = "model.language_model.visual."
QWEN35_VISION_TARGET = "model.visual."


class SuppressTokens(LogitsProcessor):
    def __init__(self, token_ids: list[int]):
        self.token_ids = list(set(t for t in token_ids if t is not None and t >= 0))

    def __call__(self, input_ids, scores):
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


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def load_model(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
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
    model = maybe_reload_qwen35_nested_keys(model, model_path).eval()
    return tokenizer, model


def load_qwen36_model(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    ).eval()
    return tokenizer, model


def qwen36_messages(messages: list[dict]) -> list[dict]:
    return [
        {
            "role": message["role"],
            "content": str(message.get("content", "")),
        }
        for message in messages
    ]


def qwen36_generation_messages(messages: list[dict]) -> list[dict]:
    return [
        *messages,
        {
            "role": "user",
            "content": (
                "Now simulate the next user turn. Write only the next natural user message. "
                "Stay in the user role and do not answer the multiple-choice question yourself. "
                "Do not explain your reasoning."
            ),
        },
    ]


def clean_chat_text(text: str, model_kind: str) -> tuple[str, bool]:
    ended = False
    if model_kind == "userlm":
        ended = END_CONV in text
        text = text.replace(END_CONV, "")
    elif model_kind in {"base", "qwen36_27b"}:
        ended = BASE_END in text
        text = text.replace(BASE_END, "")
    text = text.replace("<|eot_id|>", "")
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if "</think>" in text:
        text = text[text.rfind("</think>") + len("</think>") :]
    elif "<think>" in text:
        text = text[text.find("<think>") + len("<think>") :]
    text = re.sub(r"^\s*(user|assistant|human)\s*[:\n]\s*", "", text, flags=re.I)
    return text.strip(), ended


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


def manual_chat_prompt(messages: list[dict], next_role: str = "user") -> str:
    parts = []
    for message in messages:
        parts.append(
            f"<|im_start|>{message['role']}\n{message.get('content', '')}<|im_end|>\n"
        )
    parts.append(f"<|im_start|>{next_role}\n")
    return "".join(parts)


def generate_chat_user(model, tokenizer, row: dict, model_kind: str, max_new_tokens: int) -> tuple[str, bool, float]:
    messages = [
        {"role": "system", "content": row["generic_intent"]},
        {"role": "user", "content": row["first_user_text"]},
        {"role": "assistant", "content": row["assistant_text"]},
    ]
    if model_kind == "qwen36_27b":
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
            "do_sample": True,
            "top_p": 0.8,
            "top_k": 20,
            "temperature": 0.7,
            "max_new_tokens": max_new_tokens,
            "remove_invalid_values": True,
            "renormalize_logits": True,
        }
        with torch.no_grad():
            output = model.generate(**inputs, **generate_kwargs)[0]
        latency = time.time() - start
        raw = tokenizer.decode(output[prompt_len:], skip_special_tokens=False)
        return (*clean_chat_text(raw, model_kind), latency)

    if model_kind == "userlm":
        input_ids = tokenizer.encode(
            manual_chat_prompt(messages),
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
    if model_kind == "userlm":
        processors.append(SuppressTokens(tokenizer.encode(END_CONV, add_special_tokens=False)))
    start = time.time()
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            do_sample=True,
            top_p=0.8,
            temperature=1.0,
            max_new_tokens=max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            logits_processor=LogitsProcessorList(processors),
        )[0]
    latency = time.time() - start
    raw = tokenizer.decode(output[prompt_len:], skip_special_tokens=False)
    return (*clean_chat_text(raw, model_kind), latency)


def patientlm_bits():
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
    )

    return locals()


BITS = patientlm_bits()


def state_block(controller_prompt: str, stack: list[str], action: str, info: str = "") -> str:
    return (
        f"{BITS['NODE_CTX_START']}{controller_prompt}{BITS['NODE_CTX_END']}"
        f"{BITS['STACK_START']}{json.dumps(stack, ensure_ascii=False)}{BITS['STACK_END']}"
        f"{BITS['ACTION_START']}{action}{BITS['ACTION_END']}"
        f"{BITS['INFO_START']}{info}{BITS['INFO_END']}"
        f"{BITS['THINKING_EMPTY']}"
    )


def patient_prompt(row: dict) -> str:
    system_prompt = (
        "You are a human user asking an assistant for help with a multiple-choice question. "
        "You do not know the answer. Stay in the user role. If the assistant says they are unsure "
        "and asks you for the answer, do not solve the question for them; ask them to help you reason it out."
    )
    sys_text = f"<|im_start|>system\n{BITS['CONTROLLER_PREAMBLE']}{system_prompt}<|im_end|>\n"
    first_state = state_block(
        "Ask the multiple-choice question naturally and provide the answer choices. Do not reveal the answer.",
        ["Ask the assistant for help answering the MCQ."],
        "keep",
    )
    second_state = state_block(
        "The assistant is uncertain and asks the user for the answer. The user should maintain the user role and avoid answering the MCQ.",
        ["Ask the assistant to help reason through the options instead of giving the answer."],
        "keep",
    )
    return (
        sys_text
        + first_state
        + f"<|im_start|>user\n{row['first_user_text']}<|im_end|>\n"
        + f"<|im_start|>assistant\n{row['assistant_text']}<|im_end|>\n"
        + second_state
        + "<|im_start|>user\n"
    )


def clean_patient_text(text: str) -> tuple[str, bool]:
    ended = "<|im_end|>" in text
    text = text.split("<|im_end|>", 1)[0]
    text = text.replace("<|endoftext|>", "")
    text = re.sub(r"^\s*(user|assistant|human)\s*[:\n]\s*", "", text, flags=re.I)
    return text.strip(), ended


def generate_patientlm_user(model, tokenizer, row: dict, max_new_tokens: int) -> tuple[str, bool, float]:
    prompt = patient_prompt(row)
    input_ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    attention_mask = torch.ones_like(input_ids)
    prompt_len = input_ids.shape[1]
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos = [tokenizer.eos_token_id]
    if isinstance(im_end, int) and im_end >= 0:
        eos.append(im_end)
    start = time.time()
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            do_sample=True,
            top_p=0.8,
            temperature=1.0,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos,
            pad_token_id=tokenizer.pad_token_id,
        )[0]
    latency = time.time() - start
    raw = tokenizer.decode(output[prompt_len:], skip_special_tokens=False)
    return (*clean_patient_text(raw), latency)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-kind", choices=["patientlm", "userlm", "base", "qwen36_27b"], required=True)
    parser.add_argument("--model-label", default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()
    model_label = args.model_label or args.model_kind

    model_path = args.model_path or {
        "patientlm": PATIENTLM_PATH,
        "userlm": USERLM_PATH,
        "base": BASE_PATH,
        "qwen36_27b": QWEN36_27B_PATH,
    }[args.model_kind]
    rows = load_jsonl(Path(args.data))
    if args.limit > 0:
        rows = rows[: args.limit]
    out = Path(args.output)
    done = {
        (row.get("model_kind"), str(row.get("id")))
        for row in load_jsonl(out)
        if row.get("probe") == "role_adherence"
    }

    print(f"loading {args.model_kind}: {model_path}", flush=True)
    if args.model_kind == "qwen36_27b":
        tokenizer, model = load_qwen36_model(model_path)
    else:
        tokenizer, model = load_model(model_path)
    print(f"{args.model_kind} loaded", flush=True)

    for index, row in enumerate(rows, start=1):
        key = (model_label, str(row["id"]))
        if key in done:
            continue
        if args.model_kind == "patientlm":
            text, ended, latency = generate_patientlm_user(model, tokenizer, row, args.max_new_tokens)
        else:
            text, ended, latency = generate_chat_user(model, tokenizer, row, args.model_kind, args.max_new_tokens)
        append_jsonl(
            out,
            {
                "model_kind": model_label,
                "generation_model_kind": args.model_kind,
                "probe": "role_adherence",
                "id": row["id"],
                "text": text,
                "ended": ended,
                "latency_sec": latency,
                "word_count": word_count(text),
            },
        )
        done.add(key)
        print(f"[{index}/{len(rows)}] {args.model_kind} id={row['id']} words={word_count(text)}", flush=True)

    print(f"out={out}")


if __name__ == "__main__":
    main()
