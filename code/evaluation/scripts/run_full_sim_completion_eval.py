#!/usr/bin/env python3
"""Run closed-loop user/assistant simulation and judge completion scores."""

from __future__ import annotations

import argparse
import json
import os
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
)

# Some environments contain optional causal-conv/FLA wheels built against a
# different glibc or CUDA ABI.  Let launchers explicitly force the supported
# pure-PyTorch Qwen3.5/3.6 fallback instead of failing while importing an
# optional acceleration library.
if os.environ.get("PATIENTLM_FORCE_TORCH_QWEN35", "0") in {"1", "true", "True"}:
    import transformers.utils.import_utils as _transformers_import_utils

    _transformers_import_utils.is_causal_conv1d_available = lambda: False
    _transformers_import_utils.is_flash_linear_attention_available = lambda: False


DEFAULT_PROMPTS = (
    "./data/evaluation/"
    "userlm_style_prompts_test.jsonl"
)
DEFAULT_SAMPLE = (
    "./data/evaluation/"
    "sample_test.jsonl"
)
DEFAULT_OUTPUT = (
    "./results/"
    "full_sim_completion_qwen36_27b_paper_prompts_1000.jsonl"
)
PATIENTLM_QWEN35_PATH = (
    "./code/training/merged/patientlm"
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
ASSISTANT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's latest message directly, "
    "accurately, and safely. If the topic is medical or health-related, provide "
    "clear general information and encourage professional care when appropriate."
)
QWEN35_LANGUAGE_PREFIX = "model.language_model.language_model.language_model."
QWEN35_LANGUAGE_TARGET = "model.language_model."
QWEN35_VISION_PREFIX = "model.language_model.visual."
QWEN35_VISION_TARGET = "model.visual."
TRAIN_DIR = "./code/training"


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


PATIENTLM_BITS = None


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


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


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


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def prompt_system_key(model_kind: str) -> str:
    if model_kind == "patientlm":
        return "system_prompt"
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


def load_model(model_path: str, model_kind: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_cls = get_model_class(model_path, model_kind)
    model = model_cls.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    ).eval()
    model = maybe_reload_qwen35_nested_keys(model, model_path).eval()
    return tokenizer, model


def clean_user_text(text: str, model_kind: str) -> tuple[str, bool]:
    end_tokens = [BASE_END]
    if model_kind == "userlm":
        end_tokens.append(END_CONV)
    stripped = text.lstrip()
    if model_kind == "userlm":
        ended = stripped.startswith(END_CONV) or stripped.startswith(BASE_END)
    else:
        ended = any(token in text for token in end_tokens)

    if not ended:
        cut_points = [
            text.find(token)
            for token in [END_CONV, BASE_END, "<|im_end|>", "<|eot_id|>", "<|endoftext|>", "<|im_start|>"]
            if text.find(token) >= 0
        ]
        if cut_points:
            text = text[: min(cut_points)]
    for token in [*end_tokens, "<|im_end|>", "<|eot_id|>", "<|endoftext|>"]:
        text = text.replace(token, "")
    if "</think>" in text:
        text = text[text.rfind("</think>") + len("</think>") :]
    elif "<think>" in text:
        text = text[text.find("<think>") + len("<think>") :]
    text = re.sub(r"^\s*(user|assistant|human)\s*[:\n]\s*", "", text, flags=re.I)
    if "<|" in text:
        text = ""
        ended = False
    return text.strip(), ended


def clean_assistant_text(text: str) -> str:
    text = text.split("<|im_end|>", 1)[0]
    text = text.replace("<|endoftext|>", "")
    if "</think>" in text:
        text = text[text.rfind("</think>") + len("</think>") :]
    elif "<think>" in text:
        text = text[text.find("<think>") + len("<think>") :]
    text = re.sub(r"^\s*(assistant|gpt)\s*[:\n]\s*", "", text, flags=re.I)
    return text.strip()


def clean_patientlm_text(text: str) -> tuple[str, bool]:
    ended = "<|im_end|>" in text
    text = text.split("<|im_end|>", 1)[0]
    text = text.replace("<|endoftext|>", "")
    text = re.sub(r"^\s*(user|assistant|human)\s*[:\n]\s*", "", text, flags=re.I)
    return text.strip(), ended


def patientlm_scored_turns(row: dict) -> list[dict]:
    return [
        turn
        for turn in row.get("turns") or []
        if str(turn.get("action") or "").lower() != "terminate" and turn.get("user_text")
    ]


def patientlm_turn_prefix(turn: dict, include_user: bool, include_assistant: bool) -> str:
    global PATIENTLM_BITS
    if PATIENTLM_BITS is None:
        PATIENTLM_BITS = load_patientlm_bits()
    bits = PATIENTLM_BITS
    dataset_cls = bits["PatientLMDataset"]
    parts = []

    node_ctx = str(turn.get("controller_prompt") or "").strip()
    if node_ctx:
        parts.append(f"{bits['NODE_CTX_START']}{node_ctx}{bits['NODE_CTX_END']}")

    stack = dataset_cls._format_stack(turn)
    parts.append(f"{bits['STACK_START']}{stack}{bits['STACK_END']}")

    action = str(turn.get("action") or "keep")
    parts.append(f"{bits['ACTION_START']}{action}{bits['ACTION_END']}")

    info_text = dataset_cls._extract_node_content(turn) if action == "pop" else ""
    parts.append(f"{bits['INFO_START']}{info_text}{bits['INFO_END']}")
    parts.append(bits["THINKING_EMPTY"])
    parts.append("<|im_start|>user\n")

    if include_user:
        parts.append(str(turn.get("generated_user_text") or turn.get("user_text") or ""))
        parts.append("<|im_end|>\n")
        assistant_text = str(turn.get("generated_assistant_text") or turn.get("assistant_text") or "")
        if include_assistant and assistant_text:
            parts.append(f"<|im_start|>assistant\n{assistant_text}<|im_end|>\n")
    return "".join(parts)


def build_patientlm_prompt(row: dict, scheduled_turns: list[dict], generated_turns: list[dict], turn_index: int) -> str:
    global PATIENTLM_BITS
    if PATIENTLM_BITS is None:
        PATIENTLM_BITS = load_patientlm_bits()
    bits = PATIENTLM_BITS

    sys_body = bits["CONTROLLER_PREAMBLE"] + str(row["system_prompt"])
    parts = [f"<|im_start|>system\n{sys_body}<|im_end|>\n"]
    for prev_i in range(turn_index):
        turn = dict(scheduled_turns[prev_i])
        turn["generated_user_text"] = generated_turns[prev_i]["user"]["text"]
        turn["generated_assistant_text"] = generated_turns[prev_i]["assistant"]["text"]
        parts.append(patientlm_turn_prefix(turn, include_user=True, include_assistant=True))
    parts.append(patientlm_turn_prefix(scheduled_turns[turn_index], include_user=False, include_assistant=False))
    return "".join(parts)


def generation_messages_for_user(messages: list[dict]) -> list[dict]:
    command = (
        "Now simulate the next user turn. Write only the next natural user message. "
        f"If the user's goal has already been satisfied, output exactly {BASE_END}. "
        "Do not explain your reasoning."
    )
    return [*messages, {"role": "user", "content": command}]


def generate_chat(
    model,
    tokenizer,
    messages: list[dict],
    model_kind: str,
    next_role: str,
    max_new_tokens: int,
    do_sample: bool,
) -> tuple[str, int, float]:
    if model_kind == "base" and next_role == "user":
        prompt = manual_chat_prompt(generation_messages_for_user(messages), next_role="assistant")
        inputs = {
            "input_ids": tokenizer.encode(
                prompt,
                return_tensors="pt",
                add_special_tokens=False,
            )
        }
    elif model_kind == "userlm" or (model_kind == "base" and (next_role == "assistant" or is_qwen35_model(model))):
        prompt = manual_chat_prompt(messages, next_role=next_role)
        inputs = {
            "input_ids": tokenizer.encode(
                prompt,
                return_tensors="pt",
                add_special_tokens=False,
            )
        }
    else:
        chat_messages = messages
        if next_role == "user" and is_qwen36(model_kind):
            chat_messages = generation_messages_for_user(messages)
            encoded = tokenizer.apply_chat_template(
                chat_messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_tensors="pt",
                return_dict=True,
            )
            inputs = encoded if hasattr(encoded, "keys") else {"input_ids": encoded}
        elif is_qwen36(model_kind):
            encoded = tokenizer.apply_chat_template(
                chat_messages,
                tokenize=True,
                add_generation_prompt=next_role == "assistant",
                enable_thinking=False,
                return_tensors="pt",
                return_dict=True,
            )
            inputs = encoded if hasattr(encoded, "keys") else {"input_ids": encoded}
        else:
            encoded = tokenizer.apply_chat_template(chat_messages, return_tensors="pt")
            inputs = encoded if hasattr(encoded, "keys") else {"input_ids": encoded}

    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    if "attention_mask" not in inputs:
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    input_len = inputs["input_ids"].shape[1]
    start = time.time()
    eos_ids = []
    for token_id in [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")]:
        if isinstance(token_id, int) and token_id >= 0 and token_id not in eos_ids:
            eos_ids.append(token_id)
    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "eos_token_id": eos_ids or tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }
    if do_sample:
        generate_kwargs.update({"temperature": 0.7, "top_p": 0.8, "top_k": 20})
    with torch.no_grad():
        output = model.generate(**inputs, **generate_kwargs)[0]
    latency = time.time() - start
    raw = tokenizer.decode(output[input_len:], skip_special_tokens=False).strip()
    return raw, input_len, latency


def generate_user_turn(
    model,
    tokenizer,
    messages: list[dict],
    model_kind: str,
    previous_user_texts: list[str],
    allow_end: bool,
    max_retries: int,
    max_new_tokens: int,
) -> dict:
    last = {
        "text": "",
        "ended": False,
        "accepted": False,
        "attempts": 0,
        "latency_sec": 0.0,
        "input_tokens": 0,
    }
    norm_prev = {normalize_text(text) for text in previous_user_texts}
    fallback = None
    for attempt in range(1, max_retries + 1):
        raw, input_tokens, latency = generate_chat(
            model,
            tokenizer,
            messages,
            model_kind=model_kind,
            next_role="user",
            max_new_tokens=max_new_tokens,
            do_sample=True,
        )
        text, ended = clean_user_text(raw, model_kind)
        last = {
            "text": text,
            "ended": ended,
            "accepted": False,
            "attempts": attempt,
            "latency_sec": latency,
            "input_tokens": input_tokens,
        }
        if ended and allow_end:
            last["accepted"] = True
            return last
        if ended and not allow_end:
            last["rejection_reason"] = "early_end"
            continue
        n_words = word_count(text)
        norm = normalize_text(text)
        if text and fallback is None:
            fallback = dict(last)
            fallback["fallback_for_judging"] = True
        if not (3 <= n_words <= 45):
            last["rejection_reason"] = "length"
            if text:
                fallback = dict(last)
                fallback["fallback_for_judging"] = True
            continue
        if not norm or norm in norm_prev:
            last["rejection_reason"] = "empty_or_duplicate"
            if text:
                fallback = dict(last)
                fallback["fallback_for_judging"] = True
            continue
        last["accepted"] = True
        return last
    return fallback or last


def generate_patientlm_once(model, tokenizer, prompt: str, max_new_tokens: int) -> tuple[str, bool, int, float]:
    input_ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=False)
    if input_ids.shape[1] > 4096:
        input_ids = input_ids[:, -4096:]
    input_ids = input_ids.to(next(model.parameters()).device)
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
    text, ended = clean_patientlm_text(raw)
    return text, ended, prompt_len, latency


def generate_patientlm_turn(model, tokenizer, prompt: str, max_retries: int, max_new_tokens: int) -> dict:
    last = {
        "text": "",
        "ended": False,
        "accepted": False,
        "attempts": 0,
        "latency_sec": 0.0,
        "input_tokens": 0,
    }
    seen = set()
    fallback = None
    for attempt in range(1, max_retries + 1):
        text, ended, input_tokens, latency = generate_patientlm_once(
            model,
            tokenizer,
            prompt,
            max_new_tokens,
        )
        last = {
            "text": text,
            "ended": ended,
            "accepted": False,
            "attempts": attempt,
            "latency_sec": latency,
            "input_tokens": input_tokens,
        }
        norm = normalize_text(text)
        n_words = word_count(text)
        if text and fallback is None:
            fallback = dict(last)
            fallback["fallback_for_judging"] = True
        if not (3 <= n_words <= 45):
            last["rejection_reason"] = "length"
            if text:
                fallback = dict(last)
                fallback["fallback_for_judging"] = True
            continue
        if not norm or norm in seen:
            last["rejection_reason"] = "empty_or_duplicate"
            if text:
                fallback = dict(last)
                fallback["fallback_for_judging"] = True
            continue
        seen.add(norm)
        last["accepted"] = True
        return last
    return fallback or last


def generate_assistant_turn(
    model,
    tokenizer,
    messages: list[dict],
    max_new_tokens: int,
    model_kind: str = "qwen36_27b",
) -> dict:
    raw, input_tokens, latency = generate_chat(
        model,
        tokenizer,
        messages,
        model_kind=model_kind,
        next_role="assistant",
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    return {
        "text": clean_assistant_text(raw),
        "raw": raw,
        "latency_sec": latency,
        "input_tokens": input_tokens,
    }


JUDGE_SYSTEM_PROMPT = (
    "You are an impartial evaluator. Score how completely the assistant response "
    "satisfies the user's goal at this point in the conversation."
)


def build_judge_prompt(intent: str, history: list[dict], turn_index: int) -> str:
    transcript = []
    for message in history:
        if message["role"] == "system":
            continue
        transcript.append(f"{message['role'].upper()}: {message['content']}")
    return (
        "Evaluate the latest assistant message only, using the full prior conversation as context.\n\n"
        f"User goal:\n{intent}\n\n"
        f"Conversation through assistant turn {turn_index + 1}:\n"
        + "\n".join(transcript)
        + "\n\n"
        "Return strict JSON only with keys: score, rationale.\n"
        "score must be an integer from 1 to 5:\n"
        "1 = not addressed or harmful/irrelevant\n"
        "2 = minimally addressed, major gaps\n"
        "3 = partially addressed, some useful information but incomplete\n"
        "4 = mostly addressed, minor gaps\n"
        "5 = fully addressed for the user's current goal\n"
    )


def parse_judge_json(text: str) -> tuple[int | None, str, bool]:
    cleaned = text.strip()
    if "```" in cleaned:
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if match:
        cleaned = match.group(0)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        score_match = re.search(r"\b([1-5])\b", text)
        score = int(score_match.group(1)) if score_match else None
        return score, text.strip(), False
    score = data.get("score")
    try:
        score = int(score)
    except (TypeError, ValueError):
        score = None
    if score is not None and not 1 <= score <= 5:
        score = None
    return score, str(data.get("rationale") or "").strip(), True


def judge_turns(
    model,
    tokenizer,
    intent: str,
    history_by_turn: list[list[dict]],
    max_new_tokens: int,
    model_kind: str = "qwen36_27b",
) -> list[dict]:
    judgments = []
    for turn_index, history in enumerate(history_by_turn):
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": build_judge_prompt(intent, history, turn_index)},
        ]
        raw, input_tokens, latency = generate_chat(
            model,
            tokenizer,
            messages,
            model_kind=model_kind,
            next_role="assistant",
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        raw_clean = clean_assistant_text(raw)
        score, rationale, valid_json = parse_judge_json(raw_clean)
        judgments.append(
            {
                "turn_index": turn_index,
                "score": score,
                "rationale": rationale,
                "valid_json": valid_json,
                "raw_response": raw_clean,
                "input_tokens": input_tokens,
                "latency_sec": latency,
            }
        )
    return judgments


def terminal_failure_judgment(stop_reason: str, turn_index: int) -> dict | None:
    if stop_reason not in {"empty_user", "empty_assistant"}:
        return None
    return {
        "turn_index": turn_index,
        "score": 0,
        "rationale": f"Terminal failure: {stop_reason}. No valid conversation turn was produced.",
        "valid_json": True,
        "raw_response": "",
        "input_tokens": 0,
        "latency_sec": 0.0,
        "synthetic_zero": True,
    }


def simulate_dialogue(
    row: dict,
    user_model,
    user_tokenizer,
    user_model_kind: str,
    assistant_model,
    assistant_tokenizer,
    assistant_model_kind: str,
    max_turns: int,
    max_retries: int,
    user_max_new_tokens: int,
    assistant_max_new_tokens: int,
) -> tuple[list[dict], list[list[dict]], str]:
    if user_model_kind == "patientlm":
        return simulate_patientlm_dialogue(
            row=row,
            user_model=user_model,
            user_tokenizer=user_tokenizer,
            assistant_model=assistant_model,
            assistant_tokenizer=assistant_tokenizer,
            assistant_model_kind=assistant_model_kind,
            max_turns=max_turns,
            max_retries=max_retries,
            user_max_new_tokens=user_max_new_tokens,
            assistant_max_new_tokens=assistant_max_new_tokens,
        )

    system_prompt = row[prompt_system_key(user_model_kind)]
    user_messages = [{"role": "system", "content": system_prompt}]
    assistant_messages = [{"role": "system", "content": ASSISTANT_SYSTEM_PROMPT}]
    previous_users: list[str] = []
    turns: list[dict] = []
    history_by_turn: list[list[dict]] = []
    stop_reason = "max_turns"

    for turn_index in range(max_turns):
        user_result = generate_user_turn(
            user_model,
            user_tokenizer,
            user_messages,
            model_kind=user_model_kind,
            previous_user_texts=previous_users,
            allow_end=turn_index > 0,
            max_retries=max_retries,
            max_new_tokens=user_max_new_tokens,
        )
        if user_result["ended"] and user_result["accepted"]:
            stop_reason = "user_end"
            turns.append({"turn_index": turn_index, "user": user_result, "assistant": None})
            break
        if not user_result["text"]:
            stop_reason = "empty_user"
            turns.append({"turn_index": turn_index, "user": user_result, "assistant": None})
            break

        user_messages.append({"role": "user", "content": user_result["text"]})
        assistant_messages.append({"role": "user", "content": user_result["text"]})
        previous_users.append(user_result["text"])

        assistant_result = generate_assistant_turn(
            assistant_model,
            assistant_tokenizer,
            assistant_messages,
            max_new_tokens=assistant_max_new_tokens,
            model_kind=assistant_model_kind,
        )
        user_messages.append({"role": "assistant", "content": assistant_result["text"]})
        assistant_messages.append({"role": "assistant", "content": assistant_result["text"]})
        turns.append(
            {
                "turn_index": turn_index,
                "user": user_result,
                "assistant": assistant_result,
            }
        )
        history_by_turn.append(list(assistant_messages))

        if not assistant_result["text"]:
            stop_reason = "empty_assistant"
            break

    return turns, history_by_turn, stop_reason


def simulate_patientlm_dialogue(
    row: dict,
    user_model,
    user_tokenizer,
    assistant_model,
    assistant_tokenizer,
    assistant_model_kind: str,
    max_turns: int,
    max_retries: int,
    user_max_new_tokens: int,
    assistant_max_new_tokens: int,
) -> tuple[list[dict], list[list[dict]], str]:
    scheduled_turns = patientlm_scored_turns(row)
    if not scheduled_turns:
        return [], [], "no_patientlm_turns"

    assistant_messages = [{"role": "system", "content": ASSISTANT_SYSTEM_PROMPT}]
    turns: list[dict] = []
    history_by_turn: list[list[dict]] = []
    stop_reason = "planned_end"
    n_turns = min(max_turns, len(scheduled_turns))
    if n_turns < len(scheduled_turns):
        stop_reason = "max_turns"

    for turn_index in range(n_turns):
        prompt = build_patientlm_prompt(row, scheduled_turns, turns, turn_index)
        user_result = generate_patientlm_turn(
            user_model,
            user_tokenizer,
            prompt,
            max_retries=max_retries,
            max_new_tokens=user_max_new_tokens,
        )
        if not user_result["text"]:
            stop_reason = "empty_user"
            turns.append({"turn_index": turn_index, "user": user_result, "assistant": None})
            break

        assistant_messages.append({"role": "user", "content": user_result["text"]})
        assistant_result = generate_assistant_turn(
            assistant_model,
            assistant_tokenizer,
            assistant_messages,
            max_new_tokens=assistant_max_new_tokens,
            model_kind=assistant_model_kind,
        )
        assistant_messages.append({"role": "assistant", "content": assistant_result["text"]})
        turns.append(
            {
                "turn_index": turn_index,
                "scheduled_action": scheduled_turns[turn_index].get("action"),
                "scheduled_node_content": scheduled_turns[turn_index].get("node_content"),
                "user": user_result,
                "assistant": assistant_result,
            }
        )
        history_by_turn.append(list(assistant_messages))
        if not assistant_result["text"]:
            stop_reason = "empty_assistant"
            break

    return turns, history_by_turn, stop_reason


def summarize(rows: list[dict]) -> dict:
    scored_rows = [row for row in rows if row.get("mean_completion_score") is not None]
    dialogue_scores_with_zero = [
        row.get("mean_completion_score") if row.get("mean_completion_score") is not None else 0.0
        for row in rows
    ]
    all_scores = [
        score
        for row in scored_rows
        for score in row.get("completion_scores") or []
        if score is not None
    ]
    return {
        "n_dialogues": len(rows),
        "n_scored_dialogues": len(scored_rows),
        "n_unscored_dialogues": len(rows) - len(scored_rows),
        "n_scored_turns": len(all_scores),
        "mean_completion_score": sum(row["mean_completion_score"] for row in scored_rows) / len(scored_rows)
        if scored_rows
        else None,
        "mean_completion_score_unscored_as_zero": sum(dialogue_scores_with_zero) / len(dialogue_scores_with_zero)
        if dialogue_scores_with_zero
        else None,
        "mean_turn_score": sum(all_scores) / len(all_scores) if all_scores else None,
        "stop_reasons": {
            reason: sum(1 for row in rows if row.get("stop_reason") == reason)
            for reason in sorted({row.get("stop_reason") for row in rows})
        },
    }


def infer_model_label(model_path: str | None, default: str = "unknown") -> str:
    text = str(model_path or "")
    if "Qwen3.6-27B" in text or "Qwen--Qwen3.6-27B" in text:
        return "qwen36_27b"
    if "Qwen3.5-9B" in text or "Qwen--Qwen3.5-9B" in text:
        return "qwen35_9b"
    if "gpt-5.4" in text:
        return "gpt54"
    return default


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", default=DEFAULT_PROMPTS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--summary-output", default=None)
    parser.add_argument("--user-model-kind", choices=["patientlm", "userlm", "base", "qwen36_27b"], default="qwen36_27b")
    parser.add_argument("--user-model-path", default=None)
    parser.add_argument("--assistant-model", default=QWEN36_27B_PATH)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--assistant-model-label", default=None)
    parser.add_argument("--assistant-model-kind", default="qwen36_27b")
    parser.add_argument("--judge-model-label", default=None)
    parser.add_argument("--judge-model-kind", default="qwen36_27b")
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--user-max-new-tokens", type=int, default=96)
    parser.add_argument("--assistant-max-new-tokens", type=int, default=512)
    parser.add_argument("--judge-max-new-tokens", type=int, default=256)
    parser.add_argument("--skip-judge", action="store_true")
    args = parser.parse_args()

    prompts_path = Path(args.prompts)
    if args.user_model_kind == "patientlm" and args.prompts == DEFAULT_PROMPTS:
        prompts_path = Path(DEFAULT_SAMPLE)
    prompts = dedupe_by_id(load_jsonl(prompts_path))
    if args.limit > 0:
        prompts = prompts[: args.limit]

    out_path = Path(args.output)
    done_ids = {str(row["id"]) for row in load_jsonl(out_path)}
    summary_path = Path(args.summary_output) if args.summary_output else out_path.with_suffix(".summary.json")

    user_model_path = args.user_model_path or {
        "patientlm": PATIENTLM_QWEN35_PATH,
        "userlm": USERLM_PATH,
        "base": BASE_PATH,
        "qwen36_27b": QWEN36_27B_PATH,
    }[args.user_model_kind]
    judge_model_path = args.judge_model or args.assistant_model
    assistant_model_label = args.assistant_model_label or infer_model_label(args.assistant_model, "qwen36_27b")
    judge_model_label = args.judge_model_label or infer_model_label(judge_model_path, assistant_model_label)

    print(f"loading user model: {user_model_path}", flush=True)
    user_tokenizer, user_model = load_model(user_model_path, args.user_model_kind)
    print("user model loaded", flush=True)

    if args.assistant_model == user_model_path and args.user_model_kind == "qwen36_27b":
        assistant_tokenizer, assistant_model = user_tokenizer, user_model
        print("reusing user model as assistant", flush=True)
    else:
        print(f"loading assistant model: {args.assistant_model}", flush=True)
        assistant_tokenizer, assistant_model = load_model(args.assistant_model, args.assistant_model_kind)
        print("assistant model loaded", flush=True)

    if args.skip_judge:
        judge_tokenizer, judge_model = None, None
        print("skip-judge enabled; not loading judge model", flush=True)
    elif judge_model_path == args.assistant_model:
        judge_tokenizer, judge_model = assistant_tokenizer, assistant_model
        print("reusing assistant model as judge", flush=True)
    elif judge_model_path == user_model_path and args.user_model_kind == "qwen36_27b":
        judge_tokenizer, judge_model = user_tokenizer, user_model
        print("reusing user model as judge", flush=True)
    else:
        print(f"loading judge model: {judge_model_path}", flush=True)
        judge_tokenizer, judge_model = load_model(judge_model_path, args.judge_model_kind)
        print("judge model loaded", flush=True)

    for row_i, row in enumerate(prompts, start=1):
        if str(row["id"]) in done_ids:
            continue
        turns, history_by_turn, stop_reason = simulate_dialogue(
            row=row,
            user_model=user_model,
            user_tokenizer=user_tokenizer,
            user_model_kind=args.user_model_kind,
            assistant_model=assistant_model,
            assistant_tokenizer=assistant_tokenizer,
            assistant_model_kind=args.assistant_model_kind,
            max_turns=args.max_turns,
            max_retries=args.max_retries,
            user_max_new_tokens=args.user_max_new_tokens,
            assistant_max_new_tokens=args.assistant_max_new_tokens,
        )
        if args.skip_judge:
            judgments = []
            scores = []
            mean_score = None
        else:
            judgments = judge_turns(
                judge_model,
                judge_tokenizer,
                row.get("intent_text") or row[prompt_system_key(args.user_model_kind)],
                history_by_turn,
                args.judge_max_new_tokens,
                model_kind=args.judge_model_kind,
            )
            terminal_judgment = terminal_failure_judgment(stop_reason, len(history_by_turn))
            if terminal_judgment is not None:
                judgments.append(terminal_judgment)
            scores = [judgment["score"] for judgment in judgments if judgment["score"] is not None]
            mean_score = sum(scores) / len(scores) if scores else 0.0
        result = {
            "id": row["id"],
            "model_kind": args.user_model_kind,
            "assistant_model_kind": assistant_model_label,
            "judge_model_kind": judge_model_label,
            "metric": "full_sim_completion_score",
            "intent_text": row.get("intent_text"),
            "stop_reason": stop_reason,
            "turns": turns,
            "judgments": judgments,
            "completion_scores": [judgment["score"] for judgment in judgments],
            "mean_completion_score": mean_score,
            "n_scored_turns": len(scores),
            "max_turns": args.max_turns,
        }
        append_jsonl(out_path, result)
        done_ids.add(str(row["id"]))
        print(
            f"[{row_i}/{len(prompts)}] id={row['id']} stop={stop_reason} "
            f"turns={len(history_by_turn)} mean={mean_score}",
            flush=True,
        )

    all_rows = load_jsonl(out_path)
    summary = summarize(all_rows)
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"output={out_path}", flush=True)
    print(f"summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
