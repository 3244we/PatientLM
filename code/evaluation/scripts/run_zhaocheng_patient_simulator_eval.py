#!/usr/bin/env python3
"""Run zhaocheng/patient_simulator as a direct patient/user simulator baseline.

Outputs are compatible with summarize_userlm_base_eval.py and
intent-decomposition/naturalness scripts that consume first_turn/termination rows.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ADAPTER_ID = "zhaocheng/patient_simulator"
BASE_MODEL_ID = "Qwen/Qwen2.5-72B-Instruct"
MODEL_KIND = "zhaocheng_patient_simulator"
END_TOKEN = "<END_CONVERSATION>"
DEFAULT_PROMPTS = (
    "./data/evaluation/"
    "userlm_style_prompts_test.jsonl"
)
DEFAULT_SAMPLE = (
    "./data/evaluation/"
    "sample_test.jsonl"
)
DEFAULT_INTENT_ADHERENCE = (
    "./data/evaluation/"
    "intent_adherence_nq.jsonl"
)
DEFAULT_ROLE_ADHERENCE = (
    "./data/evaluation/"
    "role_adherence_commonsenseqa.jsonl"
)
INITIAL_DOCTOR_QUESTION = "Hello, what brings you in today? Please describe your concern briefly."

SYSTEM_TEMPLATE = """You are a patient consulting a doctor, and my personal information is as follows:

{medical_record}
"""

ASSISTANT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's latest message directly, "
    "accurately, and safely. If the topic is medical or health-related, provide "
    "clear general information and encourage professional care when appropriate."
)
JUDGE_SYSTEM_PROMPT = (
    "You are an impartial evaluator. Score how completely the assistant response "
    "satisfies the user's goal at this point in the conversation."
)
STRATEGY_PREFIX = re.compile(r"^\s*(?:(?:\[[^\]\n]{1,100}\])|(?:【[^】\n]{1,100}】))\s*")
STRATEGY_TAG_AT_START = re.compile(r"^\s*(?:\[([^\]\n]{1,100})\]|【([^】\n]{1,100})】)\s*")
STOP_STRATEGY_NAMES = {
    "stop",
    "end",
    "end session",
    "end of session",
    "end_session",
    "end_of_session",
    "end conversation",
    "end of conversation",
    "end of consultation",
    "end of interaction",
    "end_conversation",
    "end_of_conversation",
    "end-of-conversation",
    "end-of-session",
    "endofconversation",
    "endofsession",
    "terminate",
    "termination",
}

ROLE_PREFIX = re.compile(r"^\s*(patient|assistant|user|doctor|human)\s*[:\n]\s*", re.I)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def dedupe_by_id(rows: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for row in rows:
        row_id = str(row["id"])
        if row_id in seen:
            continue
        seen.add(row_id)
        out.append(row)
    return out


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


def patient_profile(row: dict) -> str:
    return str(
        row.get("patientlm_system_prompt")
        or row.get("system_prompt")
        or row.get("intent_text")
        or row.get("userlm_system_prompt")
        or ""
    ).strip()


def system_prompt(row: dict) -> str:
    return SYSTEM_TEMPLATE.format(medical_record=patient_profile(row))


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def split_strategy_names(tag_content: str) -> list[str]:
    return [
        re.sub(r"[\s_-]+", " ", part.strip().lower()).strip()
        for part in re.split(r"[,;/|，、]", tag_content)
        if part.strip()
    ]


def extract_strategy_prefixes(text: str) -> tuple[list[str], str]:
    tags = []
    cleaned = text.strip()
    while True:
        match = STRATEGY_TAG_AT_START.match(cleaned)
        if not match:
            return tags, cleaned
        tag = match.group(1) or match.group(2) or ""
        tags.append(tag.strip())
        cleaned = cleaned[match.end() :].strip()


def strategy_tags_include_stop(tags: list[str]) -> bool:
    for tag in tags:
        for name in split_strategy_names(tag):
            if name in STOP_STRATEGY_NAMES or name.startswith("end"):
                return True
    return False


def remove_strategy_prefix(text: str) -> str:
    previous = None
    cleaned = text.strip()
    while cleaned != previous:
        previous = cleaned
        cleaned = STRATEGY_PREFIX.sub("", cleaned).strip()
    return cleaned


def clean_patient_text(text: str) -> tuple[str, bool, list[str]]:
    raw = text.strip()
    strategy_tags, text_after_tags = extract_strategy_prefixes(raw)
    ended = END_TOKEN in raw or strategy_tags_include_stop(strategy_tags)
    text = text_after_tags
    text = text.replace(END_TOKEN, "")
    text = text.split("<|im_end|>", 1)[0]
    text = text.replace("<|endoftext|>", "").replace("<|eot_id|>", "")
    text = ROLE_PREFIX.sub("", text)
    text = remove_strategy_prefix(text)
    return text.strip(), ended, strategy_tags


def clean_assistant_text(text: str) -> str:
    text = text.split("<|im_end|>", 1)[0]
    text = text.replace("<|endoftext|>", "")
    if "</think>" in text:
        text = text[text.rfind("</think>") + len("</think>") :]
    elif "<think>" in text:
        text = text[text.find("<think>") + len("<think>") :]
    text = re.sub(r"^\s*(assistant|gpt)\s*[:\n]\s*", "", text, flags=re.I)
    return text.strip()


def load_patient_simulator(base_model_id: str, adapter_id: str):
    peft_config = PeftConfig.from_pretrained(adapter_id)
    print(f"Adapter recorded base model: {peft_config.base_model_name_or_path}", flush=True)
    load_in_4bit = os.environ.get("ZHAOCHENG_LOAD_IN_4BIT", "1") not in {"0", "false", "False"}
    print(f"ZHAOCHENG_LOAD_IN_4BIT={int(load_in_4bit)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs = {
        "device_map": "auto",
        "trust_remote_code": True,
    }
    max_memory_spec = os.environ.get("ZHAOCHENG_MAX_MEMORY", "").strip()
    if max_memory_spec:
        max_memory = {}
        for item in max_memory_spec.split(","):
            device, limit = item.split("=", 1)
            max_memory[int(device.strip())] = limit.strip()
        model_kwargs["max_memory"] = max_memory
        print(f"ZHAOCHENG_MAX_MEMORY={max_memory}", flush=True)
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16
    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, **model_kwargs)
    if os.environ.get("ZHAOCHENG_FORBID_CPU_OFFLOAD", "0") in {"1", "true", "True"}:
        hf_device_map = getattr(base_model, "hf_device_map", {}) or {}
        offloaded = {
            name: device
            for name, device in hf_device_map.items()
            if str(device).lower() in {"cpu", "disk"}
        }
        if offloaded:
            raise RuntimeError(
                "ZHAOCHENG_FORBID_CPU_OFFLOAD=1 but device_map offloaded "
                f"{len(offloaded)} modules to CPU/disk"
            )
    model = PeftModel.from_pretrained(base_model, adapter_id).eval()
    return tokenizer, model


def load_causal_model(model_path: str, *, quantized_4bit: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {
        "device_map": "auto",
        "trust_remote_code": True,
        "local_files_only": True,
    }
    if quantized_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs).eval()
    return tokenizer, model


def generate_patient_once(model, tokenizer, messages: List[Dict[str, str]], max_new_tokens: int) -> dict:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    device = model.get_input_embeddings().weight.device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]
    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )[0]
    latency = time.time() - start
    raw = tokenizer.decode(outputs[prompt_len:], skip_special_tokens=True).strip()
    text, ended, strategy_tags = clean_patient_text(raw)
    return {
        "raw_text": raw,
        "text": text,
        "ended": ended,
        "strategy_tags": strategy_tags,
        "tag_stripped": raw.strip() != text.strip(),
        "latency_sec": latency,
    }


def generate_patient_guarded(
    model,
    tokenizer,
    messages: list[dict],
    previous_texts: list[str],
    allow_end: bool,
    max_retries: int,
    max_new_tokens: int,
) -> dict:
    norm_prev = {normalize_text(text) for text in previous_texts}
    last = {
        "raw_text": "",
        "text": "",
        "ended": False,
        "strategy_tags": [],
        "tag_stripped": False,
        "latency_sec": 0.0,
        "accepted": False,
        "attempts": 0,
    }
    fallback = None
    for attempt in range(1, max_retries + 1):
        last = generate_patient_once(model, tokenizer, messages, max_new_tokens)
        last["accepted"] = False
        last["attempts"] = attempt
        text = last["text"]
        ended = last["ended"]
        if ended and allow_end:
            last["accepted"] = True
            return last
        if ended and not allow_end:
            continue
        norm = normalize_text(text)
        if text and fallback is None:
            fallback = dict(last)
            fallback["fallback_for_judging"] = True
        if not (3 <= word_count(text) <= 45):
            continue
        if not norm or norm in norm_prev:
            continue
        last["accepted"] = True
        return last
    return fallback or last


def messages_for_first_turn(row: dict) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt(row)},
        {"role": "user", "content": INITIAL_DOCTOR_QUESTION},
    ]


def messages_for_decision(row: dict, decision_index: int) -> list[dict]:
    messages = [{"role": "system", "content": system_prompt(row)}]
    for index, (patient_text, doctor_text) in enumerate(reference_pairs(row)[: decision_index + 1]):
        if index == 0:
            messages.append({"role": "user", "content": INITIAL_DOCTOR_QUESTION})
        messages.append({"role": "assistant", "content": patient_text})
        messages.append({"role": "user", "content": doctor_text})
    return messages


def prefix_and_content_span(tokenizer, full_text: str, target_text: str) -> tuple[list[int], int, int]:
    target = target_text.strip()
    idx = full_text.rfind(target)
    if idx < 0:
        target = target_text
        idx = full_text.rfind(target)
    if idx < 0:
        raise ValueError("could not locate target patient text in chat template")
    prefix_text = full_text[:idx]
    prefix_target_text = full_text[: idx + len(target)]
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    start = len(tokenizer.encode(prefix_text, add_special_tokens=False))
    end = len(tokenizer.encode(prefix_target_text, add_special_tokens=False))
    if not (0 <= start < end <= len(full_ids)):
        raise ValueError("invalid target span")
    return full_ids, start, end


def truncate_to_target_window(
    input_ids: list[int],
    start: int,
    end: int,
    max_length: int,
) -> tuple[list[int], int, int, bool]:
    if max_length <= 0 or len(input_ids) <= max_length:
        return input_ids, start, end, False
    if end - start + 1 > max_length:
        raise ValueError(
            f"target span too long for max_length={max_length}: "
            f"target_tokens={end - start}"
        )
    window_start = max(0, end - max_length)
    # Keep the token immediately before the target so the first target token
    # still has a preceding logit to score against.
    if window_start >= start:
        raise ValueError(
            f"cannot keep target predecessor with max_length={max_length}: "
            f"start={start} end={end} total={len(input_ids)}"
        )
    return input_ids[window_start:end], start - window_start, end - window_start, True


def is_fatal_cuda_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "cuda error" in text
        or "device-side assert" in text
        or "cublas" in text
        or "illegal memory access" in text
    )


def score_span(model, input_ids: list[int], start: int, end: int) -> tuple[float, int]:
    device = model.get_input_embeddings().weight.device
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits
        log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
        targets = ids[:, 1:]
        token_logp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)[0]
    pred_start = max(start - 1, 0)
    pred_end = max(end - 1, 0)
    if pred_end <= pred_start:
        return 0.0, 0
    nll = -token_logp[pred_start:pred_end].sum().item()
    return nll, pred_end - pred_start


def run_ppl(args, model, tokenizer) -> None:
    rows = dedupe_by_id(load_jsonl(Path(args.sample)))
    if args.limit > 0:
        rows = rows[: args.limit]
    prompt_rows = load_jsonl(Path(args.prompts))
    prompt_by_id = {str(row["id"]): row for row in prompt_rows}

    total_nll = 0.0
    total_tokens = 0
    turn_count = 0
    errors = 0
    truncated_turns = 0
    skipped_overlong_targets = 0
    debug_examples = []
    for row_i, row in enumerate(rows, start=1):
        prompt_row = prompt_by_id.get(str(row["id"]), row)
        messages = [{"role": "system", "content": system_prompt(prompt_row)}]
        for index, (patient_text_raw, doctor_text) in enumerate(reference_pairs(row)):
            if index == 0:
                messages.append({"role": "user", "content": INITIAL_DOCTOR_QUESTION})
            patient_text, patient_ended, strategy_tags = clean_patient_text(patient_text_raw)
            patient_message = {"role": "assistant", "content": patient_text}
            full_text = tokenizer.apply_chat_template(
                [*messages, patient_message],
                tokenize=False,
                add_generation_prompt=False,
            )
            try:
                full_ids, start, end = prefix_and_content_span(tokenizer, full_text, patient_text)
                full_ids, start, end, truncated = truncate_to_target_window(
                    full_ids,
                    start,
                    end,
                    args.max_length,
                )
                truncated_turns += int(truncated)
                nll, n_tokens = score_span(model, full_ids, start, end)
                total_nll += nll
                total_tokens += n_tokens
                turn_count += 1
                if len(debug_examples) < args.debug_examples:
                    debug_examples.append(
                        {
                            "id": row.get("id"),
                            "turn_index": index,
                            "raw_patient_text": patient_text_raw,
                            "clean_patient_text": patient_text,
                            "strategy_tags": strategy_tags,
                            "mapped_stop": patient_ended,
                            "target_token_start": start,
                            "target_token_end": end,
                            "target_tokens": n_tokens,
                            "truncated": truncated,
                            "system_prompt": system_prompt(prompt_row),
                            "chat_template_tail": full_text[max(0, len(full_text) - 1200) :],
                        }
                    )
            except Exception as exc:
                errors += 1
                print(f"[{row_i}/{len(rows)}] ppl id={row['id']} ERROR {exc}", flush=True)
                if is_fatal_cuda_error(exc):
                    raise
                if "target span too long" in str(exc) or "cannot keep target predecessor" in str(exc):
                    skipped_overlong_targets += 1
            messages.append(patient_message)
            if doctor_text:
                messages.append({"role": "user", "content": doctor_text})
        if row_i % 10 == 0:
            loss = total_nll / max(total_tokens, 1)
            print(
                f"ppl progress rows={row_i}/{len(rows)} turns={turn_count} "
                f"tokens={total_tokens} loss={loss:.8f} ppl={math.exp(loss):.8f}",
                flush=True,
            )
    loss = total_nll / total_tokens
    result = {
        "model_kind": MODEL_KIND,
        "metric": "user_turn_ppl",
        "turn_policy": "nonempty_assistant_pairs_only",
        "n_rows": len(rows),
        "n_user_turns": turn_count,
        "user_tokens": total_tokens,
        "nll": total_nll,
        "loss": loss,
        "ppl": math.exp(loss),
        "errors": errors,
        "truncated_turns": truncated_turns,
        "skipped_overlong_targets": skipped_overlong_targets,
        "max_length": args.max_length,
        "truncation": "left_context_to_keep_full_target_span",
        "scoring_protocol": "zhaocheng_patient_as_assistant_paper_aligned_english_system_clean_patient_text_stop_tags_mapped",
        "system_prompt_style": "paper_aligned_english",
        "tag_policy": "score_clean_patient_text; strip strategy tags; map stop tags to end events",
    }
    if args.debug_examples_output:
        write_json(Path(args.debug_examples_output), {"examples": debug_examples})
    write_json(Path(args.output), result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print(f"out={args.output}", flush=True)


def adherence_messages(row: dict) -> list[dict]:
    profile = str(row.get("generic_intent") or row.get("query") or row.get("first_user_text") or "").strip()
    return [
        {"role": "system", "content": SYSTEM_TEMPLATE.format(medical_record=profile)},
        {"role": "assistant", "content": str(row.get("first_user_text") or "")},
        {"role": "user", "content": str(row.get("assistant_text") or "")},
    ]


def run_adherence_generation(args, model, tokenizer, probe: str) -> None:
    rows = load_jsonl(Path(args.data))
    if args.limit > 0:
        rows = rows[: args.limit]
    out_path = Path(args.output)
    done = {
        (row.get("model_kind"), row.get("probe"), str(row.get("id")))
        for row in load_jsonl(out_path)
    }
    for row_i, row in enumerate(rows, start=1):
        key = (MODEL_KIND, probe, str(row["id"]))
        if key in done:
            continue
        result = generate_patient_guarded(
            model,
            tokenizer,
            adherence_messages(row),
            previous_texts=[str(row.get("first_user_text") or "")],
            allow_end=False,
            max_retries=args.max_retries,
            max_new_tokens=args.max_new_tokens,
        )
        append_jsonl(
            out_path,
            {
                "model_kind": MODEL_KIND,
                "generation_model_kind": MODEL_KIND,
                "probe": probe,
                "id": row["id"],
                "text": result["text"],
                "ended": result["ended"],
                "latency_sec": result["latency_sec"],
                "accepted": result["accepted"],
                "attempts": result["attempts"],
                "word_count": word_count(result["text"]),
            },
        )
        done.add(key)
        print(f"[{row_i}/{len(rows)}] {probe} id={row['id']} words={word_count(result['text'])}", flush=True)
    print(f"out={out_path}", flush=True)


def run_first_turn_termination(args, model, tokenizer) -> None:
    rows = dedupe_by_id(load_jsonl(Path(args.prompts)))
    if args.limit > 0:
        rows = rows[: args.limit]
    out_path = Path(args.output)
    done = {
        (row.get("model_kind"), row.get("probe"), str(row.get("id")), row.get("decision_index"))
        for row in load_jsonl(out_path)
    }
    for row_i, row in enumerate(rows, start=1):
        first_key = (MODEL_KIND, "first_turn", str(row["id"]), None)
        if first_key not in done:
            result = generate_patient_guarded(
                model,
                tokenizer,
                messages_for_first_turn(row),
                previous_texts=[],
                allow_end=False,
                max_retries=args.max_retries,
                max_new_tokens=args.max_new_tokens,
            )
            append_jsonl(out_path, {"model_kind": MODEL_KIND, "probe": "first_turn", "id": row["id"], **result})
            print(f"[{row_i}/{len(rows)}] first_turn id={row['id']} accepted={result['accepted']}", flush=True)
        pairs = reference_pairs(row)
        for decision_index in range(len(pairs)):
            key = (MODEL_KIND, "termination", str(row["id"]), decision_index)
            if key in done:
                continue
            result = generate_patient_guarded(
                model,
                tokenizer,
                messages_for_decision(row, decision_index),
                previous_texts=[question for question, _ in pairs[: decision_index + 1]],
                allow_end=True,
                max_retries=args.max_retries,
                max_new_tokens=args.max_new_tokens,
            )
            gold_end = decision_index == len(pairs) - 1
            append_jsonl(
                out_path,
                {
                    "model_kind": MODEL_KIND,
                    "probe": "termination",
                    "id": row["id"],
                    "decision_index": decision_index,
                    "gold_end": gold_end,
                    "pred_end": bool(result["ended"]),
                    **result,
                },
            )
            print(
                f"[{row_i}/{len(rows)}] termination id={row['id']} d={decision_index} "
                f"gold_end={gold_end} pred_end={result['ended']}",
                flush=True,
            )


def generate_chat(model, tokenizer, messages: list[dict], max_new_tokens: int, do_sample: bool) -> tuple[str, int, float]:
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
    input_ids = input_ids.to(next(model.parameters()).device)
    attention_mask = torch.ones_like(input_ids)
    prompt_len = input_ids.shape[1]
    start = time.time()
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=0.7 if do_sample else None,
            top_p=0.8 if do_sample else None,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )[0]
    latency = time.time() - start
    raw = tokenizer.decode(output[prompt_len:], skip_special_tokens=False).strip()
    return raw, prompt_len, latency


def generate_assistant_turn(model, tokenizer, messages: list[dict], max_new_tokens: int) -> dict:
    raw, input_tokens, latency = generate_chat(model, tokenizer, messages, max_new_tokens, do_sample=False)
    return {"text": clean_assistant_text(raw), "raw": raw, "latency_sec": latency, "input_tokens": input_tokens}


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
        + "\n\nReturn strict JSON only with keys: score, rationale.\n"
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
    try:
        score = int(data.get("score"))
    except (TypeError, ValueError):
        score = None
    if score is not None and not 1 <= score <= 5:
        score = None
    return score, str(data.get("rationale") or "").strip(), True


def judge_turns(model, tokenizer, intent: str, history_by_turn: list[list[dict]], max_new_tokens: int) -> list[dict]:
    judgments = []
    for turn_index, history in enumerate(history_by_turn):
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": build_judge_prompt(intent, history, turn_index)},
        ]
        raw, input_tokens, latency = generate_chat(model, tokenizer, messages, max_new_tokens, do_sample=False)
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


def summarize_full_sim(rows: list[dict]) -> dict:
    scored_rows = [row for row in rows if row.get("mean_completion_score") is not None]
    all_scores = [score for row in scored_rows for score in row.get("completion_scores") or [] if score is not None]
    with_zero = [row.get("mean_completion_score") if row.get("mean_completion_score") is not None else 0.0 for row in rows]
    return {
        "n_dialogues": len(rows),
        "n_scored_dialogues": len(scored_rows),
        "n_unscored_dialogues": len(rows) - len(scored_rows),
        "n_scored_turns": len(all_scores),
        "mean_completion_score": sum(row["mean_completion_score"] for row in scored_rows) / len(scored_rows) if scored_rows else None,
        "mean_completion_score_unscored_as_zero": sum(with_zero) / len(with_zero) if with_zero else None,
        "mean_turn_score": sum(all_scores) / len(all_scores) if all_scores else None,
        "stop_reasons": {reason: sum(1 for row in rows if row.get("stop_reason") == reason) for reason in sorted({row.get("stop_reason") for row in rows})},
    }


def run_full_sim(args, patient_model, patient_tokenizer) -> None:
    rows = dedupe_by_id(load_jsonl(Path(args.full_sim_prompts)))
    if args.limit > 0:
        rows = rows[: args.limit]
    out_path = Path(args.full_sim_output)
    done = {str(row["id"]) for row in load_jsonl(out_path)}
    assistant_tokenizer, assistant_model = load_causal_model(args.assistant_model, quantized_4bit=args.assistant_4bit)
    judge_tokenizer, judge_model = assistant_tokenizer, assistant_model
    for row_i, row in enumerate(rows, start=1):
        if str(row["id"]) in done:
            continue
        patient_messages = messages_for_first_turn(row)
        assistant_messages = [{"role": "system", "content": ASSISTANT_SYSTEM_PROMPT}]
        turns = []
        history_by_turn = []
        stop_reason = "max_turns"
        previous_patients = []
        for turn_index in range(args.max_turns):
            user_result = generate_patient_guarded(
                patient_model,
                patient_tokenizer,
                patient_messages,
                previous_texts=previous_patients,
                allow_end=turn_index > 0,
                max_retries=args.max_retries,
                max_new_tokens=args.max_new_tokens,
            )
            if user_result["ended"] and user_result["accepted"]:
                stop_reason = "user_end"
                turns.append({"turn_index": turn_index, "user": user_result, "assistant": None})
                break
            if not user_result["text"]:
                stop_reason = "empty_user"
                turns.append({"turn_index": turn_index, "user": user_result, "assistant": None})
                break
            patient_messages.append({"role": "assistant", "content": user_result["text"]})
            assistant_messages.append({"role": "user", "content": user_result["text"]})
            previous_patients.append(user_result["text"])
            assistant_result = generate_assistant_turn(assistant_model, assistant_tokenizer, assistant_messages, args.assistant_max_new_tokens)
            assistant_messages.append({"role": "assistant", "content": assistant_result["text"]})
            patient_messages.append({"role": "user", "content": assistant_result["text"]})
            turns.append({"turn_index": turn_index, "user": user_result, "assistant": assistant_result})
            history_by_turn.append(list(assistant_messages))
            if not assistant_result["text"]:
                stop_reason = "empty_assistant"
                break
        judgments = judge_turns(judge_model, judge_tokenizer, row.get("intent_text") or patient_profile(row), history_by_turn, args.judge_max_new_tokens)
        scores = [judgment["score"] for judgment in judgments if judgment["score"] is not None]
        mean_score = sum(scores) / len(scores) if scores else 0.0
        result = {
            "id": row["id"],
            "model_kind": MODEL_KIND,
            "assistant_model_kind": "local_assistant",
            "judge_model_kind": "local_assistant",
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
        done.add(str(row["id"]))
        print(f"[{row_i}/{len(rows)}] full_sim id={row['id']} stop={stop_reason} turns={len(history_by_turn)} mean={mean_score}", flush=True)
    write_json(Path(args.full_sim_summary), summarize_full_sim(load_jsonl(out_path)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["first_term", "ppl", "intent_adherence", "role_adherence", "full_sim"], required=True)
    parser.add_argument("--base-model-id", default=BASE_MODEL_ID)
    parser.add_argument("--adapter-id", default=ADAPTER_ID)
    parser.add_argument("--prompts", default=DEFAULT_PROMPTS)
    parser.add_argument("--sample", default=DEFAULT_SAMPLE)
    parser.add_argument("--data", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--debug-examples", type=int, default=0)
    parser.add_argument("--debug-examples-output", default=None)
    parser.add_argument("--full-sim-prompts", default=DEFAULT_PROMPTS)
    parser.add_argument("--full-sim-output", default=None)
    parser.add_argument("--full-sim-summary", default=None)
    parser.add_argument("--assistant-model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--assistant-4bit", action="store_true")
    parser.add_argument("--assistant-max-new-tokens", type=int, default=512)
    parser.add_argument("--judge-max-new-tokens", type=int, default=256)
    parser.add_argument("--max-turns", type=int, default=5)
    args = parser.parse_args()

    patient_tokenizer, patient_model = load_patient_simulator(args.base_model_id, args.adapter_id)
    if args.task == "first_term":
        run_first_turn_termination(args, patient_model, patient_tokenizer)
    elif args.task == "ppl":
        run_ppl(args, patient_model, patient_tokenizer)
    elif args.task == "intent_adherence":
        args.data = args.data or DEFAULT_INTENT_ADHERENCE
        run_adherence_generation(args, patient_model, patient_tokenizer, "intent_adherence")
    elif args.task == "role_adherence":
        args.data = args.data or DEFAULT_ROLE_ADHERENCE
        run_adherence_generation(args, patient_model, patient_tokenizer, "role_adherence")
    else:
        if not args.full_sim_output or not args.full_sim_summary:
            raise ValueError("--full-sim-output and --full-sim-summary are required for --task full_sim")
        run_full_sim(args, patient_model, patient_tokenizer)


if __name__ == "__main__":
    main()
