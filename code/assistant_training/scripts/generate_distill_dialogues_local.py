#!/usr/bin/env python3
import argparse
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from common import append_jsonl, extract_json_object, iter_jsonl, load_text, normalize_dialogue


DEFAULT_QWEN36_27B_PATH = (
    "Qwen/Qwen3.6-27B"
)

DEFAULT_SYSTEM = (
    "You generate safe, realistic medical training dialogues. "
    "Return valid JSON only. Do not include hidden reasoning."
)


def get_model_class(model_path: str):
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


def load_local_model(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_cls = get_model_class(model_path)
    model = model_cls.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    ).eval()
    return tokenizer, model


def generate_one(
    tokenizer,
    model,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": DEFAULT_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    try:
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        )
    except TypeError:
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
    inputs = encoded if hasattr(encoded, "keys") else {"input_ids": encoded}
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    if "attention_mask" not in inputs:
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    input_len = inputs["input_ids"].shape[1]

    eos_ids = []
    for token_id in [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")]:
        if isinstance(token_id, int) and token_id >= 0 and token_id not in eos_ids:
            eos_ids.append(token_id)

    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": True,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "eos_token_id": eos_ids or tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }
    start = time.time()
    with torch.no_grad():
        output = model.generate(**inputs, **generate_kwargs)[0]
    raw = tokenizer.decode(output[input_len:], skip_special_tokens=False).strip()
    return {
        "text": raw,
        "input_tokens": input_len,
        "latency_sec": time.time() - start,
    }


def call_teacher(
    tokenizer,
    model,
    seed: Dict[str, Any],
    prompt_template: str,
    model_path: str,
    min_turns: int,
    max_turns: int,
    temperature: float,
    top_p: float,
    top_k: int,
    max_new_tokens: int,
    retries: int,
) -> Dict[str, Any]:
    prompt = (
        prompt_template
        .replace("{patient_seed}", str(seed["patient_seed"]))
        .replace("{min_turns}", str(min_turns))
        .replace("{max_turns}", str(max_turns))
    )
    last_error: Optional[str] = None
    last_raw = ""
    for attempt in range(1, retries + 2):
        try:
            result = generate_one(
                tokenizer,
                model,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
            content = result["text"]
            last_raw = content
            parsed = extract_json_object(content)
            dialogue = normalize_dialogue(parsed.get("dialogue") if parsed else None)
            if not parsed or not dialogue:
                raise ValueError("teacher did not return valid alternating dialogue JSON")
            user_turns = sum(1 for msg in dialogue if msg["role"] == "user")
            assistant_turns = sum(1 for msg in dialogue if msg["role"] == "assistant")
            if not (min_turns <= user_turns <= max_turns and user_turns == assistant_turns):
                raise ValueError(f"bad turn count: user={user_turns}, assistant={assistant_turns}")
            return {
                "case_id": seed["case_id"],
                "source_path": seed.get("source_path"),
                "patient_seed": seed["patient_seed"],
                "teacher_model": "local_qwen3.6_27b",
                "teacher_model_path": model_path,
                "specialty": parsed.get("specialty"),
                "patient_profile": parsed.get("patient_profile"),
                "clinical_goal": parsed.get("clinical_goal"),
                "safety_notes": parsed.get("safety_notes", []),
                "dialogue": dialogue,
                "raw_teacher_output": content,
                "input_tokens": result.get("input_tokens"),
                "latency_sec": result.get("latency_sec"),
                "status": "ok",
            }
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            print(f"retry {attempt}/{retries + 1} case={seed.get('case_id')} error={last_error}", flush=True)

    return {
        "case_id": seed.get("case_id"),
        "source_path": seed.get("source_path"),
        "patient_seed": seed.get("patient_seed"),
        "teacher_model": "local_qwen3.6_27b",
        "teacher_model_path": model_path,
        "status": "failed",
        "error": last_error,
        "raw_teacher_output": last_raw,
    }


def load_existing_case_ids(path: Path) -> set:
    if not path.exists():
        return set()
    return {row["case_id"] for row in iter_jsonl(path) if isinstance(row.get("case_id"), str)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", default=DEFAULT_QWEN36_27B_PATH)
    parser.add_argument("--prompt-template", default="prompts/dialogue_teacher_prompt.md")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--min-turns", type=int, default=5)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    prompt_template = load_text(Path(args.prompt_template))
    seeds = list(iter_jsonl(Path(args.seeds)))[: args.limit]
    if args.resume:
        done = load_existing_case_ids(output)
        seeds = [seed for seed in seeds if seed.get("case_id") not in done]

    print(f"Loading local teacher: {args.model_path}", flush=True)
    tokenizer, model = load_local_model(args.model_path)
    print(f"Generating {len(seeds)} dialogues locally", flush=True)

    ok = 0
    failed = 0
    for idx, seed in enumerate(seeds, start=1):
        row = call_teacher(
            tokenizer,
            model,
            seed,
            prompt_template,
            args.model_path,
            args.min_turns,
            args.max_turns,
            args.temperature,
            args.top_p,
            args.top_k,
            args.max_new_tokens,
            args.retries,
        )
        append_jsonl(output, row)
        if row.get("status") == "ok":
            ok += 1
        else:
            failed += 1
        print(f"[{idx}/{len(seeds)}] ok={ok} failed={failed} case={row.get('case_id')}", flush=True)


if __name__ == "__main__":
    main()
