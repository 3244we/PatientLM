#!/usr/bin/env python3
"""Evaluate user-turn PPL for UserLM, Base, and PatientLM."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import types
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


DEFAULT_SAMPLE = (
    "./data/evaluation/"
    "sample_test.jsonl"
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
PATIENTLM_PATH = (
    "./code/training/merged/patientlm"
)
TRAIN_DIR = "./code/training"
QWEN35_LANGUAGE_PREFIX = "model.language_model.language_model.language_model."
QWEN35_LANGUAGE_TARGET = "model.language_model."
QWEN35_VISION_PREFIX = "model.language_model.visual."
QWEN35_VISION_TARGET = "model.visual."


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def scored_turns(row: dict) -> list[dict]:
    return [
        turn
        for turn in row["turns"]
        if turn.get("user_text") and turn.get("assistant_text")
    ]


def count_scored_turns(rows: list[dict]) -> int:
    return sum(len(scored_turns(row)) for row in rows)


def rows_for_scored_ppl(rows: list[dict]) -> list[dict]:
    filtered = []
    for row in rows:
        kept_turns = [
            turn
            for turn in row["turns"]
            if str(turn.get("action") or "").lower() == "terminate"
            or (turn.get("user_text") and turn.get("assistant_text"))
        ]
        new_row = dict(row)
        new_row["turns"] = kept_turns
        filtered.append(new_row)
    return filtered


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


def load_model(model_path: str):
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
    model = maybe_reload_qwen35_nested_keys(model, model_path).eval()
    return tokenizer, model


def load_qwen36_model(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    ).eval()
    return tokenizer, tokenizer, model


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
        "If the user's goal has already been satisfied, output exactly <END_CONVERSATION>. "
        "Do not explain your reasoning."
    )
    return [*messages, {"role": "user", "content": command}]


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


def manual_chat_text(messages: list[dict]) -> str:
    return "".join(
        f"<|im_start|>{message['role']}\n{message.get('content', '')}<|im_end|>\n"
        for message in messages
    )


def prefix_and_content_span(tokenizer, full_text: str, user_text: str) -> tuple[list[int], int, int]:
    target_text = user_text
    idx = full_text.rfind(target_text)
    if idx < 0 and user_text.rstrip() != user_text:
        target_text = user_text.rstrip()
        idx = full_text.rfind(target_text)
    if idx < 0:
        raise ValueError("could not locate user text in chat template")
    prefix_text = full_text[:idx]
    prefix_user_text = full_text[: idx + len(target_text)]
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    start = len(tokenizer.encode(prefix_text, add_special_tokens=False))
    end = len(tokenizer.encode(prefix_user_text, add_special_tokens=False))
    if not (0 <= start < end <= len(full_ids)):
        raise ValueError("invalid target span")
    return full_ids, start, end


def prompt_completion_span(tokenizer, prompt_text: str, completion_text: str) -> tuple[list[int], int, int]:
    full_text = prompt_text + completion_text
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    start = len(tokenizer.encode(prompt_text, add_special_tokens=False))
    end = len(full_ids)
    if not (0 <= start < end <= len(full_ids)):
        raise ValueError("invalid completion span")
    return full_ids, start, end


def score_span(model, input_ids: list[int], start: int, end: int) -> tuple[float, int]:
    device = next(model.parameters()).device
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits
        log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
        targets = ids[:, 1:]
        token_logp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)[0]
    # Token at position p is predicted by logits at p-1.
    pred_start = max(start - 1, 0)
    pred_end = max(end - 1, 0)
    if pred_end <= pred_start:
        return 0.0, 0
    nll = -token_logp[pred_start:pred_end].sum().item()
    return nll, pred_end - pred_start


def eval_chat_ppl(model_kind: str, rows: list[dict], prompt_by_id: dict[str, dict], out_path: Path, model_path: str | None = None) -> dict:
    model_path = model_path or {"userlm": USERLM_PATH, "base": BASE_PATH, "qwen36_27b": QWEN36_27B_PATH}[model_kind]
    print(f"loading {model_kind}: {model_path}", flush=True)
    if model_kind == "qwen36_27b":
        chat_processor, tokenizer, model = load_qwen36_model(model_path)
    else:
        tokenizer, model = load_model(model_path)
        chat_processor = tokenizer
    print(f"{model_kind} loaded", flush=True)

    total_nll = 0.0
    total_tokens = 0
    turn_count = 0
    errors = 0

    for row_i, row in enumerate(rows, start=1):
        prompt_row = prompt_by_id[str(row["id"])]
        system_prompt = prompt_row["userlm_system_prompt" if model_kind == "userlm" else "base_system_prompt"]
        history = [{"role": "system", "content": system_prompt}]
        turns = scored_turns(row)
        for turn in turns:
            user_text = turn.get("user_text") or ""
            if not user_text:
                continue
            messages = history + [{"role": "user", "content": user_text}]
            try:
                if model_kind == "qwen36_27b":
                    prompt_text = chat_processor.apply_chat_template(
                        qwen36_messages(qwen36_generation_messages(history)),
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    full_ids, start, end = prompt_completion_span(tokenizer, prompt_text, user_text.strip())
                elif model_kind == "userlm" and is_qwen35_model(model):
                    full_text = manual_chat_text(messages)
                    full_ids, start, end = prefix_and_content_span(tokenizer, full_text, user_text)
                else:
                    full_text = chat_processor.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                    full_ids, start, end = prefix_and_content_span(tokenizer, full_text, user_text)
                nll, n_tokens = score_span(model, full_ids, start, end)
                total_nll += nll
                total_tokens += n_tokens
                turn_count += 1
            except Exception as exc:
                errors += 1
                print(f"[{row_i}/{len(rows)}] {model_kind} id={row['id']} ERROR {exc}", flush=True)
            history.append({"role": "user", "content": user_text})
            assistant_text = turn.get("assistant_text") or ""
            if assistant_text:
                history.append({"role": "assistant", "content": assistant_text})
        if row_i % 10 == 0:
            loss = total_nll / max(total_tokens, 1)
            print(
                f"{model_kind} progress rows={row_i}/{len(rows)} turns={turn_count} "
                f"tokens={total_tokens} loss={loss:.8f} ppl={math.exp(loss):.8f}",
                flush=True,
            )

    loss = total_nll / total_tokens
    result = {
        "model_kind": model_kind,
        "metric": "user_turn_ppl",
        "turn_policy": "nonempty_assistant_pairs_only",
        "n_rows": len(rows),
        "n_user_turns": turn_count,
        "user_tokens": total_tokens,
        "nll": total_nll,
        "loss": loss,
        "ppl": math.exp(loss),
        "errors": errors,
    }
    write_json(out_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print(f"out={out_path}", flush=True)
    return result


def sample_to_parquet(rows: list[dict], path: Path) -> None:
    import pandas as pd

    records = []
    for row in rows:
        records.append(
            {
                "id": row["id"],
                "system_prompt": row["system_prompt"],
                "has_natural_ending": row.get("has_natural_ending"),
                "turns_json": json.dumps(row["turns"], ensure_ascii=False),
            }
        )
    pd.DataFrame(records).to_parquet(path, index=False)


def eval_patientlm_ppl(rows: list[dict], out_path: Path, max_length: int, model_path: str | None = None) -> dict:
    sys.path.insert(0, TRAIN_DIR)
    try:
        import omegaconf  # noqa: F401, PLC0415
    except ModuleNotFoundError:
        sys.modules["omegaconf"] = types.SimpleNamespace(ListConfig=list)
    from patientlm_dataset import SEG_USER, PatientLMDataset  # noqa: PLC0415

    model_path = model_path or PATIENTLM_PATH
    print(f"loading patientlm: {model_path}", flush=True)
    tokenizer, model = load_model(model_path)
    print("patientlm loaded", flush=True)

    rows = rows_for_scored_ppl(rows)
    turn_count = count_scored_turns(rows)
    with tempfile.TemporaryDirectory(prefix="patientlm_ppl_") as tmp:
        parquet_path = Path(tmp) / "sample.parquet"
        sample_to_parquet(rows, parquet_path)
        dataset = PatientLMDataset(
            str(parquet_path),
            tokenizer,
            {"max_length": max_length, "truncation": "right", "pad_mode": "no_padding"},
        )

        total_nll = 0.0
        total_tokens = 0
        device = next(model.parameters()).device
        for idx in range(len(dataset)):
            item = dataset[idx]
            input_ids = item["input_ids"].unsqueeze(0).to(device)
            attention_mask = item["attention_mask"].unsqueeze(0).to(device)
            segment_label = item["segment_label"].unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
                targets = input_ids[:, 1:]
                token_logp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                user_mask = segment_label[:, 1:] == SEG_USER
                if user_mask.any():
                    total_nll += (-token_logp[user_mask]).sum().item()
                    total_tokens += int(user_mask.sum().item())
            if (idx + 1) % 10 == 0:
                loss = total_nll / max(total_tokens, 1)
                print(
                    f"patientlm progress rows={idx + 1}/{len(dataset)} "
                    f"tokens={total_tokens} loss={loss:.8f} ppl={math.exp(loss):.8f}",
                    flush=True,
                )

    loss = total_nll / total_tokens
    result = {
        "model_kind": "patientlm",
        "metric": "user_turn_ppl",
        "turn_policy": "nonempty_assistant_pairs_only",
        "n_rows": len(rows),
        "n_user_turns": turn_count,
        "user_tokens": total_tokens,
        "nll": total_nll,
        "loss": loss,
        "ppl": math.exp(loss),
    }
    write_json(out_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print(f"out={out_path}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-kind", choices=["userlm", "base", "patientlm", "qwen36_27b"], required=True)
    parser.add_argument("--sample", default=DEFAULT_SAMPLE)
    parser.add_argument("--prompts", default=DEFAULT_PROMPTS)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--max-length", type=int, default=4096)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.sample))
    if args.limit > 0:
        rows = rows[: args.limit]
    if args.model_kind == "patientlm":
        eval_patientlm_ppl(rows, Path(args.output), args.max_length, args.model_path)
        return

    prompt_rows = load_jsonl(Path(args.prompts))
    prompt_by_id = {str(row["id"]): row for row in prompt_rows}
    eval_chat_ppl(args.model_kind, rows, prompt_by_id, Path(args.output), args.model_path)


if __name__ == "__main__":
    main()
