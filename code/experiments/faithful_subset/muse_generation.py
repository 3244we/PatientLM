"""Muse-Glimmer-30B loading and greedy batched generation.

Muse Glimmer is a reasoning model whose chat template defaults to a high reasoning
strength. The judge passes reasoning_strength=low and parses the answer only from the
final user-channel message; the reasoning channel is returned separately.
"""

from __future__ import annotations

import re
import time

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

END_MARKERS = ("<|eot|>", "<|eom|>", "<|end_of_text|>", "<|start|>")


def load_muse(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
    ).eval()
    return tokenizer, model


def stop_token_ids(tokenizer) -> list[int]:
    ids = []
    for tok in ("<|eot|>", "<|end_of_text|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id and tid not in ids:
            ids.append(tid)
    return ids


def split_channels(raw: str) -> tuple[str, str, bool]:
    """Return (final user-channel text, reasoning text, has_final)."""
    def cut(segment: str) -> str:
        positions = [segment.find(m) for m in END_MARKERS if segment.find(m) >= 0]
        return (segment[: min(positions)] if positions else segment).strip()

    reasoning = "\n".join(cut(m) for m in re.split(r"to=self<\|message\|>", raw)[1:])
    finals = re.split(r"to=user<\|message\|>", raw)
    if len(finals) > 1:
        return cut(finals[-1]), reasoning, True
    if "to=self" not in raw and "<|message|>" in raw:
        # No explicit recipient on the final message.
        return cut(raw.split("<|message|>")[-1]), reasoning, True
    return "", reasoning, False


def generate_batch(model, tokenizer, batch_messages, reasoning_strength: str, max_new_tokens: int, stop_ids):
    """Left-padded greedy batch generation; returns [(raw, input_len, output_len)], latency."""
    texts = [
        tokenizer.apply_chat_template(
            m, tokenize=False, add_generation_prompt=True, reasoning_strength=reasoning_strength
        )
        for m in batch_messages
    ]
    tokenizer.padding_side = "left"
    enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}
    width = enc["input_ids"].shape[1]
    start = time.time()
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=stop_ids,
            pad_token_id=tokenizer.pad_token_id or stop_ids[0],
        )
    latency = time.time() - start
    results = []
    for i in range(len(texts)):
        new = out[i, width:].tolist()
        n_out = len(new)
        for j, tid in enumerate(new):
            if tid in stop_ids:
                n_out = j + 1
                break
        raw = tokenizer.decode(new[:n_out], skip_special_tokens=False)
        results.append((raw, int(enc["attention_mask"][i].sum().item()), n_out))
    return results, latency
