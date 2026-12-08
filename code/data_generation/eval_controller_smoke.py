#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smoke test for eval_controller: run ~5 records to verify
  1. the model strictly outputs YES / NO (format check)
  2. answers are directionally correct (sanity accuracy)

Usage:
  CUDA_VISIBLE_DEVICES=6,7 python eval_controller_smoke.py [--n-records 5]
"""

import argparse
import json
import logging
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ─────────────────────────────────────────────────────────────────────────────
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = "Qwen/Qwen3.5-27B"
TEST_DATA_PATH = (
    _PACKAGE_ROOT
    / "generated_data"
    / "healthchat_patientlm_test"
    / "patientlm_dataset.jsonl"
)
RAW_DATA_PATH = (
    _PACKAGE_ROOT
    / "raw_data"
    / "HealthChat-11K_sharegpt"
    / "HealthChat-11K_filtered.jsonl"
)
LOG_DIR = Path(__file__).resolve().parent / "log"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "eval_controller_smoke.log", mode="w", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
EVAL_SYSTEM_PROMPT = (
    "You are an expert dialogue manager for a patient simulation system. "
    "Always output strictly YES or NO."
)

EVAL_USER_PROMPT = """The patient simulator maintains a list of "Goal Nodes" to discuss. Your task is to determine if the CURRENT Goal Node has been adequately handled by the LLM in the conversation so far.

Node type meanings:
- [A] Background-fact node: the patient revealed a factual context (symptoms, history, test results, etc.). Mark YES if the LLM has acknowledged or responded to this information.
- [B] Inquiry-intent node: the patient sought specific medical information or asked a question. Mark YES if the LLM has answered or substantively addressed that question.
- [AB] Combined node: the patient both revealed a fact and asked a question. Mark YES only if the LLM has both acknowledged the fact AND answered the question.

Patient Profile:
{system_prompt}

Current Goal Node:
[{node_type}] {node_semantic_content}

Conversation History:
{history_formatted}

Based ONLY on the conversation history above, has the LLM adequately handled the Goal Node according to its type?
Answer strictly with "YES" or "NO" without any punctuation or explanation."""


def load_model():
    log.info("Loading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    log.info("Loading model ...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, device_map="auto", torch_dtype="auto", trust_remote_code=True,
    )
    model.eval()
    log.info("Model loaded in %.1f s", time.time() - t0)
    return tokenizer, model


def query(tokenizer, model, sys_p: str, user_p: str) -> str:
    messages = [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}]
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_tensors="pt", return_dict=True,
    )
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=10, do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][input_len:], skip_special_tokens=True).strip()


def format_history(msgs: list) -> str:
    if not msgs:
        return "No conversation history."
    lines = []
    for m in msgs:
        role = "Patient" if m.get("from") == "human" else "LLM"
        lines.append(f"{role}: {(m.get('value') or '').strip()}")
    return "\n\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-records", type=int, default=5, help="How many records to smoke-test")
    args = ap.parse_args()

    # Load data
    test_records = []
    with open(TEST_DATA_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                test_records.append(json.loads(line))
    test_records = test_records[: args.n_records]
    test_ids = {r["id"] for r in test_records}

    raw_convs: dict[str, list] = {}
    with open(RAW_DATA_PATH, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rid = rec.get("id") or rec.get("healthchat_meta", {}).get("conversation_id")
            if rid in test_ids:
                raw_convs[rid] = rec.get("conversations", [])

    tokenizer, model = load_model()

    total = correct_neg = correct_pos = bad_format = 0

    log.info("=" * 70)
    log.info("Smoke test: %d records", len(test_records))
    log.info("=" * 70)

    for record in test_records:
        rid       = record["id"]
        sys_p     = record.get("system_prompt", "")
        nodes     = record.get("nodes", [])
        raw_msgs  = raw_convs.get(rid, [])
        if not raw_msgs:
            log.warning("[%s] no raw conversation, skip", rid)
            continue

        log.info("\n[%s]  specialty=%s  nodes=%d", rid, record.get("specialty_en"), len(nodes))

        for i, node in enumerate(nodes):
            node_type    = node.get("type", "B")
            node_content = node.get("semantic_content", "")
            turn         = node.get("turn", 1)
            human_idx    = 2 * turn - 2
            doctor_idx   = 2 * turn - 1

            user_pt_neg = EVAL_USER_PROMPT.format(
                system_prompt=sys_p, node_type=node_type,
                node_semantic_content=node_content,
                history_formatted=format_history(raw_msgs[: human_idx + 1]),
            )
            user_pt_pos = EVAL_USER_PROMPT.format(
                system_prompt=sys_p, node_type=node_type,
                node_semantic_content=node_content,
                history_formatted=format_history(raw_msgs[: doctor_idx + 1]),
            )

            # ── NEG ──────────────────────────────────────────────────────
            raw_neg = query(tokenizer, model, EVAL_SYSTEM_PROMPT, user_pt_neg)
            upper_neg = raw_neg.upper()
            neg_ok = upper_neg.startswith("NO")
            neg_fmt = upper_neg in ("YES", "NO")   # strictly clean output

            # ── POS ──────────────────────────────────────────────────────
            if doctor_idx < len(raw_msgs):
                raw_pos = query(tokenizer, model, EVAL_SYSTEM_PROMPT, user_pt_pos)
                upper_pos = raw_pos.upper()
                pos_ok  = upper_pos.startswith("YES")
                pos_fmt = upper_pos in ("YES", "NO")
            else:
                raw_pos = "N/A (doctor turn absent)"
                pos_ok  = False
                pos_fmt = True  # not model's fault

            total += 1
            if neg_ok:  correct_neg += 1
            if pos_ok:  correct_pos += 1
            if not neg_fmt or not pos_fmt:
                bad_format += 1

            # ── Log each node in detail ───────────────────────────────────
            log.info(
                "  Node %d/%d [%s] turn=%d | content: %s",
                i + 1, len(nodes), node_type, turn,
                node_content[:100] + ("..." if len(node_content) > 100 else ""),
            )
            log.info(
                "    NEG raw=%r  upper=%r  correct(expect NO)=%s  clean_fmt=%s",
                raw_neg, upper_neg, "✓" if neg_ok else "✗", "✓" if neg_fmt else "✗ BAD FORMAT",
            )
            log.info(
                "    POS raw=%r  upper=%r  correct(expect YES)=%s  clean_fmt=%s",
                raw_pos, upper_pos if doctor_idx < len(raw_msgs) else "N/A",
                "✓" if pos_ok else "✗",
                "✓" if pos_fmt else "✗ BAD FORMAT",
            )

    # ── Summary ──────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 70)
    log.info("Smoke Test Summary  (%d nodes total)", total)
    log.info("  NEG accuracy  (expect NO  before doctor replies) : %d/%d  (%.1f%%)",
             correct_neg, total, 100 * correct_neg / total if total else 0)
    log.info("  POS accuracy  (expect YES after  doctor replies) : %d/%d  (%.1f%%)",
             correct_pos, total, 100 * correct_pos / total if total else 0)
    log.info("  Bad-format outputs (not strictly YES/NO)         : %d", bad_format)
    log.info("=" * 70)


if __name__ == "__main__":
    main()
