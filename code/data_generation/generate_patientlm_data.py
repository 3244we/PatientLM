#!/usr/bin/env python3
"""
PatientLM data generation pipeline.

Three-stage generation per conversation:
  Stage 1 — Generate a de-detailed structured summary.
  Stage 2 — Generate system_prompt from the summary.
  Stage 3 — Generate each node's semantic_content one by one, each call
             receiving the system_prompt and all previously generated nodes
             as context.

Already-processed IDs are skipped automatically on every run (auto-resume).

Usage:
  # Normal mode — process all conversations
  CUDA_VISIBLE_DEVICES=0 python generate_patientlm_data.py

  # Limit to N conversations
  CUDA_VISIBLE_DEVICES=0 python generate_patientlm_data.py --max-convs 100

  # Test mode — 200 randomly sampled conversations, fixed seed
  CUDA_VISIBLE_DEVICES=0 python generate_patientlm_data.py --test
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompts import (
    SPECIALTY_CONTEXT,
    build_summary_prompt,
    build_node_prompt,
    build_system_prompt_prompt,
    get_code_category,
)

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
_HERE = Path(__file__).parent
_PROJECT = _HERE.parents[1]

MODEL_PATH = "Qwen/Qwen3.5-27B"

# Default input is the ShareGPT file produced by tools/filter_healthchat.py.
DATA_PATH = (
    _PROJECT
    / "raw_data"
    / "HealthChat-11K_sharegpt"
    / "HealthChat-11K_filtered.jsonl"
)

OUTPUT_DIR = _PROJECT / "generated_data" / "healthchat_patientlm_filtered"
OUTPUT_PATH = OUTPUT_DIR / "patientlm_dataset.jsonl"
FAILED_PATH = OUTPUT_DIR / "failed.jsonl"

# ─────────────────────────────────────────────────────────────────────────────
# Generation config
# ─────────────────────────────────────────────────────────────────────────────
MAX_D_RATIO = 0.6        # skip conversation if >60 % of user turns are D-only
MIN_AB_TURNS = 1         # skip conversation with no A/B turns at all
MAX_MSG_LEN = 800        # truncate individual messages beyond this char length
SUMMARY_MAX_NEW = 4096
SYSTEM_PROMPT_MAX_NEW = 4096
NODE_MAX_NEW = 4096

TEST_SIZE = 500          # number of conversations sampled in test mode
TEST_SEED = 42           # fixed random seed for reproducibility

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Model helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_model(model_path: str) -> tuple[Any, Any]:
    log.info("Loading model from %s …", model_path)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
    )
    model.eval()
    log.info("Model loaded in %.1f s", time.time() - t0)
    return tokenizer, model


_DEFAULT_SYSTEM = "You are a precise medical data annotation expert. Always output valid JSON."


def call_llm(
    tokenizer: Any,
    model: Any,
    user_prompt: str,
    max_new_tokens: int,
    system_content: str = _DEFAULT_SYSTEM,
) -> tuple[str, int, int]:
    """
    Run a single inference.

    Returns:
        (decoded_text, n_input_tokens, n_output_tokens)
    """
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user",   "content": user_prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    )
    first_device = next(model.parameters()).device
    inputs = {k: v.to(first_device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            min_p=0.0,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    new_ids = out[0][input_len:]
    n_output = len(new_ids)
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip(), input_len, n_output


# ─────────────────────────────────────────────────────────────────────────────
# JSON parsing helpers
# ─────────────────────────────────────────────────────────────────────────────


def _extract_json(text: str) -> str:
    """
    Pull the last complete top-level {...} block out of model output.

    Using the last block (instead of the first) avoids accidentally picking up
    JSON format examples that appear inside the model's thinking/reasoning text.
    """
    # Strip markdown code fences if present
    text = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`").strip()
    # Collect all top-level {...} blocks
    blocks: list[str] = []
    depth = 0
    start: int | None = None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                blocks.append(text[start : i + 1])
                start = None
    if not blocks:
        return text
    return blocks[-1]


_PLACEHOLDER_RE = re.compile(r"^[.\s\-_*#/\\|<>\[\](){}]+$")
def _is_placeholder(s: str) -> bool:
    """Return True if the string looks like a model-generated placeholder (e.g. '...', '---')."""
    stripped = s.strip()
    if not stripped:
        return True
    if len(stripped) <= 10 and _PLACEHOLDER_RE.match(stripped):
        return True
    return False


def parse_system_prompt_response(raw: str) -> str | None:
    """Return the system_prompt string, or None on failure."""
    try:
        obj = json.loads(_extract_json(raw))
        sp = obj.get("system_prompt", "")
        if not isinstance(sp, str) or not sp.strip() or _is_placeholder(sp):
            return None
        return sp.strip()
    except Exception:
        return None


def parse_summary_response(raw: str) -> dict[str, Any] | None:
    """Return the structured summary dict, or None on failure."""
    try:
        obj = json.loads(_extract_json(raw))
        summary = obj.get("summary", {})
        if not isinstance(summary, dict):
            return None

        identity = summary.get("identity", "")
        specialty_context = summary.get("specialty_context", "")
        primary_goal = summary.get("primary_goal", "")
        secondary_goals = summary.get("secondary_goals", [])
        style_summary = summary.get("style_summary", "")
        interaction_rules = summary.get("interaction_rules", [])

        if not all(
            isinstance(v, str) and v.strip() and not _is_placeholder(v)
            for v in (identity, specialty_context, primary_goal, style_summary)
        ):
            return None
        if not isinstance(secondary_goals, list):
            return None

        # interaction_rules is optional but must be a list of strings when present
        if not isinstance(interaction_rules, list):
            interaction_rules = []
        interaction_rules = [
            r.strip() for r in interaction_rules
            if isinstance(r, str) and r.strip() and not _is_placeholder(r)
        ]

        return {
            "identity": identity.strip(),
            "specialty_context": specialty_context.strip(),
            "primary_goal": primary_goal.strip(),
            "secondary_goals": [
                x.strip() for x in secondary_goals
                if isinstance(x, str) and x.strip() and not _is_placeholder(x)
            ],
            "style_summary": style_summary.strip(),
            "interaction_rules": interaction_rules,
        }
    except Exception:
        return None


def parse_node_response(raw: str) -> list[dict] | None:
    """Return a list of node dicts [{type, semantic_content}], or None."""
    try:
        obj = json.loads(_extract_json(raw))
        nodes = obj.get("nodes", [])
        if not isinstance(nodes, list):
            return None
        result = []
        for n in nodes:
            t = n.get("type", "")
            sc = n.get("semantic_content", "")
            if t in ("A", "B", "AB") and isinstance(sc, str) and sc.strip() and not _is_placeholder(sc):
                result.append({"type": t, "semantic_content": sc.strip()})
        return result if result else None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Conversation filtering
# ─────────────────────────────────────────────────────────────────────────────

def should_skip(record: dict) -> tuple[bool, str]:
    meta = record.get("healthchat_meta", {})

    # Filter out non-health conversations
    spec_id = meta.get("specialty_conversation_classification", 0)
    if spec_id == 22:
        return True, "specialty=22 (not health)"

    # Filter unknown specialty
    if spec_id not in SPECIALTY_CONTEXT:
        return True, f"unknown specialty {spec_id}"

    taxonomy: list[dict] = meta.get("taxonomy_messages_classified", [])
    if not taxonomy:
        return True, "no taxonomy annotations"

    # Count D-only turns and AB turns
    d_only = 0
    ab_turns = 0
    for entry in taxonomy:
        codes: list[str] = entry.get("taxonomy_codes", [])
        cats = {get_code_category(c) for c in codes}
        has_ab = bool(cats & {"A", "B"})
        has_only_d = bool(cats) and cats <= {"D"}
        if has_ab:
            ab_turns += 1
        if has_only_d and not has_ab:
            d_only += 1

    total = len(taxonomy)
    if total > 0 and d_only / total > MAX_D_RATIO:
        return True, f"too many D-only turns ({d_only}/{total})"

    if ab_turns < MIN_AB_TURNS:
        return True, f"no A/B turns found"

    return False, ""


# ─────────────────────────────────────────────────────────────────────────────
# Per-conversation generation
# ─────────────────────────────────────────────────────────────────────────────

def process_conversation(
    record: dict,
    tokenizer: Any,
    model: Any,
    raw_out: Any = None,
    ckpt_out: Any = None,
    ckpt_data: dict | None = None,
) -> tuple[dict | None, dict]:
    """
    Run the three-stage pipeline for one conversation.

    Args:
        raw_out:   optional writable file handle for raw_responses.jsonl
        ckpt_out:  optional writable file handle for checkpoints.jsonl
        ckpt_data: pre-loaded checkpoint dict for this conv_id (from load_checkpoints)

    Returns:
        (output_dict_or_None, token_stats)
        token_stats keys: summary_in, summary_out, sp_in, sp_out, node_calls,
                          node_in_total, node_out_total, node_parse_failures
    """
    meta = record["healthchat_meta"]
    conv_id = record.get("id", meta.get("conversation_id", "unknown"))
    spec_id: int = meta["specialty_conversation_classification"]
    conversations: list[dict] = record.get("conversations", [])
    taxonomy: list[dict] = meta.get("taxonomy_messages_classified", [])

    token_stats: dict = {
        "summary_in": 0, "summary_out": 0,
        "sp_in": 0, "sp_out": 0,
        "node_calls": 0, "node_in_total": 0, "node_out_total": 0,
        "node_parse_failures": 0,
    }

    taxonomy_per_user_turn: list[list[str]] = [
        entry.get("taxonomy_codes", []) for entry in taxonomy
    ]

    # ── Stage 1: generate summary ──────────────────────────────────────────
    log.info("=" * 60)
    log.info("[%s] ===== Stage 1: Generate Summary =====", conv_id)
    if ckpt_data and "summary" in ckpt_data:
        summary = ckpt_data["summary"]
        log.info("[%s] Stage 1 RESUMED from checkpoint", conv_id)
    else:
        summary_prompt = build_summary_prompt(spec_id, conversations, taxonomy_per_user_turn)
        summary_raw, summary_in, summary_out = call_llm(
            tokenizer, model, summary_prompt, max_new_tokens=SUMMARY_MAX_NEW
        )
        if raw_out is not None:
            raw_out.write(json.dumps({"conv_id": conv_id, "stage": "summary", "raw": summary_raw}, ensure_ascii=False) + "\n")
            raw_out.flush()
        token_stats["summary_in"] = summary_in
        token_stats["summary_out"] = summary_out

        summary = parse_summary_response(summary_raw)
        if not summary:
            log.warning("[%s] Failed to parse summary. Raw: %s", conv_id, summary_raw[:200])
            return None, token_stats
        if ckpt_out is not None:
            ckpt_out.write(json.dumps({"conv_id": conv_id, "stage": "summary", "data": summary}, ensure_ascii=False) + "\n")
            ckpt_out.flush()
    log.info("[%s] Stage 1 SUCCESS: summary parsed OK", conv_id)

    # ── Stage 2: generate system_prompt from summary ───────────────────────
    log.info("=" * 60)
    log.info("[%s] ===== Stage 2: Generate System Prompt =====", conv_id)
    if ckpt_data and "system_prompt" in ckpt_data:
        system_prompt = ckpt_data["system_prompt"]
        log.info("[%s] Stage 2 RESUMED from checkpoint", conv_id)
    else:
        sp_prompt = build_system_prompt_prompt(summary)
        sp_raw, sp_in, sp_out = call_llm(tokenizer, model, sp_prompt, max_new_tokens=SYSTEM_PROMPT_MAX_NEW)
        if raw_out is not None:
            raw_out.write(json.dumps({"conv_id": conv_id, "stage": "system_prompt", "raw": sp_raw}, ensure_ascii=False) + "\n")
            raw_out.flush()
        token_stats["sp_in"] = sp_in
        token_stats["sp_out"] = sp_out
        system_prompt = parse_system_prompt_response(sp_raw)
        if not system_prompt:
            log.warning("[%s] Failed to parse system_prompt. Raw: %s", conv_id, sp_raw[:200])
            return None, token_stats
        if ckpt_out is not None:
            ckpt_out.write(json.dumps({"conv_id": conv_id, "stage": "system_prompt", "data": system_prompt}, ensure_ascii=False) + "\n")
            ckpt_out.flush()
    log.info("[%s] Stage 2 SUCCESS: system_prompt parsed OK", conv_id)

    # ── Stage 3: generate nodes one by one ─────────────────────────────────
    log.info("=" * 60)
    log.info("[%s] ===== Stage 3: Generate Nodes =====", conv_id)

    # Resume partial node progress if available
    if ckpt_data and "nodes_partial" in ckpt_data:
        node_ckpt = ckpt_data["nodes_partial"]
        generated_nodes: list[dict] = node_ckpt["nodes"]
        resume_from_turn = node_ckpt["completed_turn"]  # last completed user_turn_idx (1-indexed)
        log.info("[%s] Stage 3 RESUMED: %d nodes, completed up to turn %d", conv_id, len(generated_nodes), resume_from_turn)
    else:
        generated_nodes = []
        resume_from_turn = 0

    user_turn_idx = 0
    node_call_count = 0

    for msg in conversations:
        if msg.get("from") != "human":
            continue

        codes = (
            taxonomy_per_user_turn[user_turn_idx]
            if user_turn_idx < len(taxonomy_per_user_turn)
            else []
        )
        user_turn_idx += 1

        # Skip turns already processed in a previous run
        if user_turn_idx <= resume_from_turn:
            continue

        a_in = [c for c in codes if get_code_category(c) == "A"]
        b_in = [c for c in codes if get_code_category(c) == "B"]

        if not a_in and not b_in:
            continue

        content = (msg.get("value") or "").strip()
        if len(content) > MAX_MSG_LEN:
            content = content[:MAX_MSG_LEN] + "... [truncated]"

        ab_codes = a_in + b_in
        node_call_count += 1

        node_prompt = build_node_prompt(
            system_prompt=system_prompt,
            previous_nodes=generated_nodes,
            current_message=content,
            current_codes=ab_codes,
        )
        node_raw, n_in, n_out = call_llm(tokenizer, model, node_prompt, max_new_tokens=NODE_MAX_NEW)
        if raw_out is not None:
            raw_out.write(json.dumps({"conv_id": conv_id, "stage": "node", "turn": user_turn_idx, "node_call": node_call_count, "raw": node_raw}, ensure_ascii=False) + "\n")
            raw_out.flush()
        token_stats["node_calls"] += 1
        token_stats["node_in_total"] += n_in
        token_stats["node_out_total"] += n_out

        nodes = parse_node_response(node_raw)
        if nodes is None:
            log.warning(
                "[%s] Failed to parse node at user turn %d. Raw: %s",
                conv_id, user_turn_idx, node_raw[:200],
            )
            token_stats["node_parse_failures"] += 1
        else:
            log.info("[%s] Stage 3 Node #%d SUCCESS: generated %d node(s)", conv_id, node_call_count, len(nodes))
            for node in nodes:
                node["turn"] = user_turn_idx
            generated_nodes.extend(nodes)

        # Save node progress after each turn
        if ckpt_out is not None:
            ckpt_out.write(json.dumps({
                "conv_id": conv_id, "stage": "nodes_partial",
                "data": {"nodes": generated_nodes, "completed_turn": user_turn_idx},
            }, ensure_ascii=False) + "\n")
            ckpt_out.flush()

    log.info("[%s] ===== Stage 3 Complete: generated %d total nodes =====", conv_id, len(generated_nodes))

    if not generated_nodes:
        log.warning("[%s] No nodes generated, skipping.", conv_id)
        return None, token_stats

    for node in generated_nodes:
        node["end"] = False
    generated_nodes[-1]["end"] = True
    log.info("=" * 60)
    log.info("[%s] ===== Conversation Complete =====", conv_id)

    spec = SPECIALTY_CONTEXT.get(spec_id, {})
    result = {
        "id": conv_id,
        "specialty_id": spec_id,
        "specialty_en": spec.get("en", ""),
        "num_user_turns": user_turn_idx,
        "summary": summary,
        "system_prompt": system_prompt,
        "nodes": generated_nodes,
    }
    return result, token_stats


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def load_processed_ids(output_path: Path) -> set[str]:
    """Return IDs already present in the output file (for resume support)."""
    ids: set[str] = set()
    if not output_path.exists():
        return ids
    with open(output_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line)["id"])
            except Exception:
                pass
    return ids


def load_checkpoints(checkpoint_path: Path) -> dict[str, dict]:
    """
    Load per-stage intermediate results keyed by conv_id.

    Checkpoint file format (one JSON per line):
        {"conv_id": "...", "stage": "summary",       "data": {...}}
        {"conv_id": "...", "stage": "system_prompt",  "data": "..."}
        {"conv_id": "...", "stage": "nodes_partial",  "data": {"nodes": [...], "completed_turn": N}}

    Later entries override earlier ones for the same (conv_id, stage).
    """
    ckpts: dict[str, dict] = {}
    if not checkpoint_path.exists():
        return ckpts
    with open(checkpoint_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                cid = entry["conv_id"]
                stage = entry["stage"]
                if cid not in ckpts:
                    ckpts[cid] = {}
                ckpts[cid][stage] = entry["data"]
            except Exception:
                pass
    return ckpts


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate PatientLM training data.")
    ap.add_argument("--data", default=str(DATA_PATH), help="Input JSONL path")
    ap.add_argument("--output", default=str(OUTPUT_PATH), help="Output JSONL path")
    ap.add_argument("--model", default=MODEL_PATH, help="Model path")
    ap.add_argument("--max-convs", type=int, default=0, help="Max conversations (0=all)")
    ap.add_argument(
        "--test",
        action="store_true",
        help=f"Test mode: randomly sample {TEST_SIZE} conversations (seed={TEST_SEED}), "
             "output to generated_data/healthchat_patientlm_test/",
    )
    args = ap.parse_args()

    # ── Test mode: override output path and pre-sample records ────────────
    if args.test:
        test_output_dir = OUTPUT_DIR.parent / "healthchat_patientlm_test"
        args.output = str(test_output_dir / "patientlm_dataset.jsonl")
        failed_path = test_output_dir / "failed.jsonl"
        log.info("Test mode: seed=%d, sample=%d → %s", TEST_SEED, TEST_SIZE, args.output)

        # Load all valid records into memory and sample
        rng = random.Random(TEST_SEED)
        all_records: list[dict] = []
        with open(args.data, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    all_records.append(json.loads(line))

        # Filter first, then sample from valid pool
        valid_records = [r for r in all_records if not should_skip(r)[0]]
        sampled = rng.sample(valid_records, min(TEST_SIZE, len(valid_records)))
        log.info(
            "Total records: %d  valid: %d  sampled: %d",
            len(all_records), len(valid_records), len(sampled),
        )
    else:
        failed_path = FAILED_PATH
        sampled = None  # will stream from file

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    failed_path.parent.mkdir(parents=True, exist_ok=True)

    # Always auto-resume: skip IDs already present in the output file
    processed_ids = load_processed_ids(output_path)
    failed_ids = load_processed_ids(failed_path)
    if processed_ids or failed_ids:
        log.info(
            "Auto-resume: skipping %d already written + %d previously failed.",
            len(processed_ids), len(failed_ids),
        )
    processed_ids |= failed_ids  # skip both successes and known failures

    # Load model
    tokenizer, model = load_model(args.model)

    n_total = n_resume_skipped = n_filter_skipped = n_failed = n_written = 0

    # Token accumulators
    total_summary_in = total_summary_out = 0
    total_sp_in = total_sp_out = 0
    total_node_in = total_node_out = 0
    total_node_calls = total_node_parse_failures = 0

    # Timing — rolling sum avoids accumulating a list of 10 K floats
    total_conv_time = 0.0
    wall_start = time.time()

    def _iter_records():
        """Yield records from either the pre-sampled list or the streaming file."""
        if sampled is not None:
            yield from sampled
        else:
            with open(args.data, encoding="utf-8") as fin:
                for line in fin:
                    line = line.strip()
                    if line:
                        yield json.loads(line)

    stats_path = output_path.parent / "stats.json"
    raw_responses_path = output_path.parent / "raw_responses.jsonl"
    checkpoint_path = output_path.parent / "checkpoints.jsonl"

    # Load any partial-stage results from a previous interrupted run
    checkpoints = load_checkpoints(checkpoint_path)
    if checkpoints:
        log.info("Stage checkpoints loaded for %d conversation(s).", len(checkpoints))

    def _save_stats() -> None:
        elapsed = time.time() - wall_start
        n_processed = n_written + n_failed
        avg_conv_sec = total_conv_time / n_processed if n_processed else 0.0
        avg_summary_in = total_summary_in / n_processed if n_processed else 0.0
        avg_summary_out = total_summary_out / n_processed if n_processed else 0.0
        avg_sp_in  = total_sp_in  / n_processed if n_processed else 0.0
        avg_sp_out = total_sp_out / n_processed if n_processed else 0.0
        avg_node_in  = total_node_in  / total_node_calls if total_node_calls else 0.0
        avg_node_out = total_node_out / total_node_calls if total_node_calls else 0.0

        # Previously written (not failed) = processed_ids minus failed_ids
        # processed_ids was merged with failed_ids, so subtract back
        prev_written = len(processed_ids) - len(failed_ids)
        total_written_ever = prev_written + n_written

        stats = {
            "output": str(output_path),
            "elapsed_seconds": round(elapsed, 1),
            "avg_seconds_per_conv": round(avg_conv_sec, 2),
            "counts": {
                "total_seen_this_run": n_total,
                "written_this_run": n_written,
                "failed_this_run": n_failed,
                "skipped_resume": n_resume_skipped,
                "skipped_filter": n_filter_skipped,
                "prev_written_before_run": prev_written,
                "prev_failed_before_run": len(failed_ids),
                "total_written_ever": total_written_ever,
            },
            "tokens": {
                "avg_summary_input": round(avg_summary_in, 1),
                "avg_summary_output": round(avg_summary_out, 1),
                "avg_sp_input":    round(avg_sp_in, 1),
                "avg_sp_output":   round(avg_sp_out, 1),
                "avg_node_input":  round(avg_node_in, 1),
                "avg_node_output": round(avg_node_out, 1),
                "total_node_calls": total_node_calls,
                "total_node_parse_failures": total_node_parse_failures,
                "total_input_tokens": total_summary_in + total_sp_in + total_node_in,
                "total_output_tokens": total_summary_out + total_sp_out + total_node_out,
            },
        }
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

    with open(output_path, "a", encoding="utf-8") as fout, \
         open(failed_path, "a", encoding="utf-8") as ffail, \
         open(raw_responses_path, "a", encoding="utf-8") as fraw, \
         open(checkpoint_path, "a", encoding="utf-8") as fckpt:
        for record in _iter_records():
            conv_id = record.get("id") or record.get("healthchat_meta", {}).get("conversation_id", "")
            n_total += 1

            # Auto-resume: skip already done
            if conv_id in processed_ids:
                n_resume_skipped += 1
                continue

            # Filter
            skip, reason = should_skip(record)
            if skip:
                log.debug("Skip [%s]: %s", conv_id, reason)
                n_filter_skipped += 1
                continue

            # Generate
            conv_t0 = time.time()
            try:
                result, tok = process_conversation(
                    record, tokenizer, model,
                    raw_out=fraw,
                    ckpt_out=fckpt,
                    ckpt_data=checkpoints.get(conv_id),
                )
            except Exception as exc:
                log.error("[%s] Unexpected error: %s", conv_id, exc, exc_info=True)
                result, tok = None, {"summary_in": 0, "summary_out": 0,
                                     "sp_in": 0, "sp_out": 0, "node_calls": 0,
                                     "node_in_total": 0, "node_out_total": 0,
                                     "node_parse_failures": 0}

            conv_elapsed = time.time() - conv_t0
            total_conv_time += conv_elapsed

            # Accumulate token stats
            total_summary_in += tok["summary_in"]
            total_summary_out += tok["summary_out"]
            total_sp_in  += tok["sp_in"]
            total_sp_out += tok["sp_out"]
            total_node_in    += tok["node_in_total"]
            total_node_out   += tok["node_out_total"]
            total_node_calls += tok["node_calls"]
            total_node_parse_failures += tok["node_parse_failures"]

            if result is None:
                n_failed += 1
                ffail.write(json.dumps({"id": conv_id}, ensure_ascii=False) + "\n")
                ffail.flush()
            else:
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()
                n_written += 1

            n_processed = n_written + n_failed
            if n_processed > 0:
                avg_t = total_conv_time / n_processed
                log.info(
                    "Progress: seen=%d  written=%d  failed=%d  "
                    "filter_skip=%d  resume_skip=%d  "
                    "avg_time=%.1fs  avg_summary_out=%.0f  avg_sp_out=%.0f  avg_node_out=%.0f",
                    n_total, n_written, n_failed,
                    n_filter_skipped, n_resume_skipped,
                    avg_t,
                    total_summary_out / n_processed,
                    total_sp_out / n_processed,
                    total_node_out / total_node_calls if total_node_calls else 0,
                )
                _save_stats()

            if args.max_convs and n_written >= args.max_convs:
                log.info("Reached --max-convs %d, stopping.", args.max_convs)
                break

    elapsed = time.time() - wall_start
    n_processed = n_written + n_failed
    avg_t = total_conv_time / n_processed if n_processed else 0.0
    log.info(
        "Done. elapsed=%.1fs  avg_conv=%.1fs  "
        "written=%d  failed=%d  filter_skip=%d  resume_skip=%d",
        elapsed, avg_t, n_written, n_failed, n_filter_skipped, n_resume_skipped,
    )
    log.info(
        "Tokens — summary_in=%.0f  summary_out=%.0f  sp_in=%.0f  sp_out=%.0f  "
        "node_in=%.0f  node_out=%.0f",
        total_summary_in / n_processed if n_processed else 0,
        total_summary_out / n_processed if n_processed else 0,
        total_sp_in  / n_processed if n_processed else 0,
        total_sp_out / n_processed if n_processed else 0,
        total_node_in  / total_node_calls if total_node_calls else 0,
        total_node_out / total_node_calls if total_node_calls else 0,
    )
    _save_stats()
    log.info("Stats → %s", stats_path)
    log.info("Output → %s", args.output)


if __name__ == "__main__":
    sys.exit(main())
