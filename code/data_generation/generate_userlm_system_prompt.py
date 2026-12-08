#!/usr/bin/env python3
"""Generate paper-style UserLM system prompts for PatientLM records.

The output stays unsplit. Downstream training data preparation can apply the
same train/val split policy as the current PatientLM pipeline.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_HERE = Path(__file__).parent
_PROJECT = _HERE.parents[1]
_TRAIN_DIR = _PROJECT / "code" / "training"
sys.path.insert(0, str(_TRAIN_DIR))

from prepare_data import (  # noqa: E402
    build_turns,
    count_user_turns,
    extract_user_assistant_turns,
    load_healthchat,
    load_patientlm,
    process_sample,
)

MODEL_PATH = "Qwen/Qwen3.6-27B"
PATIENTLM_PATH = (
    _PROJECT
    / "generated_data"
    / "healthchat_patientlm_filtered_node_ctrl_terminal_cut"
    / "patientlm_dataset_with_controller_prompt.jsonl"
)
HEALTHCHAT_PATH = (
    _PROJECT
    / "raw_data"
    / "HealthChat-11K_sharegpt"
    / "HealthChat-11K_sharegpt.jsonl"
)
HEALTHBENCH_RAW_PATH = (
    _PROJECT
    / "generated_data"
    / "healthbench_patientlm_multiturn"
    / "healthbench_multiturn_raw.jsonl"
)
OUTPUT_DIR = _PROJECT / "generated_data" / "healthchat_userlm_system_prompt_full"
OUTPUT_PATH = OUTPUT_DIR / "userlm_system_prompts.jsonl"
FAILED_PATH = OUTPUT_DIR / "failed.jsonl"

MAX_NEW_TOKENS = 192
MAX_MSG_CHARS = 800
MAX_INPUT_TOKENS = 8192
MAX_RETRIES = 2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

INTENT_SYSTEM_PROMPT = (
    "You create high-level user intents for medical and health user-simulation "
    "benchmarks. Return only one intent sentence."
)

INTENT_USER_TEMPLATE = """\
You are given the conversation history between a user and an assistant model.
Your task is to create a high-level summary of the user's intent from the conversation.

The summary will condition a UserLM-style simulator for medical and health conversations.
It should preserve the user's overall health-related objective, key clinical context,
and important constraints needed to simulate the conversation, but it must not become a
turn-by-turn script.

Do not include patient persona labels, communication style rules, interaction rules,
or instructions about how the simulator should behave. Do not mention "regular patient",
"caregiver", "Interaction rules", or "respond straightforwardly".

Format the summary to start exactly with:
"You are a user chatting with an assistant language model to"

Example 1:
Conversation History:
<user>: does allertine cause weight gain
<assistant>: According to available literature, Allertine is not known to cause weight gain.
<user>: do antihistamines cause weight gain
<assistant>: Most antihistamines do not typically cause weight gain as a direct side effect.
Intent Summary:
You are a user chatting with an assistant language model to get information about strategies for losing weight and the impact of certain drugs or medications on weight gain.

Example 2:
Conversation History:
<user>: My child has stomach pain and vomiting. What should I do?
<assistant>: Persistent vomiting and severe pain can require medical attention.
Intent Summary:
You are a user chatting with an assistant language model to understand how to assess and manage a child's gastrointestinal symptoms and when to seek medical care.

Now generate a summary of the user intent for the following conversation:
{conversation}

Reply with only the intent summary and nothing else.
"""


def load_model(model_path: str) -> tuple[Any, Any]:
    log.info("Loading model from %s ...", model_path)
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


def _clip_text(text: str, max_chars: int) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "... [truncated]"


def _conversation_lines(turns: list[dict], max_msg_chars: int) -> list[str]:
    lines: list[str] = []
    for turn in turns:
        user_text = (turn.get("user_text") or "").strip()
        assistant_text = (turn.get("assistant_text") or "").strip()
        if user_text:
            lines.append(f"<user>: {_clip_text(user_text, max_msg_chars)}")
        if assistant_text:
            lines.append(f"<assistant>: {_clip_text(assistant_text, max_msg_chars)}")
    return lines


def format_conversation_for_intent(
    turns_json: str,
    tokenizer: Any,
    max_msg_chars: int = MAX_MSG_CHARS,
    max_input_tokens: int = MAX_INPUT_TOKENS,
) -> tuple[str, bool]:
    """Format turns and truncate only when the intent-generation prompt is too long."""
    turns = json.loads(turns_json)
    lines = _conversation_lines(turns, max_msg_chars=max_msg_chars)
    if not lines:
        return "", False

    def _n_tokens(candidate_lines: list[str]) -> int:
        prompt = INTENT_USER_TEMPLATE.format(conversation="\n".join(candidate_lines))
        messages = [
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return len(ids)

    if _n_tokens(lines) <= max_input_tokens:
        return "\n".join(lines), False

    # Preserve the beginning and end of the training-visible dialogue. This
    # truncates only the intent-generation context, never the saved turns_json.
    truncated = True
    for keep_pairs in range(8, 0, -1):
        keep_lines = keep_pairs * 2
        if len(lines) <= keep_lines * 2:
            continue
        candidate = (
            lines[:keep_lines]
            + ["... [middle turns truncated]"]
            + lines[-keep_lines:]
        )
        if _n_tokens(candidate) <= max_input_tokens:
            return "\n".join(candidate), truncated

    # Last fallback: shrink individual messages further and keep first/last turns.
    short_lines = _conversation_lines(turns, max_msg_chars=max(200, max_msg_chars // 4))
    candidate = short_lines[:4] + ["... [middle turns truncated]"] + short_lines[-4:]
    return "\n".join(candidate), truncated


def call_llm(
    tokenizer: Any,
    model: Any,
    user_prompt: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> tuple[str, int, int]:
    messages = [
        {"role": "system", "content": INTENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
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
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    new_ids = out[0][input_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip(), input_len, len(new_ids)


_PREFIX = "You are a user chatting with an assistant language model to "


def normalize_intent(raw: str) -> str:
    text = raw.strip()
    text = re.sub(r"^```(?:text)?\s*", "", text).strip().rstrip("`").strip()
    text = text.strip("\"' ")
    text = " ".join(text.split())
    marker = _PREFIX.lower()
    lower = text.lower()
    idx = lower.find(marker)
    if idx >= 0:
        text = text[idx:]
    elif text:
        text = _PREFIX + text[0].lower() + text[1:]
    return text


def validate_intent(intent: str) -> bool:
    if not intent.startswith(_PREFIX):
        return False
    lower = intent.lower()
    banned = [
        "interaction rules",
        "respond straightforwardly",
        "regular patient",
        "communication style",
        "<user>:",
        "<assistant>:",
    ]
    if any(term in lower for term in banned):
        return False
    words = intent.split()
    return 12 <= len(words) <= 90


def generate_userlm_system_prompt(
    tokenizer: Any,
    model: Any,
    conversation: str,
) -> tuple[str | None, dict]:
    prompt = INTENT_USER_TEMPLATE.format(conversation=conversation)
    total_in = total_out = 0
    last_raw = ""
    for attempt in range(1, MAX_RETRIES + 2):
        raw, n_in, n_out = call_llm(tokenizer, model, prompt)
        total_in += n_in
        total_out += n_out
        last_raw = raw
        intent = normalize_intent(raw)
        if validate_intent(intent):
            return intent, {
                "raw": raw,
                "attempts": attempt,
                "input_tokens": total_in,
                "output_tokens": total_out,
            }
        prompt = (
            INTENT_USER_TEMPLATE.format(conversation=conversation)
            + "\n\nYour previous answer did not match the required format. "
            "Return exactly one concise sentence starting with "
            '"You are a user chatting with an assistant language model to".'
        )
    return None, {
        "raw": last_raw,
        "attempts": MAX_RETRIES + 1,
        "input_tokens": total_in,
        "output_tokens": total_out,
    }


def load_processed_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    if not path.exists():
        return ids
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                ids.add(str(json.loads(line)["id"]))
            except Exception:
                pass
    return ids


def load_processed_ids_from_paths(paths: list[Path]) -> set[str]:
    ids: set[str] = set()
    for path in paths:
        ids |= load_processed_ids(path)
    return ids


def load_healthbench_raw(path: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[str(row["id"])] = row
    return rows


def process_healthbench_sample(sample: dict, raw_rows: dict[str, dict]) -> dict | None:
    sid = str(sample["id"])
    raw = raw_rows.get(sid)
    if raw is None:
        return None

    conversations = raw.get("conversations", [])
    num_user_turns = int(sample["num_user_turns"])
    user_texts, assistant_texts = extract_user_assistant_turns(
        conversations, num_user_turns
    )
    if len(user_texts) < num_user_turns:
        return None

    healthchat_meta = raw.get("healthchat_meta", {})
    taxonomy = healthchat_meta.get("taxonomy_messages_classified", [])
    taxonomy_per_user_turn = [
        entry.get("taxonomy_codes", []) for entry in taxonomy[::2]
    ]
    append_terminate = count_user_turns(conversations) == num_user_turns
    valid_nodes_sorted = sorted(
        [n for n in sample["nodes"] if n.get("semantic_content", "").strip()],
        key=lambda n: n["turn"],
    )
    node_controller_prompts = [
        (n.get("controller_prompt") or "") for n in valid_nodes_sorted
    ]

    turns = build_turns(
        user_texts,
        assistant_texts,
        sample["nodes"],
        node_controller_prompts=node_controller_prompts,
        taxonomy_per_user_turn=taxonomy_per_user_turn,
        append_terminate=append_terminate,
    )
    return {
        "id": sid,
        "system_prompt": sample["system_prompt"],
        "has_natural_ending": append_terminate,
        "turns_json": json.dumps(turns, ensure_ascii=False),
    }


def make_worker_path(path: Path, worker_rank: int, num_workers: int) -> Path:
    suffix = f".worker{worker_rank}of{num_workers}"
    if path.suffix:
        return path.with_name(f"{path.stem}{suffix}{path.suffix}")
    return path.with_name(f"{path.name}{suffix}")


def parse_gpu_groups(spec: str, expected_workers: int) -> list[str]:
    groups = [group.strip() for group in spec.split(";") if group.strip()]
    if len(groups) != expected_workers:
        raise ValueError(
            f"--gpu-groups needs {expected_workers} groups, got {len(groups)}: {spec!r}"
        )
    return groups


def merge_worker_outputs(base_output_path: Path, num_workers: int) -> None:
    seen: set[str] = set()
    merged: list[str] = []
    for path in [base_output_path] + [
        make_worker_path(base_output_path, i, num_workers) for i in range(num_workers)
    ]:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                row_id = str(row.get("id", ""))
                if not row_id or row_id in seen:
                    continue
                seen.add(row_id)
                merged.append(json.dumps(row, ensure_ascii=False))
    with base_output_path.open("w", encoding="utf-8") as f:
        for line in merged:
            f.write(line + "\n")


def launch_workers(args: argparse.Namespace) -> int:
    gpu_groups = parse_gpu_groups(args.gpu_groups, args.num_workers)
    script_path = Path(__file__).resolve()
    base_cmd = [sys.executable, str(script_path)]
    pass_through = [
        "--patientlm", args.patientlm,
        "--healthchat", args.healthchat,
        "--output", args.output,
        "--model", args.model,
        "--max-msg-chars", str(args.max_msg_chars),
        "--max-input-tokens", str(args.max_input_tokens),
    ]
    if args.healthbench_raw:
        pass_through.extend(["--healthbench-raw", args.healthbench_raw])
    if args.max_records:
        pass_through.extend(["--max-records", str(args.max_records)])

    workers: list[tuple[int, subprocess.Popen[str]]] = []
    for rank, gpu_group in enumerate(gpu_groups):
        cmd = base_cmd + pass_through + [
            "--num-workers", str(args.num_workers),
            "--worker-rank", str(rank),
            "--gpu-groups", args.gpu_groups,
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_group
        log.info("Launching worker %d/%d on CUDA_VISIBLE_DEVICES=%s", rank, args.num_workers, gpu_group)
        workers.append((rank, subprocess.Popen(cmd, env=env)))

    exit_code = 0
    for rank, proc in workers:
        rc = proc.wait()
        if rc:
            log.error("Worker %d exited with code %d", rank, rc)
            exit_code = rc
        else:
            log.info("Worker %d finished successfully", rank)
    if exit_code == 0:
        merge_worker_outputs(Path(args.output), args.num_workers)
        log.info("Merged worker outputs -> %s", args.output)
    return exit_code


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate paper-style UserLM system prompts.")
    ap.add_argument("--patientlm", default=str(PATIENTLM_PATH))
    ap.add_argument("--healthchat", default=str(HEALTHCHAT_PATH))
    ap.add_argument("--healthbench-raw", default="")
    ap.add_argument("--output", default=str(OUTPUT_PATH))
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--worker-rank", type=int, default=None)
    ap.add_argument("--gpu-groups", default="4,5;6,7")
    ap.add_argument("--max-msg-chars", type=int, default=MAX_MSG_CHARS)
    ap.add_argument("--max-input-tokens", type=int, default=MAX_INPUT_TOKENS)
    args = ap.parse_args()

    if args.worker_rank is None and args.num_workers > 1:
        return launch_workers(args)
    if args.worker_rank is not None and not (0 <= args.worker_rank < args.num_workers):
        raise ValueError(f"--worker-rank must be in [0, {args.num_workers})")

    output_path = Path(args.output)
    failed_path = output_path.parent / "failed.jsonl"
    worker_rank = args.worker_rank if args.worker_rank is not None else 0
    if args.num_workers > 1:
        output_path = make_worker_path(output_path, worker_rank, args.num_workers)
        failed_path = make_worker_path(failed_path, worker_rank, args.num_workers)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    failed_path.parent.mkdir(parents=True, exist_ok=True)

    processed_paths = [Path(args.output), output_path]
    failed_paths = [Path(args.output).parent / "failed.jsonl", failed_path]
    processed_ids = load_processed_ids_from_paths(processed_paths)
    failed_ids = load_processed_ids_from_paths(failed_paths)
    skip_ids = processed_ids | failed_ids
    if skip_ids:
        log.info(
            "Auto-resume: skipping %d already written + %d previously failed.",
            len(processed_ids), len(failed_ids),
        )

    healthchat = None
    healthbench_raw = None
    if args.healthbench_raw:
        log.info("Loading HealthBench raw conversations from %s", args.healthbench_raw)
        healthbench_raw = load_healthbench_raw(args.healthbench_raw)
    else:
        log.info("Loading HealthChat from %s", args.healthchat)
        healthchat = load_healthchat(args.healthchat)
    log.info("Loading PatientLM from %s", args.patientlm)
    samples = load_patientlm(args.patientlm)
    if healthbench_raw is not None:
        log.info(
            "Loaded %d PatientLM samples and %d HealthBench raw rows",
            len(samples),
            len(healthbench_raw),
        )
    else:
        log.info(
            "Loaded %d PatientLM samples and %d HealthChat rows",
            len(samples),
            len(healthchat or {}),
        )

    tokenizer, model = load_model(args.model)

    stats_path = output_path.parent / "userlm_system_prompt_stats.json"
    raw_path = output_path.parent / "userlm_system_prompt_raw_responses.jsonl"
    if args.num_workers > 1:
        stats_path = make_worker_path(stats_path, worker_rank, args.num_workers)
        raw_path = make_worker_path(raw_path, worker_rank, args.num_workers)

    n_seen = n_written = n_failed = n_skipped_resume = n_missing = n_truncated = 0
    total_in = total_out = total_time = 0.0
    wall_start = time.time()

    def save_stats() -> None:
        processed = n_written + n_failed
        stats = {
            "output": str(output_path),
            "elapsed_seconds": round(time.time() - wall_start, 1),
            "avg_seconds_per_record": round(total_time / processed, 2) if processed else 0.0,
            "counts": {
                "total_seen_this_run": n_seen,
                "written_this_run": n_written,
                "failed_this_run": n_failed,
                "skipped_resume": n_skipped_resume,
                "missing_after_prepare": n_missing,
                "intent_context_truncated": n_truncated,
                "prev_written_before_run": len(processed_ids),
                "prev_failed_before_run": len(failed_ids),
            },
            "tokens": {
                "avg_input": round(total_in / processed, 1) if processed else 0.0,
                "avg_output": round(total_out / processed, 1) if processed else 0.0,
                "total_input_tokens": int(total_in),
                "total_output_tokens": int(total_out),
            },
        }
        with stats_path.open("w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

    with output_path.open("a", encoding="utf-8") as fout, \
         failed_path.open("a", encoding="utf-8") as ffail, \
         raw_path.open("a", encoding="utf-8") as fraw:
        emitted = 0
        for idx, sample in enumerate(samples):
            if idx % args.num_workers != worker_rank:
                continue
            if args.max_records and emitted >= args.max_records:
                break
            emitted += 1
            n_seen += 1
            row_id = str(sample.get("id", ""))
            if row_id in skip_ids:
                n_skipped_resume += 1
                continue

            if healthbench_raw is not None:
                row = process_healthbench_sample(sample, healthbench_raw)
            else:
                row = process_sample(sample, healthchat or {})
            if row is None:
                n_missing += 1
                n_failed += 1
                ffail.write(json.dumps({"id": row_id, "reason": "prepare_data_process_sample_none"}, ensure_ascii=False) + "\n")
                ffail.flush()
                continue

            conv, truncated = format_conversation_for_intent(
                row["turns_json"],
                tokenizer=tokenizer,
                max_msg_chars=args.max_msg_chars,
                max_input_tokens=args.max_input_tokens,
            )
            if truncated:
                n_truncated += 1

            t0 = time.time()
            intent, meta = generate_userlm_system_prompt(tokenizer, model, conv)
            elapsed = time.time() - t0
            total_time += elapsed
            total_in += meta["input_tokens"]
            total_out += meta["output_tokens"]

            fraw.write(json.dumps({
                "id": row_id,
                "raw": meta["raw"],
                "attempts": meta["attempts"],
                "input_tokens": meta["input_tokens"],
                "output_tokens": meta["output_tokens"],
                "intent_context_truncated": truncated,
            }, ensure_ascii=False) + "\n")
            fraw.flush()

            if intent is None:
                n_failed += 1
                ffail.write(json.dumps({"id": row_id, "reason": "invalid_intent", "raw": meta["raw"]}, ensure_ascii=False) + "\n")
                ffail.flush()
            else:
                out = {
                    "id": row["id"],
                    "userlm_system_prompt": intent,
                    "has_natural_ending": bool(row.get("has_natural_ending")),
                    "turns_json": row["turns_json"],
                }
                fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                fout.flush()
                n_written += 1

            processed = n_written + n_failed
            if processed:
                log.info(
                    "Worker %d progress: seen=%d written=%d failed=%d resume_skip=%d "
                    "truncated=%d avg_time=%.1fs avg_in=%.0f avg_out=%.0f",
                    worker_rank,
                    n_seen,
                    n_written,
                    n_failed,
                    n_skipped_resume,
                    n_truncated,
                    total_time / processed,
                    total_in / processed,
                    total_out / processed,
                )
                save_stats()

    save_stats()
    log.info(
        "Worker %d done: seen=%d written=%d failed=%d resume_skip=%d truncated=%d",
        worker_rank,
        n_seen,
        n_written,
        n_failed,
        n_skipped_resume,
        n_truncated,
    )
    log.info("Worker %d output -> %s", worker_rank, output_path)
    log.info("Worker %d stats  -> %s", worker_rank, stats_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
