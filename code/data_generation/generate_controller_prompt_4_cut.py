#!/usr/bin/env python3
"""
Generate per-node controller_prompt for existing PatientLM records.

For each record, the script iterates over the record's `nodes` list and calls
the LLM once per node to write a short controller instruction paragraph.  The
result is stored back as nodes[i]["controller_prompt"].

Architecture mirrors generate_patientlm_data_4.py:
- multi-worker launcher
- auto-resume from output / failed files
- raw response logging
- per-worker stats

Usage:
  python generate_controller_prompt_4.py --gpu-groups "0,1;2,3;4,5;6,7"
  CUDA_VISIBLE_DEVICES=0,1 python generate_controller_prompt_4.py --num-workers 1
  python generate_controller_prompt_4.py --test --gpu-groups "0,1;2,3;4,5;6,7"
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompts import build_node_controller_prompt_prompt, build_terminal_controller_prompt_prompt

_HERE = Path(__file__).parent
_PROJECT = _HERE.parents[1]

MODEL_PATH = "Qwen/Qwen3.5-27B"

INPUT_PATH = _PROJECT / "generated_data" / "healthchat_patientlm_filtered" / "patientlm_dataset.jsonl"
OUTPUT_DIR = _PROJECT / "generated_data" / "healthchat_patientlm_filtered"
OUTPUT_PATH = OUTPUT_DIR / "patientlm_dataset_with_controller_prompt.jsonl"
FAILED_PATH = OUTPUT_DIR / "failed_controller_prompt.jsonl"
REFERENCE_RAW_DATA_PATH = (
    _PROJECT
    / "raw_data"
    / "HealthChat-11K_sharegpt"
    / "HealthChat-11K_sharegpt.jsonl"
)

NODE_CONTROLLER_MAX_NEW = 512
NODE_CONTROLLER_MAX_RETRIES = 2
TEST_SIZE = 500
TEST_SEED = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

_DEFAULT_SYSTEM = "You are a precise prompt engineering expert. Always output valid JSON."
_PLACEHOLDER_RE = re.compile(r"^[.\s\-_*#/\\|<>\[\](){}]+$")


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


def call_llm(
    tokenizer: Any,
    model: Any,
    user_prompt: str,
    max_new_tokens: int,
    system_content: str = _DEFAULT_SYSTEM,
) -> tuple[str, int, int]:
    messages = [
        {"role": "system", "content": system_content},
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
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            min_p=0.0,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    new_ids = out[0][input_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip(), input_len, len(new_ids)


def _extract_json(text: str) -> str:
    text = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`").strip()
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
    return blocks[-1] if blocks else text


def _is_placeholder(s: str) -> bool:
    stripped = s.strip()
    if not stripped:
        return True
    if len(stripped) <= 10 and _PLACEHOLDER_RE.match(stripped):
        return True
    return False


def parse_controller_response(raw: str, field: str = "controller_prompt") -> str | None:
    """Extract a controller prompt string from an LLM JSON response."""
    try:
        obj = json.loads(_extract_json(raw))
        prompt = obj.get(field, "")
        if not prompt and field != "controller_prompt":
            prompt = obj.get("controller_prompt", "")
        if not isinstance(prompt, str) or not prompt.strip() or _is_placeholder(prompt):
            return None
        return prompt.strip()
    except Exception:
        return None


def parse_node_controller_response(raw: str) -> str | None:
    """Extract controller_prompt string from LLM JSON response."""
    return parse_controller_response(raw, "controller_prompt")


def parse_terminal_controller_response(raw: str) -> str | None:
    """Extract terminal_controller_prompt string from LLM JSON response."""
    return parse_controller_response(raw, "terminal_controller_prompt")


def _valid_nodes(nodes: list[dict]) -> list[dict]:
    """Return nodes that carry real semantic content, ordered by turn."""
    return sorted(
        [n for n in nodes if n.get("semantic_content", "").strip()],
        key=lambda n: n.get("turn", 0),
    )


def _record_id(record: dict) -> str:
    meta = record.get("healthchat_meta", {})
    return record.get("id") or meta.get("conversation_id", "")


def load_reference_records(path: Path | None) -> dict[str, dict]:
    if path is None or not path.exists():
        return {}
    refs: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rec_id = _record_id(rec)
            if rec_id:
                refs[rec_id] = rec
    return refs


def _reference_taxonomy(reference_record: dict | None) -> list[list[str]]:
    if not reference_record:
        return []
    meta = reference_record.get("healthchat_meta", {})
    taxonomy = meta.get("taxonomy_messages_classified", [])
    return [entry.get("taxonomy_codes", []) for entry in taxonomy]


def _format_reference_pairs(
    reference_record: dict | None,
    start_turn: int,
    end_turn: int,
    max_msg_len: int = 700,
) -> str:
    if not reference_record:
        return "No matching full raw conversation was found for this record."
    conversations = reference_record.get("conversations", [])
    taxonomy = _reference_taxonomy(reference_record)
    lines: list[str] = []
    user_turn = 0
    include_next_llm = False
    for msg in conversations:
        role = msg.get("from", "")
        content = (msg.get("value") or "").strip()
        if len(content) > max_msg_len:
            content = content[:max_msg_len] + "... [truncated]"
        if role == "human":
            user_turn += 1
            include_next_llm = start_turn <= user_turn <= end_turn
            if include_next_llm:
                codes = taxonomy[user_turn - 1] if user_turn - 1 < len(taxonomy) else []
                code_text = ", ".join(codes) if codes else "none"
                lines.append(f"[Patient turn {user_turn}; tags: {code_text}] {content}")
        elif role == "gpt" and include_next_llm:
            lines.append(f"[LLM after turn {user_turn}] {content}")
    return "\n".join(lines) if lines else "No reference turns in the requested window."


def build_node_reference_context(node: dict, reference_record: dict | None) -> str:
    turn = int(node.get("turn", 1) or 1)
    start_turn = max(1, turn - 1)
    end_turn = turn + 3
    return (
        f"Reference window around current node turn {turn} from the full raw conversation. "
        "Use this only to calibrate actual same-topic C/D turns and transitions; do not "
        "copy raw medical details into the controller prompt.\n"
        + _format_reference_pairs(reference_record, start_turn, end_turn)
    )


def build_terminal_reference_context(nodes: list[dict], reference_record: dict | None) -> str:
    last_turn = int((nodes[-1] if nodes else {}).get("turn", 1) or 1)
    return (
        f"Reference tail after the final generated semantic node at patient turn {last_turn}. "
        "Use this to calibrate whether the full conversation naturally ends after the final "
        "assistant answer or contains post-stack C/D continuation turns.\n"
        + _format_reference_pairs(reference_record, max(1, last_turn), last_turn + 5)
    )


def generate_node_prompts(
    record: dict,
    tokenizer: Any,
    model: Any,
    raw_log_file,
    conv_id: str,
    reference_record: dict | None = None,
) -> tuple[list[dict], str, int, int]:
    """
    Generate controller_prompt for every valid node in a record.

    Returns (enriched_nodes, terminal_controller_prompt, total_input_tokens, total_output_tokens).
    The returned list is a shallow copy of the original nodes list, with
    controller_prompt injected into each valid node entry (by index).
    """
    summary: dict = record.get("summary", {})
    patient_system_prompt: str = record.get("system_prompt", "")
    original_nodes: list[dict] = record.get("nodes", [])

    valid = _valid_nodes(original_nodes)
    n_valid = len(valid)

    total_in = total_out = 0

    # Build a mapping from (turn, semantic_content) → generated prompt
    node_prompts: dict[tuple, str] = {}

    for idx, node in enumerate(valid):
        is_last = (idx == n_valid - 1)
        remaining_after = valid[idx + 1 :] if not is_last else []

        user_prompt = build_node_controller_prompt_prompt(
            node=node,
            summary=summary,
            patient_system_prompt=patient_system_prompt,
            remaining_nodes=remaining_after,
            is_last_node=is_last,
        )

        parsed: str | None = None
        for attempt in range(1 + NODE_CONTROLLER_MAX_RETRIES):
            raw, n_in, n_out = call_llm(
                tokenizer, model, user_prompt, max_new_tokens=NODE_CONTROLLER_MAX_NEW
            )
            total_in += n_in
            total_out += n_out

            raw_log_file.write(json.dumps({
                "conv_id": conv_id,
                "stage": f"node_controller_{idx}",
                "attempt": attempt,
                "node_type": node.get("type", "?"),
                "semantic_content": node.get("semantic_content", ""),
                "raw": raw,
            }, ensure_ascii=False) + "\n")
            raw_log_file.flush()

            parsed = parse_node_controller_response(raw)
            if parsed:
                break
            max_attempts = 1 + NODE_CONTROLLER_MAX_RETRIES
            if attempt + 1 < max_attempts:
                log.warning(
                    "[%s] node %d attempt %d/%d parse failed, retrying…",
                    conv_id, idx, attempt + 1, max_attempts,
                )
            else:
                log.warning(
                    "[%s] node %d attempt %d/%d parse failed, no more retries.",
                    conv_id, idx, attempt + 1, max_attempts,
                )

        if not parsed:
            raise ValueError(
                f"[{conv_id}] node {idx} failed after {1 + NODE_CONTROLLER_MAX_RETRIES} attempts"
            )

        node_key = (node.get("turn", idx), node.get("semantic_content", ""))
        node_prompts[node_key] = parsed

    terminal_prompt = ""
    if valid:
        terminal_user_prompt = build_terminal_controller_prompt_prompt(
            nodes=valid,
            summary=summary,
            patient_system_prompt=patient_system_prompt,
        )
        parsed_terminal: str | None = None
        for attempt in range(1 + NODE_CONTROLLER_MAX_RETRIES):
            raw, n_in, n_out = call_llm(
                tokenizer, model, terminal_user_prompt, max_new_tokens=NODE_CONTROLLER_MAX_NEW
            )
            total_in += n_in
            total_out += n_out

            raw_log_file.write(json.dumps({
                "conv_id": conv_id,
                "stage": "terminal_controller",
                "attempt": attempt,
                "last_node_type": valid[-1].get("type", "?"),
                "last_semantic_content": valid[-1].get("semantic_content", ""),
                "raw": raw,
            }, ensure_ascii=False) + "\n")
            raw_log_file.flush()

            parsed_terminal = parse_terminal_controller_response(raw)
            if parsed_terminal:
                break
            max_attempts = 1 + NODE_CONTROLLER_MAX_RETRIES
            if attempt + 1 < max_attempts:
                log.warning(
                    "[%s] terminal attempt %d/%d parse failed, retrying...",
                    conv_id, attempt + 1, max_attempts,
                )
            else:
                log.warning(
                    "[%s] terminal attempt %d/%d parse failed, no more retries.",
                    conv_id, attempt + 1, max_attempts,
                )

        if not parsed_terminal:
            raise ValueError(
                f"[{conv_id}] terminal controller failed after {1 + NODE_CONTROLLER_MAX_RETRIES} attempts"
            )
        terminal_prompt = parsed_terminal

    # Inject controller_prompt back into original node list (preserve order / extras)
    enriched_nodes: list[dict] = []
    valid_iter = iter(valid)
    next_valid = next(valid_iter, None)

    for node in original_nodes:
        node_copy = dict(node)
        if (
            next_valid is not None
            and node.get("turn") == next_valid.get("turn")
            and node.get("semantic_content", "").strip() == next_valid.get("semantic_content", "").strip()
        ):
            key = (next_valid.get("turn", 0), next_valid.get("semantic_content", ""))
            node_copy["controller_prompt"] = node_prompts.get(key, "")
            next_valid = next(valid_iter, None)
        enriched_nodes.append(node_copy)

    return enriched_nodes, terminal_prompt, total_in, total_out


def generate_terminal_prompt(
    record: dict,
    tokenizer: Any,
    model: Any,
    raw_log_file,
    conv_id: str,
) -> tuple[str, int, int]:
    """Generate only the record-level terminal_controller_prompt."""
    summary: dict = record.get("summary", {})
    patient_system_prompt: str = record.get("system_prompt", "")
    nodes = _valid_nodes(record.get("nodes", []))
    if not nodes:
        return "", 0, 0

    user_prompt = build_terminal_controller_prompt_prompt(
        nodes=nodes,
        summary=summary,
        patient_system_prompt=patient_system_prompt,
    )

    total_in = total_out = 0
    parsed: str | None = None
    for attempt in range(1 + NODE_CONTROLLER_MAX_RETRIES):
        raw, n_in, n_out = call_llm(
            tokenizer, model, user_prompt, max_new_tokens=NODE_CONTROLLER_MAX_NEW
        )
        total_in += n_in
        total_out += n_out

        raw_log_file.write(json.dumps({
            "conv_id": conv_id,
            "stage": "terminal_controller",
            "attempt": attempt,
            "last_node_type": nodes[-1].get("type", "?"),
            "last_semantic_content": nodes[-1].get("semantic_content", ""),
            "raw": raw,
        }, ensure_ascii=False) + "\n")
        raw_log_file.flush()

        parsed = parse_terminal_controller_response(raw)
        if parsed:
            break
        max_attempts = 1 + NODE_CONTROLLER_MAX_RETRIES
        if attempt + 1 < max_attempts:
            log.warning(
                "[%s] terminal attempt %d/%d parse failed, retrying...",
                conv_id, attempt + 1, max_attempts,
            )
        else:
            log.warning(
                "[%s] terminal attempt %d/%d parse failed, no more retries.",
                conv_id, attempt + 1, max_attempts,
            )

    if not parsed:
        raise ValueError(
            f"[{conv_id}] terminal controller failed after {1 + NODE_CONTROLLER_MAX_RETRIES} attempts"
        )
    return parsed, total_in, total_out


def load_processed_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    if not path.exists():
        return ids
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line)["id"])
            except Exception:
                pass
    return ids


def load_processed_ids_from_paths(paths: list[Path]) -> set[str]:
    ids: set[str] = set()
    for path in paths:
        ids |= load_processed_ids(path)
    return ids


def make_worker_path(path: Path, worker_rank: int, num_workers: int) -> Path:
    suffix = f".worker{worker_rank}of{num_workers}"
    if path.suffix:
        return path.with_name(f"{path.stem}{suffix}{path.suffix}")
    return path.with_name(f"{path.name}{suffix}")


def parse_gpu_groups(spec: str, expected_workers: int) -> list[str]:
    groups = [group.strip() for group in spec.split(";") if group.strip()]
    if len(groups) != expected_workers:
        raise ValueError(
            f"--gpu-groups expects {expected_workers} GPU groups, received {len(groups)}: {spec!r}"
        )
    for idx, group in enumerate(groups):
        gpus = [gpu.strip() for gpu in group.split(",") if gpu.strip()]
        if not gpus:
            raise ValueError(f"GPU group {idx} is empty: {spec!r}")
    return groups


def merge_worker_outputs(base_output_path: Path, num_workers: int) -> None:
    merged_lines: list[str] = []
    seen_ids: set[str] = set()
    if base_output_path.exists():
        with open(base_output_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                conv_id = obj.get("id")
                if conv_id in seen_ids:
                    continue
                seen_ids.add(conv_id)
                merged_lines.append(json.dumps(obj, ensure_ascii=False))

    for worker_rank in range(num_workers):
        worker_path = make_worker_path(base_output_path, worker_rank, num_workers)
        if not worker_path.exists():
            continue
        with open(worker_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                conv_id = obj.get("id")
                if conv_id in seen_ids:
                    continue
                seen_ids.add(conv_id)
                merged_lines.append(json.dumps(obj, ensure_ascii=False))

    with open(base_output_path, "w", encoding="utf-8") as f:
        for line in merged_lines:
            f.write(line + "\n")


def launch_workers(args: argparse.Namespace) -> int:
    if args.worker_rank is not None:
        raise ValueError("Do not pass --worker-rank in launcher mode")

    gpu_groups = parse_gpu_groups(args.gpu_groups, args.num_workers)
    script_path = Path(__file__).resolve()
    base_cmd = [sys.executable, str(script_path)]

    pass_through_args = [
        "--data", args.data,
        "--output", args.output,
        "--model", args.model,
    ]
    if args.max_convs:
        pass_through_args.extend(["--max-convs", str(args.max_convs)])
    if args.test:
        pass_through_args.append("--test")
    if args.terminal_only:
        pass_through_args.append("--terminal-only")

    workers: list[tuple[int, subprocess.Popen[str]]] = []
    for worker_rank, gpu_group in enumerate(gpu_groups):
        cmd = base_cmd + pass_through_args + [
            "--num-workers", str(args.num_workers),
            "--worker-rank", str(worker_rank),
            "--gpu-groups", args.gpu_groups,
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_group
        log.info(
            "Launching worker %d/%d on CUDA_VISIBLE_DEVICES=%s",
            worker_rank, args.num_workers, gpu_group,
        )
        workers.append((worker_rank, subprocess.Popen(cmd, env=env)))

    exit_code = 0
    for worker_rank, proc in workers:
        rc = proc.wait()
        if rc != 0:
            log.error("Worker %d exited with code %d", worker_rank, rc)
            exit_code = rc
        else:
            log.info("Worker %d finished successfully", worker_rank)

    if exit_code == 0:
        merge_worker_outputs(Path(args.output), args.num_workers)
        log.info("Merged worker outputs → %s", args.output)
    return exit_code


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Generate per-node controller prompts for PatientLM data."
    )
    ap.add_argument("--data", default=str(INPUT_PATH), help="Input PatientLM JSONL path")
    ap.add_argument("--output", default=str(OUTPUT_PATH), help="Output JSONL path")
    ap.add_argument("--model", default=MODEL_PATH, help="Model path")
    ap.add_argument("--max-convs", type=int, default=0, help="Max conversations (0=all)")
    ap.add_argument("--num-workers", type=int, default=4, help="Total worker processes")
    ap.add_argument("--worker-rank", type=int, default=None, help="Internal worker rank")
    ap.add_argument(
        "--gpu-groups",
        default="0,1;2,3;4,5;6,7",
        help="Semicolon-separated GPU groups, one group per worker",
    )
    ap.add_argument(
        "--test",
        action="store_true",
        help=f"Test mode: randomly sample {TEST_SIZE} records (seed={TEST_SEED})",
    )
    ap.add_argument(
        "--terminal-only",
        action="store_true",
        help="Only generate record-level terminal_controller_prompt; keep existing node prompts.",
    )
    args = ap.parse_args()

    if args.worker_rank is None and args.num_workers > 1:
        return launch_workers(args)
    if args.worker_rank is not None and not (0 <= args.worker_rank < args.num_workers):
        raise ValueError(
            f"--worker-rank must be in [0, {args.num_workers}), got {args.worker_rank}"
        )

    if args.test:
        test_output_dir = OUTPUT_DIR.parent / "healthchat_patientlm_controller_prompt_test"
        args.output = str(test_output_dir / "patientlm_dataset_with_controller_prompt.jsonl")
        failed_path = test_output_dir / "failed_controller_prompt.jsonl"
        log.info("Test mode: seed=%d, sample=%d → %s", TEST_SEED, TEST_SIZE, args.output)

        rng = random.Random(TEST_SEED)
        all_records: list[dict] = []
        with open(args.data, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    all_records.append(json.loads(line))
        sampled = rng.sample(all_records, min(TEST_SIZE, len(all_records)))
    else:
        failed_path = FAILED_PATH
        sampled = None

    output_path = Path(args.output)
    worker_rank = args.worker_rank if args.worker_rank is not None else 0
    if args.num_workers > 1:
        output_path = make_worker_path(output_path, worker_rank, args.num_workers)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.num_workers > 1:
        failed_path = make_worker_path(failed_path, worker_rank, args.num_workers)
    failed_path.parent.mkdir(parents=True, exist_ok=True)

    base_output_path = Path(args.output)
    processed_id_paths = [base_output_path]
    failed_id_paths = [failed_path]
    if args.num_workers > 1:
        processed_id_paths.append(output_path)
    processed_ids = load_processed_ids_from_paths(processed_id_paths)
    failed_ids = load_processed_ids_from_paths(failed_id_paths)
    if processed_ids or failed_ids:
        log.info(
            "Auto-resume: skipping %d already written + %d previously failed.",
            len(processed_ids), len(failed_ids),
        )
    processed_ids |= failed_ids

    tokenizer, model = load_model(args.model)

    n_total = n_resume_skipped = n_existing_terminal_skipped = n_failed = n_written = 0
    total_input_tokens = total_output_tokens = 0
    total_conv_time = 0.0
    wall_start = time.time()

    def _iter_records():
        emitted = 0
        if sampled is not None:
            for idx, record in enumerate(sampled):
                if idx % args.num_workers != worker_rank:
                    continue
                if args.max_convs and emitted >= args.max_convs:
                    break
                emitted += 1
                yield record
        else:
            with open(args.data, encoding="utf-8") as fin:
                for idx, line in enumerate(fin):
                    line = line.strip()
                    if not line:
                        continue
                    if idx % args.num_workers != worker_rank:
                        continue
                    if args.max_convs and emitted >= args.max_convs:
                        break
                    emitted += 1
                    yield json.loads(line)

    stats_path = output_path.parent / "controller_prompt_stats.json"
    raw_responses_path = output_path.parent / "controller_prompt_raw_responses.jsonl"
    if args.num_workers > 1:
        stats_path = make_worker_path(stats_path, worker_rank, args.num_workers)
        raw_responses_path = make_worker_path(raw_responses_path, worker_rank, args.num_workers)

    def _save_stats() -> None:
        elapsed = time.time() - wall_start
        n_processed = n_written + n_failed
        avg_conv_sec = total_conv_time / n_processed if n_processed else 0.0
        stats = {
            "output": str(output_path),
            "elapsed_seconds": round(elapsed, 1),
            "avg_seconds_per_record": round(avg_conv_sec, 2),
            "counts": {
                "total_seen_this_run": n_total,
                "written_this_run": n_written,
                "failed_this_run": n_failed,
                "skipped_resume": n_resume_skipped,
                "skipped_existing_terminal_prompt": n_existing_terminal_skipped,
            },
            "tokens": {
                "avg_input": round(total_input_tokens / n_processed, 1) if n_processed else 0.0,
                "avg_output": round(total_output_tokens / n_processed, 1) if n_processed else 0.0,
                "total_input_tokens": total_input_tokens,
                "total_output_tokens": total_output_tokens,
            },
        }
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

    with open(output_path, "a", encoding="utf-8") as fout, \
         open(failed_path, "a", encoding="utf-8") as ffail, \
         open(raw_responses_path, "a", encoding="utf-8") as fraw:
        for record in _iter_records():
            conv_id = record.get("id", "")
            n_total += 1

            if conv_id in processed_ids:
                n_resume_skipped += 1
                continue

            conv_t0 = time.time()
            try:
                result = dict(record)
                if args.terminal_only:
                    existing_terminal_prompt = (
                        record.get("terminal_controller_prompt") or ""
                    ).strip()
                    if existing_terminal_prompt:
                        terminal_controller_prompt = existing_terminal_prompt
                        n_existing_terminal_skipped += 1
                        n_in = n_out = 0
                    else:
                        terminal_controller_prompt, n_in, n_out = generate_terminal_prompt(
                            record=record,
                            tokenizer=tokenizer,
                            model=model,
                            raw_log_file=fraw,
                            conv_id=conv_id,
                        )
                else:
                    enriched_nodes, terminal_controller_prompt, n_in, n_out = generate_node_prompts(
                        record=record,
                        tokenizer=tokenizer,
                        model=model,
                        raw_log_file=fraw,
                        conv_id=conv_id,
                    )
                    result["nodes"] = enriched_nodes
                result["terminal_controller_prompt"] = terminal_controller_prompt
            except Exception as exc:
                log.error("[%s] Unexpected error: %s", conv_id, exc, exc_info=True)
                result = None
                n_in = n_out = 0

            conv_elapsed = time.time() - conv_t0
            total_conv_time += conv_elapsed
            total_input_tokens += n_in
            total_output_tokens += n_out

            if result is None:
                n_failed += 1
                ffail.write(json.dumps({"id": conv_id}, ensure_ascii=False) + "\n")
                ffail.flush()
            else:
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()
                n_written += 1

            if n_written + n_failed > 0:
                log.info(
                    "Worker %d progress: seen=%d written=%d failed=%d resume_skip=%d "
                    "existing_terminal_skip=%d avg_time=%.1fs avg_out=%.0f",
                    worker_rank,
                    n_total,
                    n_written,
                    n_failed,
                    n_resume_skipped,
                    n_existing_terminal_skipped,
                    total_conv_time / (n_written + n_failed),
                    total_output_tokens / (n_written + n_failed),
                )
                _save_stats()

            if args.max_convs and n_written >= args.max_convs:
                log.info("Reached --max-convs %d, stopping.", args.max_convs)
                break

    elapsed = time.time() - wall_start
    avg_t = total_conv_time / (n_written + n_failed) if (n_written + n_failed) else 0.0
    log.info(
        "Worker %d done. elapsed=%.1fs avg_record=%.1fs written=%d failed=%d resume_skip=%d existing_terminal_skip=%d",
        worker_rank, elapsed, avg_t, n_written, n_failed, n_resume_skipped,
        n_existing_terminal_skipped,
    )
    _save_stats()
    log.info("Worker %d stats → %s", worker_rank, stats_path)
    log.info("Worker %d output → %s", worker_rank, output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
