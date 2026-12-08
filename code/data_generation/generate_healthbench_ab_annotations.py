#!/usr/bin/env python3
"""Classify HealthBench multi-turn user turns into PatientLM A/B/AB/C/D units.

This is the first stage for adapting HealthBench to PatientLM. It does not
construct PatientLM records yet; it only labels each user turn so downstream
construction can keep A/B/AB turns as semantic nodes and preserve C/D turns as
conversation context.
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

from prompts import TAXONOMY_DESC

_HERE = Path(__file__).parent
_PROJECT = _HERE.parents[1]

MODEL_PATH = "Qwen/Qwen3.6-27B"
INPUT_PATH = _PROJECT / "HealthBench" / "2025-05-07-06-14-12_oss_eval.jsonl"
OUTPUT_DIR = _PROJECT / "generated_data" / "healthbench_patientlm_multiturn"
OUTPUT_PATH = OUTPUT_DIR / "ab_annotations.jsonl"
FAILED_PATH = OUTPUT_DIR / "ab_failed.jsonl"

MAX_NEW_TOKENS = 2048
MAX_MSG_CHARS = 1800
MAX_RETRIES = 2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a precise medical conversation annotation expert. "
    "Always output valid JSON and nothing else."
)
_PLACEHOLDER_RE = re.compile(r"^[.\s\-_*#/\\|<>\[\](){}]+$")
_VALID_TYPES = {"A", "B", "AB", "C", "D"}


def taxonomy_reference_text() -> str:
    groups: dict[str, list[str]] = {k: [] for k in ["A", "B", "C", "D"]}
    for code, desc in sorted(TAXONOMY_DESC.items()):
        cat = code[0].upper() if code else ""
        if cat in groups:
            groups[cat].append(f"{code}: {desc}")
    return "\n".join(
        f"{cat}-type examples:\n" + "\n".join(f"- {item}" for item in groups[cat])
        for cat in ["A", "B", "C", "D"]
    )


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


def call_llm(
    tokenizer: Any,
    model: Any,
    user_prompt: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> tuple[str, int, int]:
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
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


def _clip(text: str, max_chars: int) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "... [truncated]"


def _extract_json(text: str) -> str:
    text = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`").strip()
    try:
        json.loads(text)
        return text
    except Exception:
        pass

    blocks: list[str] = []
    depth = 0
    start: int | None = None
    in_str = False
    escape = False
    for i, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                blocks.append(text[start : i + 1])
                start = None
    return blocks[-1] if blocks else text


def _is_placeholder(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    return len(stripped) <= 10 and bool(_PLACEHOLDER_RE.match(stripped))


def normalize_record(obj: Any) -> dict:
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        return obj[0]
    if isinstance(obj, dict):
        return obj
    raise ValueError("JSONL row is neither object nor non-empty object array")


def user_turns(prompt: list[dict]) -> list[dict]:
    return [m for m in prompt if m.get("role") == "user"]


def format_conversation(prompt: list[dict], max_msg_chars: int) -> str:
    lines: list[str] = []
    user_idx = 0
    for msg in prompt:
        role = msg.get("role", "")
        content = _clip(msg.get("content", ""), max_msg_chars)
        if role == "user":
            user_idx += 1
            lines.append(f"[User turn {user_idx}] {content}")
        elif role == "assistant":
            lines.append(f"[Assistant] {content}")
        else:
            lines.append(f"[{role or 'other'}] {content}")
    return "\n".join(lines)


def build_annotation_prompt(record: dict, max_msg_chars: int) -> str:
    prompt = record.get("prompt", [])
    n_user = len(user_turns(prompt))
    conversation = format_conversation(prompt, max_msg_chars=max_msg_chars)
    tags = record.get("example_tags") or []
    tag_text = ", ".join(str(t) for t in tags) if tags else "none"

    taxonomy_ref = taxonomy_reference_text()

    return f"""Classify each USER turn in a HealthBench conversation for PatientLM construction.

PatientLM uses semantic nodes for user turns that introduce health information or a health-related request. It preserves interaction-management turns as context, but those should not become semantic nodes.

## Labels
- A: The user provides stable health-related context only, matching PatientLM category A (providing context / situation description). This includes symptoms, history, labs, medications, demographics, constraints, or preferences. No clear request is made in that turn.
- B: The user makes a health-related request only, matching PatientLM category B (making a request / seeking information or advice). This includes explanation, advice, triage, treatment options, a plan, drafting, or interpretation. No important new user-specific health context is added in that turn.
- AB: The user both provides stable health-related context and makes a health-related request in the same turn.
- C: Interaction management only, matching PatientLM category C. The user clarifies, corrects, pushes back, expresses confusion/frustration, states an action plan, gives resolution, or manages the previous answer without introducing a distinct new health goal or stable clinical fact.
- D: Out-of-scope, matching PatientLM category D. Use for off-topic content, uninterpretable text, phatic greeting/thanks only, or role-setting only with no health context or request.

## PatientLM taxonomy reference
{taxonomy_ref}

## Annotation rules
1. Annotate every user turn exactly once. This conversation has {n_user} user turns.
2. For A, B, or AB, write a concise `semantic_content` sentence suitable for a PatientLM node. It should describe what the simulated patient is about to reveal or ask.
3. For C or D, set `semantic_content` to an empty string.
4. Prefer AB when a turn combines personal health context with a concrete request.
5. Prefer B for a follow-up question that asks for new medical guidance, even if it refers to previous context.
6. Use C only when the turn is mainly a repair or management move about the assistant's prior answer.
7. Do not evaluate whether the assistant answer is medically correct. Only classify user turns.

## HealthBench tags
{tag_text}

## Conversation
{conversation}

## Output JSON
Return exactly this JSON shape, with one annotation per user turn:
{{
  "annotations": [
    {{
      "turn": 1,
      "type": "A|B|AB|C|D",
      "semantic_content": "node sentence for A/B/AB, otherwise empty string",
      "rationale": "brief reason"
    }}
  ]
}}"""


def parse_annotations(raw: str, expected_turns: int) -> list[dict] | None:
    try:
        obj = json.loads(_extract_json(raw))
        anns = obj.get("annotations")
        if not isinstance(anns, list) or len(anns) != expected_turns:
            return None
        parsed: list[dict] = []
        seen: set[int] = set()
        for ann in anns:
            if not isinstance(ann, dict):
                return None
            turn = int(ann.get("turn"))
            typ = str(ann.get("type", "")).strip().upper()
            if typ not in _VALID_TYPES or turn < 1 or turn > expected_turns or turn in seen:
                return None
            seen.add(turn)
            semantic = str(ann.get("semantic_content", "") or "").strip()
            if typ in {"A", "B", "AB"} and _is_placeholder(semantic):
                return None
            if typ in {"C", "D"}:
                semantic = ""
            parsed.append({
                "turn": turn,
                "type": typ,
                "semantic_content": semantic,
                "rationale": str(ann.get("rationale", "") or "").strip(),
            })
        return sorted(parsed, key=lambda x: x["turn"])
    except Exception:
        return None


def classify_record(
    record: dict,
    tokenizer: Any,
    model: Any,
    max_msg_chars: int,
) -> tuple[list[dict] | None, dict]:
    prompt = record.get("prompt", [])
    expected_turns = len(user_turns(prompt))
    base_prompt = build_annotation_prompt(record, max_msg_chars=max_msg_chars)
    total_in = total_out = 0
    last_raw = ""
    for attempt in range(1, MAX_RETRIES + 2):
        user_prompt = base_prompt
        if attempt > 1:
            user_prompt += (
                "\n\nYour previous output was invalid. Return only JSON with exactly "
                f"{expected_turns} annotations, one for each user turn."
            )
        raw, n_in, n_out = call_llm(tokenizer, model, user_prompt)
        total_in += n_in
        total_out += n_out
        last_raw = raw
        parsed = parse_annotations(raw, expected_turns=expected_turns)
        if parsed:
            return parsed, {
                "raw": raw,
                "attempts": attempt,
                "input_tokens": total_in,
                "output_tokens": total_out,
            }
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
                ids.add(str(json.loads(line).get("id", "")))
            except Exception:
                pass
    return {x for x in ids if x}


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
        raise ValueError(f"--gpu-groups needs {expected_workers} groups, got {len(groups)}: {spec!r}")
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
        "--input", args.input,
        "--output", args.output,
        "--model", args.model,
        "--max-msg-chars", str(args.max_msg_chars),
        "--min-user-turns", str(args.min_user_turns),
    ]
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
    ap = argparse.ArgumentParser(description="Generate HealthBench A/B/AB/C/D annotations.")
    ap.add_argument("--input", default=str(INPUT_PATH))
    ap.add_argument("--output", default=str(OUTPUT_PATH))
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--worker-rank", type=int, default=None)
    ap.add_argument("--gpu-groups", default="4,5;6,7")
    ap.add_argument("--min-user-turns", type=int, default=2)
    ap.add_argument("--max-msg-chars", type=int, default=MAX_MSG_CHARS)
    args = ap.parse_args()

    if args.worker_rank is None and args.num_workers > 1:
        return launch_workers(args)
    if args.worker_rank is not None and not (0 <= args.worker_rank < args.num_workers):
        raise ValueError(f"--worker-rank must be in [0, {args.num_workers})")

    output_path = Path(args.output)
    failed_path = output_path.parent / "ab_failed.jsonl"
    worker_rank = args.worker_rank if args.worker_rank is not None else 0
    if args.num_workers > 1:
        output_path = make_worker_path(output_path, worker_rank, args.num_workers)
        failed_path = make_worker_path(failed_path, worker_rank, args.num_workers)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    failed_path.parent.mkdir(parents=True, exist_ok=True)

    processed_paths = [Path(args.output), output_path]
    failed_paths = [Path(args.output).parent / "ab_failed.jsonl", failed_path]
    processed_ids = load_processed_ids_from_paths(processed_paths)
    failed_ids = load_processed_ids_from_paths(failed_paths)
    skip_ids = processed_ids | failed_ids
    if skip_ids:
        log.info("Auto-resume: skipping %d written + %d failed records.", len(processed_ids), len(failed_ids))

    tokenizer, model = load_model(args.model)

    raw_path = output_path.parent / "ab_raw_responses.jsonl"
    stats_path = output_path.parent / "ab_annotation_stats.json"
    if args.num_workers > 1:
        raw_path = make_worker_path(raw_path, worker_rank, args.num_workers)
        stats_path = make_worker_path(stats_path, worker_rank, args.num_workers)

    n_seen = n_candidate = n_written = n_failed = n_skipped_resume = n_skipped_single = 0
    total_in = total_out = total_time = 0.0
    label_counts = {typ: 0 for typ in sorted(_VALID_TYPES)}
    wall_start = time.time()

    def save_stats() -> None:
        processed = n_written + n_failed
        stats = {
            "input": args.input,
            "output": str(output_path),
            "elapsed_seconds": round(time.time() - wall_start, 1),
            "avg_seconds_per_record": round(total_time / processed, 2) if processed else 0.0,
            "counts": {
                "seen_this_run": n_seen,
                "candidate_multiturn_this_run": n_candidate,
                "written_this_run": n_written,
                "failed_this_run": n_failed,
                "skipped_single_turn": n_skipped_single,
                "skipped_resume": n_skipped_resume,
                "prev_written_before_run": len(processed_ids),
                "prev_failed_before_run": len(failed_ids),
            },
            "label_counts_this_run": label_counts,
            "tokens": {
                "avg_input": round(total_in / processed, 1) if processed else 0.0,
                "avg_output": round(total_out / processed, 1) if processed else 0.0,
                "total_input_tokens": int(total_in),
                "total_output_tokens": int(total_out),
            },
        }
        with stats_path.open("w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

    with Path(args.input).open(encoding="utf-8") as fin, \
         output_path.open("a", encoding="utf-8") as fout, \
         failed_path.open("a", encoding="utf-8") as ffail, \
         raw_path.open("a", encoding="utf-8") as fraw:
        emitted = 0
        for line_idx, line in enumerate(fin):
            if args.num_workers > 1 and line_idx % args.num_workers != worker_rank:
                continue
            if args.max_records and emitted >= args.max_records:
                break
            emitted += 1
            n_seen += 1
            line = line.strip()
            if not line:
                continue
            try:
                record = normalize_record(json.loads(line))
            except Exception as exc:
                n_failed += 1
                ffail.write(json.dumps({"id": f"line:{line_idx}", "reason": f"bad_json: {exc}"}, ensure_ascii=False) + "\n")
                ffail.flush()
                continue

            prompt = record.get("prompt", [])
            n_user = len(user_turns(prompt))
            if n_user < args.min_user_turns:
                n_skipped_single += 1
                continue
            n_candidate += 1

            prompt_id = str(record.get("prompt_id") or f"line-{line_idx}")
            row_id = f"healthbench:{prompt_id}"
            if row_id in skip_ids:
                n_skipped_resume += 1
                continue

            t0 = time.time()
            annotations, meta = classify_record(
                record,
                tokenizer=tokenizer,
                model=model,
                max_msg_chars=args.max_msg_chars,
            )
            elapsed = time.time() - t0
            total_time += elapsed
            total_in += meta["input_tokens"]
            total_out += meta["output_tokens"]

            fraw.write(json.dumps({
                "id": row_id,
                "prompt_id": prompt_id,
                "raw": meta["raw"],
                "attempts": meta["attempts"],
                "input_tokens": meta["input_tokens"],
                "output_tokens": meta["output_tokens"],
            }, ensure_ascii=False) + "\n")
            fraw.flush()

            if annotations is None:
                n_failed += 1
                ffail.write(json.dumps({
                    "id": row_id,
                    "prompt_id": prompt_id,
                    "reason": "invalid_annotation_json",
                    "raw": meta["raw"],
                }, ensure_ascii=False) + "\n")
                ffail.flush()
            else:
                for ann in annotations:
                    label_counts[ann["type"]] += 1
                out = {
                    "id": row_id,
                    "prompt_id": prompt_id,
                    "source_file": str(args.input),
                    "num_user_turns": n_user,
                    "prompt": prompt,
                    "example_tags": record.get("example_tags", []),
                    "annotations": annotations,
                }
                fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                fout.flush()
                n_written += 1

            processed = n_written + n_failed
            if processed:
                log.info(
                    "Worker %d progress: seen=%d candidates=%d written=%d failed=%d "
                    "single_skip=%d resume_skip=%d avg_time=%.1fs avg_in=%.0f avg_out=%.0f labels=%s",
                    worker_rank,
                    n_seen,
                    n_candidate,
                    n_written,
                    n_failed,
                    n_skipped_single,
                    n_skipped_resume,
                    total_time / processed,
                    total_in / processed,
                    total_out / processed,
                    label_counts,
                )
                save_stats()

    save_stats()
    log.info(
        "Worker %d done: seen=%d candidates=%d written=%d failed=%d single_skip=%d resume_skip=%d",
        worker_rank,
        n_seen,
        n_candidate,
        n_written,
        n_failed,
        n_skipped_single,
        n_skipped_resume,
    )
    log.info("Worker %d output -> %s", worker_rank, output_path)
    log.info("Worker %d stats  -> %s", worker_rank, stats_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
