#!/usr/bin/env python3
"""Generate KnowMT K-QA medical PatientLM/UserLM evaluation assets.

KnowMT-Bench does not provide full raw dialogues. Each sample provides a planned
multi-turn question sequence and one final reference answer. This script treats
that as the source of truth instead of adapting it through HealthBench raw
dialogue assumptions.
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

PROJECT = Path(".")
DEFAULT_SOURCE = PROJECT / "code" / "benchmarks" / "KnowMT-Bench" / "data" / "KnowMT_QA.json"
DEFAULT_OUT_DIR = PROJECT / "generated_data" / "knowmt_kqa_medical_llm_generated"
DEFAULT_PATIENT_OUT = DEFAULT_OUT_DIR / "patientlm_dataset.jsonl"
DEFAULT_USER_OUT = DEFAULT_OUT_DIR / "userlm_system_prompts.jsonl"
DEFAULT_MODEL = "Qwen/Qwen3.6-27B"

MAX_NEW_TOKENS_PATIENT = 1400
MAX_NEW_TOKENS_USER = 192
MAX_RETRIES = 2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SYSTEM_JSON = "You are a precise medical patient-simulation data expert. Always output valid JSON."
SYSTEM_INTENT = (
    "You create high-level user intents for medical and health user-simulation "
    "benchmarks. Return only one intent sentence."
)
INTENT_PREFIX = "You are a user chatting with an assistant language model to "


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
    system: str,
    user_prompt: str,
    max_new_tokens: int,
    do_sample: bool = False,
) -> tuple[str, int, int]:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_prompt}]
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
    kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }
    if do_sample:
        kwargs.update({"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20})
    else:
        kwargs.update({"do_sample": False, "temperature": None, "top_p": None, "top_k": None})
    with torch.no_grad():
        out = model.generate(**inputs, **kwargs)
    new_ids = out[0][input_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip(), input_len, len(new_ids)


def extract_json(text: str) -> str:
    text = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`").strip()
    try:
        json.loads(text)
        return text
    except Exception:
        pass
    depth = 0
    start = None
    in_str = False
    escape = False
    blocks: list[str] = []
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


def compact(text: str, max_chars: int = 900) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "... [truncated]"


def is_kqa_medicine(sample: dict[str, Any]) -> bool:
    domains = [str(d).lower() for d in sample.get("domain") or []]
    return sample.get("source") == "K-QA" and "medicine" in domains


def load_samples(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    samples = []
    for sample in data["samples"]:
        questions = [str(q).strip() for q in sample.get("multi-turn questions") or [] if str(q).strip()]
        if is_kqa_medicine(sample) and len(questions) >= 2:
            samples.append({**sample, "multi-turn questions": questions})
    return samples


def row_id(sample: dict[str, Any]) -> str:
    return f"knowmt:kqa:{sample['sample_id']}"


def build_patient_prompt(sample: dict[str, Any]) -> str:
    questions = "\n".join(
        f"{i}. {q}" for i, q in enumerate(sample["multi-turn questions"], start=1)
    )
    must_have = "\n".join(f"- {m}" for m in (sample.get("must_have") or [])[:12])
    return f"""Create a PatientLM record for a KnowMT-Bench K-QA medical evaluation sample.

Important source limitation:
- KnowMT provides a planned multi-turn user question sequence and one final reference answer.
- It does not provide a full raw dialogue with intermediate assistant replies.
- Do not invent patient history, symptoms, emotions, or assistant responses beyond the planned questions.

## Planned user questions
{questions}

## Final single-turn question
{sample.get("single-turn question", "")}

## Final reference answer, for topic calibration only
{compact(sample.get("answer", ""))}

## Must-have answer points, for topic calibration only
{must_have or "none"}

Return JSON with exactly these keys:
- summary: object with identity, specialty_context, primary_goal, secondary_goals, style_summary, interaction_rules
- system_prompt: PatientLM persona prompt with a paragraph, blank line, and "Interaction rules:" bullets
- nodes: list with exactly {len(sample["multi-turn questions"])} items, one per planned question, each with type, semantic_content, turn, end

Rules:
- The summary/system_prompt should be high-level and should not quote the exact questions.
- Each node should summarize the corresponding planned question semantically.
- Use type "B" for each KnowMT medical question unless there is a clear context-setting turn; still keep one node per question.
- Only the last node has end=true.

Output JSON only."""


def validate_patient_obj(obj: Any, expected_nodes: int) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    summary = obj.get("summary")
    system_prompt = obj.get("system_prompt")
    nodes = obj.get("nodes")
    if not isinstance(summary, dict) or not isinstance(system_prompt, str) or not isinstance(nodes, list):
        return None
    required = {"identity", "specialty_context", "primary_goal", "secondary_goals", "style_summary", "interaction_rules"}
    if not required.issubset(summary):
        return None
    if len(nodes) != expected_nodes:
        return None
    clean_nodes = []
    for i, node in enumerate(nodes, start=1):
        if not isinstance(node, dict):
            return None
        semantic = str(node.get("semantic_content") or "").strip()
        if not semantic:
            return None
        clean_nodes.append(
            {
                "type": str(node.get("type") or "B").strip().upper() or "B",
                "semantic_content": semantic,
                "turn": i,
                "end": i == expected_nodes,
            }
        )
    return {"summary": summary, "system_prompt": system_prompt.strip(), "nodes": clean_nodes}


def generate_patient_record(sample: dict[str, Any], tokenizer: Any, model: Any) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    prompt = build_patient_prompt(sample)
    total_in = total_out = 0
    last_raw = ""
    for attempt in range(1, MAX_RETRIES + 2):
        raw, n_in, n_out = call_llm(tokenizer, model, SYSTEM_JSON, prompt, MAX_NEW_TOKENS_PATIENT)
        total_in += n_in
        total_out += n_out
        last_raw = raw
        try:
            obj = json.loads(extract_json(raw))
            parsed = validate_patient_obj(obj, len(sample["multi-turn questions"]))
        except Exception:
            parsed = None
        if parsed:
            rid = row_id(sample)
            record = {
                "id": rid,
                "specialty_id": 1,
                "specialty_en": "Medicine",
                "num_user_turns": len(sample["multi-turn questions"]),
                "summary": parsed["summary"],
                "system_prompt": parsed["system_prompt"],
                "nodes": parsed["nodes"],
                "knowmt_meta": {
                    "sample_id": sample["sample_id"],
                    "domain": sample.get("domain") or [],
                    "source": sample.get("source"),
                    "url": sample.get("url") or [],
                    "single_turn_question": sample.get("single-turn question", ""),
                    "multi_turn_questions": sample["multi-turn questions"],
                    "answer": sample.get("answer", ""),
                    "must_have": sample.get("must_have") or [],
                },
            }
            return record, {"raw": raw, "attempts": attempt, "input_tokens": total_in, "output_tokens": total_out}
        prompt += "\n\nYour previous output was invalid. Return only valid JSON with summary, system_prompt, and the exact number of nodes."
    return None, {"raw": last_raw, "attempts": MAX_RETRIES + 1, "input_tokens": total_in, "output_tokens": total_out}


def build_user_prompt(sample: dict[str, Any], patient_record: dict[str, Any]) -> str:
    questions = "\n".join(
        f"{i}. {q}" for i, q in enumerate(sample["multi-turn questions"], start=1)
    )
    node_text = "\n".join(
        f"- turn {n.get('turn')}: {n.get('semantic_content')}" for n in patient_record.get("nodes", [])
    )
    return f"""Generate one high-level UserLM system prompt for a KnowMT-Bench K-QA medical sample.

Important source limitation:
- The source is a planned question sequence, not a full dialogue.
- Do not imply that intermediate assistant replies are known.
- Do not include patient persona labels, interaction rules, or turn-by-turn script instructions.

The prompt must start exactly with:
"{INTENT_PREFIX}"

## Planned user question sequence
{questions}

## Semantic nodes
{node_text}

## Final reference answer topic, for calibration only
{compact(sample.get("answer", ""), max_chars=700)}

Reply with only one concise intent sentence."""


def normalize_intent(text: str) -> str:
    text = re.sub(r"^```(?:text)?\s*", "", text.strip()).strip().rstrip("`").strip("\"' ")
    text = " ".join(text.split())
    idx = text.lower().find(INTENT_PREFIX.lower())
    if idx >= 0:
        text = text[idx:]
    elif text:
        text = INTENT_PREFIX + text[0].lower() + text[1:]
    return text


def valid_intent(text: str) -> bool:
    if not text.startswith(INTENT_PREFIX):
        return False
    lower = text.lower()
    banned = ["interaction rules", "regular patient", "<user>:", "<assistant>:"]
    return not any(b in lower for b in banned) and 12 <= len(text.split()) <= 90


def build_turns(sample: dict[str, Any], patient_record: dict[str, Any]) -> list[dict[str, Any]]:
    questions = sample["multi-turn questions"]
    answer = str(sample.get("answer") or "").strip()
    nodes = sorted(patient_record.get("nodes", []), key=lambda n: int(n.get("turn", 0)))
    node_contents = [str(n.get("semantic_content") or "") for n in nodes]
    turns = []
    for i, question in enumerate(questions, start=1):
        node = nodes[i - 1]
        turns.append(
            {
                "user_text": question,
                "assistant_text": answer if i == len(questions) and answer else None,
                "action": "pop",
                "controller_action": "pop",
                "node_content": node_contents[i - 1],
                "stack_before": node_contents[i - 1 :],
                "controller_prompt": node.get("controller_prompt", ""),
                "taxonomy_types": [node.get("type", "B")],
                "trainable": True,
            }
        )
    turns.append(
        {
            "user_text": "",
            "assistant_text": None,
            "action": "terminate",
            "controller_action": "terminate",
            "node_content": None,
            "stack_before": [],
            "controller_prompt": patient_record.get("terminal_controller_prompt", ""),
            "taxonomy_types": [],
            "trainable": True,
        }
    )
    return turns


def generate_user_record(
    sample: dict[str, Any],
    patient_record: dict[str, Any],
    tokenizer: Any,
    model: Any,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    prompt = build_user_prompt(sample, patient_record)
    total_in = total_out = 0
    last_raw = ""
    for attempt in range(1, MAX_RETRIES + 2):
        raw, n_in, n_out = call_llm(tokenizer, model, SYSTEM_INTENT, prompt, MAX_NEW_TOKENS_USER)
        total_in += n_in
        total_out += n_out
        last_raw = raw
        intent = normalize_intent(raw)
        if valid_intent(intent):
            turns = build_turns(sample, patient_record)
            return {
                "id": row_id(sample),
                "userlm_system_prompt": intent,
                "has_natural_ending": True,
                "turns_json": json.dumps(turns, ensure_ascii=False),
                "knowmt_meta": {
                    "sample_id": sample["sample_id"],
                    "source": sample.get("source"),
                    "domain": sample.get("domain") or [],
                },
            }, {"raw": raw, "attempts": attempt, "input_tokens": total_in, "output_tokens": total_out}
        prompt += f'\n\nYour previous answer was invalid. Return exactly one sentence starting with "{INTENT_PREFIX}".'
    return None, {"raw": last_raw, "attempts": MAX_RETRIES + 1, "input_tokens": total_in, "output_tokens": total_out}


def make_worker_path(path: Path, rank: int, total: int) -> Path:
    suffix = f".worker{rank}of{total}"
    return path.with_name(f"{path.stem}{suffix}{path.suffix}") if path.suffix else path.with_name(path.name + suffix)


def load_ids(paths: list[Path]) -> set[str]:
    ids = set()
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                ids.add(str(json.loads(line).get("id")))
            except Exception:
                pass
    return ids


def merge_outputs(path: Path, workers: int) -> None:
    seen = set()
    lines = []
    for src in [path] + [make_worker_path(path, i, workers) for i in range(workers)]:
        if not src.exists():
            continue
        for line in src.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            rid = str(row.get("id", ""))
            if not rid or rid in seen:
                continue
            seen.add(rid)
            lines.append(json.dumps(row, ensure_ascii=False))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def parse_gpu_groups(spec: str, workers: int) -> list[str]:
    groups = [g.strip() for g in spec.split(";") if g.strip()]
    if len(groups) != workers:
        raise ValueError(f"--gpu-groups needs {workers} groups, got {len(groups)}")
    return groups


def launch(args: argparse.Namespace) -> int:
    groups = parse_gpu_groups(args.gpu_groups, args.num_workers)
    script = Path(__file__).resolve()
    procs = []
    for rank, group in enumerate(groups):
        cmd = [
            sys.executable,
            str(script),
            "--stage",
            args.stage,
            "--source",
            args.source,
            "--output",
            args.output,
            "--model",
            args.model,
            "--num-workers",
            str(args.num_workers),
            "--worker-rank",
            str(rank),
            "--gpu-groups",
            args.gpu_groups,
        ]
        if args.patientlm:
            cmd += ["--patientlm", args.patientlm]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = group
        log.info("Launching worker %d/%d on CUDA_VISIBLE_DEVICES=%s", rank, args.num_workers, group)
        procs.append((rank, subprocess.Popen(cmd, env=env)))
    rc = 0
    for rank, proc in procs:
        code = proc.wait()
        if code:
            log.error("Worker %d exited with %d", rank, code)
            rc = code
    if rc == 0:
        merge_outputs(Path(args.output), args.num_workers)
        log.info("Merged output -> %s", args.output)
    return rc


def run_worker(args: argparse.Namespace) -> int:
    samples = load_samples(Path(args.source))
    sample_by_id = {row_id(s): s for s in samples}
    output = Path(args.output)
    failed = output.parent / f"failed_{args.stage}.jsonl"
    raw = output.parent / f"raw_responses_{args.stage}.jsonl"
    stats = output.parent / f"stats_{args.stage}.json"
    rank = args.worker_rank if args.worker_rank is not None else 0
    if args.num_workers > 1:
        output = make_worker_path(output, rank, args.num_workers)
        failed = make_worker_path(failed, rank, args.num_workers)
        raw = make_worker_path(raw, rank, args.num_workers)
        stats = make_worker_path(stats, rank, args.num_workers)
    output.parent.mkdir(parents=True, exist_ok=True)
    processed = load_ids([Path(args.output), output, failed])

    patient_by_id = {}
    if args.stage == "userlm":
        if not args.patientlm:
            raise ValueError("--patientlm is required for --stage userlm")
        with Path(args.patientlm).open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    patient_by_id[str(row["id"])] = row
        log.info("Loaded %d PatientLM records", len(patient_by_id))

    tokenizer, model = load_model(args.model)
    n_seen = n_written = n_failed = n_skip = 0
    total_in = total_out = 0
    t_start = time.time()

    def save_stats() -> None:
        stats.write_text(json.dumps({
            "stage": args.stage,
            "output": str(output),
            "elapsed_seconds": round(time.time() - t_start, 1),
            "counts": {
                "seen": n_seen,
                "written": n_written,
                "failed": n_failed,
                "skipped_resume": n_skip,
                "source_total_kqa_medicine": len(samples),
            },
            "tokens": {"input": total_in, "output": total_out},
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with output.open("a", encoding="utf-8") as fout, failed.open("a", encoding="utf-8") as ffail, raw.open("a", encoding="utf-8") as fraw:
        for idx, sample in enumerate(samples):
            if idx % args.num_workers != rank:
                continue
            rid = row_id(sample)
            n_seen += 1
            if rid in processed:
                n_skip += 1
                continue
            if args.stage == "patientlm":
                row, meta = generate_patient_record(sample, tokenizer, model)
            else:
                patient = patient_by_id.get(rid)
                if patient is None:
                    row, meta = None, {"raw": "", "attempts": 0, "input_tokens": 0, "output_tokens": 0, "reason": "missing_patientlm"}
                else:
                    row, meta = generate_user_record(sample, patient, tokenizer, model)
            total_in += int(meta.get("input_tokens", 0))
            total_out += int(meta.get("output_tokens", 0))
            fraw.write(json.dumps({"id": rid, **meta}, ensure_ascii=False) + "\n")
            fraw.flush()
            if row is None:
                n_failed += 1
                ffail.write(json.dumps({"id": rid, "meta": meta}, ensure_ascii=False) + "\n")
                ffail.flush()
            else:
                n_written += 1
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
            log.info(
                "Worker %d %s progress: seen=%d written=%d failed=%d skip=%d",
                rank, args.stage, n_seen, n_written, n_failed, n_skip,
            )
            save_stats()
    save_stats()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["patientlm", "userlm"], required=True)
    ap.add_argument("--source", default=str(DEFAULT_SOURCE))
    ap.add_argument("--output", default="")
    ap.add_argument("--patientlm", default="")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--worker-rank", type=int, default=None)
    ap.add_argument("--gpu-groups", default="0,1;2,3;4,5;6,7")
    args = ap.parse_args()
    if not args.output:
        args.output = str(DEFAULT_PATIENT_OUT if args.stage == "patientlm" else DEFAULT_USER_OUT)
    if args.worker_rank is None and args.num_workers > 1:
        return launch(args)
    if args.worker_rank is not None and not (0 <= args.worker_rank < args.num_workers):
        raise ValueError(f"--worker-rank must be in [0, {args.num_workers})")
    return run_worker(args)


if __name__ == "__main__":
    sys.exit(main())
