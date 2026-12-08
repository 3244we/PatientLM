#!/usr/bin/env python3
"""Generate PatientLM-conditioned medical assistant distillation SFT rows.

Modes:
  1. patientlm_qwen36_teacher_loop
     PatientLM generates user turns; Qwen3.6 answers; each teacher answer is a target.
  2. patientlm_qwen25_student_qwen36_gt
     PatientLM sees Qwen2.5 student answers, while Qwen3.6 supplies per-turn GT targets.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


SUBPROJECT_DIR = Path(__file__).resolve().parents[1]
PATIENTLM_ROOT = SUBPROJECT_DIR.parents[1]
TRAIN_DIR = PATIENTLM_ROOT / "code" / "training"
EVAL_SCRIPT_DIR = PATIENTLM_ROOT / "code/evaluation" / "scripts"
sys.path.insert(0, str(TRAIN_DIR))
sys.path.insert(0, str(EVAL_SCRIPT_DIR))

from run_full_sim_completion_eval import (  # noqa: E402
    PATIENTLM_QWEN35_PATH,
    QWEN36_27B_PATH,
    build_patientlm_prompt,
    clean_assistant_text,
    generate_chat,
    generate_patientlm_turn,
    get_model_class,
    maybe_reload_qwen35_nested_keys,
    patientlm_scored_turns,
)


MODE_TEACHER_LOOP = "patientlm_qwen36_teacher_loop"
MODE_STUDENT_GT = "patientlm_qwen25_student_qwen36_gt"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"empty text file: {path}")
    return text


def parse_devices(text: str) -> list[int]:
    devices = [int(x.strip()) for x in text.split(",") if x.strip()]
    if len(devices) != len(set(devices)):
        raise ValueError(f"duplicate device in {text!r}")
    return devices


def max_memory_for(devices: list[int], per_gpu: str) -> dict[int | str, str]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    visible = torch.cuda.device_count()
    bad = [idx for idx in devices if idx < 0 or idx >= visible]
    if bad:
        raise ValueError(f"device ids {bad} are outside visible CUDA device count {visible}")
    memory: dict[int | str, str] = {idx: "1MiB" for idx in range(visible)}
    for idx in devices:
        memory[idx] = per_gpu
    memory["cpu"] = "1MiB"
    return memory


def load_model_on_devices(
    model_path: str,
    model_kind: str,
    devices: list[int],
    per_gpu_memory: str,
):
    if not devices:
        raise ValueError(f"no CUDA devices supplied for {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if model_kind == "base":
        model_cls = AutoModelForCausalLM
    elif model_kind == "qwen36_27b":
        model_cls = AutoModelForImageTextToText
    else:
        model_cls = get_model_class(model_path, model_kind)

    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "dtype": torch.bfloat16,
        "local_files_only": True,
    }
    if len(devices) == 1:
        kwargs["device_map"] = {"": f"cuda:{devices[0]}"}
    else:
        kwargs["device_map"] = "balanced"
        kwargs["max_memory"] = max_memory_for(devices, per_gpu_memory)

    model = model_cls.from_pretrained(model_path, **kwargs).eval()
    model = maybe_reload_qwen35_nested_keys(model, model_path).eval()
    return tokenizer, model


def generate_assistant_local(
    model,
    tokenizer,
    messages: list[dict[str, str]],
    model_kind: str,
    max_new_tokens: int,
    do_sample: bool = False,
) -> dict[str, Any]:
    raw, input_tokens, latency = generate_chat(
        model,
        tokenizer,
        messages,
        model_kind=model_kind,
        next_role="assistant",
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
    )
    return {
        "text": clean_assistant_text(raw),
        "raw": raw,
        "latency_sec": latency,
        "input_tokens": input_tokens,
    }


def sft_row(
    *,
    row: dict[str, Any],
    mode: str,
    turn_index: int,
    messages: list[dict[str, str]],
    teacher_model: str,
) -> dict[str, Any]:
    return {
        "id": f"{row['id']}::turn{turn_index}",
        "source": str(row.get("source") or row.get("userlm_prompt_source") or ""),
        "distill_protocol": mode,
        "teacher_model": teacher_model,
        "loss_message_indices": [len(messages) - 1],
        "messages": messages,
    }


def generate_one_dialogue(
    *,
    row: dict[str, Any],
    mode: str,
    doctor_system: str,
    patient_model,
    patient_tokenizer,
    teacher_model,
    teacher_tokenizer,
    student_model,
    student_tokenizer,
    max_turns: int,
    max_retries: int,
    user_max_new_tokens: int,
    assistant_max_new_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    scheduled_turns = patientlm_scored_turns(row)
    if not scheduled_turns:
        return [], {
            "id": row["id"],
            "mode": mode,
            "stop_reason": "no_patientlm_turns",
            "turns": [],
        }

    n_turns = min(max_turns, len(scheduled_turns))
    if n_turns < len(scheduled_turns):
        stop_reason = "max_turns"
    else:
        stop_reason = "planned_end"

    history_for_sft: list[dict[str, str]] = [{"role": "system", "content": doctor_system}]
    patientlm_turns_for_prompt: list[dict[str, Any]] = []
    raw_turns: list[dict[str, Any]] = []
    out_rows: list[dict[str, Any]] = []

    for turn_index in range(n_turns):
        prompt = build_patientlm_prompt(
            row,
            scheduled_turns,
            patientlm_turns_for_prompt,
            turn_index,
        )
        user_result = generate_patientlm_turn(
            patient_model,
            patient_tokenizer,
            prompt,
            max_retries=max_retries,
            max_new_tokens=user_max_new_tokens,
        )
        if not user_result["text"]:
            stop_reason = "empty_user"
            raw_turns.append({"turn_index": turn_index, "user": user_result, "teacher": None})
            break

        current_history = [*history_for_sft, {"role": "user", "content": user_result["text"]}]
        teacher_result = generate_assistant_local(
            teacher_model,
            teacher_tokenizer,
            current_history,
            model_kind="qwen36_27b",
            max_new_tokens=assistant_max_new_tokens,
            do_sample=False,
        )
        if not teacher_result["text"]:
            stop_reason = "empty_teacher"
            raw_turns.append({"turn_index": turn_index, "user": user_result, "teacher": teacher_result})
            break

        student_result = None
        if mode == MODE_STUDENT_GT:
            if student_model is None or student_tokenizer is None:
                raise ValueError(f"{MODE_STUDENT_GT} requires a student model")
            student_result = generate_assistant_local(
                student_model,
                student_tokenizer,
                current_history,
                model_kind="base",
                max_new_tokens=assistant_max_new_tokens,
                do_sample=False,
            )
            if not student_result["text"]:
                stop_reason = "empty_student"

        target_messages = [*current_history, {"role": "assistant", "content": teacher_result["text"]}]
        out_rows.append(
            sft_row(
                row=row,
                mode=mode,
                turn_index=turn_index,
                messages=target_messages,
                teacher_model="local_qwen3.6_27b",
            )
        )

        if mode == MODE_TEACHER_LOOP:
            assistant_for_next_turn = teacher_result
            history_for_sft = target_messages
        else:
            assistant_for_next_turn = student_result
            if student_result is None or not student_result["text"]:
                raw_turns.append(
                    {
                        "turn_index": turn_index,
                        "user": user_result,
                        "teacher": teacher_result,
                        "student": student_result,
                    }
                )
                break
            history_for_sft = [*current_history, {"role": "assistant", "content": student_result["text"]}]

        patientlm_turns_for_prompt.append(
            {
                "turn_index": turn_index,
                "scheduled_action": scheduled_turns[turn_index].get("action"),
                "scheduled_node_content": scheduled_turns[turn_index].get("node_content"),
                "user": user_result,
                "assistant": assistant_for_next_turn,
            }
        )
        raw_turn = {
            "turn_index": turn_index,
            "scheduled_action": scheduled_turns[turn_index].get("action"),
            "scheduled_node_content": scheduled_turns[turn_index].get("node_content"),
            "user": user_result,
            "teacher": teacher_result,
        }
        if student_result is not None:
            raw_turn["student"] = student_result
        raw_turns.append(raw_turn)

        if stop_reason == "empty_student":
            break

    raw = {
        "id": row["id"],
        "mode": mode,
        "stop_reason": stop_reason,
        "turns": raw_turns,
        "n_sft_rows": len(out_rows),
    }
    return out_rows, raw


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=[MODE_TEACHER_LOOP, MODE_STUDENT_GT], required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--sft-output", required=True)
    parser.add_argument("--raw-output", required=True)
    parser.add_argument("--doctor-system", default=str(SUBPROJECT_DIR / "prompts" / "doctor_system.txt"))
    parser.add_argument("--patientlm-model", default=PATIENTLM_QWEN35_PATH)
    parser.add_argument("--teacher-model", default=QWEN36_27B_PATH)
    parser.add_argument(
        "--student-model",
        default="Qwen/Qwen2.5-7B-Instruct",
    )
    parser.add_argument("--teacher-devices", default="0,1")
    parser.add_argument("--teacher-memory", default="24GiB")
    parser.add_argument("--patientlm-device", type=int, default=2)
    parser.add_argument("--student-device", type=int, default=3)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--user-max-new-tokens", type=int, default=96)
    parser.add_argument("--assistant-max-new-tokens", type=int, default=2048)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    prompts = load_jsonl(Path(args.prompts))
    if args.limit > 0:
        prompts = prompts[: args.limit]
    doctor_system = read_text(Path(args.doctor_system))
    teacher_devices = parse_devices(args.teacher_devices)

    plan = {
        "mode": args.mode,
        "n_prompts": len(prompts),
        "teacher_devices": teacher_devices,
        "patientlm_device": args.patientlm_device,
        "student_device": args.student_device if args.mode == MODE_STUDENT_GT else None,
        "sft_output": args.sft_output,
        "raw_output": args.raw_output,
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.validate_only:
        return

    done_ids = set()
    if args.resume:
        done_ids = {str(row["id"]) for row in load_jsonl(Path(args.raw_output))}

    print(f"loading teacher on local CUDA devices {teacher_devices}: {args.teacher_model}", flush=True)
    teacher_tokenizer, teacher_model = load_model_on_devices(
        args.teacher_model,
        "qwen36_27b",
        teacher_devices,
        args.teacher_memory,
    )
    print("teacher loaded", flush=True)

    print(f"loading PatientLM on local CUDA device {args.patientlm_device}: {args.patientlm_model}", flush=True)
    patient_tokenizer, patient_model = load_model_on_devices(
        args.patientlm_model,
        "patientlm",
        [args.patientlm_device],
        args.teacher_memory,
    )
    print("PatientLM loaded", flush=True)

    student_tokenizer = None
    student_model = None
    if args.mode == MODE_STUDENT_GT:
        print(f"loading student on local CUDA device {args.student_device}: {args.student_model}", flush=True)
        student_tokenizer, student_model = load_model_on_devices(
            args.student_model,
            "base",
            [args.student_device],
            args.teacher_memory,
        )
        print("student loaded", flush=True)

    n_dialogues = 0
    n_sft = 0
    start = time.time()
    for row_i, row in enumerate(prompts, start=1):
        row_id = str(row["id"])
        if row_id in done_ids:
            continue
        sft_rows, raw = generate_one_dialogue(
            row=row,
            mode=args.mode,
            doctor_system=doctor_system,
            patient_model=patient_model,
            patient_tokenizer=patient_tokenizer,
            teacher_model=teacher_model,
            teacher_tokenizer=teacher_tokenizer,
            student_model=student_model,
            student_tokenizer=student_tokenizer,
            max_turns=args.max_turns,
            max_retries=args.max_retries,
            user_max_new_tokens=args.user_max_new_tokens,
            assistant_max_new_tokens=args.assistant_max_new_tokens,
        )
        for item in sft_rows:
            append_jsonl(Path(args.sft_output), item)
        append_jsonl(Path(args.raw_output), raw)
        n_dialogues += 1
        n_sft += len(sft_rows)
        done_ids.add(row_id)
        print(
            f"[{row_i}/{len(prompts)}] id={row_id} stop={raw['stop_reason']} "
            f"sft_rows={len(sft_rows)} total_sft={n_sft}",
            flush=True,
        )

    elapsed = time.time() - start
    print(
        json.dumps(
            {
                "mode": args.mode,
                "new_dialogues": n_dialogues,
                "new_sft_rows": n_sft,
                "elapsed_sec": elapsed,
                "sft_output": args.sft_output,
                "raw_output": args.raw_output,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
