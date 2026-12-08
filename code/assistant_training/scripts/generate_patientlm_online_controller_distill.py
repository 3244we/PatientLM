#!/usr/bin/env python3
"""Generate PatientLM/Qwen2.5 online-controller distillation data.

This pipeline keeps the runtime controller in the interaction loop, but defers
Qwen3.6 GT answer generation until after the PatientLM/Qwen2.5 trajectories are
complete.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


SUBPROJECT_DIR = Path(__file__).resolve().parents[1]
PATIENTLM_ROOT = SUBPROJECT_DIR.parents[1]
TRAIN_DIR = PATIENTLM_ROOT / "code" / "training"
EVAL_SCRIPT_DIR = PATIENTLM_ROOT / "code/evaluation" / "scripts"
CTRL_SCRIPT = PATIENTLM_ROOT / "code" / "data_generation" / "eval_controller_node_ctrl.py"
sys.path.insert(0, str(TRAIN_DIR))
sys.path.insert(0, str(EVAL_SCRIPT_DIR))
sys.path.insert(0, str(CTRL_SCRIPT.parent))

from run_full_sim_completion_eval import (  # noqa: E402
    PATIENTLM_QWEN35_PATH,
    QWEN36_27B_PATH,
    build_patientlm_prompt,
    clean_assistant_text,
    generate_chat,
    generate_patientlm_turn,
    get_model_class,
    maybe_reload_qwen35_nested_keys,
)


MODE = "patientlm_qwen25_online_controller_qwen36_gt"
MODE_TEACHER_LOOP_CONTROLLER = "patientlm_qwen36_realtime_controller_teacher_loop"
DEFAULT_STUDENT_MODEL = (
    "Qwen/Qwen2.5-7B-Instruct"
)


def load_ctrl_module():
    spec = importlib.util.spec_from_file_location("eval_controller_node_ctrl", CTRL_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import controller module: {CTRL_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CTRL = load_ctrl_module()


def load_jsonl(path: Path, *, ignore_bad_tail: bool = True) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                if ignore_bad_tail:
                    print(f"warning: ignoring malformed jsonl row {path}:{line_no}", flush=True)
                    continue
                raise
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def atomic_write_json(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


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


def parse_memory_mib(text: str) -> int:
    value = text.strip()
    lower = value.lower()
    if lower.endswith("gib"):
        return int(float(value[:-3]) * 1024)
    if lower.endswith("gb"):
        return int(float(value[:-2]) * 1000)
    if lower.endswith("mib"):
        return int(float(value[:-3]))
    if lower.endswith("mb"):
        return int(float(value[:-2]))
    return int(float(value))


def auto_max_memory_for(devices: list[int], reserve_memory: str) -> dict[int | str, str]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    visible = torch.cuda.device_count()
    bad = [idx for idx in devices if idx < 0 or idx >= visible]
    if bad:
        raise ValueError(f"device ids {bad} are outside visible CUDA device count {visible}")
    reserve_mib = parse_memory_mib(reserve_memory)
    memory: dict[int | str, str] = {idx: "1MiB" for idx in range(visible)}
    for idx in devices:
        free_bytes, _ = torch.cuda.mem_get_info(idx)
        free_mib = free_bytes // (1024 * 1024)
        usable_mib = max(1024, int(free_mib) - reserve_mib)
        memory[idx] = f"{usable_mib}MiB"
    memory["cpu"] = "1MiB"
    return memory


def load_model_on_devices(
    model_path: str,
    model_kind: str,
    devices: list[int],
    per_gpu_memory: str,
    reserve_memory: str = "4GiB",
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
        device_map_strategy = os.environ.get("PATIENTLM_MULTI_DEVICE_MAP", "balanced")
        if device_map_strategy not in {"auto", "balanced", "balanced_low_0", "sequential"}:
            raise ValueError(f"invalid PATIENTLM_MULTI_DEVICE_MAP={device_map_strategy!r}")
        kwargs["device_map"] = device_map_strategy
        if per_gpu_memory.lower() == "auto":
            kwargs["max_memory"] = auto_max_memory_for(devices, reserve_memory)
        else:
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


def parse_stack(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(x) for x in value if str(x).strip()]
    if isinstance(value, str) and value.strip():
        try:
            loaded = json.loads(value)
        except json.JSONDecodeError:
            return []
        if isinstance(loaded, list):
            return [str(x) for x in loaded if str(x).strip()]
    return []


def node_type_from_turn(turn: dict[str, Any]) -> str:
    for item in turn.get("taxonomy_types") or []:
        item = str(item).strip().upper()
        if item in {"A", "B", "AB"}:
            return item
    return "B"


def build_node_maps(turns: list[dict[str, Any]]) -> tuple[list[str], dict[str, str], dict[str, str]]:
    full_stack: list[str] = []
    prompt_by_content: dict[str, str] = {}
    type_by_content: dict[str, str] = {}

    for turn in turns:
        stack = parse_stack(turn.get("stack_before"))
        if stack and len(stack) > len(full_stack):
            full_stack = stack
        prompt = str(turn.get("controller_prompt") or "").strip()
        turn_type = node_type_from_turn(turn)
        candidates = []
        if stack:
            candidates.append(stack[0])
        if turn.get("node_content"):
            candidates.append(str(turn["node_content"]))
        if turn.get("action_target"):
            candidates.append(str(turn["action_target"]))
        for content in candidates:
            if not content.strip():
                continue
            type_by_content.setdefault(content, turn_type)
            if prompt:
                prompt_by_content.setdefault(content, prompt)

    if not full_stack:
        for turn in turns:
            if str(turn.get("action") or "").lower() == "pop" and turn.get("node_content"):
                content = str(turn["node_content"])
                full_stack.append(content)
                type_by_content.setdefault(content, node_type_from_turn(turn))
                prompt = str(turn.get("controller_prompt") or "").strip()
                if prompt:
                    prompt_by_content.setdefault(content, prompt)
    return full_stack, prompt_by_content, type_by_content


def make_node(
    content: str | None,
    prompt_by_content: dict[str, str],
    type_by_content: dict[str, str],
) -> dict[str, str] | None:
    if not content:
        return None
    return {
        "type": type_by_content.get(content, "B"),
        "semantic_content": content,
        "controller_prompt": prompt_by_content.get(content, ""),
    }


def history_for_controller(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for msg in messages:
        role = msg.get("role")
        if role == "system":
            continue
        if role == "user":
            out.append({"from": "human", "value": msg.get("content", "")})
        elif role == "assistant":
            out.append({"from": "gpt", "value": msg.get("content", "")})
    return out


def build_controller_user_prompt(request: dict[str, Any]) -> tuple[str, bool]:
    has_pending = bool(request.get("has_pending_node"))
    released_nodes = request.get("released_nodes") or []
    previous_node = request.get("previous_node")
    next_node = request.get("next_node")
    prompt_values = {
        "system_prompt": request["system_prompt"],
        "released_stack_formatted": CTRL.format_released_stack(released_nodes),
        "last_released_node_formatted": CTRL.format_node_for_prompt(previous_node),
        "last_released_controller_prompt": CTRL.format_controller_context(
            previous_node,
            "None. No semantic unit has been released yet.",
        ),
        "history_formatted": CTRL.format_history(request.get("history") or []),
    }
    if has_pending:
        user_prompt = CTRL.EVAL_USER_PROMPT_PENDING_NODE_CTRL.format(
            **prompt_values,
            next_pending_node_formatted=CTRL.format_node_for_prompt(next_node),
            next_node_controller_prompt=CTRL.format_controller_context(
                next_node,
                "No generated node-specific controller context is available.",
            ),
        )
    else:
        terminal_prompt = str(request.get("terminal_controller_prompt") or "").strip()
        user_prompt = CTRL.EVAL_USER_PROMPT_TERMINAL_NODE_CTRL.format(
            **prompt_values,
            terminal_controller_prompt=terminal_prompt
            or CTRL.fallback_terminal_controller_prompt(previous_node),
        )
    return user_prompt, has_pending


def generate_controller_raw(tokenizer, model, user_prompt: str, max_new_tokens: int) -> tuple[str, int, float]:
    messages = [
        {"role": "system", "content": CTRL.EVAL_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    )
    inputs = encoded if hasattr(encoded, "keys") else {"input_ids": encoded}
    first_device = next(model.parameters()).device
    inputs = {key: value.to(first_device) for key, value in inputs.items()}
    if "attention_mask" not in inputs:
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    input_len = inputs["input_ids"].shape[1]
    start = time.time()
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    latency = time.time() - start
    raw = tokenizer.decode(output[0][input_len:], skip_special_tokens=True).strip()
    return raw, input_len, latency


def parse_controller_response(raw: str, has_pending: bool, system_prompt: str) -> dict[str, Any]:
    (
        pred_action,
        last_llm_quality,
        current_topic_unresolved,
        matched_rule_source,
        reason,
        valid_json,
    ) = CTRL.parse_action_decision(raw)
    raw_pred_action = pred_action
    normalization = ""
    if not valid_json:
        pred_action = "pop" if has_pending else "terminate"
        normalization = "invalid_json_fallback"
    pred_action, calibration_reason = CTRL.calibrate_terminal_keep(
        pred_action,
        has_pending,
        last_llm_quality,
        matched_rule_source,
        reason,
        system_prompt,
    )
    if calibration_reason:
        normalization = f"{normalization};{calibration_reason}" if normalization else calibration_reason
    pred_action, state_norm = CTRL.normalize_action_for_state(pred_action, has_pending)
    if state_norm:
        normalization = f"{normalization};{state_norm}" if normalization else state_norm
    return {
        "action": pred_action,
        "raw_pred_action": raw_pred_action,
        "last_llm_quality": last_llm_quality,
        "current_topic_unresolved": current_topic_unresolved,
        "matched_rule_source": matched_rule_source,
        "reason": reason,
        "valid_json": valid_json,
        "normalization": normalization,
    }


def run_controller_server(args: argparse.Namespace) -> None:
    queue_dir = Path(args.queue_dir)
    request_dir = queue_dir / "requests"
    inflight_dir = queue_dir / "inflight"
    processed_dir = queue_dir / "processed"
    response_dir = queue_dir / "responses"
    for path in [request_dir, inflight_dir, processed_dir, response_dir]:
        path.mkdir(parents=True, exist_ok=True)
    stop_file = queue_dir / "STOP"

    devices = parse_devices(args.devices)
    print(
        json.dumps(
            {
                "role": "controller_server",
                "queue_dir": str(queue_dir),
                "model": args.model,
                "devices": devices,
                "teacher_memory": args.teacher_memory,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    tokenizer, model = load_model_on_devices(
        args.model,
        "qwen36_27b",
        devices,
        args.teacher_memory,
    )
    print("controller model loaded", flush=True)
    if args.ready_file:
        atomic_write_json(Path(args.ready_file), {"ready": True, "time": time.time()})

    processed = 0
    while True:
        request_paths = sorted(request_dir.glob("*.json"))
        if not request_paths:
            if stop_file.exists():
                print(f"controller stop requested; processed={processed}", flush=True)
                return
            time.sleep(args.poll_interval)
            continue

        for request_path in request_paths:
            inflight_path = inflight_dir / request_path.name
            try:
                os.replace(request_path, inflight_path)
            except FileNotFoundError:
                continue
            request = json.loads(inflight_path.read_text(encoding="utf-8"))
            response_path = response_dir / request_path.name
            try:
                user_prompt, has_pending = build_controller_user_prompt(request)
                raw, input_tokens, latency = generate_controller_raw(
                    tokenizer,
                    model,
                    user_prompt,
                    args.max_new_tokens,
                )
                parsed = parse_controller_response(raw, has_pending, request["system_prompt"])
                response = {
                    "request_id": request["request_id"],
                    "row_id": request.get("row_id"),
                    "turn_index": request.get("turn_index"),
                    "has_pending_node": has_pending,
                    "input_tokens": input_tokens,
                    "latency_sec": latency,
                    "raw": raw,
                    **parsed,
                    "status": "ok",
                }
            except Exception as exc:  # noqa: BLE001
                response = {
                    "request_id": request.get("request_id"),
                    "row_id": request.get("row_id"),
                    "turn_index": request.get("turn_index"),
                    "status": "error",
                    "error": str(exc),
                    "action": "pop" if request.get("has_pending_node") else "terminate",
                    "normalization": "server_error_fallback",
                }
            atomic_write_json(response_path, response)
            os.replace(inflight_path, processed_dir / request_path.name)
            processed += 1
            print(
                f"[controller] processed={processed} row={response.get('row_id')} "
                f"turn={response.get('turn_index')} action={response.get('action')} "
                f"status={response.get('status')}",
                flush=True,
            )


def safe_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)[:120]


def request_controller(
    queue_dir: Path,
    request: dict[str, Any],
    timeout_sec: float,
    poll_interval: float,
) -> dict[str, Any]:
    request_id = request["request_id"]
    request_path = queue_dir / "requests" / f"{request_id}.json"
    response_path = queue_dir / "responses" / f"{request_id}.json"
    atomic_write_json(request_path, request)
    start = time.time()
    while True:
        if response_path.exists():
            return json.loads(response_path.read_text(encoding="utf-8"))
        if time.time() - start > timeout_sec:
            raise TimeoutError(f"controller response timeout: {request_id}")
        time.sleep(poll_interval)


def next_patientlm_controller_prompt(
    stack_before: list[str],
    prompt_by_content: dict[str, str],
    last_prompted_node: str | None,
) -> tuple[str, str | None]:
    if not stack_before:
        return "", last_prompted_node
    current = stack_before[0]
    if current == last_prompted_node:
        return "", last_prompted_node
    return prompt_by_content.get(current, ""), current


def simulate_one_dialogue(
    *,
    row: dict[str, Any],
    doctor_system: str,
    patient_model,
    patient_tokenizer,
    student_model,
    student_tokenizer,
    queue_dir: Path,
    worker_id: str,
    max_turns: int,
    max_retries: int,
    user_max_new_tokens: int,
    assistant_max_new_tokens: int,
    controller_timeout_sec: float,
    controller_poll_interval: float,
) -> dict[str, Any]:
    original_turns = row.get("turns") or []
    full_stack, prompt_by_content, type_by_content = build_node_maps(original_turns)
    current_stack = list(full_stack)
    released_nodes: list[dict[str, str]] = []
    dynamic_turn_specs: list[dict[str, Any]] = []
    generated_turns_for_patientlm: list[dict[str, Any]] = []
    student_history: list[dict[str, str]] = [{"role": "system", "content": doctor_system}]
    raw_turns: list[dict[str, Any]] = []
    stop_reason = "max_turns"
    last_prompted_node: str | None = None

    for turn_index in range(max_turns):
        has_pending = bool(current_stack)
        previous_node = released_nodes[-1] if released_nodes else None
        next_node = make_node(current_stack[0], prompt_by_content, type_by_content) if has_pending else None
        request_id = (
            f"{safe_id(worker_id)}_{safe_id(str(row['id']))}_turn{turn_index}_{uuid.uuid4().hex}"
        )
        controller_request = {
            "request_id": request_id,
            "row_id": row["id"],
            "turn_index": turn_index,
            "system_prompt": row["system_prompt"],
            "terminal_controller_prompt": row.get("terminal_controller_prompt", ""),
            "has_pending_node": has_pending,
            "released_nodes": released_nodes,
            "previous_node": previous_node,
            "next_node": next_node,
            "history": history_for_controller(student_history),
        }
        controller = request_controller(
            queue_dir,
            controller_request,
            timeout_sec=controller_timeout_sec,
            poll_interval=controller_poll_interval,
        )
        action = str(controller.get("action") or "").lower()
        if action not in {"keep", "pop", "terminate"}:
            action = "pop" if has_pending else "terminate"

        stack_before = list(current_stack)
        node_content = None
        if action == "terminate":
            stop_reason = "controller_terminate"
            raw_turns.append(
                {
                    "turn_index": turn_index,
                    "controller": controller,
                    "state_before": {"stack": stack_before, "released_nodes": released_nodes},
                    "action": "terminate",
                }
            )
            break
        if action == "pop":
            if not current_stack:
                stop_reason = "controller_pop_without_pending"
                raw_turns.append(
                    {
                        "turn_index": turn_index,
                        "controller": controller,
                        "state_before": {"stack": stack_before, "released_nodes": released_nodes},
                        "action": "pop",
                    }
                )
                break
            node_content = current_stack.pop(0)
            node = make_node(node_content, prompt_by_content, type_by_content)
            if node is not None:
                released_nodes.append(node)

        controller_prompt, last_prompted_node = next_patientlm_controller_prompt(
            stack_before,
            prompt_by_content,
            last_prompted_node,
        )
        dynamic_turn_specs.append(
            {
                "user_text": "",
                "assistant_text": None,
                "action": action,
                "controller_action": action,
                "node_content": node_content,
                "stack_before": stack_before,
                "controller_prompt": controller_prompt,
                "taxonomy_types": [type_by_content.get(node_content, "B")] if node_content else [],
                "trainable": True,
            }
        )
        prompt = build_patientlm_prompt(
            row,
            dynamic_turn_specs,
            generated_turns_for_patientlm,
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
            raw_turns.append(
                {
                    "turn_index": turn_index,
                    "controller": controller,
                    "state_before": {"stack": stack_before, "released_nodes": released_nodes},
                    "action": action,
                    "node_content": node_content,
                    "user": user_result,
                }
            )
            break

        messages_before_teacher = [*student_history, {"role": "user", "content": user_result["text"]}]
        student_result = generate_assistant_local(
            student_model,
            student_tokenizer,
            messages_before_teacher,
            model_kind="base",
            max_new_tokens=assistant_max_new_tokens,
            do_sample=False,
        )
        if not student_result["text"]:
            stop_reason = "empty_student"
            raw_turns.append(
                {
                    "turn_index": turn_index,
                    "controller": controller,
                    "state_before": {"stack": stack_before, "released_nodes": released_nodes},
                    "action": action,
                    "node_content": node_content,
                    "user": user_result,
                    "student": student_result,
                    "messages_before_teacher": messages_before_teacher,
                }
            )
            break

        student_history = [*messages_before_teacher, {"role": "assistant", "content": student_result["text"]}]
        generated_turns_for_patientlm.append(
            {
                "turn_index": turn_index,
                "scheduled_action": action,
                "scheduled_node_content": node_content,
                "user": user_result,
                "assistant": student_result,
            }
        )
        raw_turns.append(
            {
                "turn_index": turn_index,
                "controller": controller,
                "state_before": {"stack": stack_before, "released_nodes": released_nodes[:-1] if action == "pop" else released_nodes},
                "state_after": {"stack": list(current_stack), "released_nodes": list(released_nodes)},
                "action": action,
                "node_content": node_content,
                "user": user_result,
                "student": student_result,
                "messages_before_teacher": messages_before_teacher,
            }
        )

    return {
        "id": row["id"],
        "source": str(row.get("source") or row.get("userlm_prompt_source") or ""),
        "mode": MODE,
        "stop_reason": stop_reason,
        "initial_stack": full_stack,
        "remaining_stack": current_stack,
        "turns": raw_turns,
        "n_turns": sum(1 for turn in raw_turns if turn.get("user") and turn.get("student")),
    }


def run_simulate_trajectories(args: argparse.Namespace) -> None:
    prompts = load_jsonl(Path(args.prompts))
    if args.limit > 0:
        prompts = prompts[: args.limit]
    prompts = [row for idx, row in enumerate(prompts) if idx % args.num_shards == args.shard_index]
    output = Path(args.output)
    done_ids = set()
    if args.resume:
        done_ids = {str(row["id"]) for row in load_jsonl(output)}
    doctor_system = read_text(Path(args.doctor_system))

    print(
        json.dumps(
            {
                "role": "simulate_trajectories",
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "n_prompts": len(prompts),
                "output": str(output),
                "queue_dir": args.queue_dir,
                "patientlm_model": args.patientlm_model,
                "student_model": args.student_model,
                "patientlm_device": args.patientlm_device,
                "student_device": args.student_device,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if args.validate_only:
        return

    print(f"loading PatientLM on local CUDA device {args.patientlm_device}: {args.patientlm_model}", flush=True)
    patient_tokenizer, patient_model = load_model_on_devices(
        args.patientlm_model,
        "patientlm",
        [args.patientlm_device],
        args.small_model_memory,
    )
    print("PatientLM loaded", flush=True)
    print(f"loading student on local CUDA device {args.student_device}: {args.student_model}", flush=True)
    student_tokenizer, student_model = load_model_on_devices(
        args.student_model,
        "base",
        [args.student_device],
        args.small_model_memory,
    )
    print("student loaded", flush=True)

    n_new = 0
    n_turns = 0
    for row_i, row in enumerate(prompts, start=1):
        row_id = str(row["id"])
        if row_id in done_ids:
            continue
        raw = simulate_one_dialogue(
            row=row,
            doctor_system=doctor_system,
            patient_model=patient_model,
            patient_tokenizer=patient_tokenizer,
            student_model=student_model,
            student_tokenizer=student_tokenizer,
            queue_dir=Path(args.queue_dir),
            worker_id=f"shard{args.shard_index}",
            max_turns=args.max_turns,
            max_retries=args.max_retries,
            user_max_new_tokens=args.user_max_new_tokens,
            assistant_max_new_tokens=args.assistant_max_new_tokens,
            controller_timeout_sec=args.controller_timeout_sec,
            controller_poll_interval=args.controller_poll_interval,
        )
        append_jsonl(output, raw)
        done_ids.add(row_id)
        n_new += 1
        n_turns += int(raw.get("n_turns") or 0)
        print(
            f"[{row_i}/{len(prompts)}] id={row_id} stop={raw['stop_reason']} "
            f"turns={raw['n_turns']} total_dialogues={n_new} total_turns={n_turns}",
            flush=True,
        )


def sft_row(
    *,
    dialogue: dict[str, Any],
    turn: dict[str, Any],
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    turn_index = int(turn["turn_index"])
    return {
        "id": f"{dialogue['id']}::turn{turn_index}",
        "source": dialogue.get("source", ""),
        "distill_protocol": MODE,
        "teacher_model": "local_qwen3.6_27b",
        "student_model": "Qwen2.5-7B-Instruct",
        "controller_model": "local_qwen3.6_27b",
        "controller_action": turn.get("action"),
        "loss_message_indices": [len(messages) - 1],
        "messages": messages,
    }


def teacher_loop_sft_row(
    *,
    dialogue: dict[str, Any],
    turn: dict[str, Any],
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    turn_index = int(turn["turn_index"])
    return {
        "id": f"{dialogue['id']}::turn{turn_index}",
        "source": dialogue.get("source", ""),
        "distill_protocol": MODE_TEACHER_LOOP_CONTROLLER,
        "teacher_model": "local_qwen3.6_27b",
        "controller_model": "local_qwen3.6_27b",
        "controller_action": turn.get("action"),
        "loss_message_indices": [len(messages) - 1],
        "messages": messages,
    }


def simulate_teacher_loop_one_dialogue(
    *,
    row: dict[str, Any],
    doctor_system: str,
    patient_model,
    patient_tokenizer,
    teacher_model,
    teacher_tokenizer,
    worker_id: str,
    max_turns: int,
    max_retries: int,
    user_max_new_tokens: int,
    assistant_max_new_tokens: int,
    controller_max_new_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    original_turns = row.get("turns") or []
    full_stack, prompt_by_content, type_by_content = build_node_maps(original_turns)
    current_stack = list(full_stack)
    released_nodes: list[dict[str, str]] = []
    dynamic_turn_specs: list[dict[str, Any]] = []
    generated_turns_for_patientlm: list[dict[str, Any]] = []
    teacher_history: list[dict[str, str]] = [{"role": "system", "content": doctor_system}]
    raw_turns: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []
    stop_reason = "max_turns"
    last_prompted_node: str | None = None

    for turn_index in range(max_turns):
        has_pending = bool(current_stack)
        previous_node = released_nodes[-1] if released_nodes else None
        next_node = make_node(current_stack[0], prompt_by_content, type_by_content) if has_pending else None
        controller_request = {
            "request_id": f"{safe_id(worker_id)}_{safe_id(str(row['id']))}_turn{turn_index}_{uuid.uuid4().hex}",
            "row_id": row["id"],
            "turn_index": turn_index,
            "system_prompt": row["system_prompt"],
            "terminal_controller_prompt": row.get("terminal_controller_prompt", ""),
            "has_pending_node": has_pending,
            "released_nodes": released_nodes,
            "previous_node": previous_node,
            "next_node": next_node,
            "history": history_for_controller(teacher_history),
        }
        user_prompt, has_pending = build_controller_user_prompt(controller_request)
        controller_raw, input_tokens, latency = generate_controller_raw(
            teacher_tokenizer,
            teacher_model,
            user_prompt,
            controller_max_new_tokens,
        )
        controller = {
            "request_id": controller_request["request_id"],
            "row_id": row["id"],
            "turn_index": turn_index,
            "has_pending_node": has_pending,
            "input_tokens": input_tokens,
            "latency_sec": latency,
            "raw": controller_raw,
            **parse_controller_response(controller_raw, has_pending, row["system_prompt"]),
            "status": "ok",
        }
        action = str(controller.get("action") or "").lower()
        if action not in {"keep", "pop", "terminate"}:
            action = "pop" if has_pending else "terminate"

        stack_before = list(current_stack)
        node_content = None
        if action == "terminate":
            stop_reason = "controller_terminate"
            raw_turns.append(
                {
                    "turn_index": turn_index,
                    "controller": controller,
                    "state_before": {"stack": stack_before, "released_nodes": released_nodes},
                    "action": "terminate",
                }
            )
            break
        if action == "pop":
            if not current_stack:
                stop_reason = "controller_pop_without_pending"
                raw_turns.append(
                    {
                        "turn_index": turn_index,
                        "controller": controller,
                        "state_before": {"stack": stack_before, "released_nodes": released_nodes},
                        "action": "pop",
                    }
                )
                break
            node_content = current_stack.pop(0)
            node = make_node(node_content, prompt_by_content, type_by_content)
            if node is not None:
                released_nodes.append(node)

        controller_prompt, last_prompted_node = next_patientlm_controller_prompt(
            stack_before,
            prompt_by_content,
            last_prompted_node,
        )
        dynamic_turn_specs.append(
            {
                "user_text": "",
                "assistant_text": None,
                "action": action,
                "controller_action": action,
                "node_content": node_content,
                "stack_before": stack_before,
                "controller_prompt": controller_prompt,
                "taxonomy_types": [type_by_content.get(node_content, "B")] if node_content else [],
                "trainable": True,
            }
        )
        prompt = build_patientlm_prompt(
            row,
            dynamic_turn_specs,
            generated_turns_for_patientlm,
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
            raw_turns.append(
                {
                    "turn_index": turn_index,
                    "controller": controller,
                    "state_before": {"stack": stack_before, "released_nodes": released_nodes},
                    "action": action,
                    "node_content": node_content,
                    "user": user_result,
                }
            )
            break

        messages_before_teacher = [*teacher_history, {"role": "user", "content": user_result["text"]}]
        teacher_result = generate_assistant_local(
            teacher_model,
            teacher_tokenizer,
            messages_before_teacher,
            model_kind="qwen36_27b",
            max_new_tokens=assistant_max_new_tokens,
            do_sample=False,
        )
        if not teacher_result["text"]:
            stop_reason = "empty_teacher"
            raw_turns.append(
                {
                    "turn_index": turn_index,
                    "controller": controller,
                    "state_before": {"stack": stack_before, "released_nodes": released_nodes},
                    "action": action,
                    "node_content": node_content,
                    "user": user_result,
                    "teacher": teacher_result,
                    "messages_before_teacher": messages_before_teacher,
                }
            )
            break

        target_messages = [*messages_before_teacher, {"role": "assistant", "content": teacher_result["text"]}]
        sft_rows.append(teacher_loop_sft_row(dialogue=row, turn={"turn_index": turn_index, "action": action}, messages=target_messages))
        teacher_history = target_messages
        generated_turns_for_patientlm.append(
            {
                "turn_index": turn_index,
                "scheduled_action": action,
                "scheduled_node_content": node_content,
                "user": user_result,
                "assistant": teacher_result,
            }
        )
        raw_turns.append(
            {
                "turn_index": turn_index,
                "controller": controller,
                "state_before": {"stack": stack_before, "released_nodes": released_nodes[:-1] if action == "pop" else released_nodes},
                "state_after": {"stack": list(current_stack), "released_nodes": list(released_nodes)},
                "action": action,
                "node_content": node_content,
                "user": user_result,
                "teacher": teacher_result,
                "messages_before_teacher": messages_before_teacher,
            }
        )

    raw = {
        "id": row["id"],
        "source": str(row.get("source") or row.get("userlm_prompt_source") or ""),
        "mode": MODE_TEACHER_LOOP_CONTROLLER,
        "stop_reason": stop_reason,
        "initial_stack": full_stack,
        "remaining_stack": current_stack,
        "turns": raw_turns,
        "n_sft_rows": len(sft_rows),
    }
    return sft_rows, raw


def run_generate_gt(args: argparse.Namespace) -> None:
    inputs: list[dict[str, Any]] = []
    for input_path in args.input:
        inputs.extend(load_jsonl(Path(input_path)))
    sft_output = Path(args.sft_output)
    gt_raw_output = Path(args.gt_raw_output)
    done_ids = set()
    if args.resume:
        done_ids = {str(row["id"]) for row in load_jsonl(sft_output)}
    devices = parse_devices(args.teacher_devices)
    print(
        json.dumps(
            {
                "role": "generate_gt",
                "n_dialogues": len(inputs),
                "sft_output": str(sft_output),
                "gt_raw_output": str(gt_raw_output),
                "teacher_model": args.teacher_model,
                "teacher_devices": devices,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if args.validate_only:
        return

    print(f"loading teacher on local CUDA devices {devices}: {args.teacher_model}", flush=True)
    teacher_tokenizer, teacher_model = load_model_on_devices(
        args.teacher_model,
        "qwen36_27b",
        devices,
        args.teacher_memory,
    )
    print("teacher loaded", flush=True)

    n_sft = 0
    for dialogue_i, dialogue in enumerate(inputs, start=1):
        turns = dialogue.get("turns") or []
        for turn in turns:
            if not turn.get("messages_before_teacher") or not turn.get("student"):
                continue
            row_id = f"{dialogue['id']}::turn{int(turn['turn_index'])}"
            if row_id in done_ids:
                continue
            teacher_result = generate_assistant_local(
                teacher_model,
                teacher_tokenizer,
                turn["messages_before_teacher"],
                model_kind="qwen36_27b",
                max_new_tokens=args.assistant_max_new_tokens,
                do_sample=False,
            )
            gt_raw = {
                "id": row_id,
                "dialogue_id": dialogue["id"],
                "turn_index": int(turn["turn_index"]),
                "teacher": teacher_result,
                "student": turn.get("student"),
                "controller": turn.get("controller"),
                "status": "ok" if teacher_result.get("text") else "empty_teacher",
            }
            append_jsonl(gt_raw_output, gt_raw)
            if not teacher_result.get("text"):
                continue
            messages = [
                *turn["messages_before_teacher"],
                {"role": "assistant", "content": teacher_result["text"]},
            ]
            append_jsonl(sft_output, sft_row(dialogue=dialogue, turn=turn, messages=messages))
            done_ids.add(row_id)
            n_sft += 1
        print(
            f"[{dialogue_i}/{len(inputs)}] dialogue={dialogue.get('id')} new_sft={n_sft}",
            flush=True,
        )


def run_teacher_loop_controller_sft(args: argparse.Namespace) -> None:
    prompts = load_jsonl(Path(args.prompts))
    if args.limit > 0:
        prompts = prompts[: args.limit]
    prompts = [row for idx, row in enumerate(prompts) if idx % args.num_shards == args.shard_index]
    sft_output = Path(args.sft_output)
    raw_output = Path(args.raw_output)
    done_ids = set()
    if args.resume:
        done_ids = {str(row["id"]) for row in load_jsonl(raw_output)}
    doctor_system = read_text(Path(args.doctor_system))
    teacher_devices = parse_devices(args.teacher_devices)
    print(
        json.dumps(
            {
                "role": "teacher_loop_controller_sft",
                "mode": MODE_TEACHER_LOOP_CONTROLLER,
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "n_prompts": len(prompts),
                "sft_output": str(sft_output),
                "raw_output": str(raw_output),
                "patientlm_model": args.patientlm_model,
                "teacher_model": args.teacher_model,
                "patientlm_device": args.patientlm_device,
                "teacher_devices": teacher_devices,
                "teacher_memory": args.teacher_memory,
                "teacher_reserve_memory": args.teacher_reserve_memory,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if args.validate_only:
        return

    print(f"loading PatientLM first on local CUDA device {args.patientlm_device}: {args.patientlm_model}", flush=True)
    patient_tokenizer, patient_model = load_model_on_devices(
        args.patientlm_model,
        "patientlm",
        [args.patientlm_device],
        args.small_model_memory,
    )
    print("PatientLM loaded", flush=True)
    print(
        f"loading shared Qwen3.6 controller/teacher on local CUDA devices {teacher_devices}: {args.teacher_model}",
        flush=True,
    )
    teacher_tokenizer, teacher_model = load_model_on_devices(
        args.teacher_model,
        "qwen36_27b",
        teacher_devices,
        args.teacher_memory,
        args.teacher_reserve_memory,
    )
    print("shared Qwen3.6 loaded", flush=True)

    n_dialogues = 0
    n_sft = 0
    start = time.time()
    for row_i, row in enumerate(prompts, start=1):
        row_id = str(row["id"])
        if row_id in done_ids:
            continue
        sft_rows, raw = simulate_teacher_loop_one_dialogue(
            row=row,
            doctor_system=doctor_system,
            patient_model=patient_model,
            patient_tokenizer=patient_tokenizer,
            teacher_model=teacher_model,
            teacher_tokenizer=teacher_tokenizer,
            worker_id=f"teacherloop_shard{args.shard_index}",
            max_turns=args.max_turns,
            max_retries=args.max_retries,
            user_max_new_tokens=args.user_max_new_tokens,
            assistant_max_new_tokens=args.assistant_max_new_tokens,
            controller_max_new_tokens=args.controller_max_new_tokens,
        )
        for item in sft_rows:
            append_jsonl(sft_output, item)
        append_jsonl(raw_output, raw)
        done_ids.add(row_id)
        n_dialogues += 1
        n_sft += len(sft_rows)
        print(
            f"[{row_i}/{len(prompts)}] id={row_id} stop={raw['stop_reason']} "
            f"sft_rows={len(sft_rows)} total_dialogues={n_dialogues} total_sft={n_sft}",
            flush=True,
        )

    elapsed = time.time() - start
    print(
        json.dumps(
            {
                "mode": MODE_TEACHER_LOOP_CONTROLLER,
                "new_dialogues": n_dialogues,
                "new_sft_rows": n_sft,
                "elapsed_sec": elapsed,
                "sft_output": str(sft_output),
                "raw_output": str(raw_output),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


def prompt_order(path: Path, limit: int) -> dict[str, int]:
    rows = load_jsonl(path)
    if limit > 0:
        rows = rows[:limit]
    return {str(row["id"]): idx for idx, row in enumerate(rows)}


def split_sft_id(row_id: str) -> tuple[str, int]:
    if "::turn" not in row_id:
        return row_id, -1
    base, turn_s = row_id.rsplit("::turn", 1)
    try:
        return base, int(turn_s)
    except ValueError:
        return base, -1


def run_merge_jsonl(args: argparse.Namespace) -> None:
    order = prompt_order(Path(args.prompts), args.limit)
    rows_by_id: dict[str, dict[str, Any]] = {}
    duplicates = 0
    for input_path in args.input:
        path = Path(input_path)
        if not path.exists():
            continue
        for row in load_jsonl(path):
            row_id = str(row.get("id") or "")
            if not row_id:
                continue
            if row_id in rows_by_id:
                duplicates += 1
                continue
            rows_by_id[row_id] = row

    def sort_key(item: tuple[str, dict[str, Any]]) -> tuple[int, int, str]:
        row_id, _ = item
        base, turn_idx = split_sft_id(row_id)
        return order.get(base, 10**12), turn_idx, row_id

    merged = [row for _, row in sorted(rows_by_id.items(), key=sort_key)]
    output = Path(args.output)
    tmp = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("w", encoding="utf-8") as f:
        for row in merged:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, output)
    print(
        f"merged={len(merged)} duplicates_skipped={duplicates} -> {output}",
        flush=True,
    )


def add_common_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--patientlm-model", default=PATIENTLM_QWEN35_PATH)
    parser.add_argument("--student-model", default=DEFAULT_STUDENT_MODEL)
    parser.add_argument("--teacher-model", default=QWEN36_27B_PATH)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    ctrl = sub.add_parser("controller-server")
    ctrl.add_argument("--queue-dir", required=True)
    ctrl.add_argument("--model", default=QWEN36_27B_PATH)
    ctrl.add_argument("--devices", default="0,1")
    ctrl.add_argument("--teacher-memory", default="46GiB")
    ctrl.add_argument("--max-new-tokens", type=int, default=512)
    ctrl.add_argument("--poll-interval", type=float, default=0.25)
    ctrl.add_argument("--ready-file", default="")
    ctrl.set_defaults(func=run_controller_server)

    sim = sub.add_parser("simulate-trajectories")
    add_common_model_args(sim)
    sim.add_argument("--prompts", required=True)
    sim.add_argument("--output", required=True)
    sim.add_argument("--queue-dir", required=True)
    sim.add_argument("--doctor-system", default=str(SUBPROJECT_DIR / "prompts" / "doctor_system.txt"))
    sim.add_argument("--shard-index", type=int, default=0)
    sim.add_argument("--num-shards", type=int, default=1)
    sim.add_argument("--limit", type=int, default=-1)
    sim.add_argument("--patientlm-device", type=int, default=0)
    sim.add_argument("--student-device", type=int, default=0)
    sim.add_argument("--small-model-memory", default="46GiB")
    sim.add_argument("--max-turns", type=int, default=10)
    sim.add_argument("--max-retries", type=int, default=8)
    sim.add_argument("--user-max-new-tokens", type=int, default=96)
    sim.add_argument("--assistant-max-new-tokens", type=int, default=2048)
    sim.add_argument("--controller-timeout-sec", type=float, default=3600)
    sim.add_argument("--controller-poll-interval", type=float, default=0.25)
    sim.add_argument("--resume", action="store_true")
    sim.add_argument("--validate-only", action="store_true")
    sim.set_defaults(func=run_simulate_trajectories)

    gt = sub.add_parser("generate-gt")
    gt.add_argument("--input", action="append", required=True)
    gt.add_argument("--sft-output", required=True)
    gt.add_argument("--gt-raw-output", required=True)
    gt.add_argument("--teacher-model", default=QWEN36_27B_PATH)
    gt.add_argument("--teacher-devices", default="0,1")
    gt.add_argument("--teacher-memory", default="46GiB")
    gt.add_argument("--assistant-max-new-tokens", type=int, default=2048)
    gt.add_argument("--resume", action="store_true")
    gt.add_argument("--validate-only", action="store_true")
    gt.set_defaults(func=run_generate_gt)

    teacher_loop = sub.add_parser("teacher-loop-controller-sft")
    add_common_model_args(teacher_loop)
    teacher_loop.add_argument("--prompts", required=True)
    teacher_loop.add_argument("--sft-output", required=True)
    teacher_loop.add_argument("--raw-output", required=True)
    teacher_loop.add_argument("--doctor-system", default=str(SUBPROJECT_DIR / "prompts" / "doctor_system.txt"))
    teacher_loop.add_argument("--shard-index", type=int, default=0)
    teacher_loop.add_argument("--num-shards", type=int, default=1)
    teacher_loop.add_argument("--limit", type=int, default=-1)
    teacher_loop.add_argument("--patientlm-device", type=int, default=1)
    teacher_loop.add_argument("--small-model-memory", default="46GiB")
    teacher_loop.add_argument("--teacher-devices", default="0,1")
    teacher_loop.add_argument("--teacher-memory", default="auto")
    teacher_loop.add_argument("--teacher-reserve-memory", default="4GiB")
    teacher_loop.add_argument("--max-turns", type=int, default=10)
    teacher_loop.add_argument("--max-retries", type=int, default=8)
    teacher_loop.add_argument("--user-max-new-tokens", type=int, default=96)
    teacher_loop.add_argument("--assistant-max-new-tokens", type=int, default=2048)
    teacher_loop.add_argument("--controller-max-new-tokens", type=int, default=512)
    teacher_loop.add_argument("--resume", action="store_true")
    teacher_loop.add_argument("--validate-only", action="store_true")
    teacher_loop.set_defaults(func=run_teacher_loop_controller_sft)

    merge = sub.add_parser("merge-jsonl")
    merge.add_argument("--prompts", required=True)
    merge.add_argument("--input", action="append", required=True)
    merge.add_argument("--output", required=True)
    merge.add_argument("--limit", type=int, default=-1)
    merge.set_defaults(func=run_merge_jsonl)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
