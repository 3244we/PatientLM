#!/usr/bin/env python3
"""Run PatientLM realtime-controller full simulation with an OpenAI assistant."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from openai import OpenAI

PATIENTLM_ROOT = Path(".")
TRAIN_DIR = PATIENTLM_ROOT / "code" / "training"
EVAL_SCRIPT_DIR = PATIENTLM_ROOT / "code/evaluation" / "scripts"
DISTILL_SCRIPT = (
    PATIENTLM_ROOT
    / "code" / "assistant_training"
    / "scripts"
    / "generate_patientlm_online_controller_distill.py"
)
sys.path.insert(0, str(TRAIN_DIR))
sys.path.insert(0, str(EVAL_SCRIPT_DIR))

from run_full_sim_completion_eval import (  # noqa: E402
    ASSISTANT_SYSTEM_PROMPT,
    PATIENTLM_QWEN35_PATH,
    QWEN36_27B_PATH,
    build_patientlm_prompt,
    dedupe_by_id,
    generate_patientlm_turn,
    load_jsonl,
    write_json,
)
from run_openai_assistant_healthbench_full_sim import (  # noqa: E402
    SharedBudget,
    cumulative_add,
    openai_assistant_turn,
)


def load_realtime_module():
    spec = importlib.util.spec_from_file_location("patientlm_realtime_controller", DISTILL_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import realtime controller helpers: {DISTILL_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RT = load_realtime_module()


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def atomic_write_json(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def safe_partial_name(row_id: str) -> str:
    prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", row_id).strip("._")[:120] or "row"
    digest = hashlib.sha1(row_id.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}.{digest}.partial.json"


def partial_path_for(partial_dir: str, row_id: str) -> Path | None:
    if not partial_dir:
        return None
    return Path(partial_dir) / safe_partial_name(row_id)


def load_partial_state(path: Path | None, row_id: str) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"warning: cannot read partial state {path}: {exc}", flush=True)
        return None
    if str(state.get("id") or "") != row_id:
        print(f"warning: ignoring mismatched partial state {path}", flush=True)
        return None
    return state


def is_cuda_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return "cuda out of memory" in text or "torch.outofmemoryerror" in text


def select_realtime_controller_prompt_fields(row: dict[str, Any], cognitive_level: str) -> dict[str, Any]:
    level = str(cognitive_level or "none").strip().lower()
    if level in {"", "none"}:
        return row
    if level not in {"low", "high"}:
        raise ValueError(f"unsupported cognitive_level={cognitive_level!r}")

    selected = dict(row)
    turns: list[dict[str, Any]] = []
    for turn in row.get("turns") or []:
        new_turn = dict(turn)
        prompt = str(new_turn.get(f"controller_prompt_{level}") or "").strip()
        if prompt:
            new_turn["controller_prompt"] = prompt
        turns.append(new_turn)
    selected["turns"] = turns

    terminal_prompt = str(row.get(f"terminal_controller_prompt_{level}") or "").strip()
    if terminal_prompt:
        selected["terminal_controller_prompt"] = terminal_prompt
    return selected


def request_patientlm(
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
            response = json.loads(response_path.read_text(encoding="utf-8"))
            if response.get("status") == "error":
                raise RuntimeError(response.get("error") or "patientlm server error")
            response.pop("status", None)
            return response
        if time.time() - start > timeout_sec:
            raise TimeoutError(f"patientlm response timeout: {request_id}")
        time.sleep(poll_interval)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    stop_reasons: dict[str, int] = {}
    controller_actions: dict[str, int] = {}
    costs: list[float] = []
    n_turns: list[int] = []
    for row in rows:
        cumulative_add(usage, row.get("openai_usage") or {})
        costs.append(float(row.get("openai_cost_usd") or 0.0))
        stop = str(row.get("stop_reason"))
        stop_reasons[stop] = stop_reasons.get(stop, 0) + 1
        turns = row.get("turns") or []
        n_turns.append(len([turn for turn in turns if (turn.get("user") or {}).get("text")]))
        for turn in turns:
            action = str(turn.get("action") or "")
            if action:
                controller_actions[action] = controller_actions.get(action, 0) + 1
    return {
        "n_dialogues": len(rows),
        "mean_user_calls_per_dialogue": sum(n_turns) / len(n_turns) if n_turns else None,
        "max_user_calls_per_dialogue": max(n_turns) if n_turns else None,
        "stop_reasons": dict(sorted(stop_reasons.items())),
        "controller_actions": dict(sorted(controller_actions.items())),
        "openai_usage": usage,
        "openai_cost_usd": sum(costs),
    }


def simulate_one(
    row: dict[str, Any],
    *,
    patient_model,
    patient_tokenizer,
    controller_model,
    controller_tokenizer,
    client: OpenAI,
    worker_id: str,
    args: argparse.Namespace,
    budget: SharedBudget,
) -> tuple[list[dict[str, Any]], str, dict[str, int], float, float]:
    row_id = str(row["id"])
    row_for_controller = select_realtime_controller_prompt_fields(row, args.cognitive_level)
    full_stack, prompt_by_content, type_by_content = RT.build_node_maps(row_for_controller.get("turns") or [])
    current_stack = list(full_stack)
    released_nodes: list[dict[str, str]] = []
    dynamic_turn_specs: list[dict[str, Any]] = []
    generated_turns_for_patientlm: list[dict[str, Any]] = []
    assistant_history: list[dict[str, str]] = []
    raw_turns: list[dict[str, Any]] = []
    last_prompted_node: str | None = None
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    row_cost = 0.0
    shared_spent = budget.spent()
    stop_reason = "max_turns"
    start_turn_index = 0
    partial_path = partial_path_for(args.partial_dir, row_id)
    partial_state = load_partial_state(partial_path, row_id)
    if partial_state:
        state = partial_state.get("state") or {}
        current_stack = list(state.get("current_stack") or current_stack)
        released_nodes = list(state.get("released_nodes") or [])
        dynamic_turn_specs = list(state.get("dynamic_turn_specs") or [])
        generated_turns_for_patientlm = list(state.get("generated_turns_for_patientlm") or [])
        assistant_history = list(state.get("assistant_history") or [])
        raw_turns = list(state.get("raw_turns") or [])
        last_prompted_node = state.get("last_prompted_node")
        usage = dict(state.get("openai_usage") or usage)
        row_cost = float(state.get("openai_cost_usd") or 0.0)
        shared_spent = float(state.get("shared_spent") or shared_spent)
        start_turn_index = int(state.get("next_turn_index") or len(raw_turns))
        print(
            f"[partial_resume] id={row_id} turn={start_turn_index} "
            f"stack={len(current_stack)} released={len(released_nodes)} "
            f"history_messages={len(assistant_history)} path={partial_path}",
            flush=True,
        )

    def save_partial(next_turn_index: int, partial_stop_reason: str | None = None) -> None:
        if partial_path is None:
            return
        atomic_write_json(
            partial_path,
            {
                "id": row_id,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "prompt_source": args.prompts,
                "state": {
                    "next_turn_index": next_turn_index,
                    "current_stack": current_stack,
                    "released_nodes": released_nodes,
                    "dynamic_turn_specs": dynamic_turn_specs,
                    "generated_turns_for_patientlm": generated_turns_for_patientlm,
                    "assistant_history": assistant_history,
                    "raw_turns": raw_turns,
                    "last_prompted_node": last_prompted_node,
                    "openai_usage": usage,
                    "openai_cost_usd": row_cost,
                    "shared_spent": shared_spent,
                    "stop_reason": partial_stop_reason,
                },
            },
        )

    for turn_index in range(start_turn_index, args.max_turns):
        has_pending = bool(current_stack)
        previous_node = released_nodes[-1] if released_nodes else None
        next_node = RT.make_node(current_stack[0], prompt_by_content, type_by_content) if has_pending else None
        controller_request = {
            "request_id": f"{worker_id}_{row['id']}_turn{turn_index}_{uuid.uuid4().hex}",
            "row_id": row["id"],
            "turn_index": turn_index,
            "system_prompt": row["system_prompt"],
            "terminal_controller_prompt": row_for_controller.get("terminal_controller_prompt", ""),
            "has_pending_node": has_pending,
            "released_nodes": released_nodes,
            "previous_node": previous_node,
            "next_node": next_node,
            "history": RT.history_for_controller(assistant_history),
        }
        controller_prompt, has_pending = RT.build_controller_user_prompt(controller_request)
        controller_raw, controller_input_tokens, controller_latency = RT.generate_controller_raw(
            controller_tokenizer,
            controller_model,
            controller_prompt,
            args.controller_max_new_tokens,
        )
        controller = {
            "request_id": controller_request["request_id"],
            "row_id": row["id"],
            "turn_index": turn_index,
            "has_pending_node": has_pending,
            "input_tokens": controller_input_tokens,
            "latency_sec": controller_latency,
            "raw": controller_raw,
            **RT.parse_controller_response(controller_raw, has_pending, row["system_prompt"]),
            "status": "ok",
        }
        action = str(controller.get("action") or "").lower()
        if action not in {"keep", "pop", "terminate"}:
            action = "pop" if has_pending else "terminate"

        stack_before = list(current_stack)
        state_before_released = list(released_nodes)
        node_content = None
        if action == "terminate":
            stop_reason = "controller_terminate"
            raw_turns.append(
                {
                    "turn_index": turn_index,
                    "controller": controller,
                    "state_before": {"stack": stack_before, "released_nodes": state_before_released},
                    "action": action,
                }
            )
            save_partial(turn_index + 1, stop_reason)
            break
        if action == "pop":
            if not current_stack:
                stop_reason = "controller_pop_without_pending"
                raw_turns.append(
                    {
                        "turn_index": turn_index,
                        "controller": controller,
                        "state_before": {"stack": stack_before, "released_nodes": state_before_released},
                        "action": action,
                    }
                )
                save_partial(turn_index + 1, stop_reason)
                break
            node_content = current_stack.pop(0)
            node = RT.make_node(node_content, prompt_by_content, type_by_content)
            if node is not None:
                released_nodes.append(node)

        node_prompt, last_prompted_node = RT.next_patientlm_controller_prompt(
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
                "controller_prompt": node_prompt,
                "taxonomy_types": [type_by_content.get(node_content, "B")] if node_content else [],
                "trainable": True,
            }
        )
        patient_prompt = build_patientlm_prompt(
            row,
            dynamic_turn_specs,
            generated_turns_for_patientlm,
            turn_index,
        )
        print(
            f"[patientlm_start] id={row_id} turn={turn_index} prompt_chars={len(patient_prompt)}",
            flush=True,
        )
        if args.patientlm_queue_dir:
            user_result = request_patientlm(
                Path(args.patientlm_queue_dir),
                {
                    "request_id": f"{worker_id}_{row_id}_patient_turn{turn_index}_{uuid.uuid4().hex}",
                    "row_id": row_id,
                    "turn_index": turn_index,
                    "prompt": patient_prompt,
                    "max_retries": args.max_retries,
                    "max_new_tokens": args.user_max_new_tokens,
                },
                timeout_sec=args.patientlm_timeout_sec,
                poll_interval=args.patientlm_poll_interval,
            )
        else:
            user_result = generate_patientlm_turn(
                patient_model,
                patient_tokenizer,
                patient_prompt,
                max_retries=args.max_retries,
                max_new_tokens=args.user_max_new_tokens,
            )
        print(
            f"[patientlm_done] id={row_id} turn={turn_index} accepted={user_result.get('accepted')} "
            f"text_chars={len(user_result.get('text') or '')}",
            flush=True,
        )
        if not user_result["text"]:
            stop_reason = "empty_user"
            raw_turns.append(
                {
                    "turn_index": turn_index,
                    "controller": controller,
                    "state_before": {"stack": stack_before, "released_nodes": state_before_released},
                    "state_after": {"stack": list(current_stack), "released_nodes": list(released_nodes)},
                    "action": action,
                    "node_content": node_content,
                    "user": user_result,
                }
            )
            save_partial(turn_index + 1, stop_reason)
            break

        if not budget.can_call():
            stop_reason = "budget_reached"
            raw_turns.append(
                {
                    "turn_index": turn_index,
                    "controller": controller,
                    "state_before": {"stack": stack_before, "released_nodes": state_before_released},
                    "state_after": {"stack": list(current_stack), "released_nodes": list(released_nodes)},
                    "action": action,
                    "node_content": node_content,
                    "user": user_result,
                    "assistant": None,
                }
            )
            save_partial(turn_index + 1, stop_reason)
            break

        assistant_history.append({"role": "user", "content": user_result["text"]})
        assistant_result = openai_assistant_turn(
            client=client,
            model=args.openai_assistant_model,
            history=assistant_history,
            max_output_tokens=args.assistant_max_output_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            reasoning_effort=args.reasoning_effort,
            timeout=args.timeout,
            input_price=args.input_price_per_1m,
            cached_input_price=args.cached_input_price_per_1m,
            output_price=args.output_price_per_1m,
        )
        row_cost += float(assistant_result.get("openai_cost_usd") or 0.0)
        cumulative_add(usage, assistant_result.get("openai_usage") or {})
        shared_spent = budget.add(float(assistant_result.get("openai_cost_usd") or 0.0))
        assistant_history.append({"role": "assistant", "content": assistant_result["text"]})
        generated_turns_for_patientlm.append(
            {
                "turn_index": turn_index,
                "scheduled_action": action,
                "scheduled_node_content": node_content,
                "user": user_result,
                "assistant": assistant_result,
            }
        )
        raw_turns.append(
            {
                "turn_index": turn_index,
                "controller": controller,
                "state_before": {"stack": stack_before, "released_nodes": state_before_released},
                "state_after": {"stack": list(current_stack), "released_nodes": list(released_nodes)},
                "action": action,
                "node_content": node_content,
                "user": user_result,
                "assistant": assistant_result,
            }
        )
        save_partial(turn_index + 1, None)
        if not assistant_result["text"]:
            stop_reason = "empty_assistant"
            save_partial(turn_index + 1, stop_reason)
            break

    if len(raw_turns) >= args.max_turns and stop_reason == "max_turns":
        save_partial(args.max_turns, stop_reason)
    return raw_turns, stop_reason, usage, row_cost, shared_spent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--patientlm-model", default=PATIENTLM_QWEN35_PATH)
    parser.add_argument("--controller-model", default=QWEN36_27B_PATH)
    parser.add_argument("--patient-devices", default="0,1,2,3")
    parser.add_argument("--controller-devices", default="0,1,2,3")
    parser.add_argument("--patient-memory", default="16GiB")
    parser.add_argument("--controller-memory", default="auto")
    parser.add_argument("--reserve-memory", default="4GiB")
    parser.add_argument("--patientlm-queue-dir", default="")
    parser.add_argument("--patientlm-timeout-sec", type=float, default=3600)
    parser.add_argument("--patientlm-poll-interval", type=float, default=0.25)
    parser.add_argument("--model-label", default="patientlm_qwen35_246_realtime_controller")
    parser.add_argument("--openai-assistant-model", default="gpt-5.4")
    parser.add_argument("--assistant-label", default="openai_gpt54_assistant")
    parser.add_argument("--cognitive-level", choices=["none", "low", "high"], default="none")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--user-max-new-tokens", type=int, default=96)
    parser.add_argument("--assistant-max-output-tokens", type=int, default=2048)
    parser.add_argument("--controller-max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--budget-usd", type=float, default=30.0)
    parser.add_argument("--budget-ledger", default=None)
    parser.add_argument("--input-price-per-1m", type=float, default=2.5)
    parser.add_argument("--cached-input-price-per-1m", type=float, default=0.25)
    parser.add_argument("--output-price-per-1m", type=float, default=15.0)
    parser.add_argument("--partial-dir", default="")
    parser.add_argument("--oom-output", default="")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    summary_output = Path(args.summary_output)
    if args.summarize_only:
        write_json(summary_output, summarize(load_jsonl(output)))
        return

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set")
    client = OpenAI(api_key=api_key)
    budget = SharedBudget(args.budget_ledger, args.budget_usd)

    rows = dedupe_by_id(load_jsonl(Path(args.prompts)))
    if args.limit > 0:
        rows = rows[: args.limit]
    done_ids = {str(row["id"]) for row in load_jsonl(output)}
    oom_path = Path(args.oom_output) if args.oom_output else None
    oom_done_ids = {str(row["id"]) for row in load_jsonl(oom_path)} if oom_path else set()

    patient_tokenizer = None
    patient_model = None
    if args.patientlm_queue_dir:
        print(f"using shared patientlm queue: {args.patientlm_queue_dir}", flush=True)
    else:
        print(f"loading patientlm: {args.patientlm_model}", flush=True)
        patient_tokenizer, patient_model = RT.load_model_on_devices(
            args.patientlm_model,
            "patientlm",
            RT.parse_devices(args.patient_devices),
            args.patient_memory,
            args.reserve_memory,
        )
        print("patientlm loaded", flush=True)
    print(f"loading realtime controller: {args.controller_model}", flush=True)
    controller_tokenizer, controller_model = RT.load_model_on_devices(
        args.controller_model,
        "qwen36_27b",
        RT.parse_devices(args.controller_devices),
        args.controller_memory,
        args.reserve_memory,
    )
    print("realtime controller loaded", flush=True)

    worker_id = f"healthbench100_realtime_{os.getpid()}"
    for row_i, row in enumerate(rows, start=1):
        if str(row["id"]) in done_ids:
            continue
        if not budget.can_call():
            print(f"budget reached before row id={row['id']}: spent=${budget.spent():.4f}", flush=True)
            break
        started = time.time()
        row_id = str(row["id"])
        try:
            turns, stop_reason, usage, row_cost, shared_spent = simulate_one(
                row,
                patient_model=patient_model,
                patient_tokenizer=patient_tokenizer,
                controller_model=controller_model,
                controller_tokenizer=controller_tokenizer,
                client=client,
                worker_id=worker_id,
                args=args,
                budget=budget,
            )
        except Exception as exc:
            if oom_path is not None and is_cuda_oom(exc):
                partial_path = partial_path_for(args.partial_dir, row_id)
                partial_state = load_partial_state(partial_path, row_id) if partial_path else None
                pending = dict(row)
                pending["deferred_reason"] = "cuda_oom"
                pending["partial_state_path"] = str(partial_path) if partial_path else ""
                pending["partial_next_turn_index"] = (
                    ((partial_state or {}).get("state") or {}).get("next_turn_index")
                )
                pending["oom_error"] = f"{type(exc).__name__}: {exc}"
                if row_id not in oom_done_ids:
                    append_jsonl(oom_path, pending)
                    oom_done_ids.add(row_id)
                print(
                    f"[{row_i}/{len(rows)}] id={row_id} deferred=cuda_oom "
                    f"partial={pending['partial_next_turn_index']}",
                    flush=True,
                )
                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                continue
            raise
        result = {
            "id": row_id,
            "model_kind": args.model_label,
            "assistant_model_kind": args.assistant_label,
            "metric": "healthbench_full_sim_realtime_controller_openai_assistant",
            "intent_text": row.get("intent_text"),
            "stop_reason": stop_reason,
            "turns": turns,
            "max_turns": args.max_turns,
            "controller_model": args.controller_model,
            "controller_mode": "realtime",
            "cognitive_level": args.cognitive_level,
            "openai_assistant_model": args.openai_assistant_model,
            "openai_reasoning_effort": args.reasoning_effort,
            "openai_cost_usd": row_cost,
            "openai_usage": usage,
            "openai_shared_spent_total_usd_after_row": shared_spent,
            "latency_sec": time.time() - started,
        }
        append_jsonl(output, result)
        done_ids.add(row_id)
        p = partial_path_for(args.partial_dir, row_id)
        if p is not None and p.exists():
            p.unlink()
        print(
            f"[{row_i}/{len(rows)}] id={row['id']} stop={stop_reason} "
            f"turns={len(turns)} row_cost=${row_cost:.4f} shared=${shared_spent:.4f}",
            flush=True,
        )
    write_json(summary_output, summarize(load_jsonl(output)))
    print(f"output={output}", flush=True)
    print(f"summary={summary_output}", flush=True)


if __name__ == "__main__":
    main()
