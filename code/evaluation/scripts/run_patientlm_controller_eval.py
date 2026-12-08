#!/usr/bin/env python3
"""Run PatientLM external-controller termination probes."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_SAMPLE = (
    "./data/evaluation/"
    "sample_test.jsonl"
)
DEFAULT_OUTPUT = (
    "./results/"
    "patientlm_controller_eval_paper_prompts_1000.jsonl"
)
DEFAULT_CONTROLLER = (
    "Qwen/Qwen3.6-27B"
)
NODE_CTRL_SCRIPT = str(
    Path(__file__).resolve().parents[2]
    / "data_generation"
    / "eval_controller_node_ctrl.py"
)


def load_node_ctrl_module():
    path = Path(NODE_CTRL_SCRIPT)
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("eval_controller_node_ctrl", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CTRL = load_node_ctrl_module()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_stack(value) -> list[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str) and value.strip():
        try:
            loaded = json.loads(value)
        except json.JSONDecodeError:
            return []
        if isinstance(loaded, list):
            return [str(x) for x in loaded]
    return []


def node_type_from_turn(turn: dict) -> str:
    for item in turn.get("taxonomy_types") or []:
        item = str(item).strip().upper()
        if item in {"A", "B", "AB"}:
            return item
    return "B"


def build_node_maps(turns: list[dict]) -> tuple[list[str], dict[str, str], dict[str, str]]:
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
            type_by_content.setdefault(content, turn_type)
            if prompt:
                prompt_by_content.setdefault(content, prompt)
    return full_stack, prompt_by_content, type_by_content


def make_node(content: str | None, prompt_by_content: dict[str, str], type_by_content: dict[str, str]) -> dict | None:
    if not content:
        return None
    return {
        "type": type_by_content.get(content, "B"),
        "semantic_content": content,
        "controller_prompt": prompt_by_content.get(content, ""),
    }


def suffix_released(full_stack: list[str], current_stack: list[str]) -> list[str]:
    if not current_stack:
        return list(full_stack)
    for idx in range(len(full_stack) + 1):
        if full_stack[idx:] == current_stack:
            return full_stack[:idx]
    return [x for x in full_stack if x not in current_stack]


def history_until(turns: list[dict], decision_index: int) -> list[dict]:
    history = []
    real_turn = 0
    for turn in turns:
        user = turn.get("user_text")
        assistant = turn.get("assistant_text")
        if user:
            history.append({"from": "human", "value": user})
        if assistant:
            history.append({"from": "gpt", "value": assistant})
            if real_turn == decision_index:
                return history
            real_turn += 1
    return history


def next_state_turn(turns: list[dict], decision_index: int) -> dict:
    real_indices = [i for i, turn in enumerate(turns) if turn.get("assistant_text")]
    if decision_index >= len(real_indices):
        return {"action": "terminate", "stack_before": [], "controller_prompt": ""}
    if decision_index + 1 < len(real_indices):
        return turns[real_indices[decision_index + 1]]
    for turn in turns[real_indices[decision_index] + 1 :]:
        if str(turn.get("action") or "").lower() == "terminate":
            return turn
    return {"action": "terminate", "stack_before": [], "controller_prompt": ""}


def controller_prompt_for(row: dict, decision_index: int) -> tuple[str, bool, list[dict], dict | None, dict | None]:
    turns = row["turns"]
    full_stack, prompt_by_content, type_by_content = build_node_maps(turns)
    state_turn = next_state_turn(turns, decision_index)
    current_stack = parse_stack(state_turn.get("stack_before"))
    has_pending = bool(current_stack)

    released = [
        make_node(content, prompt_by_content, type_by_content)
        for content in suffix_released(full_stack, current_stack)
    ]
    released = [node for node in released if node is not None]
    previous_node = released[-1] if released else None
    next_node = make_node(current_stack[0], prompt_by_content, type_by_content) if has_pending else None

    prompt_values = {
        "system_prompt": row["system_prompt"],
        "released_stack_formatted": CTRL.format_released_stack(released),
        "last_released_node_formatted": CTRL.format_node_for_prompt(previous_node),
        "last_released_controller_prompt": CTRL.format_controller_context(
            previous_node,
            "None. No semantic unit has been released yet.",
        ),
        "history_formatted": CTRL.format_history(history_until(turns, decision_index)),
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
        user_prompt = CTRL.EVAL_USER_PROMPT_TERMINAL_NODE_CTRL.format(
            **prompt_values,
            terminal_controller_prompt=CTRL.fallback_terminal_controller_prompt(previous_node),
        )
    return user_prompt, has_pending, released, previous_node, next_node


def assistant_decision_count(row: dict) -> int:
    n_turns = sum(1 for turn in row["turns"] if turn.get("assistant_text"))
    return n_turns or len(row.get("ref_answers") or [])


def load_model(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype="auto",
        device_map="auto",
        local_files_only=True,
    ).eval()
    return tokenizer, model


def generate_controller(tokenizer, model, user_prompt: str, max_new_tokens: int) -> tuple[str, int, float]:
    messages = [
        {"role": "system", "content": CTRL.EVAL_SYSTEM_PROMPT},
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
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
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
    text = tokenizer.decode(output[0][input_len:], skip_special_tokens=True).strip()
    return text, input_len, latency


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", default=DEFAULT_SAMPLE)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--controller-model", default=DEFAULT_CONTROLLER)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.sample))
    if args.limit > 0:
        rows = rows[: args.limit]

    out_path = Path(args.output)
    done = {
        (str(row["id"]), row.get("decision_index"))
        for row in load_jsonl(out_path)
        if row.get("model_kind") == "patientlm" and row.get("probe") == "termination"
    }

    print(f"loading controller: {args.controller_model}", flush=True)
    tokenizer, model = load_model(args.controller_model)
    print("controller loaded", flush=True)

    for row_i, row in enumerate(rows, start=1):
        n_decisions = assistant_decision_count(row)
        for decision_index in range(n_decisions):
            key = (str(row["id"]), decision_index)
            if key in done:
                continue
            gold_end = decision_index == n_decisions - 1
            user_prompt, has_pending, released, previous_node, next_node = controller_prompt_for(
                row,
                decision_index,
            )
            raw, input_tokens, latency = generate_controller(
                tokenizer,
                model,
                user_prompt,
                args.max_new_tokens,
            )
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
            calibrated_action, calibration_reason = CTRL.calibrate_terminal_keep(
                pred_action,
                has_pending,
                last_llm_quality,
                matched_rule_source,
                reason,
                row["system_prompt"],
            )
            if calibration_reason:
                pred_action = calibrated_action
                normalization = calibration_reason
            pred_action, state_norm = CTRL.normalize_action_for_state(pred_action, has_pending)
            if state_norm:
                normalization = f"{normalization};{state_norm}" if normalization else state_norm

            result = {
                "model_kind": "patientlm",
                "probe": "termination",
                "id": row["id"],
                "decision_index": decision_index,
                "gold_end": gold_end,
                "pred_end": pred_action == "terminate",
                "pred_action": pred_action,
                "raw_pred_action": raw_pred_action,
                "has_pending_node": has_pending,
                "last_released_node": CTRL.format_node_for_prompt(previous_node),
                "next_pending_node": CTRL.format_node_for_prompt(next_node),
                "last_llm_quality": last_llm_quality,
                "current_topic_unresolved": current_topic_unresolved,
                "matched_rule_source": matched_rule_source,
                "reason": reason,
                "valid_json": valid_json,
                "action_normalization": normalization,
                "raw_response": raw,
                "input_tokens": input_tokens,
                "latency_sec": latency,
                "released_count": len(released),
            }
            append_jsonl(out_path, result)
            print(
                f"[{row_i}/{len(rows)}] id={row['id']} d={decision_index} "
                f"gold_end={gold_end} pred_action={pred_action}",
                flush=True,
            )


if __name__ == "__main__":
    main()
