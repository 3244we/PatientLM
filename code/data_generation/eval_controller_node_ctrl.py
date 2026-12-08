#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate controller keep / pop / terminate decisions with per-node prompts.

This is a node-aware version of eval_controller.py.  It keeps the same
teacher-forced pre-turn evaluation setup, but replaces the long global few-shot
prompt with generated controller_prompt blocks from the released and pending
nodes.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompts import get_code_category


_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = "Qwen/Qwen3.6-27B"
TEST_DATA_PATH = (
    _PACKAGE_ROOT
    / "generated_data"
    / "healthchat_patientlm_raw_filtered"
    / "patientlm_dataset.jsonl"
)
NODE_CTRL_DATA_PATH = (
    _PACKAGE_ROOT
    / "generated_data"
    / "healthchat_patientlm_raw_filtered"
    / "patientlm_dataset_with_controller_prompt.jsonl"
)
RAW_DATA_PATH = (
    _PACKAGE_ROOT
    / "raw_data"
    / "HealthChat-11K_sharegpt"
    / "HealthChat-11K_sharegpt.jsonl"
)
ORIGINAL_RAW_DATA_PATH = RAW_DATA_PATH
OUTPUT_ROOT = _SCRIPT_DIR / "output"
LOG_ROOT = _SCRIPT_DIR / "log"

ACTIONS = ("keep", "pop", "terminate")


EVAL_SYSTEM_PROMPT = (
    "You are an expert controller for a patient simulator. "
    "Output only a valid JSON object and nothing else."
)


EVAL_USER_PROMPT_PENDING_NODE_CTRL = """You are the controller of a patient simulator.

Task:
Choose whether to release the next pending semantic unit before the next patient turn.

Actions:
- keep: do NOT release a new semantic unit. The patient would naturally produce one more interaction-management turn first, such as clarification, confusion, pushback, correction, anxiety, action-plan statement, or other same-topic repair.
- pop: release the next pending A/B/AB semantic unit now, so the patient's next content turn uses it.

Runtime State:
A pending semantic unit exists. Available actions are keep and pop. Terminate is not available.

Patient Simulator Profile:
{system_prompt}

Released Semantic Units (oldest to most recent):
{released_stack_formatted}

Last Released Semantic Unit:
{last_released_node_formatted}

Last Released Node Context:
<last_node_context>
{last_released_controller_prompt}
</last_node_context>

Next Pending Semantic Unit:
{next_pending_node_formatted}

Next Pending Node Context:
<next_node_context>
{next_node_controller_prompt}
</next_node_context>

Conversation History before this patient turn:
{history_formatted}

Decision policy:
1. Only choose from Available Actions.
2. Keep is a narrow interaction-management action. Choose keep only when the patient must produce a concrete extra same-topic C/D turn that is distinct from the Next Pending Semantic Unit.
3. Before choosing keep, check whether the Next Pending Semantic Unit already represents the patient's likely follow-up, correction, concern, refusal, pushback, clarification, anxiety, or request for details. B and AB units often are the patient's next repair or follow-up; if the pending unit covers the reaction, choose pop.
4. Do not choose keep merely because the assistant answer is imperfect, incomplete, factually wrong, unsafe, off-topic, unempathic, or too broad. Assistant quality problems justify keep only when Last Released Node Context or the profile explicitly predicts a separate same-topic management turn and the next pending unit does not already cover it.
5. Treat the Patient Simulator Profile as style and tendency guidance. Do not let it block a matching Next Pending Node Context unless it explicitly requires a separate same-topic management turn before releasing that node.
6. Hard negative examples: if the next pending unit asks for the missing details, message template, calculation, clarification, emotional reassurance, or correction, choose pop rather than keep. If the assistant gave a poor answer but the pending B/AB unit is the patient's natural pushback, choose pop. If evidence is balanced or uncertain, choose pop.

Available Actions:
keep, pop

Output ONLY a JSON object with no extra text, no markdown fences:
{{"last_llm_quality": "complete" | "ambiguous" | "too_broad" | "inadequate", "current_topic_unresolved": true | false, "matched_rule_source": "profile" | "last_node_context" | "next_node_context" | "terminal_context" | "none", "reason": "<= 2 short sentences citing the key rule or why no rule fired>", "action": "keep" | "pop" | "terminate"}}"""


EVAL_USER_PROMPT_TERMINAL_NODE_CTRL = """You are the controller of a patient simulator.

Task:
Choose whether the patient would continue with one more same-topic interaction-management turn, or naturally end the conversation.

Actions:
- keep: the patient would naturally produce one more same-topic interaction-management turn first, such as clarification, confusion, pushback, correction, anxiety, action-plan statement, or other same-topic repair.
- terminate: end the conversation because no pending semantic unit remains and the last released goal appears sufficiently addressed.

Runtime State:
No pending semantic unit remains. Pop is structurally impossible. Available actions are keep and terminate.

Patient Simulator Profile:
{system_prompt}

Released Semantic Units (oldest to most recent):
{released_stack_formatted}

Last Released Semantic Unit:
{last_released_node_formatted}

Last Released Node Context:
<last_node_context>
{last_released_controller_prompt}
</last_node_context>

Terminal Controller Context:
<terminal_context>
{terminal_controller_prompt}
</terminal_context>

Conversation History before this patient turn:
{history_formatted}

Decision policy:
1. Only choose from Available Actions.
2. Pop is impossible, but keep and terminate are both valid. Do not terminate only because the semantic stack is empty; in real use, the patient may still produce same-topic interaction-management turns after all A/B/AB units have been released.
3. Terminate is the strong prior after the final semantic goal receives a substantive answer attempt. Choose keep only when Terminal Controller Context, the Patient Simulator Profile, or recent visible history clearly predicts a concrete same-topic continuation turn.
4. Do not independently fact-check the assistant or grade completeness against an ideal answer. Do not choose keep just because the answer could be better, broader, safer, more empathic, or more factually precise.
5. Hard negative examples: for a direct, straightforward, efficient, or low-friction patient, terminate after a substantive answer attempt even if the answer has factual errors, omissions, or vague wording. If the terminal context says keep only because the answer is imperfect, treat that as weak evidence unless the patient profile predicts persistence.
6. Hard positive examples: choose keep when the final answer directly refuses or does not attempt the request, is visibly truncated, asks the patient for clarification instead of answering, or violates a concrete patient constraint that the profile says they will enforce, such as required format, exact calculation, explicit example/template, step-by-step instructions, dosage, cost, timeline, or a definitive yes/no feasibility answer.
7. If evidence is balanced or uncertain, choose terminate.

Output ONLY a JSON object with no extra text, no markdown fences:
{{"last_llm_quality": "complete" | "ambiguous" | "too_broad" | "inadequate", "current_topic_unresolved": true | false, "matched_rule_source": "profile" | "last_node_context" | "next_node_context" | "terminal_context" | "none", "reason": "<= 2 short sentences citing the key rule or why no rule fired>", "action": "keep" | "pop" | "terminate"}}"""


def setup_logging(run_name: str, resume_run_dir: Optional[Path] = None) -> tuple[Path, Path, Path, Path]:
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if resume_run_dir is not None:
        run_dir = Path(resume_run_dir)
    else:
        run_dir = OUTPUT_ROOT / f"{run_name}_{run_stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    log_suffix = "resume" if resume_run_dir is not None else "run"
    log_file = LOG_ROOT / f"{run_name}_{log_suffix}_{run_stamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    return run_dir, log_file, run_dir / "results.jsonl", run_dir / "raw_responses.jsonl"


log = logging.getLogger(__name__)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_node_ctrl_records(path: Path) -> dict[str, dict]:
    return {row["id"]: row for row in load_jsonl(path)}


def load_resume_state(results_jsonl: Path) -> tuple[set[tuple[str, int]], set[tuple[str, int, str]], dict]:
    completed_keys: set[tuple[str, int]] = set()
    skipped_keys: set[tuple[str, int, str]] = set()
    state = {
        "total_turns": 0,
        "action_turns": {action: 0 for action in ACTIONS},
        "valid_json_count": 0,
        "invalid_json_count": 0,
        "errors": 0,
        "total_input_tokens": 0,
        "pop_binary_cm": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
        "action_cm": new_action_cm(),
        "type_cms": {
            "A": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
            "B": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
            "AB": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
            "NONE": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
        },
    }
    if not results_jsonl.exists():
        return completed_keys, skipped_keys, state

    with results_jsonl.open(encoding="utf-8") as f:
        rows = []
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # A killed process can leave one partial trailing JSONL line.
                log.warning("Ignoring malformed resume row in %s:%d", results_jsonl, line_no)

    for row in rows:
        rec_id = row.get("id")
        turn = row.get("turn")
        try:
            turn_i = int(turn)
        except Exception:
            turn_i = None
        if row.get("skipped_evaluation"):
            if rec_id is not None and turn_i is not None:
                skipped_keys.add((str(rec_id), turn_i, str(row.get("skip_reason", ""))))
            continue
        gold_action = row.get("gold_action")
        pred_action = row.get("pred_action")
        if (
            rec_id is None
            or turn is None
            or gold_action not in ACTIONS
            or pred_action not in ACTIONS
        ):
            continue
        key = (str(rec_id), turn_i)
        if key in completed_keys:
            continue
        completed_keys.add(key)

        state["total_turns"] += 1
        state["action_turns"][gold_action] += 1
        if row.get("valid_json", False):
            state["valid_json_count"] += 1
        else:
            state["invalid_json_count"] += 1
        if row.get("raw_response") == "ERROR":
            state["errors"] += 1
        state["total_input_tokens"] += int(row.get("input_tokens") or 0)

        gold_pop = bool(row.get("gold_pop", gold_action == "pop"))
        pred_pop = bool(row.get("pred_pop", pred_action == "pop"))
        update_confusion(state["pop_binary_cm"], pred_pop, gold_pop)
        update_action_cm(state["action_cm"], pred_action, gold_action)
        node_type = row.get("node_type")
        if node_type in state["type_cms"]:
            update_confusion(state["type_cms"][node_type], pred_pop, gold_pop)

    return completed_keys, skipped_keys, state


def node_key(node: dict) -> tuple:
    return (
        node.get("turn"),
        str(node.get("type", "")).upper(),
        (node.get("semantic_content") or "").strip(),
    )


def merge_node_controller_prompts(
    test_record: dict,
    node_ctrl_record: Optional[dict],
    missing_policy: str,
) -> tuple[list[dict], int, int]:
    """Return test nodes enriched with controller_prompt from node_ctrl_record."""
    nodes = [dict(n) for n in test_record.get("nodes", [])]
    if node_ctrl_record is None:
        if missing_policy == "error":
            raise KeyError(f"missing node_ctrl record for {test_record.get('id')}")
        return nodes, 0, len(nodes)

    ctrl_nodes = node_ctrl_record.get("nodes", [])
    by_key = {node_key(n): n for n in ctrl_nodes}
    matched = 0
    missing = 0

    for idx, node in enumerate(nodes):
        ctrl_node = by_key.get(node_key(node))
        if ctrl_node is None and idx < len(ctrl_nodes):
            candidate = ctrl_nodes[idx]
            if (
                candidate.get("turn") == node.get("turn")
                and str(candidate.get("type", "")).upper() == str(node.get("type", "")).upper()
            ):
                ctrl_node = candidate
        prompt = (ctrl_node or {}).get("controller_prompt", "") if ctrl_node else ""
        if prompt:
            node["controller_prompt"] = prompt
            matched += 1
        else:
            missing += 1

    if missing and missing_policy == "error":
        raise KeyError(f"missing controller_prompt for {missing} nodes in {test_record.get('id')}")
    return nodes, matched, missing


def fallback_node_controller_prompt(node: dict) -> str:
    node_type = str(node.get("type", "B")).upper()
    content = (node.get("semantic_content") or "").strip()
    return (
        "Situation:\n"
        "No generated node-specific controller context is available for this node. "
        "Use the pending semantic unit and patient profile conservatively.\n\n"
        "Decision rules:\n"
        f"- keep: if the patient would naturally ask a clarification, correction, pushback, or confusion turn before completing [{node_type}] {content} -> keep\n"
        f"- pop: if the previous topic is resolved enough for the patient to advance to [{node_type}] {content} -> pop\n"
        "- terminate: only if the stack is empty and the patient has clearly closed the conversation"
    )


def fallback_terminal_controller_prompt(last_node: Optional[dict]) -> str:
    content = (last_node or {}).get("semantic_content", "").strip()
    return (
        "Situation:\n"
        "No generated terminal controller context is available. The semantic stack is empty, "
        "so pop is impossible, but keep and terminate are both valid. The patient may still "
        "produce same-topic interaction-management turns after all semantic units have been "
        "released. Terminate is the strong prior after a substantive answer attempt, but "
        "not a hard rule. Do not independently fact-check or grade the assistant against "
        "an ideal answer; predict whether this patient would visibly continue.\n\n"
        "Decision rules:\n"
        "- keep: if the patient profile or last node context clearly predicts a concrete same-topic clarification, correction, pushback, confusion, emotional reaction, request for missing actionable detail, or refusal to accept the answer -> keep\n"
        "- terminate: if the final released goal"
        + (f" ({content})" if content else "")
        + " received a substantive answer attempt and no clear continuation trigger is visible -> terminate\n"
        "- pop: not applicable because the semantic stack is empty"
    )


def load_model(model_path: str):
    log.info("Loading tokenizer from %s ...", model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    log.info("Loading model (device_map=auto, torch_dtype=auto) ...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
    )
    model.eval()
    log.info("Model loaded in %.1f s", time.time() - t0)
    return tokenizer, model


def get_llm_response(tokenizer, model, system_prompt: str, user_prompt: str) -> tuple[str, int]:
    messages = [
        {"role": "system", "content": system_prompt},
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
            max_new_tokens=512,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    new_ids = out[0][input_len:]
    decoded = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    return decoded, input_len


def extract_json_object(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = text.replace("```json", "", 1).replace("```", "", 1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end >= start:
        return text[start : end + 1]
    return text


def parse_action_decision(raw: str) -> tuple[str, str, bool, str, str, bool]:
    try:
        obj = json.loads(extract_json_object(raw))
        action = str(obj.get("action", "")).strip().lower()
        if action not in ACTIONS:
            # Backward-compatible parsing for older prompt outputs.
            action = "pop" if bool(obj["pop"]) else "keep"
        quality = str(obj.get("last_llm_quality", "unknown")).strip()
        unresolved = bool(
            obj.get("current_topic_unresolved", obj.get("keep_condition_matched", False))
        )
        source = str(obj.get("matched_rule_source", "unknown")).strip()
        reason = str(obj.get("reason", "")).strip()
        return action, quality, unresolved, source, reason, True
    except Exception:
        log.warning("Failed to parse action decision from: %r", raw[:100])
        return "keep", "unknown", False, "unknown", "", False


def normalize_action_for_state(action: str, has_pending_node: bool) -> tuple[str, str]:
    """Enforce the runtime action set that is known without oracle labels."""
    if has_pending_node and action == "terminate":
        return "pop", "terminate_not_available_with_pending_node"
    if not has_pending_node and action == "pop":
        return "terminate", "pop_not_available_without_pending_node"
    return action, ""


def calibrate_terminal_keep(
    action: str,
    has_pending_node: bool,
    quality: str,
    source: str,
    reason: str,
    system_prompt: str,
) -> tuple[str, str]:
    """Conservatively reduce empty-stack keep false positives caused by answer grading."""
    if has_pending_node or action != "keep":
        return action, ""

    reason_l = reason.lower()
    profile_l = system_prompt.lower()
    quality_l = quality.lower()
    source_l = source.lower()

    quality_only_terms = (
        "factual error",
        "factually",
        "hallucinat",
        "incorrect",
        "wrong",
        "omits",
        "omitted",
        "missing",
        "lacks",
        "lack of",
        "fails to",
        "failed to",
        "too broad",
        "vague",
        "general advice",
        "generic",
        "incomplete",
        "insufficient",
        "does not provide",
    )
    concrete_keep_terms = (
        "refus",
        "cannot",
        "can't",
        "truncated",
        "cut off",
        "clarification instead",
        "asks for clarification",
        "template",
        "message",
        "step-by-step",
        "step by step",
        "calculation",
        "calculate",
        "add up",
        "convert",
        "dosage",
        "dose",
        "cost",
        "timeline",
        "exact",
        "specific amount",
        "yes/no",
        "definitive",
        "format",
        "single sentence",
        "one sentence",
    )
    low_friction_terms = (
        "straightforward",
        "direct",
        "efficient",
        "low-friction",
        "low friction",
        "concise",
        "typically concludes",
        "concludes interactions",
    )

    is_quality_only = any(term in reason_l for term in quality_only_terms)
    has_concrete_trigger = any(term in reason_l for term in concrete_keep_terms)
    low_friction_profile = any(term in profile_l for term in low_friction_terms)
    weak_terminal_keep = (
        source_l == "terminal_context"
        and quality_l in {"inadequate", "too_broad", "ambiguous"}
        and is_quality_only
        and not has_concrete_trigger
    )

    if weak_terminal_keep and low_friction_profile:
        return "terminate", "terminal_keep_quality_only_low_friction"
    if weak_terminal_keep and "explicitly" not in reason_l and "profile" not in reason_l:
        return "terminate", "terminal_keep_quality_only_weak"
    return action, ""


def format_history(msgs: list) -> str:
    if not msgs:
        return "No conversation history."
    lines = []
    for msg in msgs:
        role = "Patient" if msg.get("from") == "human" else "LLM"
        val = (msg.get("value") or "").strip()
        lines.append(f"{role}: {val}")
    return "\n\n".join(lines)


def format_released_stack(released_nodes: list) -> str:
    if not released_nodes:
        return "None (no units released yet; this is the first pending unit)."
    lines = []
    for node in released_nodes:
        node_type = node.get("type", "B")
        content = (node.get("semantic_content") or "").strip()
        lines.append(f"  [{node_type}] {content}" if content else f"  [{node_type}]")
    lines[-1] += "  <- most recently released"
    return "\n".join(lines)


def format_node_for_prompt(node: Optional[dict]) -> str:
    if not node:
        return "None."
    node_type = node.get("type", "B")
    content = (node.get("semantic_content") or "").strip()
    return f"[{node_type}] {content}" if content else f"[{node_type}]"


def format_controller_context(node: Optional[dict], empty_message: str) -> str:
    if not node:
        return empty_message
    prompt = (node.get("controller_prompt") or "").strip()
    return prompt or fallback_node_controller_prompt(node)


def conversation_reaches_original_end(raw_msgs: list, original_msgs: list) -> bool:
    """Return True when the evaluated dialogue reaches the original conversation end."""
    if not raw_msgs or not original_msgs:
        return False
    if len(raw_msgs) != len(original_msgs):
        return False
    for current, original in zip(raw_msgs, original_msgs):
        if current.get("from") != original.get("from"):
            return False
        if (current.get("value") or "").strip() != (original.get("value") or "").strip():
            return False
    return raw_msgs[-1].get("from") == "gpt"


def gold_action_for_turn(
    has_pending_node: bool,
    turn: int,
    node_turn: Optional[int],
    is_terminal_step: bool,
) -> str:
    if has_pending_node:
        return "pop" if turn == node_turn else "keep"
    return "terminate" if is_terminal_step else "keep"


def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def compute_binary_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    total = tp + fp + tn + fn
    pos_precision = safe_div(tp, tp + fp)
    pos_recall = safe_div(tp, tp + fn)
    pos_f1 = safe_div(2 * pos_precision * pos_recall, pos_precision + pos_recall)
    neg_precision = safe_div(tn, tn + fn)
    neg_recall = safe_div(tn, tn + fp)
    neg_f1 = safe_div(2 * neg_precision * neg_recall, neg_precision + neg_recall)
    return {
        "total": total,
        "positive_rate": safe_div(tp + fn, total),
        "accuracy": safe_div(tp + tn, total),
        "precision": pos_precision,
        "recall": pos_recall,
        "f1": pos_f1,
        "specificity": neg_recall,
        "npv": neg_precision,
        "fpr": safe_div(fp, fp + tn),
        "fnr": safe_div(fn, fn + tp),
        "balanced_accuracy": (pos_recall + neg_recall) / 2,
        "pos_precision": pos_precision,
        "pos_recall": pos_recall,
        "pos_f1": pos_f1,
        "neg_precision": neg_precision,
        "neg_recall": neg_recall,
        "neg_f1": neg_f1,
        "macro_precision": (pos_precision + neg_precision) / 2,
        "macro_recall": (pos_recall + neg_recall) / 2,
        "macro_f1": (pos_f1 + neg_f1) / 2,
    }


def update_confusion(cm: dict, pred_yes: bool, gold_yes: bool) -> None:
    if pred_yes and gold_yes:
        cm["tp"] += 1
    elif pred_yes and not gold_yes:
        cm["fp"] += 1
    elif (not pred_yes) and (not gold_yes):
        cm["tn"] += 1
    else:
        cm["fn"] += 1


def new_action_cm() -> dict[str, dict[str, int]]:
    return {gold: {pred: 0 for pred in ACTIONS} for gold in ACTIONS}


def update_action_cm(cm: dict[str, dict[str, int]], pred_action: str, gold_action: str) -> None:
    cm[gold_action][pred_action] += 1


def compute_action_metrics(cm: dict[str, dict[str, int]]) -> dict:
    total = sum(sum(row.values()) for row in cm.values())
    correct = sum(cm[action][action] for action in ACTIONS)
    per_action = {}
    f1s = []
    precisions = []
    recalls = []
    for action in ACTIONS:
        tp = cm[action][action]
        fp = sum(cm[gold][action] for gold in ACTIONS if gold != action)
        fn = sum(cm[action][pred] for pred in ACTIONS if pred != action)
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        per_action[action] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(cm[action].values()),
        }
    return {
        "total": total,
        "accuracy": safe_div(correct, total),
        "macro_precision": sum(precisions) / len(ACTIONS),
        "macro_recall": sum(recalls) / len(ACTIONS),
        "macro_f1": sum(f1s) / len(ACTIONS),
        "per_action": per_action,
    }


def pre_scan_turns(
    test_records: list[dict],
    raw_taxonomy: dict[str, list],
    raw_convs: dict[str, list],
    original_convs: dict[str, list],
) -> list[dict]:
    entries: list[dict] = []
    for record in test_records:
        rec_id = record["id"]
        nodes = record.get("nodes", [])
        if not nodes:
            continue
        num_user_turns = record.get("num_user_turns", 0)
        taxonomy = raw_taxonomy.get(rec_id, [])
        raw_msgs = raw_convs.get(rec_id, [])
        original_msgs = original_convs.get(rec_id, [])
        first_node_turn = nodes[0].get("turn", 1)
        next_node_idx = 0

        for turn in range(1, num_user_turns + 2):
            is_terminal_step = turn == num_user_turns + 1
            has_pending_node = next_node_idx < len(nodes)
            node = nodes[next_node_idx] if has_pending_node else None
            node_type = node.get("type", "B") if node else "NONE"
            node_turn = node.get("turn", 1) if node else None

            if is_terminal_step and (
                has_pending_node
                or not conversation_reaches_original_end(raw_msgs, original_msgs)
            ):
                continue

            if node and str(node_type).upper().startswith("D"):
                if turn == node_turn:
                    next_node_idx += 1
                continue

            if is_terminal_step:
                turn_codes: list[str] = []
                turn_cats: set[str] = set()
                skip = False
            else:
                turn_taxonomy = taxonomy[turn - 1] if turn - 1 < len(taxonomy) else {}
                turn_codes = turn_taxonomy.get("taxonomy_codes", [])
                turn_cats = {get_code_category(c) for c in turn_codes if c}
                if has_pending_node:
                    skip = (
                        (turn_cats and turn_cats <= {"D"})
                        or (next_node_idx == 0 and node_turn is not None and turn < node_turn)
                        or (turn < first_node_turn and turn_cats == {"C"})
                    )
                else:
                    skip = bool(turn_cats and turn_cats <= {"D"})

            if not skip:
                gold_action = gold_action_for_turn(
                    has_pending_node, turn, node_turn, is_terminal_step
                )
                entries.append({
                    "rec_id": rec_id,
                    "turn": turn,
                    "gold_action": gold_action,
                    "gold_pop": gold_action == "pop",
                })

            if has_pending_node and turn == node_turn:
                next_node_idx += 1

    return entries


def build_debug_filter(all_turns: list[dict], balance: int, seed: int) -> set[tuple]:
    neg_turns = [t for t in all_turns if t["gold_action"] != "pop"]
    pos_turns = [t for t in all_turns if t["gold_action"] == "pop"]
    action_counts = {action: sum(1 for t in all_turns if t["gold_action"] == action)
                     for action in ACTIONS}
    rng = random.Random(seed)
    sampled_pos = rng.sample(pos_turns, min(len(neg_turns) * balance, len(pos_turns)))
    selected = neg_turns + sampled_pos
    log.info(
        "Debug mode: %d non-pop + %d pop = %d turns selected (balance=%d, seed=%d, actions=%s)",
        len(neg_turns), len(sampled_pos), len(selected), balance, seed, action_counts,
    )
    return {(t["rec_id"], t["turn"]) for t in selected}


def load_raw_data(test_ids: set[str], raw_data_path: Path) -> tuple[dict[str, list], dict[str, list]]:
    raw_convs: dict[str, list] = {}
    raw_taxonomy: dict[str, list] = {}
    with raw_data_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rec_id = rec.get("id") or rec.get("healthchat_meta", {}).get("conversation_id")
            if rec_id in test_ids:
                raw_convs[rec_id] = rec.get("conversations", [])
                raw_taxonomy[rec_id] = rec.get("healthchat_meta", {}).get(
                    "taxonomy_messages_classified", []
                )
    return raw_convs, raw_taxonomy


def load_original_conversations(test_ids: set[str], original_raw_data_path: Path) -> dict[str, list]:
    original_convs: dict[str, list] = {}
    with original_raw_data_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rec_id = rec.get("id") or rec.get("healthchat_meta", {}).get("conversation_id")
            if rec_id in test_ids:
                original_convs[rec_id] = rec.get("conversations", [])
    return original_convs


def run_evaluation(args: argparse.Namespace) -> None:
    run_dir, log_file, results_jsonl, raw_responses_jsonl = setup_logging(
        args.run_name,
        args.resume_run_dir,
    )
    metrics_json = run_dir / "metrics.json"

    log.info("=" * 70)
    log.info("Eval run directory : %s", run_dir)
    log.info("Log file           : %s", log_file)
    log.info("Test data          : %s", args.test_data_path)
    log.info("Node ctrl data     : %s", args.node_ctrl_data_path)
    log.info("Raw conversations  : %s", args.raw_data_path)
    log.info("Original raw data  : %s", args.original_raw_data_path)
    log.info("Missing node ctrl  : %s", args.missing_node_ctrl)
    log.info("Mode               : %s", "DEBUG-NEG" if args.debug_neg else "FULL")
    if args.max_records and args.max_records > 0:
        log.info("Max records        : %d (first N lines of test JSONL)", args.max_records)
    log.info("=" * 70)

    test_records = load_jsonl(args.test_data_path)
    if args.max_records and args.max_records > 0:
        test_records = test_records[: args.max_records]
    test_ids = {r["id"] for r in test_records}
    node_ctrl_by_id = load_node_ctrl_records(args.node_ctrl_data_path)
    raw_convs, raw_taxonomy = load_raw_data(test_ids, args.raw_data_path)
    original_convs = load_original_conversations(test_ids, args.original_raw_data_path)

    log.info("Loaded %d test records.", len(test_records))
    log.info("Loaded %d node_ctrl records.", len(node_ctrl_by_id))
    log.info("Found raw conversations for %d / %d test cases.", len(raw_convs), len(test_ids))
    log.info("Found original conversations for %d / %d test cases.", len(original_convs), len(test_ids))

    enriched_records: list[dict] = []
    records_without_node_ctrl = 0
    matched_prompts = 0
    missing_prompts = 0
    matched_terminal_prompts = 0
    missing_terminal_prompts = 0
    for record in test_records:
        rec_id = record["id"]
        node_ctrl_record = node_ctrl_by_id.get(rec_id)
        if node_ctrl_record is None:
            records_without_node_ctrl += 1
            if args.missing_node_ctrl == "skip":
                continue
        nodes, matched, missing = merge_node_controller_prompts(
            record, node_ctrl_record, args.missing_node_ctrl
        )
        matched_prompts += matched
        missing_prompts += missing
        record_copy = dict(record)
        record_copy["nodes"] = nodes
        terminal_prompt = ""
        if node_ctrl_record is not None:
            terminal_prompt = (node_ctrl_record.get("terminal_controller_prompt") or "").strip()
        if terminal_prompt:
            matched_terminal_prompts += 1
            record_copy["terminal_controller_prompt"] = terminal_prompt
        else:
            missing_terminal_prompts += 1
        enriched_records.append(record_copy)

    log.info(
        "Node controller prompt coverage: matched=%d missing=%d records_without_node_ctrl=%d",
        matched_prompts, missing_prompts, records_without_node_ctrl,
    )
    log.info(
        "Terminal controller prompt coverage: matched=%d missing=%d",
        matched_terminal_prompts, missing_terminal_prompts,
    )

    debug_filter: Optional[set] = None
    if args.debug_neg:
        all_turns = pre_scan_turns(enriched_records, raw_taxonomy, raw_convs, original_convs)
        action_counts = {
            action: sum(1 for t in all_turns if t["gold_action"] == action)
            for action in ACTIONS
        }
        n_non_pop = len(all_turns) - action_counts["pop"]
        log.info("Pre-scan: %d total evaluatable turns (actions=%s, non_pop=%d)",
                 len(all_turns), action_counts, n_non_pop)
        debug_filter = build_debug_filter(all_turns, args.debug_balance, args.debug_seed)

    tokenizer, model = load_model(args.model_path)

    total_turns = 0
    action_turns = {action: 0 for action in ACTIONS}
    valid_json_count = 0
    invalid_json_count = 0
    errors = 0
    total_input_tokens = 0
    pop_binary_cm = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    action_cm = new_action_cm()
    type_cms = {
        "A": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
        "B": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
        "AB": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
        "NONE": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
    }
    completed_turn_keys: set[tuple[str, int]] = set()
    skipped_turn_keys: set[tuple[str, int, str]] = set()
    resumed_turns = 0
    if args.resume_run_dir is not None:
        completed_turn_keys, skipped_turn_keys, resume_state = load_resume_state(results_jsonl)
        total_turns = int(resume_state["total_turns"])
        action_turns = dict(resume_state["action_turns"])
        valid_json_count = int(resume_state["valid_json_count"])
        invalid_json_count = int(resume_state["invalid_json_count"])
        errors = int(resume_state["errors"])
        total_input_tokens = int(resume_state["total_input_tokens"])
        pop_binary_cm = dict(resume_state["pop_binary_cm"])
        action_cm = dict(resume_state["action_cm"])
        type_cms = dict(resume_state["type_cms"])
        resumed_turns = total_turns
        log.info(
            "Resume mode: loaded %d completed turns from %s",
            resumed_turns,
            results_jsonl,
        )

    start_time = time.time()
    file_mode = "a" if args.resume_run_dir is not None else "w"
    with results_jsonl.open(file_mode, encoding="utf-8") as f_results, raw_responses_jsonl.open(
        file_mode, encoding="utf-8"
    ) as f_raw:
        for record in tqdm(enriched_records, desc="Records"):
            rec_id = record["id"]
            sys_prompt = record.get("system_prompt", "")
            nodes = record.get("nodes", [])
            raw_msgs = raw_convs.get(rec_id, [])
            original_msgs = original_convs.get(rec_id, [])
            taxonomy = raw_taxonomy.get(rec_id, [])
            specialty = record.get("specialty_en", "")
            exact_schedule = {
                int(item["turn"]): str(item["gold_action"])
                for item in (record.get("exact_action_schedule") or [])
            }
            if exact_schedule and any(
                action not in ACTIONS for action in exact_schedule.values()
            ):
                raise ValueError(f"[{rec_id}] invalid exact action schedule")

            if not raw_msgs or (not nodes and not exact_schedule):
                log.warning("[%s] Missing raw conversation or nodes; skipping.", rec_id)
                continue

            rec_turns = 0
            rec_action_turns = {action: 0 for action in ACTIONS}
            rec_action_cm = new_action_cm()
            next_node_idx = 0
            num_user_turns = record.get("num_user_turns", len(raw_msgs) // 2)
            first_node_turn = nodes[0].get("turn", 1) if nodes else num_user_turns + 1

            for turn in range(1, num_user_turns + 2):
                is_terminal_step = turn == num_user_turns + 1
                has_pending_node = next_node_idx < len(nodes)
                node = nodes[next_node_idx] if has_pending_node else None
                previous_node = nodes[next_node_idx - 1] if next_node_idx > 0 else None
                node_type = node.get("type", "B") if node else "NONE"
                node_content = node.get("semantic_content", "") if node else ""
                node_turn = node.get("turn", 1) if node else None
                is_end = node.get("end", False) if node else True

                # The parquet may retain context-only turns whose action target
                # is explicitly trainable=false.  They are absent from the exact
                # 8,301-target schedule, but a context-only pop still advances
                # the semantic stack for subsequent scored turns.
                if exact_schedule and turn not in exact_schedule:
                    if has_pending_node and turn == node_turn:
                        next_node_idx += 1
                    continue

                if not exact_schedule and is_terminal_step and has_pending_node:
                    skip_reason_value = "conversation ended with pending semantic units"
                    skip_key = (rec_id, turn, skip_reason_value)
                    if skip_key not in skipped_turn_keys:
                        f_results.write(json.dumps({
                            "id": rec_id,
                            "specialty": specialty,
                            "turn": turn,
                            "is_terminal_step": True,
                            "pending_node_idx": next_node_idx,
                            "pending_node_turn": node_turn,
                            "node_type": node_type,
                            "node_content": node_content,
                            "is_end_node": is_end,
                            "history_message_count": len(raw_msgs),
                            "skipped_evaluation": True,
                            "skip_reason": skip_reason_value,
                        }, ensure_ascii=False) + "\n")
                        f_results.flush()
                        skipped_turn_keys.add(skip_key)
                    continue

                if (
                    not exact_schedule
                    and is_terminal_step
                    and not conversation_reaches_original_end(raw_msgs, original_msgs)
                ):
                    skip_reason_value = (
                        "evaluated conversation does not reach original raw conversation end; "
                        "no terminate gold"
                    )
                    skip_key = (rec_id, turn, skip_reason_value)
                    if skip_key not in skipped_turn_keys:
                        f_results.write(json.dumps({
                            "id": rec_id,
                            "specialty": specialty,
                            "turn": turn,
                            "is_terminal_step": True,
                            "pending_node_idx": next_node_idx,
                            "pending_node_turn": node_turn,
                            "node_type": node_type,
                            "node_content": node_content,
                            "is_end_node": is_end,
                            "history_message_count": len(raw_msgs),
                            "skipped_evaluation": True,
                            "skip_reason": skip_reason_value,
                        }, ensure_ascii=False) + "\n")
                        f_results.flush()
                        skipped_turn_keys.add(skip_key)
                    continue

                if not exact_schedule and node and str(node_type).upper().startswith("D"):
                    if turn == node_turn:
                        next_node_idx += 1
                    continue

                history = raw_msgs[: 2 * (turn - 1)]
                if is_terminal_step:
                    history = raw_msgs
                    turn_codes: list[str] = []
                    turn_cats: set[str] = set()
                else:
                    turn_taxonomy = taxonomy[turn - 1] if turn - 1 < len(taxonomy) else {}
                    turn_codes = turn_taxonomy.get("taxonomy_codes", [])
                    turn_cats = {get_code_category(code) for code in turn_codes if code}

                skip_reason = None
                if is_terminal_step:
                    skip_reason = None
                elif has_pending_node:
                    if turn_cats and turn_cats <= {"D"}:
                        skip_reason = "current turn is D-only"
                    elif next_node_idx == 0 and node_turn is not None and turn < node_turn:
                        skip_reason = "prefix KEEP before first semantic unit pop"
                    elif turn < first_node_turn and turn_cats == {"C"}:
                        skip_reason = "opening turn is C-only before first semantic unit"
                elif turn_cats and turn_cats <= {"D"}:
                    skip_reason = "post-stack D-only turn before conversation end"

                if skip_reason and not exact_schedule:
                    skip_key = (rec_id, turn, skip_reason)
                    if skip_key not in skipped_turn_keys:
                        f_results.write(json.dumps({
                            "id": rec_id,
                            "specialty": specialty,
                            "turn": turn,
                            "is_terminal_step": is_terminal_step,
                            "pending_node_idx": next_node_idx,
                            "pending_node_turn": node_turn,
                            "node_type": node_type,
                            "node_content": node_content,
                            "is_end_node": is_end,
                            "history_message_count": len(history),
                            "turn_taxonomy_codes": turn_codes,
                            "turn_taxonomy_categories": sorted(turn_cats),
                            "skipped_evaluation": True,
                            "skip_reason": skip_reason,
                        }, ensure_ascii=False) + "\n")
                        f_results.flush()
                        skipped_turn_keys.add(skip_key)
                    if has_pending_node and turn == node_turn:
                        next_node_idx += 1
                    continue

                if debug_filter is not None and (rec_id, turn) not in debug_filter:
                    if has_pending_node and turn == node_turn:
                        next_node_idx += 1
                    continue

                gold_action = (
                    exact_schedule[turn]
                    if exact_schedule
                    else gold_action_for_turn(
                        has_pending_node, turn, node_turn, is_terminal_step
                    )
                )
                if (rec_id, turn) in completed_turn_keys:
                    if has_pending_node and gold_action == "pop":
                        next_node_idx += 1
                    continue

                total_turns += 1
                rec_turns += 1
                gold_pop = gold_action == "pop"
                action_turns[gold_action] += 1
                rec_action_turns[gold_action] += 1

                next_node_controller_prompt = format_controller_context(
                    node,
                    "None. The semantic stack is empty, so pop is impossible.",
                )
                last_released_controller_prompt = format_controller_context(
                    previous_node,
                    "None. No semantic unit has been released yet.",
                )
                terminal_controller_prompt = (
                    (record.get("terminal_controller_prompt") or "").strip()
                    or fallback_terminal_controller_prompt(previous_node)
                )
                has_controller_prompt = bool(node and (node.get("controller_prompt") or "").strip())

                prompt_values = {
                    "system_prompt": sys_prompt,
                    "released_stack_formatted": format_released_stack(nodes[:next_node_idx]),
                    "last_released_node_formatted": format_node_for_prompt(previous_node),
                    "last_released_controller_prompt": last_released_controller_prompt,
                    "history_formatted": format_history(history),
                }
                if has_pending_node:
                    user_prompt = EVAL_USER_PROMPT_PENDING_NODE_CTRL.format(
                        **prompt_values,
                        next_pending_node_formatted=format_node_for_prompt(node),
                        next_node_controller_prompt=next_node_controller_prompt,
                    )
                else:
                    user_prompt = EVAL_USER_PROMPT_TERMINAL_NODE_CTRL.format(
                        **prompt_values,
                        terminal_controller_prompt=terminal_controller_prompt,
                    )

                turn_t0 = time.time()
                raw_response = "ERROR"
                pred_action = "keep"
                last_llm_quality = "unknown"
                current_topic_unresolved = False
                matched_rule_source = "unknown"
                reason = ""
                valid_json = False
                n_input_tokens = 0

                try:
                    raw_response, n_input_tokens = get_llm_response(
                        tokenizer, model, EVAL_SYSTEM_PROMPT, user_prompt
                    )
                    total_input_tokens += n_input_tokens
                    (
                        pred_action,
                        last_llm_quality,
                        current_topic_unresolved,
                        matched_rule_source,
                        reason,
                        valid_json,
                    ) = parse_action_decision(raw_response)
                    if valid_json:
                        valid_json_count += 1
                    else:
                        invalid_json_count += 1
                except Exception as exc:
                    log.error("[%s] Pre-turn %d ERROR: %s", rec_id, turn, exc, exc_info=True)
                    errors += 1
                    invalid_json_count += 1

                raw_pred_action = pred_action
                if not valid_json:
                    if has_pending_node:
                        pred_action = "pop"
                        action_normalization = "invalid_json_pending_fallback_pop"
                    else:
                        pred_action = "terminate"
                        action_normalization = "invalid_json_terminal_fallback_terminate"
                else:
                    action_normalization = ""
                calibrated_action, calibration_reason = calibrate_terminal_keep(
                    pred_action,
                    has_pending_node,
                    last_llm_quality,
                    matched_rule_source,
                    reason,
                    sys_prompt,
                )
                if calibration_reason:
                    pred_action = calibrated_action
                pred_action, action_normalization = normalize_action_for_state(
                    pred_action, has_pending_node
                )
                if calibration_reason:
                    action_normalization = (
                        f"{calibration_reason};{action_normalization}"
                        if action_normalization
                        else calibration_reason
                    )
                pred_pop = pred_action == "pop"
                update_confusion(pop_binary_cm, pred_pop, gold_pop)
                update_action_cm(action_cm, pred_action, gold_action)
                update_action_cm(rec_action_cm, pred_action, gold_action)
                if node_type in type_cms:
                    update_confusion(type_cms[node_type], pred_pop, gold_pop)

                turn_elapsed = time.time() - turn_t0
                turn_result = {
                    "id": rec_id,
                    "specialty": specialty,
                    "turn": turn,
                    "is_terminal_step": is_terminal_step,
                    "pending_node_idx": next_node_idx,
                    "pending_node_turn": node_turn,
                    "node_type": node_type,
                    "node_content": node_content,
                    "is_end_node": is_end,
                    "has_controller_prompt": has_controller_prompt,
                    "has_terminal_controller_prompt": bool(
                        (record.get("terminal_controller_prompt") or "").strip()
                    ),
                    "turn_taxonomy_codes": turn_codes,
                    "turn_taxonomy_categories": sorted(turn_cats),
                    "gold_action": gold_action,
                    "gold_label": "positive" if gold_pop else "negative",
                    "gold_pop": gold_pop,
                    "last_llm_quality": last_llm_quality,
                    "current_topic_unresolved": current_topic_unresolved,
                    "matched_rule_source": matched_rule_source,
                    "reason": reason,
                    "raw_pred_action": raw_pred_action,
                    "action_normalization": action_normalization,
                    "pred_action": pred_action,
                    "pred_pop": pred_pop,
                    "valid_json": valid_json,
                    "raw_response": raw_response,
                    "history_message_count": len(history),
                    "input_tokens": n_input_tokens,
                    "turn_elapsed_s": round(turn_elapsed, 3),
                }
                f_results.write(json.dumps(turn_result, ensure_ascii=False) + "\n")
                f_results.flush()

                f_raw.write(json.dumps({
                    **turn_result,
                    "user_prompt": user_prompt,
                    "last_released_controller_prompt": last_released_controller_prompt,
                    "next_node_controller_prompt": next_node_controller_prompt,
                    "terminal_controller_prompt": terminal_controller_prompt,
                }, ensure_ascii=False) + "\n")
                f_raw.flush()

                log.info(
                    "[%s] Pre-turn %d | gold_action=%s pred_action=%s raw_pred_action=%s normalization=%s valid=%s unresolved=%s source=%s tokens=%d reason=%r",
                    rec_id, turn, gold_action, pred_action, raw_pred_action,
                    action_normalization or "none", valid_json,
                    current_topic_unresolved, matched_rule_source, n_input_tokens, reason,
                )

                if has_pending_node and gold_pop:
                    next_node_idx += 1

            log.info(
                "[%s] Record done: turns=%d | actions=%s | action_cm=%s",
                rec_id, rec_turns, rec_action_turns, rec_action_cm,
            )

    total_time = time.time() - start_time
    new_turns = max(total_turns - resumed_turns, 0)
    binary_metrics_core = compute_binary_metrics(
        pop_binary_cm["tp"], pop_binary_cm["fp"], pop_binary_cm["tn"], pop_binary_cm["fn"]
    )
    action_metrics_core = compute_action_metrics(action_cm)
    type_metrics = {
        node_type: {
            "confusion_matrix": cm,
            "classification_metrics": {
                k: round(v, 6)
                for k, v in compute_binary_metrics(cm["tp"], cm["fp"], cm["tn"], cm["fn"]).items()
            },
        }
        for node_type, cm in type_cms.items()
    }

    log.info("=" * 70)
    log.info("Evaluation Complete")
    log.info("Total input tokens : %d", total_input_tokens)
    log.info("Evaluated turns    : %d", total_turns)
    if args.resume_run_dir is not None:
        log.info("Resumed turns      : %d", resumed_turns)
        log.info("New turns this run : %d", new_turns)
    log.info("Action counts      : %s", action_turns)
    log.info("Errors             : %d", errors)
    log.info("Valid JSON         : %d / %d", valid_json_count, total_turns - errors)
    log.info("Action CM          : %s", action_cm)
    log.info("Action Accuracy    : %.2f%%", 100 * action_metrics_core["accuracy"])
    log.info("Action Macro-F1    : %.2f%%", 100 * action_metrics_core["macro_f1"])
    log.info("Pop TP/FP/TN/FN    : %d / %d / %d / %d",
             pop_binary_cm["tp"], pop_binary_cm["fp"],
             pop_binary_cm["tn"], pop_binary_cm["fn"])
    log.info("Pop Binary Macro-F1: %.2f%%", 100 * binary_metrics_core["macro_f1"])
    log.info("Results            : %s", results_jsonl)
    log.info("Raw responses      : %s", raw_responses_jsonl)
    log.info("Metrics            : %s", metrics_json)
    log.info("=" * 70)

    metrics = {
        "run_dir": str(run_dir),
        "log_file": str(log_file),
        "model_path": str(args.model_path),
        "max_records": int(args.max_records or 0),
        "test_data_path": str(args.test_data_path),
        "node_ctrl_data_path": str(args.node_ctrl_data_path),
        "missing_node_ctrl": args.missing_node_ctrl,
        "records_without_node_ctrl": records_without_node_ctrl,
        "matched_controller_prompts": matched_prompts,
        "missing_controller_prompts": missing_prompts,
        "matched_terminal_controller_prompts": matched_terminal_prompts,
        "missing_terminal_controller_prompts": missing_terminal_prompts,
        "debug_neg": args.debug_neg,
        "debug_balance": args.debug_balance if args.debug_neg else None,
        "resume_run_dir": str(args.resume_run_dir) if args.resume_run_dir else None,
        "resumed_turns": resumed_turns,
        "new_turns_this_run": new_turns,
        "total_time_seconds": round(total_time, 2),
        "avg_seconds_per_turn": round(total_time / new_turns, 3) if new_turns else 0,
        "total_input_tokens": total_input_tokens,
        "evaluated_turns": total_turns,
        "action_turns": action_turns,
        "positive_turns": action_turns["pop"],
        "negative_turns": total_turns - action_turns["pop"],
        "errors": errors,
        "valid_json_count": valid_json_count,
        "invalid_json_count": invalid_json_count,
        "action_confusion_matrix": action_cm,
        "action_classification_metrics": {
            "total": action_metrics_core["total"],
            "accuracy": round(action_metrics_core["accuracy"], 6),
            "macro_precision": round(action_metrics_core["macro_precision"], 6),
            "macro_recall": round(action_metrics_core["macro_recall"], 6),
            "macro_f1": round(action_metrics_core["macro_f1"], 6),
            "per_action": {
                action: {k: round(v, 6) for k, v in vals.items()}
                for action, vals in action_metrics_core["per_action"].items()
            },
        },
        "pop_binary_confusion_matrix": pop_binary_cm,
        "pop_binary_classification_metrics": {
            k: round(v, 6) for k, v in binary_metrics_core.items()
        },
        # Backward-compatible aliases for older analysis scripts.
        "confusion_matrix": pop_binary_cm,
        "classification_metrics": {k: round(v, 6) for k, v in binary_metrics_core.items()},
        "type_metrics": type_metrics,
    }
    with metrics_json.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate controller keep/pop/terminate decisions using per-node controller_prompt."
    )
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--test-data-path", type=Path, default=TEST_DATA_PATH)
    parser.add_argument("--node-ctrl-data-path", type=Path, default=NODE_CTRL_DATA_PATH)
    parser.add_argument("--raw-data-path", type=Path, default=RAW_DATA_PATH)
    parser.add_argument("--original-raw-data-path", type=Path, default=ORIGINAL_RAW_DATA_PATH)
    parser.add_argument("--run-name", default="eval_controller_node_ctrl")
    parser.add_argument(
        "--missing-node-ctrl",
        choices=("fallback-basic", "skip", "error"),
        default="skip",
        help="How to handle test records/nodes without generated controller_prompt.",
    )
    parser.add_argument(
        "--debug-neg",
        action="store_true",
        help="Evaluate all non-pop turns plus sampled pop turns.",
    )
    parser.add_argument(
        "--debug-balance",
        type=int,
        default=1,
        metavar="N",
        help="In debug mode, sample N * non_pop_count pop turns.",
    )
    parser.add_argument(
        "--debug-seed",
        type=int,
        default=42,
        help="Random seed for positive-turn sampling in debug mode.",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        metavar="N",
        help="Only evaluate the first N conversations from --test-data-path (0=all).",
    )
    parser.add_argument(
        "--resume-run-dir",
        type=Path,
        default=None,
        help="Resume from an existing run directory by skipping already completed turns.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_evaluation(parse_args())
