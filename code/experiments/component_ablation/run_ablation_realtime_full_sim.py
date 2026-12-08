#!/usr/bin/env python3
"""Component ablations of PatientLM on the HealthBench DCS protocol.

Thin wrapper around code/evaluation/scripts/run_patientlm_realtime_controller_openai_assistant_full_sim.py
(the script that produces PatientLM's dynamic trajectories). Each ablation swaps
exactly one component by patching that module; everything else (cases, prompts,
GPT-5.4 assistant, 15-turn limit, retry/acceptance rules, output schema, resume
logic) is inherited unchanged.

--ablation rule_controller          ("One item per turn")
    Replace the Qwen3.6-27B controller with a fixed rule: pop the next pending
    item every turn and terminate once all items are released (no keep). The
    controller model is not loaded. Patient model: trained PatientLM.
    -> isolates the dynamic controller.

--ablation prompted_patient         ("Prompted generator")
    Keep the plan and the Qwen3.6-27B controller, but replace the trained
    PatientLM with the untrained, prompted backbone (Qwen3.5-9B). The
    turn-level disclosure state (action, released item, item context) is given
    in natural language. Pass --patientlm-model Qwen/Qwen3.5-9B.
    -> isolates state-conditioned patient-model training.

All other arguments are forwarded to the base script. Run from the repository root.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

EVAL_SCRIPT_DIR = Path(__file__).resolve().parents[2] / "evaluation" / "scripts"
sys.path.insert(0, str(EVAL_SCRIPT_DIR))

import run_full_sim_completion_eval as FS  # noqa: E402
import run_patientlm_realtime_controller_openai_assistant_full_sim as base  # noqa: E402

RT = base.RT


# --------------------------------------------------------------------------
# rule_controller
# --------------------------------------------------------------------------
def patch_rule_controller() -> None:
    orig_load = RT.load_model_on_devices

    def load_skip_controller(model_path, model_kind, *a, **k):
        if model_kind == "qwen36_27b":
            print("[ablation] rule_controller: controller model not loaded", flush=True)
            return None, None
        return orig_load(model_path, model_kind, *a, **k)

    def rule_raw(tokenizer, model, user_prompt, max_new_tokens):
        return "rule:pop_next_else_terminate", 0, 0.0

    def rule_parse(raw, has_pending, system_prompt):
        return {
            "action": "pop" if has_pending else "terminate",
            "raw_pred_action": None,
            "last_llm_quality": None,
            "current_topic_unresolved": None,
            "matched_rule_source": "rule_controller",
            "reason": "fixed rule: pop the next pending item, terminate when none is pending",
            "valid_json": True,
            "normalization": "rule_controller",
        }

    RT.load_model_on_devices = load_skip_controller
    RT.generate_controller_raw = rule_raw
    RT.parse_controller_response = rule_parse


# --------------------------------------------------------------------------
# prompted_patient
# --------------------------------------------------------------------------
#
# Role-flipped layout (standard for prompting a chat model as a user simulator):
#   system    = role + the SAME patient profile PatientLM receives (row["system_prompt"])
#   user      = the AI assistant's replies (+ a private director note on the latest one)
#   assistant = the simulated patient's own messages  -> the model continues as the patient
# The director note carries PatientLM's turn-level state (item context c_j, action,
# released item, pending stack) in plain language; only the latest note is shown and
# earlier released items are summarised in it.
ROLE_PROMPT = (
    "You are role-playing a person who is talking to an AI medical assistant. Stay in "
    "this role for the whole conversation. Your persona, situation and way of speaking "
    "are described below.\n\n"
)
OUTPUT_RULES = (
    "\n\nHow to write each message:\n"
    "- Write only your next message to the assistant, in the first person, as this person "
    "would actually type it.\n"
    "- Keep it short (at most about 45 words).\n"
    "- Each assistant message may end with a private note in square brackets that only you "
    "can see. Follow it, but never mention or quote the note, and do not copy its wording.\n"
    "- Do not act as the assistant, do not give medical advice, and do not explain your reasoning."
)
NOTE_POP = "For this message: bring up the following naturally, in your own words:\n{item}"
NOTE_KEEP_PENDING = (
    "For this message: do not bring up anything new yet. React to the assistant's last "
    "reply, for example ask a follow-up, ask for clarification, or point out what it did "
    "not answer."
)
NOTE_KEEP_TERMINAL = (
    "For this message: you have already raised everything you wanted to. Do not bring up "
    "anything new; follow up on whatever in the assistant's last reply is still unclear or "
    "unresolved for you."
)
SHOW_PENDING = True  # PatientLM sees the pending stack; set False to hide future items


def _situation(context: str) -> str:
    """Keep the situation description of c_j; drop its controller-facing keep/pop rules."""
    text = context.strip()
    if "Decision rules:" in text:
        text = text.split("Decision rules:", 1)[0]
    if text.startswith("Situation:"):
        text = text[len("Situation:"):]
    return text.strip()


def director_note(spec, scheduled_turns, turn_index) -> str:
    raised = [
        str(t.get("node_content"))
        for t in scheduled_turns[:turn_index]
        if t.get("action") == "pop" and t.get("node_content")
    ]
    stack = [str(x) for x in (spec.get("stack_before") or [])]
    is_pop = spec.get("action") == "pop" and spec.get("node_content")
    later = stack[1:] if is_pop else stack

    lines = ["[Private note - the assistant cannot see this]"]
    situation = _situation(str(spec.get("controller_prompt") or ""))
    if situation:
        lines.append(f"Situation: {situation}")
    lines.append(
        "Already raised: " + ("; ".join(raised) if raised else "nothing yet (this is your first message).")
    )
    if SHOW_PENDING and later:
        lines.append("You will raise these later; do NOT mention them now: " + "; ".join(later))
    if is_pop:
        lines.append(NOTE_POP.format(item=spec["node_content"]))
    elif stack:
        lines.append(NOTE_KEEP_PENDING)
    else:
        lines.append(NOTE_KEEP_TERMINAL)
    return "\n".join(lines) + "]"


def prompted_patient_messages(row, scheduled_turns, generated_turns, turn_index):
    spec = scheduled_turns[turn_index]
    messages = [{"role": "system", "content": ROLE_PROMPT + str(row["system_prompt"]).strip() + OUTPUT_RULES}]
    note = director_note(spec, scheduled_turns, turn_index)
    if turn_index == 0:
        messages.append({"role": "user", "content": "(The conversation has not started yet.)\n\n" + note})
        return messages
    for i, prev in enumerate(generated_turns[:turn_index]):
        opener = (
            "(The conversation has not started yet.)" if i == 0
            else (generated_turns[i - 1].get("assistant") or {}).get("text") or ""
        )
        messages.append({"role": "user", "content": opener})
        messages.append({"role": "assistant", "content": prev["user"]["text"]})
    last_reply = (generated_turns[turn_index - 1].get("assistant") or {}).get("text") or ""
    messages.append({"role": "user", "content": last_reply + "\n\n" + note})
    return messages


def prompted_patient_prompt(row, scheduled_turns, generated_turns, turn_index):
    messages = prompted_patient_messages(row, scheduled_turns, generated_turns, turn_index)
    return FS.manual_chat_prompt(messages, next_role="assistant") + "<think>\n\n</think>\n\n"


def baseline_sampling_once(model, tokenizer, prompt, max_new_tokens):
    """Decoding of the prompted baselines (temperature 0.7, top-p 0.8, top-k 20)
    instead of PatientLM's (temperature 1.0, top-p 0.8)."""
    import torch

    input_ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=False)
    if input_ids.shape[1] > 4096:
        input_ids = input_ids[:, -4096:]
    input_ids = input_ids.to(next(model.parameters()).device)
    prompt_len = input_ids.shape[1]
    eos = [tokenizer.eos_token_id]
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos.append(im_end)
    start = time.time()
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos,
            pad_token_id=tokenizer.pad_token_id,
        )[0]
    latency = time.time() - start
    raw = tokenizer.decode(output[prompt_len:], skip_special_tokens=False)
    if "</think>" in raw:
        raw = raw[raw.rfind("</think>") + len("</think>"):]
    text, ended = FS.clean_patientlm_text(raw)
    return text, ended, prompt_len, latency


def patch_prompted_patient() -> None:
    base.build_patientlm_prompt = prompted_patient_prompt
    FS.generate_patientlm_once = baseline_sampling_once  # used by FS.generate_patientlm_turn


# --------------------------------------------------------------------------
def tag_outputs(ablation: str) -> None:
    orig_append = base.append_jsonl
    controller_mode = "rule" if ablation == "rule_controller" else "realtime"

    def append_tagged(path, row):
        if "turns" in row and "stop_reason" in row:
            row = {**row, "ablation": ablation, "controller_mode": controller_mode}
        orig_append(path, row)

    base.append_jsonl = append_tagged


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--ablation", choices=["rule_controller", "prompted_patient"], required=True
    )
    own, rest = parser.parse_known_args()
    if own.ablation == "rule_controller":
        patch_rule_controller()
    elif "--summarize-only" not in rest:
        if "--patientlm-queue-dir" in rest:
            raise SystemExit(f"{own.ablation} must load the patient model locally (no --patientlm-queue-dir)")
        if "--patientlm-model" not in rest:
            raise SystemExit(f"{own.ablation} requires --patientlm-model <Qwen3.5-9B>")
        patch_prompted_patient()
    tag_outputs(own.ablation)
    sys.argv = [sys.argv[0], *rest]
    base.main()


if __name__ == "__main__":
    main()
