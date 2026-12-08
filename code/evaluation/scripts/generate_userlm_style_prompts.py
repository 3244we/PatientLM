#!/usr/bin/env python3
"""Generate paper-style UserLM/Base system prompts for sampled PatientLM data."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

DEFAULT_SAMPLE = (
    "./data/evaluation/"
    "sample_test.jsonl"
)
DEFAULT_OUTPUT = (
    "./data/evaluation/"
    "userlm_style_prompts_test.jsonl"
)
DEFAULT_QWEN = (
    "Qwen/Qwen3.5-27B"
)
DEFAULT_QWEN36 = (
    "Qwen/Qwen3.6-27B"
)
SKIP_FIRST_TASKS = {"FR", "CR", "AR", "SA", "SC", "CM"}

INTENT_SYSTEM_PROMPT = (
    "You create high-level user intents for user-simulation benchmarks. "
    "Summarize the user's overall objective in a way that can condition a user "
    "simulator. Return only the intent sentence."
)

INTENT_USER_TEMPLATE = """\
You are given the conversation history between a user and assistant model and your task is to create
a summary of the user's intent from the conversation.
Your summary should define the high-level intent of the user while preserving all user goals,
constraints, and context needed to simulate the conversation. Do not turn the summary into a
turn-by-turn script, and do not copy the user's wording unless it is necessary for meaning.
Format the summary to start with "You are a user chatting with an assistant language model to"

Example 1:
Conversation History:
<user>: List to me 5 beautiful sights in Algeria
<assistant>: Algeria is a country of striking natural beauty and rich cultural heritage.
Intent Summary:
You are a user chatting with an assistant language model to obtain some recommendations of places
to see in Algeria.

Example 2:
Conversation History:
<user>: does allertine cause weight gain
<assistant>: According to available literature, Allertine is not known to cause weight gain.
<user>: do antihistamines cause weight gain
<assistant>: Most antihistamines do not typically cause weight gain as a direct side effect.
Intent Summary:
You are a user chatting with an assistant language model to get information about strategies for
losing weight and the impact of certain drugs or medications on weight gain.

Example 3:
Conversation History:
<user>: Is einstein determinism challenged by quantum mechanics?
<assistant>: Quantum mechanics challenges classical determinism at the subatomic level.
<user>: What did hawkins say?
<assistant>: Stephen Hawking supported the principles of quantum mechanics.
Intent Summary:
You are a user chatting with an assistant language model to understand how quantum mechanics
challenges Einstein's determinism and get the perspective of different scientists on this.

Now generate a summary of the user intent for the following conversation:
{conversation}

Reply with only the intent summary and nothing else.
"""

BASE_ENDING_RULE = (
    "\n\nWhen simulating the user, if the user's goal has already been satisfied "
    "by the conversation, output exactly <END_CONVERSATION>. Otherwise, write "
    "only the next natural user message."
)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def get_questions_and_answers(row: dict) -> tuple[list[str], list[str]]:
    if "history" in row:
        return (
            [turn.get("user", "") for turn in row["history"]],
            [turn.get("bot", "") for turn in row["history"]],
        )
    return (row.get("all_questions", []), row.get("ref_answers", []))


def format_conversation(row: dict) -> str:
    if "history" in row:
        parts = []
        for turn in row["history"]:
            parts.append(f"<user>: {turn.get('user', '')}")
            parts.append(f"<assistant>: {turn.get('bot', '')}")
        return "\n".join(parts)

    questions = row.get("all_questions", [])
    answers = row.get("ref_answers", [])
    parts = []
    for question, answer in zip(questions, answers):
        parts.append(f"<user>: {question}")
        parts.append(f"<assistant>: {answer}")
    for question in questions[len(answers) :]:
        parts.append(f"<user>: {question}")
    return "\n".join(parts)


def normalize_intent(text: str) -> str:
    text = " ".join(text.strip().split())
    prefix = "You are a user chatting with an assistant language model to "
    if text.startswith(prefix):
        return text
    lowered = text.lower()
    marker = "you are a user chatting with an assistant language model to "
    index = lowered.find(marker)
    if index >= 0:
        return text[index:]
    if not text:
        return prefix + "continue the conversation naturally based on the conversation history."
    return prefix + text[0].lower() + text[1:]


def generate_intent(model, tokenizer, conversation: str, model_kind: str) -> str:
    messages = [
        {"role": "system", "content": INTENT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": INTENT_USER_TEMPLATE.format(conversation=conversation),
        },
    ]
    if model_kind == "qwen36_27b":
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
    else:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
    generated = outputs[0][inputs["input_ids"].shape[1] :]
    return normalize_intent(tokenizer.decode(generated, skip_special_tokens=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", default=DEFAULT_SAMPLE)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--qwen-path", default=DEFAULT_QWEN)
    parser.add_argument("--model-kind", choices=["qwen35_27b", "qwen36_27b"], default="qwen35_27b")
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--max-generation-retries", type=int, default=3)
    parser.add_argument("--retry-sleep-sec", type=float, default=10.0)
    args = parser.parse_args()

    if args.num_workers < 1:
        raise SystemExit("--num-workers must be >= 1")
    if not (0 <= args.worker_index < args.num_workers):
        raise SystemExit("--worker-index must satisfy 0 <= worker-index < num-workers")

    sample_path = Path(args.sample)
    out_path = Path(args.output)
    rows = load_jsonl(sample_path)
    if args.limit > 0:
        rows = rows[: args.limit]

    done_ids = set()
    if out_path.exists():
        for row in load_jsonl(out_path):
            prompt = row.get("userlm_system_prompt", "")
            if prompt.startswith("You are a user chatting with an assistant language model to "):
                done_ids.add(str(row["id"]))

    pending = [
        (index, row)
        for index, row in enumerate(rows, start=1)
        if str(row["id"]) not in done_ids
    ]
    pending = [
        item
        for pending_index, item in enumerate(pending)
        if pending_index % args.num_workers == args.worker_index
    ]

    tokenizer = AutoTokenizer.from_pretrained(
        args.qwen_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    model_cls = AutoModelForImageTextToText if args.model_kind == "qwen36_27b" else AutoModelForCausalLM
    model = model_cls.from_pretrained(
        args.qwen_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    ).eval()

    print(
        f"model_kind={args.model_kind} qwen_path={args.qwen_path} "
        f"worker={args.worker_index}/{args.num_workers} pending={len(pending)} "
        f"done_in_output={len(done_ids)}",
        flush=True,
    )
    for index, row in pending:
        row_id = str(row["id"])

        all_questions, ref_answers = get_questions_and_answers(row)
        conversation = format_conversation(row)
        last_error = None
        for attempt in range(1, args.max_generation_retries + 1):
            try:
                intent_text = generate_intent(model, tokenizer, conversation, args.model_kind)
                break
            except Exception as exc:
                last_error = exc
                print(
                    f"[{index}/{len(rows)}] id={row_id} attempt={attempt} failed: {exc}",
                    flush=True,
                )
                if attempt < args.max_generation_retries:
                    time.sleep(args.retry_sleep_sec)
        else:
            raise RuntimeError(
                f"id={row_id} failed after {args.max_generation_retries} attempts"
            ) from last_error

        record = {
            "id": row["id"],
            "task": row.get("task", "PatientLM"),
            "skip_first": row.get("task") in SKIP_FIRST_TASKS,
            "all_questions": all_questions,
            "ref_answers": ref_answers,
            "patientlm_system_prompt": row.get("system_prompt", ""),
            "has_natural_ending": row.get("has_natural_ending"),
            "intent_text": intent_text,
            "intent_source": (
                "qwen3.6_27b_full_conversation"
                if args.model_kind == "qwen36_27b"
                else "qwen3.5_27b_full_conversation"
            ),
            "userlm_system_prompt": intent_text,
            "base_system_prompt": intent_text + BASE_ENDING_RULE,
            "source": str(sample_path),
        }
        append_jsonl(out_path, record)
        print(f"[{index}/{len(rows)}] id={row_id} wrote system_prompt")

    print(f"out={out_path}")


if __name__ == "__main__":
    main()
