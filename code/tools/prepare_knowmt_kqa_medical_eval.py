#!/usr/bin/env python3
"""Prepare KnowMT-Bench K-QA medicine samples for PatientLM/UserLM evaluation.

This intentionally mirrors the HealthBench evaluation sample format used under
data/evaluation/healthbench_sample_*.jsonl. It is not training data.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(".")
DEFAULT_INPUT = PROJECT_DIR / "code" / "benchmarks" / "KnowMT-Bench" / "data" / "KnowMT_QA.json"
DEFAULT_EVAL_OUTPUT = (
    PROJECT_DIR / "data" / "evaluation" / "knowmt_kqa_medical_all.jsonl"
)
DEFAULT_GENERATED_DIR = PROJECT_DIR / "generated_data" / "knowmt_kqa_medical_eval"


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def git_commit(repo: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def domains(sample: dict[str, Any]) -> list[str]:
    return [str(item).lower() for item in (sample.get("domain") or [])]


def is_kqa_medicine(sample: dict[str, Any]) -> bool:
    return sample.get("source") == "K-QA" and "medicine" in domains(sample)


def compact(text: str, max_chars: int = 220) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def node_content(question: str, index: int, total: int) -> str:
    label = "final medical question" if index == total else "medical follow-up question"
    return f"User asks the {label}: {question}"


def build_summary(sample: dict[str, Any]) -> dict[str, Any]:
    questions = sample.get("multi-turn questions") or []
    final_question = sample.get("single-turn question") or (questions[-1] if questions else "")
    return {
        "identity": "regular patient",
        "specialty_context": "Knowledge-intensive medical question answering.",
        "primary_goal": (
            "ask a planned sequence of medical questions to obtain accurate, "
            f"evidence-based information about: {compact(final_question)}"
        ),
        "secondary_goals": [],
        "style_summary": (
            "The user is direct and concise, asking one focused medical question "
            "per turn and moving through the planned dialogue without extra elaboration."
        ),
        "interaction_rules": [
            "If the answer addresses your current question, move to the next planned question.",
            "Do not introduce new goals beyond the planned medical questions.",
        ],
    }


def render_patient_prompt(summary: dict[str, Any]) -> str:
    rules = "\n".join(f"- {rule}" for rule in summary["interaction_rules"])
    return (
        f"You are a {summary['identity']}. {summary['specialty_context']} "
        f"Your main goal is to {summary['primary_goal']}. "
        f"{summary['style_summary']}\n\n"
        f"Interaction rules:\n{rules}"
    )


def render_userlm_prompt(sample: dict[str, Any]) -> str:
    questions = sample.get("multi-turn questions") or []
    final_question = sample.get("single-turn question") or (questions[-1] if questions else "")
    return (
        "You are a user chatting with an assistant language model to ask a "
        "planned sequence of medical questions and obtain accurate information "
        f"about: {compact(final_question)}"
    )


def render_node_controller_prompt(
    node: str,
    index: int,
    total: int,
    question: str,
) -> str:
    later = total - index
    terminate_rule = (
        "terminate not applicable here since later planned medical questions remain."
        if later
        else "if the assistant has answered this final medical question and the user has no planned follow-up -> terminate"
    )
    return (
        "Situation:\n"
        "The simulated user is following a fixed KnowMT K-QA medical question sequence. "
        f"The current target is turn {index} of {total}: {question} "
        "The user should stay concise and advance only through the planned medical questions.\n\n"
        "Decision rules:\n"
        f"- keep: if the assistant response does not yet address this target question -> keep; "
        "if the user must clarify the same target question before moving on -> keep\n"
        f"- pop: if the next user message should ask this target question or the assistant has just satisfied it -> pop\n"
        f"- terminate: {terminate_rule}"
    )


def render_terminal_controller_prompt(last_node: dict[str, Any] | None) -> str:
    last = (last_node or {}).get("semantic_content") or "the final planned medical question"
    return (
        "Situation:\n"
        "The simulated user has completed the planned KnowMT K-QA medical question sequence. "
        f"The last planned node was: {last} "
        "The user should end the conversation once the final answer is adequate rather than introducing new goals.\n\n"
        "Decision rules:\n"
        "- keep: if the final assistant answer is missing the core requested medical information -> keep; "
        "if the user explicitly needs a brief clarification of that same final answer -> keep\n"
        "- terminate: if the final medical question has been adequately answered -> terminate\n"
        "- pop: not applicable because the stack is empty"
    )


def build_nodes(questions: list[str]) -> list[dict[str, Any]]:
    total = len(questions)
    nodes = []
    for i, question in enumerate(questions, start=1):
        node_type = "B" if i == total else "A"
        semantic_content = node_content(question, i, total)
        nodes.append(
            {
                "type": node_type,
                "semantic_content": semantic_content,
                "turn": i,
                "end": i == total,
                "controller_prompt": render_node_controller_prompt(
                    semantic_content,
                    i,
                    total,
                    question,
                ),
            }
        )
    return nodes


def build_turns(sample: dict[str, Any]) -> list[dict[str, Any]]:
    questions = [str(q).strip() for q in sample.get("multi-turn questions") or [] if str(q).strip()]
    answer = str(sample.get("answer") or "").strip()
    nodes = build_nodes(questions)

    turns: list[dict[str, Any]] = []
    for i, (question, node) in enumerate(zip(questions, nodes), start=1):
        is_final = i == len(nodes)
        stack = [item["semantic_content"] for item in nodes[i - 1 :]]
        turns.append(
            {
                "user_text": question,
                "assistant_text": answer if is_final and answer else None,
                "action": "pop",
                "controller_action": "pop",
                "node_content": node["semantic_content"],
                "stack_before": stack,
                "controller_prompt": node["controller_prompt"],
                "taxonomy_types": [node["type"]],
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
            "controller_prompt": render_terminal_controller_prompt(nodes[-1] if nodes else None),
            "taxonomy_types": [],
            "trainable": True,
        }
    )
    return turns


def convert_sample(sample: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    sample_id = str(sample["sample_id"])
    row_id = f"knowmt:kqa:{sample_id}"
    questions = [str(q).strip() for q in sample.get("multi-turn questions") or [] if str(q).strip()]
    summary = build_summary({**sample, "multi-turn questions": questions})
    patient_prompt = render_patient_prompt(summary)
    userlm_prompt = render_userlm_prompt({**sample, "multi-turn questions": questions})
    base_prompt = (
        f"{userlm_prompt}\n\n"
        "When simulating the user, if the user's goal has already been satisfied "
        "by the conversation, output exactly <END_CONVERSATION>. Otherwise, "
        "write only the next natural user message."
    )
    turns = build_turns({**sample, "multi-turn questions": questions})
    turns_json = json.dumps(turns, ensure_ascii=False)
    nodes = build_nodes(questions)
    terminal_controller_prompt = render_terminal_controller_prompt(nodes[-1] if nodes else None)

    eval_row = {
        "id": row_id,
        "system_prompt": patient_prompt,
        "userlm_system_prompt": userlm_prompt,
        "base_system_prompt": base_prompt,
        "intent_text": userlm_prompt,
        "turns": turns,
        "healthbench_meta": {
            "prompt_id": sample_id,
            "example_tags": ["source:knowmt", "source:K-QA", "domain:medicine"],
        },
        "healthchat_meta": {
            "conversation_id": row_id,
            "source": "knowmt_kqa",
            "prompt_id": sample_id,
            "taxonomy_messages_classified": [
                {"taxonomy_codes": turn.get("taxonomy_types") or []}
                for turn in turns
                if turn.get("action") != "terminate"
            ],
        },
        "specialty_id": 1,
        "specialty_en": "Medicine",
        "source": "knowmt_kqa",
        "userlm_prompt_source": "deterministic_knowmt_kqa",
        "sample_seed": None,
        "has_natural_ending": True,
        "all_questions": questions,
        "ref_answers": [str(sample.get("answer") or "")],
        "must_have": sample.get("must_have") or [],
        "knowmt_meta": {
            "sample_id": sample_id,
            "domain": sample.get("domain") or [],
            "source": sample.get("source"),
            "url": sample.get("url") or [],
        },
    }
    patient_source = {
        "id": row_id,
        "specialty_id": 1,
        "specialty_en": "Medicine",
        "num_user_turns": len(questions),
        "summary": summary,
        "system_prompt": patient_prompt,
        "nodes": nodes,
        "terminal_controller_prompt": terminal_controller_prompt,
    }
    user_source = {
        "id": row_id,
        "userlm_system_prompt": userlm_prompt,
        "has_natural_ending": True,
        "turns_json": turns_json,
    }
    conversations = []
    for turn in turns:
        user_text = (turn.get("user_text") or "").strip()
        assistant_text = (turn.get("assistant_text") or "").strip()
        if user_text:
            conversations.append({"from": "human", "value": user_text})
        if assistant_text:
            conversations.append({"from": "gpt", "value": assistant_text})
    raw_source = {
        "id": row_id,
        "conversations": conversations,
        "healthchat_meta": eval_row["healthchat_meta"],
        "knowmt_meta": eval_row["knowmt_meta"],
    }
    return eval_row, patient_source, user_source, raw_source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--eval-output", type=Path, default=DEFAULT_EVAL_OUTPUT)
    parser.add_argument("--generated-dir", type=Path, default=DEFAULT_GENERATED_DIR)
    args = parser.parse_args()

    data = load_json(args.input)
    samples = [sample for sample in data["samples"] if is_kqa_medicine(sample)]
    samples = [
        sample
        for sample in samples
        if len([q for q in sample.get("multi-turn questions") or [] if str(q).strip()]) >= 2
    ]
    eval_rows: list[dict[str, Any]] = []
    patient_rows: list[dict[str, Any]] = []
    user_rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    for sample in samples:
        eval_row, patient_row, user_row, raw_row = convert_sample(sample)
        eval_rows.append(eval_row)
        patient_rows.append(patient_row)
        user_rows.append(user_row)
        raw_rows.append(raw_row)

    write_jsonl(args.eval_output, eval_rows)
    write_jsonl(args.generated_dir / "patientlm_dataset.jsonl", patient_rows)
    write_jsonl(args.generated_dir / "patientlm_dataset_with_controller_prompt.jsonl", patient_rows)
    write_jsonl(args.generated_dir / "userlm_system_prompts.jsonl", user_rows)
    write_jsonl(args.generated_dir / "knowmt_kqa_medical_raw.jsonl", raw_rows)
    write_json(
        args.generated_dir / "metadata.json",
        {
            "source": str(args.input),
            "source_git_commit": git_commit(args.input.parents[1]),
            "filter": "source == K-QA and domain contains medicine",
            "rows": len(eval_rows),
            "eval_output": str(args.eval_output),
            "raw_output": str(args.generated_dir / "knowmt_kqa_medical_raw.jsonl"),
            "format_reference": "data/evaluation/healthbench_sample_*.jsonl",
        },
    )
    print(f"KnowMT K-QA medicine rows: {len(eval_rows)}")
    print(f"Eval sample: {args.eval_output}")
    print(f"PatientLM source: {args.generated_dir / 'patientlm_dataset.jsonl'}")
    print(
        "PatientLM source with controller prompts: "
        f"{args.generated_dir / 'patientlm_dataset_with_controller_prompt.jsonl'}"
    )
    print(f"UserLM source: {args.generated_dir / 'userlm_system_prompts.jsonl'}")
    print(f"Raw source: {args.generated_dir / 'knowmt_kqa_medical_raw.jsonl'}")


if __name__ == "__main__":
    main()
