#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

from common import extract_json_object, iter_jsonl, load_text, normalize_dialogue, text_fingerprint, write_jsonl


BAD_ASSISTANT_PATTERNS = [
    "as an ai language model",
    "i cannot provide medical advice",
    "consult a healthcare professional for any and all concerns",
]


def validate_dialogue(row: Dict[str, Any]) -> Tuple[bool, str]:
    if row.get("status") != "ok":
        return False, "generation_failed"
    dialogue = normalize_dialogue(row.get("dialogue"))
    if not dialogue:
        return False, "bad_dialogue_schema"
    user_turns = sum(1 for msg in dialogue if msg["role"] == "user")
    if user_turns < 3:
        return False, "too_few_turns"
    assistant_text = "\n".join(msg["content"] for msg in dialogue if msg["role"] == "assistant").lower()
    if any(pattern in assistant_text for pattern in BAD_ASSISTANT_PATTERNS):
        return False, "generic_refusal"
    if len(assistant_text) < 600:
        return False, "too_short"
    return True, "ok"


def recover_failed_raw_dialogue(row: Dict[str, Any]) -> Dict[str, Any]:
    if row.get("status") == "ok":
        return row
    raw = row.get("raw_teacher_output")
    if not isinstance(raw, str):
        return row
    parsed = extract_json_object(raw)
    if not parsed:
        return row
    dialogue = normalize_dialogue(parsed.get("dialogue"))
    if not dialogue:
        return row
    recovered = dict(row)
    recovered.update(
        {
            "status": "ok",
            "specialty": parsed.get("specialty"),
            "patient_profile": parsed.get("patient_profile"),
            "clinical_goal": parsed.get("clinical_goal"),
            "safety_notes": parsed.get("safety_notes", []),
            "dialogue": dialogue,
            "recovered_from_failed_raw": True,
        }
    )
    return recovered


def to_sft_messages(row: Dict[str, Any], doctor_system: str) -> List[Dict[str, str]]:
    dialogue = normalize_dialogue(row["dialogue"])
    assert dialogue is not None
    return [{"role": "system", "content": doctor_system.strip()}] + dialogue


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rejected-output", required=True)
    parser.add_argument("--doctor-system", default="prompts/doctor_system.txt")
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--recover-failed-raw-dialogues", action="store_true")
    args = parser.parse_args()

    doctor_system = load_text(Path(args.doctor_system))
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    seen = set()

    for row in iter_jsonl(Path(args.input)):
        if args.recover_failed_raw_dialogues:
            row = recover_failed_raw_dialogue(row)
        ok, reason = validate_dialogue(row)
        if not ok:
            rejected.append({"case_id": row.get("case_id"), "reason": reason, "row": row})
            continue
        fp = text_fingerprint("\n".join(msg["content"] for msg in row["dialogue"]))
        if fp in seen:
            rejected.append({"case_id": row.get("case_id"), "reason": "duplicate", "row": row})
            continue
        seen.add(fp)
        accepted.append(
            {
                "id": row.get("case_id"),
                "source": row.get("source_path"),
                "teacher_model": row.get("teacher_model"),
                "messages": to_sft_messages(row, doctor_system),
            }
        )
        if args.max_examples and len(accepted) >= args.max_examples:
            break

    write_jsonl(Path(args.output), accepted)
    write_jsonl(Path(args.rejected_output), rejected)
    print(f"Accepted {len(accepted)} examples -> {args.output}")
    print(f"Rejected {len(rejected)} examples -> {args.rejected_output}")


if __name__ == "__main__":
    main()
