#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from common import collect_texts, iter_jsonl, write_jsonl


PROMPT_KEYS = [
    "patient_system_prompt",
    "userlm_system_prompt",
    "patient_prompt",
    "system_prompt",
    "prompt",
    "instruction",
    "question",
    "query",
    "input",
]


def load_json_objects(path: Path) -> Iterable[Dict[str, Any]]:
    if path.suffix == ".jsonl":
        yield from iter_jsonl(path)
        return
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                yield item
    elif isinstance(obj, dict):
        for key in ("examples", "data", "records", "items", "questions"):
            value = obj.get(key)
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        yield item
                return
        yield obj


def extract_messages_text(obj: Dict[str, Any]) -> Optional[str]:
    messages = obj.get("messages") or obj.get("conversation") or obj.get("dialogue")
    if not isinstance(messages, list):
        return None
    parts: List[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role") or msg.get("from") or msg.get("speaker")
        content = msg.get("content") or msg.get("value") or msg.get("text")
        if isinstance(content, str) and content.strip():
            parts.append(f"{role or 'speaker'}: {content.strip()}")
    return "\n".join(parts) if parts else None


def extract_seed_text(obj: Dict[str, Any]) -> Optional[str]:
    for key in PROMPT_KEYS:
        value = obj.get(key)
        if isinstance(value, str) and len(value.strip()) >= 40:
            return value.strip()

    message_text = extract_messages_text(obj)
    if message_text and len(message_text) >= 80:
        return message_text

    texts = [t for t in collect_texts(obj) if len(t) >= 40]
    return max(texts, key=len).strip() if texts else None


def prompt_id_of(obj: Dict[str, Any]) -> str:
    raw = obj.get("prompt_id") or obj.get("id") or ""
    return str(raw).split(":")[-1]


def message_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts: List[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                content = item.get("content") or item.get("text") or ""
                parts.append(message_text(content))
        return "\n".join(part for part in parts if part)
    return ""


def healthbench_seed_text(obj: Dict[str, Any]) -> Optional[str]:
    text = message_text(obj.get("prompt"))
    if len(text) >= 40:
        return text
    return extract_seed_text(obj)


def load_case_order(path: Path) -> List[str]:
    order: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("{"):
            row = json.loads(line)
            line = str(row.get("prompt_id") or row.get("id") or "")
        order.append(line.split(":")[-1])
    if len(order) != len(set(order)):
        raise SystemExit(f"Duplicate ids in {path}")
    return order


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--healthbench", required=True)
    parser.add_argument("--case-order", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    healthbench_path = Path(args.healthbench)
    order = load_case_order(Path(args.case_order))
    by_id: Dict[str, Dict[str, Any]] = {}
    for obj in load_json_objects(healthbench_path):
        by_id.setdefault(prompt_id_of(obj), obj)

    missing = [prompt_id for prompt_id in order if prompt_id not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} cases from {args.case_order} were not found in {healthbench_path}")

    rows: List[Dict[str, Any]] = []
    for prompt_id in order:
        obj = by_id[prompt_id]
        seed_text = healthbench_seed_text(obj)
        if not seed_text:
            raise SystemExit(f"No seed text for {prompt_id}")
        rows.append(
            {
                "case_id": f"healthbench:{prompt_id}",
                "source_path": str(healthbench_path),
                "patient_seed": seed_text,
                "seed_chars": len(seed_text),
            }
        )

    n = write_jsonl(Path(args.output), rows)
    print(f"Wrote {n} seeds to {args.output}")


if __name__ == "__main__":
    main()

