#!/usr/bin/env python3
"""Expand dialogue-level teacher-generated SFT rows into turn-level rows.

The two PatientLM regimes (PatientLM--teacher offline and student-in-the-loop
online) train on one row per assistant turn: the row holds the dialogue prefix
up to that turn and only the final assistant message is optimized
(``loss_message_indices``). This script converts the teacher-generated
dialogues to the same format, so that all three regimes share the row format,
the loss target and left truncation. Every assistant turn of every teacher
dialogue is kept.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="dialogue-level teacher-generated SFT jsonl")
    parser.add_argument("--output", required=True, help="turn-level SFT jsonl")
    parser.add_argument("--stats-output", required=True)
    args = parser.parse_args()

    rows_out: list[dict[str, Any]] = []
    kept_per_case: Counter = Counter()

    for row in load_jsonl(Path(args.input)):
        case_id = str(row["id"])
        messages = row["messages"]
        if not messages or messages[0]["role"] != "system":
            raise ValueError(f"{case_id}: first message must be system")
        assistant_indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
        for turn, msg_idx in enumerate(assistant_indices):
            rows_out.append(
                {
                    "id": f"{case_id}::turn{turn}",
                    "source": row.get("source"),
                    "distill_protocol": "teacher_force_turn_level",
                    "teacher_model": row.get("teacher_model"),
                    "loss_message_indices": [msg_idx],
                    "messages": messages[: msg_idx + 1],
                }
            )
        kept_per_case[case_id] = len(assistant_indices)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "input": args.input,
        "cases": len(kept_per_case),
        "rows": len(rows_out),
        "rows_per_case_hist": dict(sorted(Counter(kept_per_case.values()).items())),
    }
    Path(args.stats_output).write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
