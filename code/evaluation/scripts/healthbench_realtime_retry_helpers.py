#!/usr/bin/env python3
"""Small helpers for HealthBench realtime-controller retry-until-contains."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_json(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prompt_id(row: dict, key: str = "id") -> str:
    return str(row[key]).split(":", 1)[-1]


def containment_label(row: dict) -> str:
    return (row.get("containment") or {}).get("containment", "not_contains_original_request")


def init_state(args: argparse.Namespace) -> None:
    rows = load_jsonl(Path(args.input))
    out = []
    for row in rows:
        copied = dict(row)
        attempt = int(copied.get("selected_attempt") or 0)
        copied["selected_attempt"] = attempt
        copied["attempts"] = [
            {
                "attempt": attempt,
                "source": "initial_full_sim",
                "containment": copied.get("containment") or {},
            }
        ]
        out.append(copied)
    write_jsonl(Path(args.output), out)
    summarize_rows(out, Path(args.summary_output) if args.summary_output else None)


def make_pending(args: argparse.Namespace) -> None:
    state_rows = load_jsonl(Path(args.state))
    pending_ids = [str(row["prompt_id"]) for row in state_rows if containment_label(row) != "contains_original_request"]
    pending = set(pending_ids)
    prompt_rows = [row for row in load_jsonl(Path(args.prompt_data)) if prompt_id(row, "id") in pending]
    official_rows = [row for row in load_jsonl(Path(args.official_sample)) if prompt_id(row, "prompt_id") in pending]
    write_jsonl(Path(args.prompt_output), prompt_rows)
    write_jsonl(Path(args.official_output), official_rows)
    write_json(
        Path(args.summary_output),
        {
            "attempt": args.attempt,
            "n_pending": len(pending_ids),
            "n_prompt_rows": len(prompt_rows),
            "n_official_rows": len(official_rows),
            "prompt_output": args.prompt_output,
            "official_output": args.official_output,
        },
    )


def update_state(args: argparse.Namespace) -> None:
    state = {str(row["prompt_id"]): row for row in load_jsonl(Path(args.state))}
    attempt_rows = {str(row["prompt_id"]): row for row in load_jsonl(Path(args.attempt_contains))}
    updated = []
    for pid, row in state.items():
        if containment_label(row) == "contains_original_request" or pid not in attempt_rows:
            updated.append(row)
            continue
        attempt_row = dict(attempt_rows[pid])
        attempts = list(row.get("attempts") or [])
        attempts.append(
            {
                "attempt": args.attempt,
                "source": "realtime_controller_rerun",
                "containment": attempt_row.get("containment") or {},
            }
        )
        attempt_row["selected_attempt"] = args.attempt
        attempt_row["attempts"] = attempts
        updated.append(attempt_row)
    updated.sort(key=lambda r: str(r["prompt_id"]))
    write_jsonl(Path(args.output), updated)
    summarize_rows(updated, Path(args.summary_output) if args.summary_output else None)


def summarize_rows(rows: list[dict], output: Path | None) -> dict:
    counts = Counter(containment_label(row) for row in rows)
    attempts = Counter(str(row.get("selected_attempt")) for row in rows)
    summary = {
        "n": len(rows),
        "containment_counts": dict(sorted(counts.items())),
        "selected_attempt_counts": dict(sorted(attempts.items())),
        "contains_original_request": counts.get("contains_original_request", 0),
        "not_contains_original_request": counts.get("not_contains_original_request", 0),
    }
    if output:
        write_json(output, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def summarize_cmd(args: argparse.Namespace) -> None:
    summarize_rows(load_jsonl(Path(args.input)), Path(args.output) if args.output else None)


def next_attempt(args: argparse.Namespace) -> None:
    rows = load_jsonl(Path(args.state))
    max_attempt = 0
    for row in rows:
        try:
            max_attempt = max(max_attempt, int(row.get("selected_attempt") or 0))
        except (TypeError, ValueError):
            pass
        for attempt in row.get("attempts") or []:
            try:
                max_attempt = max(max_attempt, int(attempt.get("attempt") or 0))
            except (AttributeError, TypeError, ValueError):
                pass
    print(max_attempt + 1, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init-state")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--summary-output", default="")
    p.set_defaults(func=init_state)

    p = sub.add_parser("make-pending")
    p.add_argument("--state", required=True)
    p.add_argument("--prompt-data", required=True)
    p.add_argument("--official-sample", required=True)
    p.add_argument("--prompt-output", required=True)
    p.add_argument("--official-output", required=True)
    p.add_argument("--summary-output", required=True)
    p.add_argument("--attempt", type=int, required=True)
    p.set_defaults(func=make_pending)

    p = sub.add_parser("update-state")
    p.add_argument("--state", required=True)
    p.add_argument("--attempt-contains", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--summary-output", default="")
    p.add_argument("--attempt", type=int, required=True)
    p.set_defaults(func=update_state)

    p = sub.add_parser("summarize-state")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="")
    p.set_defaults(func=summarize_cmd)

    p = sub.add_parser("next-attempt")
    p.add_argument("--state", required=True)
    p.set_defaults(func=next_attempt)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
