#!/usr/bin/env python3
"""Build a HealthBench prompt sample with reusable PatientLM controller prompts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PATIENTLM_ROOT = Path(".")
DATA_GEN_DIR = PATIENTLM_ROOT / "code" / "data_generation"
sys.path.insert(0, str(DATA_GEN_DIR))

from generate_userlm_system_prompt import load_healthbench_raw, process_healthbench_sample  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def extract_records(args: argparse.Namespace) -> None:
    sample_rows = load_jsonl(Path(args.sample))
    wanted = {str(row["id"]) for row in sample_rows}
    records = []
    for row in load_jsonl(Path(args.patientlm_source)):
        if str(row.get("id")) in wanted:
            records.append(row)
    found = {str(row["id"]) for row in records}
    missing = sorted(wanted - found)
    if missing:
        raise SystemExit(f"{len(missing)} sample ids missing from source; first={missing[0]}")
    order = {str(row["id"]): idx for idx, row in enumerate(sample_rows)}
    records.sort(key=lambda row: order[str(row["id"])])
    write_jsonl(Path(args.output), records)
    print(f"wrote {len(records)} records -> {args.output}", flush=True)


def merge_prompts(args: argparse.Namespace) -> None:
    sample_rows = load_jsonl(Path(args.sample))
    records_by_id = {str(row["id"]): row for row in load_jsonl(Path(args.controller_records))}
    raw_rows = load_healthbench_raw(args.healthbench_raw)
    out_rows: list[dict[str, Any]] = []
    n_node_prompts = 0
    n_turn_prompts = 0
    n_terminal_prompts = 0

    for sample in sample_rows:
        row_id = str(sample["id"])
        record = records_by_id.get(row_id)
        if record is None:
            raise SystemExit(f"sample id missing from controller records: {row_id}")
        prepared = process_healthbench_sample(record, raw_rows)
        if prepared is None:
            raise SystemExit(f"failed to rebuild turns for sample id: {row_id}")
        turns = json.loads(prepared["turns_json"])
        out = dict(sample)
        out["system_prompt"] = record.get("system_prompt") or sample.get("system_prompt")
        out["has_natural_ending"] = bool(prepared.get("has_natural_ending"))
        out["nodes"] = record.get("nodes") or []
        out["terminal_controller_prompt"] = record.get("terminal_controller_prompt", "")
        out["turns"] = turns
        n_node_prompts += sum(
            1 for node in out["nodes"] if str(node.get("controller_prompt") or "").strip()
        )
        n_turn_prompts += sum(
            1 for turn in turns if str(turn.get("controller_prompt") or "").strip()
        )
        n_terminal_prompts += bool(str(out.get("terminal_controller_prompt") or "").strip())
        out_rows.append(out)

    write_jsonl(Path(args.output), out_rows)
    print(
        f"wrote {len(out_rows)} prompts -> {args.output}; "
        f"node_prompts={n_node_prompts} turn_prompts={n_turn_prompts} "
        f"terminal_prompt_rows={n_terminal_prompts}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract-records")
    extract.add_argument("--sample", required=True)
    extract.add_argument("--patientlm-source", required=True)
    extract.add_argument("--output", required=True)
    extract.set_defaults(func=extract_records)

    merge = sub.add_parser("merge-prompts")
    merge.add_argument("--sample", required=True)
    merge.add_argument("--controller-records", required=True)
    merge.add_argument("--healthbench-raw", required=True)
    merge.add_argument("--output", required=True)
    merge.set_defaults(func=merge_prompts)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
