#!/usr/bin/env python3
import argparse
from pathlib import Path

from common import iter_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()

    seed_order = [
        row["case_id"]
        for row in list(iter_jsonl(Path(args.seeds)))[: args.limit]
        if isinstance(row.get("case_id"), str)
    ]
    rows_by_case: dict[str, dict] = {}
    duplicate_rows = 0

    for input_path in args.input:
        path = Path(input_path)
        if not path.exists():
            continue
        for row in iter_jsonl(path):
            case_id = row.get("case_id")
            if not isinstance(case_id, str):
                continue
            if case_id in rows_by_case:
                duplicate_rows += 1
                continue
            rows_by_case[case_id] = row

    merged = [rows_by_case[case_id] for case_id in seed_order if case_id in rows_by_case]
    missing = [case_id for case_id in seed_order if case_id not in rows_by_case]

    output = Path(args.output)
    tmp_output = output.with_suffix(output.suffix + ".tmp")
    n = write_jsonl(tmp_output, merged)
    tmp_output.replace(output)

    print(
        f"merged={n} missing={len(missing)} duplicates_skipped={duplicate_rows} "
        f"-> {output}",
        flush=True,
    )
    if missing:
        print(f"first_missing={missing[0]}", flush=True)


if __name__ == "__main__":
    main()
