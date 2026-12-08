#!/usr/bin/env python3
"""KnowMT-Bench R_f / R_m means over the samples valid for every model.

Reproduces the assistant-training results table and the matched-budget
appendix table ("KnowMT-Bench factual recall and hallucination rate (recall)
on the 188 samples valid for all models"). Each input is an official Fact/Hall
result file written by run_knowmt_eval.sh
(``<label>_extractive_official_facthall.json``). A sample is valid for a model
when it appears in that model's result file (prompts whose simulated dialogue
never reached the benchmark question are skipped by the scorer). Means are
taken over the intersection of valid samples across all given models.

Example:
  python code/experiments/matched_teacher_sft/common_sample_means.py \
    --result "Qwen3.6-27B=results/.../qwen36_27b_extractive_official_facthall.json" \
    --result "Qwen2.5-7B=results/.../qwen25_7b_base_extractive_official_facthall.json" \
    ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict[str, tuple[float, float]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        s["sample_id"]: (float(s["evaluation"]["recall_fact"]), float(s["evaluation"]["recall_hall"]))
        for s in data["samples"]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--result", action="append", required=True, help="NAME=PATH to a Fact/Hall result json")
    parser.add_argument("--output", help="optional JSON output")
    args = parser.parse_args()

    scores: dict[str, dict[str, tuple[float, float]]] = {}
    for spec in args.result:
        name, path = spec.split("=", 1)
        scores[name] = load(Path(path))
    common = set.intersection(*(set(v) for v in scores.values()))
    print(f"common valid samples: n={len(common)}")
    rows = []
    for name, by_id in scores.items():
        vals = [by_id[i] for i in common]
        rf = sum(x[0] for x in vals) / len(vals)
        rm = sum(x[1] for x in vals) / len(vals)
        rows.append({"model": name, "own_n": len(by_id), "R_f": rf, "R_m": rm})
        print(f"{name:40s} own_n={len(by_id)} R_f={rf:.3f} R_m={rm:.3f}")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(
            json.dumps({"n_common": len(common), "rows": rows}, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
