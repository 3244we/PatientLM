#!/usr/bin/env python3
"""Paired DCS differences: PatientLM (Llama+Muse) minus each comparator, under the Qwen and the Muse judge.

For each judge and comparator the per-case dialogue scores (judge_final_dialogue_success.py or its Muse variant,
pop-only, 1,000 HealthBench cases) are paired by case id. The difference of means is reported with a 95% percentile
bootstrap interval over cases (10,000 resamples, numpy default_rng(seed)).

Usage (from the repository root):
    python code/experiments/cross_family/paired_dcs_differences.py \
        --target-qwen results/cross_family/dcs_sim/dcs/final_success.jsonl \
        --target-muse results/cross_family/dcs_sim/dcs_muse/final_success.jsonl \
        --comparator "PatientLM (Qwen)=<qwen-judge dcs.jsonl>,<muse-judge dcs.jsonl>" \
        --comparator "Qwen3.6-27B=<...>,<...>" --comparator "GPT-5.4=<...>,<...>" \
        --comparator "UserLM-9B=<...>,<...>" --comparator "UserLM-8B=<...>,<...>"
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def load(path: str) -> dict[str, float]:
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r.get("dialogue_score") is not None:
                out[str(r["id"])] = float(r["dialogue_score"])
    return out


def paired(target: dict[str, float], comp: dict[str, float], n_boot: int, seed: int) -> tuple[float, float, float, int]:
    ids = sorted(set(target) & set(comp))
    d = np.array([target[i] - comp[i] for i in ids])
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), len(ids)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-qwen", required=True, help="PatientLM (Llama+Muse) per-case DCS, Qwen judge")
    ap.add_argument("--target-muse", required=True, help="PatientLM (Llama+Muse) per-case DCS, Muse judge")
    ap.add_argument("--comparator", action="append", required=True,
                    help="NAME=QWEN_JUDGE_DCS.jsonl,MUSE_JUDGE_DCS.jsonl (repeatable, in table order)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    targets = {"qwen": load(args.target_qwen), "muse": load(args.target_muse)}
    print("| Comparator | Qwen judge | Muse judge |")
    print("|---|---|---|")
    for spec in args.comparator:
        name, paths = spec.split("=", 1)
        q_path, m_path = paths.split(",", 1)
        cells = []
        for judge, path in (("qwen", q_path), ("muse", m_path)):
            mean, lo, hi, n = paired(targets[judge], load(path), args.n_boot, args.seed)
            if n != len(targets[judge]):
                print(f"warning: {name} / {judge}: only {n} paired cases")
            cells.append(f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print(f"| {name} | {cells[0]} | {cells[1]} |")


if __name__ == "__main__":
    main()
