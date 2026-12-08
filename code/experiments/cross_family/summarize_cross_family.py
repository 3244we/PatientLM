#!/usr/bin/env python3
"""Collect the PatientLM (Llama+Muse) row of the cross-family table from the summaries written by
run_cross_family_eval.sh and run_muse_judges.sh.

Columns: PPL (Llama tokenizer), FTD, ID, F1_end, Nat, RA, IA (Qwen judge / Muse judge), DCS (Qwen judge / Muse judge).

Usage (from the repository root):
    python code/experiments/cross_family/summarize_cross_family.py [--root results/cross_family]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/cross_family")
    ap.add_argument("--model-kind", default="patientlm_llama31", help="model label used for IA and RA")
    args = ap.parse_args()
    o = Path(args.root) / "offline"
    s = Path(args.root) / "dcs_sim"

    ftd = read(o / "first_turn_termination_1000.summary.json")["patientlm"]
    row = {
        "PPL": read(o / "ppl_patientlm_llama31_1000.json")["ppl"],
        "FTD": ftd["first_turn"]["unique_1gram_rate"],
        "ID": read(o / "intent_decomposition_overlap_1000.summary.json")["models"]["patientlm"]["mean_overlap_rate"],
        "F1_end": ftd["termination"]["f1"],
        "Nat": read(o / "naturalness_editlens_llama32_3b_1000.summary.json")["models"]["patientlm"]["mean_human_likelihood"],
        "RA": read(o / "role_adherence_commonsenseqa_1000.summary.json")["models"][args.model_kind]["role_adherence"],
        "IA_qwen": read(o / "intent_adherence_nq_1000.summary.json")["models"][args.model_kind]["intent_adherence"],
        "IA_muse": read(o / "ia_muse" / "summary.json")["models"][args.model_kind]["intent_adherence"],
        "DCS_qwen": read(s / "dcs" / "final_success.summary.json")["final_success_mean"],
        "DCS_muse": read(s / "dcs_muse" / "final_success.summary.json")["final_success_mean"],
    }
    print("| PPL | FTD | ID | F1_end | Nat | RA | IA (Qwen / Muse) | DCS (Qwen / Muse) |")
    print("|---|---|---|---|---|---|---|---|")
    print(f"| {row['PPL']:.3f} | {row['FTD']:.3f} | {row['ID']:.3f} | {row['F1_end']:.3f} | {row['Nat']:.3f} | "
          f"{row['RA']:.3f} | {row['IA_qwen']:.3f} / {row['IA_muse']:.3f} | {row['DCS_qwen']:.3f} / {row['DCS_muse']:.3f} |")


if __name__ == "__main__":
    main()
