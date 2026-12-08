#!/usr/bin/env python3
"""Collect the seven offline Table 1 metrics of a simulator baseline with the original summarizers.

Used by the PatientSim and PatientsWithPersonality (PWP) baselines, whose offline generations are written in the
formats of the scripts behind the other Table 1 rows.

prepare: dedupe the paper-turn rows and write the first-turn-only file that
         ``eval_naturalness_editlens.py --input-jsonl`` scores (it reads its input as is).
table:   compute FTD and End F1 (summarize_userlm_base_eval), ID
         (eval_intent_decomposition, same intent text as for the other rows) and read
         PPL (the baseline's PPL summary), Nat (EditLens mean human likelihood), RA
         (1 - answer_attempt_rate, summarize_role_adherence) and IA (judge summary).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EVAL_SCRIPTS = Path(__file__).resolve().parents[2] / "evaluation" / "scripts"
sys.path.insert(0, str(EVAL_SCRIPTS))
import eval_intent_decomposition as eid  # noqa: E402
import summarize_userlm_base_eval as sube  # noqa: E402


def load(path: str | Path) -> list[dict]:
    p = Path(path)
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()] if p.exists() else []


def dedup_turns(rows: list[dict]) -> list[dict]:
    keep: dict[tuple, dict] = {}
    for r in rows:
        keep[(r["model_kind"], r["probe"], str(r["id"]), r.get("decision_index"))] = r  # last write wins
    return list(keep.values())


def prepare(args: argparse.Namespace) -> None:
    rows = dedup_turns(load(args.turns))
    first = [r for r in rows if r["probe"] == "first_turn"]
    Path(args.first_turns).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in first), encoding="utf-8")
    print(f"first turns: {len(first)} -> {args.first_turns}")


def get(path: str, *keys):
    data = json.loads(Path(path).read_text(encoding="utf-8")) if path and Path(path).exists() else None
    for k in keys:
        if data is None:
            return None
        data = data.get(k) if isinstance(data, dict) else None
    return data


def table(args: argparse.Namespace) -> None:
    label = args.model_label
    rows = dedup_turns(load(args.turns))
    first = [r for r in rows if r["probe"] == "first_turn"]
    term = [r for r in rows if r["probe"] == "termination"]
    ftd = sube.diversity(first)
    endf1 = sube.termination(term)
    prompts = eid.dedupe(load(args.prompts))
    ids = {str(r["id"]) for r in first}
    intent_by_id = {str(r["id"]): str(r.get("intent_text") or r.get("userlm_system_prompt") or "")
                    for r in prompts if str(r["id"]) in ids}
    idr = eid.summarize_model(label, eid.userlm_or_base_turns(rows), intent_by_id)
    ra_rate = get(args.ra_summary, "models", label, "answer_attempt_rate")
    metrics = {
        "PPL": get(args.ppl_summary, "ppl"),
        "FTD": ftd.get("unique_1gram_rate"),
        "ID": idr.get("mean_overlap_rate"),
        "End F1": endf1.get("f1"),
        "Nat": get(args.nat_summary, "models", label, "mean_human_likelihood"),
        "RA": None if ra_rate is None else 1 - ra_rate,
        "IA": get(args.ia_summary, "models", label, "intent_adherence"),
    }
    counts = {
        "first_turns": len(first),
        "termination_decisions": len(term),
        "ppl_turns": get(args.ppl_summary, "turns"),
        "ppl_tokens": get(args.ppl_summary, "tokens"),
        "nat_n": get(args.nat_summary, "models", label, "valid_n"),
        "ra_n": get(args.ra_summary, "models", label, "n"),
        "ia_n": get(args.ia_summary, "models", label, "n"),
        "end_f1_detail": {k: v for k, v in endf1.items() if k != "f1"},
    }
    out = {"model_kind": label, "metrics": metrics, "counts": counts}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fmt = lambda v: "--" if v is None else f"{v:.3f}"  # noqa: E731
    print("| Simulator | PPL | FTD | ID | End F1 | Nat | RA | IA |")
    print("|---|---|---|---|---|---|---|---|")
    print(f"| {label} | " + " | ".join(fmt(metrics[k]) for k in ["PPL", "FTD", "ID", "End F1", "Nat", "RA", "IA"]) + " |")
    print(json.dumps(counts, ensure_ascii=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--turns", required=True)
    a.add_argument("--first-turns", required=True)
    b = sub.add_parser("table")
    b.add_argument("--turns", required=True)
    b.add_argument("--prompts", required=True, help="data/evaluation/userlm_style_prompts_test.jsonl (intent text)")
    b.add_argument("--ppl-summary", default="")
    b.add_argument("--nat-summary", default="")
    b.add_argument("--ra-summary", default="")
    b.add_argument("--ia-summary", default="")
    b.add_argument("--model-label", required=True)
    b.add_argument("--output", required=True)
    args = p.parse_args()
    prepare(args) if args.cmd == "prepare" else table(args)


if __name__ == "__main__":
    main()
