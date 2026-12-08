#!/usr/bin/env python3
"""Simulator behavior on the HealthBench interactions (progression-behavior appendix table).

For each simulator, reads the closed-loop simulation (full-sim jsonl, one row per case with a
``turns`` list and a ``stop_reason``) and its DCS judgment file (final_success.jsonl from
code/evaluation/scripts/judge_final_dialogue_success.py), and reports
  Avg. turns          mean number of turn records per dialogue (the final record, in which the
                      simulator ends the conversation, is included)
  Turn limit (%)      share of dialogues stopped by the 15-turn limit (stop_reason == max_turns)
  First item          mean score of item 0
  Interior item       mean score of items strictly between the first and the last
  Last item           mean score of the last item (for one-item cases the only item is both first and last)
  Complete cases (%)  share of cases whose items all score 5

  python code/experiments/paper_tables/simulator_behavior.py \
      --run UserLM-8B=FULL_SIM_JSONL,FINAL_SUCCESS_JSONL \
      --run UserLM-9B=... --run PatientLM=...
"""
from __future__ import annotations

import argparse
import json
import statistics as st


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=FULL_SIM_JSONL,FINAL_SUCCESS_JSONL")
    args = ap.parse_args()

    cols = {}
    for spec in args.run:
        name, paths = spec.split("=", 1)
        sim_path, dcs_path = paths.split(",", 1)
        sims = {r["id"]: r for r in read_jsonl(sim_path)}
        rows = read_jsonl(dcs_path)
        first, interior, last = [], [], []
        for r in rows:
            scores = [n["score"] for n in r["node_judgments"]]
            first.append(scores[0])
            last.append(scores[-1])
            interior.extend(scores[1:-1])
        cols[name] = [
            st.mean(len(sims[r["id"]]["turns"]) for r in rows),
            100 * sum(sims[r["id"]].get("stop_reason") == "max_turns" for r in rows) / len(rows),
            st.mean(first),
            st.mean(interior),
            st.mean(last),
            100 * sum(all(n["score"] == 5 for n in r["node_judgments"]) for r in rows) / len(rows),
        ]
    labels = ["Avg. turns", "Turn limit (%)", "First item", "Interior item", "Last item", "Complete cases (%)"]
    names = list(cols)
    print("| Behavior | " + " | ".join(names) + " |")
    print("|---|" + "---:|" * len(names))
    for i, label in enumerate(labels):
        print(f"| {label} | " + " | ".join(f"{cols[m][i]:.3f}" for m in names) + " |")


if __name__ == "__main__":
    main()
