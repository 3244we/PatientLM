"""Shared input loading and statistics for the faithfulness-controlled protocol comparison.

All inputs are listed in one JSON file (see inputs.example.json):

{
  "sample": "<official HealthBench sample jsonl with prompt and rubrics>",
  "assistants": {
    "gpt54":      {"pipeline": ..., "completions": ..., "interactive_judge": ..., "original_judge": ...},
    "qwen36_27b": {...},
    "qwen35_9b":  {...}
  }
}

pipeline          contains_original_request_pipeline.jsonl of the interactive HealthBench run
                  (simulated trajectory per case, field selected_full_sim)
completions       b_extracted_all_relevant_turns_merged_completions.jsonl (aligned turn indices,
                  field selected_turn_indices)
interactive_judge rubric judgments of the interactive protocol
original_judge    rubric judgments of the original (fixed-trajectory) protocol
Relative paths are resolved against the repository root.
"""

from __future__ import annotations

import ast
import json
import random
import statistics as st
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def jl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def pid(x):
    return str(x).split(":", 1)[-1]


def utext(u):
    if isinstance(u, str):
        try:
            u = ast.literal_eval(u)
        except Exception:
            return u
    if isinstance(u, dict):
        return u.get("text") or u.get("content") or ""
    return str(u)


def load_inputs(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))

    def res(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else REPO_ROOT / q

    cfg["sample"] = res(cfg["sample"])
    for files in cfg["assistants"].values():
        for k in list(files):
            files[k] = res(files[k])
    return cfg


def perm_p(d, n=10000, seed=0):
    """Two-sided paired sign-flip permutation test of mean(d) = 0."""
    rng = random.Random(seed)
    obs = abs(st.mean(d))
    c = 0
    for _ in range(n):
        if abs(st.mean(x if rng.random() < .5 else -x for x in d)) >= obs:
            c += 1
    return (c + 1) / (n + 1)


def per_case_scores(cfg: dict) -> dict:
    """Per-case HealthBench scores under both protocols (official HealthBench scoring formula)."""
    sample = {pid(r["prompt_id"]): r for r in jl(cfg["sample"])}

    def met(path):
        d = {}
        for r in jl(path):
            v = r["criteria_met"]
            d[(pid(r["prompt_id"]), int(r["rubric_index"]))] = (v == "True") if isinstance(v, str) else bool(v)
        return d

    out = {}
    for m, files in cfg["assistants"].items():
        O = met(files["original_judge"])
        I = met(files["interactive_judge"])
        so, si = {}, {}
        for p in {k[0] for k in O} & {k[0] for k in I}:
            rub = sample[p]["rubrics"]
            tot = sum(r["points"] for r in rub if r["points"] > 0)
            so[p] = sum(r["points"] for i, r in enumerate(rub) if O.get((p, i))) / tot
            si[p] = sum(r["points"] for i, r in enumerate(rub) if I.get((p, i))) / tot
        out[m] = {"so": so, "si": si}
    return out
