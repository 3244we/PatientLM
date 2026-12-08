#!/usr/bin/env python3
"""Lexical overlap diagnostics on online trajectories + EditLens input rows.

For every simulator trajectory (restricted to a common case subset) compute:

- words_per_turn      mean patient-turn length
- ID                  intent decomposition (same definition as the simulator table):
                      fraction of distinct high-level-intent unigrams (stopwords removed)
                      that appear in the generated patient turns, averaged over dialogues
- copy_4gram          fraction of patient-turn word 4-grams that occur verbatim in
                      the case's disclosure items (parroting of the plan text)

It also writes one EditLens input row per patient turn
({model_kind, id=<case>::turn<k>, text}) for code/evaluation/scripts/eval_naturalness_editlens.py.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation" / "scripts"))
from eval_intent_decomposition import tokens  # noqa: E402  (same stopword list as the simulator table)


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def patient_turns(row: dict) -> list[str]:
    out = []
    for turn in row.get("turns") or []:
        text = (turn.get("user") or {}).get("text")
        if text:
            out.append(str(text).strip())
    return out


def words(text: str) -> list[str]:
    return re.findall(r"\b[\w']+\b", text.lower())


def ngrams(seq: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)]


def coverage(texts: list[str], reference: str) -> float:
    ref = set(tokens(reference))
    if not ref:
        return math.nan
    gen = {t for text in texts for t in tokens(text)}
    return len(ref & gen) / len(ref)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", action="append", required=True, help="NAME=PATH (full-sim jsonl)")
    parser.add_argument("--ids-from", required=True, help="jsonl whose ids define the common case subset")
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    ids = [str(r["id"]) for r in load_jsonl(args.ids_from)]
    idset = set(ids)
    prompts = {str(r["id"]): r for r in load_jsonl(args.prompts) if str(r["id"]) in idset}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary, nat_rows = {}, []
    for spec in args.sim:
        name, path = spec.split("=", 1)
        rows = {str(r["id"]): r for r in load_jsonl(path) if str(r["id"]) in idset}
        missing = idset - set(rows)
        if missing:
            raise SystemExit(f"{name}: {len(missing)} of {len(idset)} cases missing in {path}")
        wpt, idr, cp = [], [], []
        for cid in ids:
            turns = patient_turns(rows[cid])
            p = prompts[cid]
            items = [str(t["node_content"]) for t in p["turns"] if t.get("action") == "pop" and t.get("node_content")]
            wpt.extend(len(words(t)) for t in turns)
            idr.append(coverage(turns, str(p.get("intent_text") or "")))
            item_4g = {g for it in items for g in ngrams(words(it), 4)}
            gen_4g = [g for t in turns for g in ngrams(words(t), 4)]
            cp.append(sum(g in item_4g for g in gen_4g) / len(gen_4g) if gen_4g else 0.0)
            for k, text in enumerate(turns):
                nat_rows.append({"model_kind": name, "id": f"{cid}::turn{k}", "text": text})
        summary[name] = {
            "n_dialogues": len(ids),
            "turns_per_dialogue": round(sum(len(patient_turns(rows[c])) for c in ids) / len(ids), 3),
            "words_per_turn": round(statistics.mean(wpt), 2),
            "ID": round(statistics.mean(x for x in idr if not math.isnan(x)), 4),
            "copy_4gram": round(statistics.mean(cp), 4),
        }
        print(name, summary[name], flush=True)

    (out / "overlap_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out / "editlens_input.jsonl").open("w", encoding="utf-8") as f:
        for r in nat_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"editlens rows: {len(nat_rows)} -> {out / 'editlens_input.jsonl'}")


if __name__ == "__main__":
    main()
