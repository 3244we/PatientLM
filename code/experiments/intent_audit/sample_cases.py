#!/usr/bin/env python3
"""Sample the 100 audit cases and write blank annotation sheets.

Draws 50 HealthBench cases and 50 HealthChat cases from the evaluation sets with the seeds used
in the paper (20261106 and 20261107). The original sampling used PowerShell: cases are sorted by
id, each case receives a System.Random(seed).NextDouble() key in that order, and the 50 cases
with the smallest keys are kept. DotNetRandom below re-implements System.Random's seeded
generator, so this script selects the same cases.

  python code/experiments/intent_audit/sample_cases.py --out-dir results/intent_audit/annotation_sheets

Writes healthbench_50.jsonl and healthchat_50.jsonl (the sampled input rows, unchanged) and
annotation_turns.csv / annotation_cases.csv with empty annotation columns (format in README.md).
HealthChat rows come from data/evaluation/sample_test.jsonl, written by
code/tools/rebuild_healthchat_data.sh.
"""
import argparse
import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

TURN_COLUMNS = ["dataset", "case_id", "turn", "user_text", "label_source", "model_types", "node_content",
                "human_types", "missed_items", "missed_level", "hallucinated_items", "halluc_level", "notes"]
CASE_COLUMNS = ["dataset", "case_id", "specialty", "system_prompt", "all_user_turns", "early_leak",
                "leaked_content", "profile_fit", "profile_issues", "notes"]


class DotNetRandom:
    MBIG=2147483647; MSEED=161803398
    def __init__(self, seed):
        sa=[0]*56
        subtraction = self.MBIG if seed == -2147483648 else abs(seed)
        mj=self.MSEED-subtraction; sa[55]=mj; mk=1
        for i in range(1,55):
            ii=(21*i)%55; sa[ii]=mk; mk=mj-mk
            if mk<0: mk+=self.MBIG
            mj=sa[ii]
        for k in range(1,5):
            for i in range(1,56):
                sa[i]-=sa[1+(i+30)%55]
                if sa[i]<0: sa[i]+=self.MBIG
        self.sa=sa; self.inext=0; self.inextp=21
    def _internal(self):
        inext=self.inext+1
        if inext>=56: inext=1
        inextp=self.inextp+1
        if inextp>=56: inextp=1
        r=self.sa[inext]-self.sa[inextp]
        if r==self.MBIG: r-=1
        if r<0: r+=self.MBIG
        self.sa[inext]=r; self.inext=inext; self.inextp=inextp
        return r
    def next_double(self): return self._internal()*(1.0/self.MBIG)

def pick(rows, n, seed):
    rng = DotNetRandom(seed)
    keyed = [(rng.next_double(), r) for r in sorted(rows, key=lambda r: r[0]["id"])]
    keyed.sort(key=lambda x: x[0])
    return [r for _, r in keyed[:n]]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [(json.loads(line), line.rstrip("\r\n")) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--healthbench", default=str(REPO_ROOT / "data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl"))
    ap.add_argument("--healthchat", default=str(REPO_ROOT / "data/evaluation/sample_test.jsonl"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--out-dir", default="results/intent_audit/annotation_sheets")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sets = [("healthbench", pick(read_jsonl(args.healthbench), args.n, args.seed)),
            ("healthchat", pick(read_jsonl(args.healthchat), args.n, args.seed + 1))]
    for name, rows in sets:
        (out / f"{name}_{args.n}.jsonl").write_text("".join(raw + "\n" for _, raw in rows), encoding="utf-8")

    turn_rows, case_rows = [], []
    for name, rows in sets:
        is_hb = name == "healthbench"
        for c, _ in rows:
            user_turns = []
            for i, t in enumerate(c.get("turns") or []):
                if t.get("action") == "terminate":  # end-of-conversation turn, no disclosure
                    continue
                user_turns.append(f"[T{i + 1}] {t.get('user_text') or ''}")
                # HealthBench turn functions come from our LLM labeler and are audited for kappa;
                # HealthChat labels come from the source dataset and are not audited.
                turn_rows.append({
                    "dataset": name, "case_id": c["id"], "turn": i + 1, "user_text": t.get("user_text") or "",
                    "label_source": "pipeline_llm" if is_hb else "healthchat_source",
                    "model_types": "+".join(t.get("taxonomy_types") or []),
                    "node_content": t.get("node_content") or "",
                    "human_types": "" if is_hb else "N/A",
                })
            case_rows.append({"dataset": name, "case_id": c["id"], "specialty": c.get("specialty_en") or "",
                              "system_prompt": c.get("system_prompt") or "", "all_user_turns": "\n".join(user_turns)})
    for fname, cols, rows in [("annotation_turns.csv", TURN_COLUMNS, turn_rows),
                              ("annotation_cases.csv", CASE_COLUMNS, case_rows)]:
        with open(out / fname, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, quoting=csv.QUOTE_ALL, lineterminator="\r\n", restval="")
            w.writeheader()
            w.writerows(rows)
    print(f"HealthBench cases: {len(sets[0][1])}  HealthChat cases: {len(sets[1][1])}")
    print(f"Turn rows: {len(turn_rows)}  Case rows: {len(case_rows)}")


if __name__ == "__main__":
    main()
