#!/usr/bin/env python3
"""HealthBench original vs interactive scores on the faithful subset.

A case enters the subset when, for all three assistants, the Muse judgment is parseable and
marks the trajectory as both request- and fact-faithful, and the original request is aligned
to exactly one simulated turn. For each assistant the script reports the mean original and
interactive scores on the subset, the difference (interactive - original) with a 95% bootstrap
CI (10,000 resamples, seed 1), the two-sided paired sign-flip permutation p value
(10,000 permutations, seed 0) with Holm correction across the three assistants, and the
difference on all cases judged for all three assistants. The pooled row averages the three
assistants' per-case differences.

  python code/experiments/faithful_subset/analyze_faithful_subset.py \\
      --inputs code/experiments/faithful_subset/inputs.example.json \\
      --judgments results/faithful_subset/judgments_shard*.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import jl, load_inputs, per_case_scores, perm_p  # noqa: E402


def ci(d, seed=1):
    rng = random.Random(seed)
    ms = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(10000))
    return ms[250], ms[9750]


def holm(pvals: dict[str, float]) -> dict[str, float]:
    order = sorted(pvals, key=pvals.get)
    out, running = {}, 0.0
    for r, k in enumerate(order):
        running = max(running, min(1.0, pvals[k] * (len(order) - r)))
        out[k] = running
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True, help="JSON file listing the input files (see inputs.example.json)")
    ap.add_argument("--judgments", nargs="+", required=True, help="judgment shards from judge_faithfulness_muse.py")
    ap.add_argument("--output", default="results/faithful_subset/report.md")
    ap.add_argument("--subset-output", default="results/faithful_subset/faithful_subset_ids.json")
    a = ap.parse_args()

    cfg = load_inputs(a.inputs)
    models = list(cfg["assistants"])
    S = per_case_scores(cfg)
    J = {}
    for p in a.judgments:
        for r in jl(Path(p)):
            J[(r["prompt_id"], r["assistant"])] = r
    faithful = {k: bool(r["parse_ok"] and r["request_faithful"] and r["facts_faithful"]) for k, r in J.items()}
    single = {k: r["n_aligned"] == 1 for k, r in J.items()}
    cases = sorted({k[0] for k in J if all((k[0], m) in J for m in models)})
    Sall = [p for p in cases if all(faithful[(p, m)] for m in models)]
    Sprim = [p for p in Sall if all(single[(p, m)] for m in models)]

    L = ["# Faithfulness-controlled protocol comparison", "",
         f"judged trajectories: {len(J)}; parse failures: {sum(not r['parse_ok'] for r in J.values())}; "
         f"cases judged for all assistants: {len(cases)}"]
    for m in models:
        ks = [(p, m) for p in cases]
        L.append(f"- {m}: faithful {sum(faithful[k] for k in ks)}/{len(ks)}, single-aligned {sum(single[k] for k in ks)}")
    L.append(f"- all three faithful: {len(Sall)}; all three faithful and single-aligned (faithful subset): {len(Sprim)}")

    diffs = {m: [S[m]["si"][p] - S[m]["so"][p] for p in Sprim] for m in models}
    pooled = [st.mean(S[m]["si"][p] - S[m]["so"][p] for m in models) for p in Sprim]
    raw_p = {m: perm_p(diffs[m]) for m in models}
    holm_p = holm(raw_p)
    all_diff = {m: st.mean(S[m]["si"][p] - S[m]["so"][p] for p in cases) for m in models}
    all_pooled = st.mean(st.mean(S[m]["si"][p] - S[m]["so"][p] for m in models) for p in cases)

    L += ["", f"## Faithful subset (n={len(Sprim)})", "",
          "| Assistant | Original | Interactive | Delta [95% CI] | perm p | Holm p | "
          f"Delta (all {len(cases)}) |",
          "|---|---:|---:|---|---:|---:|---:|"]
    for m in models:
        lo, hi = ci(diffs[m])
        L.append(f"| {m} | {st.mean(S[m]['so'][p] for p in Sprim):.3f} | {st.mean(S[m]['si'][p] for p in Sprim):.3f} | "
                 f"{st.mean(diffs[m]):+.3f} [{lo:+.3f}, {hi:+.3f}] | {raw_p[m]:.4f} | {holm_p[m]:.3f} | {all_diff[m]:+.3f} |")
    lo, hi = ci(pooled)
    po = st.mean(st.mean(S[m]["so"][p] for m in models) for p in Sprim)
    pi = st.mean(st.mean(S[m]["si"][p] for m in models) for p in Sprim)
    L.append(f"| Pooled | {po:.3f} | {pi:.3f} | {st.mean(pooled):+.3f} [{lo:+.3f}, {hi:+.3f}] | "
             f"{perm_p(pooled):.4f} | (single test) | {all_pooled:+.3f} |")
    L.append(f"\nPooled relative change on the subset: {100 * (pi - po) / po:+.1f}%")

    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text("\n".join(L) + "\n", encoding="utf-8")
    Path(a.subset_output).write_text(json.dumps({"faithful_subset": Sprim, "all_three_faithful": Sall}, indent=1) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
