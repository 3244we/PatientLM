#!/usr/bin/env python3
"""Judge-robustness table: DCS and IA under the original Qwen3.6-27B judge and under Muse-Glimmer-30B.

For every simulator:
  * DCS under each judge (mean of per-dialogue item averages) and item-level agreement between the judges
    (exact match, |diff| <= 1, quadratic-weighted kappa, Pearson r);
  * IA under each judge (adherent rate over the 1,000 probes).
Across simulators:
  * paired DCS differences (reference simulator minus each other simulator, plus any --pair A,B) under each judge,
    with 95% paired bootstrap CIs over the 1,000 cases (10,000 resamples, seed 0);
  * the DCS ranking under each judge.

Usage:
  python summarize_judge_robustness.py --qwen-dcs-root DIR --muse-dcs-root DIR --qwen-ia FILE ... --muse-ia FILE ... \
      [--dcs-subdir LABEL=SUBDIR ...] [--ia-kind LABEL=MODEL_KIND ...] --pair Qwen3.6-27B,GPT-5.4
"""

from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from judge_inputs import add_args, adherent_map, dcs_paths, ia_kinds, load_ia_rows, load_jsonl  # noqa: E402

TABLE_ORDER = ["Qwen3.6-27B", "GPT-5.4", "UserLM-8B", "PatientSimulator", "UserLM-9B", "PatientLM"]


def load(path: Path) -> dict[str, dict]:
    return {str(r["id"]): r for r in load_jsonl(path)}


def qwk(a: list[int], b: list[int], k: int = 6) -> float:
    n = len(a)
    o = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        o[x][y] += 1
    ha = [sum(o[i]) for i in range(k)]
    hb = [sum(o[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * o[i][j]
            den += w * ha[i] * hb[j] / n
    return 1 - num / den if den else float("nan")


def pearson(a, b) -> float:
    ma, mb = st.mean(a), st.mean(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va = sum((x - ma) ** 2 for x in a) ** 0.5
    vb = sum((y - mb) ** 2 for y in b) ** 0.5
    return cov / (va * vb) if va and vb else float("nan")


def boot_ci(diffs: list[float], n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    m = len(diffs)
    means = sorted(sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(p)
    p.add_argument("--reference", default="PatientLM", help="simulator whose paired DCS margins are reported")
    p.add_argument("--pair", action="append", default=[], metavar="A,B", help="extra paired DCS difference A - B")
    p.add_argument("--output", default="", help="optional JSON output")
    args = p.parse_args()

    paths, kinds = dcs_paths(args), ia_kinds(args)
    q_ia = adherent_map(load_ia_rows(args.qwen_ia))
    m_ia = adherent_map(load_ia_rows(args.muse_ia))
    data, rows = {}, {}
    for label in TABLE_ORDER:
        qp, mp = paths[label]
        q, m = load(qp), load(mp)
        ids = sorted(m)
        assert set(ids) == set(q), f"{label}: the two judges cover different dialogues"
        ms, qs = [], []
        for i in ids:
            mn, qn = m[i]["node_judgments"], q[i]["node_judgments"]
            assert len(mn) == len(qn), (label, i)
            for a, b in zip(mn, qn):
                assert a["node_content"] == b["node_content"], (label, i)
                ms.append(int(a["score"]))
                qs.append(int(b["score"]))
        data[label] = {i: (q[i]["dialogue_score"], m[i]["dialogue_score"]) for i in ids}
        kind = kinds[label]
        qi = [v for (k, _), v in q_ia.items() if k == kind]
        mi = [v for (k, _), v in m_ia.items() if k == kind]
        rows[label] = {
            "n_dialogues": len(ids), "n_items": len(ms),
            "dcs_qwen": st.mean(v[0] for v in data[label].values()),
            "dcs_muse": st.mean(v[1] for v in data[label].values()),
            "ia_qwen": sum(qi) / len(qi) if qi else None, "ia_muse": sum(mi) / len(mi) if mi else None,
            "ia_n_qwen": len(qi), "ia_n_muse": len(mi),
            "item_exact": sum(a == b for a, b in zip(ms, qs)) / len(ms),
            "item_within1": sum(abs(a - b) <= 1 for a, b in zip(ms, qs)) / len(ms),
            "item_qwk": qwk(qs, ms), "item_pearson": pearson(qs, ms),
        }

    fmt = lambda v: "--" if v is None else f"{v:.3f}"  # noqa: E731
    print("| Simulator | DCS (Qwen) | DCS (Muse) | IA (Qwen) | IA (Muse) |")
    print("|---|---|---|---|---|")
    for label, r in rows.items():
        print(f"| {label} | {r['dcs_qwen']:.3f} | {r['dcs_muse']:.3f} | {fmt(r['ia_qwen'])} | {fmt(r['ia_muse'])} |")
    print("\nItem-level agreement between the judges (DCS)")
    print("| Simulator | dialogues | items | exact | within 1 | QWK | Pearson |")
    print("|---|---|---|---|---|---|---|")
    for label, r in rows.items():
        print(f"| {label} | {r['n_dialogues']} | {r['n_items']} | {r['item_exact']:.3f} | {r['item_within1']:.3f} | "
              f"{r['item_qwk']:.3f} | {r['item_pearson']:.3f} |")

    pairs = [(args.reference, label) for label in TABLE_ORDER if label != args.reference]
    pairs += [tuple(x.split(",", 1)) for x in args.pair]
    diffs_out = []
    print("\n| Paired DCS difference | Qwen judge [95% CI] | Muse judge [95% CI] |")
    print("|---|---|---|")
    for a, b in pairs:
        ids = sorted(set(data[a]) & set(data[b]))
        cells, rec = [], {"a": a, "b": b}
        for j, judge in ((0, "qwen"), (1, "muse")):
            diffs = [data[a][i][j] - data[b][i][j] for i in ids]
            lo, hi = boot_ci(diffs)
            cells.append(f"{st.mean(diffs):+.3f} [{lo:+.3f}, {hi:+.3f}]")
            rec[judge] = {"mean": st.mean(diffs), "ci95": [lo, hi]}
        diffs_out.append(rec)
        print(f"| {a} - {b} | {cells[0]} | {cells[1]} |")
    for j, name in ((0, "Qwen"), (1, "Muse")):
        rank = sorted(data, key=lambda k: -st.mean(v[j] for v in data[k].values()))
        print(f"\nDCS ranking ({name} judge): " + " > ".join(rank))
    for key, name in (("ia_qwen", "Qwen"), ("ia_muse", "Muse")):
        rank = sorted(rows, key=lambda k: -(rows[k][key] or 0))
        print(f"IA ranking ({name} judge): " + " > ".join(rank))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps({"simulators": rows, "paired_dcs": diffs_out}, indent=2) + "\n")


if __name__ == "__main__":
    main()
