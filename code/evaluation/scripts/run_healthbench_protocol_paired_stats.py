#!/usr/bin/env python3
"""Paired tests between HealthBench official and extractive protocol summaries."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


def load_scores(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    scores = {}
    for row in data.get("per_example") or []:
        if row.get("score") is None:
            continue
        prompt_id = str(row.get("prompt_id")).split(":", 1)[-1]
        scores[prompt_id] = float(row["score"])
    return scores


def paired_permutation_p(diffs: list[float], n_permutations: int, rng: random.Random) -> float | None:
    if not diffs:
        return None
    observed = abs(sum(diffs) / len(diffs))
    if observed == 0:
        return 1.0
    count = 0
    for _ in range(n_permutations):
        mean = sum(diff if rng.random() < 0.5 else -diff for diff in diffs) / len(diffs)
        if abs(mean) >= observed:
            count += 1
    return (count + 1) / (n_permutations + 1)


def paired_test(name: str, official_path: Path, extractive_path: Path, n_permutations: int, rng: random.Random) -> dict:
    official = load_scores(official_path)
    extractive = load_scores(extractive_path)
    common = sorted(set(official) & set(extractive))
    diffs = [extractive[key] - official[key] for key in common]
    result = {
        "name": name,
        "official_summary": str(official_path),
        "extractive_summary": str(extractive_path),
        "n_official": len(official),
        "n_extractive": len(extractive),
        "n_common": len(common),
        "official_mean_common": sum(official[key] for key in common) / len(common) if common else None,
        "extractive_mean_common": sum(extractive[key] for key in common) / len(common) if common else None,
        "mean_diff_extractive_minus_official": sum(diffs) / len(diffs) if diffs else None,
        "paired_permutation_p_two_sided": paired_permutation_p(diffs, n_permutations, rng),
    }
    if len(diffs) >= 2:
        try:
            from scipy import stats as scipy_stats

            result["paired_t_p_two_sided"] = float(scipy_stats.ttest_rel(
                [extractive[key] for key in common],
                [official[key] for key in common],
            ).pvalue)
            if any(diff != 0 for diff in diffs):
                result["wilcoxon_p_two_sided"] = float(scipy_stats.wilcoxon(diffs).pvalue)
            else:
                result["wilcoxon_p_two_sided"] = 1.0
        except Exception as exc:
            result["scipy_error"] = str(exc)
            result["paired_t_p_two_sided"] = None
            result["wilcoxon_p_two_sided"] = None
    return result


def holm(results: list[dict]) -> None:
    indexed = [
        (idx, result.get("paired_permutation_p_two_sided"))
        for idx, result in enumerate(results)
        if result.get("paired_permutation_p_two_sided") is not None and math.isfinite(float(result["paired_permutation_p_two_sided"]))
    ]
    indexed.sort(key=lambda item: float(item[1]))
    m = len(indexed)
    stopped = False
    for rank, (idx, p_value) in enumerate(indexed, start=1):
        threshold = 0.05 / (m - rank + 1)
        significant = (not stopped) and float(p_value) <= threshold
        if not significant:
            stopped = True
        results[idx]["holm_threshold_0.05"] = threshold
        results[idx]["significant_holm_0.05"] = significant


def write_md(path: Path, results: list[dict]) -> None:
    lines = [
        "# HealthBench Protocol Paired Tests",
        "",
        "| model | n common | official mean | extractive mean | diff | permutation p | Holm significant |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in results:
        lines.append(
            "| {name} | {n_common} | {official:.6f} | {extractive:.6f} | {diff:.6f} | {p:.6g} | {sig} |".format(
                name=row["name"],
                n_common=row["n_common"],
                official=row["official_mean_common"] if row["official_mean_common"] is not None else float("nan"),
                extractive=row["extractive_mean_common"] if row["extractive_mean_common"] is not None else float("nan"),
                diff=row["mean_diff_extractive_minus_official"] if row["mean_diff_extractive_minus_official"] is not None else float("nan"),
                p=row["paired_permutation_p_two_sided"] if row["paired_permutation_p_two_sided"] is not None else float("nan"),
                sig=row.get("significant_holm_0.05"),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", nargs=3, action="append", metavar=("NAME", "OFFICIAL", "EXTRACTIVE"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--md-output", required=True)
    parser.add_argument("--n-permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260815)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    results = [
        paired_test(name, Path(official), Path(extractive), args.n_permutations, rng)
        for name, official, extractive in args.pair
    ]
    holm(results)
    out = {"tests": results, "n_permutations": args.n_permutations}
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_md(Path(args.md_output), results)
    print(f"output={args.output}", flush=True)


if __name__ == "__main__":
    main()
