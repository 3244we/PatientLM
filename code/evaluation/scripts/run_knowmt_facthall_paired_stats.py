#!/usr/bin/env python3
"""Paired statistical tests for KnowMT official Fact/Hall result JSON files."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

try:
    from scipy import stats as scipy_stats  # type: ignore
except Exception:  # pragma: no cover
    scipy_stats = None


def load_result(path: Path, metric: str) -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    for sample in data.get("samples") or []:
        sample_id = str(sample.get("sample_id") or "").strip()
        value = (sample.get("evaluation") or {}).get(metric)
        if not sample_id:
            continue
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(score):
            out[sample_id] = score
    return out


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def bootstrap_ci(diffs: list[float], n_bootstrap: int, rng: random.Random) -> list[float | None]:
    if not diffs:
        return [None, None]
    draws = []
    n = len(diffs)
    for _ in range(n_bootstrap):
        draws.append(mean([diffs[rng.randrange(n)] for _ in range(n)]))
    draws.sort()
    lo = draws[int(0.025 * (len(draws) - 1))]
    hi = draws[int(0.975 * (len(draws) - 1))]
    return [lo, hi]


def paired_permutation_p(diffs: list[float], n_permutations: int, rng: random.Random) -> float | None:
    if not diffs:
        return None
    obs = abs(mean(diffs))
    if obs == 0:
        return 1.0
    hits = 0
    n = len(diffs)
    for _ in range(n_permutations):
        sampled = [diff if rng.randrange(2) else -diff for diff in diffs]
        if abs(mean(sampled)) >= obs:
            hits += 1
    return (hits + 1) / (n_permutations + 1)


def holm_adjust(pairs: list[tuple[int, float | None]]) -> dict[int, tuple[float | None, bool | None]]:
    valid = [(idx, p) for idx, p in pairs if p is not None and math.isfinite(float(p))]
    valid.sort(key=lambda item: float(item[1]))
    m = len(valid)
    adjusted_raw: dict[int, float] = {}
    running = 0.0
    for rank, (idx, p) in enumerate(valid, start=1):
        adj = min(1.0, float(p) * (m - rank + 1))
        running = max(running, adj)
        adjusted_raw[idx] = running
    return {
        idx: (adjusted_raw.get(idx), adjusted_raw.get(idx, 1.0) <= 0.05 if idx in adjusted_raw else None)
        for idx, _ in pairs
    }


def condition_path(base_dir: Path, facthall_dir: str, model: str, protocol: str) -> Path:
    return base_dir / facthall_dir / f"{model}_{protocol}_official_facthall.json"


def paired_test(
    name: str,
    direction: str,
    a_name: str,
    b_name: str,
    a_scores: dict[str, float],
    b_scores: dict[str, float],
    rng: random.Random,
    n_bootstrap: int,
    n_permutations: int,
) -> dict[str, Any]:
    common = sorted(set(a_scores) & set(b_scores))
    diffs = [a_scores[sid] - b_scores[sid] for sid in common]
    result: dict[str, Any] = {
        "name": name,
        "direction": direction,
        "n": len(common),
        "a": a_name,
        "b": b_name,
        "mean_a": mean([a_scores[sid] for sid in common]),
        "mean_b": mean([b_scores[sid] for sid in common]),
        "mean_diff": mean(diffs),
        "sd_diff": statistics.stdev(diffs) if len(diffs) >= 2 else None,
        "bootstrap_95ci_mean_diff": bootstrap_ci(diffs, n_bootstrap, rng),
        "paired_permutation_p_two_sided": paired_permutation_p(diffs, n_permutations, rng),
    }
    if scipy_stats is not None and len(diffs) >= 2:
        try:
            result["paired_t_p_two_sided"] = float(scipy_stats.ttest_rel(
                [a_scores[sid] for sid in common],
                [b_scores[sid] for sid in common],
                nan_policy="omit",
            ).pvalue)
        except Exception:
            result["paired_t_p_two_sided"] = None
        try:
            result["wilcoxon_p_two_sided"] = float(scipy_stats.wilcoxon(diffs).pvalue)
        except Exception:
            result["wilcoxon_p_two_sided"] = None
    return result


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_md(path: Path, data: dict[str, Any]) -> None:
    lines = ["# KnowMT Official Fact/Hall Paired Tests", ""]
    lines.append(f"- base_dir: `{data['base_dir']}`")
    lines.append(f"- facthall_dir: `{data['facthall_dir']}`")
    lines.append(f"- common samples across all loaded conditions: {data['n_common_samples_all_conditions']}")
    lines.append("")
    for metric, block in data["metrics"].items():
        lines.append(f"## {metric}")
        lines.append("")
        for key, value in block["condition_means"].items():
            lines.append(f"- {key}: {value:.6f}")
        lines.append("")
        lines.append("| test | n | mean diff | 95% CI | permutation p | Holm p | sig |")
        lines.append("| --- | ---: | ---: | --- | ---: | ---: | --- |")
        for test in block["tests"]:
            ci = test.get("bootstrap_95ci_mean_diff") or [None, None]
            ci_text = "n/a" if ci[0] is None else f"[{ci[0]:.6f}, {ci[1]:.6f}]"
            p = test.get("paired_permutation_p_two_sided")
            hp = test.get("holm_adjusted_permutation_p")
            lines.append(
                f"| {test['name']} | {test['n']} | {test['mean_diff']:.6f} | {ci_text} | "
                f"{p:.6g} | {hp:.6g} | {test.get('significant_holm_0.05')} |"
            )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--facthall-dir", default="facthall_official_fullsim")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--protocols", nargs="+", default=["original", "extractive"])
    parser.add_argument("--metrics", nargs="+", default=["F1_fact", "F1_hall"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--md-output", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--n-permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260813)
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    rng = random.Random(args.seed)
    by_metric: dict[str, dict[str, dict[str, float]]] = {}
    missing: list[str] = []
    loaded_condition_ids: list[set[str]] = []

    for metric in args.metrics:
        metric_scores: dict[str, dict[str, float]] = {}
        for model, protocol in itertools.product(args.models, args.protocols):
            path = condition_path(base_dir, args.facthall_dir, model, protocol)
            if not path.exists():
                missing.append(str(path))
                continue
            key = f"{model}_{protocol}"
            scores = load_result(path, metric)
            if scores:
                metric_scores[key] = scores
                loaded_condition_ids.append(set(scores))
        by_metric[metric] = metric_scores

    common_all = set.intersection(*loaded_condition_ids) if loaded_condition_ids else set()
    output: dict[str, Any] = {
        "base_dir": str(base_dir),
        "facthall_dir": args.facthall_dir,
        "models": args.models,
        "protocols": args.protocols,
        "missing_result_files": sorted(set(missing)),
        "n_common_samples_all_conditions": len(common_all),
        "holm_scope": "within_metric",
        "metrics": {},
    }

    for metric, metric_scores in by_metric.items():
        condition_means = {key: mean(list(scores.values())) for key, scores in metric_scores.items()}
        tests: list[dict[str, Any]] = []
        for model in args.models:
            if len(args.protocols) < 2:
                continue
            a_key = f"{model}_{args.protocols[0]}"
            b_key = f"{model}_{args.protocols[1]}"
            if a_key in metric_scores and b_key in metric_scores:
                tests.append(paired_test(
                    name=f"{model}: {args.protocols[0]} vs {args.protocols[1]}",
                    direction=f"{args.protocols[0]} - {args.protocols[1]}",
                    a_name=a_key,
                    b_name=b_key,
                    a_scores=metric_scores[a_key],
                    b_scores=metric_scores[b_key],
                    rng=rng,
                    n_bootstrap=args.n_bootstrap,
                    n_permutations=args.n_permutations,
                ))
        for protocol in args.protocols:
            for a_model, b_model in itertools.combinations(args.models, 2):
                a_key = f"{a_model}_{protocol}"
                b_key = f"{b_model}_{protocol}"
                if a_key in metric_scores and b_key in metric_scores:
                    tests.append(paired_test(
                        name=f"{protocol}: {a_model} vs {b_model}",
                        direction=f"{a_model} - {b_model}",
                        a_name=a_key,
                        b_name=b_key,
                        a_scores=metric_scores[a_key],
                        b_scores=metric_scores[b_key],
                        rng=rng,
                        n_bootstrap=args.n_bootstrap,
                        n_permutations=args.n_permutations,
                    ))
        adjusted = holm_adjust([(i, test.get("paired_permutation_p_two_sided")) for i, test in enumerate(tests)])
        for i, test in enumerate(tests):
            test["metric"] = metric
            test["holm_adjusted_permutation_p"] = adjusted[i][0]
            test["significant_holm_0.05"] = adjusted[i][1]
        output["metrics"][metric] = {
            "condition_means": condition_means,
            "n_conditions": len(metric_scores),
            "tests": tests,
        }

    write_json(Path(args.output), output)
    write_md(Path(args.md_output), output)
    print(json.dumps({"output": args.output, "md_output": args.md_output}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
