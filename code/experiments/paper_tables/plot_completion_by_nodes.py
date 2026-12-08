#!/usr/bin/env python3
"""Strict case completion as the disclosure plan grows (progression-behavior appendix figure).

Groups the 1,000 HealthBench cases by their number of disclosure items (1, 2, 3, 4, >=5) and plots
the share of cases whose items all score 5, with 95% Wilson intervals. Inputs are the DCS judgment
files (final_success.jsonl from code/evaluation/scripts/judge_final_dialogue_success.py).

  python code/experiments/paper_tables/plot_completion_by_nodes.py \
      --dcs UserLM-8B=PATH --dcs UserLM-9B=PATH --dcs PatientLM=PATH \
      --output-dir results/paper_tables
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


GROUPS = ("1", "2", "3", "4", r"$\geq$5")
COLORS = {
    "UserLM-8B": "#6B6B6B",
    "UserLM-9B": "#377EB8",
    "PatientLM": "#D55E00",
}
MARKERS = {"UserLM-8B": "o", "UserLM-9B": "s", "PatientLM": "D"}
LINESTYLES = {"UserLM-8B": "--", "UserLM-9B": "-.", "PatientLM": "-"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dcs", action="append", required=True, metavar="NAME=FINAL_SUCCESS_JSONL",
                        help="one per simulator, in legend order (UserLM-8B, UserLM-9B, PatientLM)")
    parser.add_argument("--output-dir", type=Path, default=Path("results/paper_tables"))
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_results(result_paths: dict[str, Path]) -> tuple[dict[str, list[int]], list[int]]:
    completed: dict[str, list[int]] = {}
    counts: list[int] | None = None
    reference_ids: set[str] | None = None

    for model, path in result_paths.items():
        rows = read_jsonl(path)
        case_ids = {row["id"] for row in rows}
        if len(rows) != 1000 or len(case_ids) != 1000:
            raise ValueError(f"{model} does not contain 1,000 unique cases")
        if sum(len(row["node_judgments"]) for row in rows) != 2616:
            raise ValueError(f"{model} does not contain exactly 2,616 item judgments")

        if reference_ids is None:
            reference_ids = case_ids
        elif case_ids != reference_ids:
            raise ValueError(f"{model} is not aligned to the same cases")

        grouped: dict[str, list[bool]] = defaultdict(list)
        for row in rows:
            judgments = row["node_judgments"]

            n_items = len(judgments)
            group = str(n_items) if n_items < 5 else r"$\geq$5"
            grouped[group].append(
                all(judgment.get("score") == 5 for judgment in judgments)
            )

        model_counts = [len(grouped[group]) for group in GROUPS]
        if counts is None:
            counts = model_counts
        elif model_counts != counts:
            raise ValueError(f"{model} has inconsistent item-count groups")
        completed[model] = [sum(grouped[group]) for group in GROUPS]

    assert counts is not None
    return completed, counts


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * ((proportion * (1 - proportion) / total + z * z / (4 * total**2)) ** 0.5) / denominator
    return 100 * (center - margin), 100 * (center + margin)


def render(output_dir: Path, completed: dict[str, list[int]], counts: list[int]) -> Path:
    sns.set_theme(
        context="paper",
        style="whitegrid",
        rc={
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        },
    )

    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    x = list(range(len(GROUPS)))
    summary: dict[str, list[float]] = {}

    for model in completed:
        rates = [100 * successes / total for successes, total in zip(completed[model], counts)]
        intervals = [wilson_interval(successes, total) for successes, total in zip(completed[model], counts)]
        lower = [interval[0] for interval in intervals]
        upper = [interval[1] for interval in intervals]
        summary[model] = rates

        ax.fill_between(x, lower, upper, color=COLORS[model], alpha=0.09, linewidth=0)
        ax.plot(
            x,
            rates,
            label=model,
            color=COLORS[model],
            marker=MARKERS[model],
            linestyle=LINESTYLES[model],
            linewidth=1.5 if model == "PatientLM" else 1.2,
            markersize=4.2,
            markeredgecolor="white",
            markeredgewidth=0.45,
            zorder=3,
        )

    ax.set_xlim(-0.12, len(GROUPS) - 0.88)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xticks(x, GROUPS)
    ax.set_xlabel("Number of disclosure items", labelpad=2)
    ax.set_ylabel("Complete cases (%)", labelpad=2)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color="#D9DDE3", linewidth=0.55)
    sns.despine(ax=ax)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        columnspacing=0.9,
        handlelength=2.2,
        handletextpad=0.35,
        borderaxespad=0,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "completion_by_semantic_nodes.pdf"
    png_path = output_dir / "completion_by_semantic_nodes.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)

    print(json.dumps({"counts": counts, "completion_rates": summary}, indent=2))
    print(f"Wrote {pdf_path}")
    print(f"Wrote {png_path}")
    return pdf_path


def main() -> None:
    args = parse_args()
    paths = {name: Path(path) for name, path in (spec.split("=", 1) for spec in args.dcs)}
    completed, counts = load_results(paths)
    render(args.output_dir, completed, counts)


if __name__ == "__main__":
    main()
