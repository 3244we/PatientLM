#!/usr/bin/env python3
"""kNN label-entropy diagnostic for PatientLM controller decisions.

This script estimates how mixed the gold action labels are in local embedding
neighborhoods. It is meant as a diagnostic for difficult minority classes such
as `keep`, not as a replacement for the held-out controller metrics.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

ACTIONS = ["keep", "pop", "terminate"]
ACTION_TO_ID = {a: i for i, a in enumerate(ACTIONS)}
_CONTROLLER_OUTPUT = (
    Path(__file__).resolve().parents[2] / "code" / "data_generation" / "output"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-glob",
        default=str(
            _CONTROLLER_OUTPUT
            / "eval_controller_node_ctrl_raw_filtered_qwen36_full_4proc8gpu_s*"
            / "raw_responses.jsonl"
        ),
        help="Glob for controller raw_responses.jsonl shards. Used for prompts.",
    )
    parser.add_argument(
        "--results-glob",
        default=str(
            _CONTROLLER_OUTPUT
            / "eval_controller_node_ctrl_raw_filtered_qwen36_full_4proc8gpu_s*"
            / "results.jsonl"
        ),
        help="Glob for controller results.jsonl shards. Used to define the official evaluated sample set.",
    )
    parser.add_argument(
        "--out-dir",
        default="",
        help="Output directory. Defaults to a timestamped code/data_generation/output directory.",
    )
    parser.add_argument("--model", default="all-MiniLM-L6-v2", help="SentenceTransformer model name/path.")
    parser.add_argument("--k", type=int, default=20, help="Number of nearest neighbors excluding self.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda", help="SentenceTransformer device, e.g. cuda or cpu.")
    parser.add_argument("--max-chars", type=int, default=6000, help="Maximum text chars per record.")
    parser.add_argument(
        "--include-invalid-json",
        action="store_true",
        help="Include invalid controller JSON predictions in controller metric summaries.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        default=True,
        help="Force HuggingFace offline mode. Enabled by default.",
    )
    return parser.parse_args()


def iter_jsonl(paths: Sequence[str]) -> Iterable[dict]:
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Bad JSON in {p}:{line_no}: {exc}") from exc
                row["_source_file"] = p
                row["_source_line"] = line_no
                yield row


def record_key(row: dict) -> tuple:
    return (
        str(row.get("id", "")),
        int(row.get("turn") or -1),
        str(row.get("gold_action", "")),
        str(row.get("node_type", "")),
        int(row.get("pending_node_idx") if row.get("pending_node_idx") is not None else -999),
        bool(row.get("is_terminal_step")),
    )


def load_official_result_rows(paths: Sequence[str], include_invalid_json: bool) -> Tuple[List[dict], int]:
    rows = []
    skipped = 0
    for row in iter_jsonl(paths):
        if row.get("skipped_evaluation"):
            skipped += 1
            continue
        gold = row.get("gold_action")
        if gold not in ACTION_TO_ID:
            continue
        if not include_invalid_json and row.get("valid_json") is False:
            continue
        pred = row.get("pred_action")
        if pred not in ACTION_TO_ID:
            pred = "invalid"
        row = dict(row)
        row["pred_action"] = pred
        rows.append(row)
    return rows, skipped


def extract_section(prompt: str, start: str, end_markers: Sequence[str]) -> str:
    if not prompt or start not in prompt:
        return ""
    chunk = prompt.split(start, 1)[1]
    end_positions = [chunk.find(m) for m in end_markers if m in chunk]
    if end_positions:
        chunk = chunk[: min(pos for pos in end_positions if pos >= 0)]
    return chunk.strip()


def compact_text(row: dict, max_chars: int) -> str:
    prompt = row.get("user_prompt") or ""
    profile = extract_section(
        prompt,
        "Patient Simulator Profile:",
        [
            "\n\nInteraction rules:",
            "\n\nReleased Semantic Units",
            "\n\nNext Pending Semantic Unit",
        ],
    )
    interaction_rules = extract_section(
        prompt,
        "Interaction rules:",
        ["\n\nReleased Semantic Units", "\n\nLast Released Semantic Unit"],
    )
    history = extract_section(
        prompt,
        "Conversation History before this patient turn:",
        ["\n\nDecision policy:", "\n\nAvailable Actions:"],
    )
    runtime = extract_section(
        prompt,
        "Runtime State:",
        ["\n\nPatient Simulator Profile:"],
    )
    next_pending = extract_section(
        prompt,
        "Next Pending Semantic Unit:",
        ["\n\nNext Pending Node Context:"],
    )

    parts = [
        f"specialty: {row.get('specialty', '')}",
        f"turn: {row.get('turn', '')}",
        f"terminal_step: {row.get('is_terminal_step', '')}",
        f"node_type: {row.get('node_type', '')}",
        f"is_end_node: {row.get('is_end_node', '')}",
        f"taxonomy_codes: {' '.join(row.get('turn_taxonomy_codes') or [])}",
        f"taxonomy_categories: {' '.join(row.get('turn_taxonomy_categories') or [])}",
        f"runtime: {runtime}",
        f"profile: {profile}",
        f"interaction_rules: {interaction_rules}",
        f"released_or_pending_node: {row.get('node_content', '')}",
        f"next_pending: {next_pending}",
        f"last_node_context: {row.get('last_released_controller_prompt', '')}",
        f"next_node_context: {row.get('next_node_controller_prompt', '')}",
        f"terminal_context: {row.get('terminal_controller_prompt', '')}",
        f"history: {history}",
    ]
    text = "\n".join(p for p in parts if p and not p.endswith(": "))
    text = re.sub(r"\s+", " ", text).strip()
    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars]
    return text


def load_records(
    raw_paths: Sequence[str],
    official_rows: Sequence[dict],
    max_chars: int,
) -> Tuple[List[dict], int]:
    needed = Counter(record_key(r) for r in official_rows)
    prompt_buckets: Dict[tuple, List[dict]] = defaultdict(list)
    for raw in iter_jsonl(raw_paths):
        key = record_key(raw)
        if needed[key] <= 0:
            continue
        if len(prompt_buckets[key]) >= needed[key]:
            continue
        text = compact_text(raw, max_chars=max_chars)
        if not text:
            continue
        prompt_buckets[key].append(
            {
                "text": text,
                "source_file": raw.get("_source_file", ""),
                "source_line": raw.get("_source_line", ""),
            }
        )

    used = Counter()
    records = []
    unmatched = 0
    for row in official_rows:
        key = record_key(row)
        bucket = prompt_buckets.get(key, [])
        idx = used[key]
        if idx < len(bucket):
            prompt_info = bucket[idx]
            used[key] += 1
            text = prompt_info["text"]
            source_file = prompt_info["source_file"]
            source_line = prompt_info["source_line"]
        else:
            unmatched += 1
            text = compact_text(row, max_chars=max_chars)
            source_file = row.get("_source_file", "")
            source_line = row.get("_source_line", "")
        if not text:
            unmatched += 1
            continue
        records.append(
            {
                "id": row.get("id", ""),
                "source_file": source_file,
                "source_line": source_line,
                "turn": row.get("turn", ""),
                "specialty": row.get("specialty", ""),
                "node_type": row.get("node_type", ""),
                "is_terminal_step": bool(row.get("is_terminal_step")),
                "gold_action": row.get("gold_action"),
                "pred_action": row.get("pred_action"),
                "valid_json": bool(row.get("valid_json", True)),
                "taxonomy_categories": ";".join(row.get("turn_taxonomy_categories") or []),
                "taxonomy_codes": ";".join(row.get("turn_taxonomy_codes") or []),
                "node_content": row.get("node_content", ""),
                "text": text,
            }
        )
    return records, unmatched


def entropy_from_counts(counts: Sequence[int]) -> Tuple[float, float]:
    total = sum(counts)
    if total <= 0:
        return 0.0, 0.0
    ent = 0.0
    for c in counts:
        if c:
            p = c / total
            ent -= p * math.log(p)
    norm = ent / math.log(len(ACTIONS))
    return ent, norm


def classification_metrics(gold: Sequence[str], pred: Sequence[str]) -> dict:
    out = {}
    total = len(gold)
    correct = sum(1 for g, p in zip(gold, pred) if g == p)
    out["accuracy"] = correct / total if total else 0.0
    f1s = []
    for action in ACTIONS:
        tp = sum(1 for g, p in zip(gold, pred) if g == action and p == action)
        fp = sum(1 for g, p in zip(gold, pred) if g != action and p == action)
        fn = sum(1 for g, p in zip(gold, pred) if g == action and p != action)
        support = sum(1 for g in gold if g == action)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        out[f"{action}_precision"] = precision
        out[f"{action}_recall"] = recall
        out[f"{action}_f1"] = f1
        out[f"{action}_support"] = support
    out["macro_f1"] = sum(f1s) / len(f1s)
    return out


def pop_binary_metrics(gold: Sequence[str], pred: Sequence[str]) -> dict:
    tp = sum(1 for g, p in zip(gold, pred) if g == "pop" and p == "pop")
    fp = sum(1 for g, p in zip(gold, pred) if g != "pop" and p == "pop")
    tn = sum(1 for g, p in zip(gold, pred) if g != "pop" and p != "pop")
    fn = sum(1 for g, p in zip(gold, pred) if g == "pop" and p != "pop")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": (tp + tn) / (tp + fp + tn + fn) if tp + fp + tn + fn else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2,
    }


def best_binary_f1(scores: np.ndarray, gold_positive: np.ndarray) -> dict:
    order = np.argsort(-scores)
    sorted_gold = gold_positive[order].astype(np.int64)
    total_pos = int(sorted_gold.sum())
    if total_pos == 0:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0, "threshold": 1.0, "predicted_positive": 0}
    tp = np.cumsum(sorted_gold)
    rank = np.arange(1, len(sorted_gold) + 1)
    precision = tp / rank
    recall = tp / total_pos
    denom = precision + recall
    f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    best_idx = int(np.argmax(f1))
    return {
        "f1": float(f1[best_idx]),
        "precision": float(precision[best_idx]),
        "recall": float(recall[best_idx]),
        "threshold": float(scores[order[best_idx]]),
        "predicted_positive": int(best_idx + 1),
    }


def summarize_bins(rows: List[dict], gold: List[str], pred: List[str], key: str, n_bins: int = 3) -> List[dict]:
    values = np.array([r[key] for r in rows], dtype=np.float64)
    quantiles = np.quantile(values, np.linspace(0, 1, n_bins + 1))
    # Keep labels stable even when quantile boundaries tie.
    labels = ["low", "mid", "high"] if n_bins == 3 else [f"bin{i}" for i in range(n_bins)]
    summaries = []
    for i, label in enumerate(labels):
        lo = quantiles[i]
        hi = quantiles[i + 1]
        if i == 0:
            mask = values <= hi
        elif i == n_bins - 1:
            mask = values > lo
        else:
            mask = (values > lo) & (values <= hi)
        idx = np.where(mask)[0].tolist()
        if not idx:
            continue
        g = [gold[j] for j in idx]
        p = [pred[j] for j in idx]
        m = classification_metrics(g, p)
        label_counts = Counter(g)
        summaries.append(
            {
                "bin": label,
                "n": len(idx),
                "entropy_min": float(values[idx].min()),
                "entropy_max": float(values[idx].max()),
                "entropy_mean": float(values[idx].mean()),
                "keep_rate": label_counts["keep"] / len(idx),
                "pop_rate": label_counts["pop"] / len(idx),
                "terminate_rate": label_counts["terminate"] / len(idx),
                "controller_accuracy": m["accuracy"],
                "controller_macro_f1": m["macro_f1"],
                "controller_keep_f1": m["keep_f1"],
                "controller_keep_precision": m["keep_precision"],
                "controller_keep_recall": m["keep_recall"],
                "keep_support": m["keep_support"],
            }
        )
    return summaries


def write_csv(path: Path, rows: List[dict], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def fmt(x: float) -> str:
    return f"{x:.4f}"


def main() -> None:
    args = parse_args()
    if args.offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    paths = sorted(glob.glob(args.raw_glob))
    if not paths:
        raise SystemExit(f"No files matched --raw-glob: {args.raw_glob}")
    result_paths = sorted(glob.glob(args.results_glob))
    if not result_paths:
        raise SystemExit(f"No files matched --results-glob: {args.results_glob}")

    official_rows, skipped_results = load_official_result_rows(
        result_paths, include_invalid_json=args.include_invalid_json
    )
    official_total = len(official_rows)

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = _CONTROLLER_OUTPUT / f"controller_knn_entropy_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    records, unmatched = load_records(
        paths,
        official_rows=official_rows,
        max_chars=args.max_chars,
    )
    if unmatched:
        print(f"WARNING: {unmatched} official result records were not matched to raw prompts")
    if len(records) != official_total:
        print(f"WARNING: official_total={official_total}, matched_records={len(records)}")
    if len(records) <= args.k:
        raise SystemExit(f"Need more records than k={args.k}; got {len(records)}")

    print(f"Official evaluated records: {official_total} (skipped results: {skipped_results})")
    print(f"Loaded {len(records)} matched raw prompt records from {len(paths)} raw shards")
    print(f"Encoding with {args.model} on {args.device}")
    model = SentenceTransformer(args.model, device=args.device)
    texts = [r["text"] for r in records]
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    sims, nbrs = index.search(embeddings, args.k + 1)

    gold = [r["gold_action"] for r in records]
    pred = [r["pred_action"] for r in records]
    gold_ids = np.array([ACTION_TO_ID[g] for g in gold], dtype=np.int64)

    row_out = []
    majority_pred = []
    max_probs = []
    prob_matrix = []
    for i, rec in enumerate(records):
        neighbors = [int(j) for j in nbrs[i] if int(j) != i][: args.k]
        counts = [0, 0, 0]
        for j in neighbors:
            counts[int(gold_ids[j])] += 1
        ent, ent_norm = entropy_from_counts(counts)
        probs = [c / args.k for c in counts]
        max_prob = max(probs)
        maj_id = int(np.argmax(np.array(probs)))
        maj_action = ACTIONS[maj_id]
        majority_pred.append(maj_action)
        max_probs.append(max_prob)
        prob_matrix.append(probs)
        correct = rec["gold_action"] == rec["pred_action"]
        row_out.append(
            {
                **{k: rec[k] for k in [
                    "id",
                    "source_file",
                    "source_line",
                    "turn",
                    "specialty",
                    "node_type",
                    "is_terminal_step",
                    "gold_action",
                    "pred_action",
                    "valid_json",
                    "taxonomy_categories",
                    "taxonomy_codes",
                    "node_content",
                ]},
                "controller_correct": int(correct),
                "knn_entropy": ent,
                "knn_entropy_norm": ent_norm,
                "neighbor_keep": counts[0],
                "neighbor_pop": counts[1],
                "neighbor_terminate": counts[2],
                "p_keep": probs[0],
                "p_pop": probs[1],
                "p_terminate": probs[2],
                "neighbor_majority_action": maj_action,
                "neighbor_max_prob": max_prob,
                "mean_neighbor_sim": float(np.mean([s for j, s in zip(nbrs[i], sims[i]) if int(j) != i][: args.k])),
            }
        )

    prob_np = np.array(prob_matrix, dtype=np.float64)
    max_probs_np = np.array(max_probs, dtype=np.float64)
    entropy_np = np.array([r["knn_entropy_norm"] for r in row_out], dtype=np.float64)
    error_np = np.array([0 if r["controller_correct"] else 1 for r in row_out], dtype=np.float64)

    controller_metrics = classification_metrics(gold, pred)
    controller_pop = pop_binary_metrics(gold, pred)
    majority_metrics = classification_metrics(gold, majority_pred)
    majority_pop = pop_binary_metrics(gold, majority_pred)
    label_counts = Counter(gold)

    keep_gold = (gold_ids == ACTION_TO_ID["keep"])
    keep_upper = best_binary_f1(prob_np[:, ACTION_TO_ID["keep"]], keep_gold)
    pop_upper = best_binary_f1(prob_np[:, ACTION_TO_ID["pop"]], gold_ids == ACTION_TO_ID["pop"])
    terminate_upper = best_binary_f1(prob_np[:, ACTION_TO_ID["terminate"]], gold_ids == ACTION_TO_ID["terminate"])

    # Correlation between entropy and controller errors.
    entropy_error_corr = float(np.corrcoef(entropy_np, error_np)[0, 1]) if len(records) > 1 else 0.0
    try:
        from scipy.stats import spearmanr

        spearman = spearmanr(entropy_np, error_np)
        entropy_error_spearman = float(spearman.correlation)
        entropy_error_spearman_p = float(spearman.pvalue)
    except Exception:
        entropy_error_spearman = None
        entropy_error_spearman_p = None

    bin_summaries = summarize_bins(row_out, gold, pred, key="knn_entropy_norm", n_bins=3)

    # A local-label-distribution estimate: if the embedding neighborhood is the
    # only information available, a Bayes decision would choose the largest local
    # label probability. This is an empirical upper-bound proxy, not a theorem.
    soft_bayes_accuracy_upper = float(max_probs_np.mean())

    summary = {
        "config": {
            "raw_glob": args.raw_glob,
            "results_glob": args.results_glob,
            "raw_input_files": paths,
            "results_input_files": result_paths,
            "model": args.model,
            "k": args.k,
            "device": args.device,
            "max_chars": args.max_chars,
            "include_invalid_json": args.include_invalid_json,
            "offline": args.offline,
            "official_total": official_total,
            "skipped_results": skipped_results,
            "unmatched_official_records": unmatched,
        },
        "n_records": len(records),
        "label_counts": dict(label_counts),
        "label_rates": {a: label_counts[a] / len(records) for a in ACTIONS},
        "entropy": {
            "mean": float(entropy_np.mean()),
            "median": float(np.median(entropy_np)),
            "p25": float(np.quantile(entropy_np, 0.25)),
            "p75": float(np.quantile(entropy_np, 0.75)),
            "p90": float(np.quantile(entropy_np, 0.90)),
        },
        "controller_metrics": controller_metrics,
        "controller_pop_binary": controller_pop,
        "neighbor_majority_metrics": majority_metrics,
        "neighbor_majority_pop_binary": majority_pop,
        "upper_bound_estimates": {
            "soft_bayes_accuracy_upper_proxy": soft_bayes_accuracy_upper,
            "neighbor_majority_accuracy": majority_metrics["accuracy"],
            "neighbor_majority_macro_f1": majority_metrics["macro_f1"],
            "neighbor_majority_keep_f1": majority_metrics["keep_f1"],
            "best_keep_f1_by_thresholding_p_keep": keep_upper,
            "best_pop_f1_by_thresholding_p_pop": pop_upper,
            "best_terminate_f1_by_thresholding_p_terminate": terminate_upper,
        },
        "entropy_error_association": {
            "pearson_corr_entropy_vs_error": entropy_error_corr,
            "spearman_corr_entropy_vs_error": entropy_error_spearman,
            "spearman_pvalue": entropy_error_spearman_p,
        },
        "entropy_bins": bin_summaries,
    }

    fieldnames = [
        "id",
        "source_file",
        "source_line",
        "turn",
        "specialty",
        "node_type",
        "is_terminal_step",
        "gold_action",
        "pred_action",
        "valid_json",
        "controller_correct",
        "knn_entropy",
        "knn_entropy_norm",
        "neighbor_keep",
        "neighbor_pop",
        "neighbor_terminate",
        "p_keep",
        "p_pop",
        "p_terminate",
        "neighbor_majority_action",
        "neighbor_max_prob",
        "mean_neighbor_sim",
        "taxonomy_categories",
        "taxonomy_codes",
        "node_content",
    ]
    write_csv(out_dir / "per_sample_knn_entropy.csv", row_out, fieldnames)
    write_csv(
        out_dir / "entropy_bins.csv",
        bin_summaries,
        [
            "bin",
            "n",
            "entropy_min",
            "entropy_max",
            "entropy_mean",
            "keep_rate",
            "pop_rate",
            "terminate_rate",
            "controller_accuracy",
            "controller_macro_f1",
            "controller_keep_f1",
            "controller_keep_precision",
            "controller_keep_recall",
            "keep_support",
        ],
    )
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    md = []
    md.append("# Controller kNN Label Entropy Diagnostic\n")
    md.append(f"- Records: {len(records)}")
    md.append(f"- Model: `{args.model}`")
    md.append(f"- k: {args.k}")
    md.append(f"- Input shards: {len(paths)}")
    md.append("\n## Label Distribution\n")
    md.append("| action | count | rate |")
    md.append("|---|---:|---:|")
    for a in ACTIONS:
        md.append(f"| {a} | {label_counts[a]} | {fmt(label_counts[a] / len(records))} |")
    md.append("\n## Controller Metrics\n")
    md.append("| metric | value |")
    md.append("|---|---:|")
    for key in ["accuracy", "macro_f1", "keep_precision", "keep_recall", "keep_f1", "pop_f1", "terminate_f1"]:
        md.append(f"| {key} | {fmt(controller_metrics[key])} |")
    md.append("\n## kNN Entropy Summary\n")
    md.append("| metric | value |")
    md.append("|---|---:|")
    for key, val in summary["entropy"].items():
        md.append(f"| normalized entropy {key} | {fmt(val)} |")
    md.append("\n## Entropy Bins\n")
    md.append("| bin | n | entropy mean | keep rate | controller acc | macro F1 | keep F1 | keep support |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for b in bin_summaries:
        md.append(
            f"| {b['bin']} | {b['n']} | {fmt(b['entropy_mean'])} | {fmt(b['keep_rate'])} | "
            f"{fmt(b['controller_accuracy'])} | {fmt(b['controller_macro_f1'])} | "
            f"{fmt(b['controller_keep_f1'])} | {b['keep_support']} |"
        )
    md.append("\n## Upper-Bound Proxies\n")
    md.append("| proxy | value |")
    md.append("|---|---:|")
    md.append(f"| soft Bayes accuracy upper proxy, mean max neighbor label prob | {fmt(soft_bayes_accuracy_upper)} |")
    md.append(f"| neighbor-majority accuracy | {fmt(majority_metrics['accuracy'])} |")
    md.append(f"| neighbor-majority macro F1 | {fmt(majority_metrics['macro_f1'])} |")
    md.append(f"| neighbor-majority keep F1 | {fmt(majority_metrics['keep_f1'])} |")
    md.append(f"| best keep F1 by thresholding p_keep | {fmt(keep_upper['f1'])} |")
    md.append(f"| best keep precision at threshold | {fmt(keep_upper['precision'])} |")
    md.append(f"| best keep recall at threshold | {fmt(keep_upper['recall'])} |")
    md.append("\n## Entropy/Error Association\n")
    md.append("| association | value |")
    md.append("|---|---:|")
    md.append(f"| Pearson corr entropy vs controller error | {fmt(entropy_error_corr)} |")
    if entropy_error_spearman is not None:
        md.append(f"| Spearman corr entropy vs controller error | {fmt(entropy_error_spearman)} |")
        md.append(f"| Spearman p-value | {entropy_error_spearman_p:.3e} |")
    md.append("\nInterpretation: high kNN entropy means that nearby samples in the input embedding space have mixed gold actions. A lower controller score in high-entropy bins supports the claim that part of the difficulty comes from ambiguous/mixed sample neighborhoods, especially for the minority `keep` class. The upper-bound proxies are empirical diagnostics rather than formal impossibility bounds.\n")
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")

    print(f"Wrote {out_dir}")
    print(json.dumps({
        "n_records": len(records),
        "label_counts": dict(label_counts),
        "controller_keep_f1": controller_metrics["keep_f1"],
        "entropy_mean": summary["entropy"]["mean"],
        "soft_bayes_accuracy_upper_proxy": soft_bayes_accuracy_upper,
        "neighbor_majority_keep_f1": majority_metrics["keep_f1"],
        "best_keep_f1_by_thresholding_p_keep": keep_upper["f1"],
        "entropy_error_corr": entropy_error_corr,
        "out_dir": str(out_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
