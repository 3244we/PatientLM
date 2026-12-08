#!/usr/bin/env python3
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from prepare_data import load_patientlm, process_sample


def load_healthchat_with_source(path: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            meta = d.get("healthchat_meta", {})
            rows[d["id"]] = {
                "conversations": d["conversations"],
                "taxonomy_messages_classified": meta.get(
                    "taxonomy_messages_classified", []
                ),
                "dataset_source": meta.get("dataset_source", "unknown"),
            }
    return rows


def write_split(rows: list[dict], train_source: str, val_source: str, output_dir: Path) -> None:
    exp_dir = output_dir / f"{train_source}_train__{val_source}_val"
    exp_dir.mkdir(parents=True, exist_ok=True)

    train_rows = [r for r in rows if r["dataset_source"] == train_source]
    val_rows = [r for r in rows if r["dataset_source"] == val_source]
    if not train_rows:
        raise ValueError(f"No train rows for source {train_source!r}")
    if not val_rows:
        raise ValueError(f"No val rows for source {val_source!r}")

    pd.DataFrame(train_rows).to_parquet(exp_dir / "train.parquet", index=False)
    pd.DataFrame(val_rows).to_parquet(exp_dir / "val.parquet", index=False)

    metadata = {
        "train_source": train_source,
        "val_source": val_source,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
    }
    (exp_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {exp_dir}: train={len(train_rows)} ({train_source}), "
        f"val={len(val_rows)} ({val_source})"
    )


def build_from_patientlm_parquet(
    train_path: Path, val_path: Path, source_map_path: Path, output_dir: Path, sources: list[str]
) -> None:
    """Rebuild source splits from the packaged PatientLM parquet plus a source map.

    Turn text is copied from the PatientLM split. Only the source label differs.
    """
    patient = pd.concat(
        [pd.read_parquet(train_path), pd.read_parquet(val_path)], ignore_index=True
    )
    source_rows = []
    with source_map_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                source_rows.append(json.loads(line))
    sources_by_id = {str(row["id"]): row["dataset_source"] for row in source_rows}
    missing = sorted(set(patient["id"].astype(str)) - set(sources_by_id))
    if missing:
        raise ValueError(f"Source map is missing {len(missing)} PatientLM ids")

    rows: list[dict] = []
    for record in patient.to_dict(orient="records"):
        record["dataset_source"] = sources_by_id[str(record["id"])]
        rows.append(record)

    output_dir.mkdir(parents=True, exist_ok=True)
    if len(sources) != 2:
        raise ValueError("--sources currently expects exactly two sources")
    write_split(rows, sources[0], sources[1], output_dir)
    write_split(rows, sources[1], sources[0], output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare PatientLM parquet splits by HealthChat dataset_source."
    )
    parser.add_argument(
        "--from-parquet",
        action="store_true",
        help="Build splits from packaged PatientLM parquet and case_source.jsonl.",
    )
    parser.add_argument(
        "--patientlm-train",
        default="./data/training/patientlm/train.parquet",
    )
    parser.add_argument(
        "--patientlm-val",
        default="./data/training/patientlm/val.parquet",
    )
    parser.add_argument(
        "--source-map",
        default="./data/training/cross_source/case_source.jsonl",
    )
    parser.add_argument(
        "--patientlm",
        default="./generated_data/healthchat_patientlm_filtered_node_ctrl_cut/patientlm_dataset_with_controller_prompt.jsonl",
    )
    parser.add_argument(
        "--healthchat",
        default="./raw_data/HealthChat-11K_sharegpt/HealthChat-11K_sharegpt.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        default="./data/training/cross_source",
    )
    parser.add_argument("--sources", nargs="+", default=["lmsys", "wildchat"])
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if args.from_parquet:
        build_from_patientlm_parquet(
            Path(args.patientlm_train),
            Path(args.patientlm_val),
            Path(args.source_map),
            output_dir,
            args.sources,
        )
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading HealthChat...")
    healthchat = load_healthchat_with_source(args.healthchat)
    print(f"  Loaded {len(healthchat)} conversations")

    print("Loading PatientLM...")
    samples = load_patientlm(args.patientlm)
    print(f"  Loaded {len(samples)} samples")

    rows: list[dict] = []
    skipped = 0
    source_counts: Counter[str] = Counter()
    for sample in tqdm(samples, desc="Processing"):
        row = process_sample(sample, healthchat)
        if row is None:
            skipped += 1
            continue
        source = healthchat[sample["id"]].get("dataset_source", "unknown")
        row["dataset_source"] = source
        rows.append(row)
        source_counts[source] += 1

    print(f"Processed: {len(rows)} rows, skipped: {skipped}")
    print(f"Source counts: {dict(source_counts)}")

    summary = {
        "patientlm": args.patientlm,
        "healthchat": args.healthchat,
        "rows": len(rows),
        "skipped": skipped,
        "source_counts": dict(source_counts),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    sources = args.sources
    if len(sources) != 2:
        raise ValueError("--sources currently expects exactly two sources")
    write_split(rows, sources[0], sources[1], output_dir)
    write_split(rows, sources[1], sources[0], output_dir)


if __name__ == "__main__":
    main()
