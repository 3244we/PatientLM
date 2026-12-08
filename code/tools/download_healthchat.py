#!/usr/bin/env python3
"""
Download HealthChat-11K.
Source: https://huggingface.co/datasets/yahskapar/HealthChat-11K

Default directory: raw_data/HealthChat-11K/
"""

from datasets import load_dataset
import argparse
import os
import json

from huggingface_hub import hf_hub_download

# This file lives in code/tools/. The package root is two levels up.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
_REPO_ID = "yahskapar/HealthChat-11K"
# Revision used in the paper (v1.0.0 + v2.0.0 annotation files).
_REVISION = "260a23b764a15437c9a983ecb7a9da1f7a6fe0b5"
_DEFAULT_OUT_DIR = os.path.join(_PROJECT_ROOT, "raw_data", "HealthChat-11K")


def download_healthchat(out_dir: str | None = None, revision: str = _REVISION) -> str:
    out_dir = out_dir or _DEFAULT_OUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    print("Downloading HealthChat-11K...")
    print("Source: https://huggingface.co/datasets/yahskapar/HealthChat-11K")
    print(f"Output directory: {out_dir}")
    print("-" * 60)

    dataset = load_dataset(_REPO_ID, split="train", revision=revision)

    print("Dataset loaded.")
    print(f"Samples: {len(dataset)}")
    print(f"Features: {list(dataset.features.keys())}")
    print("-" * 60)

    output_file = os.path.join(out_dir, "HealthChat-11K.jsonl")

    print(f"Writing {output_file}")

    with open(output_file, 'w', encoding='utf-8') as f:
        for i, item in enumerate(dataset):
            json_line = json.dumps(item, ensure_ascii=False)
            f.write(json_line + '\n')

            if (i + 1) % 1000 == 0 or (i + 1) == len(dataset):
                print(f"Processed {i + 1} / {len(dataset)}")

    print("-" * 60)
    print("Download finished.")
    print(f"Saved: {output_file}")
    print(f"Records: {len(dataset)}")

    print("\nFirst sample:")
    sample = dataset[0]
    for key, value in sample.items():
        value_str = str(value)
        if len(value_str) > 200:
            value_str = value_str[:200] + "..."
        print(f"  {key}: {value_str}")

    # Extra annotation files published in the dataset repository.
    extra_files = (
        "HealthChat-11K_master_annotations_v1.0.0.jsonl",
        "HealthChat-11K_master_annotations_v2.0.0.jsonl",
        "README.md",
    )
    print("-" * 60)
    print("Syncing additional repository files...")
    for fn in extra_files:
        try:
            p = hf_hub_download(
                repo_id=_REPO_ID,
                filename=fn,
                repo_type="dataset",
                local_dir=out_dir,
            )
            print(f"  ok {fn} -> {p}")
        except Exception as e:
            print(f"  skip {fn}: {e}")

    return output_file


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        default=_DEFAULT_OUT_DIR,
        help=f"Output directory (default: {_DEFAULT_OUT_DIR})",
    )
    ap.add_argument(
        "--revision",
        default=_REVISION,
        help="Dataset revision (default: the revision used in the paper)",
    )
    args = ap.parse_args()
    download_healthchat(out_dir=args.out_dir, revision=args.revision)
