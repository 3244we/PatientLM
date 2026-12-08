"""
check_lengths.py

Report the token-length distribution of the training parquet.
Run this after prepare_data.py.

Usage:
  python train/check_lengths.py --parquet data/training/patientlm/train.parquet --model <model_path>
"""

import argparse
import statistics
import sys
from pathlib import Path

# Make PatientLMDataset importable from this directory.
sys.path.insert(0, str(Path(__file__).parent))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parquet",
        default="./data/training/patientlm/train.parquet",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3.5-9B",
    )
    parser.add_argument("--max_samples", type=int, default=-1)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from patientlm_dataset import PatientLMDataset
    from omegaconf import OmegaConf

    print(f"Loading tokenizer from {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    config = OmegaConf.create(
        {
            "max_length": 999999,   # do not truncate; measure the full length
            "truncation": "right",
            "pad_mode": "no_padding",
        }
    )

    print(f"Loading dataset from {args.parquet} ...")
    dataset = PatientLMDataset(
        parquet_files=args.parquet,
        tokenizer=tokenizer,
        config=config,
        max_samples=args.max_samples,
    )

    print("Computing lengths ...")
    lengths = []
    for i in range(len(dataset)):
        item = dataset[i]
        lengths.append(item["input_ids"].shape[0])
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(dataset)} ...")

    lengths.sort()
    n = len(lengths)
    print(f"\n{'='*50}")
    print(f"samples:  {n}")
    print(f"min:      {lengths[0]}")
    print(f"max:      {lengths[-1]}")
    print(f"mean:     {statistics.mean(lengths):.0f}")
    print(f"median:   {int(statistics.median(lengths))}")
    print(f"P75:      {lengths[int(n * 0.75)]}")
    print(f"P90:      {lengths[int(n * 0.90)]}")
    print(f"P95:      {lengths[int(n * 0.95)]}")
    print(f"P99:      {lengths[int(n * 0.99)]}")
    print()

    print("Length distribution (cumulative):")
    buckets = [512, 1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384]
    for b in buckets:
        cnt = sum(1 for l in lengths if l <= b)
        bar = "█" * int(cnt / n * 40)
        print(f"  <= {b:6d}:  {cnt:5d}/{n} = {cnt/n*100:5.1f}%  {bar}")

    print("\nSegment token counts (first 100 rows)...")
    from patientlm_dataset import SEG_ACTION, SEG_USER
    action_counts, user_counts = [], []
    for i in range(min(100, len(dataset))):
        item = dataset[i]
        seg = item["segment_label"]
        action_counts.append((seg == SEG_ACTION).sum().item())
        user_counts.append((seg == SEG_USER).sum().item())

    print(f"  action tokens / sample: avg={statistics.mean(action_counts):.1f}, max={max(action_counts)}")
    print(f"  user   tokens / sample: avg={statistics.mean(user_counts):.1f}, max={max(user_counts)}")


if __name__ == "__main__":
    main()
