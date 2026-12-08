#!/usr/bin/env python3
"""Report row, optimizer-step and token budgets of case-split SFT parquet dirs.

Tokens are counted with the exact training dataset class
(MedicalAssistantDistillDataset) after truncation, so the numbers match what
the trainer sees. Steps follow the trainer's drop_last=True dataloader:
steps_per_epoch = floor(train_rows / global_batch_size).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "code" / "assistant_training" / "scripts"))
from medical_assistant_distill_dataset import MedicalAssistantDistillDataset  # noqa: E402

DEFAULT_TOKENIZER = "Qwen/Qwen2.5-7B-Instruct"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="label=parquet_dir=truncation, e.g. teacher=data/assistant_training/teacher_generated_turn_level_sft=left",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--output")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    report = []
    for spec in args.run:
        label, parquet_dir, truncation = spec.split("=")
        cfg = {"max_length": args.max_length, "truncation": truncation, "pad_mode": "no_padding"}
        ds = MedicalAssistantDistillDataset(str(Path(parquet_dir) / "train.parquet"), tok, cfg)
        total_tokens = loss_tokens = truncated = 0
        for i in range(len(ds)):
            row = ds.df.iloc[i].to_dict()
            messages = ds._validate_messages(json.loads(row[ds.messages_json_key]))
            loss_idx = ds._loss_message_indices(row, ds.loss_message_indices_json_key)
            ids, _ = ds._build_chat_tokens(messages, loss_idx)
            truncated += len(ids) > args.max_length
            sample = ds[i]
            total_tokens += int(sample["attention_mask"].sum())
            loss_tokens += int(sample["loss_mask"].sum())
        rows = len(ds)
        spe = rows // args.batch_size
        entry = {
            "label": label,
            "truncation": truncation,
            "train_rows": rows,
            "steps_per_epoch": spe,
            "step_at_epoch": {e: spe * e for e in range(1, args.epochs + 1)},
            "train_tokens_per_epoch_M": round(total_tokens / 1e6, 2),
            "loss_tokens_per_epoch_M": round(loss_tokens / 1e6, 2),
            "rows_over_max_length": truncated,
        }
        report.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)

    if args.output:
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
