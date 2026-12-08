#!/usr/bin/env python3
"""Select the best epoch checkpoint from SFT logs."""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
from pathlib import Path
from typing import Any


STEP_RE = re.compile(r"step:(\d+)\s+-\s+")
VAL_LOSS_USER_RE = re.compile(r"val/loss_user:([0-9.eE+-]+)")
VAL_LOSS_RE = re.compile(r"(?:^|\s+-\s+)val/loss:([0-9.eE+-]+)")
SAVE_RE = re.compile(r"Saving checkpoint to:\s+(.*/global_step_(\d+))")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--log-glob", action="append", required=True)
    parser.add_argument("--total-epochs", type=int, default=4)
    parser.add_argument("--summary-output")
    return parser.parse_args()


def read_logs(patterns: list[str], output_dir: str) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(Path(p) for p in glob.glob(pattern))
    filtered = []
    for path in sorted(set(paths), key=lambda p: p.stat().st_mtime if p.exists() else 0):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if output_dir in text:
            filtered.append(path)
    return filtered


def parse_log(path: Path, output_dir: Path) -> tuple[list[dict[str, Any]], list[int]]:
    vals: list[dict[str, Any]] = []
    saved_steps: list[int] = []
    text = path.read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        if "val/loss_user:" not in line:
            continue
        step_match = STEP_RE.search(line)
        user_match = VAL_LOSS_USER_RE.search(line)
        loss_match = VAL_LOSS_RE.search(line)
        if step_match and user_match and loss_match:
            vals.append(
                {
                    "step": int(step_match.group(1)),
                    "val_loss_user": float(user_match.group(1)),
                    "val_loss": float(loss_match.group(1)),
                }
            )
    for match in SAVE_RE.finditer(text):
        ckpt_path = Path(match.group(1))
        if str(ckpt_path).startswith(str(output_dir)):
            saved_steps.append(int(match.group(2)))
    return vals, saved_steps


def existing_checkpoint_steps(output_dir: Path) -> list[int]:
    steps = []
    for path in output_dir.glob("global_step_*"):
        if path.is_dir() and (path / "model_world_size_4_rank_0.pt").exists():
            try:
                steps.append(int(path.name.rsplit("_", 1)[1]))
            except ValueError:
                pass
    return sorted(set(steps))


def nearest_step(step: int, candidates: list[int]) -> int | None:
    if not candidates:
        return None
    return min(candidates, key=lambda x: (abs(x - step), x))


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    logs = read_logs(args.log_glob, str(output_dir))
    vals: list[dict[str, Any]] = []
    saved_steps: list[int] = []
    for log in logs:
        log_vals, log_saves = parse_log(log, output_dir)
        vals.extend(log_vals)
        saved_steps.extend(log_saves)
    saved_steps = sorted(set(saved_steps))
    existing_steps = existing_checkpoint_steps(output_dir)
    candidate_steps = saved_steps or existing_steps

    if not candidate_steps:
        raise SystemExit(f"no checkpoints found for {output_dir}")

    if vals:
        best_val = min(vals, key=lambda row: (row["val_loss_user"], row["val_loss"], row["step"]))
        selected_step = nearest_step(best_val["step"], candidate_steps)
    else:
        best_val = None
        selected_step = max(candidate_steps)

    if selected_step is None:
        raise SystemExit(f"could not map validation metric to checkpoint for {output_dir}")

    ordered_saved = saved_steps or candidate_steps
    try:
        epoch_index = ordered_saved.index(selected_step) + 1
    except ValueError:
        final_step = max(candidate_steps)
        epoch_index = max(1, min(args.total_epochs, math.ceil(selected_step / max(1, final_step / args.total_epochs))))

    checkpoint_path = output_dir / f"global_step_{selected_step}"
    result = {
        "output_dir": str(output_dir),
        "logs": [str(path) for path in logs],
        "metric": "val/loss_user",
        "best_validation": best_val,
        "saved_steps_from_log": saved_steps,
        "existing_steps": existing_steps,
        "selected_step": selected_step,
        "selected_epoch_index": epoch_index,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_exists": checkpoint_path.is_dir(),
    }
    if args.summary_output:
        out = Path(args.summary_output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
