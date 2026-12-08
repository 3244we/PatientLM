#!/usr/bin/env python3
"""Filesystem queue server for shared PatientLM generation."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

PATIENTLM_ROOT = Path(".")
TRAIN_DIR = PATIENTLM_ROOT / "code" / "training"
EVAL_SCRIPT_DIR = PATIENTLM_ROOT / "code/evaluation" / "scripts"
sys.path.insert(0, str(TRAIN_DIR))
sys.path.insert(0, str(EVAL_SCRIPT_DIR))

from run_full_sim_completion_eval import (  # noqa: E402
    PATIENTLM_QWEN35_PATH,
    generate_patientlm_turn,
)

DISTILL_SCRIPT = (
    PATIENTLM_ROOT
    / "code" / "assistant_training"
    / "scripts"
    / "generate_patientlm_online_controller_distill.py"
)


def load_realtime_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("patientlm_realtime_controller", DISTILL_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import realtime helpers: {DISTILL_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RT = load_realtime_module()


def atomic_write_json(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def safe_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)[:120]


def request_patientlm(
    queue_dir: Path,
    request: dict[str, Any],
    timeout_sec: float,
    poll_interval: float,
) -> dict[str, Any]:
    request_id = safe_id(str(request["request_id"]))
    request_path = queue_dir / "requests" / f"{request_id}.json"
    response_path = queue_dir / "responses" / f"{request_id}.json"
    atomic_write_json(request_path, request)
    start = time.time()
    while True:
        if response_path.exists():
            response = json.loads(response_path.read_text(encoding="utf-8"))
            if response.get("status") == "error":
                raise RuntimeError(response.get("error") or "patientlm server error")
            return response
        if time.time() - start > timeout_sec:
            raise TimeoutError(f"patientlm response timeout: {request_id}")
        time.sleep(poll_interval)


def run_server(args: argparse.Namespace) -> None:
    queue_dir = Path(args.queue_dir)
    request_dir = queue_dir / "requests"
    inflight_dir = queue_dir / "inflight"
    processed_dir = queue_dir / "processed"
    response_dir = queue_dir / "responses"
    for path in [request_dir, inflight_dir, processed_dir, response_dir]:
        path.mkdir(parents=True, exist_ok=True)
    stop_file = queue_dir / "STOP"

    devices = RT.parse_devices(args.devices)
    print(
        json.dumps(
            {
                "role": "patientlm_server",
                "queue_dir": str(queue_dir),
                "model": args.model,
                "devices": devices,
                "patient_memory": args.patient_memory,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    tokenizer, model = RT.load_model_on_devices(
        args.model,
        "patientlm",
        devices,
        args.patient_memory,
        args.reserve_memory,
    )
    print("patientlm model loaded", flush=True)
    if args.ready_file:
        atomic_write_json(Path(args.ready_file), {"ready": True, "time": time.time()})

    processed = 0
    while True:
        request_paths = sorted(request_dir.glob("*.json"))
        if not request_paths:
            if stop_file.exists():
                print(f"patientlm stop requested; processed={processed}", flush=True)
                return
            time.sleep(args.poll_interval)
            continue

        for request_path in request_paths:
            inflight_path = inflight_dir / request_path.name
            try:
                os.replace(request_path, inflight_path)
            except FileNotFoundError:
                continue
            request = json.loads(inflight_path.read_text(encoding="utf-8"))
            response_path = response_dir / request_path.name
            try:
                result = generate_patientlm_turn(
                    model,
                    tokenizer,
                    str(request["prompt"]),
                    max_retries=int(request.get("max_retries") or args.max_retries),
                    max_new_tokens=int(request.get("max_new_tokens") or args.max_new_tokens),
                )
                response = {
                    "request_id": request["request_id"],
                    "row_id": request.get("row_id"),
                    "turn_index": request.get("turn_index"),
                    "status": "ok",
                    **result,
                }
            except Exception as exc:  # noqa: BLE001
                response = {
                    "request_id": request.get("request_id"),
                    "row_id": request.get("row_id"),
                    "turn_index": request.get("turn_index"),
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            atomic_write_json(response_path, response)
            os.replace(inflight_path, processed_dir / request_path.name)
            processed += 1
            print(
                f"[patientlm] processed={processed} row={response.get('row_id')} "
                f"turn={response.get('turn_index')} status={response.get('status')}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue-dir", required=True)
    parser.add_argument("--model", default=PATIENTLM_QWEN35_PATH)
    parser.add_argument("--devices", default="0")
    parser.add_argument("--patient-memory", default="auto")
    parser.add_argument("--reserve-memory", default="3GiB")
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--poll-interval", type=float, default=0.1)
    parser.add_argument("--ready-file", default="")
    args = parser.parse_args()
    run_server(args)


if __name__ == "__main__":
    main()
