#!/usr/bin/env python3
"""HealthBench interactive simulation with BOTH PatientLM components replaced by non-Qwen
families: Llama-3.1-8B PatientLM (patient) + Muse-Glimmer-30B (controller).

Everything else is the paper's realtime pipeline
(code/evaluation/scripts/run_patientlm_realtime_controller_openai_assistant_full_sim.py: simulate_one,
controller prompt, parse/calibration, GPT-5.4 assistant, retries, 15-turn cap). Only:
  * the patient tokenizer is wrapped to Llama-3.1 serialization (llama31_compat),
  * RT.generate_controller_raw is replaced by Muse (reasoning_strength=low, greedy; the
    final channel is passed to the original parser, raw text if no final channel),
  * with --prompt-fix, the extra Muse rules in muse_controller_extra_rules.txt are appended to the
    pending-item decision rules of the controller prompt (used for the reported run),
  * N threads per process share one copy of each model; Muse calls from the threads are
    micro-batched, patient generation is serialized by a lock, the GPT-5.4 calls overlap.
Cases are claimed through <claims-dir>/<id> (atomic mkdir), so several processes (GPUs)
can share one case pool and a process can join later.

The GPT-5.4 assistant is called through the OpenAI Responses API (OPENAI_API_KEY). If
OPENROUTER_API_KEY is set, the client switches permanently to the same model on OpenRouter once
the OpenAI key runs out of credit (in the reported run, 247 of the 1,000 dialogues were finished
through OpenRouter). Run from the repository root.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
import traceback
from concurrent.futures import Future
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import llama31_compat  # noqa: E402

llama31_compat.install()

SCRIPTS = HERE.parents[1] / "evaluation" / "scripts"
MUSE_JUDGE_DIR = Path(os.environ.get("MUSE_JUDGE_DIR", HERE.parent / "judge_robustness"))
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(MUSE_JUDGE_DIR))
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "rt_sim", SCRIPTS / "run_patientlm_realtime_controller_openai_assistant_full_sim.py"
)
SIM = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SIM)
RT = SIM.RT
from judge_dcs_muse import generate_batch, load_muse, split_channels, stop_token_ids  # noqa: E402
from openai import OpenAI  # noqa: E402

MUSE = "meta-models/Muse-Glimmer-30B"


class MuseBatcher:
    def __init__(self, model, tok, reasoning_strength: str, max_new_tokens: int, max_batch: int, wait: float):
        self.model, self.tok = model, tok
        self.rs, self.mnt, self.max_batch, self.wait = reasoning_strength, max_new_tokens, max_batch, wait
        self.stops = stop_token_ids(tok)
        self.q: queue.Queue = queue.Queue()
        self.raw_log: dict[str, str] = {}
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, user_prompt: str) -> Future:
        fut: Future = Future()
        self.q.put((user_prompt, fut))
        return fut

    def _loop(self) -> None:
        while True:
            items = [self.q.get()]
            deadline = time.time() + self.wait
            while len(items) < self.max_batch:
                try:
                    items.append(self.q.get(timeout=max(0.0, deadline - time.time())))
                except queue.Empty:
                    break
            msgs = [[{"role": "system", "content": RT.CTRL.EVAL_SYSTEM_PROMPT},
                     {"role": "user", "content": p}] for p, _ in items]
            def gen_safe(ms):  # on CUDA OOM, split the batch in halves
                import torch
                try:
                    return generate_batch(self.model, self.tok, ms, self.rs, self.mnt, self.stops)[0]
                except torch.cuda.OutOfMemoryError:
                    if len(ms) == 1:
                        raise
                    torch.cuda.empty_cache()
                    h = len(ms) // 2
                    print(f"Muse OOM at batch {len(ms)} -> split", flush=True)
                    return gen_safe(ms[:h]) + gen_safe(ms[h:])

            try:
                t_b = time.time()
                results = gen_safe(msgs)
                latency = time.time() - t_b
                for (_, fut), (raw, n_in, n_out) in zip(items, results):
                    fut.set_result((raw, n_in, n_out, latency, len(items)))
            except Exception as exc:  # propagate to every waiting thread
                for _, fut in items:
                    fut.set_exception(exc)


def _is_out_of_credit(exc: Exception) -> bool:
    msg = str(exc).lower()
    code = getattr(exc, "status_code", None)
    return ("insufficient_quota" in msg or "exceeded your current quota" in msg or "billing" in msg
            or code == 402)


class FallbackClient:
    """OpenAI client that permanently switches to OpenRouter (same GPT-5.4, same prices) once the
    OpenAI key is out of credit. Ordinary rate limits are left to the caller's retry loop."""

    def __init__(self, primary, fallback_key: str):
        self.primary, self.fallback_key = primary, fallback_key
        self.fallback = None
        self.switched = False
        self.lock = threading.Lock()
        self.responses = self  # client.responses.create(...)

    def _switch(self, exc: Exception) -> None:
        with self.lock:
            if not self.switched:
                self.fallback = OpenAI(api_key=self.fallback_key, base_url="https://openrouter.ai/api/v1")
                self.switched = True
                print(f"[api] OpenAI out of credit ({type(exc).__name__}); switching to OpenRouter "
                      f"at {time.strftime('%F %T')}", flush=True)

    def create(self, **kw):
        if not self.switched:
            try:
                return self.primary.responses.create(**kw)
            except Exception as exc:  # noqa: BLE001
                if not (self.fallback_key and _is_out_of_credit(exc)):
                    raise
                self._switch(exc)
        kw = dict(kw)
        if "/" not in kw.get("model", ""):
            kw["model"] = "openai/" + kw["model"]
        return self.fallback.responses.create(**kw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--claims-dir", required=True)
    ap.add_argument("--partial-dir", required=True)
    ap.add_argument("--muse-raw-output", required=True)
    ap.add_argument("--patientlm-model", default=llama31_compat.LLAMA_PATIENTLM)
    ap.add_argument("--controller-model", default=MUSE)
    ap.add_argument("--release-stale", action="store_true")
    ap.add_argument("--prompt-fix", action="store_true",
                    help="append the extra Muse rules (muse_controller_extra_rules.txt) to the pending-item prompt")
    ap.add_argument("--no-openrouter-fallback", action="store_true",
                    help="never switch the GPT-5.4 assistant to OpenRouter (default: switch when the OpenAI key is "
                         "out of credit and OPENROUTER_API_KEY is set)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--muse-max-batch", type=int, default=8)
    ap.add_argument("--muse-batch-wait", type=float, default=0.3)
    ap.add_argument("--reasoning-strength", default="low")
    ap.add_argument("--controller-max-new-tokens", type=int, default=1024)
    ap.add_argument("--model-label", default="patientlm_llama31_muse_controller")
    ap.add_argument("--openai-assistant-model", default="gpt-5.4")
    ap.add_argument("--assistant-label", default="openai_gpt54_assistant")
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--max-turns", type=int, default=15)
    ap.add_argument("--max-retries", type=int, default=8)
    ap.add_argument("--user-max-new-tokens", type=int, default=96)
    ap.add_argument("--assistant-max-output-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--budget-usd", type=float, default=60.0)
    ap.add_argument("--budget-ledger", required=True)
    ap.add_argument("--input-price-per-1m", type=float, default=2.5)
    ap.add_argument("--cached-input-price-per-1m", type=float, default=0.25)
    ap.add_argument("--output-price-per-1m", type=float, default=15.0)
    args = ap.parse_args()
    # fields simulate_one reads from args
    args.patientlm_queue_dir = ""
    args.cognitive_level = "none"

    if args.prompt_fix:
        from controller_swap import apply_fix
        RT.CTRL.EVAL_USER_PROMPT_PENDING_NODE_CTRL = apply_fix(RT.CTRL.EVAL_USER_PROMPT_PENDING_NODE_CTRL)
        print("controller prompt: extra Muse rules appended to the pending-item decision rules", flush=True)
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set")
    fallback_key = "" if args.no_openrouter_fallback else os.environ.get("OPENROUTER_API_KEY", "")
    client = FallbackClient(OpenAI(api_key=os.environ["OPENAI_API_KEY"]), fallback_key)
    budget = SIM.SharedBudget(args.budget_ledger, args.budget_usd)

    rows = SIM.dedupe_by_id(SIM.load_jsonl(Path(args.prompts)))
    if args.limit > 0:
        rows = rows[: args.limit]
    output = Path(args.output)
    claims = Path(args.claims_dir)
    claims.mkdir(parents=True, exist_ok=True)
    Path(args.partial_dir).mkdir(parents=True, exist_ok=True)

    print(f"loading patient (Llama PatientLM): {args.patientlm_model}", flush=True)
    p_tok, p_model = RT.load_model_on_devices(args.patientlm_model, "patientlm", [0], "auto")
    print(f"loading controller (Muse): {args.controller_model}", flush=True)
    m_tok, m_model = load_muse(args.controller_model)
    batcher = MuseBatcher(m_model, m_tok, args.reasoning_strength, args.controller_max_new_tokens,
                          args.muse_max_batch, args.muse_batch_wait)
    muse_raw_path = Path(args.muse_raw_output)
    io_lock = threading.Lock()
    patient_lock = threading.Lock()

    def controller_raw(tokenizer, model, user_prompt, max_new_tokens):
        raw, n_in, n_out, latency, bsz = batcher.submit(user_prompt).result()
        final, reasoning, has_final = split_channels(raw)
        with io_lock:
            with muse_raw_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"user_prompt_tail": user_prompt[-300:], "raw": raw, "has_final": has_final,
                                    "input_tokens": n_in, "output_tokens": n_out, "batch": bsz},
                                   ensure_ascii=False) + "\n")
        return (final if has_final else raw), n_in, latency

    orig_patient = SIM.generate_patientlm_turn

    def patient_turn(*a, **kw):
        with patient_lock:
            return orig_patient(*a, **kw)

    RT.generate_controller_raw = controller_raw
    SIM.generate_patientlm_turn = patient_turn

    def done_ids() -> set[str]:
        out = set()
        for p in output.parent.glob("full_sim_*.jsonl"):
            out |= {str(r["id"]) for r in SIM.load_jsonl(p)}
        return out

    finished = done_ids()
    if args.release_stale:  # only when no other process is using this claims dir
        import shutil
        for c in claims.iterdir():
            if c.name not in finished:
                shutil.rmtree(c, ignore_errors=True)
    todo = [r for r in rows if str(r["id"]) not in finished]
    print(f"{len(rows)} cases, {len(finished)} done, {len(todo)} to do; threads={args.threads}", flush=True)
    it = iter(todo)
    it_lock = threading.Lock()
    worker_tag = f"worker{os.getpid()}"

    def next_row():
        with it_lock:
            for r in it:
                try:
                    os.mkdir(claims / str(r["id"]))
                    (claims / str(r["id"]) / "owner").write_text(worker_tag)
                    return r
                except FileExistsError:
                    continue
        return None

    def worker(ti: int) -> None:
        while (row := next_row()) is not None:
            if not budget.can_call():
                print("budget reached", flush=True)
                return
            started = time.time()
            for attempt in range(3):
                try:
                    turns, stop_reason, usage, cost, shared = SIM.simulate_one(
                        row, patient_model=p_model, patient_tokenizer=p_tok, controller_model=None,
                        controller_tokenizer=None, client=client, worker_id=f"{worker_tag}_t{ti}",
                        args=args, budget=budget)
                    break
                except Exception:
                    traceback.print_exc()
                    time.sleep(10)
            else:
                print(f"FAILED id={row['id']}", flush=True)
                continue
            result = {
                "id": str(row["id"]), "model_kind": args.model_label,
                "assistant_model_kind": args.assistant_label,
                "metric": "healthbench_full_sim_realtime_controller_openai_assistant",
                "intent_text": row.get("intent_text"), "stop_reason": stop_reason, "turns": turns,
                "max_turns": args.max_turns, "controller_model": args.controller_model,
                "controller_mode": "realtime", "controller_reasoning_strength": args.reasoning_strength,
                "patientlm_model": args.patientlm_model, "cognitive_level": "none",
                "openai_assistant_model": args.openai_assistant_model,
                "openai_reasoning_effort": args.reasoning_effort, "openai_cost_usd": cost,
                "openai_usage": usage, "openai_shared_spent_total_usd_after_row": shared,
                "latency_sec": time.time() - started,
                "assistant_api": "openrouter" if client.switched else "openai",  # at the end of this case
            }
            with io_lock:
                SIM.append_jsonl(output, result)
            p = SIM.partial_path_for(args.partial_dir, str(row["id"]))
            if p is not None and p.exists():
                p.unlink()
            print(f"[t{ti}] id={row['id']} stop={stop_reason} turns={len(turns)} "
                  f"cost=${cost:.4f} shared=${shared:.2f} {time.time() - started:.0f}s", flush=True)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(args.threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("worker done", flush=True)


if __name__ == "__main__":
    main()
