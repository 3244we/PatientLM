#!/usr/bin/env python3
"""Minimal OpenAI-compatible chat-completions server on HF transformers.

The PatientSim and PatientsWithPersonality (PWP) baselines, and their case/profile extraction, call their models
through the OpenAI chat-completions protocol. The paper runs served those models with this server instead of vLLM.
It implements what those clients use: ``POST /v1/chat/completions`` with messages, temperature, top_p, top_k,
max_tokens, stop and ``chat_template_kwargs``, plus ``GET /v1/models``. ``response_format`` is accepted and
ignored: PWP's OpenAI-protocol client also puts the JSON schema in the system prompt and validates/retries the reply.

Concurrent requests with the same sampling settings are batched (left padding), split so the
padded prompt stays under --max-batch-tokens, and halved again on CUDA OOM.
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


class Job:
    def __init__(self, body: dict):
        self.messages = body["messages"]
        self.max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
        self.temperature = float(body.get("temperature", 1.0))
        self.top_p = float(body.get("top_p", 1.0))
        self.top_k = int(body.get("top_k") or 0)
        stop = body.get("stop") or []
        self.stop = [stop] if isinstance(stop, str) else list(stop)
        self.template_kwargs = dict(body.get("chat_template_kwargs") or {})
        self.done = threading.Event()
        self.result: dict | None = None
        self.error: str | None = None

    def key(self) -> tuple:
        greedy = self.temperature <= 0
        return (greedy, None if greedy else self.temperature, None if greedy else self.top_p,
                None if greedy else self.top_k, json.dumps(self.template_kwargs, sort_keys=True))


class Engine:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        cfg = AutoConfig.from_pretrained(args.model, local_files_only=args.local_files_only)
        archs = set(cfg.architectures or [])
        cls = AutoModelForImageTextToText if any(a.endswith("ForConditionalGeneration") for a in archs) else AutoModelForCausalLM
        self.model = cls.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto",
                                         local_files_only=args.local_files_only).eval()
        gen_cfg = getattr(self.model, "generation_config", None)
        eos = gen_cfg.eos_token_id if gen_cfg is not None and gen_cfg.eos_token_id is not None else self.tok.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        self.q: queue.Queue[Job] = queue.Queue()
        self.pending: list[Job] = []
        self.n_oom_splits = 0
        threading.Thread(target=self.loop, daemon=True).start()

    def render(self, job: Job) -> str:
        return self.tok.apply_chat_template(job.messages, tokenize=False, add_generation_prompt=True, **job.template_kwargs)

    def next_batch(self) -> list[Job]:
        first = self.pending.pop(0) if self.pending else self.q.get()
        batch, rest = [first], []
        for job in self.pending:
            (batch if job.key() == first.key() and len(batch) < self.args.max_batch else rest).append(job)
        self.pending = rest
        deadline = time.time() + self.args.batch_wait_ms / 1000
        while len(batch) < self.args.max_batch:
            try:
                job = self.q.get(timeout=max(0.0, deadline - time.time()))
            except queue.Empty:
                break
            (batch if job.key() == first.key() else self.pending).append(job)
        return batch

    def run(self, batch: list[Job]) -> None:
        """Generate for a batch, splitting it so padded prefill stays within --max-batch-tokens
        and halving it on CUDA OOM (a lone request that still OOMs is reported as an error)."""
        texts = [self.render(j) for j in batch]
        enc = self.tok(texts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False)
        width = enc["input_ids"].shape[1]
        if len(batch) > 1 and (width > self.args.max_input_tokens or width * len(batch) > self.args.max_batch_tokens):
            order = sorted(range(len(batch)), key=lambda i: len(texts[i]))  # group similar lengths
            half = len(batch) // 2
            self.run([batch[i] for i in order[:half]])
            self.run([batch[i] for i in order[half:]])
            return
        if width > self.args.max_input_tokens:
            raise ValueError(f"prompt has {width} tokens > {self.args.max_input_tokens}")
        try:
            self._generate(batch, enc)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch) == 1:
                raise
            self.n_oom_splits += 1
            print(f"[oom] batch={len(batch)} width={width}; splitting", flush=True)
            half = len(batch) // 2
            self.run(batch[:half])
            self.run(batch[half:])

    @torch.inference_mode()
    def _generate(self, batch: list[Job], enc) -> None:
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        j0 = batch[0]
        kw = dict(max_new_tokens=max(j.max_tokens for j in batch), pad_token_id=self.tok.pad_token_id,
                  eos_token_id=list(self.eos_ids))
        if j0.temperature > 0:
            kw.update(do_sample=True, temperature=j0.temperature, top_p=j0.top_p)
            if j0.top_k > 0:
                kw["top_k"] = j0.top_k
        else:
            kw.update(do_sample=False)
        out = self.model.generate(**enc, **kw)
        plen = enc["input_ids"].shape[1]
        for i, job in enumerate(batch):
            ids = out[i, plen:].tolist()
            finish = "length"
            for k, t in enumerate(ids):
                if t in self.eos_ids:
                    ids, finish = ids[:k], "stop"
                    break
            if len(ids) > job.max_tokens:
                ids, finish = ids[: job.max_tokens], "length"
            text = self.tok.decode(ids, skip_special_tokens=True)
            if "</think>" in text:
                text = text[text.rfind("</think>") + len("</think>"):]
            cuts = [text.find(s) for s in job.stop if s and text.find(s) >= 0]
            if cuts:
                text, finish = text[: min(cuts)], "stop"
            n_prompt = int(enc["attention_mask"][i].sum())
            job.result = {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": self.args.served_model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text.strip()}, "finish_reason": finish}],
                "usage": {"prompt_tokens": n_prompt, "completion_tokens": len(ids), "total_tokens": n_prompt + len(ids)},
            }

    def loop(self) -> None:
        while True:
            batch = self.next_batch()
            try:
                self.run(batch)
            except Exception as exc:  # report to every waiter, keep serving
                torch.cuda.empty_cache()
                for j in batch:
                    if j.result is None:
                        j.error = f"{type(exc).__name__}: {exc}"
            for j in batch:
                j.done.set()


def make_handler(engine: Engine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def send(self, code: int, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/v1/models"):
                self.send(200, {"object": "list", "data": [{"id": engine.args.served_model_name, "object": "model"}]})
            else:
                self.send(404, {"error": "not found"})

        def do_POST(self):
            if not self.path.rstrip("/").endswith("/chat/completions"):
                return self.send(404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                job = Job(body)
            except Exception as exc:
                return self.send(400, {"error": {"message": str(exc)}})
            engine.q.put(job)
            job.done.wait()
            if job.error:
                return self.send(500, {"error": {"message": job.error}})
            self.send(200, job.result)

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Hugging Face model id or local model directory")
    p.add_argument("--served-model-name", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--max-batch", type=int, default=8)
    p.add_argument("--batch-wait-ms", type=int, default=50)
    p.add_argument("--max-input-tokens", type=int, default=32768)
    p.add_argument("--max-batch-tokens", type=int, default=16384,
                   help="cap on padded prompt tokens per generate() call (batch size x longest prompt)")
    p.add_argument("--local-files-only", action="store_true", help="do not download from the Hugging Face Hub")
    args = p.parse_args()
    engine = Engine(args)
    print(f"[ready] {args.served_model_name} on :{args.port} device={engine.model.device}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine)).serve_forever()


if __name__ == "__main__":
    main()
