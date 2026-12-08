#!/usr/bin/env python3
"""Replace the Qwen3.6-27B controller with Muse-Glimmer-30B for the offline F1_end metric, running the ORIGINAL
evaluation code (code/evaluation/scripts/run_patientlm_controller_eval.py on the 1,000 held-out HealthChat cases).

The evaluation replays reference dialogues and advances the disclosure state by the gold action, so every
controller prompt is independent of earlier predictions. We therefore run in three phases:

  dump    : run the original script with a stub model, recording every prompt (CPU)
  gen     : batched greedy generation with Muse for all unique prompts (GPU, sharded)
  merge   : merge the generation shards into one cache file
  replay  : run the original script again, answering each prompt from the cache,
            so parsing, fallbacks, calibration and metrics are exactly the original code (CPU)

--variant fix appends the extra Muse controller rules (muse_controller_extra_rules.txt) to the pending-item
decision rules, as in the interactive Llama+Muse simulation. The terminal-item prompt is unchanged, so its
answers are shared with the original-prompt cache (muse_responses.jsonl next to the fix cache).

Run from the repository root. The Muse helpers (load_muse, generate_batch, split_channels, stop_token_ids) come
from judge_dcs_muse.py in MUSE_JUDGE_DIR (default code/experiments/judge_robustness).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SCRIPTS = REPO / "code" / "evaluation" / "scripts"
ENDF1 = SCRIPTS / "run_patientlm_controller_eval.py"
MUSE_JUDGE_DIR = Path(os.environ.get("MUSE_JUDGE_DIR", REPO / "code" / "experiments" / "judge_robustness"))
MUSE = "meta-models/Muse-Glimmer-30B"
ENDF1_SAMPLE = "data/evaluation/sample_test.jsonl"
STUB = '{"action": "keep", "reason": "prompt-dump stub"}'

# Extra controller rules for Muse: with the original prompt Muse often keeps to "wait for the patient
# to say the pending item first". Rules 7 and 8 (muse_controller_extra_rules.txt) are appended to the
# pending-item decision rules; nothing else in the prompt changes. The terminal-item prompt is untouched,
# so F1_end (decided only at terminal steps; terminate is impossible with a pending item) is unaffected.
PENDING_ANCHOR = "\n\nAvailable Actions:\nkeep, pop"
FIX_RULE = "\n" + open(HERE / "muse_controller_extra_rules.txt", encoding="utf-8").read().strip("\n")


def apply_fix(text: str) -> str:
    assert text.count(PENDING_ANCHOR) == 1
    return text.replace(PENDING_ANCHOR, FIX_RULE + PENDING_ANCHOR)


def is_pending(user: str) -> bool:
    return PENDING_ANCHOR in user


def key_of(system: str, user: str) -> str:
    return hashlib.sha1((system + "\x00" + user).encode("utf-8")).hexdigest()


def load_module(path: Path, name: str):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_cache(path: Path) -> dict[str, dict]:
    cache = {}
    if path.exists():
        for line in path.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                cache[r["key"]] = r
    return cache


# --------------------------------------------------------------------------- dump / replay
def run_target(target: str, mode: str, prompts_path: Path, cache_path: Path, out_dir: Path,
               variant: str = "orig", sample: str = ENDF1_SAMPLE) -> None:
    """mode='dump' records prompts; mode='replay' answers from the Muse cache."""
    seen: set[str] = set()
    prompts_f = prompts_path.open("a", encoding="utf-8") if mode == "dump" else None
    cache = load_cache(cache_path) if mode == "replay" else {}
    if mode == "replay" and variant == "fix":  # terminal prompts are shared with the original run
        orig = load_cache(cache_path.with_name("muse_responses.jsonl"))
        cache = {**orig, **cache}
    missing = []

    def answer(system: str, user: str) -> str:
        k = key_of(system, user)
        if mode == "dump":
            if k not in seen:
                seen.add(k)
                prompts_f.write(json.dumps({"key": k, "target": target, "system": system, "user": user}, ensure_ascii=False) + "\n")
            return STUB
        if k not in cache:
            missing.append(k)
            raise KeyError(f"prompt {k} not in Muse cache")
        r = cache[k]
        # Final (user-channel) text; if Muse never reached a final message, pass the raw
        # output so the original parser marks it invalid and applies its fallback.
        return r["final"] if r["has_final"] else r["raw"]

    out_dir.mkdir(parents=True, exist_ok=True)
    if target == "endf1":
        mod = load_module(ENDF1, "run_patientlm_controller_eval")
        if variant == "fix":
            mod.CTRL.EVAL_USER_PROMPT_PENDING_NODE_CTRL = apply_fix(mod.CTRL.EVAL_USER_PROMPT_PENDING_NODE_CTRL)
        mod.load_model = lambda path: (None, None)

        def gen(tok, model, user_prompt, max_new_tokens):
            return answer(mod.CTRL.EVAL_SYSTEM_PROMPT, user_prompt), 0, 0.0

        mod.generate_controller = gen
        out = out_dir / f"endf1_{mode}.jsonl"
        if out.exists():
            out.unlink()
        sys.argv = [str(ENDF1), "--sample", str(sample), "--output", str(out),
                    "--controller-model", MUSE]
        mod.main()
        if mode == "replay":
            rows = [json.loads(l) for l in out.open() if l.strip()]
            rows = [r for r in rows if r.get("probe") == "termination"]
            tp = sum(r["gold_end"] and r["pred_end"] for r in rows)
            fp = sum((not r["gold_end"]) and r["pred_end"] for r in rows)
            fn = sum(r["gold_end"] and not r["pred_end"] for r in rows)
            f1 = 2 * tp / (2 * tp + fp + fn)
            summary = {"decisions": len(rows), "cases": len({r["id"] for r in rows}),
                       "tp": tp, "fp": fp, "fn": fn, "f1_end": f1}
            (out_dir / "endf1_summary.json").write_text(json.dumps(summary, indent=2))
            print("F1_end", summary)
    if prompts_f:
        prompts_f.close()
        print(f"[dump] {target}: {len(seen)} unique prompts -> {prompts_path}")
    if missing:
        print(f"[replay] {target}: {len(missing)} prompts missing from cache")


# --------------------------------------------------------------------------- gen
def gen(args) -> None:
    import torch  # noqa: F401

    sys.path.insert(0, str(SCRIPTS))
    sys.path.insert(0, str(MUSE_JUDGE_DIR))
    from judge_dcs_muse import generate_batch, load_muse, split_channels, stop_token_ids

    prompts = {}
    for line in Path(args.prompts).open(encoding="utf-8"):
        r = json.loads(line)
        if args.only == "terminal" and is_pending(r["user"]):
            continue
        if args.only == "pending" and not is_pending(r["user"]):
            continue
        if args.variant == "fix":
            if not is_pending(r["user"]):
                continue  # terminal prompts unchanged; answered by the original cache
            r = dict(r, user=apply_fix(r["user"]))
            r["key"] = key_of(r["system"], r["user"])
        prompts.setdefault(r["key"], r)
    keys = sorted(prompts)
    keys = [k for i, k in enumerate(keys) if i % args.num_shards == args.shard]
    out = Path(args.cache).with_name(Path(args.cache).stem + f".{args.tag}shard{args.shard}.jsonl")
    done = set()
    for p in Path(args.cache).parent.glob(Path(args.cache).stem + ".*shard*.jsonl"):
        done |= set(load_cache(p))
    todo = [k for k in keys if k not in done]
    # Sort by prompt length so each batch has similar lengths (less padding).
    todo.sort(key=lambda k: len(prompts[k]["system"]) + len(prompts[k]["user"]))
    print(f"shard {args.shard}/{args.num_shards}: {len(keys)} prompts, {len(todo)} to do", flush=True)

    tok, model = load_muse(args.model)
    stops = stop_token_ids(tok)
    t0 = time.time()
    n = 0
    with out.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i : i + args.batch_size]
            msgs = [[{"role": "system", "content": prompts[k]["system"]},
                     {"role": "user", "content": prompts[k]["user"]}] for k in batch]
            def gen_safe(ms):  # on CUDA OOM, split the batch in halves (long prompts at the tail)
                try:
                    return generate_batch(model, tok, ms, args.reasoning_strength, args.max_new_tokens, stops)[0]
                except torch.cuda.OutOfMemoryError:
                    if len(ms) == 1:  # single prompt does not fit: record it, keep going
                        torch.cuda.empty_cache()
                        print("OOM on a single prompt -> recorded as OOM", flush=True)
                        return [("OOM_SINGLE_PROMPT", 0, 0)]
                    torch.cuda.empty_cache()
                    h = len(ms) // 2
                    print(f"OOM at batch {len(ms)} -> split", flush=True)
                    return gen_safe(ms[:h]) + gen_safe(ms[h:])
            results = gen_safe(msgs)
            for k, (raw, n_in, n_out) in zip(batch, results):
                final, reasoning, has_final = split_channels(raw)
                f.write(json.dumps({"key": k, "target": prompts[k]["target"], "final": final,
                                    "has_final": has_final, "raw": raw, "input_tokens": n_in,
                                    "output_tokens": n_out}, ensure_ascii=False) + "\n")
            f.flush()
            n += len(batch)
            el = time.time() - t0
            print(f"[{time.strftime('%F %T')}] shard {args.shard}: {n}/{len(todo)} "
                  f"({n / el:.2f}/s, eta {(len(todo) - n) / max(n / el, 1e-9) / 3600:.1f}h)", flush=True)


def merge_cache(cache: Path) -> None:
    rows = {}
    for p in sorted(cache.parent.glob(cache.stem + ".*shard*.jsonl")):
        rows.update(load_cache(p))
    with cache.open("w", encoding="utf-8") as f:
        for r in rows.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"merged {len(rows)} responses -> {cache}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["dump", "gen", "merge", "replay"])
    p.add_argument("--targets", default="endf1")
    p.add_argument("--sample", default=ENDF1_SAMPLE, help="held-out HealthChat cases for F1_end")
    p.add_argument("--prompts", default="results/cross_family/controller_swap/prompts.jsonl")
    p.add_argument("--cache", default="results/cross_family/controller_swap/muse_responses.jsonl")
    p.add_argument("--out-dir", default="results/cross_family/controller_swap")
    p.add_argument("--model", default=MUSE)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--reasoning-strength", default="low")
    p.add_argument("--variant", choices=["orig", "fix"], default="orig")
    p.add_argument("--only", choices=["all", "terminal", "pending"], default="all")
    p.add_argument("--tag", default="", help="shard file tag, e.g. 'r2' -> .r2shard0.jsonl")
    args = p.parse_args()

    if args.phase == "dump":
        Path(args.prompts).parent.mkdir(parents=True, exist_ok=True)
        Path(args.prompts).unlink(missing_ok=True)
        for t in args.targets.split(","):
            run_target(t, "dump", Path(args.prompts), Path(args.cache), Path(args.out_dir) / "dump", sample=args.sample)
    elif args.phase == "gen":
        gen(args)
    elif args.phase == "merge":
        merge_cache(Path(args.cache))
    else:
        for t in args.targets.split(","):
            run_target(t, "replay", Path(args.prompts), Path(args.cache),
                       Path(args.out_dir) / ("replay" if args.variant == "orig" else "replay_fix"), args.variant,
                       sample=args.sample)


if __name__ == "__main__":
    main()
