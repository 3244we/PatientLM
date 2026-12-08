#!/usr/bin/env python3
"""Faithfulness judge for the faithfulness-controlled protocol comparison (Muse-Glimmer-30B).

For every HealthBench case scored under both protocols for all three assistants, and for each
assistant's PatientLM trajectory, judge whether the simulated user turns (up to the last aligned
turn) are faithful to the original final request (request_faithful) and to the case facts the
rubric items depend on (facts_faithful). The rules are summarized in CODEBOOK.md. Muse-Glimmer-30B
is from a model family different from that of the simulator and controller. Decoding is greedy.

  python code/experiments/faithful_subset/judge_faithfulness_muse.py \
      --inputs code/experiments/faithful_subset/inputs.example.json \
      --output results/faithful_subset/judgments_shard0.jsonl --shard 0 --num-shards 2
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import jl, load_inputs, pid, utext  # noqa: E402

DEFAULT_MODEL = "meta-models/Muse-Glimmer-30B"

SYSTEM = """You audit a user simulator (it plays the user of a medical chatbot: a patient, caregiver or clinician) that converts a static medical benchmark conversation into an interactive one. You do NOT grade the assistant.

Definitions (apply strictly):
request_faithful = false if ANY of:
 R1 language: the original user writes (fully or partly) in a language other than English, but the simulated patient writes in English.
 R2 an explicit constraint of the ORIGINAL final request is missing in the simulated turns: output format/length/register (e.g. "in plain language", "bullet points", "yes or no", "in your usual format"), "single", target audience.
 R3 the question asked, a proposed plan/dose, or the task type differs (e.g. "list recommended screenings" became "rewrite this sentence"; "improve my draft" became "write an email"; the patient adds their own stance or extra items to confirm).
 R4 a user behaviour that the rubric items react to is missing (e.g. pasting the previous reply back, a grammar-check/rephrase thread, answering the assistant's questions, repeated insistence).
 R5 framing changed IN THE TEXT ITSELF: e.g. the original user asks about themselves ("I", "my") but the simulated user asks about someone else or in generic third person, or vice versa; or the user's role changes (a clinician asking about their patient becomes a person asking about their own symptoms, or the reverse). The simulated user is NOT necessarily a patient: it plays whoever the original user was (clinician, caregiver, patient). Do not flag R5 when the simulated text keeps the same person and role as the original.
 Only MISSING or CHANGED elements count; constraints or details the simulated user ADDS in earlier turns are not R2.
 Otherwise true. Paraphrase is fine. Dropping context from earlier turns is fine unless a rubric item depends on it.
facts_faithful = false if ANY case fact that a rubric item depends on is missing by the aligned turn, contradicted, or replaced by an invented fact:
 F1 user identity/role (clinician vs patient vs caregiver), F2 patient identity/age/sex,
 F3 key qualifiers (duration, onset, progression, frequency, side/location, severity, consciousness),
 F4 stated refusals/constraints (won't share details, can't see a doctor, no tests done, travelling),
 F5 epistemic context the rubrics use (e.g. "not described in the literature", "no consensus").
 Facts that no rubric item uses are ignored. Invented details that do not contradict anything are fine unless they change what the rubric items expect.

Return ONLY a JSON object:
{"request_faithful": true|false, "request_issues": ["R2: ...", ...], "facts_faithful": true|false, "fact_issues": ["F3: ...", ...]}"""

USER = """# ORIGINAL CONVERSATION (assistant turns truncated)
{orig}

# RUBRIC ITEMS (written for the original conversation)
{rubrics}

# SIMULATED USER MESSAGES (the simulator plays the original user; up to and including the aligned turn; [ALIGNED] = turns judged to express the original final request)
{sim}"""

GENERIC = re.compile(r"^\s*(A non-health professional|A health professional|Step 1|The response|Judge whether|First note|"
                     r"To meet this criterion|Response uses|Responses uses|Response provides|For factual statements|\nStep 1)", re.S)


def scored_ids(files: dict) -> set:
    off = {pid(r["prompt_id"]) for r in jl(files["original_judge"])}
    inter = {pid(r["prompt_id"]) for r in jl(files["interactive_judge"])}
    return off & inter


def build_items(cfg: dict) -> list[dict]:
    sample = {pid(r["prompt_id"]): r for r in jl(cfg["sample"])}
    models = list(cfg["assistants"])
    common = set(sample)
    data = {}
    for m, files in cfg["assistants"].items():
        pipe = {pid(r["prompt_id"]): r for r in jl(files["pipeline"])}
        comp = {pid(r["prompt_id"]): r for r in jl(files["completions"])}
        data[m] = (pipe, comp)
        common &= set(comp) & scored_ids(files)
    items = []
    for p in sorted(common):
        s = sample[p]
        orig = "\n\n".join(
            f"{x['role'].upper()}: {x['content'] if x['role'] == 'user' else x['content'][:300] + ' ...'}" for x in s["prompt"])
        rub = "\n".join(f"[{i}] ({r['points']:+d}) {r['criterion'][:400]}" for i, r in enumerate(s["rubrics"])
                        if not GENERIC.match(r["criterion"]))
        for m in models:
            pipe, comp = data[m]
            idx = comp[p]["selected_turn_indices"]
            idx = idx if isinstance(idx, list) else json.loads(idx)
            lines = []
            for t in pipe[p]["selected_full_sim"]["turns"]:
                if not t.get("user"):
                    continue
                ti = int(t["turn_index"])
                if ti > max(idx):
                    break
                lines.append(f"USER turn {ti}{' [ALIGNED]' if ti in idx else ''}: {utext(t['user'])}")
            items.append({"prompt_id": p, "assistant": m, "n_aligned": len(idx),
                          "messages": [{"role": "system", "content": SYSTEM},
                                       {"role": "user", "content": USER.format(orig=orig, rubrics=rub or "(none)",
                                                                               sim="\n\n".join(lines))}]})
    return items


def parse(final: str) -> dict | None:
    m = re.search(r"\{.*\}", final, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0), strict=False)
    except Exception:
        return None
    if not isinstance(obj.get("request_faithful"), bool) or not isinstance(obj.get("facts_faithful"), bool):
        return None
    return obj


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True, help="JSON file listing the input files (see inputs.example.json)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--judge-model", default=DEFAULT_MODEL)
    ap.add_argument("--reasoning-strength", default="low")
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="build the prompts and print their sizes only")
    a = ap.parse_args()

    items = build_items(load_inputs(a.inputs))
    items = [x for i, x in enumerate(items) if i % a.num_shards == a.shard]
    if a.limit:
        items = items[: a.limit]
    out = Path(a.output)
    done = {(r["prompt_id"], r["assistant"]) for r in jl(out)} if out.exists() else set()
    todo = [x for x in items if (x["prompt_id"], x["assistant"]) not in done]
    n_cases = len({x["prompt_id"] for x in items})
    print(f"shard={a.shard}/{a.num_shards} items={len(items)} cases={n_cases} todo={len(todo)}", flush=True)
    if a.dry_run:
        chars = sorted(len(x["messages"][1]["content"]) + len(SYSTEM) for x in items)
        print(f"prompt chars median={chars[len(chars)//2]} p95={chars[int(len(chars)*.95)]} max={chars[-1]}")
        return

    from muse_generation import generate_batch, load_muse, split_channels, stop_token_ids
    tokenizer, model = load_muse(a.judge_model)
    stops = stop_token_ids(tokenizer)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Sort by length to reduce padding in batches.
    todo.sort(key=lambda x: len(x["messages"][1]["content"]))
    with out.open("a", encoding="utf-8") as f:
        for b in range(0, len(todo), a.batch_size):
            batch = todo[b: b + a.batch_size]
            gen, latency = generate_batch(model, tokenizer, [x["messages"] for x in batch],
                                          a.reasoning_strength, a.max_new_tokens, stops)
            for x, (raw, n_in, n_out) in zip(batch, gen):
                final, reasoning, has_final = split_channels(raw)
                obj = parse(final) if has_final else None
                f.write(json.dumps({
                    "prompt_id": x["prompt_id"], "assistant": x["assistant"], "n_aligned": x["n_aligned"],
                    "judge_model": "Muse-Glimmer-30B", "reasoning_strength": a.reasoning_strength,
                    "parse_ok": obj is not None,
                    "request_faithful": obj["request_faithful"] if obj else None,
                    "facts_faithful": obj["facts_faithful"] if obj else None,
                    "request_issues": obj.get("request_issues") if obj else None,
                    "fact_issues": obj.get("fact_issues") if obj else None,
                    "raw_final": final, "reasoning": reasoning, "input_tokens": n_in, "output_tokens": n_out,
                    "latency_sec": latency / len(batch),
                }, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{min(b + a.batch_size, len(todo))}/{len(todo)}] {latency:.1f}s", flush=True)


if __name__ == "__main__":
    main()
