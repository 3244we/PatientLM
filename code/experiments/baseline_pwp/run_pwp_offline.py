#!/usr/bin/env python3
"""PWP generations for the offline diagnostics of the simulator results table (PPL, FTD, ID, End F1, Nat, RA, IA).

Outputs use exactly the formats of the scripts that produced the other rows of the table,
so the original summarizers, judges and EditLens scorer run on them unchanged.

Mode ``healthchat`` (PPL, FTD, ID, End F1, Nat) replays each held-out HealthChat
dialogue with teacher forcing, as PWP's own ``simulate_conversation`` does: the
doctor slot gets a fixed opener at turn 0 and then the reference assistant turns;
at every turn PWP's classifier first updates the disclosure grid. Per turn it
writes:
  * ``first_turn`` (turn 0, ending not allowed) and ``termination`` (after each
    reference assistant turn, ending allowed; gold end at the last one) rows in the
    format of ``code/evaluation/scripts/run_userlm_base_eval.py`` (guardrails: up to --max-retries
    attempts, 3-25 words, no repeat of earlier reference user turns, keep the last
    attempt on failure);
  * the exact conditioning context for PPL (system prompt, PWP-format history,
    reference target), scored later by ``score_pwp_ppl.py``. The reference user
    turn is then committed as the patient's answer.

Mode ``probe`` (RA, IA) teacher-forces the probe's opening user message after the
opener, hands PWP the scripted assistant reply, and samples one turn (single sample,
no filtering, ending allowed) in the format of ``code/evaluation/scripts/run_intent_adherence_user_eval.py``
/ ``run_role_adherence_user_eval.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_pwp_full_sim import PWPPatient, load_jsonl, with_goal  # noqa: E402
from pwp_local_llm import ministral_meta_llm, qwen_llm  # noqa: E402
from run_full_sim_completion_eval import word_count  # noqa: E402  (path set by run_pwp_full_sim)


def reference_pairs(row: dict) -> list[tuple[str, str]]:
    """Same pairs as run_user_turn_ppl.scored_turns / run_userlm_base_eval.reference_pairs."""
    pairs = [
        (str(t.get("user_text") or ""), str(t.get("assistant_text") or ""))
        for t in row.get("turns") or []
        if t.get("user_text") and t.get("assistant_text")
    ]
    if pairs:
        return pairs
    return [
        (str(q or ""), str(a or ""))
        for q, a in zip(row.get("all_questions") or [], row.get("ref_answers") or [])
        if q and a
    ]


def make_patient(case: dict, args, conv_llm, meta_llm) -> PWPPatient:
    theta = case["hexaco"]
    return PWPPatient(
        case_description=dict(case["pwp_case"]),
        h=theta["H"], e=theta["E"], x=theta["X"], a=theta["A"], c=theta["C"], o=theta["O"],
        llm=conv_llm, meta_llm=meta_llm,
        level=args.level, register=args.register, answer_form=args.answer_form,
    )


def turn_meta(turn: dict) -> dict:
    return {k: turn[k] for k in ("relevant_fields", "question_form", "form_directive_applied", "visible_fields")}


async def replay_healthchat(row: dict, case: dict, args, conv_llm, meta_llm) -> tuple[list[dict], list[dict]]:
    pairs = reference_pairs(row)
    case = with_goal(case, pairs[0][0][:500] if pairs else "")
    patient = make_patient(case, args, conv_llm, meta_llm)
    gen_rows: list[dict] = []
    ctx_rows: list[dict] = []
    question = args.opener
    for t in range(len(pairs) + 1):
        turn = await patient.prepare(question)
        t0 = time.time()
        if t == 0:
            res = await patient.generate(turn, allow_end=False, previous_texts=[], max_retries=args.max_retries,
                                         min_words=args.min_words, max_words=args.max_words, on_failure="last")
            gen_rows.append({"model_kind": args.model_label, "probe": "first_turn", "id": row["id"],
                             **res, "latency_sec": time.time() - t0, **turn_meta(turn)})
        else:
            d = t - 1
            res = await patient.generate(turn, allow_end=True, previous_texts=[u for u, _ in pairs[:t]],
                                         max_retries=args.max_retries, min_words=args.min_words,
                                         max_words=args.max_words, on_failure="last")
            gen_rows.append({"model_kind": args.model_label, "probe": "termination", "id": row["id"],
                             "decision_index": d, "gold_end": d == len(pairs) - 1, "pred_end": bool(res["ended"]),
                             **res, "latency_sec": time.time() - t0, **turn_meta(turn)})
        if t < len(pairs):
            user_text, assistant_text = pairs[t]
            ctx_rows.append({"model_kind": args.model_label, "id": row["id"], "turn_index": t,
                             "system": turn["system"], "messages": turn["history"],
                             "target": user_text.strip(), **turn_meta(turn)})
            patient.commit(turn, user_text)
            question = assistant_text
    persona = {"latent_role": patient.latent_role_description, "leisure_mask": getattr(patient, "leisure_info_mask", None),
               "tangent_topic": patient.tangent_topic, "prior_belief": patient.prior_belief,
               "emotional_state": patient.current_emotional_state,
               "chiefcomplaint": case["pwp_case"].get("chiefcomplaint"),
               "chiefcomplaint_filled_from_goal": case["chiefcomplaint_filled_from_goal"]}
    for r in gen_rows:
        r["pwp_persona"] = persona
    return gen_rows, ctx_rows


def with_probe_goal(case: dict, row: dict) -> dict:
    """Give PWP the probe's goal, as the other simulators get it in their system prompt.

    The probes are non-medical (CommonsenseQA / Natural Questions), so PWP's medical
    extraction often returns no chief complaint ("Unknown", "None") and the case would not
    contain what the user wants; ``with_goal`` then puts the probe question there.
    """
    return with_goal(case, str(row.get("query") or row.get("question") or row["first_user_text"]))


async def run_probe(row: dict, case: dict, args, conv_llm, meta_llm) -> dict:
    case = with_probe_goal(case, row)
    patient = make_patient(case, args, conv_llm, meta_llm)
    first = await patient.prepare(args.opener)
    patient.commit(first, str(row["first_user_text"]))
    turn = await patient.prepare(str(row["assistant_text"]))
    t0 = time.time()
    res = await patient.generate(turn, allow_end=True, previous_texts=[], max_retries=1,
                                 min_words=0, max_words=10**9, on_failure="last")
    return {"model_kind": args.model_label, "generation_model_kind": "pwp", "probe": args.probe,
            "id": row["id"], "text": res["text"], "ended": bool(res["ended"]), "raw": res.get("raw"),
            "latency_sec": time.time() - t0, "word_count": word_count(res["text"]), **turn_meta(turn),
            "pwp_latent_role": patient.latent_role_description,
            "pwp_chiefcomplaint": case["pwp_case"].get("chiefcomplaint"),
            "chiefcomplaint_filled_from_goal": case["chiefcomplaint_filled_from_goal"]}


def append_rows(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()


async def main_async(args: argparse.Namespace) -> None:
    rows = load_jsonl(args.data)
    cases = {c["id"]: c for c in load_jsonl(args.cases)}
    # limit and shard first, then drop rows without a case (stable shard membership across resumes)
    if args.limit > 0:
        rows = rows[: args.limit]
    if args.num_shards > 1:
        rows = rows[args.shard_index :: args.num_shards]
    rows = [r for r in rows if r["id"] in cases]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    first_probe = "first_turn" if args.mode == "healthchat" else args.probe
    done = {str(r["id"]) for r in load_jsonl(str(out)) if r.get("probe") == first_probe} if out.exists() else set()
    todo = [r for r in rows if str(r["id"]) not in done]
    print(f"[pwp-offline {args.mode}] rows={len(rows)} done={len(done)} todo={len(todo)}", flush=True)

    conv_llm = qwen_llm(args.conv_base_url, args.conv_model, temperature=args.temperature, top_p=args.top_p,
                        top_k=args.top_k, max_tokens=args.patient_max_new_tokens, use_cache=False)
    meta_llm = ministral_meta_llm(args.meta_base_url, args.meta_model)
    sem = asyncio.Semaphore(args.concurrency)
    ctx_out = Path(args.ppl_contexts_output) if args.ppl_contexts_output else None

    async def one(row: dict):
        async with sem:
            random.seed(f"{args.seed}:{row['id']}")
            try:
                if args.mode == "healthchat":
                    return await replay_healthchat(row, cases[row["id"]], args, conv_llm, meta_llm)
                return [await run_probe(row, cases[row["id"]], args, conv_llm, meta_llm)], []
            except Exception as exc:
                print(f"[fail] id={row['id']} {type(exc).__name__}: {exc}", flush=True)
                return None

    t0, n = time.time(), 0
    for coro in asyncio.as_completed([one(r) for r in todo]):
        res = await coro
        if res is None:
            continue
        gen_rows, ctx_rows = res
        if ctx_out is not None and ctx_rows:
            append_rows(ctx_out, ctx_rows)  # contexts first: the done-set is read from the output file
        append_rows(out, gen_rows)
        n += 1
        if n % 10 == 0:
            print(f"[progress] {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print(f"[pwp-offline {args.mode}] finished {n}/{len(todo)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["healthchat", "probe"], required=True)
    p.add_argument("--data", required=True, help="healthchat: sample_test jsonl; probe: intent/role probe jsonl")
    p.add_argument("--cases", required=True, help="build_pwp_cases.py output for the same rows")
    p.add_argument("--output", required=True)
    p.add_argument("--ppl-contexts-output", default="", help="healthchat mode: per-turn PPL contexts")
    p.add_argument("--probe", choices=["intent_adherence", "role_adherence"], default="intent_adherence")
    p.add_argument("--model-label", default="pwp_qwen35_9b")
    p.add_argument("--conv-base-url", default="http://127.0.0.1:8128/v1")
    p.add_argument("--conv-model", default="qwen3.5-9b")
    p.add_argument("--meta-base-url", default="http://127.0.0.1:8129/v1")
    p.add_argument("--meta-model", default="ministral-3-14b")
    p.add_argument("--level", default="B")
    p.add_argument("--register", choices=["written", "spoken"], default="written")
    p.add_argument("--answer-form", type=float, default=0.45)
    p.add_argument("--opener", default="Hello, how can I help you today?")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--patient-max-new-tokens", type=int, default=96)
    p.add_argument("--max-retries", type=int, default=8, help="healthchat mode (as for prompted Qwen3.6-27B)")
    p.add_argument("--min-words", type=int, default=3)
    p.add_argument("--max-words", type=int, default=25, help="generate_with_guardrails uses 3-25 words")
    p.add_argument("--seed", default="20261109")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--limit", type=int, default=-1)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
