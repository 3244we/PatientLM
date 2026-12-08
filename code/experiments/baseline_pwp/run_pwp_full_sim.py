#!/usr/bin/env python3
"""PatientsWithPersonality (Schlager et al., 2026) as a closed-loop baseline in the simulator results table (DCS).

PWP runs unmodified (third_party/PatientsWithPersonality, pinned commit) inside
the same online protocol as every other simulator in the table:

- the same 1,000 HealthBench cases, with GPT-5.4 as the assistant
  (``openai_assistant_turn``: same system prompt, 2,048 output tokens);
- at most 15 patient turns and 96 new tokens per patient turn;
- the acceptance rules of the local prompted baselines
  (``run_full_sim_completion_eval.generate_user_turn``): up to 8 attempts,
  3-45 words, no exact repeat of an earlier patient turn, no ending on the
  first turn, and fallback to the last non-empty candidate;
- output rows in the format ``judge_final_dialogue_success.py`` reads.

Two adaptations are unavoidable and kept minimal:

1. PWP patients answer a doctor and never speak first. Turn 0 therefore
   answers a fixed opener (``--opener``); from then on, each GPT-5.4 reply is
   passed to PWP as the "doctor" turn.
2. PWP has no way to end a conversation (the doctor ends it). Like the
   prompted baselines, the patient system prompt gets the same
   ``<END_CONVERSATION>`` instruction, worded for the patient.

PWP's query-conditioned disclosure grid, latent role, question-form
classification and style directives are untouched. The conversational model
gets retries without the response cache (PWP's cache would otherwise replay one
sample); field classification runs once per turn, as in ``get_response``.

Persona: the per-case HEXACO levels extracted by build_pwp_cases.py. Conversational model: Qwen3.5-9B
(temperature 0.7, top-p 0.8, top-k 20, thinking off); meta-model: Ministral-3-14B (PWP's configuration),
both served by common/hf_openai_server.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVAL_SCRIPTS = ROOT / "code" / "evaluation" / "scripts"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(os.environ.get("PWP_DIR", HERE / "third_party" / "PatientsWithPersonality"))))
sys.path.insert(0, str(EVAL_SCRIPTS))

from openai import OpenAI  # noqa: E402

from pwp_local_llm import ministral_meta_llm, qwen_llm  # noqa: E402
from patient_simulator.patients.pwp import (  # noqa: E402
    LEISURE_FIELDS,
    MEDICAL_FIELDS,
    PatientsWithPersonality,
)
from patient_simulator.prompts.patient_prompts import PWP_FORM  # noqa: E402
from run_full_sim_completion_eval import normalize_text, word_count  # noqa: E402
from run_openai_assistant_healthbench_full_sim import (  # noqa: E402
    SharedBudget,
    cumulative_add,
    openai_assistant_turn,
)

END_MARK = "<END_CONVERSATION>"
END_INSTRUCTION = (
    "\n\nWhen simulating the patient, if the patient's goal has already been satisfied by the "
    f"conversation, output exactly {END_MARK}. Otherwise, write only the next natural patient message."
)


class PWPPatient(PatientsWithPersonality):
    """PWP with an end-of-conversation option and per-turn retries."""

    def _build_system_prompt(self) -> str:
        return super()._build_system_prompt() + END_INSTRUCTION

    def visible_fields(self) -> dict[str, str]:
        return {
            f: v
            for f, v in (self.case_description or {}).items()
            if f in LEISURE_FIELDS + MEDICAL_FIELDS and str(v).strip()
        }

    async def prepare(self, question: str) -> dict[str, Any]:
        """Classify the doctor turn (updates the disclosure grid) and freeze this turn's context.

        One style draw per turn, as in PWP's get_response. The returned context is what both
        generation and PPL scoring condition on.
        """
        await self._ensure_initialized()
        relevant = await self._classify_relevant_fields(question)
        system_prompt = self._build_system_prompt()
        return {
            "question": question,
            "system": system_prompt,
            "history": [*self.conversation_history, {"role": "user", "content": question}],
            "relevant_fields": relevant,
            "question_form": self.last_question_form,
            "form_directive_applied": bool(PWP_FORM.get(self.last_question_form))
            and PWP_FORM[self.last_question_form] in system_prompt,
            "visible_fields": self.visible_fields(),
        }

    def commit(self, turn: dict[str, Any], patient_text: str) -> None:
        """Append the patient's answer (generated, or the reference under teacher forcing)."""
        self.conversation_history = [*turn["history"], {"role": "assistant", "content": patient_text}]

    async def respond(
        self,
        question: str,
        *,
        allow_end: bool,
        previous_texts: list[str],
        max_retries: int,
        min_words: int,
        max_words: int,
    ) -> dict[str, Any]:
        t0 = time.time()
        turn = await self.prepare(question)
        result = await self.generate(turn, allow_end=allow_end, previous_texts=previous_texts,
                                     max_retries=max_retries, min_words=min_words, max_words=max_words)
        if result["text"] and not result["ended"]:
            self.commit(turn, result["text"])
        result.update(
            {
                "pwp_input": question,
                "relevant_fields": turn["relevant_fields"],
                "question_form": turn["question_form"],
                "form_directive_applied": turn["form_directive_applied"],
                "visible_fields": turn["visible_fields"],
                "latency_sec": time.time() - t0,
            }
        )
        return result

    async def generate(
        self,
        turn: dict[str, Any],
        *,
        allow_end: bool,
        previous_texts: list[str],
        max_retries: int,
        min_words: int,
        max_words: int,
        on_failure: str = "fallback",
    ) -> dict[str, Any]:
        """Sample a patient turn for a prepared context, with the baselines' acceptance rules.

        on_failure: "fallback" keeps the last non-empty rejected candidate
        (run_full_sim_completion_eval.generate_user_turn); "last" keeps the last attempt
        (run_userlm_base_eval.generate_with_guardrails).
        """
        history, system_prompt = turn["history"], turn["system"]
        norm_prev = {normalize_text(t) for t in previous_texts}
        result: dict[str, Any] = {"text": "", "ended": False, "accepted": False, "attempts": 0}
        fallback = None
        for attempt in range(1, max_retries + 1):
            out = await self.llm.generate_response(
                prompt=history,
                system_instruction=system_prompt,
                sampling_kwargs={"stop": ["</response>", "Question:"]},
                use_cache=False,
            )
            raw = str(out["response"] or "")
            ended = END_MARK in raw
            text = raw.split("<response>")[-1].replace("</response>", "").replace(END_MARK, "").strip()
            result = {"text": text, "raw": raw, "ended": ended, "accepted": False, "attempts": attempt}
            if ended and allow_end:
                result["accepted"] = True
                break
            if ended:
                result["rejection_reason"] = "early_end"
                continue
            if text and fallback is None:
                fallback = {**result, "fallback_for_judging": True}
            if not (min_words <= word_count(text) <= max_words):
                result["rejection_reason"] = "length"
                if text:
                    fallback = {**result, "fallback_for_judging": True}
                continue
            if not normalize_text(text) or normalize_text(text) in norm_prev:
                result["rejection_reason"] = "empty_or_duplicate"
                if text:
                    fallback = {**result, "fallback_for_judging": True}
                continue
            result["accepted"] = True
            break
        if not result["accepted"] and fallback is not None and on_failure == "fallback":
            result = fallback
        return result


MOCK_REPLIES = [
    "I'm sorry to hear that. When did this start, and have you taken any medication for it?",
    "Thanks. Do you have any other medical conditions or allergies I should know about?",
    "Understood. Based on what you describe, rest and fluids are reasonable; see a doctor if it worsens.",
]


def mock_assistant_turn(turn_index: int) -> dict:
    """Zero-cost stand-in for GPT-5.4, for smoke tests only (--mock-assistant)."""
    return {"text": MOCK_REPLIES[min(turn_index, len(MOCK_REPLIES) - 1)], "openai_usage": {}, "openai_cost_usd": 0.0,
            "mock": True}


def _norm_for_loop(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def max_similarity(text: str, earlier: list[str]) -> float:
    """Highest character-level similarity (difflib ratio) of a patient turn to any earlier one."""
    t = _norm_for_loop(text)
    return max((SequenceMatcher(None, t, _norm_for_loop(e)).ratio() for e in earlier if e), default=0.0)


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


MISSING_VALUES = {"", "unknown", "none", "null", "n/a", "na", "not specified", "not mentioned", "not provided"}


def with_goal(case: dict, goal: str) -> dict:
    """Fill PWP's chief complaint (its "reason for the visit") with ``goal`` when extraction found none.

    Without it PWP does not know what the user wants (non-patient requests such as rewriting a
    clinical note, or the non-medical IA/RA probes) and invents a generic visit, whereas the
    other simulators always receive the user's goal. Nothing else in the case is changed.
    """
    pwp_case = dict(case["pwp_case"])
    if str(pwp_case.get("chiefcomplaint") or "").strip().lower() in MISSING_VALUES and goal.strip():
        pwp_case["chiefcomplaint"] = goal.strip()
        return {**case, "pwp_case": pwp_case, "chiefcomplaint_filled_from_goal": True}
    return {**case, "chiefcomplaint_filled_from_goal": False}


def first_user_text(row: dict) -> str:
    for t in row.get("turns") or []:
        if t.get("user_text"):
            return str(t["user_text"])
    return str(row.get("first_user_text") or "")


async def simulate_one(row: dict, case: dict, *, conv_llm, meta_llm, client: OpenAI, budget: SharedBudget,
                       args: argparse.Namespace) -> dict:
    case = with_goal(case, first_user_text(row)[:500])
    theta = case["hexaco"]
    patient = PWPPatient(
        case_description=dict(case["pwp_case"]),
        h=theta["H"], e=theta["E"], x=theta["X"], a=theta["A"], c=theta["C"], o=theta["O"],
        llm=conv_llm,
        meta_llm=meta_llm,
        level=args.level,
        register=args.register,
        answer_form=args.answer_form,
    )
    turns: list[dict] = []
    history: list[dict] = []
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    cost = 0.0
    stop_reason = "max_turns"
    question = args.opener
    for turn_index in range(args.max_turns):
        user = await patient.respond(
            question,
            allow_end=turn_index > 0,
            previous_texts=[t["user"]["text"] for t in turns],
            max_retries=args.max_retries,
            min_words=args.min_words,
            max_words=args.max_words,
        )
        if user["ended"] and user["accepted"]:
            stop_reason = "user_end"
            turns.append({"turn_index": turn_index, "user": user, "assistant": None})
            break
        loop_sim = max_similarity(user["text"], [t["user"]["text"] for t in turns])
        if args.loop_threshold > 0 and loop_sim >= args.loop_threshold:
            # PWP has no notion of a satisfied goal; once it repeats itself the rest of the
            # dialogue is the same request over and over until the turn cap. Stop instead of
            # sending the repeat to the assistant.
            stop_reason = "loop"
            user["loop_similarity"] = loop_sim
            turns.append({"turn_index": turn_index, "user": user, "assistant": None})
            break
        if not user["text"]:
            stop_reason = "empty_user"
            turns.append({"turn_index": turn_index, "user": user, "assistant": None})
            break
        if not budget.can_call():
            stop_reason = "budget_reached"
            turns.append({"turn_index": turn_index, "user": user, "assistant": None})
            break
        history.append({"role": "user", "content": user["text"]})
        assistant = mock_assistant_turn(turn_index) if args.mock_assistant else await asyncio.to_thread(
            openai_assistant_turn,
            client=client,
            model=args.openai_assistant_model,
            history=list(history),
            max_output_tokens=args.assistant_max_output_tokens,
            temperature=args.assistant_temperature,
            top_p=args.assistant_top_p,
            reasoning_effort=args.reasoning_effort,
            timeout=args.timeout,
            input_price=args.input_price_per_1m,
            cached_input_price=args.cached_input_price_per_1m,
            output_price=args.output_price_per_1m,
        )
        cost += float(assistant.get("openai_cost_usd") or 0.0)
        cumulative_add(usage, assistant.get("openai_usage") or {})
        budget.add(float(assistant.get("openai_cost_usd") or 0.0))
        history.append({"role": "assistant", "content": assistant["text"]})
        turns.append({"turn_index": turn_index, "user": user, "assistant": assistant})
        if not assistant["text"]:
            stop_reason = "empty_assistant"
            break
        question = assistant["text"]
    return {
        "id": row["id"],
        "model_label": args.model_label,
        "assistant_label": args.assistant_label,
        "turns": turns,
        "stop_reason": stop_reason,
        "openai_usage": usage,
        "openai_cost_usd": cost,
        "pwp": {
            "theta": theta,
            "chiefcomplaint": case["pwp_case"].get("chiefcomplaint"),
            "chiefcomplaint_filled_from_goal": case["chiefcomplaint_filled_from_goal"],
            "level": args.level,
            "register": args.register,
            "answer_form": args.answer_form,
            "opener": args.opener,
            "latent_role": patient.latent_role_description,
            "leisure_mask": getattr(patient, "leisure_info_mask", None),
            "tangent_topic": patient.tangent_topic,
            "prior_belief": patient.prior_belief,
            "emotional_state": patient.current_emotional_state,
        },
    }


def summarize(rows: list[dict]) -> dict:
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    stops: dict[str, int] = {}
    n_user = []
    fields_requested = []
    for r in rows:
        cumulative_add(usage, r.get("openai_usage") or {})
        stops[r["stop_reason"]] = stops.get(r["stop_reason"], 0) + 1
        n_user.append(sum(1 for t in r["turns"] if (t.get("user") or {}).get("text")))
        fields_requested.append(len({f for t in r["turns"] for f in (t["user"].get("relevant_fields") or [])}))
    n = len(rows) or 1
    return {
        "n_dialogues": len(rows),
        "mean_user_turns": sum(n_user) / n,
        "max_user_turns": max(n_user) if n_user else None,
        "mean_distinct_fields_requested": sum(fields_requested) / n,
        "stop_reasons": dict(sorted(stops.items())),
        "openai_usage": usage,
        "openai_cost_usd": sum(float(r.get("openai_cost_usd") or 0) for r in rows),
    }


async def main_async(args: argparse.Namespace) -> None:
    prompts = load_jsonl(args.prompts)
    cases = {c["id"]: c for c in load_jsonl(args.cases)}
    # limit and shard on the full prompt list, then drop rows without a case: shard membership
    # must not depend on which extractions succeeded, or a resume would redo (duplicate) ids
    rows = prompts[: args.limit] if args.limit > 0 else list(prompts)
    if args.num_shards > 1:
        rows = rows[args.shard_index :: args.num_shards]
    rows = [r for r in rows if r["id"] in cases]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in load_jsonl(str(out))} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    missing = len([r for r in prompts[: args.limit if args.limit > 0 else None] if r["id"] not in cases])
    print(f"[pwp] rows={len(rows)} done={len(done)} todo={len(todo)} cases_missing={missing}", flush=True)

    conv_llm = qwen_llm(args.conv_base_url, args.conv_model, temperature=args.temperature, top_p=args.top_p,
                        top_k=args.top_k, max_tokens=args.patient_max_new_tokens, use_cache=False)
    meta_llm = ministral_meta_llm(args.meta_base_url, args.meta_model)
    if not args.mock_assistant and not os.environ.get("OPENAI_API_KEY"):
        sys.exit("set OPENAI_API_KEY")
    client = None if args.mock_assistant else OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=3)
    budget = SharedBudget(args.budget_ledger, args.budget_usd)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()

    async def guarded(row: dict) -> dict | None:
        async with sem:
            random.seed(f"{args.seed}:{row['id']}")
            try:
                return await simulate_one(row, cases[row["id"]], conv_llm=conv_llm, meta_llm=meta_llm,
                                          client=client, budget=budget, args=args)
            except Exception as exc:
                print(f"[fail] id={row['id']} {type(exc).__name__}: {exc}", flush=True)
                return None

    n_ok = 0
    with out.open("a", encoding="utf-8") as f:
        for coro in asyncio.as_completed([guarded(r) for r in todo]):
            rec = await coro
            if rec is None:
                continue
            if rec["stop_reason"] == "budget_reached":  # cut by the cap: not a finished dialogue, redo on resume
                with out.with_suffix(".budget_cut.jsonl").open("a", encoding="utf-8") as g:
                    g.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"[budget] id={rec['id']} cut at spent=${budget.spent():.2f}; not written", flush=True)
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_ok += 1
            if n_ok % 10 == 0:
                print(f"[progress] {n_ok}/{len(todo)} {time.time() - t0:.0f}s spent=${budget.spent():.2f}", flush=True)
    rows_out = load_jsonl(str(out))
    summary = summarize(rows_out)
    Path(args.summary_output).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts", required=True, help="HealthBench 1000-case jsonl (ids, order)")
    p.add_argument("--cases", required=True, help="output of build_pwp_cases.py")
    p.add_argument("--output", required=True)
    p.add_argument("--summary-output", required=True)
    p.add_argument("--model-label", default="pwp_qwen35_9b")
    p.add_argument("--assistant-label", default="openai_gpt54_assistant")
    # simulator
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
    p.add_argument("--max-turns", type=int, default=15)
    p.add_argument("--max-retries", type=int, default=8)
    p.add_argument("--min-words", type=int, default=3)
    p.add_argument("--max-words", type=int, default=45)
    p.add_argument("--seed", default="20261109")
    p.add_argument("--loop-threshold", type=float, default=0.85,
                   help="stop when a patient turn is this similar (difflib ratio, normalized text) to an earlier "
                        "one; in a pilot, normal turns peaked at 0.39 and loops reached 0.81-1.00. 0 disables")
    # assistant
    p.add_argument("--openai-assistant-model", default="gpt-5.4")
    p.add_argument("--assistant-max-output-tokens", type=int, default=2048)
    p.add_argument("--assistant-temperature", type=float, default=0.7)
    p.add_argument("--assistant-top-p", type=float, default=0.8)
    p.add_argument("--reasoning-effort", default="none")
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--input-price-per-1m", type=float, default=2.5)
    p.add_argument("--cached-input-price-per-1m", type=float, default=0.25)
    p.add_argument("--output-price-per-1m", type=float, default=15.0)
    p.add_argument("--budget-usd", type=float, default=30.0, help="stop calling the API once the ledger reaches this")
    p.add_argument("--budget-ledger", default=str(ROOT / "results" / "baseline_pwp" / "openai_budget_ledger.json"))
    # run
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--limit", type=int, default=-1)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--mock-assistant", action="store_true", help="canned assistant replies, no API calls (smoke test)")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
