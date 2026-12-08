#!/usr/bin/env python3
"""Turn the 1,000 HealthBench cases into PatientsWithPersonality (PWP) cases.

Everything is built from the *original source dialogue* of each case, the same
material PatientLM's structured intent was derived from, and with PWP's own
prompts, used verbatim:

1. case description: ``patient_simulator.data_extraction.EXTRACTION_PROMPT``
   (the transcript-to-profile prompt PWP applies to VHA encounters) with the
   ``PatientProfile`` schema;
2. age: PWP requires an integer age. When the dialogue does not state one, we
   estimate it with ``scripts/impute_vha_ages.py::AGE_PROMPT``, as PWP does for
   VHA (25 of its 30 evaluation encounters needed this);
3. personality: per-case HEXACO levels inferred with PWP's anchored
   personality-reconstruction prompt (``PERSONALITY_RECON_ANCHORED_PROMPT``).
   PWP's paper uses a fixed default persona; inferring it per case gives PWP the
   case-specific communication style that PatientLM's high-level intent carries.

Speaker labels follow PWP: ``PATIENT``/``DOCTOR`` for extraction and age (as
``parse_transcript_file`` yields), ``Patient``/``Doctor`` for the personality
judge (as ``eval.format_transcript`` renders). The user side of the source
dialogue is the patient side; the assistant side takes the doctor slot.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import pydantic

HERE = Path(__file__).resolve().parent
# official PWP checkout (fetch_pwp.sh); override with PWP_DIR
PWP_DIR = Path(os.environ.get("PWP_DIR", HERE / "third_party" / "PatientsWithPersonality"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PWP_DIR))

from pwp_local_llm import qwen_llm  # noqa: E402
from patient_simulator.data_extraction import EXTRACTION_PROMPT, PatientProfile  # noqa: E402
from patient_simulator.prompts.eval_prompts import PERSONALITY_RECON_VARIANTS  # noqa: E402

# Copied verbatim from PWP's scripts/impute_vha_ages.py (importing it pulls in hydra).
AGE_PROMPT = """You are reading a transcript of a real primary-care consultation.

The patient's age was never stated explicitly, but a clinician reading this
transcript could estimate it from context: life stage, retirement or work
references, the children or grandchildren mentioned, age-related conditions,
screening programmes discussed, and how long ago past events are said to be.

Estimate the patient's age in years as a single integer between 18 and 95, and
state the evidence in the transcript you based it on.

TRANSCRIPT:
{transcript}"""


class AgeEstimate(pydantic.BaseModel):
    age: int = pydantic.Field(description="Estimated patient age in years, 18-95.")
    basis: str = pydantic.Field(description="Evidence in the transcript for the estimate.")


HEXACO_AXES = ["H", "E", "X", "A", "C", "O"]
_RECON_TEMPLATE, _RECON_AXES = PERSONALITY_RECON_VARIANTS["anchored"]
HexacoRecon = pydantic.create_model(
    "HexacoReconSchema",
    **{
        axis: (pydantic.conint(ge=1, le=3), pydantic.Field(description=f"{axis} level as integer 1..3"))
        for axis in HEXACO_AXES
    },
)


def source_turns(row: dict) -> list[tuple[str, str]]:
    """Source dialogue as (speaker, text).

    HealthBench / HealthChat rows carry ``turns``. The role- and intent-adherence probes
    (CommonsenseQA / Natural Questions) carry only the user's opening message; their
    scripted assistant reply is the probe stimulus, not case content, so it is left out.
    """
    out: list[tuple[str, str]] = []
    for turn in row.get("turns") or []:
        user = str(turn.get("user_text") or "").strip()
        assistant = str(turn.get("assistant_text") or "").strip()
        if user:
            out.append(("PATIENT", user))
        if assistant:
            out.append(("DOCTOR", assistant))
    if not out and row.get("first_user_text"):
        out.append(("PATIENT", str(row["first_user_text"]).strip()))
    return out


def as_extraction_transcript(turns: list[tuple[str, str]]) -> str:
    return "\n".join(f"{speaker}: {text}" for speaker, text in turns)


def as_judge_conversation(turns: list[tuple[str, str]]) -> str:
    return "\n".join(f"{'Patient' if s == 'PATIENT' else 'Doctor'}: {t}" for s, t in turns)


def normalize_age(value: Any) -> int | None:
    s = str(value or "").strip().lower()
    if not s or "unknown" in s:
        return None
    if re.search(r"\b(month|week|day|newborn|infant)", s) and not re.search(r"\byear", s):
        return 0
    m = re.search(r"\d+", s)
    return int(m.group()) if m else None


def parse_structured(raw: Any, cls: type[pydantic.BaseModel]) -> pydantic.BaseModel:
    if isinstance(raw, cls):
        return raw
    if isinstance(raw, pydantic.BaseModel):
        return cls.model_validate(raw.model_dump())
    if isinstance(raw, dict):
        return cls.model_validate(raw)
    return cls.model_validate_json(str(raw))


async def build_one(row: dict, llm, sem: asyncio.Semaphore) -> dict:
    turns = source_turns(row)
    if not turns:
        raise ValueError(f"{row['id']}: empty source dialogue")
    transcript = as_extraction_transcript(turns)
    async with sem:
        prof_resp, hex_resp = await asyncio.gather(
            llm.generate_response(prompt=EXTRACTION_PROMPT.format(transcript=transcript), outlines_class=PatientProfile),
            llm.generate_response(
                prompt=_RECON_TEMPLATE.format(
                    requested_axes=", ".join(HEXACO_AXES),
                    axis_definitions="\n\n".join(_RECON_AXES[a].strip() for a in HEXACO_AXES),
                    conversation=as_judge_conversation(turns),
                ),
                outlines_class=HexacoRecon,
            ),
        )
        profile = parse_structured(prof_resp["response"], PatientProfile).model_dump()
        hexaco = {a: int(v) for a, v in parse_structured(hex_resp["response"], HexacoRecon).model_dump().items()}

        extracted_age = profile.get("age")
        age = normalize_age(extracted_age)
        age_source, age_basis = "extracted", None
        if age is None:
            est = parse_structured(
                (await llm.generate_response(prompt=AGE_PROMPT.format(transcript=transcript), outlines_class=AgeEstimate))["response"],
                AgeEstimate,
            )
            age, age_source, age_basis = int(est.age), "imputed", est.basis
    profile["age"] = str(age)
    return {
        "id": row["id"],
        "pwp_case": profile,
        "hexaco": hexaco,
        "age_extracted": extracted_age,
        "age_source": age_source,
        "age_basis": age_basis,
        "n_source_messages": len(turns),
    }


async def main_async(args: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]
    if args.num_shards > 1:
        rows = rows[args.shard_index :: args.num_shards]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.open(encoding="utf-8") if line.strip()}
    if args.done_glob:  # skip ids extracted in ANY shard file, so the shard count can change between runs
        import glob as _glob
        for f in _glob.glob(args.done_glob):
            done |= {json.loads(line)["id"] for line in open(f, encoding="utf-8") if line.strip()}
    todo = [r for r in rows if r["id"] not in done]
    print(f"[build_pwp_cases] total={len(rows)} done={len(done)} todo={len(todo)}", flush=True)

    llm = qwen_llm(args.base_url, args.model, temperature=0.0, top_p=1.0, top_k=None, max_tokens=2048)
    sem = asyncio.Semaphore(args.concurrency)
    failures = 0
    t0 = time.time()
    with out.open("a", encoding="utf-8") as f:
        for i, coro in enumerate(asyncio.as_completed([build_one(r, llm, sem) for r in todo]), 1):
            try:
                rec = await coro
            except Exception as exc:  # keep going; rerun picks up the gaps
                failures += 1
                print(f"[fail] {type(exc).__name__}: {exc}", flush=True)
                continue
            rec["extraction_model"] = args.model
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"[progress] {i}/{len(todo)} {time.time() - t0:.0f}s failures={failures}", flush=True)
    print(f"[build_pwp_cases] finished failures={failures}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8127/v1")
    p.add_argument("--model", default="qwen3.5-27b")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--done-glob", default="", help="also skip ids present in these files (e.g. all shard files)")
    p.add_argument("--limit", type=int, default=-1)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
