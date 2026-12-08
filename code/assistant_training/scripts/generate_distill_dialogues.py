#!/usr/bin/env python3
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Optional

from common import append_jsonl, extract_json_object, iter_jsonl, load_text, normalize_dialogue


DEFAULT_SYSTEM = (
    "You generate safe, realistic medical training dialogues. "
    "Return valid JSON only. Do not include hidden reasoning."
)


def make_client():
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit("Please install openai: pip install openai") from exc
    return OpenAI(
        base_url=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
        api_key=os.environ.get("OPENAI_API_KEY", "dummy"),
    )


def call_teacher(
    seed: Dict[str, Any],
    prompt_template: str,
    model: str,
    min_turns: int,
    max_turns: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    retries: int,
) -> Dict[str, Any]:
    client = make_client()
    prompt = prompt_template.format(
        patient_seed=seed["patient_seed"],
        min_turns=min_turns,
        max_turns=max_turns,
    )

    last_error: Optional[str] = None
    for attempt in range(retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": DEFAULT_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content or ""
            parsed = extract_json_object(content)
            dialogue = normalize_dialogue(parsed.get("dialogue") if parsed else None)
            if not parsed or not dialogue:
                raise ValueError("teacher did not return valid alternating dialogue JSON")

            user_turns = sum(1 for msg in dialogue if msg["role"] == "user")
            assistant_turns = sum(1 for msg in dialogue if msg["role"] == "assistant")
            if not (min_turns <= user_turns <= max_turns and user_turns == assistant_turns):
                raise ValueError(f"bad turn count: user={user_turns}, assistant={assistant_turns}")

            return {
                "case_id": seed["case_id"],
                "source_path": seed.get("source_path"),
                "patient_seed": seed["patient_seed"],
                "teacher_model": model,
                "specialty": parsed.get("specialty"),
                "patient_profile": parsed.get("patient_profile"),
                "clinical_goal": parsed.get("clinical_goal"),
                "safety_notes": parsed.get("safety_notes", []),
                "dialogue": dialogue,
                "raw_teacher_output": content,
                "status": "ok",
            }
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            time.sleep(min(2 ** attempt, 8))

    return {
        "case_id": seed.get("case_id"),
        "source_path": seed.get("source_path"),
        "patient_seed": seed.get("patient_seed"),
        "teacher_model": model,
        "status": "failed",
        "error": last_error,
    }


def load_existing_case_ids(path: Path) -> set:
    if not path.exists():
        return set()
    return {row["case_id"] for row in iter_jsonl(path) if isinstance(row.get("case_id"), str)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-template", default="prompts/dialogue_teacher_prompt.md")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--min-turns", type=int, default=5)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    prompt_template = load_text(Path(args.prompt_template))
    seeds = list(iter_jsonl(Path(args.seeds)))[: args.limit]
    if args.resume:
        done = load_existing_case_ids(output)
        seeds = [seed for seed in seeds if seed.get("case_id") not in done]

    print(f"Generating {len(seeds)} dialogues with {args.workers} workers")
    ok = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                call_teacher,
                seed,
                prompt_template,
                args.model,
                args.min_turns,
                args.max_turns,
                args.temperature,
                args.top_p,
                args.max_tokens,
                args.retries,
            )
            for seed in seeds
        ]
        for future in as_completed(futures):
            row = future.result()
            append_jsonl(output, row)
            if row.get("status") == "ok":
                ok += 1
            else:
                failed += 1
            print(f"ok={ok} failed={failed} last={row.get('case_id')}")


if __name__ == "__main__":
    main()
