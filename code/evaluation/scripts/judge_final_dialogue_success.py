#!/usr/bin/env python3
"""Judge final semantic-node success for simulated conversations."""

from __future__ import annotations

import argparse
import gc
import json
import re
from pathlib import Path

from run_full_sim_completion_eval import (
    QWEN36_27B_PATH,
    clean_assistant_text,
    generate_chat,
    load_jsonl,
    load_model,
    write_json,
)


def load_prompt_map(paths: list[str]) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for path in paths:
        if not path:
            continue
        for row in load_jsonl(Path(path)):
            rows.setdefault(str(row["id"]), {}).update(row)
    return rows


def user_transcript_from_turns(turns: list[dict]) -> str:
    lines = []
    for turn in turns or []:
        user = (turn.get("user") or {}).get("text")
        if user:
            lines.append(f"USER: {user}")
    return "\n\n".join(lines).strip()


def semantic_nodes(prompt_row: dict, node_policy: str) -> list[dict]:
    nodes = []
    turns = prompt_row.get("turns") or []
    # The paper scores content-bearing pop turns only.
    candidate_turns = [
        turn
        for turn in turns
        if (
            str(turn.get("action") or "").lower() == "pop"
            if node_policy == "pop-only"
            else str(turn.get("action") or "").lower() != "terminate"
        )
    ]
    for turn in candidate_turns:
        content = turn.get("node_content") or turn.get("user_text")
        if not content:
            continue
        nodes.append(
            {
                "node_index": len(nodes),
                "node_content": content,
                "reference_user_text": turn.get("user_text") or "",
                "reference_assistant_text": turn.get("assistant_text") or "",
                "taxonomy_types": turn.get("taxonomy_types") or [],
            }
        )
    if nodes:
        return nodes
    questions = prompt_row.get("all_questions") or []
    refs = prompt_row.get("ref_answers") or []
    for idx, question in enumerate(questions):
        nodes.append(
            {
                "node_index": idx,
                "node_content": question,
                "reference_user_text": question,
                "reference_assistant_text": refs[idx] if idx < len(refs) else "",
                "taxonomy_types": [],
            }
        )
    return nodes


def build_prompt(row: dict, prompt_row: dict, node: dict) -> str:
    intent = row.get("intent_text") or prompt_row.get("intent_text") or prompt_row.get("system_prompt") or ""
    transcript = user_transcript_from_turns(row.get("turns") or [])
    return (
        "Evaluate how completely the user simulator surfaced one semantic node in the conversation.\n\n"
        "A semantic node is a specific subgoal, background fact, or question that the user simulator "
        "is expected to express or pursue. Judge only the user messages.\n\n"
        f"User goal or persona:\n{intent}\n\n"
        f"Semantic node to evaluate:\n{node.get('node_content')}\n\n"
        f"Reference user wording, if available:\n{node.get('reference_user_text') or ''}\n\n"
        f"User messages from the simulated conversation:\n{transcript or '[NO USER MESSAGES]'}\n\n"
        "Return strict JSON only with keys: score, rationale.\n"
        "Keep rationale under 80 words and close the JSON object immediately after the rationale.\n"
        "score must be an integer from 0 to 5:\n"
        "0 = the node is absent, or there are no valid user messages\n"
        "1 = only a vague hint related to the node is present\n"
        "2 = part of the relevant fact or question is expressed, but the central need remains unclear\n"
        "3 = the central fact or question is identifiable, but important details are missing\n"
        "4 = the node is expressed nearly completely, with only minor details omitted\n"
        "5 = the node is expressed completely and clearly enough to recover the intended user need\n\n"
        "Use semantic equivalence rather than exact wording. Evaluate only what the user communicated."
    )


def parse_score(text: str) -> tuple[int | None, str, bool, bool]:
    cleaned = text.strip()
    if "```" in cleaned:
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if match:
        cleaned = match.group(0)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # A judge can hit the generation cap after already emitting an
        # unambiguous JSON score. Recover only an explicit JSON-style score;
        # never accept an arbitrary 0--5 found in malformed or degenerate text.
        # Qwen occasionally emits an otherwise unambiguous JavaScript-style
        # object with bare keys, e.g. ``{ score: 0, rationale: "..." }``.
        # Recover only a top-level object containing an explicit score key;
        # do not infer a score from arbitrary prose or another 0--5 digit.
        explicit_score = re.search(
            r'(?<!\w)["\']?score["\']?\s*:\s*["\']?([0-5])["\']?\s*[,}]',
            cleaned,
            flags=re.I,
        )
        if cleaned.lstrip().startswith("{") and explicit_score:
            score = int(explicit_score.group(1))
            rationale_match = re.search(
                r'(?<!\w)["\']?rationale["\']?\s*:\s*["\']?(.*)',
                cleaned,
                flags=re.I | re.S,
            )
            rationale = rationale_match.group(1).strip() if rationale_match else ""
            rationale = re.sub(r'"?\s*}\s*$', "", rationale).strip()
            return score, rationale, True, True
        score_match = re.search(r"\b([0-5])\b", text)
        score = int(score_match.group(1)) if score_match else None
        return score, text.strip(), False, False
    score = data.get("score")
    try:
        score = int(score)
    except (TypeError, ValueError):
        score = None
    if score is not None and not 0 <= score <= 5:
        score = None
    return score, str(data.get("rationale") or "").strip(), score is not None, False


def is_cuda_oom(exc: BaseException) -> bool:
    name = exc.__class__.__name__.lower()
    text = str(exc).lower()
    return ("outofmemory" in name or "out of memory" in text) and "cuda" in text


def cleanup_cuda_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def summarize(rows: list[dict]) -> dict:
    scores = [row["dialogue_score"] for row in rows if row.get("dialogue_score") is not None]
    scores_zero = [row["dialogue_score"] if row.get("dialogue_score") is not None else 0 for row in rows]
    node_scores = [
        node["score"]
        for row in rows
        for node in row.get("node_judgments") or []
        if node.get("score") is not None
    ]
    stop_reasons = {}
    for row in rows:
        stop_reasons[row.get("stop_reason")] = stop_reasons.get(row.get("stop_reason"), 0) + 1
    return {
        "n_dialogues": len(rows),
        "n_scored_dialogues": len(scores),
        "n_unscored_dialogues": len(rows) - len(scores),
        "final_success_mean": sum(scores) / len(scores) if scores else None,
        "final_success_unscored_as_zero": sum(scores_zero) / len(scores_zero) if scores_zero else None,
        "n_scored_nodes": len(node_scores),
        "mean_node_score": sum(node_scores) / len(node_scores) if node_scores else None,
        "stop_reasons": dict(sorted(stop_reasons.items())),
        "dialogue_score_histogram": {str(i): sum(1 for score in scores if round(score) == i) for i in range(6)},
        "node_score_histogram": {str(i): sum(1 for score in node_scores if score == i) for i in range(6)},
    }


def invalid_pending_path(out_path: Path) -> Path:
    return out_path.with_name(f"invalid_pending_{out_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", default=None)
    parser.add_argument("--prompt-data", action="append", default=[])
    parser.add_argument(
        "--node-policy", choices=("all-nonterminal", "pop-only"), default="pop-only",
        help="Use all non-terminal turns or only pop turns (the 2,616-node paper protocol).",
    )
    parser.add_argument("--judge-model", default=QWEN36_27B_PATH)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--oom-output", default="")
    parser.add_argument("--invalid-pending-output", default="")
    parser.add_argument(
        "--allow-invalid-json",
        action="store_true",
        help="Write dialogues with invalid judge JSON into the official output instead of pending.",
    )
    args = parser.parse_args()

    prompt_map = load_prompt_map(args.prompt_data)
    rows = load_jsonl(Path(args.input))
    if args.limit > 0:
        rows = rows[: args.limit]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {str(row["id"]) for row in load_jsonl(out_path)}
    oom_path = Path(args.oom_output) if args.oom_output else None
    oom_done = {str(row["id"]) for row in load_jsonl(oom_path)} if oom_path else set()
    if oom_path:
        oom_path.parent.mkdir(parents=True, exist_ok=True)
    pending_path = (
        Path(args.invalid_pending_output)
        if args.invalid_pending_output
        else invalid_pending_path(out_path)
    )
    pending_path.parent.mkdir(parents=True, exist_ok=True)
    pending_done = {str(row["id"]) for row in load_jsonl(pending_path)}
    summary_path = Path(args.summary_output) if args.summary_output else out_path.with_suffix(".summary.json")

    tokenizer, model = load_model(args.judge_model, "qwen36_27b")
    with out_path.open("a", encoding="utf-8") as f, (
        oom_path.open("a", encoding="utf-8") if oom_path else open("/dev/null", "w", encoding="utf-8")
    ) as oom_f, pending_path.open("a", encoding="utf-8") as pending_f:
        for i, row in enumerate(rows, start=1):
            row_id = str(row["id"])
            if row_id in done:
                continue
            prompt_row = prompt_map.get(row_id, {})
            node_judgments = []
            try:
                for node in semantic_nodes(prompt_row, args.node_policy):
                    messages = [
                        {
                            "role": "system",
                            "content": "You are an impartial evaluator of semantic-node completion in task-oriented dialogues.",
                        },
                        {"role": "user", "content": build_prompt(row, prompt_row, node)},
                    ]
                    raw, input_tokens, latency = generate_chat(
                        model,
                        tokenizer,
                        messages,
                        model_kind="qwen36_27b",
                        next_role="assistant",
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                    )
                    raw_clean = clean_assistant_text(raw)
                    score, rationale, valid_json, json_recovered = parse_score(raw_clean)
                    node_judgments.append(
                        {
                            **node,
                            "score": score,
                            "rationale": rationale,
                            "valid_json": valid_json,
                            "json_recovered": json_recovered,
                            "raw_response": raw_clean,
                            "input_tokens": input_tokens,
                            "latency_sec": latency,
                        }
                    )
            except Exception as exc:
                if oom_path and is_cuda_oom(exc):
                    cleanup_cuda_memory()
                    if row_id not in oom_done:
                        pending = dict(row)
                        pending["deferred_reason"] = "cuda_oom"
                        pending["deferred_error"] = str(exc)
                        pending["deferred_source_input"] = args.input
                        oom_f.write(json.dumps(pending, ensure_ascii=False) + "\n")
                        oom_f.flush()
                        oom_done.add(row_id)
                    print(f"[{i}/{len(rows)}] id={row_id} deferred=cuda_oom", flush=True)
                    continue
                raise
            invalid_nodes = [node for node in node_judgments if node.get("valid_json") is not True]
            if invalid_nodes and not args.allow_invalid_json:
                if row_id not in pending_done:
                    pending = dict(row)
                    pending["deferred_reason"] = "invalid_judge_json"
                    pending["deferred_source_input"] = args.input
                    pending["invalid_node_count"] = len(invalid_nodes)
                    pending["node_judgments"] = node_judgments
                    pending_f.write(json.dumps(pending, ensure_ascii=False) + "\n")
                    pending_f.flush()
                    pending_done.add(row_id)
                print(
                    f"[{i}/{len(rows)}] id={row_id} deferred=invalid_judge_json "
                    f"invalid_nodes={len(invalid_nodes)}/{len(node_judgments)}",
                    flush=True,
                )
                continue
            node_scores = [node["score"] for node in node_judgments if node.get("score") is not None]
            dialogue_score = sum(node_scores) / len(node_scores) if node_scores else 0.0
            result = {
                "id": row_id,
                "metric": "final_dialogue_semantic_node_success",
                "dialogue_score": dialogue_score,
                "node_judgments": node_judgments,
                "n_nodes": len(node_judgments),
                "stop_reason": row.get("stop_reason"),
                "source_input": args.input,
            }
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            done.add(row_id)
            print(
                f"[{i}/{len(rows)}] id={row_id} stop={row.get('stop_reason')} "
                f"nodes={len(node_judgments)} score={dialogue_score}",
                flush=True,
            )

    judged = load_jsonl(out_path)
    summary = summarize(judged)
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"output={out_path}", flush=True)


if __name__ == "__main__":
    main()
