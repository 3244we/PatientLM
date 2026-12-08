#!/usr/bin/env python3
"""Patient-turn PPL for PWP from the contexts recorded by ``run_pwp_offline.py --mode healthchat``.

Conditioning (one record per reference user turn of the 1,000 held-out HealthChat
dialogues, the same turns ``run_user_turn_ppl.py`` scores for every other model):
  * system: PWP's system prompt for that turn = latent role + the case fields PWP's
    own classifier has revealed so far (in the persona's original/fuzzy/omitted
    variant) + that turn's style directive + the end-of-conversation instruction;
  * history: PWP format, doctor turns as ``user`` and patient turns as ``assistant``
    (opener, then the reference assistant turns; reference user turns as answers);
  * the generation turn opens with ``<response>``, PWP's required answer wrapper;
    only the reference user text is scored, the closing ``</response>`` is not;
  * Qwen3.5-9B chat template with thinking disabled.
Scoring reuses ``run_user_turn_ppl.py``'s model loader, ``prompt_completion_span`` and
``score_span`` (token-weighted NLL), the scheme of the prompted Qwen3.6-27B row.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation" / "scripts"))
from run_user_turn_ppl import load_model, prompt_completion_span, score_span  # noqa: E402

QWEN35_9B = "Qwen/Qwen3.5-9B"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--contexts", required=True, nargs="+")
    p.add_argument("--output", required=True, help="summary json")
    p.add_argument("--per-turn-output", default="")
    p.add_argument("--model-path", default=QWEN35_9B)
    p.add_argument("--model-label", default="pwp_qwen35_9b")
    args = p.parse_args()

    seen, ctxs = set(), []
    for path in args.contexts:
        for line in open(path, encoding="utf-8"):
            if line.strip():
                c = json.loads(line)
                key = (str(c["id"]), int(c["turn_index"]))
                if key not in seen:  # a crashed case may have been re-run
                    seen.add(key)
                    ctxs.append(c)
    print(f"contexts={len(ctxs)} cases={len({k[0] for k in seen})}", flush=True)

    tokenizer, model = load_model(args.model_path)
    per_turn = open(args.per_turn_output, "w", encoding="utf-8") if args.per_turn_output else None
    total_nll, total_tokens, errors = 0.0, 0, 0
    for i, c in enumerate(ctxs, 1):
        messages = [{"role": "system", "content": c["system"]}, *c["messages"]]
        try:
            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                        enable_thinking=False) + "<response>"
            full_ids, start, end = prompt_completion_span(tokenizer, prompt_text, c["target"])
            nll, n = score_span(model, full_ids, start, end)
        except Exception as exc:
            errors += 1
            print(f"[{i}] id={c['id']} turn={c['turn_index']} ERROR {type(exc).__name__}: {exc}", flush=True)
            continue
        total_nll += nll
        total_tokens += n
        if per_turn:
            per_turn.write(json.dumps({"id": c["id"], "turn_index": c["turn_index"], "nll": nll, "tokens": n,
                                       "prompt_tokens": start}) + "\n")
        if i % 200 == 0:
            print(f"[{i}/{len(ctxs)}] tokens={total_tokens} ppl={math.exp(total_nll / max(total_tokens, 1)):.4f}",
                  flush=True)
    summary = {
        "model_kind": args.model_label,
        "model_path": args.model_path,
        "turns": len(ctxs) - errors,
        "errors": errors,
        "nll": total_nll,
        "tokens": total_tokens,
        "loss": total_nll / max(total_tokens, 1),
        "ppl": math.exp(total_nll / max(total_tokens, 1)),
        "conditioning": "PWP per-turn system prompt (latent role + fields revealed so far + style directive + "
                        "end instruction), PWP-format history, assistant turn opened with <response>; "
                        "reference user text scored; thinking disabled",
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
