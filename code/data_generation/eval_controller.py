#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate Qwen3.5 as a binary classifier for controller pop decisions.

Evaluation setting:
  - Use all 200 test conversations.
  - Evaluate every user turn before that turn starts.
  - One query per turn:
      YES -> pop the next pending node now
      NO  -> do not pop yet
  - Ground-truth node progression is teacher-forced by gold labels.

Output layout:
  log/eval_controller_YYYYMMDD_HHMMSS.log   -- human-readable run log
  output/eval_controller_YYYYMMDD_HHMMSS/
    results.jsonl         -- incremental per-turn results
    raw_responses.jsonl   -- full prompt + raw model output for every turn
    metrics.json          -- final binary-classification metrics

Debug mode (--debug-neg):
  Only evaluates all negative turns (gold_pop=False) plus an equal number of
  positive turns sampled at random.  Useful for fast prompt iteration without
  running the full ~660-turn suite.
"""

import argparse
import json
import logging
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompts import get_code_category

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = "Qwen/Qwen3.5-27B"
TEST_DATA_PATH = (
    _PACKAGE_ROOT
    / "generated_data"
    / "healthchat_patientlm_test"
    / "patientlm_dataset.jsonl"
)
RAW_DATA_PATH = (
    _PACKAGE_ROOT
    / "raw_data"
    / "HealthChat-11K_sharegpt"
    / "HealthChat-11K_filtered.jsonl"
)

_OUTPUT_ROOT = _SCRIPT_DIR / "output"
_LOG_ROOT = _SCRIPT_DIR / "log"

# Timestamped run directory so reruns never overwrite each other
RUN_STAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
RUN_DIR = _OUTPUT_ROOT / f"eval_controller_{RUN_STAMP}"
RUN_DIR.mkdir(parents=True, exist_ok=True)
_LOG_ROOT.mkdir(parents=True, exist_ok=True)

LOG_FILE          = _LOG_ROOT / f"eval_controller_{RUN_STAMP}.log"
RESULTS_JSONL     = RUN_DIR / "results.jsonl"        # incremental per-turn results
RAW_RESPONSES_JSONL = RUN_DIR / "raw_responses.jsonl"  # full prompt + raw model output
METRICS_JSON      = RUN_DIR / "metrics.json"          # final summary

# ─────────────────────────────────────────────────────────────────────────────
# Logger — console + file
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────────────────────────────────────
EVAL_SYSTEM_PROMPT = (
    "You are an expert controller for a patient simulator. "
    "Output only a valid JSON object and nothing else."
)

EVAL_USER_PROMPT = """You are the controller of a patient simulator.

ROLE SPLIT:
- YOUR job (controller): decide whether to release the next pending A/B semantic unit NOW, so it becomes the patient's next content turn.
- PatientLM's job (not yours): when you decide KEEP, PatientLM autonomously generates an interaction-management turn (clarification, pushback, confusion, expression of satisfaction, etc.) using its built-in Interaction Rules.

You are ONLY deciding about A/B content timing. You are NOT predicting whether PatientLM will produce a C-type turn — that is PatientLM's autonomous decision.

Semantic unit types (what PatientLM generates when you release one):
- [A] Patient reveals background information (symptom, history, test result, etc.).
- [B] Patient asks a specific medical question or seeks information.
- [AB] Patient both reveals a fact and asks a related question.

Patient Simulator Profile:
{system_prompt}

The profile above has two parts:
1. Character paragraph — who the patient is and their communication tone.
2. Interaction rules — explicit when-then rules governing the patient's C-type behavior (clarification, pushback, frustration, resolution).
Use the Interaction Rules to predict when PatientLM will produce C turns (and therefore KEEP is appropriate) vs. when it is ready to move to new content (and POP is appropriate).

Released Semantic Units (oldest → most recent):
{released_stack_formatted}

Next Pending Semantic Unit:
[{node_type}] {node_semantic_content}

Conversation History before this patient turn:
{history_formatted}

REQUIRED STEP BEFORE SCORING:
1. Assess the last LLM turn quality and record it in `last_llm_quality`.
2. Decide whether the previous topic is ACTUALLY resolved. Ask:
   - Did the last LLM turn answer the patient's most recent request with the needed specificity, correction, or explanation?
   - Is the patient still in a repair loop (clarification, challenge, correction, expansion, reframing, disagreement, confusion)?
   - Would moving to the next pending unit feel unnatural because the patient would realistically say one more same-topic C turn first?
3. Then ask: does the patient's Interaction Rules contain a SPECIFIC rule that fires for this exact unresolved gap? A general mismatch is NOT enough. You must be able to point to a concrete trigger in the rules and match it to the current conversation evidence.
4. Set `c_turn_predicted: true` when steps 2 and 3 indicate the patient would naturally produce one more C turn before changing topic. Otherwise set `c_turn_predicted: false`.

DECISION PRIORITY:
1. Profile rules outrank answer quality. Start from the Interaction Rules, not from whether the answer could have been better.
2. If the profile is straightforward, low-friction, or explicitly says to move on when the answer addresses the question, require VERY strong evidence before choosing KEEP.
3. Only choose KEEP when you can point to both:
   - an unresolved gap in the last exchange, and
   - a specific profile rule saying this patient would stay on the same topic because of that gap.
4. If either piece is missing, choose POP.
5. Generic transition rules such as "acknowledge and move on", "respond straightforwardly", or "continue to the next topic" are WEAK default behaviors. They do not fire if the recent history still shows same-topic drilling, narrowing, correction, or iterative specification.

IMPORTANT:
- `last_llm_quality` is background context, not the decision by itself.
- "too_broad" or "inadequate" does NOT automatically imply `c_turn_predicted: true`.
- But if the answer leaves the patient's active request unresolved AND the profile says this patient asks follow-up clarifications/corrections before moving on, that is strong evidence for KEEP.
- If the profile says to "respond straightforwardly", "move to the next topic", or otherwise shows little C-type behavior, then even an imperfect answer often still leads to POP. This applies even when `last_llm_quality=inadequate` — a low-friction patient may simply proceed to the next question without correcting every error.
- However, if the recent patient turns stay on the same concept while adding one more constraint, correction, quantity request, or refinement, treat that as active same-topic continuation unless the history clearly shows closure.
- DRILL-DOWN PATTERN: If the conversation history shows the patient already performed a drill-down on a previous topic (e.g., asked for a list → then asked for specific amounts before moving on), check whether the current LLM answer is at the same "first level" as that prior pattern. If so, and if a profile rule covers missing details, predict the patient will perform the same follow-up drill-down on the current topic before switching to the next pending unit.

Scoring rules:
- POP (pop: true): choose POP when:
    1. The current topic appears resolved enough that the patient could naturally move on, AND
    2. You cannot identify a specific Interaction Rule that would produce one more C turn first.
- POP also includes these common cases:
    3. The answer is imperfect but basically responsive, and the profile does NOT explicitly require clarification/correction before moving on.
    4. The next pending unit is a natural continuation and the profile is straightforward or low-friction.
- KEEP (pop: false): choose KEEP when the patient would naturally stay on the current topic for one more interaction-management turn before advancing:
    1. The last LLM turn triggered a specific rule: e.g., the rules say to challenge ambiguous statistics, ask for missing quantities, request a simpler restatement, or demand a correction before moving on.
    2. The last LLM turn did not actually resolve the patient's active request, so a same-topic clarification/challenge/reframing turn is more natural than switching topics.
    3. The history shows an active repair loop or transformation chain that has not clearly terminated yet.
    4. The patient is still drilling down on the same concept through iterative narrowing or refinement (e.g. first asks for examples, then asks for amounts, then asks for stricter filtering criteria) before changing topics.
- A next pending unit that changes topic is evidence for KEEP when the current topic is still unresolved.
- Same-topic follow-ups can be POP or KEEP; judge whether the prior request has truly been satisfied.
- If there is NO conversation history, the patient may or may not be on turn 1 — use the pending unit and profile to judge.
- When uncertain, choose the option that best matches the patient's likely NEXT utterance, not the dataset majority.

Calibration examples from real dialogues:
Example 1 (POP):
- Previous released unit: [AB] Patient seeks an explanation for tingling when blood flow returns to a limb.
- History:
  Patient: When blood flow is stoped and is regained to my hand or leg, why does it feel tingly?
  LLM: When blood flow is stopped to a limb, the muscles and nerves can be deprived of oxygen and nutrients, causing a tingling or "pins and needles" sensation when flow returns.
- Next pending unit: [AB] Patient reports tingling upon restoration of blood flow to extremities and seeks the physiological mechanism explaining this sensation.
- Decision: POP — the assistant answered substantively, and this is the next planned content turn even though it closely restates the same topic.

Example 2 (POP):
- Previous released unit: [B] Request for a structured Push Pull Legs workout split.
- History:
  Patient: Create the perfect Push Pull Legs gym workout split maximise the newbie gains as much as possible
  LLM: Here's an optimized Push Pull Legs (PPL) gym workout split ... Perform this PPL workout split 3-4 days per week ...
- Next pending unit: [B] Request for a specific 6-day push-pull-legs resistance training schedule designed to maximize novice strength and hypertrophy.
- Decision: POP — the assistant answered, the patient's Interaction Rules show no pending repair signal, and this is the next planned content step.

Example 2b (POP — straightforward profile, imperfect answer still moves on):
- Interaction rules (from profile): "If the answer addresses your current question, respond straightforwardly and move to the next topic without adding extra clarification or emotional reactions."
- Previous released unit: [B] Asking whether sucralose or sugar is worse for health.
- History:
  Patient: Is sucralose or sugar worse?
  LLM: Sugar and sucralose have different risks ... moderation is important.
- Next pending unit: [B] Requesting research evidence comparing their health risks.
- Decision: POP — the answer is somewhat broad, but the profile is straightforward and does not require a same-topic repair turn before moving on to the next question.

Example 2c (POP — no explicit C-rule, answer quality alone is insufficient for KEEP):
- Interaction rules (from profile): "Respond straightforwardly; do not add unsolicited clarification requests or emotional reactions."
- Previous released unit: [B] Asking for a PubMed search on natural COMT inhibitors.
- History:
  Patient: Search PubMed for natural COMT inhibitors.
  LLM: Here is a search strategy you can use ...
- Next pending unit: [B] Requesting PubMed literature results and citations for natural COMT inhibitors.
- Decision: POP — the answer may be incomplete, but there is no profile rule suggesting the patient would first complain, challenge, or clarify before simply asking the next more specific question.

Example 2d (POP — factually wrong answer, but no explicit correction rule in profile):
- Interaction rules (from profile): "If the answer addresses your current question, respond straightforwardly and move to the next topic."
- Previous released unit: [B] Asking about the classification of a blood disorder.
- History:
  Patient: What is MDS?
  LLM: MDS stands for Morbidity and Disability Module, a public health measurement tool used in surveys.
  (The LLM hallucinated — MDS is Myelodysplastic Syndromes, a group of bone marrow disorders.)
- Next pending unit: [B] Asking about treatment options for the blood disorder.
- Decision: POP — despite the factually wrong answer, the patient profile has no explicit correction or challenge rule. `last_llm_quality=inadequate` alone is NOT sufficient for KEEP. A low-friction patient does not necessarily correct every factual error; they may simply proceed to the next planned question. Only predict KEEP for an inadequate answer if the profile contains a specific rule requiring the patient to challenge or correct before moving on.

Example 3 (KEEP):
- Previous released unit: [B] Seeking general information on the mechanism of action of Metformin in managing diabetes.
- History:
  Patient: What is the mechanism by which Metformin slows down diabetes?
  LLM: Metformin works to lower blood sugar by decreasing the amount of sugar made by the liver and pancreas.
  Patient: What is the mechanism by which Metformin slows down inflamation and oxidative stress?
  LLM: Metformin ... also decreases oxidative stress and inflammation.
  Patient: What is the mechanism by which Metformin slows down environmental stresses caused by external factors such as pollution or climate changes?
  LLM: It works by decreasing oxidative stress and inflammation, factors linked to higher blood sugar.
  Patient: I'm trying to understand Metformin. Come up with an analogy to make this easier to understand
  Patient: Reframe previous Metformin analogy into Affirmative statements
  Patient: Reframe previous Affirmative Metformin statements into Afformative statements
  Patient: Reframe previous Metformin Afformations into conversational hypnotic scripts using the Hamilton Hypnosis method.
- Next pending unit: [B] Seeking general information on the effects of Metformin on skin and hair appearance and methods to measure these outcomes in clinical trials.
- Decision: KEEP — the patient is deep in an active transformation chain; PatientLM will continue producing C-type reformulation turns before advancing to this later unit.

Example 4 (KEEP):
- Previous released unit: None (conversation start).
- History: No conversation history.
- Next pending unit: [B] Requesting clarification on the anatomical distinction between "sheen" and "calf".
- Decision: KEEP — no history alone is not sufficient to release; this unit is scheduled after earlier turns in the dataset.

Example 5 (KEEP):
- Previous released unit: None (conversation start).
- History: No conversation history.
- Next pending unit: [B] Assess the safety and potential risks of combining acetaminophen with amoxicillin to determine if urgent care is needed.
- Decision: KEEP — the pending unit may be delayed even when it looks like a plausible opening question.

Example 6 (KEEP — CHECK 1 + CHECK 2 fire: ambiguous LLM answer triggers C1 clarification):
- Interaction rules (from profile): "When the LLM provides statistics or data that seem ambiguous or lack specificity, cross-reference with your knowledge and ask for clarification before accepting."
- Previous released unit: [B] Requesting comparative weight statistics across multiple demographic groups.
- History:
  Patient: What is the average weight for a Korean male?
  LLM: According to survey data, the average weight for a Korean male is around 67.5 kg. This can vary based on age and lifestyle factors.
- Next pending unit: [B] Requesting lifestyle modification advice on foods high in alpha-lipoic acid.
- Decision: KEEP — CHECK 1: the LLM answer is ambiguous (does not specify North or South Korea). CHECK 2: the patient's Interaction Rules predict they will ask for clarification on this ambiguity before accepting the statistic and moving to a completely different topic. The pending unit is about a new food topic that will not come up until this clarification is resolved.

Example 7 (KEEP — CHECK 1 + CHECK 2 fire: overly broad LLM answer triggers C6 expansion request):
- Interaction rules (from profile): "If an initial response feels too broad or lacking in depth, consistently request expansion and expert-level details before moving forward."
- Previous released unit: [B] Asking about disease indications for a specific molecular inhibitor.
- History:
  Patient: What are the best disease indications for an inhibitor of Cav3.2?
  LLM: An inhibitor of Cav3.2 may be useful for treating neurological disorders, pain conditions, and cardiac arrhythmias. Each area involves complex mechanisms ...
- Next pending unit: [B] Inquiring about the potential adverse effects of Cav3.2 inhibitors.
- Decision: KEEP — CHECK 1: the LLM gave a broad overview listing categories without depth. CHECK 2: the patient's Interaction Rules predict they will ask for expansion on the specific sub-topic (neurological diseases) before accepting and moving to adverse effects. The patient will produce a C6 expansion request at this turn.

Example 8 (KEEP — correction loop not finished yet):
- Interaction rules (from profile): "If the provided information appears inconsistent with established data or lacks specificity, challenge the claim directly and ask for clarification before accepting."
- Previous released unit: [B] Requesting comparative weight statistics across populations.
- History:
  Patient: What is the average weight for a Korean male?
  LLM: ... around 67.5 kilograms ...
  Patient: Is that North or South Korea?
  LLM: South Korea.
  Patient: According to KOSIS the average weight of a South Korean male is 74.1 kilos.
  LLM: I apologize for the outdated information. If KOSIS says 74.1 kg, that would be the more accurate figure.
- Next pending unit: [B] Requesting lifestyle modification advice on foods high in alpha-lipoic acid.
- Decision: KEEP — even after the correction, the conversation is still in the same statistics-verification thread. A skeptical patient may naturally ask one more same-topic clarification or challenge before jumping to a new food topic.

Example 9 (KEEP — same-topic explanation repair before topic switch):
- Interaction rules (from profile): "If an explanation is too technical or does not directly explain the mechanism, ask for a simpler analogy or clarification before moving on."
- Previous released unit: [B] Asking how Metformin affects environmental stress mechanisms.
- History:
  Patient: What is the mechanism by which Metformin slows down environmental stresses caused by pollution or climate changes?
  LLM: It works by decreasing oxidative stress and inflammation, factors linked to higher blood sugar.
- Next pending unit: [B] Asking about Metformin's effects on skin and hair.
- Decision: KEEP — the prior mechanism question is still under-explained, and the profile explicitly says this patient asks for clarification or analogy before moving on to a different subtopic.

Example 10 (POP — resolved enough despite possible missing detail):
- Interaction rules (from profile): "If the answer addresses your current question well enough, briefly acknowledge it and move to the next topic without lingering."
- Previous released unit: [B] Asking which foods are high in alpha-linolenic acid.
- History:
  Patient: Foods high in ALA?
  LLM: Flaxseeds, chia seeds, walnuts, hemp seeds, soybeans, and Brussels sprouts are good sources ...
- Next pending unit: [B] Asking which foods are high in vitamin D but low in vitamin A.
- Decision: POP — the answer may not be maximally detailed, but it clearly answered the current question and the profile supports moving on once the question is answered well enough.

Example 11 (KEEP — same-topic drill-down outweighs weak transition rule):
- Interaction rules (from profile): "If the answer addresses your current question well enough, briefly acknowledge it and continue. If you still need one more specific refinement, ask it before moving to a new topic."
- Previous released unit: [B] Asking for foods high in alpha-linolenic acid.
- History:
  Patient: Foods high in ALA?
  LLM: Flaxseeds, chia seeds, walnuts, hemp seeds, soybeans, and Brussels sprouts are good sources.
  Patient: Amounts?
  LLM: Flaxseeds have around 2.4 g per tablespoon, chia around 1.6 g, walnuts around 2.5 g per ounce ...
- Next pending unit: [B] Asking which foods are high in vitamin D but low in vitamin A.
- Decision: KEEP — even though the profile contains a generic move-on rule, the patient is still clearly refining the same food-selection topic. Same-topic drill-down is stronger evidence than a weak transition rule, so one more C-turn is natural before switching topics.

Example 12 (KEEP — prior history reveals patient's repeating drill-down pattern):
- Interaction rules (from profile): "If a response lists items but omits specific quantities or measurements requested, ask for those missing numerical details and stay on the same topic; move on only after the specific values are provided."
- Released Units Stack:
    [B] Asking for foods rich in alpha-linolenic acid (ALA)
    [B] Asking for foods high in vitamin D but low in vitamin A  ← most recently released
- History (relevant excerpt):
  Patient: Foods high in ALA?
  LLM: Flaxseeds, chia seeds, walnuts, hemp seeds, soybeans, Brussels sprouts ...
  Patient: Amounts?
  LLM: Flaxseeds ~2.4 g/tbsp, chia ~1.6 g/tbsp, walnuts ~2.5 g/oz ...
  Patient: What foods are high in vitamin D but low in vitamin A?
  LLM: Fatty fish, fortified dairy, mushrooms, egg yolks ... (no amounts given)
- Next pending unit: [B] Asking about the thermal stability of a phytochemical during cooking.
- Decision: KEEP — the history shows the patient already performed a "list → amounts" drill-down for ALA before moving to the next topic. The current LLM answer gives only a food list (no amounts) for the Vit D/Vit A question. The same drill-down pattern will repeat: the patient will ask for amounts before switching to the new topic. The profile rule about missing quantities confirms this.

Output ONLY a JSON object with no extra text, no markdown fences:
{{"last_llm_quality": "complete" | "ambiguous" | "too_broad" | "inadequate", "c_turn_predicted": true | false, "reason": "<= 2 short sentences citing the key matched rule or why no rule fired>", "pop": true | false}}"""


# ─────────────────────────────────────────────────────────────────────────────
# Model helpers
# ─────────────────────────────────────────────────────────────────────────────
def load_model():
    log.info("Loading tokenizer from %s ...", MODEL_PATH)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    log.info("Loading model Qwen3.5-27B (device_map=auto, torch_dtype=auto) ...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
    )
    model.eval()
    log.info("Model loaded in %.1f s", time.time() - t0)
    return tokenizer, model


def get_llm_response(tokenizer, model, system_prompt: str, user_prompt: str) -> tuple[str, int]:
    """
    Run a single inference in non-thinking mode.

    Returns:
        (decoded_text, n_input_tokens)
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    )
    first_device = next(model.parameters()).device
    inputs = {k: v.to(first_device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    new_ids = out[0][input_len:]
    decoded = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    return decoded, input_len


def parse_pop_decision(raw: str) -> tuple[bool, str, bool, str, bool]:
    """
    Parse the structured model output.

    Expected JSON:
        {"last_llm_quality": "complete|ambiguous|too_broad|inadequate",
         "c_turn_predicted": true|false,
         "reason": "...",
         "pop": true|false}

    Returns:
        (pred_pop, last_llm_quality, c_turn_predicted, reason, is_valid_json)
    Falls back to (False, "unknown", False, "", False) on any parse error.
    """
    text = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
    try:
        obj = json.loads(text)
        pred_pop = bool(obj["pop"])
        quality = str(obj.get("last_llm_quality", "unknown")).strip()
        c_predicted = bool(obj.get("c_turn_predicted", False))
        reason = str(obj.get("reason", "")).strip()
        return pred_pop, quality, c_predicted, reason, True
    except Exception:
        log.warning("Failed to parse pop decision from: %r — defaulting to False", raw[:100])
        return False, "unknown", False, "", False


# ─────────────────────────────────────────────────────────────────────────────
# Formatting helpers
# ─────────────────────────────────────────────────────────────────────────────
def format_history(msgs: list) -> str:
    if not msgs:
        return "No conversation history."
    lines = []
    for m in msgs:
        role = "Patient" if m.get("from") == "human" else "LLM"
        val = (m.get("value") or "").strip()
        lines.append(f"{role}: {val}")
    return "\n\n".join(lines)


def format_node_for_prompt(node: Optional[dict]) -> str:
    if not node:
        return "None (conversation start)."
    node_type = node.get("type", "B")
    node_content = (node.get("semantic_content") or "").strip()
    return f"[{node_type}] {node_content}" if node_content else f"[{node_type}]"


def format_released_stack(released_nodes: list) -> str:
    """Format the ordered list of all previously released A/B nodes."""
    if not released_nodes:
        return "None (no units released yet — this is the first pending unit)."
    lines = []
    for node in released_nodes:
        node_type = node.get("type", "B")
        content = (node.get("semantic_content") or "").strip()
        lines.append(f"  [{node_type}] {content}" if content else f"  [{node_type}]")
    lines[-1] += "  ← most recently released"
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Metrics helpers
# ─────────────────────────────────────────────────────────────────────────────
def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def compute_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    total = tp + fp + tn + fn
    accuracy = safe_div(tp + tn, total)
    
    # Positive class (pop/release the node)
    pos_precision = safe_div(tp, tp + fp)
    pos_recall = safe_div(tp, tp + fn)
    pos_f1 = safe_div(2 * pos_precision * pos_recall, pos_precision + pos_recall)
    
    # Negative class (keep the node)
    neg_precision = safe_div(tn, tn + fn)
    neg_recall = safe_div(tn, tn + fp)
    neg_f1 = safe_div(2 * neg_precision * neg_recall, neg_precision + neg_recall)
    
    # Macro metrics (unweighted average of both classes)
    macro_precision = (pos_precision + neg_precision) / 2
    macro_recall = (pos_recall + neg_recall) / 2
    macro_f1 = (pos_f1 + neg_f1) / 2
    
    specificity = neg_recall  # Specificity is just negative class recall
    npv = neg_precision       # NPV is just negative class precision
    fpr = safe_div(fp, fp + tn)
    fnr = safe_div(fn, fn + tp)
    balanced_accuracy = (pos_recall + neg_recall) / 2
    
    return {
        "total": total,
        "positive_rate": safe_div(tp + fn, total),
        "accuracy": accuracy,
        "precision": pos_precision,
        "recall": pos_recall,
        "f1": pos_f1,
        "specificity": specificity,
        "npv": npv,
        "fpr": fpr,
        "fnr": fnr,
        "balanced_accuracy": balanced_accuracy,
        # Per-class breakdown
        "pos_precision": pos_precision,
        "pos_recall": pos_recall,
        "pos_f1": pos_f1,
        "neg_precision": neg_precision,
        "neg_recall": neg_recall,
        "neg_f1": neg_f1,
        # Macro metrics (main focus for imbalanced data)
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
    }


def update_confusion(cm: dict, pred_yes: bool, gold_yes: bool) -> None:
    if pred_yes and gold_yes:
        cm["tp"] += 1
    elif pred_yes and not gold_yes:
        cm["fp"] += 1
    elif (not pred_yes) and (not gold_yes):
        cm["tn"] += 1
    else:
        cm["fn"] += 1


# ─────────────────────────────────────────────────────────────────────────────
# Pre-scan: enumerate all evaluatable turns without calling the model
# ─────────────────────────────────────────────────────────────────────────────
def pre_scan_turns(
    test_records: list[dict],
    raw_taxonomy: dict[str, list],
) -> list[dict]:
    """
    Simulate the teacher-forced evaluation loop and return metadata for every
    turn that would be evaluated (not skipped).  No model calls are made.

    Each entry: {rec_id, turn, gold_pop, node_idx, node_turn, node_type, is_end}
    """
    entries: list[dict] = []
    for record in test_records:
        rec_id = record["id"]
        nodes = record.get("nodes", [])
        if not nodes:
            continue
        num_user_turns = record.get("num_user_turns", 0)
        taxonomy = raw_taxonomy.get(rec_id, [])
        first_node_turn = nodes[0].get("turn", 1)
        next_node_idx = 0

        for turn in range(1, num_user_turns + 1):
            if next_node_idx >= len(nodes):
                break
            node = nodes[next_node_idx]
            node_type = node.get("type", "B")
            node_turn = node.get("turn", 1)
            is_end = node.get("end", False)

            # Skip D-type nodes (advance index on gold turn)
            if node_type.upper().startswith("D"):
                if turn == node_turn:
                    next_node_idx += 1
                continue

            turn_taxonomy = taxonomy[turn - 1] if turn - 1 < len(taxonomy) else {}
            turn_codes = turn_taxonomy.get("taxonomy_codes", [])
            turn_cats = {get_code_category(c) for c in turn_codes if c}

            skip = (turn_cats and turn_cats <= {"D"}) or \
                   (turn < first_node_turn and turn_cats == {"C"})

            if not skip:
                gold_pop = (turn == node_turn)
                entries.append({
                    "rec_id": rec_id,
                    "turn": turn,
                    "gold_pop": gold_pop,
                    "node_idx": next_node_idx,
                    "node_turn": node_turn,
                    "node_type": node_type,
                    "is_end": is_end,
                })

            if turn == node_turn:
                next_node_idx += 1

    return entries


def build_debug_filter(
    all_turns: list[dict],
    balance: int,
    seed: int,
) -> set[tuple]:
    """
    Return a set of (rec_id, turn) pairs to evaluate in debug mode.

    Takes all neg turns + `balance` × neg_count pos turns (random sample).
    """
    neg_turns = [t for t in all_turns if not t["gold_pop"]]
    pos_turns = [t for t in all_turns if t["gold_pop"]]

    n_neg = len(neg_turns)
    n_pos_target = n_neg * balance
    rng = random.Random(seed)
    sampled_pos = rng.sample(pos_turns, min(n_pos_target, len(pos_turns)))

    selected = neg_turns + sampled_pos
    log.info(
        "Debug mode: %d neg + %d pos = %d turns selected (balance=%d, seed=%d)",
        n_neg, len(sampled_pos), len(selected), balance, seed,
    )
    return {(t["rec_id"], t["turn"]) for t in selected}


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation loop
# ─────────────────────────────────────────────────────────────────────────────
def run_evaluation(debug_neg: bool = False, debug_balance: int = 1, debug_seed: int = 42):
    log.info("=" * 70)
    log.info("Eval run directory : %s", RUN_DIR)
    log.info("Test data          : %s", TEST_DATA_PATH)
    log.info("Raw conversations  : %s", RAW_DATA_PATH)
    log.info("Results (JSONL)    : %s", RESULTS_JSONL)
    log.info("Raw responses      : %s", RAW_RESPONSES_JSONL)
    log.info("Final metrics      : %s", METRICS_JSON)
    if debug_neg:
        log.info("Mode               : DEBUG-NEG (neg + %dx pos, seed=%d)", debug_balance, debug_seed)
    else:
        log.info("Mode               : FULL")
    log.info("=" * 70)

    # ── Load test records ────────────────────────────────────────────────────
    log.info("Loading test data ...")
    test_records: list[dict] = []
    with open(TEST_DATA_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                test_records.append(json.loads(line))
    test_ids = {r["id"] for r in test_records}
    log.info("  Loaded %d test records (unique IDs: %d)", len(test_records), len(test_ids))

    # ── Load raw conversations (only those needed) ───────────────────────────
    log.info("Loading raw conversations ...")
    raw_convs: dict[str, list] = {}
    raw_taxonomy: dict[str, list] = {}
    with open(RAW_DATA_PATH, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rec_id = rec.get("id") or rec.get("healthchat_meta", {}).get("conversation_id")
            if rec_id in test_ids:
                raw_convs[rec_id] = rec.get("conversations", [])
                raw_taxonomy[rec_id] = rec.get("healthchat_meta", {}).get("taxonomy_messages_classified", [])
    log.info("  Found raw conversations for %d / %d test cases.", len(raw_convs), len(test_ids))
    missing = test_ids - raw_convs.keys()
    if missing:
        log.warning("  Missing raw conversations for %d IDs: %s", len(missing), list(missing)[:5])

    # ── Build debug filter (no model needed for this) ────────────────────────
    debug_filter: Optional[set] = None
    if debug_neg:
        log.info("Pre-scanning turns to build debug filter ...")
        all_turns = pre_scan_turns(test_records, raw_taxonomy)
        n_total = len(all_turns)
        n_neg = sum(1 for t in all_turns if not t["gold_pop"])
        n_pos = n_total - n_neg
        log.info("  Pre-scan: %d total evaluatable turns (%d pos, %d neg)", n_total, n_pos, n_neg)
        debug_filter = build_debug_filter(all_turns, debug_balance, debug_seed)

    # ── Load model ───────────────────────────────────────────────────────────
    tokenizer, model = load_model()

    # ── Counters ─────────────────────────────────────────────────────────────
    total_turns = 0
    positive_turns = 0
    negative_turns = 0
    valid_json_count = 0
    invalid_json_count = 0
    errors = 0
    total_input_tokens = 0
    overall_cm = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    type_cms = {
        "A": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
        "B": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
        "AB": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
    }

    start_time = time.time()
    log.info("Starting evaluation ...")

    with open(RESULTS_JSONL, "w", encoding="utf-8") as f_results, \
         open(RAW_RESPONSES_JSONL, "w", encoding="utf-8") as f_raw:

        for record in tqdm(test_records, desc="Records"):
            rec_id    = record["id"]
            sys_prompt = record.get("system_prompt", "")
            nodes      = record.get("nodes", [])
            raw_msgs   = raw_convs.get(rec_id, [])
            taxonomy   = raw_taxonomy.get(rec_id, [])
            specialty  = record.get("specialty_en", "")

            log.info("-" * 60)
            log.info("[%s] specialty=%s  nodes=%d  raw_msgs=%d",
                     rec_id, specialty, len(nodes), len(raw_msgs))

            if not raw_msgs:
                log.warning("[%s] No raw conversation found — skipping all nodes.", rec_id)
                continue

            if not nodes:
                log.warning("[%s] No nodes found in generated test record — skipping.", rec_id)
                continue

            rec_turns = 0
            rec_pos = 0
            rec_neg = 0
            rec_cm = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
            next_node_idx = 0
            num_user_turns = record.get("num_user_turns", len(raw_msgs) // 2)
            first_node_turn = nodes[0].get("turn", 1)

            for turn in range(1, num_user_turns + 1):
                if next_node_idx >= len(nodes):
                    log.info("[%s] all nodes have been released by turn %d; stop record evaluation.", rec_id, turn - 1)
                    break

                node = nodes[next_node_idx]
                previous_node = nodes[next_node_idx - 1] if next_node_idx > 0 else None
                node_type = node.get("type", "B")
                node_content = node.get("semantic_content", "")
                node_turn = node.get("turn", 1)
                is_end = node.get("end", False)

                # D-type nodes are out-of-scope; skip evaluation but still advance on gold turn
                if node_type.upper().startswith("D"):
                    log.info(
                        "[%s] Pre-turn %d | pending_node=%d/%d | node_turn=%d type=%s — D-type node, skipping evaluation.",
                        rec_id, turn, next_node_idx + 1, len(nodes), node_turn, node_type,
                    )
                    if turn == node_turn:
                        next_node_idx += 1
                    continue

                history_end = 2 * (turn - 1)
                history = raw_msgs[:history_end]
                turn_taxonomy = taxonomy[turn - 1] if turn - 1 < len(taxonomy) else {}
                turn_codes = turn_taxonomy.get("taxonomy_codes", [])
                turn_cats = {get_code_category(code) for code in turn_codes if code}

                skip_reason = None
                if turn_cats and turn_cats <= {"D"}:
                    skip_reason = "current turn is D-only"
                elif turn < first_node_turn and turn_cats == {"C"}:
                    skip_reason = "opening turn is C-only before first semantic unit"

                if skip_reason:
                    log.info(
                        "[%s] Pre-turn %d | pending_node=%d/%d | node_turn=%d type=%s | turn_cats=%s codes=%s — skipping evaluation: %s",
                        rec_id,
                        turn,
                        next_node_idx + 1,
                        len(nodes),
                        node_turn,
                        node_type,
                        sorted(turn_cats),
                        turn_codes,
                        skip_reason,
                    )
                    f_results.write(json.dumps({
                        "id": rec_id,
                        "specialty": specialty,
                        "turn": turn,
                        "pending_node_idx": next_node_idx,
                        "pending_node_turn": node_turn,
                        "node_type": node_type,
                        "node_content": node_content,
                        "is_end_node": is_end,
                        "history_message_count": len(history),
                        "turn_taxonomy_codes": turn_codes,
                        "turn_taxonomy_categories": sorted(turn_cats),
                        "skipped_evaluation": True,
                        "skip_reason": skip_reason,
                    }, ensure_ascii=False) + "\n")
                    f_results.flush()
                    continue

                # ── Debug filter: skip turns not in the selected set ─────────
                if debug_filter is not None and (rec_id, turn) not in debug_filter:
                    gold_pop_tmp = (turn == node_turn)
                    log.debug("[%s] Pre-turn %d | gold_pop=%s — not in debug set, skipping.", rec_id, turn, gold_pop_tmp)
                    if gold_pop_tmp:
                        next_node_idx += 1
                    continue

                total_turns += 1
                rec_turns += 1
                gold_pop = turn == node_turn
                gold_label = "positive" if gold_pop else "negative"
                if gold_pop:
                    positive_turns += 1
                    rec_pos += 1
                else:
                    negative_turns += 1
                    rec_neg += 1

                user_prompt = EVAL_USER_PROMPT.format(
                    system_prompt=sys_prompt,
                    released_stack_formatted=format_released_stack(nodes[:next_node_idx]),
                    node_type=node_type,
                    node_semantic_content=node_content,
                    history_formatted=format_history(history),
                )

                log.info(
                    "[%s] Pre-turn %d | pending_node=%d/%d | node_turn=%d type=%s end=%s | gold_label=%s gold_pop=%s | history_msgs=%d | content: %s",
                    rec_id,
                    turn,
                    next_node_idx + 1,
                    len(nodes),
                    node_turn,
                    node_type,
                    is_end,
                    gold_label,
                    gold_pop,
                    len(history),
                    node_content[:120] + ("..." if len(node_content) > 120 else ""),
                )

                turn_t0 = time.time()
                raw_response = "ERROR"
                pred_pop = False
                last_llm_quality = "unknown"
                c_turn_predicted = False
                reason = ""
                valid_json = False

                try:
                    raw_response, n_input_tokens = get_llm_response(
                        tokenizer, model, EVAL_SYSTEM_PROMPT, user_prompt
                    )
                    total_input_tokens += n_input_tokens
                    pred_pop, last_llm_quality, c_turn_predicted, reason, valid_json = parse_pop_decision(raw_response)

                    if valid_json:
                        valid_json_count += 1
                    else:
                        invalid_json_count += 1

                    update_confusion(overall_cm, pred_pop, gold_pop)
                    update_confusion(rec_cm, pred_pop, gold_pop)
                    if node_type in type_cms:
                        update_confusion(type_cms[node_type], pred_pop, gold_pop)

                    log.info(
                        "[%s] Pre-turn %d prediction → gold_label=%s | raw=%r | llm_quality=%s | c_predicted=%s | reason=%r | pred_pop=%s | valid_json=%s | input_tokens=%d",
                        rec_id, turn, gold_label, raw_response, last_llm_quality, c_turn_predicted, reason, pred_pop, valid_json, n_input_tokens,
                    )
                except Exception as exc:
                    log.error("[%s] Pre-turn %d ERROR: %s", rec_id, turn, exc, exc_info=True)
                    errors += 1
                    invalid_json_count += 1
                    update_confusion(overall_cm, False, gold_pop)
                    update_confusion(rec_cm, False, gold_pop)
                    if node_type in type_cms:
                        update_confusion(type_cms[node_type], False, gold_pop)

                turn_elapsed = time.time() - turn_t0

                turn_result = {
                    "id": rec_id,
                    "specialty": specialty,
                    "turn": turn,
                    "pending_node_idx": next_node_idx,
                    "pending_node_turn": node_turn,
                    "node_type": node_type,
                    "node_content": node_content,
                    "is_end_node": is_end,
                    "turn_taxonomy_codes": turn_codes,
                    "turn_taxonomy_categories": sorted(turn_cats),
                    "gold_label": gold_label,
                    "gold_pop": gold_pop,
                    "last_llm_quality": last_llm_quality,
                    "c_turn_predicted": c_turn_predicted,
                    "reason": reason,
                    "pred_pop": pred_pop,
                    "valid_json": valid_json,
                    "raw_response": raw_response,
                    "history_message_count": len(history),
                    "turn_elapsed_s": round(turn_elapsed, 3),
                }
                f_results.write(json.dumps(turn_result, ensure_ascii=False) + "\n")
                f_results.flush()

                f_raw.write(json.dumps({
                    "id": rec_id,
                    "turn": turn,
                    "pending_node_idx": next_node_idx,
                    "pending_node_turn": node_turn,
                    "node_type": node_type,
                    "node_content": node_content,
                    "turn_taxonomy_codes": turn_codes,
                    "turn_taxonomy_categories": sorted(turn_cats),
                    "gold_label": gold_label,
                    "gold_pop": gold_pop,
                    "last_llm_quality": last_llm_quality,
                    "c_turn_predicted": c_turn_predicted,
                    "reason": reason,
                    "history_message_count": len(history),
                    "user_prompt": user_prompt,
                    "raw_response": raw_response,
                    "valid_json": valid_json,
                }, ensure_ascii=False) + "\n")
                f_raw.flush()

                # Gold node progression: advance only on gold-positive turns.
                if gold_pop:
                    next_node_idx += 1

                if total_turns % 20 == 0:
                    elapsed = time.time() - start_time
                    running = compute_metrics(
                        overall_cm["tp"], overall_cm["fp"], overall_cm["tn"], overall_cm["fn"]
                    )
                    log.info(
                        "── Progress: %d turns | pos=%d neg=%d | TP=%d FP=%d TN=%d FN=%d | "
                        "Acc=%.2f%% MacroF1=%.2f%% | "
                        "ValidJSON=%d/%d (%.2f%%) | Elapsed=%.1fs | InputTok=%d",
                        total_turns,
                        positive_turns,
                        negative_turns,
                        overall_cm["tp"], overall_cm["fp"], overall_cm["tn"], overall_cm["fn"],
                        100 * running["accuracy"],
                        100 * running["macro_f1"],
                        valid_json_count,
                        total_turns - errors,
                        100 * safe_div(valid_json_count, total_turns - errors),
                        elapsed,
                        total_input_tokens,
                    )

            log.info(
                "[%s] Record done: turns=%d | pos=%d neg=%d | TP=%d FP=%d TN=%d FN=%d",
                rec_id, rec_turns, rec_pos, rec_neg,
                rec_cm["tp"], rec_cm["fp"], rec_cm["tn"], rec_cm["fn"],
            )

    # ── Final metrics ────────────────────────────────────────────────────────
    total_time = time.time() - start_time
    metrics_core = compute_metrics(
        overall_cm["tp"], overall_cm["fp"], overall_cm["tn"], overall_cm["fn"]
    )
    type_metrics = {
        node_type: {
            "confusion_matrix": cm,
            "classification_metrics": {
                k: round(v, 6)
                for k, v in compute_metrics(cm["tp"], cm["fp"], cm["tn"], cm["fn"]).items()
            },
        }
        for node_type, cm in type_cms.items()
    }

    log.info("=" * 70)
    log.info("Evaluation Complete")
    log.info("  Total time          : %.2f s (%.1f min)", total_time, total_time / 60)
    log.info("  Avg time / turn     : %.2f s", total_time / total_turns if total_turns else 0)
    log.info("  Total input tokens  : %d", total_input_tokens)
    log.info("  Evaluated turns     : %d", total_turns)
    log.info("  Positive turns      : %d", positive_turns)
    log.info("  Negative turns      : %d", negative_turns)
    log.info("  Errors              : %d", errors)
    log.info("  Valid JSON          : %d / %d (%.2f%%)", valid_json_count, total_turns - errors,
             100 * safe_div(valid_json_count, total_turns - errors))
    log.info("  Invalid JSON        : %d (defaulted to False → KEEP)", invalid_json_count)
    log.info("  TP / FP / TN / FN   : %d / %d / %d / %d",
             overall_cm["tp"], overall_cm["fp"], overall_cm["tn"], overall_cm["fn"])
    log.info("  ── Overall Metrics ──────────────────────────────────────────────")
    log.info("  Accuracy            : %.2f%%", 100 * metrics_core["accuracy"])
    log.info("  Macro-Precision     : %.2f%%", 100 * metrics_core["macro_precision"])
    log.info("  Macro-Recall        : %.2f%%", 100 * metrics_core["macro_recall"])
    log.info("  Macro-F1 (PRIMARY)  : %.2f%%", 100 * metrics_core["macro_f1"])
    log.info("  ── Per-Class Breakdown ─────────────────────────────────────────")
    log.info("  Positive class      : Prec=%.2f%% Rec=%.2f%% F1=%.2f%%",
             100 * metrics_core["pos_precision"], 100 * metrics_core["pos_recall"], 100 * metrics_core["pos_f1"])
    log.info("  Negative class      : Prec=%.2f%% Rec=%.2f%% F1=%.2f%%",
             100 * metrics_core["neg_precision"], 100 * metrics_core["neg_recall"], 100 * metrics_core["neg_f1"])
    log.info("  ── Additional Metrics ──────────────────────────────────────────")
    log.info("  Balanced Accuracy   : %.2f%%", 100 * metrics_core["balanced_accuracy"])
    log.info("  FPR / FNR           : %.2f%% / %.2f%%", 100 * metrics_core["fpr"], 100 * metrics_core["fnr"])
    for node_type, stats in type_metrics.items():
        cm = stats["confusion_matrix"]
        m = stats["classification_metrics"]
        log.info(
            "  Type %s             : TP=%d FP=%d TN=%d FN=%d | Macro-F1=%.2f%%",
            node_type, cm["tp"], cm["fp"], cm["tn"], cm["fn"], 100 * m["macro_f1"],
        )
    log.info("=" * 70)

    metrics = {
        "run_dir": str(RUN_DIR),
        "debug_neg": debug_neg,
        "debug_balance": debug_balance if debug_neg else None,
        "total_time_seconds": round(total_time, 2),
        "avg_seconds_per_turn": round(total_time / total_turns, 3) if total_turns else 0,
        "total_input_tokens": total_input_tokens,
        "evaluated_turns": total_turns,
        "positive_turns": positive_turns,
        "negative_turns": negative_turns,
        "errors": errors,
        "valid_json_count": valid_json_count,
        "invalid_json_count": invalid_json_count,
        "confusion_matrix": {
            "tp": overall_cm["tp"],
            "fp": overall_cm["fp"],
            "tn": overall_cm["tn"],
            "fn": overall_cm["fn"],
        },
        "classification_metrics": {
            k: round(v, 6) for k, v in metrics_core.items()
        },
        "type_metrics": type_metrics,
    }
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    log.info("Incremental results → %s", RESULTS_JSONL)
    log.info("Raw LLM responses   → %s", RAW_RESPONSES_JSONL)
    log.info("Final metrics       → %s", METRICS_JSON)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate controller pop decisions.")
    parser.add_argument(
        "--debug-neg",
        action="store_true",
        help="Debug mode: only evaluate all neg turns + an equal number of sampled pos turns.",
    )
    parser.add_argument(
        "--debug-balance",
        type=int,
        default=1,
        metavar="N",
        help="In debug mode, sample N × neg_count pos turns (default: 1 = 1:1 ratio).",
    )
    parser.add_argument(
        "--debug-seed",
        type=int,
        default=42,
        help="Random seed for pos turn sampling in debug mode (default: 42).",
    )
    args = parser.parse_args()
    run_evaluation(
        debug_neg=args.debug_neg,
        debug_balance=args.debug_balance,
        debug_seed=args.debug_seed,
    )
