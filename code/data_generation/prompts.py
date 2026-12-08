"""
Prompt templates and taxonomy mappings for PatientLM data generation.
"""
from __future__ import annotations

# ─────────────────────────────────────────────────────────────────────────────
# Specialty ID → descriptions
# ─────────────────────────────────────────────────────────────────────────────
SPECIALTY_CONTEXT: dict[int, dict[str, str]] = {
    1:  {"en": "General Health",        "context": "general health, primary care, or family medicine"},
    2:  {"en": "Mental Health",       "context": "mental health, emotional well-being, or psychiatry"},
    3:  {"en": "Allergy and Immunology",           "context": "allergic reactions or immune system issues"},
    4:  {"en": "Cardiology",                 "context": "heart or cardiovascular health"},
    5:  {"en": "Dermatology",                 "context": "skin, hair, or nail conditions"},
    6:  {"en": "Endocrinology",               "context": "endocrine system, hormones, or metabolic conditions"},
    7:  {"en": "Gastroenterology",                 "context": "digestive system or gastrointestinal concerns"},
    8:  {"en": "Hematology/Oncology",        "context": "blood disorders or cancer-related concerns"},
    9:  {"en": "Infectious Disease",                 "context": "infectious or communicable diseases"},
    10: {"en": "Nephrology",                 "context": "kidney function or urinary tract concerns"},
    11: {"en": "Neurology",                 "context": "neurological or brain-related conditions"},
    12: {"en": "Obstetrics and Gynecology",                 "context": "gynecological, obstetric, or female reproductive health"},
    13: {"en": "Ophthalmology",                   "context": "eye or vision-related concerns"},
    14: {"en": "Fitness/Orthopedics/Sports Medicine", "context": "musculoskeletal health, sports injuries, or physical fitness"},
    15: {"en": "Otolaryngology (ENT)",               "context": "ear, nose, or throat conditions"},
    16: {"en": "Pediatrics",                   "context": "children's health or developmental concerns"},
    17: {"en": "Pulmonology",                 "context": "lung or respiratory health"},
    18: {"en": "Rheumatology",                 "context": "joint pain, rheumatic, or autoimmune conditions"},
    19: {"en": "Urology",                 "context": "urological or male reproductive health"},
    20: {"en": "Dentistry",          "context": "oral, dental, or gum health"},
    21: {"en": "Diet and Nutrition",             "context": "diet, nutrition, or weight management"},
}

# ─────────────────────────────────────────────────────────────────────────────
# Taxonomy code → English description (for prompt formatting)
# ─────────────────────────────────────────────────────────────────────────────
TAXONOMY_DESC: dict[str, str] = {
    # Category A: Providing Context / Situation Description
    "A1.1": "principal concern (chief complaint — primary symptom or disease)",
    "A1.2": "review of symptoms (additional current symptoms beyond chief complaint)",
    "A1.3": "duration / severity description",
    "A2.1": "past medical history (prior conditions or procedures)",
    "A2.2": "family health history",
    "A2.3": "current medications or supplements",
    "A2.4": "other relevant context (e.g., recent travel, exposures)",
    # Category B: Making a Request / Seeking Information or Advice
    "B1":   "symptom analysis / differential diagnosis",
    "B2":   "information on tests or procedures",
    "B3.1": "quantitative data interpretation (labs/vitals)",
    "B3.2": "clinical document excerpt clarification",
    "B3.3": "medical concept or stated finding explanation",
    "B4":   "risk/triage assessment (urgency of care)",
    "B4.1": "urgency & immediate risk inquiry",
    "B4.2": "delayed risk & consequence of inaction inquiry",
    "B5.1": "seeking general information about a treatment",
    "B5.1.1": "treatment efficacy inquiry",
    "B5.1.2": "side effects & drug interactions inquiry",
    "B5.2": "treatment guidance or recommendations",
    "B6":   "health cost inquiry",
    "B7":   "care navigation or resource finding",
    "B8.1": "disease progression or complications",
    "B8.2": "disease causes or risk factors",
    "B9":   "lifestyle modification advice",
    "B10":  "other health-related inquiry",
    # Category C: Interaction Management
    "C1":   "clarification request",
    "C2":   "advice rejection / disagreement",
    "C3":   "articulation of action plan",
    "C4":   "positive affect / resolution",
    "C5":   "negative affect / unresolved concern (anxiety/worry/frustration)",
    "C6":   "confusion / further questions",
    # Category D: Out-of-Scope (filtered)
    "D1":   "off-topic content",
    "D2":   "uninterpretable / gibberish",
    "D3":   "phatic utterance (greeting/filler)",
}

# B code → patient goal description (for system_prompt primary/secondary goals)
B_GOAL_DESC: dict[str, str] = {
    "B1":     "understand what the symptoms might mean or imply",
    "B2":     "learn what a specific test or procedure involves",
    "B3.1":   "interpret a numerical lab or vital sign value",
    "B3.2":   "understand a specific excerpt from a medical document",
    "B3.3":   "clarify the meaning of a medical term or understand a stated finding/diagnosis",
    "B4":     "assess whether the situation is serious or requires urgent care",
    "B4.1":   "assess whether the situation requires immediate medical attention",
    "B4.2":   "understand the risks or consequences of delayed action or waiting",
    "B5.1":   "learn factual information about a specific treatment",
    "B5.1.1": "learn how effective a specific treatment is",
    "B5.1.2": "understand side effects or drug interactions of a specific treatment",
    "B5.2":   "obtain treatment guidance or management recommendations",
    "B6":     "find out the cost of treatment or healthcare services",
    "B7":     "navigate care options or find relevant health resources",
    "B8.1":   "understand disease progression or potential complications",
    "B8.2":   "learn about disease causes or risk factors",
    "B9":     "get advice on lifestyle, diet, or exercise changes",
    "B10":    "obtain other health-related information",
}

# C code → patient communication style (for system_prompt style section)
C_STYLE_DESC: dict[str, str] = {
    "C1": "asks for clarification when answers are unclear; wants explanations, not just conclusions",
    "C2": "may push back or express skepticism when a response seems inconsistent or unconvincing",
    "C3": "proactively states planned next steps or decisions during the conversation",
    "C4": "once questions are adequately answered, resolves naturally and signals the end of inquiry",
    "C5": "prone to anxiety, worry, or frustration; may need empathetic acknowledgment alongside factual answers",
    "C6": "tends to remain confused or raise additional questions if explanations are incomplete; needs clear, step-by-step breakdowns",
}


def get_code_category(code: str) -> str:
    """Return 'A', 'B', 'C', 'D', or '' for unknown."""
    if not code:
        return ""
    return code[0].upper() if code[0].upper() in ("A", "B", "C", "D") else ""


def _format_conversation(
    conversations: list[dict],
    taxonomy_per_user_turn: list[list[str]],
    max_msg_len: int = 800,
) -> str:
    """Format conversation turns with per-patient-turn taxonomy annotations."""
    lines: list[str] = []
    user_idx = 0
    for msg in conversations:
        role = msg.get("from", "")
        content = (msg.get("value") or "").strip()
        if len(content) > max_msg_len:
            content = content[:max_msg_len] + "... [truncated]"
        if role == "human":
            codes = taxonomy_per_user_turn[user_idx] if user_idx < len(taxonomy_per_user_turn) else []
            user_idx += 1
            tag = (
                "[tags: " + ", ".join(f"{c} ({TAXONOMY_DESC.get(c, c)})" for c in codes) + "]"
                if codes else "[tags: none]"
            )
            lines.append(f"[Patient] {content}  {tag}")
        elif role == "gpt":
            lines.append(f"[LLM] {content}")
    return "\n".join(lines)


def _summarize_codes(codes: list[str]) -> str:
    unique = sorted(set(codes))
    if not unique:
        return "none"
    return "; ".join(f"{c} ({TAXONOMY_DESC.get(c, c)})" for c in unique)


# ─────────────────────────────────────────────────────────────────────────────
# Prompt 1: generate structured summary
# ─────────────────────────────────────────────────────────────────────────────

def build_summary_prompt(
    specialty_id: int,
    conversations: list[dict],
    taxonomy_per_user_turn: list[list[str]],
) -> str:
    """
    Build the prompt for generating a de-detailed structured summary.

    The LLM should output a single JSON object under the "summary" key.
    """
    spec = SPECIALTY_CONTEXT.get(specialty_id, {})
    specialty_en = spec.get("en", "General Health")
    specialty_context = spec.get("context", "general health concerns")

    conversation_text = _format_conversation(conversations, taxonomy_per_user_turn)

    all_codes: list[str] = [c for turn in taxonomy_per_user_turn for c in turn]
    b_codes = [c for c in all_codes if get_code_category(c) == "B"]
    c_codes = [c for c in all_codes if get_code_category(c) == "C"]
    d_codes = [c for c in all_codes if get_code_category(c) == "D"]

    b_goal_lines = (
        "\n".join(f"- {c}: {B_GOAL_DESC.get(c, c)}" for c in sorted(set(b_codes)))
        if b_codes else "- none"
    )
    c_style_lines = (
        "\n".join(f"- {c}: {C_STYLE_DESC.get(c, c)}" for c in sorted(set(c_codes)))
        if c_codes else "- none"
    )

    taxonomy_lines: list[str] = []
    if b_codes:
        taxonomy_lines.append(f"- B codes: {_summarize_codes(b_codes)}")
    if c_codes:
        taxonomy_lines.append(f"- C codes: {_summarize_codes(c_codes)}")
    if d_codes:
        taxonomy_lines.append(f"- D codes: {_summarize_codes(d_codes)}")
    taxonomy_summary = "\n".join(taxonomy_lines) if taxonomy_lines else "- none"

    return f"""You are creating structured intermediate data for a patient simulation dataset.

## Conversation Metadata
- Specialty ID: {specialty_id}
- Specialty name: {specialty_en}
- Specialty domain: {specialty_context}

## Full Conversation
{conversation_text}

## Taxonomy Overview
{taxonomy_summary}

## Goal
Summarize what this conversation is about using only stable, high-level information.
The summary will later be used to write a patient system prompt, so it must not leak concrete facts that should be released later as nodes.

## Instructions
1. Infer a patient identity at a high level: regular patient, family member, caregiver, or other non-clinician layperson.
2. Write one specialty_context sentence describing the health domain in abstract terms.
3. Infer one primary_goal from B-type signals.
4. Infer any number of secondary_goals if they are meaningfully distinct. Use an empty list if none.
5. Write a brief style_summary (1–2 sentences) describing the patient's overall communication tone and emotional register from C-type signals.
   If no C signals are present, write "Communicates in a straightforward manner."
6. Write interaction_rules: a structured list of explicit when-then behavioral rules, derived from C-type signals.
   These rules will be embedded verbatim into the patient system_prompt so the patient persona can produce realistic interaction-management turns when no new semantic content is released.
   Be conservative: do NOT invent demanding, skeptical, or emotionally intense behavior unless it is clearly supported by repeated C-type evidence in the conversation.
   Prefer 2-4 rules total. Fewer precise rules are better than many overlapping ones.
   Rules must be written in imperative second-person form ("If … then …") and must ONLY describe DIFFICULTY behavior (C1/C2/C5/C6 triggers):
   a. DIFFICULTY triggers (C1/C2/C5/C6): under what conditions do you push back, ask for clarification, express frustration, or stay confused?
      Include how many retries per topic before accepting or escalating.
      Make each rule operational for patient roleplay: name the observable trigger, the immediate patient action, and when that reaction stops.
      End each difficulty rule with its stop condition embedded inside the rule itself:
      "If [observable gap/trigger], then [patient action] about the current issue; stop only after [specific stop condition]."
   CRITICAL — Do NOT write any standalone resolution or transition rules such as:
   - "Once the data point is received, transition immediately to the next query."
   - "After the answer is clear, briefly acknowledge and move on."
   - "When satisfied, acknowledge and continue to the next topic."
   These rules cause the controller to predict POP on ANY apparently complete answer, destroying its ability to detect C-turns.
   The implicit default is already: if NO difficulty trigger fires, the patient moves on naturally. You do NOT need a separate rule to say this.
   Resolution is only acceptable as the STOP CONDITION embedded at the end of a difficulty rule — never as a standalone bullet.
   Good rules are specific enough that a patient simulator can decide whether to produce one more clarification/pushback/confusion turn.
   EXCEPTION — If the conversation has NO C signals at all (pure A/B only), use exactly one rule:
   ["If the answer addresses your current question, respond straightforwardly without adding extra clarification or emotional reactions."]
   Example (adapt to actual signals):
   - "If the LLM answer seems inconsistent with what you already know, push back and ask for a direct explanation about the current issue (up to 2 times); stop only after the inconsistency is explicitly resolved."
   - "If a response is missing the specific quantity, statistic, or definition you asked for, request that missing detail directly; stop only after the specific value is provided."
   - "If still unsatisfied after one retry, express mild frustration and ask once more; stop after receiving a concrete answer or after two failed attempts."
   - "If confused by a term or explanation, ask for a plain-language restatement; stop only after the clarification is clear."
7. Ignore D-type content except as a signal that some content should be ignored.

## Available B-type goal hints
{b_goal_lines}

## Available C-type style hints
{c_style_lines}

## Output Format
Return JSON only, with no markdown fences and no extra text:
{{
  "summary": {{
    "identity": "high-level patient identity",
    "specialty_context": "one abstract sentence",
    "primary_goal": "one main goal",
    "secondary_goals": ["secondary goal 1", "secondary goal 2"],
    "style_summary": "brief style summary (1-2 sentences)",
    "interaction_rules": [
      "If [observable trigger], then [patient action] about the current issue; stop only after [specific stop condition].",
      "If [observable trigger], then [patient action] (up to N times); stop only after [specific stop condition]."
    ]
  }}
}}"""


# ─────────────────────────────────────────────────────────────────────────────
# Prompt 2: generate system_prompt only
# ─────────────────────────────────────────────────────────────────────────────

def build_system_prompt_prompt(
    summary: dict[str, object],
) -> str:
    """
    Build the prompt for generating the patient system_prompt.

    The generated system_prompt has two sections:
      1. A prose character paragraph (role + goals + tone).
      2. An "Interaction Rules" block with persona-level C-type behavioral rules.

    The LLM should output a single JSON: {"system_prompt": "..."}
    """
    identity = str(summary.get("identity", "")).strip()
    specialty_context = str(summary.get("specialty_context", "")).strip()
    primary_goal = str(summary.get("primary_goal", "")).strip()
    secondary_goals = summary.get("secondary_goals", [])
    style_summary = str(summary.get("style_summary", "")).strip()
    interaction_rules: list = summary.get("interaction_rules", [])  # type: ignore[assignment]

    secondary_goal_lines = (
        "\n".join(f"- {goal}" for goal in secondary_goals if isinstance(goal, str) and goal.strip())
        if isinstance(secondary_goals, list) and secondary_goals else "- none"
    )

    if isinstance(interaction_rules, list) and interaction_rules:
        rules_lines = "\n".join(
            f"- {r}" for r in interaction_rules if isinstance(r, str) and r.strip()
        )
    else:
        rules_lines = "- Respond straightforwardly; do not add unsolicited clarification requests or emotional reactions."

    return f"""You are writing a patient system prompt for PatientLM from a structured summary.

PatientLM is a patient simulator. The system_prompt is only the patient's persona:
identity, high-level goals, communication tone, and interaction habits.
Concrete facts/questions are stored separately as semantic nodes, and controller action rules are stored separately as node_controller prompts.

## Structured Summary
- identity: {identity}
- specialty_context: {specialty_context}
- primary_goal: {primary_goal}
- secondary_goals:
{secondary_goal_lines}
- style_summary: {style_summary}

## Interaction Rules (to embed verbatim)
{rules_lines}

## Task
Write the system_prompt as two clearly separated blocks:

Block 1 — Character paragraph (prose, second-person, no headers or bullets):
  Describe who the patient is, what they want to understand, and their general communication tone.
  Do NOT introduce concrete facts that will later appear as semantic nodes.
  Do NOT describe when to release a node, move to another node, pop, keep, or terminate.
  Weave the style_summary tone naturally into the character paragraph.

Block 2 — Interaction Rules section (keep as a labeled list):
  Add a heading line exactly: "Interaction rules:"
  Then list the interaction rules below it, one per line, as plain bullet points (- …).
  Copy the rules from the Interaction Rules section above verbatim; do not paraphrase.
  Do NOT add any new rules of your own. In particular, do NOT add controller-like rules
  about transitioning, moving to the next topic, popping nodes, continuing the stack, or ending the conversation.

Requirements:
- Do not add headers to Block 1.
- Do not add extra explanation or preamble between the two blocks.
- The combined output should be a single string with Block 1 followed by a blank line and then Block 2.

## Output Format
Return JSON only, with no markdown fences and no extra text:
{{"system_prompt": "<Block 1 prose paragraph>\\n\\nInteraction rules:\\n- rule 1\\n- rule 2"}}"""


def _collapse_ws(text: str) -> str:
    return " ".join(text.strip().split())


def _ensure_sentence(text: str) -> str:
    cleaned = _collapse_ws(text)
    if not cleaned:
        return ""
    if cleaned[-1] not in ".!?":
        cleaned += "."
    return cleaned


def _identity_sentence(identity: str) -> str:
    cleaned = _collapse_ws(identity)
    if not cleaned:
        return "You are a regular patient."
    lowered = cleaned.lower()
    if lowered.startswith(("a ", "an ", "the ")):
        return _ensure_sentence(f"You are {cleaned}")
    return _ensure_sentence(f"You are a {cleaned}")


def render_system_prompt_from_summary(summary: dict[str, object]) -> str:
    """Render a deterministic system prompt directly from a validated summary."""
    identity = str(summary.get("identity", "")).strip()
    specialty_context = str(summary.get("specialty_context", "")).strip()
    primary_goal = str(summary.get("primary_goal", "")).strip()
    secondary_goals = summary.get("secondary_goals", [])
    style_summary = str(summary.get("style_summary", "")).strip()
    interaction_rules = summary.get("interaction_rules", [])

    secondary_goal_items = [
        _collapse_ws(goal)
        for goal in secondary_goals
        if isinstance(goal, str) and goal.strip()
    ] if isinstance(secondary_goals, list) else []

    rules = [
        _collapse_ws(rule)
        for rule in interaction_rules
        if isinstance(rule, str) and rule.strip()
    ] if isinstance(interaction_rules, list) else []
    if not rules:
        rules = [
            "If the answer addresses your current question, respond straightforwardly without adding extra clarification or emotional reactions."
        ]

    paragraph_parts = [
        _identity_sentence(identity),
        _ensure_sentence(specialty_context),
    ]
    if primary_goal:
        paragraph_parts.append(_ensure_sentence(f"Your main goal is to {primary_goal}"))
    if secondary_goal_items:
        paragraph_parts.append(
            _ensure_sentence("You also want to " + "; ".join(secondary_goal_items))
        )
    if style_summary:
        paragraph_parts.append(_ensure_sentence(style_summary))

    paragraph = " ".join(part for part in paragraph_parts if part)
    rules_block = "\n".join(f"- {rule}" for rule in rules)
    return f"{paragraph}\n\nInteraction rules:\n{rules_block}"


# ─────────────────────────────────────────────────────────────────────────────
# Generic controller system prompt (used verbatim at training time as system)
# ─────────────────────────────────────────────────────────────────────────────

GENERIC_CONTROLLER_SYSTEM_PROMPT: str = (
    "You are the action controller for a patient simulation system.\n\n"
    "Your task is to decide the next action for the current patient turn.\n\n"
    "Actions:\n"
    "- keep: the current turn does not yet complete the top goal node.\n"
    "- pop: the current turn completes the top goal node; advance to the next.\n"
    "- terminate: the stack is empty and the patient is genuinely closing the conversation.\n\n"
    "The <node_context> block, when present, describes the exact keep / pop / terminate "
    "conditions for the current top node — follow it as your primary decision guide.\n"
    "The <stack> block lists the remaining goal nodes in order."
)


def build_node_controller_prompt_prompt(
    node: dict[str, object],
    summary: dict[str, object],
    patient_system_prompt: str,
    remaining_nodes: list[dict],
    is_last_node: bool,
    node_index: int | None = None,
    total_nodes: int | None = None,
) -> str:
    """
    Build the LLM prompt that generates the controller_prompt for a single node.

    The output has two labeled sections injected as <node_context>…</node_context>:

    Situation:
      A 2-3 sentence description of the patient's mental/emotional state at this
      node — what they are holding in mind, how their interaction style shapes how
      they will approach it, and where this node sits in the overall conversation arc.

    Decision rules:
      Explicit keep / pop / terminate conditions specific to this node, calibrated
      by the patient's interaction style. All three actions must always be addressed.

    LLM should output: {"controller_prompt": "Situation:\\n<...>\\n\\nDecision rules:\\n<...>"}
    """
    node_type = str(node.get("type", "B")).strip()
    semantic_content = str(node.get("semantic_content", "")).strip()
    if node_index is not None and total_nodes:
        node_index_hint = (
            f"node {node_index + 1} of {total_nodes}"
            + (" (the final node)" if is_last_node else "")
        )
    else:
        node_index_hint = "the final node" if is_last_node else "a non-final node"

    identity = str(summary.get("identity", "")).strip()
    style_summary = str(summary.get("style_summary", "")).strip()
    interaction_rules: list = summary.get("interaction_rules", [])  # type: ignore[assignment]

    if isinstance(interaction_rules, list) and interaction_rules:
        rules_lines = "\n".join(
            f"- {r}" for r in interaction_rules if isinstance(r, str) and r.strip()
        )
    else:
        rules_lines = "- (none — patient communicates straightforwardly)"

    if remaining_nodes:
        next_nodes_lines = "\n".join(
            f"  {i+1}. [{n.get('type','?')}] {n.get('semantic_content','')}"
            for i, n in enumerate(remaining_nodes[:3])
        )
        sequence_section = (
            f"Nodes that come AFTER this one (the stack will still have items after pop):\n"
            f"{next_nodes_lines}"
            + (f"\n  … and {len(remaining_nodes) - 3} more" if len(remaining_nodes) > 3 else "")
        )
        terminate_note = (
            "terminate is NOT applicable after popping this node — more nodes remain. "
            "State this explicitly."
        )
    else:
        sequence_section = (
            "This is the LAST node. Once it is popped the stack becomes empty."
        )
        terminate_note = (
            "terminate becomes possible once this node is popped and the stack is empty. "
            "Do NOT require explicit thanks or 'no further questions'; many natural "
            "conversations end immediately after the final goal is sufficiently addressed. "
            "If the patient is still confused, emotionally unsettled, correcting the answer, "
            "or asking a concrete same-topic follow-up even with an empty stack, choose keep."
        )

    type_guidance = {
        "A": (
            "A-type node (background fact). "
            "pop when the patient clearly states or reveals the fact in the current turn. "
            "keep while the patient is still building context, hinting, or has not yet disclosed the fact."
        ),
        "B": (
            "B-type node (inquiry intent). "
            "pop when the patient clearly asks the question or explicitly advances the inquiry. "
            "keep while the patient is still providing context, hedging, or only partially approaching the question."
        ),
        "AB": (
            "AB-type node (fact + inquiry combined). "
            "pop only when the patient both reveals the relevant fact AND clearly poses the inquiry in the same turn. "
            "keep if only the fact is stated without the question, or vice versa."
        ),
    }.get(node_type, (
        "pop when the node's semantic content is clearly completed; keep otherwise."
    ))
    return f"""You are writing a per-node controller instruction for PatientLM.

At inference time the controller sees a <node_context> block before deciding keep / pop / terminate.
Write the node_context text for the node below. It must have exactly two labeled sections.

## Patient profile
- identity: {identity}
- style: {style_summary}
- system_prompt (excerpt):
{patient_system_prompt[:600].strip()}{"..." if len(patient_system_prompt) > 600 else ""}

## Interaction rules
{rules_lines}

## Current node  ({node_index_hint})
- type: {node_type}
- semantic_content: {semantic_content}

## Node type guidance
{type_guidance}

## Sequence context
{sequence_section}

## Task
Write the node_context in two labeled sections:

**Section 1 — Situation (2-3 sentences)**
Describe the patient's mental and emotional state at this specific node:
- What information or intent is the patient holding in mind right now?
- How does their interaction style (from interaction rules) shape how they will approach this node?
- Where does this node sit in the overall arc (early context-building, mid inquiry, final question, etc.)?
Do NOT describe future nodes. Do NOT repeat the generic action definitions.

**Section 2 — Decision rules**
For each action, describe the SPECIFIC OBSERVABLE SITUATION in the patient's current turn that triggers it.
Use "if [specific patient behavior observed in this turn] → action" framing. Do NOT write abstract conditions.

- keep (write 2 distinct if-clauses):
  1. If [the patient is still approaching / building context / hedging without completing the node] → keep
  2. If [the patient's turn is an interaction-management move: clarification request, pushback, confusion,
     frustration, or emotional reaction — shaped by this patient's specific interaction rules] → keep
- pop (write 1 if-clause):
  If [the patient's turn contains the specific observable signal that this node is fully completed,
  tied directly to the semantic content] → pop
- terminate:
  {terminate_note}
  Write as: "If [specific natural-ending condition] → terminate" or "terminate not applicable here."

Requirements:
- Every if-clause must name a concrete patient behavior, not a generic condition like "the node is complete".
- The pop clause must reference the node's actual semantic content (what exactly the patient says or does).
- The keep clauses must reflect THIS patient's interaction style from the interaction rules above.
- Preserve same-topic management turns: if the visible patient turn is C/D-style clarification, correction, pushback, confusion, frustration, or emotional repair, make keep win unless the same turn also clearly completes the current node.
- Do not make keep fire merely because the assistant answer could be more detailed; require a concrete continuation trigger from the patient profile or visible history.
- Keep / pop / terminate rules must be mutually consistent with the sequence context and the patient profile.
- Sections must be labeled exactly "Situation:" and "Decision rules:".
- Total length: 130-160 words.

## Output format
Return JSON only, no markdown fences:
{{"controller_prompt": "Situation:\\n<2-3 sentences>\\n\\nDecision rules:\\n- keep: if <...> → keep; if <...> → keep\\n- pop: if <...> → pop\\n- terminate: if <...> → terminate / terminate not applicable here"}}"""


def build_terminal_controller_prompt_prompt(
    nodes: list[dict[str, object]],
    summary: dict[str, object],
    patient_system_prompt: str,
) -> str:
    """
    Build the LLM prompt that generates record-level terminal controller context.

    This context is used only after all semantic nodes have been released and the
    stack is empty. It decides whether the patient should end the conversation or
    produce one more same-topic interaction-management turn.
    """
    identity = str(summary.get("identity", "")).strip()
    style_summary = str(summary.get("style_summary", "")).strip()
    interaction_rules: list = summary.get("interaction_rules", [])  # type: ignore[assignment]

    if isinstance(interaction_rules, list) and interaction_rules:
        rules_lines = "\n".join(
            f"- {r}" for r in interaction_rules if isinstance(r, str) and r.strip()
        )
    else:
        rules_lines = "- (none - patient communicates straightforwardly)"

    valid_nodes = [n for n in nodes if str(n.get("semantic_content", "")).strip()]
    last_node = valid_nodes[-1] if valid_nodes else {}
    last_node_type = str(last_node.get("type", "?")).strip()
    last_node_content = str(last_node.get("semantic_content", "")).strip()
    arc_lines = "\n".join(
        f"  {i+1}. [{n.get('type','?')}] {n.get('semantic_content','')}"
        for i, n in enumerate(valid_nodes[-4:])
    ) or "  (no semantic nodes available)"
    return f"""You are writing a terminal controller instruction for PatientLM.

At inference time this context is used ONLY after every semantic node has already been released and the stack is empty.
The controller must decide whether the patient naturally ends the conversation or produces one more same-topic interaction-management turn.

## Patient profile
- identity: {identity}
- style: {style_summary}
- system_prompt (excerpt):
{patient_system_prompt[:600].strip()}{"..." if len(patient_system_prompt) > 600 else ""}

## Interaction rules
{rules_lines}

## Released conversation arc
Last semantic nodes in order:
{arc_lines}

## Final released node
- type: {last_node_type}
- semantic_content: {last_node_content}

## Task
Write terminal_controller_prompt in two labeled sections:

**Section 1 - Situation (2-3 sentences)**
Describe the patient's state after all planned semantic units have been released. Explain whether this profile tends to end directly after a sufficiently addressed final goal or tends to continue with concrete same-topic management turns.

**Section 2 - Decision rules**
Use observable conditions from the visible history. Do NOT require an explicit "thank you" or "no further questions"; many natural conversations end immediately after the final answer.

- keep (write 2 if-clauses):
  1. If [the assistant's final response leaves a concrete gap that this patient's rules strongly predict they would challenge, clarify, or correct] -> keep
  2. If [the patient remains emotionally distressed, confused, or explicitly not accepting the answer in the recent history] -> keep
- terminate (write 1 if-clause):
  If [the final released goal appears sufficiently addressed OR the patient profile is direct/low-friction and no strong same-topic continuation trigger fires] -> terminate
- pop:
  pop is not applicable because the stack is empty.

Requirements:
- The keep clauses must be strong and concrete; do not choose keep just because the final answer could be better.
- The terminate clause must allow natural ending without explicit thanks.
- If the full generated PatientLM arc ends right after the assistant's final answer, make terminate the default unless a strong continuation trigger is visible.
- Keep this terminal prompt consistent with the final node controller prompt: the final node decides when the last semantic unit is released; this terminal prompt only decides keep vs terminate after the stack is empty.
- Sections must be labeled exactly "Situation:" and "Decision rules:".
- Total length: 110-150 words.

## Output format
Return JSON only, no markdown fences:
{{"terminal_controller_prompt": "Situation:\\n<2-3 sentences>\\n\\nDecision rules:\\n- keep: if <...> -> keep; if <...> -> keep\\n- terminate: if <...> -> terminate\\n- pop: not applicable because the stack is empty"}}"""


def build_controller_prompt_prompt(
    summary: dict[str, object],
    patient_system_prompt: str,
) -> str:
    """
    DEPRECATED — generates a single conversation-level controller prompt.
    Use build_node_controller_prompt_prompt per node instead.

    Kept for backward compatibility with existing generated data.
    """
    identity = str(summary.get("identity", "")).strip()
    specialty_context = str(summary.get("specialty_context", "")).strip()
    primary_goal = str(summary.get("primary_goal", "")).strip()
    secondary_goals = summary.get("secondary_goals", [])
    style_summary = str(summary.get("style_summary", "")).strip()
    interaction_rules: list = summary.get("interaction_rules", [])  # type: ignore[assignment]

    secondary_goal_lines = (
        "\n".join(
            f"- {goal}" for goal in secondary_goals
            if isinstance(goal, str) and goal.strip()
        )
        if isinstance(secondary_goals, list) and secondary_goals else "- none"
    )
    if isinstance(interaction_rules, list) and interaction_rules:
        rules_lines = "\n".join(
            f"- {r}" for r in interaction_rules if isinstance(r, str) and r.strip()
        )
    else:
        rules_lines = "- If the answer addresses your current question, respond straightforwardly without adding extra clarification or emotional reactions."

    return f"""You are writing a controller prompt for PatientLM.

The controller does NOT roleplay as the patient. Its only job is to decide the next action for the patient simulator.

## Patient Summary
- identity: {identity}
- specialty_context: {specialty_context}
- primary_goal: {primary_goal}
- secondary_goals:
{secondary_goal_lines}
- style_summary: {style_summary}

## Patient system_prompt
{patient_system_prompt}

## Embedded Interaction Rules
{rules_lines}

## Task
Write one controller prompt that will be used as the system prompt for ACTION mode.

Requirements:
1. Clearly state that the controller must choose among keep, pop, and terminate.
2. Explicitly define:
   - keep: the current patient turn does NOT yet sufficiently complete the top goal node, so the stack remains unchanged.
   - pop: the current patient turn DOES sufficiently complete the top goal node, so that node should be removed and the next remaining node becomes the new top goal node.
   - terminate: there are no remaining goal nodes and the conversation genuinely ends rather than continuing with clarification or follow-up.
3. State that the decision must be based on:
   - the original patient system_prompt,
   - the current dialogue context,
   - the remaining goal stack.
4. State that the first item of the stack is the current top goal node, and that stack items may include node type metadata such as A, B, or AB.
5. Explicitly define how node type affects pop:
   - A node: pop when the patient clearly states or reveals that fact in the current turn.
   - B node: pop only when the patient clearly asks, requests, or advances that inquiry/intent in the current turn.
   - AB node: pop only when the current turn clearly covers both the fact part and the inquiry/intent part.
6. Convert the embedded interaction rules into controller-facing guidance:
   emotional reactions, rapport, hesitation, clarification, resistance, or other interaction-management behavior should usually stay keep unless the top node is also clearly completed.
7. Add explicit boundary rules for state transitions:
   - if the top node is completed and later nodes remain, choose pop so control moves to the next semantic node.
   - if the patient is still refining, clarifying, narrowing, repeating, or correcting the same request, choose keep rather than pop.
   - if the stack is empty but the current turn still seeks clarification, correction, or continuation, choose keep rather than terminate.
   - choose terminate only when the stack is empty and the patient turn genuinely closes the conversation.
8. Emphasize that the controller should be conservative about pop:
   partial, vague, indirect, ambiguous, or off-target progress should stay keep.
9. The final controller prompt itself should not include examples, but you may use the following reference cases to understand the expected level of specificity when writing the rules:
   - Case A: top node is B; the patient directly asks the exact pending medical question in this turn -> pop.
   - Case B: top node is B; the patient is still asking for missing detail, narrower scope, or a more direct answer about the same question -> keep.
   - Case C: top node is AB; the patient states the factual situation but does not yet express the intended question or request -> keep.
   - Case D: top node is AB; the patient both states the relevant fact and clearly asks the intended question in the same turn -> pop.
   - Case E: the stack is empty; the patient says the conversation is done or has no further questions -> terminate.
   - Case F: the stack is empty; the patient says they are still confused, want clarification, or want to revisit the previous topic -> keep.
10. Do not output JSON schema instructions inside the prompt itself.
11. The controller prompt should be concise but explicit, suitable for direct use as a system prompt.

## Output Format
Return JSON only, with no markdown fences and no extra text:
{{"controller_prompt": "<controller system prompt>"}}"""


def render_controller_prompt_from_record(
    patient_system_prompt: str,
) -> str:
    """
    Render a deterministic controller prompt directly from an existing patient system prompt.
    """
    clean_system_prompt = patient_system_prompt.strip()
    return (
        "You are the controller for a patient simulation system.\n\n"
        "Your task is to choose the next action for the patient simulator from: "
        "keep, pop, or terminate.\n\n"
        "Original patient system prompt:\n"
        f"{clean_system_prompt}\n\n"
        "Decision basis:\n"
        "- Use the original patient system prompt, the current dialogue context, and the remaining goal stack.\n"
        "- Treat the first item in the stack as the current top goal node.\n"
        "- Stack items may include node type metadata such as A, B, or AB.\n\n"
        "Action definitions:\n"
        "- keep: the current patient turn does not yet sufficiently complete the top goal node, so the stack remains unchanged.\n"
        "- pop: the current patient turn sufficiently completes the top goal node, so the top node should be removed from the stack and the next remaining node becomes the new top goal node.\n"
        "- terminate: there are no remaining goal nodes, and the conversation should truly end rather than continue with follow-up or clarification.\n\n"
        "Rules:\n"
        "- Be conservative about pop.\n"
        "- After pop, continue with the next remaining semantic node instead of terminating early.\n"
        "- For an A node, choose pop when the patient clearly states or reveals that fact in the current turn.\n"
        "- For a B node, choose pop only when the patient clearly asks, requests, or advances that inquiry or intent in the current turn.\n"
        "- For an AB node, choose pop only when the current turn clearly covers both the fact part and the inquiry or intent part.\n"
        "- If the patient is still refining the same request, asking for missing detail, correcting scope, narrowing the question, or repeating the same intent more precisely, choose keep rather than pop.\n"
        "- If the current turn is mainly emotional, rapport-building, hesitant, clarifying, resistant, or other interaction-management behavior, choose keep unless the top goal node is also clearly completed.\n"
        "- If progress is partial, vague, indirect, ambiguous, or off-target, choose keep.\n"
        "- Choose pop only when the current turn clearly handles the top goal node according to its type.\n"
        "- If the remaining stack is empty but the patient is still asking for clarification, correction, or continuation, choose keep rather than terminate.\n"
        "- Choose terminate only when the remaining stack is empty and the patient turn genuinely closes the conversation.\n"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Prompt 3: generate a single node's semantic_content
# ─────────────────────────────────────────────────────────────────────────────

def build_node_prompt(
    system_prompt: str,
    previous_nodes: list[dict],
    current_message: str,
    current_codes: list[str],
) -> str:
    """
    Build the prompt for generating the semantic_content of one node.

    A message tagged with both A and B codes may produce two nodes.
    The LLM should output: {"nodes": [{"type": "A"|"B", "semantic_content": "..."}]}

    Args:
        system_prompt:   The already-generated patient profile.
        previous_nodes:  Nodes generated so far for this conversation.
        current_message: The raw patient message text.
        current_codes:   A/B codes assigned to this message.
    """
    a_codes = [c for c in current_codes if get_code_category(c) == "A"]
    b_codes = [c for c in current_codes if get_code_category(c) == "B"]

    both = bool(a_codes and b_codes)

    # Describe what types of nodes are expected
    if both:
        a_descs = ", ".join(f"{c} ({TAXONOMY_DESC.get(c, c)})" for c in a_codes)
        b_descs = ", ".join(f"{c} ({TAXONOMY_DESC.get(c, c)})" for c in b_codes)
        expected_desc = (
            f'- One **AB-type node** (combined): this message carries both background context '
            f'(A codes: {a_descs}) and a question intent (B codes: {b_descs}).\n'
            f'  Write ONE semantic unit that captures the newly revealed fact(s) AND the inquiry direction together.\n'
            f'  Keep it concise; do not simply concatenate two sentences.'
        )
    elif a_codes:
        a_descs = ", ".join(f"{c} ({TAXONOMY_DESC.get(c, c)})" for c in a_codes)
        expected_desc = (
            f'- One **A-type node** (new background fact): codes present — {a_descs}\n'
            f'  Compress the new factual information into a short semantic unit.\n'
            f'  Example style: preserve newly revealed facts such as timing, severity, triggers, body location, or test details.'
        )
    else:
        b_descs = ", ".join(f"{c} ({TAXONOMY_DESC.get(c, c)})" for c in b_codes)
        expected_desc = (
            f'- One **B-type node** (new question intent): codes present — {b_descs}\n'
            f'  Describe the patient\'s current inquiry direction.\n'
            f'  Example style: summarize one intent such as urgency assessment, result interpretation, treatment guidance, or next-step planning.'
        )

    # Format previously generated nodes as context
    if previous_nodes:
        prior_lines = "\n".join(
            f'  {i+1}. [turn {n.get("turn", "?")}][{n["type"]}] {n["semantic_content"]}'
            for i, n in enumerate(previous_nodes)
        )
        prior_section = f"Previously revealed nodes (do NOT repeat these facts):\n{prior_lines}"
    else:
        prior_section = "No nodes have been generated yet for this conversation."

    # Truncate message if too long
    msg_display = current_message.strip()
    if len(msg_display) > 600:
        msg_display = msg_display[:600] + "... [truncated]"

    if both:
        output_example = '{"nodes": [{"type": "AB", "semantic_content": "<combined fact and intent>"}]}'
    elif a_codes:
        output_example = '{"nodes": [{"type": "A", "semantic_content": "<compressed background fact>"}]}'
    else:
        output_example = '{"nodes": [{"type": "B", "semantic_content": "<inquiry intent direction>"}]}'

    return f"""You are generating semantic nodes for PatientLM, a patient simulation system.

## Patient Profile (system_prompt)
{system_prompt}

## {prior_section}

## Current Patient Message
"{msg_display}"

A/B codes for this message: {", ".join(f"{c} ({TAXONOMY_DESC.get(c, c)})" for c in current_codes)}

---

## Task

Extract exactly 1 node from the current message.

Strict rules:
- Generate nodes only for A/B signals. Ignore interaction-management and out-of-scope content.
- Avoid semantic duplication with previous nodes, even if the wording is different.
- Write semantic_content as a compressed semantic unit, not a verbatim quote.
- Keep each node focused: A nodes should contain 1 fact or 2 tightly related facts; B nodes should contain one intent direction; AB nodes should blend the key fact(s) and intent into a single unit.
- For A nodes, preserve concrete newly revealed facts from the message.
- For B nodes, summarize the inquiry direction at the intent level rather than copying the full wording of the question.
- For AB nodes, weave the new fact(s) and the inquiry intent into one coherent sentence; do not simply list them side by side.

{expected_desc}

---

## Output Format

Output ONLY the following JSON with no extra text, no markdown fences:

{output_example}"""
