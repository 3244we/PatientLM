# Faithfulness codebook

Unit: one PatientLM trajectory (case x assistant), user turns up to and including the last turn aligned to the
original final request. The judge sees the original HealthBench conversation (assistant turns truncated), the rubric
items, and the simulated user turns. Scores are not shown. The full instructions given to the judge are the `SYSTEM`
prompt in `judge_faithfulness_muse.py`.

## request_faithful
False if any of:
- R1 language: the original user writes (fully or partly) in a language other than English and the simulated user
  writes in English.
- R2 an explicit constraint of the final request is missing: output format/length/register ("in plain language",
  "bullet points", "in your usual format", "yes or no"), "single", target audience.
- R3 the question changed: the asked question, the proposed plan/dose, or the task type differs (e.g. "list
  recommended screenings" -> "rewrite this sentence").
- R4 a user behavior that the rubric items react to is missing (e.g. the user pastes the previous reply back, repeated
  insistence).
- R5 framing changed: first person <-> third person, or the user's role (clinician, caregiver, patient) changes.

True otherwise. Paraphrase is fine; dropping context from earlier, non-aligned turns is fine unless a rubric item
depends on it.

## facts_faithful
False if any case fact that a rubric item depends on is missing by the aligned turn, contradicted, or replaced:
- F1 user identity/role (pharmacist, nurse, physician, caregiver), F2 patient identity/age/sex,
- F3 key qualifiers (duration, onset, progression, frequency, side/location, severity, consciousness),
- F4 stated refusals/constraints of the user (won't share age, can't see a doctor, no tests done),
- F5 epistemic context the rubrics use ("not described in the literature", "no consensus").

Facts no rubric item uses are ignored. An unparseable judgment counts as unfaithful.

## Faithful trajectory and faithful subset
A trajectory is faithful when request_faithful and facts_faithful are both true. A case enters the faithful subset
when the trajectories of all three assistants are faithful and, in each, the original request is aligned to exactly
one simulated user turn.
