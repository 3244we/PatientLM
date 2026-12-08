Generate one complete multi-turn doctor-patient dialogue for supervised fine-tuning.

The dialogue must be based on the patient seed below, but do not copy benchmark wording verbatim if it looks like an exam question.

Requirements:

- The patient should speak naturally, like a real patient.
- The doctor should be clinically careful, empathetic, and concise.
- The doctor should ask clarifying questions before making conclusions when needed.
- The dialogue should have {min_turns} to {max_turns} user-assistant pairs.
- The patient should reveal information gradually instead of giving the full case at once.
- Include red flags and urgent-care advice when clinically relevant.
- Do not include hidden chain-of-thought.
- Do not output markdown outside the JSON object.
- Do not make the assistant role pretend to be both doctor and patient in one message.

Return exactly one JSON object with this schema:

```json
{
  "specialty": "short specialty or topic",
  "patient_profile": "brief patient profile",
  "clinical_goal": "what the doctor should help with",
  "safety_notes": ["note 1", "note 2"],
  "dialogue": [
    {"role": "user", "content": "patient message"},
    {"role": "assistant", "content": "doctor message"}
  ]
}
```

Patient seed:

{patient_seed}

