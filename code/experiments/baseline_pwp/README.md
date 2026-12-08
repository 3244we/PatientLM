# PatientsWithPersonality (PWP) baseline

Reproduces the **PWP** row of the simulator results table (Table 1: PPL, FTD, ID, F1-end, Nat, RA, IA and DCS) and
the PWP column of the appendix table *Mean item-level coverage score by disclosure-item type over the 2,616
HealthBench items* (section "Medical Simulator Baselines"; computed with `../paper_tables/item_type_dcs.py`).

PWP (Schlager et al., 2026) runs with its official code and prompts, unmodified. `fetch_pwp.sh` clones
https://github.com/mo374z/PatientsWithPersonality (MIT License) at commit `b24ee15` into `third_party/` (not
redistributed here). Set `PWP_DIR` to use a checkout elsewhere.

## Setup

- Cases: built from each source conversation with PWP's own prompts (`EXTRACTION_PROMPT` for the case fields,
  `AGE_PROMPT` when no age is stated, the anchored HEXACO personality-reconstruction prompt for the per-case
  persona), extractor `Qwen/Qwen3.5-27B`, temperature 0. The user side of the conversation is the patient. If no chief
  complaint is found, the user's first message (for the IA/RA probes, the probe question) is used.
- Conversational model: `Qwen/Qwen3.5-9B` (the base model of UserLM-9B and PatientLM), temperature 0.7, top-p 0.8,
  top-k 20, thinking off. Meta-model: `mistralai/Ministral-3-14B-Instruct-2512-BF16`, temperature 0.05 (PWP's
  configuration). PWP parameters: CEFR level B, `register=written` (text chat), answer-form beta 0.45.
- Protocol (same as the other simulators): GPT-5.4 assistant, at most 15 patient turns, 96 new tokens per turn, up to
  8 attempts per turn (3-45 words, no repeat, no ending on turn 0, fallback to the last candidate), loop stop at
  similarity >= 0.85. Two adaptations: turn 0 answers the opener "Hello, how can I help you today?", and the
  `<END_CONVERSATION>` instruction of the prompted baselines is appended to the patient system prompt.
- `pwp_local_llm.py` points PWP's OpenAI-protocol client at the local servers (`../common/hf_openai_server.py`); it
  only adds default sampling settings, a longer HTTP timeout, and a fallback parser used only when PWP's own JSON
  parser fails (it strips `//` comments that Ministral sometimes writes inside JSON, or adds missing outer braces).
- DCS judge: `Qwen/Qwen3.6-27B`, pop-only items (2,616 items on 1,000 cases).
- Offline metrics, with the same summarizers as the other rows: HealthChat replay with teacher forcing (first turns ->
  FTD, ID, Nat; termination decisions -> F1-end; reference user turns scored with Qwen3.5-9B under PWP's per-turn
  prompt -> PPL), IA and RA probes (one sampled turn each; IA judged by Qwen3.6-27B).

GPU lists are set with environment variables (see the header of `run_pwp.sh`). By default each GPU in `CONV_GPUS`
holds one Qwen3.5-9B and one Ministral-3-14B server (about 46 GB), and each GPU in `EXTRACT_GPUS`/`JUDGE_GPUS` one 27B
model (about 55 GB); use comma-separated groups (e.g. `EXTRACT_GPUS="0,1 2,3"`) on smaller GPUs.

## Inputs

- `data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl`, `data/evaluation/intent_adherence_nq.jsonl`,
  `data/evaluation/role_adherence_commonsenseqa.jsonl` (in the repository).
- `data/evaluation/sample_test.jsonl` and `data/evaluation/userlm_style_prompts_test.jsonl`, written by
  `bash code/tools/rebuild_healthchat_data.sh`.
- `OPENAI_API_KEY` in the environment (GPT-5.4 assistant; the paper run cost about $60).

## Commands

PWP's client code needs its own environment (Python 3.12; see the PWP README, e.g. `uv sync` in the checkout); pass
its interpreter as `PWP_PY`. The model servers and judges run in the evaluation environment (`SERVE_PY`, `HF_PY`).

```bash
bash code/experiments/baseline_pwp/fetch_pwp.sh
PWP_PY=code/experiments/baseline_pwp/third_party/PatientsWithPersonality/.venv/bin/python \
  bash code/experiments/baseline_pwp/run_pwp.sh extract sim dcs offline
```

`LIMIT=20` runs a pilot on the first 20 rows of every set. Every stage is resumable: re-running `extract` retries
cases whose extraction failed, re-running `sim` runs only the missing dialogues and replays, and `dcs` judges only
dialogues not judged yet. Run `dcs offline` again after a re-run of `sim`.

## Outputs

- `results/baseline_pwp/dcs/final_success.summary.json`: `final_success_mean` is the DCS (paper: 2.148).
- `results/baseline_pwp/offline/table_offline.md`: PPL, FTD, ID, F1-end, Nat, RA, IA
  (paper: 8.355, 0.134, 0.262, 0.144, 0.429, 0.556, 0.761).

In the paper run, case extraction failed for 5 of the 1,000 HealthChat conversations (unparseable age estimate), so
the HealthChat-based offline metrics cover 995 conversations. The structured intents in the rebuilt HealthChat files
are re-generated, so ID can differ slightly from the paper. PWP draws some per-case randomness (leisure-field masks,
tangent topic) from the global `random` module; it is seeded per case, but concurrent cases interleave, so runs are
not bit-identical.

## Files

| File | Purpose |
|---|---|
| `build_pwp_cases.py` | PWP cases + HEXACO levels from the source conversations |
| `pwp_local_llm.py` | PWP LLM backend for the local servers |
| `run_pwp_full_sim.py` | PWP x GPT-5.4 dialogues (`PWPPatient`: PWP plus the end instruction and per-turn retries) |
| `run_pwp_offline.py`, `score_pwp_ppl.py` | offline replays/probes and PPL |
| `run_pwp.sh` | stage runner |
| `../common/hf_openai_server.py`, `../common/local_servers.sh`, `../common/summarize_offline_metrics.py` | shared with the PatientSim baseline |
