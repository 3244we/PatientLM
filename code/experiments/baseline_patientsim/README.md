# PatientSim baseline

Reproduces the **PatientSim** row of the simulator results table (Table 1: PPL, FTD, ID, F1-end, Nat, RA, IA and
DCS) and the PatientSim column of the appendix table *Mean item-level coverage score by disclosure-item type over the
2,616 HealthBench items* (section "Medical Simulator Baselines").

PatientSim (Kyung et al., 2025) runs with its official code and prompts. `fetch_patientsim.sh` clones
https://github.com/dek924/PatientSim at commit `9c262e6` into `third_party/` (not redistributed here; the repository
has no license file at that commit, so refer to the upstream repository for its terms). Set `PATIENTSIM_DIR` to use a
checkout elsewhere.

## Setup

- Patient model: `meta-llama/Llama-3.3-70B-Instruct` (PatientSim's strongest open backbone), temperature 0.7, top-p
  0.9, served with `../common/hf_openai_server.py` (bf16, about 140 GB of GPU memory per worker).
- Persona: the neutral PatientSim persona for every case: plain personality, CEFR level B, high recall, normal
  dazedness. It is passed to PatientSim's `PatientAgent` explicitly (`--cefr B --personality plain --recall high
  --dazed normal`, the defaults), so persona fields stored in the profile are not used.
- Profiles: extracted from each source conversation with PatientSim's `key_extraction` prompt (verbatim, conversation
  in place of the EHR) plus a structured-field prompt in the same style, then PatientSim's `key_modification` step;
  extractor `Qwen/Qwen3.5-27B`, thinking off, temperature 0. If no chief complaint is found, the user's first message
  is used. CEFR example words are sampled per case from PatientSim's shipped word lists.
- Protocol (same as the other simulators): GPT-5.4 assistant, at most 15 patient turns, 96 new tokens per turn, up
  to 8 attempts per turn (3-45 words, no repeat, no ending on turn 0), loop stop at similarity >= 0.85. PatientSim's
  greeting "Hello, how can I help you?" opens the dialogue, the `<END_CONVERSATION>` instruction of the prompted
  baselines is appended to its system prompt, and PatientSim's emergency-department framing is kept.
- DCS judge: `Qwen/Qwen3.6-27B`, pop-only items (2,616 items on 1,000 cases).
- Offline metrics: same procedure as the PWP baseline; PPL is computed with PatientSim's own model and tokenizer
  (Llama-3.3-70B), so it is not token-comparable with the Qwen rows.

GPU lists are set with environment variables (see the header of each script). Qwen3.5-27B and Qwen3.6-27B need about
55 GB per server; a comma-separated group (e.g. `LLAMA_GPUS="0,1,2 3,4,5"`) spreads one server over several GPUs.
The servers abort if a model would be offloaded to CPU.

## Inputs

- `data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl` (in the repository).
- `data/evaluation/sample_test.jsonl` and `data/evaluation/userlm_style_prompts_test.jsonl`, written by
  `bash code/tools/rebuild_healthchat_data.sh` (offline metrics only).
- `data/evaluation/intent_adherence_nq.jsonl`, `data/evaluation/role_adherence_commonsenseqa.jsonl` (in the repository).
- `OPENAI_API_KEY` in the environment (GPT-5.4 assistant; the paper run cost about $40).

## Commands

Install PatientSim's client dependencies in the evaluation environment (`pip install python-dotenv google-genai
jsonlines hydra-core`), then, from the repository root:

```bash
bash code/experiments/baseline_patientsim/fetch_patientsim.sh

# Closed loop: profiles -> dialogues with GPT-5.4 -> DCS
bash code/experiments/baseline_patientsim/run_patientsim.sh extract sim dcs
# Offline metrics: profiles for HealthChat / IA / RA -> replays and probes -> seven metrics
bash code/experiments/baseline_patientsim/run_patientsim_offline.sh extract sim offline
```

`LIMIT=20` runs a pilot on the first 20 rows. Every stage is resumable; re-running a stage retries failed cases.

The item-type table is computed from DCS judgments (`final_success.jsonl`) of the simulators it compares:

```bash
python code/experiments/paper_tables/item_type_dcs.py \
  --dcs PatientSim=results/baseline_patientsim/dcs/final_success.jsonl \
  --dcs PWP=results/baseline_pwp/dcs/final_success.jsonl \
  --dcs GPT-5.4=<GPT-5.4 DCS final_success.jsonl> --dcs UserLM-9B=<...> --dcs PatientLM=<...>
```

The GPT-5.4, UserLM-9B and PatientLM judgments come from the closed-loop DCS commands of the main README
(`judge_final_dialogue_success.py --node-policy pop-only`).

## Outputs

- `results/baseline_patientsim/dcs/final_success.summary.json`: `final_success_mean` is the DCS (paper: 1.598).
- `results/baseline_patientsim/offline/table_offline.md`: PPL, FTD, ID, F1-end, Nat, RA, IA
  (paper: 17.891, 0.121, 0.141, 0.071, 0.711, 0.874, 0.449).

The structured intents in the rebuilt HealthChat files are re-generated, so ID can differ slightly from the paper.

## Files

| File | Purpose |
|---|---|
| `build_patientsim_profiles.py`, `merge_profiles.py`, `augment_profiles.py` | HealthBench profiles (key_extraction + structured fields, merge shards, key_modification) |
| `run_patientsim_full_sim.py` | PatientSim x GPT-5.4 dialogues |
| `build_offline_profiles.py`, `run_patientsim_offline.py`, `score_patientsim_ppl.py` | offline profiles, replays/probes, PPL |
| `run_patientsim.sh`, `run_patientsim_offline.sh` | stage runners |
| `../common/hf_openai_server.py`, `../common/local_servers.sh`, `../common/summarize_offline_metrics.py` | shared with the PWP baseline |
