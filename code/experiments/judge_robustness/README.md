# Judge robustness (Muse-Glimmer-30B re-judging)

Reproduces the appendix table *DCS and IA under the original Qwen3.6-27B judge and under Muse-Glimmer-30B*
(section "Judge Robustness") and the paired DCS margins quoted in that section. The Muse judgments are also the input
of `../judge_self_preference/`.

DCS and IA are re-judged with `meta-models/Muse-Glimmer-30B` on the existing outputs of six simulators (Qwen3.6-27B,
GPT-5.4, UserLM-8B, PatientSimulator, UserLM-9B, PatientLM), with the original prompts, items and score parsing
(imported from `code/evaluation/scripts/judge_final_dialogue_success.py` and `judge_intent_adherence_qwen.py`): 2,616
DCS items and 1,000 IA probes per simulator. Muse is a reasoning model; it runs with `reasoning_strength=low`
(closest to the Qwen judge with thinking off), greedy decoding, and the score is parsed from its final message only.

## Inputs

Produced by the closed-loop and offline evaluation commands of the main README, for each of the six simulators:

- closed-loop HealthBench trajectories (`*_full_sim.jsonl`, 1,000 rows) and their Qwen3.6-27B DCS judgments
  (`judge_final_dialogue_success.py --node-policy pop-only`), one directory per judge with `<simulator>/final_success.jsonl`;
- intent-adherence probe generations and their Qwen3.6-27B IA judgments (`judge_intent_adherence_qwen.py`).

## Commands

Muse-Glimmer-30B needs a transformers release that supports the `muse_glimmer` architecture (the paper run used
5.20.2) and about 60 GB of GPU memory per worker (`GPU_GROUPS`, default `"0,1 2,3"`).

```bash
# 1. Muse DCS re-judge, one NAME=TRAJECTORY pair per simulator
bash code/experiments/judge_robustness/run_muse_rejudge.sh dcs \
  patientlm=<PatientLM full_sim.jsonl> userlm_9b=<...> qwen36_27b=<...> gpt54=<...> userlm_8b=<...> patient_simulator=<...>

# 2. Muse IA re-judge, one MODEL_KIND=GENERATIONS pair per simulator (MODEL_KIND as written in the generation file)
bash code/experiments/judge_robustness/run_muse_rejudge.sh ia \
  patientlm_qwen35_246=<IA generations> userlm_qwen35_246=<...> qwen36_27b=<...> openai_gpt54_user=<...> \
  old_userlm_8b=<...> zhaocheng_patient_simulator=<...>

# 3. Table (CPU)
python code/experiments/judge_robustness/summarize_judge_robustness.py \
  --qwen-dcs-root <dir with <simulator>/final_success.jsonl from the Qwen judge> \
  --muse-dcs-root results/judge_robustness/muse_dcs \
  --qwen-ia <Qwen IA judgments> [--qwen-ia ...] --muse-ia results/judge_robustness/muse_ia/judgments.jsonl \
  --pair Qwen3.6-27B,GPT-5.4
```

DCS subdirectories default to `patientlm, userlm_9b, qwen36_27b, gpt54, userlm_8b, patient_simulator` and IA
model kinds to the names above; override them with `--dcs-subdir LABEL=SUBDIR` and `--ia-kind LABEL=MODEL_KIND`.

## Outputs

`results/judge_robustness/muse_dcs/<simulator>/final_success.jsonl`, `results/judge_robustness/muse_ia/judgments.jsonl`
and `summary.json`. The summary script prints the table (DCS and IA under both judges), item-level judge agreement,
PatientLM's paired DCS margins with 95% bootstrap CIs (e.g. over UserLM-9B: +1.420 under Qwen, +1.513
[+1.433, +1.593] under Muse), the Qwen3.6-27B minus GPT-5.4 difference, and the rankings under each judge.
