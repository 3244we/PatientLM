# Cross-family patient model and controller

Reproduces the appendix "Cross-Family Patient Model and Controller":

- the PatientLM (Llama+Muse) row of the table "All simulator metrics after replacing the patient model and
  controller" (PPL 4.721 with the Llama tokenizer, FTD, ID, F1_end, Nat, RA, IA and DCS under the Qwen3.6-27B and
  Muse-Glimmer-30B judges);
- the table "Paired DCS differences: PatientLM (Llama+Muse) minus each comparator".

Llama-3.1-8B-Instruct replaces the Qwen3.5-9B patient model and Muse-Glimmer-30B (`meta-models/Muse-Glimmer-30B`)
replaces the Qwen3.6-27B controller. Everything else is the PatientLM pipeline: same training data and hyperparameters,
same evaluation scripts, the same GPT-5.4 assistant and the same 1,000 HealthBench cases.

## What differs from the Qwen PatientLM (read before comparing numbers)

- **Extra controller rules for Muse.** With the original controller prompt, Muse often chose `keep` to "wait for the
  patient to raise the pending item first", which the patient cannot do before the item is released. Two rules
  (`muse_controller_extra_rules.txt`, rules 7 and 8) are appended to the decision rules of the pending-item controller
  prompt for the reported run (`run_llama_muse_realtime.py --prompt-fix`, `controller_swap.py --variant fix`).
  The rest of the prompt and the terminal-item prompt are unchanged. The paper does not mention these rules.
- **Muse decoding.** Greedy, reasoning strength `low`, at most 1,024 new tokens. The final channel is passed to the
  original controller parser, or the raw output if no final channel was produced.
- **GPT-5.4 access.** The assistant is called through the OpenAI Responses API. If `OPENROUTER_API_KEY` is set, the
  client switches permanently to `openai/gpt-5.4` on OpenRouter once the OpenAI key runs out of credit
  (`--no-openrouter-fallback` disables this). In the reported run the switch happened during the simulation: 753
  dialogues were finished through OpenAI and 247 through OpenRouter (field `assistant_api` of each trajectory row).
- **Llama chat format.** The evaluation scripts build Qwen-format prompts. `llama31_compat.py` wraps the tokenizer of
  the Llama PatientLM, rewrites each prompt into the Llama-3.1 serialization used in training right before tokenization,
  and maps the decoded end-of-turn token back. PPL uses `PatientLMDatasetLlama31`, so the scored tokens equal the
  training targets.
- **Training hardware.** The paper's Llama model was trained on 4 GPUs with the same global batch size (32) and micro
  batch size (2) as the Qwen model, which was trained on 8 GPUs; the number of optimizer steps (246) is the same.
- **PPL** uses the Llama tokenizer and is comparable with UserLM-8B (same tokenizer) but not with the Qwen-based rows.

## Files

| File | Purpose |
|---|---|
| `config/patientlm_sft_llama31.yaml` | Training config; identical to `code/training/config/patientlm_sft_qwen35.yaml` except model, dataset class and experiment name |
| `patientlm_dataset_llama31.py` | `PatientLMDataset` with Llama-3.1 chat markers (same samples, truncation and loss mask) |
| `train_llama31_patientlm.sh` | Train (1 epoch), merge to `code/training/merged/patientlm_llama31`, validation PPL |
| `llama31_compat.py` | Runs the Qwen-format evaluation scripts on the Llama PatientLM |
| `controller_swap.py` | F1_end with the Muse controller: dump prompts, generate with Muse, replay through the original evaluation code |
| `muse_controller_extra_rules.txt` | Rules 7 and 8 appended to the pending-item controller prompt |
| `run_llama_muse_realtime.py` | HealthBench interactive simulation with Llama patient + Muse controller + GPT-5.4 |
| `run_cross_family_eval.sh` | All metrics with the Qwen3.6-27B judge (stages S1 to S5) |
| `run_muse_judges.sh` | IA and DCS with the Muse judge |
| `summarize_cross_family.py` | Prints the PatientLM (Llama+Muse) row of the cross-family table |
| `paired_dcs_differences.py` | Paired DCS differences with bootstrap intervals |

## Inputs produced by earlier release commands

- HealthChat-derived inputs from `bash code/tools/rebuild_healthchat_data.sh`: `data/training/patientlm/{train,val}.parquet`,
  `data/evaluation/sample_test.jsonl`, `data/evaluation/userlm_style_prompts_test.jsonl`. The rebuilt disclosure items
  are regenerated, so the numbers will differ slightly from the paper.
- Provided: `data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl`, `intent_adherence_nq.jsonl`,
  `role_adherence_commonsenseqa.jsonl`.
- The Muse helpers `judge_dcs_muse.py` and `judge_ia_muse.py` of the judge-robustness
  experiment (set `MUSE_JUDGE_DIR` if they are not in `code/experiments/judge_robustness`).
- For the paired differences: per-case DCS of the comparators (PatientLM, Qwen3.6-27B, GPT-5.4, UserLM-9B, UserLM-8B)
  under the Qwen judge (main simulator table, `judge_final_dialogue_success.py --node-policy pop-only`) and under the
  Muse judge (judge-robustness experiment).

Download the models first (`meta-llama/Llama-3.1-8B-Instruct`, `meta-models/Muse-Glimmer-30B`, `Qwen/Qwen3.6-27B`,
`meta-llama/Llama-3.2-3B`, `pangram/editlens_Llama-3.2-3B`); several loaders use local files only.

## Commands

Run from the repository root.

```bash
# 1. Train the Llama-3.1-8B PatientLM (8 GPUs by default; set CUDA_VISIBLE_DEVICES for fewer)
bash code/experiments/cross_family/train_llama31_patientlm.sh

# 2. All metrics with the Qwen3.6-27B judge (GPUs; GPT-5.4 API calls in S3)
export OPENAI_API_KEY=YOUR_KEY
export OPENROUTER_API_KEY=YOUR_KEY   # optional fallback, see above
GPUS="0 1 2 3" BUDGET_USD=45 bash code/experiments/cross_family/run_cross_family_eval.sh

# 3. IA and DCS with the Muse judge
GPUS="0 1 2 3" bash code/experiments/cross_family/run_muse_judges.sh

# 4. Table row and paired differences (CPU)
python code/experiments/cross_family/summarize_cross_family.py --root results/cross_family
python code/experiments/cross_family/paired_dcs_differences.py \
  --target-qwen results/cross_family/dcs_sim/dcs/final_success.jsonl \
  --target-muse results/cross_family/dcs_sim/dcs_muse/final_success.jsonl \
  --comparator "PatientLM (Qwen)=<qwen-judge dcs>,<muse-judge dcs>" \
  --comparator "Qwen3.6-27B=<qwen-judge dcs>,<muse-judge dcs>" \
  --comparator "GPT-5.4=<qwen-judge dcs>,<muse-judge dcs>" \
  --comparator "UserLM-9B=<qwen-judge dcs>,<muse-judge dcs>" \
  --comparator "UserLM-8B=<qwen-judge dcs>,<muse-judge dcs>"
```

Stages of `run_cross_family_eval.sh`:

| Stage | Work | Metric |
|---|---|---|
| S1 | Muse answers every F1_end controller prompt of the 1,000 held-out HealthChat cases; replay through `run_patientlm_controller_eval.py` | F1_end |
| S2 | Llama first turns, user turns, PPL, IA and RA generations; EditLens on the first turns | PPL, Nat (and inputs for FTD, ID, IA, RA) |
| S3 | Interactive HealthBench simulation, 15 patient turns, GPT-5.4 with 2,048 output tokens | DCS trajectories |
| S4 | Qwen3.6-27B DCS judge (pop-only, 2,616 items) and IA judge | DCS, IA (Qwen) |
| S5 | `summarize_userlm_base_eval.py`, `eval_intent_decomposition.py`, `summarize_role_adherence.py` | FTD, F1_end, ID, RA |

The paper's run used 96 GB GPUs: training took about 3.7 hours on 4 GPUs; the simulation (S3) ran three workers, one
GPU each, holding the Llama patient and Muse, 12 threads each; GPT-5.4 cost about $29.
`MUSE_PY` and `PY` can point to different environments if Muse needs a newer Transformers than the other scripts.

## Outputs

- `results/cross_family/train/val_ppl.tsv`: validation patient-token PPL on the HealthChat validation split.
- `results/cross_family/offline/*.summary.json`, `ppl_patientlm_llama31_1000.json`, `ia_muse/summary.json` and
  `results/cross_family/controller_swap/replay_fix/endf1_summary.json`: offline metrics.
- `results/cross_family/dcs_sim/full_sim.jsonl`, `dcs/` and `dcs_muse/`: trajectories and per-case DCS.
- `summarize_cross_family.py` prints the table row; `paired_dcs_differences.py` prints the paired-difference table
  (10,000 bootstrap resamples over cases).
