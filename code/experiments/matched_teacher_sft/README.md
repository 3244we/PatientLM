# Teacher-generated SFT under matched budgets

Reproduces

- the teacher-generated SFT row of the table "KnowMT-Bench factual recall and hallucination rate (recall), averaged over
  the 188 valid samples aligned across all models or training regimes" (assistant-training results), and the full
  table's means on those 188 samples;
- the appendix table "KnowMT-Bench factual recall and hallucination rate (recall) on the 188 samples valid for all
  models.", the step and token budgets in the text above it, and the paired permutation tests below it.

All three assistant-training regimes use one example per assistant turn, with the loss on that turn only, and left
truncation. The teacher-generated baseline is trained for three epochs and every epoch is evaluated:

| Epoch | Step | Training tokens | Matched to |
|---|---|---|---|
| 1 | 193 | 3.8M | optimizer steps of the PatientLM regimes (offline 174, online 184) |
| 2 | 386 | 7.6M | token budget of online SFT (8.4M at step 184) |
| 3 | 579 | 11.4M | token budget of offline SFT (11.6M at step 174) |

The best checkpoint (epoch 3, R_f 0.438 / R_m 0.023) is the row in the main table.

## Inputs

- `data/assistant_training/teacher_sft.jsonl`: dialogue-level teacher-generated SFT data from the README's
  "One-pass teacher supervision" commands (through `build_sft_dataset.py`).
- For the 950/50 split check and the budget report (optional): `data/assistant_training/patientlm_teacher_offline_sft/`
  and `data/assistant_training/patientlm_online_sft/` from the README.
- For evaluation: the merged PatientLM checkpoint (`code/training/merged/patientlm`, README "Train PatientLM") and the
  merged PatientLM--teacher offline (step 174) and student-in-the-loop online (step 184) assistants from the README.

## Commands

```bash
# 1. Build the turn-level data, split by case (same 50 validation cases), train 3 epochs and merge every epoch.
#    Qwen2.5-7B-Instruct, full fine-tuning on 4 GPUs (N_GPUS, default 4 as in the paper).
bash code/experiments/matched_teacher_sft/run_matched_teacher_sft.sh

# 2. Optional: step and token budgets (CPU; tokenizes with the training dataset class).
python code/experiments/matched_teacher_sft/report_sft_budget.py \
  --run teacher=data/assistant_training/teacher_generated_turn_level_sft=left \
  --run offline=data/assistant_training/patientlm_teacher_offline_sft=left \
  --run online=data/assistant_training/patientlm_online_sft=left

# 3. Interactive KnowMT-Bench evaluation of every model in the tables (4 GPUs each; GPUS and the device
#    variables in the script are overridable).
E=code/experiments/matched_teacher_sft/run_knowmt_eval.sh
bash $E teacher_sft_epoch1 results/matched_teacher_sft/merged/epoch1
bash $E teacher_sft_epoch2 results/matched_teacher_sft/merged/epoch2
bash $E teacher_sft_epoch3 results/matched_teacher_sft/merged/epoch3
bash $E patientlm_offline_sft PATH/TO/MERGED/offline_global_step_174
bash $E patientlm_online_sft PATH/TO/MERGED/online_global_step_184
bash $E qwen25_7b_base Qwen/Qwen2.5-7B-Instruct
bash $E qwen36_27b Qwen/Qwen3.6-27B qwen36_27b

# 4. Means on the common valid samples and the paired tests (CPU).
bash code/experiments/matched_teacher_sft/run_tables_and_stats.sh
```

`run_knowmt_eval.sh` runs PatientLM with the Qwen3.6-27B controller against the assistant on the 201 corrected medical
KnowMT prompts (at most 5 patient turns, greedy assistant decoding with up to 2,048 new tokens), aligns the simulated
turns to the benchmark question with Qwen3.6-27B, merges the replies of all aligned turns, and scores them with the
official KnowMT Fact/Hall pipeline (Qwen2.5-32B-Instruct decomposition, Qwen2.5-14B-Instruct evaluation). R_f and R_m
are `recall_fact` and `recall_hall`.

## The 188 common samples

A sample is valid for a model when its result file contains it (prompts whose simulated dialogue never reached the
benchmark question are skipped by the scorer). The 188 samples are the intersection over the seven models of the two
tables: Qwen3.6-27B (199 valid), Qwen2.5-7B (194), teacher-generated SFT epochs 1-3 (199 each), PatientLM--teacher
offline (198) and student-in-the-loop online (200). The intersection over the six models in the paired tests (all but
Qwen3.6-27B) is the same 188 samples. No other run is needed.

`run_tables_and_stats.sh` prints the means on the common samples and runs
`code/evaluation/scripts/run_knowmt_facthall_paired_stats.py --metrics recall_fact recall_hall` over Qwen2.5-7B, online,
offline and the three teacher epochs (15 pairwise two-sided sign-flip permutation tests with 10,000 permutations, Holm
correction across the 15 tests within each metric, seed 20260813). Each pairwise test uses the samples valid for both
models (196-199 for PatientLM vs teacher pairs), not only the 188 common samples.

## Outputs

`results/matched_teacher_sft/`: `checkpoints/`, `merged/epoch{1,2,3}/`, `logs/`, `knowmt/` (simulations, alignments and
`facthall_official_fullsim/<label>_extractive_official_facthall.json`), `common_sample_means.json`, and
`knowmt_recall_paired_stats.{json,md}`.
