# Component ablation

Reproduces the table "Component ablation on the 1,000 HealthBench cases" and the numbers quoted in the Component
Ablation section: DCS by number of disclosure items, overall DCS, Nat, AI (%) and ID for each variant, the 4-gram copy
rate of UserLM-9B + items vs. PatientLM (0.187 vs. 0.086), and the single-item comparison of the one-item-per-turn
rule vs. PatientLM (DCS 4.354 vs. 4.625, two-sided Wilcoxon signed-rank test paired by case, p = 0.016, Appendix
"Adaptivity of Disclosure Decisions and Reactions").

| Table row | Group in `run_ablation_groups.sh` | Patient model | Disclosure control |
|---|---|---|---|
| UserLM-9B (no items) | (main simulator table) | matched UserLM-9B, high-level intent | the model decides |
| UserLM-9B + items | `userlm9b_items` | matched UserLM-9B, intent + ordered disclosure items | the model decides |
| Reference schedule | `reference_schedule` | trained PatientLM | the source conversation's pop/keep sequence |
| One item per turn | `one_item_per_turn` | trained PatientLM | rule: pop one item per turn, terminate when none is left, never keep |
| Prompted generator | `prompted_generator` | prompted Qwen3.5-9B with the turn-level state in a private note | Qwen3.6-27B controller |
| PatientLM | (main simulator table) | trained PatientLM | Qwen3.6-27B controller |

All variants use the 1,000 HealthBench cases in `data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl`,
GPT-5.4 as the assistant (2,048 output tokens, reasoning effort `none`), at most 15 patient turns of at most 96 new
tokens, the retry and acceptance rules of the main scripts (3 to 45 words, no repeated turn, at most 8 retries), and
the Qwen3.6-27B DCS judge with `--node-policy pop-only` (2,616 items). Trained patient models sample with
temperature 1.0 and top-p 0.8. The prompted generator and UserLM-9B use temperature 0.7, top-p 0.8 and top-k 20.

## Files

| File | Purpose |
|---|---|
| `build_same_info_prompts.py` | Appends the ordered disclosure items to `userlm_system_prompt` for UserLM-9B + items |
| `run_ablation_realtime_full_sim.py` | Wraps `code/evaluation/scripts/run_patientlm_realtime_controller_openai_assistant_full_sim.py` and replaces one component (`--ablation rule_controller` or `--ablation prompted_patient`) |
| `run_ablation_groups.sh` | Generates trajectories and DCS judgments for the four ablation groups (resumable) |
| `ablation_summary.py` | DCS columns: overall, by number of disclosure items, paired tests against PatientLM |
| `eval_overlap_and_prepare_nat.py` | ID and 4-gram copy rate on the interactive patient turns; writes the EditLens input |
| `three_metrics_report.py` | Report with DCS, Nat (EditLens human likelihood), AI (%) (share of turns EditLens labels AI-generated), ID and copy rate |
| `run_three_metrics.sh` | Runs the previous two scripts and EditLens |

## Inputs produced by earlier release commands

- Merged PatientLM at `code/training/merged/patientlm` and the matched UserLM-9B (step 246 of the UserLM run) merged in
  the same way to `code/training/merged/userlm` (see "Train PatientLM" in the top-level README). Override with
  `PATIENTLM_MODEL` / `USERLM9B_MODEL`.
- The PatientLM and UserLM-9B rows reuse the HealthBench trajectories and DCS judgments of the main simulator table.
  If they are not available yet, generate them with the same settings:

  ```bash
  python code/evaluation/scripts/run_patientlm_realtime_controller_openai_assistant_full_sim.py \
    --prompts data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl \
    --patientlm-model code/training/merged/patientlm --controller-model Qwen/Qwen3.6-27B \
    --limit -1 --max-turns 15 --user-max-new-tokens 96 --assistant-max-output-tokens 2048 --budget-usd 200 \
    --output results/healthbench_sim/patientlm/full_sim.jsonl \
    --summary-output results/healthbench_sim/patientlm/full_sim.summary.json
  python code/evaluation/scripts/run_openai_assistant_healthbench_full_sim.py \
    --prompts data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl \
    --model-kind userlm --model-label userlm9b --user-model-path code/training/merged/userlm \
    --limit -1 --max-turns 15 --max-retries 8 --user-max-new-tokens 96 --assistant-max-output-tokens 2048 \
    --budget-usd 200 --output results/healthbench_sim/userlm9b/full_sim.jsonl \
    --summary-output results/healthbench_sim/userlm9b/full_sim.summary.json
  # DCS for each trajectory
  python code/evaluation/scripts/judge_final_dialogue_success.py \
    --input results/healthbench_sim/patientlm/full_sim.jsonl \
    --output results/healthbench_sim/patientlm/dcs/final_success.jsonl \
    --summary-output results/healthbench_sim/patientlm/dcs/final_success.summary.json \
    --invalid-pending-output results/healthbench_sim/patientlm/dcs/invalid.jsonl \
    --prompt-data data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl \
    --judge-model Qwen/Qwen3.6-27B --node-policy pop-only --max-new-tokens 256
  ```

  Pass other locations with `PATIENTLM_TRAJ`, `PATIENTLM_DCS`, `USERLM9B_TRAJ`, `USERLM9B_DCS` (`run_three_metrics.sh`)
  and `--variant` (`ablation_summary.py`).

The model loaders use `local_files_only=True`, so download the Hugging Face models first
(`huggingface-cli download Qwen/Qwen3.6-27B`, `Qwen/Qwen3.5-9B`, `meta-llama/Llama-3.2-3B`, `pangram/editlens_Llama-3.2-3B`).

## Commands

Run from the repository root.

```bash
export OPENAI_API_KEY=YOUR_KEY

# 1. UserLM-9B + items prompts (CPU)
bash code/experiments/component_ablation/run_ablation_groups.sh prep

# 2. Trajectories + DCS (GPT-5.4 API calls and GPUs)
bash code/experiments/component_ablation/run_ablation_groups.sh \
  reference_schedule one_item_per_turn prompted_generator userlm9b_items

# 3. DCS columns and paired tests (CPU)
python code/experiments/component_ablation/ablation_summary.py \
  --variant "UserLM-9B (no items)=results/healthbench_sim/userlm9b/dcs/final_success.jsonl" \
  --variant "UserLM-9B + items=results/component_ablation/userlm9b_items/dcs/final_success.jsonl" \
  --variant "Reference schedule=results/component_ablation/reference_schedule/dcs/final_success.jsonl" \
  --variant "One item per turn=results/component_ablation/one_item_per_turn/dcs/final_success.jsonl" \
  --variant "Prompted generator=results/component_ablation/prompted_generator/dcs/final_success.jsonl" \
  --variant "PatientLM=results/healthbench_sim/patientlm/dcs/final_success.jsonl" \
  --base PatientLM | tee results/component_ablation/dcs_summary.md

# 4. Nat, AI (%), ID and copy rate (EditLens on one GPU, the rest on CPU)
bash code/experiments/component_ablation/run_three_metrics.sh
```

`run_ablation_groups.sh` reads `GPU_PAIRS` (workers that load Qwen3.6-27B, default `"0,1 2,3 4,5 6,7"`),
`GPU_SINGLES` (9B-only workers, default `"0 1 2 3"`), `BUDGET_USD` (shared API cap, default 400) and `PY`/`JUDGE_PY`.
The paper used eight 96 GB GPUs; a pair of 48 GB GPUs per 27B worker also fits. GPT-5.4 cost was about $21
(one item per turn), $28 (prompted generator) and $26 (UserLM-9B + items). The reference-schedule trajectory had
been generated earlier for the same cases (about $23).

## Outputs

- `results/component_ablation/<group>/full_sim.jsonl` and `<group>/dcs/final_success{.jsonl,.summary.json}`.
- Step 3 prints the overall DCS, the "DCS by number of disclosure items" columns (1, 2, 3, 4, >=5 items; 96, 460,
  269, 117 and 58 cases) and the per-group paired Wilcoxon tests (the single-item p-value for one item per turn).
- `results/component_ablation/naturalness_overlap/report.md`: DCS, `EditLens_human` (Nat), `AI_%`, `ID` and
  `copy_4gram` per variant.

## Notes

- The reference schedule replays the pop/keep sequence of the source HealthBench conversation
  (`run_openai_assistant_healthbench_full_sim.py --model-kind patientlm`), so it uses information from the reference
  trajectory that the controller does not see.
- In the prompted generator, chat roles are flipped: the assistant's replies are in the user role, the patient's
  messages in the assistant role. The controller's turn-level decision is given as a private note appended to the
  latest assistant reply (`run_ablation_realtime_full_sim.py`).
- Nat and ID are computed on the patient turns of these interactive trajectories, so they differ from the offline
  HealthChat values in the simulator table.
