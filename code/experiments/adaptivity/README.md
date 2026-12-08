# Adaptivity of disclosure decisions and reactions

Reproduces the two tables of the appendix "Adaptivity of Disclosure Decisions and Reactions":

- "Share of assistant situations after which the patient stays on the current item (keep) instead of releasing the
  next one" (PatientLM, reference schedule, one item per turn);
- "Reactions compared with those of users in the original HealthBench conversations" (JS and MI columns),

and the numbers quoted with them: 20,970 valid pairs; PatientLM re-asks the unanswered part after 60% of refusals or
deflections; GPT-5.4 as the user responds to 65% of the assistant's offers; PatientLM's MI (0.083) is about twice that
of the fixed schedules (0.037 and 0.044). The keep rates after refusals (71%) and complete answers (14%) are also quoted
in the Component Ablation section.

No new dialogues are generated. Every assistant reply that is followed by a patient decision in the existing
1,000-case HealthBench trajectories (GPT-5.4 assistant) is classified in two separate calls by Qwen3.5-27B (greedy,
thinking off): stage A labels the assistant reply's situation without seeing the next patient turn; stage B labels the
patient's reaction without seeing the stage-A label. Turns in which the patient ends the conversation get the rule label
`END` without a model call.

## Inputs produced by earlier release commands

| Name in `pairs.jsonl` | Trajectory | Produced by |
|---|---|---|
| `reference` | `data/evaluation/healthbench_sample.jsonl` (original conversations) | provided |
| `patientlm` | PatientLM HealthBench trajectory | `run_patientlm_realtime_controller_openai_assistant_full_sim.py` (see `code/experiments/component_ablation/README.md`) |
| `userlm_9b` | matched UserLM-9B trajectory | `run_openai_assistant_healthbench_full_sim.py --model-kind userlm` (same README) |
| `gpt54_user` | GPT-5.4 prompted as the user | `run_openai_assistant_healthbench_full_sim.py --model-kind openai` with the same settings |
| `reference_schedule`, `one_item_per_turn`, `userlm9b_items` | ablation trajectories | `code/experiments/component_ablation/run_ablation_groups.sh` |

The analysis reads the controller decision logged in each trajectory turn (`action`, or `scheduled_action` for the
reference schedule).

## Commands

Run from the repository root.

```bash
# 1. Pairs (CPU)
python code/experiments/adaptivity/build_pairs.py --out results/adaptivity/pairs.jsonl \
  --reference data/evaluation/healthbench_sample.jsonl \
  --sim patientlm=results/healthbench_sim/patientlm/full_sim.jsonl \
  --sim userlm_9b=results/healthbench_sim/userlm9b/full_sim.jsonl \
  --sim gpt54_user=results/healthbench_sim/gpt54_user/full_sim.jsonl \
  --sim reference_schedule=results/component_ablation/reference_schedule/full_sim.jsonl \
  --sim one_item_per_turn=results/component_ablation/one_item_per_turn/full_sim.jsonl \
  --sim userlm9b_items=results/component_ablation/userlm9b_items/full_sim.jsonl

# 2. Two-stage classification (Qwen3.5-27B, one worker per GPU pair; resumable)
GPU_PAIRS="0,1 2,3 4,5" bash code/experiments/adaptivity/run_classify.sh

# 3. Tables (CPU)
python code/experiments/adaptivity/analyze_labels.py results/adaptivity/pairs.jsonl \
  results/adaptivity/labels.jsonl results/adaptivity/report.md
python code/experiments/adaptivity/mi_nonend.py results/adaptivity/pairs.jsonl \
  results/adaptivity/labels.jsonl results/adaptivity/mi_nonend.md
python code/experiments/adaptivity/controller_keep_table.py results/adaptivity/pairs.jsonl \
  results/adaptivity/labels.jsonl results/adaptivity/controller_keep_table.md
```

About 21,300 pairs and 36,900 classification calls. With three 2-GPU workers (96 GB GPUs, batch 32) stage A and B took
about four hours. The model loader uses `local_files_only=True`; download `Qwen/Qwen3.5-27B` first.

## Outputs

| File | Paper value |
|---|---|
| `report.md`, first line | number of valid pairs (20,970) |
| `report.md`, section 2, "Refusal or deflection", column "Re-asks unanswered part", row `patientlm` | 60% |
| `report.md`, section 2, "Offer of options", column "Responds to offer", row `gpt54_user` | 65% |
| `report.md`, section 3, "Weighted JS" | JS column of the reaction table |
| `mi_nonend.md`, "MI - baseline" | MI column of the reaction table (normalized MI minus a 200-permutation baseline, END reactions excluded) |
| `controller_keep_table.md`, keep column | keep table (PatientLM controller, reference schedule, one item per turn) |

The keep table uses one primary situation per assistant reply (priority: misunderstanding > refusal or deflection >
incomplete answer > clarification request > targeted question > offer of options; otherwise complete answer). Section 2
of `report.md` uses the multi-label stage-A situations. The "Responds to offer" label counts accepting, declining or
choosing among offered options.
