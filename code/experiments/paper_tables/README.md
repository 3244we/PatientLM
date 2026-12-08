# Item-type DCS, simulator behavior, and progression figure

CPU-only scripts that compute three appendix results from existing closed-loop simulations and DCS judgments:

| Paper result | Script |
|---|---|
| Table "Mean item-level coverage score by disclosure-item type over the 2,616 HealthBench items." | `item_type_dcs.py` |
| Table "Simulator behavior on the HealthBench." | `simulator_behavior.py` |
| Figure "Strict case completion as the disclosure plan grows. Shading denotes 95% Wilson confidence intervals." and the completion rates quoted after it | `plot_completion_by_nodes.py` |

## Inputs

All inputs come from the closed-loop HealthBench evaluation (1,000 cases, GPT-5.4 assistant, at most 15 patient
turns; README row "Closed-loop DCS and progression analysis"):

- full-sim jsonl: one row per case with `turns` and `stop_reason`, written by
  `code/evaluation/scripts/run_patientlm_realtime_controller_openai_assistant_full_sim.py` (PatientLM),
  `run_openai_assistant_healthbench_full_sim.py` (UserLM-8B, UserLM-9B and the prompted simulators with GPT-5.4 as
  the assistant) or `run_openai_user_healthbench_full_sim.py` (GPT-5.4 as the user). PatientSim and PWP trajectories come
  from `code/experiments/baseline_patientsim/` and `code/experiments/baseline_pwp/`.
- DCS judgments `final_success.jsonl`: written by `code/evaluation/scripts/judge_final_dialogue_success.py` on the
  full-sim file (2,616 judged disclosure items per simulator; each item judgment carries its `taxonomy_types`).

## Commands

```bash
# Item-type table (five simulators, in the paper's column order).
python code/experiments/paper_tables/item_type_dcs.py \
  --dcs PatientSim=PATH/final_success.jsonl --dcs PWP=PATH/final_success.jsonl \
  --dcs GPT-5.4=PATH/final_success.jsonl --dcs UserLM-9B=PATH/final_success.jsonl \
  --dcs PatientLM=PATH/final_success.jsonl

# Simulator-behavior table.
python code/experiments/paper_tables/simulator_behavior.py \
  --run UserLM-8B=FULL_SIM.jsonl,FINAL_SUCCESS.jsonl \
  --run UserLM-9B=FULL_SIM.jsonl,FINAL_SUCCESS.jsonl \
  --run PatientLM=FULL_SIM.jsonl,FINAL_SUCCESS.jsonl

# Progression figure (matplotlib and seaborn); names must be UserLM-8B, UserLM-9B, PatientLM.
python code/experiments/paper_tables/plot_completion_by_nodes.py \
  --dcs UserLM-8B=PATH/final_success.jsonl --dcs UserLM-9B=PATH/final_success.jsonl \
  --dcs PatientLM=PATH/final_success.jsonl --output-dir results/paper_tables
```

Definitions used by `simulator_behavior.py`: "Avg. turns" is the mean number of turn records per dialogue, including
the final record in which the simulator ends the conversation; "Turn limit" is the share of dialogues with
`stop_reason == max_turns`; first, interior and last items are item 0, items strictly between the first and last, and
the last item (a one-item case counts as both first and last); a complete case has every item scored 5.

## Outputs

Markdown tables on stdout; `results/paper_tables/completion_by_semantic_nodes.{pdf,png}` and the per-group completion
rates on stdout for the figure.
