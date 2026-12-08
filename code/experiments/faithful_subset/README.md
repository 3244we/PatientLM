# Faithfulness-controlled protocol comparison

Reproduces the appendix table "HealthBench scores on the faithful subset (n=207). Δ is interactive minus original with a
95% bootstrap confidence interval; p values come from paired sign-flip permutation tests with Holm correction across
assistants." and the sentence in the protocol-results section (pooled Δ = -0.053, p = 1e-4, 207 cases).

## Procedure

1. Start from the HealthBench cases scored under both protocols (original and interactive) for all three assistants
   (GPT-5.4, Qwen3.6-27B, Qwen3.5-9B); 933 cases in the paper.
2. `judge_faithfulness_muse.py`: Muse-Glimmer-30B compares each interactive trajectory (simulated user turns up to the
   last aligned turn) with the original conversation and its rubric items and returns `request_faithful` and
   `facts_faithful` (rules in `CODEBOOK.md`; greedy decoding, reasoning strength low, batch size 16).
3. `analyze_faithful_subset.py`: keeps a case only if all three trajectories are faithful and each aligns the original
   request to exactly one simulated turn, then compares the official HealthBench scores of the two protocols on that
   subset (same grader, rubric and original conversation as context).

## Inputs

All inputs are outputs of the HealthBench protocol comparison in the top-level README ("Interactive HealthBench
simulation and scoring"); none are included in this repository. List them in a JSON file following
`inputs.example.json` (relative paths are resolved against the repository root; the assistant order
gpt54, qwen36_27b, qwen35_9b fixes the item order):

| Key | Content | Produced by |
|---|---|---|
| `sample` | official HealthBench sample (prompt, rubrics) of the 1,000 cases | `run_official_healthbench_gpt54_eval.py` (`healthbench_official_sample_1000.jsonl`) |
| `pipeline` | interactive trajectory per case (`selected_full_sim`) | `run_healthbench_contains_from_fullsim.py` on the interactive full simulation |
| `completions` | aligned turn indices per case (`selected_turn_indices`) | `prepare_b_extracted_official_eval.py --completion-policy all_relevant_turns_merged` |
| `interactive_judge` | rubric judgments of the interactive protocol | the interactive rubric grading step |
| `original_judge` | rubric judgments of the original protocol | `run_official_healthbench_gpt54_eval.py` / `run_qwen36_official_healthbench_eval.py` |

Rubric-judgment files are jsonl rows with `prompt_id`, `rubric_index` and `criteria_met`.

## Commands

```bash
# Faithfulness judgments (2,799 trajectories; two shards on two GPU pairs in the paper).
for s in 0 1; do
  CUDA_VISIBLE_DEVICES=$((2*s)),$((2*s+1)) python code/experiments/faithful_subset/judge_faithfulness_muse.py \
    --inputs my_inputs.json --shard $s --num-shards 2 \
    --output results/faithful_subset/judgments_shard$s.jsonl &
done; wait

# Table (CPU only).
python code/experiments/faithful_subset/analyze_faithful_subset.py \
  --inputs my_inputs.json --judgments results/faithful_subset/judgments_shard*.jsonl
```

The judge model defaults to `meta-models/Muse-Glimmer-30B` (override with `--judge-model`); in bf16 it needs about 60 GB
of GPU memory per shard.

## Outputs

`results/faithful_subset/judgments_shard*.jsonl`, `results/faithful_subset/report.md` (counts and the table, including
the Δ over all cases judged for all three assistants), and `results/faithful_subset/faithful_subset_ids.json`.
