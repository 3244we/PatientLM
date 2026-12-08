# Position-debiased reference identification

Reproduces the appendix table "Position-debiased reference identification. Accuracies are percentages; brackets give
95% bootstrap confidence intervals." and the numbers in the paragraph that follows it (526 PatientLM pairs answered
differently across orders, 492 of them with the first dialogue chosen both times; 58.0% reference identification on
pairs with consistent answers, exact binomial p = 0.0006).

## Inputs

`judgments.jsonl` written by the dialogue-level naturalness evaluation
(`code/evaluation/scripts/judge_real_vs_sim_dialogues.py`, merged with `merge_real_vs_sim_judgments.py` when run in
shards). It holds two Qwen3.6-27B judgments per HealthBench case and simulator, one with the reference dialogue shown as
A and one with it shown as B. The default output of the judge is `results/real_vs_sim_qwen36/judgments.jsonl`.

## Command

CPU only, no model calls:

```bash
python code/experiments/real_vs_sim_debiased/position_bias_analysis.py \
  --judgments results/real_vs_sim_qwen36/judgments.jsonl \
  --output results/real_vs_sim_debiased/position_bias.json
```

The script fits `logit P(judge picks A) = beta + delta * x` (x = +1 when the reference is A) per simulator in closed
form from the two order-specific accuracies, reports the balanced accuracy, the share of pairs correct in both orders,
beta, and the debiased accuracy sigma(delta), with 2,000 bootstrap resamples of the pairs (seed 0) for the confidence
intervals. Rows are labeled with the simulator names used in the judgments file (`userlm_8b`, `userlm_9b`, and the
PatientLM run name).

## Outputs

A Markdown table on stdout and `results/real_vs_sim_debiased/position_bias.json` with per-simulator statistics.
