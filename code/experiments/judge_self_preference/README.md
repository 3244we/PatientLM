# Judge self-preference test

Reproduces the appendix table *Self-preference test* (section "Judge Robustness"): for each simulator, the leniency
gap (Qwen3.6-27B judge score minus Muse-Glimmer-30B score) on the 2,616 DCS items and the 1,000 IA probes, and
one-sided tests of whether the gap is larger for the four Qwen-family simulators (Qwen3.6-27B, PatientLM, UserLM-9B,
PatientSimulator) than for GPT-5.4 and UserLM-8B. CPU only (numpy, scipy).

## Inputs

The Qwen and Muse DCS and IA judgments of the six simulators described in `../judge_robustness/README.md`
(Qwen: closed-loop and offline evaluation commands of the main README; Muse: `../judge_robustness/run_muse_rejudge.sh`).

## Commands

All scripts take the same arguments as `../judge_robustness/summarize_judge_robustness.py`
(`--qwen-dcs-root`, `--muse-dcs-root`, `--qwen-ia`, `--muse-ia`, optional `--dcs-subdir`, `--ia-kind`):

```bash
ARGS="--qwen-dcs-root <Qwen DCS dir> --muse-dcs-root results/judge_robustness/muse_dcs \
  --qwen-ia <Qwen IA judgments> [--qwen-ia ...] --muse-ia results/judge_robustness/muse_ia/judgments.jsonl"
D=code/experiments/judge_self_preference
python $D/qwen_vs_muse_per_sim.py $ARGS    # Gap and "Qwen vs. Muse" columns (Q>M, Q<M)
python $D/gap_both_directions.py $ARGS     # "Gap vs. GPT-5.4" and "Gap vs. UserLM-8B" columns (>, <)
# detailed reports (bootstrap CIs, Mann-Whitney U, Kruskal-Wallis, ceiling-controlled comparison)
python $D/self_preference_dcs.py --qwen-dcs-root ... --muse-dcs-root ... --output results/judge_self_preference/report_dcs.md
python $D/self_preference_ia.py --qwen-ia ... --muse-ia ... --output results/judge_self_preference/report_ia.md
```

## Tests

- Gap: mean item-level Qwen minus Muse score (DCS) or difference in adherent rate (IA).
- Q>M / Q<M: one-sided Wilcoxon signed-rank tests paired by item (DCS); one-sided exact McNemar tests (IA).
- Gap vs. GPT-5.4 / UserLM-8B: one-sided Wilcoxon signed-rank tests on the per-item (per-probe) gap differences,
  zero differences dropped.

Simulator names, families and default input names are defined once in `../common/judge_inputs.py`.
