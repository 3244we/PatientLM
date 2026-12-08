# Controller action breakdown

Reproduces the precision, TPR and TNR columns of the table "Controller performance per action" (main text, Controller Performance), the
table "One-vs-rest breakdown of controller actions over the 33,527 HealthChat decisions" (Appendix, Controller Action
Breakdown), and the counts quoted in that appendix text: 1,727 false keeps, 1,235 of them at the final step, 553 real
keeps predicted as `pop` while items remain, and 429 predicted as `terminate` after all items have been released.

No model is run. The script recounts the predictions of the Qwen3.6-27B controller replay that produced the F1
column of the controller table.

## Input

The controller replay on all HealthChat dialogues, written by

```bash
bash code/data_generation/run_eval_controller_node_ctrl_full_4proc_8gpu.sh
```

It writes four shard directories,
`code/data_generation/output/eval_controller_node_ctrl_raw_filtered_qwen36_full_4proc8gpu_s{0,1,2,3}_<timestamp>/results.jsonl`.
The replay needs the HealthChat-derived controller set from `code/tools/rebuild_healthchat_data.sh`. Because the rebuilt
disclosure items are regenerated, a new replay gives slightly different counts from the paper.

## Command

```bash
python code/experiments/controller_breakdown/controller_confusion.py \
  --results-glob 'code/data_generation/output/eval_controller_node_ctrl_raw_filtered_qwen36_full_4proc8gpu_s*/results.jsonl' \
  --output results/controller_breakdown/report.md
```

CPU only; it runs in a few seconds.

## Output

`results/controller_breakdown/report.md` contains:

- the number of decisions per gold action and the skipped turns;
- the one-vs-rest table (count, TP, FN, FP, TN, precision, TPR, TNR, F1) and Macro-F1;
- the 3x3 confusion matrix (gold rows, predicted columns). The false keeps are the `keep` column outside the diagonal
  (492 from `pop` and 1,235 from `terminate`, the decision after the last source turn). Real keeps predicted as `pop`
  or `terminate` are the off-diagonal cells of the `keep` row;
- the same tables split by controller state: an item is still pending (keep competes with pop), or all items have
  been released (keep competes with terminate).
