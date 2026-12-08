# HealthChat case ids

PatientLM is trained and evaluated on medical conversations from
[HealthChat-11K](https://huggingface.co/datasets/yahskapar/HealthChat-11K), whose conversation text comes from
[LMSYS-Chat-1M](https://huggingface.co/datasets/lmsys/lmsys-chat-1m) and
[WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M). To respect the terms of these sources, this
repository does not redistribute the conversations or any data derived from their content. It provides the case ids
and the scripts that rebuild the data from the original sources.

`splits.json` lists HealthChat `conversation_id`s:

| Key | Cases | Use |
|---|---:|---|
| `train` | 7,889 | PatientLM training split (`data/training/patientlm/train.parquet`) |
| `val` | 2,629 | PatientLM validation split (`data/training/patientlm/val.parquet`) |
| `test` | 1,000 | HealthChat evaluation cases, a subset of `val`, in evaluation order (`data/evaluation/sample_test.jsonl`) |
| `controller_eval` | 10,554 | controller evaluation set (`data/controller/patientlm_dataset.jsonl`) |

The source dataset of each training case (`lmsys` or `wildchat`) is in `data/training/cross_source/case_source.jsonl`.

## Rebuilding

1. Accept the LMSYS-Chat-1M license on Hugging Face and log in with `huggingface-cli login`.
2. Run `bash code/tools/rebuild_healthchat_data.sh` from the repository root. Individual stages can be selected with
   `STAGES`, and the GPU layout with `GPU_GROUPS` and `NUM_WORKERS` (see the header of the script).

The script downloads HealthChat-11K at the revision used in the paper, joins each case with its source conversation,
keeps the cases listed above, generates the structured patient intents, disclosure items and controller
instructions with Qwen3.5-27B, and writes the training and evaluation files to the paths in the table. The case
selection, conversation text, splits and file formats match the paper. The structured annotations are generated
by sampling from an LLM, so their wording will differ from the annotations used in the paper, and models trained
on the rebuilt data will not be identical to ours. A case whose source conversation has been removed upstream is
reported and skipped.
