<div align="center">

# PatientLM: Controllable Patient Simulation for Interactive Medical Evaluation and Training

Junhao Chen, Bowen Wang<sup>&dagger;</sup>, Dianxing Shi, Yuta Nakashima

The University of Osaka &nbsp; <sup>&dagger;</sup>Corresponding author

<a href="https://arxiv.org/abs/XXXX.XXXXX"><img src="https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg" alt="arXiv"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-blue.svg" alt="Code license"></a>

</div>

<p align="center"><img src="assets/overview.png" width="100%" alt="PatientLM overview"></p>

PatientLM is a patient simulator that combines a trained language model with a controller for specific medical
interaction scenarios. Each scenario is represented by a structured patient intent that specifies the patient role
and goal, together with the clinical information and requests to disclose over the course of the dialogue. The
controller governs this progression, while the trained language model expresses the currently available information
naturally in response to the evolving interaction.

This repository contains the code, processed data and prompts used in the paper.

Run commands below from the repository root. Code is under `code/`, and processed inputs are under `data/`.

## Contents

- `code/data_generation/`: structured patient-intent and controller-state construction.
- `code/training/`: PatientLM and matched UserLM training, perplexity evaluation, learning-rate analysis, and cross-source experiments.
- `code/evaluation/`: offline simulator diagnostics, closed-loop simulation, DCS judging, HealthBench and KnowMT-Bench evaluation, statistical tests, and dialogue-level naturalness evaluation.
- `code/assistant_training/`: teacher-generated, PatientLM--teacher offline, and student-in-the-loop online SFT pipelines.
- `code/tools/`: controller and data-preparation utilities.
- `code/benchmarks/`: the KnowMT-Bench evaluator used by the experiments.
- `data/`: processed training splits, source labels, UserLM prompts, and evaluation inputs. Cross-source parquet files and the UserLM parquet are rebuilt by the training scripts.
- `results/`: created when an evaluation script is run. Saved judgments are not included.

## Setup

The experiments used Python 3.11, PyTorch, Transformers, and VeRL. Create an environment appropriate for the available CUDA installation, then run:

```bash
pip install -r requirements.txt
```

Install a VeRL release compatible with the local PyTorch/CUDA environment. Hugging Face model identifiers in the configs may be replaced with local model directories. Scripts that call OpenAI models read credentials from the environment:

```bash
export OPENAI_API_KEY=YOUR_KEY
```

The KnowMT-Bench wrapper uses the official OpenAI endpoint for OpenAI models. Other hosted or local models use an OpenAI-compatible endpoint supplied explicitly by the caller.

## Train PatientLM

The provided Parquet files are the files named in the training config. The paper's Qwen3.5-9B PatientLM is trained for one epoch on eight GPUs. `patientlm_sft_qwen35.yaml` sets `trainer.total_epochs` to 1. With a global batch size of 32 this is `global_step_246`, the checkpoint reported in the paper:

```bash
torchrun --nproc_per_node=8 --nnodes=1 --master_port=29658 \
  code/training/patientlm_sft_trainer.py \
  --config-name patientlm_sft_qwen35 \
  'trainer.logger=[console]' \
  'trainer.total_epochs=1'
```

The default output directory is:

```text
code/training/checkpoints/PatientLM/PatientLM-Qwen3.5-9B-patient-only-v1-8gpu/
```

Each `global_step_*` directory is a VeRL/FSDP checkpoint. Merge step 246 into a Transformers model directory before inference:

```bash
python -m verl.model_merger merge \
  --backend fsdp \
  --local_dir code/training/checkpoints/PatientLM/PatientLM-Qwen3.5-9B-patient-only-v1-8gpu/global_step_246 \
  --target_dir code/training/merged/patientlm \
  --trust-remote-code \
  --use_cpu_initialization
```

Use the merged directory wherever an evaluation script accepts `--patientlm-model`. For example, the closed-loop HealthBench simulation with an OpenAI assistant is:

```bash
python code/evaluation/scripts/run_patientlm_realtime_controller_openai_assistant_full_sim.py \
  --prompts data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl \
  --patientlm-model code/training/merged/patientlm \
  --controller-model Qwen/Qwen3.6-27B \
  --output results/patientlm_healthbench.jsonl \
  --summary-output results/patientlm_healthbench.summary.json
```

`--patient-devices`, `--controller-devices`, memory limits, turn limits, and API budget can be adjusted for the local hardware and account.

The matched UserLM-9B baseline uses the same cases and one-epoch schedule, with a high-level-intent prompt. Build its parquet from the provided prompts and the PatientLM turns, then train:

```bash
python code/training/prepare_userlm_data.py \
  --prompts data/training/userlm/system_prompts.jsonl \
  --reference_train data/training/patientlm/train.parquet \
  --reference_val data/training/patientlm/val.parquet \
  --output_dir data/training/userlm

torchrun --nproc_per_node=8 --nnodes=1 --master_port=29659 \
  code/training/patientlm_sft_trainer.py \
  --config-name userlm_sft_qwen35 \
  'trainer.logger=[console]' \
  'trainer.total_epochs=1'
```

Use `global_step_246` from that run as the UserLM-9B checkpoint.

## Train the medical assistant

Build each assistant-SFT corpus with `code/assistant_training/scripts/`, then train on the parquet directory that script writes. The one-pass teacher corpus uses the HealthBench cases in `data/evaluation/healthbench_case_order.txt`. The two PatientLM corpora use `data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl`.

Official HealthBench rubric scoring uses the released eval file from OpenAI `simple-evals`. Download it once from the repository root:

```bash
mkdir -p HealthBench
curl -L -o HealthBench/2025-05-07-06-14-12_oss_eval.jsonl \
  https://openaipublic.blob.core.windows.net/simple-evals/healthbench/2025-05-07-06-14-12_oss_eval.jsonl
```

```bash
# One-pass teacher supervision.
python code/assistant_training/scripts/build_healthbench_seeds.py \
  --healthbench HealthBench/2025-05-07-06-14-12_oss_eval.jsonl \
  --case-order data/evaluation/healthbench_case_order.txt \
  --output data/assistant_training/healthbench_patient_seeds.jsonl
python code/assistant_training/scripts/generate_distill_dialogues_local.py \
  --seeds data/assistant_training/healthbench_patient_seeds.jsonl \
  --output data/assistant_training/teacher_dialogues.jsonl \
  --prompt-template code/assistant_training/prompts/dialogue_teacher_prompt.md
python code/assistant_training/scripts/build_sft_dataset.py \
  --input data/assistant_training/teacher_dialogues.jsonl \
  --output data/assistant_training/teacher_sft.jsonl \
  --rejected-output data/assistant_training/teacher_rejected.jsonl \
  --doctor-system code/assistant_training/prompts/doctor_system.txt
python code/assistant_training/scripts/prepare_distill_parquet_case_split.py \
  --input data/assistant_training/teacher_sft.jsonl \
  --output-dir data/assistant_training/teacher_generated_sft

# PatientLM--teacher dialogues generated before optimization.
python code/assistant_training/scripts/generate_patientlm_online_controller_distill.py \
  teacher-loop-controller-sft \
  --prompts data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl \
  --sft-output data/assistant_training/teacher_loop_sft.jsonl \
  --raw-output data/assistant_training/teacher_loop_raw.jsonl
python code/assistant_training/scripts/prepare_distill_parquet_case_split.py \
  --input data/assistant_training/teacher_loop_sft.jsonl \
  --output-dir data/assistant_training/patientlm_teacher_offline_sft

# Student-in-the-loop supervision. Leave the controller server running,
# then run trajectory simulation in another shell.
python code/assistant_training/scripts/generate_patientlm_online_controller_distill.py \
  controller-server \
  --queue-dir data/assistant_training/online_controller_queue
python code/assistant_training/scripts/generate_patientlm_online_controller_distill.py \
  simulate-trajectories \
  --prompts data/evaluation/healthbench_sample.with_base_controller_prompt.jsonl \
  --output data/assistant_training/online_trajectories.jsonl \
  --queue-dir data/assistant_training/online_controller_queue
python code/assistant_training/scripts/generate_patientlm_online_controller_distill.py \
  generate-gt \
  --input data/assistant_training/online_trajectories.jsonl \
  --sft-output data/assistant_training/online_sft.jsonl \
  --gt-raw-output data/assistant_training/online_gt_raw.jsonl
python code/assistant_training/scripts/prepare_distill_parquet_case_split.py \
  --input data/assistant_training/online_sft.jsonl \
  --output-dir data/assistant_training/patientlm_online_sft
```

Train a Qwen2.5-7B-Instruct assistant on four GPUs for four epochs. The config `qwen25_7b_medical_distill_verl_qwen35.yaml` uses right truncation, which is the teacher-generated setting. The two PatientLM-based regimes use left truncation. Select the epoch with the lowest validation loss. In the paper those checkpoints are epoch 2: step 58 for teacher-generated SFT, step 174 for PatientLM--teacher offline SFT, and step 184 for student-in-the-loop online SFT.

```bash
# Teacher-generated SFT (right truncation). Reported checkpoint: global_step_58.
SFT_DATA=data/assistant_training/teacher_generated_sft
TRUNCATION=right

# PatientLM--teacher offline SFT (left truncation). Reported checkpoint: global_step_174.
# SFT_DATA=data/assistant_training/patientlm_teacher_offline_sft
# TRUNCATION=left

# Student-in-the-loop online SFT (left truncation). Reported checkpoint: global_step_184.
# SFT_DATA=data/assistant_training/patientlm_online_sft
# TRUNCATION=left

torchrun --nproc_per_node=4 --nnodes=1 --master_port=29751 \
  code/training/patientlm_sft_trainer.py \
  --config-dir code/assistant_training/configs \
  --config-name qwen25_7b_medical_distill_verl_qwen35 \
  "data.train_files=${SFT_DATA}/train.parquet" \
  "data.val_files=${SFT_DATA}/val.parquet" \
  "data.truncation=${TRUNCATION}" \
  'trainer.total_epochs=4' \
  'trainer.n_gpus_per_node=4' \
  'trainer.logger=[console]'
```

Merge the selected VeRL/FSDP checkpoint with `python -m verl.model_merger merge` as above, and pass the merged directory as `--assistant-model` to the HealthBench or KnowMT-Bench evaluation scripts.

## Other experiments

| Paper experiment | Code | Inputs |
|---|---|---|
| Offline simulator diagnostics | `code/evaluation/scripts/` | `data/evaluation/` |
| Closed-loop DCS and progression analysis | `run_patientlm_realtime_controller_*_full_sim.py`, `judge_final_dialogue_success.py` | `data/evaluation/healthbench_*.jsonl` |
| Controller evaluation and kNN analysis | `code/data_generation/eval_controller_node_ctrl.py`, `code/tools/controller_knn_*.py` | `data/controller/` |
| Static HealthBench converted to interaction | `code/data_generation/generate_healthbench_ab_annotations.py`, `generate_healthbench_patientlm_records.py` | provided `data/evaluation/healthbench_sample*.jsonl` |
| Dynamic KnowMT converted to interaction | `code/data_generation/generate_knowmt_kqa_medical_assets.py` | provided `data/evaluation/knowmt_kqa_medical_all_corrected*.jsonl` |
| Interactive HealthBench simulation and scoring | `run_patientlm_realtime_controller_*_full_sim.py`, `extract_b_relevant_turns_qwen36.py`, `prepare_b_extracted_official_eval.py`, `run_b_extracted_span_healthbench_rubric_eval.py`, `run_healthbench_protocol_paired_stats.py` | the HealthBench jsonl above |
| Interactive KnowMT simulation and scoring | `run_patientlm_realtime_controller_*_full_sim.py`, `run_knowmt_extractive_facthall_from_fullsim.py`, `run_knowmt_facthall_from_completions.py`, `run_knowmt_facthall_paired_stats.py` | the KnowMT jsonl above |
| Original KnowMT protocol | `run_knowmt_assistant_benchmark.py --protocol original` | `code/benchmarks/KnowMT-Bench` |
| Dialogue-level naturalness | `judge_real_vs_sim_dialogues.py`, `merge_real_vs_sim_judgments.py` | HealthBench inputs in `data/evaluation/` |
| Cross-source generalization | `code/training/run_qwen35_cross_source_existing_splits.sh` | `data/training/patientlm/`, `data/training/cross_source/case_source.jsonl` |

The converted 1,000 HealthBench cases and 201 medical KnowMT cases are already in `data/evaluation/`, including the controller prompts used for interaction. Interactive evaluation runs PatientLM against the assistant (`run_patientlm_realtime_controller_assistant_full_sim.py` for a local model, or `run_patientlm_realtime_controller_openai_assistant_full_sim.py` for GPT-5.4), aligns the simulated patient turns to the benchmark target with `extract_b_relevant_turns_qwen36.py`, and scores the aligned assistant responses with the source metric. HealthBench uses its rubric items; KnowMT uses factuality and hallucination. The original static or dynamic protocol is scored on the same cases, and `run_healthbench_protocol_paired_stats.py` or `run_knowmt_facthall_paired_stats.py` compares the two protocols.

Running a script writes its outputs under `results/`. Those outputs are not included. Cross-source parquet splits are built at run time from the PatientLM training parquet and `case_source.jsonl`.

The processed data originate from HealthChat, HealthBench, CommonsenseQA, Natural Questions, and KnowMT-Bench, as described in the paper. Their original licenses and terms continue to apply.

## License

Code written for PatientLM is released under the MIT License (`LICENSE`). Datasets and models used by the experiments
remain under their original licenses.

## Citation

```bibtex
@article{chen2026patientlm,
  title   = {PatientLM: Controllable Patient Simulation for Interactive Medical Evaluation and Training},
  author  = {Chen, Junhao and Wang, Bowen and Shi, Dianxing and Nakashima, Yuta},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```
