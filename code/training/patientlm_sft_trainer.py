"""PatientLM SFT trainer for the patient-utterance objective."""

import os
from functools import partial

os.environ["NCCL_DEBUG"] = "WARN"
os.environ["TOKENIZERS_PARALLELISM"] = "true"

import transformers.utils as _tu

if not hasattr(_tu, "is_flash_attn_greater_or_equal_2_10"):
    _tu.is_flash_attn_greater_or_equal_2_10 = lambda: True
if not hasattr(_tu, "is_flash_attn_greater_or_equal"):
    _tu.is_flash_attn_greater_or_equal = lambda *a, **kw: True

import torch
import torch.distributed
import hydra
from omegaconf import OmegaConf
from tensordict import NonTensorData
from tqdm import tqdm

from verl.trainer.sft_trainer import SFTTrainer, create_sft_dataset
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import SFTTensorCollator, DatasetPadMode
from verl.utils.device import auto_set_device
from verl.utils.logger.aggregate_logger import log_with_rank
from verl.utils.memory_utils import aggressive_empty_cache
from verl.utils.profiler import log_gpu_memory_usage
from verl.utils.tracking import Tracking

from patientlm_loss import patientlm_sft_loss


class PatientLMCollator(SFTTensorCollator):
    """Pass through extra tensor fields needed by custom loss."""

    def __call__(self, batch: list[dict]) -> dict:
        out = super().__call__(batch)

        if "segment_label" in batch[0]:
            tensors = [item["segment_label"] for item in batch]
            if self.pad_mode == DatasetPadMode.NO_PADDING:
                out["segment_label"] = torch.nested.as_nested_tensor(
                    tensors, layout=torch.jagged
                )
            else:
                max_len = max(t.shape[0] for t in tensors)
                padded = torch.full((len(tensors), max_len), 0, dtype=torch.long)
                for i, t in enumerate(tensors):
                    padded[i, : t.shape[0]] = t
                out["segment_label"] = padded

        return out


class PatientLMSFTTrainer(SFTTrainer):
    def _build_engine(self):
        from verl.workers.engine_workers import TrainingWorker, TrainingWorkerConfig

        patientlm_cfg = self.config.get("patientlm", {})
        user_loss_weight = float(patientlm_cfg.get("user_loss_weight", 1.0))

        class LossConfig:
            pass

        self.loss_config = LossConfig()
        self.loss_config.user_loss_weight = user_loss_weight
        self.loss_fn = partial(patientlm_sft_loss, config=self.loss_config)

        config = TrainingWorkerConfig(
            model_type="language_model",
            model_config=self.model_config,
            engine_config=self.engine_config,
            optimizer_config=self.optimizer_config,
            checkpoint_config=self.checkpoint_config,
            profiler_config=self.profiler_config,
        )

        self.training_client = TrainingWorker(config=config)
        self.training_client.set_loss_fn(loss_fn=self.loss_fn)
        self.engine = self.training_client.engine

    def _build_dataset(self):
        config = self.config
        tokenizer = self.model_config.tokenizer
        processor = self.model_config.processor

        train_dataset = create_sft_dataset(
            config.data.train_files,
            config.data,
            tokenizer,
            processor,
            max_samples=config.data.get("train_max_samples", -1),
        )

        if config.data.val_files:
            val_data_config = OmegaConf.create(
                OmegaConf.to_container(config.data, resolve=True)
            )
            val_dataset = create_sft_dataset(
                config.data.val_files,
                val_data_config,
                tokenizer,
                processor,
                max_samples=config.data.get("val_max_samples", -1),
            )
        else:
            val_dataset = None

        self.train_dataset, self.val_dataset = train_dataset, val_dataset

    def _build_dataloader(self):
        from torch.utils.data import DistributedSampler
        from torchdata.stateful_dataloader import StatefulDataLoader
        from verl.utils.device import get_device_name

        config = self.config
        device_name = get_device_name()

        dp_rank = self.engine.get_data_parallel_rank()
        dp_size = self.engine.get_data_parallel_size()

        self.train_sampler = DistributedSampler(
            self.train_dataset,
            shuffle=True,
            num_replicas=dp_size,
            rank=dp_rank,
            drop_last=True,
        )

        self.global_batch_size = config.data.train_batch_size
        self.train_batch_size_per_dp = self.global_batch_size // dp_size

        self.collate_fn = PatientLMCollator(config.data.pad_mode)

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.train_batch_size_per_dp,
            sampler=self.train_sampler,
            collate_fn=self.collate_fn,
            num_workers=config.data.num_workers,
            pin_memory=False,
            drop_last=True,
            pin_memory_device=device_name,
        )

        if self.val_dataset:
            self.val_sampler = DistributedSampler(
                self.val_dataset,
                shuffle=False,
                num_replicas=dp_size,
                rank=dp_rank,
                drop_last=True,
            )
            self.val_dataloader = StatefulDataLoader(
                dataset=self.val_dataset,
                batch_size=self.train_batch_size_per_dp,
                sampler=self.val_sampler,
                collate_fn=self.collate_fn,
                num_workers=config.data.num_workers,
                pin_memory=False,
                drop_last=True,
                pin_memory_device=device_name,
            )
        else:
            self.val_dataloader = None

    @staticmethod
    def _rename_val_metric(key: str) -> str | None:
        if key in {"grad_norm", "lr", "mfu"}:
            return None
        if key == "loss":
            return "val/loss"
        if key.startswith("train/"):
            return "val/" + key[len("train/") :]
        return f"val/{key}"

    def fit(self):
        from verl.trainer.sft_trainer import logger

        is_logging = (
            self.engine.is_mp_src_rank_with_outputs()
            and self.engine.get_data_parallel_rank() == 0
        )

        if is_logging:
            tracking = Tracking(
                project_name=self.config.trainer.project_name,
                experiment_name=self.config.trainer.experiment_name,
                default_backend=self.config.trainer.logger,
                config=OmegaConf.to_container(self.config, resolve=True),
            )

        global_step = self.resume_global_step
        last_valid_metric = None

        log_with_rank(
            f"Total training steps: {self.total_training_steps},",
            logger=logger,
            rank=0,
            log_only_rank_0=True,
        )

        if global_step > 0:
            log_with_rank(
                "StatefulDataLoader will automatically resume from "
                f"global step: {global_step}",
                logger=logger,
                rank=0,
                log_only_rank_0=True,
            )

        start_epoch = global_step // self.steps_per_epoch

        meta_info = {
            "use_remove_padding": self.config.model.use_remove_padding,
            "use_dynamic_bsz": self.config.data.use_dynamic_bsz,
            "max_token_len_per_gpu": self.config.data.max_token_len_per_gpu,
            "micro_batch_size_per_gpu": self.config.data.micro_batch_size_per_gpu,
            "temperature": 1.0,
            "global_batch_size": self.global_batch_size,
            "pad_mode": self.config.data.pad_mode,
            "pad_token_id": self.model_config.tokenizer.pad_token_id,
        }

        train_time = 0.0
        total_tokens = 0
        for epoch in range(start_epoch, self.config.trainer.total_epochs):
            self.train_sampler.set_epoch(epoch=epoch)

            aggressive_empty_cache(force_sync=True)
            log_gpu_memory_usage(
                f"rank {self.rank}: At start of epoch {epoch}", logger=logger
            )

            for _, data in enumerate(
                tqdm(
                    self.train_dataloader,
                    initial=global_step % self.steps_per_epoch if epoch == start_epoch else 0,
                    total=self.steps_per_epoch,
                    desc=f"Epoch {epoch + 1}/{self.config.trainer.total_epochs}",
                    disable=not is_logging,
                )
            ):
                global_step += 1

                data = tu.get_tensordict(tensor_dict=data, non_tensor_dict=meta_info)
                batch_seqlens = self._get_batch_seqlens(data=data)
                batch_seqlens_ntd = NonTensorData(batch_seqlens)
                tu.assign_non_tensor(
                    data, update_lr_scheduler=True, global_token_num=batch_seqlens_ntd
                )

                if global_step == self.start_profile_step:
                    self.training_client.start_profile()

                output = self.training_client.train_batch(data=data)

                if global_step == self.end_profile_step:
                    self.training_client.stop_profile()

                if self.engine.is_mp_src_rank_with_outputs():
                    metrics = tu.get(output, "metrics")
                    for k in ["loss", "grad_norm", "lr", "mfu"]:
                        if k in metrics:
                            value = metrics.pop(k)
                            metrics[f"train/{k}"] = value

                    metrics["train/global_tokens"] = torch.sum(
                        torch.tensor(batch_seqlens, device=self.device_name)
                    ).item()
                    total_tokens += metrics["train/global_tokens"]
                    metrics["train/total_tokens(B)"] = total_tokens / 1e9

                    if self.engine.get_data_parallel_rank() == 0:
                        tracking.log(data=metrics, step=global_step)

                is_last_step = global_step >= self.total_training_steps
                is_valid_step = global_step % self.test_freq == 0
                is_save_step = global_step % self.save_freq == 0

                if self.val_dataloader is not None and (
                    is_last_step or (self.test_freq > 0 and is_valid_step)
                ):
                    val_metrics_accumulator: dict[str, list[float]] = {}
                    for val_data in self.val_dataloader:
                        val_data = tu.get_tensordict(
                            tensor_dict=val_data, non_tensor_dict=meta_info
                        )
                        output = self.training_client.infer_batch(val_data)

                        if self.engine.is_mp_src_rank_with_outputs():
                            batch_metrics = tu.get(output, "metrics")
                            for key, value in batch_metrics.items():
                                val_key = self._rename_val_metric(key)
                                if val_key is None:
                                    continue
                                val_metrics_accumulator.setdefault(val_key, []).append(
                                    float(value)
                                )

                    if self.engine.is_mp_src_rank_with_outputs():
                        metric = {}
                        dp_group = self.engine.get_data_parallel_group()
                        for key, values in val_metrics_accumulator.items():
                            mean_value = torch.tensor(values, device=self.device_name).mean()
                            if dp_group is not None:
                                torch.distributed.all_reduce(
                                    mean_value,
                                    op=torch.distributed.ReduceOp.AVG,
                                    group=dp_group,
                                )
                            metric[key] = mean_value.item()
                    else:
                        metric = None

                    if is_logging and metric is not None:
                        tracking.log(data=metric, step=global_step)
                        last_valid_metric = metric
                    torch.distributed.barrier(device_ids=[torch.cuda.current_device()])

                if is_last_step or (self.save_freq > 0 and is_save_step):
                    aggressive_empty_cache(force_sync=True)
                    self.ckpt_handler.save_checkpoint(step=global_step)

                if is_last_step:
                    if is_logging:
                        print(f"Total time for train steps: {train_time:.2f}s")
                        print(f"Final validation metrics: {last_valid_metric}")
                    return


def run_patientlm_sft(config):
    from verl.utils.distributed import (
        initialize_global_process_group,
        destroy_global_process_group,
    )

    initialize_global_process_group()
    trainer = PatientLMSFTTrainer(config=config)
    trainer.fit()
    destroy_global_process_group()


@hydra.main(
    config_path="config",
    config_name="patientlm_sft_qwen35",
    version_base=None,
)
def main(config):
    auto_set_device(config)
    run_patientlm_sft(config)


if __name__ == "__main__":
    main()
