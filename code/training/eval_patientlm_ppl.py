import argparse
import importlib.util
import math
import sys
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Subset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from patientlm_dataset import SEG_USER, PatientLMDataset  # noqa: E402


def load_dataset_class(dataset_path: str | None, dataset_name: str | None):
    if not dataset_path:
        return PatientLMDataset
    if not dataset_name:
        raise ValueError("--dataset_name is required when --dataset_path is set")
    path = Path(dataset_path)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import dataset module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, dataset_name)


def get_model_class(model_path: str):
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    architectures = set(config.architectures or [])
    if AutoModelForImageTextToText is not None and (
        config.model_type == "qwen3_5"
        or any(arch.endswith("ForConditionalGeneration") for arch in architectures)
    ):
        return AutoModelForImageTextToText
    return AutoModelForCausalLM


def collate_batch(batch: list[dict]) -> dict:
    pad_id = 0
    return {
        "input_ids": pad_sequence(
            [x["input_ids"] for x in batch], batch_first=True, padding_value=pad_id
        ),
        "attention_mask": pad_sequence(
            [x["attention_mask"] for x in batch], batch_first=True, padding_value=0
        ),
        "segment_label": pad_sequence(
            [x["segment_label"] for x in batch], batch_first=True, padding_value=0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--val_parquet",
        default="./data/training/patientlm/val.parquet",
    )
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--progress_every", type=int, default=20)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--dataset_name", default=None)
    parser.add_argument("--train_end_token", action="store_true")
    parser.add_argument("--end_token", default="<|endconversation|>")
    args = parser.parse_args()
    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard_index must be in [0, num_shards)")

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {
        "trust_remote_code": True,
        "dtype": dtype,
        "low_cpu_mem_usage": True,
    }
    if args.device.startswith("cuda"):
        model_kwargs["device_map"] = {"": "cuda:0" if args.device == "cuda" else args.device}

    model_cls = get_model_class(args.model)
    model = model_cls.from_pretrained(args.model, **model_kwargs).eval()
    if not args.device.startswith("cuda"):
        model = model.to(args.device)

    dataset_cls = load_dataset_class(args.dataset_path, args.dataset_name)
    dataset = dataset_cls(
        args.val_parquet,
        tokenizer,
        {
            "max_length": args.max_length,
            "truncation": "right",
            "pad_mode": "no_padding",
            "train_end_token": args.train_end_token,
            "end_token": args.end_token,
        },
        max_samples=args.max_samples,
    )
    if args.num_shards > 1:
        indices = list(range(args.shard_index, len(dataset), args.num_shards))
        dataset = Subset(dataset, indices)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=0,
    )

    total_nll = 0.0
    total_tokens = 0

    with torch.no_grad():
        for step, batch in enumerate(dataloader, start=1):
            input_ids = batch["input_ids"].to(args.device)
            attention_mask = batch["attention_mask"].to(args.device)
            segment_label = batch["segment_label"].to(args.device)

            output = model(input_ids=input_ids, attention_mask=attention_mask)
            log_probs = torch.log_softmax(output.logits[:, :-1, :], dim=-1)
            targets = input_ids[:, 1:]
            token_logp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            user_mask = segment_label[:, 1:] == SEG_USER

            if user_mask.any():
                total_nll += (-token_logp[user_mask]).sum().item()
                total_tokens += int(user_mask.sum().item())

            if step % args.progress_every == 0:
                loss = total_nll / max(total_tokens, 1)
                print(
                    f"progress batches={step}/{len(dataloader)} "
                    f"user_tokens={total_tokens} "
                    f"loss_user={loss:.8f} ppl_user={math.exp(loss):.8f}",
                    flush=True,
                )

    loss = total_nll / total_tokens
    print("RESULT", flush=True)
    print(f"model={args.model}", flush=True)
    print(f"user_tokens={total_tokens}", flush=True)
    print(f"val_loss_user={loss:.12f}", flush=True)
    print(f"val_ppl_user={math.exp(loss):.12f}", flush=True)


if __name__ == "__main__":
    main()
