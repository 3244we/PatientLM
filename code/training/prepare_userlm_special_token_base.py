import argparse
from pathlib import Path

import torch
from safetensors.torch import safe_open, save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None


def get_model_class(model_path: str):
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    architectures = set(config.architectures or [])
    if AutoModelForImageTextToText is not None and (
        config.model_type == "qwen3_5"
        or any(arch.endswith("ForConditionalGeneration") for arch in architectures)
    ):
        return AutoModelForImageTextToText
    return AutoModelForCausalLM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--token", default="<|endconversation|>")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = parser.parse_args()

    out = Path(args.out)
    has_model_weights = (
        (out / "model.safetensors").exists()
        or (out / "model.safetensors.index.json").exists()
        or any(out.glob("model-*.safetensors"))
    )
    if (out / "config.json").exists() and (out / "tokenizer_config.json").exists() and has_model_weights:
        tokenizer = AutoTokenizer.from_pretrained(out, trust_remote_code=True)
        ids = tokenizer.encode(args.token, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.convert_ids_to_tokens(ids[0]) != args.token:
            raise RuntimeError(f"Existing prepared base does not encode {args.token!r} as one token: {ids}")
        if (out / "model.safetensors").exists():
            with safe_open(out / "model.safetensors", framework="pt", device="cpu") as f:
                keys = list(f.keys())
            bad_prefixes = (
                "model.language_model.language_model.",
                "model.language_model.visual.",
            )
            if any(key.startswith(bad_prefixes) for key in keys):
                print(f"prepared base has non-standard Qwen3.5 keys; rebuilding: {out}")
            else:
                print(f"prepared base already exists: {out}")
                print(f"{args.token} id={ids[0]}")
                return
        else:
            print(f"prepared base already exists: {out}")
            print(f"{args.token} id={ids[0]}")
            return

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    old_len = len(tokenizer)
    added = tokenizer.add_special_tokens({"additional_special_tokens": [args.token]})
    ids = tokenizer.encode(args.token, add_special_tokens=False)
    if len(ids) != 1:
        raise RuntimeError(f"Failed to add {args.token!r} as a single token: {ids}")

    model_cls = get_model_class(args.base)
    model = model_cls.from_pretrained(
        args.base,
        trust_remote_code=True,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    if added:
        model.resize_token_embeddings(len(tokenizer))
    model.config.vocab_size = len(tokenizer)

    out.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(out)
    model.config.save_pretrained(out)
    if model.can_generate():
        model.generation_config.save_pretrained(out)
    state_dict = {
        key: tensor.detach().cpu().contiguous()
        for key, tensor in model.state_dict().items()
    }
    save_file(state_dict, out / "model.safetensors", metadata={"format": "pt"})

    print(f"saved prepared base: {out}")
    print(f"old_vocab={old_len} new_vocab={len(tokenizer)} added={added}")
    print(f"{args.token} id={ids[0]}")


if __name__ == "__main__":
    main()
