"""Run the existing (Qwen-format) PatientLM evaluation scripts on the Llama-3.1 PatientLM.

The evaluation scripts serialize PatientLM prompts with Qwen chat markers. Rather than
editing every script, we wrap the tokenizer of the Llama PatientLM so that each prompt
is rewritten into the exact Llama-3.1 serialization used in training
(code/experiments/cross_family/patientlm_dataset_llama31.py) right before tokenization, and the decoded output
is mapped back so the scripts' Qwen-specific cleaning/stop logic keeps working:

  <|im_start|>system\\n      -> <|begin_of_text|><|start_header_id|>system<|end_header_id|>\\n\\n
  <|im_start|>{role}\\n      -> <|start_header_id|>{role}<|end_header_id|>\\n\\n
  <|im_end|>\\n  /  <|im_end|> -> <|eot_id|>
  <think>\\n\\n</think>\\n\\n  -> ''   (Qwen-only empty thinking block)
  decode: <|eot_id|> -> <|im_end|>, <|end_of_text|> -> <|endoftext|>
  convert_tokens_to_ids('<|im_end|>') -> id of <|eot_id|>

PPL uses the Llama dataset class directly (patientlm_dataset.PatientLMDataset is replaced
by PatientLMDatasetLlama31), so the supervised tokens are exactly the training ones.

Only tokenizers loaded from LLAMA_PATIENTLM (env PATIENTLM_LLAMA_PATH) are wrapped.

Usage (from the repository root):
    PATIENTLM_LLAMA_PATH=code/training/merged/patientlm_llama31 \
        python code/experiments/cross_family/llama31_compat.py code/evaluation/scripts/<script>.py [args...]
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN_DIR = str(HERE.parents[1] / "training")
LLAMA_PATIENTLM = os.environ.get("PATIENTLM_LLAMA_PATH", "code/training/merged/patientlm_llama31")

BOS = "<|begin_of_text|>"
EOT = "<|eot_id|>"
THINKING_EMPTY = "<think>\n\n</think>\n\n"
_ROLE_RE = re.compile(r"<\|im_start\|>(system|user|assistant)\n")


def qwen_to_llama(text: str) -> str:
    if "<|im_start|>" not in text and "<|im_end|>" not in text and THINKING_EMPTY not in text:
        return text
    text = text.replace(THINKING_EMPTY, "")
    text = text.replace("<|im_end|>\n", EOT).replace("<|im_end|>", EOT)

    def role(m: re.Match) -> str:
        r = m.group(1)
        head = f"<|start_header_id|>{r}<|end_header_id|>\n\n"
        return (BOS + head) if (r == "system" and m.start() == 0) else head

    return _ROLE_RE.sub(role, text)


def llama_to_qwen_out(text: str) -> str:
    return text.replace(EOT, "<|im_end|>").replace("<|end_of_text|>", "<|endoftext|>")


class LlamaPatientTokenizer:
    """Delegating wrapper; only text in/out is translated."""

    def __init__(self, inner):
        object.__setattr__(self, "_inner", inner)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        setattr(self._inner, name, value)

    def __len__(self):
        return len(self._inner)

    @staticmethod
    def _conv(text):
        if isinstance(text, str):
            return qwen_to_llama(text)
        if isinstance(text, (list, tuple)) and text and isinstance(text[0], str):
            return [qwen_to_llama(t) for t in text]
        return text

    def encode(self, text, *args, **kwargs):
        return self._inner.encode(self._conv(text), *args, **kwargs)

    def __call__(self, text=None, *args, **kwargs):
        return self._inner(self._conv(text), *args, **kwargs)

    def decode(self, *args, **kwargs):
        return llama_to_qwen_out(self._inner.decode(*args, **kwargs))

    def batch_decode(self, *args, **kwargs):
        return [llama_to_qwen_out(t) for t in self._inner.batch_decode(*args, **kwargs)]

    def convert_tokens_to_ids(self, tokens):
        if tokens == "<|im_end|>":
            tokens = EOT
        elif isinstance(tokens, list):
            tokens = [EOT if t == "<|im_end|>" else t for t in tokens]
        return self._inner.convert_tokens_to_ids(tokens)

    def apply_chat_template(self, *args, **kwargs):  # not used on PatientLM paths
        raise RuntimeError("apply_chat_template called on the Llama PatientLM tokenizer wrapper")


def _is_llama_patientlm(path) -> bool:
    try:
        return Path(str(path)).resolve() == Path(LLAMA_PATIENTLM).resolve()
    except Exception:
        return False


def install() -> None:
    import transformers

    orig = transformers.AutoTokenizer.from_pretrained.__func__

    def from_pretrained(cls, path, *args, **kwargs):
        tok = orig(cls, path, *args, **kwargs)
        if _is_llama_patientlm(path):
            if tok.pad_token_id is None:
                tok.pad_token = EOT
            print(f"[llama31_compat] wrapped tokenizer for {path}", flush=True)
            return LlamaPatientTokenizer(tok)
        return tok

    transformers.AutoTokenizer.from_pretrained = classmethod(from_pretrained)

    # PPL: use the Llama dataset class (exact training serialization / loss mask).
    for path in (TRAIN_DIR, str(HERE)):
        if path not in sys.path:
            sys.path.insert(0, path)
    try:
        import omegaconf  # noqa: F401
    except ModuleNotFoundError:
        import types

        sys.modules["omegaconf"] = types.SimpleNamespace(ListConfig=list)
    import patientlm_dataset
    from patientlm_dataset_llama31 import PatientLMDatasetLlama31

    patientlm_dataset.PatientLMDataset = PatientLMDatasetLlama31


if __name__ == "__main__":
    # Usage: python llama31_compat.py <script.py> [args...]
    import runpy

    install()
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, str(Path(script).resolve().parent))
    runpy.run_path(script, run_name="__main__")
