"""
VeRL SFT dataset for medical assistant distillation.

This class matches the tensor contract used by code/training/patientlm_sft_trainer.py:
  - input_ids
  - attention_mask
  - position_ids
  - segment_label
  - loss_mask

It reuses train/patientlm_loss.py, where SEG_USER=1 is the optimized segment.
For this distillation dataset, SEG_USER labels assistant doctor-response tokens.
"""

import json
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer


SEG_IGNORE = 0
SEG_USER = 1


class MedicalAssistantDistillDataset(Dataset):
    """
    parquet schema:
      - id: str
      - messages_json: JSON-encoded chat messages

    messages:
      [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
      ]
    """

    def __init__(
        self,
        parquet_files,
        tokenizer: PreTrainedTokenizer,
        config,
        processor=None,
        max_samples: int = -1,
    ):
        import pandas as pd
        from omegaconf import ListConfig

        config = config or {}
        self.tokenizer = tokenizer
        self.max_length = int(config.get("max_length", 4096))
        self.truncation = str(config.get("truncation", "right"))
        self.pad_mode = str(config.get("pad_mode", "no_padding"))
        self.messages_json_key = str(config.get("messages_json_key", "messages_json"))
        self.loss_message_indices_json_key = str(
            config.get("loss_message_indices_json_key", "loss_message_indices_json")
        )
        self._token_cache: Dict[str, List[int]] = {}

        if not isinstance(parquet_files, (list, ListConfig)):
            parquet_files = [parquet_files]

        dfs = [pd.read_parquet(p) for p in parquet_files]
        self.df = pd.concat(dfs, ignore_index=True)
        if max_samples > 0 and max_samples < len(self.df):
            self.df = self.df.iloc[:max_samples].reset_index(drop=True)

        self._indices = list(range(len(self.df)))
        print(f"MedicalAssistantDistillDataset: loaded {len(self.df)} samples")

    def _encode(self, text: str) -> List[int]:
        if not text:
            return []
        if text not in self._token_cache:
            self._token_cache[text] = self.tokenizer.encode(text, add_special_tokens=False)
        return self._token_cache[text]

    @staticmethod
    def _validate_messages(messages: Any) -> List[Dict[str, str]]:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        out: List[Dict[str, str]] = []
        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict):
                raise ValueError(f"message {idx} is not an object")
            role = msg.get("role")
            content = msg.get("content")
            if role not in {"system", "user", "assistant"}:
                raise ValueError(f"bad role at message {idx}: {role}")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"empty content at message {idx}")
            out.append({"role": role, "content": content.strip()})
        return out

    @staticmethod
    def _loss_message_indices(row: Dict[str, Any], key: str) -> set[int] | None:
        raw = row.get(key)
        if raw is None:
            return None
        if not isinstance(raw, str):
            try:
                import math

                if isinstance(raw, float) and math.isnan(raw):
                    return None
            except TypeError:
                pass
            raise ValueError(f"bad {key}: expected JSON string, got {type(raw)}")
        raw = raw.strip()
        if not raw:
            return None
        indices = json.loads(raw)
        if not isinstance(indices, list) or not indices:
            raise ValueError(f"bad {key}: expected non-empty JSON list")
        out = set()
        for idx in indices:
            if not isinstance(idx, int):
                raise ValueError(f"bad {key}: non-integer index {idx!r}")
            out.add(idx)
        return out

    def _build_chat_tokens(
        self,
        messages: List[Dict[str, str]],
        loss_message_indices: set[int] | None,
    ) -> tuple[List[int], List[int]]:
        ids: List[int] = []
        seg: List[int] = []

        for msg_idx, msg in enumerate(messages):
            role = msg["role"]
            content = msg["content"]
            header_ids = self._encode(f"<|im_start|>{role}\n")
            content_ids = self._encode(content)
            end_ids = self._encode("<|im_end|>\n")

            ids.extend(header_ids)
            seg.extend([SEG_IGNORE] * len(header_ids))

            if loss_message_indices is None:
                trainable = role == "assistant"
            else:
                trainable = role == "assistant" and msg_idx in loss_message_indices
            trainable_seg = SEG_USER if trainable else SEG_IGNORE
            ids.extend(content_ids)
            seg.extend([trainable_seg] * len(content_ids))

            ids.extend(end_ids)
            seg.extend([trainable_seg] * len(end_ids))

        return ids, seg

    def _truncate(self, input_ids: List[int], segment_label: List[int]) -> tuple[List[int], List[int]]:
        if len(input_ids) <= self.max_length:
            return input_ids, segment_label
        if self.truncation == "left":
            return input_ids[-self.max_length :], segment_label[-self.max_length :]
        return input_ids[: self.max_length], segment_label[: self.max_length]

    def _build_sample(self, row: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        messages = self._validate_messages(json.loads(row[self.messages_json_key]))
        loss_message_indices = self._loss_message_indices(row, self.loss_message_indices_json_key)
        input_ids_list, segment_label_list = self._build_chat_tokens(messages, loss_message_indices)
        input_ids_list, segment_label_list = self._truncate(input_ids_list, segment_label_list)

        if not any(x == SEG_USER for x in segment_label_list):
            raise ValueError(f"sample has no assistant trainable tokens: {row.get('id')}")

        input_ids = torch.tensor(input_ids_list, dtype=torch.long)
        segment_label = torch.tensor(segment_label_list, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        position_ids = torch.arange(input_ids.shape[0], dtype=torch.long)
        loss_mask = (segment_label == SEG_USER).long()

        if self.pad_mode == "right":
            pad_len = self.max_length - input_ids.shape[0]
            if pad_len > 0:
                pad_id = self.tokenizer.pad_token_id or 0
                input_ids = F.pad(input_ids, (0, pad_len), value=pad_id)
                attention_mask = F.pad(attention_mask, (0, pad_len), value=0)
                position_ids = F.pad(position_ids, (0, pad_len), value=0)
                segment_label = F.pad(segment_label, (0, pad_len), value=SEG_IGNORE)
                loss_mask = F.pad(loss_mask, (0, pad_len), value=0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "segment_label": segment_label,
            "loss_mask": loss_mask,
        }

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        df_idx = self._indices[item]
        return self._build_sample(self.df.iloc[df_idx].to_dict())
