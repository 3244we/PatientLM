"""
userlm_dataset.py

UserLM SFT dataset for the system-prompt-only ablation.

Compared with PatientLMDataset:
- The system message is exactly the generated userlm_system_prompt.
- No controller/runtime state blocks are added.
- The model is trained only on user utterance tokens; assistant text remains
  context history.
- Optionally, rows marked has_natural_ending train a final
  <|endconversation|> user turn so termination can be evaluated.
"""

import json

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from patientlm_dataset import SEG_IGNORE, SEG_USER


class UserLMDataset(Dataset):
    """
    parquet schema:
      - id: str
      - system_prompt: str  (generated UserLM prompt)
      - turns_json: str     (JSON list with user_text / assistant_text)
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
        self.max_length = config.get("max_length", 4096)
        self.truncation = config.get("truncation", "right")
        self.pad_mode = config.get("pad_mode", "no_padding")
        self.train_end_token = bool(config.get("train_end_token", False))
        self.end_token = config.get("end_token", "<|endconversation|>")

        if not isinstance(parquet_files, (list, ListConfig)):
            parquet_files = [parquet_files]

        dfs = [pd.read_parquet(p) for p in parquet_files]
        self.df = pd.concat(dfs, ignore_index=True)

        if max_samples > 0 and max_samples < len(self.df):
            self.df = self.df.iloc[:max_samples].reset_index(drop=True)

        print(f"UserLMDataset: loaded {len(self.df)} samples")

        self._indices: list[int] = list(range(len(self.df)))
        self._token_cache: dict[str, list[int]] = {}

    def _encode(self, text: str) -> list[int]:
        if not text:
            return []
        if text not in self._token_cache:
            self._token_cache[text] = self.tokenizer.encode(
                text, add_special_tokens=False
            )
        return self._token_cache[text]

    def _build_turn_tokens(self, turn: dict) -> tuple[list[int], list[int]]:
        ids: list[int] = []
        labels: list[int] = []

        trainable = bool(turn.get("trainable", True))
        user_seg = SEG_USER if trainable else SEG_IGNORE

        def _extend(tok_ids: list[int], seg: int) -> None:
            ids.extend(tok_ids)
            labels.extend([seg] * len(tok_ids))

        user_text = turn.get("user_text") or ""
        assistant_text = turn.get("assistant_text") or ""

        _extend(self._encode("<|im_start|>user\n"), SEG_IGNORE)
        if user_text:
            _extend(self._encode(user_text), user_seg)
            _extend(self._encode("<|im_end|>\n"), user_seg)
        else:
            _extend(self._encode("<|im_end|>\n"), SEG_IGNORE)

        if assistant_text:
            assistant = f"<|im_start|>assistant\n{assistant_text}<|im_end|>\n"
            _extend(self._encode(assistant), SEG_IGNORE)

        return ids, labels

    def _build_sample(self, row: dict) -> dict:
        system_prompt = row["system_prompt"]
        turns = json.loads(row["turns_json"])

        sys_text = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        sys_ids = self._encode(sys_text)
        sys_labels = [SEG_IGNORE] * len(sys_ids)

        # A final terminate turn contains no user utterance. By default it is
        # controller metadata and is omitted. The end-token ablation turns the
        # row-level natural-ending flag into a supervised user turn.
        real_turns = [
            t
            for t in turns
            if (t.get("user_text") or "").strip()
            or (t.get("assistant_text") or "").strip()
        ]
        if self.train_end_token and bool(row.get("has_natural_ending")):
            real_turns.append(
                {
                    "user_text": self.end_token,
                    "assistant_text": "",
                    "trainable": True,
                }
            )

        turn_segments: list[tuple[list[int], list[int]]] = [
            self._build_turn_tokens(t) for t in real_turns
        ]

        budget = self.max_length - len(sys_ids)
        included_ids: list[int] = []
        included_labels: list[int] = []

        for t_ids, t_labels in turn_segments:
            if len(included_ids) + len(t_ids) <= budget:
                included_ids.extend(t_ids)
                included_labels.extend(t_labels)
            else:
                break

        all_ids = sys_ids + included_ids
        all_labels = sys_labels + included_labels

        if len(all_ids) > self.max_length:
            all_ids = all_ids[: self.max_length]
            all_labels = all_labels[: self.max_length]

        input_ids = torch.tensor(all_ids, dtype=torch.long)
        segment_label = torch.tensor(all_labels, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        position_ids = torch.arange(len(all_ids), dtype=torch.long)
        loss_mask = (segment_label == SEG_USER).long()

        if self.pad_mode == "right":
            seq_len = len(all_ids)
            pad_len = self.max_length - seq_len
            if pad_len > 0:
                pad_id = self.tokenizer.pad_token_id or 0
                input_ids = F.pad(input_ids, (0, pad_len), value=pad_id)
                attention_mask = F.pad(attention_mask, (0, pad_len), value=0)
                segment_label = F.pad(segment_label, (0, pad_len), value=SEG_IGNORE)
                loss_mask = F.pad(loss_mask, (0, pad_len), value=0)
                position_ids = F.pad(position_ids, (0, pad_len), value=0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "segment_label": segment_label,
            "loss_mask": loss_mask,
        }

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, item: int) -> dict:
        df_idx = self._indices[item]
        row = self.df.iloc[df_idx].to_dict()
        return self._build_sample(row)
