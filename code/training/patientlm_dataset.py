"""
patientlm_dataset.py

PatientLM patient-only SFT dataset.

Design goal:
- Action decisions are made by an external controller (aligned with
  data_generation/eval_controller_node_ctrl.py pre-turn control).
- This dataset keeps controller state (<node_context>/<stack>/<action>/<info>)
  as input context, but only supervises patient utterance generation.

Per-turn training behavior:
- Keep/pop/terminate action text is provided as context only (no loss).
- Only patient user text tokens are supervised.
- assistant_text remains context only.
"""

import json

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

# Segment labels
SEG_IGNORE = 0
SEG_USER = 1
# Compatibility only: action supervision is disabled in patient-only training.
SEG_ACTION = 2

# Dialogue structure markers (plain text)
STACK_START = "<stack>\n"
STACK_END = "\n</stack>\n"
ACTION_START = "<action>\n"
ACTION_END = "\n</action>\n"
INFO_START = "<info>\n"
INFO_END = "\n</info>\n"
THINKING_EMPTY = "<think>\n\n</think>\n\n"
NODE_CTX_START = "<node_context>\n"
NODE_CTX_END = "\n</node_context>\n"

# Patient-only system preamble
CONTROLLER_PREAMBLE = (
    "# Task\n"
    "You are a patient simulator.\n"
    "For each turn, an external controller provides runtime state blocks: "
    "<node_context>, <stack>, <action>, and <info>.\n"
    "Use this state and dialogue history to produce only the patient's next "
    "utterance.\n"
    "If action is terminate, output no patient utterance for that turn.\n"
    "\n---\n\n"
    "# Role play\n"
)


class PatientLMDataset(Dataset):
    """
    parquet schema:
      - id: str
      - system_prompt: str
      - turns_json: str (JSON list)

    Each turn may contain:
      - stack_before / stack_before_structured
      - action: "pop" | "keep" | "terminate"  (external controller decision)
      - action_target / node_content
      - user_text / assistant_text
      - controller_prompt
      - trainable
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

        if not isinstance(parquet_files, (list, ListConfig)):
            parquet_files = [parquet_files]

        dfs = [pd.read_parquet(p) for p in parquet_files]
        self.df = pd.concat(dfs, ignore_index=True)

        if max_samples > 0 and max_samples < len(self.df):
            self.df = self.df.iloc[:max_samples].reset_index(drop=True)

        print(f"PatientLMDataset: loaded {len(self.df)} samples")

        self._indices: list[int] = list(range(len(self.df)))
        self._token_cache: dict[str, list[int]] = {}

        # Avoid accidental special-token pollution inside preamble
        forbidden = []
        for tok in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
            ids = self.tokenizer.encode(tok, add_special_tokens=False)
            if len(ids) == 1 and tok in CONTROLLER_PREAMBLE:
                forbidden.append(tok)
        if forbidden:
            raise ValueError(
                "CONTROLLER_PREAMBLE contains forbidden special token(s): "
                f"{forbidden}."
            )

    def _encode(self, text: str) -> list[int]:
        if not text:
            return []
        if text not in self._token_cache:
            self._token_cache[text] = self.tokenizer.encode(
                text, add_special_tokens=False
            )
        return self._token_cache[text]

    @staticmethod
    def _format_stack(turn: dict) -> str:
        structured = turn.get("stack_before_structured")
        if isinstance(structured, list) and structured:
            return json.dumps(structured, ensure_ascii=False)
        return json.dumps(turn.get("stack_before", []) or [], ensure_ascii=False)

    @staticmethod
    def _extract_node_content(turn: dict) -> str:
        val = turn.get("action_target")
        if val:
            return str(val)
        val = turn.get("node_content")
        return str(val) if val else ""

    def _build_turn_tokens(self, turn: dict) -> tuple[list[int], list[int]]:
        """
        Encode one turn into (token_ids, segment_labels).
        Only patient utterance tokens are labeled SEG_USER.
        """
        ids: list[int] = []
        labels: list[int] = []

        action = str(turn.get("action") or "keep")
        trainable = bool(turn.get("trainable", True))
        user_seg = SEG_USER if trainable else SEG_IGNORE

        def _extend(tok_ids: list[int], seg: int) -> None:
            ids.extend(tok_ids)
            labels.extend([seg] * len(tok_ids))

        node_ctx = str(turn.get("controller_prompt") or "").strip()
        if node_ctx:
            _extend(self._encode(f"{NODE_CTX_START}{node_ctx}{NODE_CTX_END}"), SEG_IGNORE)

        stack_block = STACK_START + self._format_stack(turn) + STACK_END
        _extend(self._encode(stack_block), SEG_IGNORE)

        # External action decision is context only.
        _extend(self._encode(ACTION_START), SEG_IGNORE)
        _extend(self._encode(action), SEG_IGNORE)
        _extend(self._encode(ACTION_END), SEG_IGNORE)

        info_text = self._extract_node_content(turn) if action == "pop" else ""
        info_block = INFO_START + info_text + INFO_END
        _extend(self._encode(info_block), SEG_IGNORE)

        _extend(self._encode(THINKING_EMPTY), SEG_IGNORE)

        # Patient utterance target
        user_text = turn.get("user_text") or ""
        _extend(self._encode("<|im_start|>user\n"), SEG_IGNORE)
        if action != "terminate" and user_text:
            _extend(self._encode(user_text), user_seg)
        user_end_seg = user_seg if action != "terminate" else SEG_IGNORE
        _extend(self._encode("<|im_end|>\n"), user_end_seg)

        # Assistant text as history context only
        assistant_text = turn.get("assistant_text") or ""
        if action != "terminate" and assistant_text:
            asst = f"<|im_start|>assistant\n{assistant_text}<|im_end|>\n"
            _extend(self._encode(asst), SEG_IGNORE)

        return ids, labels

    def _build_sample(self, row: dict) -> dict:
        system_prompt = row["system_prompt"]
        turns = json.loads(row["turns_json"])

        sys_body = CONTROLLER_PREAMBLE + system_prompt
        sys_text = f"<|im_start|>system\n{sys_body}<|im_end|>\n"
        sys_ids = self._encode(sys_text)
        sys_labels = [SEG_IGNORE] * len(sys_ids)

        has_terminate = bool(turns) and turns[-1].get("action") == "terminate"
        real_turns = turns[:-1] if has_terminate else turns
        orig_terminate = turns[-1] if has_terminate else None

        turn_segments: list[tuple[list[int], list[int]]] = [
            self._build_turn_tokens(t) for t in real_turns
        ]

        budget = self.max_length - len(sys_ids)

        included_ids: list[int] = []
        included_labels: list[int] = []
        last_included = -1

        for i, (t_ids, t_labels) in enumerate(turn_segments):
            if len(included_ids) + len(t_ids) <= budget:
                included_ids.extend(t_ids)
                included_labels.extend(t_labels)
                last_included = i
            else:
                break

        term_ids: list[int] = []
        term_labels: list[int] = []
        all_included = last_included == len(real_turns) - 1
        if has_terminate and all_included and orig_terminate is not None:
            cand_ids, cand_labels = self._build_turn_tokens(orig_terminate)
            if len(sys_ids) + len(included_ids) + len(cand_ids) <= self.max_length:
                term_ids, term_labels = cand_ids, cand_labels

        all_ids = sys_ids + included_ids + term_ids
        all_labels = sys_labels + included_labels + term_labels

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
