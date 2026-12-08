"""
patientlm_dataset_llama31.py

Llama-3.1 variant of PatientLMDataset (cross-family patient model).

Identical sample construction to code/training/patientlm_dataset.PatientLMDataset
(same controller-state blocks, same turn-level truncation, same loss on
patient utterance + end-of-turn token only). Only the chat markers differ:

  Qwen3.5                         Llama-3.1
  <|im_start|>{role}\n            <|start_header_id|>{role}<|end_header_id|>\n\n
  <|im_end|>\n                    <|eot_id|>
  (no BOS)                        <|begin_of_text|> at sequence start
  <think>\n\n</think>\n\n         dropped (Qwen-specific empty thinking block)
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
from patientlm_dataset import (  # noqa: E402
    ACTION_END,
    ACTION_START,
    CONTROLLER_PREAMBLE,
    INFO_END,
    INFO_START,
    NODE_CTX_END,
    NODE_CTX_START,
    SEG_IGNORE,
    SEG_USER,
    STACK_END,
    STACK_START,
    PatientLMDataset,
)

BOS = "<|begin_of_text|>"
EOT = "<|eot_id|>"


def _header(role: str) -> str:
    return f"<|start_header_id|>{role}<|end_header_id|>\n\n"


class PatientLMDatasetLlama31(PatientLMDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Chat markers must map to single special tokens, otherwise the
        # serialization silently differs from the model's chat format.
        for tok in (BOS, EOT, "<|start_header_id|>", "<|end_header_id|>"):
            ids = self.tokenizer.encode(tok, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"{tok!r} is not a single token: {ids}")
            if tok in CONTROLLER_PREAMBLE:
                raise ValueError(f"CONTROLLER_PREAMBLE contains {tok!r}")

    def _build_turn_tokens(self, turn: dict) -> tuple[list[int], list[int]]:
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

        _extend(self._encode(ACTION_START), SEG_IGNORE)
        _extend(self._encode(action), SEG_IGNORE)
        _extend(self._encode(ACTION_END), SEG_IGNORE)

        info_text = self._extract_node_content(turn) if action == "pop" else ""
        _extend(self._encode(INFO_START + info_text + INFO_END), SEG_IGNORE)

        # Patient utterance target (loss on text + <|eot_id|>, as on <|im_end|> for Qwen)
        user_text = turn.get("user_text") or ""
        _extend(self._encode(_header("user")), SEG_IGNORE)
        if action != "terminate" and user_text:
            _extend(self._encode(user_text), user_seg)
        user_end_seg = user_seg if action != "terminate" else SEG_IGNORE
        _extend(self._encode(EOT), user_end_seg)

        assistant_text = turn.get("assistant_text") or ""
        if action != "terminate" and assistant_text:
            _extend(self._encode(_header("assistant") + assistant_text + EOT), SEG_IGNORE)

        return ids, labels

    def _build_sample(self, row: dict) -> dict:
        system_prompt = row["system_prompt"]
        turns = json.loads(row["turns_json"])

        sys_text = BOS + _header("system") + CONTROLLER_PREAMBLE + system_prompt + EOT
        sys_ids = self._encode(sys_text)
        sys_labels = [SEG_IGNORE] * len(sys_ids)

        has_terminate = bool(turns) and turns[-1].get("action") == "terminate"
        real_turns = turns[:-1] if has_terminate else turns
        orig_terminate = turns[-1] if has_terminate else None

        turn_segments = [self._build_turn_tokens(t) for t in real_turns]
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

        all_ids = (sys_ids + included_ids + term_ids)[: self.max_length]
        all_labels = (sys_labels + included_labels + term_labels)[: self.max_length]

        input_ids = torch.tensor(all_ids, dtype=torch.long)
        segment_label = torch.tensor(all_labels, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        position_ids = torch.arange(len(all_ids), dtype=torch.long)
        loss_mask = (segment_label == SEG_USER).long()

        if self.pad_mode == "right":
            pad_len = self.max_length - len(all_ids)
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
