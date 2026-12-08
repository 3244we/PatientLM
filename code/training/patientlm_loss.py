"""
patientlm_loss.py

Patient-only SFT loss for PatientLM.

Action is externally controlled, so this loss only optimizes patient utterance
(tokens labeled SEG_USER).
"""

import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode

SEG_USER = 1


def patientlm_sft_loss(config, model_output, data: TensorDict, dp_group=None):
    """
    Single-objective patient generation loss.

    config fields:
      - user_loss_weight: float, default 1.0
    """
    user_loss_weight = (
        getattr(config, "user_loss_weight", 1.0) if config is not None else 1.0
    )

    pad_mode = tu.get_non_tensor_data(
        data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING
    )

    log_prob = model_output["log_probs"]

    if pad_mode == DatasetPadMode.NO_PADDING:
        log_prob_flat = log_prob.values()
        seg_label = _shift_flatten_labels(
            data["segment_label"], pad_mode=pad_mode, pad_value=0
        )
    else:
        log_prob_flat = log_prob.reshape(-1)
        seg_label = _shift_flatten_labels(
            data["segment_label"], pad_mode=pad_mode, pad_value=0
        )

    user_mask = seg_label == SEG_USER
    token_nll = -log_prob_flat

    L_user = _safe_weighted_mean(token_nll, user_mask.float())
    L_total = user_loss_weight * L_user

    metrics = {
        "train/loss_user": L_user.item(),
        "train/user_loss_weight": float(user_loss_weight),
        "train/n_user_tokens": user_mask.sum().item(),
    }

    return L_total, metrics


def _shift_flatten_labels(labels: torch.Tensor, pad_mode: str, pad_value: int) -> torch.Tensor:
    if pad_mode == DatasetPadMode.NO_PADDING:
        shifted = []
        for seq in labels.unbind():
            out = torch.full_like(seq, pad_value)
            if seq.numel() > 1:
                out[:-1] = seq[1:]
            shifted.append(out)
        if not shifted:
            return torch.empty(0, device=labels.device, dtype=torch.long)
        return torch.cat(shifted, dim=0)

    out = torch.full_like(labels, pad_value)
    if labels.shape[-1] > 1:
        out[:, :-1] = labels[:, 1:]
    return out.reshape(-1)


def _safe_weighted_mean(values: torch.Tensor, weights: torch.Tensor, eps: float = 1e-8):
    denom = weights.sum()
    if denom < eps:
        return (values * 0.0).sum()
    return (values * weights).sum() / denom
