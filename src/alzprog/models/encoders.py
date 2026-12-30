"""Per-modality encoders: one small MLP per modality, applied at every visit."""

from __future__ import annotations

import torch
from torch import nn


class ModalityEncoder(nn.Module):
    """Encode one modality block of one visit into a ``d_model`` token.

    The input is the concatenation ``[values, feature_mask]`` so that the network
    can tell "measured value 0 (= cohort mean after z-scoring)" from "not measured".
    """

    def __init__(self, n_features: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        hidden = max(2 * d_model, 2 * n_features)
        self.net = nn.Sequential(
            nn.Linear(2 * n_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x, mask: [..., n_features] -> [..., d_model]"""
        return self.net(torch.cat([x * mask, mask], dim=-1))
