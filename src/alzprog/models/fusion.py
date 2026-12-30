"""Fusion of the modality tokens of one visit.

``AttentionFusion`` runs masked multi-head self-attention across the modality tokens,
so each modality can be read in the context of the others (cross-modal interaction
effects, Wang et al. 2024), then pools the available tokens. A missing modality is
removed from the attention through the key padding mask; nothing is imputed.
"""

from __future__ import annotations

import torch
from torch import nn


def masked_mean(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """tokens [B, M, d], mask [B, M] -> [B, d]; rows with no valid token give zeros."""
    w = mask.unsqueeze(-1)
    return (tokens * w).sum(1) / w.sum(1).clamp(min=1.0)


class MeanFusion(nn.Module):
    """Ablation: average of the available modality tokens (no interactions)."""

    def __init__(self, d_model: int, n_modalities: int, **_):
        super().__init__()
        self.last_attention: torch.Tensor | None = None

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return masked_mean(tokens, mask)


class AttentionFusion(nn.Module):
    def __init__(self, d_model: int, n_modalities: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.type_embedding = nn.Parameter(torch.randn(n_modalities, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d_model, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.last_attention: torch.Tensor | None = None  # [B, M] pooled attention, for inspection

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """tokens [B, M, d], mask [B, M] (1 = available) -> [B, d]"""
        valid = mask > 0
        empty = ~valid.any(dim=1)
        # Rows without any modality (padding visits): unmask everything to avoid NaN softmax,
        # their output is zeroed below.
        key_padding = ~(valid | empty.unsqueeze(1))
        h = tokens + self.type_embedding.unsqueeze(0)
        a, weights = self.attn(h, h, h, key_padding_mask=key_padding, need_weights=True)
        h = self.norm1(h + a)
        h = self.norm2(h + self.ff(h))
        out = masked_mean(h, mask)
        self.last_attention = (weights.mean(dim=1) * mask).detach()
        return out * (~empty).unsqueeze(-1)
