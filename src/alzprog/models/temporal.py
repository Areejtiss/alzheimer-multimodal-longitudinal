"""Temporal encoders over variable-length, irregularly spaced visit sequences.

All encoders take visit representations ``h [B, T, d]``, a visit mask ``[B, T]``
(valid visits left-aligned) and the time to the anchor ``dt [B, T]`` in years,
and return the subject representation at the anchor visit ``[B, d]``.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class TimeEncoding(nn.Module):
    """Learned encoding of the (irregular) time gap to the anchor visit."""

    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, d_model), nn.Tanh(), nn.Linear(d_model, d_model))

    def forward(self, dt: torch.Tensor) -> torch.Tensor:
        return self.net(dt.unsqueeze(-1))


def _lengths(visit_mask: torch.Tensor) -> torch.Tensor:
    return visit_mask.sum(dim=1).long()


def gather_last(h: torch.Tensor, visit_mask: torch.Tensor) -> torch.Tensor:
    idx = (_lengths(visit_mask) - 1).clamp(min=0)
    out = h[torch.arange(h.size(0)), idx]
    return out * (_lengths(visit_mask) > 0).unsqueeze(-1)


class GRUTemporal(nn.Module):
    """Default: GRU on [visit representation + time encoding]; few parameters, stable on small N."""

    def __init__(self, d_model: int, dropout: float = 0.1, **_):
        super().__init__()
        self.time = TimeEncoding(d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, visit_mask, dt):
        lengths = _lengths(visit_mask)
        z = self.drop(h + self.time(dt))
        has = lengths > 0
        out = torch.zeros(h.size(0), h.size(2), device=h.device, dtype=h.dtype)
        if has.any():
            packed = pack_padded_sequence(z[has], lengths[has].cpu(), batch_first=True, enforce_sorted=False)
            _, last = self.gru(packed)
            out[has] = last[-1]
        return out


class TransformerTemporal(nn.Module):
    """Ablation: self-attention over visits; the anchor visit token is read out."""

    def __init__(self, d_model: int, dropout: float = 0.1, n_heads: int = 4, **_):
        super().__init__()
        self.time = TimeEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 2 * d_model, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)

    def forward(self, h, visit_mask, dt):
        valid = visit_mask > 0
        empty = ~valid.any(dim=1)
        pad = ~(valid | empty.unsqueeze(1))
        z = self.encoder(h + self.time(dt), src_key_padding_mask=pad)
        return gather_last(z, visit_mask)


class MeanTemporal(nn.Module):
    """Ablation: average over visits (order-agnostic) plus time encoding."""

    def __init__(self, d_model: int, **_):
        super().__init__()
        self.time = TimeEncoding(d_model)

    def forward(self, h, visit_mask, dt):
        w = visit_mask.unsqueeze(-1)
        return ((h + self.time(dt)) * w).sum(1) / w.sum(1).clamp(min=1.0)


class LastTemporal(nn.Module):
    """Static baseline: use the anchor visit only."""

    def __init__(self, d_model: int, **_):
        super().__init__()

    def forward(self, h, visit_mask, dt):
        return gather_last(h, visit_mask)


TEMPORAL = {"gru": GRUTemporal, "transformer": TransformerTemporal, "mean": MeanTemporal, "last": LastTemporal}
