"""Multimodal longitudinal network (MMLN).

    per visit t:   modality m  --MLP_m-->  token_{t,m}
                   tokens_t    --masked cross-modal attention + pooling-->  h_t
    sequence:      [h_1..h_T] + time encoding(dt)  --GRU-->  state at t0
    head:          MLP  -->  logit of P(conversion to AD within the horizon)

Missing data is handled by masks at every level: features (encoder input),
modalities (attention key padding) and visits (packed GRU). Modality dropout in
training randomly hides available modality blocks, so the network learns not to
rely on any single one (robustness, RQ3).
"""

from __future__ import annotations

import torch
from torch import nn

from alzprog.data.dataset import FeatureLayout
from alzprog.models.encoders import ModalityEncoder
from alzprog.models.fusion import AttentionFusion, MeanFusion
from alzprog.models.temporal import TEMPORAL

FUSION = {"attention": AttentionFusion, "mean": MeanFusion}


class MultimodalLongitudinalNet(nn.Module):
    def __init__(
        self,
        layout: FeatureLayout,
        d_model: int = 32,
        fusion: str = "attention",
        temporal: str = "gru",
        n_heads: int = 4,
        dropout: float = 0.2,
        modality_dropout: float = 0.0,
    ):
        super().__init__()
        self.layout = layout
        self.slices = layout.slices
        self.modality_dropout = modality_dropout
        self.encoders = nn.ModuleDict({m: ModalityEncoder(n, d_model, dropout) for m, n in layout.sizes.items()})
        self.fusion = FUSION[fusion](d_model, len(layout.modalities), n_heads=n_heads, dropout=dropout)
        self.temporal = TEMPORAL[temporal](d_model, dropout=dropout, n_heads=n_heads)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))

    @classmethod
    def from_config(cls, layout: FeatureLayout, model_cfg: dict) -> MultimodalLongitudinalNet:
        keys = ("d_model", "fusion", "temporal", "n_heads", "dropout", "modality_dropout")
        return cls(layout, **{k: model_cfg[k] for k in keys if k in model_cfg})

    def _drop_modalities(self, mod_mask: torch.Tensor) -> torch.Tensor:
        drop = (torch.rand_like(mod_mask) < self.modality_dropout) & (mod_mask > 0)
        keep = mod_mask * (~drop)
        lost_all = (keep.sum(-1) == 0) & (mod_mask.sum(-1) > 0)  # never empty a real visit
        return torch.where(lost_all.unsqueeze(-1), mod_mask, keep)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        x, feat_mask, mod_mask = batch["x"], batch["feat_mask"], batch["mod_mask"]
        if self.training and self.modality_dropout > 0:
            mod_mask = self._drop_modalities(mod_mask)
        b, t, _ = x.shape
        tokens = []
        for j, (m, s) in enumerate(self.slices.items()):
            fm = feat_mask[..., s] * mod_mask[..., j : j + 1]
            tokens.append(self.encoders[m](x[..., s], fm))
        tokens = torch.stack(tokens, dim=2)  # [B, T, M, d]
        d = tokens.size(-1)
        visit_repr = self.fusion(tokens.reshape(b * t, -1, d), mod_mask.reshape(b * t, -1)).reshape(b, t, d)
        visit_mask = (mod_mask.sum(-1) > 0).float() * batch["visit_mask"]
        state = self.temporal(visit_repr, visit_mask, batch["dt"])
        return self.head(state).squeeze(-1)

    @torch.no_grad()
    def modality_attention(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Mean attention received by each modality at the anchor visit ([B, M]), for inspection."""
        self.eval()
        self.forward(batch)
        att = self.fusion.last_attention
        if att is None:
            return batch["mod_mask"][:, 0]
        b, t = batch["visit_mask"].shape
        att = att.reshape(b, t, -1)
        last = (batch["visit_mask"].sum(1).long() - 1).clamp(min=0)
        return att[torch.arange(b), last]
