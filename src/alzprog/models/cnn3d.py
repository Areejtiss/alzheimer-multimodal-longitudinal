"""Optional 3D-CNN encoder for raw MRI volumes (extension, after Rahim et al. 2022).

The default pipeline uses FreeSurfer regional volumes: with ~800 MCI subjects a
3D CNN trained from scratch overfits and is slow on CPU. This module is ready for
when skull-stripped, registered NIfTI volumes are available (``pip install -e .[imaging]``):
it maps ``[B, T, 1, D, H, W]`` to visit tokens ``[B, T, d_model]`` that can replace
or complement the ``mri`` token of ``MultimodalLongitudinalNet``.
"""

from __future__ import annotations

import torch
from torch import nn


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm3d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv3d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm3d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool3d(2),
    )


class MRIVolumeEncoder(nn.Module):
    def __init__(self, d_model: int = 32, channels: tuple[int, ...] = (8, 16, 32, 64), dropout: float = 0.2):
        super().__init__()
        layers, c_in = [], 1
        for c in channels:
            layers.append(_block(c_in, c))
            c_in = c
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool3d(1), nn.Flatten())
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(c_in, d_model), nn.LayerNorm(d_model))

    def forward(self, volumes: torch.Tensor) -> torch.Tensor:
        """volumes [B, T, 1, D, H, W] (or [B, 1, D, H, W]) -> [B, T, d] (or [B, d])"""
        if volumes.dim() == 5:
            return self.proj(self.features(volumes))
        b, t = volumes.shape[:2]
        z = self.proj(self.features(volumes.flatten(0, 1)))
        return z.reshape(b, t, -1)
