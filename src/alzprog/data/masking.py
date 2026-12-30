"""Test-time perturbations used for the robustness study (RQ3).

All functions return new arrays (inputs are never modified) with consistent masks.
"""

from __future__ import annotations

import numpy as np

from alzprog.data.dataset import Arrays, FeatureLayout, compact_visits, refresh_masks


def drop_modality(arr: Arrays, layout: FeatureLayout, modality: str) -> Arrays:
    """Remove one modality entirely, for every subject and visit."""
    out = {k: v.copy() for k, v in arr.items()}
    out["feat_mask"][:, :, layout.slices[modality]] = 0.0
    return compact_visits(refresh_masks(out, layout))


def random_block_drop(arr: Arrays, layout: FeatureLayout, p: float, rng: np.random.Generator) -> Arrays:
    """Mask each available (subject, visit, modality) block with probability ``p``."""
    out = {k: v.copy() for k, v in arr.items()}
    drop = (rng.random(arr["mod_mask"].shape) < p) & (arr["mod_mask"] > 0)
    for j, s in enumerate(layout.slices.values()):
        out["feat_mask"][:, :, s] *= (~drop[:, :, j])[:, :, None]
    return compact_visits(refresh_masks(out, layout))


def keep_last_visits(arr: Arrays, k: int) -> Arrays:
    """Keep only the ``k`` most recent visits (k=1 -> static, anchor visit only)."""
    out = {key: v.copy() for key, v in arr.items()}
    lengths = arr["visit_mask"].sum(axis=1).astype(int)
    for i, n in enumerate(lengths):
        cut = max(n - k, 0)
        if cut:
            for key in ("x", "feat_mask", "mod_mask", "visit_mask", "dt"):
                out[key][i, :cut] = 0.0
    return compact_visits(out)


def drop_random_visits(arr: Arrays, p: float, rng: np.random.Generator) -> Arrays:
    """Drop each visit before the anchor with probability ``p`` (the anchor is kept)."""
    out = {key: v.copy() for key, v in arr.items()}
    lengths = arr["visit_mask"].sum(axis=1).astype(int)
    for i, n in enumerate(lengths):
        for t in range(max(n - 1, 0)):
            if rng.random() < p:
                for key in ("x", "feat_mask", "mod_mask", "visit_mask", "dt"):
                    out[key][i, t] = 0.0
    return compact_visits(out)
