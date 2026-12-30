"""Cohort -> padded tensors with feature, modality and visit masks.

Arrays for N subjects, T visits (left-aligned, padded at the end), F features, M modalities:
    x          [N, T, F]  standardised values, 0 where missing
    feat_mask  [N, T, F]  1 if the feature was measured
    mod_mask   [N, T, M]  1 if at least one feature of the modality was measured
    visit_mask [N, T]     1 if the visit carries at least one available modality
    dt         [N, T]     years relative to the anchor visit t0 (<= 0)
    y          [N]        1 = pMCI (converts within the horizon), 0 = sMCI

The scaler is fitted on training subjects only (no leakage between folds).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from alzprog.data.cohort import Cohort
from alzprog.data.schema import MODALITIES

Arrays = dict[str, np.ndarray]


@dataclass
class FeatureLayout:
    """Which columns of ``x`` belong to which modality."""

    modalities: list[str]
    features: dict[str, list[str]]

    @classmethod
    def from_cohort(cls, cohort: Cohort, modalities: list[str] | None = None) -> FeatureLayout:
        mods = [m for m in MODALITIES if cohort.features.get(m) and (modalities is None or m in modalities)]
        if not mods:
            raise ValueError(f"No usable modality among {modalities}")
        return cls(mods, {m: list(cohort.features[m]) for m in mods})

    @property
    def columns(self) -> list[str]:
        return [f for m in self.modalities for f in self.features[m]]

    @property
    def slices(self) -> dict[str, slice]:
        out, start = {}, 0
        for m in self.modalities:
            out[m] = slice(start, start + len(self.features[m]))
            start += len(self.features[m])
        return out

    @property
    def sizes(self) -> dict[str, int]:
        return {m: len(self.features[m]) for m in self.modalities}


class Standardizer:
    """Per-feature z-scoring that ignores NaNs. Fit on training subjects only."""

    def fit(self, df: pd.DataFrame, columns: list[str]) -> Standardizer:
        self.columns = columns
        values = df[columns].to_numpy(dtype=float)
        with np.errstate(all="ignore"):
            self.mean_ = np.nanmean(values, axis=0)
            self.std_ = np.nanstd(values, axis=0)
        self.mean_ = np.nan_to_num(self.mean_, nan=0.0)
        self.std_ = np.where(~np.isfinite(self.std_) | (self.std_ < 1e-8), 1.0, self.std_)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean_) / self.std_


def build_arrays(
    cohort: Cohort,
    subject_ids: list[str] | np.ndarray,
    layout: FeatureLayout,
    scaler: Standardizer,
    max_visits: int | None = None,
) -> Arrays:
    """Build padded arrays for ``subject_ids``. ``max_visits`` keeps the most recent visits."""
    labels = cohort.labels.set_index("subject_id").loc[list(subject_ids)]
    hist = cohort.history[cohort.history["subject_id"].isin(set(subject_ids))]
    groups = {sid: g.sort_values("month") for sid, g in hist.groupby("subject_id")}
    cols, slices = layout.columns, layout.slices

    per_subject = []
    for sid in subject_ids:
        g = groups.get(sid)
        if g is None:
            per_subject.append((np.zeros((0, len(cols))), np.zeros(0)))
            continue
        raw = g[cols].to_numpy(dtype=float)
        dt = g["dt"].to_numpy(dtype=float) / 12.0
        keep = ~np.isnan(raw).all(axis=1)  # visits with nothing measured for these modalities
        raw, dt = raw[keep], dt[keep]
        if max_visits is not None:
            raw, dt = raw[-max_visits:], dt[-max_visits:]
        per_subject.append((raw, dt))

    n = len(subject_ids)
    t = max(1, max(len(r) for r, _ in per_subject))
    x = np.zeros((n, t, len(cols)), dtype=np.float32)
    feat_mask = np.zeros_like(x)
    dt_arr = np.zeros((n, t), dtype=np.float32)
    for i, (raw, dt) in enumerate(per_subject):
        if len(raw) == 0:
            continue
        obs = ~np.isnan(raw)
        z = np.where(obs, scaler.transform(np.nan_to_num(raw)), 0.0)
        x[i, : len(raw)] = z
        feat_mask[i, : len(raw)] = obs
        dt_arr[i, : len(raw)] = dt
    mod_mask = np.stack([feat_mask[:, :, s].max(axis=2) for s in slices.values()], axis=2)
    return {
        "x": x, "feat_mask": feat_mask, "mod_mask": mod_mask.astype(np.float32),
        "visit_mask": (mod_mask.max(axis=2) > 0).astype(np.float32), "dt": dt_arr,
        "y": labels["label"].to_numpy(dtype=np.float32),
    }


def refresh_masks(arr: Arrays, layout: FeatureLayout) -> Arrays:
    """Recompute modality / visit masks after features were masked, and zero the masked values."""
    out = {k: v.copy() for k, v in arr.items()}
    out["x"] = out["x"] * out["feat_mask"]
    mod = np.stack([out["feat_mask"][:, :, s].max(axis=2) for s in layout.slices.values()], axis=2)
    out["mod_mask"] = mod.astype(np.float32)
    out["visit_mask"] = (mod.max(axis=2) > 0).astype(np.float32)
    return out


def compact_visits(arr: Arrays) -> Arrays:
    """Left-align valid visits after masking (so padding stays at the end)."""
    out = {k: v.copy() for k, v in arr.items()}
    n, t = arr["visit_mask"].shape
    for i in range(n):
        order = np.argsort(-arr["visit_mask"][i], kind="stable")  # valid visits first, order kept
        for k in ("x", "feat_mask", "mod_mask", "visit_mask", "dt"):
            out[k][i] = arr[k][i][order]
    return out


def to_torch(arr: Arrays) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in arr.items()}


def iterate_batches(arr: Arrays, batch_size: int, shuffle: bool, rng: np.random.Generator | None = None):
    n = len(arr["y"])
    idx = rng.permutation(n) if shuffle and rng is not None else np.arange(n)
    for start in range(0, n, batch_size):
        b = idx[start : start + batch_size]
        yield to_torch({k: v[b] for k, v in arr.items()})
