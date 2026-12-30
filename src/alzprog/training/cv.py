"""Subject-level stratified cross-validation shared by every method.

The folds depend only on (labels, seed), so every method sees exactly the same
train / validation / test subjects: comparisons between methods are paired.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from alzprog.config import with_overrides
from alzprog.data.cohort import Cohort
from alzprog.data.dataset import Arrays, FeatureLayout, Standardizer, build_arrays
from alzprog.models.model import MultimodalLongitudinalNet
from alzprog.training.metrics import compute_metrics, youden_threshold
from alzprog.training.trainer import predict_proba, train_model
from alzprog.utils import get_logger, set_seed

log = get_logger(__name__)
Perturbation = Callable[[Arrays, FeatureLayout, np.random.Generator], Arrays]


@dataclass
class Split:
    seed: int
    fold: int
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def make_splits(labels: pd.DataFrame, n_folds: int, seed: int, val_fraction: float) -> list[Split]:
    ids = labels["subject_id"].to_numpy()
    y = labels["label"].to_numpy()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    out = []
    for k, (tr, te) in enumerate(skf.split(ids, y)):
        tr_ids, va_ids = train_test_split(ids[tr], test_size=val_fraction, stratify=y[tr], random_state=seed + k)
        out.append(Split(seed, k, tr_ids, va_ids, ids[te]))
    return out


@dataclass
class DeepSpec:
    """One deep-learning configuration to evaluate by cross-validation."""

    name: str
    modalities: list[str] | None = None        # None = all modalities of the source
    max_visits: int | None = None              # 1 = static (anchor visit only)
    overrides: dict = field(default_factory=dict)  # e.g. {"model__temporal": "mean"}
    perturbations: dict[str, Perturbation] = field(default_factory=dict)  # test-time only


def _rows(method, pert, split, ids, y, p, thr) -> pd.DataFrame:
    return pd.DataFrame({
        "method": method, "perturbation": pert, "seed": split.seed, "fold": split.fold,
        "subject_id": ids, "y": y.astype(int), "p": p, "threshold": thr,
    })


def _fit_fold(payload: dict) -> dict:
    """Train one (seed, fold). Top-level so it can run in a worker process."""
    import torch

    torch.set_num_threads(1)  # small model: one thread per process, parallelism across folds
    set_seed(payload["seed"])
    arrs = payload["arrays"]
    res = train_model(arrs["train"], arrs["val"], payload["layout"], payload["model_cfg"],
                      payload["train_cfg"], seed=payload["seed"])
    thr = youden_threshold(arrs["val"]["y"], predict_proba(res.model, arrs["val"]))
    return {"state": res.model.state_dict(), "best_epoch": res.best_epoch, "threshold": thr,
}


def _map(fn, payloads: list[dict], n_jobs: int) -> list[dict]:
    if n_jobs <= 1 or len(payloads) <= 1:
        return [fn(p) for p in payloads]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=min(n_jobs, len(payloads)), mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(fn, payloads))


def run_deep_cv(cohort: Cohort, cfg: dict, spec: DeepSpec, seeds: list[int] | None = None) -> pd.DataFrame:
    """Train ``spec`` on every fold and seed; return out-of-fold predictions (long table).

    Folds are trained in parallel processes (``eval.n_jobs``); predictions and
    test-time perturbations are computed in the main process.
    """
    cfg = with_overrides(cfg, **spec.overrides)
    ev, tr_cfg = cfg["eval"], cfg["train"]
    layout = FeatureLayout.from_cohort(cohort, spec.modalities)
    splits, payloads, tests = [], [], []
    for seed in seeds if seeds is not None else ev["seeds"]:
        for split in make_splits(cohort.labels, ev["n_folds"], seed, tr_cfg["val_fraction"]):
            train_hist = cohort.history[cohort.history["subject_id"].isin(set(split.train))]
            scaler = Standardizer().fit(train_hist, layout.columns)  # fitted on training subjects only
            arrs = {k: build_arrays(cohort, getattr(split, k), layout, scaler, spec.max_visits) for k in ("train", "val", "test")}
            splits.append(split)
            tests.append(arrs.pop("test"))
            payloads.append({"arrays": arrs, "layout": layout, "model_cfg": cfg["model"], "train_cfg": tr_cfg,
                             "seed": seed * 100 + split.fold})
    t0 = time.time()
    results = _map(_fit_fold, payloads, int(ev.get("n_jobs", 1)))

    frames = []
    for split, test, res in zip(splits, tests, results, strict=True):
        model = MultimodalLongitudinalNet.from_config(layout, cfg["model"])
        model.load_state_dict(res["state"])
        model.eval()
        p = predict_proba(model, test)
        frames.append(_rows(spec.name, "none", split, split.test, test["y"], p, res["threshold"]))
        rng = np.random.default_rng(10_000 + split.seed * 100 + split.fold)
        for pname, fn in spec.perturbations.items():
            frames.append(_rows(spec.name, pname, split, split.test, test["y"],
                                predict_proba(model, fn(test, layout, rng)), res["threshold"]))
        log.info("%-24s seed=%d fold=%d  test AUC=%.3f  best epoch=%d", spec.name, split.seed, split.fold,
                 compute_metrics(test["y"], p)["auc"], res["best_epoch"])
    log.info("%s: %d models trained in %.0fs", spec.name, len(results), time.time() - t0)
    return pd.concat(frames, ignore_index=True)


def summarize(preds: pd.DataFrame, by: tuple[str, ...] = ("method", "perturbation")) -> pd.DataFrame:
    """Metrics per (seed, fold), then mean and std over folds x seeds."""
    rows = []
    for key, g in preds.groupby([*by, "seed", "fold"], sort=False):
        m = compute_metrics(g["y"].to_numpy(), g["p"].to_numpy(), float(g["threshold"].iloc[0]))
        rows.append({**dict(zip([*by, "seed", "fold"], key, strict=True)), **m})
    per_fold = pd.DataFrame(rows)
    metrics = ["auc", "auprc", "bacc", "sens", "spec", "f1", "brier"]
    agg = per_fold.groupby(list(by), sort=False)[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.reset_index()


def seed_averaged(preds: pd.DataFrame, method: str, perturbation: str = "none") -> pd.Series:
    """Per-subject probability averaged over seeds (input of the paired bootstrap)."""
    g = preds[(preds["method"] == method) & (preds["perturbation"] == perturbation)]
    return g.groupby("subject_id")["p"].mean()
