"""Logic behind the demo interface (no UI code here, so it can be tested).

The demo trains the default network on one fold (seed 0, fold 0) and only ever shows
the *test* patients of that fold: subjects the model has not seen during training.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from alzprog.data.cohort import Cohort
from alzprog.data.dataset import Arrays, FeatureLayout, Standardizer, build_arrays
from alzprog.data.masking import drop_modality
from alzprog.models.model import MultimodalLongitudinalNet
from alzprog.pipeline.etl import run_etl
from alzprog.training.cv import _fit_fold, make_splits
from alzprog.training.metrics import compute_metrics
from alzprog.training.trainer import predict_proba
from alzprog.utils import get_logger

log = get_logger(__name__)


@dataclass
class DemoBundle:
    """Everything the interface needs: the cohort, one trained model and its test patients."""

    cohort: Cohort
    layout: FeatureLayout
    scaler: Standardizer
    model: MultimodalLongitudinalNet
    threshold: float
    n_train: int
    n_val: int
    patients: pd.DataFrame  # index subject_id: label, t0, event_month, n_visits, n_modalities, score
    metrics: dict[str, float]


def train_demo(cohort: Cohort, cfg: dict) -> DemoBundle:
    """Train the configured network on the first fold of seed 0 (same split as ``alzprog train``)."""
    layout = FeatureLayout.from_cohort(cohort)
    split = make_splits(cohort.labels, cfg["eval"]["n_folds"], 0, cfg["train"]["val_fraction"])[0]
    train_hist = cohort.history[cohort.history["subject_id"].isin(set(split.train))]
    scaler = Standardizer().fit(train_hist, layout.columns)
    arrs = {k: build_arrays(cohort, getattr(split, k), layout, scaler) for k in ("train", "val", "test")}
    test = arrs.pop("test")
    res = _fit_fold({"arrays": arrs, "layout": layout, "model_cfg": cfg["model"], "train_cfg": cfg["train"], "seed": 0})
    model = MultimodalLongitudinalNet.from_config(layout, cfg["model"])
    model.load_state_dict(res["state"])
    model.eval()

    score = predict_proba(model, test)
    patients = cohort.labels.set_index("subject_id").loc[list(split.test), ["label", "t0", "event_month"]].copy()
    patients["n_visits"] = test["visit_mask"].sum(axis=1).astype(int)
    patients["n_modalities"] = test["mod_mask"].max(axis=1).sum(axis=1).astype(int)
    patients["score"] = score
    return DemoBundle(cohort, layout, scaler, model, res["threshold"], len(split.train), len(split.val),
                      patients, compute_metrics(test["y"], score, res["threshold"]))


def _fingerprint(cfg: dict) -> str:
    """Changes whenever the data, the configuration or the package code changes."""
    h = hashlib.sha256(json.dumps({k: cfg[k] for k in ("data", "cohort", "model", "train", "eval")}, sort_keys=True).encode())
    if cfg["data"]["source"] != "synthetic":
        stat = Path(cfg["data"]["raw_path"]).stat()
        h.update(f"{stat.st_size}-{stat.st_mtime_ns}".encode())
    root = Path(__file__).resolve().parents[1]
    for f in sorted(root.rglob("*.py")):
        if f.name != "app.py":
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


def load_or_train(cfg: dict) -> DemoBundle:
    """Return the demo model, trained once and then cached in ``<output_dir>/demo``."""
    path = Path(cfg["output_dir"]) / "demo" / f"bundle_{cfg['data']['source']}.pkl"
    key = _fingerprint(cfg)
    if path.exists():
        with path.open("rb") as f:  # local file written by this function, never downloaded
            saved = pickle.load(f)
        if saved["key"] == key:
            return saved["bundle"]
    bundle = train_demo(run_etl(cfg, write=False), cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump({"key": key, "bundle": bundle}, f)
    log.info("Demo model ready (test AUC=%.3f), cached in %s", bundle.metrics["auc"], path)
    return bundle


def patient_arrays(bundle: DemoBundle, subject_id: str, hidden: tuple[str, ...] = ()) -> Arrays:
    """Model inputs of one patient, optionally hiding modalities."""
    arr = build_arrays(bundle.cohort, [subject_id], bundle.layout, bundle.scaler)
    for m in hidden:
        arr = drop_modality(arr, bundle.layout, m)
    return arr


def predict_patient(bundle: DemoBundle, subject_id: str, hidden: tuple[str, ...] = ()) -> float | None:
    """Score of one patient, or None when nothing is left to base a prediction on."""
    arr = patient_arrays(bundle, subject_id, hidden)
    if arr["visit_mask"].sum() == 0:
        return None
    return float(predict_proba(bundle.model, arr)[0])


def modality_effects(bundle: DemoBundle, subject_id: str, hidden: tuple[str, ...] = ()) -> pd.DataFrame:
    """Current score minus the score without each remaining modality (> 0: it raises the score)."""
    arr = patient_arrays(bundle, subject_id, hidden)
    present = arr["mod_mask"][0].max(axis=0) > 0
    base = predict_patient(bundle, subject_id, hidden)
    rows = []
    for m, available in zip(bundle.layout.modalities, present, strict=True):
        if not available:
            continue
        without = predict_patient(bundle, subject_id, (*hidden, m))
        if without is not None:
            rows.append({"modality": m, "without": without, "effect": base - without})
    return pd.DataFrame(rows, columns=["modality", "without", "effect"])


def visit_table(bundle: DemoBundle, subject_id: str) -> pd.DataFrame:
    """Raw measured values of one patient: one row per variable, one column per visit month."""
    h = bundle.cohort.history
    h = h[h["subject_id"] == subject_id].sort_values("month")
    out = h.set_index("month")[bundle.layout.columns].T
    out.columns = [int(round(c)) for c in out.columns]
    return out


def example_patients(bundle: DemoBundle) -> dict[str, str]:
    """Typical cases, including a mistake: the median-score patient of each group."""
    p = bundle.patients
    pred = p["score"] >= bundle.threshold
    groups = {
        "hit": p[(p["label"] == 1) & pred], "stable": p[(p["label"] == 0) & ~pred],
        "missed": p[(p["label"] == 1) & ~pred], "false_alarm": p[(p["label"] == 0) & pred],
    }
    out = {}
    for name, g in groups.items():
        g = g[g["n_modalities"] == g["n_modalities"].max()] if len(g) else g
        if len(g):
            out[name] = str(g["score"].sort_values().index[int(np.floor((len(g) - 1) / 2))])
    return out
