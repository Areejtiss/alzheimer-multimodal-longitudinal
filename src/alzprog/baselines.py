"""Classical baselines on hand-crafted features, evaluated on the same folds as the deep model.

Feature sets (per subject):
    static        : features at the anchor visit (last observed value in the history)
    longitudinal  : static + per-feature slope over the history (units / year) + number of visits

Models:
    logreg : median imputation + missing indicators + standardisation + L2 logistic regression
    hgb    : HistGradientBoosting, which handles NaN natively
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alzprog.data.cohort import Cohort
from alzprog.data.dataset import FeatureLayout
from alzprog.training.cv import _rows, make_splits
from alzprog.training.metrics import youden_threshold
from alzprog.utils import get_logger

log = get_logger(__name__)


def _slope(month: np.ndarray, v: np.ndarray) -> float:
    ok = ~np.isnan(v)
    if ok.sum() < 2 or np.ptp(month[ok]) == 0:
        return np.nan
    return float(np.polyfit(month[ok] / 12.0, v[ok], 1)[0])


def tabular_features(cohort: Cohort, layout: FeatureLayout, longitudinal: bool) -> pd.DataFrame:
    cols = layout.columns
    hist = cohort.history.sort_values(["subject_id", "month"])
    hist = hist[hist[cols].notna().any(axis=1)]
    last = hist.groupby("subject_id")[cols].last()  # last non-null value per feature
    feats = last.add_prefix("last_")
    if longitudinal:
        slopes = {
            sid: [_slope(g["month"].to_numpy(), g[c].to_numpy(dtype=float)) for c in cols]
            for sid, g in hist.groupby("subject_id")
        }
        slope_df = pd.DataFrame.from_dict(slopes, orient="index", columns=[f"slope_{c}" for c in cols])
        feats = feats.join(slope_df)
        feats["n_visits"] = hist.groupby("subject_id").size()
    return feats.reindex(cohort.labels["subject_id"])


def make_baseline(kind: str, seed: int):
    if kind == "logreg":
        return make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000),
        )
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
            class_weight="balanced", early_stopping=False, random_state=seed,
        )
    raise ValueError(kind)


def run_baseline_cv(
    cohort: Cohort, cfg: dict, kind: str, modalities: list[str] | None = None,
    longitudinal: bool = False, name: str | None = None, seeds: list[int] | None = None,
) -> pd.DataFrame:
    layout = FeatureLayout.from_cohort(cohort, modalities)
    X = tabular_features(cohort, layout, longitudinal)
    y = cohort.labels.set_index("subject_id")["label"]
    name = name or f"{kind}-{'long' if longitudinal else 'static'}"
    frames = []
    for seed in seeds if seeds is not None else cfg["eval"]["seeds"]:
        for split in make_splits(cohort.labels, cfg["eval"]["n_folds"], seed, cfg["train"]["val_fraction"]):
            model = make_baseline(kind, seed).fit(X.loc[split.train], y.loc[split.train])
            thr = youden_threshold(y.loc[split.val].to_numpy(), model.predict_proba(X.loc[split.val])[:, 1])
            p = model.predict_proba(X.loc[split.test])[:, 1]
            frames.append(_rows(name, "none", split, split.test, y.loc[split.test].to_numpy(), p, thr))
    log.info("baseline %s done", name)
    return pd.concat(frames, ignore_index=True)
