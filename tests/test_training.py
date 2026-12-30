import numpy as np

from alzprog.baselines import run_baseline_cv, tabular_features
from alzprog.data.dataset import FeatureLayout
from alzprog.training.cv import DeepSpec, make_splits, run_deep_cv, seed_averaged, summarize
from alzprog.training.metrics import bootstrap_auc_diff, compute_metrics, youden_threshold


def test_metrics_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    m = compute_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["auc"] == 1.0 and m["bacc"] == 1.0 and m["sens"] == 1.0 and m["spec"] == 1.0
    assert 0 <= youden_threshold(y, np.array([0.1, 0.2, 0.8, 0.9])) <= 1


def test_bootstrap_detects_better_model():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    good = y + rng.normal(0, 0.5, 400)
    bad = y + rng.normal(0, 3.0, 400)
    r = bootstrap_auc_diff(y, good, bad, n_boot=300)
    assert r["delta_auc"] > 0 and r["ci_low"] > 0 and r["p_value"] < 0.05


def test_splits_are_disjoint_and_cover(cohort):
    splits = make_splits(cohort.labels, 5, 0, 0.15)
    all_test = np.concatenate([s.test for s in splits])
    assert sorted(all_test) == sorted(cohort.labels["subject_id"])
    for s in splits:
        assert not set(s.train) & set(s.test) and not set(s.val) & set(s.test) and not set(s.train) & set(s.val)


def test_deep_cv_runs_end_to_end(cohort, fast_cfg):
    spec = DeepSpec("mmln", perturbations={"half": lambda a, layout, rng: a})
    preds = run_deep_cv(cohort, fast_cfg, spec)
    assert set(preds["perturbation"]) == {"none", "half"}
    assert len(preds[preds["perturbation"] == "none"]) == len(cohort.labels)
    s = summarize(preds)
    assert {"auc_mean", "auc_std", "bacc_mean"} <= set(s.columns)
    assert len(seed_averaged(preds, "mmln")) == len(cohort.labels)


def test_baselines(cohort, fast_cfg):
    layout = FeatureLayout.from_cohort(cohort)
    X = tabular_features(cohort, layout, longitudinal=True)
    assert len(X) == len(cohort.labels) and "slope_MMSE" in X.columns
    for kind in ("logreg", "hgb"):
        preds = run_baseline_cv(cohort, fast_cfg, kind, longitudinal=True)
        assert summarize(preds)["auc_mean"].iloc[0] > 0.6


def test_parallel_folds_match_serial(cohort, fast_cfg):
    from alzprog.config import with_overrides

    spec = DeepSpec("mmln")
    serial = run_deep_cv(cohort, with_overrides(fast_cfg, train__epochs=2), spec)
    parallel = run_deep_cv(cohort, with_overrides(fast_cfg, train__epochs=2, eval__n_jobs=2), spec)
    np.testing.assert_allclose(serial["p"].to_numpy(), parallel["p"].to_numpy(), atol=1e-5)


def test_early_stopping_monitor_loss(cohort, fast_cfg):
    from alzprog.config import with_overrides

    preds = run_deep_cv(cohort, with_overrides(fast_cfg, train__monitor="loss"), DeepSpec("mmln-loss"))
    assert preds["p"].between(0, 1).all()
