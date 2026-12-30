import numpy as np

from alzprog.data.dataset import FeatureLayout, Standardizer, build_arrays
from alzprog.data.masking import (
    drop_modality,
    drop_random_visits,
    keep_last_visits,
    random_block_drop,
)


def _arrays(cohort, modalities=None, max_visits=None):
    layout = FeatureLayout.from_cohort(cohort, modalities)
    ids = cohort.labels["subject_id"].to_numpy()
    scaler = Standardizer().fit(cohort.history, layout.columns)
    return layout, build_arrays(cohort, ids, layout, scaler, max_visits)


def test_shapes_and_masks(cohort):
    layout, a = _arrays(cohort)
    n, t, f = a["x"].shape
    assert n == len(cohort.labels) and f == len(layout.columns) and t <= 3
    assert a["mod_mask"].shape == (n, t, len(layout.modalities))
    assert np.all(a["x"][a["feat_mask"] == 0] == 0)
    # visit mask is consistent with modality mask, and valid visits are left-aligned
    assert np.array_equal(a["visit_mask"], (a["mod_mask"].max(2) > 0).astype(np.float32))
    assert np.all(np.diff(a["visit_mask"], axis=1) <= 0)
    assert np.all(a["dt"] <= 0)
    # last valid visit is the anchor: dt == 0
    last = a["visit_mask"].sum(1).astype(int) - 1
    assert np.allclose(a["dt"][np.arange(n), last], 0.0)


def test_scaler_uses_only_given_rows(cohort):
    layout = FeatureLayout.from_cohort(cohort)
    ids = cohort.labels["subject_id"].to_numpy()
    train = cohort.history[cohort.history["subject_id"].isin(set(ids[: len(ids) // 2]))]
    s = Standardizer().fit(train, layout.columns)
    assert np.allclose(s.mean_, np.nan_to_num(train[layout.columns].mean().to_numpy()))


def test_unimodal_layout(cohort):
    layout, a = _arrays(cohort, ["pet"])
    assert layout.modalities == ["pet"] and a["x"].shape[2] == 2
    # many subjects have no PET at all -> no valid visit
    assert (a["visit_mask"].sum(1) == 0).mean() > 0.2


def test_static_keeps_anchor_only(cohort):
    _, full = _arrays(cohort)
    _, static = _arrays(cohort, max_visits=1)
    assert static["x"].shape[1] == 1
    last = full["visit_mask"].sum(1).astype(int) - 1
    np.testing.assert_allclose(static["x"][:, 0], full["x"][np.arange(len(last)), last])
    np.testing.assert_allclose(keep_last_visits(full, 1)["x"][:, 0], static["x"][:, 0])


def test_masking_perturbations(cohort):
    layout, a = _arrays(cohort)
    rng = np.random.default_rng(0)
    d = drop_modality(a, layout, "cog")
    j = layout.modalities.index("cog")
    assert d["mod_mask"][:, :, j].sum() == 0 and d["feat_mask"][:, :, layout.slices["cog"]].sum() == 0
    r = random_block_drop(a, layout, 0.5, rng)
    assert 0.35 < 1 - r["mod_mask"].sum() / a["mod_mask"].sum() < 0.65
    v = drop_random_visits(a, 1.0, rng)
    assert v["visit_mask"].sum(1).max() == 1
    assert np.allclose(a["x"], _arrays(cohort)[1]["x"])  # inputs untouched
