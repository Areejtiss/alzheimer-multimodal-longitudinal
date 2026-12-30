import numpy as np
import pytest

from alzprog.config import with_overrides
from alzprog.demo import core


@pytest.fixture(scope="module")
def bundle(cohort):
    from alzprog.config import load_config

    cfg = with_overrides(load_config(), train__epochs=4, train__patience=2)
    return core.train_demo(cohort, cfg)


def _full_patient(bundle):
    return bundle.patients.sort_values(["n_modalities", "n_visits"]).index[-1]


def test_only_test_patients_are_shown(bundle, cohort):
    assert len(bundle.patients) + bundle.n_train + bundle.n_val == len(cohort.labels)


def test_patient_score_matches_batch_score(bundle):
    for sid in bundle.patients.index[:10]:
        assert core.predict_patient(bundle, sid) == pytest.approx(bundle.patients.loc[sid, "score"], abs=1e-5)


def test_hiding_a_modality_removes_it_and_changes_the_score(bundle):
    sid = _full_patient(bundle)
    j = bundle.layout.modalities.index("cog")
    assert core.patient_arrays(bundle, sid, hidden=("cog",))["mod_mask"][0, :, j].sum() == 0
    assert core.predict_patient(bundle, sid, hidden=("cog",)) != core.predict_patient(bundle, sid)


def test_no_prediction_without_data(bundle):
    assert core.predict_patient(bundle, _full_patient(bundle), hidden=tuple(bundle.layout.modalities)) is None


def test_effects_are_score_differences(bundle):
    sid = _full_patient(bundle)
    eff = core.modality_effects(bundle, sid)
    assert len(eff) == bundle.patients.loc[sid, "n_modalities"]
    np.testing.assert_allclose(eff["effect"] + eff["without"], core.predict_patient(bundle, sid), atol=1e-6)


def test_visit_table_never_shows_the_future(bundle):
    for sid in bundle.patients.index[:20]:
        assert max(core.visit_table(bundle, sid).columns) <= bundle.patients.loc[sid, "t0"] + 0.5


def test_cache_is_reused_and_invalidated(cohort, fast_cfg, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(core, "run_etl", lambda cfg, write: calls.append(1) or cohort)
    cfg = with_overrides(fast_cfg, output_dir=str(tmp_path), train__epochs=1)
    a, b = core.load_or_train(cfg), core.load_or_train(cfg)
    assert len(calls) == 1 and a.metrics["auc"] == b.metrics["auc"]
    core.load_or_train(with_overrides(cfg, model__d_model=16))
    assert len(calls) == 2


def test_interface(bundle, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setattr(core, "load_or_train", lambda cfg: bundle)
    from alzprog.demo import app

    names = app.patient_names(bundle)
    assert len(names) == len(set(names.values())) == len(bundle.patients)
    assert next(iter(names.values())).startswith("Patient n° 1 (")

    at = testing.AppTest.from_file(app.__file__, default_timeout=60).run()
    assert not at.exception and not at.warning
    exams = at.pills[0]
    exams.set_value(exams.value[:1]).run()  # keep a single exam
    assert not at.exception and not at.warning
    at.pills[0].set_value([]).run()
    assert not at.exception and "au moins un examen" in at.warning[0].value


def test_published_results_are_readable():
    pytest.importorskip("streamlit")
    from alzprog.demo import app

    rq3 = app.read_auc("rq3")
    assert app.read_auc("rq1")["multi:all"] == app.read_auc("rq2")["long:gru"] == rq3["none"]
    assert {f"random:{i / 10:.1f}" for i in range(1, 8)} <= set(rq3)
