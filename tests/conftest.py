import pytest

from alzprog.config import load_config, with_overrides
from alzprog.data.adni import clean_adnimerge
from alzprog.data.cohort import build_cohort
from alzprog.data.schema import ADNI_FEATURES, LongTable
from alzprog.data.synthetic import generate_synthetic_adnimerge


@pytest.fixture(scope="session")
def raw_synthetic():
    return generate_synthetic_adnimerge(n_subjects=400, seed=123)


@pytest.fixture(scope="session")
def table(raw_synthetic):
    return LongTable(clean_adnimerge(raw_synthetic), ADNI_FEATURES, source="synthetic")


@pytest.fixture(scope="session")
def cohort(table):
    return build_cohort(table, ["MCI"], history_window=12, horizon=36, tolerance=3)


@pytest.fixture()
def fast_cfg():
    cfg = load_config()
    return with_overrides(
        cfg, train__epochs=4, train__patience=2, eval__n_folds=2, eval__seeds=[0], eval__n_jobs=1,
        data__synthetic__n_subjects=400,
    )
