import pytest

from alzprog.data.adni import clean_adnimerge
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
    from alzprog.data.cohort import build_cohort

    return build_cohort(table, ["MCI"], history_window=12, horizon=36, tolerance=3)
