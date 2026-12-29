import pytest

from alzprog.data.synthetic import generate_synthetic_adnimerge


@pytest.fixture(scope="session")
def raw_synthetic():
    return generate_synthetic_adnimerge(n_subjects=400, seed=123)
