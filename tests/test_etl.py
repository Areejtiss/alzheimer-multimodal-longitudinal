import json
import shutil

import numpy as np
import pandas as pd
import pytest

from alzprog.config import with_overrides
from alzprog.data.adni import clean_adnimerge
from alzprog.data.cohort import build_cohort
from alzprog.data.schema import ADNI_FEATURES, LongTable
from alzprog.data.synthetic import write_synthetic
from alzprog.pipeline.etl import run_etl


def test_pandas_etl_writes_outputs(tmp_path, fast_cfg):
    cfg = with_overrides(fast_cfg, data__processed_dir=str(tmp_path / "processed"))
    cohort = run_etl(cfg)
    out = tmp_path / "processed"
    assert (out / "history.parquet").exists() and (out / "labels.parquet").exists()
    meta = json.loads((out / "cohort_meta.json").read_text(encoding="utf-8"))
    assert meta["attrition"]["subjects in cohort"] == len(cohort.labels)
    assert pd.read_parquet(out / "labels.parquet")["label"].isin([0, 1]).all()


def _spark_available() -> bool:
    try:
        import pyspark  # noqa: F401
    except ImportError:
        return False
    return shutil.which("java") is not None


@pytest.mark.spark
@pytest.mark.skipif(not _spark_available(), reason="pyspark / Java not available")
def test_spark_matches_pandas(tmp_path):
    from alzprog.pipeline.spark_etl import run_spark_etl

    raw_path = write_synthetic(tmp_path / "raw.csv", n_subjects=300, seed=5)
    coh_cfg = {"population": ["MCI"], "history_window": 12, "horizon": 36, "visit_tolerance": 3}
    visits_s, labels_s = run_spark_etl(raw_path, coh_cfg)

    raw = pd.read_csv(raw_path, low_memory=False)
    visits_p = clean_adnimerge(raw)
    cohort_p = build_cohort(LongTable(visits_p, ADNI_FEATURES), ["MCI"], 12, 36, 3)

    assert len(visits_s) == len(visits_p)
    feats = [f for fs in ADNI_FEATURES.values() for f in fs]
    np.testing.assert_allclose(visits_s[feats].to_numpy(float), visits_p[feats].to_numpy(float), rtol=1e-6, equal_nan=True)
    lp = cohort_p.labels.sort_values("subject_id").reset_index(drop=True)
    assert labels_s["subject_id"].tolist() == lp["subject_id"].tolist()
    assert labels_s["label"].tolist() == lp["label"].tolist()
    assert labels_s["t0"].tolist() == lp["t0"].tolist()
