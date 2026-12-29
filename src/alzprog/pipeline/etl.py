"""ETL orchestration: source -> cleaned visits -> cohort -> parquet files.

Engines:
    pandas : single machine, default, no JVM needed
    spark  : Apache Spark (``pip install -e .[spark]`` + Java 17/21), ADNIMERGE-schema sources
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from alzprog.data.cohort import Cohort, build_cohort
from alzprog.data.io import load_table
from alzprog.data.schema import ADNI_FEATURES, LongTable
from alzprog.data.synthetic import write_synthetic
from alzprog.utils import ensure_dir, get_logger

log = get_logger(__name__)


def _cohort_from_labels(visits: pd.DataFrame, labels: pd.DataFrame, features: dict, attrition: dict) -> Cohort:
    hist = visits.merge(labels[["subject_id", "t0"]], on="subject_id")
    hist = hist[hist["month"] <= hist["t0"]].copy()
    hist["dt"] = hist["month"] - hist["t0"]
    hist = hist.drop(columns=["t0", "dx"]).sort_values(["subject_id", "month"]).reset_index(drop=True)
    return Cohort(labels=labels, history=hist, features=features, attrition=attrition)


def run_etl(cfg: dict, write: bool = True) -> Cohort:
    data, coh = cfg["data"], cfg["cohort"]
    engine = data.get("engine", "pandas")
    if engine == "spark":
        if data["source"] not in {"synthetic", "adni"}:
            raise ValueError("The Spark engine handles ADNIMERGE-schema sources (adni, synthetic)")
        from alzprog.pipeline.spark_etl import run_spark_etl

        raw = Path(data["raw_path"])
        if data["source"] == "synthetic":
            raw = write_synthetic(Path(data["processed_dir"]).parent / "raw" / "synthetic_adnimerge.csv",
                                  data["synthetic"]["n_subjects"], data["synthetic"]["seed"])
        visits, labels = run_spark_etl(raw, coh)
        attrition = {"subjects in source": int(visits["subject_id"].nunique()), "subjects in cohort": len(labels)}
        cohort = _cohort_from_labels(visits, labels, ADNI_FEATURES, attrition)
    else:
        table: LongTable = load_table(cfg)
        cohort = build_cohort(table, coh["population"], coh["history_window"], coh["horizon"], coh["visit_tolerance"])

    log.info("Cohort (%s, engine=%s):\n%s", data["source"], engine, cohort.summary())
    if write:
        out = ensure_dir(data["processed_dir"])
        cohort.history.to_parquet(out / "history.parquet", index=False)
        cohort.labels.to_parquet(out / "labels.parquet", index=False)
        (out / "cohort_meta.json").write_text(
            json.dumps({"source": data["source"], "engine": engine, "features": cohort.features,
                        "attrition": cohort.attrition, "cohort": coh}, indent=2),
            encoding="utf-8",
        )
        log.info("Wrote %s", out)
    return cohort
