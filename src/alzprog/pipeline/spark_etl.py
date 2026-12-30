"""Distributed ETL with Apache Spark: ADNIMERGE raw CSV -> cleaned visits + cohort labels.

It implements the same rules as ``alzprog.data.adni.clean_adnimerge`` and
``alzprog.data.cohort.build_cohort``, expressed as Spark column expressions,
window functions and group-by aggregations. The work is split by subject
(``RID``), so it parallelises across partitions and scales almost linearly with the
number of subjects (Dritsas et al., 2025). ``tests/test_etl.py`` checks that it gives
the same output as the pandas engine.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from alzprog.data.adni import CENSORED_COLUMNS, DX_MAP, MRI_VOLUMES
from alzprog.data.schema import ADNI_FEATURES


def get_spark(app_name: str = "alzprog-etl", master: str = "local[*]"):
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def spark_clean_adnimerge(spark, raw_csv: str | Path):
    """Spark version of ``clean_adnimerge``. Returns a Spark DataFrame (long format)."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    df = spark.read.csv(str(raw_csv), header=True, inferSchema=False)  # all strings: explicit casts
    viscode = F.lower(F.trim(F.col("VISCODE")))
    month = (
        F.when(viscode.isin("bl", "sc", "scmri"), F.lit(0.0))
        .when(viscode.rlike(r"^m\d+$"), F.regexp_extract(viscode, r"^m(\d+)$", 1).cast("double"))
    )
    if "Month" in df.columns:
        month = F.coalesce(month, F.col("Month").cast("double"))
    dx_map = F.create_map(*[F.lit(x) for kv in DX_MAP.items() for x in kv])

    df = (
        df.withColumn("subject_id", F.col("RID").cast("int").cast("string"))
        .withColumn("month", month)
        .filter(F.col("month").isNotNull())
        .withColumn("dx", dx_map[F.col("DX")])
    )
    for col in CENSORED_COLUMNS:
        df = df.withColumn(col, F.regexp_replace(F.trim(F.col(col)), r"^[<>]", "").cast("double"))

    by_subject = Window.partitionBy("subject_id")
    icv = F.col("ICV").cast("double")
    df = df.withColumn("_icv", F.coalesce(icv, F.percentile_approx(icv, 0.5).over(by_subject)))
    for col in MRI_VOLUMES:
        df = df.withColumn(col, F.col(col).cast("double") / F.col("_icv") * 1000.0)
    df = (
        df.withColumn("AGE_VISIT", F.col("AGE").cast("double") + F.col("month") / 12.0)
        .withColumn("SEX_MALE", F.when(F.col("PTGENDER") == "Male", 1.0).when(F.col("PTGENDER").isNotNull(), 0.0))
    )
    features = [f for fs in ADNI_FEATURES.values() for f in fs]
    for col in features:
        df = df.withColumn(col, F.col(col).cast("double"))

    # Deduplicate (subject, month): keep the most complete record (window + row_number).
    completeness = sum(F.when(F.col(c).isNotNull(), 1).otherwise(0) for c in features)
    w = Window.partitionBy("subject_id", "month").orderBy(F.desc("_n"))
    return (
        df.withColumn("_n", completeness)
        .withColumn("_rk", F.row_number().over(w))
        .filter(F.col("_rk") == 1)
        .select("subject_id", "month", "dx", *features)
    )


def spark_build_labels(visits, population, history_window: float, horizon: float, tolerance: float):
    """Spark version of the labelling rules of ``build_cohort`` (group-by aggregations)."""
    from pyspark.sql import functions as F

    with_dx = visits.filter(F.col("dx").isNotNull())
    hist = (
        with_dx.filter(F.col("month") <= history_window)
        .groupBy("subject_id")
        .agg(
            F.max("month").alias("t0"),
            F.max_by("dx", "month").alias("dx_t0"),
            F.max((F.col("dx") == "Dementia").cast("int")).alias("dem_hist"),
        )
    )
    anchored = hist.filter(F.col("dx_t0").isin(list(population)) & (F.col("dem_hist") == 0))
    fut = (
        with_dx.join(anchored.select("subject_id", "t0"), "subject_id")
        .filter(F.col("month") > F.col("t0"))
        .groupBy("subject_id")
        .agg(
            F.min(F.when((F.col("dx") == "Dementia") & (F.col("month") <= F.col("t0") + horizon), F.col("month"))).alias("event_month"),
            F.max("month").alias("last_month"),
        )
    )
    lab = anchored.join(fut, "subject_id", "left").withColumn(
        "label",
        F.when(F.col("event_month").isNotNull(), 1)
        .when(F.col("last_month") >= F.col("t0") + horizon - tolerance, 0),
    ).filter(F.col("label").isNotNull())
    n_hist = (
        visits.join(lab.select("subject_id", "t0"), "subject_id")
        .filter(F.col("month") <= F.col("t0"))
        .groupBy("subject_id").agg(F.count("*").alias("n_history_visits"))
    )
    return lab.join(n_hist, "subject_id").select("subject_id", "t0", "label", "event_month", "n_history_visits")


def run_spark_etl(raw_csv: str | Path, cohort_cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the ETL on Spark and collect (visits, labels) as pandas DataFrames.

    The cohort output is small (one row per visit of selected subjects), so it is
    collected to the driver for the PyTorch stage; on a cluster, replace
    ``toPandas()`` by ``.write.parquet(...)`` on HDFS/S3.
    """
    spark = get_spark()
    visits = spark_clean_adnimerge(spark, raw_csv).cache()
    labels = spark_build_labels(
        visits, cohort_cfg["population"], cohort_cfg["history_window"], cohort_cfg["horizon"], cohort_cfg["visit_tolerance"]
    )
    visits_pd = visits.toPandas().sort_values(["subject_id", "month"]).reset_index(drop=True)
    labels_pd = labels.toPandas().sort_values("subject_id").reset_index(drop=True)
    labels_pd["label"] = labels_pd["label"].astype(int)
    labels_pd["n_history_visits"] = labels_pd["n_history_visits"].astype(int)
    return visits_pd, labels_pd
