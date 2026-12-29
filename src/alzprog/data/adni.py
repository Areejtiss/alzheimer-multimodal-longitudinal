"""ADNIMERGE loader: cleaning and conversion to the common long format."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from alzprog.data.schema import ADNI_FEATURES, LongTable

DX_MAP = {
    "CN": "CN", "NL": "CN",
    "MCI": "MCI",
    "Dementia": "Dementia", "AD": "Dementia",
}
CENSORED_COLUMNS = ("ABETA", "TAU", "PTAU")
MRI_VOLUMES = ADNI_FEATURES["mri"]


def viscode_to_month(code: str | float) -> float:
    """``'bl' -> 0``, ``'m06' -> 6``, ``'m108' -> 108``; anything else -> NaN."""
    if not isinstance(code, str):
        return np.nan
    code = code.strip().lower()
    if code in {"bl", "sc", "scmri"}:
        return 0.0
    m = re.fullmatch(r"m(\d+)", code)
    return float(m.group(1)) if m else np.nan


def parse_censored(series: pd.Series) -> pd.Series:
    """CSF assays report limits as strings (``'>1700'``, ``'<8'``): keep the limit value."""
    cleaned = series.astype(str).str.replace(r"^[<>]", "", regex=True).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def clean_adnimerge(raw: pd.DataFrame) -> pd.DataFrame:
    """Return the cleaned ADNIMERGE table in the common long format."""
    df = raw.copy()
    df["subject_id"] = df["RID"].astype(str)
    df["month"] = df["VISCODE"].map(viscode_to_month)
    if "Month" in df:  # fall back to the numeric month column when VISCODE is unusual
        df["month"] = df["month"].fillna(pd.to_numeric(df["Month"], errors="coerce"))
    df = df.dropna(subset=["month"])
    df["dx"] = df["DX"].map(DX_MAP)

    for col in CENSORED_COLUMNS:
        df[col] = parse_censored(df[col])

    # Head-size correction: volume / ICV (x1000), using the subject's median ICV when missing.
    icv = pd.to_numeric(df["ICV"], errors="coerce")
    icv = icv.fillna(icv.groupby(df["subject_id"]).transform("median"))
    for col in MRI_VOLUMES:
        df[col] = pd.to_numeric(df[col], errors="coerce") / icv * 1000.0

    df["AGE_VISIT"] = pd.to_numeric(df["AGE"], errors="coerce") + df["month"] / 12.0
    df["SEX_MALE"] = (df["PTGENDER"] == "Male").astype(float).where(df["PTGENDER"].notna())

    features = [f for fs in ADNI_FEATURES.values() for f in fs]
    for col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    out = df[["subject_id", "month", "dx", *features]]
    # One row per (subject, month): keep the most complete record.
    out = (
        out.assign(_n=out[features].notna().sum(axis=1))
        .sort_values(["subject_id", "month", "_n"])
        .drop_duplicates(["subject_id", "month"], keep="last")
        .drop(columns="_n")
        .sort_values(["subject_id", "month"])
        .reset_index(drop=True)
    )
    return out


def load_adnimerge(path: str | Path) -> LongTable:
    raw = pd.read_csv(path, low_memory=False)
    table = LongTable(clean_adnimerge(raw), ADNI_FEATURES, source="adni", meta={"path": str(path)})
    table.validate()
    return table
