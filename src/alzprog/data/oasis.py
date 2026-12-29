"""OASIS-2 longitudinal loader (``oasis_longitudinal.csv``) -> common long format.

OASIS-2 has no PET / CSF, so only MRI, cognition and clinical modalities are present.
Diagnosis is derived from the Clinical Dementia Rating, a common proxy:
CDR 0 -> CN, CDR 0.5 -> MCI (very mild impairment), CDR >= 1 -> Dementia.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from alzprog.data.schema import OASIS2_FEATURES, LongTable


def cdr_to_dx(cdr: float) -> str | float:
    if pd.isna(cdr):
        return np.nan
    if cdr == 0:
        return "CN"
    return "MCI" if cdr == 0.5 else "Dementia"


def clean_oasis2(raw: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame({
        "subject_id": raw["Subject ID"].astype(str),
        "month": pd.to_numeric(raw["MR Delay"], errors="coerce") / 30.44,
        "dx": pd.to_numeric(raw["CDR"], errors="coerce").map(cdr_to_dx),
        "nWBV": raw["nWBV"], "eTIV": raw["eTIV"], "ASF": raw["ASF"],
        "MMSE": raw["MMSE"],
        "AGE_VISIT": raw["Age"],
        "SEX_MALE": (raw["M/F"] == "M").astype(float),
        "EDUC": raw["EDUC"], "SES": raw["SES"],
    })
    df["month"] = df["month"].round(1)
    num = [c for c in df.columns if c not in {"subject_id", "dx"}]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    return (
        df.dropna(subset=["month"])
        .drop_duplicates(["subject_id", "month"], keep="last")
        .sort_values(["subject_id", "month"])
        .reset_index(drop=True)
    )


def load_oasis2(path: str | Path) -> LongTable:
    table = LongTable(clean_oasis2(pd.read_csv(path)), OASIS2_FEATURES, source="oasis2", meta={"path": str(path)})
    table.validate()
    return table
