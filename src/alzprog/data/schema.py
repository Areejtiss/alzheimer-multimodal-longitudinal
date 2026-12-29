"""Common long-format schema and modality -> feature groups for each data source.

Long format (one row per subject visit):
    subject_id : str
    month      : float, months since the subject's baseline visit
    dx         : {"CN", "MCI", "Dementia"} or NaN
    <features> : float, NaN when not measured
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

MODALITIES: tuple[str, ...] = ("mri", "pet", "cog", "clin", "csf")
MODALITY_NAMES = {
    "mri": "IRM", "pet": "PET", "cog": "Cognition", "clin": "Clinique", "csf": "Biomarqueurs LCR",
}
DX_VALUES = ("CN", "MCI", "Dementia")

ADNI_FEATURES: dict[str, list[str]] = {
    # FreeSurfer volumes normalised by intracranial volume (ICV)
    "mri": ["Hippocampus", "Entorhinal", "Fusiform", "MidTemp", "Ventricles", "WholeBrain"],
    "pet": ["FDG", "AV45"],
    "cog": ["MMSE", "CDRSB", "ADAS11", "ADAS13", "RAVLT_immediate", "FAQ", "MOCA"],
    "clin": ["AGE_VISIT", "SEX_MALE", "PTEDUCAT", "APOE4"],
    "csf": ["ABETA", "TAU", "PTAU"],
}

OASIS2_FEATURES: dict[str, list[str]] = {
    "mri": ["nWBV", "eTIV", "ASF"],
    "cog": ["MMSE"],
    "clin": ["AGE_VISIT", "SEX_MALE", "EDUC", "SES"],
}


@dataclass
class LongTable:
    """Visits in long format plus the modality -> feature mapping that describes them."""

    df: pd.DataFrame
    features: dict[str, list[str]]
    source: str = "unknown"
    meta: dict = field(default_factory=dict)

    @property
    def modalities(self) -> list[str]:
        return [m for m in MODALITIES if self.features.get(m)]

    @property
    def all_features(self) -> list[str]:
        return [f for m in self.modalities for f in self.features[m]]

    def validate(self) -> None:
        missing = {"subject_id", "month", "dx", *self.all_features} - set(self.df.columns)
        if missing:
            raise ValueError(f"Long table is missing columns: {sorted(missing)}")
        bad_dx = set(self.df["dx"].dropna().unique()) - set(DX_VALUES)
        if bad_dx:
            raise ValueError(f"Unexpected diagnosis values: {bad_dx}")
        if self.df.duplicated(["subject_id", "month"]).any():
            raise ValueError("Duplicate (subject_id, month) rows")
