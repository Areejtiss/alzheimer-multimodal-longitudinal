"""Synthetic longitudinal cohort with the ADNIMERGE schema.

Why: ADNI access requires an approved Data Use Agreement and the data cannot be
redistributed. This generator lets the whole pipeline (ETL -> model -> experiments)
run from a fresh clone and in CI, with the same column names, codes and quirks
as ``ADNIMERGE.csv`` (VISCODE strings, censored CSF values such as ``">1700"``,
missing modalities, irregular visits, dropout).

Generative model (biomarker cascade, Jack et al. 2013):
    * each subject has a latent disease severity ``z(t) = z0 + r * t`` (t in years);
    * the progression rate ``r`` is driven by a latent amyloid status ``A`` and APOE4;
    * each biomarker is a sigmoid of ``z`` shifted in time:
      amyloid (earliest) -> tau -> FDG hypometabolism -> MRI atrophy -> cognition;
    * diagnosis is CN / MCI / Dementia from thresholds on ``z`` (monotone).

So amyloid/tau tell *how fast* a subject progresses, cognition tells *where* the
subject is now: the modalities are complementary, as in the real disease.
Results obtained on this data illustrate the pipeline; they are not clinical findings.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SCHEDULE = {  # month -> VISCODE
    0: "bl", 6: "m06", 12: "m12", 18: "m18", 24: "m24", 36: "m36",
    48: "m48", 60: "m60", 72: "m72", 84: "m84",
}
PET_MONTHS = {0, 12, 24, 48, 72}
CSF_MONTHS = {0, 12, 24, 48}
DX_CN_MAX, DX_MCI_MAX = -1.0, 1.0


def _sig(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def _sample_subject(rng: np.random.Generator, rid: int) -> list[dict]:
    group = rng.choice(["CN", "MCI", "AD"], p=[0.30, 0.50, 0.20])
    # Latent amyloid status: more frequent along the clinical continuum.
    p_amyloid = {"CN": 0.30, "MCI": 0.55, "AD": 0.90}[group]
    amyloid = rng.random() < p_amyloid
    apoe_p = [0.35, 0.45, 0.20] if amyloid else [0.75, 0.22, 0.03]
    apoe4 = int(rng.choice([0, 1, 2], p=apoe_p))

    z0 = {"CN": rng.uniform(-3.0, -1.1), "MCI": rng.uniform(-0.95, 0.9), "AD": rng.uniform(1.1, 2.5)}[group]
    rate = 0.04 + 0.28 * amyloid + 0.06 * apoe4 + rng.normal(0, 0.08)
    rate = max(rate, 0.01)

    age0 = float(np.clip(rng.normal(73, 7), 55, 90))
    sex = rng.choice(["Male", "Female"])
    educ = int(np.clip(round(rng.normal(16, 2.8)), 6, 20))
    icv = rng.normal(1.5e6, 1.5e5) * (1.07 if sex == "Male" else 0.95)
    head = icv / 1.5e6
    has_pet = rng.random() < 0.55
    has_csf = rng.random() < 0.45
    has_moca = rng.random() < 0.70
    # Subject-level random effects (stable individual offsets).
    re = {k: rng.normal(0, 1) for k in ["hip", "ent", "fus", "mt", "ven", "wb", "fdg", "cog", "tau"]}
    dropout_hazard = {"CN": 0.06, "MCI": 0.09, "AD": 0.18}[group]

    rows: list[dict] = []
    dementia = False
    for month, viscode in SCHEDULE.items():
        if month == 18 and group != "MCI":
            continue
        if month > 0:
            if rng.random() < dropout_hazard:
                break
            if rng.random() < 0.08:  # missed visit
                continue
        t = month / 12.0
        z = z0 + rate * t
        age = age0 + t
        # Diagnosis with small per-visit threshold jitter; dementia is absorbing.
        jitter = rng.normal(0, 0.12)
        if dementia or z >= DX_MCI_MAX + jitter:
            dx, dementia = "Dementia", True
        elif z >= DX_CN_MAX + jitter:
            dx = "MCI"
        else:
            dx = "CN"

        a_stage = _sig(1.6 * (z + 2.5)) if amyloid else 0.0
        tau_stage = _sig(1.4 * (z + 1.0)) * (1.0 if amyloid else 0.35)
        fdg_stage = _sig(1.3 * (z + 0.3))
        mri_stage = _sig(1.2 * (z - 0.0))
        cog_stage = _sig(1.5 * (z - 0.4))
        aging = age - 73.0

        row: dict = {
            "RID": rid, "PTID": f"SYN_S_{rid:05d}", "VISCODE": viscode, "Month": month,
            "EXAMDATE": (pd.Timestamp("2010-01-01") + pd.Timedelta(days=int(30.44 * month + rng.normal(0, 12)))).date().isoformat(),
            "DX_bl": {"CN": "CN", "MCI": "LMCI", "AD": "AD"}[group], "DX": dx,
            "AGE": round(age0, 1), "PTGENDER": sex, "PTEDUCAT": educ,
            "APOE4": apoe4 if rng.random() > 0.02 else np.nan,
        }
        # --- MRI (FreeSurfer volumes, mm^3), ~85 % available per visit
        if rng.random() < 0.85:
            n = lambda s: rng.normal(0, s)  # noqa: E731
            row.update({
                "Hippocampus": head * (7400 - 1900 * mri_stage - 28 * aging + 650 * re["hip"]) + n(150),
                "Entorhinal": head * (3800 - 1100 * mri_stage - 12 * aging + 380 * re["ent"]) + n(120),
                "Fusiform": head * (18000 - 2600 * mri_stage - 40 * aging + 1300 * re["fus"]) + n(350),
                "MidTemp": head * (20000 - 3200 * mri_stage - 45 * aging + 1500 * re["mt"]) + n(400),
                "Ventricles": head * (30000 + 26000 * mri_stage + 900 * aging + 7000 * re["ven"]) + n(1200),
                "WholeBrain": head * (1.04e6 - 90000 * mri_stage - 3500 * aging + 25000 * re["wb"]) + n(6000),
                "ICV": icv + rng.normal(0, 8000),
            })
        # --- PET (FDG + amyloid AV45), subject subset, sparse visits
        if has_pet and month in PET_MONTHS and rng.random() < 0.85:
            row["FDG"] = 6.6 - 1.7 * fdg_stage + 0.35 * re["fdg"] + rng.normal(0, 0.25)
            row["AV45"] = 1.0 + 0.45 * a_stage + rng.normal(0, 0.05)
        # --- CSF biomarkers, subject subset, with ADNI-style censoring
        if has_csf and month in CSF_MONTHS and rng.random() < 0.75:
            abeta = 1350 - 750 * a_stage + rng.normal(0, 180)
            row["ABETA"] = ">1700" if abeta > 1700 else ("<200" if abeta < 200 else round(abeta, 1))
            row["TAU"] = round(max(80.0, 220 + 230 * tau_stage + 30 * re["tau"] + rng.normal(0, 40)), 1)
            row["PTAU"] = round(max(8.0, 20 + 25 * tau_stage + 3 * re["tau"] + rng.normal(0, 4)), 2)
        # --- Cognitive battery, ~95 % available
        if rng.random() < 0.95:
            c = float(np.clip(cog_stage + 0.08 * re["cog"] - 0.012 * (educ - 16) + rng.normal(0, 0.07), 0, 1))
            row.update({
                "MMSE": float(np.clip(round(29.3 - 11 * c + rng.normal(0, 1.0)), 0, 30)),
                "CDRSB": float(np.clip(round(2 * (0.1 + 7 * c + rng.normal(0, 0.5))) / 2, 0, 18)),
                "ADAS11": float(np.clip(5 + 22 * c + rng.normal(0, 2.5), 0, 70)),
                "ADAS13": float(np.clip(8.5 + 30 * c + rng.normal(0, 3.0), 0, 85)),
                "RAVLT_immediate": float(np.clip(round(46 - 26 * c + rng.normal(0, 5)), 0, 75)),
                "FAQ": float(np.clip(round(0.3 + 21 * c + rng.normal(0, 2)), 0, 30)),
            })
            if has_moca:
                row["MOCA"] = float(np.clip(round(26 - 11 * c + rng.normal(0, 1.5)), 0, 30))
        rows.append(row)
    return rows


def generate_synthetic_adnimerge(n_subjects: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Return a synthetic ADNIMERGE-like long table (one row per subject visit)."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for i in range(n_subjects):
        rows.extend(_sample_subject(rng, rid=1000 + i))
    df = pd.DataFrame(rows)
    cols = [
        "RID", "PTID", "VISCODE", "EXAMDATE", "Month", "DX_bl", "DX", "AGE", "PTGENDER", "PTEDUCAT",
        "APOE4", "FDG", "AV45", "ABETA", "TAU", "PTAU", "CDRSB", "ADAS11", "ADAS13", "MMSE",
        "RAVLT_immediate", "FAQ", "MOCA", "Ventricles", "Hippocampus", "WholeBrain", "Entorhinal",
        "Fusiform", "MidTemp", "ICV",
    ]
    for c in cols:
        if c not in df:
            df[c] = np.nan
    return df[cols]


def write_synthetic(path: str | Path, n_subjects: int = 1500, seed: int = 0) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    generate_synthetic_adnimerge(n_subjects, seed).to_csv(path, index=False)
    return path
