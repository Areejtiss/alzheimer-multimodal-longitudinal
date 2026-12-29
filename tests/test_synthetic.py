import numpy as np

from alzprog.data.synthetic import generate_synthetic_adnimerge


def test_schema_matches_adnimerge(raw_synthetic):
    for col in ["RID", "VISCODE", "DX", "DX_bl", "AGE", "APOE4", "FDG", "AV45", "ABETA", "TAU",
                "ADAS13", "MMSE", "Hippocampus", "ICV"]:
        assert col in raw_synthetic.columns
    assert set(raw_synthetic["DX"].dropna()) <= {"CN", "MCI", "Dementia"}
    assert raw_synthetic.groupby("RID")["VISCODE"].first().eq("bl").all()


def test_realistic_missingness(raw_synthetic):
    bl = raw_synthetic[raw_synthetic["VISCODE"] == "bl"]
    pet = bl["AV45"].notna().mean()
    csf = bl["TAU"].notna().mean()
    cog = bl["MMSE"].notna().mean()
    assert 0.3 < pet < 0.7 and 0.2 < csf < 0.6 and cog > 0.9


def test_censored_csf_strings_present():
    df = generate_synthetic_adnimerge(n_subjects=800, seed=1)
    as_str = df["ABETA"].dropna().astype(str)
    assert as_str.str.startswith(">").any()


def test_deterministic():
    a = generate_synthetic_adnimerge(50, seed=7)
    b = generate_synthetic_adnimerge(50, seed=7)
    assert a.equals(b)


def test_dementia_is_absorbing(raw_synthetic):
    for _, g in raw_synthetic.groupby("RID"):
        dem = (g.sort_values("Month")["DX"] == "Dementia").to_numpy()
        if dem.any():
            assert dem[np.argmax(dem):].all()


def test_biomarker_cascade_direction(raw_synthetic):
    """Demented visits must show more atrophy, hypometabolism and worse cognition than CN."""
    g = raw_synthetic.groupby("DX")
    hip = (raw_synthetic["Hippocampus"] / raw_synthetic["ICV"]).groupby(raw_synthetic["DX"]).mean()
    assert hip["CN"] > hip["MCI"] > hip["Dementia"]
    assert g["FDG"].mean()["CN"] > g["FDG"].mean()["Dementia"]
    assert g["ADAS13"].mean()["CN"] < g["ADAS13"].mean()["MCI"] < g["ADAS13"].mean()["Dementia"]
