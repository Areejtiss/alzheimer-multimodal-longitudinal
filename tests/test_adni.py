import numpy as np
import pandas as pd

from alzprog.data.adni import clean_adnimerge, parse_censored, viscode_to_month


def test_viscode_to_month():
    assert viscode_to_month("bl") == 0
    assert viscode_to_month("m06") == 6
    assert viscode_to_month("m108") == 108
    assert np.isnan(viscode_to_month("uns1"))
    assert np.isnan(viscode_to_month(np.nan))


def test_parse_censored():
    s = pd.Series([">1700", "<200", "523.4", None, "<8"])
    out = parse_censored(s)
    assert out.tolist()[:3] == [1700.0, 200.0, 523.4]
    assert np.isnan(out[3]) and out[4] == 8.0


def test_clean_long_format(table):
    df = table.df
    table.validate()
    assert not df.duplicated(["subject_id", "month"]).any()
    assert df["ABETA"].dtype == float
    # ICV-normalised hippocampus is a few per mille of ICV
    assert df["Hippocampus"].dropna().between(1, 10).all()
    assert (df["AGE_VISIT"] >= 55).all()


def test_duplicates_keep_most_complete():
    raw = pd.DataFrame({
        "RID": [1, 1], "VISCODE": ["bl", "bl"], "DX": ["MCI", "MCI"], "AGE": [70, 70],
        "PTGENDER": ["Male", "Male"], "PTEDUCAT": [16, 16], "APOE4": [1, 1],
        "FDG": [np.nan, 6.1], "AV45": [np.nan, 1.2], "ABETA": [np.nan, "800"], "TAU": [np.nan, 300],
        "PTAU": [np.nan, 30], "CDRSB": [1.5, 1.5], "ADAS11": [9, 9], "ADAS13": [15, 15], "MMSE": [27, 27],
        "RAVLT_immediate": [35, 35], "FAQ": [2, 2], "MOCA": [24, 24], "Ventricles": [3e4, 3e4],
        "Hippocampus": [7e3, 7e3], "WholeBrain": [1e6, 1e6], "Entorhinal": [3.5e3, 3.5e3],
        "Fusiform": [1.7e4, 1.7e4], "MidTemp": [1.9e4, 1.9e4], "ICV": [1.5e6, 1.5e6],
    })
    out = clean_adnimerge(raw)
    assert len(out) == 1 and out["FDG"].iloc[0] == 6.1
