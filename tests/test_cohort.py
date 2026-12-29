import numpy as np
import pandas as pd

from alzprog.data.cohort import build_cohort, label_subject
from alzprog.data.schema import LongTable


def _visits(sid, months, dxs):
    return pd.DataFrame({"subject_id": sid, "month": months, "dx": dxs, "MMSE": 27.0})


def _label(months, dxs):
    return label_subject(_visits("s", months, dxs), ["MCI"], 12, 36, 3)


def test_converter_within_horizon():
    status, rec = _label([0, 6, 12, 24, 36], ["MCI", "MCI", "MCI", "MCI", "Dementia"])
    assert status == "ok" and rec["label"] == 1 and rec["t0"] == 12 and rec["event_month"] == 36


def test_conversion_after_horizon_is_stable():
    status, rec = _label([0, 12, 24, 48, 60], ["MCI", "MCI", "MCI", "MCI", "Dementia"])
    assert status == "ok" and rec["label"] == 0


def test_stable_needs_enough_follow_up():
    assert _label([0, 6, 12, 24], ["MCI"] * 4)[0] == "censored"
    status, rec = _label([0, 12, 48], ["MCI"] * 3)
    assert status == "ok" and rec["label"] == 0


def test_tolerance_on_follow_up():
    status, rec = _label([0, 12, 46], ["MCI"] * 3)  # 46 >= 12 + 36 - 3
    assert status == "ok" and rec["label"] == 0


def test_exclusions():
    assert _label([0, 12, 48], ["CN", "CN", "MCI"])[0] == "not_in_population"
    assert _label([0, 6, 12, 48], ["MCI", "Dementia", "MCI", "MCI"])[0] == "already_demented"
    assert _label([24, 48], ["MCI", "MCI"])[0] == "no_history_dx"


def test_anchor_is_last_history_visit_with_dx():
    status, rec = _label([0, 6, 12, 48], ["MCI", "MCI", np.nan, "MCI"])
    assert rec["t0"] == 6


def test_no_future_information_in_history(table, cohort):
    t0 = cohort.labels.set_index("subject_id")["t0"]
    h = cohort.history
    assert (h["month"] <= h["subject_id"].map(t0)).all()
    assert (h["dt"] <= 0).all()
    assert "dx" not in h.columns  # diagnosis is never an input


def test_future_values_do_not_change_inputs(table):
    df = table.df.copy()
    base = build_cohort(LongTable(df, table.features), ["MCI"], 12, 36, 3)
    df.loc[df["month"] > 12, "MMSE"] = -999.0  # corrupt every future visit
    corrupted = build_cohort(LongTable(df, table.features), ["MCI"], 12, 36, 3)
    pd.testing.assert_frame_equal(base.history, corrupted.history)


def test_attrition_adds_up(cohort):
    a = cohort.attrition
    excluded = sum(v for k, v in a.items() if k.startswith("excluded"))
    assert a["subjects in source"] == excluded + a["subjects in cohort"]
    assert 0.15 < cohort.labels["label"].mean() < 0.65
