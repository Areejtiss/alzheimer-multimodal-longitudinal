"""Cohort selection and pMCI / sMCI labelling without look-ahead leakage.

For each subject:
    history  = visits with ``month <= history_window``
    t0       = last history visit with a diagnosis (anchor = prediction time)
    keep if  dx(t0) in population and no history visit is already "Dementia"
    label 1  if a visit in ``(t0, t0 + horizon]`` has dx == "Dementia"       (pMCI)
    label 0  if no such visit and follow-up reaches ``t0 + horizon - tol``  (sMCI)
    excluded otherwise (censored: label unknown)

Only visits with ``month <= t0`` are returned as model inputs; future visits are used
for the label and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from alzprog.data.schema import LongTable


@dataclass
class Cohort:
    labels: pd.DataFrame          # subject_id, t0, label, event_month, n_history_visits
    history: pd.DataFrame         # visits used as inputs, with dt = month - t0 (<= 0)
    features: dict[str, list[str]]
    attrition: dict[str, int] = field(default_factory=dict)

    @property
    def n_pos(self) -> int:
        return int(self.labels["label"].sum())

    def summary(self) -> str:
        n = len(self.labels)
        lines = [f"{k:<38s}{v:>6d}" for k, v in self.attrition.items()]
        lines.append(f"{'pMCI (label=1)':<38s}{self.n_pos:>6d}  ({self.n_pos / max(n, 1):.1%})")
        lines.append(f"{'sMCI (label=0)':<38s}{n - self.n_pos:>6d}")
        return "\n".join(lines)


def label_subject(
    visits: pd.DataFrame, population: list[str], history_window: float, horizon: float, tolerance: float
) -> tuple[str, dict | None]:
    """Return (status, record). Status is 'ok' or the reason the subject is excluded."""
    visits = visits.sort_values("month")
    hist = visits[visits["month"] <= history_window]
    hist_dx = hist.dropna(subset=["dx"])
    if hist_dx.empty:
        return "no_history_dx", None
    t0 = float(hist_dx["month"].iloc[-1])
    if hist_dx["dx"].iloc[-1] not in population:
        return "not_in_population", None
    if (hist_dx["dx"] == "Dementia").any():
        return "already_demented", None

    future = visits[(visits["month"] > t0)].dropna(subset=["dx"])
    conv = future[(future["dx"] == "Dementia") & (future["month"] <= t0 + horizon)]
    if not conv.empty:
        label, event = 1, float(conv["month"].iloc[0])
    elif not future.empty and future["month"].max() >= t0 + horizon - tolerance:
        label, event = 0, float("nan")
    else:
        return "censored", None
    return "ok", {
        "subject_id": visits["subject_id"].iloc[0], "t0": t0, "label": label,
        "event_month": event, "n_history_visits": int((hist["month"] <= t0).sum()),
    }


def build_cohort(
    table: LongTable,
    population: list[str] | tuple[str, ...] = ("MCI",),
    history_window: float = 12,
    horizon: float = 36,
    tolerance: float = 3,
) -> Cohort:
    df = table.df
    attrition = {"subjects in source": int(df["subject_id"].nunique())}
    reasons: dict[str, int] = {}
    records = []
    for _, visits in df.groupby("subject_id", sort=True):
        status, rec = label_subject(visits, list(population), history_window, horizon, tolerance)
        if rec is None:
            reasons[status] = reasons.get(status, 0) + 1
        else:
            records.append(rec)
    for reason in ["no_history_dx", "not_in_population", "already_demented", "censored"]:
        attrition[f"excluded: {reason}"] = reasons.get(reason, 0)
    labels = pd.DataFrame(records, columns=["subject_id", "t0", "label", "event_month", "n_history_visits"])
    attrition["subjects in cohort"] = len(labels)

    hist = df.merge(labels[["subject_id", "t0"]], on="subject_id", how="inner")
    hist = hist[hist["month"] <= hist["t0"]].copy()
    hist["dt"] = hist["month"] - hist["t0"]
    hist = hist.drop(columns=["t0", "dx"]).sort_values(["subject_id", "month"]).reset_index(drop=True)
    return Cohort(labels=labels.reset_index(drop=True), history=hist, features=table.features, attrition=attrition)
