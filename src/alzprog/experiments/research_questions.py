"""Experiment protocols for the three research questions.

Every method is evaluated on the same subject-level folds and seeds (paired design).

RQ1  multimodal vs unimodal      : same network, input modalities changed
RQ2  longitudinal vs static      : same network, full history vs anchor visit only
RQ3  robustness to missing data  : test-time removal of modalities / visits,
                                   network trained with vs without modality dropout
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from alzprog.baselines import run_baseline_cv
from alzprog.data.cohort import Cohort
from alzprog.data.masking import (
    drop_modality,
    drop_random_visits,
    keep_last_visits,
    random_block_drop,
)
from alzprog.data.schema import MODALITY_NAMES
from alzprog.experiments.report import bar_auc, line_auc, paired_tests, pretty_summary, write_tables
from alzprog.training.cv import DeepSpec, run_deep_cv, summarize
from alzprog.utils import get_logger

log = get_logger(__name__)


def _complete_case_subjects(cohort: Cohort, modalities: list[str]) -> set:
    """Subjects whose history contains every modality at least once."""
    h = cohort.history
    ok = pd.Series(True, index=pd.Index(cohort.labels["subject_id"]))
    for m in modalities:
        has = h[cohort.features[m]].notna().any(axis=1).groupby(h["subject_id"]).any()
        ok &= has.reindex(ok.index, fill_value=False)
    return set(ok[ok].index)


def _subset_summary(preds: pd.DataFrame, subjects: set) -> pd.DataFrame:
    return summarize(preds[preds["subject_id"].isin(subjects)])


# --------------------------------------------------------------------------- RQ1
def run_rq1(cohort: Cohort, cfg: dict, out_dir: Path) -> dict[str, pd.DataFrame]:
    mods = [m for m in ("mri", "pet", "cog", "clin", "csf") if cohort.features.get(m)]
    specs = [DeepSpec(f"uni:{m}", modalities=[m]) for m in mods]
    if {"mri", "pet"} <= set(mods):
        specs.append(DeepSpec("imaging:mri+pet", modalities=["mri", "pet"]))
    if "cog" in mods:
        specs.append(DeepSpec("multi:no-cog", modalities=[m for m in mods if m != "cog"]))
    specs.append(DeepSpec("multi:all", modalities=mods))

    preds = pd.concat([run_deep_cv(cohort, cfg, s) for s in specs], ignore_index=True)
    preds = pd.concat([preds,
                       run_baseline_cv(cohort, cfg, "logreg", mods, longitudinal=False, name="baseline:logreg-all"),
                       run_baseline_cv(cohort, cfg, "hgb", mods, longitudinal=False, name="baseline:hgb-all")],
                      ignore_index=True)
    preds.to_parquet(out_dir / "rq1_predictions.parquet", index=False)
    summary = summarize(preds).drop(columns="perturbation")
    complete = _complete_case_subjects(cohort, mods)
    summary_cc = _subset_summary(preds, complete).drop(columns="perturbation")
    others = [s.name for s in specs if s.name != "multi:all"] + ["baseline:logreg-all", "baseline:hgb-all"]
    tests = paired_tests(preds, cohort, "multi:all", others, n_boot=cfg["eval"]["n_bootstrap"])
    tests_cc = paired_tests(preds, cohort, "multi:all", others, n_boot=cfg["eval"]["n_bootstrap"], subjects=complete)

    tables = {
        "Summary": pretty_summary(summary, ["method"]),
        "Paired tests": tests,
        f"Complete cases (n={len(complete)})": pretty_summary(summary_cc, ["method"]),
        "Paired tests complete cases": tests_cc,
    }
    write_tables(out_dir, "rq1", tables, "RQ1 — Multimodal vs unimodal")
    bar_auc(summary, "method", out_dir / "rq1_auc.png", "RQ1 — AUC by input modalities", highlight="multi:all")
    return {"summary": summary, "tests": tests}


# --------------------------------------------------------------------------- RQ2
def run_rq2(cohort: Cohort, cfg: dict, out_dir: Path) -> dict[str, pd.DataFrame]:
    specs = [
        DeepSpec("static:anchor-only", max_visits=1, overrides={"model__temporal": "last"}),
        DeepSpec("long:gru"),
        DeepSpec("long:transformer", overrides={"model__temporal": "transformer"}),
        DeepSpec("long:mean", overrides={"model__temporal": "mean"}),
    ]
    preds = pd.concat([run_deep_cv(cohort, cfg, s) for s in specs], ignore_index=True)
    for kind in ("logreg", "hgb"):
        for longi in (False, True):
            preds = pd.concat([preds, run_baseline_cv(cohort, cfg, kind, longitudinal=longi,
                                                      name=f"baseline:{kind}-{'long' if longi else 'static'}")],
                              ignore_index=True)
    preds.to_parquet(out_dir / "rq2_predictions.parquet", index=False)
    summary = summarize(preds).drop(columns="perturbation")
    multi_visit = set(cohort.labels.loc[cohort.labels["n_history_visits"] >= 2, "subject_id"])
    summary_mv = _subset_summary(preds, multi_visit).drop(columns="perturbation")
    nb = cfg["eval"]["n_bootstrap"]
    tests = pd.concat([
        paired_tests(preds, cohort, "long:gru", ["static:anchor-only", "long:transformer", "long:mean"], n_boot=nb),
        paired_tests(preds, cohort, "baseline:logreg-long", ["baseline:logreg-static"], n_boot=nb),
        paired_tests(preds, cohort, "baseline:hgb-long", ["baseline:hgb-static"], n_boot=nb),
    ], ignore_index=True)
    tests_mv = paired_tests(preds, cohort, "long:gru", ["static:anchor-only"], n_boot=nb, subjects=multi_visit)
    visits = cohort.labels["n_history_visits"].value_counts().sort_index().rename_axis("history_visits").reset_index(name="subjects")
    tables = {
        "Summary": pretty_summary(summary, ["method"]),
        "Paired tests": tests,
        f"Subjects with 2+ visits (n={len(multi_visit)})": pretty_summary(summary_mv, ["method"]),
        "Paired tests 2+ visits": tests_mv,
        "History length": visits,
    }
    write_tables(out_dir, "rq2", tables, "RQ2 — Longitudinal vs static")
    bar_auc(summary, "method", out_dir / "rq2_auc.png", "RQ2 — AUC, longitudinal vs static", highlight="long:gru")
    return {"summary": summary, "tests": tests}


# --------------------------------------------------------------------------- RQ3
RANDOM_P = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


def rq3_perturbations(cohort: Cohort) -> dict:
    mods = [m for m in ("mri", "pet", "cog", "clin", "csf") if cohort.features.get(m)]
    perts: dict = {f"drop:{m}": partial(lambda a, layout, rng, m: drop_modality(a, layout, m), m=m) for m in mods}
    for p in RANDOM_P[1:]:
        perts[f"random:{p:.1f}"] = partial(lambda a, layout, rng, p: random_block_drop(a, layout, p, rng), p=p)
    perts["visits:anchor-only"] = lambda a, layout, rng: keep_last_visits(a, 1)
    perts["visits:drop-50%"] = lambda a, layout, rng: drop_random_visits(a, 0.5, rng)
    return perts


def run_rq3(cohort: Cohort, cfg: dict, out_dir: Path) -> dict[str, pd.DataFrame]:
    perts = rq3_perturbations(cohort)
    md = cfg["model"]["modality_dropout"] or 0.2
    specs = [
        DeepSpec(f"mmln+moddrop({md})", overrides={"model__modality_dropout": md}, perturbations=perts),
        DeepSpec("mmln-no-moddrop", overrides={"model__modality_dropout": 0.0}, perturbations=perts),
    ]
    preds = pd.concat([run_deep_cv(cohort, cfg, s) for s in specs], ignore_index=True)
    preds.to_parquet(out_dir / "rq3_predictions.parquet", index=False)
    summary = summarize(preds)
    base = summary[summary["perturbation"] == "none"].set_index("method")["auc_mean"]
    summary["delta_auc_vs_full"] = summary["auc_mean"] - summary["method"].map(base)

    def by_pert(prefix: str) -> pd.DataFrame:
        s = summary[summary["perturbation"].str.startswith(prefix) | (summary["perturbation"] == "none")]
        return s.pivot(index="perturbation", columns="method", values="auc_mean").reset_index()

    curves = {}
    for spec in specs:
        s = summary[summary["method"] == spec.name].set_index("perturbation")
        rows = [{"x": p, "auc_mean": s.loc["none" if p == 0 else f"random:{p:.1f}", "auc_mean"],
                 "auc_std": s.loc["none" if p == 0 else f"random:{p:.1f}", "auc_std"]} for p in RANDOM_P]
        curves[spec.name] = pd.DataFrame(rows)
    line_auc(curves, out_dir / "rq3_random_missing.png", "RQ3 — AUC vs share of missing modality blocks",
             "probability of masking each (visit, modality) block at test time")

    nb = cfg["eval"]["n_bootstrap"]
    tests = pd.concat([
        paired_tests(preds, cohort, specs[0].name, [specs[1].name], perturbation=p, n_boot=nb).assign(perturbation=p)
        for p in ["none", "drop:cog", "random:0.5", "visits:anchor-only"] if p in set(preds["perturbation"])
    ], ignore_index=True)
    drop_table = by_pert("drop:")
    drop_table["perturbation"] = drop_table["perturbation"].map(
        lambda p: "none (all modalities)" if p == "none" else f"without {MODALITY_NAMES.get(p.split(':')[1], p)}")
    tables = {
        "Modality removed at test time (AUC)": drop_table,
        "Random block masking (AUC)": by_pert("random:"),
        "Visits removed at test time (AUC)": by_pert("visits:"),
        "Modality dropout vs none (paired)": tests,
        "Full summary": summary[["method", "perturbation", "auc_mean", "auc_std", "delta_auc_vs_full", "bacc_mean"]],
    }
    write_tables(out_dir, "rq3", tables, "RQ3 — Robustness to missing modalities and visits")
    return {"summary": summary, "tests": tests}


RUNNERS = {"rq1": run_rq1, "rq2": run_rq2, "rq3": run_rq3}


def run_experiments(which: str, cohort: Cohort, cfg: dict) -> None:
    out = Path(cfg["output_dir"]) / cfg["data"]["source"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "cohort.txt").write_text(cohort.summary(), encoding="utf-8")
    for name in (["rq1", "rq2", "rq3"] if which == "all" else [which]):
        log.info("===== %s =====", name.upper())
        np.random.seed(cfg["seed"])  # noqa: NPY002
        RUNNERS[name](cohort, cfg, out)
        log.info("%s written to %s", name.upper(), out)
