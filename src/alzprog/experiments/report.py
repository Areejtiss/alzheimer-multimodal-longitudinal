"""Helpers to write experiment tables (CSV + Markdown) and figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from alzprog.data.cohort import Cohort  # noqa: E402
from alzprog.training.cv import seed_averaged  # noqa: E402
from alzprog.training.metrics import bootstrap_auc_diff  # noqa: E402


def to_markdown(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    cols = list(df.columns)
    fmt = lambda v: format(v, floatfmt) if isinstance(v, float) else str(v)  # noqa: E731
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def pretty_summary(summary: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """'0.812 ± 0.031' strings for the main metrics."""
    out = summary[keys].copy()
    for m in ["auc", "auprc", "bacc", "sens", "spec", "brier"]:
        out[m.upper()] = [f"{a:.3f} ± {s:.3f}" for a, s in zip(summary[f"{m}_mean"], summary[f"{m}_std"], strict=True)]
    return out


def paired_tests(preds: pd.DataFrame, cohort: Cohort, reference: str, others: list[str],
                 perturbation: str = "none", n_boot: int = 1000, subjects: set | None = None) -> pd.DataFrame:
    """Bootstrap ΔAUC = AUC(reference) - AUC(other), seed-averaged out-of-fold predictions."""
    y = cohort.labels.set_index("subject_id")["label"]
    ref = seed_averaged(preds, reference, perturbation)
    rows = []
    for other in others:
        p_o = seed_averaged(preds, other, perturbation)
        ids = ref.index.intersection(p_o.index)
        if subjects is not None:
            ids = ids.intersection(pd.Index(sorted(subjects)))
        r = bootstrap_auc_diff(y.loc[ids].to_numpy(), ref.loc[ids].to_numpy(), p_o.loc[ids].to_numpy(), n_boot)
        rows.append({"comparison": f"{reference} vs {other}", "n": len(ids), **r,
                     "significant": r["ci_low"] > 0 or r["ci_high"] < 0})
    return pd.DataFrame(rows)


def write_tables(out_dir: Path, name: str, tables: dict[str, pd.DataFrame], header: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = [f"# {header}\n"]
    for title, df in tables.items():
        df.to_csv(out_dir / f"{name}_{title.lower().replace(' ', '_')}.csv", index=False)
        parts.append(f"## {title}\n\n{to_markdown(df)}\n")
    path = out_dir / f"{name}.md"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def bar_auc(summary: pd.DataFrame, label_col: str, path: Path, title: str, highlight: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(summary) + 1.2))
    colors = ["#2a6f97" if r == highlight else "#9aa5b1" for r in summary[label_col]]
    ax.barh(summary[label_col], summary["auc_mean"], xerr=summary["auc_std"], color=colors, capsize=3)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("AUC-ROC (mean ± sd over folds × seeds)")
    ax.set_title(title)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def line_auc(curves: dict[str, pd.DataFrame], path: Path, title: str, xlabel: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, df in curves.items():
        ax.errorbar(df["x"], df["auc_mean"], yerr=df["auc_std"], marker="o", capsize=3, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("AUC-ROC")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
