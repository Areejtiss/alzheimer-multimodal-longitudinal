"""Single entry point to load any supported source as a ``LongTable``."""

from __future__ import annotations

from pathlib import Path

from alzprog.data.adni import clean_adnimerge, load_adnimerge
from alzprog.data.oasis import load_oasis2
from alzprog.data.schema import ADNI_FEATURES, LongTable
from alzprog.data.synthetic import generate_synthetic_adnimerge


def load_table(cfg: dict) -> LongTable:
    data = cfg["data"]
    source = data["source"]
    if source == "synthetic":
        syn = data["synthetic"]
        raw = generate_synthetic_adnimerge(syn["n_subjects"], syn["seed"])
        table = LongTable(clean_adnimerge(raw), ADNI_FEATURES, source="synthetic")
        table.validate()
        return table
    path = Path(data["raw_path"])
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. ADNI/OASIS data cannot be redistributed: download it with your "
            "own data-use agreement (see README), or use --set data.source=synthetic."
        )
    if source == "adni":
        return load_adnimerge(path)
    if source == "oasis2":
        return load_oasis2(path)
    raise ValueError(f"Unknown data source: {source}")
