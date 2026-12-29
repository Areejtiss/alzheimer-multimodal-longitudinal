"""YAML configuration loading with dotted-key overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def _parse_value(raw: str) -> Any:
    """Parse a CLI override value with YAML semantics (ints, floats, lists, bools)."""
    return yaml.safe_load(raw)


def set_by_path(cfg: dict, dotted: str, value: Any) -> None:
    """Set ``cfg['a']['b'] = value`` from ``dotted='a.b'``; missing keys are an error."""
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            raise KeyError(f"Unknown config section: {dotted}")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"Unknown config key: {dotted}")
    node[keys[-1]] = value


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    """Load a YAML config and apply ``key=value`` overrides."""
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got {item!r}")
        key, raw = item.split("=", 1)
        set_by_path(cfg, key.strip(), _parse_value(raw))
    return cfg


def with_overrides(cfg: dict, **dotted: Any) -> dict:
    """Return a deep copy of ``cfg`` with python-side overrides (``train__epochs=5``)."""
    out = copy.deepcopy(cfg)
    for key, value in dotted.items():
        set_by_path(out, key.replace("__", "."), value)
    return out
