"""YAML configuration loader supporting `inherits` base merging."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file, recursively merging an optional `inherits` parent."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f) or {}

    parent_rel = data.pop("inherits", None)
    if parent_rel is None:
        return data

    parent_cfg = load_config(cfg_path.parent / parent_rel)
    return _deep_merge(parent_cfg, data)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged
