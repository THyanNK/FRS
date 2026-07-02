from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    cfg["__config_dir__"] = str(config_path.parent)
    return cfg


def deep_get(mapping: dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    cur: Any = mapping
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def resolve_config_path(cfg: dict[str, Any], dotted_key: str, default: Any = None) -> Path:
    raw = deep_get(cfg, dotted_key, default)
    if raw is None:
        raise KeyError(f"Missing config path: {dotted_key}")
    path = Path(str(raw))
    if path.is_absolute():
        return path

    config_dir = Path(str(cfg.get("__config_dir__", ".")))
    workspace_raw = deep_get(cfg, "paths.workspace_root", ".")
    workspace = Path(str(workspace_raw))
    if not workspace.is_absolute():
        workspace = (config_dir / workspace).resolve()
    return (workspace / path).resolve()
