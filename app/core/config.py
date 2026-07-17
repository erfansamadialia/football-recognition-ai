from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

_lock = threading.Lock()
_cached_config: Dict[str, Any] | None = None
_cached_path: Path | None = None

def load_config(path: str | Path = DEFAULT_CONFIG_PATH, force_reload: bool = False) -> Dict[str, Any]:
    global _cached_config, _cached_path
    path = Path(path)

    with _lock:
        if _cached_config is not None and not force_reload and _cached_path == path:
            return _cached_config

        if not path.exists():
            raise FileNotFoundError(
                f"Config file not found at {path}. Run this project from its root "
                f"directory, or pass an explicit path to load_config()."
            )

        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        cfg = _apply_env_overrides(cfg)
        _cached_config = cfg
        _cached_path = path
        return cfg

def _apply_env_overrides(cfg: Dict[str, Any]) -> Dict[str, Any]:
    if os.getenv("BATCH_SIZE"):
        cfg["data"]["batch_size"] = int(os.getenv("BATCH_SIZE"))
    if os.getenv("EPOCHS"):
        cfg["training"]["epochs"] = int(os.getenv("EPOCHS"))
    if os.getenv("API_PORT"):
        cfg["api"]["port"] = int(os.getenv("API_PORT"))
    return cfg

def get_config() -> Dict[str, Any]:
    return load_config()

def resolve_path(relative_path: str) -> Path:
    p = Path(relative_path)
    return p if p.is_absolute() else PROJECT_ROOT / p
