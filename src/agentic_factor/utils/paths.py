from __future__ import annotations

import os
from pathlib import Path


def ensure_dir(path: str | Path) -> Path:
    """Ensure directory exists, create if not."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_project_root() -> Path:
    """Get project root directory."""
    return Path(__file__).parent.parent.parent.parent


def get_data_dir(subdir: str = "") -> Path:
    """Get data directory path."""
    root = get_project_root()
    data_dir = root / "data"
    if subdir:
        data_dir = data_dir / subdir
    return data_dir


def get_env_var(name: str, default: str | None = None) -> str | None:
    """Get environment variable with optional default."""
    return os.environ.get(name, default)


def require_env_var(name: str) -> str:
    """Get required environment variable, raise if not found."""
    value = os.environ.get(name)
    if value is None:
        raise ValueError(f"Required environment variable not found: {name}")
    return value
