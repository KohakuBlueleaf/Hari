"""Repository-local shader cache isolation for Hari."""

from __future__ import annotations

import os
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _PACKAGE_ROOT.parents[1]
_DEFAULT_CACHE_DIR = _REPO_ROOT / ".cache" / "tilelang"


def ensure_cache_dir() -> Path:
    """Keep TileLang JIT cache isolated inside the repo by default when editable."""
    if (_REPO_ROOT / "pyproject.toml").exists():
        os.environ.setdefault("TILELANG_CACHE_DIR", str(_DEFAULT_CACHE_DIR))
        return Path(os.environ["TILELANG_CACHE_DIR"])
    return Path(os.environ.get("TILELANG_CACHE_DIR", str(Path.home() / ".cache" / "hari")))


__all__ = ["_REPO_ROOT", "_DEFAULT_CACHE_DIR", "ensure_cache_dir"]
