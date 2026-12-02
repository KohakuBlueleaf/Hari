"""Hari — High-performance Apple Silicon / Metal 4 operator library."""

from __future__ import annotations

# Isolate TileLang shader cache before importing any TileLang-backed operators.
from .runtime.cache import _DEFAULT_CACHE_DIR, _REPO_ROOT, ensure_cache_dir

ensure_cache_dir()

from . import bench, ops, runtime  # noqa: E402
from .ops import (  # noqa: E402
    compile_attention_kernel,
    dense_flash_attention,
    flash_attention,
    flash_attention_varlen,
    gemm,
    rmsnorm,
    silu_mul,
    softmax,
    vector_add,
)
from .runtime import SystemInfo, get_system_info, has_metal4_support, require_mps  # noqa: E402

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # Subpackages
    "runtime",
    "ops",
    "bench",
    # Public functional operators
    "flash_attention",
    "flash_attention_varlen",
    "dense_flash_attention",
    "compile_attention_kernel",
    "gemm",
    "rmsnorm",
    "silu_mul",
    "softmax",
    "vector_add",
    # Runtime helpers
    "SystemInfo",
    "get_system_info",
    "has_metal4_support",
    "require_mps",
    "_REPO_ROOT",
    "_DEFAULT_CACHE_DIR",
]
