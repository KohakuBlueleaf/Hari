"""Shared Apple Silicon / Metal 4 runtime infrastructure for all Hari operators."""

from __future__ import annotations

from .cache import _DEFAULT_CACHE_DIR, _REPO_ROOT, ensure_cache_dir
from .device import (
    SystemInfo,
    get_system_info,
    has_metal4_support,
    metal_target,
    require_mps,
)
from .metal import (
    MetalDynamicKernel,
    MetalKernelRunner,
    wrap_metal_dynamic_kernel,
    wrap_metal_kernel,
)

__all__ = [
    "_REPO_ROOT",
    "_DEFAULT_CACHE_DIR",
    "ensure_cache_dir",
    "SystemInfo",
    "get_system_info",
    "has_metal4_support",
    "metal_target",
    "require_mps",
    "MetalKernelRunner",
    "MetalDynamicKernel",
    "wrap_metal_kernel",
    "wrap_metal_dynamic_kernel",
]
