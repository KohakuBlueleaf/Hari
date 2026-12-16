"""Shared Apple Silicon / Metal 4 runtime infrastructure for all Hari operators."""


from .cache import _DEFAULT_CACHE_DIR, _REPO_ROOT, ensure_cache_dir
from .device import (
    SystemInfo,
    get_system_info,
    has_metal4_support,
    has_mpp_int4_support,
    metal_family,
    metal_target,
    require_mps,
)
from .meta import (
    cached_float32_meta,
    cached_int32_meta,
    prep_adaln_modulation,
)
from .metal import (
    MetalDynamicKernel,
    MetalKernelRunner,
    ShaderExportSpec,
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
    "has_mpp_int4_support",
    "metal_family",
    "metal_target",
    "require_mps",
    "cached_int32_meta",
    "cached_float32_meta",
    "prep_adaln_modulation",
    "ShaderExportSpec",
    "MetalKernelRunner",
    "MetalDynamicKernel",
    "wrap_metal_kernel",
    "wrap_metal_dynamic_kernel",
]
