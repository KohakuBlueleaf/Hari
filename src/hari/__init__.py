"""Hari — High-performance Apple Silicon / Metal operator library."""

# Isolate TileLang shader cache before importing any TileLang-backed operators.
from .runtime.cache import _DEFAULT_CACHE_DIR, _REPO_ROOT, ensure_cache_dir

ensure_cache_dir()

from . import bench, ops, runtime  # noqa: E402
from .ops import (  # noqa: E402
    adaln,
    apply_rope,
    apply_rope1,
    apply_rope1_,
    apply_rope_,
    apply_rope_split_half,
    apply_rope_split_half1,
    apply_rope_split_half1_,
    apply_rope_split_half_,
    compile_attention_kernel,
    dense_flash_attention,
    flash_attention,
    flash_attention_varlen,
    gemm,
    group_norm_silu_pad3d,
    group_norm_silu_pad3d_out,
    group_norm_stats3d,
    layernorm,
    rms_adaln,
    rms_gated_residual,
    rms_rope,
    rms_rope1,
    rms_rope1_,
    rms_rope_,
    rms_rope_split_half,
    rms_rope_split_half1,
    rms_rope_split_half1_,
    rms_rope_split_half_,
    rmsnorm,
    silu_mul,
    softmax,
    vector_add,
)
from .runtime import (  # noqa: E402
    ShaderExportSpec,
    SystemInfo,
    get_system_info,
    has_metal4_support,
    has_mpp_int4_support,
    metal_family,
    require_mps,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    # Subpackages
    "runtime",
    "ops",
    "bench",
    # Attention
    "flash_attention",
    "flash_attention_varlen",
    "dense_flash_attention",
    "compile_attention_kernel",
    # Matrix multiplication
    "gemm",
    # Normalization & modulation
    "rmsnorm",
    "layernorm",
    "adaln",
    "rms_adaln",
    "rms_gated_residual",
    "group_norm_stats3d",
    "group_norm_silu_pad3d",
    "group_norm_silu_pad3d_out",
    # Positional encoding (RoPE & fused RMS-RoPE)
    "apply_rope",
    "apply_rope_",
    "apply_rope1",
    "apply_rope1_",
    "apply_rope_split_half",
    "apply_rope_split_half_",
    "apply_rope_split_half1",
    "apply_rope_split_half1_",
    "rms_rope",
    "rms_rope_",
    "rms_rope1",
    "rms_rope1_",
    "rms_rope_split_half",
    "rms_rope_split_half_",
    "rms_rope_split_half1",
    "rms_rope_split_half1_",
    # Activations, reductions & elementwise
    "silu_mul",
    "softmax",
    "vector_add",
    # Runtime helpers
    "ShaderExportSpec",
    "SystemInfo",
    "get_system_info",
    "has_metal4_support",
    "has_mpp_int4_support",
    "metal_family",
    "require_mps",
    "_REPO_ROOT",
    "_DEFAULT_CACHE_DIR",
]
