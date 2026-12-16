"""Normalization & modulation operators for Apple Metal (M1–M5)."""


from .group_norm3d import (
    compile_group_norm_silu_pad3d_kernel,
    compile_group_norm_stats3d_kernel,
    group_norm_silu_pad3d,
    group_norm_silu_pad3d_out,
    group_norm_stats3d,
)
from .rowwise import (
    adaln,
    build_rmsnorm_kernel,
    compile_adaln_kernel,
    compile_layernorm_kernel,
    compile_rms_gated_residual_kernel,
    compile_rmsnorm_kernel,
    layernorm,
    rms_adaln,
    rms_gated_residual,
    rmsnorm,
)

__all__ = [
    "compile_rmsnorm_kernel",
    "build_rmsnorm_kernel",
    "rmsnorm",
    "compile_layernorm_kernel",
    "layernorm",
    "compile_adaln_kernel",
    "adaln",
    "rms_adaln",
    "compile_rms_gated_residual_kernel",
    "rms_gated_residual",
    "compile_group_norm_stats3d_kernel",
    "compile_group_norm_silu_pad3d_kernel",
    "group_norm_stats3d",
    "group_norm_silu_pad3d",
    "group_norm_silu_pad3d_out",
]
