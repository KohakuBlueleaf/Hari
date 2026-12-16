"""Apple Silicon / Metal 4 operator families provided by Hari."""

from .activation import build_silu_mul_kernel, silu_mul
from .attention import (
    compile_attention_kernel,
    compile_dense_attention_kernel,
    dense_flash_attention,
    flash_attention,
    flash_attention_varlen,
)
from .elementwise import build_vector_add_kernel, vector_add
from .gemm import build_gemm_kernel, gemm
from .norm import (
    adaln,
    build_rmsnorm_kernel,
    compile_adaln_kernel,
    compile_group_norm_silu_pad3d_kernel,
    compile_group_norm_stats3d_kernel,
    compile_layernorm_kernel,
    compile_rms_gated_residual_kernel,
    compile_rmsnorm_kernel,
    group_norm_silu_pad3d,
    group_norm_silu_pad3d_out,
    group_norm_stats3d,
    layernorm,
    rms_adaln,
    rms_gated_residual,
    rmsnorm,
)
from .reduction import build_softmax_kernel, softmax
from .rope import (
    apply_rope,
    apply_rope1,
    apply_rope1_,
    apply_rope_,
    apply_rope_split_half,
    apply_rope_split_half1,
    apply_rope_split_half1_,
    apply_rope_split_half_,
    check_rope_inplace,
    compile_rms_rope_kernel,
    compile_rope_kernel,
    rms_rope,
    rms_rope1,
    rms_rope1_,
    rms_rope_,
    rms_rope_split_half,
    rms_rope_split_half1,
    rms_rope_split_half1_,
    rms_rope_split_half_,
)

__all__ = [
    # Attention
    "flash_attention",
    "flash_attention_varlen",
    "compile_attention_kernel",
    "dense_flash_attention",
    "compile_dense_attention_kernel",
    # Matrix multiplication
    "gemm",
    "build_gemm_kernel",
    # Normalization & modulation
    "rmsnorm",
    "build_rmsnorm_kernel",
    "compile_rmsnorm_kernel",
    "layernorm",
    "compile_layernorm_kernel",
    "adaln",
    "rms_adaln",
    "compile_adaln_kernel",
    "rms_gated_residual",
    "compile_rms_gated_residual_kernel",
    "group_norm_stats3d",
    "group_norm_silu_pad3d",
    "group_norm_silu_pad3d_out",
    "compile_group_norm_stats3d_kernel",
    "compile_group_norm_silu_pad3d_kernel",
    # Positional encoding (RoPE & fused RMS-RoPE)
    "compile_rope_kernel",
    "compile_rms_rope_kernel",
    "check_rope_inplace",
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
    # Activations
    "silu_mul",
    "build_silu_mul_kernel",
    # Reductions
    "softmax",
    "build_softmax_kernel",
    # Elementwise
    "vector_add",
    "build_vector_add_kernel",
]
