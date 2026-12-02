"""Apple Silicon / Metal 4 operator families provided by Hari."""

from __future__ import annotations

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
from .norm import build_rmsnorm_kernel, rmsnorm
from .reduction import build_softmax_kernel, softmax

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
    # Normalization
    "rmsnorm",
    "build_rmsnorm_kernel",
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
