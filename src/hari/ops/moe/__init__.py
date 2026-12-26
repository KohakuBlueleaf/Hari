"""Sparse Mixture-of-Experts (MoE) kernels for Apple Silicon Metal 3 & Metal 4."""

from .align import (
    compile_moe_align_count_kernel,
    compile_moe_align_scatter_kernel,
    compile_moe_gather_kernel,
    compile_moe_gather_quant_int8_kernel,
    compile_moe_scatter_combine_kernel,
    compile_moe_silu_mul_kernel,
    moe_align_tokens,
    moe_max_blocks,
)
from .decode import (
    compile_moe_down_combine_decode_kernel,
    compile_moe_gate_up_silu_decode_kernel,
    moe_ffn_decode,
)
from .dispatch import moe_ffn
from .prefill import compile_moe_grouped_mpp_kernel, moe_ffn_prefill
from .router import compile_moe_topk_router_kernel, moe_topk_router

__all__ = [
    "moe_topk_router",
    "moe_align_tokens",
    "moe_max_blocks",
    "moe_ffn",
    "moe_ffn_decode",
    "moe_ffn_prefill",
    "compile_moe_topk_router_kernel",
    "compile_moe_align_count_kernel",
    "compile_moe_align_scatter_kernel",
    "compile_moe_gather_kernel",
    "compile_moe_gather_quant_int8_kernel",
    "compile_moe_silu_mul_kernel",
    "compile_moe_scatter_combine_kernel",
    "compile_moe_gate_up_silu_decode_kernel",
    "compile_moe_down_combine_decode_kernel",
    "compile_moe_grouped_mpp_kernel",
]
