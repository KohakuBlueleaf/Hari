"""Attention operator family for Apple Silicon (Metal 3 M1-M5 & Metal 4 M5+).

Includes:
- General FlashAttention (Metal 4 Dual-Engine + Metal 3 portable Engine M3, arbitrary head_dim,
  key_padding_mask / attn_mask, Dense, Causal, Block-Causal, SWA+Sink, GQA, MLA, Varlen).
- Split-KV Flash Decoding (``flash_attention_decode`` / ``decode_gqa``) & ``tree_merge``.
- Metal 4 Native INT8 Attention / SageAttention (``int8_attention``, ``prequantize_int8_attention``).
- Neighborhood & Window Attention (``na2d``, ``na3d``, ``window_attention``).
- Block-Sparse & Video Sparse Attention (``block_sparse_attention``, ``vsa2_attn``, ``sol_attn``).
"""

from .common import _normalize_window_size, _use_mpp_hybrid
from .decode import (
    compile_decode_split_kernel,
    compile_tree_merge_kernel,
    decode_gqa,
    flash_attention_decode,
    tree_merge,
)
from .dispatch import (
    compile_attention_kernel,
    compile_dense_attention_kernel,
    compile_metal3_attention_kernel,
    dense_flash_attention,
    flash_attention,
    flash_attention_varlen,
)
from .int8_attn import (
    PrequantizedInt8Attention,
    compile_block_int8_quant_kernel,
    compile_channel_int8_v_kernel,
    compile_int8_attention_kernel,
    int8_attention,
    prequantize_int8_attention,
)
from .na import (
    compile_na3d_kernel,
    compile_na3d_smem_kernel,
    na2d,
    na3d,
    window_attention,
)
from .paged import (
    compile_paged_gqa_split_kernel,
    compile_write_paged_kv_kernel,
    paged_attention_decode,
    paged_attention_prefill,
    write_paged_kv,
)
from .sparse import (
    block_sparse_attention,
    compile_sparse_mpp_attention_kernel,
    sol_attn,
    vsa2_attn,
)

__all__ = [
    # FlashAttention (Metal 4 Dual-Engine & Metal 3 Engine M3)
    "flash_attention",
    "flash_attention_varlen",
    "dense_flash_attention",
    "compile_attention_kernel",
    "compile_dense_attention_kernel",
    "compile_metal3_attention_kernel",
    # Split-KV Decode & Tree Merge
    "flash_attention_decode",
    "decode_gqa",
    "tree_merge",
    "compile_decode_split_kernel",
    "compile_tree_merge_kernel",
    # Metal 4 Native INT8 Attention (SageAttention)
    "PrequantizedInt8Attention",
    "prequantize_int8_attention",
    "int8_attention",
    "compile_block_int8_quant_kernel",
    "compile_channel_int8_v_kernel",
    "compile_int8_attention_kernel",
    # Neighborhood & Window Attention
    "na2d",
    "na3d",
    "window_attention",
    "compile_na3d_kernel",
    "compile_na3d_smem_kernel",
    # Paged KV Attention
    "write_paged_kv",
    "paged_attention_decode",
    "paged_attention_prefill",
    "compile_write_paged_kv_kernel",
    "compile_paged_gqa_split_kernel",
    # Block-Sparse, VSA2 & Sol-Attn
    "block_sparse_attention",
    "vsa2_attn",
    "sol_attn",
    "compile_sparse_mpp_attention_kernel",
    # Helpers
    "_normalize_window_size",
    "_use_mpp_hybrid",
]
