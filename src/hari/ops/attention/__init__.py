"""Metal 4 FlashAttention v6 (Dual-Engine: Dense, Causal, Block-Causal, SWA+Sink & Varlen)."""

from __future__ import annotations

from .common import _normalize_window_size, _use_mpp_hybrid
from .dispatch import (
    compile_attention_kernel,
    compile_dense_attention_kernel,
    dense_flash_attention,
    flash_attention,
    flash_attention_varlen,
)

__all__ = [
    "flash_attention",
    "flash_attention_varlen",
    "compile_attention_kernel",
    "dense_flash_attention",
    "compile_dense_attention_kernel",
    "_normalize_window_size",
    "_use_mpp_hybrid",
]
