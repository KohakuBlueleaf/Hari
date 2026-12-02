"""Shared constants, Metal helper macros, and window-size normalization for FlashAttention."""

from __future__ import annotations

from functools import lru_cache

import torch

_BM = 64
_BN = 64
_THREADS = 128  # 4 simdgroups (16 rows/warp)
_VIRTUAL_ROWS = 1 << 26  # symbolic upper bound for flat (B * H * L, D) indexing
_LOG2E = 1.4426950408889634

# Finite mask sentinel & running-max init safe under Metal default fast-math:
#   exp2(_MASK_VAL - _M_INIT) = exp2(-1e35 - (-1e20)) = 0.0f exactly
#   exp2(_M_INIT - normal_max) = exp2(-1e20 - x) = 0.0f exactly
_M_INIT = -1e20
_MASK_VAL = -1e35

_MASK_DENSE = 0
_MASK_CAUSAL = 1
_MASK_BLOCK_CAUSAL = 2

_DTYPE_MAP = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
}

_PCT_MACROS = (
    "#define __TL_PCT_GET0(i) (__pct_c0[(i)])\n"
    "#define __TL_PCT_GET1(i) (__pct_c1[(i)])\n"
    "#define __TL_PCT_GET2(i) (__pct_c2[(i)])\n"
    "#define __TL_PCT_GET3(i) (__pct_c3[(i)])\n"
    "#define __TL_PCT_SET0(i, v) (__pct_c0[(i)] = (v))\n"
    "#define __TL_PCT_SET1(i, v) (__pct_c1[(i)] = (v))\n"
    "#define __TL_PCT_SET2(i, v) (__pct_c2[(i)] = (v))\n"
    "#define __TL_PCT_SET3(i, v) (__pct_c3[(i)] = (v))\n"
    "#define __TL_A_GET(buf, i) ((buf)[(i)])\n"
    "#define __TL_A_SET(buf, i, v) ((buf)[(i)] = (v), 0)\n"
    "static inline int __tl_max_k(int r, int mask_mode, int blk, int offset, int lk_true, int win_right) {\n"
    "  int lim = lk_true - 1;\n"
    "  if (lim < 0) return -1;\n"
    "  int pos = r + offset;\n"
    "  if (mask_mode == 1) {\n"
    "    if (pos < 0) return -1;\n"
    "    if (pos < lim) lim = pos;\n"
    "  } else if (mask_mode == 2) {\n"
    "    if (pos < 0) return -1;\n"
    "    int blim = ((pos / blk) + 1) * blk - 1;\n"
    "    if (blim < lim) lim = blim;\n"
    "  }\n"
    "  if (win_right >= 0) {\n"
    "    int wr = pos + win_right;\n"
    "    if (wr < 0) return -1;\n"
    "    if (wr < lim) lim = wr;\n"
    "  }\n"
    "  return lim;\n"
    "}\n"
    "static inline int __tl_min_k(int r, int offset, int win_left) {\n"
    "  if (win_left < 0) return 0;\n"
    "  int wl = r + offset - win_left;\n"
    "  return wl > 0 ? wl : 0;\n"
    "}\n"
    "static inline float __tl_mask_apply(float v, int c, int min_k, int max_k, int sink_n, float s) {\n"
    "  return (c <= max_k && (c >= min_k || c < sink_n)) ? (v * s) : -1e35f;\n"
    "}\n"
    "static inline float __tl_mask_only(float v, int c, int min_k, int max_k, int sink_n) {\n"
    "  return (c <= max_k && (c >= min_k || c < sink_n)) ? v : -1e35f;\n"
    "}\n"
    "#define __TL_PCT_MASK0(i, c, lo, hi, sk, s) (__pct_c0[(i)] = __tl_mask_apply(__pct_c0[(i)], (c), (lo), (hi), (sk), (s)))\n"
    "#define __TL_PCT_MASK1(i, c, lo, hi, sk, s) (__pct_c1[(i)] = __tl_mask_apply(__pct_c1[(i)], (c), (lo), (hi), (sk), (s)))\n"
    "#define __TL_PCT_MONLY0(i, c, lo, hi, sk) (__pct_c0[(i)] = __tl_mask_only(__pct_c0[(i)], (c), (lo), (hi), (sk)))\n"
    "#define __TL_PCT_MONLY1(i, c, lo, hi, sk) (__pct_c1[(i)] = __tl_mask_only(__pct_c1[(i)], (c), (lo), (hi), (sk)))\n"
)


def _use_mpp_hybrid(dk: int, dv: int) -> bool:
    """Select Engine B (Metal 4 MPP Hybrid) vs Engine A (TileLang 0-SMEM)."""
    return dv >= 128 and (dv % 128 == 0)


def _normalize_window_size(
    window_size: tuple[int, int] | int | None,
    *,
    is_causal_or_block: bool,
) -> tuple[int, int]:
    """Normalize ``window_size`` into ``(win_left, win_right)`` where ``-1`` means unbounded.

    - ``None`` -> ``(-1, -1)``
    - ``(left, right)`` -> FlashAttention-2 convention: ``pos_q - left <= c <= pos_q + right``
      (use ``-1`` for unbounded on either side)
    - ``int W`` (``W >= 1``):
      - When causal / block-causal: ``(W - 1, -1)`` (attends to at most ``W`` recent tokens
        including the current position/block)
      - When dense: ``(W, W)`` (symmetric half-width ``W`` on both sides)
    """
    if window_size is None:
        return -1, -1
    if isinstance(window_size, int):
        if window_size <= 0:
            raise ValueError(f"window_size integer must be >= 1, got {window_size}")
        if is_causal_or_block:
            return window_size - 1, -1
        return window_size, window_size
    if isinstance(window_size, tuple) and len(window_size) == 2:
        wl, wr = int(window_size[0]), int(window_size[1])
        if wl < -1 or wr < -1:
            raise ValueError(f"window_size entries must be >= -1, got {window_size}")
        return wl, wr
    raise ValueError(f"window_size must be None, int, or (left, right) tuple, got {window_size!r}")


@lru_cache(maxsize=1)
def _dummy_tile_desc() -> torch.Tensor:
    return torch.zeros((1, 5), device="mps", dtype=torch.int32)


