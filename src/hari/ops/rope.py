"""Fused RoPE and RMSNorm+RoPE operators for Apple Metal (M1–M5, zero-recompile).

Implements all 16 ``comfy_kitchen`` RoPE / RMS-RoPE variants with full layout & stride
flexibility (BHND, BNHD, packed-QKV strided views, in-place mutation, GQA, and partial
``rot_dim``):

- Interleaved RoPE: ``apply_rope``, ``apply_rope_``, ``apply_rope1``, ``apply_rope1_``
- Split-half RoPE: ``apply_rope_split_half``, ``apply_rope_split_half_``,
  ``apply_rope_split_half1``, ``apply_rope_split_half1_``
- Fused RMSNorm + Interleaved RoPE: ``rms_rope``, ``rms_rope_``, ``rms_rope1``, ``rms_rope1_``
- Fused RMSNorm + Split-half RoPE: ``rms_rope_split_half``, ``rms_rope_split_half_``,
  ``rms_rope_split_half1``, ``rms_rope_split_half1_``

Every kernel runs 4 warps (128 threads) per threadgroup — 1 simdgroup (32 lanes) per
token-head — using hardware ``simd_sum`` for RMSNorm with **0 bytes threadgroup memory**
and **0 threadgroup barriers**.
"""

from functools import lru_cache

import torch
import tilelang.language as T

from hari.runtime import (
    MetalDynamicKernel,
    cached_float32_meta,
    cached_int32_meta,
)

_VIRTUAL_ELEMS = 1 << 30
_THREADS = 128  # 4 simdgroups (1 warp per token-head)
_WARPS = _THREADS // 32
_PASS_CONFIGS = {"tl.disable_safe_memory_legalize": True}

_TORCH_TO_TL_DTYPE = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


# =============================================================================
# Shared Layout, Trimming & In-Place Overlap Helpers (matching comfy_kitchen)
# =============================================================================


def _trim_rope_freqs(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    if (
        x.ndim > 2
        and freqs_cis.ndim > 2
        and x.shape[2] != 1
        and freqs_cis.shape[2] > x.shape[2]
    ):
        return freqs_cis[:, :, : x.shape[2]]
    return freqs_cis


def _storage_bounds(x: torch.Tensor) -> tuple[int, int]:
    lo = hi = x.storage_offset()
    for size, stride in zip(x.shape, x.stride(), strict=True):
        extent = (size - 1) * stride
        lo += min(0, extent)
        hi += max(0, extent)
    elem = x.element_size()
    return lo * elem, (hi + 1) * elem - 1


def _interleaved_disjoint(x: torch.Tensor, y: torch.Tensor) -> bool:
    if x.shape != y.shape or x.stride() != y.stride():
        return False
    strides = x.stride()
    if not strides or strides[-1] != 1:
        return False
    extent = 1
    i = len(strides)
    while i > 0 and strides[i - 1] == extent:
        extent *= x.shape[i - 1]
        i -= 1
    outer = [s for size, s in zip(x.shape[:i], strides[:i], strict=True) if size > 1]
    if not outer:
        return False
    period = min(outer)
    if period <= 0 or any(s % period != 0 for s in outer):
        return False
    delta = abs(x.storage_offset() - y.storage_offset())
    return delta >= extent and delta + extent <= period


def _tensors_overlap(x: torch.Tensor, y: torch.Tensor) -> bool:
    if x.numel() == 0 or y.numel() == 0 or x.device != y.device:
        return False
    if x.untyped_storage().data_ptr() != y.untyped_storage().data_ptr():
        return False
    x0, x1 = _storage_bounds(x)
    y0, y1 = _storage_bounds(y)
    if max(x0, y0) > min(x1, y1):
        return False
    return not _interleaved_disjoint(x, y)


def check_rope_inplace(
    *xs: torch.Tensor, readonly: tuple[torch.Tensor, ...] = ()
) -> None:
    """Validate that in-place RoPE inputs have no autograd, internal, or cross-tensor overlap."""
    for x in (*xs, *readonly):
        if x.requires_grad:
            raise RuntimeError(
                "in-place RoPE operations are inference-only and do not support autograd"
            )

    for x in xs:
        required = 1
        dims = sorted(
            (abs(stride), size)
            for size, stride in zip(x.shape, x.stride(), strict=True)
            if size > 1
        )
        for stride, size in dims:
            if stride < required:
                raise ValueError("in-place RoPE requires views without internal overlap")
            required = stride * size

    if len(xs) == 2 and _tensors_overlap(xs[0], xs[1]):
        raise ValueError("paired in-place RoPE requires non-overlapping input storage")
    for x in xs:
        for source in readonly:
            if _tensors_overlap(x, source):
                raise ValueError("in-place RoPE inputs must not overlap frequencies or scales")


def _validate_dtype(t: torch.Tensor, name: str) -> str:
    if t.dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported {name} dtype: {t.dtype}")
    return _TORCH_TO_TL_DTYPE[t.dtype]


def _normalize_4d(x: torch.Tensor) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    if x.ndim < 1 or x.ndim > 4:
        raise ValueError(f"RoPE expects 1D–4D input, got {tuple(x.shape)}")
    pad = 4 - x.ndim
    shape = (1,) * pad + tuple(x.shape)
    strides = (0,) * pad + tuple(x.stride())
    return shape, strides


def _normalize_freqs_6d(
    freqs_cis: torch.Tensor,
    x_shape: tuple[int, int, int, int],
    rot_dim: int,
) -> tuple[int, int, int, int, int, int]:
    """Normalize ``freqs_cis`` to 6D broadcast strides ``(sf_b, sf_1, sf_2, sf_p, sf_r, sf_c)``."""
    if freqs_cis.ndim < 2 or freqs_cis.ndim > 6:
        raise ValueError(f"freqs_cis expects 2D–6D tensor, got {tuple(freqs_cis.shape)}")
    pad = 6 - freqs_cis.ndim
    f_shape = (1,) * pad + tuple(freqs_cis.shape)
    f_stride = (0,) * pad + tuple(freqs_cis.stride())
    rot_pairs = rot_dim // 2
    if f_shape[4:] != (2, 2):
        raise ValueError(
            f"freqs_cis trailing shape {f_shape[3:]} must end with (2, 2)"
        )
    if f_shape[3] == 1:
        sf_p = 0
    elif f_shape[3] == rot_pairs:
        sf_p = f_stride[3]
    else:
        raise ValueError(
            f"freqs_cis trailing shape {f_shape[3:]} does not match ({rot_pairs}, 2, 2)"
        )
    eff = []
    for axis in range(3):
        if f_shape[axis] == 1:
            eff.append(0)
        elif f_shape[axis] == x_shape[axis]:
            eff.append(f_stride[axis])
        else:
            raise ValueError(
                f"freqs_cis dim {axis} ({f_shape[axis]}) is not broadcastable to x ({x_shape[axis]})"
            )
    return (eff[0], eff[1], eff[2], sf_p, f_stride[4], f_stride[5])


# =============================================================================
# Compiled Zero-Recompile RoPE Kernels (Metal 3, 0-SMEM, 0-Barrier)
# =============================================================================


@lru_cache(maxsize=128)
def compile_rope_kernel(
    dtype: str = "bfloat16",
    freqs_dtype: str = "float32",
    *,
    split_half: bool = False,
    paired: bool = False,
    inplace: bool = False,
) -> MetalDynamicKernel:
    """Compile (and cache) a zero-recompile Metal 3 strided RoPE kernel.

    Grid: ``(ceildiv(dim2, 4), dim1, batch)``, block ``(128, 1, 1)`` (1 warp per row).
    meta (20 int32):
      ``[dim2, n_pairs,
         sx_b, sx_1, sx_2, sx_d,
         so_b, so_1, so_2, so_d,
         sf_b, sf_1, sf_2, sf_p, sf_r, sf_c,
         0, 0, 0, 0]``
    """
    if paired and inplace:
        @T.prim_func
        def rope_paired_inplace(
            XQ: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            XK: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            Freqs: T.Tensor((_VIRTUAL_ELEMS,), freqs_dtype),
            meta: T.Tensor((20,), "int32"),
        ):
            with T.Kernel(65535, 65535, 65535, threads=_THREADS) as (bx, by, bz):
                tid = T.get_thread_binding()
                warp_id = tid // 32
                lane = tid % 32
                d2 = bx * _WARPS + warp_id
                dim2 = meta[0]
                if d2 < dim2:
                    n_pairs = meta[1]
                    base = T.alloc_local((2,), "int32")
                    base[0] = bz * meta[2] + by * meta[3] + d2 * meta[4]
                    base[1] = bz * meta[10] + by * meta[11] + d2 * meta[12]
                    sx_d = meta[5]
                    sf_p = meta[13]
                    sf_r = meta[14]
                    sf_c = meta[15]

                    f = T.alloc_local((4,), "float32")
                    xv = T.alloc_local((2,), "float32")
                    n_steps = (n_pairs + 31) // 32
                    for s in T.serial(n_steps):
                        p = s * 32 + lane
                        if p < n_pairs:
                            fp = base[1] + p * sf_p
                            f[0] = T.cast(Freqs[fp], "float32")
                            f[1] = T.cast(Freqs[fp + sf_c], "float32")
                            f[2] = T.cast(Freqs[fp + sf_r], "float32")
                            f[3] = T.cast(Freqs[fp + sf_r + sf_c], "float32")

                            d0 = p if split_half else p * 2
                            d1 = (p + n_pairs) if split_half else (p * 2 + 1)
                            i0 = base[0] + d0 * sx_d
                            i1 = base[0] + d1 * sx_d

                            xv[0] = T.cast(T.cast(XQ[i0], freqs_dtype), "float32")
                            xv[1] = T.cast(T.cast(XQ[i1], freqs_dtype), "float32")
                            XQ[i0] = T.cast(f[0] * xv[0] + f[1] * xv[1], dtype)
                            XQ[i1] = T.cast(f[2] * xv[0] + f[3] * xv[1], dtype)

                            xv[0] = T.cast(T.cast(XK[i0], freqs_dtype), "float32")
                            xv[1] = T.cast(T.cast(XK[i1], freqs_dtype), "float32")
                            XK[i0] = T.cast(f[0] * xv[0] + f[1] * xv[1], dtype)
                            XK[i1] = T.cast(f[2] * xv[0] + f[3] * xv[1], dtype)

        return MetalDynamicKernel.from_tilelang_prim_func(
            rope_paired_inplace, block_size=(_THREADS, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
        )

    if paired:
        @T.prim_func
        def rope_paired(
            XQ: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            XK: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            Freqs: T.Tensor((_VIRTUAL_ELEMS,), freqs_dtype),
            OQ: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            OK: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            meta: T.Tensor((20,), "int32"),
        ):
            with T.Kernel(65535, 65535, 65535, threads=_THREADS) as (bx, by, bz):
                tid = T.get_thread_binding()
                warp_id = tid // 32
                lane = tid % 32
                d2 = bx * _WARPS + warp_id
                dim2 = meta[0]
                if d2 < dim2:
                    n_pairs = meta[1]
                    base = T.alloc_local((3,), "int32")
                    base[0] = bz * meta[2] + by * meta[3] + d2 * meta[4]
                    base[1] = bz * meta[6] + by * meta[7] + d2 * meta[8]
                    base[2] = bz * meta[10] + by * meta[11] + d2 * meta[12]
                    sx_d = meta[5]
                    so_d = meta[9]
                    sf_p = meta[13]
                    sf_r = meta[14]
                    sf_c = meta[15]

                    f = T.alloc_local((4,), "float32")
                    xv = T.alloc_local((2,), "float32")
                    n_steps = (n_pairs + 31) // 32
                    for s in T.serial(n_steps):
                        p = s * 32 + lane
                        if p < n_pairs:
                            fp = base[2] + p * sf_p
                            f[0] = T.cast(Freqs[fp], "float32")
                            f[1] = T.cast(Freqs[fp + sf_c], "float32")
                            f[2] = T.cast(Freqs[fp + sf_r], "float32")
                            f[3] = T.cast(Freqs[fp + sf_r + sf_c], "float32")

                            d0 = p if split_half else p * 2
                            d1 = (p + n_pairs) if split_half else (p * 2 + 1)
                            i0 = base[0] + d0 * sx_d
                            i1 = base[0] + d1 * sx_d
                            o0 = base[1] + d0 * so_d
                            o1 = base[1] + d1 * so_d

                            xv[0] = T.cast(T.cast(XQ[i0], freqs_dtype), "float32")
                            xv[1] = T.cast(T.cast(XQ[i1], freqs_dtype), "float32")
                            OQ[o0] = T.cast(f[0] * xv[0] + f[1] * xv[1], dtype)
                            OQ[o1] = T.cast(f[2] * xv[0] + f[3] * xv[1], dtype)

                            xv[0] = T.cast(T.cast(XK[i0], freqs_dtype), "float32")
                            xv[1] = T.cast(T.cast(XK[i1], freqs_dtype), "float32")
                            OK[o0] = T.cast(f[0] * xv[0] + f[1] * xv[1], dtype)
                            OK[o1] = T.cast(f[2] * xv[0] + f[3] * xv[1], dtype)

        return MetalDynamicKernel.from_tilelang_prim_func(
            rope_paired, block_size=(_THREADS, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
        )

    if inplace:
        @T.prim_func
        def rope_single_inplace(
            X: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            Freqs: T.Tensor((_VIRTUAL_ELEMS,), freqs_dtype),
            meta: T.Tensor((20,), "int32"),
        ):
            with T.Kernel(65535, 65535, 65535, threads=_THREADS) as (bx, by, bz):
                tid = T.get_thread_binding()
                warp_id = tid // 32
                lane = tid % 32
                d2 = bx * _WARPS + warp_id
                dim2 = meta[0]
                if d2 < dim2:
                    n_pairs = meta[1]
                    base = T.alloc_local((2,), "int32")
                    base[0] = bz * meta[2] + by * meta[3] + d2 * meta[4]
                    base[1] = bz * meta[10] + by * meta[11] + d2 * meta[12]
                    sx_d = meta[5]
                    sf_p = meta[13]
                    sf_r = meta[14]
                    sf_c = meta[15]

                    f = T.alloc_local((4,), "float32")
                    xv = T.alloc_local((2,), "float32")
                    n_steps = (n_pairs + 31) // 32
                    for s in T.serial(n_steps):
                        p = s * 32 + lane
                        if p < n_pairs:
                            fp = base[1] + p * sf_p
                            f[0] = T.cast(Freqs[fp], "float32")
                            f[1] = T.cast(Freqs[fp + sf_c], "float32")
                            f[2] = T.cast(Freqs[fp + sf_r], "float32")
                            f[3] = T.cast(Freqs[fp + sf_r + sf_c], "float32")

                            d0 = p if split_half else p * 2
                            d1 = (p + n_pairs) if split_half else (p * 2 + 1)
                            i0 = base[0] + d0 * sx_d
                            i1 = base[0] + d1 * sx_d

                            xv[0] = T.cast(T.cast(X[i0], freqs_dtype), "float32")
                            xv[1] = T.cast(T.cast(X[i1], freqs_dtype), "float32")
                            X[i0] = T.cast(f[0] * xv[0] + f[1] * xv[1], dtype)
                            X[i1] = T.cast(f[2] * xv[0] + f[3] * xv[1], dtype)

        return MetalDynamicKernel.from_tilelang_prim_func(
            rope_single_inplace, block_size=(_THREADS, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
        )

    @T.prim_func
    def rope_single(
        X: T.Tensor((_VIRTUAL_ELEMS,), dtype),
        Freqs: T.Tensor((_VIRTUAL_ELEMS,), freqs_dtype),
        Out: T.Tensor((_VIRTUAL_ELEMS,), dtype),
        meta: T.Tensor((20,), "int32"),
    ):
        with T.Kernel(65535, 65535, 65535, threads=_THREADS) as (bx, by, bz):
            tid = T.get_thread_binding()
            warp_id = tid // 32
            lane = tid % 32
            d2 = bx * _WARPS + warp_id
            dim2 = meta[0]
            if d2 < dim2:
                n_pairs = meta[1]
                base = T.alloc_local((3,), "int32")
                base[0] = bz * meta[2] + by * meta[3] + d2 * meta[4]
                base[1] = bz * meta[6] + by * meta[7] + d2 * meta[8]
                base[2] = bz * meta[10] + by * meta[11] + d2 * meta[12]
                sx_d = meta[5]
                so_d = meta[9]
                sf_p = meta[13]
                sf_r = meta[14]
                sf_c = meta[15]

                f = T.alloc_local((4,), "float32")
                xv = T.alloc_local((2,), "float32")
                n_steps = (n_pairs + 31) // 32
                for s in T.serial(n_steps):
                    p = s * 32 + lane
                    if p < n_pairs:
                        fp = base[2] + p * sf_p
                        f[0] = T.cast(Freqs[fp], "float32")
                        f[1] = T.cast(Freqs[fp + sf_c], "float32")
                        f[2] = T.cast(Freqs[fp + sf_r], "float32")
                        f[3] = T.cast(Freqs[fp + sf_r + sf_c], "float32")

                        d0 = p if split_half else p * 2
                        d1 = (p + n_pairs) if split_half else (p * 2 + 1)
                        i0 = base[0] + d0 * sx_d
                        i1 = base[0] + d1 * sx_d
                        o0 = base[1] + d0 * so_d
                        o1 = base[1] + d1 * so_d

                        xv[0] = T.cast(T.cast(X[i0], freqs_dtype), "float32")
                        xv[1] = T.cast(T.cast(X[i1], freqs_dtype), "float32")
                        Out[o0] = T.cast(f[0] * xv[0] + f[1] * xv[1], dtype)
                        Out[o1] = T.cast(f[2] * xv[0] + f[3] * xv[1], dtype)

    return MetalDynamicKernel.from_tilelang_prim_func(
        rope_single, block_size=(_THREADS, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
    )


# =============================================================================
# Compiled Zero-Recompile Fused RMSNorm + RoPE Kernels (0-SMEM, 0-Barrier)
# =============================================================================


@lru_cache(maxsize=128)
def compile_rms_rope_kernel(
    dtype: str = "bfloat16",
    freqs_dtype: str = "float32",
    scale_dtype: str = "bfloat16",
    *,
    split_half: bool = False,
    paired: bool = False,
    inplace: bool = False,
) -> MetalDynamicKernel:
    """Compile (and cache) a zero-recompile Metal 3 fused RMSNorm + RoPE kernel.

    Grid: ``(ceildiv(dim2, 4), dim1, batch)``, block ``(128, 1, 1)`` (1 warp per head).
    Uses hardware ``simd_sum`` for RMSNorm (0 B threadgroup memory, 0 barriers) and
    supports arbitrary ``head_dim`` and partial ``rot_dim <= head_dim``.

    meta (20 int32):
      ``[dim2, head_dim, rot_dim,
         sx_b, sx_1, sx_2, sx_d,
         so_b, so_1, so_2, so_d,
         sf_b, sf_1, sf_2, sf_p, sf_r, sf_c,
         0, 0, 0]``
    fmeta (2 float32): ``[eps, 0.0]``
    """
    if paired and inplace:
        @T.prim_func
        def rms_rope_paired_inplace(
            Q: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            K: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            Freqs: T.Tensor((_VIRTUAL_ELEMS,), freqs_dtype),
            QS: T.Tensor((_VIRTUAL_ELEMS,), scale_dtype),
            KS: T.Tensor((_VIRTUAL_ELEMS,), scale_dtype),
            meta: T.Tensor((20,), "int32"),
            fmeta: T.Tensor((2,), "float32"),
        ):
            with T.Kernel(65535, 65535, 65535, threads=_THREADS) as (bx, by, bz):
                tid = T.get_thread_binding()
                warp_id = tid // 32
                lane = tid % 32
                d2 = bx * _WARPS + warp_id
                dim2 = meta[0]
                if d2 < dim2:
                    hd = meta[1]
                    rot_dim = meta[2]
                    rot_pairs = rot_dim // 2
                    eps = fmeta[0]

                    base = T.alloc_local((2,), "int32")
                    base[0] = bz * meta[3] + by * meta[4] + d2 * meta[5]
                    base[1] = bz * meta[11] + by * meta[12] + d2 * meta[13]
                    sx_d = meta[6]
                    sf_p = meta[14]
                    sf_r = meta[15]
                    sf_c = meta[16]

                    sq = T.alloc_local((2,), "float32")
                    vr = T.alloc_local((2,), "float32")
                    inv = T.alloc_local((2,), "float32")
                    f = T.alloc_local((4,), "float32")

                    # Pass 1: per-head sum of squares for Q and K
                    sq[0] = T.cast(0.0, "float32")
                    sq[1] = T.cast(0.0, "float32")
                    hd_steps = (hd + 31) // 32
                    for s in T.serial(hd_steps):
                        d = s * 32 + lane
                        if d < hd:
                            idx = base[0] + d * sx_d
                            vr[0] = T.cast(Q[idx], "float32")
                            vr[1] = T.cast(K[idx], "float32")
                            sq[0] = sq[0] + vr[0] * vr[0]
                            sq[1] = sq[1] + vr[1] * vr[1]
                    inv[0] = T.rsqrt(T.call_extern("float32", "simd_sum", sq[0]) / T.cast(hd, "float32") + eps)
                    inv[1] = T.rsqrt(T.call_extern("float32", "simd_sum", sq[1]) / T.cast(hd, "float32") + eps)

                    # Pass 2: normalize + rotate [0, rot_dim) sharing freqs read
                    p_steps = (rot_pairs + 31) // 32
                    for s in T.serial(p_steps):
                        p = s * 32 + lane
                        if p < rot_pairs:
                            fp = base[1] + p * sf_p
                            f[0] = T.cast(Freqs[fp], "float32")
                            f[1] = T.cast(Freqs[fp + sf_c], "float32")
                            f[2] = T.cast(Freqs[fp + sf_r], "float32")
                            f[3] = T.cast(Freqs[fp + sf_r + sf_c], "float32")

                            d0 = p if split_half else p * 2
                            d1 = (p + rot_pairs) if split_half else (p * 2 + 1)
                            i0 = base[0] + d0 * sx_d
                            i1 = base[0] + d1 * sx_d

                            vr[0] = T.cast(
                                T.cast(
                                    T.cast(T.cast(Q[i0], "float32") * inv[0] * T.cast(QS[d0], "float32"), dtype),
                                    freqs_dtype,
                                ),
                                "float32",
                            )
                            vr[1] = T.cast(
                                T.cast(
                                    T.cast(T.cast(Q[i1], "float32") * inv[0] * T.cast(QS[d1], "float32"), dtype),
                                    freqs_dtype,
                                ),
                                "float32",
                            )
                            Q[i0] = T.cast(f[0] * vr[0] + f[1] * vr[1], dtype)
                            Q[i1] = T.cast(f[2] * vr[0] + f[3] * vr[1], dtype)

                            vr[0] = T.cast(
                                T.cast(
                                    T.cast(T.cast(K[i0], "float32") * inv[1] * T.cast(KS[d0], "float32"), dtype),
                                    freqs_dtype,
                                ),
                                "float32",
                            )
                            vr[1] = T.cast(
                                T.cast(
                                    T.cast(T.cast(K[i1], "float32") * inv[1] * T.cast(KS[d1], "float32"), dtype),
                                    freqs_dtype,
                                ),
                                "float32",
                            )
                            K[i0] = T.cast(f[0] * vr[0] + f[1] * vr[1], dtype)
                            K[i1] = T.cast(f[2] * vr[0] + f[3] * vr[1], dtype)

                    # Pass 3 (partial rotary only): pass normalized [rot_dim, head_dim) through
                    if rot_dim < hd:
                        tail_steps = (hd - rot_dim + 31) // 32
                        for s in T.serial(tail_steps):
                            d = rot_dim + s * 32 + lane
                            if d < hd:
                                idx = base[0] + d * sx_d
                                Q[idx] = T.cast(T.cast(Q[idx], "float32") * inv[0] * T.cast(QS[d], "float32"), dtype)
                                K[idx] = T.cast(T.cast(K[idx], "float32") * inv[1] * T.cast(KS[d], "float32"), dtype)

        return MetalDynamicKernel.from_tilelang_prim_func(
            rms_rope_paired_inplace, block_size=(_THREADS, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
        )

    if paired:
        @T.prim_func
        def rms_rope_paired(
            Q: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            K: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            Freqs: T.Tensor((_VIRTUAL_ELEMS,), freqs_dtype),
            QS: T.Tensor((_VIRTUAL_ELEMS,), scale_dtype),
            KS: T.Tensor((_VIRTUAL_ELEMS,), scale_dtype),
            OQ: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            OK: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            meta: T.Tensor((20,), "int32"),
            fmeta: T.Tensor((2,), "float32"),
        ):
            with T.Kernel(65535, 65535, 65535, threads=_THREADS) as (bx, by, bz):
                tid = T.get_thread_binding()
                warp_id = tid // 32
                lane = tid % 32
                d2 = bx * _WARPS + warp_id
                dim2 = meta[0]
                if d2 < dim2:
                    hd = meta[1]
                    rot_dim = meta[2]
                    rot_pairs = rot_dim // 2
                    eps = fmeta[0]

                    base = T.alloc_local((3,), "int32")
                    base[0] = bz * meta[3] + by * meta[4] + d2 * meta[5]
                    base[1] = bz * meta[7] + by * meta[8] + d2 * meta[9]
                    base[2] = bz * meta[11] + by * meta[12] + d2 * meta[13]
                    sx_d = meta[6]
                    so_d = meta[10]
                    sf_p = meta[14]
                    sf_r = meta[15]
                    sf_c = meta[16]

                    sq = T.alloc_local((2,), "float32")
                    vr = T.alloc_local((2,), "float32")
                    inv = T.alloc_local((2,), "float32")
                    f = T.alloc_local((4,), "float32")

                    sq[0] = T.cast(0.0, "float32")
                    sq[1] = T.cast(0.0, "float32")
                    hd_steps = (hd + 31) // 32
                    for s in T.serial(hd_steps):
                        d = s * 32 + lane
                        if d < hd:
                            idx = base[0] + d * sx_d
                            vr[0] = T.cast(Q[idx], "float32")
                            vr[1] = T.cast(K[idx], "float32")
                            sq[0] = sq[0] + vr[0] * vr[0]
                            sq[1] = sq[1] + vr[1] * vr[1]
                    inv[0] = T.rsqrt(T.call_extern("float32", "simd_sum", sq[0]) / T.cast(hd, "float32") + eps)
                    inv[1] = T.rsqrt(T.call_extern("float32", "simd_sum", sq[1]) / T.cast(hd, "float32") + eps)

                    p_steps = (rot_pairs + 31) // 32
                    for s in T.serial(p_steps):
                        p = s * 32 + lane
                        if p < rot_pairs:
                            fp = base[2] + p * sf_p
                            f[0] = T.cast(Freqs[fp], "float32")
                            f[1] = T.cast(Freqs[fp + sf_c], "float32")
                            f[2] = T.cast(Freqs[fp + sf_r], "float32")
                            f[3] = T.cast(Freqs[fp + sf_r + sf_c], "float32")

                            d0 = p if split_half else p * 2
                            d1 = (p + rot_pairs) if split_half else (p * 2 + 1)
                            i0 = base[0] + d0 * sx_d
                            i1 = base[0] + d1 * sx_d
                            o0 = base[1] + d0 * so_d
                            o1 = base[1] + d1 * so_d

                            vr[0] = T.cast(
                                T.cast(
                                    T.cast(T.cast(Q[i0], "float32") * inv[0] * T.cast(QS[d0], "float32"), dtype),
                                    freqs_dtype,
                                ),
                                "float32",
                            )
                            vr[1] = T.cast(
                                T.cast(
                                    T.cast(T.cast(Q[i1], "float32") * inv[0] * T.cast(QS[d1], "float32"), dtype),
                                    freqs_dtype,
                                ),
                                "float32",
                            )
                            OQ[o0] = T.cast(f[0] * vr[0] + f[1] * vr[1], dtype)
                            OQ[o1] = T.cast(f[2] * vr[0] + f[3] * vr[1], dtype)

                            vr[0] = T.cast(
                                T.cast(
                                    T.cast(T.cast(K[i0], "float32") * inv[1] * T.cast(KS[d0], "float32"), dtype),
                                    freqs_dtype,
                                ),
                                "float32",
                            )
                            vr[1] = T.cast(
                                T.cast(
                                    T.cast(T.cast(K[i1], "float32") * inv[1] * T.cast(KS[d1], "float32"), dtype),
                                    freqs_dtype,
                                ),
                                "float32",
                            )
                            OK[o0] = T.cast(f[0] * vr[0] + f[1] * vr[1], dtype)
                            OK[o1] = T.cast(f[2] * vr[0] + f[3] * vr[1], dtype)

                    if rot_dim < hd:
                        tail_steps = (hd - rot_dim + 31) // 32
                        for s in T.serial(tail_steps):
                            d = rot_dim + s * 32 + lane
                            if d < hd:
                                idx = base[0] + d * sx_d
                                oidx = base[1] + d * so_d
                                OQ[oidx] = T.cast(T.cast(Q[idx], "float32") * inv[0] * T.cast(QS[d], "float32"), dtype)
                                OK[oidx] = T.cast(T.cast(K[idx], "float32") * inv[1] * T.cast(KS[d], "float32"), dtype)

        return MetalDynamicKernel.from_tilelang_prim_func(
            rms_rope_paired, block_size=(_THREADS, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
        )

    if inplace:
        @T.prim_func
        def rms_rope_single_inplace(
            X: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            Freqs: T.Tensor((_VIRTUAL_ELEMS,), freqs_dtype),
            Scale: T.Tensor((_VIRTUAL_ELEMS,), scale_dtype),
            meta: T.Tensor((20,), "int32"),
            fmeta: T.Tensor((2,), "float32"),
        ):
            with T.Kernel(65535, 65535, 65535, threads=_THREADS) as (bx, by, bz):
                tid = T.get_thread_binding()
                warp_id = tid // 32
                lane = tid % 32
                d2 = bx * _WARPS + warp_id
                dim2 = meta[0]
                if d2 < dim2:
                    hd = meta[1]
                    rot_dim = meta[2]
                    rot_pairs = rot_dim // 2
                    eps = fmeta[0]

                    base = T.alloc_local((2,), "int32")
                    base[0] = bz * meta[3] + by * meta[4] + d2 * meta[5]
                    base[1] = bz * meta[11] + by * meta[12] + d2 * meta[13]
                    sx_d = meta[6]
                    sf_p = meta[14]
                    sf_r = meta[15]
                    sf_c = meta[16]

                    sq = T.alloc_local((1,), "float32")
                    vr = T.alloc_local((2,), "float32")
                    inv = T.alloc_local((1,), "float32")
                    f = T.alloc_local((4,), "float32")

                    sq[0] = T.cast(0.0, "float32")
                    hd_steps = (hd + 31) // 32
                    for s in T.serial(hd_steps):
                        d = s * 32 + lane
                        if d < hd:
                            vr[0] = T.cast(X[base[0] + d * sx_d], "float32")
                            sq[0] = sq[0] + vr[0] * vr[0]
                    inv[0] = T.rsqrt(T.call_extern("float32", "simd_sum", sq[0]) / T.cast(hd, "float32") + eps)

                    p_steps = (rot_pairs + 31) // 32
                    for s in T.serial(p_steps):
                        p = s * 32 + lane
                        if p < rot_pairs:
                            fp = base[1] + p * sf_p
                            f[0] = T.cast(Freqs[fp], "float32")
                            f[1] = T.cast(Freqs[fp + sf_c], "float32")
                            f[2] = T.cast(Freqs[fp + sf_r], "float32")
                            f[3] = T.cast(Freqs[fp + sf_r + sf_c], "float32")

                            d0 = p if split_half else p * 2
                            d1 = (p + rot_pairs) if split_half else (p * 2 + 1)
                            i0 = base[0] + d0 * sx_d
                            i1 = base[0] + d1 * sx_d

                            vr[0] = T.cast(
                                T.cast(
                                    T.cast(T.cast(X[i0], "float32") * inv[0] * T.cast(Scale[d0], "float32"), dtype),
                                    freqs_dtype,
                                ),
                                "float32",
                            )
                            vr[1] = T.cast(
                                T.cast(
                                    T.cast(T.cast(X[i1], "float32") * inv[0] * T.cast(Scale[d1], "float32"), dtype),
                                    freqs_dtype,
                                ),
                                "float32",
                            )
                            X[i0] = T.cast(f[0] * vr[0] + f[1] * vr[1], dtype)
                            X[i1] = T.cast(f[2] * vr[0] + f[3] * vr[1], dtype)

                    if rot_dim < hd:
                        tail_steps = (hd - rot_dim + 31) // 32
                        for s in T.serial(tail_steps):
                            d = rot_dim + s * 32 + lane
                            if d < hd:
                                idx = base[0] + d * sx_d
                                X[idx] = T.cast(T.cast(X[idx], "float32") * inv[0] * T.cast(Scale[d], "float32"), dtype)

        return MetalDynamicKernel.from_tilelang_prim_func(
            rms_rope_single_inplace, block_size=(_THREADS, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
        )

    @T.prim_func
    def rms_rope_single(
        X: T.Tensor((_VIRTUAL_ELEMS,), dtype),
        Freqs: T.Tensor((_VIRTUAL_ELEMS,), freqs_dtype),
        Scale: T.Tensor((_VIRTUAL_ELEMS,), scale_dtype),
        Out: T.Tensor((_VIRTUAL_ELEMS,), dtype),
        meta: T.Tensor((20,), "int32"),
        fmeta: T.Tensor((2,), "float32"),
    ):
        with T.Kernel(65535, 65535, 65535, threads=_THREADS) as (bx, by, bz):
            tid = T.get_thread_binding()
            warp_id = tid // 32
            lane = tid % 32
            d2 = bx * _WARPS + warp_id
            dim2 = meta[0]
            if d2 < dim2:
                hd = meta[1]
                rot_dim = meta[2]
                rot_pairs = rot_dim // 2
                eps = fmeta[0]

                base = T.alloc_local((3,), "int32")
                base[0] = bz * meta[3] + by * meta[4] + d2 * meta[5]
                base[1] = bz * meta[7] + by * meta[8] + d2 * meta[9]
                base[2] = bz * meta[11] + by * meta[12] + d2 * meta[13]
                sx_d = meta[6]
                so_d = meta[10]
                sf_p = meta[14]
                sf_r = meta[15]
                sf_c = meta[16]

                sq = T.alloc_local((1,), "float32")
                vr = T.alloc_local((2,), "float32")
                inv = T.alloc_local((1,), "float32")
                f = T.alloc_local((4,), "float32")

                sq[0] = T.cast(0.0, "float32")
                hd_steps = (hd + 31) // 32
                for s in T.serial(hd_steps):
                    d = s * 32 + lane
                    if d < hd:
                        vr[0] = T.cast(X[base[0] + d * sx_d], "float32")
                        sq[0] = sq[0] + vr[0] * vr[0]
                inv[0] = T.rsqrt(T.call_extern("float32", "simd_sum", sq[0]) / T.cast(hd, "float32") + eps)

                p_steps = (rot_pairs + 31) // 32
                for s in T.serial(p_steps):
                    p = s * 32 + lane
                    if p < rot_pairs:
                        fp = base[2] + p * sf_p
                        f[0] = T.cast(Freqs[fp], "float32")
                        f[1] = T.cast(Freqs[fp + sf_c], "float32")
                        f[2] = T.cast(Freqs[fp + sf_r], "float32")
                        f[3] = T.cast(Freqs[fp + sf_r + sf_c], "float32")

                        d0 = p if split_half else p * 2
                        d1 = (p + rot_pairs) if split_half else (p * 2 + 1)
                        i0 = base[0] + d0 * sx_d
                        i1 = base[0] + d1 * sx_d
                        o0 = base[1] + d0 * so_d
                        o1 = base[1] + d1 * so_d

                        vr[0] = T.cast(
                            T.cast(
                                T.cast(T.cast(X[i0], "float32") * inv[0] * T.cast(Scale[d0], "float32"), dtype),
                                freqs_dtype,
                            ),
                            "float32",
                        )
                        vr[1] = T.cast(
                            T.cast(
                                T.cast(T.cast(X[i1], "float32") * inv[0] * T.cast(Scale[d1], "float32"), dtype),
                                freqs_dtype,
                            ),
                            "float32",
                        )
                        Out[o0] = T.cast(f[0] * vr[0] + f[1] * vr[1], dtype)
                        Out[o1] = T.cast(f[2] * vr[0] + f[3] * vr[1], dtype)

                if rot_dim < hd:
                    tail_steps = (hd - rot_dim + 31) // 32
                    for s in T.serial(tail_steps):
                        d = rot_dim + s * 32 + lane
                        if d < hd:
                            idx = base[0] + d * sx_d
                            oidx = base[1] + d * so_d
                            Out[oidx] = T.cast(T.cast(X[idx], "float32") * inv[0] * T.cast(Scale[d], "float32"), dtype)

    return MetalDynamicKernel.from_tilelang_prim_func(
        rms_rope_single, block_size=(_THREADS, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
    )


# =============================================================================
# Dispatch Wrappers & Public 16-Op API
# =============================================================================


def _dispatch_apply_rope(
    x1: torch.Tensor,
    freqs_cis: torch.Tensor,
    x2: torch.Tensor | None = None,
    *,
    split_half: bool = False,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if x2 is not None and (x1.shape != x2.shape or x1.stride() != x2.stride() or x1.dtype != x2.dtype):
        o1, _ = _dispatch_apply_rope(x1, freqs_cis, None, split_half=split_half, inplace=inplace)
        o2, _ = _dispatch_apply_rope(x2, freqs_cis, None, split_half=split_half, inplace=inplace)
        return o1, o2
    if not split_half:
        freqs_cis = _trim_rope_freqs(x1, freqs_cis)

    x_dtype = _validate_dtype(x1, "x")
    f_dtype = _validate_dtype(freqs_cis, "freqs_cis")
    x_shape, sx = _normalize_4d(x1)
    batch, dim1, dim2, head_dim = x_shape
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    sf = _normalize_freqs_6d(freqs_cis, x_shape, head_dim)

    if inplace:
        out1, out2 = x1, x2
        so = sx
    else:
        out1 = torch.empty_like(x1)
        out2 = torch.empty_like(x2) if x2 is not None else None
        _, so = _normalize_4d(out1)

    if x1.numel() == 0:
        return out1, out2

    gx = (dim2 + _WARPS - 1) // _WARPS
    meta = cached_int32_meta(
        dim2, head_dim // 2,
        sx[0], sx[1], sx[2], sx[3],
        so[0], so[1], so[2], so[3],
        sf[0], sf[1], sf[2], sf[3], sf[4], sf[5],
        0, 0, 0, 0,
    )
    kernel = compile_rope_kernel(
        x_dtype, f_dtype, split_half=split_half, paired=(x2 is not None), inplace=inplace
    )
    if x2 is not None:
        if inplace:
            kernel.launch(x1, x2, freqs_cis, meta, grid=(gx, dim1, batch))
        else:
            kernel.launch(x1, x2, freqs_cis, out1, out2, meta, grid=(gx, dim1, batch))
    else:
        if inplace:
            kernel.launch(x1, freqs_cis, meta, grid=(gx, dim1, batch))
        else:
            kernel.launch(x1, freqs_cis, out1, meta, grid=(gx, dim1, batch))
    return out1, out2


def _dispatch_rms_rope(
    q: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    *,
    epsilon: float = 1e-6,
    split_half: bool = False,
    inplace: bool = False,
    rot_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if k is not None:
        ks = q_scale if k_scale is None else k_scale
        if (
            q.shape != k.shape
            or q.stride() != k.stride()
            or q.dtype != k.dtype
            or q_scale.dtype != ks.dtype
        ):
            qo, _ = _dispatch_rms_rope(
                q, freqs_cis, q_scale, None, None,
                epsilon=epsilon, split_half=split_half, inplace=inplace, rot_dim=rot_dim,
            )
            ko, _ = _dispatch_rms_rope(
                k, freqs_cis, ks, None, None,
                epsilon=epsilon, split_half=split_half, inplace=inplace, rot_dim=rot_dim,
            )
            return qo, ko
    else:
        ks = None
    if not split_half:
        freqs_cis = _trim_rope_freqs(q, freqs_cis)

    x_dtype = _validate_dtype(q, "q")
    f_dtype = _validate_dtype(freqs_cis, "freqs_cis")
    s_dtype = _validate_dtype(q_scale, "scale")
    x_shape, sx = _normalize_4d(q)
    batch, dim1, dim2, head_dim = x_shape
    eff_rot = head_dim if rot_dim == 0 else int(rot_dim)
    if head_dim % 2 != 0 or eff_rot <= 0 or eff_rot % 2 != 0 or eff_rot > head_dim:
        raise ValueError(f"Invalid head_dim={head_dim} / rot_dim={rot_dim}")
    if q_scale.shape != (head_dim,):
        raise ValueError(f"scale shape {tuple(q_scale.shape)} must match head_dim ({head_dim},)")
    if ks is not None and ks.shape != (head_dim,):
        raise ValueError(f"k_scale shape {tuple(ks.shape)} must match head_dim ({head_dim},)")

    sf = _normalize_freqs_6d(freqs_cis, x_shape, eff_rot)
    qs_c = q_scale.contiguous()
    ks_c = ks.contiguous() if ks is not None else None

    if inplace:
        out_q, out_k = q, k
        so = sx
    else:
        out_q = torch.empty_like(q)
        out_k = torch.empty_like(k) if k is not None else None
        _, so = _normalize_4d(out_q)

    if q.numel() == 0:
        return out_q, out_k

    gx = (dim2 + _WARPS - 1) // _WARPS
    meta = cached_int32_meta(
        dim2, head_dim, eff_rot,
        sx[0], sx[1], sx[2], sx[3],
        so[0], so[1], so[2], so[3],
        sf[0], sf[1], sf[2], sf[3], sf[4], sf[5],
        0, 0, 0,
    )
    fmeta = cached_float32_meta(float(epsilon), 0.0)
    kernel = compile_rms_rope_kernel(
        x_dtype, f_dtype, s_dtype, split_half=split_half, paired=(k is not None), inplace=inplace
    )
    if k is not None:
        if inplace:
            kernel.launch(q, k, freqs_cis, qs_c, ks_c, meta, fmeta, grid=(gx, dim1, batch))
        else:
            kernel.launch(q, k, freqs_cis, qs_c, ks_c, out_q, out_k, meta, fmeta, grid=(gx, dim1, batch))
    else:
        if inplace:
            kernel.launch(q, freqs_cis, qs_c, meta, fmeta, grid=(gx, dim1, batch))
        else:
            kernel.launch(q, freqs_cis, qs_c, out_q, meta, fmeta, grid=(gx, dim1, batch))
    return out_q, out_k


# --- Public Interleaved RoPE ---

def apply_rope1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    out, _ = _dispatch_apply_rope(x, freqs_cis, None, split_half=False, inplace=False)
    return out


def apply_rope1_(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    check_rope_inplace(x, readonly=(freqs_cis,))
    out, _ = _dispatch_apply_rope(x, freqs_cis, None, split_half=False, inplace=True)
    return out


def apply_rope(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    oq, ok = _dispatch_apply_rope(xq, freqs_cis, xk, split_half=False, inplace=False)
    return oq, ok


def apply_rope_(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    check_rope_inplace(xq, xk, readonly=(freqs_cis,))
    oq, ok = _dispatch_apply_rope(xq, freqs_cis, xk, split_half=False, inplace=True)
    return oq, ok


# --- Public Split-Half RoPE ---

def apply_rope_split_half1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    out, _ = _dispatch_apply_rope(x, freqs_cis, None, split_half=True, inplace=False)
    return out


def apply_rope_split_half1_(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    check_rope_inplace(x, readonly=(freqs_cis,))
    out, _ = _dispatch_apply_rope(x, freqs_cis, None, split_half=True, inplace=True)
    return out


def apply_rope_split_half(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    oq, ok = _dispatch_apply_rope(xq, freqs_cis, xk, split_half=True, inplace=False)
    return oq, ok


def apply_rope_split_half_(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    check_rope_inplace(xq, xk, readonly=(freqs_cis,))
    oq, ok = _dispatch_apply_rope(xq, freqs_cis, xk, split_half=True, inplace=True)
    return oq, ok


# --- Public Fused RMSNorm + Interleaved RoPE ---

def rms_rope1(
    x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor, epsilon: float = 1e-6
) -> torch.Tensor:
    out, _ = _dispatch_rms_rope(x, freqs_cis, scale, epsilon=epsilon, split_half=False, inplace=False)
    return out


def rms_rope1_(
    x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor, epsilon: float = 1e-6
) -> torch.Tensor:
    check_rope_inplace(x, readonly=(freqs_cis, scale))
    out, _ = _dispatch_rms_rope(x, freqs_cis, scale, epsilon=epsilon, split_half=False, inplace=True)
    return out


def rms_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    oq, ok = _dispatch_rms_rope(
        q, freqs_cis, q_scale, k, k_scale, epsilon=epsilon, split_half=False, inplace=False
    )
    return oq, ok


def rms_rope_(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    ks = q_scale if k_scale is None else k_scale
    check_rope_inplace(q, k, readonly=(freqs_cis, q_scale, ks))
    oq, ok = _dispatch_rms_rope(
        q, freqs_cis, q_scale, k, ks, epsilon=epsilon, split_half=False, inplace=True
    )
    return oq, ok


# --- Public Fused RMSNorm + Split-Half RoPE ---

def rms_rope_split_half1(
    x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor, epsilon: float = 1e-6
) -> torch.Tensor:
    out, _ = _dispatch_rms_rope(x, freqs_cis, scale, epsilon=epsilon, split_half=True, inplace=False)
    return out


def rms_rope_split_half1_(
    x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor, epsilon: float = 1e-6
) -> torch.Tensor:
    check_rope_inplace(x, readonly=(freqs_cis, scale))
    out, _ = _dispatch_rms_rope(x, freqs_cis, scale, epsilon=epsilon, split_half=True, inplace=True)
    return out


def rms_rope_split_half(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    rot_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    oq, ok = _dispatch_rms_rope(
        q, freqs_cis, q_scale, k, k_scale,
        epsilon=epsilon, split_half=True, inplace=False, rot_dim=rot_dim,
    )
    return oq, ok


def rms_rope_split_half_(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    rot_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    ks = q_scale if k_scale is None else k_scale
    check_rope_inplace(q, k, readonly=(freqs_cis, q_scale, ks))
    oq, ok = _dispatch_rms_rope(
        q, freqs_cis, q_scale, k, ks,
        epsilon=epsilon, split_half=True, inplace=True, rot_dim=rot_dim,
    )
    return oq, ok


__all__ = [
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
]
