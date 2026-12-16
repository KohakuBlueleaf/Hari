"""Fused per-frame 3D GroupNorm + SiLU + causal spatial/temporal padding for Video VAEs.

Matches ``comfy_kitchen.group_norm_stats3d`` and ``comfy_kitchen.group_norm_silu_pad3d``:
- Input ``x`` is ``[B, C, T, H, W]`` (either ``channels_last_3d`` NDHWC or plain NCDHW).
- Output is always ``channels_last_3d`` (NDHWC), optionally written into a pre-allocated ``out``.
- ``pad = (left, right, top, bottom, front)``: front frames are always zero; spatial borders
  reflect (unless ``zero_pad=True``).
- ``weight=None`` skips normalization (pad-only + optional SiLU).
- ``stats`` (``float32 [B*T, num_groups, 2]`` of ``(mean, rstd)``) allows normalizing row strips
  with precomputed full-frame statistics.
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
_CL3D = torch.channels_last_3d
_PASS_CONFIGS = {"tl.disable_safe_memory_legalize": True}

_TORCH_TO_TL_DTYPE = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


def _reflect_macro() -> str:
    return (
        "static inline int __hari_reflect(int idx, int dim) {\n"
        "  if (dim <= 1) return 0;\n"
        "  if (idx < 0) idx = -idx;\n"
        "  if (idx >= dim) idx = 2 * (dim - 1) - idx;\n"
        "  return idx;\n"
        "}\n"
    )


# =============================================================================
# Per-Frame GroupNorm Statistics (Coalesced 2-Stage Split-Spatial Reduction)
# =============================================================================


@lru_cache(maxsize=32)
def compile_group_norm_stats3d_stage1_kernel(
    dtype: str = "float16",
    *,
    threads: int = 256,
) -> MetalDynamicKernel:
    """Coalesced partial ``(sum, sumsq)`` over spatial chunks of NDHWC ``[BT, HW, C]``.

    Grid: ``(num_splits, BT, 1)``.
    Each threadgroup scans a contiguous slice of pixels linearly (100% coalesced along C),
    accumulates per-channel sums with zero integer divisions in the inner loop, then reduces
    each group into ``Partial[f, split, g, 0..1]``.

    meta: ``[BT, HW, C, G, cpg, num_splits, pix_per_split, 0]`` (int32)
    """
    @T.prim_func
    def gn_stats3d_s1(
        X: T.Tensor((_VIRTUAL_ELEMS,), dtype),
        Partial: T.Tensor((_VIRTUAL_ELEMS,), "float32"),
        meta: T.Tensor((8,), "int32"),
    ):
        with T.Kernel(65535, 65535, threads=threads) as (bx, by):
            tid = T.get_thread_binding()
            hw = meta[1]
            c = meta[2]
            g_cnt = meta[3]
            cpg = meta[4]
            num_splits = meta[5]
            pix_per_split = meta[6]

            # Threadgroup memory for per-channel partial sums (supports C up to 2048 cleanly;
            # channels > threads accumulate in registers per channel pass).
            smem_s1 = T.alloc_shared((threads,), "float32")
            smem_s2 = T.alloc_shared((threads,), "float32")

            p_start = bx * pix_per_split
            p_end = T.min(p_start + pix_per_split, hw)
            p_cnt = T.max(p_end - p_start, 0)
            frame_base = by * hw * c
            out_base = (by * num_splits + bx) * g_cnt * 2

            cfg = T.alloc_local((4,), "int32")
            v_reg = T.alloc_local((1,), "float32")
            s1 = T.alloc_local((1,), "float32")
            s2 = T.alloc_local((1,), "float32")

            if c <= threads:
                # Multiple pixels in flight simultaneously across threads, 100% coalesced
                cfg[0] = threads // c  # pix_stride
                cfg[1] = tid // c      # sub_pix
                cfg[2] = tid % c       # ch
                cfg[3] = cfg[0] * c    # elem_stride

                s1[0] = T.cast(0.0, "float32")
                s2[0] = T.cast(0.0, "float32")
                if cfg[1] < cfg[0]:
                    ptr = T.alloc_local((1,), "int32")
                    ptr[0] = frame_base + (p_start + cfg[1]) * c + cfg[2]
                    n_iters = (p_cnt - cfg[1] + cfg[0] - 1) // cfg[0]
                    if p_cnt > cfg[1]:
                        for _ in T.serial(n_iters):
                            v_reg[0] = T.cast(X[ptr[0]], "float32")
                            s1[0] = s1[0] + v_reg[0]
                            s2[0] = s2[0] + v_reg[0] * v_reg[0]
                            ptr[0] = ptr[0] + cfg[3]

                smem_s1[tid] = s1[0]
                smem_s2[tid] = s2[0]
                T.sync_threads()

                # First G threads reduce their group's channels across the pix_stride lanes
                n_g_steps = (g_cnt + threads - 1) // threads
                for gs in T.serial(n_g_steps):
                    g = gs * threads + tid
                    if g < g_cnt:
                        gs1 = T.alloc_local((1,), "float32")
                        gs2 = T.alloc_local((1,), "float32")
                        gs1[0] = T.cast(0.0, "float32")
                        gs2[0] = T.cast(0.0, "float32")
                        g_off = g * cpg
                        for sp in T.serial(cfg[0]):
                            base_lane = sp * c + g_off
                            for dc in T.serial(cpg):
                                gs1[0] = gs1[0] + smem_s1[base_lane + dc]
                                gs2[0] = gs2[0] + smem_s2[base_lane + dc]
                        Partial[out_base + g * 2] = gs1[0]
                        Partial[out_base + g * 2 + 1] = gs2[0]
            else:
                # Wide channels (C > threads): iterate channel chunks of size `threads`,
                # scanning pixels with 100% coalesced stride-C loads.
                # Zero out Partial first for this split
                n_g_steps = (g_cnt + threads - 1) // threads
                for gs in T.serial(n_g_steps):
                    g = gs * threads + tid
                    if g < g_cnt:
                        Partial[out_base + g * 2] = T.cast(0.0, "float32")
                        Partial[out_base + g * 2 + 1] = T.cast(0.0, "float32")
                T.sync_threads()

                c_chunks = (c + threads - 1) // threads
                for cc in T.serial(c_chunks):
                    ch = cc * threads + tid
                    s1[0] = T.cast(0.0, "float32")
                    s2[0] = T.cast(0.0, "float32")
                    if ch < c:
                        ptr = T.alloc_local((1,), "int32")
                        ptr[0] = frame_base + p_start * c + ch
                        for _ in T.serial(p_cnt):
                            v_reg[0] = T.cast(X[ptr[0]], "float32")
                            s1[0] = s1[0] + v_reg[0]
                            s2[0] = s2[0] + v_reg[0] * v_reg[0]
                            ptr[0] = ptr[0] + c
                    smem_s1[tid] = s1[0]
                    smem_s2[tid] = s2[0]
                    T.sync_threads()

                    # Accumulate channels in this chunk belonging to each group
                    c_lo = cc * threads
                    c_hi = T.min(c_lo + threads, c)
                    g_lo = c_lo // cpg
                    g_hi = (c_hi - 1) // cpg + 1
                    g_span = g_hi - g_lo
                    if tid < g_span:
                        g = g_lo + tid
                        ch0 = T.max(g * cpg, c_lo)
                        ch1 = T.min((g + 1) * cpg, c_hi)
                        gs1 = T.alloc_local((1,), "float32")
                        gs2 = T.alloc_local((1,), "float32")
                        gs1[0] = T.cast(0.0, "float32")
                        gs2[0] = T.cast(0.0, "float32")
                        for idx_c in T.serial(ch1 - ch0):
                            gs1[0] = gs1[0] + smem_s1[ch0 - c_lo + idx_c]
                            gs2[0] = gs2[0] + smem_s2[ch0 - c_lo + idx_c]
                        Partial[out_base + g * 2] = Partial[out_base + g * 2] + gs1[0]
                        Partial[out_base + g * 2 + 1] = Partial[out_base + g * 2 + 1] + gs2[0]
                    T.sync_threads()

    return MetalDynamicKernel.from_tilelang_prim_func(
        gn_stats3d_s1, block_size=(threads, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
    )


@lru_cache(maxsize=16)
def compile_group_norm_stats3d_stage2_kernel(threads: int = 64) -> MetalDynamicKernel:
    """Merge spatial split partials ``[BT, num_splits, G, 2]`` into ``[BT, G, 2]`` ``(mean, rstd)``.

    Grid: ``(G, BT, 1)``.
    meta: ``[BT, HW, C, G, cpg, num_splits, 0, 0]`` (int32)
    fmeta: ``[eps, 0.0]`` (float32)
    """
    num_warps = threads // 32

    @T.prim_func
    def gn_stats3d_s2(
        Partial: T.Tensor((_VIRTUAL_ELEMS,), "float32"),
        Stats: T.Tensor((_VIRTUAL_ELEMS,), "float32"),
        meta: T.Tensor((8,), "int32"),
        fmeta: T.Tensor((2,), "float32"),
    ):
        with T.Kernel(65535, 65535, threads=threads) as (bx, by):
            tid = T.get_thread_binding()
            lane = tid % 32
            warp_id = tid // 32

            hw = meta[1]
            g_cnt = meta[3]
            cpg = meta[4]
            num_splits = meta[5]
            eps = fmeta[0]

            smem_s1 = T.alloc_shared((num_warps,), "float32")
            smem_s2 = T.alloc_shared((num_warps,), "float32")

            s1 = T.alloc_local((1,), "float32")
            s2 = T.alloc_local((1,), "float32")
            s1[0] = T.cast(0.0, "float32")
            s2[0] = T.cast(0.0, "float32")

            n_steps = (num_splits + threads - 1) // threads
            frame_off = by * num_splits * g_cnt
            for s in T.serial(n_steps):
                sp = s * threads + tid
                if sp < num_splits:
                    idx = (frame_off + sp * g_cnt + bx) * 2
                    s1[0] = s1[0] + Partial[idx]
                    s2[0] = s2[0] + Partial[idx + 1]

            ws1 = T.call_extern("float32", "simd_sum", s1[0])
            ws2 = T.call_extern("float32", "simd_sum", s2[0])
            if lane == 0:
                smem_s1[warp_id] = ws1
                smem_s2[warp_id] = ws2
            T.sync_threads()

            if warp_id == 0:
                v1 = T.if_then_else(lane < num_warps, smem_s1[lane], T.cast(0.0, "float32"))
                v2 = T.if_then_else(lane < num_warps, smem_s2[lane], T.cast(0.0, "float32"))
                t1 = T.call_extern("float32", "simd_sum", v1)
                t2 = T.call_extern("float32", "simd_sum", v2)
                if lane == 0:
                    inv_n = T.cast(1.0, "float32") / T.cast(hw * cpg, "float32")
                    mean = t1 * inv_n
                    var = T.max(t2 * inv_n - mean * mean, T.cast(0.0, "float32"))
                    out_idx = (by * g_cnt + bx) * 2
                    Stats[out_idx] = mean
                    Stats[out_idx + 1] = T.rsqrt(var + eps)

    return MetalDynamicKernel.from_tilelang_prim_func(
        gn_stats3d_s2, block_size=(threads, 1, 1), dtype="float32", metal4=False, pass_configs=_PASS_CONFIGS
    )


# Alias for public API consistency
compile_group_norm_stats3d_kernel = compile_group_norm_stats3d_stage1_kernel


# =============================================================================
# Fused GroupNorm + SiLU + Causal 3D Pad (3D Grid, Multi-Pixel Coalesced)
# =============================================================================


@lru_cache(maxsize=64)
def compile_group_norm_silu_pad3d_kernel(
    dtype: str = "float16",
    *,
    do_norm: bool = True,
    has_bias: bool = True,
    param_dtype: str | None = None,
    silu: bool = True,
    zero_pad: bool = False,
    threads: int = 256,
) -> MetalDynamicKernel:
    """Compile (and cache) fused GroupNorm + SiLU + spatial/front 3D padding on NDHWC tensors.

    Uses a direct 3D grid ``(ceildiv(W_out, pix_per_tg), H_out, B * T_out)`` so ``(w_o, h_o, bt_o)``
    require zero divisions for spatial coordinates and zero idle threadgroups.

    meta (16 int32):
      ``[B, C, T, H, W, G, cpg, pad_l, pad_r, pad_t, pad_b, pad_f, T_out, H_out, W_out, pix_per_tg]``
    ostride (4 int32):
      ``[s_b, s_t, s_h, s_w]`` in elements for ``Out`` (``s_c == 1``)
    """
    p_dtype = dtype if param_dtype is None else param_dtype
    macros = _reflect_macro()

    if do_norm:
        @T.prim_func
        def gn_silu_pad3d_norm(
            X: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            Stats: T.Tensor((_VIRTUAL_ELEMS,), "float32"),
            W: T.Tensor((_VIRTUAL_ELEMS,), p_dtype),
            B_arr: T.Tensor((_VIRTUAL_ELEMS,), p_dtype),
            Out: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            meta: T.Tensor((16,), "int32"),
            ostride: T.Tensor((4,), "int32"),
        ):
            with T.Kernel(65535, 65535, 65535, threads=threads) as (bx, by, bz):
                tid = T.get_thread_binding()
                c = meta[1]
                t_in = meta[2]
                h_in = meta[3]
                w_in = meta[4]
                g_cnt = meta[5]
                cpg = meta[6]
                pad_l = meta[7]
                pad_t = meta[9]
                pad_f = meta[11]
                t_out = meta[12]
                w_out = meta[14]
                w_tile = meta[15]

                os_b = ostride[0]
                os_t = ostride[1]
                os_h = ostride[2]
                os_w = ostride[3]

                h_o = by
                b_o = bz // t_out
                t_o = bz % t_out
                t_src = t_o - pad_f
                h_raw = h_o - pad_t
                h_oob = zero_pad and (h_raw < 0 or h_raw >= h_in)
                h_src = T.if_then_else(
                    zero_pad,
                    h_raw,
                    T.call_extern("int32", "__hari_reflect", h_raw, h_in),
                )

                coord = T.alloc_local((6,), "int32")
                aff = T.alloc_local((2,), "float32")
                yf_reg = T.alloc_local((1,), "float32")
                coord[0] = b_o * os_b + t_o * os_t + h_o * os_h  # out_row_base
                coord[1] = b_o * t_in + t_src                    # frame_idx
                coord[2] = (coord[1] * h_in + h_src) * w_in * c  # in_row_base
                coord[3] = coord[1] * g_cnt                      # st_frame_base
                coord[4] = bx * w_tile                           # w_start
                coord[5] = T.min(coord[4] + w_tile, w_out) - coord[4]  # w_cnt

                # Outer loop over channel chunks (usually 1 iteration for C <= 256):
                # hoist group lookup, stats load, and affine scale/shift outside the W tile loop!
                c_steps = (c + threads - 1) // threads
                for cs in T.serial(c_steps):
                    ch = cs * threads + tid
                    if ch < c:
                        if t_src < 0 or h_oob:
                            for dw in T.serial(coord[5]):
                                Out[coord[0] + (coord[4] + dw) * os_w + ch] = T.cast(0.0, dtype)
                        else:
                            g = ch // cpg
                            mean = Stats[(coord[3] + g) * 2]
                            rstd = Stats[(coord[3] + g) * 2 + 1]
                            w_val = T.cast(T.cast(W[ch], dtype), "float32")
                            aff[0] = rstd * w_val
                            aff[1] = -mean * aff[0]
                            if has_bias:
                                aff[1] = aff[1] + T.cast(T.cast(B_arr[ch], dtype), "float32")

                            for dw in T.serial(coord[5]):
                                w_o = coord[4] + dw
                                out_idx = coord[0] + w_o * os_w + ch
                                w_raw = w_o - pad_l
                                if zero_pad and (w_raw < 0 or w_raw >= w_in):
                                    Out[out_idx] = T.cast(0.0, dtype)
                                else:
                                    w_src = T.if_then_else(
                                        zero_pad,
                                        w_raw,
                                        T.call_extern("int32", "__hari_reflect", w_raw, w_in),
                                    )
                                    x_val = T.cast(X[coord[2] + w_src * c + ch], "float32")
                                    y_val = x_val * aff[0] + aff[1]
                                    if silu:
                                        yf_reg[0] = T.cast(T.cast(y_val, dtype), "float32")
                                        Out[out_idx] = T.cast(
                                            yf_reg[0] / (T.cast(1.0, "float32") + T.exp(-yf_reg[0])), dtype
                                        )
                                    else:
                                        Out[out_idx] = T.cast(y_val, dtype)

        return MetalDynamicKernel.from_tilelang_prim_func(
            gn_silu_pad3d_norm,
            block_size=(threads, 1, 1),
            dtype=dtype,
            extra_macros=macros,
            metal4=False,
            pass_configs=_PASS_CONFIGS,
        )

    @T.prim_func
    def gn_silu_pad3d_padonly(
        X: T.Tensor((_VIRTUAL_ELEMS,), dtype),
        Out: T.Tensor((_VIRTUAL_ELEMS,), dtype),
        meta: T.Tensor((16,), "int32"),
        ostride: T.Tensor((4,), "int32"),
    ):
        with T.Kernel(65535, 65535, 65535, threads=threads) as (bx, by, bz):
            tid = T.get_thread_binding()
            c = meta[1]
            t_in = meta[2]
            h_in = meta[3]
            w_in = meta[4]
            pad_l = meta[7]
            pad_t = meta[9]
            pad_f = meta[11]
            t_out = meta[12]
            w_out = meta[14]
            w_tile = meta[15]

            os_b = ostride[0]
            os_t = ostride[1]
            os_h = ostride[2]
            os_w = ostride[3]

            h_o = by
            b_o = bz // t_out
            t_o = bz % t_out
            t_src = t_o - pad_f
            h_raw = h_o - pad_t
            h_oob = zero_pad and (h_raw < 0 or h_raw >= h_in)
            h_src = T.if_then_else(
                zero_pad,
                h_raw,
                T.call_extern("int32", "__hari_reflect", h_raw, h_in),
            )

            coord = T.alloc_local((5,), "int32")
            yf_reg = T.alloc_local((1,), "float32")
            coord[0] = b_o * os_b + t_o * os_t + h_o * os_h
            coord[1] = b_o * t_in + t_src
            coord[2] = (coord[1] * h_in + h_src) * w_in * c
            coord[3] = bx * w_tile
            coord[4] = T.min(coord[3] + w_tile, w_out) - coord[3]

            c_steps = (c + threads - 1) // threads
            for cs in T.serial(c_steps):
                ch = cs * threads + tid
                if ch < c:
                    if t_src < 0 or h_oob:
                        for dw in T.serial(coord[4]):
                            Out[coord[0] + (coord[3] + dw) * os_w + ch] = T.cast(0.0, dtype)
                    else:
                        for dw in T.serial(coord[4]):
                            w_o = coord[3] + dw
                            out_idx = coord[0] + w_o * os_w + ch
                            w_raw = w_o - pad_l
                            if zero_pad and (w_raw < 0 or w_raw >= w_in):
                                Out[out_idx] = T.cast(0.0, dtype)
                            else:
                                w_src = T.if_then_else(
                                    zero_pad,
                                    w_raw,
                                    T.call_extern("int32", "__hari_reflect", w_raw, w_in),
                                )
                                if silu:
                                    yf_reg[0] = T.cast(X[coord[2] + w_src * c + ch], "float32")
                                    Out[out_idx] = T.cast(
                                        yf_reg[0] / (T.cast(1.0, "float32") + T.exp(-yf_reg[0])), dtype
                                    )
                                else:
                                    Out[out_idx] = X[coord[2] + w_src * c + ch]

    return MetalDynamicKernel.from_tilelang_prim_func(
        gn_silu_pad3d_padonly,
        block_size=(threads, 1, 1),
        dtype=dtype,
        extra_macros=macros,
        metal4=False,
        pass_configs=_PASS_CONFIGS,
    )


def _as_cl3d(x: torch.Tensor) -> torch.Tensor:
    if x.is_contiguous(memory_format=_CL3D):
        return x
    return x.contiguous(memory_format=_CL3D)


@lru_cache(maxsize=4)
def _dummy_param(dtype: torch.dtype) -> torch.Tensor:
    return torch.zeros((1,), device="mps", dtype=dtype)


def group_norm_stats3d(
    x: torch.Tensor,
    num_groups: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Per-frame GroupNorm statistics of ``x [B, C, T, H, W]``: ``float32 [B*T, num_groups, 2]``."""
    if x.ndim != 5:
        raise ValueError(f"group_norm_stats3d expects 5D [B, C, T, H, W], got {tuple(x.shape)}")
    if x.dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported dtype: {x.dtype}")
    b, c, t, h, w = x.shape
    if num_groups <= 0 or c % num_groups != 0:
        raise ValueError(f"C={c} must be divisible by num_groups={num_groups}")

    x_cl = _as_cl3d(x)
    bt = b * t
    hw = h * w
    cpg = c // num_groups
    stats = torch.empty((bt, num_groups, 2), device=x.device, dtype=torch.float32)
    if bt == 0 or hw == 0:
        return stats

    # Pick spatial split count so total threadgroups saturate Apple Silicon GPU cores
    target_tgs = 256
    num_splits = max(1, min(hw, (target_tgs + bt - 1) // bt, 64))
    pix_per_split = (hw + num_splits - 1) // num_splits
    num_splits = (hw + pix_per_split - 1) // pix_per_split

    partial = torch.empty((bt, num_splits, num_groups, 2), device=x.device, dtype=torch.float32)
    meta = cached_int32_meta(bt, hw, c, num_groups, cpg, num_splits, pix_per_split, 0)
    fmeta = cached_float32_meta(float(eps), 0.0)

    k1 = compile_group_norm_stats3d_stage1_kernel(_TORCH_TO_TL_DTYPE[x.dtype], threads=256)
    k1.launch(x_cl, partial, meta, grid=(num_splits, bt, 1))

    k2 = compile_group_norm_stats3d_stage2_kernel(threads=64)
    k2.launch(partial, stats, meta, fmeta, grid=(num_groups, bt, 1))
    return stats


def group_norm_silu_pad3d(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    num_groups: int = 32,
    eps: float = 1e-6,
    pad: tuple[int, int, int, int, int] | list[int] = (0, 0, 0, 0, 0),
    silu: bool = True,
    zero_pad: bool = False,
    out: torch.Tensor | None = None,
    stats: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused per-frame GroupNorm, optional SiLU, and causal 3D padding into ``channels_last_3d``."""
    if x.ndim != 5:
        raise ValueError(f"group_norm_silu_pad3d expects 5D [B, C, T, H, W], got {tuple(x.shape)}")
    if x.dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported dtype: {x.dtype}")
    if len(pad) != 5 or min(pad) < 0:
        raise ValueError(f"group_norm_silu_pad3d: padding must have 5 non-negative entries, got {pad}")

    b, c, t, h, w = x.shape
    left, right, top, bottom, front = (int(p) for p in pad)
    if not zero_pad:
        if (left > 0 or right > 0) and (left >= w or right >= w):
            raise ValueError(f"Reflect padding ({left}, {right}) must be < width {w}")
        if (top > 0 or bottom > 0) and (top >= h or bottom >= h):
            raise ValueError(f"Reflect padding ({top}, {bottom}) must be < height {h}")

    t_out = t + front
    h_out = h + top + bottom
    w_out = w + left + right
    out_shape = (b, c, t_out, h_out, w_out)

    if out is None:
        out_t = torch.empty(out_shape, dtype=x.dtype, device=x.device, memory_format=_CL3D)
    else:
        if tuple(out.shape) != out_shape or out.dtype != x.dtype or out.device != x.device:
            raise ValueError(
                f"group_norm_silu_pad3d: out must be {out_shape} {x.dtype} on {x.device}"
            )
        if out.stride(1) != 1:
            raise ValueError("group_norm_silu_pad3d: out must have channel stride == 1 (NDHWC / channels_last_3d)")
        out_t = out

    if b * t_out * h_out * w_out == 0 or c == 0:
        return out_t

    x_cl = _as_cl3d(x)
    dtype_name = _TORCH_TO_TL_DTYPE[x.dtype]
    # Match threadgroup width to channel count so each thread owns 1 channel (for C <= 256)
    # and loops over a tile of W pixels with hoisted affine scale/shift.
    threads = 256 if c > 128 else (128 if c > 64 else (64 if c > 32 else 32))
    w_tile = 16 if w_out >= 16 else max(1, w_out)
    gx = (w_out + w_tile - 1) // w_tile
    ostride = cached_int32_meta(out_t.stride(0), out_t.stride(2), out_t.stride(3), out_t.stride(4))

    if weight is not None:
        if c % num_groups != 0:
            raise ValueError(f"C={c} must be divisible by num_groups={num_groups}")
        if weight.dtype not in _TORCH_TO_TL_DTYPE:
            raise ValueError(f"Unsupported weight dtype: {weight.dtype}")
        cpg = c // num_groups
        if stats is None:
            st = group_norm_stats3d(x_cl, num_groups=num_groups, eps=eps)
        else:
            if tuple(stats.shape) != (b * t, num_groups, 2):
                raise ValueError(
                    f"group_norm_silu_pad3d: stats must be [{b * t}, {num_groups}, 2], got {tuple(stats.shape)}"
                )
            st = stats.contiguous() if stats.dtype == torch.float32 else stats.to(dtype=torch.float32).contiguous()

        has_bias = bias is not None
        p_torch_dtype = weight.dtype
        w_c = weight.contiguous()
        if has_bias:
            b_c = bias.contiguous() if bias.dtype == p_torch_dtype else bias.to(p_torch_dtype).contiguous()
        else:
            b_c = _dummy_param(p_torch_dtype)

        meta = cached_int32_meta(
            b, c, t, h, w, num_groups, cpg, left, right, top, bottom, front, t_out, h_out, w_out, w_tile
        )
        kernel = compile_group_norm_silu_pad3d_kernel(
            dtype_name,
            do_norm=True,
            has_bias=has_bias,
            param_dtype=_TORCH_TO_TL_DTYPE[p_torch_dtype],
            silu=bool(silu),
            zero_pad=bool(zero_pad),
            threads=threads,
        )
        kernel.launch(x_cl, st, w_c, b_c, out_t, meta, ostride, grid=(gx, h_out, b * t_out))
    else:
        meta = cached_int32_meta(
            b, c, t, h, w, 1, c, left, right, top, bottom, front, t_out, h_out, w_out, w_tile
        )
        kernel = compile_group_norm_silu_pad3d_kernel(
            dtype_name,
            do_norm=False,
            has_bias=False,
            silu=bool(silu),
            zero_pad=bool(zero_pad),
            threads=threads,
        )
        kernel.launch(x_cl, out_t, meta, ostride, grid=(gx, h_out, b * t_out))

    return out_t


def group_norm_silu_pad3d_out(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    pad: tuple[int, int, int, int, int] | list[int],
    silu: bool,
    zero_pad: bool,
    out: torch.Tensor,
    stats: torch.Tensor | None = None,
) -> None:
    """In-place ``out`` variant matching ``comfy_kitchen::group_norm_silu_pad3d_out``."""
    group_norm_silu_pad3d(
        x, weight, bias, num_groups=num_groups, eps=eps, pad=pad, silu=silu, zero_pad=zero_pad, out=out, stats=stats
    )


__all__ = [
    "compile_group_norm_stats3d_kernel",
    "compile_group_norm_stats3d_stage1_kernel",
    "compile_group_norm_stats3d_stage2_kernel",
    "compile_group_norm_silu_pad3d_kernel",
    "group_norm_stats3d",
    "group_norm_silu_pad3d",
    "group_norm_silu_pad3d_out",
]
