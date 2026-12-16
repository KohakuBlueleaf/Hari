"""FP8 (E4M3FN / E5M2) and MXFP8 (block-32 E8M0) quantization, dequantization & scaled matmul.

All quantize/dequantize kernels compile to portable **Metal 3** (M1–M5, zero-recompile,
pure-MSL exportable via ``ShaderExportSpec``) and operate on zero-copy ``uint8`` views so
``torch.float8_e4m3fn``, ``torch.float8_e5m2``, and ``torch.float8_e8m0fnu`` work natively
on Apple MPS (including formats where PyTorch MPS eager ops currently fail).

For ``scaled_mm_fp8`` and ``scaled_mm_mxfp8``:
- On M5+ (Metal 4) for memory-bound / small-batch shapes (or ``fused=True``), dispatches an
  on-the-fly threadgroup-dequantizing Metal 4 MPP ``matmul2d`` kernel with zero full-weight
  temporary allocation.
- For compute-bound large-M shapes or Metal 3 Macs (M1–M4), uses single-pass Metal 3
  dequantization + MPS ``F.linear``.
"""

from functools import lru_cache

import torch
import torch.nn.functional as F
import tilelang.language as T

from hari.runtime import (
    MetalDynamicKernel,
    cached_int32_meta,
    has_metal4_support,
)

_VIRTUAL_ELEMS = 1 << 30
_PASS_CONFIGS = {"tl.disable_safe_memory_legalize": True}

_TORCH_TO_TL_DTYPE = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}

_FP8_TO_FMT = {
    torch.float8_e4m3fn: "e4m3fn",
    torch.float8_e5m2: "e5m2",
}

_FP8_HELPERS_MSL = r"""
inline float __hari_fp8_e4m3fn_to_f32(uchar b) {
    uint s = (uint(b) & 0x80u) << 24;
    uint e = (uint(b) >> 3) & 0xFu;
    uint m = uint(b) & 0x7u;
    if (e == 0u) {
        if (m == 0u) return as_type<float>(s);
        float v = float(m) * (1.0f / 512.0f);
        return s ? -v : v;
    }
    if (e == 15u && m == 7u) return as_type<float>(s | 0x7FC00000u);
    return as_type<float>(s | ((e + 120u) << 23) | (m << 20));
}

inline uchar __hari_f32_to_fp8_e4m3fn(float x) {
    uint u = as_type<uint>(x);
    uint sign = (u >> 24) & 0x80u;
    uint au = u & 0x7FFFFFFFu;
    if (au > 0x7F800000u) return uchar(sign | 0x7Fu);
    if (au >= 0x43E00000u) return uchar(sign | 0x7Eu);
    if (au < 0x3C800000u) {
        float denorm_mask = as_type<float>(0x46800000u);
        uint d = as_type<uint>(as_type<float>(au) + denorm_mask) - 0x46800000u;
        return uchar(sign | d);
    }
    uint mant_odd = (au >> 20) & 1u;
    uint norm = (au + (((7u - 127u) << 23) + 0x7FFFFu) + mant_odd) >> 20;
    return uchar(sign | norm);
}

inline float __hari_fp8_e5m2_to_f32(uchar b) {
    uint s = (uint(b) & 0x80u) << 24;
    uint e = (uint(b) >> 2) & 0x1Fu;
    uint m = uint(b) & 0x3u;
    if (e == 0u) {
        if (m == 0u) return as_type<float>(s);
        float v = float(m) * (1.0f / 65536.0f);
        return s ? -v : v;
    }
    if (e == 31u) {
        return as_type<float>(s | 0x7F800000u | (m << 21));
    }
    return as_type<float>(s | ((e + 112u) << 23) | (m << 21));
}

inline uchar __hari_f32_to_fp8_e5m2(float x) {
    uint u = as_type<uint>(x);
    uint sign = (u >> 24) & 0x80u;
    uint au = u & 0x7FFFFFFFu;
    if (au > 0x7F800000u) return uchar(sign | 0x7Fu);
    if (au >= 0x47600000u) return uchar(sign | 0x7Bu);
    if (au < 0x38800000u) {
        float denorm_mask = as_type<float>(0x43000000u);
        uint d = as_type<uint>(as_type<float>(au) + denorm_mask) - 0x43000000u;
        return uchar(sign | d);
    }
    uint mant_odd = (au >> 21) & 1u;
    uint norm = (au + (((15u - 127u) << 23) + 0xFFFFFu) + mant_odd) >> 21;
    return uchar(sign | norm);
}

inline float __hari_e8m0_to_f32(uchar b) {
    return (b == 0u) ? 0.0f : as_type<float>(uint(b) << 23);
}

inline uchar __hari_mxfp8_scale_e8m0(float max_abs) {
    if (max_abs <= 0.0f) return uchar(0u);
    float s = max_abs * (1.0f / 448.0f);
    uint u = as_type<uint>(s) & 0x7FFFFFFFu;
    if (u <= 0x00400000u) return uchar(0u);
    if (u <= 0x00800000u) return uchar(1u);
    int e = int((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1 : 0);
    return uchar(clamp(e, 0, 254));
}

inline int __hari_swizzle_32_4_4(int row, int col_blk, int n_col_tiles) {
    int rb = row >> 7;
    int cb = col_blk >> 2;
    int r_in = row & 127;
    int c_in = col_blk & 3;
    return (rb * n_col_tiles + cb) * 512 + (r_in & 31) * 16 + (r_in >> 5) * 4 + c_in;
}
"""


def _roundup(x: int, multiple: int) -> int:
    return ((x + multiple - 1) // multiple) * multiple


def _to_f32_scalar_buf(scale: torch.Tensor | float, device: torch.device) -> torch.Tensor:
    if not isinstance(scale, torch.Tensor):
        return torch.tensor([float(scale)], device=device, dtype=torch.float32)
    return scale.to(device=device, dtype=torch.float32).reshape(1).contiguous()


# =============================================================================
# 1. Per-Tensor FP8 Quantize / Dequantize (Metal 3, Zero-Recompile)
# =============================================================================


@lru_cache(maxsize=32)
def compile_quantize_fp8_kernel(
    in_dtype: str = "bfloat16",
    fp8_fmt: str = "e4m3fn",
    *,
    threads: int = 256,
) -> MetalDynamicKernel:
    """Compile zero-recompile Metal 3 per-tensor FP8 quantizer (4 elems/thread)."""
    enc_fn = "__hari_f32_to_fp8_e4m3fn" if fp8_fmt == "e4m3fn" else "__hari_f32_to_fp8_e5m2"
    lp_max = 448.0 if fp8_fmt == "e4m3fn" else 57344.0

    @T.prim_func
    def quantize_fp8_per_tensor(
        X: T.Tensor((_VIRTUAL_ELEMS,), in_dtype),
        Scale: T.Tensor((1,), "float32"),
        Q: T.Tensor((_VIRTUAL_ELEMS,), "uint8"),
        meta: T.Tensor((4,), "int32"),
    ):
        with T.Kernel(65535, 65535, threads=threads) as (bx, by):
            tid = T.get_thread_binding()
            n = meta[0]
            gx = meta[1]
            blk = by * gx + bx
            base = (blk * threads + tid) * 4
            inv_s = T.cast(1.0, "float32") / Scale[0]
            inv_s_x = T.cast(T.cast(inv_s, in_dtype), "float32")
            for k in T.unroll(4):
                idx = base + k
                if idx < n:
                    v = T.cast(T.cast(T.cast(X[idx], "float32") * inv_s_x, in_dtype), "float32")
                    vc = T.clamp(v, T.cast(-lp_max, "float32"), T.cast(lp_max, "float32"))
                    Q[idx] = T.call_extern("uint8", enc_fn, vc)

    return MetalDynamicKernel.from_tilelang_prim_func(
        quantize_fp8_per_tensor,
        block_size=(threads, 1, 1),
        dtype=in_dtype,
        extra_macros=_FP8_HELPERS_MSL,
        metal4=False,
        pass_configs=_PASS_CONFIGS,
    )


@lru_cache(maxsize=32)
def compile_dequantize_fp8_kernel(
    out_dtype: str = "bfloat16",
    fp8_fmt: str = "e4m3fn",
    *,
    threads: int = 256,
) -> MetalDynamicKernel:
    """Compile zero-recompile Metal 3 per-tensor FP8 dequantizer (4 elems/thread)."""
    dec_fn = "__hari_fp8_e4m3fn_to_f32" if fp8_fmt == "e4m3fn" else "__hari_fp8_e5m2_to_f32"

    @T.prim_func
    def dequantize_fp8_per_tensor(
        Q: T.Tensor((_VIRTUAL_ELEMS,), "uint8"),
        Scale: T.Tensor((1,), "float32"),
        Y: T.Tensor((_VIRTUAL_ELEMS,), out_dtype),
        meta: T.Tensor((4,), "int32"),
    ):
        with T.Kernel(65535, 65535, threads=threads) as (bx, by):
            tid = T.get_thread_binding()
            n = meta[0]
            gx = meta[1]
            blk = by * gx + bx
            base = (blk * threads + tid) * 4
            sc = Scale[0]
            for k in T.unroll(4):
                idx = base + k
                if idx < n:
                    v = T.call_extern("float32", dec_fn, Q[idx])
                    Y[idx] = T.cast(v * sc, out_dtype)

    return MetalDynamicKernel.from_tilelang_prim_func(
        dequantize_fp8_per_tensor,
        block_size=(threads, 1, 1),
        dtype=out_dtype,
        extra_macros=_FP8_HELPERS_MSL,
        metal4=False,
        pass_configs=_PASS_CONFIGS,
    )


def quantize_per_tensor_fp8(
    x: torch.Tensor,
    scale: torch.Tensor | float,
    output_type: torch.dtype = torch.float8_e4m3fn,
) -> torch.Tensor:
    """Quantize a tensor to FP8 (``float8_e4m3fn`` or ``float8_e5m2``) with per-tensor scale."""
    if x.dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported input dtype: {x.dtype}")
    if output_type not in _FP8_TO_FMT:
        raise ValueError(f"Unsupported output_type: {output_type}. Expected float8_e4m3fn or float8_e5m2")

    x_c = x.contiguous()
    out_u8 = torch.empty(x_c.shape, device=x_c.device, dtype=torch.uint8)
    n = x_c.numel()
    if n == 0:
        return out_u8.view(output_type)

    sc = _to_f32_scalar_buf(scale, x_c.device)
    threads = 256
    total_blks = (n + threads * 4 - 1) // (threads * 4)
    gx = min(total_blks, 32768)
    gy = (total_blks + gx - 1) // gx
    meta = cached_int32_meta(n, gx, 0, 0)

    k = compile_quantize_fp8_kernel(_TORCH_TO_TL_DTYPE[x_c.dtype], _FP8_TO_FMT[output_type], threads=threads)
    k.launch(x_c, sc, out_u8, meta, grid=(gx, gy, 1))
    return out_u8.view(output_type)


def dequantize_per_tensor_fp8(
    x: torch.Tensor,
    scale: torch.Tensor | float,
    output_type: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize an FP8 (``float8_e4m3fn`` or ``float8_e5m2``) tensor with per-tensor scale."""
    if x.dtype not in _FP8_TO_FMT:
        raise ValueError(f"Unsupported FP8 input dtype: {x.dtype}")
    if output_type not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported output_type: {output_type}")

    q_u8 = x.contiguous().view(torch.uint8)
    out = torch.empty(x.shape, device=x.device, dtype=output_type)
    n = q_u8.numel()
    if n == 0:
        return out

    sc = _to_f32_scalar_buf(scale, x.device)
    threads = 256
    total_blks = (n + threads * 4 - 1) // (threads * 4)
    gx = min(total_blks, 32768)
    gy = (total_blks + gx - 1) // gx
    meta = cached_int32_meta(n, gx, 0, 0)

    k = compile_dequantize_fp8_kernel(_TORCH_TO_TL_DTYPE[output_type], _FP8_TO_FMT[x.dtype], threads=threads)
    k.launch(q_u8, sc, out, meta, grid=(gx, gy, 1))
    return out


# =============================================================================
# 2. MXFP8 (Block-32 E8M0 + SWIZZLE_32_4_4) Quantize / Dequantize (Metal 3)
# =============================================================================


@lru_cache(maxsize=16)
def compile_quantize_mxfp8_kernel(in_dtype: str = "bfloat16") -> MetalDynamicKernel:
    """Compile zero-recompile Metal 3 MXFP8 quantizer (1 warp = 1 block of 32 elems, 0 SMEM).

    meta (8 int32): ``[M_orig, K_orig, M_pad, K_pad, num_k_blks, n_col_tiles, 0, 0]``
    Grid: ``(ceildiv(num_k_blks, 4), M_pad, 1)``, block ``(128, 1, 1)``.
    """
    @T.prim_func
    def quantize_mxfp8_kernel(
        X: T.Tensor((_VIRTUAL_ELEMS,), in_dtype),
        Q: T.Tensor((_VIRTUAL_ELEMS,), "uint8"),
        Scales: T.Tensor((_VIRTUAL_ELEMS,), "uint8"),
        meta: T.Tensor((8,), "int32"),
    ):
        with T.Kernel(65535, 65535, threads=128) as (bx, by):
            tid = T.get_thread_binding()
            warp_id = tid // 32
            lane = tid % 32
            m_orig = meta[0]
            k_orig = meta[1]
            k_pad = meta[3]
            num_k_blks = meta[4]
            n_col_tiles = meta[5]

            blk = bx * 4 + warp_id
            if blk < num_k_blks:
                col = blk * 32 + lane
                in_bounds = (by < m_orig) and (col < k_orig)
                v_reg = T.alloc_local((1,), "float32")
                v_reg[0] = T.if_then_else(
                    in_bounds,
                    T.cast(X[by * k_orig + col], "float32"),
                    T.cast(0.0, "float32"),
                )
                abs_v = T.abs(v_reg[0])
                max_abs = T.call_extern("float32", "simd_max", abs_v)
                e8m0 = T.call_extern("uint8", "__hari_mxfp8_scale_e8m0", max_abs)
                sc_f32 = T.call_extern("float32", "__hari_e8m0_to_f32", e8m0)
                is_zero = max_abs <= T.cast(0.0, "float32")
                scaled = T.if_then_else(
                    is_zero,
                    T.cast(0.0, "float32"),
                    T.clamp(v_reg[0] / sc_f32, T.cast(-448.0, "float32"), T.cast(448.0, "float32")),
                )
                Q[by * k_pad + col] = T.call_extern("uint8", "__hari_f32_to_fp8_e4m3fn", scaled)
                if lane == 0:
                    sw_idx = T.call_extern("int32", "__hari_swizzle_32_4_4", by, blk, n_col_tiles)
                    Scales[sw_idx] = e8m0

    return MetalDynamicKernel.from_tilelang_prim_func(
        quantize_mxfp8_kernel,
        block_size=(128, 1, 1),
        dtype=in_dtype,
        extra_macros=_FP8_HELPERS_MSL,
        metal4=False,
        pass_configs=_PASS_CONFIGS,
    )


@lru_cache(maxsize=16)
def compile_dequantize_mxfp8_kernel(
    out_dtype: str = "bfloat16",
    fp8_fmt: str = "e4m3fn",
) -> MetalDynamicKernel:
    """Compile zero-recompile Metal 3 MXFP8 dequantizer (1 warp = 1 block of 32 elems, 0 SMEM).

    meta (8 int32): ``[M, K, num_k_blks, n_col_tiles, 0, 0, 0, 0]``
    Grid: ``(ceildiv(num_k_blks, 4), M, 1)``, block ``(128, 1, 1)``.
    """
    dec_fn = "__hari_fp8_e4m3fn_to_f32" if fp8_fmt == "e4m3fn" else "__hari_fp8_e5m2_to_f32"

    @T.prim_func
    def dequantize_mxfp8_kernel(
        Q: T.Tensor((_VIRTUAL_ELEMS,), "uint8"),
        Scales: T.Tensor((_VIRTUAL_ELEMS,), "uint8"),
        Y: T.Tensor((_VIRTUAL_ELEMS,), out_dtype),
        meta: T.Tensor((8,), "int32"),
    ):
        with T.Kernel(65535, 65535, threads=128) as (bx, by):
            tid = T.get_thread_binding()
            warp_id = tid // 32
            lane = tid % 32
            k_cols = meta[1]
            num_k_blks = meta[2]
            n_col_tiles = meta[3]

            blk = bx * 4 + warp_id
            if blk < num_k_blks:
                sw_idx = T.call_extern("int32", "__hari_swizzle_32_4_4", by, blk, n_col_tiles)
                sc_f32 = T.call_extern("float32", "__hari_e8m0_to_f32", Scales[sw_idx])
                col = blk * 32 + lane
                idx = by * k_cols + col
                v = T.call_extern("float32", dec_fn, Q[idx])
                Y[idx] = T.cast(v * sc_f32, out_dtype)

    return MetalDynamicKernel.from_tilelang_prim_func(
        dequantize_mxfp8_kernel,
        block_size=(128, 1, 1),
        dtype=out_dtype,
        extra_macros=_FP8_HELPERS_MSL,
        metal4=False,
        pass_configs=_PASS_CONFIGS,
    )


def quantize_mxfp8(
    x: torch.Tensor,
    pad_32x: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D tensor to MXFP8 (block-32 ``float8_e4m3fn`` + swizzled ``float8_e8m0fnu`` scales)."""
    if x.ndim != 2:
        raise ValueError(f"quantize_mxfp8 expects 2D tensor, got {tuple(x.shape)}")
    if x.dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported input dtype: {x.dtype}")

    m_orig, k_orig = x.shape
    if pad_32x:
        m_pad = _roundup(m_orig, 32)
        k_pad = _roundup(k_orig, 32)
    else:
        if k_orig % 32 != 0:
            raise ValueError(f"K={k_orig} must be divisible by 32 when pad_32x=False")
        m_pad, k_pad = m_orig, k_orig

    num_k_blks = k_pad // 32
    scale_rows = _roundup(m_pad, 128)
    scale_cols = _roundup(num_k_blks, 4)
    n_col_tiles = scale_cols // 4

    x_c = x.contiguous()
    q_u8 = torch.empty((m_pad, k_pad), device=x_c.device, dtype=torch.uint8)
    # Zero-initialized so padded swizzle regions beyond (m_pad, num_k_blks) match to_blocked()
    scales_u8 = torch.zeros((scale_rows, scale_cols), device=x_c.device, dtype=torch.uint8)

    if m_pad > 0 and k_pad > 0:
        gx = (num_k_blks + 3) // 4
        meta = cached_int32_meta(m_orig, k_orig, m_pad, k_pad, num_k_blks, n_col_tiles, 0, 0)
        k = compile_quantize_mxfp8_kernel(_TORCH_TO_TL_DTYPE[x_c.dtype])
        k.launch(x_c, q_u8, scales_u8, meta, grid=(gx, m_pad, 1))

    return q_u8.view(torch.float8_e4m3fn), scales_u8.view(torch.float8_e8m0fnu)


def dequantize_mxfp8(
    qx: torch.Tensor,
    block_scales: torch.Tensor,
    output_type: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a 2D MXFP8 tensor using swizzled E8M0 block scales."""
    if qx.ndim != 2:
        raise ValueError(f"dequantize_mxfp8 expects 2D tensor, got {tuple(qx.shape)}")
    if qx.dtype not in _FP8_TO_FMT:
        raise ValueError(f"Unsupported FP8 input dtype: {qx.dtype}")
    if output_type not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported output_type: {output_type}")

    m, k_cols = qx.shape
    if k_cols % 32 != 0:
        raise ValueError(f"K={k_cols} must be divisible by 32")

    q_u8 = qx.contiguous().view(torch.uint8)
    s_u8 = block_scales.contiguous().view(torch.uint8)
    out = torch.empty((m, k_cols), device=qx.device, dtype=output_type)
    if m == 0 or k_cols == 0:
        return out

    num_k_blks = k_cols // 32
    n_col_tiles = (_roundup(num_k_blks, 4)) // 4
    gx = (num_k_blks + 3) // 4
    meta = cached_int32_meta(m, k_cols, num_k_blks, n_col_tiles, 0, 0, 0, 0)
    k = compile_dequantize_mxfp8_kernel(_TORCH_TO_TL_DTYPE[output_type], _FP8_TO_FMT[qx.dtype])
    k.launch(q_u8, s_u8, out, meta, grid=(gx, m, 1))
    return out


# =============================================================================
# 3. Metal 4 MPP On-the-Fly SMEM-Dequant FP8 / MXFP8 GEMM + Auto-Dispatch
# =============================================================================


@lru_cache(maxsize=16)
def compile_mxfp8_mpp_gemm_kernel(
    out_dtype: str = "bfloat16",
    *,
    has_bias: bool = False,
    per_tensor: bool = False,
) -> MetalDynamicKernel:
    """Compile Metal 4 MPP on-the-fly SMEM-dequant GEMM for MXFP8 or per-tensor FP8.

    Tile: ``BM=64, BN=64, BK=64`` (4 warps / 128 threads, 16 KB threadgroup BF16).
    Computes ``C = (A @ B.T) [* alpha] [+ bias]`` with zero full-weight DRAM allocation.
    """
    c_type = {"bfloat16": "bfloat", "float16": "half", "float32": "float"}[out_dtype]
    k_name = (
        f"mpp_{'fp8' if per_tensor else 'mxfp8'}_gemm_{out_dtype}_{'b' if has_bias else 'nb'}"
    )
    bias_param = f"    const device {c_type}* Bias [[buffer(5)]],\n" if has_bias else ""
    meta_buf = 6 if has_bias else 5
    bias_add = " + (float)Bias[col]" if has_bias else ""

    if per_tensor:
        scale_a_load = "float sc_a = SA[0];"
        scale_b_load = "float sc_b = SB[0];"
        # Fold both per-tensor scales into the epilogue alpha so SMEM decode does zero extra muls!
        epilogue_scale = "float alpha = SA[0] * SB[0];"
        a_mul = ""
        b_mul = ""
        s_type = "float"
        k_tile_init = ""
    else:
        scale_a_load = ""
        scale_b_load = ""
        epilogue_scale = "float alpha = 1.0f;"
        a_mul = " * sca"
        b_mul = " * scb"
        s_type = "uchar"
        k_tile_init = "int n_k_tiles = (K / 32 + 3) / 4;"

    load_a_sc = (
        ""
        if per_tensor
        else "float sca = __hari_e8m0_to_f32(SA[__hari_swizzle_32_4_4(gra, kb, n_k_tiles)]);"
    )
    load_b_sc = (
        ""
        if per_tensor
        else "float scb = __hari_e8m0_to_f32(SB[__hari_swizzle_32_4_4(grb, kb, n_k_tiles)]);"
    )

    msl = f"""#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
{_FP8_HELPERS_MSL}
kernel void {k_name}(
    const device uchar* QA [[buffer(0)]],
    const device uchar* QB [[buffer(1)]],
    const device {s_type}* SA [[buffer(2)]],
    const device {s_type}* SB [[buffer(3)]],
    device {c_type}* C [[buffer(4)]],
{bias_param}    const device int* meta [[buffer({meta_buf})]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
    constexpr int BM = 64, BN = 64, BK = 64;
    int M = meta[0], N = meta[1], K = meta[2];
    int gx_dim = meta[3], gy_dim = meta[4];
    {k_tile_init}
    {scale_a_load}
    {scale_b_load}

    int group_m = 4;
    int flat = (int)tgid.y * gx_dim + (int)tgid.x;
    int num_in_grp = group_m * gx_dim;
    int grp_id = flat / num_in_grp;
    int first_m = grp_id * group_m;
    int grp_size_m = min(gy_dim - first_m, group_m);
    int in_grp = flat % num_in_grp;
    int bm = (first_m + (in_grp % grp_size_m)) * BM;
    int bn = (in_grp / grp_size_m) * BN;
    if (bm >= M || bn >= N) return;

    threadgroup bfloat A_smem[BM * BK];
    threadgroup bfloat B_smem[BN * BK];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(
        A_smem, extents<int32_t, BK, BM>()
    );
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(
        B_smem, extents<int32_t, BK, BN>()
    );

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }}

    // 128 threads: 16 rows x 8 cols (8 bytes/thread across BK=64) -> 4 passes for 64 rows
    int row_sub = (int)(tid >> 3);
    int col_grp = (int)(tid & 7);  // 0..7 -> k_loc = col_grp * 8 .. +7 (blk 0 for 0..3, blk 1 for 4..7)
    int kb_off = col_grp >> 2;

    for (int k0 = 0; k0 < K; k0 += BK) {{
        int kb = (k0 >> 5) + kb_off;
        int k_col = k0 + col_grp * 8;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {{
            int rl = p * 16 + row_sub;
            int gra = bm + rl;
            threadgroup bfloat* da = A_smem + rl * BK + col_grp * 8;
            if (gra < M) {{
                {load_a_sc}
                const device uchar* pa = QA + gra * K + k_col;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {{
                    int gk = k_col + j;
                    da[j] = (gk < K) ? (bfloat)(__hari_fp8_e4m3fn_to_f32(pa[j]){a_mul}) : (bfloat)0.0f;
                }}
            }} else {{
                #pragma unroll
                for (int j = 0; j < 8; ++j) da[j] = (bfloat)0.0f;
            }}

            int grb = bn + rl;
            threadgroup bfloat* db = B_smem + rl * BK + col_grp * 8;
            if (grb < N) {{
                {load_b_sc}
                const device uchar* pb = QB + grb * K + k_col;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {{
                    int gk = k_col + j;
                    db[j] = (gk < K) ? (bfloat)(__hari_fp8_e4m3fn_to_f32(pb[j]){b_mul}) : (bfloat)0.0f;
                }}
            }} else {{
                #pragma unroll
                for (int j = 0; j < 8; ++j) db[j] = (bfloat)0.0f;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    {epilogue_scale}
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) {{
            auto idx = cT.get_multidimensional_index(i);
            int col = bn + idx[0];
            int row = bm + idx[1];
            if (row < M && col < N) {{
                C[row * N + col] = ({c_type})(cT[i] * alpha{bias_add});
            }}
        }}
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl,
        kernel_name=k_name,
        block_size=(128, 1, 1),
        requires_metal4=True,
    )


def scaled_mm_fp8(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor | float,
    scale_b: torch.Tensor | float,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """Per-tensor FP8 scaled linear: ``(a @ b.T) * (scale_a * scale_b) + bias``."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"scaled_mm_fp8 expects 2D matrices, got {tuple(a.shape)} and {tuple(b.shape)}")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"Inner K mismatch: {a.shape[1]} vs {b.shape[1]}")
    if out_dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported out_dtype: {out_dtype}")

    m, k = a.shape
    n = b.shape[0]
    if m == 0 or n == 0:
        return torch.empty((m, n), device=a.device, dtype=out_dtype)

    use_fused = (
        has_metal4_support()
        and a.dtype == torch.float8_e4m3fn
        and b.dtype == torch.float8_e4m3fn
        and k % 8 == 0
        and (m <= 256 if fused is None else bool(fused))
    )
    if use_fused:
        qa_u8 = a.contiguous().view(torch.uint8)
        qb_u8 = b.contiguous().view(torch.uint8)
        sa = _to_f32_scalar_buf(scale_a, a.device)
        sb = _to_f32_scalar_buf(scale_b, a.device)
        out = torch.empty((m, n), device=a.device, dtype=out_dtype)
        gx, gy = (n + 63) // 64, (m + 63) // 64
        meta = cached_int32_meta(m, n, k, gx, gy, 0)
        kernel = compile_mxfp8_mpp_gemm_kernel(
            _TORCH_TO_TL_DTYPE[out_dtype], has_bias=(bias is not None), per_tensor=True
        )
        if bias is not None:
            kernel.launch(qa_u8, qb_u8, sa, sb, out, bias.to(device=a.device, dtype=out_dtype).contiguous(), meta, grid=(gx, gy, 1))
        else:
            kernel.launch(qa_u8, qb_u8, sa, sb, out, meta, grid=(gx, gy, 1))
        return out

    # Fast Metal 3 dequant + native MPS F.linear (45–50 TF on M5 Max, portable M1–M5)
    compute_dt = torch.bfloat16 if out_dtype == torch.bfloat16 else (torch.float16 if out_dtype == torch.float16 else torch.float32)
    a_dq = dequantize_per_tensor_fp8(a, scale_a, output_type=compute_dt)
    b_dq = dequantize_per_tensor_fp8(b, scale_b, output_type=compute_dt)
    bias_c = None if bias is None else bias.to(device=a.device, dtype=compute_dt)
    return F.linear(a_dq, b_dq, bias_c).to(out_dtype)


def scaled_mm_mxfp8(
    a: torch.Tensor,
    b: torch.Tensor,
    block_scale_a: torch.Tensor,
    block_scale_b: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """MXFP8 block-32 scaled linear: ``a @ b.T + bias`` with swizzled E8M0 scales."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"scaled_mm_mxfp8 expects 2D matrices, got {tuple(a.shape)} and {tuple(b.shape)}")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"Inner K mismatch: {a.shape[1]} vs {b.shape[1]}")
    target_dtype = torch.bfloat16 if out_dtype is None else out_dtype
    if target_dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported out_dtype: {target_dtype}")

    m, k = a.shape
    n = b.shape[0]
    if m == 0 or n == 0:
        return torch.empty((m, n), device=a.device, dtype=target_dtype)

    use_fused = (
        has_metal4_support()
        and a.dtype == torch.float8_e4m3fn
        and b.dtype == torch.float8_e4m3fn
        and k % 32 == 0
        and (m <= 256 if fused is None else bool(fused))
    )
    if use_fused:
        qa_u8 = a.contiguous().view(torch.uint8)
        qb_u8 = b.contiguous().view(torch.uint8)
        sa_u8 = block_scale_a.contiguous().view(torch.uint8)
        sb_u8 = block_scale_b.contiguous().view(torch.uint8)
        out = torch.empty((m, n), device=a.device, dtype=target_dtype)
        gx, gy = (n + 63) // 64, (m + 63) // 64
        meta = cached_int32_meta(m, n, k, gx, gy, 0)
        kernel = compile_mxfp8_mpp_gemm_kernel(
            _TORCH_TO_TL_DTYPE[target_dtype], has_bias=(bias is not None), per_tensor=False
        )
        if bias is not None:
            kernel.launch(qa_u8, qb_u8, sa_u8, sb_u8, out, bias.to(device=a.device, dtype=target_dtype).contiguous(), meta, grid=(gx, gy, 1))
        else:
            kernel.launch(qa_u8, qb_u8, sa_u8, sb_u8, out, meta, grid=(gx, gy, 1))
        return out

    compute_dt = torch.bfloat16 if target_dtype == torch.bfloat16 else (torch.float16 if target_dtype == torch.float16 else torch.float32)
    a_dq = dequantize_mxfp8(a, block_scale_a, output_type=compute_dt)
    b_dq = dequantize_mxfp8(b, block_scale_b, output_type=compute_dt)
    bias_c = None if bias is None else bias.to(device=a.device, dtype=compute_dt)
    return F.linear(a_dq, b_dq, bias_c).to(target_dtype)


__all__ = [
    "compile_quantize_fp8_kernel",
    "compile_dequantize_fp8_kernel",
    "compile_quantize_mxfp8_kernel",
    "compile_dequantize_mxfp8_kernel",
    "compile_mxfp8_mpp_gemm_kernel",
    "quantize_per_tensor_fp8",
    "dequantize_per_tensor_fp8",
    "quantize_mxfp8",
    "dequantize_mxfp8",
    "scaled_mm_fp8",
    "scaled_mm_mxfp8",
]
