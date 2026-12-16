"""NVFP4 (block-16 E2M1 + swizzled FP8 E4M3 scales) quantization, dequantization & scaled matmul.

Matches ``comfy_kitchen`` NVFP4 layout contracts:
- Packed ``uint8`` data of shape ``(M, K // 2)`` (2 FP4 E2M1 nibbles per byte, ``hi_first=True``
  packs even elements into the high nibble; ``hi_first=False`` packs even into the low nibble).
- Per-16-element ``float8_e4m3fn`` block scales stored directly in cuBLAS ``SWIZZLE_32_4_4``
  layout ``(roundup(M, 128), roundup(K // 16, 4))``.
- Single-pass **Metal 3** (M1–M5, 0-SMEM, 0-barrier) quantize & dequantize kernels using
  half-warp butterfly ``simd_shuffle_xor`` reductions and exact RTNE FP4 encoding.
- ``scaled_mm_nvfp4`` auto-dispatches between on-the-fly SMEM-dequant Metal 4 MPP GEMM
  (zero full-weight temp RAM, fast at small/medium M) and Metal 3 dequant + ``F.linear``
  (maximum TFLOPS at large M and portable across M1–M5).
"""

from functools import lru_cache

import torch
import torch.nn.functional as F
import tilelang.language as T

from hari.runtime import (
    MetalDynamicKernel,
    cached_float32_meta,
    cached_int32_meta,
    has_metal4_support,
)

from .fp8 import _FP8_HELPERS_MSL, _roundup, _to_f32_scalar_buf

_VIRTUAL_ELEMS = 1 << 30
_PASS_CONFIGS = {"tl.disable_safe_memory_legalize": True}

_TORCH_TO_TL_DTYPE = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}

_NVFP4_HELPERS_MSL = (
    _FP8_HELPERS_MSL
    + r"""
constant float __hari_e2m1_lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float __hari_fp4_e2m1_to_f32(uint code) {
    return __hari_e2m1_lut[code & 15u];
}

inline uint __hari_f32_to_fp4_e2m1(float x) {
    uint u = as_type<uint>(x);
    uint sign = (u >> 28) & 8u;
    float ax = fabs(x);
    uint code;
    if (ax <= 0.25f)      code = 0u;
    else if (ax < 0.75f)  code = 1u;
    else if (ax <= 1.25f) code = 2u;
    else if (ax < 1.75f)  code = 3u;
    else if (ax <= 2.5f)  code = 4u;
    else if (ax < 3.5f)   code = 5u;
    else if (ax <= 5.0f)  code = 6u;
    else                  code = 7u;
    return sign | code;
}

inline float __hari_halfwarp_max16(float v) {
    v = fmax(v, simd_shuffle_xor(v, ushort(8)));
    v = fmax(v, simd_shuffle_xor(v, ushort(4)));
    v = fmax(v, simd_shuffle_xor(v, ushort(2)));
    v = fmax(v, simd_shuffle_xor(v, ushort(1)));
    return v;
}

inline uchar __hari_pack_nibble_pair(uint my_nib, int hi_first) {
    uint next_nib = simd_shuffle_down(my_nib, ushort(1));
    return hi_first ? uchar((my_nib << 4) | (next_nib & 15u))
                    : uchar(((next_nib & 15u) << 4) | (my_nib & 15u));
}

inline float __hari_nvfp4_decode_lo(uchar pk) {
    return __hari_e2m1_lut[pk & 15u];
}

inline float __hari_nvfp4_decode_hi(uchar pk) {
    return __hari_e2m1_lut[pk >> 4];
}
"""
)


# =============================================================================
# 1. NVFP4 Single-Pass Quantize & Dequantize (Metal 3, Zero-Recompile, 0-SMEM)
# =============================================================================


@lru_cache(maxsize=32)
def compile_quantize_nvfp4_kernel(
    in_dtype: str = "bfloat16",
    *,
    hi_first: bool = True,
) -> MetalDynamicKernel:
    """Compile zero-recompile Metal 3 NVFP4 quantizer (1 half-warp = 1 block of 16 elems).

    Each threadgroup has 4 warps = 8 half-warps = 8 blocks of 16 elements (128 elements/TG).
    meta (8 int32): ``[M_orig, K_orig, M_pad, K_pad, num_k_blks, n_col_tiles, 0, 0]``
    Grid: ``(ceildiv(num_k_blks, 8), M_pad, 1)``, block ``(128, 1, 1)``.
    """
    hi_flag = 1 if hi_first else 0

    @T.prim_func
    def quantize_nvfp4_kernel(
        X: T.Tensor((_VIRTUAL_ELEMS,), in_dtype),
        TensorScale: T.Tensor((1,), "float32"),
        Q: T.Tensor((_VIRTUAL_ELEMS,), "uint8"),
        Scales: T.Tensor((_VIRTUAL_ELEMS,), "uint8"),
        meta: T.Tensor((8,), "int32"),
    ):
        with T.Kernel(65535, 65535, threads=128) as (bx, by):
            tid = T.get_thread_binding()
            hw_id = tid // 16
            hw_lane = tid % 16

            m_orig = meta[0]
            k_orig = meta[1]
            k_pad = meta[3]
            num_k_blks = meta[4]
            n_col_tiles = meta[5]

            blk = bx * 8 + hw_id
            if blk < num_k_blks:
                col = blk * 16 + hw_lane
                in_bounds = (by < m_orig) and (col < k_orig)
                v_reg = T.alloc_local((1,), "float32")
                v_reg[0] = T.if_then_else(
                    in_bounds,
                    T.cast(X[by * k_orig + col], "float32"),
                    T.cast(0.0, "float32"),
                )
                max_abs = T.call_extern("float32", "__hari_halfwarp_max16", T.abs(v_reg[0]))
                ts = TensorScale[0]
                blk_sc = max_abs / T.cast(6.0, "float32")
                sc_scaled = T.min(blk_sc / ts, T.cast(448.0, "float32"))
                sc_fp8 = T.call_extern("uint8", "__hari_f32_to_fp8_e4m3fn", sc_scaled)
                sc_fp32 = T.call_extern("float32", "__hari_fp8_e4m3fn_to_f32", sc_fp8)
                total_sc = ts * sc_fp32
                val = T.if_then_else(
                    total_sc == T.cast(0.0, "float32"),
                    T.cast(0.0, "float32"),
                    T.clamp(v_reg[0] / total_sc, T.cast(-6.0, "float32"), T.cast(6.0, "float32")),
                )
                nib = T.call_extern("uint32", "__hari_f32_to_fp4_e2m1", val)
                packed = T.call_extern("uint8", "__hari_pack_nibble_pair", nib, hi_flag)
                if (hw_lane % 2) == 0:
                    Q[by * (k_pad // 2) + (col // 2)] = packed
                if hw_lane == 0:
                    sw_idx = T.call_extern("int32", "__hari_swizzle_32_4_4", by, blk, n_col_tiles)
                    Scales[sw_idx] = sc_fp8

    return MetalDynamicKernel.from_tilelang_prim_func(
        quantize_nvfp4_kernel,
        block_size=(128, 1, 1),
        dtype=in_dtype,
        extra_macros=_NVFP4_HELPERS_MSL,
        metal4=False,
        pass_configs=_PASS_CONFIGS,
    )


@lru_cache(maxsize=32)
def compile_dequantize_nvfp4_kernel(
    out_dtype: str = "bfloat16",
    *,
    hi_first: bool = True,
) -> MetalDynamicKernel:
    """Compile zero-recompile Metal 3 NVFP4 dequantizer (8 threads = 1 block of 16 elems).

    Each thread reads 1 packed byte (2 E2M1 elements) and writes 2 contiguous output elements.
    meta (8 int32): ``[M, K_packed, num_k_blks, n_col_tiles, 0, 0, 0, 0]``
    Grid: ``(ceildiv(K_packed, 256), M, 1)``, block ``(256, 1, 1)``.
    """
    first_fn = "__hari_nvfp4_decode_hi" if hi_first else "__hari_nvfp4_decode_lo"
    second_fn = "__hari_nvfp4_decode_lo" if hi_first else "__hari_nvfp4_decode_hi"

    @T.prim_func
    def dequantize_nvfp4_kernel(
        Q: T.Tensor((_VIRTUAL_ELEMS,), "uint8"),
        TensorScale: T.Tensor((1,), "float32"),
        Scales: T.Tensor((_VIRTUAL_ELEMS,), "uint8"),
        Y: T.Tensor((_VIRTUAL_ELEMS,), out_dtype),
        meta: T.Tensor((8,), "int32"),
    ):
        with T.Kernel(65535, 65535, threads=256) as (bx, by):
            tid = T.get_thread_binding()
            k_packed = meta[1]
            n_col_tiles = meta[3]
            pcol = bx * 256 + tid
            if pcol < k_packed:
                blk = pcol // 8
                sw_idx = T.call_extern("int32", "__hari_swizzle_32_4_4", by, blk, n_col_tiles)
                tot_sc = TensorScale[0] * T.call_extern("float32", "__hari_fp8_e4m3fn_to_f32", Scales[sw_idx])
                pk = Q[by * k_packed + pcol]
                v0 = T.call_extern("float32", first_fn, pk)
                v1 = T.call_extern("float32", second_fn, pk)
                out_base = by * (k_packed * 2) + pcol * 2
                Y[out_base] = T.cast(v0 * tot_sc, out_dtype)
                Y[out_base + 1] = T.cast(v1 * tot_sc, out_dtype)

    return MetalDynamicKernel.from_tilelang_prim_func(
        dequantize_nvfp4_kernel,
        block_size=(256, 1, 1),
        dtype=out_dtype,
        extra_macros=_NVFP4_HELPERS_MSL,
        metal4=False,
        pass_configs=_PASS_CONFIGS,
    )


def quantize_nvfp4(
    x: torch.Tensor,
    per_tensor_scale: torch.Tensor | float,
    epsilon: float = 0.0,
    pad_16x: bool = False,
    hi_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D tensor to NVFP4 (block-16 E2M1 packed uint8 + swizzled FP8 E4M3 scales)."""
    if x.ndim != 2:
        raise ValueError(f"quantize_nvfp4 expects 2D tensor, got {tuple(x.shape)}")
    if x.dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported input dtype: {x.dtype}")

    m_orig, k_orig = x.shape
    if pad_16x:
        m_pad = _roundup(m_orig, 16)
        k_pad = _roundup(k_orig, 16)
    else:
        if k_orig % 16 != 0:
            raise ValueError(f"K={k_orig} must be divisible by 16 when pad_16x=False")
        m_pad, k_pad = m_orig, k_orig

    num_k_blks = k_pad // 16
    scale_rows = _roundup(m_pad, 128)
    scale_cols = _roundup(num_k_blks, 4)
    n_col_tiles = scale_cols // 4

    x_c = x.contiguous()
    ts = _to_f32_scalar_buf(per_tensor_scale, x_c.device)
    q_u8 = torch.empty((m_pad, k_pad // 2), device=x_c.device, dtype=torch.uint8)
    scales_u8 = torch.zeros((scale_rows, scale_cols), device=x_c.device, dtype=torch.uint8)

    if m_pad > 0 and k_pad > 0:
        gx = (num_k_blks + 7) // 8
        meta = cached_int32_meta(m_orig, k_orig, m_pad, k_pad, num_k_blks, n_col_tiles, 0, 0)
        k = compile_quantize_nvfp4_kernel(_TORCH_TO_TL_DTYPE[x_c.dtype], hi_first=bool(hi_first))
        k.launch(x_c, ts, q_u8, scales_u8, meta, grid=(gx, m_pad, 1))

    return q_u8, scales_u8.view(torch.float8_e4m3fn)


def dequantize_nvfp4(
    qx: torch.Tensor,
    per_tensor_scale: torch.Tensor | float,
    block_scales: torch.Tensor,
    output_type: torch.dtype = torch.bfloat16,
    hi_first: bool = True,
) -> torch.Tensor:
    """Dequantize packed NVFP4 tensor ``(M, K // 2)`` using swizzled FP8 block scales."""
    if qx.ndim != 2 or qx.dtype != torch.uint8:
        raise ValueError(f"dequantize_nvfp4 expects 2D uint8 tensor, got {tuple(qx.shape)} {qx.dtype}")
    if output_type not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported output_type: {output_type}")

    m, k_packed = qx.shape
    if (k_packed * 2) % 16 != 0:
        raise ValueError(f"Unpacked K={k_packed * 2} must be divisible by 16")

    q_c = qx.contiguous()
    s_u8 = block_scales.contiguous().view(torch.uint8)
    ts = _to_f32_scalar_buf(per_tensor_scale, qx.device)
    out = torch.empty((m, k_packed * 2), device=qx.device, dtype=output_type)
    if m == 0 or k_packed == 0:
        return out

    num_k_blks = (k_packed * 2) // 16
    n_col_tiles = _roundup(num_k_blks, 4) // 4
    gx = (k_packed + 255) // 256
    meta = cached_int32_meta(m, k_packed, num_k_blks, n_col_tiles, 0, 0, 0, 0)
    k = compile_dequantize_nvfp4_kernel(_TORCH_TO_TL_DTYPE[output_type], hi_first=bool(hi_first))
    k.launch(q_c, ts, s_u8, out, meta, grid=(gx, m, 1))
    return out


# =============================================================================
# 2. Metal 4 MPP On-the-Fly SMEM-Dequant NVFP4 GEMM + Auto-Dispatch
# =============================================================================


@lru_cache(maxsize=16)
def compile_nvfp4_mpp_gemm_kernel(
    out_dtype: str = "bfloat16",
    *,
    has_bias: bool = False,
    hi_first: bool = True,
) -> MetalDynamicKernel:
    """Compile Metal 4 MPP on-the-fly SMEM-dequant NVFP4 GEMM (zero temp weight RAM)."""
    c_type = {"bfloat16": "bfloat", "float16": "half", "float32": "float"}[out_dtype]
    k_name = f"mpp_nvfp4_gemm_{out_dtype}_{'b' if has_bias else 'nb'}_{'hi' if hi_first else 'lo'}"
    bias_param = f"    const device {c_type}* Bias [[buffer(6)]],\n" if has_bias else ""
    meta_buf = 7 if has_bias else 6
    bias_add = " + (float)Bias[col]" if has_bias else ""
    d0 = "pk >> 4" if hi_first else "pk & 15u"
    d1 = "pk & 15u" if hi_first else "pk >> 4"

    msl = f"""#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
{_NVFP4_HELPERS_MSL}
kernel void {k_name}(
    const device uchar* QA [[buffer(0)]],
    const device uchar* QB [[buffer(1)]],
    const device uchar* SA [[buffer(2)]],
    const device uchar* SB [[buffer(3)]],
    const device float* Alpha [[buffer(4)]],
    device {c_type}* C [[buffer(5)]],
{bias_param}    const device int* meta [[buffer({meta_buf})]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
    constexpr int BM = 64, BN = 64, BK = 64;
    int M = meta[0], N = meta[1], K = meta[2];
    int gx_dim = meta[3], gy_dim = meta[4];
    int k_half = K >> 1;
    int n_k_tiles = (K / 16 + 3) / 4;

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

    // 128 threads: 16 rows x 8 groups of 4 packed bytes (8 elems/thread) -> 4 passes for 64 rows
    int row_sub = (int)(tid >> 3);
    int col_grp = (int)(tid & 7);
    int kb_off = col_grp >> 1;

    for (int k0 = 0; k0 < K; k0 += BK) {{
        int kb = (k0 >> 4) + kb_off;
        int byte_k = (k0 >> 1) + col_grp * 4;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {{
            int rl = p * 16 + row_sub;
            int gra = bm + rl;
            threadgroup bfloat* da = A_smem + rl * BK + col_grp * 8;
            if (gra < M) {{
                float sca = (byte_k < k_half)
                    ? __hari_fp8_e4m3fn_to_f32(SA[__hari_swizzle_32_4_4(gra, kb, n_k_tiles)])
                    : 0.0f;
                const device uchar* pa = QA + gra * k_half + byte_k;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {{
                    if (byte_k + j < k_half) {{
                        uchar pk = pa[j];
                        da[j * 2]     = (bfloat)(__hari_e2m1_lut[{d0}] * sca);
                        da[j * 2 + 1] = (bfloat)(__hari_e2m1_lut[{d1}] * sca);
                    }} else {{
                        da[j * 2]     = (bfloat)0.0f;
                        da[j * 2 + 1] = (bfloat)0.0f;
                    }}
                }}
            }} else {{
                #pragma unroll
                for (int j = 0; j < 8; ++j) da[j] = (bfloat)0.0f;
            }}

            int grb = bn + rl;
            threadgroup bfloat* db = B_smem + rl * BK + col_grp * 8;
            if (grb < N) {{
                float scb = (byte_k < k_half)
                    ? __hari_fp8_e4m3fn_to_f32(SB[__hari_swizzle_32_4_4(grb, kb, n_k_tiles)])
                    : 0.0f;
                const device uchar* pb = QB + grb * k_half + byte_k;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {{
                    if (byte_k + j < k_half) {{
                        uchar pk = pb[j];
                        db[j * 2]     = (bfloat)(__hari_e2m1_lut[{d0}] * scb);
                        db[j * 2 + 1] = (bfloat)(__hari_e2m1_lut[{d1}] * scb);
                    }} else {{
                        db[j * 2]     = (bfloat)0.0f;
                        db[j * 2 + 1] = (bfloat)0.0f;
                    }}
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

    float a_sc = Alpha[0];
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) {{
            auto idx = cT.get_multidimensional_index(i);
            int col = bn + idx[0];
            int row = bm + idx[1];
            if (row < M && col < N) {{
                C[row * N + col] = ({c_type})(cT[i] * a_sc{bias_add});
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


def scaled_mm_nvfp4(
    a: torch.Tensor,
    b: torch.Tensor,
    tensor_scale_a: torch.Tensor | float,
    tensor_scale_b: torch.Tensor | float,
    block_scale_a: torch.Tensor,
    block_scale_b: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    alpha: torch.Tensor | float | None = None,
    *,
    hi_first: bool = True,
    fused: bool | None = None,
) -> torch.Tensor:
    """NVFP4 block-16 scaled linear: ``(a @ b.T) * alpha + bias``."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"scaled_mm_nvfp4 expects 2D matrices, got {tuple(a.shape)} and {tuple(b.shape)}")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"Inner packed K mismatch: {a.shape[1]} vs {b.shape[1]}")

    target_dtype = torch.bfloat16 if out_dtype is None else out_dtype
    if target_dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported out_dtype: {target_dtype}")

    m, k_half = a.shape
    n = b.shape[0]
    k = k_half * 2
    if m == 0 or n == 0:
        return torch.empty((m, n), device=a.device, dtype=target_dtype)

    tsa = _to_f32_scalar_buf(tensor_scale_a, a.device)
    tsb = _to_f32_scalar_buf(tensor_scale_b, a.device)
    alpha_buf = (tsa * tsb) if alpha is None else _to_f32_scalar_buf(alpha, a.device)

    use_fused = (
        has_metal4_support()
        and k % 16 == 0
        and (m <= 256 if fused is None else bool(fused))
    )
    if use_fused:
        qa_c = a.contiguous()
        qb_c = b.contiguous()
        sa_u8 = block_scale_a.contiguous().view(torch.uint8)
        sb_u8 = block_scale_b.contiguous().view(torch.uint8)
        out = torch.empty((m, n), device=a.device, dtype=target_dtype)
        gx, gy = (n + 63) // 64, (m + 63) // 64
        meta = cached_int32_meta(m, n, k, gx, gy, 0)
        kernel = compile_nvfp4_mpp_gemm_kernel(
            _TORCH_TO_TL_DTYPE[target_dtype], has_bias=(bias is not None), hi_first=bool(hi_first)
        )
        if bias is not None:
            kernel.launch(
                qa_c, qb_c, sa_u8, sb_u8, alpha_buf, out,
                bias.to(device=a.device, dtype=target_dtype).contiguous(), meta,
                grid=(gx, gy, 1),
            )
        else:
            kernel.launch(qa_c, qb_c, sa_u8, sb_u8, alpha_buf, out, meta, grid=(gx, gy, 1))
        return out

    # Fast Metal 3 dequant + native MPS F.linear (highest TFLOPS at large M, M1–M5 portable)
    compute_dt = torch.bfloat16 if target_dtype == torch.bfloat16 else (torch.float16 if target_dtype == torch.float16 else torch.float32)
    if alpha is not None:
        a_scale = alpha_buf
        b_scale = cached_float32_meta(1.0)
    else:
        a_scale = tsa
        b_scale = tsb
    a_dq = dequantize_nvfp4(a, a_scale, block_scale_a, output_type=compute_dt, hi_first=hi_first)
    b_dq = dequantize_nvfp4(b, b_scale, block_scale_b, output_type=compute_dt, hi_first=hi_first)
    bias_c = None if bias is None else bias.to(device=a.device, dtype=compute_dt)
    return F.linear(a_dq, b_dq, bias_c).to(target_dtype)


__all__ = [
    "compile_quantize_nvfp4_kernel",
    "compile_dequantize_nvfp4_kernel",
    "compile_nvfp4_mpp_gemm_kernel",
    "quantize_nvfp4",
    "dequantize_nvfp4",
    "scaled_mm_nvfp4",
]
