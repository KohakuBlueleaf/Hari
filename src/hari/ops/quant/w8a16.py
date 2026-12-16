"""Groupwise INT8 quantization and Metal 3 GEMV / Metal 4 MPP native W8A16 linear operators.

Combines:
- **Metal 3 (M1–M5, zero-recompile)** 0-SMEM warp-butterfly groupwise INT8 quantizer
  (``quantize_int8_groupwise``), vectorized ``uint4`` (16 int8/thread) groupwise dequantizer
  (``dequantize_int8_groupwise``), and vectorized ``uint4`` SIMD-group W8A16 GEMV for small-M
  decode (``M <= 4`` on M5+, ``M <= 8`` on M1–M4).
- **Metal 4 MPP (M5+)** native ``bfloat/half x int8_t -> float`` cooperative-tensor linear
  (per-tensor, per-channel, and groupwise ``32/64/128``) with zero activation quantization error,
  2x weight compression, zero temporary weight RAM, and fused bias + residual epilogue.
- Automatic large-M prefill dispatch to fast Metal 3 dequant + ``F.linear`` when ``fused=None/False``.
"""

from functools import lru_cache

import torch
import torch.nn.functional as F

from hari.runtime import (
    MetalDynamicKernel,
    cached_int32_meta,
    has_metal4_support,
)

from .int4 import _pow2_shift, _resolve_residual
from .int8 import dequantize_int8_simple, quantize_int8_rowwise

_TORCH_TO_STR = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


# =============================================================================
# 1. Metal 3 Groupwise INT8 Quantize & Dequantize (M1-M5, Zero-Recompile)
# =============================================================================


@lru_cache(maxsize=32)
def compile_quantize_int8_groupwise_kernel(
    in_dtype: str = "bfloat16",
    group_size: int = 128,
) -> MetalDynamicKernel:
    """Zero-recompile Metal 3 0-SMEM warp-butterfly groupwise INT8 quantizer.

    Each SIMD-group (32 lanes) processes one group of ``group_size`` elements
    (``group_size`` multiple of 32, up to 256). 4 warps = 4 groups per threadgroup.

    meta (4 int32): ``[rows, K, n_groups, gx]``
    """
    if group_size < 32 or group_size % 32 != 0:
        raise ValueError(f"group_size must be a positive multiple of 32, got {group_size}")
    c_in = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[in_dtype]
    epl = group_size // 32
    k_name = f"hari_quant_int8_{in_dtype}_g{group_size}"

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_in}* X [[buffer(0)]],
    device int8_t* Q [[buffer(1)]],
    device float* Scales [[buffer(2)]],
    const device int* meta [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int rows = meta[0];
    int K = meta[1];
    int n_groups = meta[2];
    int gx = meta[3];
    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;
    int flat_g = ((int)tgid.y * gx + (int)tgid.x) * 4 + warp_id;
    if (flat_g >= rows * n_groups) return;

    int row = flat_g / n_groups;
    int g = flat_g - row * n_groups;
    int base = g * {group_size} + (int)lane * {epl};
    const device {c_in}* x_ptr = X + (size_t)row * K + base;

    float vals[{epl}];
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) {{
        vals[i] = float(x_ptr[i]);
        local_max = max(local_max, fabs(vals[i]));
    }}
    float amax = simd_max(local_max);
    float sc = max(amax / 127.0f, 1e-30f);
    if (lane == 0u) Scales[(size_t)row * n_groups + g] = sc;

    float inv_sc = 1.0f / sc;
    device int8_t* q_ptr = Q + (size_t)row * K + base;
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) {{
        q_ptr[i] = int8_t(clamp(int(rint(vals[i] * inv_sc)), -128, 127));
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=16)
def compile_dequantize_int8_groupwise_kernel(
    out_dtype: str = "bfloat16",
    vectorized: bool = True,
) -> MetalDynamicKernel:
    """Zero-recompile Metal 3 groupwise INT8 dequantizer (16 elements/thread when vectorized).

    meta (6 int32): ``[rows, K, gs, n_groups, gs_shift, gx]``
    """
    c_out = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[out_dtype]
    k_name = f"hari_dequant_int8_grp_{out_dtype}_{'vec16' if vectorized else 'elem'}"

    if vectorized:
        body = f"""
    int chunks_per_row = K >> 4;
    int total_chunks = rows * chunks_per_row;
    int idx = ((int)tgid.y * gx + (int)tgid.x) * 256 + (int)tid;
    if (idx >= total_chunks) return;

    int row = idx / chunks_per_row;
    int c = idx - row * chunks_per_row;
    int k = c << 4;
    int g = (n_groups == 1) ? 0 : ((gs_shift >= 0) ? (k >> gs_shift) : (k / gs));
    float sc = Scales[(size_t)row * n_groups + g];

    const device char4* q4 = reinterpret_cast<const device char4*>(Q + (size_t)row * K + k);
    device {c_out}* dst = Out + (size_t)row * K + k;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {{
        char4 v = q4[j];
        dst[j * 4 + 0] = {c_out}(float(v.x) * sc);
        dst[j * 4 + 1] = {c_out}(float(v.y) * sc);
        dst[j * 4 + 2] = {c_out}(float(v.z) * sc);
        dst[j * 4 + 3] = {c_out}(float(v.w) * sc);
    }}
"""
    else:
        body = f"""
    int total = rows * K;
    int idx = ((int)tgid.y * gx + (int)tgid.x) * 256 + (int)tid;
    if (idx >= total) return;
    int row = idx / K;
    int k = idx - row * K;
    int g = (n_groups == 1) ? 0 : ((gs_shift >= 0) ? (k >> gs_shift) : (k / gs));
    float sc = Scales[(size_t)row * n_groups + g];
    Out[idx] = {c_out}(float(Q[idx]) * sc);
"""

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device int8_t* Q [[buffer(0)]],
    const device float* Scales [[buffer(1)]],
    device {c_out}* Out [[buffer(2)]],
    const device int* meta [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int rows = meta[0];
    int K = meta[1];
    int gs = meta[2];
    int n_groups = meta[3];
    int gs_shift = meta[4];
    int gx = meta[5];
{body}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


# =============================================================================
# 2. Metal 3 Vectorized SIMD-Group W8A16 GEMV (M1-M5 Decode, M <= 8)
# =============================================================================


@lru_cache(maxsize=64)
def compile_w8a16_gemv_kernel(
    in_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
    m_batch: int = 1,
    per_tensor_w: bool = False,
    has_bias: bool = False,
    has_residual: bool = False,
    per_channel_res: bool = False,
) -> MetalDynamicKernel:
    """Zero-recompile Metal 3 vectorized ``char4 x 4`` SIMD-group W8A16 GEMV (M1–M5).

    Each threadgroup has 4 warps (128 threads), computing 4 output channels ``n``.
    Each lane loads 16 ``int8`` weights per K-step (512 K elements per warp step),
    requiring ``K % 16 == 0`` and ``group_size % 16 == 0`` (or scalar/per-channel scale).

    meta (6 int32): ``[M, N, K, gs, n_groups, gs_shift]``
    """
    c_in = {"float16": "half", "bfloat16": "bfloat"}[in_dtype]
    c_out = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[out_dtype]
    flags = (
        f"m{m_batch}_{'scw' if per_tensor_w else 'pcw'}_"
        f"{'b' if has_bias else 'nb'}_"
        f"{'res' if has_residual else 'nres'}_"
        f"{'pcr' if per_channel_res else 'scr'}"
    )
    k_name = f"hari_gemv_w8a16_{in_dtype}_{out_dtype}_{flags}"

    buf_idx = 4
    extra_params = []
    if has_bias:
        extra_params.append(f"    const device {c_out}* Bias [[buffer({buf_idx})]],")
        buf_idx += 1
    if has_residual:
        extra_params.append(f"    const device {c_out}* Res [[buffer({buf_idx})]],")
        buf_idx += 1
        extra_params.append(f"    const device {c_out}* ResSc [[buffer({buf_idx})]],")
        buf_idx += 1
    extra_params.append(f"    const device int* meta [[buffer({buf_idx})]],")
    extra_str = "\n".join(extra_params)

    scale_stmt = (
        "float sc = Scales[0];"
        if per_tensor_w
        else "int g = (n_groups == 1) ? 0 : ((gs_shift >= 0) ? (k >> gs_shift) : (k / gs));\n        float sc = s_row[g];"
    )
    s_row_decl = "" if per_tensor_w else "const device float* s_row = Scales + (size_t)n * n_groups;"

    bias_stmt = f"val = float({c_out}(val)) + float(Bias[n]);" if has_bias else ""
    if has_residual:
        rsc_expr = "float(ResSc[n])" if per_channel_res else "float(ResSc[0])"
        store_stmt = (
            f"{c_out} y_lin = {c_out}(val);\n"
            f"                C[(size_t)m * N + n] = {c_out}(float(Res[(size_t)m * N + n]) + {rsc_expr} * float(y_lin));"
        )
    else:
        store_stmt = f"C[(size_t)m * N + n] = {c_out}(val);"

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_in}* A [[buffer(0)]],
    const device int8_t* W [[buffer(1)]],
    const device float* Scales [[buffer(2)]],
    device {c_out}* C [[buffer(3)]],
{extra_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int M = meta[0];
    int N = meta[1];
    int K = meta[2];
    int gs = meta[3];
    int n_groups = meta[4];
    int gs_shift = meta[5];

    uint warp_id = tid >> 5;
    uint lane = tid & 31u;
    int n = (int)(tgid.x * 4u + warp_id);
    if (n >= N) return;

    float acc[{m_batch}];
    #pragma unroll
    for (int m = 0; m < {m_batch}; ++m) acc[m] = 0.0f;

    const device int8_t* w_row = W + (size_t)n * K;
    {s_row_decl}

    for (int k = (int)lane * 16; k < K; k += 512) {{
        {scale_stmt}
        const device char4* q4 = reinterpret_cast<const device char4*>(w_row + k);
        float wv[16];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {{
            char4 v = q4[j];
            wv[j * 4 + 0] = float(v.x) * sc;
            wv[j * 4 + 1] = float(v.y) * sc;
            wv[j * 4 + 2] = float(v.z) * sc;
            wv[j * 4 + 3] = float(v.w) * sc;
        }}

        #pragma unroll
        for (int m = 0; m < {m_batch}; ++m) {{
            if (m < M) {{
                const device {c_in}* a_ptr = A + (size_t)m * K + k;
                float sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {{
                    sum = fma(float(a_ptr[i]), wv[i], sum);
                }}
                acc[m] += sum;
            }}
        }}
    }}

    #pragma unroll
    for (int m = 0; m < {m_batch}; ++m) {{
        if (m < M) {{
            float val = simd_sum(acc[m]);
            if (lane == 0u) {{
                {bias_stmt}
                {store_stmt}
            }}
        }}
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


# =============================================================================
# 3. Metal 4 MPP Native W8A16 Linear (bfloat/half x int8_t -> float)
# =============================================================================


@lru_cache(maxsize=128)
def compile_w8a16_mpp_kernel(
    in_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
    *,
    group_size: int | None = None,
    per_tensor_w: bool = False,
    bm: int = 64,
    bn: int = 64,
    has_bias: bool = False,
    has_residual: bool = False,
    per_channel_res: bool = False,
) -> MetalDynamicKernel:
    """Zero-recompile Metal 4 MPP native W8A16 linear kernel (``bfloat/half x int8_t -> float``).

    meta (6 int32): ``[M, N, K, gx, gy, n_groups]``
    """
    c_in = {"float16": "half", "bfloat16": "bfloat"}[in_dtype]
    c_out = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[out_dtype]
    g_tag = ("scw" if per_tensor_w else "pc") if group_size is None else f"g{group_size}"
    flags = (
        f"{g_tag}_{bm}x{bn}_"
        f"{'b' if has_bias else 'nb'}_"
        f"{'res' if has_residual else 'nres'}_"
        f"{'pcr' if per_channel_res else 'scr'}"
    )
    k_name = f"hari_mpp_w8a16_{in_dtype}_{out_dtype}_{flags}"
    warps = 4
    swiz = 4

    buf_idx = 4
    extra_params = []
    if has_bias:
        extra_params.append(f"    const device {c_out}* Bias [[buffer({buf_idx})]],")
        buf_idx += 1
    if has_residual:
        extra_params.append(f"    const device {c_out}* Res [[buffer({buf_idx})]],")
        buf_idx += 1
        extra_params.append(f"    const device {c_out}* ResSc [[buffer({buf_idx})]],")
        buf_idx += 1
    extra_params.append(f"    const device int* meta [[buffer({buf_idx})]],")
    extra_str = "\n".join(extra_params)

    res_init = "" if (not has_residual or per_channel_res) else "float r_sc0 = float(ResSc[0]);"
    bias_line = f"val = float({c_out}(val)) + float(Bias[col]);" if has_bias else ""
    if has_residual:
        rsc_expr = "float(ResSc[col])" if per_channel_res else "r_sc0"
        store_stmt = (
            f"{c_out} y_lin = {c_out}(val);\n"
            f"                C[(size_t)row * N + col] = {c_out}(float(Res[(size_t)row * N + col]) + {rsc_expr} * float(y_lin));"
        )
    else:
        store_stmt = f"C[(size_t)row * N + col] = {c_out}(val);"

    if group_size is None:
        ws_init = "float w_sc0 = Scales[0];" if per_tensor_w else ""
        ws_expr = "w_sc0" if per_tensor_w else "Scales[col]"
        compute_body = f"""
    auto tA = tensor<device {c_in}, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(K, N));
    constexpr auto desc = matmul2d_descriptor({bm}, {bn}, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<{warps}>> op;

    auto mA = tA.slice(0, bm);
    auto mB = tB.slice(0, bn);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }}
    op.run(mA, mB, cT);

    {ws_init}
    {res_init}
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) {{
            auto idx = cT.get_multidimensional_index(i);
            int col = bn + idx[0];
            int row = bm + idx[1];
            if (row < M && col < N) {{
                float val = cT[i] * {ws_expr};
                {bias_line}
                {store_stmt}
            }}
        }}
    }}
"""
    else:
        compute_body = f"""
    threadgroup float s_buf[{bn}];
    auto tA = tensor<device {c_in}, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(K, N));
    constexpr auto desc = matmul2d_descriptor(
        {bm}, {bn}, {group_size}, false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<{warps}>> op;

    auto mA0 = tA.slice(0, bm);
    auto mB0 = tB.slice(0, bn);
    auto cAcc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    auto cGrp = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }}

    for (int g = 0; g < n_groups; ++g) {{
        if ((int)tid < {bn}) {{
            int col = bn + (int)tid;
            s_buf[tid] = (col < N) ? Scales[(size_t)col * n_groups + g] : 0.0f;
        }}
        auto mA = tA.slice(g * {group_size}, bm);
        auto mB = tB.slice(g * {group_size}, bn);
        op.run(mA, mB, cGrp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{
            if (cAcc.is_valid_element(i)) {{
                auto idx = cAcc.get_multidimensional_index(i);
                cAcc[i] = fma(cGrp[i], s_buf[idx[0]], cAcc[i]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    {res_init}
    #pragma unroll
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{
        if (cAcc.is_valid_element(i)) {{
            auto idx = cAcc.get_multidimensional_index(i);
            int col = bn + idx[0];
            int row = bm + idx[1];
            if (row < M && col < N) {{
                float val = cAcc[i];
                {bias_line}
                {store_stmt}
            }}
        }}
    }}
"""

    msl = f"""#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void {k_name}(
    device {c_in}* A [[buffer(0)]],
    device int8_t* B [[buffer(1)]],
    const device float* Scales [[buffer(2)]],
    device {c_out}* C [[buffer(3)]],
{extra_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int M = meta[0], N = meta[1], K = meta[2];
    int gx_dim = meta[3], gy_dim = meta[4], n_groups = meta[5];
    int group_m = {swiz};
    int flat = (int)tgid.y * gx_dim + (int)tgid.x;
    int num_in_grp = group_m * gx_dim;
    int grp_id = flat / num_in_grp;
    int first_m = grp_id * group_m;
    int grp_size_m = min(gy_dim - first_m, group_m);
    int in_grp = flat % num_in_grp;
    int bm = (first_m + (in_grp % grp_size_m)) * {bm};
    int bn = (in_grp / grp_size_m) * {bn};
    if (bm >= M || bn >= N) return;
{compute_body}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(warps * 32, 1, 1), requires_metal4=True
    )


# =============================================================================
# 4. Public Functional APIs
# =============================================================================


def quantize_int8_groupwise(
    x: torch.Tensor,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor to INT8 with per-group float32 scales ``(..., K // group_size)``."""
    if x.dtype not in _TORCH_TO_STR:
        raise ValueError(f"Unsupported input dtype: {x.dtype}")
    if x.ndim < 1:
        raise ValueError(f"quantize_int8_groupwise expects at least 1D tensor, got {x.ndim}D")
    orig_shape = x.shape
    k = orig_shape[-1]
    if group_size <= 0 or k % group_size != 0:
        raise ValueError(f"K ({k}) must be divisible by positive group_size ({group_size})")

    rows = x.numel() // k if k > 0 else 0
    n_groups = k // group_size
    x_c = x.contiguous()
    q = torch.empty_like(x_c, dtype=torch.int8)
    scales = torch.empty((*orig_shape[:-1], n_groups), device=x_c.device, dtype=torch.float32)
    if rows == 0 or k == 0:
        return q, scales

    if group_size in (32, 64, 128, 256):
        total_groups = rows * n_groups
        total_tgs = (total_groups + 3) // 4
        gx = min(total_tgs, 32768)
        gy = (total_tgs + gx - 1) // gx
        meta = cached_int32_meta(rows, k, n_groups, gx)
        kernel = compile_quantize_int8_groupwise_kernel(_TORCH_TO_STR[x_c.dtype], group_size=group_size)
        kernel.launch(x_c, q, scales, meta, grid=(gx, gy, 1))
        return q, scales

    # General fallback: reshape groups into rows and run Metal 3 rowwise quantizer
    q_g, s_g = quantize_int8_rowwise(x_c.reshape(rows * n_groups, group_size))
    return q_g.reshape(orig_shape), s_g.reshape(*orig_shape[:-1], n_groups)


def dequantize_int8_groupwise(
    q: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int | None = 128,
    output_type: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize groupwise (or per-row) INT8 tensor back to float16/bfloat16/float32."""
    if q.dtype != torch.int8:
        raise ValueError(f"q must be int8, got {q.dtype}")
    if output_type not in _TORCH_TO_STR:
        raise ValueError(f"Unsupported output_type: {output_type}")

    orig_shape = q.shape
    k = orig_shape[-1] if q.ndim >= 1 else 1
    rows = q.numel() // k if k > 0 else 0
    out = torch.empty(orig_shape, device=q.device, dtype=output_type)
    if rows == 0 or k == 0:
        return out

    s_f32 = scales.to(device=q.device, dtype=torch.float32).contiguous()
    if s_f32.numel() == 1 or s_f32.numel() == rows:
        return dequantize_int8_simple(q, s_f32, output_type=output_type)

    if s_f32.numel() % rows != 0:
        raise ValueError(f"scales numel ({s_f32.numel()}) must be divisible by rows ({rows})")
    n_groups = s_f32.numel() // rows
    if k % n_groups != 0:
        raise ValueError(f"K ({k}) must be divisible by n_groups ({n_groups})")
    eff_gs = k // n_groups
    if group_size is not None and group_size != eff_gs:
        raise ValueError(f"group_size ({group_size}) disagrees with scales shape ({tuple(scales.shape)})")

    q_c = q.contiguous()
    gs_shift = _pow2_shift(eff_gs)
    use_vec16 = (k % 16 == 0) and (eff_gs % 16 == 0)
    work = rows * (k // 16) if use_vec16 else rows * k
    total_tgs = (work + 255) // 256
    gx = min(total_tgs, 32768)
    gy = (total_tgs + gx - 1) // gx
    meta = cached_int32_meta(rows, k, eff_gs, n_groups, gs_shift, gx)
    kernel = compile_dequantize_int8_groupwise_kernel(_TORCH_TO_STR[output_type], vectorized=use_vec16)
    kernel.launch(q_c, s_f32.reshape(-1), out, meta, grid=(gx, gy, 1))
    return out


def w8a16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    group_size: int | None = None,
    out_dtype: torch.dtype | None = None,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | float | None = None,
    fused: bool | None = None,
) -> torch.Tensor:
    """W8A16 quantized linear layer: full-precision FP16/BF16 activations x INT8 weights.

    Supports scalar (``[1]``), per-channel (``[N]`` / ``[N, 1]``), and groupwise
    (``[N, K // group_size]``) weight scales with zero activation quantization error.
    """
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"w8a16_linear expects float16 or bfloat16 activation, got {x.dtype}")
    if x.ndim < 2:
        raise ValueError(f"w8a16_linear expects at least 2D input, got {x.ndim}D")

    resolved_out = x.dtype if out_dtype is None else out_dtype
    if resolved_out not in _TORCH_TO_STR:
        raise ValueError(f"Unsupported out_dtype: {resolved_out}")

    orig_prefix = x.shape[:-1]
    k = x.shape[-1]
    x_2d = x.reshape(-1, k).contiguous()
    m = x_2d.shape[0]

    w_c = weight.to(device=x_2d.device).contiguous()
    if w_c.ndim != 2 or w_c.dtype != torch.int8:
        raise ValueError(f"weight must be 2D int8 [N, K], got {tuple(w_c.shape)} {w_c.dtype}")
    n = w_c.shape[0]
    if w_c.shape[1] != k:
        raise ValueError(f"Input K ({k}) must match weight.shape[1] ({w_c.shape[1]})")

    ws = weight_scale.to(device=x_2d.device, dtype=torch.float32).contiguous()
    per_tensor_w = ws.numel() == 1 and (n > 1 or group_size is None)
    if per_tensor_w:
        n_groups = 1
        eff_gs = None
    elif ws.numel() == n:
        n_groups = 1
        eff_gs = None
    else:
        if ws.numel() % n != 0:
            raise ValueError(f"weight_scale numel ({ws.numel()}) must be scalar or divisible by N ({n})")
        n_groups = ws.numel() // n
        if k % n_groups != 0:
            raise ValueError(f"K ({k}) must be divisible by n_groups ({n_groups})")
        eff_gs = k // n_groups
        if group_size is not None and group_size != eff_gs:
            raise ValueError(
                f"group_size ({group_size}) disagrees with weight_scale shape ({tuple(weight_scale.shape)})"
            )
    ws_1d = ws.reshape(-1)

    out_shape = (*orig_prefix, n)
    if m == 0 or n == 0 or k == 0:
        return torch.zeros(out_shape, device=x_2d.device, dtype=resolved_out)

    has_bias = bias is not None
    bias_c = None if bias is None else bias.to(device=x_2d.device, dtype=resolved_out).reshape(n).contiguous()
    fuse_res, res_arg, rs_arg, pc_res = _resolve_residual(
        residual, residual_scale, m, n, x_2d.device, resolved_out
    )

    m4 = has_metal4_support()
    can_gemv = (k % 16 == 0) and (n_groups == 1 or (eff_gs is not None and eff_gs % 16 == 0))
    gemv_m_limit = 4 if m4 else 8

    # Path 1: Metal 3 SIMD-group W8A16 GEMV for tiny-batch decode (portable M1-M5)
    if can_gemv and m <= gemv_m_limit and (fused is not False):
        m_batch = 1 if m == 1 else (4 if m <= 4 else 8)
        eff_gs_int = k if eff_gs is None else eff_gs
        gs_shift = _pow2_shift(eff_gs_int) if n_groups > 1 else -1
        out = torch.empty((m, n), device=x_2d.device, dtype=resolved_out)
        kernel = compile_w8a16_gemv_kernel(
            _TORCH_TO_STR[x_2d.dtype],
            _TORCH_TO_STR[resolved_out],
            m_batch=m_batch,
            per_tensor_w=per_tensor_w,
            has_bias=has_bias,
            has_residual=fuse_res,
            per_channel_res=pc_res,
        )
        meta = cached_int32_meta(m, n, k, eff_gs_int, n_groups, gs_shift)
        args: list[torch.Tensor] = [x_2d, w_c, ws_1d, out]
        if has_bias:
            assert bias_c is not None
            args.append(bias_c)
        if fuse_res:
            assert res_arg is not None and rs_arg is not None
            args.extend([res_arg, rs_arg])
        args.append(meta)
        kernel.launch(*args, grid=((n + 3) // 4, 1, 1))
        out = out.reshape(out_shape)
        if residual is not None and not fuse_res:
            assert rs_arg is not None
            out = (residual.to(resolved_out) + rs_arg * out).to(resolved_out)
        return out

    # Path 2: Native Metal 4 MPP (bfloat/half x int8_t -> float)
    mpp_group_ok = eff_gs is None or (eff_gs in (32, 64, 128) and k % eff_gs == 0)
    if eff_gs is None:
        mpp_auto = m <= 256
    else:
        crossover = {128: 128, 64: 64, 32: 32}.get(eff_gs, 0)
        mpp_auto = m <= crossover
    use_mpp = m4 and mpp_group_ok and (fused is True or (fused is None and mpp_auto))

    if use_mpp:
        bm, bn = (16, 64) if m <= 16 else (64, 64)
        gx, gy = (n + bn - 1) // bn, (m + bm - 1) // bm
        out = torch.empty((m, n), device=x_2d.device, dtype=resolved_out)
        kernel = compile_w8a16_mpp_kernel(
            _TORCH_TO_STR[x_2d.dtype],
            _TORCH_TO_STR[resolved_out],
            group_size=eff_gs,
            per_tensor_w=per_tensor_w,
            bm=bm,
            bn=bn,
            has_bias=has_bias,
            has_residual=fuse_res,
            per_channel_res=pc_res,
        )
        meta = cached_int32_meta(m, n, k, gx, gy, n_groups)
        args = [x_2d, w_c, ws_1d, out]
        if has_bias:
            assert bias_c is not None
            args.append(bias_c)
        if fuse_res:
            assert res_arg is not None and rs_arg is not None
            args.extend([res_arg, rs_arg])
        args.append(meta)
        kernel.launch(*args, grid=(gx, gy, 1))
        out = out.reshape(out_shape)
        if residual is not None and not fuse_res:
            assert rs_arg is not None
            out = (residual.to(resolved_out) + rs_arg * out).to(resolved_out)
        return out

    # Path 3: Fast Metal 3 dequantize + F.linear (large-M prefill or Metal 3 fallback)
    if per_tensor_w:
        w_dq = dequantize_int8_simple(w_c, ws_1d[0], output_type=x_2d.dtype)
    elif eff_gs is None:
        w_dq = dequantize_int8_simple(w_c, ws_1d, output_type=x_2d.dtype)
    else:
        w_dq = dequantize_int8_groupwise(w_c, ws_1d.reshape(n, n_groups), group_size=eff_gs, output_type=x_2d.dtype)
    bias_lin = None if bias_c is None else bias_c.to(x_2d.dtype)
    out = F.linear(x_2d, w_dq, bias_lin).to(resolved_out).reshape(out_shape)
    if residual is not None:
        assert rs_arg is not None
        out = (residual.to(resolved_out) + rs_arg.to(resolved_out) * out).to(resolved_out)
    return out


__all__ = [
    "compile_dequantize_int8_groupwise_kernel",
    "compile_quantize_int8_groupwise_kernel",
    "compile_w8a16_gemv_kernel",
    "compile_w8a16_mpp_kernel",
    "dequantize_int8_groupwise",
    "quantize_int8_groupwise",
    "w8a16_linear",
]
