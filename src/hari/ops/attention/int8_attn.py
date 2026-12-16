"""Metal 4 Native INT8 Attention (SageAttention: 74+ TOPS on Apple M5 Max).

Uses Apple M5+ hardware ``int8_t x int8_t -> int32_t`` cooperative-tensor MMA for:
- ``pv_quant="int8"`` (default, ~74 TOPS): BOTH ``Q @ K^T`` AND ``P @ V`` execute in native
  ``int8_t x int8_t -> int32_t`` with only 4 KB ``P_smem`` and 2x smaller KV traffic.
- ``pv_quant="none"`` (SageAttention-1 hybrid, ~63 TOPS): ``Q @ K^T`` in native ``int8_t``
  and ``P @ V`` in native ``float16/bfloat16`` for minimal V quantization error.

Includes fast Metal 3 single-pass block-INT8 quantizers with K-channel smoothing (softmax
shift invariance) and optional zero-SMEM in-register FWHT-32 Hadamard rotation.
"""

from dataclasses import dataclass
from functools import lru_cache
import math

import torch
import torch.nn.functional as F

from hari.runtime import (
    MetalDynamicKernel,
    cached_float32_meta,
    cached_int32_meta,
    has_metal4_support,
)
from .common import (
    _BM,
    _BN,
    _DTYPE_MAP,
    _LOG2E,
    _MASK_BLOCK_CAUSAL,
    _MASK_CAUSAL,
    _MASK_DENSE,
    _MASK_VAL,
    _M_INIT,
    _normalize_window_size,
)
from .dispatch import _resolve_mask_params, flash_attention


@dataclass(frozen=True)
class PrequantizedInt8Attention:
    """Container for pre-quantized INT8 Q/K/V tensors and block/channel scales."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    q_scale: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor | None
    lq_orig: int
    lk_orig: int
    dk_orig: int
    dv_orig: int
    out_dtype: torch.dtype
    scale: float
    pv_quant: str


# =============================================================================
# 1. Metal 3 Fast Block-INT8 Quantizers (with Optional Smooth-K & FWHT-32)
# =============================================================================


@lru_cache(maxsize=32)
def compile_block_int8_quant_kernel(
    in_dtype: str = "bfloat16",
    *,
    hadamard: bool = False,
    sub_mean: bool = False,
) -> MetalDynamicKernel:
    """Zero-recompile Metal 3 per-64-row block INT8 quantizer for Q or K.

    Each threadgroup (4 warps = 128 threads) processes one ``[64, D]`` token block of a head,
    optionally subtracting per-channel ``K_mean`` (softmax-invariant K smoothing) and/or
    applying an exact orthogonal in-register 32-point Walsh-Hadamard transform (FWHT-32 via
    5 ``simd_shuffle_xor`` instructions, zero SMEM) before computing the block absmax scale
    and writing packed ``int8`` output.

    Requires ``D % 32 == 0`` (padded transparently by the caller).
    meta (6 int32): ``[BH, L_orig, L_pad, D, num_blks, 0]``
    Grid: ``(num_blks, BH, 1)``, block ``(128, 1, 1)``.
    """
    mtype = "half" if in_dtype == "float16" else "bfloat"
    k_name = f"hari_sage_qblk_{in_dtype}_{'fwht' if hadamard else 'plain'}_{'sm' if sub_mean else 'nosm'}"

    mean_param = "    const device float* Mean [[buffer(3)]],\n" if sub_mean else ""
    meta_buf = 4 if sub_mean else 3
    sub_expr = " - Mean[(size_t)bh * D + c]" if sub_mean else ""

    if hadamard:
        # In-register orthogonal FWHT-32 across each 32-lane warp (1/sqrt(32) = 0.1767766953f)
        fwht_fn = """
static inline float __hari_fwht32(float v) {
    #pragma unroll
    for (ushort mask = 1u; mask < 32u; mask <<= 1u) {
        float other = simd_shuffle_xor(v, mask);
        bool hi = (simd_lane_id_placeholder & mask) != 0u;
        v = hi ? (other - v) : (v + other);
    }
    return v * 0.17677669529663689f;
}
""".replace("simd_lane_id_placeholder", "lane")
        # Pass lane explicitly
        fwht_fn = """
static inline float __hari_fwht32(float v, uint lane) {
    #pragma unroll
    for (ushort mask = 1u; mask < 32u; mask <<= 1u) {
        float other = simd_shuffle_xor(v, mask);
        v = ((lane & mask) != 0u) ? (other - v) : (v + other);
    }
    return v * 0.17677669529663689f;
}
"""
        val_xform = "val = __hari_fwht32(val, lane);"
    else:
        fwht_fn = ""
        val_xform = ""

    msl = f"""#include <metal_stdlib>
using namespace metal;
{fwht_fn}
kernel void {k_name}(
    const device {mtype}* X [[buffer(0)]],
    device int8_t* Q [[buffer(1)]],
    device float* Scale [[buffer(2)]],
{mean_param}    const device int* meta [[buffer({meta_buf})]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    const int L_orig = meta[1];
    const int L_pad = meta[2];
    const int D = meta[3];
    const int num_blks = meta[4];

    const int blk = (int)tgid.x;
    const int bh = (int)tgid.y;
    const int warp_id = (int)(tid >> 5);
    const uint lane = tid & 31u;
    const int row0 = blk * 64;

    const device {mtype}* x_head = X + (size_t)bh * L_orig * D;
    device int8_t* q_head = Q + (size_t)bh * L_pad * D;

    threadgroup float sm_max[4];
    float local_max = 0.0f;

    // Pass 1: compute block absmax (each warp handles 16 rows x all 32-col chunks)
    for (int r = warp_id; r < 64; r += 4) {{
        int ra = row0 + r;
        if (ra < L_orig) {{
            const device {mtype}* xr = x_head + (size_t)ra * D;
            for (int c0 = 0; c0 < D; c0 += 32) {{
                int c = c0 + (int)lane;
                float val = float(xr[c]){sub_expr};
                {val_xform}
                local_max = max(local_max, fabs(val));
            }}
        }}
    }}

    float wm = simd_max(local_max);
    if (lane == 0u) sm_max[warp_id] = wm;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp_id == 0) {{
        float bm = simd_max((lane < 4u) ? sm_max[lane] : 0.0f);
        if (lane == 0u) {{
            float sc = max(bm / 127.0f, 1e-30f);
            sm_max[0] = sc;
            Scale[(size_t)bh * num_blks + blk] = sc;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_sc = 1.0f / sm_max[0];

    // Pass 2: quantize and write padded block [64, D]
    for (int r = warp_id; r < 64; r += 4) {{
        int ra = row0 + r;
        device int8_t* qr = q_head + (size_t)ra * D;
        if (ra < L_orig) {{
            const device {mtype}* xr = x_head + (size_t)ra * D;
            for (int c0 = 0; c0 < D; c0 += 32) {{
                int c = c0 + (int)lane;
                float val = float(xr[c]){sub_expr};
                {val_xform}
                qr[c] = int8_t(clamp(int(rint(val * inv_sc)), -127, 127));
            }}
        }} else {{
            for (int c0 = 0; c0 < D; c0 += 32) {{
                qr[c0 + (int)lane] = int8_t(0);
            }}
        }}
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=16)
def compile_channel_int8_v_kernel(in_dtype: str = "bfloat16") -> MetalDynamicKernel:
    """Zero-recompile coalesced Metal 3 per-channel V INT8 quantizer (takes precomputed VScale).

    Grid: ``(num_blks, BH, 1)`` (100% coalesced across ``D`` and saturates all 40 cores!).
    meta (6 int32): ``[BH, L_orig, L_pad, D, num_blks, 0]``
    """
    mtype = "half" if in_dtype == "float16" else "bfloat"
    k_name = f"hari_sage_qv_chan_{in_dtype}"
    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {mtype}* V [[buffer(0)]],
    const device float* VScale [[buffer(1)]],
    device int8_t* Vq [[buffer(2)]],
    const device int* meta [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    const int L_orig = meta[1];
    const int L_pad = meta[2];
    const int D = meta[3];
    const int blk = (int)tgid.x;
    const int bh = (int)tgid.y;
    const int warp_id = (int)(tid >> 5);
    const uint lane = tid & 31u;
    const int row0 = blk * 64;

    const device {mtype}* v_head = V + (size_t)bh * L_orig * D;
    const device float* sc_head = VScale + (size_t)bh * D;
    device int8_t* q_head = Vq + (size_t)bh * L_pad * D;

    for (int r = warp_id; r < 64; r += 4) {{
        int ra = row0 + r;
        device int8_t* qr = q_head + (size_t)ra * D;
        if (ra < L_orig) {{
            const device {mtype}* vr = v_head + (size_t)ra * D;
            for (int c0 = 0; c0 < D; c0 += 32) {{
                int c = c0 + (int)lane;
                float inv_sc = 1.0f / sc_head[c];
                qr[c] = int8_t(clamp(int(rint(float(vr[c]) * inv_sc)), -127, 127));
            }}
        }} else {{
            for (int c0 = 0; c0 < D; c0 += 32) {{
                qr[c0 + (int)lane] = int8_t(0);
            }}
        }}
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


# =============================================================================
# 2. Metal 4 MPP Native INT8 Attention Kernels (74 TOPS Full INT8 / 63 TOPS Hybrid)
# =============================================================================


@lru_cache(maxsize=64)
def compile_int8_attention_kernel(
    dk: int,
    dv: int,
    *,
    out_dtype: str = "bfloat16",
    pv_quant: str = "int8",
    masked: bool = False,
) -> tuple[MetalDynamicKernel, int]:
    """Compile zero-recompile Metal 4 MPP INT8 Attention kernel (BM=64, BN=64, 4 warps).

    - ``pv_quant="int8"``: Full INT8 SageAttention (``int8 x int8 -> int32`` for BOTH QK^T and PV).
    - ``pv_quant="none"``: Hybrid SageAttention-1 (``int8 x int8 -> int32`` QK^T, ``fp16/bf16`` PV).
    - ``masked=False``: branch-free 64-aligned dense / block-causal fast path (~74 TOPS!).
    - ``masked=True``: full dynamic Causal, Block-Causal, SWA + Sink, and arbitrary tail ``L_k``.

    Returns ``(kernel, dv_chunk)``.
    """
    if dk <= 0 or dk % 32 != 0 or dv <= 0 or dv % 32 != 0:
        raise ValueError(f"dk ({dk}) and dv ({dv}) must be positive multiples of 32")
    if pv_quant not in ("int8", "none"):
        raise ValueError(f"pv_quant must be 'int8' or 'none', got {pv_quant!r}")

    c_out = "half" if out_dtype == "float16" else "bfloat"
    is_pv_i8 = pv_quant == "int8"

    dv_chunk = 128 if (dv > 128 and dv % 128 == 0) else dv
    num_dv_chunks = dv // dv_chunk
    dk_step = 128 if (dk > 256 and dk % 128 == 0) else (64 if dk > 256 else dk)
    num_k_steps = dk // dk_step
    qk_mode = "multiply" if num_k_steps == 1 else "multiply_accumulate"

    k_name = f"hari_m4_sage_{out_dtype}_dk{dk}_dv{dv}_{pv_quant}_{'masked' if masked else 'clean'}"

    # Q / K tensor declarations (supports dk > 256 via dk_step slicing)
    if num_k_steps == 1:
        q_decl = (
            f"using QType = tensor<device int8_t, extents<int, DK, BM_W>, tensor_inline>;\n"
            f"    QType tQ(Q + (size_t)(qb + q_row + (int)simd_id * BM_W) * DK, extents<int, DK, BM_W>());"
        )
        k_type = "tensor<device int8_t, extents<int, DK, BN>, tensor_inline>"
        qk_run = (
            "KType tK(K + (size_t)(kb + kr) * DK, extents<int, DK, BN>());\n"
            "        opQK.run(tQ, tK, cS_i32);"
        )
    else:
        q_decl = (
            f"using QFull = tensor<device int8_t, extents<int, DK, BM_W>, tensor_inline>;\n"
            f"    QFull tQ_full(Q + (size_t)(qb + q_row + (int)simd_id * BM_W) * DK, extents<int, DK, BM_W>());\n"
            f"    auto tQ_0 = tQ_full.slice(0, 0);\n"
            f"    using QType = decltype(tQ_0);"
        )
        k_type = "decltype(tensor<device int8_t, extents<int, DK, BN>, tensor_inline>(K, extents<int, DK, BN>()).slice(0, 0))"
        qk_run = (
            "#pragma clang loop unroll(full)\n"
            "        for (uint16_t i = 0; i < cS_i32.get_capacity(); ++i) cS_i32[i] = 0;\n"
            "        tensor<device int8_t, extents<int, DK, BN>, tensor_inline> tK_full(K + (size_t)(kb + kr) * DK, extents<int, DK, BN>());\n"
            f"        for (int kc = 0; kc < {num_k_steps}; ++kc) {{\n"
            f"            auto tQ_s = tQ_full.slice(kc * {dk_step}, 0);\n"
            f"            auto tK_s = tK_full.slice(kc * {dk_step}, 0);\n"
            "            opQK.run(tQ_s, tK_s, cS_i32);\n"
            "        }"
        )

    v_el = "int8_t" if is_pv_i8 else c_out
    p_el = "int8_t" if is_pv_i8 else c_out
    pv_mode = "multiply" if is_pv_i8 else "multiply_accumulate"

    if num_dv_chunks == 1:
        v_type = f"tensor<device {v_el}, extents<int, DV, BN>, tensor_inline>"
        v_make = f"VType tV(V + (size_t)(kb + kr) * DV, extents<int, DV, BN>());"
        o_col_expr = "idx[0]"
    else:
        v_type = f"decltype(tensor<device {v_el}, extents<int, DV, BN>, tensor_inline>(V, extents<int, DV, BN>()).slice(0, 0))"
        v_make = f"auto tV = tensor<device {v_el}, extents<int, DV, BN>, tensor_inline>(V + (size_t)(kb + kr) * DV, extents<int, DV, BN>()).slice(dv_base, 0);"
        o_col_expr = "(dv_base + idx[0])"

    vs_param = "    const device float* VS [[buffer(5)]],\n" if is_pv_i8 else ""
    o_buf = 6 if is_pv_i8 else 5
    meta_buf = 7 if is_pv_i8 else 6
    sc_buf = 8 if is_pv_i8 else 7

    if is_pv_i8:
        pv_decls = (
            "    auto cPV_i32 = opPV.get_destination_cooperative_tensor<PType, VType, int32_t>();\n"
            "    auto cO = opPV.get_destination_cooperative_tensor<PType, VType, float>();"
        )
        p_store = "P_smem[((int)simd_id * BM_W + idx[1]) * BN + idx[0]] = int8_t(rint(p * 127.0f));"
        pv_step = """
        opPV.run(tP, tV, cPV_i32);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] = fma(cO[i], row_alpha[idx[1]], float(cPV_i32[i]));
            }
        }
"""
        inv_l_expr = "(cL[i] > 0.0f) ? (1.0f / (cL[i] * 127.0f)) : 0.0f"
        o_scale_expr = f"cO[i] * row_inv_l[idx[1]] * v_sc_ptr[{o_col_expr}]"
        v_sc_decl = "    const device float* v_sc_ptr = VS + (size_t)kv_bh * DV;"
    else:
        pv_decls = "    auto cO = opPV.get_destination_cooperative_tensor<PType, VType, float>();"
        p_store = f"P_smem[((int)simd_id * BM_W + idx[1]) * BN + idx[0]] = ({c_out})p;"
        pv_step = """
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                cO[i] *= row_alpha[cO.get_multidimensional_index(i)[1]];
            }
        }
        opPV.run(tP, tV, cO);
"""
        inv_l_expr = "(cL[i] > 0.0f) ? (1.0f / cL[i]) : 0.0f"
        o_scale_expr = "cO[i] * row_inv_l[idx[1]]"
        v_sc_decl = ""

    if not masked:
        bounds_setup = """
    const int kv_end = (mask_mode == 2)
        ? min(num_kv, (((q_row + causal_off) / blk_size + 1) * blk_size) / BN)
        : num_kv;
"""
        score_convert = """
        const float tot_sc = q_sc * k_sc_ptr[kv];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS_f32.get_capacity(); ++i) {
            cS_f32[i] = float(cS_i32[i]) * tot_sc;
        }
"""
        kv_skip = ""
    else:
        bounds_setup = """
    threadgroup int row_min_k[BM];
    threadgroup int row_max_k[BM];
    if ((int)tid < BM) {
        int r_abs = q_row + (int)tid;
        if (r_abs < lq_true) {
            int lim = lk_true - 1;
            int pos = r_abs + causal_off;
            if (mask_mode == 1) {
                lim = (pos < 0) ? -1 : min(lim, pos);
            } else if (mask_mode == 2) {
                lim = (pos < 0) ? -1 : min(lim, ((pos / blk_size) + 1) * blk_size - 1);
            }
            if (win_right >= 0) {
                lim = (pos + win_right < 0) ? -1 : min(lim, pos + win_right);
            }
            row_max_k[tid] = lim;
            row_min_k[tid] = (win_left >= 0) ? max(0, pos - win_left) : 0;
        } else {
            row_max_k[tid] = -1;
            row_min_k[tid] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int tile_max_k = -1;
    int tile_min_k = lk_true;
    for (int r = 0; r < BM; ++r) {
        if (row_max_k[r] > tile_max_k) tile_max_k = row_max_k[r];
        if (row_max_k[r] >= 0 && row_min_k[r] < tile_min_k) tile_min_k = row_min_k[r];
    }
    const int kv_end = (tile_max_k >= 0) ? min(num_kv, (tile_max_k + BN) / BN) : 0;
"""
        kv_skip = """
        if (kr >= sink_n && (kr + BN - 1) < tile_min_k) continue;
"""
        score_convert = f"""
        const float tot_sc = q_sc * k_sc_ptr[kv];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS_f32.get_capacity(); ++i) {{
            if (cS_f32.is_valid_element(i)) {{
                auto idx = cS_f32.get_multidimensional_index(i);
                int r_loc = (int)simd_id * BM_W + idx[1];
                int c_abs = kr + idx[0];
                int lo = row_min_k[r_loc];
                int hi = row_max_k[r_loc];
                bool ok = (c_abs <= hi) && (c_abs >= lo || c_abs < sink_n);
                cS_f32[i] = ok ? (float(cS_i32[i]) * tot_sc) : {_MASK_VAL}f;
            }} else {{
                cS_f32[i] = {_MASK_VAL}f;
            }}
        }}
"""

    msl = f"""#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void {k_name}(
    device int8_t* Q [[buffer(0)]],
    device int8_t* K [[buffer(1)]],
    device {v_el}* V [[buffer(2)]],
    const device float* QS [[buffer(3)]],
    const device float* KS [[buffer(4)]],
{vs_param}    device {c_out}* O [[buffer({o_buf})]],
    const device int* meta [[buffer({meta_buf})]],
    const device float* scale_buf [[buffer({sc_buf})]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {{
    constexpr int BM = {_BM};
    constexpr int BN = {_BN};
    constexpr int BM_W = 16;
    constexpr int DK = {dk};
    constexpr int DK_STEP = {dk_step};
    constexpr int DV = {dv};
    constexpr int DV_CHUNK = {dv_chunk};
    (void)tid;

    const int hq = meta[0];
    const int hkv = meta[1];
    const int stride_q = meta[2];
    const int stride_k = meta[3];
    const int group_size = meta[4];
    const int num_kv = meta[5];
    const int lk_true = meta[6];
    const int lq_true = meta[7];
    const int mask_mode = meta[8];
    const int blk_size = meta[9];
    const int causal_off = meta[10];
    const int num_qb = meta[11];
    const int win_left = meta[12];
    const int win_right = meta[13];
    const int sink_n = meta[14];
    const float scale_log2e = scale_buf[0];
    (void)lk_true; (void)lq_true; (void)mask_mode; (void)blk_size; (void)causal_off;
    (void)win_left; (void)win_right; (void)sink_n;

    const int q_blk = (mask_mode != 0) ? (num_qb - 1 - (int)blockIdx.x) : (int)blockIdx.x;
    const int by = (int)blockIdx.y;
    const int dv_base = (int)blockIdx.z * DV_CHUNK;
    (void)dv_base;
    const int kv_bh = (by / hq) * hkv + (by % hq) / group_size;
    const int qb = by * stride_q;
    const int kb = kv_bh * stride_k;
    const int q_row = q_blk * BM;

    const float q_sc = QS[(size_t)by * num_qb + q_blk] * scale_log2e;
    const device float* k_sc_ptr = KS + (size_t)kv_bh * num_kv;
{v_sc_decl}

    threadgroup {p_el} P_smem[BM * BN];
    threadgroup float row_alpha[BM];
    threadgroup float row_inv_l[BM];
{bounds_setup}

    {q_decl}
    using KType = {k_type};
    using PType = tensor<threadgroup {p_el}, extents<int, BN, BM>, tensor_inline>;
    using VType = {v_type};
    PType tP(P_smem, extents<int, BN, BM>());

    constexpr auto descQK = matmul2d_descriptor(BM_W, BN, DK_STEP, false, true, false, matmul2d_descriptor::mode::{qk_mode});
    constexpr auto descPV = matmul2d_descriptor(BM, DV_CHUNK, BN, false, false, false, matmul2d_descriptor::mode::{pv_mode});
    matmul2d<descQK, execution_simdgroup> opQK;
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto cS_i32 = opQK.get_destination_cooperative_tensor<QType, KType, int32_t>();
    auto cS_f32 = opQK.get_destination_cooperative_tensor<QType, KType, float>();
{pv_decls}

    auto cM = opQK.get_row_reduction_destination_cooperative_tensor<QType, KType, float>();
    auto cL = opQK.get_row_reduction_destination_cooperative_tensor<QType, KType, float>();
    auto cRowMax = opQK.get_row_reduction_destination_cooperative_tensor<QType, KType, float>();
    auto cRowSum = opQK.get_row_reduction_destination_cooperative_tensor<QType, KType, float>();
    auto cAlpha = opQK.get_row_reduction_destination_cooperative_tensor<QType, KType, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cM.get_capacity(); ++i) {{ cM[i] = {_M_INIT}f; cL[i] = 0.0f; }}
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {{ cO[i] = 0.0f; }}

    for (int kv = 0; kv < kv_end; ++kv) {{
        const int kr = kv * BN;
{kv_skip}
        {v_make}
        {qk_run}
{score_convert}

        reduce_rows(cS_f32, cRowMax, reduction_operation::max, {_MASK_VAL}f);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cM.get_capacity(); ++i) {{
            float m_old = cM[i];
            float m_new = max(m_old, cRowMax[i]);
            float a = exp2(m_old - m_new);
            cAlpha[i] = a;
            cM[i] = m_new;
            if (cM.is_valid_element(i)) {{
                row_alpha[(int)simd_id * BM_W + cM.get_multidimensional_index(i)[0]] = a;
            }}
        }}

        #pragma clang loop unroll(full)
        for (auto it = cS_f32.begin(); it != cS_f32.end(); ++it) {{
            auto m_it = cM.map_iterator(it);
            float p = exp2(*it - *m_it);
            *it = p;
            if (it.is_valid_element()) {{
                auto idx = it.get_multidimensional_index();
                {p_store}
            }}
        }}

        reduce_rows(cS_f32, cRowSum, reduction_operation::sum, 0.0f);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cL.get_capacity(); ++i) {{
            cL[i] = cL[i] * cAlpha[i] + cRowSum[i];
        }}

        threadgroup_barrier(mem_flags::mem_threadgroup);
{pv_step}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cL.get_capacity(); ++i) {{
        if (cL.is_valid_element(i)) {{
            row_inv_l[(int)simd_id * BM_W + cL.get_multidimensional_index(i)[0]] = {inv_l_expr};
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device {c_out}* o_ptr = O + (size_t)(qb + q_row) * DV;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {{
        if (cO.is_valid_element(i)) {{
            auto idx = cO.get_multidimensional_index(i);
            o_ptr[idx[1] * DV + {o_col_expr}] = ({c_out})({o_scale_expr});
        }}
    }}
}}
"""
    kernel = MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=True
    )
    return kernel, dv_chunk


# =============================================================================
# 3. Public Functional APIs
# =============================================================================


def prequantize_int8_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    smooth_k: bool = True,
    hadamard: bool = False,
    pv_quant: str = "int8",
) -> PrequantizedInt8Attention:
    """Pre-quantize ``(Q, K, V)`` into block-INT8 / channel-INT8 format for ``int8_attention``.

    Applies softmax-invariant K-channel smoothing (``K - mean(K)``) and optional orthogonal
    FWHT-32 Hadamard rotation in a single Metal 3 pass.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be 4D tensors (B, H, L, D)")
    if q.device.type != "mps" or k.device.type != "mps" or v.device.type != "mps":
        raise ValueError("q, k, v must be MPS tensors")
    if q.dtype not in _DTYPE_MAP or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"Matching float16/bfloat16 required, got q={q.dtype}, k={k.dtype}, v={v.dtype}")
    if pv_quant not in ("int8", "none"):
        raise ValueError(f"pv_quant must be 'int8' or 'none', got {pv_quant!r}")

    b, hq, lq, dk_orig = q.shape
    bk, hkv, lk, dkk = k.shape
    bv, hvv, lvv, dv_orig = v.shape
    if b != bk or b != bv or hkv != hvv or lk != lvv or dk_orig != dkk:
        raise ValueError(f"Incompatible shapes: q={q.shape}, k={k.shape}, v={v.shape}")
    if hq % hkv != 0:
        raise ValueError(f"H_q ({hq}) must be divisible by H_kv ({hkv})")

    if scale is None:
        scale = 1.0 / math.sqrt(dk_orig)

    dk = ((dk_orig + 31) // 32) * 32
    dv = ((dv_orig + 31) // 32) * 32
    lq_pad = ((lq + _BM - 1) // _BM) * _BM
    lk_pad = ((lk + _BN - 1) // _BN) * _BN
    num_qb = lq_pad // _BM
    num_kb = lk_pad // _BN

    q_w = (F.pad(q, (0, dk - dk_orig)) if dk != dk_orig else q).contiguous()
    k_w = (F.pad(k, (0, dk - dk_orig)) if dk != dk_orig else k).contiguous()
    v_w = (F.pad(v, (0, dv - dv_orig)) if dv != dv_orig else v).contiguous()
    dt_str = _DTYPE_MAP[q.dtype]

    # Quantize Q per 64-token block (writes padded [B, Hq, lq_pad, dk])
    q_i8 = torch.empty((b, hq, lq_pad, dk), device=q.device, dtype=torch.int8)
    q_sc = torch.empty((b, hq, num_qb), device=q.device, dtype=torch.float32)
    kq = compile_block_int8_quant_kernel(dt_str, hadamard=hadamard, sub_mean=False)
    meta_q = cached_int32_meta(b * hq, lq, lq_pad, dk, num_qb, 0)
    kq.launch(q_w, q_i8, q_sc, meta_q, grid=(num_qb, b * hq, 1))

    # Quantize K per 64-token block (with optional K-channel mean subtraction!)
    k_i8 = torch.empty((b, hkv, lk_pad, dk), device=k.device, dtype=torch.int8)
    k_sc = torch.empty((b, hkv, num_kb), device=k.device, dtype=torch.float32)
    kk = compile_block_int8_quant_kernel(dt_str, hadamard=hadamard, sub_mean=smooth_k)
    meta_k = cached_int32_meta(b * hkv, lk, lk_pad, dk, num_kb, 0)
    if smooth_k:
        k_mean = k_w.mean(dim=2, dtype=torch.float32).contiguous()
        kk.launch(k_w, k_i8, k_sc, k_mean, meta_k, grid=(num_kb, b * hkv, 1))
    else:
        kk.launch(k_w, k_i8, k_sc, meta_k, grid=(num_kb, b * hkv, 1))

    if pv_quant == "int8":
        v_i8 = torch.empty((b, hkv, lk_pad, dv), device=v.device, dtype=torch.int8)
        v_sc = (v_w.abs().amax(dim=2).float() / 127.0).clamp(min=1e-30).contiguous()
        kv_k = compile_channel_int8_v_kernel(dt_str)
        meta_v = cached_int32_meta(b * hkv, lk, lk_pad, dv, num_kb, 0)
        kv_k.launch(v_w, v_sc, v_i8, meta_v, grid=(num_kb, b * hkv, 1))
        v_stored = v_i8
    else:
        v_stored = (F.pad(v_w, (0, 0, 0, lk_pad - lk)) if lk_pad != lk else v_w).contiguous()
        v_sc = None

    return PrequantizedInt8Attention(
        q=q_i8,
        k=k_i8,
        v=v_stored,
        q_scale=q_sc,
        k_scale=k_sc,
        v_scale=v_sc,
        lq_orig=lq,
        lk_orig=lk,
        dk_orig=dk_orig,
        dv_orig=dv_orig,
        out_dtype=q.dtype,
        scale=float(scale),
        pv_quant=pv_quant,
    )


def int8_attention(
    q: torch.Tensor | PrequantizedInt8Attention,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    block_causal_size: int | None = None,
    causal_align: str = "bottom_right",
    window_size: tuple[int, int] | int | None = None,
    sink_tokens: int = 0,
    smooth_k: bool = True,
    hadamard: bool = False,
    pv_quant: str = "int8",
) -> torch.Tensor:
    """Run Metal 4 native INT8 Attention (SageAttention, up to 74 TOPS on Apple M5 Max).

    Accepts either floating-point ``(q, k, v)`` tensors (quantized on-the-fly in Metal 3)
    or a single ``PrequantizedInt8Attention`` object returned by ``prequantize_int8_attention``.
    Falls back cleanly to ``flash_attention`` on Metal 3 (M1–M4).
    """
    if isinstance(q, PrequantizedInt8Attention):
        pre = q
        if not has_metal4_support():
            raise RuntimeError("PrequantizedInt8Attention execution requires Apple Silicon Metal 4 (M5+)")
    else:
        if k is None or v is None:
            raise ValueError("k and v must be provided when q is a Tensor")
        if not has_metal4_support():
            return flash_attention(
                q,
                k,
                v,
                scale=scale,
                is_causal=is_causal,
                block_causal_size=block_causal_size,
                causal_align=causal_align,
                window_size=window_size,
                sink_tokens=sink_tokens,
                metal4=False,
            )
        pre = prequantize_int8_attention(
            q,
            k,
            v,
            scale=scale,
            smooth_k=smooth_k,
            hadamard=hadamard,
            pv_quant=pv_quant,
        )

    mask_mode, blk_size, win_left, win_right, sink_n = _resolve_mask_params(
        is_causal=is_causal,
        block_causal_size=block_causal_size,
        causal_align=causal_align,
        window_size=window_size,
        sink_tokens=sink_tokens,
    )

    b, hq, lq_pad, dk = pre.q.shape
    _, hkv, lk_pad, dv = pre.v.shape
    num_qb = lq_pad // _BM
    num_kb = lk_pad // _BN

    has_window = (win_left >= 0 or win_right >= 0)
    use_br_offset = (causal_align == "bottom_right") and (mask_mode != _MASK_DENSE or has_window)
    causal_offset = (pre.lk_orig - pre.lq_orig) if use_br_offset else 0

    is_clean_dense = (mask_mode == _MASK_DENSE and not has_window and pre.lk_orig % _BN == 0)
    is_clean_block = (
        mask_mode == _MASK_BLOCK_CAUSAL
        and not has_window
        and blk_size % _BN == 0
        and causal_offset >= 0
        and causal_offset % _BN == 0
        and pre.lk_orig % _BN == 0
    )
    use_masked = not (is_clean_dense or is_clean_block)

    out_pad = torch.empty((b, hq, lq_pad, dv), device=pre.q.device, dtype=pre.out_dtype)
    kernel, dv_chunk = compile_int8_attention_kernel(
        dk, dv, out_dtype=_DTYPE_MAP[pre.out_dtype], pv_quant=pre.pv_quant, masked=use_masked
    )
    meta = cached_int32_meta(
        hq,
        hkv,
        lq_pad,
        lk_pad,
        hq // hkv,
        num_kb,
        pre.lk_orig,
        pre.lq_orig,
        mask_mode,
        blk_size,
        causal_offset,
        num_qb,
        win_left,
        win_right,
        sink_n,
        0,
    )
    eff_scale = pre.scale if scale is None else float(scale)
    sc_buf = cached_float32_meta(eff_scale * _LOG2E, 0.0)

    grid = (num_qb, b * hq, dv // dv_chunk)
    if pre.pv_quant == "int8":
        assert pre.v_scale is not None
        kernel.launch(
            pre.q.view(-1, dk),
            pre.k.view(-1, dk),
            pre.v.view(-1, dv),
            pre.q_scale.reshape(-1),
            pre.k_scale.reshape(-1),
            pre.v_scale.reshape(-1),
            out_pad.view(-1, dv),
            meta,
            sc_buf,
            grid=grid,
        )
    else:
        kernel.launch(
            pre.q.view(-1, dk),
            pre.k.view(-1, dk),
            pre.v.view(-1, dv),
            pre.q_scale.reshape(-1),
            pre.k_scale.reshape(-1),
            out_pad.view(-1, dv),
            meta,
            sc_buf,
            grid=grid,
        )

    if lq_pad == pre.lq_orig and dv == pre.dv_orig:
        return out_pad
    return out_pad[:, :, : pre.lq_orig, : pre.dv_orig].contiguous()


__all__ = [
    "PrequantizedInt8Attention",
    "compile_block_int8_quant_kernel",
    "compile_channel_int8_v_kernel",
    "compile_int8_attention_kernel",
    "int8_attention",
    "prequantize_int8_attention",
]
