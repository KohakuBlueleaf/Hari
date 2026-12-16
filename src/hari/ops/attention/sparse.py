"""Metal 4 MPP Block-Sparse Attention, VSA2 (Video Sparse Attention), and Sol-Attn.

Reuses Hari Engine B's 4-warp ``BM=64, BN=64`` cooperative-tensor online-softmax pipeline
(0 B ``S_smem``, 8 KB ``P_smem``, native FP16 & BF16) to execute arbitrary per-head,
per-query-block routed KV lists — plus optional compressed pooled-tail tokens folded into
the exact same online softmax denominator for unselected blocks.

Public operators:
- ``block_sparse_attention``: Core Metal 4 MPP (with Metal 3 fallback) block-sparse attention
  taking explicit ``block_indices [B, H_q, N_q, max_k]`` and optional ``block_counts`` +
  optional pooled tail ``(k_pool, v_pool, pool_indices, pool_counts, pool_log_weights)``.
- ``vsa2_attn``: Top-K block-routed Video Sparse Attention (mean-pooled Q/K block router +
  optional local/sink forced blocks + optional compressed pooled background).
- ``sol_attn``: Cumulative-mass (``top_p``) / threshold (``tau``) dynamically routed sparse
  attention with exact pooled-tail background compression.
"""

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
from .common import _BM, _BN, _DTYPE_MAP, _LOG2E, _MASK_VAL, _M_INIT


# =============================================================================
# 1. Metal 4 MPP Core Block-Sparse + Pooled-Tail Kernel (BM=64, BN=64, 4 Warps)
# =============================================================================


@lru_cache(maxsize=64)
def compile_sparse_mpp_attention_kernel(
    dk: int,
    dv: int,
    *,
    dtype: str = "bfloat16",
    has_pooled_tail: bool = False,
) -> tuple[MetalDynamicKernel, int]:
    """Zero-recompile Metal 4 MPP block-sparse FlashAttention kernel.

    Loop 1 iterates over ``block_counts[by, q_blk]`` fine-grained 64-token KV blocks listed in
    ``block_indices[by, q_blk, 0..cnt-1]``.
    Loop 2 (when ``has_pooled_tail=True``) folds up to ``pool_counts[by, q_blk]`` compressed
    pooled tokens (each carrying logit weight ``log2(block_len)``) into the exact same
    online softmax state ``(cM, cL, cO)``!

    meta (12 int32):
      ``[hq, hkv, stride_q, stride_k, group_size, num_kv_blks, lk_true, lq_true, num_qb, max_k, max_pool, is_causal]``
    """
    if dk <= 0 or dk % 16 != 0 or dv <= 0 or dv % 32 != 0:
        raise ValueError(f"dk ({dk}) must be multiple of 16 and dv ({dv}) multiple of 32")

    mtype = "half" if dtype == "float16" else "bfloat"
    dv_chunk = 128 if (dv > 128 and dv % 128 == 0) else dv
    num_dv_chunks = dv // dv_chunk
    dk_step = 128 if (dk > 256 and dk % 128 == 0) else (64 if dk > 256 else dk)
    num_k_steps = dk // dk_step
    qk_mode = "multiply" if num_k_steps == 1 else "multiply_accumulate"

    k_name = f"hari_m4_sparse_{dtype}_dk{dk}_dv{dv}_{'pool' if has_pooled_tail else 'fine'}"

    if num_k_steps == 1:
        q_decl = (
            f"using QType = tensor<device {mtype}, extents<int, DK, BM_W>, tensor_inline>;\n"
            f"    QType tQ(Q + (size_t)(qb + q_row + (int)simd_id * BM_W) * DK, extents<int, DK, BM_W>());"
        )
        k_type = f"tensor<device {mtype}, extents<int, DK, BN>, tensor_inline>"
        qk_fine = (
            f"KType tK(K + (size_t)(kb + kr) * DK, extents<int, DK, BN>());\n"
            f"        opQK.run(tQ, tK, cS);"
        )
    else:
        q_decl = (
            f"using QFull = tensor<device {mtype}, extents<int, DK, BM_W>, tensor_inline>;\n"
            f"    QFull tQ_full(Q + (size_t)(qb + q_row + (int)simd_id * BM_W) * DK, extents<int, DK, BM_W>());\n"
            f"    auto tQ_0 = tQ_full.slice(0, 0);\n"
            f"    using QType = decltype(tQ_0);"
        )
        k_type = f"decltype(tensor<device {mtype}, extents<int, DK, BN>, tensor_inline>(K, extents<int, DK, BN>()).slice(0, 0))"
        qk_fine = (
            "#pragma clang loop unroll(full)\n"
            "        for (uint16_t i = 0; i < cS.get_capacity(); ++i) cS[i] = 0.0f;\n"
            f"        tensor<device {mtype}, extents<int, DK, BN>, tensor_inline> tK_full(K + (size_t)(kb + kr) * DK, extents<int, DK, BN>());\n"
            f"        for (int kc = 0; kc < {num_k_steps}; ++kc) {{\n"
            f"            auto tQ_s = tQ_full.slice(kc * {dk_step}, 0);\n"
            f"            auto tK_s = tK_full.slice(kc * {dk_step}, 0);\n"
            "            opQK.run(tQ_s, tK_s, cS);\n"
            "        }"
        )

    if num_dv_chunks == 1:
        v_type = f"tensor<device {mtype}, extents<int, DV, BN>, tensor_inline>"
        v_fine = f"VType tV(V + (size_t)(kb + kr) * DV, extents<int, DV, BN>());"
        o_col = "idx[0]"
    else:
        v_type = f"decltype(tensor<device {mtype}, extents<int, DV, BN>, tensor_inline>(V, extents<int, DV, BN>()).slice(0, 0))"
        v_fine = f"auto tV = tensor<device {mtype}, extents<int, DV, BN>, tensor_inline>(V + (size_t)(kb + kr) * DV, extents<int, DV, BN>()).slice(dv_base, 0);"
        o_col = "(dv_base + idx[0])"

    if has_pooled_tail:
        pool_params = (
            f"    const device {mtype}* KPool [[buffer(8)]],\n"
            f"    const device {mtype}* VPool [[buffer(9)]],\n"
            f"    const device int* PoolIdx [[buffer(10)]],\n"
            f"    const device int* PoolCnt [[buffer(11)]],\n"
            f"    const device float* PoolLogW [[buffer(12)]],\n"
        )
        # Note: for pooled tail, gather chunks of up to BN=64 pooled tokens into threadgroup
        # K_pool_smem [BN, DK] / V_pool_smem [BN, DV_CHUNK] (only when pool_cnt > 0).
        #Wait: to keep SMEM well within 32 KB even for D=256, we evaluate pooled tokens directly
        # using warp-level dot products into cS? Even cleaner & faster:
        # KPool has shape [B*Hkv, N_k, DK] -> gather 64 pooled tokens into threadgroup K_smem
        # OR iterate 16 pooled tokens at a time! Wait: if DK <= 128 and DV_CHUNK <= 128,
        # 64*128*2 = 16KB is tight alongside P_smem(8KB) + V_smem(16KB) = 40KB > 32KB!
        # SOLUTION: Build dense gathered K_pool_tile? No — simply reuse P_smem/warp registers
        # OR use a 2-pass SMEM alias (K_smem[BN * DK_STEP] only 16 KB during QK^T, then
        # reuse the SAME 16 KB buffer as V_smem[BN * DV_CHUNK] during P@V!! Total SMEM = 8 + 16 = 24 KB <= 32 KB!!).
        smem_alias_bytes = max(_BN * dk_step, _BN * dv_chunk)
        if num_k_steps == 1:
            qk_pool = (
                f"tensor<threadgroup {mtype}, extents<int, DK, BN>, tensor_inline> tKp(KV_smem, extents<int, DK, BN>());\n"
                f"            opQK.run(tQ, tKp, cS);"
            )
        else:
            qk_pool = (
                "#pragma clang loop unroll(full)\n"
                "            for (uint16_t i = 0; i < cS.get_capacity(); ++i) cS[i] = 0.0f;\n"
                f"            for (int kc = 0; kc < {num_k_steps}; ++kc) {{\n"
                f"                for (int e = (int)tid; e < BN * {dk_step}; e += 128) {{\n"
                f"                    int r_p = e / {dk_step}, c_p = e - r_p * {dk_step};\n"
                f"                    int pi = p0 + r_p;\n"
                f"                    if (pi < p_cnt) {{\n"
                f"                        int blk_id = p_idx_ptr[pi];\n"
                f"                        KV_smem[e] = KPool[(size_t)(kv_bh * num_kv + blk_id) * DK + kc * {dk_step} + c_p];\n"
                f"                    }} else {{ KV_smem[e] = ({mtype})0.0f; }}\n"
                f"                }}\n"
                f"                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                f"                auto tQ_s = tQ_full.slice(kc * {dk_step}, 0);\n"
                f"                tensor<threadgroup {mtype}, extents<int, {dk_step}, BN>, tensor_inline> tKp_s(KV_smem, extents<int, {dk_step}, BN>());\n"
                f"                opQK.run(tQ_s, tKp_s, cS);\n"
                f"                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                f"            }}"
            )
        k_pool_load = (
            f"""
            for (int e = (int)tid; e < BN * DK; e += 128) {{
                int r_p = e / DK;
                int c_p = e - r_p * DK;
                int pi = p0 + r_p;
                if (pi < p_cnt) {{
                    int blk_id = p_idx_ptr[pi];
                    KV_smem[e] = KPool[(size_t)(kv_bh * num_kv + blk_id) * DK + c_p];
                }} else {{
                    KV_smem[e] = ({mtype})0.0f;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
"""
            if num_k_steps == 1
            else ""
        )
        pool_loop = f"""
    threadgroup {mtype} KV_smem[{smem_alias_bytes}];
    threadgroup float p_logw[BN];
    const int p_cnt = PoolCnt[(size_t)by * num_qb + q_blk];
    const device int* p_idx_ptr = PoolIdx + ((size_t)by * num_qb + q_blk) * max_pool;

    for (int p0 = 0; p0 < p_cnt; p0 += BN) {{
        if ((int)tid < BN) {{
            int pi = p0 + (int)tid;
            if (pi < p_cnt) {{
                int blk_id = p_idx_ptr[pi];
                p_logw[tid] = PoolLogW[(size_t)kv_bh * num_kv + blk_id];
            }} else {{
                p_logw[tid] = {_MASK_VAL}f;
            }}
        }}
{k_pool_load}
        {qk_pool}

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {{
            if (cS.is_valid_element(i)) {{
                auto idx = cS.get_multidimensional_index(i);
                int pi = p0 + idx[0];
                int r_abs = q_row + (int)simd_id * BM_W + idx[1];
                bool ok = (pi < p_cnt) && (r_abs < lq_true);
                cS[i] = ok ? (cS[i] * scale_log2e + p_logw[idx[0]]) : {_MASK_VAL}f;
            }} else {{
                cS[i] = {_MASK_VAL}f;
            }}
        }}

        reduce_rows(cS, cRowMax, reduction_operation::max, {_MASK_VAL}f);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cM.get_capacity(); ++i) {{
            float m_old = cM[i], m_new = max(m_old, cRowMax[i]), a = exp2(m_old - m_new);
            cAlpha[i] = a; cM[i] = m_new;
            if (cM.is_valid_element(i)) row_alpha[(int)simd_id * BM_W + cM.get_multidimensional_index(i)[0]] = a;
        }}
        #pragma clang loop unroll(full)
        for (auto it = cS.begin(); it != cS.end(); ++it) {{
            auto m_it = cM.map_iterator(it);
            float p = exp2(*it - *m_it);
            *it = p;
            if (it.is_valid_element()) {{
                auto idx = it.get_multidimensional_index();
                P_smem[((int)simd_id * BM_W + idx[1]) * BN + idx[0]] = ({mtype})p;
            }}
        }}
        reduce_rows(cS, cRowSum, reduction_operation::sum, 0.0f);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cL.get_capacity(); ++i) cL[i] = cL[i] * cAlpha[i] + cRowSum[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Reuse KV_smem for VPool chunk [BN, DV_CHUNK]
        for (int e = (int)tid; e < BN * DV_CHUNK; e += 128) {{
            int r_p = e / DV_CHUNK;
            int c_p = e - r_p * DV_CHUNK;
            int pi = p0 + r_p;
            if (pi < p_cnt) {{
                int blk_id = p_idx_ptr[pi];
                KV_smem[e] = VPool[(size_t)(kv_bh * num_kv + blk_id) * DV + dv_base + c_p];
            }} else {{
                KV_smem[e] = ({mtype})0.0f;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {{
            if (cO.is_valid_element(i)) cO[i] *= row_alpha[cO.get_multidimensional_index(i)[1]];
        }}
        tensor<threadgroup {mtype}, extents<int, DV_CHUNK, BN>, tensor_inline> tVp(KV_smem, extents<int, DV_CHUNK, BN>());
        opPV.run(tP, tVp, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
"""
    else:
        pool_params = ""
        pool_loop = ""

    msl = f"""#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void {k_name}(
    device {mtype}* Q [[buffer(0)]],
    device {mtype}* K [[buffer(1)]],
    device {mtype}* V [[buffer(2)]],
    device {mtype}* O [[buffer(3)]],
    const device int* BlkIdx [[buffer(4)]],
    const device int* BlkCnt [[buffer(5)]],
    const device int* meta [[buffer(6)]],
    const device float* scale_buf [[buffer(7)]],
{pool_params}    uint tid [[thread_index_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {{
    constexpr int BM = {_BM};
    constexpr int BN = {_BN};
    constexpr int BM_W = 16;
    constexpr int DK = {dk};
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
    const int num_qb = meta[8];
    const int max_k = meta[9];
    const int max_pool = meta[10];
    const int is_causal = meta[11];
    const float scale_log2e = scale_buf[0];
    (void)num_kv; (void)max_pool;

    const int q_blk = (int)blockIdx.x;
    const int by = (int)blockIdx.y;
    const int dv_base = (int)blockIdx.z * DV_CHUNK;
    (void)dv_base;
    const int kv_bh = (by / hq) * hkv + (by % hq) / group_size;
    const int qb = by * stride_q;
    const int kb = kv_bh * stride_k;
    const int q_row = q_blk * BM;
    const int causal_off = lk_true - lq_true;

    threadgroup {mtype} P_smem[BM * BN];
    threadgroup float row_alpha[BM];
    threadgroup float row_inv_l[BM];

    {q_decl}
    using KType = {k_type};
    using PType = tensor<threadgroup {mtype}, extents<int, BN, BM>, tensor_inline>;
    using VType = {v_type};
    PType tP(P_smem, extents<int, BN, BM>());

    constexpr auto descQK = matmul2d_descriptor(BM_W, BN, {dk_step}, false, true, false, matmul2d_descriptor::mode::{qk_mode});
    constexpr auto descPV = matmul2d_descriptor(BM, DV_CHUNK, BN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroup> opQK;
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto cS = opQK.get_destination_cooperative_tensor<QType, KType, float>();
    auto cM = opQK.get_row_reduction_destination_cooperative_tensor<QType, KType, float>();
    auto cL = opQK.get_row_reduction_destination_cooperative_tensor<QType, KType, float>();
    auto cRowMax = opQK.get_row_reduction_destination_cooperative_tensor<QType, KType, float>();
    auto cRowSum = opQK.get_row_reduction_destination_cooperative_tensor<QType, KType, float>();
    auto cAlpha = opQK.get_row_reduction_destination_cooperative_tensor<QType, KType, float>();
    auto cO = opPV.get_destination_cooperative_tensor<PType, VType, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cM.get_capacity(); ++i) {{ cM[i] = {_M_INIT}f; cL[i] = 0.0f; }}
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {{ cO[i] = 0.0f; }}

    // Loop 1: Exact fine-grained routed KV blocks
    const int cnt = BlkCnt[(size_t)by * num_qb + q_blk];
    const device int* idx_ptr = BlkIdx + ((size_t)by * num_qb + q_blk) * max_k;

    for (int bi = 0; bi < cnt; ++bi) {{
        const int kv = idx_ptr[bi];
        const int kr = kv * BN;
        const bool need_mask = (kr + BN > lk_true) || (is_causal != 0 && (kr + BN - 1) > (q_row + causal_off));

        {v_fine}
        {qk_fine}

        if (!need_mask) {{
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cS.get_capacity(); ++i) {{
                cS[i] *= scale_log2e;
            }}
        }} else {{
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cS.get_capacity(); ++i) {{
                if (cS.is_valid_element(i)) {{
                    auto idx = cS.get_multidimensional_index(i);
                    int r_abs = q_row + (int)simd_id * BM_W + idx[1];
                    int c_abs = kr + idx[0];
                    int lim = (is_causal != 0) ? min(lk_true - 1, r_abs + causal_off) : (lk_true - 1);
                    bool ok = (r_abs < lq_true) && (c_abs <= lim);
                    cS[i] = ok ? (cS[i] * scale_log2e) : {_MASK_VAL}f;
                }} else {{
                    cS[i] = {_MASK_VAL}f;
                }}
            }}
        }}

        reduce_rows(cS, cRowMax, reduction_operation::max, {_MASK_VAL}f);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cM.get_capacity(); ++i) {{
            float m_old = cM[i], m_new = max(m_old, cRowMax[i]), a = exp2(m_old - m_new);
            cAlpha[i] = a; cM[i] = m_new;
            if (cM.is_valid_element(i)) row_alpha[(int)simd_id * BM_W + cM.get_multidimensional_index(i)[0]] = a;
        }}
        #pragma clang loop unroll(full)
        for (auto it = cS.begin(); it != cS.end(); ++it) {{
            auto m_it = cM.map_iterator(it);
            float p = exp2(*it - *m_it);
            *it = p;
            if (it.is_valid_element()) {{
                auto idx = it.get_multidimensional_index();
                P_smem[((int)simd_id * BM_W + idx[1]) * BN + idx[0]] = ({mtype})p;
            }}
        }}
        reduce_rows(cS, cRowSum, reduction_operation::sum, 0.0f);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cL.get_capacity(); ++i) cL[i] = cL[i] * cAlpha[i] + cRowSum[i];

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {{
            if (cO.is_valid_element(i)) cO[i] *= row_alpha[cO.get_multidimensional_index(i)[1]];
        }}
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
{pool_loop}

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cL.get_capacity(); ++i) {{
        if (cL.is_valid_element(i)) {{
            row_inv_l[(int)simd_id * BM_W + cL.get_multidimensional_index(i)[0]] = (cL[i] > 0.0f) ? (1.0f / cL[i]) : 0.0f;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device {mtype}* o_ptr = O + (size_t)(qb + q_row) * DV;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {{
        if (cO.is_valid_element(i)) {{
            auto idx = cO.get_multidimensional_index(i);
            int r_abs = q_row + idx[1];
            if (r_abs < lq_true) {{
                o_ptr[idx[1] * DV + {o_col}] = ({mtype})(cO[i] * row_inv_l[idx[1]]);
            }}
        }}
    }}
}}
"""
    kernel = MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=True
    )
    return kernel, dv_chunk


# =============================================================================
# 2. Metal 3 Portable Fallback & Block-Pooling Helpers
# =============================================================================


def _pool_blocks(x: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean-pool ``x: [B, H, L, D]`` over blocks of ``block_size`` and return ``(x_pool, block_lens)``."""
    b, h, l, d = x.shape
    num_blks = (l + block_size - 1) // block_size
    l_pad = num_blks * block_size
    lens = torch.full((num_blks,), block_size, device=x.device, dtype=torch.float32)
    if l_pad != l:
        lens[-1] = float(l - (num_blks - 1) * block_size)
        xp = F.pad(x, (0, 0, 0, l_pad - l))
    else:
        xp = x
    x_blk = xp.reshape(b, h, num_blks, block_size, d)
    x_pool = (x_blk.sum(dim=3, dtype=torch.float32) / lens.reshape(1, 1, num_blks, 1)).to(x.dtype).contiguous()
    return x_pool, lens


def _block_sparse_metal3_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    *,
    scale: float,
    is_causal: bool,
    k_pool: torch.Tensor | None = None,
    v_pool: torch.Tensor | None = None,
    pool_indices: torch.Tensor | None = None,
    pool_counts: torch.Tensor | None = None,
    pool_log_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact portable fallback for Metal 3 (M1–M4) using block-masked attention."""
    b, hq, lq, dk = q.shape
    _, hkv, lk, dv = v.shape
    num_qb = (lq + _BM - 1) // _BM
    num_kb = (lk + _BN - 1) // _BN
    group = hq // hkv

    out = torch.empty((b, hq, lq, dv), device=q.device, dtype=q.dtype)
    idx_cpu = block_indices.detach().cpu()
    cnt_cpu = block_counts.detach().cpu()
    has_pool = (
        k_pool is not None
        and v_pool is not None
        and pool_indices is not None
        and pool_counts is not None
        and pool_log_weights is not None
    )
    pidx_cpu = pool_indices.detach().cpu() if has_pool and pool_indices is not None else None
    pcnt_cpu = pool_counts.detach().cpu() if has_pool and pool_counts is not None else None

    for bi in range(b):
        for hi in range(hq):
            h_kv = hi // group
            for qb in range(num_qb):
                r0 = qb * _BM
                r1 = min(lq, r0 + _BM)
                q_s = q[bi, hi, r0:r1].float()  # [qr, dk]
                c = int(cnt_cpu[bi, hi, qb].item())
                k_parts = []
                v_parts = []
                bias_parts = []
                for j in range(c):
                    kb_i = int(idx_cpu[bi, hi, qb, j].item())
                    c0 = kb_i * _BN
                    c1 = min(lk, c0 + _BN)
                    k_parts.append(k[bi, h_kv, c0:c1].float())
                    v_parts.append(v[bi, h_kv, c0:c1].float())
                    if is_causal:
                        rows = torch.arange(r0, r1, device=q.device)[:, None] + (lk - lq)
                        cols = torch.arange(c0, c1, device=q.device)[None, :]
                        b_m = torch.where(cols <= rows, 0.0, float("-inf"))
                    else:
                        b_m = torch.zeros((r1 - r0, c1 - c0), device=q.device, dtype=torch.float32)
                    bias_parts.append(b_m)
                if has_pool and pidx_cpu is not None and pcnt_cpu is not None and k_pool is not None and v_pool is not None and pool_log_weights is not None:
                    pc = int(pcnt_cpu[bi, hi, qb].item())
                    if pc > 0:
                        p_ids = pidx_cpu[bi, hi, qb, :pc].to(q.device)
                        k_parts.append(k_pool[bi, h_kv, p_ids].float())
                        v_parts.append(v_pool[bi, h_kv, p_ids].float())
                        # pool_log_weights is in base-2; convert back to natural log for softmax
                        lw = pool_log_weights[bi, h_kv, p_ids] * 0.6931471805599453
                        bias_parts.append(lw.unsqueeze(0).expand(r1 - r0, -1))
                if not k_parts:
                    out[bi, hi, r0:r1] = 0
                else:
                    k_cat = torch.cat(k_parts, dim=0)
                    v_cat = torch.cat(v_parts, dim=0)
                    b_cat = torch.cat(bias_parts, dim=1)
                    sc = (q_s @ k_cat.t()) * scale + b_cat
                    out[bi, hi, r0:r1] = (F.softmax(sc, dim=-1) @ v_cat).to(q.dtype)
    return out


# =============================================================================
# 3. Public Functional APIs: block_sparse_attention, vsa2_attn, sol_attn
# =============================================================================


def block_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor | None = None,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    k_pool: torch.Tensor | None = None,
    v_pool: torch.Tensor | None = None,
    pool_indices: torch.Tensor | None = None,
    pool_counts: torch.Tensor | None = None,
    pool_log_weights: torch.Tensor | None = None,
    metal4: bool | None = None,
) -> torch.Tensor:
    """Block-sparse FlashAttention over 64-token blocks with optional compressed pooled tail.

    Args:
        q: ``(B, H_q, L_q, D_K)`` float16/bfloat16 MPS tensor.
        k: ``(B, H_kv, L_k, D_K)`` matching dtype MPS tensor.
        v: ``(B, H_kv, L_k, D_V)`` matching dtype MPS tensor.
        block_indices: ``(B, H_q, N_q, max_k)`` ``int32`` routed KV block indices in ``[0, N_k)``.
        block_counts: Optional ``(B, H_q, N_q)`` ``int32`` active block count per query block
            (defaults to ``max_k`` for all query blocks).
        k_pool, v_pool: Optional ``(B, H_kv, N_k, D)`` compressed block-mean KV tensors.
        pool_indices: Optional ``(B, H_q, N_q, max_pool)`` ``int32`` indices of pooled background blocks.
        pool_counts: Optional ``(B, H_q, N_q)`` ``int32`` active pooled block counts.
        pool_log_weights: Optional ``(B, H_kv, N_k)`` ``float32`` base-2 log block sizes (``log2(blk_len)``).
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be 4D tensors (B, H, L, D)")
    if q.dtype not in _DTYPE_MAP or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"Matching float16/bfloat16 required, got q={q.dtype}, k={k.dtype}, v={v.dtype}")

    b, hq, lq, dk_orig = q.shape
    _, hkv, lk, dv_orig = v.shape
    if k.shape != (b, hkv, lk, dk_orig):
        raise ValueError(f"Shape mismatch: q={q.shape}, k={k.shape}, v={v.shape}")
    if hq % hkv != 0:
        raise ValueError(f"H_q ({hq}) must be divisible by H_kv ({hkv})")

    num_qb = (lq + _BM - 1) // _BM
    num_kb = (lk + _BN - 1) // _BN
    idx_i32 = block_indices.to(device=q.device, dtype=torch.int32).contiguous()
    if idx_i32.shape[:3] != (b, hq, num_qb):
        raise ValueError(
            f"block_indices leading shape must be {(b, hq, num_qb)}, got {tuple(idx_i32.shape)}"
        )
    max_k = idx_i32.shape[3]
    if block_counts is None:
        cnt_i32 = torch.full((b, hq, num_qb), max_k, device=q.device, dtype=torch.int32)
    else:
        cnt_i32 = block_counts.to(device=q.device, dtype=torch.int32).contiguous()
        if cnt_i32.shape != (b, hq, num_qb):
            raise ValueError(f"block_counts must have shape {(b, hq, num_qb)}, got {tuple(cnt_i32.shape)}")

    if scale is None:
        scale = 1.0 / math.sqrt(dk_orig)

    has_pool = (
        k_pool is not None
        and v_pool is not None
        and pool_indices is not None
        and pool_counts is not None
        and pool_log_weights is not None
    )

    use_m4 = has_metal4_support() if metal4 is None else bool(metal4)
    if not use_m4:
        return _block_sparse_metal3_fallback(
            q, k, v, idx_i32, cnt_i32,
            scale=scale, is_causal=is_causal,
            k_pool=k_pool, v_pool=v_pool,
            pool_indices=pool_indices, pool_counts=pool_counts, pool_log_weights=pool_log_weights,
        )

    dk = ((dk_orig + 15) // 16) * 16
    dv = ((dv_orig + 31) // 32) * 32
    lq_pad = num_qb * _BM
    lk_pad = num_kb * _BN

    qc = F.pad(q, (0, dk - dk_orig, 0, lq_pad - lq)).contiguous() if (dk != dk_orig or lq_pad != lq) else q.contiguous()
    kc = F.pad(k, (0, dk - dk_orig, 0, lk_pad - lk)).contiguous() if (dk != dk_orig or lk_pad != lk) else k.contiguous()
    vc = F.pad(v, (0, dv - dv_orig, 0, lk_pad - lk)).contiguous() if (dv != dv_orig or lk_pad != lk) else v.contiguous()
    out_pad = torch.empty((b, hq, lq_pad, dv), device=q.device, dtype=q.dtype)

    max_pool = int(pool_indices.shape[3]) if has_pool and pool_indices is not None else 0
    kernel, dv_chunk = compile_sparse_mpp_attention_kernel(
        dk, dv, dtype=_DTYPE_MAP[q.dtype], has_pooled_tail=has_pool
    )
    meta = cached_int32_meta(
        hq, hkv, lq_pad, lk_pad, hq // hkv, num_kb, lk, lq, num_qb, max_k, max_pool, 1 if is_causal else 0
    )
    sc_buf = cached_float32_meta(float(scale * _LOG2E), 0.0)
    grid = (num_qb, b * hq, dv // dv_chunk)

    if has_pool:
        assert k_pool is not None and v_pool is not None and pool_indices is not None
        assert pool_counts is not None and pool_log_weights is not None
        kp_c = (F.pad(k_pool, (0, dk - dk_orig)) if dk != dk_orig else k_pool).to(q.dtype).contiguous()
        vp_c = (F.pad(v_pool, (0, dv - dv_orig)) if dv != dv_orig else v_pool).to(q.dtype).contiguous()
        pidx_c = pool_indices.to(device=q.device, dtype=torch.int32).contiguous()
        pcnt_c = pool_counts.to(device=q.device, dtype=torch.int32).contiguous()
        plw_c = pool_log_weights.to(device=q.device, dtype=torch.float32).contiguous()
        kernel.launch(
            qc.view(-1, dk), kc.view(-1, dk), vc.view(-1, dv), out_pad.view(-1, dv),
            idx_i32.reshape(-1), cnt_i32.reshape(-1), meta, sc_buf,
            kp_c.view(-1, dk), vp_c.view(-1, dv), pidx_c.reshape(-1), pcnt_c.reshape(-1), plw_c.reshape(-1),
            grid=grid,
        )
    else:
        kernel.launch(
            qc.view(-1, dk), kc.view(-1, dk), vc.view(-1, dv), out_pad.view(-1, dv),
            idx_i32.reshape(-1), cnt_i32.reshape(-1), meta, sc_buf,
            grid=grid,
        )

    if lq_pad == lq and dv == dv_orig:
        return out_pad
    return out_pad[:, :, :lq, :dv_orig].contiguous()


def _build_unselected_pool_indices(
    selected_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack unselected ``(B, H_q, N_q, N_k)`` bool entries into ``(pool_indices, pool_counts)``."""
    b, hq, num_qb, num_kb = selected_mask.shape
    unselected = ~selected_mask  # True for blocks to compress into pooled tail
    counts = unselected.sum(dim=-1, dtype=torch.int32)
    max_p = int(counts.max().item())
    if max_p == 0:
        return (
            torch.zeros((b, hq, num_qb, 1), device=selected_mask.device, dtype=torch.int32),
            counts,
        )
    # Sort True entries to the front via argsort on uint8 descending (fast vectorized on MPS!)
    order = torch.argsort(unselected.to(torch.int32), dim=-1, descending=True)
    return order[..., :max_p].to(torch.int32).contiguous(), counts.contiguous()


def vsa2_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    top_k: int = 16,
    scale: float | None = None,
    is_causal: bool = False,
    sink_blocks: int = 1,
    local_blocks: int = 1,
    compress_unselected: bool = False,
    metal4: bool | None = None,
) -> torch.Tensor:
    """VSA2 (Video Sparse Attention): Mean-pooled Top-K block routing + Metal 4 MPP sparse execution.

    Routes the ``top_k`` highest-scoring 64-token KV blocks per query block (optionally pinning
    leading ``sink_blocks`` and local diagonal ``local_blocks``). When ``compress_unselected=True``,
    folds all remaining unselected KV blocks as compressed block-mean tokens into the exact same
    online softmax denominator.
    """
    b, hq, lq, dk = q.shape
    _, hkv, lk, _ = k.shape
    if scale is None:
        scale = 1.0 / math.sqrt(dk)

    q_pool, _ = _pool_blocks(q, _BM)
    k_pool, k_lens = _pool_blocks(k, _BN)
    num_qb = q_pool.shape[2]
    num_kb = k_pool.shape[2]
    eff_k = min(max(1, int(top_k)), num_kb)

    # Coarse block importance scores [B, Hq, N_q, N_k]
    k_pool_rep = k_pool.repeat_interleave(hq // hkv, dim=1) if hq != hkv else k_pool
    scores = torch.matmul(q_pool.float(), k_pool_rep.float().transpose(-2, -1)) * scale

    qb_idx = torch.arange(num_qb, device=q.device)[:, None]
    kb_idx = torch.arange(num_kb, device=q.device)[None, :]
    if is_causal:
        # Causal upper block bound (bottom-right aligned)
        q_block_end_pos = ((qb_idx + 1) * _BM - 1).clamp(max=lq - 1) + (lk - lq)
        max_kb = (q_block_end_pos // _BN).clamp(min=-1)
        valid_kb = kb_idx <= max_kb
        scores = scores.masked_fill(~valid_kb[None, None, :, :], float("-inf"))
    else:
        valid_kb = torch.ones((num_qb, num_kb), device=q.device, dtype=torch.bool)

    # Boost forced sink & local blocks so they are always selected into top_k
    forced = torch.zeros((num_qb, num_kb), device=q.device, dtype=torch.bool)
    if sink_blocks > 0:
        forced |= (kb_idx < sink_blocks)
    if local_blocks > 0:
        # Map each q block to its corresponding diagonal k block
        q_center_kb = (qb_idx * _BM + (lk - lq if is_causal else 0)) // _BN
        forced |= ((kb_idx - q_center_kb).abs() <= (local_blocks - 1))
    forced &= valid_kb
    routing_scores = torch.where(forced[None, None, :, :], torch.full_like(scores, 1e9), scores)

    top_vals, top_idx = torch.topk(routing_scores, k=eff_k, dim=-1, sorted=False)
    valid_sel = torch.isfinite(top_vals)
    # Compact valid indices (relevant when causal query block has < eff_k valid KV blocks)
    if is_causal:
        cnt = valid_sel.sum(dim=-1, dtype=torch.int32)
        order = torch.argsort(valid_sel.to(torch.int32), dim=-1, descending=True)
        blk_idx = torch.gather(top_idx, -1, order).to(torch.int32).contiguous()
    else:
        cnt = torch.full((b, hq, num_qb), eff_k, device=q.device, dtype=torch.int32)
        blk_idx = top_idx.to(torch.int32).contiguous()

    if not compress_unselected or eff_k >= num_kb:
        return block_sparse_attention(
            q, k, v, blk_idx, cnt, scale=scale, is_causal=is_causal, metal4=metal4
        )

    v_pool, _ = _pool_blocks(v, _BN)
    sel_mask = torch.zeros((b, hq, num_qb, num_kb), device=q.device, dtype=torch.bool)
    sel_mask.scatter_(-1, top_idx.clamp(min=0, max=num_kb - 1), valid_sel)
    # Never compress invalid future causal blocks
    bg_mask = valid_kb[None, None, :, :] & (~sel_mask)
    pool_idx, pool_cnt = _build_unselected_pool_indices(~bg_mask)
    pool_logw = torch.log2(k_lens).reshape(1, 1, num_kb).expand(b, hkv, num_kb).contiguous()

    return block_sparse_attention(
        q, k, v, blk_idx, cnt,
        scale=scale, is_causal=is_causal,
        k_pool=k_pool, v_pool=v_pool,
        pool_indices=pool_idx, pool_counts=pool_cnt, pool_log_weights=pool_logw,
        metal4=metal4,
    )


def sol_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    top_p: float = 0.9,
    tau: float | None = None,
    min_blocks: int = 2,
    max_blocks: int | None = None,
    scale: float | None = None,
    is_causal: bool = False,
    use_pooled_tail: bool = True,
    metal4: bool | None = None,
) -> torch.Tensor:
    """Sol-Attn: Dynamic probability-threshold / cumulative-mass (``top_p``) sparse attention + pooled tail.

    Routes fine-grained 64-token KV blocks per ``(B, H_q, q_blk)`` until cumulative coarse softmax
    mass reaches ``top_p`` (or block probability ``>= tau`` when ``tau`` is given), and folds all
    remaining non-routed blocks as size-weighted compressed pooled tokens into the exact same
    online softmax denominator.
    """
    b, hq, lq, dk = q.shape
    _, hkv, lk, _ = k.shape
    if scale is None:
        scale = 1.0 / math.sqrt(dk)

    q_pool, _ = _pool_blocks(q, _BM)
    k_pool, k_lens = _pool_blocks(k, _BN)
    num_qb = q_pool.shape[2]
    num_kb = k_pool.shape[2]

    k_pool_rep = k_pool.repeat_interleave(hq // hkv, dim=1) if hq != hkv else k_pool
    scores = torch.matmul(q_pool.float(), k_pool_rep.float().transpose(-2, -1)) * scale
    # Add log(block_len) so coarse probabilities match full-token block weights
    scores = scores + torch.log(k_lens).reshape(1, 1, 1, num_kb)

    qb_idx = torch.arange(num_qb, device=q.device)[:, None]
    kb_idx = torch.arange(num_kb, device=q.device)[None, :]
    if is_causal:
        q_block_end_pos = ((qb_idx + 1) * _BM - 1).clamp(max=lq - 1) + (lk - lq)
        max_kb = (q_block_end_pos // _BN).clamp(min=-1)
        valid_kb = kb_idx <= max_kb
        scores = scores.masked_fill(~valid_kb[None, None, :, :], float("-inf"))
    else:
        valid_kb = torch.ones((num_qb, num_kb), device=q.device, dtype=torch.bool)

    probs = F.softmax(scores, dim=-1)
    sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)

    if tau is not None:
        keep_sorted = sorted_p >= float(tau)
    else:
        # Keep blocks until cumulative probability reaches top_p (inclusive of the crossing block)
        cum_before = torch.cumsum(sorted_p, dim=-1) - sorted_p
        keep_sorted = cum_before < float(top_p)

    # Enforce min_blocks & optional max_blocks and mask out invalid causal blocks
    rank = torch.arange(num_kb, device=q.device).reshape(1, 1, 1, num_kb)
    valid_sorted = torch.gather(valid_kb[None, None, :, :].expand(b, hq, num_qb, num_kb), -1, sorted_idx)
    keep_sorted = (keep_sorted | (rank < int(min_blocks))) & valid_sorted
    if max_blocks is not None:
        keep_sorted &= (rank < int(max_blocks))

    cnt = keep_sorted.sum(dim=-1, dtype=torch.int32)
    max_k = max(1, int(cnt.max().item()))
    blk_idx = sorted_idx[..., :max_k].to(torch.int32).contiguous()

    if not use_pooled_tail:
        return block_sparse_attention(
            q, k, v, blk_idx, cnt, scale=scale, is_causal=is_causal, metal4=metal4
        )

    # Unselected valid blocks become the compressed pooled tail!
    unselected_sorted = valid_sorted & (~keep_sorted)
    pool_cnt = unselected_sorted.sum(dim=-1, dtype=torch.int32)
    max_p = int(pool_cnt.max().item())
    if max_p == 0:
        return block_sparse_attention(
            q, k, v, blk_idx, cnt, scale=scale, is_causal=is_causal, metal4=metal4
        )

    v_pool, _ = _pool_blocks(v, _BN)
    p_order = torch.argsort(unselected_sorted.to(torch.int32), dim=-1, descending=True)
    pool_idx = torch.gather(sorted_idx, -1, p_order)[..., :max_p].to(torch.int32).contiguous()
    pool_logw = torch.log2(k_lens).reshape(1, 1, num_kb).expand(b, hkv, num_kb).contiguous()

    return block_sparse_attention(
        q, k, v, blk_idx, cnt,
        scale=scale, is_causal=is_causal,
        k_pool=k_pool, v_pool=v_pool,
        pool_indices=pool_idx, pool_counts=pool_cnt, pool_log_weights=pool_logw,
        metal4=metal4,
    )


__all__ = [
    "block_sparse_attention",
    "compile_sparse_mpp_attention_kernel",
    "sol_attn",
    "vsa2_attn",
]
