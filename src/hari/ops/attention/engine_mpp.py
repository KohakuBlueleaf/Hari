"""Engine B: Metal 4 native Hybrid MPP FlashAttention (BM=64, BN=64, 4 warps, 8 KB P_smem)."""

from __future__ import annotations

from hari.runtime import MetalDynamicKernel
from .common import _BM, _BN, _LOG2E, _MASK_VAL, _M_INIT, _THREADS


def _build_mpp_hybrid(
    head_dim_k: int,
    head_dim_v: int,
    *,
    dtype: str,
    masked: int | bool,
) -> tuple[MetalDynamicKernel, int]:
    """Engine B: Metal 4 Hybrid MPP FlashAttention (BM=64, BN=64, W=4, 0 S_smem, 8 KB P_smem).

    - ``masked=0`` ("clean"): branch-free main loop used by 64-aligned Dense AND
      64-aligned Block-Causal (with tile-level early skip & reverse scheduling).
    - ``masked=1`` ("causal"): ultra-low-register Causal / non-64-aligned Block-Causal / tail
      shader (~50 TF on 8K Causal).
    - ``masked=2`` ("swa_varlen"): unified dynamic shader handling Sliding Window + Sink Tokens
      and Varlen / Document Packing with exact 3-segment dead-gap skipping.
    """
    mask_tier = int(masked)
    mtype = "half" if dtype == "float16" else "bfloat"
    DK = head_dim_k
    DV = head_dim_v
    bm = _BM
    bn = _BN
    warps = 4
    threads = warps * 32
    bm_w = bm // warps  # 16 rows/warp

    dv_chunk = 256 if (DV > 256 and DV % 256 == 0) else (128 if (DV > 128 and DV % 128 == 0) else DV)
    num_dv_chunks = DV // dv_chunk

    if DK <= 256:
        dk_step = DK
    elif DK % 192 == 0:
        dk_step = 192
    elif DK % 128 == 0:
        dk_step = 128
    else:
        dk_step = 64
    num_k_steps = DK // dk_step
    qk_mode = "multiply" if num_k_steps == 1 else "multiply_accumulate"

    if num_k_steps == 1:
        q_decl = (
            f"using QType = tensor<device {mtype}, extents<int, DK, BM_W>, tensor_inline>;\n"
            f"    QType tQ(Q + (size_t)(qb + q_row + (int)simd_id * BM_W) * DK, extents<int, DK, BM_W>());"
        )
        k_type = f"tensor<device {mtype}, extents<int, DK, BN>, tensor_inline>"
        qk_body = (
            f"tensor<device {mtype}, extents<int, DK, BN>, tensor_inline> tK(k_ptr, extents<int, DK, BN>());\n"
            f"        opQK.run(tQ, tK, cS);"
        )
    else:
        q_decl = (
            f"using QFullType = tensor<device {mtype}, extents<int, DK, BM_W>, tensor_inline>;\n"
            f"    QFullType tQ_full(Q + (size_t)(qb + q_row + (int)simd_id * BM_W) * DK, extents<int, DK, BM_W>());\n"
            f"    auto tQ_0 = tQ_full.slice(0, 0);\n"
            f"    using QType = decltype(tQ_0);"
        )
        k_type = f"decltype(tensor<device {mtype}, extents<int, DK, BN>, tensor_inline>(K, extents<int, DK, BN>()).slice(0, 0))"
        qk_body = (
            f"#pragma clang loop unroll(full)\n"
            f"        for (uint16_t i = 0; i < cS.get_capacity(); ++i) cS[i] = 0.0f;\n"
            f"        tensor<device {mtype}, extents<int, DK, BN>, tensor_inline> tK_full(k_ptr, extents<int, DK, BN>());\n"
            f"        for (int kc = 0; kc < {num_k_steps}; ++kc) {{\n"
            f"            auto tQ_s = tQ_full.slice(kc * {dk_step}, 0);\n"
            f"            auto tK_s = tK_full.slice(kc * {dk_step}, 0);\n"
            f"            opQK.run(tQ_s, tK_s, cS);\n"
            f"        }}"
        )

    if num_dv_chunks == 1:
        v_type = f"tensor<device {mtype}, extents<int, DV, BN>, tensor_inline>"
        v_make = "VType tV(v_ptr, extents<int, DV, BN>());"
        o_store_offset = "idx[1] * DV + idx[0]"
    else:
        v_type = f"decltype(tensor<device {mtype}, extents<int, DV, BN>, tensor_inline>(V, extents<int, DV, BN>()).slice(0, 0))"
        v_make = f"auto tV = tensor<device {mtype}, extents<int, DV, BN>, tensor_inline>(v_ptr, extents<int, DV, BN>()).slice(dv_base, 0);"
        o_store_offset = "idx[1] * DV + dv_base + idx[0]"

    if mask_tier == 0:
        # Clean fast path: handles 64-aligned Dense AND 64-aligned Block-Causal (batched only)
        addr_code = """
    const int bx_eff = (mask_mode != 0) ? (num_q_blocks - 1 - (int)blockIdx.x) : (int)blockIdx.x;
    const int by = (int)blockIdx.y;
    const int qb = by * stride_q;
    const int kb = ((by / hq) * hkv + (by % hq) / group_size) * stride_k;
    const int q_row = bx_eff * BM;
    const int kv_end = (mask_mode == 2)
        ? min(num_kv_meta, (((q_row + causal_off_meta) / blk_size + 1) * blk_size) / BN)
        : num_kv_meta;
"""
        loop_code = f"""
    for (int kv = 0; kv < kv_end; ++kv) {{
        const int kr = kv * BN;
        device {mtype}* k_ptr = K + (size_t)(kb + kr) * DK;
        device {mtype}* v_ptr = V + (size_t)(kb + kr) * DV;
        {v_make}
        {qk_body}

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {{
            cS[i] *= scale_log2e;
        }}

        reduce_rows(cS, cRowMax, reduction_operation::max, {_MASK_VAL}f);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cM.get_capacity(); ++i) {{
            float m_old = cM[i];
            float m_new = max(m_old, cRowMax[i]);
            float a = exp2(m_old - m_new);
            cAlpha[i] = a;
            cM[i] = m_new;
            if (cM.is_valid_element(i)) {{
                auto idx = cM.get_multidimensional_index(i);
                row_alpha[(int)simd_id * BM_W + idx[0]] = a;
            }}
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
        for (uint16_t i = 0; i < cL.get_capacity(); ++i) {{
            cL[i] = cL[i] * cAlpha[i] + cRowSum[i];
        }}

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {{
            if (cO.is_valid_element(i)) {{
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= row_alpha[idx[1]];
            }}
        }}

        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
"""
        store_guard = ""
    elif mask_tier == 1:
        # Fast Causal / arbitrary Block-Causal / tail shader (no SWA or Varlen register overhead):
        # Precomputes row_max_k[BM] once (0 divisions in loops), runs branch-free [0, kv_full_end)
        # followed by compact masked tail [kv_full_end, kv_end).
        addr_code = """
    const int bx_eff = (mask_mode != 0) ? (num_q_blocks - 1 - (int)blockIdx.x) : (int)blockIdx.x;
    const int by = (int)blockIdx.y;
    const int qb = by * stride_q;
    const int kb = ((by / hq) * hkv + (by % hq) / group_size) * stride_k;
    const int q_row = bx_eff * BM;

    threadgroup int row_max_k[BM];
    if ((int)threadIdx.x < BM) {
        int r_abs = q_row + (int)threadIdx.x;
        row_max_k[threadIdx.x] = __tl_max_k(r_abs, mask_mode, blk_size, causal_off_meta, lk_true_meta, -1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int max_k_lo = row_max_k[0];
    const int max_k_hi = row_max_k[BM - 1];
    const int kv_end = (max_k_hi < 0) ? 0 : min(num_kv_meta, (max_k_hi / BN) + 1);
    const int kv_full_end = (max_k_lo < 0) ? 0 : min(kv_end, (max_k_lo + 1) / BN);
    const int w_row_base = (int)simd_id * BM_W;
"""
        loop_code = f"""
    // 1. Branch-free full-speed loop over [0, kv_full_end)
    for (int kv = 0; kv < kv_full_end; ++kv) {{
        const int kr = kv * BN;
        device {mtype}* k_ptr = K + (size_t)(kb + kr) * DK;
        device {mtype}* v_ptr = V + (size_t)(kb + kr) * DV;
        {v_make}
        {qk_body}

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {{
            cS[i] *= scale_log2e;
        }}

        reduce_rows(cS, cRowMax, reduction_operation::max, {_MASK_VAL}f);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cM.get_capacity(); ++i) {{
            float m_old = cM[i];
            float m_new = max(m_old, cRowMax[i]);
            float a = exp2(m_old - m_new);
            cAlpha[i] = a;
            cM[i] = m_new;
            if (cM.is_valid_element(i)) {{
                auto idx = cM.get_multidimensional_index(i);
                row_alpha[(int)simd_id * BM_W + idx[0]] = a;
            }}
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
        for (uint16_t i = 0; i < cL.get_capacity(); ++i) {{
            cL[i] = cL[i] * cAlpha[i] + cRowSum[i];
        }}

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {{
            if (cO.is_valid_element(i)) {{
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= row_alpha[idx[1]];
            }}
        }}

        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    // 2. Masked diagonal / tail loop over [kv_full_end, kv_end)
    for (int kv = kv_full_end; kv < kv_end; ++kv) {{
        const int kr = kv * BN;
        device {mtype}* k_ptr = K + (size_t)(kb + kr) * DK;
        device {mtype}* v_ptr = V + (size_t)(kb + kr) * DV;
        {v_make}
        {qk_body}

        #pragma clang loop unroll(full)
        for (auto it = cS.begin(); it != cS.end(); ++it) {{
            if (it.is_valid_element()) {{
                auto idx = it.get_multidimensional_index();
                int c_abs = kr + idx[0];
                int lim = row_max_k[w_row_base + idx[1]];
                *it = (c_abs <= lim) ? ((*it) * scale_log2e) : {_MASK_VAL}f;
            }}
        }}

        reduce_rows(cS, cRowMax, reduction_operation::max, {_MASK_VAL}f);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cM.get_capacity(); ++i) {{
            float m_old = cM[i];
            float m_new = max(m_old, cRowMax[i]);
            float a = exp2(m_old - m_new);
            cAlpha[i] = a;
            cM[i] = m_new;
            if (cM.is_valid_element(i)) {{
                auto idx = cM.get_multidimensional_index(i);
                row_alpha[(int)simd_id * BM_W + idx[0]] = a;
            }}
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
        for (uint16_t i = 0; i < cL.get_capacity(); ++i) {{
            cL[i] = cL[i] * cAlpha[i] + cRowSum[i];
        }}

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {{
            if (cO.is_valid_element(i)) {{
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= row_alpha[idx[1]];
            }}
        }}

        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
"""
        store_guard = ""
    else:
        # Unified dynamic masked path (Causal, arbitrary Block-Causal, SWA + Sink, tails, AND Varlen):
        # Exploits online-softmax commutativity:
        #   1. Branch-free full-speed loop over all interior visible blocks [kv_full_start, kv_full_end)
        #   2. Single compact masked loop over sink + left/right boundary segments (skipping dead gaps!)
        addr_code = """
    const int by = (int)blockIdx.y;
    int qb, kb, q_row, lq_doc, lk_doc, num_kv, causal_off;
    if (is_varlen != 0) {
        const int tidx = (int)blockIdx.x * 5;
        const int q_doc_start = tile_desc[tidx + 0];
        lq_doc = tile_desc[tidx + 1];
        const int k_doc_start = tile_desc[tidx + 2];
        lk_doc = tile_desc[tidx + 3];
        const int local_bx = tile_desc[tidx + 4];
        qb = by * stride_q + q_doc_start;
        kb = (by / group_size) * stride_k + k_doc_start;
        q_row = local_bx * BM;
        num_kv = (lk_doc + BN - 1) / BN;
        causal_off = (causal_off_meta != 0) ? (lk_doc - lq_doc) : 0;
    } else {
        const int bx_eff = (mask_mode != 0) ? (num_q_blocks - 1 - (int)blockIdx.x) : (int)blockIdx.x;
        qb = by * stride_q;
        kb = ((by / hq) * hkv + (by % hq) / group_size) * stride_k;
        q_row = bx_eff * BM;
        lq_doc = lq_true_meta;
        lk_doc = lk_true_meta;
        num_kv = num_kv_meta;
        causal_off = causal_off_meta;
    }

    threadgroup int row_min_k[BM];
    threadgroup int row_max_k[BM];
    threadgroup int tg_plan[8];
    if ((int)threadIdx.x < BM) {
        int r_abs = q_row + (int)threadIdx.x;
        row_min_k[threadIdx.x] = __tl_min_k(r_abs, causal_off, win_left);
        row_max_k[threadIdx.x] = __tl_max_k(r_abs, mask_mode, blk_size, causal_off, lk_doc, win_right);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((int)threadIdx.x == 0) {
        int r_hi_local = min(BM - 1, max(0, lq_doc - 1 - q_row));
        int max_k_lo = row_max_k[0];
        int max_k_hi = row_max_k[r_hi_local];
        int min_k_lo = row_min_k[0];
        int min_k_hi = row_min_k[r_hi_local];

        int kv_end = (max_k_hi < 0) ? 0 : min(num_kv, (max_k_hi / BN) + 1);
        int kv_win_start = min(kv_end, min_k_lo / BN);
        int kv_sink_blocks = (sink_n > 0) ? ((sink_n + BN - 1) / BN) : 0;
        int kv_sink_hi = min(kv_win_start, kv_sink_blocks);

        int kv_full_s_raw = max(kv_win_start, (min_k_hi + BN - 1) / BN);
        int kv_full_e_raw = (max_k_lo < 0) ? 0 : min(kv_end, (max_k_lo + 1) / BN);
        bool has_full = (kv_full_s_raw < kv_full_e_raw);
        int kv_full_start = has_full ? kv_full_s_raw : kv_win_start;
        int kv_full_end = has_full ? kv_full_e_raw : kv_win_start;

        tg_plan[0] = kv_full_start;
        tg_plan[1] = kv_full_end;
        tg_plan[2] = 0;
        tg_plan[3] = kv_sink_hi;
        tg_plan[4] = kv_win_start;
        tg_plan[5] = kv_full_start;
        tg_plan[6] = kv_full_end;
        tg_plan[7] = kv_end;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int w_row_base = (int)simd_id * BM_W;
"""
        loop_code = f"""
    // 1. Fast branch-free main loop over all 100%-unmasked interior KV blocks
    for (int kv = tg_plan[0]; kv < tg_plan[1]; ++kv) {{
        const int kr = kv * BN;
        device {mtype}* k_ptr = K + (size_t)(kb + kr) * DK;
        device {mtype}* v_ptr = V + (size_t)(kb + kr) * DV;
        {v_make}
        {qk_body}

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {{
            cS[i] *= scale_log2e;
        }}

        reduce_rows(cS, cRowMax, reduction_operation::max, {_MASK_VAL}f);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cM.get_capacity(); ++i) {{
            float m_old = cM[i];
            float m_new = max(m_old, cRowMax[i]);
            float a = exp2(m_old - m_new);
            cAlpha[i] = a;
            cM[i] = m_new;
            if (cM.is_valid_element(i)) {{
                auto idx = cM.get_multidimensional_index(i);
                row_alpha[(int)simd_id * BM_W + idx[0]] = a;
            }}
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
        for (uint16_t i = 0; i < cL.get_capacity(); ++i) {{
            cL[i] = cL[i] * cAlpha[i] + cRowSum[i];
        }}

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {{
            if (cO.is_valid_element(i)) {{
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= row_alpha[idx[1]];
            }}
        }}

        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    // 2. Compact masked loop for sink + left/right boundary blocks (skips dead gaps completely!)
    for (int seg = 0; seg < 3; ++seg) {{
        for (int kv = tg_plan[2 + seg * 2]; kv < tg_plan[3 + seg * 2]; ++kv) {{
            const int kr = kv * BN;
            device {mtype}* k_ptr = K + (size_t)(kb + kr) * DK;
            device {mtype}* v_ptr = V + (size_t)(kb + kr) * DV;
            {v_make}
            {qk_body}

            #pragma clang loop unroll(full)
            for (auto it = cS.begin(); it != cS.end(); ++it) {{
                if (it.is_valid_element()) {{
                    auto idx = it.get_multidimensional_index();
                    int rl = w_row_base + idx[1];
                    int c_abs = kr + idx[0];
                    bool ok = (c_abs <= row_max_k[rl]) && (c_abs >= row_min_k[rl] || c_abs < sink_n);
                    *it = ok ? ((*it) * scale_log2e) : {_MASK_VAL}f;
                }}
            }}

            reduce_rows(cS, cRowMax, reduction_operation::max, {_MASK_VAL}f);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cM.get_capacity(); ++i) {{
                float m_old = cM[i];
                float m_new = max(m_old, cRowMax[i]);
                float a = exp2(m_old - m_new);
                cAlpha[i] = a;
                cM[i] = m_new;
                if (cM.is_valid_element(i)) {{
                    auto idx = cM.get_multidimensional_index(i);
                    row_alpha[(int)simd_id * BM_W + idx[0]] = a;
                }}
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
            for (uint16_t i = 0; i < cL.get_capacity(); ++i) {{
                cL[i] = cL[i] * cAlpha[i] + cRowSum[i];
            }}

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {{
                if (cO.is_valid_element(i)) {{
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= row_alpha[idx[1]];
                }}
            }}

            opPV.run(tP, tV, cO);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
"""
        store_guard = "if (q_row + idx[1] < lq_doc) "

    msl = f"""#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

static inline int __tl_max_k(int r, int mask_mode, int blk, int offset, int lk_true, int win_right) {{
    int lim = lk_true - 1;
    if (lim < 0) return -1;
    int pos = r + offset;
    if (mask_mode == 1) {{
        if (pos < 0) return -1;
        if (pos < lim) lim = pos;
    }} else if (mask_mode == 2) {{
        if (pos < 0) return -1;
        int blim = ((pos / blk) + 1) * blk - 1;
        if (blim < lim) lim = blim;
    }}
    if (win_right >= 0) {{
        int wr = pos + win_right;
        if (wr < 0) return -1;
        if (wr < lim) lim = wr;
    }}
    return lim;
}}

static inline int __tl_min_k(int r, int offset, int win_left) {{
    if (win_left < 0) return 0;
    int wl = r + offset - win_left;
    return wl > 0 ? wl : 0;
}}

[[kernel, max_total_threads_per_threadgroup({threads})]]
void flash_attn_mpp_hybrid_kernel(
    device {mtype}* __restrict Q [[buffer(0)]],
    device {mtype}* __restrict K [[buffer(1)]],
    device {mtype}* __restrict V [[buffer(2)]],
    device {mtype}* __restrict O [[buffer(3)]],
    const device int* __restrict meta [[buffer(4)]],
    const device float* __restrict scale_buf [[buffer(5)]],
    const device int* __restrict tile_desc [[buffer(6)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {{
    constexpr int BM = {bm};
    constexpr int BM_W = {bm_w};
    constexpr int BN = {bn};
    constexpr int DK = {DK};
    constexpr int DK_STEP = {dk_step};
    constexpr int DV = {DV};
    constexpr int DV_CHUNK = {dv_chunk};
    constexpr int W = {warps};
    (void)lane_id;
    (void)threadIdx;
    (void)tile_desc;

    const int hq = meta[0];
    const int hkv = meta[1];
    const int stride_q = meta[2];
    const int stride_k = meta[3];
    const int group_size = meta[4];
    const int num_kv_meta = meta[5];
    const int lk_true_meta = meta[6];
    const int lq_true_meta = meta[7];
    const int mask_mode = meta[8];
    const int blk_size = meta[9];
    const int causal_off_meta = meta[10];
    const int num_q_blocks = meta[11];
    const int win_left = meta[12];
    const int win_right = meta[13];
    const int sink_n = meta[14];
    const int is_varlen = meta[15];
    (void)lk_true_meta;
    (void)lq_true_meta;
    (void)win_left;
    (void)win_right;
    (void)sink_n;
    (void)is_varlen;
    const float scale_log2e = scale_buf[0];

    {"const int dv_base = (int)blockIdx.z * DV_CHUNK;" if num_dv_chunks > 1 else ""}
    {addr_code}

    constexpr auto descQK = matmul2d_descriptor(BM_W, BN, DK_STEP, false, true, false, matmul2d_descriptor::mode::{qk_mode});
    matmul2d<descQK, execution_simdgroup> opQK;

    constexpr auto descPV = matmul2d_descriptor(BM, DV_CHUNK, BN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<W>> opPV;

    {q_decl}
    using KType = {k_type};
    using VType = {v_type};

    threadgroup {mtype} P_smem[BM * BN];
    threadgroup float row_alpha[BM];
    threadgroup float row_l_tg[BM];
    tensor<threadgroup {mtype}, extents<int, BN, BM>, tensor_inline> tP(P_smem, extents<int, BN, BM>());

    auto cS = opQK.get_destination_cooperative_tensor<QType, KType, float>();
    auto cRowMax = opQK.get_row_reduction_destination_cooperative_tensor<QType, KType, float>();
    auto cRowSum = opQK.get_row_reduction_destination_cooperative_tensor<QType, KType, float>();
    auto cM = opQK.get_row_reduction_destination_cooperative_tensor<QType, KType, float>();
    auto cL = opQK.get_row_reduction_destination_cooperative_tensor<QType, KType, float>();
    auto cAlpha = opQK.get_row_reduction_destination_cooperative_tensor<QType, KType, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cM.get_capacity(); ++i) {{
        cM[i] = {_M_INIT}f;
        cL[i] = 0.0f;
    }}

    auto cO = opPV.get_destination_cooperative_tensor<
        tensor<threadgroup {mtype}, extents<int, BN, BM>, tensor_inline>,
        VType, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {{
        cO[i] = 0.0f;
    }}

    {loop_code}

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cL.get_capacity(); ++i) {{
        if (cL.is_valid_element(i)) {{
            auto idx = cL.get_multidimensional_index(i);
            row_l_tg[(int)simd_id * BM_W + idx[0]] = (cL[i] > 0.0f) ? (1.0f / cL[i]) : 0.0f;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device {mtype}* o_ptr = O + (size_t)(qb + q_row) * DV;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {{
        if (cO.is_valid_element(i)) {{
            auto idx = cO.get_multidimensional_index(i);
            {store_guard}o_ptr[{o_store_offset}] = ({mtype})(cO[i] * row_l_tg[idx[1]]);
        }}
    }}
}}
"""
    runner = MetalDynamicKernel.from_msl(
        msl,
        kernel_name="flash_attn_mpp_hybrid_kernel",
        block_size=(threads, 1, 1),
    )
    return runner, dv_chunk


