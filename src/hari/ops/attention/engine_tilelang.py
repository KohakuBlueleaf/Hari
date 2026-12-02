"""Engine A: Pure TileLang zero-SMEM / zero-barrier Metal 4 FlashAttention (D_V <= 64 or 96)."""

# NOTE: Do NOT add `from __future__ import annotations` in TileLang kernel modules.

import tilelang.language as T
import tilelang.metal.language as MT

from hari.runtime import MetalDynamicKernel
from .common import _BM, _BN, _LOG2E, _MASK_VAL, _M_INIT, _PCT_MACROS, _THREADS, _VIRTUAL_ROWS


def _build_tilelang_zero_smem(
    head_dim_k: int,
    head_dim_v: int,
    *,
    dtype: str,
    metal4: bool,
) -> tuple[MetalDynamicKernel, int]:
    """Engine A: Pure TileLang 0-SMEM, 0-Barrier FlashAttention (Dense/Causal/Block-Causal/SWA/Varlen)."""
    DK = head_dim_k
    DV = head_dim_v
    dk_tiles = DK // 16
    dk_pairs = DK // 32
    dk_has_odd16 = (DK % 32) != 0
    dv_tiles = DV // 32
    o_elems = dv_tiles * 16

    o_in_pct = (DV == 64)
    preload_q = (DV == 64 and DK <= 64)
    prescale_q = preload_q
    c_tiles = 4 if o_in_pct else 2

    @T.prim_func
    def flash_attn_zero_smem(
        Q: T.Tensor((_VIRTUAL_ROWS, DK), dtype),
        K: T.Tensor((_VIRTUAL_ROWS, DK), dtype),
        V: T.Tensor((_VIRTUAL_ROWS, DV), dtype),
        O: T.Tensor((_VIRTUAL_ROWS, DV), dtype),
        meta: T.Tensor((16,), "int32"),
        scale_buf: T.Tensor((1,), "float32"),
        tile_desc: T.Tensor((_VIRTUAL_ROWS, 5), "int32"),
    ):
        with T.Kernel(65535, 65535, 1, threads=_THREADS) as (bx, by, bz):
            tid = T.get_thread_binding()
            warp_id = tid // 32
            lane = tid % 32
            qid = lane // 4
            base_row = (qid & 4) | ((lane >> 1) & 3)
            base_col = ((qid & 2) | (lane & 1)) * 4

            hq = meta[0]
            hkv = meta[1]
            stride_q = meta[2]
            stride_k = meta[3]
            group_size = meta[4]
            num_kv_meta = meta[5]
            lk_true_meta = meta[6]
            lq_true_meta = meta[7]
            mask_mode = meta[8]
            blk_size = meta[9]
            causal_off_meta = meta[10]
            num_q_blocks = meta[11]
            win_left = meta[12]
            win_right = meta[13]
            sink_n = meta[14]
            is_varlen = meta[15]
            scale_log2e = scale_buf[0]

            # Resolve document offsets & lengths (unified batched + varlen)
            doc_info = T.alloc_local((7,), "int32")
            if is_varlen != 0:
                q_doc_start = tile_desc[bx, 0]
                lq_doc = tile_desc[bx, 1]
                k_doc_start = tile_desc[bx, 2]
                lk_doc = tile_desc[bx, 3]
                local_bx = tile_desc[bx, 4]
                doc_info[0] = by * stride_q + q_doc_start
                doc_info[1] = (by // group_size) * stride_k + k_doc_start
                doc_info[2] = local_bx * _BM + warp_id * 16
                doc_info[3] = lq_doc
                doc_info[4] = lk_doc
                doc_info[5] = (lk_doc + _BN - 1) // _BN
                doc_info[6] = T.if_then_else(causal_off_meta != 0, lk_doc - lq_doc, 0)
            else:
                bx_eff = T.if_then_else(mask_mode != 0, num_q_blocks - 1 - bx, bx)
                doc_info[0] = by * stride_q
                doc_info[1] = ((by // hq) * hkv + (by % hq) // group_size) * stride_k
                doc_info[2] = bx_eff * _BM + warp_id * 16
                doc_info[3] = lq_true_meta
                doc_info[4] = lk_true_meta
                doc_info[5] = num_kv_meta
                doc_info[6] = causal_off_meta

            qb = doc_info[0]
            kb = doc_info[1]
            q_row = doc_info[2]
            lq_doc = doc_info[3]
            lk_doc = doc_info[4]
            num_kv = doc_info[5]
            causal_off = doc_info[6]

            # Store warp bounds in local scalar slots to prevent TVM TIR expression-tree explosion
            w_cfg = T.alloc_local((10,), "int32")
            r_hi_val = T.min(q_row + 15, lq_doc - 1)
            w_cfg[0] = T.if_then_else(
                q_row < lq_doc,
                T.call_extern("int32", "__tl_max_k", r_hi_val, mask_mode, blk_size, causal_off, lk_doc, win_right),
                -1,
            )  # max_k_hi
            w_cfg[1] = T.call_extern("int32", "__tl_max_k", q_row, mask_mode, blk_size, causal_off, lk_doc, win_right)  # max_k_lo
            w_cfg[2] = T.call_extern("int32", "__tl_min_k", q_row, causal_off, win_left)  # min_k_lo
            w_cfg[3] = T.call_extern("int32", "__tl_min_k", r_hi_val, causal_off, win_left)  # min_k_hi
            w_cfg[4] = T.call_extern("int32", "__tl_max_k", q_row + base_row, mask_mode, blk_size, causal_off, lk_doc, win_right)  # max_k_r0
            w_cfg[5] = T.call_extern("int32", "__tl_max_k", q_row + base_row + 8, mask_mode, blk_size, causal_off, lk_doc, win_right)  # max_k_r1
            w_cfg[6] = T.call_extern("int32", "__tl_min_k", q_row + base_row, causal_off, win_left)  # min_k_r0
            w_cfg[7] = T.call_extern("int32", "__tl_min_k", q_row + base_row + 8, causal_off, win_left)  # min_k_r1

            kv_plan = T.alloc_local((4,), "int32")
            kv_plan[0] = T.if_then_else(w_cfg[0] < 0, 0, T.min(num_kv, (w_cfg[0] // _BN) + 1))  # kv_end
            kv_plan[1] = T.min(kv_plan[0], w_cfg[2] // _BN)  # kv_win_start
            kv_plan[2] = T.min(kv_plan[1], T.if_then_else(sink_n > 0, (sink_n + _BN - 1) // _BN, 0))  # kv_sink_hi
            kv_plan[3] = kv_plan[2] + (kv_plan[0] - kv_plan[1])  # total_active_kv

            # ZERO threadgroup shared memory!
            A_ct = T.alloc_local((4 * 16 * 16,), dtype, scope="metal.cooperative_tensor")
            B_ct = T.alloc_local((2 * 16 * 32,), dtype, scope="metal.cooperative_tensor")
            C_ct = T.alloc_local((c_tiles * 16 * 32,), "float32", scope="metal.cooperative_tensor")
            Q_ct = T.alloc_local(((dk_tiles if preload_q else 1) * 16 * 16,), dtype, scope="metal.cooperative_tensor")
            kr_slot = T.alloc_local((1,), "int32")

            if preload_q:
                if kv_plan[3] > 0:
                    for kt in T.unroll(dk_tiles, explicit=True):
                        MT.cooperative_tensor_load(
                            Q_ct.data, kt, T.access_ptr(Q[qb + q_row, kt * 16], "r"),
                            DK, 16, 16, T.bool(False), 16, 32, 16, 0,
                        )
                    if prescale_q:
                        for kt in T.unroll(dk_tiles, explicit=True):
                            for j in T.unroll(8, explicit=True):
                                qv = T.cast(T.call_extern(dtype, "__TL_A_GET", Q_ct.data, kt * 8 + j), "float32")
                                T.call_extern("int32", "__TL_A_SET", Q_ct.data, kt * 8 + j, T.cast(qv * scale_log2e, dtype))

            m0 = T.alloc_local((1,), "float32")
            m1 = T.alloc_local((1,), "float32")
            l0 = T.alloc_local((1,), "float32")
            l1 = T.alloc_local((1,), "float32")
            o_reg = T.alloc_local((1 if o_in_pct else o_elems,), "float32")

            m0[0] = T.cast(_M_INIT, "float32")
            m1[0] = T.cast(_M_INIT, "float32")
            l0[0] = T.cast(0.0, "float32")
            l1[0] = T.cast(0.0, "float32")
            if o_in_pct:
                MT.cooperative_tensor_fill(C_ct.data, 2, T.cast(0.0, "float32"), 16, 32)
                MT.cooperative_tensor_fill(C_ct.data, 3, T.cast(0.0, "float32"), 16, 32)
            else:
                for idx in T.unroll(o_elems, explicit=True):
                    o_reg[idx] = T.cast(0.0, "float32")

            # Single compact loop skipping dead gap [kv_sink_hi, kv_win_start)!
            for step in T.serial(kv_plan[3]):
                kr_slot[0] = T.if_then_else(step < kv_plan[2], step, kv_plan[1] + (step - kv_plan[2])) * _BN
                kr = kr_slot[0]

                # ---- 1. Direct Global Q @ K^T -> FP32 __pct_c0, __pct_c1 ----
                MT.cooperative_tensor_fill(C_ct.data, 0, T.cast(0.0, "float32"), 16, 32)
                MT.cooperative_tensor_fill(C_ct.data, 1, T.cast(0.0, "float32"), 16, 32)

                if preload_q:
                    for kt in T.unroll(dk_tiles, explicit=True):
                        k0 = kt * 16
                        MT.cooperative_tensor_load(B_ct.data, 0, T.access_ptr(K[kb + kr, k0], "r"), DK, 32, 16, T.bool(True), 16, 32, 16, 1)
                        MT.cooperative_tensor_load(B_ct.data, 1, T.access_ptr(K[kb + kr + 32, k0], "r"), DK, 32, 16, T.bool(True), 16, 32, 16, 1)
                        MT.cooperative_tensor_multiply_accumulate(C_ct.data, 0, Q_ct.data, kt, B_ct.data, 0, C_ct.data, 0, 16, 32, 16, T.bool(False), T.bool(True))
                        MT.cooperative_tensor_multiply_accumulate(C_ct.data, 1, Q_ct.data, kt, B_ct.data, 1, C_ct.data, 1, 16, 32, 16, T.bool(False), T.bool(True))
                else:
                    for kp in T.serial(dk_pairs):
                        k0 = kp * 32
                        k1 = k0 + 16
                        MT.cooperative_tensor_load(A_ct.data, 0, T.access_ptr(Q[qb + q_row, k0], "r"), DK, 16, 16, T.bool(False), 16, 32, 16, 0)
                        MT.cooperative_tensor_load(B_ct.data, 0, T.access_ptr(K[kb + kr, k0], "r"), DK, 32, 16, T.bool(True), 16, 32, 16, 1)
                        MT.cooperative_tensor_load(B_ct.data, 1, T.access_ptr(K[kb + kr + 32, k0], "r"), DK, 32, 16, T.bool(True), 16, 32, 16, 1)
                        MT.cooperative_tensor_multiply_accumulate(C_ct.data, 0, A_ct.data, 0, B_ct.data, 0, C_ct.data, 0, 16, 32, 16, T.bool(False), T.bool(True))
                        MT.cooperative_tensor_multiply_accumulate(C_ct.data, 1, A_ct.data, 0, B_ct.data, 1, C_ct.data, 1, 16, 32, 16, T.bool(False), T.bool(True))
                        MT.cooperative_tensor_load(A_ct.data, 1, T.access_ptr(Q[qb + q_row, k1], "r"), DK, 16, 16, T.bool(False), 16, 32, 16, 0)
                        MT.cooperative_tensor_load(B_ct.data, 0, T.access_ptr(K[kb + kr, k1], "r"), DK, 32, 16, T.bool(True), 16, 32, 16, 1)
                        MT.cooperative_tensor_load(B_ct.data, 1, T.access_ptr(K[kb + kr + 32, k1], "r"), DK, 32, 16, T.bool(True), 16, 32, 16, 1)
                        MT.cooperative_tensor_multiply_accumulate(C_ct.data, 0, A_ct.data, 1, B_ct.data, 0, C_ct.data, 0, 16, 32, 16, T.bool(False), T.bool(True))
                        MT.cooperative_tensor_multiply_accumulate(C_ct.data, 1, A_ct.data, 1, B_ct.data, 1, C_ct.data, 1, 16, 32, 16, T.bool(False), T.bool(True))
                    if dk_has_odd16:
                        k_last = dk_pairs * 32
                        MT.cooperative_tensor_load(A_ct.data, 0, T.access_ptr(Q[qb + q_row, k_last], "r"), DK, 16, 16, T.bool(False), 16, 32, 16, 0)
                        MT.cooperative_tensor_load(B_ct.data, 0, T.access_ptr(K[kb + kr, k_last], "r"), DK, 32, 16, T.bool(True), 16, 32, 16, 1)
                        MT.cooperative_tensor_load(B_ct.data, 1, T.access_ptr(K[kb + kr + 32, k_last], "r"), DK, 32, 16, T.bool(True), 16, 32, 16, 1)
                        MT.cooperative_tensor_multiply_accumulate(C_ct.data, 0, A_ct.data, 0, B_ct.data, 0, C_ct.data, 0, 16, 32, 16, T.bool(False), T.bool(True))
                        MT.cooperative_tensor_multiply_accumulate(C_ct.data, 1, A_ct.data, 0, B_ct.data, 1, C_ct.data, 1, 16, 32, 16, T.bool(False), T.bool(True))

                # ---- 2. Scale & exact per-row causal/block-causal/SWA+sink/tail masking ----
                if (kr < w_cfg[3]) or (kr + _BN - 1 > w_cfg[1]):
                    for j in T.unroll(4, explicit=True):
                        c0 = kr + base_col + j
                        c1 = kr + 16 + base_col + j
                        c2 = kr + 32 + base_col + j
                        c3 = kr + 48 + base_col + j
                        if prescale_q:
                            T.call_extern("float32", "__TL_PCT_MONLY0", j, c0, w_cfg[6], w_cfg[4], sink_n)
                            T.call_extern("float32", "__TL_PCT_MONLY0", 4 + j, c0, w_cfg[7], w_cfg[5], sink_n)
                            T.call_extern("float32", "__TL_PCT_MONLY0", 8 + j, c1, w_cfg[6], w_cfg[4], sink_n)
                            T.call_extern("float32", "__TL_PCT_MONLY0", 12 + j, c1, w_cfg[7], w_cfg[5], sink_n)
                            T.call_extern("float32", "__TL_PCT_MONLY1", j, c2, w_cfg[6], w_cfg[4], sink_n)
                            T.call_extern("float32", "__TL_PCT_MONLY1", 4 + j, c2, w_cfg[7], w_cfg[5], sink_n)
                            T.call_extern("float32", "__TL_PCT_MONLY1", 8 + j, c3, w_cfg[6], w_cfg[4], sink_n)
                            T.call_extern("float32", "__TL_PCT_MONLY1", 12 + j, c3, w_cfg[7], w_cfg[5], sink_n)
                        else:
                            T.call_extern("float32", "__TL_PCT_MASK0", j, c0, w_cfg[6], w_cfg[4], sink_n, scale_log2e)
                            T.call_extern("float32", "__TL_PCT_MASK0", 4 + j, c0, w_cfg[7], w_cfg[5], sink_n, scale_log2e)
                            T.call_extern("float32", "__TL_PCT_MASK0", 8 + j, c1, w_cfg[6], w_cfg[4], sink_n, scale_log2e)
                            T.call_extern("float32", "__TL_PCT_MASK0", 12 + j, c1, w_cfg[7], w_cfg[5], sink_n, scale_log2e)
                            T.call_extern("float32", "__TL_PCT_MASK1", j, c2, w_cfg[6], w_cfg[4], sink_n, scale_log2e)
                            T.call_extern("float32", "__TL_PCT_MASK1", 4 + j, c2, w_cfg[7], w_cfg[5], sink_n, scale_log2e)
                            T.call_extern("float32", "__TL_PCT_MASK1", 8 + j, c3, w_cfg[6], w_cfg[4], sink_n, scale_log2e)
                            T.call_extern("float32", "__TL_PCT_MASK1", 12 + j, c3, w_cfg[7], w_cfg[5], sink_n, scale_log2e)
                elif not prescale_q:
                    for j in T.unroll(16, explicit=True):
                        T.call_extern("float32", "__TL_PCT_SET0", j, T.call_extern("float32", "__TL_PCT_GET0", j) * scale_log2e)
                        T.call_extern("float32", "__TL_PCT_SET1", j, T.call_extern("float32", "__TL_PCT_GET1", j) * scale_log2e)

                # ---- 3. 100% Register-Resident FP32 Online Softmax ----
                mr0 = T.alloc_local((1,), "float32")
                mr1 = T.alloc_local((1,), "float32")
                mr0[0] = T.cast(_MASK_VAL, "float32")
                mr1[0] = T.cast(_MASK_VAL, "float32")
                for j in T.unroll(4, explicit=True):
                    mr0[0] = T.max(mr0[0], T.call_extern("float32", "__TL_PCT_GET0", j))
                    mr0[0] = T.max(mr0[0], T.call_extern("float32", "__TL_PCT_GET0", 8 + j))
                    mr0[0] = T.max(mr0[0], T.call_extern("float32", "__TL_PCT_GET1", j))
                    mr0[0] = T.max(mr0[0], T.call_extern("float32", "__TL_PCT_GET1", 8 + j))
                    mr1[0] = T.max(mr1[0], T.call_extern("float32", "__TL_PCT_GET0", 4 + j))
                    mr1[0] = T.max(mr1[0], T.call_extern("float32", "__TL_PCT_GET0", 12 + j))
                    mr1[0] = T.max(mr1[0], T.call_extern("float32", "__TL_PCT_GET1", 4 + j))
                    mr1[0] = T.max(mr1[0], T.call_extern("float32", "__TL_PCT_GET1", 12 + j))

                mr0[0] = T.max(mr0[0], T.call_extern("float32", "simd_shuffle_xor", mr0[0], T.uint16(1)))
                mr0[0] = T.max(mr0[0], T.call_extern("float32", "simd_shuffle_xor", mr0[0], T.uint16(8)))
                mr1[0] = T.max(mr1[0], T.call_extern("float32", "simd_shuffle_xor", mr1[0], T.uint16(1)))
                mr1[0] = T.max(mr1[0], T.call_extern("float32", "simd_shuffle_xor", mr1[0], T.uint16(8)))

                m0_new = T.max(m0[0], mr0[0])
                m1_new = T.max(m1[0], mr1[0])
                a0 = T.exp2(m0[0] - m0_new)
                a1 = T.exp2(m1[0] - m1_new)

                lr0 = T.alloc_local((1,), "float32")
                lr1 = T.alloc_local((1,), "float32")
                lr0[0] = T.cast(0.0, "float32")
                lr1[0] = T.cast(0.0, "float32")
                for j in T.unroll(4, explicit=True):
                    p00 = T.exp2(T.call_extern("float32", "__TL_PCT_GET0", j) - m0_new)
                    p01 = T.exp2(T.call_extern("float32", "__TL_PCT_GET0", 4 + j) - m1_new)
                    p10 = T.exp2(T.call_extern("float32", "__TL_PCT_GET0", 8 + j) - m0_new)
                    p11 = T.exp2(T.call_extern("float32", "__TL_PCT_GET0", 12 + j) - m1_new)
                    p20 = T.exp2(T.call_extern("float32", "__TL_PCT_GET1", j) - m0_new)
                    p21 = T.exp2(T.call_extern("float32", "__TL_PCT_GET1", 4 + j) - m1_new)
                    p30 = T.exp2(T.call_extern("float32", "__TL_PCT_GET1", 8 + j) - m0_new)
                    p31 = T.exp2(T.call_extern("float32", "__TL_PCT_GET1", 12 + j) - m1_new)
                    lr0[0] = lr0[0] + p00 + p10 + p20 + p30
                    lr1[0] = lr1[0] + p01 + p11 + p21 + p31
                    T.call_extern("int32", "__TL_A_SET", A_ct.data, 0 * 8 + j, T.cast(p00, dtype))
                    T.call_extern("int32", "__TL_A_SET", A_ct.data, 0 * 8 + 4 + j, T.cast(p01, dtype))
                    T.call_extern("int32", "__TL_A_SET", A_ct.data, 1 * 8 + j, T.cast(p10, dtype))
                    T.call_extern("int32", "__TL_A_SET", A_ct.data, 1 * 8 + 4 + j, T.cast(p11, dtype))
                    T.call_extern("int32", "__TL_A_SET", A_ct.data, 2 * 8 + j, T.cast(p20, dtype))
                    T.call_extern("int32", "__TL_A_SET", A_ct.data, 2 * 8 + 4 + j, T.cast(p21, dtype))
                    T.call_extern("int32", "__TL_A_SET", A_ct.data, 3 * 8 + j, T.cast(p30, dtype))
                    T.call_extern("int32", "__TL_A_SET", A_ct.data, 3 * 8 + 4 + j, T.cast(p31, dtype))

                lr0[0] = lr0[0] + T.call_extern("float32", "simd_shuffle_xor", lr0[0], T.uint16(1))
                lr0[0] = lr0[0] + T.call_extern("float32", "simd_shuffle_xor", lr0[0], T.uint16(8))
                lr1[0] = lr1[0] + T.call_extern("float32", "simd_shuffle_xor", lr1[0], T.uint16(1))
                lr1[0] = lr1[0] + T.call_extern("float32", "simd_shuffle_xor", lr1[0], T.uint16(8))

                l0[0] = l0[0] * a0 + lr0[0]
                l1[0] = l1[0] * a1 + lr1[0]
                m0[0] = m0_new
                m1[0] = m1_new

                # ---- 4. Rescale O_acc & accumulate P @ V ----
                if o_in_pct:
                    for j in T.unroll(4, explicit=True):
                        T.call_extern("float32", "__TL_PCT_SET2", j, T.call_extern("float32", "__TL_PCT_GET2", j) * a0)
                        T.call_extern("float32", "__TL_PCT_SET2", 4 + j, T.call_extern("float32", "__TL_PCT_GET2", 4 + j) * a1)
                        T.call_extern("float32", "__TL_PCT_SET2", 8 + j, T.call_extern("float32", "__TL_PCT_GET2", 8 + j) * a0)
                        T.call_extern("float32", "__TL_PCT_SET2", 12 + j, T.call_extern("float32", "__TL_PCT_GET2", 12 + j) * a1)
                        T.call_extern("float32", "__TL_PCT_SET3", j, T.call_extern("float32", "__TL_PCT_GET3", j) * a0)
                        T.call_extern("float32", "__TL_PCT_SET3", 4 + j, T.call_extern("float32", "__TL_PCT_GET3", 4 + j) * a1)
                        T.call_extern("float32", "__TL_PCT_SET3", 8 + j, T.call_extern("float32", "__TL_PCT_GET3", 8 + j) * a0)
                        T.call_extern("float32", "__TL_PCT_SET3", 12 + j, T.call_extern("float32", "__TL_PCT_GET3", 12 + j) * a1)
                    for ki in T.unroll(4, explicit=True):
                        MT.cooperative_tensor_load(B_ct.data, 0, T.access_ptr(V[kb + kr + ki * 16, 0], "r"), DV, 16, 32, T.bool(False), 16, 32, 16, 1)
                        MT.cooperative_tensor_load(B_ct.data, 1, T.access_ptr(V[kb + kr + ki * 16, 32], "r"), DV, 16, 32, T.bool(False), 16, 32, 16, 1)
                        MT.cooperative_tensor_multiply_accumulate(C_ct.data, 2, A_ct.data, ki, B_ct.data, 0, C_ct.data, 2, 16, 32, 16, T.bool(False), T.bool(False))
                        MT.cooperative_tensor_multiply_accumulate(C_ct.data, 3, A_ct.data, ki, B_ct.data, 1, C_ct.data, 3, 16, 32, 16, T.bool(False), T.bool(False))
                else:
                    for vt in T.unroll(dv_tiles, explicit=True):
                        base = vt * 16
                        for j in T.unroll(4, explicit=True):
                            o_reg[base + j] = o_reg[base + j] * a0
                            o_reg[base + 4 + j] = o_reg[base + 4 + j] * a1
                            o_reg[base + 8 + j] = o_reg[base + 8 + j] * a0
                            o_reg[base + 12 + j] = o_reg[base + 12 + j] * a1
                    for vp in T.unroll(dv_tiles // 2, explicit=True):
                        dv_base = vp * 64
                        MT.cooperative_tensor_fill(C_ct.data, 0, T.cast(0.0, "float32"), 16, 32)
                        MT.cooperative_tensor_fill(C_ct.data, 1, T.cast(0.0, "float32"), 16, 32)
                        for ki in T.unroll(4, explicit=True):
                            MT.cooperative_tensor_load(B_ct.data, 0, T.access_ptr(V[kb + kr + ki * 16, dv_base], "r"), DV, 16, 32, T.bool(False), 16, 32, 16, 1)
                            MT.cooperative_tensor_load(B_ct.data, 1, T.access_ptr(V[kb + kr + ki * 16, dv_base + 32], "r"), DV, 16, 32, T.bool(False), 16, 32, 16, 1)
                            MT.cooperative_tensor_multiply_accumulate(C_ct.data, 0, A_ct.data, ki, B_ct.data, 0, C_ct.data, 0, 16, 32, 16, T.bool(False), T.bool(False))
                            MT.cooperative_tensor_multiply_accumulate(C_ct.data, 1, A_ct.data, ki, B_ct.data, 1, C_ct.data, 1, 16, 32, 16, T.bool(False), T.bool(False))
                        base0 = (vp * 2) * 16
                        base1 = (vp * 2 + 1) * 16
                        for j in T.unroll(16, explicit=True):
                            o_reg[base0 + j] = o_reg[base0 + j] + T.call_extern("float32", "__TL_PCT_GET0", j)
                            o_reg[base1 + j] = o_reg[base1 + j] + T.call_extern("float32", "__TL_PCT_GET1", j)
                    if dv_tiles % 2 == 1:
                        vt_last = dv_tiles - 1
                        dv_base = vt_last * 32
                        MT.cooperative_tensor_fill(C_ct.data, 0, T.cast(0.0, "float32"), 16, 32)
                        for ki in T.unroll(4, explicit=True):
                            MT.cooperative_tensor_load(B_ct.data, 0, T.access_ptr(V[kb + kr + ki * 16, dv_base], "r"), DV, 16, 32, T.bool(False), 16, 32, 16, 1)
                            MT.cooperative_tensor_multiply_accumulate(C_ct.data, 0, A_ct.data, ki, B_ct.data, 0, C_ct.data, 0, 16, 32, 16, T.bool(False), T.bool(False))
                        base0 = vt_last * 16
                        for j in T.unroll(16, explicit=True):
                            o_reg[base0 + j] = o_reg[base0 + j] + T.call_extern("float32", "__TL_PCT_GET0", j)

            # ---- 5. Final normalization & writeback (safe partial-row write for varlen tails!) ----
            inv_l0 = T.if_then_else(l0[0] > T.cast(0.0, "float32"), T.cast(1.0, "float32") / l0[0], T.cast(0.0, "float32"))
            inv_l1 = T.if_then_else(l1[0] > T.cast(0.0, "float32"), T.cast(1.0, "float32") / l1[0], T.cast(0.0, "float32"))
            can_full_store = (is_varlen == 0) or (q_row + 16 <= lq_doc)

            if o_in_pct:
                if can_full_store:
                    for j in T.unroll(4, explicit=True):
                        T.call_extern("float32", "__TL_PCT_SET2", j, T.call_extern("float32", "__TL_PCT_GET2", j) * inv_l0)
                        T.call_extern("float32", "__TL_PCT_SET2", 4 + j, T.call_extern("float32", "__TL_PCT_GET2", 4 + j) * inv_l1)
                        T.call_extern("float32", "__TL_PCT_SET2", 8 + j, T.call_extern("float32", "__TL_PCT_GET2", 8 + j) * inv_l0)
                        T.call_extern("float32", "__TL_PCT_SET2", 12 + j, T.call_extern("float32", "__TL_PCT_GET2", 12 + j) * inv_l1)
                        T.call_extern("float32", "__TL_PCT_SET3", j, T.call_extern("float32", "__TL_PCT_GET3", j) * inv_l0)
                        T.call_extern("float32", "__TL_PCT_SET3", 4 + j, T.call_extern("float32", "__TL_PCT_GET3", 4 + j) * inv_l1)
                        T.call_extern("float32", "__TL_PCT_SET3", 8 + j, T.call_extern("float32", "__TL_PCT_GET3", 8 + j) * inv_l0)
                        T.call_extern("float32", "__TL_PCT_SET3", 12 + j, T.call_extern("float32", "__TL_PCT_GET3", 12 + j) * inv_l1)
                    MT.cooperative_tensor_store(C_ct.data, 2, T.access_ptr(O[qb + q_row, 0], "w"), DV, 16, 32, T.bool(False), 16, 32, 16, 2)
                    MT.cooperative_tensor_store(C_ct.data, 3, T.access_ptr(O[qb + q_row, 32], "w"), DV, 16, 32, T.bool(False), 16, 32, 16, 2)
                else:
                    if q_row + base_row < lq_doc:
                        for j in T.unroll(4, explicit=True):
                            O[qb + q_row + base_row, base_col + j] = T.cast(T.call_extern("float32", "__TL_PCT_GET2", j) * inv_l0, dtype)
                            O[qb + q_row + base_row, 16 + base_col + j] = T.cast(T.call_extern("float32", "__TL_PCT_GET2", 8 + j) * inv_l0, dtype)
                            O[qb + q_row + base_row, 32 + base_col + j] = T.cast(T.call_extern("float32", "__TL_PCT_GET3", j) * inv_l0, dtype)
                            O[qb + q_row + base_row, 48 + base_col + j] = T.cast(T.call_extern("float32", "__TL_PCT_GET3", 8 + j) * inv_l0, dtype)
                    if q_row + base_row + 8 < lq_doc:
                        for j in T.unroll(4, explicit=True):
                            O[qb + q_row + base_row + 8, base_col + j] = T.cast(T.call_extern("float32", "__TL_PCT_GET2", 4 + j) * inv_l1, dtype)
                            O[qb + q_row + base_row + 8, 16 + base_col + j] = T.cast(T.call_extern("float32", "__TL_PCT_GET2", 12 + j) * inv_l1, dtype)
                            O[qb + q_row + base_row + 8, 32 + base_col + j] = T.cast(T.call_extern("float32", "__TL_PCT_GET3", 4 + j) * inv_l1, dtype)
                            O[qb + q_row + base_row + 8, 48 + base_col + j] = T.cast(T.call_extern("float32", "__TL_PCT_GET3", 12 + j) * inv_l1, dtype)
            else:
                if can_full_store:
                    for vt in T.unroll(dv_tiles, explicit=True):
                        dv_base = vt * 32
                        base0 = vt * 16
                        for j in T.unroll(4, explicit=True):
                            T.call_extern("float32", "__TL_PCT_SET0", j, o_reg[base0 + j] * inv_l0)
                            T.call_extern("float32", "__TL_PCT_SET0", 4 + j, o_reg[base0 + 4 + j] * inv_l1)
                            T.call_extern("float32", "__TL_PCT_SET0", 8 + j, o_reg[base0 + 8 + j] * inv_l0)
                            T.call_extern("float32", "__TL_PCT_SET0", 12 + j, o_reg[base0 + 12 + j] * inv_l1)
                        MT.cooperative_tensor_store(C_ct.data, 0, T.access_ptr(O[qb + q_row, dv_base], "w"), DV, 16, 32, T.bool(False), 16, 32, 16, 2)
                else:
                    for vt in T.unroll(dv_tiles, explicit=True):
                        dv_base = vt * 32
                        base0 = vt * 16
                        if q_row + base_row < lq_doc:
                            for j in T.unroll(4, explicit=True):
                                O[qb + q_row + base_row, dv_base + base_col + j] = T.cast(o_reg[base0 + j] * inv_l0, dtype)
                                O[qb + q_row + base_row, dv_base + 16 + base_col + j] = T.cast(o_reg[base0 + 8 + j] * inv_l0, dtype)
                        if q_row + base_row + 8 < lq_doc:
                            for j in T.unroll(4, explicit=True):
                                O[qb + q_row + base_row + 8, dv_base + base_col + j] = T.cast(o_reg[base0 + 4 + j] * inv_l1, dtype)
                                O[qb + q_row + base_row + 8, dv_base + 16 + base_col + j] = T.cast(o_reg[base0 + 12 + j] * inv_l1, dtype)

    runner = MetalDynamicKernel.from_tilelang_prim_func(
        flash_attn_zero_smem,
        block_size=(_THREADS, 1, 1),
        dtype=dtype,
        extra_macros=_PCT_MACROS,
        metal4=metal4,
    )
    return runner, DV


