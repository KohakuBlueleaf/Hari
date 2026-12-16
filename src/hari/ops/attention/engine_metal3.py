"""Engine M3: Portable Metal 3 simdgroup_matrix FlashAttention (M1-M5, zero-recompile).

Supports:
- Apple Silicon M1, M2, M3, M4, and M5 (pure Metal 3, zero Metal 4 headers).
- Both ``float16`` (``simdgroup_matrix<half, 8, 8> -> float``) and ``bfloat16``
  (``simdgroup_matrix<float, 8, 8> -> float`` with zero FP16 range overflow).
- Dense, Causal, Block-Causal, Sliding Window + Sink Tokens, GQA, asymmetric MLA
  (``D_K != D_V``), and optional arbitrary 2D ``key_padding_mask`` ``(B, L_k)``.
- Zero-recompile dynamic sequence lengths / batch / heads via ``meta[16]`` and
  standalone MSL export via ``ShaderExportSpec``.
"""

from hari.runtime import MetalDynamicKernel
from .common import _LOG2E, _MASK_VAL, _M_INIT

_M3_BM = 32  # 4 warps x 8 rows/warp
_M3_THREADS = 128


def _build_metal3_flash_attention(
    head_dim_k: int,
    head_dim_v: int,
    *,
    dtype: str = "float16",
    has_key_mask: bool = False,
) -> tuple[MetalDynamicKernel, int]:
    """Compile a zero-recompile Metal 3 FlashAttention kernel for ``(head_dim_k, head_dim_v, dtype)``.

    Returns ``(kernel, dv_chunk)``.
    """
    if dtype not in ("float16", "bfloat16"):
        raise ValueError(f"Metal 3 attention supports float16/bfloat16, got {dtype}")
    if head_dim_k <= 0 or head_dim_k % 16 != 0:
        raise ValueError(f"head_dim_k must be a positive multiple of 16, got {head_dim_k}")
    if head_dim_v <= 0 or head_dim_v % 32 != 0:
        raise ValueError(f"head_dim_v must be a positive multiple of 32, got {head_dim_v}")

    is_bf16 = dtype == "bfloat16"
    io_type = "bfloat" if is_bf16 else "half"
    mat_type = "float" if is_bf16 else "half"

    # Keep threadgroup memory comfortably under Apple Silicon's 32 KB limit:
    # - float16 (mat_type=half, 2B): BN=32, K_step<=128, dv_chunk<=128 -> K(8KB)+V(8KB)+S(4KB)+P(2KB) = 22KB!
    # - bfloat16 (mat_type=float, 4B): BN=16, K_step<=64, dv_chunk<=64 -> K(4KB)+V(4KB)+S(4KB)+P(2KB) = 14KB!
    bn = 16 if is_bf16 else 32
    dk_step = 64 if (is_bf16 and head_dim_k > 64) else (128 if head_dim_k > 128 else head_dim_k)
    while head_dim_k % dk_step != 0:
        dk_step //= 2
    dv_chunk = 64 if (is_bf16 and head_dim_v > 64) else (128 if head_dim_v > 128 else head_dim_v)
    while head_dim_v % dv_chunk != 0:
        dv_chunk //= 2

    km_tag = "km" if has_key_mask else "nokm"
    k_name = f"hari_m3_fa_{dtype}_dk{head_dim_k}_dv{head_dim_v}_{km_tag}"

    km_param = "    const device uchar* KeyMask [[buffer(6)]],\n" if has_key_mask else ""
    km_check = (
        "        bool km_ok = (c_abs < lk_true) && (KeyMask[(size_t)b * lk_true + c_abs] != 0);\n"
        if has_key_mask
        else "        bool km_ok = (c_abs < lk_true);\n"
    )

    # For BN=16, only lanes 0..15 hold valid columns; lanes 16..31 get masked sentinel
    col_valid_guard = f"(lane < {bn}u)" if bn < 32 else "true"
    s_load_expr = f"({col_valid_guard} ? S_smem[gr * BN + lane] : {_MASK_VAL}f)" if bn < 32 else "S_smem[gr * BN + lane]"
    p_store_guard = f"if (lane < {bn}u) " if bn < 32 else ""

    # Cooperative load helper for K (BN x dk_step) and V (BN x dv_chunk)
    # Using scalar loop unrolled across 128 threads handles arbitrary alignment cleanly for both half & bfloat!
    k_elems = bn * dk_step
    v_elems = bn * dv_chunk

    msl = f"""#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline int __m3_max_k(int r, int mask_mode, int blk, int offset, int lk_true, int win_right) {{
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

static inline int __m3_min_k(int r, int offset, int win_left) {{
    if (win_left < 0) return 0;
    int wl = r + offset - win_left;
    return wl > 0 ? wl : 0;
}}

kernel void {k_name}(
    const device {io_type}* Q [[buffer(0)]],
    const device {io_type}* K [[buffer(1)]],
    const device {io_type}* V [[buffer(2)]],
    device {io_type}* O [[buffer(3)]],
    const device int* meta [[buffer(4)]],
    const device float* scale_buf [[buffer(5)]],
{km_param}    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    constexpr int BM = {_M3_BM};
    constexpr int BN = {bn};
    constexpr int BM_W = 8;
    constexpr int DK = {head_dim_k};
    constexpr int DK_STEP = {dk_step};
    constexpr int DV = {head_dim_v};
    constexpr int DV_CHUNK = {dv_chunk};

    const int hq = meta[0];
    const int hkv = meta[1];
    const int stride_q = meta[2];
    const int stride_k = meta[3];
    const int group_size = meta[4];
    const int lk_true = meta[6];
    const int lq_true = meta[7];
    const int mask_mode = meta[8];
    const int blk_size = meta[9];
    const int causal_off = meta[10];
    const int win_left = meta[12];
    const int win_right = meta[13];
    const int sink_n = meta[14];
    const float scale_log2e = scale_buf[0];

    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const int q_tile = (int)tgid.x;
    const int bh = (int)tgid.y;
    const int dv_base = (int)tgid.z * DV_CHUNK;
    const int b = bh / hq;
    const int h = bh - b * hq;
    const int h_kv = h / group_size;

    const int q_tile_row0 = q_tile * BM;
    const int q_row0 = q_tile_row0 + (int)warp_id * BM_W;

    threadgroup {mat_type} K_smem[BN * DK_STEP];
    threadgroup {mat_type} V_smem[BN * DV_CHUNK];
    threadgroup float S_smem[BM * 32]; // 32 cols so w_scratch (8x32) always fits 4 tiles of 8x8!
    threadgroup {mat_type} P_smem[BM * BN];
    threadgroup float row_m[BM];
    threadgroup float row_l[BM];
    threadgroup float row_alpha[BM];
    threadgroup int row_min_k[BM];
    threadgroup int row_max_k[BM];

    // Precompute per-row bounds & init softmax state
    if ((int)tid < BM) {{
        int r_abs = q_tile_row0 + (int)tid;
        row_m[tid] = {_M_INIT}f;
        row_l[tid] = 0.0f;
        row_alpha[tid] = 1.0f;
        if (r_abs < lq_true) {{
            row_min_k[tid] = __m3_min_k(r_abs, causal_off, win_left);
            row_max_k[tid] = __m3_max_k(r_abs, mask_mode, blk_size, causal_off, lk_true, win_right);
        }} else {{
            row_min_k[tid] = 0;
            row_max_k[tid] = -1;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Tile-level max_k & min_k for dead-tile skipping
    int tile_max_k = -1;
    int tile_min_k = lk_true;
    for (int r = 0; r < BM; ++r) {{
        if (row_max_k[r] > tile_max_k) tile_max_k = row_max_k[r];
        if (row_max_k[r] >= 0 && row_min_k[r] < tile_min_k) tile_min_k = row_min_k[r];
    }}

    simdgroup_matrix<float, 8, 8> o_mat[DV_CHUNK / 8];
    #pragma unroll
    for (int vd = 0; vd < DV_CHUNK / 8; ++vd) {{
        o_mat[vd] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }}

    const device {io_type}* q_head = Q + (size_t)bh * stride_q * DK;
    const device {io_type}* k_head = K + (size_t)(b * hkv + h_kv) * stride_k * DK;
    const device {io_type}* v_head = V + (size_t)(b * hkv + h_kv) * stride_k * DV;

    // Preload Q slice into threadgroup scratch (for bfloat->float conversion) or direct register matrices when DK == DK_STEP
    const int num_kv = (tile_max_k >= 0) ? ((tile_max_k + BN) / BN) : 0;

    for (int kv = 0; kv < num_kv; ++kv) {{
        const int k_row0 = kv * BN;
        const int k_row_end = k_row0 + BN - 1;
        // Skip dead SWA gap when sink_n <= k_row0 and k_row_end < tile_min_k
        if (k_row0 >= sink_n && k_row_end < tile_min_k) {{
            continue;
        }}

        // Compute S_w = Q_w @ K_tile^T across DK chunks
        simdgroup_matrix<float, 8, 8> s_acc[BN / 8];
        #pragma unroll
        for (int nb = 0; nb < BN / 8; ++nb) {{
            s_acc[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }}

        for (int kd_base = 0; kd_base < DK; kd_base += DK_STEP) {{
            // Cooperative load K_tile[BN, DK_STEP]
            for (int i = (int)tid; i < {k_elems}; i += 128) {{
                int kr = i / DK_STEP;
                int kc = i - kr * DK_STEP;
                int k_abs = k_row0 + kr;
                K_smem[i] = (k_abs < lk_true) ? ({mat_type})k_head[(size_t)k_abs * DK + kd_base + kc] : ({mat_type})0.0f;
            }}
            // Cooperative load Q_tile[BM, DK_STEP] into V_smem? No, load per-warp directly if float16,
            // or convert via S_smem for bfloat16! Even cleaner: load Q chunk via threadgroup Q_chunk?
            // Notice V_smem isn't needed until after QK^T! Wait: if DV_CHUNK >= DK_STEP we could alias,
            // or simply load Q_w directly (for half) / via S_smem (for bfloat16: BM*32 floats = 32x32!).
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (int ks = 0; ks < DK_STEP; ks += 8) {{
                simdgroup_matrix<{mat_type}, 8, 8> q_m;
                if ({'true' if not is_bf16 else 'false'}) {{
                    const device {io_type}* qp = q_head + (size_t)q_row0 * DK + kd_base + ks;
                    simdgroup_load(q_m, reinterpret_cast<const device {mat_type}*>(qp), DK);
                }} else {{
                    // Convert 8x8 bfloat tile -> float in this warp's S_smem[warp_id*256 ..]
                    threadgroup float* q_tmp = S_smem + warp_id * 256;
                    for (int e = (int)lane; e < 64; e += 32) {{
                        int rr = e >> 3;
                        int cc = e & 7;
                        int qa = q_row0 + rr;
                        q_tmp[e] = (qa < lq_true) ? float(q_head[(size_t)qa * DK + kd_base + ks + cc]) : 0.0f;
                    }}
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(q_m, reinterpret_cast<threadgroup {mat_type}*>(q_tmp), 8);
                }}

                #pragma unroll
                for (int nb = 0; nb < BN / 8; ++nb) {{
                    simdgroup_matrix<{mat_type}, 8, 8> k_m;
                    simdgroup_load(k_m, K_smem + nb * 8 * DK_STEP + ks, DK_STEP, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_acc[nb], q_m, k_m, s_acc[nb]);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        // Store S_w (8 x BN) into S_smem
        #pragma unroll
        for (int nb = 0; nb < BN / 8; ++nb) {{
            simdgroup_store(s_acc[nb], S_smem + warp_id * BM_W * BN + nb * 8, BN);
        }}
        // Also cooperatively load V_tile[BN, DV_CHUNK] into V_smem right now!
        for (int i = (int)tid; i < {v_elems}; i += 128) {{
            int vr = i / DV_CHUNK;
            int vc = i - vr * DV_CHUNK;
            int v_abs = k_row0 + vr;
            V_smem[i] = (v_abs < lk_true) ? ({mat_type})v_head[(size_t)v_abs * DV + dv_base + vc] : ({mat_type})0.0f;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across the 8 rows of this warp
        const int c_abs = k_row0 + (int)lane;
{km_check}
        for (int r = 0; r < BM_W; ++r) {{
            int gr = (int)warp_id * BM_W + r;
            int lo = row_min_k[gr];
            int hi = row_max_k[gr];
            bool ok = {col_valid_guard} && km_ok && (c_abs <= hi) && (c_abs >= lo || c_abs < sink_n);
            float raw_s = {s_load_expr};
            float s = ok ? (raw_s * scale_log2e) : {_MASK_VAL}f;
            float rmax = simd_max(s);
            float m_old = row_m[gr];
            float m_new = max(m_old, rmax);
            float alpha = exp2(m_old - m_new);
            float p = ok ? exp2(s - m_new) : 0.0f;
            float rsum = simd_sum(p);
            {p_store_guard}P_smem[gr * BN + lane] = ({mat_type})p;
            if (lane == 0u) {{
                row_m[gr] = m_new;
                row_l[gr] = row_l[gr] * alpha + rsum;
                row_alpha[gr] = alpha;
            }}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale o_mat by row_alpha using warp-private S_smem scratch (skip on first active tile if alpha==1)
        threadgroup float* w_scratch = S_smem + warp_id * 256;
        #pragma unroll
        for (int grp = 0; grp < DV_CHUNK / 32; ++grp) {{
            #pragma unroll
            for (int t = 0; t < 4; ++t) {{
                simdgroup_store(o_mat[grp * 4 + t], w_scratch + t * 8, 32);
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int r = 0; r < BM_W; ++r) {{
                float a = row_alpha[warp_id * BM_W + r];
                w_scratch[r * 32 + lane] *= a;
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {{
                simdgroup_load(o_mat[grp * 4 + t], w_scratch + t * 8, 32);
            }}
        }}

        // Accumulate O += P_w @ V_smem
        simdgroup_matrix<{mat_type}, 8, 8> p_m[BN / 8];
        #pragma unroll
        for (int nb = 0; nb < BN / 8; ++nb) {{
            simdgroup_load(p_m[nb], P_smem + warp_id * BM_W * BN + nb * 8, BN);
        }}
        #pragma unroll
        for (int vd = 0; vd < DV_CHUNK / 8; ++vd) {{
            #pragma unroll
            for (int nb = 0; nb < BN / 8; ++nb) {{
                simdgroup_matrix<{mat_type}, 8, 8> v_m;
                simdgroup_load(v_m, V_smem + nb * 8 * DV_CHUNK + vd * 8, DV_CHUNK);
                simdgroup_multiply_accumulate(o_mat[vd], p_m[nb], v_m, o_mat[vd]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    // Final normalize & store O[q_row0 .. q_row0+BM_W, dv_base .. dv_base+DV_CHUNK]
    threadgroup float* w_scratch = S_smem + warp_id * 256;
    device {io_type}* o_head = O + (size_t)bh * stride_q * DV;
    #pragma unroll
    for (int grp = 0; grp < DV_CHUNK / 32; ++grp) {{
        #pragma unroll
        for (int t = 0; t < 4; ++t) {{
            simdgroup_store(o_mat[grp * 4 + t], w_scratch + t * 8, 32);
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int r = 0; r < BM_W; ++r) {{
            int qa = q_row0 + r;
            if (qa < lq_true) {{
                float l_val = row_l[warp_id * BM_W + r];
                float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
                o_head[(size_t)qa * DV + dv_base + grp * 32 + lane] = ({io_type})(w_scratch[r * 32 + lane] * inv_l);
            }}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
}}
"""
    kernel = MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(_M3_THREADS, 1, 1), requires_metal4=False
    )
    return kernel, dv_chunk


__all__ = ["_M3_BM", "_build_metal3_flash_attention"]
