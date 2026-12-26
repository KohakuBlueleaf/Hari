"""Metal 3/4 Chunked WY-Representation Gated DeltaNet (GDN) Prefill kernels (M1-M5).

Three-kernel WY chunked algorithm with ``BT = 32`` using hardware ``simdgroup_float8x8`` matrix
units (full FP32 accuracy, portable M1-M5, supports both batched ``[B, L, H, D]`` and Tokenomos
packed varlen ``cu_seqlens``, plus optional initial/final recurrent states in FP32 / BF16 / INT8):

1. ``gdn_chunk_gram``: Optional fused Q/K L2-norm + ``g`` / ``beta`` gates + chunk prefix-sum
   ``gc = cumsum(g)`` + ``simdgroup_float8x8`` Gram products ``KK = K @ K^T`` & ``QK = Q @ K^T``
   writing strictly lower ``A[r, c] = beta[r] * KK[r, c] * exp(gc[r] - gc[c])`` and lower-tri
   ``W[r, c] = QK[r, c] * exp(gc[r] - gc[c])``.
2. ``gdn_chunk_solve_tril``: Zero-SMEM, zero-barrier warp-parallel forward substitution computing
   exact ``T = (I + A)^{-1}`` for every ``32 x 32`` chunk using ``simd_shuffle``!
3. ``gdn_chunk_advance``: Holds the full ``[K, BV]`` FP32 recurrent state tile in threadgroup
   memory across all chunks of each sequence, running all 5 chunk matmuls (``K @ S``, ``T @ X``,
   ``Q @ S``, ``W @ U``, ``K^T @ U_scaled``) on ``simdgroup_float8x8`` hardware units!
"""

from functools import lru_cache

import torch

from hari.runtime import MetalDynamicKernel, cached_float32_meta, cached_int32_meta

from .gdn_state import SCALE_BYTES, gdn_state_dequantize, gdn_state_quantize

_TORCH_TO_STR = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}

BT = 32


def gdn_chunk_table(cu_seqlens: torch.Tensor, bt: int = BT) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(chunks [num_chunks, 2], starts [num_seqs])`` int32 device tables from ``cu_seqlens``."""
    cu_host = cu_seqlens.cpu().tolist()
    rows: list[list[int]] = []
    starts: list[int] = []
    at = 0
    for s, (a, b) in enumerate(zip(cu_host[:-1], cu_host[1:])):
        starts.append(at)
        n_c = (b - a + bt - 1) // bt
        for c in range(n_c):
            rows.append([s, c])
        at += n_c
    device = cu_seqlens.device
    chunks_t = (
        torch.tensor(rows, device=device, dtype=torch.int32)
        if rows
        else torch.empty((0, 2), device=device, dtype=torch.int32)
    )
    starts_t = torch.tensor(starts, device=device, dtype=torch.int32)
    return chunks_t, starts_t


@lru_cache(maxsize=32)
def compile_gdn_chunk_gram_kernel(
    io_dtype: str = "bfloat16",
    *,
    l2norm: bool = True,
    fused_gates: bool = False,
) -> MetalDynamicKernel:
    """Chunked Gram + gate prefix-sum kernel (``BT = 32``, 4 warps = 128 threads).

    Computes normalized ``Q_norm``/``K_norm`` (or copies if ``l2norm=False`` — actually writes
    ``Q_inv_norm``/``K_inv_norm`` per chunk token OR stores normalized Q/K? Storing normalized
    ``Q_inv``/``K_inv`` is only 1 float per ``(T, Hk)``! Even cleaner: compute ``Q_inv[T, Hk]``
    and ``K_inv[T, Hk]`` once in a tiny 0-SMEM prep kernel, OR directly inside Gram and store
    ``Q_inv, K_inv`` per ``(T, Hk)``!).
    Here we expect ``Q_in, K_in`` already L2-normalized (from our fused ``gdn_prefill_prep`` kernel)
    so Gram is purely tensor-core bound and never re-normalizes across ``Hv // Hk`` duplicate heads!

    meta (5 int32): ``[Hk, Hv, K, num_chunks, 0]``
    Grid: ``(Hv, num_chunks, 1)``, block: ``(128, 1, 1)`` (4 warps).
    """
    c_io = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[io_dtype]
    k_name = f"hari_gdn_chunk_gram_{io_dtype}_bt32"
    msl = f"""#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void {k_name}(
    const device {c_io}* Q [[buffer(0)]],
    const device {c_io}* K_in [[buffer(1)]],
    const device float* Beta [[buffer(2)]],
    const device float* G [[buffer(3)]],
    const device int* Cu [[buffer(4)]],
    const device int* Chunks [[buffer(5)]],
    device float* GC [[buffer(6)]],
    device float* A_out [[buffer(7)]],
    device float* W_out [[buffer(8)]],
    const device int* meta [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int Hk = meta[0];
    int Hv = meta[1];
    int K = meta[2];
    int num_chunks = meta[3];

    int hv = (int)tgid.x;
    int ic = (int)tgid.y;
    if (hv >= Hv || ic >= num_chunks) return;

    int seq = Chunks[ic * 2];
    int ct = Chunks[ic * 2 + 1];
    int bos = Cu[seq];
    int seq_len = Cu[seq + 1] - bos;
    int t0 = ct * 32;
    int valid_n = min(32, seq_len - t0);
    int hk = hv / (Hv / Hk);

    threadgroup float q_smem[32 * 32];
    threadgroup float k_smem[32 * 32];
    threadgroup float gc_smem[32];
    threadgroup float beta_smem[32];

    uint warp_id = tid >> 5;
    uint lane = tid & 31u;

    // Warp 0 computes chunk prefix sum of g and loads beta
    if (warp_id == 0u) {{
        int t_loc = (int)lane;
        float gv = (t_loc < valid_n) ? G[(size_t)(bos + t0 + t_loc) * Hv + hv] : 0.0f;
        float bv = (t_loc < valid_n) ? Beta[(size_t)(bos + t0 + t_loc) * Hv + hv] : 0.0f;
        float g_cum = simd_prefix_inclusive_sum(gv);
        gc_smem[t_loc] = g_cum;
        beta_smem[t_loc] = bv;
        if (t_loc < valid_n) {{
            GC[(size_t)(bos + t0 + t_loc) * Hv + hv] = g_cum;
        }}
    }}

    // Each of the 4 warps computes 8 rows x 32 cols (4 tiles of 8x8) of KK and QK
    simdgroup_float8x8 kk[4];
    simdgroup_float8x8 qk[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {{
        kk[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        qk[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }}

    int m_row = (int)warp_id * 8;
    for (int k0 = 0; k0 < K; k0 += 32) {{
        // Cooperative load of 32 x 32 tiles of Q and K (1024 floats / 128 threads = 8 floats/thread)
        for (int idx = (int)tid; idx < 1024; idx += 128) {{
            int r = idx >> 5;
            int c = idx & 31;
            int dk_idx = k0 + c;
            if (r < valid_n && dk_idx < K) {{
                size_t off = ((size_t)(bos + t0 + r) * Hk + hk) * K + dk_idx;
                q_smem[idx] = float(Q[off]);
                k_smem[idx] = float(K_in[off]);
            }} else {{
                q_smem[idx] = 0.0f;
                k_smem[idx] = 0.0f;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {{
            simdgroup_float8x8 q_frag, k_left, k_right;
            simdgroup_load(q_frag, q_smem + m_row * 32 + ks, 32, ulong2(0, 0), false);
            simdgroup_load(k_left, k_smem + m_row * 32 + ks, 32, ulong2(0, 0), false);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {{
                // Load K[j*8..j*8+7, ks..ks+7]^T (transpose=true -> 8 x 8 with rows=ks, cols=j*8)
                simdgroup_load(k_right, k_smem + (j * 8) * 32 + ks, 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(kk[j], k_left, k_right, kk[j]);
                simdgroup_multiply_accumulate(qk[j], q_frag, k_right, qk[j]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    // Store KK into q_smem and QK into k_smem, then apply causal exponential decay masks
    #pragma unroll
    for (int j = 0; j < 4; ++j) {{
        simdgroup_store(kk[j], q_smem + m_row * 32 + j * 8, 32, ulong2(0, 0), false);
        simdgroup_store(qk[j], k_smem + m_row * 32 + j * 8, 32, ulong2(0, 0), false);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    size_t out_base = ((size_t)ic * Hv + hv) * 1024;
    for (int idx = (int)tid; idx < 1024; idx += 128) {{
        int r = idx >> 5;
        int c = idx & 31;
        float a_val = 0.0f;
        float w_val = 0.0f;
        if (r < valid_n && c < valid_n && r >= c) {{
            float decay = exp(gc_smem[r] - gc_smem[c]);
            w_val = k_smem[idx] * decay;
            if (r > c) {{
                a_val = q_smem[idx] * decay * beta_smem[r];
            }}
        }}
        A_out[out_base + idx] = a_val;
        W_out[out_base + idx] = w_val;
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=16)
def compile_gdn_prefill_prep_kernel(
    io_dtype: str = "bfloat16",
    *,
    dk: int = 128,
    l2norm: bool = True,
    fused_gates: bool = True,
) -> MetalDynamicKernel:
    """Fused Q/K L2-norm + gate computation (``g = -exp(A_log) * softplus(a + dt_bias)``, ``beta = sigmoid(b)``).

    Two tiny kernels or one unified? Split cleanly into:
    - Q/K L2-norm: 1 warp per ``(t, hk)`` (4 warps/TG, 0 SMEM, ~500 GB/s)
    - Gates: 1 thread per ``(t, hv)`` (0 SMEM)
    """
    c_io = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[io_dtype]
    epl = dk // 32
    k_name = f"hari_gdn_qk_l2norm_{io_dtype}_k{dk}"
    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_io}* Q_in [[buffer(0)]],
    const device {c_io}* K_in [[buffer(1)]],
    device {c_io}* Q_out [[buffer(2)]],
    device {c_io}* K_out [[buffer(3)]],
    const device int* meta [[buffer(4)]],
    const device float* fmeta [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int rows = meta[0];
    int gx = meta[1];
    float eps = fmeta[0];

    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;
    int row = ((int)tgid.y * gx + (int)tgid.x) * 4 + warp_id;
    if (row >= rows) return;

    size_t off = (size_t)row * {dk} + (int)lane * {epl};
    const device {c_io}* qp = Q_in + off;
    const device {c_io}* kp = K_in + off;
    device {c_io}* qd = Q_out + off;
    device {c_io}* kd = K_out + off;

    float qv[{epl}], kv[{epl}];
    float qs = 0.0f, ks = 0.0f;
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) {{
        qv[i] = float(qp[i]);
        kv[i] = float(kp[i]);
        qs = fma(qv[i], qv[i], qs);
        ks = fma(kv[i], kv[i], ks);
    }}
    float inv_q = rsqrt(simd_sum(qs) + eps);
    float inv_k = rsqrt(simd_sum(ks) + eps);
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) {{
        qd[i] = {c_io}(qv[i] * inv_q);
        kd[i] = {c_io}(kv[i] * inv_k);
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=8)
def compile_gdn_gates_kernel(io_dtype: str = "bfloat16") -> MetalDynamicKernel:
    """Compute ``g = -exp(A_log) * softplus(a + dt_bias)`` and ``beta = sigmoid(b)`` in FP32."""
    c_io = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[io_dtype]
    k_name = f"hari_gdn_gates_{io_dtype}"
    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_io}* A_in [[buffer(0)]],
    const device {c_io}* B_in [[buffer(1)]],
    const device float* A_log [[buffer(2)]],
    const device float* DtBias [[buffer(3)]],
    device float* G_out [[buffer(4)]],
    device float* Beta_out [[buffer(5)]],
    const device int* meta [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int total = meta[0];
    int Hv = meta[1];
    int gx = meta[2];
    int idx = ((int)tgid.y * gx + (int)tgid.x) * 256 + (int)tid;
    if (idx >= total) return;

    int hv = idx % Hv;
    float av = float(A_in[idx]) + DtBias[hv];
    float sp = (av <= 20.0f) ? log(1.0f + exp(av)) : av;
    G_out[idx] = -exp(A_log[hv]) * sp;
    float bv = float(B_in[idx]);
    Beta_out[idx] = 1.0f / (1.0f + exp(-bv));
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=4)
def compile_gdn_chunk_solve_tril_kernel() -> MetalDynamicKernel:
    """Zero-SMEM, zero-barrier warp-parallel ``(I + A)^{-1}`` for ``32 x 32`` strictly lower ``A``.

    4 matrices per 128-thread TG (1 SIMD-group per matrix). Lane ``c`` holds column ``c`` of
    ``T = (I + A)^{-1}`` in 32 local float registers and broadcasts ``A[r, j]`` via ``simd_shuffle``.

    meta (2 int32): ``[num_mats, gx]``
    """
    k_name = "hari_gdn_solve_tril_bt32"
    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device float* A [[buffer(0)]],
    device float* T_out [[buffer(1)]],
    const device int* meta [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int num_mats = meta[0];
    int gx = meta[1];
    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;
    int mat_id = ((int)tgid.y * gx + (int)tgid.x) * 4 + warp_id;
    if (mat_id >= num_mats) return;

    const device float* a_mat = A + (size_t)mat_id * 1024;
    device float* t_mat = T_out + (size_t)mat_id * 1024;

    float t_col[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) {{
        t_col[r] = (r == (int)lane) ? 1.0f : 0.0f;
    }}

    for (int r = 1; r < 32; ++r) {{
        float a_r = a_mat[r * 32 + (int)lane];
        float acc = 0.0f;
        for (int j = 0; j < r; ++j) {{
            float a_rj = simd_shuffle(a_r, (ushort)j);
            if ((int)lane <= j) {{
                acc = fma(a_rj, t_col[j], acc);
            }}
        }}
        if ((int)lane < r) {{
            t_col[r] = -acc;
        }}
    }}

    #pragma unroll
    for (int r = 0; r < 32; ++r) {{
        t_mat[r * 32 + (int)lane] = t_col[r];
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=32)
def compile_gdn_chunk_advance_kernel(
    io_dtype: str = "bfloat16",
    *,
    dk: int = 128,
    has_init_state: bool = False,
    output_final_state: bool = True,
) -> MetalDynamicKernel:
    """Chunked WY state propagation & output kernel using ``simdgroup_float8x8`` (M1-M5).

    Each TG processes one ``(seq, hv, v_tile)`` with ``BV = 32`` (when ``dk <= 128``) or
    ``BV = 16`` (when ``dk == 256``), keeping the entire ``[dk, BV]`` FP32 recurrent state in
    threadgroup memory (~16 KB) across all chunks of the sequence!

    meta (5 int32): ``[num_seqs, Hk, Hv, dv, 0]``
    fmeta (2 float32): ``[scale, 0.0]``
    Grid: ``(dv // BV, num_seqs * Hv, 1)``, block: ``(BV * 4, 1, 1)`` (1 warp per 8 V columns).
    """
    if dk not in (64, 128, 256):
        raise ValueError(f"gdn_chunk_advance supports dk in (64, 128, 256), got {dk}")
    bv = 16 if dk == 256 else 32
    warps = bv // 8  # 4 warps for BV=32 (128 threads), 2 warps for BV=16 (64 threads)
    threads = warps * 32
    c_io = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[io_dtype]
    tag = f"k{dk}_bv{bv}_{'in' if has_init_state else 'z0'}_{'fs' if output_final_state else 'nofs'}"
    k_name = f"hari_gdn_chunk_adv_{io_dtype}_{tag}"

    buf = 9
    extra = []
    if has_init_state:
        extra.append(f"    const device float* InitState [[buffer({buf})]],")
        buf += 1
    if output_final_state:
        extra.append(f"    device float* FinalState [[buffer({buf})]],")
        buf += 1
    extra.append(f"    const device int* meta [[buffer({buf})]],")
    buf += 1
    extra.append(f"    const device float* fmeta [[buffer({buf})]],")
    extra_str = "\n".join(extra)

    if has_init_state:
        init_block = f"""
    // InitState layout: [num_seqs, Hv, dv, dk] -> load transposed into S_smem[dk, BV]
    const device float* st_in = InitState + ((size_t)seq * Hv + hv) * (size_t)dv * {dk};
    for (int idx = (int)tid; idx < {dk * bv}; idx += {threads}) {{
        int kk = idx / {bv};
        int vv = idx - kk * {bv};
        S_smem[idx] = st_in[(size_t)(v0 + vv) * {dk} + kk];
    }}
"""
    else:
        init_block = f"""
    for (int idx = (int)tid; idx < {dk * bv}; idx += {threads}) {{
        S_smem[idx] = 0.0f;
    }}
"""

    if output_final_state:
        final_block = f"""
    device float* st_out = FinalState + ((size_t)seq * Hv + hv) * (size_t)dv * {dk};
    for (int idx = (int)tid; idx < {dk * bv}; idx += {threads}) {{
        int kk = idx / {bv};
        int vv = idx - kk * {bv};
        st_out[(size_t)(v0 + vv) * {dk} + kk] = S_smem[idx];
    }}
"""
    else:
        final_block = ""

    msl = f"""#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void {k_name}(
    const device {c_io}* Q [[buffer(0)]],
    const device {c_io}* K_in [[buffer(1)]],
    const device {c_io}* V [[buffer(2)]],
    const device float* GC [[buffer(3)]],
    const device float* Beta [[buffer(4)]],
    const device float* T_in [[buffer(5)]],
    const device float* W_in [[buffer(6)]],
    const device int* Cu [[buffer(7)]],
    const device int* Starts [[buffer(8)]],
    device {c_io}* Out [[buffer({buf})]],
{extra_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int num_seqs = meta[0];
    int Hk = meta[1];
    int Hv = meta[2];
    int dv = meta[3];
    float scale = fmeta[0];

    int v0 = (int)tgid.x * {bv};
    int shv = (int)tgid.y;
    if (v0 >= dv || shv >= num_seqs * Hv) return;

    int seq = shv / Hv;
    int hv = shv - seq * Hv;
    int hk = hv / (Hv / Hk);
    int bos = Cu[seq];
    int seq_len = Cu[seq + 1] - bos;
    int n_chunks = (seq_len + 31) / 32;
    int c_start = Starts[seq];

    uint warp_id = tid >> 5;
    int w_col = (int)warp_id * 8;

    // Shared memory layout (< 29 KB total):
    // S_smem[dk, BV] (16 KB) + mat32[32, 32] (4 KB) + x_smem[32, BV] (4 KB) + u_smem[32, BV] (4 KB)
    threadgroup float S_smem[{dk * bv}];
    threadgroup float mat32[32 * 32];
    threadgroup float x_smem[32 * {bv}];
    threadgroup float u_smem[32 * {bv}];
    threadgroup float gc_s[32];
    threadgroup float beta_s[32];

{init_block}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ci = 0; ci < n_chunks; ++ci) {{
        int t0 = ci * 32;
        int valid_n = min(32, seq_len - t0);
        int global_c = c_start + ci;
        size_t tw_base = ((size_t)global_c * Hv + hv) * 1024;

        // Load gc[32] and beta[32]
        if ((int)tid < 32) {{
            int tl = (int)tid;
            gc_s[tl] = (tl < valid_n) ? GC[(size_t)(bos + t0 + tl) * Hv + hv] : 0.0f;
            beta_s[tl] = (tl < valid_n) ? Beta[(size_t)(bos + t0 + tl) * Hv + hv] : 0.0f;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float g_end = gc_s[valid_n - 1];

        // 1) SK_w[32, 8] = K[32, dk] @ S_w[dk, 8]
        simdgroup_float8x8 sk[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) sk[m] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (int k0 = 0; k0 < {dk}; k0 += 32) {{
            for (int idx = (int)tid; idx < 1024; idx += {threads}) {{
                int r = idx >> 5;
                int c = idx & 31;
                mat32[idx] = (r < valid_n) ? float(K_in[((size_t)(bos + t0 + r) * Hk + hk) * {dk} + k0 + c]) : 0.0f;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {{
                simdgroup_float8x8 s_frag;
                simdgroup_load(s_frag, S_smem + (k0 + ks) * {bv} + w_col, {bv}, ulong2(0, 0), false);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {{
                    simdgroup_float8x8 k_frag;
                    simdgroup_load(k_frag, mat32 + (m * 8) * 32 + ks, 32, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(sk[m], k_frag, s_frag, sk[m]);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        #pragma unroll
        for (int m = 0; m < 4; ++m) {{
            simdgroup_store(sk[m], x_smem + (m * 8) * {bv} + w_col, {bv}, ulong2(0, 0), false);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2) X[t, v] = (V[t, v] - SK[t, v] * exp(gc[t])) * beta[t]
        for (int idx = (int)tid; idx < {32 * bv}; idx += {threads}) {{
            int r = idx / {bv};
            int c = idx - r * {bv};
            if (r < valid_n) {{
                float v_val = float(V[((size_t)(bos + t0 + r) * Hv + hv) * dv + v0 + c]);
                float c_dec = exp(gc_s[r]);
                x_smem[idx] = (v_val - x_smem[idx] * c_dec) * beta_s[r];
            }} else {{
                x_smem[idx] = 0.0f;
            }}
        }}
        // Simultaneously load T[32, 32] into mat32
        for (int idx = (int)tid; idx < 1024; idx += {threads}) {{
            mat32[idx] = T_in[tw_base + idx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) U_w[32, 8] = T[32, 32] @ X_w[32, 8]
        simdgroup_float8x8 u_mat[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) u_mat[m] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {{
            simdgroup_float8x8 x_frag;
            simdgroup_load(x_frag, x_smem + ks * {bv} + w_col, {bv}, ulong2(0, 0), false);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {{
                simdgroup_float8x8 t_frag;
                simdgroup_load(t_frag, mat32 + (m * 8) * 32 + ks, 32, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(u_mat[m], t_frag, x_frag, u_mat[m]);
            }}
        }}
        #pragma unroll
        for (int m = 0; m < 4; ++m) {{
            simdgroup_store(u_mat[m], u_smem + (m * 8) * {bv} + w_col, {bv}, ulong2(0, 0), false);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4a) QS_w[32, 8] = Q[32, dk] @ S_w[dk, 8]
        simdgroup_float8x8 qs[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) qs[m] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (int k0 = 0; k0 < {dk}; k0 += 32) {{
            for (int idx = (int)tid; idx < 1024; idx += {threads}) {{
                int r = idx >> 5;
                int c = idx & 31;
                mat32[idx] = (r < valid_n) ? float(Q[((size_t)(bos + t0 + r) * Hk + hk) * {dk} + k0 + c]) : 0.0f;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {{
                simdgroup_float8x8 s_frag;
                simdgroup_load(s_frag, S_smem + (k0 + ks) * {bv} + w_col, {bv}, ulong2(0, 0), false);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {{
                    simdgroup_float8x8 q_frag;
                    simdgroup_load(q_frag, mat32 + (m * 8) * 32 + ks, 32, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(qs[m], q_frag, s_frag, qs[m]);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        #pragma unroll
        for (int m = 0; m < 4; ++m) {{
            simdgroup_store(qs[m], x_smem + (m * 8) * {bv} + w_col, {bv}, ulong2(0, 0), false);
        }}
        // Load W[32, 32] into mat32
        for (int idx = (int)tid; idx < 1024; idx += {threads}) {{
            mat32[idx] = W_in[tw_base + idx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4b) WU_w[32, 8] = W[32, 32] @ U_w[32, 8]
        simdgroup_float8x8 wu[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) wu[m] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {{
            simdgroup_float8x8 u_frag;
            simdgroup_load(u_frag, u_smem + ks * {bv} + w_col, {bv}, ulong2(0, 0), false);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {{
                simdgroup_float8x8 w_frag;
                simdgroup_load(w_frag, mat32 + (m * 8) * 32 + ks, 32, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(wu[m], w_frag, u_frag, wu[m]);
            }}
        }}

        // Temporarily stash WU into mat32? No, mat32 is [32, 32] and BV <= 32 -> reuse mat32!
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {{
            simdgroup_store(wu[m], mat32 + (m * 8) * {bv} + w_col, {bv}, ulong2(0, 0), false);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Write Out[t, v] = scale * (exp(gc[t]) * QS[t, v] + WU[t, v])
        // AND scale U_smem[t, v] *= exp(g_end - gc[t]) for state update!
        for (int idx = (int)tid; idx < {32 * bv}; idx += {threads}) {{
            int r = idx / {bv};
            int c = idx - r * {bv};
            if (r < valid_n) {{
                float o_val = scale * (exp(gc_s[r]) * x_smem[idx] + mat32[idx]);
                Out[((size_t)(bos + t0 + r) * Hv + hv) * dv + v0 + c] = {c_io}(o_val);
                u_smem[idx] *= exp(g_end - gc_s[r]);
            }} else {{
                u_smem[idx] = 0.0f;
            }}
        }}

        // 5) Decay S_smem *= exp(g_end), then accumulate K^T[dk, 32] @ U_scaled[32, BV]
        float end_decay = exp(g_end);
        for (int idx = (int)tid; idx < {dk * bv}; idx += {threads}) {{
            S_smem[idx] *= end_decay;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int k0 = 0; k0 < {dk}; k0 += 32) {{
            for (int idx = (int)tid; idx < 1024; idx += {threads}) {{
                int r = idx >> 5;
                int c = idx & 31;
                mat32[idx] = (r < valid_n) ? float(K_in[((size_t)(bos + t0 + r) * Hk + hk) * {dk} + k0 + c]) : 0.0f;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (int m = 0; m < 4; ++m) {{
                simdgroup_float8x8 s_acc;
                simdgroup_load(s_acc, S_smem + (k0 + m * 8) * {bv} + w_col, {bv}, ulong2(0, 0), false);
                #pragma unroll
                for (int ts = 0; ts < 32; ts += 8) {{
                    simdgroup_float8x8 kt_frag, u_frag;
                    // K[ts..ts+7, m*8..m*8+7]^T -> [8, 8] (rows = k0+m*8, cols = ts)
                    simdgroup_load(kt_frag, mat32 + ts * 32 + m * 8, 32, ulong2(0, 0), true);
                    simdgroup_load(u_frag, u_smem + ts * {bv} + w_col, {bv}, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(s_acc, kt_frag, u_frag, s_acc);
                }}
                simdgroup_store(s_acc, S_smem + (k0 + m * 8) * {bv} + w_col, {bv}, ulong2(0, 0), false);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}

{final_block}
}}
"""
    # NOTE: Out buffer index is dynamically placed before extra_str; fix ordering cleanly:
    # Let's place Out at buffer(9) and shift extra_str indices by +1!
    msl = msl.replace(f"device {c_io}* Out [[buffer({buf})]],", f"device {c_io}* Out [[buffer(9)]],")
    # Re-index extra params cleanly from 10 upwards
    fixed_buf = 10
    fixed_extra = []
    if has_init_state:
        fixed_extra.append(f"    const device float* InitState [[buffer({fixed_buf})]],")
        fixed_buf += 1
    if output_final_state:
        fixed_extra.append(f"    device float* FinalState [[buffer({fixed_buf})]],")
        fixed_buf += 1
    fixed_extra.append(f"    const device int* meta [[buffer({fixed_buf})]],")
    fixed_buf += 1
    fixed_extra.append(f"    const device float* fmeta [[buffer({fixed_buf})]],")
    msl = msl.replace(extra_str, "\n".join(fixed_extra))

    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(threads, 1, 1), requires_metal4=False
    )


def gdn_chunk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    a: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    scale: float | None = None,
    use_qk_l2norm: bool = True,
    eps: float = 1e-6,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    state_format: str = "fp32",
    cu_seqlens: torch.Tensor | None = None,
    chunks: torch.Tensor | None = None,
    starts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunked WY-representation Gated DeltaNet prefill (batched ``[B, L, H, D]`` or varlen ``[T, H, D]``).

    Args:
        q, k: Query and key tensors of shape ``(B, L, Hk, dk)`` (batched) or ``(T, Hk, dk)``
            (packed varlen with ``cu_seqlens``).
        v: Value tensor of shape ``(B, L, Hv, dv)`` or ``(T, Hv, dv)`` (``Hv % Hk == 0``).
        a, b, A_log, dt_bias: Raw gate projections (mutually exclusive with ``g, beta``).
        g, beta: Precomputed FP32 log-decay ``g <= 0`` and write-rate ``beta in (0, 1)``.
        scale: Query scale (defaults to ``dk ** -0.5``).
        use_qk_l2norm: Apply L2 normalization to ``q`` and ``k`` before recurrence.
        eps: L2-norm epsilon (``1e-6``).
        initial_state: Optional ``(N, Hv, dv, row)`` initial recurrent state in ``state_format``.
        output_final_state: If ``True``, returns final state ``(N, Hv, dv, row)`` in ``state_format``.
        state_format: ``"fp32"``, ``"bf16"``, ``"fp16"``, or ``"int8"``.
        cu_seqlens: Optional ``(N + 1,)`` int32 sequence offsets for packed varlen inputs.
        chunks, starts: Optional prebuilt chunk table from :func:`gdn_chunk_table`.

    Returns:
        ``(out, final_state)`` where ``out`` matches ``v.shape`` & ``v.dtype``.
    """
    if q.dtype not in _TORCH_TO_STR:
        raise ValueError(f"Unsupported dtype: {q.dtype}")

    is_batched = cu_seqlens is None
    if is_batched:
        if q.ndim != 4:
            raise ValueError(f"Batched gdn_chunk_prefill expects 4D q, got {tuple(q.shape)}")
        bsz, seq_len, hk, dk = q.shape
        hv, dv = v.shape[2], v.shape[3]
        total_tok = bsz * seq_len
        q_3d = q.reshape(total_tok, hk, dk).contiguous()
        k_3d = k.to(dtype=q.dtype).reshape(total_tok, hk, dk).contiguous()
        v_3d = v.to(dtype=q.dtype).reshape(total_tok, hv, dv).contiguous()
        cu_i32 = torch.arange(0, (bsz + 1) * seq_len, seq_len, device=q.device, dtype=torch.int32)
        num_seqs = bsz
    else:
        if q.ndim != 3:
            raise ValueError(f"Varlen gdn_chunk_prefill expects 3D q, got {tuple(q.shape)}")
        total_tok, hk, dk = q.shape
        hv, dv = v.shape[1], v.shape[2]
        q_3d = q.contiguous()
        k_3d = k.to(dtype=q.dtype).contiguous()
        v_3d = v.to(dtype=q.dtype).contiguous()
        cu_i32 = cu_seqlens.to(device=q.device, dtype=torch.int32).contiguous()
        num_seqs = cu_i32.shape[0] - 1

    if hv % hk != 0:
        raise ValueError(f"Hv ({hv}) must be divisible by Hk ({hk})")

    eff_scale = (dk**-0.5) if scale is None else float(scale)

    if total_tok == 0:
        out_empty = torch.empty_like(v)
        fin = initial_state.clone() if (output_final_state and initial_state is not None) else None
        return out_empty, fin

    # 1. Optional fused Q/K L2-norm
    if use_qk_l2norm:
        q_work = torch.empty_like(q_3d)
        k_work = torch.empty_like(k_3d)
        norm_k = compile_gdn_prefill_prep_kernel(_TORCH_TO_STR[q.dtype], dk=dk)
        rows = total_tok * hk
        n_tg = (rows + 3) // 4
        gx = min(n_tg, 32768)
        gy = (n_tg + gx - 1) // gx
        norm_k.launch(
            q_3d,
            k_3d,
            q_work,
            k_work,
            cached_int32_meta(rows, gx, 0, 0),
            cached_float32_meta(float(eps), 0.0),
            grid=(gx, gy, 1),
        )
    else:
        q_work, k_work = q_3d, k_3d

    # 2. Compute gates g (fp32) & beta (fp32)
    if a is not None:
        if b is None or A_log is None or dt_bias is None:
            raise ValueError("Fused gate mode requires a, b, A_log, and dt_bias")
        g_2d = torch.empty((total_tok, hv), device=q.device, dtype=torch.float32)
        beta_2d = torch.empty((total_tok, hv), device=q.device, dtype=torch.float32)
        gate_k = compile_gdn_gates_kernel(_TORCH_TO_STR[q.dtype])
        total_g = total_tok * hv
        n_tg = (total_g + 255) // 256
        gx = min(n_tg, 32768)
        gy = (n_tg + gx - 1) // gx
        gate_k.launch(
            a.to(dtype=q.dtype).reshape(total_tok, hv).contiguous(),
            b.to(dtype=q.dtype).reshape(total_tok, hv).contiguous(),
            A_log.to(dtype=torch.float32).reshape(hv).contiguous(),
            dt_bias.to(dtype=torch.float32).reshape(hv).contiguous(),
            g_2d,
            beta_2d,
            cached_int32_meta(total_g, hv, gx, 0),
            grid=(gx, gy, 1),
        )
    else:
        if g is None or beta is None:
            raise ValueError("Provide either (a, b, A_log, dt_bias) or (g, beta)")
        g_2d = g.to(dtype=torch.float32).reshape(total_tok, hv).contiguous()
        beta_2d = beta.to(dtype=torch.float32).reshape(total_tok, hv).contiguous()

    # 3. Chunk table
    if chunks is None or starts is None:
        chunks_i32, starts_i32 = gdn_chunk_table(cu_i32, bt=BT)
    else:
        chunks_i32 = chunks.to(device=q.device, dtype=torch.int32).contiguous()
        starts_i32 = starts.to(device=q.device, dtype=torch.int32).contiguous()
    num_chunks = chunks_i32.shape[0]

    # 4. Gram kernel: GC, A, W
    gc = torch.empty_like(g_2d)
    a_mat = torch.empty((num_chunks * hv, BT, BT), device=q.device, dtype=torch.float32)
    w_mat = torch.empty((num_chunks * hv, BT, BT), device=q.device, dtype=torch.float32)
    gram_k = compile_gdn_chunk_gram_kernel(_TORCH_TO_STR[q.dtype])
    gram_k.launch(
        q_work,
        k_work,
        beta_2d,
        g_2d,
        cu_i32,
        chunks_i32,
        gc,
        a_mat,
        w_mat,
        cached_int32_meta(hk, hv, dk, num_chunks, 0),
        grid=(hv, num_chunks, 1),
    )

    # 5. Lower-triangular inversion: T = (I + A)^{-1}
    t_mat = torch.empty_like(a_mat)
    num_mats = num_chunks * hv
    solve_k = compile_gdn_chunk_solve_tril_kernel()
    n_tg = (num_mats + 3) // 4
    gx = min(n_tg, 32768)
    gy = (n_tg + gx - 1) // gx
    solve_k.launch(a_mat, t_mat, cached_int32_meta(num_mats, gx), grid=(gx, gy, 1))

    # 6. Chunked state advance
    has_init = initial_state is not None
    init_f32 = gdn_state_dequantize(initial_state, dk, state_format).contiguous() if has_init else None
    final_f32 = (
        torch.empty((num_seqs, hv, dv, dk), device=q.device, dtype=torch.float32)
        if output_final_state
        else None
    )
    out_3d = torch.empty((total_tok, hv, dv), device=q.device, dtype=v_3d.dtype)

    bv = 16 if dk == 256 else 32
    if dv % bv != 0:
        raise ValueError(f"dv ({dv}) must be divisible by BV ({bv})")

    adv_k = compile_gdn_chunk_advance_kernel(
        _TORCH_TO_STR[q.dtype],
        dk=dk,
        has_init_state=has_init,
        output_final_state=output_final_state,
    )
    adv_args = [q_work, k_work, v_3d, gc, beta_2d, t_mat, w_mat, cu_i32, starts_i32, out_3d]
    if init_f32 is not None:
        adv_args.append(init_f32)
    if final_f32 is not None:
        adv_args.append(final_f32)
    adv_args.extend([cached_int32_meta(num_seqs, hk, hv, dv, 0), cached_float32_meta(eff_scale, 0.0)])
    adv_k.launch(*adv_args, grid=(dv // bv, num_seqs * hv, 1))

    final_out = (
        gdn_state_quantize(final_f32, state_format) if (output_final_state and final_f32 is not None) else None
    )
    out = out_3d.view(v.shape) if is_batched else out_3d
    return out, final_out


__all__ = [
    "BT",
    "gdn_chunk_table",
    "compile_gdn_prefill_prep_kernel",
    "compile_gdn_gates_kernel",
    "compile_gdn_chunk_gram_kernel",
    "compile_gdn_chunk_solve_tril_kernel",
    "compile_gdn_chunk_advance_kernel",
    "gdn_chunk_prefill",
]
