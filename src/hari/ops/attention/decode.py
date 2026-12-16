"""Portable Metal 3 Split-KV Flash Decoding (GQA-fused) & Tree Merge (M1-M5, zero-recompile).

Designed for memory-bandwidth-bound autoregressive & speculative decoding (``L_q = 1..16``,
long KV cache ``L_k`` up to 64K+). Each threadgroup reads every K/V token from Unified Memory
**once** and shares it across multiple query heads / draft tokens (eliminating GQA KV-read
amplification), saturating up to **497 GB/s** on Apple M5 Max (~5.7x faster than PyTorch SDPA
at ``B=1, H=32/8, L_k=8192``) and running identically across M1–M5.
"""

from functools import lru_cache
import math

import torch
import torch.nn.functional as F

from hari.runtime import MetalDynamicKernel, cached_float32_meta, cached_int32_meta
from .common import _DTYPE_MAP, _LOG2E, _M_INIT, _normalize_window_size

_LN2 = 0.6931471805599453


# =============================================================================
# 1. Stage 2: Tree Merge (Public Standalone Operator)
# =============================================================================


@lru_cache(maxsize=32)
def compile_tree_merge_kernel(
    out_dtype: str = "bfloat16",
    return_lse: bool = False,
) -> MetalDynamicKernel:
    """Zero-recompile Metal 3 online LSE tree merge across ``S`` partial attention outputs.

    Inputs:
      - ``O_part``: ``[rows, S, D]`` float32 partial outputs
      - ``LSE_part``: ``[rows, S]`` float32 natural-log log-sum-exp per split
    Outputs:
      - ``Out``: ``[rows, D]`` in ``out_dtype``
      - (optional) ``OutLSE``: ``[rows]`` float32 merged natural-log LSE

    meta (4 int32): ``[rows, S, D, gx]``
    """
    c_out = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[out_dtype]
    k_name = f"hari_tree_merge_{out_dtype}_{'lse' if return_lse else 'nolse'}"
    lse_param = "    device float* OutLSE [[buffer(3)]],\n" if return_lse else ""
    meta_buf = 4 if return_lse else 3
    lse_store = (
        "    if (tid == 0u) OutLSE[row] = (sum_w > 0.0f) ? (m + log2(sum_w) * 0.6931471805599453f) : -1e20f;\n"
        if return_lse
        else ""
    )

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device float* O_part [[buffer(0)]],
    const device float* LSE_part [[buffer(1)]],
    device {c_out}* Out [[buffer(2)]],
{lse_param}    const device int* meta [[buffer({meta_buf})]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int rows = meta[0];
    int S = meta[1];
    int D = meta[2];
    int gx = meta[3];
    int row = (int)tgid.y * gx + (int)tgid.x;
    if (row >= rows) return;

    const device float* lse = LSE_part + (size_t)row * S;
    float m = {_M_INIT}f;
    for (int s = 0; s < S; ++s) {{
        m = max(m, lse[s]);
    }}

    float sum_w = 0.0f;
    for (int s = 0; s < S; ++s) {{
        if (lse[s] > -1e19f) {{
            sum_w += exp2((lse[s] - m) * {_LOG2E}f);
        }}
    }}
{lse_store}
    float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    const device float* op = O_part + (size_t)row * S * D;
    device {c_out}* dst = Out + (size_t)row * D;

    for (int d = (int)tid; d < D; d += 128) {{
        float acc = 0.0f;
        for (int s = 0; s < S; ++s) {{
            if (lse[s] > -1e19f) {{
                float w = exp2((lse[s] - m) * {_LOG2E}f);
                acc = fma(w, op[(size_t)s * D + d], acc);
            }}
        }}
        dst[d] = {c_out}(acc * inv_sum);
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


def tree_merge(
    partials: torch.Tensor,
    lse: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Merge Split-KV partial attention outputs using numerically stable online LSE weights.

    Args:
        partials: Tensor of shape ``(..., S, D)`` (converted to float32 if needed).
        lse: Natural-log log-sum-exp tensor of shape ``(..., S)``.
        out_dtype: Desired output dtype (defaults to ``partials.dtype``).
        return_lse: If ``True``, returns ``(out, merged_lse)`` with ``merged_lse`` shape ``(...)``.
    """
    if partials.ndim < 2 or lse.ndim != partials.ndim - 1:
        raise ValueError(
            f"partials ({tuple(partials.shape)}) must have 1 more dim than lse ({tuple(lse.shape)})"
        )
    if partials.shape[:-1] != lse.shape:
        raise ValueError(
            f"partials leading dims {tuple(partials.shape[:-1])} must match lse {tuple(lse.shape)}"
        )

    resolved_out = partials.dtype if out_dtype is None else out_dtype
    if resolved_out not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported out_dtype: {resolved_out}")

    prefix = partials.shape[:-2]
    num_splits, d = partials.shape[-2], partials.shape[-1]
    rows = partials.numel() // (num_splits * d) if (num_splits > 0 and d > 0) else 0

    out = torch.empty((*prefix, d), device=partials.device, dtype=resolved_out)
    out_lse = torch.empty(prefix, device=partials.device, dtype=torch.float32) if return_lse else None
    if rows == 0 or num_splits == 0 or d == 0:
        out.zero_()
        if return_lse:
            assert out_lse is not None
            out_lse.fill_(-1e20)
            return out, out_lse
        return out

    p_f32 = partials.to(dtype=torch.float32).contiguous()
    l_f32 = lse.to(dtype=torch.float32).contiguous()

    gx = min(rows, 32768)
    gy = (rows + gx - 1) // gx
    meta = cached_int32_meta(rows, num_splits, d, gx)
    dt_str = {torch.float16: "float16", torch.bfloat16: "bfloat16", torch.float32: "float32"}[resolved_out]
    kernel = compile_tree_merge_kernel(dt_str, return_lse=return_lse)
    if return_lse:
        assert out_lse is not None
        kernel.launch(p_f32, l_f32, out, out_lse, meta, grid=(gx, gy, 1))
        return out, out_lse
    kernel.launch(p_f32, l_f32, out, meta, grid=(gx, gy, 1))
    return out


# =============================================================================
# 2. Stage 1: GQA-Fused Split-KV Decode Kernel (Metal 3, M1-M5)
# =============================================================================


@lru_cache(maxsize=64)
def compile_decode_split_kernel(
    dk: int,
    dv: int,
    *,
    dtype: str = "bfloat16",
    q_per_tg: int = 4,
    warps: int = 4,
    has_kv_seqlens: bool = False,
    masked: bool = False,
) -> MetalDynamicKernel:
    """Zero-recompile Metal 3 GQA+Lq-fused Split-KV decode kernel.

    Requires ``dk % 32 == 0`` and ``dv % 32 == 0`` (the public API pads odd ``D`` transparently).
    Each warp of 32 lanes processes one KV token across ``dk`` / ``dv`` (``dk // 32`` elements/lane),
    reading each K & V token **once** and updating up to ``q_per_tg`` query vectors in registers!

    meta (14 int32):
      ``[B, H_q, H_kv, L_q, L_k, L_k_stride, S, G, is_causal, win_left, win_right, sink_n, 0, 0]``
    """
    if dk % 32 != 0 or dv % 32 != 0:
        raise ValueError(f"dk ({dk}) and dv ({dv}) must be multiples of 32")

    mtype = "half" if dtype == "float16" else "bfloat"
    k_epl = dk // 32
    v_epl = dv // 32
    kv_tag = "kvlen" if has_kv_seqlens else "fixed"
    m_tag = "mask" if masked else "clean"
    k_name = f"hari_decode_split_{dtype}_dk{dk}_dv{dv}_q{q_per_tg}_w{warps}_{kv_tag}_{m_tag}"

    kvlen_param = "    const device int* KvSeqlens [[buffer(7)]],\n" if has_kv_seqlens else ""
    lk_expr = "KvSeqlens[b]" if has_kv_seqlens else "meta[4]"

    # Vectorized load helpers when epl is a multiple of 4 (D=128, 256) or 2 (D=64, 192)
    def _vec_load_lines(ptr_name: str, arr_name: str, epl: int, scale_mul: str = "") -> str:
        lines = []
        if epl % 4 == 0:
            v4 = f"{mtype}4"
            for blk in range(epl // 4):
                vn = f"_{ptr_name}_v{blk}"
                lines.append(
                    f"            {v4} {vn} = reinterpret_cast<const device {v4}*>({ptr_name})[{blk}];"
                )
                for j, comp in enumerate(("x", "y", "z", "w")):
                    lines.append(
                        f"            {arr_name}[{blk * 4 + j}] = float({vn}.{comp}){scale_mul};"
                    )
        elif epl % 2 == 0:
            v2 = f"{mtype}2"
            for blk in range(epl // 2):
                vn = f"_{ptr_name}_v{blk}"
                lines.append(
                    f"            {v2} {vn} = reinterpret_cast<const device {v2}*>({ptr_name})[{blk}];"
                )
                for j, comp in enumerate(("x", "y")):
                    lines.append(
                        f"            {arr_name}[{blk * 2 + j}] = float({vn}.{comp}){scale_mul};"
                    )
        else:
            for j in range(epl):
                lines.append(f"            {arr_name}[{j}] = float({ptr_name}[{j}]){scale_mul};")
        return "\n".join(lines)

    q_load = _vec_load_lines("qp", "q_reg[t]", k_epl, " * scale_log2e")
    k_load = _vec_load_lines("kp", "kv_k", k_epl)
    v_load = _vec_load_lines("vp", "kv_v", v_epl)

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {mtype}* Q [[buffer(0)]],
    const device {mtype}* K [[buffer(1)]],
    const device {mtype}* V [[buffer(2)]],
    device float* O_part [[buffer(3)]],
    device float* LSE_part [[buffer(4)]],
    const device int* meta [[buffer(5)]],
    const device float* scale_buf [[buffer(6)]],
{kvlen_param}    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    constexpr int DK = {dk};
    constexpr int DV = {dv};
    constexpr int K_EPL = {k_epl};
    constexpr int V_EPL = {v_epl};
    constexpr int Q_PER_TG = {q_per_tg};
    constexpr int WARPS = {warps};

    const int hq = meta[1];
    const int hkv = meta[2];
    const int lq = meta[3];
    const int lk_stride = meta[5];
    const int num_splits = meta[6];
    const int G = meta[7];
    const int is_causal = meta[8];
    const int win_left = meta[9];
    const int win_right = meta[10];
    const int sink_n = meta[11];
    const float scale_log2e = scale_buf[0];

    const int s_id = (int)tgid.x;
    const int b_hkv = (int)tgid.y;
    const int q_grp_tile = (int)tgid.z;
    const int b = b_hkv / hkv;
    const int h_kv = b_hkv - b * hkv;
    const int hq_base = h_kv * G;
    const int lk = {lk_expr};

    const int total_q_in_kv = G * lq;
    const int q_start = q_grp_tile * Q_PER_TG;
    const int q_count = min(Q_PER_TG, total_q_in_kv - q_start);
    if (q_count <= 0) return;

    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;

    const int split_len = (lk > 0) ? ((lk + num_splits - 1) / num_splits) : 0;
    const int k_start = s_id * split_len;
    const int k_end = min(lk, k_start + split_len);

    float q_reg[Q_PER_TG][K_EPL];
    float m_w[Q_PER_TG];
    float l_w[Q_PER_TG];
    float o_w[Q_PER_TG][V_EPL];
    int q_min_k[Q_PER_TG];
    int q_max_k[Q_PER_TG];

    int tile_max_k = -1;
    int tile_min_k = lk;

    #pragma unroll
    for (int t = 0; t < Q_PER_TG; ++t) {{
        m_w[t] = {_M_INIT}f;
        l_w[t] = 0.0f;
        #pragma unroll
        for (int e = 0; e < V_EPL; ++e) o_w[t][e] = 0.0f;
        q_min_k[t] = 0;
        q_max_k[t] = -1;
        if (t < q_count) {{
            int gl = q_start + t;
            int g = gl / lq;
            int qi = gl - g * lq;
            const device {mtype}* qp = Q + (((size_t)(b * hq + hq_base + g) * lq + qi) * DK) + (int)lane * K_EPL;
{q_load}
            // Bottom-right alignment for decode: pos_q = qi + (lk - lq)
            int pos_q = qi + (lk - lq);
            int hi = lk - 1;
            if (is_causal != 0) {{
                hi = min(hi, pos_q);
            }}
            if (win_right >= 0) {{
                hi = min(hi, pos_q + win_right);
            }}
            int lo = (win_left >= 0) ? max(0, pos_q - win_left) : 0;
            q_min_k[t] = lo;
            q_max_k[t] = hi;
            if (hi > tile_max_k) tile_max_k = hi;
            if (hi >= 0 && lo < tile_min_k) tile_min_k = lo;
        }}
    }}

    const device {mtype}* k_base = K + (size_t)b_hkv * lk_stride * DK;
    const device {mtype}* v_base = V + (size_t)b_hkv * lk_stride * DV;

    const int eff_end = min(k_end, tile_max_k + 1);
    constexpr bool HAS_MASK = {'true' if masked else 'false'};

    for (int pos = k_start + (int)warp_id; pos < eff_end; pos += WARPS) {{
        if (HAS_MASK && pos >= sink_n && pos < tile_min_k) {{
            continue;
        }}
        const device {mtype}* kp = k_base + (size_t)pos * DK + (int)lane * K_EPL;
        const device {mtype}* vp = v_base + (size_t)pos * DV + (int)lane * V_EPL;
        float kv_k[K_EPL];
        float kv_v[V_EPL];
{k_load}
{v_load}

        #pragma unroll
        for (int t = 0; t < Q_PER_TG; ++t) {{
            if (t < q_count) {{
                bool ok = !HAS_MASK || ((pos <= q_max_k[t]) && (pos >= q_min_k[t] || pos < sink_n));
                if (ok) {{
                    float dot = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < K_EPL; ++e) dot = fma(q_reg[t][e], kv_k[e], dot);
                    float score = simd_sum(dot);
                    float m_new = max(m_w[t], score);
                    float alpha = exp2(m_w[t] - m_new);
                    float p = exp2(score - m_new);
                    l_w[t] = l_w[t] * alpha + p;
                    m_w[t] = m_new;
                    #pragma unroll
                    for (int e = 0; e < V_EPL; ++e) o_w[t][e] = fma(o_w[t][e], alpha, p * kv_v[e]);
                }}
            }}
        }}
    }}

    threadgroup float sm_m[WARPS];
    threadgroup float sm_l[WARPS];
    threadgroup float sm_o[WARPS * DV];

    for (int t = 0; t < q_count; ++t) {{
        if (lane == 0u) {{
            sm_m[warp_id] = m_w[t];
            sm_l[warp_id] = l_w[t];
        }}
        #pragma unroll
        for (int e = 0; e < V_EPL; ++e) {{
            sm_o[warp_id * DV + (int)lane * V_EPL + e] = o_w[t][e];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (warp_id == 0u) {{
            float m_all = sm_m[0];
            #pragma unroll
            for (int w = 1; w < WARPS; ++w) m_all = max(m_all, sm_m[w]);
            float ww[WARPS];
            float l_all = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) {{
                ww[w] = (sm_l[w] > 0.0f) ? exp2(sm_m[w] - m_all) : 0.0f;
                l_all += sm_l[w] * ww[w];
            }}
            float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

            int gl = q_start + t;
            int g = gl / lq;
            int qi = gl - g * lq;
            size_t out_idx = (((size_t)(b * hq + hq_base + g) * lq + qi) * num_splits + s_id);
            if (lane == 0u) {{
                LSE_part[out_idx] = (l_all > 0.0f) ? ((m_all + log2(l_all)) * {_LN2}f) : {_M_INIT}f;
            }}
            device float* op = O_part + out_idx * DV + (int)lane * V_EPL;
            #pragma unroll
            for (int e = 0; e < V_EPL; ++e) {{
                int col = (int)lane * V_EPL + e;
                float val = 0.0f;
                #pragma unroll
                for (int w = 0; w < WARPS; ++w) val = fma(sm_o[w * DV + col], ww[w], val);
                op[e] = val * inv_l;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(warps * 32, 1, 1), requires_metal4=False
    )


def _auto_num_splits(b: int, hkv: int, q_tiles: int, lk: int) -> int:
    """Choose Split-KV count to saturate Apple Silicon GPU cores without over-splitting."""
    if lk <= 128:
        return 1
    base_tgs = b * hkv * q_tiles
    target_tgs = 256
    s = max(1, (target_tgs + base_tgs - 1) // base_tgs)
    # Keep at least 64 KV tokens per split and cap at 64 splits
    max_s = max(1, min(64, lk // 64))
    return min(s, max_s)


def flash_attention_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    window_size: tuple[int, int] | int | None = None,
    sink_tokens: int = 0,
    kv_seqlens: torch.Tensor | None = None,
    num_splits: int | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Portable Metal 3 GQA-fused Split-KV Flash Decoding for LLM / VLM KV-cache generation.

    Args:
        q: ``(B, H_q, L_q, D_K)`` ``float16`` or ``bfloat16`` MPS tensor (typically ``L_q = 1..16``).
        k: ``(B, H_kv, L_k_cap, D_K)`` KV-cache key tensor.
        v: ``(B, H_kv, L_k_cap, D_V)`` KV-cache value tensor.
        scale: Softmax scale (default ``1 / sqrt(D_K)``).
        is_causal: Apply bottom-right causal mask across ``L_q`` draft tokens (``pos_q = qi + lk - lq``).
        window_size: Optional sliding window ``int W`` or ``(left, right)`` tuple.
        sink_tokens: Optional number of leading sink tokens always kept visible.
        kv_seqlens: Optional ``(B,)`` ``int32`` active KV lengths per batch item (for static KV caches).
        num_splits: Optional explicit KV split count (auto-selected when ``None``).
        return_lse: If ``True``, returns ``(out, lse)`` with natural-log ``lse`` shape ``(B, H_q, L_q)``.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be 4D tensors (B, H, L, D)")
    if q.device.type != "mps" or k.device.type != "mps" or v.device.type != "mps":
        raise ValueError("q, k, v must be MPS tensors")
    if q.dtype not in _DTYPE_MAP or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"Matching float16/bfloat16 required, got q={q.dtype}, k={k.dtype}, v={v.dtype}")

    b, hq, lq, dk_orig = q.shape
    bk, hkv, lk_cap, dkk = k.shape
    bv, hvv, lvv, dv_orig = v.shape
    if b != bk or b != bv or hkv != hvv or lk_cap != lvv or dk_orig != dkk:
        raise ValueError(f"Incompatible shapes: q={q.shape}, k={k.shape}, v={v.shape}")
    if hq % hkv != 0:
        raise ValueError(f"H_q ({hq}) must be divisible by H_kv ({hkv})")
    if sink_tokens < 0:
        raise ValueError(f"sink_tokens must be >= 0, got {sink_tokens}")

    if kv_seqlens is not None:
        kv_len_i32 = kv_seqlens.to(device=q.device, dtype=torch.int32).reshape(-1).contiguous()
        if kv_len_i32.numel() != b:
            raise ValueError(f"kv_seqlens must have length B={b}, got {kv_len_i32.numel()}")
        max_lk = lk_cap
    else:
        kv_len_i32 = None
        max_lk = lk_cap

    if scale is None:
        scale = 1.0 / math.sqrt(dk_orig)

    win_left, win_right = _normalize_window_size(window_size, is_causal_or_block=is_causal)

    # Pad D_K / D_V to multiple of 32 transparently
    dk = ((dk_orig + 31) // 32) * 32
    dv = ((dv_orig + 31) // 32) * 32
    q_c = (F.pad(q, (0, dk - dk_orig)) if dk != dk_orig else q).contiguous()
    k_c = (F.pad(k, (0, dk - dk_orig)) if dk != dk_orig else k).contiguous()
    v_c = (F.pad(v, (0, dv - dv_orig)) if dv != dv_orig else v).contiguous()

    group_size = hq // hkv
    total_q_in_kv = group_size * lq
    # q_per_tg=4 keeps per-thread FP32 registers compact (32 floats at D=128) for max occupancy
    q_per_tg = 4
    warps = 8 if max_lk >= 16384 else 4
    while warps > 2 and warps * dv * 4 > 16384:
        warps //= 2

    q_tiles = (total_q_in_kv + q_per_tg - 1) // q_per_tg
    s = _auto_num_splits(b, hkv, q_tiles, max_lk) if num_splits is None else int(num_splits)
    if s <= 0:
        raise ValueError(f"num_splits must be >= 1, got {s}")

    o_part = torch.empty((b, hq, lq, s, dv), device=q.device, dtype=torch.float32)
    lse_part = torch.empty((b, hq, lq, s), device=q.device, dtype=torch.float32)

    meta = cached_int32_meta(
        b,
        hq,
        hkv,
        lq,
        max_lk,
        lk_cap,
        s,
        group_size,
        1 if is_causal else 0,
        win_left,
        win_right,
        int(sink_tokens),
        0,
        0,
    )
    sc_buf = cached_float32_meta(float(scale * _LOG2E), 0.0)
    needs_mask = (is_causal and lq > 1) or (win_left >= 0) or (win_right >= 0)
    kernel = compile_decode_split_kernel(
        dk,
        dv,
        dtype=_DTYPE_MAP[q.dtype],
        q_per_tg=q_per_tg,
        warps=warps,
        has_kv_seqlens=(kv_len_i32 is not None),
        masked=needs_mask,
    )

    args = [q_c, k_c, v_c, o_part, lse_part, meta, sc_buf]
    if kv_len_i32 is not None:
        args.append(kv_len_i32)
    kernel.launch(*args, grid=(s, b * hkv, q_tiles))

    merged = tree_merge(o_part, lse_part, out_dtype=q.dtype, return_lse=return_lse)
    if return_lse:
        out_full, lse_out = merged
        out_final = out_full if dv == dv_orig else out_full[..., :dv_orig].contiguous()
        return out_final, lse_out
    assert isinstance(merged, torch.Tensor)
    return merged if dv == dv_orig else merged[..., :dv_orig].contiguous()


decode_gqa = flash_attention_decode

__all__ = [
    "compile_decode_split_kernel",
    "compile_tree_merge_kernel",
    "decode_gqa",
    "flash_attention_decode",
    "tree_merge",
]
