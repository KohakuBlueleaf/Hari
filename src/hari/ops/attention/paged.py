"""General Paged KV-Cache Attention kernels for Apple Silicon Metal 3 (M1-M5).

Matches Tokenomos's paged KV layout directly:
- ``k_cache, v_cache``: ``[num_pages, page_size, Hkv, D]`` (page 0 is the null page)
- ``page_table``: ``[num_slots, max_pages]`` int32 (slot 0 is the null slot)
- Supports arbitrary ``head_dim in (64, 128, 192, 256)``, arbitrary GQA group size ``G = Hq // Hkv``,
  causal masking, sliding window, logit softcap, optional fused output sigmoid gate (Qwen3.5/4),
  and Split-KV parallelism via :func:`hari.ops.attention.decode.tree_merge`.
"""

from functools import lru_cache
import math

import torch

from hari.runtime import MetalDynamicKernel, cached_float32_meta, cached_int32_meta

from .decode import tree_merge

_TORCH_TO_STR = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


@lru_cache(maxsize=16)
def compile_write_paged_kv_kernel(dtype: str = "bfloat16") -> MetalDynamicKernel:
    """Scatter packed ``K, V [T, Hkv, D]`` into paged cache ``[pages, P, Hkv, D]``.

    Skips null slots (``slot <= 0``) and null pages (``page <= 0``).
    meta (5 int32): ``[T, Hkv, D, page_size, max_pages]``
    Grid: ``(Hkv, T, 1)``, block: ``(256, 1, 1)``.
    """
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    k_name = f"hari_write_paged_kv_{dtype}"
    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* K_in [[buffer(0)]],
    const device {c_t}* V_in [[buffer(1)]],
    device {c_t}* K_cache [[buffer(2)]],
    device {c_t}* V_cache [[buffer(3)]],
    const device int* Slots [[buffer(4)]],
    const device int* Positions [[buffer(5)]],
    const device int* PageTable [[buffer(6)]],
    const device int* meta [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int T = meta[0];
    int Hkv = meta[1];
    int D = meta[2];
    int P = meta[3];
    int max_pages = meta[4];

    int hkv = (int)tgid.x;
    int t = (int)tgid.y;
    if (t >= T || hkv >= Hkv) return;

    int slot = Slots[t];
    if (slot <= 0) return;
    int pos = Positions[t];
    if (pos < 0) return;
    int p_idx = pos / P;
    int p_off = pos - p_idx * P;
    if (p_idx >= max_pages) return;
    int page = PageTable[(size_t)slot * max_pages + p_idx];
    if (page <= 0) return;

    size_t src_base = ((size_t)t * Hkv + hkv) * D;
    size_t dst_base = (((size_t)page * P + p_off) * Hkv + hkv) * D;
    for (int d = (int)tid; d < D; d += 256) {{
        K_cache[dst_base + d] = K_in[src_base + d];
        V_cache[dst_base + d] = V_in[src_base + d];
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=64)
def compile_paged_gqa_split_kernel(
    dtype: str = "bfloat16",
    *,
    head_dim: int = 256,
    g_tile: int = 8,
    has_window: bool = False,
    has_softcap: bool = False,
    write_direct: bool = False,
    has_out_gate: bool = False,
) -> MetalDynamicKernel:
    """GQA-fused 4-token-tiled Metal 3 paged attention kernel (decode, MTP multi-query, or prefill).

    Each threadgroup has ``g_tile`` warps (up to 8 warps = 256 threads), sharing every 4-token
    paged K/V SMEM tile across ``g_tile`` query heads simultaneously (up to 8x KV bandwidth gain).
    - When ``write_direct=False``: writes Split-KV partials ``O_part [rows, S, D]`` (fp32) &
      ``LSE [rows, S]`` (fp32) for :func:`tree_merge`.
    - When ``write_direct=True`` (``num_splits == 1``): normalizes and writes directly to
      ``Out [T_q, Hq, D]`` in ``dtype`` (with optional fused ``* sigmoid(OutGate)``!).

    meta (10 int32): ``[T_q, Hq, Hkv, G, P, max_pages, num_splits, window, g_chunks, 0]``
    fmeta (2 float32): ``[scale, softcap]``
    Grid: ``(num_splits, T_q * Hkv * g_chunks, 1)``, block: ``(g_tile * 32, 1, 1)``.
    """
    if head_dim % 32 != 0 or head_dim > 256:
        raise ValueError(f"paged_attention supports head_dim in {{32,64,96,128,160,192,224,256}}, got {head_dim}")
    if g_tile < 1 or g_tile > 8:
        raise ValueError(f"g_tile must be in [1, 8], got {g_tile}")

    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    epl = head_dim // 32
    threads = g_tile * 32
    tag = (
        f"d{head_dim}_gt{g_tile}_{'win' if has_window else 'full'}_"
        f"{'sc' if has_softcap else 'nosc'}_{'dir' if write_direct else 'spl'}_"
        f"{'og' if has_out_gate else 'noog'}"
    )
    k_name = f"hari_paged_gqa_{dtype}_{tag}"

    buf = 6
    extra = []
    if write_direct:
        extra.append(f"    device {c_t}* Out [[buffer({buf})]],")
        buf += 1
        if has_out_gate:
            extra.append(f"    const device {c_t}* OutGate [[buffer({buf})]],")
            buf += 1
    else:
        extra.append(f"    device float* O_part [[buffer({buf})]],")
        buf += 1
        extra.append(f"    device float* LSE [[buffer({buf})]],")
        buf += 1
    extra.append(f"    const device int* meta [[buffer({buf})]],")
    buf += 1
    extra.append(f"    const device float* fmeta [[buffer({buf})]],")
    extra_str = "\n".join(extra)

    score_expr = "float sc = simd_sum(dot) * scale;"
    if has_softcap:
        score_expr += " sc = softcap * tanh(sc / softcap);"

    lo_stmt = "int lo = max(0, kv_len - window);" if has_window else "int lo = 0;"

    if write_direct:
        gate_mul = (
            f"float gv = float(OutGate[((size_t)tq * Hq + hq) * {head_dim} + (int)lane * {epl} + i]);\n"
            f"            val *= (1.0f / (1.0f + exp(-gv)));"
            if has_out_gate
            else ""
        )
        epilogue = f"""
    if (g_idx < G) {{
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        device {c_t}* dst = Out + ((size_t)tq * Hq + hq) * {head_dim} + (int)lane * {epl};
        #pragma unroll
        for (int i = 0; i < {epl}; ++i) {{
            float val = o_acc[i] * inv_l;
            {gate_mul}
            dst[i] = {c_t}(val);
        }}
    }}
"""
    else:
        epilogue = f"""
    if (g_idx < G) {{
        size_t row_id = (size_t)tq * Hq + hq;
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        device float* o_dst = O_part + (row_id * num_splits + split_id) * {head_dim} + (int)lane * {epl};
        #pragma unroll
        for (int i = 0; i < {epl}; ++i) {{
            o_dst[i] = o_acc[i] * inv_l;
        }}
        if (lane == 0u) {{
            LSE[row_id * num_splits + split_id] = (l_i > 0.0f) ? (m_i + log(l_i)) : -3.402823466e+38f;
        }}
    }}
"""

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* Q [[buffer(0)]],
    const device {c_t}* K_cache [[buffer(1)]],
    const device {c_t}* V_cache [[buffer(2)]],
    const device int* Slots [[buffer(3)]],
    const device int* KvLens [[buffer(4)]],
    const device int* PageTable [[buffer(5)]],
{extra_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int T_q = meta[0];
    int Hq = meta[1];
    int Hkv = meta[2];
    int G = meta[3];
    int P = meta[4];
    int max_pages = meta[5];
    int num_splits = meta[6];
    int window = meta[7];
    int g_chunks = meta[8];
    float scale = fmeta[0];
    float softcap = fmeta[1];

    int split_id = (int)tgid.x;
    int flat = (int)tgid.y;
    int g_chunk = flat % g_chunks;
    int rem = flat / g_chunks;
    int hkv = rem % Hkv;
    int tq = rem / Hkv;
    if (tq >= T_q || split_id >= num_splits) return;

    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;
    int g_idx = g_chunk * {g_tile} + warp_id;
    int hq = hkv * G + g_idx;

    int slot = Slots[tq];
    int kv_len = KvLens[tq];

    float qv[{epl}];
    float o_acc[{epl}];
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) {{
        qv[i] = (g_idx < G && slot > 0) ? float(Q[((size_t)tq * Hq + hq) * {head_dim} + (int)lane * {epl} + i]) : 0.0f;
        o_acc[i] = 0.0f;
    }}
    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;

    if (slot > 0 && kv_len > 0) {{
        {lo_stmt}
        int span = kv_len - lo;
        int chunk = (span + num_splits - 1) / num_splits;
        int s_start = lo + split_id * chunk;
        int s_end = min(kv_len, s_start + chunk);

        threadgroup float k_smem[4 * {head_dim}];
        threadgroup float v_smem[4 * {head_dim}];
        const device int* pt_row = PageTable + (size_t)slot * max_pages;

        for (int p0 = s_start; p0 < s_end; p0 += 4) {{
            int n_tok = min(4, s_end - p0);
            // Cooperatively load up to 4 KV tokens into SMEM (shared across all g_tile warps!)
            for (int idx = (int)tid; idx < n_tok * {head_dim}; idx += {threads}) {{
                int tk = idx / {head_dim};
                int d = idx - tk * {head_dim};
                int pos = p0 + tk;
                int pg_i = pos / P;
                int pg_o = pos - pg_i * P;
                int page = pt_row[pg_i];
                if (page > 0) {{
                    size_t off = (((size_t)page * P + pg_o) * Hkv + hkv) * {head_dim} + d;
                    k_smem[idx] = float(K_cache[off]);
                    v_smem[idx] = float(V_cache[off]);
                }} else {{
                    k_smem[idx] = 0.0f;
                    v_smem[idx] = 0.0f;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (g_idx < G) {{
                for (int tk = 0; tk < n_tok; ++tk) {{
                    const threadgroup float* kp = k_smem + tk * {head_dim} + (int)lane * {epl};
                    const threadgroup float* vp = v_smem + tk * {head_dim} + (int)lane * {epl};
                    float dot = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < {epl}; ++i) dot = fma(qv[i], kp[i], dot);
                    {score_expr}
                    float m_new = max(m_i, sc);
                    float alpha = exp(m_i - m_new);
                    float p_w = exp(sc - m_new);
                    l_i = l_i * alpha + p_w;
                    #pragma unroll
                    for (int i = 0; i < {epl}; ++i) {{
                        o_acc[i] = fma(p_w, vp[i], o_acc[i] * alpha);
                    }}
                    m_i = m_new;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
{epilogue}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(threads, 1, 1), requires_metal4=False
    )


def write_paged_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    positions: torch.Tensor,
    page_table: torch.Tensor,
) -> None:
    """Write packed ``K, V [T, Hkv, D]`` into paged KV caches ``[num_pages, P, Hkv, D]`` in-place."""
    if k.dtype not in _TORCH_TO_STR:
        raise ValueError(f"Unsupported dtype: {k.dtype}")
    t, hkv, d = k.shape
    if t == 0:
        return
    p_size = k_cache.shape[1]
    max_pages = page_table.shape[1]
    kernel = compile_write_paged_kv_kernel(_TORCH_TO_STR[k.dtype])
    kernel.launch(
        k.contiguous(),
        v.to(dtype=k.dtype).contiguous(),
        k_cache,
        v_cache,
        slots.to(device=k.device, dtype=torch.int32).reshape(t).contiguous(),
        positions.to(device=k.device, dtype=torch.int32).reshape(t).contiguous(),
        page_table.to(device=k.device, dtype=torch.int32).contiguous(),
        cached_int32_meta(t, hkv, d, p_size, max_pages),
        grid=(hkv, t, 1),
    )


def _run_paged_gqa(
    q_3d: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots_1d: torch.Tensor,
    kv_lens_1d: torch.Tensor,
    page_table: torch.Tensor,
    *,
    scale: float | None = None,
    sliding_window: int | None = None,
    softcap: float | None = None,
    out_gate_3d: torch.Tensor | None = None,
    num_splits: int = 0,
) -> torch.Tensor:
    t_q, hq, d = q_3d.shape
    hkv = k_cache.shape[2]
    p_size = k_cache.shape[1]
    max_pages = page_table.shape[1]
    if hq % hkv != 0:
        raise ValueError(f"Hq ({hq}) must be divisible by Hkv ({hkv})")
    g = hq // hkv
    g_tile = min(g, 8)
    g_chunks = (g + g_tile - 1) // g_tile
    eff_scale = (d**-0.5) if scale is None else float(scale)

    if t_q == 0:
        return torch.empty_like(q_3d)

    # Heuristic Split-KV count to saturate Apple Silicon cores on small batches
    if num_splits <= 0:
        base_tgs = t_q * hkv * g_chunks
        if base_tgs >= 160:
            eff_splits = 1
        else:
            eff_splits = max(1, min(32, 256 // max(base_tgs, 1)))
    else:
        eff_splits = int(num_splits)

    write_direct = eff_splits == 1
    has_window = sliding_window is not None
    has_softcap = softcap is not None
    has_og = out_gate_3d is not None

    q_c = q_3d.contiguous()
    slots_i32 = slots_1d.to(device=q_3d.device, dtype=torch.int32).contiguous()
    kvl_i32 = kv_lens_1d.to(device=q_3d.device, dtype=torch.int32).contiguous()
    pt_i32 = page_table.to(device=q_3d.device, dtype=torch.int32).contiguous()

    kernel = compile_paged_gqa_split_kernel(
        _TORCH_TO_STR[q_c.dtype],
        head_dim=d,
        g_tile=g_tile,
        has_window=has_window,
        has_softcap=has_softcap,
        write_direct=write_direct,
        has_out_gate=(has_og and write_direct),
    )
    meta = cached_int32_meta(
        t_q, hq, hkv, g, p_size, max_pages, eff_splits, int(sliding_window or 0), g_chunks, 0
    )
    fmeta = cached_float32_meta(eff_scale, float(softcap or 0.0))

    if write_direct:
        out = torch.empty_like(q_c)
        args = [q_c, k_cache, v_cache, slots_i32, kvl_i32, pt_i32, out]
        if has_og:
            args.append(out_gate_3d.to(dtype=q_c.dtype).contiguous())
        args.extend([meta, fmeta])
        kernel.launch(*args, grid=(1, t_q * hkv * g_chunks, 1))
        return out

    o_part = torch.empty((t_q * hq, eff_splits, d), device=q_c.device, dtype=torch.float32)
    lse = torch.empty((t_q * hq, eff_splits), device=q_c.device, dtype=torch.float32)
    kernel.launch(
        q_c, k_cache, v_cache, slots_i32, kvl_i32, pt_i32, o_part, lse, meta, fmeta,
        grid=(eff_splits, t_q * hkv * g_chunks, 1),
    )
    merged = tree_merge(o_part, lse, out_dtype=q_c.dtype).view(t_q, hq, d)
    if has_og:
        merged = (merged.float() * torch.sigmoid(out_gate_3d.float())).to(q_c.dtype)
    return merged


def paged_attention_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    kv_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    scale: float | None = None,
    sliding_window: int | None = None,
    softcap: float | None = None,
    out_gate: torch.Tensor | None = None,
    num_splits: int = 0,
) -> torch.Tensor:
    """GQA-fused Split-KV paged attention decode for ``q`` of shape ``(B, Hq, D)`` or ``(B, Lq, Hq, D)``.

    For multi-query MTP verification ``(B, Lq, Hq, D)``, query ``l`` attends causally over
    ``[0, kv_lens[b] - (Lq - 1 - l))`` (so the last query sees the full ``kv_lens[b]``).
    """
    if q.ndim == 3:
        og = out_gate.reshape(q.shape) if out_gate is not None else None
        return _run_paged_gqa(
            q, k_cache, v_cache, slots, kv_lens, page_table,
            scale=scale, sliding_window=sliding_window, softcap=softcap,
            out_gate_3d=og, num_splits=num_splits,
        )
    if q.ndim == 4:
        b, lq, hq, d = q.shape
        slots_exp = slots.to(device=q.device, dtype=torch.int32).repeat_interleave(lq)
        offsets = torch.arange(lq, device=q.device, dtype=torch.int32) - (lq - 1)
        kvl_exp = (kv_lens.to(device=q.device, dtype=torch.int32)[:, None] + offsets[None, :]).reshape(-1)
        og = out_gate.reshape(b * lq, hq, d) if out_gate is not None else None
        out_3d = _run_paged_gqa(
            q.reshape(b * lq, hq, d), k_cache, v_cache, slots_exp, kvl_exp, page_table,
            scale=scale, sliding_window=sliding_window, softcap=softcap,
            out_gate_3d=og, num_splits=num_splits,
        )
        return out_3d.view(b, lq, hq, d)
    raise ValueError(f"q must be 3D (B, Hq, D) or 4D (B, Lq, Hq, D), got {tuple(q.shape)}")


def paged_attention_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    slots: torch.Tensor,
    kv_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    scale: float | None = None,
    causal: bool = True,
    sliding_window: int | None = None,
    softcap: float | None = None,
    out_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Packed variable-length paged attention prefill (supports prefix-cached chunked prefill).

    Args:
        q: Packed queries ``(T_q, Hq, D)`` on MPS.
        k_cache, v_cache: Paged caches ``(num_pages, P, Hkv, D)``.
        cu_seqlens_q: Sequence query boundaries ``(S + 1,)`` int32.
        slots: Sequence slot indices ``(S,)`` int32.
        kv_lens: Total valid KV length per sequence AFTER writing the current chunk ``(S,)`` int32.
        page_table: ``(num_slots, max_pages)`` int32.
    """
    t_q, hq, d = q.shape
    if t_q == 0:
        return torch.empty_like(q)

    cu_i32 = cu_seqlens_q.to(device=q.device, dtype=torch.int32)
    q_lens = (cu_i32[1:] - cu_i32[:-1]).to(torch.int64)
    slots_tok = torch.repeat_interleave(slots.to(device=q.device, dtype=torch.int32), q_lens)

    if causal:
        # Token i in sequence s (with query length q_s and total kv_len k_s) attends to [0, k_s - q_s + i + 1)
        seq_ids = torch.repeat_interleave(
            torch.arange(q_lens.shape[0], device=q.device, dtype=torch.int64), q_lens
        )
        local_pos = torch.arange(t_q, device=q.device, dtype=torch.int32) - cu_i32[seq_ids]
        prefix_len = kv_lens.to(device=q.device, dtype=torch.int32)[seq_ids] - q_lens.to(torch.int32)[seq_ids]
        kv_tok = prefix_len + local_pos + 1
    else:
        kv_tok = torch.repeat_interleave(kv_lens.to(device=q.device, dtype=torch.int32), q_lens)

    og = out_gate.reshape(t_q, hq, d) if out_gate is not None else None
    return _run_paged_gqa(
        q, k_cache, v_cache, slots_tok, kv_tok, page_table,
        scale=scale, sliding_window=sliding_window, softcap=softcap,
        out_gate_3d=og, num_splits=1,
    )


__all__ = [
    "compile_write_paged_kv_kernel",
    "compile_paged_gqa_split_kernel",
    "write_paged_kv",
    "paged_attention_decode",
    "paged_attention_prefill",
]
