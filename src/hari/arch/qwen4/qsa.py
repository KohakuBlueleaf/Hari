"""Qwen4 Sparse Attention (QSA) Metal 3 kernels: 4-token key compression, ReLU-sum Top-K indexer,
and GQA-fused micro-block-4 gathered sparse attention (``head_dim = 256``).

Matches Hugging Face ``Qwen4MoeTextQSAIndexer`` & ``Qwen4MoeTextAttention``:
1. ``qsa_compress_kv``: Groups keys every ``compress_ratio = 4`` tokens (carrying an unfinished
   ``0..3``-token tail across decode steps), applies ``mean -> (1+w) RMSNorm -> partial RoPE``
   using the group-start token's ``(cos, sin)``, and appends compressed keys to a contiguous or
   paged indexer cache.
2. ``qsa_indexer_topk``: Computes MQA indexer scores
   ``score[q, g] = sum_{h=0..H_idx-1} relu(q_idx[q, h] . k_comp[g]) / sqrt(D_idx)``
   (zero intermediate ``[B, Sq, H_idx, Ng]`` tensor!), applies strict causal masking over complete
   groups ``g < (q_pos + 1) // compress_ratio``, and returns ``topk_groups [B, Sq, group_budget]``
   (``int32``, ``-1`` for invalid/masked slots).
3. ``qsa_sparse_attention``: GQA-fused micro-block-4 gathered sparse attention (``Hq=16, Hkv=2,
   D=256``) supporting BOTH contiguous ``[B, S, Hkv, D]`` and Tokenomos paged ``[pages, P, Hkv, D]``
   KV caches, automatic inclusion of the ``0..3`` unfinished tail tokens, Split-KV decode via
   :func:`hari.ops.attention.decode.tree_merge`, and optional fused ``* sigmoid(out_gate)``!
"""

from functools import lru_cache
import math

import torch

from hari.ops.attention.decode import tree_merge
from hari.runtime import MetalDynamicKernel, cached_float32_meta, cached_int32_meta

_TORCH_TO_STR = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


# =============================================================================
# 1. QSA Micro-Block Key Compression (mean -> RMSNorm -> group-start partial RoPE)
# =============================================================================


@lru_cache(maxsize=32)
def compile_qsa_compress_kv_kernel(
    dtype: str = "bfloat16",
    weight_dtype: str = "bfloat16",
    *,
    compress_ratio: int = 4,
    index_head_dim: int = 128,
    rotary_dim: int = 64,
    unit_offset: bool = True,
) -> MetalDynamicKernel:
    """Compress completed ``compress_ratio``-token groups: ``mean -> RMSNorm -> partial RoPE``.

    Each SIMD-group (32 lanes) processes 1 compressed group (4 groups per 128-thread TG).
    ``GroupsK`` has shape ``[num_groups_total, compress_ratio, index_head_dim]``;
    ``Cos0, Sin0`` have shape ``[num_groups_total, rotary_dim]`` (group-start token's cos/sin).

    meta (4 int32): ``[num_groups_total, gx, 0, 0]``
    fmeta (2 float32): ``[eps, 0.0]``
    """
    if index_head_dim % 32 != 0 or rotary_dim % 2 != 0 or rotary_dim > index_head_dim:
        raise ValueError(f"Invalid index_head_dim={index_head_dim}, rotary_dim={rotary_dim}")
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    c_w = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[weight_dtype]
    epl = index_head_dim // 32
    inv_cr = 1.0 / float(compress_ratio)
    w_expr = "(1.0f + float(NormW[d]))" if unit_offset else "float(NormW[d])"
    k_name = f"hari_q4_qsa_comp_{dtype}_{weight_dtype}_cr{compress_ratio}_d{index_head_dim}_r{rotary_dim}_{'u1' if unit_offset else 'u0'}"

    # Store normalized vector in tiny per-warp SMEM [4][index_head_dim] so split-half partial RoPE
    # across [0, rotary_dim/2) and [rotary_dim/2, rotary_dim) is 1-line & zero cross-lane shuffle!
    half_rot = rotary_dim // 2
    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* GroupsK [[buffer(0)]],
    const device {c_t}* Cos0 [[buffer(1)]],
    const device {c_t}* Sin0 [[buffer(2)]],
    const device {c_w}* NormW [[buffer(3)]],
    device {c_t}* Out [[buffer(4)]],
    const device int* meta [[buffer(5)]],
    const device float* fmeta [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int num_groups = meta[0];
    int gx = meta[1];
    float eps = fmeta[0];

    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;
    int g_id = ((int)tgid.y * gx + (int)tgid.x) * 4 + warp_id;
    if (g_id >= num_groups) return;

    threadgroup float buf[4 * {index_head_dim}];
    threadgroup float* my_buf = buf + warp_id * {index_head_dim};

    const device {c_t}* g_ptr = GroupsK + (size_t)g_id * ({compress_ratio} * {index_head_dim});

    float ss = 0.0f;
    float mean_v[{epl}];
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) {{
        int d = (int)lane * {epl} + i;
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < {compress_ratio}; ++r) {{
            acc += float(g_ptr[r * {index_head_dim} + d]);
        }}
        // Match HF: mean in fp32, cast to k.dtype, then fp32 RMSNorm
        float mv = float({c_t}(acc * {inv_cr}f));
        mean_v[i] = mv;
        ss = fma(mv, mv, ss);
    }}

    float rstd = rsqrt(simd_sum(ss) / float({index_head_dim}) + eps);
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) {{
        int d = (int)lane * {epl} + i;
        my_buf[d] = float({c_t}(mean_v[i] * rstd * {w_expr}));
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const device {c_t}* c_row = Cos0 + (size_t)g_id * {rotary_dim};
    const device {c_t}* s_row = Sin0 + (size_t)g_id * {rotary_dim};
    device {c_t}* dst = Out + (size_t)g_id * {index_head_dim};

    #pragma unroll
    for (int i = 0; i < {epl}; ++i) {{
        int d = (int)lane * {epl} + i;
        float v = my_buf[d];
        if (d < {rotary_dim}) {{
            float cv = float(c_row[d]);
            float sv = float(s_row[d]);
            float partner = (d < {half_rot}) ? -my_buf[d + {half_rot}] : my_buf[d - {half_rot}];
            v = fma(v, cv, partner * sv);
        }}
        dst[d] = {c_t}(v);
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


def qsa_compress_kv(
    k_idx: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_norm_weight: torch.Tensor,
    *,
    compress_ratio: int = 4,
    eps: float = 1e-6,
    unit_offset: bool = True,
    tail_k: torch.Tensor | None = None,
    tail_cos: torch.Tensor | None = None,
    tail_sin: torch.Tensor | None = None,
    tail_len: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Compress raw QSA indexer keys ``(B, L, D_idx)`` into completed ``compress_ratio``-token blocks.

    Carries any unfinished ``0..compress_ratio-1`` tail tokens forward for seamless streaming decode!

    Returns:
        ``(k_compressed [B, num_new_groups, D_idx], new_tail_k, new_tail_cos, new_tail_sin, new_tail_len)``
    """
    bsz, seq_len, d_idx = k_idx.shape
    rot_dim = cos.shape[-1]
    cos_b = cos.expand(bsz, seq_len, rot_dim).to(dtype=k_idx.dtype)
    sin_b = sin.expand(bsz, seq_len, rot_dim).to(dtype=k_idx.dtype)

    if tail_k is not None and tail_len > 0:
        cat_k = torch.cat([tail_k[:, :tail_len], k_idx], dim=1)
        cat_c = torch.cat([tail_cos[:, :tail_len].to(dtype=k_idx.dtype), cos_b], dim=1)
        cat_s = torch.cat([tail_sin[:, :tail_len].to(dtype=k_idx.dtype), sin_b], dim=1)
    else:
        cat_k, cat_c, cat_s = k_idx, cos_b, sin_b

    tot_len = cat_k.shape[1]
    n_groups = tot_len // compress_ratio
    new_tail_len = tot_len - n_groups * compress_ratio

    new_tail_k = torch.zeros((bsz, compress_ratio, d_idx), device=k_idx.device, dtype=k_idx.dtype)
    new_tail_cos = torch.zeros((bsz, compress_ratio, rot_dim), device=k_idx.device, dtype=k_idx.dtype)
    new_tail_sin = torch.zeros((bsz, compress_ratio, rot_dim), device=k_idx.device, dtype=k_idx.dtype)
    if new_tail_len > 0:
        new_tail_k[:, :new_tail_len].copy_(cat_k[:, n_groups * compress_ratio :])
        new_tail_cos[:, :new_tail_len].copy_(cat_c[:, n_groups * compress_ratio :])
        new_tail_sin[:, :new_tail_len].copy_(cat_s[:, n_groups * compress_ratio :])

    if n_groups == 0:
        empty = torch.empty((bsz, 0, d_idx), device=k_idx.device, dtype=k_idx.dtype)
        return empty, new_tail_k, new_tail_cos, new_tail_sin, new_tail_len

    used = n_groups * compress_ratio
    groups_k = cat_k[:, :used].reshape(bsz * n_groups, compress_ratio, d_idx).contiguous()
    cos0 = cat_c[:, :used:compress_ratio].reshape(bsz * n_groups, rot_dim).contiguous()
    sin0 = cat_s[:, :used:compress_ratio].reshape(bsz * n_groups, rot_dim).contiguous()
    w_c = k_norm_weight.reshape(d_idx).contiguous()
    out = torch.empty((bsz * n_groups, d_idx), device=k_idx.device, dtype=k_idx.dtype)

    kernel = compile_qsa_compress_kv_kernel(
        _TORCH_TO_STR[k_idx.dtype],
        _TORCH_TO_STR[w_c.dtype],
        compress_ratio=compress_ratio,
        index_head_dim=d_idx,
        rotary_dim=rot_dim,
        unit_offset=unit_offset,
    )
    total_g = bsz * n_groups
    n_tg = (total_g + 3) // 4
    gx = min(n_tg, 32768)
    gy = (n_tg + gx - 1) // gx
    kernel.launch(
        groups_k, cos0, sin0, w_c, out,
        cached_int32_meta(total_g, gx, 0, 0),
        cached_float32_meta(float(eps), 0.0),
        grid=(gx, gy, 1),
    )
    return out.view(bsz, n_groups, d_idx), new_tail_k, new_tail_cos, new_tail_sin, new_tail_len


# =============================================================================
# 2. QSA ReLU-Sum MQA Indexer Scorer + Top-K Micro-Block Selection
# =============================================================================


@lru_cache(maxsize=32)
def compile_qsa_indexer_scores_kernel(
    dtype: str = "bfloat16",
    *,
    index_n_heads: int = 4,
    index_head_dim: int = 128,
) -> MetalDynamicKernel:
    """Fused MQA ReLU-sum indexer scorer: ``score[b, sq, g] = sum_h relu(q[b, sq, h] . k[b, g]) / sqrt(D)``.

    Zero ``[B, Sq, H_idx, Ng]`` intermediate! Each TG has 4 warps (128 threads), processing 4
    compressed key groups per iteration while holding all ``index_n_heads`` query vectors of
    ``(b, sq)`` in registers (``4 x 4 = 16`` floats/lane for ``H=4, D=128``)!

    meta (5 int32): ``[B, Sq, Ng, compress_ratio, 0]``
    fmeta (2 float32): ``[inv_sqrt_d, 0.0]``
    Grid: ``(ceildiv(Ng, 4), B * Sq, 1)``, block: ``(128, 1, 1)``.
    """
    if index_head_dim % 32 != 0:
        raise ValueError(f"index_head_dim must be a multiple of 32, got {index_head_dim}")
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    epl = index_head_dim // 32
    k_name = f"hari_q4_qsa_score_{dtype}_h{index_n_heads}_d{index_head_dim}"

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* Q_idx [[buffer(0)]],
    const device {c_t}* K_comp [[buffer(1)]],
    const device int* QueryPos [[buffer(2)]],
    device float* Scores [[buffer(3)]],
    const device int* meta [[buffer(4)]],
    const device float* fmeta [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int B = meta[0];
    int Sq = meta[1];
    int Ng = meta[2];
    int cr = meta[3];
    float inv_sqrt_d = fmeta[0];

    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;
    int g = (int)tgid.x * 4 + warp_id;
    int bsq = (int)tgid.y;
    if (g >= Ng || bsq >= B * Sq) return;

    int b = bsq / Sq;
    int complete_groups = (QueryPos[bsq] + 1) / cr;
    if (g >= complete_groups) {{
        if (lane == 0u) Scores[(size_t)bsq * Ng + g] = -INFINITY;
        return;
    }}

    const device {c_t}* kp = K_comp + ((size_t)b * Ng + g) * {index_head_dim} + (int)lane * {epl};
    float kv[{epl}];
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) kv[i] = float(kp[i]);

    const device {c_t}* q_base = Q_idx + (size_t)bsq * ({index_n_heads} * {index_head_dim}) + (int)lane * {epl};
    float score_sum = 0.0f;
    #pragma unroll
    for (int h = 0; h < {index_n_heads}; ++h) {{
        const device {c_t}* qp = q_base + h * {index_head_dim};
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < {epl}; ++i) dot = fma(float(qp[i]), kv[i], dot);
        float hd = simd_sum(dot);
        if (lane == 0u && hd > 0.0f) score_sum += hd;
    }}

    if (lane == 0u) {{
        Scores[(size_t)bsq * Ng + g] = score_sum * inv_sqrt_d;
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


def qsa_indexer_topk(
    q_idx: torch.Tensor,
    k_comp: torch.Tensor,
    *,
    query_positions: torch.Tensor | None = None,
    kv_lens: torch.Tensor | None = None,
    token_budget: int = 2048,
    compress_ratio: int = 4,
) -> torch.Tensor:
    """Score compressed key blocks and select top ``token_budget // compress_ratio`` micro-block IDs.

    Args:
        q_idx: Indexer queries ``(B, Sq, H_idx, D_idx)`` (already norm+RoPE'd; ``H_idx=4, D_idx=128``).
        k_comp: Compressed keys ``(B, Ng, D_idx)`` on MPS.
        query_positions: Optional ``(B, Sq)`` int32 0-based causal position of each query in the
            sequence. If omitted, inferred from ``kv_lens`` (last ``Sq`` positions of ``kv_lens``)
            or defaults to ``0..Sq-1``.
        kv_lens: Optional ``(B,)`` int32 total KV lengths (used when ``query_positions`` is ``None``).
        token_budget: Max attended tokens from complete groups (``2048`` -> ``512`` micro-blocks).
        compress_ratio: Tokens per compressed micro-block (``4`` in Qwen4).

    Returns:
        ``topk_groups`` of shape ``(B, Sq, group_budget)`` in ``int32`` (``-1`` for invalid/masked).
    """
    bsz, sq, h_idx, d_idx = q_idx.shape
    ng = k_comp.shape[1]
    group_budget = token_budget // compress_ratio

    if bsz == 0 or sq == 0:
        return torch.empty((bsz, sq, group_budget), device=q_idx.device, dtype=torch.int32)

    if query_positions is not None:
        qpos = query_positions.to(device=q_idx.device, dtype=torch.int32).reshape(bsz, sq).contiguous()
    elif kv_lens is not None:
        offsets = torch.arange(sq, device=q_idx.device, dtype=torch.int32) - sq
        qpos = (kv_lens.to(device=q_idx.device, dtype=torch.int32)[:, None] + offsets[None, :]).contiguous()
    else:
        qpos = torch.arange(sq, device=q_idx.device, dtype=torch.int32)[None, :].expand(bsz, sq).contiguous()

    if ng == 0:
        return torch.full((bsz, sq, group_budget), -1, device=q_idx.device, dtype=torch.int32)

    # Fast bypass when all existing compressed groups fit within the selection budget!
    if ng <= group_budget:
        complete = ((qpos + 1) // compress_ratio).unsqueeze(-1)  # [B, Sq, 1]
        cand = torch.arange(ng, device=q_idx.device, dtype=torch.int32).view(1, 1, ng)
        valid = cand < complete
        out = torch.full((bsz, sq, group_budget), -1, device=q_idx.device, dtype=torch.int32)
        out[:, :, :ng] = torch.where(valid, cand.expand(bsz, sq, ng), -1)
        return out

    scores = torch.empty((bsz, sq, ng), device=q_idx.device, dtype=torch.float32)
    kernel = compile_qsa_indexer_scores_kernel(
        _TORCH_TO_STR[q_idx.dtype], index_n_heads=h_idx, index_head_dim=d_idx
    )
    kernel.launch(
        q_idx.contiguous(),
        k_comp.to(dtype=q_idx.dtype).contiguous(),
        qpos.reshape(-1),
        scores,
        cached_int32_meta(bsz, sq, ng, compress_ratio, 0),
        cached_float32_meta(float(d_idx**-0.5), 0.0),
        grid=((ng + 3) // 4, bsz * sq, 1),
    )
    top_scores, top_idx = torch.topk(scores, group_budget, dim=-1, largest=True, sorted=False)
    top_idx = top_idx.to(torch.int32)
    return torch.where(torch.isneginf(top_scores), torch.tensor(-1, device=q_idx.device, dtype=torch.int32), top_idx)


# =============================================================================
# 3. QSA Micro-Block-4 Gathered Sparse Attention (Contiguous & Paged, D=256)
# =============================================================================


@lru_cache(maxsize=64)
def compile_qsa_sparse_gqa_kernel(
    dtype: str = "bfloat16",
    *,
    head_dim: int = 256,
    g_tile: int = 8,
    compress_ratio: int = 4,
    paged: bool = False,
    write_direct: bool = False,
    has_out_gate: bool = False,
) -> MetalDynamicKernel:
    """GQA-fused micro-block gathered sparse attention (supports BOTH contiguous & paged KV!).

    Each threadgroup has ``g_tile`` warps (8 warps = 256 threads for Qwen4 ``Hq=16, Hkv=2, D=256``),
    loading each selected ``compress_ratio``-token micro-block ONCE into shared memory
    (``4 * 256 * 2 * 4B = 8 KB``) and updating all ``g_tile`` query heads simultaneously!
    The final split automatically includes the ``0 .. compress_ratio-1`` unfinished tail tokens
    ``[complete_groups * compress_ratio .. q_pos]``.

    meta (11 int32): ``[B, Sq, Hq, Hkv, G, S_kv_or_P, max_pages, K_blk, num_splits, g_chunks, 0]``
    fmeta (2 float32): ``[scale, 0.0]``
    Grid: ``(num_splits, B * Sq * Hkv * g_chunks, 1)``, block: ``(g_tile * 32, 1, 1)``.
    """
    if head_dim % 32 != 0 or head_dim > 256:
        raise ValueError(f"qsa_sparse_attention supports head_dim <= 256 multiple of 32, got {head_dim}")
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    epl = head_dim // 32
    threads = g_tile * 32
    tag = (
        f"d{head_dim}_gt{g_tile}_cr{compress_ratio}_{'pg' if paged else 'ctg'}_"
        f"{'dir' if write_direct else 'spl'}_{'og' if has_out_gate else 'noog'}"
    )
    k_name = f"hari_q4_qsa_attn_{dtype}_{tag}"

    buf = 5
    extra = []
    if paged:
        extra.append(f"    const device int* Slots [[buffer({buf})]],")
        buf += 1
        extra.append(f"    const device int* PageTable [[buffer({buf})]],")
        buf += 1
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

    if paged:
        kv_setup = """
    int slot = Slots[b];
    const device int* pt_row = (slot > 0) ? (PageTable + (size_t)slot * max_pages) : nullptr;
"""
        kv_valid_guard = "slot > 0"
        kv_load_expr = f"""
                int pg_i = pos / S_or_P;
                int pg_o = pos - pg_i * S_or_P;
                int page = pt_row[pg_i];
                if (page > 0) {{
                    size_t off = (((size_t)page * S_or_P + pg_o) * Hkv + hkv) * {head_dim} + d;
                    k_smem[idx] = float(K_cache[off]);
                    v_smem[idx] = float(V_cache[off]);
                }} else {{
                    k_smem[idx] = 0.0f;
                    v_smem[idx] = 0.0f;
                }}
"""
    else:
        kv_setup = ""
        kv_valid_guard = "true"
        kv_load_expr = f"""
                size_t off = (((size_t)b * S_or_P + pos) * Hkv + hkv) * {head_dim} + d;
                k_smem[idx] = float(K_cache[off]);
                v_smem[idx] = float(V_cache[off]);
"""

    if write_direct:
        gate_mul = (
            f"float gv = float(OutGate[((size_t)bsq * Hq + hq) * {head_dim} + (int)lane * {epl} + i]);\n"
            f"            val *= (1.0f / (1.0f + exp(-gv)));"
            if has_out_gate
            else ""
        )
        epilogue = f"""
    if (g_idx < G) {{
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        device {c_t}* dst = Out + ((size_t)bsq * Hq + hq) * {head_dim} + (int)lane * {epl};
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
        size_t row_id = (size_t)bsq * Hq + hq;
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        device float* o_dst = O_part + (row_id * num_splits + split_id) * {head_dim} + (int)lane * {epl};
        #pragma unroll
        for (int i = 0; i < {epl}; ++i) o_dst[i] = o_acc[i] * inv_l;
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
    const device int* TopkGroups [[buffer(3)]],
    const device int* QueryPos [[buffer(4)]],
{extra_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int B = meta[0];
    int Sq = meta[1];
    int Hq = meta[2];
    int Hkv = meta[3];
    int G = meta[4];
    int S_or_P = meta[5];
    int max_pages = meta[6];
    int K_blk = meta[7];
    int num_splits = meta[8];
    int g_chunks = meta[9];
    float scale = fmeta[0];

    int split_id = (int)tgid.x;
    int flat = (int)tgid.y;
    int g_chunk = flat % g_chunks;
    int rem = flat / g_chunks;
    int hkv = rem % Hkv;
    int bsq = rem / Hkv;
    if (bsq >= B * Sq || split_id >= num_splits) return;

    int b = bsq / Sq;
    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;
    int g_idx = g_chunk * {g_tile} + warp_id;
    int hq = hkv * G + g_idx;
    int q_pos = QueryPos[bsq];
{kv_setup}

    float qv[{epl}];
    float o_acc[{epl}];
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) {{
        qv[i] = (g_idx < G && {kv_valid_guard}) ? float(Q[((size_t)bsq * Hq + hq) * {head_dim} + (int)lane * {epl} + i]) : 0.0f;
        o_acc[i] = 0.0f;
    }}
    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;

    if ({kv_valid_guard} && q_pos >= 0) {{
        threadgroup float k_smem[{compress_ratio} * {head_dim}];
        threadgroup float v_smem[{compress_ratio} * {head_dim}];

        int blk_chunk = (K_blk + num_splits - 1) / num_splits;
        int b_start = split_id * blk_chunk;
        int b_end = min(K_blk, b_start + blk_chunk);
        const device int* grp_row = TopkGroups + (size_t)bsq * K_blk;

        // 1. Selected complete micro-blocks (each has compress_ratio contiguous tokens)
        for (int bi = b_start; bi < b_end; ++bi) {{
            int grp = grp_row[bi];
            if (grp < 0) continue;
            int p0 = grp * {compress_ratio};
            for (int idx = (int)tid; idx < {compress_ratio * head_dim}; idx += {threads}) {{
                int tk = idx / {head_dim};
                int d = idx - tk * {head_dim};
                int pos = p0 + tk;
{kv_load_expr}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (g_idx < G) {{
                #pragma unroll
                for (int tk = 0; tk < {compress_ratio}; ++tk) {{
                    const threadgroup float* kp = k_smem + tk * {head_dim} + (int)lane * {epl};
                    const threadgroup float* vp = v_smem + tk * {head_dim} + (int)lane * {epl};
                    float dot = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < {epl}; ++i) dot = fma(qv[i], kp[i], dot);
                    float sc = simd_sum(dot) * scale;
                    float m_new = max(m_i, sc);
                    float alpha = exp(m_i - m_new);
                    float p_w = exp(sc - m_new);
                    l_i = l_i * alpha + p_w;
                    #pragma unroll
                    for (int i = 0; i < {epl}; ++i) o_acc[i] = fma(p_w, vp[i], o_acc[i] * alpha);
                    m_i = m_new;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        // 2. Unfinished tail tokens [complete_groups * cr .. q_pos] handled by last split
        if (split_id == num_splits - 1) {{
            int complete_groups = (q_pos + 1) / {compress_ratio};
            int tail_start = complete_groups * {compress_ratio};
            int n_tail = (q_pos + 1) - tail_start;
            if (n_tail > 0) {{
                for (int idx = (int)tid; idx < n_tail * {head_dim}; idx += {threads}) {{
                    int tk = idx / {head_dim};
                    int d = idx - tk * {head_dim};
                    int pos = tail_start + tk;
{kv_load_expr}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (g_idx < G) {{
                    for (int tk = 0; tk < n_tail; ++tk) {{
                        const threadgroup float* kp = k_smem + tk * {head_dim} + (int)lane * {epl};
                        const threadgroup float* vp = v_smem + tk * {head_dim} + (int)lane * {epl};
                        float dot = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < {epl}; ++i) dot = fma(qv[i], kp[i], dot);
                        float sc = simd_sum(dot) * scale;
                        float m_new = max(m_i, sc);
                        float alpha = exp(m_i - m_new);
                        float p_w = exp(sc - m_new);
                        l_i = l_i * alpha + p_w;
                        #pragma unroll
                        for (int i = 0; i < {epl}; ++i) o_acc[i] = fma(p_w, vp[i], o_acc[i] * alpha);
                        m_i = m_new;
                    }}
                }}
            }}
        }}
    }}
{epilogue}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(threads, 1, 1), requires_metal4=False
    )


def qsa_sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    topk_groups: torch.Tensor,
    *,
    query_positions: torch.Tensor | None = None,
    kv_lens: torch.Tensor | None = None,
    compress_ratio: int = 4,
    scale: float | None = None,
    out_gate: torch.Tensor | None = None,
    slots: torch.Tensor | None = None,
    page_table: torch.Tensor | None = None,
    num_splits: int = 0,
) -> torch.Tensor:
    """Qwen4 Sparse Attention over top-K ``compress_ratio``-token micro-blocks + unfinished tail.

    Supports BOTH:
    - Contiguous KV cache: ``k_cache, v_cache`` of shape ``(B, S_kv, Hkv, D)`` (``page_table=None``)
    - Tokenomos Paged KV cache: ``k_cache, v_cache`` of shape ``(num_pages, P, Hkv, D)`` with
      ``slots (B,)`` and ``page_table (num_slots, max_pages)``.

    Args:
        q: Queries ``(B, Sq, Hq, D)`` on MPS (e.g. Qwen4 ``Hq=16, Hkv=2, D=256``).
        k_cache, v_cache: Contiguous or paged KV tensors.
        topk_groups: ``(B, Sq, K_blk)`` int32 selected micro-block IDs from :func:`qsa_indexer_topk`
            (``-1`` = skipped).
        query_positions: Optional ``(B, Sq)`` int32 0-based causal query positions.
        kv_lens: Optional ``(B,)`` int32 total KV lengths (used to infer ``query_positions`` if omitted).
        compress_ratio: Micro-block size (``4`` in Qwen4).
        scale: Attention scale (defaults to ``D ** -0.5``).
        out_gate: Optional ``(B, Sq, Hq, D)`` (or ``(B, Sq, Hq * D)``) output gate fused via
            ``attn_out * sigmoid(out_gate)``.
        slots, page_table: Required when using paged KV cache.
        num_splits: Split-KV factor (``0`` = auto).
    """
    bsz, sq, hq, d = q.shape
    paged = page_table is not None
    if paged:
        if slots is None:
            raise ValueError("slots is required when page_table is provided")
        s_or_p = k_cache.shape[1]
        hkv = k_cache.shape[2]
        max_pages = page_table.shape[1]
    else:
        s_or_p = k_cache.shape[1]
        hkv = k_cache.shape[2]
        max_pages = 0

    if hq % hkv != 0:
        raise ValueError(f"Hq ({hq}) must be divisible by Hkv ({hkv})")
    g = hq // hkv
    g_tile = min(g, 8)
    g_chunks = (g + g_tile - 1) // g_tile
    k_blk = topk_groups.shape[-1]
    eff_scale = (d**-0.5) if scale is None else float(scale)

    if bsz == 0 or sq == 0:
        return torch.empty_like(q)

    if query_positions is not None:
        qpos = query_positions.to(device=q.device, dtype=torch.int32).reshape(bsz * sq).contiguous()
    elif kv_lens is not None:
        offsets = torch.arange(sq, device=q.device, dtype=torch.int32) - sq
        qpos = (kv_lens.to(device=q.device, dtype=torch.int32)[:, None] + offsets[None, :]).reshape(-1).contiguous()
    else:
        qpos = torch.arange(sq, device=q.device, dtype=torch.int32)[None, :].expand(bsz, sq).reshape(-1).contiguous()

    if num_splits <= 0:
        base_tgs = bsz * sq * hkv * g_chunks
        eff_splits = 1 if base_tgs >= 128 else max(1, min(16, 256 // max(base_tgs, 1)))
    else:
        eff_splits = int(num_splits)

    write_direct = eff_splits == 1
    has_og = out_gate is not None
    og_c = out_gate.to(dtype=q.dtype).reshape(bsz, sq, hq, d).contiguous() if has_og else None

    q_c = q.contiguous()
    k_c = k_cache.contiguous() if not paged else k_cache
    v_c = v_cache.contiguous() if not paged else v_cache
    tg_c = topk_groups.to(device=q.device, dtype=torch.int32).reshape(bsz * sq, k_blk).contiguous()

    kernel = compile_qsa_sparse_gqa_kernel(
        _TORCH_TO_STR[q_c.dtype],
        head_dim=d,
        g_tile=g_tile,
        compress_ratio=compress_ratio,
        paged=paged,
        write_direct=write_direct,
        has_out_gate=(has_og and write_direct),
    )
    meta = cached_int32_meta(bsz, sq, hq, hkv, g, s_or_p, max_pages, k_blk, eff_splits, g_chunks, 0)
    fmeta = cached_float32_meta(eff_scale, 0.0)

    base_args = [q_c, k_c, v_c, tg_c, qpos]
    if paged:
        base_args.extend([
            slots.to(device=q.device, dtype=torch.int32).reshape(bsz).contiguous(),
            page_table.to(device=q.device, dtype=torch.int32).contiguous(),
        ])

    if write_direct:
        out = torch.empty_like(q_c)
        args = base_args + [out]
        if has_og:
            args.append(og_c)
        args.extend([meta, fmeta])
        kernel.launch(*args, grid=(1, bsz * sq * hkv * g_chunks, 1))
        return out

    o_part = torch.empty((bsz * sq * hq, eff_splits, d), device=q.device, dtype=torch.float32)
    lse = torch.empty((bsz * sq * hq, eff_splits), device=q.device, dtype=torch.float32)
    kernel.launch(*(base_args + [o_part, lse, meta, fmeta]), grid=(eff_splits, bsz * sq * hkv * g_chunks, 1))
    merged = tree_merge(o_part, lse, out_dtype=q_c.dtype).view(bsz, sq, hq, d)
    if has_og:
        merged = (merged.float() * torch.sigmoid(og_c.float())).to(q_c.dtype)
    return merged


__all__ = [
    "compile_qsa_compress_kv_kernel",
    "compile_qsa_indexer_scores_kernel",
    "compile_qsa_sparse_gqa_kernel",
    "qsa_compress_kv",
    "qsa_indexer_topk",
    "qsa_sparse_attention",
]
