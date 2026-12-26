"""Qwen4 Per-Layer N-gram Embedding (PLE / Engram) Metal 3 kernels.

Matches Hugging Face ``Qwen4MoeTextNGramEmbedding`` & ``Qwen4MoeTextPLELayer`` exactly:
1. ``ple_ngram_hash_params``: Deterministic SplitMix64 multipliers + prime head vocab sizes & offsets.
2. ``ple_ngram_hash_gather``: Fused Metal 3 kernel computing EOS-aware right-shifted bigrams/trigrams,
   exact Euclidean-remainder XOR hash across all ``(ngram_size - 1) * heads_per_ngram`` heads (16 in Qwen4),
   and direct Unified-Memory gather in **BF16 / FP16 / FP32**, **INT8 (per-row)**, or **INT4 (sym/asym)**
   so Qwen4's 20.5B PLE table fits in ~10.3 GB (INT4) with zero CPU bounce!
3. ``ple_gate_fuse``: Fused grouped ``(1 + w)`` ``norm_key`` & ``norm_query`` + per-rail scaled dot
   product + signed-sqrt stabilization ``sign(g) * sqrt(max(|g|, 1e-6))`` + ``sigmoid(g) * value``
   + grouped ``norm_conv`` in ONE Metal 3 pass (feeds directly into ``hari.ops.conv.causal_conv1d``
   with ``dilation = ngram_size = 3``!).
"""

from functools import lru_cache
import math

import torch

from hari.runtime import MetalDynamicKernel, cached_float32_meta, cached_int32_meta

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007

_TORCH_TO_STR = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def ple_ngram_hash_params(
    vocab_size: int,
    *,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    ngram_vocab_size_base: int = 10_000_000,
    ple_layer_index: int = 0,
    seed: int = 0,
    divisible_by: int = 512,
    device: str | torch.device = "mps",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Compute exact Qwen4 SplitMix64 multipliers, per-head prime sizes, offsets, and padded vocab size."""
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    mults = []
    for idx in range(ngram_size):
        v = (base_seed + _SPLITMIX_GAMMA * (idx + 1)) & _MASK64
        mults.append(2 * (_splitmix64(v) % half_bound) + 1)

    ngram_heads = (ngram_size - 1) * heads_per_ngram
    sizes = []
    offsets = []
    total = 0
    for h_idx in range(ngram_heads):
        g_idx = ple_layer_index * ngram_heads + h_idx
        p = _find_nth_prime_after(ngram_vocab_size_base - 1, g_idx + 1)
        sizes.append(p)
        offsets.append(total)
        total += p

    padded_vocab = math.ceil(total / divisible_by) * divisible_by
    return (
        torch.tensor(mults, device=device, dtype=torch.int64),
        torch.tensor(sizes, device=device, dtype=torch.int64),
        torch.tensor(offsets, device=device, dtype=torch.int64),
        padded_vocab,
    )


@lru_cache(maxsize=32)
def compile_ple_ngram_hash_gather_kernel(
    out_dtype: str = "bfloat16",
    *,
    quant: str = "none",
    asymmetric: bool = False,
    head_dim: int = 128,
) -> MetalDynamicKernel:
    """Fused EOS-aware n-gram hash + Unified Memory gather kernel (BF16/FP16/FP32, INT8, INT4).

    One SIMD-group (32 lanes) gathers one ``(token, ngram_head)`` slice of width ``head_dim``
    (4 heads per 128-thread TG). Supports arbitrary ``ngram_size >= 2`` and ``heads_per_ngram``.

    ``TokenHistory`` has shape ``[B, L + ctx_len]`` (int64) where ``ctx_len = ngram_size - 1``;
    the kernel computes exact EOS-bounded shifts on-the-fly for position ``p = ctx_len + pos``!

    meta (8 int32): ``[B, L, ctx_len, ngram_size, heads_per_ngram, ngram_heads, eos_id, gx]``
    """
    if quant not in ("none", "int8", "int4"):
        raise ValueError(f"Unsupported PLE table quant mode: {quant!r}")
    if head_dim % 32 != 0:
        raise ValueError(f"head_dim must be a multiple of 32, got {head_dim}")
    c_out = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[out_dtype]
    asym = asymmetric and (quant == "int4")
    epl = head_dim // 32
    tag = f"{quant}_{'asym' if asym else 'sym'}_d{head_dim}"
    k_name = f"hari_q4_ple_gather_{out_dtype}_{tag}"

    tbl_t = {"none": c_out, "int8": "int8_t", "int4": "uchar"}[quant]
    buf = 5
    extra = []
    if quant != "none":
        extra.append(f"    const device float* Scales [[buffer({buf})]],")
        buf += 1
    if asym:
        extra.append(f"    const device float* Zeros [[buffer({buf})]],")
        buf += 1
    extra.append(f"    device {c_out}* Out [[buffer({buf})]],")
    buf += 1
    extra.append(f"    const device int* meta [[buffer({buf})]],")
    extra_str = "\n".join(extra)

    if quant == "none":
        gather_block = f"""
    const device {c_out}* src = Table + (size_t)row_id * {head_dim} + (int)lane * {epl};
    device {c_out}* dst = Out + ((size_t)tok_idx * ngram_heads + h_idx) * {head_dim} + (int)lane * {epl};
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) dst[i] = src[i];
"""
    elif quant == "int8":
        gather_block = f"""
    float sc = Scales[row_id];
    const device int8_t* src = Table + (size_t)row_id * {head_dim} + (int)lane * {epl};
    device {c_out}* dst = Out + ((size_t)tok_idx * ngram_heads + h_idx) * {head_dim} + (int)lane * {epl};
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) dst[i] = {c_out}(float(src[i]) * sc);
"""
    else:
        # INT4 packed [vocab, head_dim // 2] uint8, per-row scale (and optional zero)
        if epl % 2 != 0:
            raise ValueError(f"INT4 PLE gather requires head_dim % 64 == 0, got {head_dim}")
        bytes_per_lane = epl // 2
        if asym:
            unpack_pair = (
                f"        dst[2 * i] = {c_out}((float(b & 0xFu) - zp) * sc);\n"
                f"        dst[2 * i + 1] = {c_out}((float((b >> 4) & 0xFu) - zp) * sc);"
            )
            zp_stmt = "    float zp = Zeros[row_id];"
        else:
            unpack_pair = (
                f"        int q0 = int((b & 0xFu) << 28) >> 28;\n"
                f"        int q1 = int(((b >> 4) & 0xFu) << 28) >> 28;\n"
                f"        dst[2 * i] = {c_out}(float(q0) * sc);\n"
                f"        dst[2 * i + 1] = {c_out}(float(q1) * sc);"
            )
            zp_stmt = ""
        gather_block = f"""
    float sc = Scales[row_id];
{zp_stmt}
    const device uchar* src = Table + (size_t)row_id * {head_dim // 2} + (int)lane * {bytes_per_lane};
    device {c_out}* dst = Out + ((size_t)tok_idx * ngram_heads + h_idx) * {head_dim} + (int)lane * {epl};
    #pragma unroll
    for (int i = 0; i < {bytes_per_lane}; ++i) {{
        uint b = uint(src[i]);
{unpack_pair}
    }}
"""

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device long* TokenHistory [[buffer(0)]],
    const device {tbl_t}* Table [[buffer(1)]],
    const device long* Multipliers [[buffer(2)]],
    const device long* HeadVocabSizes [[buffer(3)]],
    const device long* HeadOffsets [[buffer(4)]],
{extra_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int B = meta[0];
    int L = meta[1];
    int ctx_len = meta[2];
    int ngram_size = meta[3];
    int heads_per_ngram = meta[4];
    int ngram_heads = meta[5];
    long eos_id = (long)meta[6];
    int gx = meta[7];

    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;
    int flat = ((int)tgid.y * gx + (int)tgid.x) * 4 + warp_id;
    int total_work = B * L * ngram_heads;
    if (flat >= total_work) return;

    int tok_idx = flat / ngram_heads;
    int h_idx = flat - tok_idx * ngram_heads;
    int b = tok_idx / L;
    int l_pos = tok_idx - b * L;
    int hist_len = ctx_len + L;
    int p = ctx_len + l_pos;
    int ngram = (h_idx / heads_per_ngram) + 2;

    const device long* h_row = TokenHistory + (size_t)b * hist_len;

    // Exact EOS-bounded backward scan over up to (ngram - 1) predecessor positions.
    // Note: if any strictly earlier position j in [p - shift, p - 1] equals eos_id, then
    // segment_start >= j + 1 so position_in_segment < shift -> shifted token becomes eos_id!
    long mixed = h_row[p] * Multipliers[0];
    bool hit_eos = false;
    for (int shift = 1; shift < ngram; ++shift) {{
        long tok_val = eos_id;
        if (!hit_eos && (p - shift) >= 0) {{
            long prev_tok = h_row[p - shift];
            if (prev_tok == eos_id) {{
                hit_eos = true;
                tok_val = eos_id;
            }} else {{
                tok_val = prev_tok;
            }}
        }}
        mixed = mixed ^ (tok_val * Multipliers[shift]);
    }}

    long prime = HeadVocabSizes[h_idx];
    long rem = mixed % prime;
    if (rem < 0) rem += prime;
    long row_id = rem + HeadOffsets[h_idx];
{gather_block}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=32)
def compile_ple_gate_fuse_kernel(
    dtype: str = "bfloat16",
    weight_dtype: str = "bfloat16",
    *,
    unit_offset: bool = True,
) -> MetalDynamicKernel:
    """Fused Qwen4 PLE gate + 3 grouped RMSNorms (``norm_key``, ``norm_query``, ``norm_conv``) in 1 launch!

    1 TG (256 threads) per ``(t, rail c)``:
    1. Computes ``rstd_k`` of ``KeyProj[t, c, :]`` and ``rstd_q`` of ``Hidden[t, c, :]`` simultaneously
    2. Computes ``dot = sum_d(k_norm * q_norm) / sqrt(D)``
    3. Applies Qwen4 signed-sqrt stabilization ``g = sign(dot) * sqrt(max(|dot|, 1e-6))``, ``sig = sigmoid(g)``
    4. Computes ``gv[d] = sig * ValueProj[t, d]``, writes ``GatedValue[t, c, d]``, accumulates ``sum(gv^2)``
    5. Normalizes ``gv`` with ``norm_conv`` and writes ``GatedValueNormed[t, c, d]``!

    meta (4 int32): ``[T, hc_count, D, gx]``
    fmeta (2 float32): ``[eps, inv_sqrt_D]``
    """
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    c_w = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[weight_dtype]
    wk = "(1.0f + float(wk_row[d]))" if unit_offset else "float(wk_row[d])"
    wq = "(1.0f + float(wq_row[d]))" if unit_offset else "float(wq_row[d])"
    wc = "(1.0f + float(wc_row[d]))" if unit_offset else "float(wc_row[d])"
    k_name = f"hari_q4_ple_gate_fuse_{dtype}_{weight_dtype}_{'u1' if unit_offset else 'u0'}"

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* Hidden [[buffer(0)]],
    const device {c_t}* KeyProj [[buffer(1)]],
    const device {c_t}* ValueProj [[buffer(2)]],
    const device {c_w}* WKey [[buffer(3)]],
    const device {c_w}* WQuery [[buffer(4)]],
    const device {c_w}* WConv [[buffer(5)]],
    device {c_t}* GatedOut [[buffer(6)]],
    device {c_t}* GatedNormedOut [[buffer(7)]],
    const device int* meta [[buffer(8)]],
    const device float* fmeta [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int T = meta[0];
    int hc = meta[1];
    int D = meta[2];
    int gx = meta[3];
    float eps = fmeta[0];
    float inv_sqrt_d = fmeta[1];

    int flat = (int)tgid.y * gx + (int)tgid.x;
    if (flat >= T * hc) return;
    int t = flat / hc;
    int c = flat - t * hc;

    size_t rail_off = ((size_t)t * hc + c) * D;
    const device {c_t}* q_row = Hidden + rail_off;
    const device {c_t}* k_row = KeyProj + rail_off;
    const device {c_t}* v_row = ValueProj + (size_t)t * D;
    const device {c_w}* wk_row = WKey + (size_t)c * D;
    const device {c_w}* wq_row = WQuery + (size_t)c * D;
    const device {c_w}* wc_row = WConv + (size_t)c * D;
    device {c_t}* g_out = GatedOut + rail_off;
    device {c_t}* gn_out = GatedNormedOut + rail_off;

    threadgroup float smem_a[8];
    threadgroup float smem_b[8];
    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;

    // Pass 1: RMS variance of KeyProj and Hidden simultaneously
    float sk = 0.0f, sq = 0.0f;
    for (int d = (int)tid; d < D; d += 256) {{
        float kv = float(k_row[d]);
        float qv = float(q_row[d]);
        sk = fma(kv, kv, sk);
        sq = fma(qv, qv, sq);
    }}
    float wsk = simd_sum(sk);
    float wsq = simd_sum(sq);
    if (lane == 0u) {{
        smem_a[warp_id] = wsk;
        smem_b[warp_id] = wsq;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp_id == 0) {{
        float ak = (lane < 8u) ? smem_a[lane] : 0.0f;
        float aq = (lane < 8u) ? smem_b[lane] : 0.0f;
        float tk = simd_sum(ak);
        float tq = simd_sum(aq);
        if (lane == 0u) {{
            smem_a[0] = rsqrt(tk / float(D) + eps);
            smem_b[0] = rsqrt(tq / float(D) + eps);
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rstd_k = smem_a[0];
    float rstd_q = smem_b[0];

    // Pass 2: dot product of normalized key & query + variance of value_proj
    float dot_l = 0.0f;
    float sv_l = 0.0f;
    for (int d = (int)tid; d < D; d += 256) {{
        float kn = float({c_t}(float(k_row[d]) * rstd_k * {wk}));
        float qn = float({c_t}(float(q_row[d]) * rstd_q * {wq}));
        dot_l = fma(kn, qn, dot_l);
        float vv = float(v_row[d]);
        sv_l = fma(vv, vv, sv_l);
    }}
    float wdot = simd_sum(dot_l);
    float wsv = simd_sum(sv_l);
    if (lane == 0u) {{
        smem_a[warp_id] = wdot;
        smem_b[warp_id] = wsv;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp_id == 0) {{
        float ad = (lane < 8u) ? smem_a[lane] : 0.0f;
        float av = (lane < 8u) ? smem_b[lane] : 0.0f;
        float dot_tot = simd_sum(ad);
        float sv_tot = simd_sum(av);
        if (lane == 0u) {{
            float gate = dot_tot * inv_sqrt_d;
            float sgn = (gate > 0.0f) ? 1.0f : ((gate < 0.0f) ? -1.0f : 0.0f);
            float g_stab = sqrt(max(fabs(gate), 1e-6f)) * sgn;
            float sig = 1.0f / (1.0f + exp(-g_stab));
            // Note: RMSNorm(sig * v) has variance = sig^2 * mean(v^2)
            float rstd_gv = rsqrt((sig * sig) * (sv_tot / float(D)) + eps);
            smem_a[0] = sig;
            smem_b[0] = rstd_gv;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sig = smem_a[0];
    float rstd_gv = smem_b[0];

    // Pass 3: write GatedOut and GatedNormedOut in one pass
    for (int d = (int)tid; d < D; d += 256) {{
        float gv = sig * float(v_row[d]);
        g_out[d] = {c_t}(gv);
        gn_out[d] = {c_t}(gv * rstd_gv * {wc});
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


def ple_ngram_hash_gather(
    input_ids: torch.Tensor,
    table: torch.Tensor,
    multipliers: torch.Tensor,
    head_vocab_sizes: torch.Tensor,
    head_offsets: torch.Tensor,
    *,
    eos_token_id: int,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    prev_context: torch.Tensor | None = None,
    update_context: bool = True,
    quant: str = "none",
    scales: torch.Tensor | None = None,
    zeros: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Fused Qwen4 PLE n-gram hashing + Unified Memory gather (BF16/FP16/FP32, INT8, or INT4).

    Args:
        input_ids: Token IDs ``(B, L)`` (int32 or int64) on MPS.
        table: Embedding table ``(V_pad, head_dim)`` (or ``(V_pad, head_dim // 2)`` uint8 for INT4).
        multipliers: ``(ngram_size,)`` int64 from :func:`ple_ngram_hash_params`.
        head_vocab_sizes: ``(ngram_heads,)`` int64 from :func:`ple_ngram_hash_params`.
        head_offsets: ``(ngram_heads,)`` int64 from :func:`ple_ngram_hash_params`.
        eos_token_id: EOS token ID used to reset n-gram boundaries.
        ngram_size: Maximum n-gram order (``3`` for bigrams + trigrams in Qwen4).
        heads_per_ngram: Hash heads per n-gram order (``8`` -> 16 total heads in Qwen4).
        prev_context: Optional mutable ``(B, ngram_size - 1)`` int64 previous token context.
        update_context: If ``True`` and ``prev_context is not None``, updates ``prev_context`` in-place.
        quant: ``"none"`` (dense BF16/FP16/FP32), ``"int8"`` (per-row scales), or ``"int4"`` (per-row scales/zeros).
        scales: Per-row float32 scales ``(V_pad,)`` when ``quant in ("int8", "int4")``.
        zeros: Optional per-row float32 zero points ``(V_pad,)`` for asymmetric ``quant="int4"``.
        out_dtype: Output dtype (defaults to ``table.dtype`` for dense, ``torch.bfloat16`` for quantized).

    Returns:
        Concatenated n-gram embeddings of shape ``(B, L, ngram_heads * head_dim)``.
    """
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be 2D (B, L), got {tuple(input_ids.shape)}")
    bsz, seq_len = input_ids.shape
    ctx_len = ngram_size - 1
    ngram_heads = ctx_len * heads_per_ngram
    head_dim = table.shape[1] * 2 if quant == "int4" else table.shape[1]
    embed_dim = ngram_heads * head_dim

    resolved_out = (
        (table.dtype if quant == "none" else torch.bfloat16) if out_dtype is None else out_dtype
    )
    if bsz == 0 or seq_len == 0:
        return torch.empty((bsz, seq_len, embed_dim), device=input_ids.device, dtype=resolved_out)

    ids_i64 = input_ids.to(dtype=torch.int64)
    if prev_context is not None:
        prev_i64 = prev_context.to(device=input_ids.device, dtype=torch.int64)
        hist = torch.cat([prev_i64, ids_i64], dim=1).contiguous()
        if update_context:
            prev_context.copy_(hist[:, -ctx_len:].to(dtype=prev_context.dtype))
    else:
        pad = torch.full((bsz, ctx_len), int(eos_token_id), device=input_ids.device, dtype=torch.int64)
        hist = torch.cat([pad, ids_i64], dim=1).contiguous()

    asym = quant == "int4" and zeros is not None
    if quant != "none" and scales is None:
        raise ValueError(f"quant={quant!r} requires per-row scales")

    out = torch.empty((bsz, seq_len, embed_dim), device=input_ids.device, dtype=resolved_out)
    kernel = compile_ple_ngram_hash_gather_kernel(
        _TORCH_TO_STR[resolved_out], quant=quant, asymmetric=asym, head_dim=head_dim
    )

    total_work = bsz * seq_len * ngram_heads
    n_tg = (total_work + 3) // 4
    gx = min(n_tg, 32768)
    gy = (n_tg + gx - 1) // gx
    meta = cached_int32_meta(bsz, seq_len, ctx_len, ngram_size, heads_per_ngram, ngram_heads, int(eos_token_id), gx)

    args = [
        hist,
        table.contiguous(),
        multipliers.to(device=input_ids.device, dtype=torch.int64).contiguous(),
        head_vocab_sizes.to(device=input_ids.device, dtype=torch.int64).contiguous(),
        head_offsets.to(device=input_ids.device, dtype=torch.int64).contiguous(),
    ]
    if quant != "none":
        args.append(scales.to(device=input_ids.device, dtype=torch.float32).reshape(-1).contiguous())
    if asym:
        args.append(zeros.to(device=input_ids.device, dtype=torch.float32).reshape(-1).contiguous())
    args.extend([out, meta])
    kernel.launch(*args, grid=(gx, gy, 1))
    return out


def ple_gate_fuse(
    hidden_states: torch.Tensor,
    key_proj_out: torch.Tensor,
    value_proj_out: torch.Tensor,
    norm_key_weight: torch.Tensor,
    norm_query_weight: torch.Tensor,
    norm_conv_weight: torch.Tensor,
    *,
    hc_count: int = 4,
    eps: float = 1e-6,
    unit_offset: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Qwen4 PLE key/query norm + signed-sqrt gate + value gating + conv norm.

    Returns ``(gated_value, gated_value_normed)``, both matching ``hidden_states.shape``
    ``(..., hc_count * D)``. Feed ``gated_value_normed`` into ``hari.ops.conv.causal_conv1d``
    with ``dilation = ngram_size`` (``3`` in Qwen4) and add ``gated_value``.
    """
    hc_d = hidden_states.shape[-1]
    d = hc_d // hc_count
    t = hidden_states.numel() // hc_d
    if t == 0:
        return torch.empty_like(hidden_states), torch.empty_like(hidden_states)

    h_c = hidden_states.reshape(t, hc_d).contiguous()
    k_c = key_proj_out.to(dtype=hidden_states.dtype).reshape(t, hc_d).contiguous()
    v_c = value_proj_out.to(dtype=hidden_states.dtype).reshape(t, d).contiguous()
    wk_c = norm_key_weight.reshape(hc_d).contiguous()
    wq_c = norm_query_weight.to(dtype=wk_c.dtype).reshape(hc_d).contiguous()
    wc_c = norm_conv_weight.to(dtype=wk_c.dtype).reshape(hc_d).contiguous()

    g_out = torch.empty_like(h_c)
    gn_out = torch.empty_like(h_c)

    kernel = compile_ple_gate_fuse_kernel(
        _TORCH_TO_STR[hidden_states.dtype], _TORCH_TO_STR[wk_c.dtype], unit_offset=unit_offset
    )
    total = t * hc_count
    gx = min(total, 32768)
    gy = (total + gx - 1) // gx
    kernel.launch(
        h_c,
        k_c,
        v_c,
        wk_c,
        wq_c,
        wc_c,
        g_out,
        gn_out,
        cached_int32_meta(t, hc_count, d, gx),
        cached_float32_meta(float(eps), float(d**-0.5)),
        grid=(gx, gy, 1),
    )
    return g_out.view(hidden_states.shape), gn_out.view(hidden_states.shape)


__all__ = [
    "ple_ngram_hash_params",
    "compile_ple_ngram_hash_gather_kernel",
    "compile_ple_gate_fuse_kernel",
    "ple_ngram_hash_gather",
    "ple_gate_fuse",
]
