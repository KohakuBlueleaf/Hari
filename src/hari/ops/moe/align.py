"""Zero-sync Metal 3 token-to-expert alignment, gather, SwiGLU+quant, and atomic-free combine kernels.

All metadata (``sorted_token_ids``, ``inv_perm``, ``expert_ids``, ``num_blocks``) stays 100%
device-resident so prefill grouped GEMMs run with zero CPU-GPU synchronization.
"""

from functools import lru_cache

import torch

from hari.runtime import MetalDynamicKernel, cached_int32_meta

_TORCH_TO_STR = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


def moe_max_blocks(total_pairs: int, num_experts: int, block_size: int) -> int:
    """Tight worst-case upper bound on the number of ``block_size``-padded expert tiles."""
    if total_pairs <= 0:
        return 0
    active_upper = min(num_experts, total_pairs)
    return (total_pairs + active_upper * (block_size - 1)) // block_size


@lru_cache(maxsize=16)
def compile_moe_align_count_kernel(block_size: int = 32) -> MetalDynamicKernel:
    """Single-TG Metal 3 histogram + parallel prefix sum + padding-tail init for ``E <= 1024``.

    meta (4 int32): ``[total_pairs, num_experts, block_size, max_blocks]``
    Grid: ``(1, 1, 1)``, block: ``(256, 1, 1)``.
    """
    k_name = f"hari_moe_align_count_bm{block_size}"
    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device int* TopkIds [[buffer(0)]],
    device int* SortedTokenIds [[buffer(1)]],
    device int* ExpertIds [[buffer(2)]],
    device int* WriteCursor [[buffer(3)]],
    device int* NumBlocks [[buffer(4)]],
    const device int* meta [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]
) {{
    int total_pairs = meta[0];
    int E = meta[1];
    const int BM = {block_size};

    threadgroup atomic_uint counts[1024];
    threadgroup int warp_totals[8];
    threadgroup int warp_offs[8];

    for (int e = (int)tid; e < 1024; e += 256) {{
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = (int)tid; i < total_pairs; i += 256) {{
        int e = TopkIds[i];
        if (e >= 0 && e < E) {{
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int base = (int)tid * 4;
    int c[4];
    int b[4];
    int s = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {{
        int e = base + j;
        if (e < E) {{
            c[j] = (int)atomic_load_explicit(&counts[e], memory_order_relaxed);
            b[j] = (c[j] + BM - 1) / BM;
        }} else {{
            c[j] = 0;
            b[j] = 0;
        }}
        s += b[j];
    }}

    uint warp_id = tid >> 5;
    uint lane = tid & 31u;
    int w_excl = simd_prefix_exclusive_sum(s);
    if (lane == 31u) {{
        warp_totals[warp_id] = w_excl + s;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp_id == 0u) {{
        int wt = (lane < 8u) ? warp_totals[lane] : 0;
        int wo = simd_prefix_exclusive_sum(wt);
        if (lane < 8u) {{
            warp_offs[lane] = wo;
        }}
        if (lane == 7u) {{
            NumBlocks[0] = wo + wt;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int off = warp_offs[warp_id] + w_excl;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {{
        int e = base + j;
        if (e < E) {{
            int bj = b[j];
            int cj = c[j];
            int row_base = off * BM;
            WriteCursor[e] = row_base;
            for (int k = 0; k < bj; ++k) {{
                ExpertIds[off + k] = e;
            }}
            int padded = bj * BM;
            for (int p = cj; p < padded; ++p) {{
                SortedTokenIds[row_base + p] = total_pairs;
            }}
            off += bj;
        }}
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=4)
def compile_moe_align_scatter_kernel() -> MetalDynamicKernel:
    """Scatter each ``(t, k)`` pair into its expert's padded block and record ``inv_perm``.

    meta (4 int32): ``[total_pairs, num_experts, gx, 0]``
    """
    k_name = "hari_moe_align_scatter"
    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device int* TopkIds [[buffer(0)]],
    device atomic_int* WriteCursor [[buffer(1)]],
    device int* SortedTokenIds [[buffer(2)]],
    device int* InvPerm [[buffer(3)]],
    const device int* meta [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int total_pairs = meta[0];
    int E = meta[1];
    int gx = meta[2];
    int i = ((int)tgid.y * gx + (int)tgid.x) * 256 + (int)tid;
    if (i >= total_pairs) return;

    int e = TopkIds[i];
    if (e >= 0 && e < E) {{
        int pos = atomic_fetch_add_explicit(&WriteCursor[e], 1, memory_order_relaxed);
        SortedTokenIds[pos] = i;
        InvPerm[i] = pos;
    }} else {{
        InvPerm[i] = -1;
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=16)
def compile_moe_gather_kernel(dtype: str = "bfloat16") -> MetalDynamicKernel:
    """Gather token rows ``X[sorted_token_ids[r] / top_k, :]`` into ``X_sorted`` (padding -> 0).

    Reads ``num_blocks[0]`` on device so inactive tail blocks return immediately.
    meta (4 int32): ``[total_pairs, top_k, K, block_size]``
    Grid: ``(ceildiv(K, 256), max_padded, 1)`` or 1 TG per row when ``K <= 4096``.
    Uses 1 TG per row (256 threads): grid ``(min(max_padded, 32768), ceildiv(max_padded, 32768), 1)``.
    """
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    k_name = f"hari_moe_gather_{dtype}"
    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* X [[buffer(0)]],
    const device int* SortedTokenIds [[buffer(1)]],
    const device int* NumBlocks [[buffer(2)]],
    device {c_t}* Out [[buffer(3)]],
    const device int* meta [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int total_pairs = meta[0];
    int top_k = meta[1];
    int K = meta[2];
    int BM = meta[3];
    int gx = meta[4];

    int row = (int)tgid.y * gx + (int)tgid.x;
    int active_rows = NumBlocks[0] * BM;
    if (row >= active_rows) return;

    int pair_id = SortedTokenIds[row];
    device {c_t}* dst = Out + (size_t)row * K;
    if (pair_id >= total_pairs || pair_id < 0) {{
        for (int k = (int)tid; k < K; k += 256) {{
            dst[k] = {c_t}(0.0f);
        }}
    }} else {{
        int t = pair_id / top_k;
        const device {c_t}* src = X + (size_t)t * K;
        for (int k = (int)tid; k < K; k += 256) {{
            dst[k] = src[k];
        }}
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=16)
def compile_moe_gather_quant_int8_kernel(in_dtype: str = "bfloat16") -> MetalDynamicKernel:
    """Fused gather + rowwise symmetric INT8 quantization for W4A8 MoE Stage 1 prefill.

    One TG (256 threads) per sorted row; padding rows write zero int8 + scale 1.0.
    meta (5 int32): ``[total_pairs, top_k, K, BM, gx]``
    """
    c_in = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[in_dtype]
    k_name = f"hari_moe_gather_qint8_{in_dtype}"
    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_in}* X [[buffer(0)]],
    const device int* SortedTokenIds [[buffer(1)]],
    const device int* NumBlocks [[buffer(2)]],
    device int8_t* OutQ [[buffer(3)]],
    device float* OutScale [[buffer(4)]],
    const device int* meta [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int total_pairs = meta[0];
    int top_k = meta[1];
    int K = meta[2];
    int BM = meta[3];
    int gx = meta[4];

    int row = (int)tgid.y * gx + (int)tgid.x;
    int active_rows = NumBlocks[0] * BM;
    if (row >= active_rows) return;

    int pair_id = SortedTokenIds[row];
    device int8_t* dst = OutQ + (size_t)row * K;
    if (pair_id >= total_pairs || pair_id < 0) {{
        if (tid == 0u) OutScale[row] = 0.0f;
        for (int k = (int)tid; k < K; k += 256) {{
            dst[k] = 0;
        }}
        return;
    }}

    int t = pair_id / top_k;
    const device {c_in}* src = X + (size_t)t * K;

    threadgroup float smem[8];
    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;

    float local_max = 0.0f;
    for (int k = (int)tid; k < K; k += 256) {{
        local_max = max(local_max, fabs(float(src[k])));
    }}
    float wmax = simd_max(local_max);
    if (lane == 0u) smem[warp_id] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp_id == 0) {{
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        float rmax = simd_max(v);
        if (lane == 0u) {{
            float sc = max(rmax / 127.0f, 1e-30f);
            smem[0] = sc;
            OutScale[row] = sc;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_sc = 1.0f / smem[0];
    for (int k = (int)tid; k < K; k += 256) {{
        int q = clamp(int(rint(float(src[k]) * inv_sc)), -127, 127);
        dst[k] = int8_t(q);
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=16)
def compile_moe_silu_mul_kernel(
    dtype: str = "bfloat16",
    *,
    quant_int8: bool = False,
) -> MetalDynamicKernel:
    """Fused ``silu(gate) * up`` on active MoE sorted rows ``[active_rows, 2*I] -> [active_rows, I]``.

    When ``quant_int8=True``, simultaneously quantizes each row to symmetric INT8 + FP32 row scale
    for W4A8 Stage 2 prefill!

    meta (4 int32): ``[I, BM, gx, 0]``
    """
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    tag = "qint8" if quant_int8 else "fp"
    k_name = f"hari_moe_silu_mul_{dtype}_{tag}"

    if not quant_int8:
        msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* GateUp [[buffer(0)]],
    const device int* NumBlocks [[buffer(1)]],
    device {c_t}* Out [[buffer(2)]],
    const device int* meta [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int I = meta[0];
    int BM = meta[1];
    int gx = meta[2];
    int row = (int)tgid.y * gx + (int)tgid.x;
    if (row >= NumBlocks[0] * BM) return;

    const device {c_t}* g_ptr = GateUp + (size_t)row * (2 * I);
    const device {c_t}* u_ptr = g_ptr + I;
    device {c_t}* dst = Out + (size_t)row * I;
    for (int k = (int)tid; k < I; k += 256) {{
        float g = float(g_ptr[k]);
        float u = float(u_ptr[k]);
        float s = g / (1.0f + exp(-g));
        dst[k] = {c_t}(s * u);
    }}
}}
"""
    else:
        msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* GateUp [[buffer(0)]],
    const device int* NumBlocks [[buffer(1)]],
    device int8_t* OutQ [[buffer(2)]],
    device float* OutScale [[buffer(3)]],
    const device int* meta [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int I = meta[0];
    int BM = meta[1];
    int gx = meta[2];
    int row = (int)tgid.y * gx + (int)tgid.x;
    if (row >= NumBlocks[0] * BM) return;

    const device {c_t}* g_ptr = GateUp + (size_t)row * (2 * I);
    const device {c_t}* u_ptr = g_ptr + I;
    device int8_t* dst = OutQ + (size_t)row * I;

    threadgroup float smem[8];
    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;

    float local_max = 0.0f;
    for (int k = (int)tid; k < I; k += 256) {{
        float g = float(g_ptr[k]);
        float u = float(u_ptr[k]);
        float y = (g / (1.0f + exp(-g))) * u;
        local_max = max(local_max, fabs(y));
    }}
    float wmax = simd_max(local_max);
    if (lane == 0u) smem[warp_id] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp_id == 0) {{
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        float rmax = simd_max(v);
        if (lane == 0u) {{
            float sc = max(rmax / 127.0f, 1e-30f);
            smem[0] = sc;
            OutScale[row] = sc;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_sc = 1.0f / smem[0];
    for (int k = (int)tid; k < I; k += 256) {{
        float g = float(g_ptr[k]);
        float u = float(u_ptr[k]);
        float y = (g / (1.0f + exp(-g))) * u;
        dst[k] = int8_t(clamp(int(rint(y * inv_sc)), -127, 127));
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=32)
def compile_moe_scatter_combine_kernel(
    in_dtype: str = "bfloat16",
    weight_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
    *,
    has_shared: bool = False,
    has_shared_gate: bool = False,
) -> MetalDynamicKernel:
    """Atomic-free deterministic weighted combine using ``inv_perm[t * K + k]``.

    Optionally fuses ``+ shared_output`` or ``+ sigmoid(shared_gate) * shared_output``.
    meta (4 int32): ``[T, H, K, gx]``
    Grid: ``(ceildiv(H, 256), T, 1)`` (1 thread per ``(t, h)``).
    """
    c_in = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[in_dtype]
    c_w = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[weight_dtype]
    c_out = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[out_dtype]
    tag = f"{'sh' if has_shared else 'nosh'}_{'sg' if has_shared_gate else 'nosg'}"
    k_name = f"hari_moe_combine_{in_dtype}_{weight_dtype}_{out_dtype}_{tag}"

    buf_idx = 4
    extra = []
    if has_shared:
        extra.append(f"    const device {c_out}* SharedOut [[buffer({buf_idx})]],")
        buf_idx += 1
    if has_shared_gate:
        extra.append(f"    const device {c_out}* SharedGate [[buffer({buf_idx})]],")
        buf_idx += 1
    extra.append(f"    const device int* meta [[buffer({buf_idx})]],")
    extra_str = "\n".join(extra)

    if has_shared and has_shared_gate:
        shared_stmt = """
    float sg = float(SharedGate[t]);
    acc += (1.0f / (1.0f + exp(-sg))) * float(SharedOut[(size_t)t * H + h]);
"""
    elif has_shared:
        shared_stmt = "    acc += float(SharedOut[(size_t)t * H + h]);"
    else:
        shared_stmt = ""

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_in}* YSorted [[buffer(0)]],
    const device int* InvPerm [[buffer(1)]],
    const device {c_w}* TopkWeights [[buffer(2)]],
    device {c_out}* Out [[buffer(3)]],
{extra_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int T = meta[0];
    int H = meta[1];
    int K = meta[2];
    int h = (int)tgid.x * 256 + (int)tid;
    int t = (int)tgid.y;
    if (t >= T || h >= H) return;

    float acc = 0.0f;
    const device int* inv_row = InvPerm + (size_t)t * K;
    const device {c_w}* w_row = TopkWeights + (size_t)t * K;
    for (int k = 0; k < K; ++k) {{
        int pos = inv_row[k];
        if (pos >= 0) {{
            acc = fma(float(w_row[k]), float(YSorted[(size_t)pos * H + h]), acc);
        }}
    }}
{shared_stmt}
    Out[(size_t)t * H + h] = {c_out}(acc);
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


def moe_align_tokens(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group token-expert assignments into ``block_size``-padded tiles per expert with zero CPU sync.

    Args:
        topk_ids: ``int32`` (or ``int64``) tensor of shape ``(T, K)`` on MPS.
        num_experts: Total number of routed experts (``<= 1024``).
        block_size: Tile height ``BM`` for downstream grouped GEMM (e.g. ``16``, ``32``, ``64``).

    Returns:
        ``(sorted_token_ids, inv_perm, expert_ids, num_blocks)`` — all ``int32`` on MPS:
        - ``sorted_token_ids``: ``(max_blocks * block_size,)`` flat pair indices ``t * K + k``
          (padded entries equal ``T * K``).
        - ``inv_perm``: ``(T * K,)`` mapping each pair ``t * K + k`` to its row in ``sorted_token_ids``.
        - ``expert_ids``: ``(max_blocks,)`` expert ID owning each tile.
        - ``num_blocks``: ``(1,)`` active tile count (device-resident).
    """
    if topk_ids.ndim != 2:
        raise ValueError(f"topk_ids must be 2D (T, K), got {tuple(topk_ids.shape)}")
    if num_experts <= 0 or num_experts > 1024:
        raise ValueError(f"num_experts must be in [1, 1024], got {num_experts}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    ids_i32 = topk_ids.to(dtype=torch.int32).contiguous()
    total_pairs = ids_i32.numel()
    device = ids_i32.device

    if total_pairs == 0:
        return (
            torch.empty((0,), device=device, dtype=torch.int32),
            torch.empty((0,), device=device, dtype=torch.int32),
            torch.empty((0,), device=device, dtype=torch.int32),
            torch.zeros((1,), device=device, dtype=torch.int32),
        )

    max_blks = moe_max_blocks(total_pairs, num_experts, block_size)
    max_padded = max_blks * block_size

    sorted_token_ids = torch.empty((max_padded,), device=device, dtype=torch.int32)
    inv_perm = torch.empty((total_pairs,), device=device, dtype=torch.int32)
    expert_ids = torch.empty((max_blks,), device=device, dtype=torch.int32)
    write_cursor = torch.empty((num_experts,), device=device, dtype=torch.int32)
    num_blocks = torch.empty((1,), device=device, dtype=torch.int32)

    count_k = compile_moe_align_count_kernel(block_size=block_size)
    meta_c = cached_int32_meta(total_pairs, num_experts, block_size, max_blks)
    count_k.launch(ids_i32, sorted_token_ids, expert_ids, write_cursor, num_blocks, meta_c, grid=(1, 1, 1))

    scatter_k = compile_moe_align_scatter_kernel()
    n_tg = (total_pairs + 255) // 256
    gx = min(n_tg, 32768)
    gy = (n_tg + gx - 1) // gx
    meta_s = cached_int32_meta(total_pairs, num_experts, gx, 0)
    scatter_k.launch(ids_i32, write_cursor, sorted_token_ids, inv_perm, meta_s, grid=(gx, gy, 1))

    return sorted_token_ids, inv_perm, expert_ids, num_blocks


__all__ = [
    "moe_max_blocks",
    "compile_moe_align_count_kernel",
    "compile_moe_align_scatter_kernel",
    "compile_moe_gather_kernel",
    "compile_moe_gather_quant_int8_kernel",
    "compile_moe_silu_mul_kernel",
    "compile_moe_scatter_combine_kernel",
    "moe_align_tokens",
]
