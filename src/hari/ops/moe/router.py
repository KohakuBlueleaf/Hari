"""Fused Metal 3 MoE Top-K router (softmax / sigmoid + optional bias + deterministic warp Top-K + renorm).

Zero shared memory, zero-recompile across arbitrary token counts ``T`` and expert counts ``E <= 1024``
(supports Mixtral ``E=8``, Qwen3 ``E=128``, Qwen4 / DeepSeek ``E=256``, Qwen3.8-Flash-Next ``E=512``).
"""

from functools import lru_cache

import torch

from hari.runtime import MetalDynamicKernel, cached_float32_meta, cached_int32_meta

_TORCH_TO_STR = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}

_E_BUCKETS = (32, 64, 128, 256, 512, 1024)


def _select_e_bucket(num_experts: int) -> int:
    for b in _E_BUCKETS:
        if num_experts <= b:
            return b
    raise ValueError(f"moe_topk_router supports num_experts <= 1024, got {num_experts}")


@lru_cache(maxsize=64)
def compile_moe_topk_router_kernel(
    in_dtype: str = "bfloat16",
    out_dtype: str = "float32",
    *,
    e_bucket: int = 256,
    scoring: str = "softmax",
    has_bias: bool = False,
    renorm: bool = True,
) -> MetalDynamicKernel:
    """Compile a zero-SMEM Metal 3 warp-parallel MoE Top-K router kernel.

    Each SIMD-group (32 threads) processes one token row (4 tokens per 128-thread TG).
    Selection tie-breaks deterministically by lowest expert index.

    meta (4 int32): ``[T, E, K, gx]``
    fmeta (2 float32): ``[scaling_factor, 0.0]``
    """
    if scoring not in ("softmax", "sigmoid"):
        raise ValueError(f"scoring must be 'softmax' or 'sigmoid', got {scoring!r}")
    c_in = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[in_dtype]
    c_out = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[out_dtype]
    epl = e_bucket // 32
    flags = f"e{e_bucket}_{scoring}_{'bias' if has_bias else 'nobias'}_{'renorm' if renorm else 'raw'}"
    k_name = f"hari_moe_router_{in_dtype}_{out_dtype}_{flags}"

    bias_param = "    const device float* Bias [[buffer(3)]],\n" if has_bias else ""
    meta_buf = 4 if has_bias else 3
    fmeta_buf = 5 if has_bias else 4

    if scoring == "softmax":
        score_block = f"""
    float vals[{epl}];
    float local_max = -3.402823466e+38f;
    #pragma unroll
    for (int j = 0; j < {epl}; ++j) {{
        int e = (int)lane + j * 32;
        float v = (e < E) ? float(row_ptr[e]) : -3.402823466e+38f;
        vals[j] = v;
        local_max = max(local_max, v);
    }}
    float row_max = simd_max(local_max);
    float local_sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < {epl}; ++j) {{
        int e = (int)lane + j * 32;
        if (e < E) {{
            float p = exp(vals[j] - row_max);
            vals[j] = p;
            local_sum += p;
        }} else {{
            vals[j] = -3.402823466e+38f;
        }}
    }}
    float inv_sum = 1.0f / max(simd_sum(local_sum), 1e-30f);
    #pragma unroll
    for (int j = 0; j < {epl}; ++j) {{
        int e = (int)lane + j * 32;
        if (e < E) vals[j] *= inv_sum;
    }}
"""
    else:
        score_block = f"""
    float vals[{epl}];
    #pragma unroll
    for (int j = 0; j < {epl}; ++j) {{
        int e = (int)lane + j * 32;
        if (e < E) {{
            float v = float(row_ptr[e]);
            vals[j] = 1.0f / (1.0f + exp(-v));
        }} else {{
            vals[j] = -3.402823466e+38f;
        }}
    }}
"""

    if has_bias:
        sel_init = f"""
    float sel[{epl}];
    #pragma unroll
    for (int j = 0; j < {epl}; ++j) {{
        int e = (int)lane + j * 32;
        sel[j] = (e < E) ? (vals[j] + Bias[e]) : -3.402823466e+38f;
    }}
"""
        sel_arr = "sel"
        val_fetch = "vals[j]"
    else:
        sel_init = ""
        sel_arr = "vals"
        val_fetch = "vals[j]"

    renorm_block = """
        float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
        for (int k = 0; k < K; ++k) {
            top_w[k] = top_w[k] * inv_w * scale;
        }
""" if renorm else """
        for (int k = 0; k < K; ++k) {
            top_w[k] = top_w[k] * scale;
        }
"""

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_in}* Logits [[buffer(0)]],
    device {c_out}* OutWeights [[buffer(1)]],
    device int* OutIds [[buffer(2)]],
{bias_param}    const device int* meta [[buffer({meta_buf})]],
    const device float* fmeta [[buffer({fmeta_buf})]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int T = meta[0];
    int E = meta[1];
    int K = meta[2];
    int gx = meta[3];
    float scale = fmeta[0];

    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;
    int t = ((int)tgid.y * gx + (int)tgid.x) * 4 + warp_id;
    if (t >= T) return;

    const device {c_in}* row_ptr = Logits + (size_t)t * E;
{score_block}
{sel_init}
    float top_w[16];
    int top_e[16];
    float w_sum = 0.0f;

    for (int k = 0; k < K; ++k) {{
        float l_best_s = -3.402823466e+38f;
        float l_best_w = 0.0f;
        int l_best_e = 0x7FFFFFFF;
        #pragma unroll
        for (int j = 0; j < {epl}; ++j) {{
            int e = (int)lane + j * 32;
            float s = {sel_arr}[j];
            if (e < E && s > l_best_s) {{
                l_best_s = s;
                l_best_w = {val_fetch};
                l_best_e = e;
            }}
        }}
        float g_best_s = simd_max(l_best_s);
        int cand_e = (l_best_s == g_best_s) ? l_best_e : 0x7FFFFFFF;
        int g_best_e = simd_min(cand_e);
        float chosen_w = simd_max((l_best_e == g_best_e) ? l_best_w : -3.402823466e+38f);

        #pragma unroll
        for (int j = 0; j < {epl}; ++j) {{
            int e = (int)lane + j * 32;
            if (e == g_best_e) {{
                {sel_arr}[j] = -3.402823466e+38f;
            }}
        }}

        if (lane == 0u) {{
            top_w[k] = chosen_w;
            top_e[k] = g_best_e;
            w_sum += chosen_w;
        }}
    }}

    if (lane == 0u) {{
{renorm_block}
        device {c_out}* w_out = OutWeights + (size_t)t * K;
        device int* id_out = OutIds + (size_t)t * K;
        for (int k = 0; k < K; ++k) {{
            w_out[k] = {c_out}(top_w[k]);
            id_out[k] = top_e[k];
        }}
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


def moe_topk_router(
    logits: torch.Tensor,
    top_k: int,
    *,
    norm_topk_prob: bool = True,
    scoring: str = "softmax",
    bias: torch.Tensor | None = None,
    scaling_factor: float = 1.0,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Metal 3 MoE Top-K router.

    Args:
        logits: Router logits of shape ``(..., num_experts)`` on MPS (FP16/BF16/FP32).
        top_k: Number of active experts per token (``1 <= top_k <= 16``).
        norm_topk_prob: Whether to renormalize selected probabilities to sum to 1.
        scoring: ``"softmax"`` (Qwen3/4, Mixtral) or ``"sigmoid"`` (DeepSeek-V3/R1).
        bias: Optional 1D float bias of shape ``(num_experts,)`` added to scores only
            for expert selection (DeepSeek-V3 no-aux-loss routing bias).
        scaling_factor: Optional scalar multiplier applied to output weights.
        out_dtype: Output weight dtype (defaults to ``logits.dtype``).

    Returns:
        ``(topk_weights, topk_ids)`` with shapes ``(..., top_k)`` where ``topk_ids`` is ``int32``.
    """
    if logits.dtype not in _TORCH_TO_STR:
        raise ValueError(f"Unsupported logits dtype: {logits.dtype}")
    if logits.ndim < 1:
        raise ValueError(f"logits must be at least 1D, got {logits.ndim}D")
    num_experts = logits.shape[-1]
    if top_k < 1 or top_k > 16 or top_k > num_experts:
        raise ValueError(f"top_k must satisfy 1 <= top_k <= min(16, num_experts={num_experts}), got {top_k}")

    lead_shape = logits.shape[:-1]
    t = logits.numel() // num_experts
    resolved_out = logits.dtype if out_dtype is None else out_dtype
    if resolved_out not in _TORCH_TO_STR:
        raise ValueError(f"Unsupported out_dtype: {resolved_out}")

    if t == 0:
        return (
            torch.empty((*lead_shape, top_k), device=logits.device, dtype=resolved_out),
            torch.empty((*lead_shape, top_k), device=logits.device, dtype=torch.int32),
        )

    logits_2d = logits.reshape(t, num_experts).contiguous()
    out_w = torch.empty((t, top_k), device=logits.device, dtype=resolved_out)
    out_ids = torch.empty((t, top_k), device=logits.device, dtype=torch.int32)

    has_bias = bias is not None
    bias_f32 = None
    if has_bias:
        if bias.shape != (num_experts,):
            raise ValueError(f"bias must have shape ({num_experts},), got {tuple(bias.shape)}")
        bias_f32 = bias.to(device=logits.device, dtype=torch.float32).contiguous()

    e_bucket = _select_e_bucket(num_experts)
    kernel = compile_moe_topk_router_kernel(
        _TORCH_TO_STR[logits.dtype],
        _TORCH_TO_STR[resolved_out],
        e_bucket=e_bucket,
        scoring=scoring,
        has_bias=has_bias,
        renorm=norm_topk_prob,
    )

    n_tg = (t + 3) // 4
    gx = min(n_tg, 32768)
    gy = (n_tg + gx - 1) // gx
    meta = cached_int32_meta(t, num_experts, top_k, gx)
    fmeta = cached_float32_meta(float(scaling_factor), 0.0)

    if has_bias:
        kernel.launch(logits_2d, out_w, out_ids, bias_f32, meta, fmeta, grid=(gx, gy, 1))
    else:
        kernel.launch(logits_2d, out_w, out_ids, meta, fmeta, grid=(gx, gy, 1))

    return out_w.view(*lead_shape, top_k), out_ids.view(*lead_shape, top_k)


__all__ = [
    "compile_moe_topk_router_kernel",
    "moe_topk_router",
]
