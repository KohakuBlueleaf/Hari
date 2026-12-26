"""Fused Metal 3 per-head GDN gated RMSNorm: ``rmsnorm(o, w, eps) * silu(z)``."""

from functools import lru_cache

import torch

from hari.runtime import MetalDynamicKernel, cached_float32_meta, cached_int32_meta

_TORCH_TO_STR = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


@lru_cache(maxsize=32)
def compile_gdn_rms_norm_gated_kernel(
    dtype: str = "bfloat16",
    weight_dtype: str = "bfloat16",
    *,
    head_dim: int = 128,
    round_normed: bool = False,
) -> MetalDynamicKernel:
    """Zero-SMEM Metal 3 per-head gated RMSNorm: 1 SIMD-group (32 lanes) per head, 4 heads/TG.

    Supports any ``head_dim`` (fast register path when ``head_dim <= 256`` and divisible by 32).
    meta (4 int32): ``[rows, head_dim, gx, 0]``
    fmeta (2 float32): ``[eps, 0.0]``
    """
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    c_w = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[weight_dtype]
    k_name = f"hari_gdn_rms_norm_gated_{dtype}_{weight_dtype}_d{head_dim}_{'rn' if round_normed else 'fp'}"

    if head_dim % 32 == 0 and head_dim <= 256:
        epl = head_dim // 32
        norm_expr = (
            f"float({c_t}(float({c_t}(ov[i] * rstd)) * float(w_ptr[i])))"
            if round_normed
            else "ov[i] * rstd * float(w_ptr[i])"
        )
        body = f"""
    const device {c_t}* o_ptr = O + (size_t)row * D + (int)lane * {epl};
    const device {c_t}* z_ptr = Z + (size_t)row * D + (int)lane * {epl};
    const device {c_w}* w_ptr = W + (int)lane * {epl};
    device {c_t}* y_ptr = Out + (size_t)row * D + (int)lane * {epl};

    float ov[{epl}];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) {{
        ov[i] = float(o_ptr[i]);
        ss = fma(ov[i], ov[i], ss);
    }}
    float rstd = rsqrt(simd_sum(ss) / float(D) + eps);
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) {{
        float y = {norm_expr};
        float zv = float(z_ptr[i]);
        float g = zv / (1.0f + exp(-zv));
        y_ptr[i] = {c_t}(y * g);
    }}
"""
    else:
        norm_expr = (
            f"float({c_t}(float({c_t}(x * rstd)) * float(W[d])))"
            if round_normed
            else "x * rstd * float(W[d])"
        )
        body = f"""
    const device {c_t}* o_row = O + (size_t)row * D;
    const device {c_t}* z_row = Z + (size_t)row * D;
    device {c_t}* y_row = Out + (size_t)row * D;
    float ss = 0.0f;
    for (int d = (int)lane; d < D; d += 32) {{
        float x = float(o_row[d]);
        ss = fma(x, x, ss);
    }}
    float rstd = rsqrt(simd_sum(ss) / float(D) + eps);
    for (int d = (int)lane; d < D; d += 32) {{
        float x = float(o_row[d]);
        float y = {norm_expr};
        float zv = float(z_row[d]);
        float g = zv / (1.0f + exp(-zv));
        y_row[d] = {c_t}(y * g);
    }}
"""

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* O [[buffer(0)]],
    const device {c_t}* Z [[buffer(1)]],
    const device {c_w}* W [[buffer(2)]],
    device {c_t}* Out [[buffer(3)]],
    const device int* meta [[buffer(4)]],
    const device float* fmeta [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int rows = meta[0];
    int D = meta[1];
    int gx = meta[2];
    float eps = fmeta[0];

    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;
    int row = ((int)tgid.y * gx + (int)tgid.x) * 4 + warp_id;
    if (row >= rows) return;
{body}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


def gdn_rms_norm_gated(
    o: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    round_normed: bool = False,
) -> torch.Tensor:
    """Fused per-head GDN output norm: ``rmsnorm(o, weight, eps) * silu(z)``.

    Args:
        o: GDN core output of shape ``(..., dv)`` or ``(..., Hv * dv)`` on MPS.
        z: Gate tensor with the exact same shape as ``o``.
        weight: 1D RMSNorm weight of shape ``(dv,)``.
        eps: RMSNorm epsilon (``1e-6`` for Qwen3.5/4).
        round_normed: If ``True``, reproduces HF's intermediate 16-bit rounding of normed values.
    """
    if o.dtype not in _TORCH_TO_STR:
        raise ValueError(f"Unsupported dtype: {o.dtype}")
    if o.shape != z.shape:
        raise ValueError(f"o shape {tuple(o.shape)} != z shape {tuple(z.shape)}")
    dv = weight.shape[0]
    if o.numel() % dv != 0:
        raise ValueError(f"o numel ({o.numel()}) not divisible by head_dim ({dv})")
    rows = o.numel() // dv
    if rows == 0:
        return torch.empty_like(o)

    o_2d = o.reshape(rows, dv).contiguous()
    z_2d = z.to(dtype=o.dtype).reshape(rows, dv).contiguous()
    w_1d = weight.contiguous()
    out = torch.empty_like(o_2d)

    kernel = compile_gdn_rms_norm_gated_kernel(
        _TORCH_TO_STR[o.dtype],
        _TORCH_TO_STR[w_1d.dtype],
        head_dim=dv if (dv % 32 == 0 and dv <= 256) else 0,
        round_normed=round_normed,
    )
    n_tg = (rows + 3) // 4
    gx = min(n_tg, 32768)
    gy = (n_tg + gx - 1) // gx
    meta = cached_int32_meta(rows, dv, gx, 0)
    fmeta = cached_float32_meta(float(eps), 0.0)
    kernel.launch(o_2d, z_2d, w_1d, out, meta, fmeta, grid=(gx, gy, 1))
    return out.view(o.shape)


__all__ = [
    "compile_gdn_rms_norm_gated_kernel",
    "gdn_rms_norm_gated",
]
