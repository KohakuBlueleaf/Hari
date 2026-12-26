"""Qwen4 4-Branch Hyper-Connection GatedResidual fused Metal 3 kernels.

Matches Hugging Face ``Qwen4MoeTextGatedResidual`` (``hc_count = 4``, ``hc_lowrank = 256/320``,
grouped unit-offset ``(1 + w)`` RMSNorm across rails):

- ``hyper_normed = grouped_rmsnorm(hyper_input, hc_norm_w, group_size=D, unit_offset=True)``
- ``low = silu(F.linear(hyper_normed, w_down) / hc_count)``
- ``mixed_input = mean_c(sigmoid(F.linear(low, w_up)) * hyper_normed)``
- ``inject_weights = 2 * sigmoid(F.linear(hyper_normed, w_inject) / hc_count)``
- ``hyper_out[t, c, d] = hyper_input[t, c, d] + sublayer_out[t, d] * inject_weights[t, c]``

Provides fused decode up-mix (eliminating the ``[T, hc*D]`` up-projection buffer entirely),
fused prefill sigmoid-mix-mean, and fused ``write_norm`` (combining sub-layer residual write
with the next sub-layer's grouped ``hc_norm`` in a single DRAM pass).
"""

from functools import lru_cache

import torch
import torch.nn.functional as F

from hari.runtime import MetalDynamicKernel, cached_float32_meta, cached_int32_meta

_TORCH_TO_STR = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


@lru_cache(maxsize=32)
def compile_gated_residual_norm_kernel(
    dtype: str = "bfloat16",
    weight_dtype: str = "bfloat16",
    *,
    unit_offset: bool = True,
) -> MetalDynamicKernel:
    """Grouped RMSNorm across ``hc_count`` rails (``group_size = D``): 1 TG (256 threads) per ``(t, c)``.

    meta (4 int32): ``[T, hc_count, D, gx]``
    fmeta (2 float32): ``[eps, 0.0]``
    """
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    c_w = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[weight_dtype]
    w_expr = "(1.0f + float(w_row[d]))" if unit_offset else "float(w_row[d])"
    k_name = f"hari_q4_gr_norm_{dtype}_{weight_dtype}_{'u1' if unit_offset else 'u0'}"

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* X [[buffer(0)]],
    const device {c_w}* W [[buffer(1)]],
    device {c_t}* Out [[buffer(2)]],
    const device int* meta [[buffer(3)]],
    const device float* fmeta [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int T = meta[0];
    int hc = meta[1];
    int D = meta[2];
    int gx = meta[3];
    float eps = fmeta[0];

    int flat = (int)tgid.y * gx + (int)tgid.x;
    if (flat >= T * hc) return;
    int t = flat / hc;
    int c = flat - t * hc;

    const device {c_t}* x_row = X + ((size_t)t * hc + c) * D;
    const device {c_w}* w_row = W + (size_t)c * D;
    device {c_t}* o_row = Out + ((size_t)t * hc + c) * D;

    threadgroup float smem[8];
    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;

    float ss = 0.0f;
    for (int d = (int)tid; d < D; d += 256) {{
        float v = float(x_row[d]);
        ss = fma(v, v, ss);
    }}
    float ws = simd_sum(ss);
    if (lane == 0u) smem[warp_id] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp_id == 0) {{
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0u) smem[0] = rsqrt(tot / float(D) + eps);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rstd = smem[0];
    for (int d = (int)tid; d < D; d += 256) {{
        o_row[d] = {c_t}(float(x_row[d]) * rstd * {w_expr});
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=32)
def compile_gated_residual_down_inject_decode_kernel(
    dtype: str = "bfloat16",
    *,
    hc_count: int = 4,
    has_inject: bool = True,
) -> MetalDynamicKernel:
    """Fused decode kernel computing BOTH ``silu(hn @ W_down^T / hc)`` and ``2*sigmoid(hn @ W_inject^T / hc)``.

    Avoids copying/concatenating ``W_down`` and ``W_inject`` and eliminates intermediate logits.
    4 warps (128 threads) per TG: rows ``[0, R)`` compute ``Low``; rows ``[R, R + hc)`` compute ``InjW``.

    meta (4 int32): ``[T, hc_D, R, 0]``
    Grid: ``(ceildiv(R + (hc if has_inject else 0), 4), T, 1)``.
    """
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    k_name = f"hari_q4_gr_down_inj_dec_{dtype}_hc{hc_count}_{'inj' if has_inject else 'noinj'}"
    inv_hc = 1.0 / float(hc_count)

    if has_inject:
        extra_params = (
            f"    const device {c_t}* WInject [[buffer(2)]],\n"
            f"    device {c_t}* LowOut [[buffer(3)]],\n"
            f"    device {c_t}* InjOut [[buffer(4)]],\n"
            f"    const device int* meta [[buffer(5)]],"
        )
        total_rows_expr = f"R + {hc_count}"
        w_ptr_stmt = (
            f"const device {c_t}* w_row = (row < R) ? (WDown + (size_t)row * hc_D) "
            f": (WInject + (size_t)(row - R) * hc_D);"
        )
        store_stmt = f"""
        if (row < R) {{
            float v = val * {inv_hc}f;
            LowOut[(size_t)t * R + row] = {c_t}(v / (1.0f + exp(-v)));
        }} else {{
            float v = val * {inv_hc}f;
            InjOut[(size_t)t * {hc_count} + (row - R)] = {c_t}(2.0f / (1.0f + exp(-v)));
        }}
"""
    else:
        extra_params = (
            f"    device {c_t}* LowOut [[buffer(2)]],\n"
            f"    const device int* meta [[buffer(3)]],"
        )
        total_rows_expr = "R"
        w_ptr_stmt = f"const device {c_t}* w_row = WDown + (size_t)row * hc_D;"
        store_stmt = f"""
        float v = val * {inv_hc}f;
        LowOut[(size_t)t * R + row] = {c_t}(v / (1.0f + exp(-v)));
"""

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* HyperNormed [[buffer(0)]],
    const device {c_t}* WDown [[buffer(1)]],
{extra_params}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int T = meta[0];
    int hc_D = meta[1];
    int R = meta[2];

    uint warp_id = tid >> 5;
    uint lane = tid & 31u;
    int row = (int)(tgid.x * 4u + warp_id);
    int t = (int)tgid.y;
    if (t >= T || row >= ({total_rows_expr})) return;

    const device {c_t}* x_row = HyperNormed + (size_t)t * hc_D;
    {w_ptr_stmt}

    float acc = 0.0f;
    int k = (int)lane * 8;
    for (; k + 7 < hc_D; k += 256) {{
        const device {c_t}* xp = x_row + k;
        const device {c_t}* wp = w_row + k;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc = fma(float(xp[i]), float(wp[i]), acc);
    }}
    for (int rem = (hc_D & ~255) + (int)lane; rem < hc_D; rem += 32) {{
        acc = fma(float(x_row[rem]), float(w_row[rem]), acc);
    }}
    float val = simd_sum(acc);
    if (lane == 0u) {{
{store_stmt}
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=32)
def compile_gated_residual_up_mix_decode_kernel(
    dtype: str = "bfloat16",
    *,
    hc_count: int = 4,
) -> MetalDynamicKernel:
    """Fused decode kernel: ``mean_c(sigmoid(low @ W_up[c, d]^T) * hyper_normed[t, c, d])``.

    Completely eliminates the ``[T, hc * D]`` intermediate ``W_up`` output tensor at decode!
    Each SIMD-group (32 lanes) computes 1 output channel ``d`` across all ``hc_count`` rails
    simultaneously (4 channels per 128-thread TG).

    meta (4 int32): ``[T, D, rank, 0]``
    Grid: ``(ceildiv(D, 4), T, 1)``, block: ``(128, 1, 1)``.
    """
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    k_name = f"hari_q4_gr_up_mix_dec_{dtype}_hc{hc_count}"
    inv_hc = 1.0 / float(hc_count)

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* Low [[buffer(0)]],
    const device {c_t}* WUp [[buffer(1)]],
    const device {c_t}* HyperNormed [[buffer(2)]],
    device {c_t}* Out [[buffer(3)]],
    const device int* meta [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int T = meta[0];
    int D = meta[1];
    int R = meta[2];

    uint warp_id = tid >> 5;
    uint lane = tid & 31u;
    int d = (int)(tgid.x * 4u + warp_id);
    int t = (int)tgid.y;
    if (d >= D || t >= T) return;

    const device {c_t}* l_row = Low + (size_t)t * R;
    float acc[{hc_count}];
    #pragma unroll
    for (int c = 0; c < {hc_count}; ++c) acc[c] = 0.0f;

    for (int r = (int)lane; r < R; r += 32) {{
        float lv = float(l_row[r]);
        #pragma unroll
        for (int c = 0; c < {hc_count}; ++c) {{
            float wv = float(WUp[(size_t)(c * D + d) * R + r]);
            acc[c] = fma(lv, wv, acc[c]);
        }}
    }}

    float mix = 0.0f;
    const device {c_t}* hn_base = HyperNormed + (size_t)t * ({hc_count} * D) + d;
    #pragma unroll
    for (int c = 0; c < {hc_count}; ++c) {{
        float u = simd_sum(acc[c]);
        if (lane == 0u) {{
            float g = 1.0f / (1.0f + exp(-u));
            mix = fma(g, float(hn_base[(size_t)c * D]), mix);
        }}
    }}
    if (lane == 0u) {{
        Out[(size_t)t * D + d] = {c_t}(mix * {inv_hc}f);
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=16)
def compile_gated_residual_sigmoid_mix_kernel(
    dtype: str = "bfloat16",
    *,
    hc_count: int = 4,
) -> MetalDynamicKernel:
    """Fused prefill epilogue: ``mean_c(sigmoid(up_logits[t, c, d]) * hyper_normed[t, c, d])``.

    meta (4 int32): ``[T, D, 0, 0]``
    Grid: ``(ceildiv(D, 256), T, 1)``, block: ``(256, 1, 1)``.
    """
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    k_name = f"hari_q4_gr_sigmix_{dtype}_hc{hc_count}"
    inv_hc = 1.0 / float(hc_count)

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* UpLogits [[buffer(0)]],
    const device {c_t}* HyperNormed [[buffer(1)]],
    device {c_t}* Out [[buffer(2)]],
    const device int* meta [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int T = meta[0];
    int D = meta[1];
    int d = (int)tgid.x * 256 + (int)tid;
    int t = (int)tgid.y;
    if (t >= T || d >= D) return;

    size_t base = (size_t)t * ({hc_count} * D) + d;
    float acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < {hc_count}; ++c) {{
        size_t idx = base + (size_t)c * D;
        float u = float(UpLogits[idx]);
        float g = 1.0f / (1.0f + exp(-u));
        acc = fma(g, float(HyperNormed[idx]), acc);
    }}
    Out[(size_t)t * D + d] = {c_t}(acc * {inv_hc}f);
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=16)
def compile_gated_residual_write_kernel(
    dtype: str = "bfloat16",
    *,
    hc_count: int = 4,
) -> MetalDynamicKernel:
    """Fused 4-rail residual write: ``hyper_out[t, c, d] = hyper_in[t, c, d] + sub_out[t, d] * inject_w[t, c]``.

    Reads ``sub_out[t, d]`` once and writes all ``hc_count`` rails with zero broadcast intermediate.
    meta (4 int32): ``[T, D, 0, 0]``
    Grid: ``(ceildiv(D, 256), T, 1)``.
    """
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    k_name = f"hari_q4_gr_write_{dtype}_hc{hc_count}"

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* HyperIn [[buffer(0)]],
    const device {c_t}* SubOut [[buffer(1)]],
    const device {c_t}* InjectW [[buffer(2)]],
    device {c_t}* HyperOut [[buffer(3)]],
    const device int* meta [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int T = meta[0];
    int D = meta[1];
    int d = (int)tgid.x * 256 + (int)tid;
    int t = (int)tgid.y;
    if (t >= T || d >= D) return;

    float s_val = float(SubOut[(size_t)t * D + d]);
    const device {c_t}* iw = InjectW + (size_t)t * {hc_count};
    size_t base = (size_t)t * ({hc_count} * D) + d;
    #pragma unroll
    for (int c = 0; c < {hc_count}; ++c) {{
        size_t idx = base + (size_t)c * D;
        HyperOut[idx] = {c_t}(fma(s_val, float(iw[c]), float(HyperIn[idx])));
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=32)
def compile_gated_residual_write_norm_kernel(
    dtype: str = "bfloat16",
    weight_dtype: str = "bfloat16",
    *,
    unit_offset: bool = True,
) -> MetalDynamicKernel:
    """Fused 4-rail residual write + NEXT sub-layer grouped ``hc_norm`` in ONE DRAM pass!

    1 TG (256 threads) per ``(t, c)``:
    - Computes ``h_new[d] = hyper_in[t, c, d] + sub_out[t, d] * inject_w[t, c]``
    - Writes ``HyperOut[t, c, d] = h_new[d]`` AND accumulates ``sum(h_new^2)`` in registers
    - Computes ``rstd`` and writes ``NextNormed[t, c, d] = h_new * rstd * (1 + next_w[c, d])``

    meta (4 int32): ``[T, hc_count, D, gx]``
    fmeta (2 float32): ``[eps, 0.0]``
    """
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    c_w = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[weight_dtype]
    w_expr = "(1.0f + float(w_row[d]))" if unit_offset else "float(w_row[d])"
    k_name = f"hari_q4_gr_write_norm_{dtype}_{weight_dtype}_{'u1' if unit_offset else 'u0'}"

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* HyperIn [[buffer(0)]],
    const device {c_t}* SubOut [[buffer(1)]],
    const device {c_t}* InjectW [[buffer(2)]],
    const device {c_w}* NextW [[buffer(3)]],
    device {c_t}* HyperOut [[buffer(4)]],
    device {c_t}* NextNormed [[buffer(5)]],
    const device int* meta [[buffer(6)]],
    const device float* fmeta [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int T = meta[0];
    int hc = meta[1];
    int D = meta[2];
    int gx = meta[3];
    float eps = fmeta[0];

    int flat = (int)tgid.y * gx + (int)tgid.x;
    if (flat >= T * hc) return;
    int t = flat / hc;
    int c = flat - t * hc;

    float iw = float(InjectW[(size_t)t * hc + c]);
    const device {c_t}* h_in = HyperIn + ((size_t)t * hc + c) * D;
    const device {c_t}* s_in = SubOut + (size_t)t * D;
    const device {c_w}* w_row = NextW + (size_t)c * D;
    device {c_t}* h_out = HyperOut + ((size_t)t * hc + c) * D;
    device {c_t}* n_out = NextNormed + ((size_t)t * hc + c) * D;

    threadgroup float smem[8];
    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;

    // Pass 1: compute h_new, write HyperOut, accumulate sum of squares
    float ss = 0.0f;
    for (int d = (int)tid; d < D; d += 256) {{
        float hv = float({c_t}(fma(float(s_in[d]), iw, float(h_in[d]))));
        h_out[d] = {c_t}(hv);
        ss = fma(hv, hv, ss);
    }}
    float ws = simd_sum(ss);
    if (lane == 0u) smem[warp_id] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp_id == 0) {{
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0u) smem[0] = rsqrt(tot / float(D) + eps);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rstd = smem[0];
    for (int d = (int)tid; d < D; d += 256) {{
        float hv = float(h_out[d]);
        n_out[d] = {c_t}(hv * rstd * {w_expr});
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


def gated_residual_norm(
    hyper_input: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    hc_count: int = 4,
    eps: float = 1e-6,
    unit_offset: bool = True,
) -> torch.Tensor:
    """Grouped RMSNorm across ``hc_count`` rails of ``hyper_input [..., hc_count * D]``."""
    if hyper_input.dtype not in _TORCH_TO_STR:
        raise ValueError(f"Unsupported dtype: {hyper_input.dtype}")
    hc_d = hyper_input.shape[-1]
    if hc_d % hc_count != 0:
        raise ValueError(f"Last dim ({hc_d}) must be divisible by hc_count ({hc_count})")
    d = hc_d // hc_count
    t = hyper_input.numel() // hc_d
    if t == 0:
        return torch.empty_like(hyper_input)

    x_c = hyper_input.reshape(t, hc_d).contiguous()
    w_c = norm_weight.reshape(hc_d).contiguous()
    out = torch.empty_like(x_c)

    kernel = compile_gated_residual_norm_kernel(
        _TORCH_TO_STR[x_c.dtype], _TORCH_TO_STR[w_c.dtype], unit_offset=unit_offset
    )
    total = t * hc_count
    gx = min(total, 32768)
    gy = (total + gx - 1) // gx
    kernel.launch(
        x_c,
        w_c,
        out,
        cached_int32_meta(t, hc_count, d, gx),
        cached_float32_meta(float(eps), 0.0),
        grid=(gx, gy, 1),
    )
    return out.view(hyper_input.shape)


def gated_residual_read(
    hyper_input: torch.Tensor,
    norm_weight: torch.Tensor | None,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inject: torch.Tensor | None = None,
    *,
    hc_count: int = 4,
    eps: float = 1e-6,
    unit_offset: bool = True,
    hyper_normed: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Qwen4 4-branch GatedResidual read step.

    Returns ``mixed_input [..., D]`` when ``w_inject is None``, else
    ``(mixed_input [..., D], injection_weights [..., hc_count])``.
    If ``hyper_normed`` is supplied (e.g. from :func:`gated_residual_write_norm` of the
    previous sub-layer), skips ``hc_norm`` completely!
    """
    lead_shape = hyper_input.shape[:-1]
    hc_d = hyper_input.shape[-1]
    d = hc_d // hc_count
    t = hyper_input.numel() // hc_d

    if t == 0:
        mixed = torch.empty((*lead_shape, d), device=hyper_input.device, dtype=hyper_input.dtype)
        if w_inject is None:
            return mixed
        iw = torch.empty((*lead_shape, hc_count), device=hyper_input.device, dtype=hyper_input.dtype)
        return mixed, iw

    if hyper_normed is None:
        if norm_weight is None:
            raise ValueError("Provide either norm_weight or precomputed hyper_normed")
        hn = gated_residual_norm(
            hyper_input, norm_weight, hc_count=hc_count, eps=eps, unit_offset=unit_offset
        ).reshape(t, hc_d)
    else:
        hn = hyper_normed.reshape(t, hc_d).contiguous()

    rank = w_down.shape[0]
    mixed = torch.empty((t, d), device=hyper_input.device, dtype=hyper_input.dtype)

    if t <= 8:
        # Decode fast path: 2 fused Metal 3 kernels with zero weight-cat copy and zero [T, hc*D] up buffer!
        low = torch.empty((t, rank), device=hyper_input.device, dtype=hyper_input.dtype)
        k_dn = compile_gated_residual_down_inject_decode_kernel(
            _TORCH_TO_STR[hyper_input.dtype], hc_count=hc_count, has_inject=(w_inject is not None)
        )
        if w_inject is not None:
            inj_w = torch.empty((t, hc_count), device=hyper_input.device, dtype=hyper_input.dtype)
            k_dn.launch(
                hn,
                w_down.contiguous(),
                w_inject.contiguous(),
                low,
                inj_w,
                cached_int32_meta(t, hc_d, rank, 0),
                grid=((rank + hc_count + 3) // 4, t, 1),
            )
        else:
            inj_w = None
            k_dn.launch(
                hn,
                w_down.contiguous(),
                low,
                cached_int32_meta(t, hc_d, rank, 0),
                grid=((rank + 3) // 4, t, 1),
            )

        k_up = compile_gated_residual_up_mix_decode_kernel(
            _TORCH_TO_STR[hyper_input.dtype], hc_count=hc_count
        )
        k_up.launch(
            low,
            w_up.contiguous(),
            hn,
            mixed,
            cached_int32_meta(t, d, rank, 0),
            grid=((d + 3) // 4, t, 1),
        )
    else:
        # Prefill path: AMX/MPP GEMMs (no weight concat!) + fused 1-pass sigmoid-mix-mean
        down_logits = F.linear(hn, w_down)
        low = F.silu(down_logits.float() / float(hc_count)).to(hyper_input.dtype).contiguous()
        if w_inject is not None:
            inj_logits = F.linear(hn, w_inject)
            inj_w = (2.0 * torch.sigmoid(inj_logits.float() / float(hc_count))).to(hyper_input.dtype)
        else:
            inj_w = None
        up_logits = F.linear(low, w_up).contiguous()
        k_sm = compile_gated_residual_sigmoid_mix_kernel(
            _TORCH_TO_STR[hyper_input.dtype], hc_count=hc_count
        )
        k_sm.launch(
            up_logits,
            hn,
            mixed,
            cached_int32_meta(t, d, 0, 0),
            grid=((d + 255) // 256, t, 1),
        )

    mixed_out = mixed.view(*lead_shape, d)
    if inj_w is None:
        return mixed_out
    return mixed_out, inj_w.view(*lead_shape, hc_count)


def gated_residual_write(
    hyper_input: torch.Tensor,
    sublayer_out: torch.Tensor,
    injection_weights: torch.Tensor,
    *,
    hc_count: int = 4,
) -> torch.Tensor:
    """Fused 4-rail residual write: ``hyper_input + sublayer_out[..., None, :] * injection_weights[..., None]``."""
    hc_d = hyper_input.shape[-1]
    d = hc_d // hc_count
    t = hyper_input.numel() // hc_d
    if t == 0:
        return torch.empty_like(hyper_input)

    h_c = hyper_input.reshape(t, hc_d).contiguous()
    s_c = sublayer_out.to(dtype=hyper_input.dtype).reshape(t, d).contiguous()
    iw_c = injection_weights.to(dtype=hyper_input.dtype).reshape(t, hc_count).contiguous()
    out = torch.empty_like(h_c)

    k = compile_gated_residual_write_kernel(_TORCH_TO_STR[hyper_input.dtype], hc_count=hc_count)
    k.launch(h_c, s_c, iw_c, out, cached_int32_meta(t, d, 0, 0), grid=((d + 255) // 256, t, 1))
    return out.view(hyper_input.shape)


def gated_residual_write_norm(
    hyper_input: torch.Tensor,
    sublayer_out: torch.Tensor,
    injection_weights: torch.Tensor,
    next_norm_weight: torch.Tensor,
    *,
    hc_count: int = 4,
    eps: float = 1e-6,
    unit_offset: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 4-rail residual write + next sub-layer grouped ``hc_norm`` in a single DRAM pass.

    Returns ``(hyper_out, next_hyper_normed)`` both of shape ``hyper_input.shape``.
    """
    hc_d = hyper_input.shape[-1]
    d = hc_d // hc_count
    t = hyper_input.numel() // hc_d
    if t == 0:
        return torch.empty_like(hyper_input), torch.empty_like(hyper_input)

    h_c = hyper_input.reshape(t, hc_d).contiguous()
    s_c = sublayer_out.to(dtype=hyper_input.dtype).reshape(t, d).contiguous()
    iw_c = injection_weights.to(dtype=hyper_input.dtype).reshape(t, hc_count).contiguous()
    nw_c = next_norm_weight.reshape(hc_d).contiguous()
    h_out = torch.empty_like(h_c)
    n_out = torch.empty_like(h_c)

    k = compile_gated_residual_write_norm_kernel(
        _TORCH_TO_STR[hyper_input.dtype], _TORCH_TO_STR[nw_c.dtype], unit_offset=unit_offset
    )
    total = t * hc_count
    gx = min(total, 32768)
    gy = (total + gx - 1) // gx
    k.launch(
        h_c,
        s_c,
        iw_c,
        nw_c,
        h_out,
        n_out,
        cached_int32_meta(t, hc_count, d, gx),
        cached_float32_meta(float(eps), 0.0),
        grid=(gx, gy, 1),
    )
    return h_out.view(hyper_input.shape), n_out.view(hyper_input.shape)


__all__ = [
    "compile_gated_residual_norm_kernel",
    "compile_gated_residual_down_inject_decode_kernel",
    "compile_gated_residual_up_mix_decode_kernel",
    "compile_gated_residual_sigmoid_mix_kernel",
    "compile_gated_residual_write_kernel",
    "compile_gated_residual_write_norm_kernel",
    "gated_residual_norm",
    "gated_residual_read",
    "gated_residual_write",
    "gated_residual_write_norm",
]
