"""Metal 3 zero-sort indirect-indexed MoE Decode kernels (M1-M5, BF16 / FP16 / W8A16 / W4A16).

Designed for low-latency decode and small-batch speculative verification (``T = 1..32``),
running the entire 256-expert top-8 MoE FFN in **2 kernel launches** with zero token sorting,
zero intermediate ``[T, K, 2*I]`` / ``[T, K, H]`` buffers, and zero atomics:

1. ``moe_gate_up_silu_decode``: Loads ``x[t, k:k+16]`` once per warp and dots against BOTH
   ``gate[e, n, :]`` and ``up[e, I+n, :]`` simultaneously, writing ``silu(gate) * up`` directly
   to ``inter[t, k, n]``.
2. ``moe_down_combine_decode``: Each warp owns output channel ``(t, h)``, loops over all ``K``
   selected experts in registers, accumulates ``topk_weights[t, k] * dot_lane`` by linearity,
   executes a SINGLE ``simd_sum`` across all ``K`` experts, and optionally fuses
   ``+ shared_output`` or ``+ sigmoid(shared_gate) * shared_output``!
"""

from functools import lru_cache

import torch

from hari.runtime import MetalDynamicKernel, cached_int32_meta

_TORCH_TO_STR = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


def _pow2_shift(n: int) -> int:
    if n > 0 and (n & (n - 1)) == 0:
        return n.bit_length() - 1
    return -1


def _weight_load_snippets(
    quant: str,
    c_in: str,
    asymmetric: bool,
) -> tuple[str, str, str, str, str]:
    """Return ``(w_type, stride_k_expr, unpack_gate, unpack_up, unpack_single)`` for 16-elem K step."""
    if quant == "w4a16":
        w_type = "uchar"
        stride_k_expr = "(K >> 1)"
        if asymmetric:
            u0 = "wv[i] = (float((p0 >> (i * 4)) & 0xFu) - zp) * sc;"
            u1 = "wv[8 + i] = (float((p1 >> (i * 4)) & 0xFu) - zp) * sc;"
        else:
            u0 = "wv[i] = float(int(((p0 >> (i * 4)) & 0xFu) << 28) >> 28) * sc;"
            u1 = "wv[8 + i] = float(int(((p1 >> (i * 4)) & 0xFu) << 28) >> 28) * sc;"
        zp_g = "float zp_g = zg_row[g];" if asymmetric else ""
        zp_u = "float zp_u = zu_row[g];" if asymmetric else ""
        zp_d = "float zp = z_row[g];" if asymmetric else ""
        u0_g = u0.replace("zp", "zp_g").replace("sc", "sc_g").replace("wv", "wg")
        u1_g = u1.replace("zp", "zp_g").replace("sc", "sc_g").replace("wv", "wg")
        u0_u = u0.replace("zp", "zp_u").replace("sc", "sc_u").replace("wv", "wu")
        u1_u = u1.replace("zp", "zp_u").replace("sc", "sc_u").replace("wv", "wu")
        unpack_gate = f"""
        float sc_g = sg_row[g];
        {zp_g}
        uint2 pg = *reinterpret_cast<const device uint2*>(wg_row + (k >> 1));
        uint p0 = pg.x; uint p1 = pg.y;
        float wg[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {{ {u0_g} }}
        #pragma unroll
        for (int i = 0; i < 8; ++i) {{ {u1_g} }}
"""
        unpack_up = f"""
        float sc_u = su_row[g];
        {zp_u}
        uint2 pu = *reinterpret_cast<const device uint2*>(wu_row + (k >> 1));
        uint q0 = pu.x; uint q1 = pu.y;
        float wu[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {{ {u0_u.replace("p0", "q0")} }}
        #pragma unroll
        for (int i = 0; i < 8; ++i) {{ {u1_u.replace("p1", "q1")} }}
"""
        unpack_single = f"""
        float sc = s_row[g];
        {zp_d}
        uint2 pd = *reinterpret_cast<const device uint2*>(w_row + (k >> 1));
        uint p0 = pd.x; uint p1 = pd.y;
        float wv[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {{ {u0} }}
        #pragma unroll
        for (int i = 0; i < 8; ++i) {{ {u1} }}
"""
        return w_type, stride_k_expr, unpack_gate, unpack_up, unpack_single

    if quant == "w8a16":
        w_type = "int8_t"
        stride_k_expr = "K"
        unpack_gate = """
        float sc_g = sg_row[g];
        const device int8_t* wg_p = wg_row + k;
        float wg[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) wg[i] = float(wg_p[i]) * sc_g;
"""
        unpack_up = """
        float sc_u = su_row[g];
        const device int8_t* wu_p = wu_row + k;
        float wu[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) wu[i] = float(wu_p[i]) * sc_u;
"""
        unpack_single = """
        float sc = s_row[g];
        const device int8_t* w_p = w_row + k;
        float wv[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) wv[i] = float(w_p[i]) * sc;
"""
        return w_type, stride_k_expr, unpack_gate, unpack_up, unpack_single

    # Dense BF16 / FP16 / FP32
    w_type = c_in
    stride_k_expr = "K"
    unpack_gate = f"""
        const device {c_in}* wg_p = wg_row + k;
        float wg[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) wg[i] = float(wg_p[i]);
"""
    unpack_up = f"""
        const device {c_in}* wu_p = wu_row + k;
        float wu[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) wu[i] = float(wu_p[i]);
"""
    unpack_single = f"""
        const device {c_in}* w_p = w_row + k;
        float wv[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) wv[i] = float(w_p[i]);
"""
    return w_type, stride_k_expr, unpack_gate, unpack_up, unpack_single


@lru_cache(maxsize=64)
def compile_moe_gate_up_silu_decode_kernel(
    in_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
    *,
    quant: str = "w4a16",
    asymmetric: bool = False,
) -> MetalDynamicKernel:
    """Zero-recompile Metal 3 fused ``gate_up + silu_mul`` indirect-indexed MoE decode GEMV.

    Each threadgroup has 4 warps (128 threads) processing 4 intermediate channels ``n`` of one
    routed ``(t, topk_slot)`` pair. Requires ``K % 16 == 0`` (and ``group_size % 16 == 0``).

    meta (7 int32): ``[T, K_top, I, K, gs, n_groups, gs_shift]``
    Grid: ``(ceildiv(I, 4), T * K_top, 1)``.
    """
    if quant not in ("none", "w4a16", "w8a16"):
        raise ValueError(f"Unsupported decode quant mode: {quant!r}")
    c_in = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[in_dtype]
    c_out = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[out_dtype]
    asym = asymmetric and (quant == "w4a16")
    w_type, stride_k_expr, unpack_gate, unpack_up, _ = _weight_load_snippets(quant, c_in, asym)

    tag = f"{quant}_{'asym' if asym else 'sym'}"
    k_name = f"hari_moe_gate_up_silu_dec_{in_dtype}_{out_dtype}_{tag}"

    has_scales = quant != "none"
    buf_idx = 2
    params = []
    if has_scales:
        params.append(f"    const device float* Scales [[buffer({buf_idx})]],")
        buf_idx += 1
    if asym:
        params.append(f"    const device float* Zeros [[buffer({buf_idx})]],")
        buf_idx += 1
    params.append(f"    const device int* TopkIds [[buffer({buf_idx})]],")
    buf_idx += 1
    params.append(f"    device {c_out}* Out [[buffer({buf_idx})]],")
    buf_idx += 1
    params.append(f"    const device int* meta [[buffer({buf_idx})]],")
    params_str = "\n".join(params)

    scale_rows = ""
    if has_scales:
        scale_rows += (
            "    size_t s_exp_off = (size_t)e * (size_t)(2 * I) * n_groups;\n"
            "    const device float* sg_row = Scales + s_exp_off + (size_t)n * n_groups;\n"
            "    const device float* su_row = Scales + s_exp_off + (size_t)(I + n) * n_groups;\n"
        )
    if asym:
        scale_rows += (
            "    const device float* zg_row = Zeros + s_exp_off + (size_t)n * n_groups;\n"
            "    const device float* zu_row = Zeros + s_exp_off + (size_t)(I + n) * n_groups;\n"
        )
    group_stmt = (
        "int g = (n_groups == 1) ? 0 : ((gs_shift >= 0) ? (k >> gs_shift) : (k / gs));"
        if has_scales
        else ""
    )

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_in}* X [[buffer(0)]],
    const device {w_type}* W [[buffer(1)]],
{params_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int T = meta[0];
    int K_top = meta[1];
    int I = meta[2];
    int K = meta[3];
    int gs = meta[4];
    int n_groups = meta[5];
    int gs_shift = meta[6];

    uint warp_id = tid >> 5;
    uint lane = tid & 31u;
    int n = (int)(tgid.x * 4u + warp_id);
    int pair_idx = (int)tgid.y;
    if (n >= I || pair_idx >= T * K_top) return;

    int t = pair_idx / K_top;
    int e = TopkIds[pair_idx];
    size_t row_stride = (size_t){stride_k_expr};
    size_t exp_off = (size_t)e * (size_t)(2 * I) * row_stride;
    const device {w_type}* wg_row = W + exp_off + (size_t)n * row_stride;
    const device {w_type}* wu_row = W + exp_off + (size_t)(I + n) * row_stride;
{scale_rows}
    const device {c_in}* x_row = X + (size_t)t * K;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int k = (int)lane * 16; k < K; k += 512) {{
        {group_stmt}
        const device {c_in}* xp = x_row + k;
        float xv[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) xv[i] = float(xp[i]);

{unpack_gate}
        float sg = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) sg = fma(xv[i], wg[i], sg);
        acc_g += sg;

{unpack_up}
        float su = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) su = fma(xv[i], wu[i], su);
        acc_u += su;
    }}

    float g_val = simd_sum(acc_g);
    float u_val = simd_sum(acc_u);
    if (lane == 0u) {{
        float silu_g = g_val / (1.0f + exp(-g_val));
        Out[(size_t)pair_idx * I + n] = {c_out}(silu_g * u_val);
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=64)
def compile_moe_down_combine_decode_kernel(
    in_dtype: str = "bfloat16",
    weight_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
    *,
    quant: str = "w4a16",
    asymmetric: bool = False,
    has_shared: bool = False,
    has_shared_gate: bool = False,
) -> MetalDynamicKernel:
    """Zero-recompile Metal 3 fused ``down_proj + weighted top-K combine (+ shared expert)``.

    Each warp owns one output channel ``(t, h)``, iterates over ``k_slot = 0..K_top-1`` in
    registers, accumulates ``topk_weight * local_dot`` by linearity, and executes a single
    ``simd_sum`` at the end (zero atomics, zero ``[T, K_top, H]`` intermediate tensor).

    Requires ``I % 16 == 0`` (and ``group_size % 16 == 0``).
    meta (7 int32): ``[T, K_top, H, I, gs, n_groups, gs_shift]``
    Grid: ``(ceildiv(H, 4), T, 1)``.
    """
    if quant not in ("none", "w4a16", "w8a16"):
        raise ValueError(f"Unsupported decode quant mode: {quant!r}")
    c_in = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[in_dtype]
    c_w = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[weight_dtype]
    c_out = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[out_dtype]
    asym = asymmetric and (quant == "w4a16")
    w_type, stride_k_expr, _, _, unpack_single = _weight_load_snippets(quant, c_in, asym)
    stride_i_expr = stride_k_expr.replace("K", "I")

    tag = (
        f"{quant}_{'asym' if asym else 'sym'}_"
        f"{'sh' if has_shared else 'nosh'}_{'sg' if has_shared_gate else 'nosg'}"
    )
    k_name = f"hari_moe_down_comb_dec_{in_dtype}_{weight_dtype}_{out_dtype}_{tag}"

    has_scales = quant != "none"
    buf_idx = 2
    params = []
    if has_scales:
        params.append(f"    const device float* Scales [[buffer({buf_idx})]],")
        buf_idx += 1
    if asym:
        params.append(f"    const device float* Zeros [[buffer({buf_idx})]],")
        buf_idx += 1
    params.append(f"    const device int* TopkIds [[buffer({buf_idx})]],")
    buf_idx += 1
    params.append(f"    const device {c_w}* TopkWeights [[buffer({buf_idx})]],")
    buf_idx += 1
    params.append(f"    device {c_out}* Out [[buffer({buf_idx})]],")
    buf_idx += 1
    if has_shared:
        params.append(f"    const device {c_out}* SharedOut [[buffer({buf_idx})]],")
        buf_idx += 1
    if has_shared_gate:
        params.append(f"    const device {c_out}* SharedGate [[buffer({buf_idx})]],")
        buf_idx += 1
    params.append(f"    const device int* meta [[buffer({buf_idx})]],")
    params_str = "\n".join(params)

    scale_ptr = (
        "        const device float* s_row = Scales + ((size_t)e * H + h) * n_groups;"
        if has_scales
        else ""
    )
    zero_ptr = (
        "        const device float* z_row = Zeros + ((size_t)e * H + h) * n_groups;"
        if asym
        else ""
    )
    group_stmt = (
        "int g = (n_groups == 1) ? 0 : ((gs_shift >= 0) ? (k >> gs_shift) : (k / gs));"
        if has_scales
        else ""
    )

    if has_shared and has_shared_gate:
        shared_stmt = """
        float sg = float(SharedGate[t]);
        val += (1.0f / (1.0f + exp(-sg))) * float(SharedOut[(size_t)t * H + h]);
"""
    elif has_shared:
        shared_stmt = "        val += float(SharedOut[(size_t)t * H + h]);"
    else:
        shared_stmt = ""

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_in}* Inter [[buffer(0)]],
    const device {w_type}* W [[buffer(1)]],
{params_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int T = meta[0];
    int K_top = meta[1];
    int H = meta[2];
    int I = meta[3];
    int gs = meta[4];
    int n_groups = meta[5];
    int gs_shift = meta[6];

    uint warp_id = tid >> 5;
    uint lane = tid & 31u;
    int h = (int)(tgid.x * 4u + warp_id);
    int t = (int)tgid.y;
    if (h >= H || t >= T) return;

    size_t row_stride = (size_t){stride_i_expr};
    const device int* id_row = TopkIds + (size_t)t * K_top;
    const device {c_w}* w_top_row = TopkWeights + (size_t)t * K_top;

    float total_lane = 0.0f;

    for (int ks = 0; ks < K_top; ++ks) {{
        int e = id_row[ks];
        float rw = float(w_top_row[ks]);
        const device {c_in}* x_row = Inter + ((size_t)t * K_top + ks) * I;
        const device {w_type}* w_row = W + ((size_t)e * H + h) * row_stride;
{scale_ptr}
{zero_ptr}

        float acc_k = 0.0f;
        for (int k = (int)lane * 16; k < I; k += 512) {{
            {group_stmt}
            const device {c_in}* xp = x_row + k;
{unpack_single}
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {{
                sum = fma(float(xp[i]), wv[i], sum);
            }}
            acc_k += sum;
        }}
        total_lane = fma(rw, acc_k, total_lane);
    }}

    float val = simd_sum(total_lane);
    if (lane == 0u) {{
{shared_stmt}
        Out[(size_t)t * H + h] = {c_out}(val);
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


def moe_ffn_decode(
    x: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    gate_up_scales: torch.Tensor | None = None,
    gate_up_zeros: torch.Tensor | None = None,
    down_scales: torch.Tensor | None = None,
    down_zeros: torch.Tensor | None = None,
    quant: str = "none",
    group_size: int | None = None,
    shared_output: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Zero-sort Metal 3 indirect-indexed MoE SwiGLU FFN for decode / small batches (M1-M5).

    Supports ``quant in ("none", "w4a16", "w8a16")`` (note: ``w4a8`` automatically uses
    ``w4a16`` weights at decode since activation-quantized GEMM only pays off at larger batches).
    """
    eff_quant = "w4a16" if quant == "w4a8" else quant
    if eff_quant not in ("none", "w4a16", "w8a16"):
        raise ValueError(f"Unsupported decode quant mode: {quant!r}")

    t, h = x.shape
    k_top = topk_ids.shape[1]
    two_i = gate_up_weight.shape[1]
    if two_i % 2 != 0:
        raise ValueError(f"gate_up_weight dim 1 must be even (2*I), got {two_i}")
    inter_dim = two_i // 2

    resolved_out = x.dtype if out_dtype is None else out_dtype
    if t == 0:
        return torch.empty((0, h), device=x.device, dtype=resolved_out)

    if h % 16 != 0 or inter_dim % 16 != 0:
        raise ValueError(f"moe_ffn_decode requires H ({h}) and I ({inter_dim}) divisible by 16")

    x_c = x.contiguous()
    w_gu = gate_up_weight.contiguous()
    w_dn = down_weight.contiguous()
    ids_i32 = topk_ids.to(dtype=torch.int32).contiguous()
    tw_c = topk_weights.contiguous()

    asym_gu = eff_quant == "w4a16" and gate_up_zeros is not None
    asym_dn = eff_quant == "w4a16" and down_zeros is not None

    if eff_quant != "none":
        if gate_up_scales is None or down_scales is None:
            raise ValueError(f"quant={quant!r} requires gate_up_scales and down_scales")
        s_gu = gate_up_scales.to(dtype=torch.float32).contiguous()
        s_dn = down_scales.to(dtype=torch.float32).contiguous()
        ng_gu = s_gu.shape[-1] if s_gu.ndim == 3 else 1
        ng_dn = s_dn.shape[-1] if s_dn.ndim == 3 else 1
        gs_gu = h if ng_gu == 1 else (h // ng_gu if group_size is None else group_size)
        gs_dn = inter_dim if ng_dn == 1 else (inter_dim // ng_dn if group_size is None else group_size)
        if (ng_gu > 1 and gs_gu % 16 != 0) or (ng_dn > 1 and gs_dn % 16 != 0):
            raise ValueError("group_size must be a multiple of 16 for moe_ffn_decode")
        z_gu = gate_up_zeros.to(dtype=torch.float32).contiguous() if asym_gu else None
        z_dn = down_zeros.to(dtype=torch.float32).contiguous() if asym_dn else None
    else:
        s_gu = s_dn = z_gu = z_dn = None
        ng_gu = ng_dn = 1
        gs_gu, gs_dn = h, inter_dim

    # Stage 1: Fused gate_up + SiLU*up -> inter [T, K_top, I]
    inter = torch.empty((t, k_top, inter_dim), device=x.device, dtype=x.dtype)
    k_gu = compile_moe_gate_up_silu_decode_kernel(
        _TORCH_TO_STR[x.dtype],
        _TORCH_TO_STR[x.dtype],
        quant=eff_quant,
        asymmetric=asym_gu,
    )
    meta_gu = cached_int32_meta(t, k_top, inter_dim, h, gs_gu, ng_gu, _pow2_shift(gs_gu))
    args_gu = [x_c, w_gu]
    if s_gu is not None:
        args_gu.append(s_gu)
    if z_gu is not None:
        args_gu.append(z_gu)
    args_gu.extend([ids_i32, inter, meta_gu])
    k_gu.launch(*args_gu, grid=((inter_dim + 3) // 4, t * k_top, 1))

    # Stage 2: Fused down_proj + top-K weighted combine (+ optional gated shared expert)
    has_shared = shared_output is not None
    has_sg = has_shared and shared_gate is not None
    sh_c = shared_output.to(dtype=resolved_out).reshape(t, h).contiguous() if has_shared else None
    sg_c = shared_gate.to(dtype=resolved_out).reshape(t).contiguous() if has_sg else None

    out = torch.empty((t, h), device=x.device, dtype=resolved_out)
    k_dn = compile_moe_down_combine_decode_kernel(
        _TORCH_TO_STR[x.dtype],
        _TORCH_TO_STR[tw_c.dtype],
        _TORCH_TO_STR[resolved_out],
        quant=eff_quant,
        asymmetric=asym_dn,
        has_shared=has_shared,
        has_shared_gate=has_sg,
    )
    meta_dn = cached_int32_meta(t, k_top, h, inter_dim, gs_dn, ng_dn, _pow2_shift(gs_dn))
    args_dn = [inter, w_dn]
    if s_dn is not None:
        args_dn.append(s_dn)
    if z_dn is not None:
        args_dn.append(z_dn)
    args_dn.extend([ids_i32, tw_c, out])
    if sh_c is not None:
        args_dn.append(sh_c)
    if sg_c is not None:
        args_dn.append(sg_c)
    args_dn.append(meta_dn)
    k_dn.launch(*args_dn, grid=((h + 3) // 4, t, 1))

    return out


__all__ = [
    "compile_moe_gate_up_silu_decode_kernel",
    "compile_moe_down_combine_decode_kernel",
    "moe_ffn_decode",
]
