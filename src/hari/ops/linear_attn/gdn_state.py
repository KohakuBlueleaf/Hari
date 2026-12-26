"""Metal 3 Gated DeltaNet (GDN) recurrent decode step & FP32 / BF16 / INT8 state pool helpers.

Matches both Hugging Face ``Qwen4MoeTextGatedDeltaNet`` and Tokenomos ``kernels/gdn/state.py``:
- State formats:
  - ``"fp32"``: ``[slots, Hv, dv, dk]`` float32
  - ``"bf16"`` / ``"fp16"``: ``[slots, Hv, dv, dk]`` bfloat16 / float16
  - ``"int8"``: ``[slots, Hv, dv, dk + 4]`` uint8 (``dk`` signed int8 values followed by a 4-byte
    float32 per-row scale ``amax / 127`` — 4x smaller than FP32, exact Tokenomos binary layout!)
- Supports both single-token decode (``L = 1``) and multi-token speculative verification
  (``L = 2..8``, holding the state row in registers across all ``L`` steps so state DRAM traffic
  is paid only ONCE!).
- Supports optional fused L2-normalization of ``q`` and ``k``, optional fused gate computation
  ``g = -exp(A_log) * softplus(a + dt_bias)`` & ``beta = sigmoid(b)``, and optional Tokenomos
  slot-table indexing (``slot <= 0`` = null slot).
"""

from functools import lru_cache

import torch

from hari.runtime import MetalDynamicKernel, cached_float32_meta, cached_int32_meta

_TORCH_TO_STR = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}

SCALE_BYTES = 4


def gdn_state_shape(
    heads_v: int,
    dv: int,
    dk: int,
    state_format: str = "fp32",
) -> tuple[tuple[int, int, int], torch.dtype]:
    """Return ``(per_slot_shape, tensor_dtype)`` matching Tokenomos's GDN state pool layout."""
    if state_format == "fp32":
        return (heads_v, dv, dk), torch.float32
    if state_format == "bf16":
        return (heads_v, dv, dk), torch.bfloat16
    if state_format == "fp16":
        return (heads_v, dv, dk), torch.float16
    if state_format == "int8":
        return (heads_v, dv, dk + SCALE_BYTES), torch.uint8
    raise ValueError(f"Unsupported GDN state_format: {state_format!r}")


def gdn_state_quantize(state_fp32: torch.Tensor, state_format: str = "int8") -> torch.Tensor:
    """Convert FP32 GDN state ``(..., dv, dk)`` into ``fp32`` / ``bf16`` / ``fp16`` / ``int8`` pool format."""
    if state_format == "fp32":
        return state_fp32.to(dtype=torch.float32).contiguous()
    if state_format == "bf16":
        return state_fp32.to(dtype=torch.bfloat16).contiguous()
    if state_format == "fp16":
        return state_fp32.to(dtype=torch.float16).contiguous()
    if state_format != "int8":
        raise ValueError(f"Unsupported GDN state_format: {state_format!r}")

    sf = state_fp32.float()
    dk = sf.shape[-1]
    out = torch.empty((*sf.shape[:-1], dk + SCALE_BYTES), device=sf.device, dtype=torch.uint8)
    scales = sf.abs().amax(dim=-1).clamp_min(1e-30) / 127.0
    q = torch.clamp(torch.round(sf / scales.unsqueeze(-1)), -127, 127).to(torch.int8)
    out[..., :dk].copy_(q.view(torch.uint8))
    out[..., dk:].view(torch.float32)[..., 0].copy_(scales)
    return out


def gdn_state_dequantize(pool: torch.Tensor, dk: int, state_format: str = "int8") -> torch.Tensor:
    """Convert any GDN state format ``(..., dv, row)`` back to FP32 ``(..., dv, dk)``."""
    if state_format != "int8":
        return pool.float()
    vals = pool[..., :dk].view(torch.int8).float()
    scales = pool[..., dk:].view(torch.float32)[..., 0]
    return vals * scales.unsqueeze(-1)


@lru_cache(maxsize=64)
def compile_gdn_recurrent_step_kernel(
    io_dtype: str = "bfloat16",
    *,
    dk: int = 128,
    state_format: str = "fp32",
    l2norm: bool = True,
    fused_gates: bool = True,
    has_slots: bool = False,
) -> MetalDynamicKernel:
    """Zero-SMEM Metal 3 GDN recurrent step kernel (supports ``L >= 1`` tokens in registers!).

    Each SIMD-group (32 lanes) owns 1 row ``v_idx`` of the ``[dv, dk]`` state matrix (``dk % 32 == 0``,
    ``epl = dk // 32`` contiguous K elements per lane). 4 warps per TG = 4 ``v_idx`` rows per TG.

    meta (7 int32): ``[B, L, Hk, Hv, dv, stride_slot, 0]``
    fmeta (2 float32): ``[scale, eps]``
    Grid: ``(ceildiv(dv, 4), B * Hv, 1)``, block: ``(128, 1, 1)``.
    """
    if dk % 32 != 0 or dk > 256:
        raise ValueError(f"dk must be a multiple of 32 and <= 256, got {dk}")
    c_io = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[io_dtype]
    c_st = {"fp32": "float", "bf16": "bfloat", "fp16": "half", "int8": "uchar"}[state_format]
    epl = dk // 32
    tag = (
        f"k{dk}_{state_format}_{'l2' if l2norm else 'nol2'}_"
        f"{'fg' if fused_gates else 'pg'}_{'sl' if has_slots else 'nosl'}"
    )
    k_name = f"hari_gdn_step_{io_dtype}_{tag}"

    # Buffers:
    # 0: Q [B, L, Hk, dk]
    # 1: K [B, L, Hk, dk]
    # 2: V [B, L, Hv, dv]
    # if fused_gates: 3: A [B, L, Hv], 4: BetaRaw [B, L, Hv], 5: A_log [Hv], 6: dt_bias [Hv]
    # else:           3: G [B, L, Hv] (fp32), 4: Beta [B, L, Hv] (fp32)
    # next: State, [Slots], Out, meta, fmeta
    buf = 3
    params = []
    if fused_gates:
        params.append(f"    const device {c_io}* A_in [[buffer({buf})]],")
        buf += 1
        params.append(f"    const device {c_io}* B_in [[buffer({buf})]],")
        buf += 1
        params.append(f"    const device float* A_log [[buffer({buf})]],")
        buf += 1
        params.append(f"    const device float* DtBias [[buffer({buf})]],")
        buf += 1
    else:
        params.append(f"    const device float* G_in [[buffer({buf})]],")
        buf += 1
        params.append(f"    const device float* Beta_in [[buffer({buf})]],")
        buf += 1

    params.append(f"    device {c_st}* State [[buffer({buf})]],")
    buf += 1
    if has_slots:
        params.append(f"    const device int* Slots [[buffer({buf})]],")
        buf += 1
    params.append(f"    device {c_io}* Out [[buffer({buf})]],")
    buf += 1
    params.append(f"    const device int* meta [[buffer({buf})]],")
    buf += 1
    params.append(f"    const device float* fmeta [[buffer({buf})]],")
    params_str = "\n".join(params)

    slot_stmt = (
        f"""
    int slot = Slots[b];
    if (slot <= 0) {{
        if (lane == 0u) {{
            for (int step = 0; step < L; ++step) {{
                Out[(((size_t)b * L + step) * Hv + hv) * dv + v_idx] = {c_io}(0.0f);
            }}
        }}
        return;
    }}
"""
        if has_slots
        else "    int slot = b;"
    )

    row_stride = dk + SCALE_BYTES if state_format == "int8" else dk
    if state_format == "int8":
        load_state = f"""
    device uchar* row_ptr = State + (size_t)slot * (size_t)stride_slot + ((size_t)hv * dv + v_idx) * {row_stride};
    float row_sc = *reinterpret_cast<const device float*>(row_ptr + {dk});
    const device int8_t* q_row = reinterpret_cast<const device int8_t*>(row_ptr) + (int)lane * {epl};
    float h[{epl}];
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) {{
        h[i] = float(q_row[i]) * row_sc;
    }}
"""
        store_state = f"""
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) local_max = max(local_max, fabs(h[i]));
    float amax = max(simd_max(local_max), 1e-30f);
    float new_sc = amax / 127.0f;
    float inv_sc = 127.0f / amax;
    device int8_t* q_dst = reinterpret_cast<device int8_t*>(row_ptr) + (int)lane * {epl};
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) {{
        q_dst[i] = int8_t(clamp(int(rint(h[i] * inv_sc)), -127, 127));
    }}
    if (lane == 0u) {{
        *reinterpret_cast<device float*>(row_ptr + {dk}) = new_sc;
    }}
"""
    else:
        load_state = f"""
    device {c_st}* row_ptr = State + (size_t)slot * (size_t)stride_slot + ((size_t)hv * dv + v_idx) * {row_stride};
    device {c_st}* h_ptr = row_ptr + (int)lane * {epl};
    float h[{epl}];
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) h[i] = float(h_ptr[i]);
"""
        store_state = f"""
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) h_ptr[i] = {c_st}(h[i]);
"""

    if l2norm:
        qk_norm = f"""
        float q_ss = 0.0f, k_ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < {epl}; ++i) {{
            q_ss = fma(qv[i], qv[i], q_ss);
            k_ss = fma(kv[i], kv[i], k_ss);
        }}
        float inv_q = rsqrt(simd_sum(q_ss) + eps) * scale;
        float inv_k = rsqrt(simd_sum(k_ss) + eps);
        #pragma unroll
        for (int i = 0; i < {epl}; ++i) {{
            qv[i] *= inv_q;
            kv[i] *= inv_k;
        }}
"""
    else:
        qk_norm = f"""
        #pragma unroll
        for (int i = 0; i < {epl}; ++i) qv[i] *= scale;
"""

    if fused_gates:
        gate_stmt = """
        float a_val = float(A_in[((size_t)b * L + step) * Hv + hv]) + DtBias[hv];
        float sp = (a_val <= 20.0f) ? log(1.0f + exp(a_val)) : a_val;
        float decay = exp(-exp(A_log[hv]) * sp);
        float b_raw = float(B_in[((size_t)b * L + step) * Hv + hv]);
        float beta = 1.0f / (1.0f + exp(-b_raw));
"""
    else:
        gate_stmt = """
        float decay = exp(G_in[((size_t)b * L + step) * Hv + hv]);
        float beta = Beta_in[((size_t)b * L + step) * Hv + hv];
"""

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_io}* Q [[buffer(0)]],
    const device {c_io}* K [[buffer(1)]],
    const device {c_io}* V [[buffer(2)]],
{params_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int B = meta[0];
    int L = meta[1];
    int Hk = meta[2];
    int Hv = meta[3];
    int dv = meta[4];
    int stride_slot = meta[5];
    float scale = fmeta[0];
    float eps = fmeta[1];

    uint warp_id = tid >> 5;
    uint lane = tid & 31u;
    int v_idx = (int)(tgid.x * 4u + warp_id);
    int bhv = (int)tgid.y;
    if (v_idx >= dv || bhv >= B * Hv) return;

    int b = bhv / Hv;
    int hv = bhv - b * Hv;
    int hk = hv / (Hv / Hk);
{slot_stmt}
{load_state}
    for (int step = 0; step < L; ++step) {{
        size_t qk_off = (((size_t)b * L + step) * Hk + hk) * {dk} + (int)lane * {epl};
        const device {c_io}* qp = Q + qk_off;
        const device {c_io}* kp = K + qk_off;
        float qv[{epl}];
        float kv[{epl}];
        #pragma unroll
        for (int i = 0; i < {epl}; ++i) {{
            qv[i] = float(qp[i]);
            kv[i] = float(kp[i]);
        }}
{qk_norm}
{gate_stmt}
        float v_val = float(V[(((size_t)b * L + step) * Hv + hv) * dv + v_idx]);

        float kv_dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < {epl}; ++i) {{
            h[i] *= decay;
            kv_dot = fma(h[i], kv[i], kv_dot);
        }}
        float delta = (v_val - simd_sum(kv_dot)) * beta;

        float o_dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < {epl}; ++i) {{
            h[i] = fma(delta, kv[i], h[i]);
            o_dot = fma(h[i], qv[i], o_dot);
        }}
        float o_val = simd_sum(o_dot);
        if (lane == 0u) {{
            Out[(((size_t)b * L + step) * Hv + hv) * dv + v_idx] = {c_io}(o_val);
        }}
    }}
{store_state}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


def gdn_recurrent_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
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
    state_format: str = "fp32",
    slots: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Metal 3 Gated DeltaNet recurrent step (1 or multiple tokens, mutates ``state`` in-place).

    Accepts either:
    - Fused raw gate inputs ``(a, b, A_log, dt_bias)`` (computes ``g = -exp(A_log) * softplus(a + dt_bias)``
      and ``beta = sigmoid(b)`` in-register), OR
    - Precomputed ``(g, beta)`` in float32.

    Shapes:
    - ``q, k``: ``(B, Hk, dk)`` or ``(B, L, Hk, dk)``
    - ``v``: ``(B, Hv, dv)`` or ``(B, L, Hv, dv)`` (``Hv % Hk == 0``)
    - ``a, b`` (or ``g, beta``): ``(B, Hv)`` or ``(B, L, Hv)``
    - ``state``: ``(num_slots, Hv, dv, row)`` (row = ``dk`` or ``dk + 4`` for ``int8``)
    """
    if q.dtype not in _TORCH_TO_STR:
        raise ValueError(f"Unsupported dtype: {q.dtype}")
    squeeze_l = q.ndim == 3
    if squeeze_l:
        q_4d = q.unsqueeze(1)
        k_4d = k.unsqueeze(1)
        v_4d = v.unsqueeze(1)
    elif q.ndim == 4:
        q_4d, k_4d, v_4d = q, k, v
    else:
        raise ValueError(f"q must be 3D or 4D, got {tuple(q.shape)}")

    bsz, seq_len, hk, dk = q_4d.shape
    hv, dv = v_4d.shape[2], v_4d.shape[3]
    if hv % hk != 0:
        raise ValueError(f"Hv ({hv}) must be divisible by Hk ({hk})")

    eff_scale = (dk**-0.5) if scale is None else float(scale)
    fused_gates = a is not None
    if fused_gates:
        if b is None or A_log is None or dt_bias is None:
            raise ValueError("Fused gate mode requires a, b, A_log, and dt_bias")
        a_c = a.to(dtype=q.dtype).reshape(bsz, seq_len, hv).contiguous()
        b_c = b.to(dtype=q.dtype).reshape(bsz, seq_len, hv).contiguous()
        alog_c = A_log.to(dtype=torch.float32).reshape(hv).contiguous()
        dtb_c = dt_bias.to(dtype=torch.float32).reshape(hv).contiguous()
    else:
        if g is None or beta is None:
            raise ValueError("Provide either (a, b, A_log, dt_bias) or (g, beta)")
        g_c = g.to(dtype=torch.float32).reshape(bsz, seq_len, hv).contiguous()
        beta_c = beta.to(dtype=torch.float32).reshape(bsz, seq_len, hv).contiguous()

    expected_row = dk + SCALE_BYTES if state_format == "int8" else dk
    if state.ndim != 4 or state.shape[1:] != (hv, dv, expected_row) or not state.is_contiguous():
        raise ValueError(
            f"state must be contiguous (*, {hv}, {dv}, {expected_row}) for format {state_format!r}, "
            f"got {tuple(state.shape)}"
        )

    out = torch.empty((bsz, seq_len, hv, dv), device=q.device, dtype=q.dtype)
    if bsz == 0 or seq_len == 0:
        return out.squeeze(1) if squeeze_l else out

    has_slots = slots is not None
    kernel = compile_gdn_recurrent_step_kernel(
        _TORCH_TO_STR[q.dtype],
        dk=dk,
        state_format=state_format,
        l2norm=use_qk_l2norm,
        fused_gates=fused_gates,
        has_slots=has_slots,
    )
    meta = cached_int32_meta(bsz, seq_len, hk, hv, dv, state.stride(0), 0)
    fmeta = cached_float32_meta(eff_scale, float(eps))

    args = [q_4d.contiguous(), k_4d.to(dtype=q.dtype).contiguous(), v_4d.to(dtype=q.dtype).contiguous()]
    if fused_gates:
        args.extend([a_c, b_c, alog_c, dtb_c])
    else:
        args.extend([g_c, beta_c])
    args.append(state)
    if has_slots:
        args.append(slots.to(dtype=torch.int32).contiguous())
    args.extend([out, meta, fmeta])

    kernel.launch(*args, grid=((dv + 3) // 4, bsz * hv, 1))
    return out.squeeze(1) if squeeze_l else out


__all__ = [
    "SCALE_BYTES",
    "gdn_state_shape",
    "gdn_state_quantize",
    "gdn_state_dequantize",
    "compile_gdn_recurrent_step_kernel",
    "gdn_recurrent_step",
]
