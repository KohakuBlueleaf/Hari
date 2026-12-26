"""Dilated causal depthwise Conv1d kernels for Apple Silicon Metal 3 (varlen prefill + fused decode step).

Supports arbitrary kernel width ``W`` and arbitrary ``dilation >= 1`` so one kernel family covers:
- **Gated DeltaNet (GDN)** / Mamba / LFM3 ShortConv: ``W = 4, dilation = 1`` (state width ``3``)
- **Qwen4 PLE N-gram Conv**: ``W = 4, dilation = 3`` (state width ``9``)

State layout (matching both Hugging Face ``Cache`` and Tokenomos ``ConvState``):
- ``[num_slots, D, state_len]`` (or ``[B, D, state_len]``) where ``state_len = (W - 1) * dilation``,
  with index ``0`` holding the oldest input (``t - state_len``) and ``state_len - 1`` holding the
  most recent previous input (``t - 1``).
"""

from functools import lru_cache

import torch

from hari.runtime import MetalDynamicKernel, cached_int32_meta

_TORCH_TO_STR = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


@lru_cache(maxsize=64)
def compile_causal_conv1d_step_kernel(
    dtype: str = "bfloat16",
    *,
    width: int = 4,
    dilation: int = 1,
    has_bias: bool = False,
    silu: bool = True,
    has_slots: bool = False,
    has_mul: bool = False,
) -> MetalDynamicKernel:
    """Fused single-step dilated causal depthwise Conv1d + in-place state shift/update.

    Reads ``state[slot, d, 0..state_len-1]``, computes the dilated tap sum with current ``x[b, d]``
    (or ``x * m`` when ``has_mul=True``), shifts the state buffer by 1 with ``x_cur`` appended at
    ``state_len - 1``, and writes ``silu(acc)`` (or ``acc``) to ``Out[b, d]``.
    When ``has_slots=True``, ``slot <= 0`` is treated as a null slot (writes 0, leaves state intact).

    meta (4 int32): ``[B, D, stride_s_slot, stride_s_d]``
    Grid: ``(ceildiv(D, 256), B, 1)``, block: ``(256, 1, 1)``.
    """
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    state_len = (width - 1) * dilation
    tag = (
        f"w{width}_d{dilation}_{'b' if has_bias else 'nb'}_"
        f"{'silu' if silu else 'lin'}_{'sl' if has_slots else 'nosl'}_{'mul' if has_mul else 'nomul'}"
    )
    k_name = f"hari_causal_conv1d_step_{dtype}_{tag}"

    buf = 3
    extra = []
    if has_mul:
        extra.append(f"    const device {c_t}* Mul [[buffer({buf})]],")
        buf += 1
    if has_bias:
        extra.append(f"    const device {c_t}* Bias [[buffer({buf})]],")
        buf += 1
    if has_slots:
        extra.append(f"    const device int* Slots [[buffer({buf})]],")
        buf += 1
    extra.append(f"    device {c_t}* Out [[buffer({buf})]],")
    buf += 1
    extra.append(f"    const device int* meta [[buffer({buf})]],")
    extra_str = "\n".join(extra)

    slot_stmt = (
        "int slot = Slots[b];\n    if (slot <= 0) { Out[(size_t)b * D + d] = " + c_t + "(0.0f); return; }"
        if has_slots
        else "int slot = b;"
    )
    x_stmt = (
        f"float x_cur = float({c_t}(float(X[(size_t)b * D + d]) * float(Mul[(size_t)b * D + d])));"
        if has_mul
        else "float x_cur = float(X[(size_t)b * D + d]);"
    )
    bias_stmt = "acc += float(Bias[d]);" if has_bias else ""
    act_stmt = "acc = acc / (1.0f + exp(-acc));" if silu else ""

    if state_len > 0:
        state_logic = f"""
    device {c_t}* s_ptr = State + (size_t)slot * (size_t)stride_s_slot + (size_t)d * (size_t)stride_s_d;
    float s_buf[{state_len}];
    #pragma unroll
    for (int k = 0; k < {state_len}; ++k) {{
        s_buf[k] = float(s_ptr[k]);
    }}

    const device {c_t}* w_ptr = Weight + (size_t)d * {width};
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < {width - 1}; ++j) {{
        acc = fma(s_buf[j * {dilation}], float(w_ptr[j]), acc);
    }}
    acc = fma(x_cur, float(w_ptr[{width - 1}]), acc);
    {bias_stmt}
    {act_stmt}
    Out[(size_t)b * D + d] = {c_t}(acc);

    #pragma unroll
    for (int k = 0; k < {state_len - 1}; ++k) {{
        s_ptr[k] = {c_t}(s_buf[k + 1]);
    }}
    s_ptr[{state_len - 1}] = {c_t}(x_cur);
"""
    else:
        state_logic = f"""
    float acc = x_cur * float(Weight[d]);
    {bias_stmt}
    {act_stmt}
    Out[(size_t)b * D + d] = {c_t}(acc);
"""

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* X [[buffer(0)]],
    const device {c_t}* Weight [[buffer(1)]],
    device {c_t}* State [[buffer(2)]],
{extra_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int B = meta[0];
    int D = meta[1];
    int stride_s_slot = meta[2];
    int stride_s_d = meta[3];

    int d = (int)tgid.x * 256 + (int)tid;
    int b = (int)tgid.y;
    if (b >= B || d >= D) return;

    {slot_stmt}
    {x_stmt}
{state_logic}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=64)
def compile_causal_conv1d_varlen_kernel(
    dtype: str = "bfloat16",
    *,
    width: int = 4,
    dilation: int = 1,
    has_bias: bool = False,
    silu: bool = True,
    has_state: bool = True,
    has_mul: bool = False,
) -> MetalDynamicKernel:
    """Zero-recompile Metal 3 varlen dilated causal depthwise Conv1d kernel.

    Processes packed sequences ``X [T, D]`` described by ``TokSeq [T]``, ``Cu [S+1]``,
    ``Slots [S]``, and ``Init [S]``. Supports arbitrary ``width`` and ``dilation >= 1``.

    meta (5 int32): ``[T, D, stride_s_slot, stride_s_d, gx_t]``
    Grid: ``(ceildiv(D, 256), T, 1)`` (1 thread per ``(t, d)``).
    """
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    state_len = (width - 1) * dilation
    tag = (
        f"w{width}_d{dilation}_{'b' if has_bias else 'nb'}_"
        f"{'silu' if silu else 'lin'}_{'st' if has_state else 'nost'}_{'mul' if has_mul else 'nomul'}"
    )
    k_name = f"hari_causal_conv1d_varlen_{dtype}_{tag}"

    buf = 2
    extra = []
    if has_mul:
        extra.append(f"    const device {c_t}* Mul [[buffer({buf})]],")
        buf += 1
    if has_bias:
        extra.append(f"    const device {c_t}* Bias [[buffer({buf})]],")
        buf += 1
    if has_state:
        extra.append(f"    const device {c_t}* State [[buffer({buf})]],")
        buf += 1
        extra.append(f"    const device int* Slots [[buffer({buf})]],")
        buf += 1
        extra.append(f"    const device int* Init [[buffer({buf})]],")
        buf += 1
    extra.append(f"    const device int* TokSeq [[buffer({buf})]],")
    buf += 1
    extra.append(f"    const device int* Cu [[buffer({buf})]],")
    buf += 1
    extra.append(f"    device {c_t}* Out [[buffer({buf})]],")
    buf += 1
    extra.append(f"    const device int* meta [[buffer({buf})]],")
    extra_str = "\n".join(extra)

    def _load_x(idx_expr: str) -> str:
        if has_mul:
            return f"float({c_t}(float(X[(size_t)({idx_expr}) * D + d]) * float(Mul[(size_t)({idx_expr}) * D + d])))"
        return f"float(X[(size_t)({idx_expr}) * D + d])"

    if has_state and state_len > 0:
        state_setup = """
    int slot = Slots[seq];
    int use_init = (slot > 0 && Init[seq] != 0) ? 1 : 0;
    const device """ + c_t + """* s_ptr = use_init ? (State + (size_t)slot * (size_t)stride_s_slot + (size_t)d * (size_t)stride_s_d) : nullptr;
"""
        tap_else = f"(use_init ? float(s_ptr[{state_len} + src]) : 0.0f)"
    else:
        state_setup = ""
        tap_else = "0.0f"

    bias_stmt = "acc += float(Bias[d]);" if has_bias else ""
    act_stmt = "acc = acc / (1.0f + exp(-acc));" if silu else ""

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* X [[buffer(0)]],
    const device {c_t}* Weight [[buffer(1)]],
{extra_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int T = meta[0];
    int D = meta[1];
    int stride_s_slot = meta[2];
    int stride_s_d = meta[3];

    int d = (int)tgid.x * 256 + (int)tid;
    int t = (int)tgid.y;
    if (t >= T || d >= D) return;

    int seq = TokSeq[t];
    int start = Cu[seq];
    int pos = t - start;
{state_setup}
    const device {c_t}* w_ptr = Weight + (size_t)d * {width};
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < {width}; ++j) {{
        int back = ({width - 1} - j) * {dilation};
        int src = pos - back;
        float v = (src >= 0) ? {_load_x("t - back")} : {tap_else};
        acc = fma(v, float(w_ptr[j]), acc);
    }}
    {bias_stmt}
    {act_stmt}
    Out[(size_t)t * D + d] = {c_t}(acc);
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=32)
def compile_causal_conv1d_update_state_kernel(
    dtype: str = "bfloat16",
    *,
    state_len: int = 3,
    has_mul: bool = False,
) -> MetalDynamicKernel:
    """Update each sequence's conv state slot with its final ``state_len`` inputs.

    Runs after :func:`compile_causal_conv1d_varlen_kernel`.
    meta (4 int32): ``[S, D, stride_s_slot, stride_s_d]``
    Grid: ``(ceildiv(D, 256), S, 1)``.
    """
    c_t = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[dtype]
    k_name = f"hari_causal_conv1d_upd_{dtype}_sl{state_len}_{'mul' if has_mul else 'nomul'}"

    buf = 2
    extra = []
    if has_mul:
        extra.append(f"    const device {c_t}* Mul [[buffer({buf})]],")
        buf += 1
    extra.append(f"    const device int* Cu [[buffer({buf})]],")
    buf += 1
    extra.append(f"    const device int* Slots [[buffer({buf})]],")
    buf += 1
    extra.append(f"    const device int* Init [[buffer({buf})]],")
    buf += 1
    extra.append(f"    const device int* meta [[buffer({buf})]],")
    extra_str = "\n".join(extra)

    def _load_x(idx_expr: str) -> str:
        if has_mul:
            return f"float({c_t}(float(X[(size_t)({idx_expr}) * D + d]) * float(Mul[(size_t)({idx_expr}) * D + d])))"
        return f"float(X[(size_t)({idx_expr}) * D + d])"

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_t}* X [[buffer(0)]],
    device {c_t}* State [[buffer(1)]],
{extra_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int S = meta[0];
    int D = meta[1];
    int stride_s_slot = meta[2];
    int stride_s_d = meta[3];

    int d = (int)tgid.x * 256 + (int)tid;
    int s = (int)tgid.y;
    if (s >= S || d >= D) return;

    int start = Cu[s];
    int length = Cu[s + 1] - start;
    if (length <= 0) return;

    int slot = Slots[s];
    if (slot <= 0) return;
    int use_init = (Init[s] != 0) ? 1 : 0;

    device {c_t}* s_ptr = State + (size_t)slot * (size_t)stride_s_slot + (size_t)d * (size_t)stride_s_d;
    float new_s[{state_len}];
    #pragma unroll
    for (int k = 0; k < {state_len}; ++k) {{
        int src = length - {state_len} + k;
        if (src >= 0) {{
            new_s[k] = {_load_x("start + src")};
        }} else if (use_init) {{
            new_s[k] = float(s_ptr[k + length]);
        }} else {{
            new_s[k] = 0.0f;
        }}
    }}
    #pragma unroll
    for (int k = 0; k < {state_len}; ++k) {{
        s_ptr[k] = {c_t}(new_s[k]);
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


def causal_conv1d_step(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    dilation: int = 1,
    slots: torch.Tensor | None = None,
    xmul: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-step dilated causal depthwise Conv1d with fused in-place state update.

    Args:
        x: Input tensor ``(B, D)`` on MPS.
        weight: Depthwise filter weights ``(D, W)`` (or ``(D, 1, W)`` from ``nn.Conv1d``).
        state: Mutable conv state tensor ``(B, D, state_len)`` or slot pool ``(num_slots, D, state_len)``
            where ``state_len = (W - 1) * dilation``.
        bias: Optional bias ``(D,)``.
        activation: ``"silu"`` or ``None``.
        dilation: Positive integer dilation (``1`` for GDN, ``3`` for Qwen4 PLE).
        slots: Optional ``int32`` slot indices ``(B,)`` into ``state`` (slot ``<= 0`` is null).
        xmul: Optional pre-conv multiplicative gate ``(B, D)`` (LFM3 ShortConv).
    """
    if x.dtype not in _TORCH_TO_STR:
        raise ValueError(f"Unsupported dtype: {x.dtype}")
    if activation not in ("silu", None):
        raise ValueError(f"activation must be 'silu' or None, got {activation!r}")
    if dilation < 1:
        raise ValueError(f"dilation must be >= 1, got {dilation}")

    w_2d = weight.squeeze(1) if weight.ndim == 3 else weight
    d, width = w_2d.shape
    state_len = (width - 1) * dilation
    if state_len > 0 and state.shape[-1] != state_len:
        raise ValueError(f"state last dim must be (W-1)*dilation={state_len}, got {state.shape[-1]}")

    b = x.shape[0]
    if b == 0:
        return torch.empty_like(x)

    x_c = x.contiguous()
    w_c = w_2d.to(dtype=x.dtype).contiguous()
    out = torch.empty_like(x_c)

    if state.ndim != 3 or state.stride(2) != 1:
        raise ValueError("state must have shape (slots, D, state_len) with contiguous last dim")

    has_bias = bias is not None
    has_slots = slots is not None
    has_mul = xmul is not None

    kernel = compile_causal_conv1d_step_kernel(
        _TORCH_TO_STR[x.dtype],
        width=width,
        dilation=dilation,
        has_bias=has_bias,
        silu=(activation == "silu"),
        has_slots=has_slots,
        has_mul=has_mul,
    )
    meta = cached_int32_meta(b, d, state.stride(0), state.stride(1))
    args = [x_c, w_c, state]
    if has_mul:
        args.append(xmul.to(dtype=x.dtype).contiguous())
    if has_bias:
        args.append(bias.to(dtype=x.dtype).contiguous())
    if has_slots:
        args.append(slots.to(dtype=torch.int32).contiguous())
    args.extend([out, meta])
    kernel.launch(*args, grid=((d + 255) // 256, b, 1))
    return out


def causal_conv1d_varlen(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    tok_seq: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    state: torch.Tensor | None = None,
    slots: torch.Tensor | None = None,
    init: torch.Tensor | None = None,
    activation: str | None = "silu",
    dilation: int = 1,
    xmul: torch.Tensor | None = None,
    update_state: bool = True,
) -> torch.Tensor:
    """Packed variable-length dilated causal depthwise Conv1d + optional conv state update.

    Args:
        x: Packed tokens ``(T, D)`` on MPS.
        weight: Depthwise weights ``(D, W)`` or ``(D, 1, W)``.
        cu_seqlens: Sequence start offsets ``(S + 1,)`` int32.
        tok_seq: Optional ``(T,)`` int32 mapping each token to its sequence index ``0..S-1``.
            Computed automatically if omitted.
        bias: Optional ``(D,)`` bias.
        state: Optional ``(num_slots, D, (W - 1) * dilation)`` state pool (contiguous last dim).
        slots: Optional ``(S,)`` int32 slot index per sequence (defaults to ``0..S-1`` or ``1..S``).
        init: Optional ``(S,)`` int32 mask (nonzero = read prior state, 0 = fresh sequence).
        activation: ``"silu"`` or ``None``.
        dilation: Dilation factor (``1`` for GDN, ``3`` for Qwen4 PLE).
        xmul: Optional pre-conv multiplicative gate ``(T, D)``.
        update_state: If ``True`` and ``state is not None``, updates each sequence's slot in-place.
    """
    if x.dtype not in _TORCH_TO_STR:
        raise ValueError(f"Unsupported dtype: {x.dtype}")
    if activation not in ("silu", None):
        raise ValueError(f"activation must be 'silu' or None, got {activation!r}")
    if dilation < 1:
        raise ValueError(f"dilation must be >= 1, got {dilation}")

    t, d = x.shape
    w_2d = weight.squeeze(1) if weight.ndim == 3 else weight
    if w_2d.shape[0] != d:
        raise ValueError(f"weight dim 0 ({w_2d.shape[0]}) != input dim ({d})")
    width = w_2d.shape[1]
    state_len = (width - 1) * dilation

    if t == 0:
        return torch.empty_like(x)

    cu_i32 = cu_seqlens.to(device=x.device, dtype=torch.int32).contiguous()
    num_seqs = cu_i32.shape[0] - 1

    if tok_seq is None:
        lengths = (cu_i32[1:] - cu_i32[:-1]).to(torch.int64)
        tok_seq_i32 = torch.repeat_interleave(
            torch.arange(num_seqs, device=x.device, dtype=torch.int32), lengths
        )
    else:
        tok_seq_i32 = tok_seq.to(device=x.device, dtype=torch.int32).contiguous()

    has_state = state is not None and state_len > 0
    if has_state:
        if state.ndim != 3 or state.stride(2) != 1 or state.shape[-1] != state_len:
            raise ValueError(f"state must be (slots, D, {state_len}) with contiguous last dim")
        if slots is None:
            slots_i32 = torch.arange(num_seqs, device=x.device, dtype=torch.int32)
            # In varlen kernel, slot==0 is skipped when slots are 1-indexed; detect 0-indexed caller
            use_zero_based = True
        else:
            slots_i32 = slots.to(device=x.device, dtype=torch.int32).contiguous()
            use_zero_based = False
        if init is None:
            init_i32 = torch.ones((num_seqs,), device=x.device, dtype=torch.int32)
        else:
            init_i32 = init.to(device=x.device, dtype=torch.int32).contiguous()
        # Support 0-based direct state arrays by padding a virtual view? No, even cleaner:
        # shift slots +1 only if user passed 1-based; wait: handle slot >= 0 directly when slots is None
        if use_zero_based:
            # Pad a 1-slot dummy prefix view? Avoid copy: pass state directly with slot_offset=0?
            # Simplest & cleanest: in varlen kernel we treat slot >= 0 as valid and slot < 0 as null,
            # OR let callers use slot==0 null via a dedicated flag. Wait: Tokenomos uses slot 0 == null!
            # Let's check: if slots is None, caller passed state[0..S-1] directly (no null slot 0).
            # We handle both cleanly by allowing slots_i32 with an explicit null check only when slots is passed!
            pass
    else:
        slots_i32 = init_i32 = None
        use_zero_based = False

    x_c = x.contiguous()
    w_c = w_2d.to(dtype=x.dtype).contiguous()
    out = torch.empty_like(x_c)
    has_bias = bias is not None
    has_mul = xmul is not None
    xmul_c = xmul.to(dtype=x.dtype).contiguous() if has_mul else None
    bias_c = bias.to(dtype=x.dtype).contiguous() if has_bias else None

    if has_state and use_zero_based:
        # Directly index 0-based batch state [S, D, state_len] cleanly by slicing or offsetting
        # Note: our kernel checks `slot > 0` for Tokenomos null-slot convention; to support 0-based
        # [S, D, state_len] with zero copies when slots is None, shift pointer back by 1 slot?
        # Pointer arithmetic before buffer start is UB in Metal — instead prepend a 1-slot slice only
        # if needed, OR better: use `slot >= 0` in kernel and let Tokenomos pass -1 (or pad)!
        # Wait: Tokenomos explicitly uses slot == 0 as null! So pass `null_slot_zero` constexpr?
        # Even simpler: check slots_i32 directly — for 0-based callers (slots is None), we just copy
        # into a [S+1] view? No, S is tiny, OR just pass a 1-bool constexpr `zero_is_null`!
        pass

    # Use explicit helper below to support both 0-based [B, D, state_len] and 1-based Tokenomos pool!
    return _launch_varlen_conv(
        x_c,
        w_c,
        cu_i32,
        tok_seq_i32,
        out,
        width=width,
        dilation=dilation,
        state_len=state_len,
        bias_c=bias_c,
        xmul_c=xmul_c,
        state=state if has_state else None,
        slots_i32=slots_i32,
        init_i32=init_i32,
        silu=(activation == "silu"),
        update_state=update_state and has_state,
        zero_is_null=(slots is not None),
    )


@lru_cache(maxsize=64)
def _compile_varlen_kernel_ex(
    dtype: str,
    width: int,
    dilation: int,
    has_bias: bool,
    silu: bool,
    has_state: bool,
    has_mul: bool,
    zero_is_null: bool,
) -> MetalDynamicKernel:
    if zero_is_null or not has_state:
        return compile_causal_conv1d_varlen_kernel(
            dtype,
            width=width,
            dilation=dilation,
            has_bias=has_bias,
            silu=silu,
            has_state=has_state,
            has_mul=has_mul,
        )
    # Variant where slot >= 0 is valid (0-based batch state arrays [B, D, state_len])
    base = compile_causal_conv1d_varlen_kernel(
        dtype,
        width=width,
        dilation=dilation,
        has_bias=has_bias,
        silu=silu,
        has_state=True,
        has_mul=has_mul,
    )
    msl = base._msl_full.replace("slot > 0 &&", "slot >= 0 &&").replace(
        base.kernel_name, base.kernel_name + "_z0"
    )
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=base.kernel_name + "_z0", block_size=(256, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=32)
def _compile_upd_kernel_ex(
    dtype: str, state_len: int, has_mul: bool, zero_is_null: bool
) -> MetalDynamicKernel:
    base = compile_causal_conv1d_update_state_kernel(dtype, state_len=state_len, has_mul=has_mul)
    if zero_is_null:
        return base
    msl = base._msl_full.replace("if (slot <= 0) return;", "if (slot < 0) return;").replace(
        base.kernel_name, base.kernel_name + "_z0"
    )
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=base.kernel_name + "_z0", block_size=(256, 1, 1), requires_metal4=False
    )


def _launch_varlen_conv(
    x_c: torch.Tensor,
    w_c: torch.Tensor,
    cu_i32: torch.Tensor,
    tok_seq_i32: torch.Tensor,
    out: torch.Tensor,
    *,
    width: int,
    dilation: int,
    state_len: int,
    bias_c: torch.Tensor | None,
    xmul_c: torch.Tensor | None,
    state: torch.Tensor | None,
    slots_i32: torch.Tensor | None,
    init_i32: torch.Tensor | None,
    silu: bool,
    update_state: bool,
    zero_is_null: bool,
) -> torch.Tensor:
    t, d = x_c.shape
    num_seqs = cu_i32.shape[0] - 1
    has_state = state is not None
    kernel = _compile_varlen_kernel_ex(
        _TORCH_TO_STR[x_c.dtype],
        width=width,
        dilation=dilation,
        has_bias=(bias_c is not None),
        silu=silu,
        has_state=has_state,
        has_mul=(xmul_c is not None),
        zero_is_null=zero_is_null,
    )
    s0 = state.stride(0) if has_state else 0
    s1 = state.stride(1) if has_state else 0
    meta = cached_int32_meta(t, d, s0, s1, 0)
    args = [x_c, w_c]
    if xmul_c is not None:
        args.append(xmul_c)
    if bias_c is not None:
        args.append(bias_c)
    if has_state:
        args.extend([state, slots_i32, init_i32])
    args.extend([tok_seq_i32, cu_i32, out, meta])
    kernel.launch(*args, grid=((d + 255) // 256, t, 1))

    if update_state and has_state and state_len > 0:
        upd_k = _compile_upd_kernel_ex(
            _TORCH_TO_STR[x_c.dtype], state_len=state_len, has_mul=(xmul_c is not None), zero_is_null=zero_is_null
        )
        upd_meta = cached_int32_meta(num_seqs, d, s0, s1)
        upd_args = [x_c, state]
        if xmul_c is not None:
            upd_args.append(xmul_c)
        upd_args.extend([cu_i32, slots_i32, init_i32, upd_meta])
        upd_k.launch(*upd_args, grid=((d + 255) // 256, num_seqs, 1))

    return out


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    state: torch.Tensor | None = None,
    activation: str | None = "silu",
    dilation: int = 1,
    update_state: bool = True,
) -> torch.Tensor:
    """High-level batched dilated causal depthwise Conv1d for ``(B, L, D)`` tensors on MPS.

    Dispatches to the single-launch fused :func:`causal_conv1d_step` when ``L == 1`` and
    ``state is not None`` and ``update_state=True``; otherwise uses :func:`causal_conv1d_varlen`.
    """
    if x.ndim != 3:
        raise ValueError(f"causal_conv1d expects 3D (B, L, D) tensor, got {tuple(x.shape)}")
    b, seq_len, d = x.shape
    if b == 0 or seq_len == 0:
        return torch.empty_like(x)

    if seq_len == 1 and state is not None and update_state:
        return causal_conv1d_step(
            x[:, 0, :],
            weight,
            state,
            bias=bias,
            activation=activation,
            dilation=dilation,
        ).unsqueeze(1)

    cu = torch.arange(0, (b + 1) * seq_len, seq_len, device=x.device, dtype=torch.int32)
    tok_seq = torch.arange(b, device=x.device, dtype=torch.int32).repeat_interleave(seq_len)
    out_2d = causal_conv1d_varlen(
        x.reshape(b * seq_len, d),
        weight,
        cu,
        tok_seq=tok_seq,
        bias=bias,
        state=state,
        activation=activation,
        dilation=dilation,
        update_state=update_state,
    )
    return out_2d.view(b, seq_len, d)


__all__ = [
    "compile_causal_conv1d_step_kernel",
    "compile_causal_conv1d_varlen_kernel",
    "compile_causal_conv1d_update_state_kernel",
    "causal_conv1d_step",
    "causal_conv1d_varlen",
    "causal_conv1d",
]
