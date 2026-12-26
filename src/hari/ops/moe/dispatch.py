"""Unified high-level MoE FFN dispatcher choosing between Metal 3 Decode GEMV and Metal 4 MPP Prefill."""

import torch

from hari.runtime import has_metal4_support, has_mpp_int4_support

from .decode import moe_ffn_decode
from .prefill import moe_ffn_prefill


def _can_use_prefill_mpp(
    x: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    quant: str,
    gate_up_scales: torch.Tensor | None,
    down_scales: torch.Tensor | None,
    group_size: int | None,
) -> bool:
    if x.dtype not in (torch.float16, torch.bfloat16):
        return False
    num_experts = gate_up_weight.shape[0]
    if num_experts > 1024:
        return False
    if quant in ("w4a16", "w4a8"):
        if not has_mpp_int4_support():
            return False
    elif not has_metal4_support():
        return False

    t, h = x.shape
    inter_dim = gate_up_weight.shape[1] // 2
    if quant != "none":
        if gate_up_scales is None or down_scales is None:
            return False
        ng_gu = gate_up_scales.shape[-1] if gate_up_scales.ndim == 3 else 1
        ng_dn = down_scales.shape[-1] if down_scales.ndim == 3 else 1
        gs_gu = None if ng_gu == 1 else (h // ng_gu if group_size is None else group_size)
        gs_dn = None if ng_dn == 1 else (inter_dim // ng_dn if group_size is None else group_size)
        if gs_gu is not None and (gs_gu < 32 or gs_gu % 32 != 0):
            return False
        if gs_dn is not None and (gs_dn < 32 or gs_dn % 32 != 0):
            return False
    return True


def moe_ffn(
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
    backend: str = "auto",
) -> torch.Tensor:
    """Fused Sparse MoE SwiGLU FFN on Apple Silicon (BF16 / FP16 / W8A16 / W4A16 / W4A8).

    Args:
        x: Input activations of shape ``(..., H)`` on MPS.
        gate_up_weight: Expert fused gate+up weights of shape ``(E, 2 * I, H)`` (or ``(E, 2 * I, H // 2)``
            packed ``uint8`` for ``w4a16`` / ``w4a8``).
        down_weight: Expert down weights of shape ``(E, H, I)`` (or ``(E, H, I // 2)`` packed ``uint8``).
        topk_weights: Routing weights of shape ``(..., top_k)``.
        topk_ids: Selected expert indices of shape ``(..., top_k)`` (``int32`` or ``int64``).
        gate_up_scales: Optional float32 weight scales ``(E, 2 * I, n_groups)`` or ``(E, 2 * I)``.
        gate_up_zeros: Optional float32 zero points for asymmetric ``w4a16``.
        down_scales: Optional float32 weight scales ``(E, H, n_groups)`` or ``(E, H)``.
        down_zeros: Optional float32 zero points for asymmetric ``w4a16``.
        quant: ``"none"`` (BF16/FP16), ``"w8a16"``, ``"w4a16"``, or ``"w4a8"``.
        group_size: Optional explicit quantization group size (inferred from scale shape if ``None``).
        shared_output: Optional shared expert output of shape ``(..., H)`` fused into final combine.
        shared_gate: Optional shared expert scalar gate logits ``(..., 1)`` or ``(...)`` applied via
            ``sigmoid(shared_gate) * shared_output`` (Qwen4 / DeepSeek style).
        out_dtype: Output dtype (defaults to ``x.dtype``).
        backend: ``"auto"`` (heuristic crossover on ``avg_tokens_per_expert``), ``"decode"``
            (Metal 3 indirect GEMV), or ``"prefill"`` (Metal 4 MPP grouped GEMM).

    Returns:
        Output tensor of shape ``(..., H)`` in ``out_dtype``.
    """
    if x.ndim < 2:
        raise ValueError(f"x must be at least 2D (..., H), got {tuple(x.shape)}")
    lead_shape = x.shape[:-1]
    h = x.shape[-1]
    t = x.numel() // h
    k_top = topk_ids.shape[-1]
    num_experts = gate_up_weight.shape[0]

    x_2d = x.reshape(t, h)
    tw_2d = topk_weights.reshape(t, k_top)
    ids_2d = topk_ids.reshape(t, k_top)
    sh_2d = shared_output.reshape(t, h) if shared_output is not None else None
    sg_1d = shared_gate.reshape(t) if shared_gate is not None else None

    if backend not in ("auto", "decode", "prefill"):
        raise ValueError(f"backend must be 'auto', 'decode', or 'prefill', got {backend!r}")

    use_prefill = False
    if backend == "prefill":
        use_prefill = True
    elif backend == "auto":
        # Prefer Metal 4 MPP grouped GEMM once average tokens per expert amortizes tile padding.
        avg_per_expert = (t * k_top) / max(num_experts, 1)
        threshold = 2.0 if quant in ("none", "w4a8") else 3.0
        if t >= 16 and avg_per_expert >= threshold:
            use_prefill = _can_use_prefill_mpp(
                x_2d,
                gate_up_weight,
                down_weight,
                ids_2d,
                quant,
                gate_up_scales,
                down_scales,
                group_size,
            )

    if use_prefill:
        out = moe_ffn_prefill(
            x_2d,
            gate_up_weight,
            down_weight,
            tw_2d,
            ids_2d,
            gate_up_scales=gate_up_scales,
            gate_up_zeros=gate_up_zeros,
            down_scales=down_scales,
            down_zeros=down_zeros,
            quant=quant,
            group_size=group_size,
            shared_output=sh_2d,
            shared_gate=sg_1d,
            out_dtype=out_dtype,
        )
    else:
        out = moe_ffn_decode(
            x_2d,
            gate_up_weight,
            down_weight,
            tw_2d,
            ids_2d,
            gate_up_scales=gate_up_scales,
            gate_up_zeros=gate_up_zeros,
            down_scales=down_scales,
            down_zeros=down_zeros,
            quant=quant,
            group_size=group_size,
            shared_output=sh_2d,
            shared_gate=sg_1d,
            out_dtype=out_dtype,
        )

    return out.view(*lead_shape, h)


__all__ = [
    "moe_ffn",
]
