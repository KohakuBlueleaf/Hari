"""Correctness and zero-recompile tests for Metal 4 FlashAttention.

Covers Dense, Causal, Block-Causal, Sliding Window Attention (SWA + Sink Tokens),
and Varlen / Document Packing across FP16 and BF16 on Engine A and Engine B.
"""

from __future__ import annotations

import math

import pytest
import torch

from hari.runtime import get_system_info
from hari.bench import verify_close
from hari.ops.attention import (
    _normalize_window_size,
    compile_attention_kernel,
    compile_dense_attention_kernel,
    dense_flash_attention,
    flash_attention,
    flash_attention_varlen,
)


def _ref_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    block_causal_size: int | None = None,
    causal_align: str = "bottom_right",
    window_size: tuple[int, int] | int | None = None,
    sink_tokens: int = 0,
) -> torch.Tensor:
    """Reference FP32 attention supporting Dense, Causal, Block-Causal, SWA + Sink, GQA & MLA."""
    b, hq, lq, dk = q.shape
    _, hkv, lk, dv = v.shape
    if lk == 0:
        return torch.zeros((b, hq, lq, dv), device=q.device, dtype=q.dtype)
    if scale is None:
        scale = 1.0 / math.sqrt(dk)
    qf = q.float()
    kf = k.float()
    vf = v.float()
    if hq != hkv:
        rep = hq // hkv
        kf = kf.repeat_interleave(rep, dim=1)
        vf = vf.repeat_interleave(rep, dim=1)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale

    is_causal_or_blk = (block_causal_size is not None) or is_causal
    wl, wr = _normalize_window_size(window_size, is_causal_or_block=is_causal_or_blk)
    has_window = (wl >= 0 or wr >= 0)

    if is_causal_or_blk or has_window:
        offset = (lk - lq) if causal_align == "bottom_right" else 0
        q_pos = torch.arange(lq, device=q.device).unsqueeze(1) + offset
        k_pos = torch.arange(lk, device=q.device).unsqueeze(0)

        # Upper bound
        allowed_upper = torch.ones((lq, lk), device=q.device, dtype=torch.bool)
        if block_causal_size is not None and block_causal_size > 1:
            bs = block_causal_size
            allowed_upper &= (q_pos >= 0) & ((k_pos // bs) <= (q_pos // bs))
        elif is_causal_or_blk:
            allowed_upper &= (q_pos >= 0) & (k_pos <= q_pos)
        if wr >= 0:
            allowed_upper &= (q_pos + wr >= 0) & (k_pos <= q_pos + wr)

        # Lower bound (window_left) with optional sink_tokens exemption
        if wl >= 0:
            in_window = k_pos >= (q_pos - wl)
            in_sink = (k_pos < sink_tokens) if sink_tokens > 0 else torch.zeros_like(in_window)
            allowed = allowed_upper & (in_window | in_sink)
        else:
            allowed = allowed_upper

        scores = scores.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
    else:
        probs = torch.softmax(scores, dim=-1)

    return torch.matmul(probs, vf).to(q.dtype)


def _ref_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: list[int],
    cu_seqlens_k: list[int],
    *,
    head_first: bool = False,
    **kwargs,
) -> torch.Tensor:
    """Reference per-document FP32 Varlen attention."""
    if head_first:
        q_th = q.transpose(0, 1)
        k_th = k.transpose(0, 1)
        v_th = v.transpose(0, 1)
    else:
        q_th, k_th, v_th = q, k, v

    outs = []
    for d in range(len(cu_seqlens_q) - 1):
        qs, qe = cu_seqlens_q[d], cu_seqlens_q[d + 1]
        ks, ke = cu_seqlens_k[d], cu_seqlens_k[d + 1]
        if qs == qe:
            continue
        qd = q_th[qs:qe].transpose(0, 1).unsqueeze(0)  # (1, Hq, lq_d, DK)
        kd = k_th[ks:ke].transpose(0, 1).unsqueeze(0)
        vd = v_th[ks:ke].transpose(0, 1).unsqueeze(0)
        od = _ref_attention(qd, kd, vd, **kwargs).squeeze(0).transpose(0, 1)  # (lq_d, Hq, DV)
        outs.append(od)
    if not outs:
        hq, dv = q_th.shape[1], v_th.shape[2]
        res = torch.empty((0, hq, dv), device=q.device, dtype=q.dtype)
    else:
        res = torch.cat(outs, dim=0)
    return res.transpose(0, 1).contiguous() if head_first else res.contiguous()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "B,Hq,Hkv,Lq,Lk,DK,DV",
    [
        (1, 4, 4, 128, 128, 64, 64),
        (2, 8, 8, 256, 256, 128, 128),
        (1, 4, 4, 128, 128, 96, 96),
        (1, 4, 4, 128, 128, 256, 256),
        (2, 16, 4, 256, 256, 64, 64),
        (1, 16, 4, 256, 512, 128, 128),
        (2, 8, 8, 256, 77, 64, 64),
        (1, 4, 4, 130, 200, 128, 128),
        (1, 8, 8, 128, 128, 192, 128),
        (1, 4, 4, 128, 256, 576, 512),
        (1, 8, 2, 130, 195, 192, 128),
    ],
)
def test_dense_flash_attention_correctness(
    mps_device, dtype: torch.dtype, B: int, Hq: int, Hkv: int, Lq: int, Lk: int, DK: int, DV: int
):
    if not get_system_info().metal4_available:
        pytest.skip("Metal 4 is not available on this machine")

    torch.manual_seed(42)
    q = torch.randn(B, Hq, Lq, DK, device=mps_device, dtype=dtype)
    k = torch.randn(B, Hkv, Lk, DK, device=mps_device, dtype=dtype)
    v = torch.randn(B, Hkv, Lk, DV, device=mps_device, dtype=dtype)

    out = dense_flash_attention(q, k, v)
    torch.mps.synchronize()

    ref = _ref_attention(q, k, v)
    tol = 1e-2 if dtype == torch.float16 else 3e-2
    res = verify_close(out, ref, rtol=tol, atol=tol)
    assert res.passed, f"dense ({dtype}) mismatch for {(B, Hq, Hkv, Lq, Lk, DK, DV)}: {res}"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "B,Hq,Hkv,Lq,Lk,DK,DV,align",
    [
        (1, 4, 4, 256, 256, 64, 64, "bottom_right"),
        (2, 8, 2, 256, 256, 128, 128, "bottom_right"),
        (1, 4, 4, 192, 192, 96, 96, "bottom_right"),
        (1, 4, 4, 192, 192, 256, 256, "bottom_right"),
        (1, 8, 2, 256, 256, 192, 128, "bottom_right"),
        (1, 4, 4, 128, 128, 576, 512, "bottom_right"),
        (1, 8, 2, 128, 512, 64, 64, "bottom_right"),
        (1, 8, 2, 128, 512, 128, 128, "bottom_right"),
        (1, 4, 4, 75, 200, 128, 128, "bottom_right"),
        (1, 8, 2, 128, 256, 64, 64, "top_left"),
        (1, 8, 2, 130, 200, 128, 128, "top_left"),
        (1, 4, 4, 200, 128, 64, 64, "bottom_right"),
        (1, 4, 4, 200, 128, 128, 128, "bottom_right"),
    ],
)
def test_causal_flash_attention_correctness(
    mps_device,
    dtype: torch.dtype,
    B: int,
    Hq: int,
    Hkv: int,
    Lq: int,
    Lk: int,
    DK: int,
    DV: int,
    align: str,
):
    if not get_system_info().metal4_available:
        pytest.skip("Metal 4 is not available on this machine")

    torch.manual_seed(123)
    q = torch.randn(B, Hq, Lq, DK, device=mps_device, dtype=dtype)
    k = torch.randn(B, Hkv, Lk, DK, device=mps_device, dtype=dtype)
    v = torch.randn(B, Hkv, Lk, DV, device=mps_device, dtype=dtype)

    out = flash_attention(q, k, v, is_causal=True, causal_align=align)
    torch.mps.synchronize()
    assert not torch.isnan(out).any(), "Causal attention produced NaN"

    ref = _ref_attention(q, k, v, is_causal=True, causal_align=align)
    tol = 1e-2 if dtype == torch.float16 else 3e-2
    res = verify_close(out, ref, rtol=tol, atol=tol)
    assert res.passed, f"causal ({dtype}, {align}) mismatch for {(B, Hq, Hkv, Lq, Lk, DK, DV)}: {res}"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "B,Hq,Hkv,Lq,Lk,DK,DV,blk,align",
    [
        (1, 8, 2, 256, 256, 128, 128, 64, "bottom_right"),
        (1, 8, 2, 256, 256, 128, 128, 128, "bottom_right"),
        (1, 8, 2, 128, 512, 128, 128, 64, "bottom_right"),
        (1, 8, 2, 256, 256, 192, 128, 64, "bottom_right"),
        (1, 4, 4, 256, 256, 64, 64, 16, "bottom_right"),
        (1, 4, 4, 256, 256, 64, 64, 48, "bottom_right"),
        (1, 4, 4, 256, 256, 64, 64, 64, "bottom_right"),
        (1, 4, 4, 256, 256, 128, 128, 16, "bottom_right"),
        (1, 4, 4, 256, 256, 128, 128, 32, "bottom_right"),
        (1, 4, 4, 200, 200, 128, 128, 48, "bottom_right"),
        (1, 4, 4, 130, 200, 128, 128, 32, "bottom_right"),
        (1, 4, 4, 130, 200, 128, 128, 64, "top_left"),
        (1, 4, 4, 200, 128, 128, 128, 32, "bottom_right"),
    ],
)
def test_block_causal_flash_attention_correctness(
    mps_device,
    dtype: torch.dtype,
    B: int,
    Hq: int,
    Hkv: int,
    Lq: int,
    Lk: int,
    DK: int,
    DV: int,
    blk: int,
    align: str,
):
    if not get_system_info().metal4_available:
        pytest.skip("Metal 4 is not available on this machine")

    torch.manual_seed(77)
    q = torch.randn(B, Hq, Lq, DK, device=mps_device, dtype=dtype)
    k = torch.randn(B, Hkv, Lk, DK, device=mps_device, dtype=dtype)
    v = torch.randn(B, Hkv, Lk, DV, device=mps_device, dtype=dtype)

    out = flash_attention(q, k, v, block_causal_size=blk, causal_align=align)
    torch.mps.synchronize()
    assert not torch.isnan(out).any(), "Block-causal attention produced NaN"

    ref = _ref_attention(q, k, v, block_causal_size=blk, causal_align=align)
    tol = 1e-2 if dtype == torch.float16 else 3e-2
    res = verify_close(out, ref, rtol=tol, atol=tol)
    assert res.passed, f"block_causal(B={blk}, {dtype}, {align}) mismatch for {(B, Hq, Hkv, Lq, Lk, DK, DV)}: {res}"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "B,Hq,Hkv,Lq,Lk,DK,DV,is_causal,blk,win,sink,align",
    [
        # Pure Causal SWA across small (<64), exact (64), and multi-block (128, 256) windows
        (1, 4, 4, 512, 512, 64, 64, True, None, 32, 0, "bottom_right"),
        (1, 8, 2, 512, 512, 128, 128, True, None, 32, 0, "bottom_right"),
        (1, 8, 2, 512, 512, 128, 128, True, None, 128, 0, "bottom_right"),
        (1, 4, 4, 256, 256, 96, 96, True, None, 64, 0, "bottom_right"),
        # Causal SWA + Sink Tokens (StreamingLLM: dead middle gap between sink and window!)
        (1, 4, 4, 512, 512, 64, 64, True, None, 128, 4, "bottom_right"),
        (1, 8, 2, 512, 512, 128, 128, True, None, 128, 4, "bottom_right"),
        (1, 8, 2, 512, 512, 128, 128, True, None, 96, 16, "bottom_right"),
        (1, 8, 2, 512, 512, 128, 128, True, None, 128, 64, "bottom_right"),
        (1, 4, 4, 512, 512, 192, 128, True, None, 128, 4, "bottom_right"),
        # Block-Causal + SWA + Sink
        (1, 4, 4, 512, 512, 128, 128, False, 64, 128, 4, "bottom_right"),
        # Bidirectional (Dense) symmetric & asymmetric SWA
        (1, 4, 4, 256, 256, 64, 64, False, None, (48, 48), 0, "bottom_right"),
        (1, 4, 4, 300, 300, 128, 128, False, None, (40, 80), 0, "bottom_right"),
        # Chunked prefill (Lq < Lk) + Causal SWA + Sink
        (1, 8, 2, 128, 512, 128, 128, True, None, 128, 4, "bottom_right"),
        (1, 4, 4, 130, 200, 64, 64, True, None, 64, 4, "top_left"),
    ],
)
def test_swa_and_sink_flash_attention_correctness(
    mps_device,
    dtype: torch.dtype,
    B: int,
    Hq: int,
    Hkv: int,
    Lq: int,
    Lk: int,
    DK: int,
    DV: int,
    is_causal: bool,
    blk: int | None,
    win: tuple[int, int] | int,
    sink: int,
    align: str,
):
    if not get_system_info().metal4_available:
        pytest.skip("Metal 4 is not available on this machine")

    torch.manual_seed(99)
    q = torch.randn(B, Hq, Lq, DK, device=mps_device, dtype=dtype)
    k = torch.randn(B, Hkv, Lk, DK, device=mps_device, dtype=dtype)
    v = torch.randn(B, Hkv, Lk, DV, device=mps_device, dtype=dtype)
    # Amplify sink tokens slightly to catch any missing or duplicated sink contributions
    if sink > 0:
        v[:, :, :sink, :] *= 2.0

    out = flash_attention(
        q, k, v,
        is_causal=is_causal,
        block_causal_size=blk,
        causal_align=align,
        window_size=win,
        sink_tokens=sink,
    )
    torch.mps.synchronize()
    assert not torch.isnan(out).any(), "SWA/Sink attention produced NaN"

    ref = _ref_attention(
        q, k, v,
        is_causal=is_causal,
        block_causal_size=blk,
        causal_align=align,
        window_size=win,
        sink_tokens=sink,
    )
    tol = 1e-2 if dtype == torch.float16 else 3e-2
    res = verify_close(out, ref, rtol=tol, atol=tol)
    assert res.passed, f"SWA(win={win}, sink={sink}, {dtype}) mismatch for {(B, Hq, Hkv, Lq, Lk, DK, DV)}: {res}"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "Hq,Hkv,DK,DV,cu_q,cu_k,is_causal,blk,win,sink,head_first",
    [
        # Mixed short/medium/long docs across Engine A (D=64, D=96) and Engine B (D=128, MLA 192/128)
        (8, 2, 64, 64, [0, 17, 81, 211, 400], [0, 17, 81, 211, 400], False, None, None, 0, False),
        (8, 2, 128, 128, [0, 17, 81, 211, 400], [0, 17, 81, 211, 400], False, None, None, 0, False),
        (4, 4, 96, 96, [0, 13, 95, 220], [0, 13, 95, 220], True, None, None, 0, False),
        # Varlen Causal (incl. 1-token doc and >64 docs)
        (8, 2, 64, 64, [0, 1, 65, 200, 456], [0, 1, 65, 200, 456], True, None, None, 0, False),
        (8, 2, 128, 128, [0, 1, 65, 200, 456], [0, 1, 65, 200, 456], True, None, None, 0, False),
        # Varlen Block-Causal & SWA + Sink
        (8, 2, 128, 128, [0, 50, 210, 500], [0, 50, 210, 500], False, 32, None, 0, False),
        (8, 2, 128, 128, [0, 30, 286, 600], [0, 30, 286, 600], True, None, 96, 4, False),
        (4, 4, 64, 64, [0, 30, 286, 600], [0, 30, 286, 600], True, None, 96, 4, True),
        # Varlen Chunked Prefill (cu_q != cu_k) + empty doc (lq=0) + zero-kv doc (lk=0 -> 0.0, no NaN)
        (8, 2, 128, 128, [0, 32, 32, 48, 176], [0, 128, 140, 140, 400], True, None, None, 0, False),
        # Varlen MLA (asymmetric D_K != D_V) with head_first=True
        (8, 2, 192, 128, [0, 25, 160, 350], [0, 25, 160, 350], True, None, 128, 4, True),
    ],
)
def test_varlen_document_packing_correctness(
    mps_device,
    dtype: torch.dtype,
    Hq: int,
    Hkv: int,
    DK: int,
    DV: int,
    cu_q: list[int],
    cu_k: list[int],
    is_causal: bool,
    blk: int | None,
    win: int | None,
    sink: int,
    head_first: bool,
):
    if not get_system_info().metal4_available:
        pytest.skip("Metal 4 is not available on this machine")

    torch.manual_seed(2026)
    total_q, total_k = cu_q[-1], cu_k[-1]
    if head_first:
        q = torch.randn(Hq, total_q, DK, device=mps_device, dtype=dtype) * 0.5
        k = torch.randn(Hkv, total_k, DK, device=mps_device, dtype=dtype) * 0.5
        v = torch.randn(Hkv, total_k, DV, device=mps_device, dtype=dtype) * 0.5
    else:
        q = torch.randn(total_q, Hq, DK, device=mps_device, dtype=dtype) * 0.5
        k = torch.randn(total_k, Hkv, DK, device=mps_device, dtype=dtype) * 0.5
        v = torch.randn(total_k, Hkv, DV, device=mps_device, dtype=dtype) * 0.5

    # Amplify alternating documents by 8x so ANY cross-document leakage immediately fails verification!
    for d in range(len(cu_k) - 1):
        if d % 2 == 1 and cu_k[d + 1] > cu_k[d]:
            if head_first:
                v[:, cu_k[d]:cu_k[d + 1], :] *= 8.0
            else:
                v[cu_k[d]:cu_k[d + 1], :, :] *= 8.0

    out = flash_attention_varlen(
        q, k, v, cu_q, cu_k,
        is_causal=is_causal,
        block_causal_size=blk,
        window_size=win,
        sink_tokens=sink,
        head_first=head_first,
    )
    torch.mps.synchronize()
    assert not torch.isnan(out).any(), "Varlen attention produced NaN"

    ref = _ref_varlen_attention(
        q, k, v, cu_q, cu_k,
        head_first=head_first,
        is_causal=is_causal,
        block_causal_size=blk,
        window_size=win,
        sink_tokens=sink,
    )
    tol = 2e-2 if dtype == torch.float16 else 8e-2
    res = verify_close(out, ref, rtol=tol, atol=tol)
    assert res.passed, f"varlen ({dtype}, D={DK}/{DV}, cu_q={cu_q}) mismatch: {res}"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_dense_flash_attention_zero_recompile_across_shapes(mps_device, dtype: torch.dtype):
    if not get_system_info().metal4_available:
        pytest.skip("Metal 4 is not available on this machine")

    compile_dense_attention_kernel.cache_clear()
    dtype_name = "float16" if dtype == torch.float16 else "bfloat16"
    tol = 2e-2 if dtype == torch.float16 else 4e-2

    # Engine A (D=64): SINGLE shader handles Dense, Causal, Block-Causal, SWA+Sink, AND Varlen!
    runs_d64 = [
        (1, 4, 4, 64, 64, False, None, None, 0),
        (2, 8, 8, 256, 77, False, None, None, 0),
        (1, 16, 4, 300, 512, True, None, 128, 4),
        (3, 6, 2, 129, 193, False, 32, None, 0),
    ]
    for B, Hq, Hkv, Lq, Lk, causal, blk, win, sink in runs_d64:
        q = torch.randn(B, Hq, Lq, 64, device=mps_device, dtype=dtype) * 0.5
        k = torch.randn(B, Hkv, Lk, 64, device=mps_device, dtype=dtype) * 0.5
        v = torch.randn(B, Hkv, Lk, 64, device=mps_device, dtype=dtype) * 0.5
        out = flash_attention(q, k, v, is_causal=causal, block_causal_size=blk, window_size=win, sink_tokens=sink)
        torch.mps.synchronize()
        ref = _ref_attention(q, k, v, is_causal=causal, block_causal_size=blk, window_size=win, sink_tokens=sink)
        res = verify_close(out, ref, rtol=tol, atol=tol)
        assert res.passed, f"D=64 ({dtype_name}) batched run failed: {res}"

    # Also run Varlen D=64 on the EXACT same compiled shader (0 extra compiles!)
    qv = torch.randn(200, 4, 64, device=mps_device, dtype=dtype) * 0.5
    kv = torch.randn(200, 4, 64, device=mps_device, dtype=dtype) * 0.5
    vv = torch.randn(200, 4, 64, device=mps_device, dtype=dtype) * 0.5
    ov = flash_attention_varlen(qv, kv, vv, [0, 70, 200], [0, 70, 200], is_causal=True, window_size=64, sink_tokens=4)
    torch.mps.synchronize()
    assert verify_close(ov, _ref_varlen_attention(qv, kv, vv, [0, 70, 200], [0, 70, 200], is_causal=True, window_size=64, sink_tokens=4), rtol=tol, atol=tol).passed

    info = compile_dense_attention_kernel.cache_info()
    assert info.misses == 1, f"Expected exactly 1 shader compile for D=64 across ALL modes + Varlen, got {info}"
    assert info.hits == len(runs_d64)

    runner64, _ = compile_attention_kernel(64, 64, dtype=dtype_name, metal4=True, has_tail=False)
    msl64 = runner64.get_kernel_source()
    assert "mpp::tensor_ops::matmul2d" in msl64
    assert "simd_shuffle_xor" in msl64

    # Engine B (D=128): at most 2 shaders total ("clean" + "masked") across Dense, Causal, Block-Causal, SWA+Sink, AND Varlen!
    compile_dense_attention_kernel.cache_clear()
    runs_d128 = [
        (1, 4, 4, 128, 128, False, None, None, 0),  # clean (miss 1)
        (2, 8, 2, 256, 512, False, 64, None, 0),    # clean (hit)
        (2, 8, 2, 256, 256, True, None, None, 0),   # masked (miss 2)
        (1, 8, 2, 256, 256, True, None, 96, 4),     # masked (hit)
        (1, 8, 2, 130, 200, False, 48, None, 0),    # masked (hit)
    ]
    for B, Hq, Hkv, Lq, Lk, causal, blk, win, sink in runs_d128:
        q = torch.randn(B, Hq, Lq, 128, device=mps_device, dtype=dtype) * 0.5
        k = torch.randn(B, Hkv, Lk, 128, device=mps_device, dtype=dtype) * 0.5
        v = torch.randn(B, Hkv, Lk, 128, device=mps_device, dtype=dtype) * 0.5
        out = flash_attention(q, k, v, is_causal=causal, block_causal_size=blk, window_size=win, sink_tokens=sink)
        torch.mps.synchronize()
        ref = _ref_attention(q, k, v, is_causal=causal, block_causal_size=blk, window_size=win, sink_tokens=sink)
        res = verify_close(out, ref, rtol=tol, atol=tol)
        assert res.passed, f"D=128 ({dtype_name}) batched run failed: {res}"

    qv128 = torch.randn(300, 8, 128, device=mps_device, dtype=dtype) * 0.5
    kv128 = torch.randn(300, 2, 128, device=mps_device, dtype=dtype) * 0.5
    vv128 = torch.randn(300, 2, 128, device=mps_device, dtype=dtype) * 0.5
    ov128 = flash_attention_varlen(qv128, kv128, vv128, [0, 100, 300], [0, 100, 300], is_causal=True, window_size=96, sink_tokens=4)
    torch.mps.synchronize()
    assert verify_close(ov128, _ref_varlen_attention(qv128, kv128, vv128, [0, 100, 300], [0, 100, 300], is_causal=True, window_size=96, sink_tokens=4), rtol=tol, atol=tol).passed

    info128 = compile_dense_attention_kernel.cache_info()
    # Engine B compiles at most 3 shaders across Dense, Causal, Block-Causal, SWA+Sink, and Varlen
    # (clean + fast causal + swa/varlen), with zero recompiles across changing shapes.
    assert info128.misses == 3, f"Expected 3 shaders (clean + causal + swa/varlen) for D=128 + Varlen, got {info128}"
    assert info128.hits == len(runs_d128) - 2

    runner128, _ = compile_attention_kernel(128, 128, dtype=dtype_name, metal4=True, has_tail=False)
    msl128 = runner128.get_kernel_source()
    assert "reduce_rows" in msl128
    assert "execution_simdgroups<" in msl128
