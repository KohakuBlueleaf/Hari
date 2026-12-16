"""Correctness and zero-recompile tests for P1 normalization, AdaLN, residual & GroupNorm3D."""

import pytest
import torch
import torch.nn.functional as F

import hari
from hari.bench import verify_close
from hari.ops.norm import (
    compile_adaln_kernel,
    compile_group_norm_silu_pad3d_kernel,
    compile_rmsnorm_kernel,
)

_DTYPES = [
    pytest.param(torch.float16, id="fp16"),
    pytest.param(torch.bfloat16, id="bf16"),
    pytest.param(torch.float32, id="fp32"),
]


def _tol(dtype: torch.dtype) -> float:
    if dtype == torch.float32:
        return 1e-4
    if dtype == torch.float16:
        return 5e-3
    return 2.5e-2


# =============================================================================
# RMSNorm & LayerNorm
# =============================================================================


@pytest.mark.parametrize("shape", [(16, 131), (64, 512), (2, 128, 3072), (4, 16, 5120)])
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("has_weight", [True, False], ids=["affine", "no_weight"])
def test_rmsnorm_dynamic(mps_device: torch.device, shape: tuple[int, ...], dtype: torch.dtype, has_weight: bool) -> None:
    torch.manual_seed(42)
    x = torch.randn(*shape, device=mps_device, dtype=dtype)
    w = torch.randn(shape[-1], device=mps_device, dtype=dtype) if has_weight else None
    out = hari.rmsnorm(x, w, eps=1e-6)
    torch.mps.synchronize()

    xf = x.float()
    ref = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    if w is not None:
        ref = ref * w.float()
    ref = ref.to(dtype)
    tol = _tol(dtype)
    res = verify_close(out, ref, rtol=tol, atol=tol)
    assert res.passed, f"rmsnorm mismatch: {res}"


@pytest.mark.parametrize("shape", [(16, 131), (64, 512), (2, 128, 3072)])
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("affine", ["wb", "w", "none"])
def test_layernorm_dynamic(mps_device: torch.device, shape: tuple[int, ...], dtype: torch.dtype, affine: str) -> None:
    torch.manual_seed(43)
    x = torch.randn(*shape, device=mps_device, dtype=dtype)
    w = torch.randn(shape[-1], device=mps_device, dtype=dtype) if affine in ("wb", "w") else None
    b = torch.randn(shape[-1], device=mps_device, dtype=dtype) if affine == "wb" else None
    out = hari.layernorm(x, w, b, eps=1e-5)
    torch.mps.synchronize()

    ref = F.layer_norm(
        x.float(),
        (shape[-1],),
        weight=w.float() if w is not None else None,
        bias=b.float() if b is not None else None,
        eps=1e-5,
    ).to(dtype)
    tol = _tol(dtype)
    res = verify_close(out, ref, rtol=tol, atol=tol)
    assert res.passed, f"layernorm mismatch: {res}"


# =============================================================================
# AdaLN & RMS-AdaLN (broadcast shapes + zero-recompile)
# =============================================================================


@pytest.mark.parametrize(
    "x_shape,mod_shape",
    [
        ((2, 64, 3072), (2, 1, 3072)),       # DiT per-batch modulation
        ((2, 64, 512), (1, 1, 512)),         # Broadcast over batch + seq
        ((2, 64, 512), (512,)),              # 1D modulation
        ((2, 64, 512), (2, 64, 512)),        # Per-token modulation
        ((2, 16, 512), (1, 16, 512)),        # Non-groupable inner kept dim
        ((2, 1, 8, 8, 256), (2, 1, 1, 1, 256)),  # 5D spatial broadcast
        ((3, 17, 131), (3, 1, 131)),         # Non-multiple-of-4 width
    ],
)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("op_name", ["adaln", "rms_adaln"])
def test_adaln_variants(
    mps_device: torch.device,
    x_shape: tuple[int, ...],
    mod_shape: tuple[int, ...],
    dtype: torch.dtype,
    op_name: str,
) -> None:
    torch.manual_seed(100)
    x = torch.randn(*x_shape, device=mps_device, dtype=dtype)
    scale = torch.randn(*mod_shape, device=mps_device, dtype=dtype) * 0.5
    shift = torch.randn(*mod_shape, device=mps_device, dtype=dtype) * 0.5

    fn = getattr(hari, op_name)
    out = fn(x, scale, shift, eps=1e-6)
    torch.mps.synchronize()

    xf = x.float()
    if op_name == "adaln":
        normed = F.layer_norm(xf, (x_shape[-1],), eps=1e-6)
    else:
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    ref = (normed * (1.0 + scale.float()) + shift.float()).to(dtype)

    tol = _tol(dtype) * 1.5
    res = verify_close(out, ref, rtol=tol, atol=tol)
    assert res.passed, f"{op_name} mismatch for {x_shape} / {mod_shape}: {res}"


def test_adaln_mixed_fp32_modulation(mps_device: torch.device) -> None:
    x = torch.randn(2, 64, 1024, device=mps_device, dtype=torch.bfloat16)
    scale = torch.randn(2, 1, 1024, device=mps_device, dtype=torch.float32) * 0.5
    shift = torch.randn(2, 1, 1024, device=mps_device, dtype=torch.float32) * 0.5
    out = hari.rms_adaln(x, scale, shift, eps=1e-6)
    torch.mps.synchronize()
    assert out.dtype == torch.bfloat16
    xf = x.float()
    ref = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + scale) + shift).to(torch.bfloat16)
    assert verify_close(out, ref, rtol=3e-2, atol=3e-2).passed


def test_norm_zero_recompile(mps_device: torch.device) -> None:
    """Changing batch/rows/cols (above 256) reuses the exact same compiled Metal shader."""
    compile_adaln_kernel.cache_clear()
    compile_rmsnorm_kernel.cache_clear()
    for rows, cols in [(16, 512), (64, 1024), (128, 3072), (33, 777)]:
        x = torch.randn(rows, cols, device=mps_device, dtype=torch.bfloat16)
        w = torch.randn(cols, device=mps_device, dtype=torch.bfloat16)
        sc = torch.randn(1, cols, device=mps_device, dtype=torch.bfloat16)
        sh = torch.randn(1, cols, device=mps_device, dtype=torch.bfloat16)
        hari.rmsnorm(x, w)
        hari.rms_adaln(x, sc, sh)
    assert compile_rmsnorm_kernel.cache_info().misses == 1
    assert compile_adaln_kernel.cache_info().misses == 1


# =============================================================================
# RMS-Gated Residual
# =============================================================================


@pytest.mark.parametrize("rows,cols", [(32, 256), (128, 3072), (64, 3840)])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_rms_gated_residual(mps_device: torch.device, rows: int, cols: int, dtype: torch.dtype) -> None:
    torch.manual_seed(77)
    act = torch.randn(1, rows, cols, device=mps_device, dtype=dtype)
    res_in = torch.randn_like(act)
    w = torch.randn(cols, device=mps_device, dtype=dtype)
    gate = torch.tanh(torch.randn(1, 1, cols, device=mps_device, dtype=dtype))
    eps = 1e-5

    out = hari.rms_gated_residual(act, w, res_in, gate, eps=eps)
    torch.mps.synchronize()

    # Exact unfused PyTorch reference semantics
    ref = res_in + gate * F.rms_norm(act, (cols,), w, eps)
    tol = _tol(dtype)
    chk = verify_close(out, ref, rtol=tol, atol=tol)
    assert chk.passed, f"rms_gated_residual mismatch: {chk}"


# =============================================================================
# 3D GroupNorm + SiLU + Causal Padding (Video VAEs)
# =============================================================================


def _eager_group_norm_silu_pad3d(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    pad: tuple[int, int, int, int, int],
    silu: bool,
    zero_pad: bool = False,
    stats: torch.Tensor | None = None,
) -> torch.Tensor:
    b, c, t, h, w = x.shape
    if weight is not None:
        weight = weight.to(x.dtype)
        bias = None if bias is None else bias.to(x.dtype)
        y = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        if stats is None:
            y = F.group_norm(y, num_groups, weight, bias, eps)
        else:
            scale = stats[..., 1].repeat_interleave(c // num_groups, dim=1) * weight.float()
            shift = -stats[..., 0].repeat_interleave(c // num_groups, dim=1) * scale
            if bias is not None:
                shift = shift + bias.float()
            y = torch.addcmul(shift[:, :, None, None], y.float(), scale[:, :, None, None]).to(x.dtype)
        x = y.view(b, t, c, h, w).permute(0, 2, 1, 3, 4)
    if silu:
        x = F.silu(x)
    left, right, top, bottom, front = pad
    if left or right or top or bottom:
        x = F.pad(x, (left, right, top, bottom, 0, 0), mode="constant" if zero_pad else "reflect")
    if front:
        x = F.pad(x, (0, 0, 0, 0, front, 0))
    return x.contiguous(memory_format=torch.channels_last_3d)


@pytest.mark.parametrize(
    "c,t,h,w,pad",
    [
        (96, 2, 24, 40, (1, 1, 1, 1, 0)),
        (128, 3, 20, 28, (1, 1, 1, 1, 2)),
        (192, 1, 16, 22, (1, 1, 1, 1, 0)),
        (256, 2, 17, 13, (1, 1, 1, 1, 2)),
        (512, 2, 9, 9, (0, 1, 0, 1, 2)),
        (1024, 1, 8, 8, (1, 1, 1, 1, 0)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("zero_pad", [False, True], ids=["reflect", "zero"])
def test_group_norm_silu_pad3d_matches_eager(
    mps_device: torch.device,
    c: int,
    t: int,
    h: int,
    w: int,
    pad: tuple[int, int, int, int, int],
    dtype: torch.dtype,
    zero_pad: bool,
) -> None:
    torch.manual_seed(2026)
    x = (torch.randn(1, c, t, h, w, device=mps_device, dtype=dtype) * 2.0 + 0.5).contiguous(
        memory_format=torch.channels_last_3d
    )
    weight = torch.randn(c, device=mps_device, dtype=dtype) * 0.5 + 1.0
    bias = torch.randn(c, device=mps_device, dtype=dtype) * 0.2

    got = hari.group_norm_silu_pad3d(x, weight, bias, 32, 1e-6, pad, silu=True, zero_pad=zero_pad)
    ref = _eager_group_norm_silu_pad3d(x, weight, bias, 32, 1e-6, pad, silu=True, zero_pad=zero_pad)
    torch.mps.synchronize()

    assert got.shape == ref.shape
    assert got.is_contiguous(memory_format=torch.channels_last_3d)
    if pad[4] > 0:
        assert torch.all(got[:, :, : pad[4]] == 0)
    tol = 1e-2 if dtype == torch.float16 else 4e-2
    res = verify_close(got, ref, rtol=tol, atol=tol)
    assert res.passed, f"gn3d mismatch: {res}"


def test_group_norm_silu_pad3d_variants_and_contracts(mps_device: torch.device) -> None:
    torch.manual_seed(7)
    # 1. Pad-only (weight=None, silu=False), plain NCDHW input
    x = torch.randn(1, 128, 3, 15, 17, device=mps_device, dtype=torch.float16)
    pad = (0, 1, 0, 1, 2)
    got = hari.group_norm_silu_pad3d(x, None, None, 1, 0.0, pad, silu=False)
    ref = _eager_group_norm_silu_pad3d(x, None, None, 1, 0.0, pad, silu=False)
    assert got.is_contiguous(memory_format=torch.channels_last_3d)
    assert torch.equal(got, ref)

    # 2. FP32 affine params + norm without silu + no bias
    w_f32 = torch.randn(128, device=mps_device, dtype=torch.float32) * 0.5 + 1.0
    got_nb = hari.group_norm_silu_pad3d(x, w_f32, None, 32, 1e-6, (1, 1, 1, 1, 0), silu=False)
    ref_nb = _eager_group_norm_silu_pad3d(x, w_f32, None, 32, 1e-6, (1, 1, 1, 1, 0), silu=False)
    assert verify_close(got_nb, ref_nb, rtol=1e-2, atol=1e-2).passed

    # 3. External full-frame stats applied to a row strip + pre-allocated out view
    full = torch.randn(2, 128, 2, 16, 16, device=mps_device, dtype=torch.float16).contiguous(
        memory_format=torch.channels_last_3d
    )
    stats = hari.group_norm_stats3d(full, num_groups=32, eps=1e-6)
    frames = full.permute(0, 2, 1, 3, 4).reshape(4, 32, -1).float()
    var, mean = torch.var_mean(frames, dim=-1, unbiased=False)
    ref_stats = torch.stack((mean, torch.rsqrt(var + 1e-6)), dim=-1)
    assert verify_close(stats, ref_stats, rtol=1e-4, atol=1e-4).passed

    strip = full[:, :, :, 4:10, :].contiguous(memory_format=torch.channels_last_3d)
    w_h = torch.randn(128, device=mps_device, dtype=torch.float16)
    b_h = torch.randn(128, device=mps_device, dtype=torch.float16)
    out_buf = torch.empty((2, 128, 3, 6, 18), device=mps_device, dtype=torch.float16, memory_format=torch.channels_last_3d)
    hari.group_norm_silu_pad3d_out(strip, w_h, b_h, 32, 1e-6, (1, 1, 0, 0, 1), True, False, out_buf, stats=stats)
    ref_strip = _eager_group_norm_silu_pad3d(strip, w_h, b_h, 32, 1e-6, (1, 1, 0, 0, 1), True, False, stats=ref_stats)
    assert verify_close(out_buf, ref_strip, rtol=1e-2, atol=1e-2).passed

    # 4. Negative padding rejected
    with pytest.raises(ValueError, match="non-negative"):
        hari.group_norm_silu_pad3d(x, None, None, 1, 0.0, (0, 0, 0, 0, -1), silu=False)

    # 5. Zero-recompile across spatial/frame changes at fixed C/dtype
    compile_group_norm_silu_pad3d_kernel.cache_clear()
    for h_i, w_i in [(8, 8), (16, 24), (32, 19)]:
        xi = torch.randn(1, 128, 2, h_i, w_i, device=mps_device, dtype=torch.float16).contiguous(
            memory_format=torch.channels_last_3d
        )
        hari.group_norm_silu_pad3d(xi, w_h, b_h, 32, 1e-6, (1, 1, 1, 1, 1), silu=True)
    assert compile_group_norm_silu_pad3d_kernel.cache_info().misses == 1
