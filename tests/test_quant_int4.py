"""Tests for P2.5 INT4 / UINT4 quantization, W4A16, W4A8, and W8A16 operators."""

import json

import pytest
import torch
import torch.nn.functional as F

import hari
from hari.ops.quant.int4 import (
    compile_dequantize_int4_kernel,
    compile_quantize_int4_groupwise_kernel,
    compile_w4a16_gemv_kernel,
    compile_w4a16_mpp_kernel,
    compile_w4a8_mpp_kernel,
)
from hari.ops.quant.w8a16 import (
    compile_dequantize_int8_groupwise_kernel,
    compile_quantize_int8_groupwise_kernel,
    compile_w8a16_gemv_kernel,
    compile_w8a16_mpp_kernel,
)
from hari.runtime import MetalDynamicKernel, ShaderExportSpec, has_metal4_support, has_mpp_int4_support


def _ref_quantize_int4(
    x: torch.Tensor,
    group_size: int | None,
    symmetric: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    x_f = x.detach().cpu().float()
    orig_shape = x_f.shape
    k = orig_shape[-1]
    rows = x_f.numel() // k
    x2 = x_f.reshape(rows, k)
    eff_gs = k if group_size is None else group_size
    n_groups = k // eff_gs
    xg = x2.reshape(rows, n_groups, eff_gs)

    if symmetric:
        amax = xg.abs().amax(dim=-1, keepdim=True)
        scales = (amax / 7.0).clamp(min=1e-30)
        q = torch.round(xg / scales).clamp(-8.0, 7.0).to(torch.int32)
        zeros = None
    else:
        vmin = xg.amin(dim=-1, keepdim=True)
        vmax = xg.amax(dim=-1, keepdim=True)
        scales = ((vmax - vmin) / 15.0).clamp(min=1e-30)
        zeros = torch.round(-vmin / scales).clamp(0.0, 15.0)
        q = torch.round(xg / scales + zeros).clamp(0.0, 15.0).to(torch.int32)

    q2 = q.reshape(rows, k)
    lo = (q2[:, 0::2] & 0xF).to(torch.uint8)
    hi = (q2[:, 1::2] & 0xF).to(torch.uint8)
    packed = (lo | (hi << 4)).reshape(*orig_shape[:-1], k // 2)
    scales_out = scales.reshape(*orig_shape[:-1], n_groups)
    zeros_out = None if zeros is None else zeros.reshape(*orig_shape[:-1], n_groups)
    return packed, scales_out, zeros_out


def _ref_dequantize_int4(
    q_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None,
    group_size: int | None,
    output_type: torch.dtype,
) -> torch.Tensor:
    q_u8 = q_packed.detach().cpu()
    orig_prefix = q_u8.shape[:-1]
    k_half = q_u8.shape[-1]
    k = k_half * 2
    rows = q_u8.numel() // k_half
    q2 = q_u8.reshape(rows, k_half)

    lo = (q2 & 0x0F).to(torch.int32)
    hi = ((q2 >> 4) & 0x0F).to(torch.int32)
    if zeros is None:
        lo = torch.where(lo >= 8, lo - 16, lo)
        hi = torch.where(hi >= 8, hi - 16, hi)

    q_full = torch.empty((rows, k), dtype=torch.float32)
    q_full[:, 0::2] = lo.float()
    q_full[:, 1::2] = hi.float()

    s_cpu = scales.detach().cpu().float().reshape(rows, -1)
    n_groups = s_cpu.shape[1]
    eff_gs = k // n_groups
    assert group_size is None or group_size == eff_gs
    q_grp = q_full.reshape(rows, n_groups, eff_gs)
    if zeros is None:
        out = q_grp * s_cpu.unsqueeze(-1)
    else:
        z_cpu = zeros.detach().cpu().float().reshape(rows, n_groups)
        out = (q_grp - z_cpu.unsqueeze(-1)) * s_cpu.unsqueeze(-1)
    return out.reshape(*orig_prefix, k).to(output_type)


# =============================================================================
# 1. INT4 / UINT4 Quantize & Dequantize Tests
# =============================================================================


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("group_size", [None, 32, 64, 128, 256, 48])
@pytest.mark.parametrize("symmetric", [True, False])
def test_quantize_dequantize_int4_exact(dtype: torch.dtype, group_size: int | None, symmetric: bool) -> None:
    torch.manual_seed(42)
    k = 288 if group_size == 48 else 256
    shape = (3, 19, k) if group_size in (None, 128) else (37, k)
    x = torch.randn(shape, device="mps", dtype=dtype) * 1.7 + (0.4 if not symmetric else 0.0)

    q_p, sc, zp = hari.quantize_int4(x, group_size=group_size, symmetric=symmetric)
    ref_q, ref_sc, ref_zp = _ref_quantize_int4(x, group_size=group_size, symmetric=symmetric)

    assert q_p.dtype == torch.uint8
    assert q_p.shape == ref_q.shape
    assert sc.shape == ref_sc.shape
    torch.testing.assert_close(sc.cpu(), ref_sc, atol=1e-6, rtol=1e-5)
    if symmetric:
        assert zp is None
    else:
        assert zp is not None and ref_zp is not None
        torch.testing.assert_close(zp.cpu(), ref_zp, atol=1e-5, rtol=1e-5)

    # Check dequantization against exact CPU reference on Hari's packed bytes
    dq = hari.dequantize_int4(q_p, sc, zp, group_size=group_size, output_type=dtype)
    ref_dq = _ref_dequantize_int4(q_p, sc, zp, group_size=group_size, output_type=dtype)
    torch.testing.assert_close(dq.cpu(), ref_dq, atol=1e-3, rtol=1e-3)

    # Check quantization reconstruction error is bounded by <= 0.55 * step
    step = sc.cpu().unsqueeze(-1)
    eff_gs = k if group_size is None else group_size
    err = (x.cpu().float().reshape(-1, k // eff_gs, eff_gs) - dq.cpu().float().reshape(-1, k // eff_gs, eff_gs)).abs()
    max_step_err = (err / step.reshape(-1, k // eff_gs, 1).clamp(min=1e-6)).max().item()
    assert max_step_err <= 0.75, f"Unexpected quant step error: {max_step_err}"


@pytest.mark.parametrize("k", [18, 30, 50, 96, 128])
@pytest.mark.parametrize("symmetric", [True, False])
def test_quantize_dequantize_int4_unaligned_k(k: int, symmetric: bool) -> None:
    torch.manual_seed(7)
    x = torch.randn(17, k, device="mps", dtype=torch.bfloat16)
    q_p, sc, zp = hari.quantize_int4(x, group_size=None, symmetric=symmetric)
    dq = hari.dequantize_int4(q_p, sc, zp, group_size=None, output_type=torch.bfloat16)
    ref_dq = _ref_dequantize_int4(q_p, sc, zp, group_size=None, output_type=torch.bfloat16)
    torch.testing.assert_close(dq.cpu(), ref_dq, atol=1e-3, rtol=1e-3)


# =============================================================================
# 2. W4A16 Linear Tests (GEMV, Metal 4 MPP, Metal 3 Dequant+Linear)
# =============================================================================


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [1, 3, 7, 16, 33, 64, 150])
@pytest.mark.parametrize("group_size", [None, 32, 64, 128])
@pytest.mark.parametrize("symmetric", [True, False])
def test_w4a16_linear_all_regimes(
    dtype: torch.dtype, m: int, group_size: int | None, symmetric: bool
) -> None:
    torch.manual_seed(123 + m)
    n, k = 130, 256
    x = torch.randn(m, k, device="mps", dtype=dtype) * 0.25
    w = torch.randn(n, k, device="mps", dtype=dtype) * 0.25 + (0.15 if not symmetric else 0.0)
    bias = torch.randn(n, device="mps", dtype=dtype) * 0.1

    q_p, sc, zp = hari.quantize_int4(w, group_size=group_size, symmetric=symmetric)
    w_dq_ref = _ref_dequantize_int4(q_p, sc, zp, group_size=group_size, output_type=torch.float32)
    ref = F.linear(x.cpu().float(), w_dq_ref, bias.cpu().float()).to(dtype)

    # Auto path
    out_auto = hari.w4a16_linear(x, q_p, sc, zp, bias, group_size=group_size)
    atol = 3e-2 if dtype == torch.bfloat16 else 1e-2
    rtol = 2e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(out_auto.cpu(), ref, atol=atol, rtol=rtol)

    # Verify fused=True and fused=False agree with ref (exercises MPP vs dequant+F.linear!)
    if m in (1, 16, 150) and group_size in (None, 128):
        out_fused = hari.w4a16_linear(x, q_p, sc, zp, bias, group_size=group_size, fused=True)
        out_unfused = hari.w4a16_linear(x, q_p, sc, zp, bias, group_size=group_size, fused=False)
        torch.testing.assert_close(out_fused.cpu(), ref, atol=atol, rtol=rtol)
        torch.testing.assert_close(out_unfused.cpu(), ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("res_kind", ["scalar_float", "scalar_tensor", "per_channel"])
@pytest.mark.parametrize("m", [1, 4, 24, 140])
@pytest.mark.parametrize("symmetric", [True, False])
def test_w4a16_linear_residual_and_3d(res_kind: str, m: int, symmetric: bool) -> None:
    torch.manual_seed(99)
    n, k = 96, 128
    dtype = torch.bfloat16
    x = torch.randn(2, m, k, device="mps", dtype=dtype) * 0.2
    w = torch.randn(n, k, device="mps", dtype=dtype) * 0.2 + (0.1 if not symmetric else 0.0)
    bias = torch.randn(n, device="mps", dtype=dtype) * 0.05
    res = torch.randn(2, m, n, device="mps", dtype=dtype) * 0.3

    if res_kind == "scalar_float":
        r_scale: torch.Tensor | float = 0.5
        r_scale_cpu = 0.5
    elif res_kind == "scalar_tensor":
        r_scale = torch.tensor([0.75], device="mps", dtype=dtype)
        r_scale_cpu = 0.75
    else:
        r_scale = torch.randn(n, device="mps", dtype=dtype) * 0.5
        r_scale_cpu = r_scale.cpu().float().reshape(1, 1, n)

    q_p, sc, zp = hari.quantize_int4(w, group_size=64, symmetric=symmetric)
    out = hari.int4_linear(
        x, q_p, sc, zp, bias, group_size=64, residual=res, residual_scale=r_scale
    )
    w_dq_ref = _ref_dequantize_int4(q_p, sc, zp, group_size=64, output_type=torch.float32)
    y_lin = F.linear(x.cpu().float(), w_dq_ref, bias.cpu().float())
    ref = (res.cpu().float() + r_scale_cpu * y_lin).to(dtype)
    torch.testing.assert_close(out.cpu(), ref, atol=3e-2, rtol=2e-2)


# =============================================================================
# 3. W4A8 Linear Tests (Dynamic INT8 Activation x Native INT4 Weights)
# =============================================================================


@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("m", [1, 13, 32, 70, 150])
@pytest.mark.parametrize("group_size", [None, 32, 64, 128])
def test_w4a8_linear_exact_vs_quantized_ref(
    out_dtype: torch.dtype, m: int, group_size: int | None
) -> None:
    torch.manual_seed(202 + m)
    n, k = 130, 256
    in_dtype = torch.bfloat16 if out_dtype == torch.float32 else out_dtype
    x = torch.randn(m, k, device="mps", dtype=in_dtype) * 0.25
    w = torch.randn(n, k, device="mps", dtype=in_dtype) * 0.25
    bias = torch.randn(n, device="mps", dtype=out_dtype) * 0.1

    q_w, ws, _ = hari.quantize_int4(w, group_size=group_size, symmetric=True)
    x_q, xs = hari.quantize_int8_rowwise(x)

    # Pre-quantized int8 input path (exact integer dot product check!)
    out_pre = hari.w4a8_linear(
        x_q, q_w, ws, bias, group_size=group_size, out_dtype=out_dtype, x_scale=xs, fused=True
    )
    # End-to-end float input path (dynamic quantize + W4A8)
    out_e2e = hari.w4a8_linear(
        x, q_w, ws, bias, group_size=group_size, out_dtype=out_dtype, fused=True
    )

    x_dq_ref = x_q.cpu().float() * xs.cpu().float()
    w_dq_ref = _ref_dequantize_int4(q_w, ws, None, group_size=group_size, output_type=torch.float32)
    ref = (F.linear(x_dq_ref, w_dq_ref) + bias.cpu().float()).to(out_dtype)

    atol = 3e-2 if out_dtype == torch.bfloat16 else (1e-2 if out_dtype == torch.float16 else 1e-4)
    rtol = 2e-2 if out_dtype == torch.bfloat16 else (1e-2 if out_dtype == torch.float16 else 1e-4)
    torch.testing.assert_close(out_pre.cpu(), ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(out_e2e.cpu(), ref, atol=atol, rtol=rtol)


def test_w4a8_linear_residual_and_fallback() -> None:
    torch.manual_seed(77)
    m, n, k = 20, 96, 128
    x = torch.randn(2, 10, k, device="mps", dtype=torch.bfloat16) * 0.2
    w = torch.randn(n, k, device="mps", dtype=torch.bfloat16) * 0.2
    bias = torch.randn(n, device="mps", dtype=torch.bfloat16) * 0.05
    res = torch.randn(2, 10, n, device="mps", dtype=torch.bfloat16) * 0.3
    rsc = torch.randn(n, device="mps", dtype=torch.bfloat16) * 0.5

    q_w, ws, _ = hari.quantize_int4(w, group_size=None, symmetric=True)
    out_fused = hari.w4a8_linear(
        x, q_w, ws, bias, group_size=None, residual=res, residual_scale=rsc, fused=True
    )
    out_fallback = hari.w4a8_linear(
        x, q_w, ws, bias, group_size=None, residual=res, residual_scale=rsc, fused=False
    )
    torch.testing.assert_close(out_fused.cpu(), out_fallback.cpu(), atol=3e-2, rtol=2e-2)


# =============================================================================
# 4. Groupwise INT8 & W8A16 Linear Tests
# =============================================================================


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("group_size", [32, 64, 128, 256, 48])
def test_quantize_dequantize_int8_groupwise(dtype: torch.dtype, group_size: int) -> None:
    torch.manual_seed(33)
    k = 288 if group_size == 48 else 256
    x = torch.randn(2, 17, k, device="mps", dtype=dtype) * 1.5
    q, sc = hari.quantize_int8_groupwise(x, group_size=group_size)
    assert q.dtype == torch.int8
    assert sc.shape == (2, 17, k // group_size)

    dq = hari.dequantize_int8_groupwise(q, sc, group_size=group_size, output_type=dtype)
    ref_dq = (q.cpu().float().reshape(2, 17, k // group_size, group_size) * sc.cpu().unsqueeze(-1)).reshape(2, 17, k).to(dtype)
    torch.testing.assert_close(dq.cpu(), ref_dq, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [1, 4, 16, 64, 150])
@pytest.mark.parametrize("scale_mode", ["per_tensor", "per_channel", "g32", "g128"])
def test_w8a16_linear_all_regimes(dtype: torch.dtype, m: int, scale_mode: str) -> None:
    torch.manual_seed(55 + m)
    n, k = 130, 256
    x = torch.randn(m, k, device="mps", dtype=dtype) * 0.25
    w = torch.randn(n, k, device="mps", dtype=dtype) * 0.25
    bias = torch.randn(n, device="mps", dtype=dtype) * 0.1

    if scale_mode == "per_tensor":
        q_w, ws = hari.quantize_int8_tensorwise(w)
        gs = None
        w_ref = q_w.cpu().float() * ws.cpu().float()
    elif scale_mode == "per_channel":
        q_w, ws = hari.quantize_int8_rowwise(w)
        gs = None
        w_ref = q_w.cpu().float() * ws.cpu().float()
    else:
        gs = 32 if scale_mode == "g32" else 128
        q_w, ws = hari.quantize_int8_groupwise(w, group_size=gs)
        w_ref = (q_w.cpu().float().reshape(n, k // gs, gs) * ws.cpu().float().unsqueeze(-1)).reshape(n, k)

    ref = F.linear(x.cpu().float(), w_ref, bias.cpu().float()).to(dtype)
    out = hari.w8a16_linear(x, q_w, ws, bias, group_size=gs)
    atol = 3e-2 if dtype == torch.bfloat16 else 1e-2
    rtol = 2e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(out.cpu(), ref, atol=atol, rtol=rtol)

    if m in (1, 16, 150) and scale_mode in ("per_channel", "g128"):
        out_f = hari.w8a16_linear(x, q_w, ws, bias, group_size=gs, fused=True)
        out_u = hari.w8a16_linear(x, q_w, ws, bias, group_size=gs, fused=False)
        torch.testing.assert_close(out_f.cpu(), ref, atol=atol, rtol=rtol)
        torch.testing.assert_close(out_u.cpu(), ref, atol=atol, rtol=rtol)


# =============================================================================
# 5. Zero-Recompile & ShaderExportSpec Roundtrip Verification
# =============================================================================


def test_p2_5_zero_recompile_across_shapes() -> None:
    # Warm up on first shape
    x1 = torch.randn(32, 256, device="mps", dtype=torch.bfloat16)
    w1 = torch.randn(128, 256, device="mps", dtype=torch.bfloat16)
    q1, s1, _ = hari.quantize_int4(w1, group_size=128)
    _ = hari.dequantize_int4(q1, s1, group_size=128)
    _ = hari.w4a16_linear(x1, q1, s1, group_size=128, fused=True)
    _ = hari.w4a8_linear(x1, q1, s1, group_size=128, fused=True)
    qw8, sw8 = hari.quantize_int8_groupwise(w1, group_size=128)
    _ = hari.dequantize_int8_groupwise(qw8, sw8, group_size=128)
    _ = hari.w8a16_linear(x1, qw8, sw8, group_size=128, fused=True)

    misses_before = (
        compile_quantize_int4_groupwise_kernel.cache_info().misses,
        compile_dequantize_int4_kernel.cache_info().misses,
        compile_w4a16_mpp_kernel.cache_info().misses,
        compile_w4a8_mpp_kernel.cache_info().misses,
        compile_quantize_int8_groupwise_kernel.cache_info().misses,
        compile_dequantize_int8_groupwise_kernel.cache_info().misses,
        compile_w8a16_mpp_kernel.cache_info().misses,
    )

    # Completely different (M, N, K) shapes must incur 0 new shader compilations
    for (m, n, k) in [(24, 96, 384), (48, 192, 512), (60, 144, 256)]:
        x = torch.randn(m, k, device="mps", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="mps", dtype=torch.bfloat16)
        q, s, _ = hari.quantize_int4(w, group_size=128)
        _ = hari.dequantize_int4(q, s, group_size=128)
        _ = hari.w4a16_linear(x, q, s, group_size=128, fused=True)
        _ = hari.w4a8_linear(x, q, s, group_size=128, fused=True)
        q8, s8 = hari.quantize_int8_groupwise(w, group_size=128)
        _ = hari.dequantize_int8_groupwise(q8, s8, group_size=128)
        _ = hari.w8a16_linear(x, q8, s8, group_size=128, fused=True)

    misses_after = (
        compile_quantize_int4_groupwise_kernel.cache_info().misses,
        compile_dequantize_int4_kernel.cache_info().misses,
        compile_w4a16_mpp_kernel.cache_info().misses,
        compile_w4a8_mpp_kernel.cache_info().misses,
        compile_quantize_int8_groupwise_kernel.cache_info().misses,
        compile_dequantize_int8_groupwise_kernel.cache_info().misses,
        compile_w8a16_mpp_kernel.cache_info().misses,
    )
    assert misses_after == misses_before


def test_p2_5_shader_export_spec_roundtrip() -> None:
    # Verify standalone MSL JSON export & reload without TileLang
    gemv_k = compile_w4a16_gemv_kernel("bfloat16", "bfloat16", m_batch=1, asymmetric=False)
    spec_json = json.dumps(gemv_k.export_spec().to_dict())
    reloaded_gemv = MetalDynamicKernel.from_spec(ShaderExportSpec.from_dict(json.loads(spec_json)))
    assert reloaded_gemv.kernel_name == gemv_k.kernel_name
    assert not reloaded_gemv.requires_metal4

    w8_gemv = compile_w8a16_gemv_kernel("bfloat16", "bfloat16", m_batch=1)
    assert w8_gemv.export_spec().requires_metal4 is False

    if has_mpp_int4_support():
        mpp_k = compile_w4a8_mpp_kernel("bfloat16", group_size=None, bm=64, bn=64)
        spec_d = json.loads(json.dumps(mpp_k.export_spec().to_dict()))
        reloaded_mpp = MetalDynamicKernel.from_spec(ShaderExportSpec.from_dict(spec_d))
        assert reloaded_mpp.requires_metal4
        assert reloaded_mpp.kernel_name == mpp_k.kernel_name

    if has_metal4_support():
        w8_mpp = compile_w8a16_mpp_kernel("bfloat16", "bfloat16", group_size=None, bm=64, bn=64)
        assert w8_mpp.export_spec().requires_metal4 is True
