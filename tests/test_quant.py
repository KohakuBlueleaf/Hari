"""Correctness, bit-exactness, zero-recompile & export tests for P2 quantization ops."""

import json

import pytest
import torch
import torch.nn.functional as F

import hari
from hari.bench import verify_close
from hari.ops.quant import (
    compile_int8_mpp_matmul_kernel,
    compile_quantize_int8_rowwise_kernel,
    compile_quantize_mxfp8_kernel,
    compile_quantize_nvfp4_kernel,
)
from hari.runtime import MetalDynamicKernel, ShaderExportSpec, cached_int32_meta, has_metal4_support


def _roundup(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m


def _to_blocked_cpu(mat: torch.Tensor) -> torch.Tensor:
    rows, cols = mat.shape
    rb = (rows + 127) // 128
    cb = (cols + 3) // 4
    pr, pc = rb * 128, cb * 4
    padded = torch.zeros((pr, pc), dtype=mat.dtype)
    padded[:rows, :cols] = mat
    blocks = padded.view(rb, 128, cb, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(pr, pc)


def _from_blocked_cpu(blocked: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    rb = (rows + 127) // 128
    cb = (cols + 3) // 4
    pr, pc = rb * 128, cb * 4
    step = blocked.reshape(-1, 32, 16).reshape(-1, 32, 4, 4).transpose(1, 2)
    unblocked = step.reshape(rb, cb, 128, 4).permute(0, 2, 1, 3).reshape(pr, pc)
    return unblocked[:rows, :cols]


def _e8m0_to_f32_cpu(u8: torch.Tensor) -> torch.Tensor:
    e = u8.to(torch.int32)
    return torch.where(e == 0, torch.zeros_like(e), e << 23).view(torch.float32)


def _ref_quantize_mxfp8_cpu(x_cpu: torch.Tensor, pad_32x: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    if pad_32x:
        r, c = x_cpu.shape
        pr, pc = _roundup(r, 32), _roundup(c, 32)
        if pr != r or pc != c:
            x_cpu = F.pad(x_cpu, (0, pc - c, 0, pr - r))
    r, c = x_cpu.shape
    nb = c // 32
    xb = x_cpu.reshape(r, nb, 32).float()
    max_abs = xb.abs().amax(dim=-1)
    scale_needed = (max_abs / 448.0).clamp(min=2.0 ** (-127))
    exp_biased = (torch.ceil(torch.log2(scale_needed)).to(torch.int32) + 127).clamp(0, 254).to(torch.uint8)
    zero_mask = max_abs == 0
    exp_biased = torch.where(zero_mask, torch.zeros_like(exp_biased), exp_biased)
    sf32 = torch.where(zero_mask, torch.ones_like(max_abs), _e8m0_to_f32_cpu(exp_biased))
    q = torch.where(zero_mask.unsqueeze(-1), torch.zeros_like(xb), (xb / sf32.unsqueeze(-1)).clamp(-448.0, 448.0))
    return q.reshape(r, c).to(torch.float8_e4m3fn), _to_blocked_cpu(exp_biased).view(torch.float8_e8m0fnu)


_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
)


def _ref_dequantize_nvfp4_cpu(
    qx_cpu: torch.Tensor,
    per_tensor_scale: float,
    scales_u8: torch.Tensor,
    hi_first: bool = True,
) -> torch.Tensor:
    lo = (qx_cpu & 0x0F).to(torch.long)
    hi = (qx_cpu >> 4).to(torch.long)
    codes = torch.stack([hi, lo] if hi_first else [lo, hi], dim=-1).reshape(qx_cpu.shape[0], -1)
    vals = _E2M1_LUT[codes]
    m, k = vals.shape
    unswiz = _from_blocked_cpu(scales_u8, m, k // 16).view(torch.float8_e4m3fn).float()
    tot = float(per_tensor_scale) * unswiz
    return (vals.reshape(m, k // 16, 16) * tot.unsqueeze(-1)).reshape(m, k)


# =============================================================================
# 1. Per-Tensor FP8 (E4M3FN & E5M2)
# =============================================================================


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3fn", "e5m2"])
@pytest.mark.parametrize("io_dtype", [torch.float16, torch.bfloat16, torch.float32], ids=["fp16", "bf16", "fp32"])
def test_per_tensor_fp8_roundtrip_and_bit_exact(
    mps_device: torch.device,
    fp8_dtype: torch.dtype,
    io_dtype: torch.dtype,
) -> None:
    torch.manual_seed(11)
    x_cpu = torch.randn(37, 131, dtype=io_dtype) * 12.0
    # Inject edge values (zero, subnormal, overflow)
    x_cpu[0, :6] = torch.tensor([0.0, -0.0, 1e-4, -1e-4, 600.0, -600.0], dtype=io_dtype)
    scale_val = 0.25
    scale_mps = torch.tensor(scale_val, device=mps_device, dtype=torch.float32)

    q_mps = hari.quantize_per_tensor_fp8(x_cpu.to(mps_device), scale_mps, output_type=fp8_dtype)
    assert q_mps.dtype == fp8_dtype and q_mps.shape == x_cpu.shape
    dq_mps = hari.dequantize_per_tensor_fp8(q_mps, scale_mps, output_type=io_dtype)
    torch.mps.synchronize()

    # Exact CPU reference (works for both e4m3fn & e5m2 even though MPS lacks e5m2)
    lp_max = 448.0 if fp8_dtype == torch.float8_e4m3fn else 57344.0
    inv_s = torch.tensor(1.0 / scale_val, dtype=io_dtype)
    q_ref = (x_cpu * inv_s).clamp(-lp_max, lp_max).to(fp8_dtype)
    assert torch.equal(q_mps.cpu().view(torch.uint8), q_ref.view(torch.uint8))

    dq_ref = (q_ref.float() * scale_val).to(io_dtype)
    tol = 1e-4 if io_dtype == torch.float32 else (5e-3 if io_dtype == torch.float16 else 2e-2)
    assert verify_close(dq_mps, dq_ref, rtol=tol, atol=tol).passed


@pytest.mark.parametrize("fused", [False, True], ids=["dequant_linear", "mpp_fused"])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_scaled_mm_fp8(mps_device: torch.device, fused: bool, out_dtype: torch.dtype) -> None:
    if fused and not has_metal4_support():
        pytest.skip("Metal 4 required for fused MPP path")
    torch.manual_seed(12)
    m, n, k = 73, 135, 128
    a = torch.randn(m, k, device=mps_device, dtype=out_dtype)
    b = torch.randn(n, k, device=mps_device, dtype=out_dtype)
    sa = (a.abs().max().float() / 448.0).clamp(min=1e-6)
    sb = (b.abs().max().float() / 448.0).clamp(min=1e-6)
    bias = torch.randn(n, device=mps_device, dtype=out_dtype) * 0.2

    qa = hari.quantize_per_tensor_fp8(a, sa, torch.float8_e4m3fn)
    qb = hari.quantize_per_tensor_fp8(b, sb, torch.float8_e4m3fn)
    got = hari.scaled_mm_fp8(qa, qb, sa, sb, bias=bias, out_dtype=out_dtype, fused=fused)
    torch.mps.synchronize()

    a_ref = (qa.to(torch.float32) * sa).to(out_dtype).float()
    b_ref = (qb.to(torch.float32) * sb).to(out_dtype).float()
    ref = F.linear(a_ref, b_ref, bias.float()).to(out_dtype)
    tol = 1.5e-1 if out_dtype == torch.bfloat16 else 2.5e-2
    res = verify_close(got, ref, rtol=3e-2, atol=tol)
    assert res.passed, f"scaled_mm_fp8 mismatch: {res}"


# =============================================================================
# 2. MXFP8 (Block-32 E8M0 Swizzled)
# =============================================================================


@pytest.mark.parametrize("shape,pad_32x", [((64, 128), False), ((137, 256), False), ((50, 100), True)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_mxfp8_quantize_dequantize_exact(
    mps_device: torch.device,
    shape: tuple[int, int],
    pad_32x: bool,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(21)
    x_cpu = torch.randn(*shape, dtype=dtype) * 3.0
    x_cpu[0, :32] = 0.0  # test zero block handling

    q_mps, s_mps = hari.quantize_mxfp8(x_cpu.to(mps_device), pad_32x=pad_32x)
    dq_mps = hari.dequantize_mxfp8(q_mps, s_mps, output_type=dtype)
    torch.mps.synchronize()

    q_ref, s_ref = _ref_quantize_mxfp8_cpu(x_cpu, pad_32x=pad_32x)
    assert q_mps.dtype == torch.float8_e4m3fn
    assert s_mps.dtype == torch.float8_e8m0fnu
    assert q_mps.shape == q_ref.shape
    assert s_mps.shape == s_ref.shape
    assert torch.equal(s_mps.cpu().view(torch.uint8), s_ref.view(torch.uint8))
    assert torch.equal(q_mps.cpu().view(torch.uint8), q_ref.view(torch.uint8))

    # Verify dequant matches CPU exact decode
    m, k = q_ref.shape
    s_unswiz = _e8m0_to_f32_cpu(_from_blocked_cpu(s_ref.view(torch.uint8), m, k // 32))
    dq_ref = (q_ref.float().reshape(m, k // 32, 32) * s_unswiz.unsqueeze(-1)).reshape(m, k).to(dtype)
    assert torch.equal(dq_mps.cpu(), dq_ref)


@pytest.mark.parametrize("fused", [False, True], ids=["dequant_linear", "mpp_fused"])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_scaled_mm_mxfp8(mps_device: torch.device, fused: bool, out_dtype: torch.dtype) -> None:
    if fused and not has_metal4_support():
        pytest.skip("Metal 4 required for fused MPP path")
    torch.manual_seed(22)
    m, n, k = 70, 140, 256
    a = torch.randn(m, k, device=mps_device, dtype=out_dtype)
    b = torch.randn(n, k, device=mps_device, dtype=out_dtype)
    bias = torch.randn(n, device=mps_device, dtype=out_dtype) * 0.2

    qa, sa = hari.quantize_mxfp8(a)
    qb, sb = hari.quantize_mxfp8(b)
    got = hari.scaled_mm_mxfp8(qa, qb, sa, sb, bias=bias, out_dtype=out_dtype, fused=fused)
    torch.mps.synchronize()

    a_dq = hari.dequantize_mxfp8(qa, sa, output_type=out_dtype).float()
    b_dq = hari.dequantize_mxfp8(qb, sb, output_type=out_dtype).float()
    ref = F.linear(a_dq, b_dq, bias.float()).to(out_dtype)
    tol = 1.5e-1 if out_dtype == torch.bfloat16 else 2.5e-2
    res = verify_close(got, ref, rtol=3e-2, atol=tol)
    assert res.passed, f"scaled_mm_mxfp8 mismatch: {res}"


# =============================================================================
# 3. NVFP4 (Block-16 E2M1 + Swizzled FP8 Scales)
# =============================================================================


@pytest.mark.parametrize("hi_first", [True, False], ids=["hi_first", "lo_first"])
@pytest.mark.parametrize("shape,pad_16x", [((64, 128), False), ((135, 192), False), ((37, 50), True)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_nvfp4_quantize_dequantize(
    mps_device: torch.device,
    hi_first: bool,
    shape: tuple[int, int],
    pad_16x: bool,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(31)
    x = torch.randn(*shape, device=mps_device, dtype=dtype) * 2.0
    x[0, :16] = 0.0  # zero block
    per_tensor_scale = (x.abs().max().float() / (6.0 * 448.0)).clamp(min=1e-6)

    q, scales = hari.quantize_nvfp4(x, per_tensor_scale, pad_16x=pad_16x, hi_first=hi_first)
    dq = hari.dequantize_nvfp4(q, per_tensor_scale, scales, output_type=dtype, hi_first=hi_first)
    torch.mps.synchronize()

    exp_m = _roundup(shape[0], 16) if pad_16x else shape[0]
    exp_k = _roundup(shape[1], 16) if pad_16x else shape[1]
    assert q.shape == (exp_m, exp_k // 2) and q.dtype == torch.uint8
    assert scales.shape == (_roundup(exp_m, 128), _roundup(exp_k // 16, 4))
    assert scales.dtype == torch.float8_e4m3fn
    assert dq.shape == (exp_m, exp_k) and dq.dtype == dtype

    # Check dequant matches CPU exact LUT+unswizzle
    dq_ref = _ref_dequantize_nvfp4_cpu(
        q.cpu(), float(per_tensor_scale.item()), scales.cpu().view(torch.uint8), hi_first=hi_first
    ).to(dtype)
    assert verify_close(dq, dq_ref, rtol=1e-2, atol=1e-2).passed

    # Check quantization reconstruction error is reasonable for 4-bit FP4 (mean rel err small)
    x_cmp = x.float().cpu()
    dq_cmp = dq[: shape[0], : shape[1]].float().cpu()
    rel_l2 = (dq_cmp - x_cmp).norm() / x_cmp.norm()
    assert rel_l2 < 0.16, f"NVFP4 reconstruction rel L2 too high: {rel_l2:.4f}"


def test_nvfp4_exact_rtne_tie_midpoints(mps_device: torch.device) -> None:
    """Verify exact IEEE round-to-nearest-even at every E2M1 midpoint (0.25, 0.75, 1.25, ...)."""
    # Use scale=1.0 and block max=6.0 so block_scale=1.0 -> exact unscaled E2M1 quantization!
    vals = torch.tensor(
        [6.0, 0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0],
        device=mps_device,
        dtype=torch.float32,
    ).unsqueeze(0)
    one = torch.tensor(1.0, device=mps_device, dtype=torch.float32)
    q, sc = hari.quantize_nvfp4(vals, one, hi_first=True)
    dq = hari.dequantize_nvfp4(q, one, sc, output_type=torch.float32, hi_first=True)
    torch.mps.synchronize()
    expected = torch.tensor(
        [[6.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 0.0, -1.0, -1.0, -2.0, -2.0, -4.0, -4.0]],
        dtype=torch.float32,
    )
    assert torch.equal(dq.cpu(), expected)


@pytest.mark.parametrize("fused", [False, True], ids=["dequant_linear", "mpp_fused"])
@pytest.mark.parametrize("hi_first", [True, False], ids=["hi_first", "lo_first"])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_scaled_mm_nvfp4(
    mps_device: torch.device,
    fused: bool,
    hi_first: bool,
    out_dtype: torch.dtype,
) -> None:
    if fused and not has_metal4_support():
        pytest.skip("Metal 4 required for fused MPP path")
    torch.manual_seed(32)
    m, n, k = 75, 130, 192
    a = torch.randn(m, k, device=mps_device, dtype=out_dtype)
    b = torch.randn(n, k, device=mps_device, dtype=out_dtype)
    tsa = (a.abs().max().float() / (6.0 * 448.0)).clamp(min=1e-6)
    tsb = (b.abs().max().float() / (6.0 * 448.0)).clamp(min=1e-6)
    bias = torch.randn(n, device=mps_device, dtype=out_dtype) * 0.2

    qa, sa = hari.quantize_nvfp4(a, tsa, hi_first=hi_first)
    qb, sb = hari.quantize_nvfp4(b, tsb, hi_first=hi_first)
    got = hari.scaled_mm_nvfp4(
        qa, qb, tsa, tsb, sa, sb, bias=bias, out_dtype=out_dtype, hi_first=hi_first, fused=fused
    )
    torch.mps.synchronize()

    a_dq = hari.dequantize_nvfp4(qa, tsa, sa, output_type=out_dtype, hi_first=hi_first).float()
    b_dq = hari.dequantize_nvfp4(qb, tsb, sb, output_type=out_dtype, hi_first=hi_first).float()
    ref = F.linear(a_dq, b_dq, bias.float()).to(out_dtype)
    tol = 1.5e-1 if out_dtype == torch.bfloat16 else 3e-2
    res = verify_close(got, ref, rtol=3e-2, atol=tol)
    assert res.passed, f"scaled_mm_nvfp4 mismatch: {res}"


# =============================================================================
# 4. INT8 Quantize / Dequantize / mm_int8 / int8_linear & Fused Variants
# =============================================================================


@pytest.mark.parametrize("shape", [(16, 131), (64, 512), (2, 32, 1024)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=["fp16", "bf16", "fp32"])
def test_quantize_dequantize_int8_rowwise_and_tensorwise(
    mps_device: torch.device,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(41)
    x = torch.randn(*shape, device=mps_device, dtype=dtype) * 3.0
    if x.ndim == 2:
        x[0] = 0.0  # all-zero row safety

    # Rowwise
    q_r, s_r = hari.quantize_int8_rowwise(x)
    dq_r = hari.dequantize_int8_simple(q_r, s_r, output_type=dtype)
    torch.mps.synchronize()
    assert q_r.dtype == torch.int8 and q_r.shape == x.shape
    assert s_r.dtype == torch.float32 and s_r.shape == (*shape[:-1], 1)

    ref_sr = (x.abs().amax(dim=-1, keepdim=True).float() / 127.0).clamp(min=1e-30)
    ref_qr = (x.float() / ref_sr).round().clamp(-128.0, 127.0).to(torch.int8)
    assert verify_close(s_r, ref_sr, rtol=1e-5, atol=1e-6).passed
    assert (q_r.int() - ref_qr.int()).abs().max().item() <= 1
    assert verify_close(dq_r, (q_r.float() * s_r).to(dtype), rtol=1e-3, atol=1e-3).passed

    # Tensorwise
    q_t, s_t = hari.quantize_int8_tensorwise(x)
    dq_t = hari.dequantize_int8_simple(q_t, s_t, output_type=torch.float32)
    torch.mps.synchronize()
    assert s_t.shape == () and s_t.dtype == torch.float32
    ref_st = (x.abs().max().float() / 127.0).clamp(min=1e-30)
    assert verify_close(s_t, ref_st, rtol=1e-5, atol=1e-6).passed
    assert verify_close(dq_t, q_t.float() * s_t, rtol=1e-5, atol=1e-5).passed


@pytest.mark.parametrize("shape", [(17, 33, 65), (128, 128, 256), (260, 195, 384)])
@pytest.mark.parametrize("transposed_b", [False, True], ids=["B_cont", "B_transposed"])
def test_mm_int8_exact(mps_device: torch.device, shape: tuple[int, int, int], transposed_b: bool) -> None:
    torch.manual_seed(42)
    m, n, k = shape
    a = torch.randint(-127, 128, (m, k), device=mps_device, dtype=torch.int8)
    if transposed_b:
        w = torch.randint(-127, 128, (n, k), device=mps_device, dtype=torch.int8)
        b = w.t()
    else:
        b = torch.randint(-127, 128, (k, n), device=mps_device, dtype=torch.int8)

    got = hari.mm_int8(a, b)
    torch.mps.synchronize()
    ref = torch.matmul(a.cpu().to(torch.int32), b.cpu().to(torch.int32))
    assert got.dtype == torch.int32 and got.shape == (m, n)
    assert torch.equal(got.cpu(), ref)


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32], ids=["bf16", "fp16", "fp32"])
@pytest.mark.parametrize("per_channel_w", [False, True], ids=["scalar_w", "per_ch_w"])
@pytest.mark.parametrize("with_residual", [False, True], ids=["no_res", "fused_res"])
def test_int8_linear_epilogue_matrix(
    mps_device: torch.device,
    out_dtype: torch.dtype,
    per_channel_w: bool,
    with_residual: bool,
) -> None:
    torch.manual_seed(43)
    b_dim, s_dim, k, n = 2, 70, 256, 195
    x = torch.randn(b_dim, s_dim, k, device=mps_device, dtype=out_dtype)
    w_f = torch.randn(n, k, device=mps_device, dtype=out_dtype) * 0.5
    if per_channel_w:
        w_q, w_s = hari.quantize_int8_rowwise(w_f)
        w_s = w_s.squeeze(-1)
    else:
        w_q, w_s = hari.quantize_int8_tensorwise(w_f)
    bias = torch.randn(n, device=mps_device, dtype=out_dtype) * 0.1
    res = torch.randn(b_dim, s_dim, n, device=mps_device, dtype=out_dtype) if with_residual else None
    res_sc = (torch.randn(n, device=mps_device, dtype=out_dtype) * 0.5) if with_residual else None

    got = hari.int8_linear(
        x, w_q, w_s, bias=bias, out_dtype=out_dtype, residual=res, residual_scale=res_sc
    )
    torch.mps.synchronize()

    # Exact integer reference
    x_q, x_s = hari.quantize_int8_rowwise(x.reshape(-1, k))
    acc = torch.matmul(x_q.cpu().to(torch.int32), w_q.cpu().to(torch.int32).t()).to(torch.float32)
    ws_cpu = w_s.cpu().reshape(1, -1)
    ref = (acc * (x_s.cpu() * ws_cpu)).to(out_dtype) + bias.cpu().reshape(1, -1)
    ref = ref.reshape(b_dim, s_dim, n)
    if with_residual:
        assert res is not None and res_sc is not None
        ref = torch.addcmul(res.cpu().to(out_dtype), ref, res_sc.cpu().to(out_dtype))

    tol = 1e-4 if out_dtype == torch.float32 else (5e-3 if out_dtype == torch.float16 else 2.5e-2)
    chk = verify_close(got, ref, rtol=tol, atol=tol)
    assert chk.passed, f"int8_linear mismatch: {chk}"


@pytest.mark.parametrize("input_act", ["gelu_tanh", "swiglu", "rms_norm", "situ"])
def test_int8_linear_fused_input_activations(mps_device: torch.device, input_act: str) -> None:
    torch.manual_seed(44)
    k_out = 256
    k_in = k_out * 2 if input_act in ("swiglu", "situ") else k_out
    n = 192
    x = torch.randn(2, 40, k_in, device=mps_device, dtype=torch.bfloat16)
    w_q = torch.randint(-127, 128, (n, k_out), device=mps_device, dtype=torch.int8)
    w_s = torch.tensor(0.01, device=mps_device, dtype=torch.float32)
    act_w = torch.randn(k_out, device=mps_device, dtype=torch.bfloat16) if input_act == "rms_norm" else None

    got = hari.int8_linear(
        x, w_q, w_s, out_dtype=torch.bfloat16, input_act=input_act, input_act_weight=act_w, input_act_eps=1e-6
    )
    torch.mps.synchronize()

    xf = x.float()
    if input_act == "gelu_tanh":
        xa = F.gelu(xf, approximate="tanh")
    elif input_act == "swiglu":
        g, u = xf.chunk(2, dim=-1)
        xa = F.silu(g) * u
    elif input_act == "situ":
        h, g = xf.chunk(2, dim=-1)
        xa = (25.0 * torch.tanh(h / 25.0)) * (4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g))
    else:
        assert act_w is not None
        xa = F.rms_norm(xf, (k_out,), act_w.float(), 1e-6)
    ref = hari.int8_linear(xa, w_q, w_s, out_dtype=torch.bfloat16)
    res = verify_close(got, ref, rtol=2e-2, atol=2e-2)
    assert res.passed, f"int8_linear input_act={input_act} mismatch: {res}"


def test_int8_linear_modulated_and_rms_modulated_and_convrot(mps_device: torch.device) -> None:
    torch.manual_seed(45)
    b_dim, s_dim, k, n = 2, 48, 256, 192
    x = torch.randn(b_dim, s_dim, k, device=mps_device, dtype=torch.bfloat16)
    mod = torch.randn(k, device=mps_device, dtype=torch.bfloat16) * 0.5
    nw = torch.randn(k, device=mps_device, dtype=torch.bfloat16) * 0.5 + 1.0
    w_q = torch.randint(-127, 128, (n, k), device=mps_device, dtype=torch.int8)
    w_s = torch.tensor(0.01, device=mps_device, dtype=torch.float32)
    bias = torch.randn(n, device=mps_device, dtype=torch.bfloat16) * 0.1

    got_mod = hari.int8_linear_modulated(x, mod, w_q, w_s, bias=bias, out_dtype=torch.bfloat16)
    ref_mod = hari.int8_linear(x.float() * (1.0 + mod.float().view(1, 1, k)), w_q, w_s, bias=bias, out_dtype=torch.bfloat16)
    assert verify_close(got_mod, ref_mod, rtol=2e-2, atol=2e-2).passed

    got_rmod = hari.int8_linear_rms_modulated(x, nw, 1e-6, mod, w_q, w_s, bias=bias, out_dtype=torch.bfloat16)
    ref_rmod = hari.int8_linear(
        F.rms_norm(x.float(), (k,), nw.float(), 1e-6) * (1.0 + mod.float().view(1, 1, k)),
        w_q, w_s, bias=bias, out_dtype=torch.bfloat16,
    )
    assert verify_close(got_rmod, ref_rmod, rtol=2e-2, atol=2e-2).passed

    # ConvRot smoke test
    got_cr = hari.int8_linear(x, w_q, w_s, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=64)
    assert got_cr.shape == (b_dim, s_dim, n) and torch.isfinite(got_cr).all()


# =============================================================================
# 5. Zero-Recompile & ShaderExportSpec Roundtrip for P2 Kernels
# =============================================================================


def test_quant_zero_recompile_and_export(mps_device: torch.device) -> None:
    compile_quantize_nvfp4_kernel.cache_clear()
    compile_quantize_mxfp8_kernel.cache_clear()
    compile_quantize_int8_rowwise_kernel.cache_clear()

    ts = torch.tensor(0.01, device=mps_device, dtype=torch.float32)
    for m, k in [(32, 64), (77, 128), (150, 256)]:
        x = torch.randn(m, k, device=mps_device, dtype=torch.bfloat16)
        hari.quantize_nvfp4(x, ts)
        hari.quantize_mxfp8(x)
        hari.quantize_int8_rowwise(torch.randn(m, 1024, device=mps_device, dtype=torch.bfloat16))

    assert compile_quantize_nvfp4_kernel.cache_info().misses == 1
    assert compile_quantize_mxfp8_kernel.cache_info().misses == 1
    assert compile_quantize_int8_rowwise_kernel.cache_info().misses == 1

    # Pure-MSL JSON export roundtrip for Metal 3 quantize_nvfp4
    k_nv = compile_quantize_nvfp4_kernel("bfloat16", hi_first=True)
    assert not k_nv.requires_metal4
    spec = k_nv.export_spec()
    k_nv2 = MetalDynamicKernel.from_spec(ShaderExportSpec.from_dict(json.loads(json.dumps(spec.to_dict()))))
    x = torch.randn(32, 64, device=mps_device, dtype=torch.bfloat16)
    q_ref, s_ref = hari.quantize_nvfp4(x, ts)
    q2 = torch.empty_like(q_ref)
    s2 = torch.zeros_like(s_ref.view(torch.uint8))
    meta = cached_int32_meta(32, 64, 32, 64, 4, 1, 0, 0)
    k_nv2.launch(x, ts.reshape(1), q2, s2, meta, grid=(1, 32, 1))
    torch.mps.synchronize()
    assert torch.equal(q2, q_ref)
    assert torch.equal(s2, s_ref.view(torch.uint8))

    # Pure-MSL JSON export roundtrip for Metal 4 MPP int8_linear
    if has_metal4_support():
        k_m4 = compile_int8_mpp_matmul_kernel("bfloat16", transpose_right=True, fused_epilogue=True)
        assert k_m4.requires_metal4
        spec_m4 = k_m4.export_spec()
        k_m4_2 = MetalDynamicKernel.from_spec(ShaderExportSpec.from_dict(json.loads(json.dumps(spec_m4.to_dict()))))
        assert k_m4_2.requires_metal4
        assert k_m4_2.kernel_name == k_m4.kernel_name
