"""Comprehensive correctness & contract tests for all 16 RoPE / RMS-RoPE Metal kernels."""

import pytest
import torch

import hari
from hari.bench import verify_close
from hari.ops.rope import compile_rms_rope_kernel, compile_rope_kernel


def _ref_apply_rope(x: torch.Tensor, freqs: torch.Tensor, *, split_half: bool = False) -> torch.Tensor:
    if not split_half and x.ndim > 2 and freqs.ndim > 2 and x.shape[2] != 1 and freqs.shape[2] > x.shape[2]:
        freqs = freqs[:, :, : x.shape[2]]
    if split_half:
        pairs = x.reshape(*x.shape[:-1], 2, -1).movedim(-2, -1).unsqueeze(-2).to(freqs.dtype)
        out = freqs[..., 0] * pairs[..., 0] + freqs[..., 1] * pairs[..., 1]
        return out.movedim(-1, -2).reshape_as(x).type_as(x)
    pairs = x.to(freqs.dtype).reshape(*x.shape[:-1], -1, 1, 2)
    out = freqs[..., 0] * pairs[..., 0] + freqs[..., 1] * pairs[..., 1]
    return out.reshape_as(x).type_as(x)


def _ref_rms_rope(
    x: torch.Tensor,
    freqs: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float = 1e-6,
    *,
    split_half: bool = False,
    rot_dim: int = 0,
) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + epsilon)
    x_norm = (xf * rrms * scale.float()).to(x.dtype)
    if rot_dim and rot_dim != x.shape[-1]:
        rotated = _ref_apply_rope(x_norm[..., :rot_dim], freqs, split_half=split_half)
        return torch.cat((rotated, x_norm[..., rot_dim:]), dim=-1)
    return _ref_apply_rope(x_norm, freqs, split_half=split_half)


def _tol(dtype: torch.dtype, freqs_dtype: torch.dtype) -> float:
    if dtype == torch.bfloat16 or freqs_dtype == torch.bfloat16:
        return 4e-2
    if dtype == torch.float16 or freqs_dtype == torch.float16:
        return 1e-2
    return 1e-4


def _make_shapes(layout: str, b: int, h: int, s: int, d: int, rot_dim: int = 0):
    rot = rot_dim if rot_dim else d
    if layout == "BHND":
        return (b, h, s, d), (b, 1, s, rot // 2, 2, 2)
    return (b, s, h, d), (1, s, 1, rot // 2, 2, 2)


# =============================================================================
# apply_rope* (Interleaved & Split-Half, Single & Paired, Out-of-place & In-place)
# =============================================================================


@pytest.mark.parametrize("split_half", [False, True], ids=["interleaved", "split_half"])
@pytest.mark.parametrize("layout,cfg", [("BHND", (1, 12, 256, 128)), ("BHND", (2, 8, 97, 64)), ("BNHD", (2, 128, 16, 96))])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=["fp16", "bf16", "fp32"])
@pytest.mark.parametrize("freqs_dtype", [torch.float32, torch.float16, torch.bfloat16], ids=["f32", "f16", "bf16"])
def test_apply_rope_matrix(
    mps_device: torch.device,
    split_half: bool,
    layout: str,
    cfg: tuple[int, int, int, int],
    dtype: torch.dtype,
    freqs_dtype: torch.dtype,
) -> None:
    torch.manual_seed(11)
    x_shape, f_shape = _make_shapes(layout, *cfg)
    q = torch.randn(x_shape, device=mps_device, dtype=dtype)
    k = torch.randn(x_shape, device=mps_device, dtype=dtype)
    freqs = torch.randn(f_shape, device=mps_device, dtype=freqs_dtype)

    fn_pair = hari.apply_rope_split_half if split_half else hari.apply_rope
    fn_pair_ip = hari.apply_rope_split_half_ if split_half else hari.apply_rope_
    fn_one = hari.apply_rope_split_half1 if split_half else hari.apply_rope1
    fn_one_ip = hari.apply_rope_split_half1_ if split_half else hari.apply_rope1_

    ref_q = _ref_apply_rope(q, freqs, split_half=split_half)
    ref_k = _ref_apply_rope(k, freqs, split_half=split_half)
    tol = _tol(dtype, freqs_dtype)

    # Paired out-of-place
    oq, ok = fn_pair(q, k, freqs)
    assert verify_close(oq, ref_q, rtol=tol, atol=tol).passed
    assert verify_close(ok, ref_k, rtol=tol, atol=tol).passed

    # Single out-of-place
    o1 = fn_one(q, freqs)
    assert verify_close(o1, ref_q, rtol=tol, atol=tol).passed

    # Paired in-place
    q_ip, k_ip = q.clone(), k.clone()
    rq, rk = fn_pair_ip(q_ip, k_ip, freqs)
    assert rq is q_ip and rk is k_ip
    assert verify_close(q_ip, ref_q, rtol=tol, atol=tol).passed
    assert verify_close(k_ip, ref_k, rtol=tol, atol=tol).passed

    # Single in-place
    q1_ip = q.clone()
    r1 = fn_one_ip(q1_ip, freqs)
    assert r1 is q1_ip
    assert verify_close(q1_ip, ref_q, rtol=tol, atol=tol).passed


# =============================================================================
# rms_rope* (Interleaved & Split-Half, Single & Paired, Out-of-place & In-place)
# =============================================================================


@pytest.mark.parametrize("split_half", [False, True], ids=["interleaved", "split_half"])
@pytest.mark.parametrize(
    "layout,cfg",
    [
        ("BHND", (1, 12, 256, 128)),
        ("BHND", (2, 16, 131, 64)),
        ("BNHD", (2, 128, 16, 128)),
        ("BHND", (1, 4, 64, 256)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("freqs_dtype", [torch.float32, torch.float16, torch.bfloat16], ids=["f32", "f16", "bf16"])
@pytest.mark.parametrize("scale_dtype", [torch.float32, None], ids=["scale_f32", "scale_same"])
def test_rms_rope_matrix(
    mps_device: torch.device,
    split_half: bool,
    layout: str,
    cfg: tuple[int, int, int, int],
    dtype: torch.dtype,
    freqs_dtype: torch.dtype,
    scale_dtype: torch.dtype | None,
) -> None:
    torch.manual_seed(22)
    x_shape, f_shape = _make_shapes(layout, *cfg)
    hd = x_shape[-1]
    sd = dtype if scale_dtype is None else scale_dtype

    q = torch.randn(x_shape, device=mps_device, dtype=dtype)
    k = torch.randn(x_shape, device=mps_device, dtype=dtype)
    freqs = torch.randn(f_shape, device=mps_device, dtype=freqs_dtype)
    qs = torch.randn(hd, device=mps_device, dtype=sd)
    ks = torch.randn(hd, device=mps_device, dtype=sd)

    fn_pair = hari.rms_rope_split_half if split_half else hari.rms_rope
    fn_pair_ip = hari.rms_rope_split_half_ if split_half else hari.rms_rope_
    fn_one = hari.rms_rope_split_half1 if split_half else hari.rms_rope1
    fn_one_ip = hari.rms_rope_split_half1_ if split_half else hari.rms_rope1_

    ref_q = _ref_rms_rope(q, freqs, qs, 1e-6, split_half=split_half)
    ref_k = _ref_rms_rope(k, freqs, ks, 1e-6, split_half=split_half)
    tol = _tol(dtype, freqs_dtype)

    oq, ok = fn_pair(q, k, freqs, qs, ks)
    assert verify_close(oq, ref_q, rtol=tol, atol=tol).passed
    assert verify_close(ok, ref_k, rtol=tol, atol=tol).passed

    o1 = fn_one(q, freqs, qs)
    assert verify_close(o1, ref_q, rtol=tol, atol=tol).passed

    q_ip, k_ip = q.clone(), k.clone()
    rq, rk = fn_pair_ip(q_ip, k_ip, freqs, qs, ks)
    assert rq is q_ip and rk is k_ip
    assert verify_close(q_ip, ref_q, rtol=tol, atol=tol).passed
    assert verify_close(k_ip, ref_k, rtol=tol, atol=tol).passed

    q1_ip = q.clone()
    r1 = fn_one_ip(q1_ip, freqs, qs)
    assert r1 is q1_ip
    assert verify_close(q1_ip, ref_q, rtol=tol, atol=tol).passed


# =============================================================================
# ComfyUI-Specific Edge Cases: Packed-QKV Strided Views, GQA, Partial rot_dim,
# Freqs Trimming, 3D Inputs, In-Place Safety, and Zero-Recompile
# =============================================================================


@pytest.mark.parametrize("split_half", [False, True], ids=["interleaved", "split_half"])
def test_packed_qkv_strided_inplace_leaves_v_untouched(mps_device: torch.device, split_half: bool) -> None:
    """In-place RoPE & RMS-RoPE on packed QKV slices must work zero-copy without touching V."""
    torch.manual_seed(33)
    b, s, h, d = 2, 128, 12, 128
    qkv = torch.randn(b, s, 3 * h, d, device=mps_device, dtype=torch.bfloat16)
    v_orig = qkv[:, :, 2 * h :, :].clone()
    q_ref_in = qkv[:, :, :h, :].clone()
    k_ref_in = qkv[:, :, h : 2 * h, :].clone()
    freqs = torch.randn(1, s, 1, d // 2, 2, 2, device=mps_device, dtype=torch.float32)
    qs = torch.randn(d, device=mps_device, dtype=torch.bfloat16)
    ks = torch.randn(d, device=mps_device, dtype=torch.bfloat16)

    q_view = qkv[:, :, :h, :]
    k_view = qkv[:, :, h : 2 * h, :]
    assert not q_view.is_contiguous() and not k_view.is_contiguous()

    fn = hari.rms_rope_split_half_ if split_half else hari.rms_rope_
    fn(q_view, k_view, freqs, qs, ks)
    torch.mps.synchronize()

    assert torch.equal(qkv[:, :, 2 * h :, :], v_orig)
    assert verify_close(q_view, _ref_rms_rope(q_ref_in, freqs, qs, split_half=split_half), rtol=4e-2, atol=4e-2).passed
    assert verify_close(k_view, _ref_rms_rope(k_ref_in, freqs, ks, split_half=split_half), rtol=4e-2, atol=4e-2).passed


def test_gqa_different_head_counts(mps_device: torch.device) -> None:
    torch.manual_seed(44)
    q = torch.randn(2, 32, 64, 128, device=mps_device, dtype=torch.bfloat16)
    k = torch.randn(2, 8, 64, 128, device=mps_device, dtype=torch.bfloat16)
    freqs = torch.randn(2, 1, 64, 64, 2, 2, device=mps_device, dtype=torch.float32)
    qs = torch.randn(128, device=mps_device, dtype=torch.float32)
    ks = torch.randn(128, device=mps_device, dtype=torch.float32)

    oq, ok = hari.rms_rope(q, k, freqs, qs, ks)
    assert oq.shape == q.shape and ok.shape == k.shape
    assert verify_close(oq, _ref_rms_rope(q, freqs, qs), rtol=4e-2, atol=4e-2).passed
    assert verify_close(ok, _ref_rms_rope(k, freqs, ks), rtol=4e-2, atol=4e-2).passed

    # Also test k_scale=None defaults to q_scale
    oq2, ok2 = hari.rms_rope(q, k, freqs, qs)
    assert verify_close(ok2, _ref_rms_rope(k, freqs, qs), rtol=4e-2, atol=4e-2).passed


@pytest.mark.parametrize("inplace", [False, True], ids=["out_of_place", "inplace"])
def test_partial_rot_dim_split_half(mps_device: torch.device, inplace: bool) -> None:
    torch.manual_seed(55)
    b, h, s, d, rot_dim = 2, 8, 64, 128, 64
    q = torch.randn(b, h, s, d, device=mps_device, dtype=torch.float16)
    k = torch.randn(b, h, s, d, device=mps_device, dtype=torch.float16)
    freqs = torch.randn(b, 1, s, rot_dim // 2, 2, 2, device=mps_device, dtype=torch.float32)
    qs = torch.randn(d, device=mps_device, dtype=torch.float16)
    ks = torch.randn(d, device=mps_device, dtype=torch.float16)

    ref_q = _ref_rms_rope(q, freqs, qs, split_half=True, rot_dim=rot_dim)
    ref_k = _ref_rms_rope(k, freqs, ks, split_half=True, rot_dim=rot_dim)

    if inplace:
        oq, ok = hari.rms_rope_split_half_(q, k, freqs, qs, ks, rot_dim=rot_dim)
    else:
        oq, ok = hari.rms_rope_split_half(q, k, freqs, qs, ks, rot_dim=rot_dim)
    assert verify_close(oq, ref_q, rtol=1e-2, atol=1e-2).passed
    assert verify_close(ok, ref_k, rtol=1e-2, atol=1e-2).passed


def test_freqs_trimming_and_3d_input(mps_device: torch.device) -> None:
    torch.manual_seed(66)
    # Excess sequence length in freqs_cis is trimmed cleanly
    q = torch.randn(1, 8, 48, 64, device=mps_device, dtype=torch.float16)
    freqs_long = torch.randn(1, 1, 96, 32, 2, 2, device=mps_device, dtype=torch.float32)
    out = hari.apply_rope1(q, freqs_long)
    assert verify_close(out, _ref_apply_rope(q, freqs_long), rtol=1e-2, atol=1e-2).passed

    # 3D input (S, H, D) like Trellis
    x3 = torch.randn(64, 8, 64, device=mps_device, dtype=torch.float16)
    f5 = torch.randn(64, 1, 32, 2, 2, device=mps_device, dtype=torch.float32)
    out3 = hari.apply_rope1(x3, f5)
    assert out3.shape == x3.shape
    assert verify_close(out3, _ref_apply_rope(x3, f5), rtol=1e-2, atol=1e-2).passed

    # Paired apply_rope with different sequence lengths trims independently
    k_long = torch.randn(1, 8, 72, 64, device=mps_device, dtype=torch.float16)
    oq, ok = hari.apply_rope(q, k_long, freqs_long)
    assert oq.shape == q.shape and ok.shape == k_long.shape
    assert verify_close(oq, _ref_apply_rope(q, freqs_long), rtol=1e-2, atol=1e-2).passed
    assert verify_close(ok, _ref_apply_rope(k_long, freqs_long), rtol=1e-2, atol=1e-2).passed

    # 2D (2, 2) broadcast freqs_cis for split-half
    f2 = torch.randn(2, 2, device=mps_device, dtype=torch.float32)
    out_2d = hari.apply_rope_split_half1(q, f2)
    ref_2d = _ref_apply_rope(q, f2.view(1, 1, 1, 1, 2, 2), split_half=True)
    assert verify_close(out_2d, ref_2d, rtol=1e-2, atol=1e-2).passed


def test_inplace_safety_checks(mps_device: torch.device) -> None:
    q = torch.randn(1, 4, 16, 64, device=mps_device, dtype=torch.float16)
    freqs = torch.randn(1, 1, 16, 32, 2, 2, device=mps_device, dtype=torch.float32)

    # 1. Aliasing Q and K
    with pytest.raises(ValueError, match="non-overlapping"):
        hari.apply_rope_(q, q, freqs)

    # 2. Expanded view with internal overlap
    q_exp = q[:, :1].expand(1, 4, 16, 64)
    with pytest.raises(ValueError, match="internal overlap"):
        hari.apply_rope1_(q_exp, freqs)

    # 3. Autograd tensor rejected
    q_grad = q.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="autograd"):
        hari.apply_rope1_(q_grad, freqs)


def test_rope_zero_recompile(mps_device: torch.device) -> None:
    compile_rope_kernel.cache_clear()
    compile_rms_rope_kernel.cache_clear()
    for shape in [(1, 8, 32, 64), (2, 16, 128, 128), (1, 4, 97, 192)]:
        q = torch.randn(*shape, device=mps_device, dtype=torch.bfloat16)
        k = torch.randn(*shape, device=mps_device, dtype=torch.bfloat16)
        f = torch.randn(1, 1, shape[2], shape[3] // 2, 2, 2, device=mps_device, dtype=torch.float32)
        s = torch.randn(shape[3], device=mps_device, dtype=torch.bfloat16)
        hari.apply_rope(q, k, f)
        hari.rms_rope(q, k, f, s, s)
    assert compile_rope_kernel.cache_info().misses == 1
    assert compile_rms_rope_kernel.cache_info().misses == 1
