"""Tests for P3 Attention Family: Metal 3 FlashAttn, Decode/TreeMerge, INT8 SageAttn, NA2D/3D, Sparse."""

import json
import math

import pytest
import torch
import torch.nn.functional as F

import hari
from hari.ops.attention import (
    compile_block_int8_quant_kernel,
    compile_decode_split_kernel,
    compile_int8_attention_kernel,
    compile_metal3_attention_kernel,
    compile_na3d_kernel,
    compile_na3d_smem_kernel,
    compile_sparse_mpp_attention_kernel,
    compile_tree_merge_kernel,
)
from hari.runtime import MetalDynamicKernel, ShaderExportSpec, has_metal4_support


def _ref_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = False,
    window_size: int | tuple[int, int] | None = None,
    sink_tokens: int = 0,
    key_padding_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, hq, lq, dk = q.shape
    hkv = k.shape[1]
    lk = k.shape[2]
    qf = q.detach().cpu().float()
    kf = k.repeat_interleave(hq // hkv, dim=1).detach().cpu().float()
    vf = v.repeat_interleave(hq // hkv, dim=1).detach().cpu().float()
    scores = (qf @ kf.transpose(-2, -1)) / math.sqrt(dk)

    qi = torch.arange(lq)[:, None] + (lk - lq if (is_causal or window_size is not None) else 0)
    ki = torch.arange(lk)[None, :]
    mask = torch.ones((b, 1, lq, lk), dtype=torch.bool)
    if is_causal:
        mask &= (ki <= qi)[None, None, :, :]
    if window_size is not None:
        if isinstance(window_size, int):
            wl, wr = (window_size - 1, -1) if is_causal else (window_size, window_size)
        else:
            wl, wr = window_size
        in_win = torch.ones((lq, lk), dtype=torch.bool)
        if wl >= 0:
            in_win &= (ki >= (qi - wl).clamp(min=0)) | (ki < sink_tokens)
        if wr >= 0:
            in_win &= (ki <= qi + wr)
        mask &= in_win[None, None, :, :]
    if key_padding_mask is not None:
        mask &= key_padding_mask.detach().cpu()[:, None, None, :]

    scores = scores.masked_fill(~mask, float("-inf"))
    all_masked = ~mask.any(dim=-1, keepdim=True)
    lse = torch.where(all_masked.squeeze(-1), torch.full((b, hq, lq), -1e20), torch.logsumexp(scores, dim=-1))
    probs = torch.where(all_masked, torch.zeros_like(scores), F.softmax(scores, dim=-1))
    out = (probs @ vf).to(q.dtype)
    return out, lse


# =============================================================================
# P3.1 — General FlashAttention (Odd Head Dims, Masks, Metal 3 Portable Engine)
# =============================================================================


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("metal4", [False, True])
@pytest.mark.parametrize(
    "shape_cfg",
    [
        (2, 8, 2, 70, 95, 64, 64),
        (1, 8, 4, 64, 128, 128, 128),
        (1, 8, 2, 50, 77, 192, 128),
        (2, 4, 2, 45, 65, 80, 72),
    ],
)
def test_p3_1_general_flash_attention_m3_and_odd_dim(
    dtype: torch.dtype, metal4: bool, shape_cfg: tuple[int, ...]
) -> None:
    if metal4 and not has_metal4_support():
        pytest.skip("Metal 4 not available")
    torch.manual_seed(10)
    b, hq, hkv, lq, lk, dk, dv = shape_cfg
    q = torch.randn(b, hq, lq, dk, device="mps", dtype=dtype) * 0.2
    k = torch.randn(b, hkv, lk, dk, device="mps", dtype=dtype) * 0.2
    v = torch.randn(b, hkv, lk, dv, device="mps", dtype=dtype) * 0.2

    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    for is_causal, win, sink in [(False, None, 0), (True, None, 0), (True, 16, 4)]:
        out = hari.flash_attention(
            q, k, v, is_causal=is_causal, window_size=win, sink_tokens=sink, metal4=metal4
        )
        ref, _ = _ref_attention(q, k, v, is_causal=is_causal, window_size=win, sink_tokens=sink)
        assert out.shape == (b, hq, lq, dv)
        torch.testing.assert_close(out.cpu(), ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("mask_kind", ["prefix", "holes", "sdpa_bool_4d", "sdpa_float_4d"])
def test_p3_1_key_padding_and_attn_mask(mask_kind: str) -> None:
    torch.manual_seed(20)
    b, hq, hkv, lq, lk, d = 3, 8, 2, 64, 96, 128
    dtype = torch.bfloat16
    q = torch.randn(b, hq, lq, d, device="mps", dtype=dtype) * 0.2
    k = torch.randn(b, hkv, lk, d, device="mps", dtype=dtype) * 0.2
    v = torch.randn(b, hkv, lk, d, device="mps", dtype=dtype) * 0.2

    if mask_kind == "prefix":
        km = torch.zeros(b, lk, device="mps", dtype=torch.bool)
        km[0, :77] = True
        km[1, :45] = True
        km[2, :96] = True
        out = hari.flash_attention(q, k, v, key_padding_mask=km)
        ref, _ = _ref_attention(q, k, v, key_padding_mask=km)
    elif mask_kind == "holes":
        km = torch.ones(b, lk, device="mps", dtype=torch.bool)
        km[0, :20] = False
        km[1, 15:40] = False
        km[2, 60:] = False
        out = hari.flash_attention(q, k, v, key_padding_mask=km)
        ref, _ = _ref_attention(q, k, v, key_padding_mask=km)
    elif mask_kind == "sdpa_bool_4d":
        km = torch.zeros(b, 1, 1, lk, device="mps", dtype=torch.bool)
        km[0, :, :, :50] = True
        km[1, :, :, :80] = True
        km[2, :, :, :32] = True
        out = hari.flash_attention(q, k, v, attn_mask=km)
        ref, _ = _ref_attention(q, k, v, key_padding_mask=km.reshape(b, lk))
    else:
        bias = torch.randn(b, 1, lq, lk, device="mps", dtype=dtype) * 0.4
        out = hari.flash_attention(q, k, v, attn_mask=bias)
        ref = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, enable_gqa=True).cpu()

    torch.testing.assert_close(out.cpu(), ref, atol=2e-2, rtol=2e-2)


# =============================================================================
# P3.2 — Split-KV Flash Decoding & Tree Merge
# =============================================================================


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "cfg",
    [
        (1, 32, 8, 1, 1024, 128, 128, False, None, 0),
        (2, 16, 4, 4, 640, 64, 64, True, None, 0),
        (1, 16, 2, 1, 900, 192, 128, False, None, 0),
        (1, 8, 4, 3, 512, 256, 256, True, 64, 4),
        (2, 8, 2, 2, 300, 80, 72, True, None, 0),
    ],
)
def test_p3_2_split_kv_decode(dtype: torch.dtype, cfg: tuple) -> None:
    torch.manual_seed(30)
    b, hq, hkv, lq, lk, dk, dv, causal, win, sink = cfg
    q = torch.randn(b, hq, lq, dk, device="mps", dtype=dtype) * 0.2
    k = torch.randn(b, hkv, lk, dk, device="mps", dtype=dtype) * 0.2
    v = torch.randn(b, hkv, lk, dv, device="mps", dtype=dtype) * 0.2

    out, lse = hari.flash_attention_decode(
        q, k, v, is_causal=causal, window_size=win, sink_tokens=sink, return_lse=True
    )
    ref, ref_lse = _ref_attention(q, k, v, is_causal=causal, window_size=win, sink_tokens=sink)
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out.cpu(), ref, atol=tol, rtol=tol)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=2e-2, rtol=2e-2)


def test_p3_2_decode_kv_seqlens_and_tree_merge() -> None:
    torch.manual_seed(31)
    b, hq, hkv, lq, lk_cap, d = 3, 16, 4, 2, 768, 128
    q = torch.randn(b, hq, lq, d, device="mps", dtype=torch.bfloat16) * 0.2
    k = torch.randn(b, hkv, lk_cap, d, device="mps", dtype=torch.bfloat16) * 0.2
    v = torch.randn(b, hkv, lk_cap, d, device="mps", dtype=torch.bfloat16) * 0.2
    lens = torch.tensor([111, 512, 768], device="mps", dtype=torch.int32)

    out = hari.decode_gqa(q, k, v, is_causal=True, kv_seqlens=lens)
    for bi in range(b):
        kl = int(lens[bi].item())
        ref, _ = _ref_attention(q[bi : bi + 1], k[bi : bi + 1, :, :kl], v[bi : bi + 1, :, :kl], is_causal=True)
        torch.testing.assert_close(out[bi : bi + 1].cpu(), ref, atol=2e-2, rtol=2e-2)

    for dt in (torch.float16, torch.bfloat16, torch.float32):
        parts = torch.randn(2, 4, 7, 160, device="mps", dtype=torch.float32)
        lses = torch.randn(2, 4, 7, device="mps", dtype=torch.float32) * 2.5
        merged, mlse = hari.tree_merge(parts, lses, out_dtype=dt, return_lse=True)
        w = F.softmax(lses.cpu(), dim=-1)
        ref_m = (parts.cpu() * w.unsqueeze(-1)).sum(dim=-2).to(dt)
        ref_l = torch.logsumexp(lses.cpu(), dim=-1)
        tol = 2e-2 if dt == torch.bfloat16 else (5e-3 if dt == torch.float16 else 1e-4)
        torch.testing.assert_close(merged.cpu(), ref_m, atol=tol, rtol=tol)
        torch.testing.assert_close(mlse.cpu(), ref_l, atol=1e-4, rtol=1e-4)


# =============================================================================
# P3.3 — Metal 4 Native INT8 Attention (SageAttention)
# =============================================================================


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "cfg",
    [
        (2, 8, 2, 128, 128, 64, 64, False, None, 0, False, "int8"),
        (1, 8, 4, 150, 170, 128, 128, True, None, 0, True, "int8"),
        (1, 8, 2, 128, 128, 128, 128, True, 32, 4, False, "none"),
        (1, 4, 2, 128, 128, 256, 256, False, None, 0, True, "int8"),
        (1, 4, 2, 90, 110, 192, 128, False, None, 0, False, "int8"),
        (1, 4, 4, 70, 70, 80, 80, False, None, 0, False, "int8"),
    ],
)
def test_p3_3_int8_attention(dtype: torch.dtype, cfg: tuple) -> None:
    torch.manual_seed(40)
    b, hq, hkv, lq, lk, dk, dv, causal, win, sink, had, pvq = cfg
    q = torch.randn(b, hq, lq, dk, device="mps", dtype=dtype) * 0.4
    k = torch.randn(b, hkv, lk, dk, device="mps", dtype=dtype) * 0.4 + 0.5
    v = torch.randn(b, hkv, lk, dv, device="mps", dtype=dtype) * 0.4

    out = hari.int8_attention(
        q, k, v, is_causal=causal, window_size=win, sink_tokens=sink, hadamard=had, pv_quant=pvq
    )
    ref = hari.flash_attention(q, k, v, is_causal=causal, window_size=win, sink_tokens=sink)
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.998, f"INT8 attention cosine too low: {cos}"

    if has_metal4_support() and lq == 128 and dk == 128 and dv == 128:
        pre = hari.prequantize_int8_attention(q, k, v, hadamard=had, pv_quant=pvq)
        out_pre = hari.int8_attention(pre, is_causal=causal, window_size=win, sink_tokens=sink)
        torch.testing.assert_close(out_pre.cpu(), out.cpu(), atol=1e-4, rtol=1e-4)


# =============================================================================
# P3.4 — Neighborhood Attention (NA2D / NA3D) & Window Attention
# =============================================================================


def _ref_na3d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kernel_size: tuple[int, int, int],
    dilation: tuple[int, int, int] = (1, 1, 1),
    is_causal: tuple[bool, bool, bool] = (False, False, False),
) -> torch.Tensor:
    b, t, h, w, hq, d = q.shape
    hkv = k.shape[4]
    qf = q.detach().cpu().float()
    kf = k.repeat_interleave(hq // hkv, dim=4).detach().cpu().float()
    vf = v.repeat_interleave(hq // hkv, dim=4).detach().cpu().float()
    out = torch.zeros_like(qf)
    sc = 1.0 / math.sqrt(d)

    def _coords(i: int, length: int, ks: int, dil: int, causal: bool) -> list[int]:
        if causal:
            sb = min(ks - 1, i // dil)
            return [i - s * dil for s in range(sb, -1, -1)]
        rem = i % dil
        ni = i // dil
        len_d = (length - rem + dil - 1) // dil
        eff_k = min(ks, len_d)
        ns = max(0, min(ni - ks // 2, len_d - eff_k))
        return [rem + (ns + s) * dil for s in range(eff_k)]

    for z in range(t):
        ts = _coords(z, t, kernel_size[0], dilation[0], is_causal[0])
        for y in range(h):
            hs = _coords(y, h, kernel_size[1], dilation[1], is_causal[1])
            for x in range(w):
                ws = _coords(x, w, kernel_size[2], dilation[2], is_causal[2])
                kn = kf[:, ts][:, :, hs][:, :, :, ws].reshape(b, -1, hq, d)
                vn = vf[:, ts][:, :, hs][:, :, :, ws].reshape(b, -1, hq, d)
                scores = torch.einsum("bhd,bnhd->bhn", qf[:, z, y, x], kn) * sc
                out[:, z, y, x] = torch.einsum("bhn,bnhd->bhd", F.softmax(scores, dim=-1), vn)
    return out.to(q.dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "cfg",
    [
        (1, 4, 6, 8, 4, 2, 64, (3, 3, 3), (1, 1, 1), (False, False, False)),
        (1, 5, 7, 9, 4, 4, 128, (3, 5, 5), (1, 2, 2), (True, False, False)),
        (2, 3, 5, 6, 4, 2, 80, (3, 3, 5), (1, 1, 1), (True, True, True)),
    ],
)
def test_p3_4_na3d_exact(dtype: torch.dtype, cfg: tuple) -> None:
    torch.manual_seed(50)
    b, t, h, w, hq, hkv, d, ks, dil, causal = cfg
    q = torch.randn(b, t, h, w, hq, d, device="mps", dtype=dtype) * 0.2
    k = torch.randn(b, t, h, w, hkv, d, device="mps", dtype=dtype) * 0.2
    v = torch.randn(b, t, h, w, hkv, d, device="mps", dtype=dtype) * 0.2
    out = hari.na3d(q, k, v, ks, dilation=dil, is_causal=causal)
    ref = _ref_na3d(q, k, v, ks, dil, causal)
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out.cpu(), ref, atol=tol, rtol=tol)


def test_p3_4_na2d_and_window_attention() -> None:
    torch.manual_seed(51)
    q2 = torch.randn(2, 10, 12, 8, 64, device="mps", dtype=torch.bfloat16) * 0.2
    k2 = torch.randn(2, 10, 12, 4, 64, device="mps", dtype=torch.bfloat16) * 0.2
    v2 = torch.randn(2, 10, 12, 4, 64, device="mps", dtype=torch.bfloat16) * 0.2

    o2 = hari.na2d(q2, k2, v2, (5, 5), is_causal=(False, True))
    r2 = _ref_na3d(q2.unsqueeze(1), k2.unsqueeze(1), v2.unsqueeze(1), (1, 5, 5), (1, 1, 1), (False, False, True)).squeeze(1)
    torch.testing.assert_close(o2.cpu(), r2, atol=2e-2, rtol=2e-2)

    # Non-divisible 2D + shifted window
    ow_shift = hari.window_attention(q2, k2, v2, window_size=(4, 4), shift_size=(2, 2))
    assert ow_shift.shape == q2.shape and torch.isfinite(ow_shift).all()

    # Exact clean 2D window check against per-window SDPA
    qw = torch.randn(1, 16, 16, 8, 64, device="mps", dtype=torch.float16) * 0.2
    kw = torch.randn(1, 16, 16, 8, 64, device="mps", dtype=torch.float16) * 0.2
    vw = torch.randn(1, 16, 16, 8, 64, device="mps", dtype=torch.float16) * 0.2
    ow = hari.window_attention(qw, kw, vw, window_size=(8, 8))
    ref_tl = F.scaled_dot_product_attention(
        qw[:, :8, :8].reshape(1, 64, 8, 64).transpose(1, 2),
        kw[:, :8, :8].reshape(1, 64, 8, 64).transpose(1, 2),
        vw[:, :8, :8].reshape(1, 64, 8, 64).transpose(1, 2),
    ).transpose(1, 2).reshape(1, 8, 8, 8, 64)
    torch.testing.assert_close(ow[:, :8, :8].cpu(), ref_tl.cpu(), atol=5e-3, rtol=5e-3)

    # 3D window attention
    q3 = torch.randn(1, 4, 8, 8, 4, 64, device="mps", dtype=torch.bfloat16) * 0.2
    k3 = torch.randn(1, 4, 8, 8, 4, 64, device="mps", dtype=torch.bfloat16) * 0.2
    v3 = torch.randn(1, 4, 8, 8, 4, 64, device="mps", dtype=torch.bfloat16) * 0.2
    ow3 = hari.window_attention(q3, k3, v3, window_size=(2, 4, 4), shift_size=(1, 2, 2))
    assert ow3.shape == q3.shape and torch.isfinite(ow3).all()


# =============================================================================
# P3.5 — Block-Sparse, VSA2 & Sol-Attn
# =============================================================================


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_causal", [False, True])
def test_p3_5_vsa2_all_blocks_matches_dense(dtype: torch.dtype, is_causal: bool) -> None:
    torch.manual_seed(60)
    b, hq, hkv, lq, lk, d = 2, 8, 2, 150, 170, 128
    q = torch.randn(b, hq, lq, d, device="mps", dtype=dtype) * 0.2
    k = torch.randn(b, hkv, lk, d, device="mps", dtype=dtype) * 0.2
    v = torch.randn(b, hkv, lk, d, device="mps", dtype=dtype) * 0.2
    num_kb = (lk + 63) // 64
    out = hari.vsa2_attn(q, k, v, top_k=num_kb, is_causal=is_causal)
    ref = hari.flash_attention(q, k, v, is_causal=is_causal)
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out.cpu(), ref.cpu(), atol=tol, rtol=tol)


@pytest.mark.parametrize("is_causal", [False, True])
def test_p3_5_vsa2_and_sol_pooled_tail_parity(is_causal: bool) -> None:
    torch.manual_seed(61)
    b, hq, hkv, l, d = 2, 8, 2, 384, 128
    q = torch.randn(b, hq, l, d, device="mps", dtype=torch.bfloat16) * 0.25
    k = torch.randn(b, hkv, l, d, device="mps", dtype=torch.bfloat16) * 0.25
    v = torch.randn(b, hkv, l, d, device="mps", dtype=torch.bfloat16) * 0.25

    o_vsa_m4 = hari.vsa2_attn(q, k, v, top_k=2, is_causal=is_causal, compress_unselected=True, metal4=True)
    o_vsa_m3 = hari.vsa2_attn(q, k, v, top_k=2, is_causal=is_causal, compress_unselected=True, metal4=False)
    torch.testing.assert_close(o_vsa_m4.cpu(), o_vsa_m3.cpu(), atol=2e-2, rtol=2e-2)

    o_sol_m4 = hari.sol_attn(q, k, v, top_p=0.55, min_blocks=2, is_causal=is_causal, use_pooled_tail=True, metal4=True)
    o_sol_m3 = hari.sol_attn(q, k, v, top_p=0.55, min_blocks=2, is_causal=is_causal, use_pooled_tail=True, metal4=False)
    torch.testing.assert_close(o_sol_m4.cpu(), o_sol_m3.cpu(), atol=2e-2, rtol=2e-2)

    # Explicit tau threshold mode
    o_tau = hari.sol_attn(q, k, v, tau=0.2, min_blocks=1, is_causal=is_causal, use_pooled_tail=True)
    assert o_tau.shape == q.shape and torch.isfinite(o_tau).all()


# =============================================================================
# Zero-Recompile & ShaderExportSpec Roundtrip for All P3 Kernels
# =============================================================================


def test_p3_zero_recompile_and_export_spec() -> None:
    # Verify standalone MSL JSON export & reload across Metal 3 & Metal 4 P3 kernels
    k_m3, _ = compile_metal3_attention_kernel(64, 64, dtype="float16", has_key_mask=False)
    k_dec = compile_decode_split_kernel(128, 128, dtype="bfloat16", q_per_tg=4, warps=4)
    k_tm = compile_tree_merge_kernel("bfloat16", return_lse=True)
    k_na = compile_na3d_smem_kernel(64, dtype="bfloat16")
    k_na_gen = compile_na3d_kernel(64, dtype="bfloat16")
    k_qblk = compile_block_int8_quant_kernel("bfloat16", hadamard=True, sub_mean=True)

    for k in (k_m3, k_dec, k_tm, k_na, k_na_gen, k_qblk):
        spec_d = json.loads(json.dumps(k.export_spec().to_dict()))
        reloaded = MetalDynamicKernel.from_spec(ShaderExportSpec.from_dict(spec_d))
        assert reloaded.kernel_name == k.kernel_name
        assert not reloaded.requires_metal4

    if has_metal4_support():
        k_i8, _ = compile_int8_attention_kernel(128, 128, out_dtype="bfloat16", pv_quant="int8", masked=False)
        k_sp, _ = compile_sparse_mpp_attention_kernel(128, 128, dtype="bfloat16", has_pooled_tail=True)
        for k in (k_i8, k_sp):
            spec_d = json.loads(json.dumps(k.export_spec().to_dict()))
            reloaded = MetalDynamicKernel.from_spec(ShaderExportSpec.from_dict(spec_d))
            assert reloaded.kernel_name == k.kernel_name
            assert reloaded.requires_metal4

    # Verify zero recompilation when sequence lengths & batch sizes change
    q1 = torch.randn(1, 8, 128, 128, device="mps", dtype=torch.bfloat16) * 0.2
    _ = hari.flash_attention(q1, q1, q1, metal4=False)
    _ = hari.flash_attention_decode(q1[:, :, :1], q1, q1)
    _ = hari.int8_attention(q1, q1, q1)
    _ = hari.vsa2_attn(q1, q1, q1, top_k=2, compress_unselected=True)

    misses_before = (
        compile_metal3_attention_kernel.cache_info().misses,
        compile_decode_split_kernel.cache_info().misses,
        compile_tree_merge_kernel.cache_info().misses,
        compile_int8_attention_kernel.cache_info().misses,
        compile_sparse_mpp_attention_kernel.cache_info().misses,
    )

    for (b, l) in [(2, 192), (1, 256)]:
        qx = torch.randn(b, 8, l, 128, device="mps", dtype=torch.bfloat16) * 0.2
        _ = hari.flash_attention(qx, qx, qx, metal4=False)
        _ = hari.flash_attention_decode(qx[:, :, :1], qx, qx)
        _ = hari.int8_attention(qx, qx, qx)
        _ = hari.vsa2_attn(qx, qx, qx, top_k=2, compress_unselected=True)

    misses_after = (
        compile_metal3_attention_kernel.cache_info().misses,
        compile_decode_split_kernel.cache_info().misses,
        compile_tree_merge_kernel.cache_info().misses,
        compile_int8_attention_kernel.cache_info().misses,
        compile_sparse_mpp_attention_kernel.cache_info().misses,
    )
    assert misses_after == misses_before
