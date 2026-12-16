"""Tests for P0 runtime infrastructure: cached meta buffers, device capabilities, and MSL export."""

import json

import torch

import hari
from hari.bench import verify_close
from hari.ops.norm import compile_adaln_kernel, compile_group_norm_silu_pad3d_kernel
from hari.ops.rope import compile_rms_rope_kernel
from hari.runtime import (
    MetalDynamicKernel,
    ShaderExportSpec,
    cached_float32_meta,
    cached_int32_meta,
    get_system_info,
    has_metal4_support,
    has_mpp_int4_support,
    metal_family,
    prep_adaln_modulation,
)


def test_cached_meta_buffers(mps_device: torch.device) -> None:
    m1 = cached_int32_meta(128, 4096, 128, 0)
    m2 = cached_int32_meta(128, 4096, 128, 0)
    assert m1 is m2
    assert m1.device.type == "mps" and m1.dtype == torch.int32
    assert m1.cpu().tolist() == [128, 4096, 128, 0]

    f1 = cached_float32_meta(1e-6, 0.0)
    f2 = cached_float32_meta(1e-6, 0.0)
    assert f1 is f2
    assert f1.device.type == "mps" and f1.dtype == torch.float32


def test_device_capability_queries() -> None:
    info = get_system_info()
    assert metal_family() in ("metal3", "metal4")
    assert info.metal_family == metal_family()
    if has_metal4_support():
        assert info.metal_family == "metal4"
        assert isinstance(has_mpp_int4_support(), bool)


def test_prep_adaln_modulation_grouping(mps_device: torch.device) -> None:
    x = torch.randn(2, 16, 64, device=mps_device, dtype=torch.bfloat16)

    # Groupable: (2, 1, 64) -> 2 distinct rows, group=16
    s_grp = torch.randn(2, 1, 64, device=mps_device, dtype=torch.bfloat16)
    flat, grp = prep_adaln_modulation(s_grp, x, 32, 64)
    assert flat.shape == (2, 64) and grp == 16

    # Groupable: (64,) -> 1 distinct row, group=32
    s_1d = torch.randn(64, device=mps_device, dtype=torch.bfloat16)
    flat1, grp1 = prep_adaln_modulation(s_1d, x, 32, 64)
    assert flat1.shape == (1, 64) and grp1 == 32

    # Non-groupable: (1, 16, 64) over (2, 16, 64) -> falls back to materialized (32, 64), group=1
    s_ng = torch.randn(1, 16, 64, device=mps_device, dtype=torch.bfloat16)
    flat_ng, grp_ng = prep_adaln_modulation(s_ng, x, 32, 64)
    assert flat_ng.shape == (32, 64) and grp_ng == 1


def test_shader_export_spec_roundtrip_metal3(mps_device: torch.device) -> None:
    """Exported Metal 3 shader JSON reloads via torch.mps.compile_shader without TileLang."""
    k = compile_adaln_kernel("bfloat16", subtract_mean=False, threads=256)
    assert not k.requires_metal4

    spec = k.export_spec()
    payload = json.dumps(spec.to_dict())
    reloaded_spec = ShaderExportSpec.from_dict(json.loads(payload))
    assert reloaded_spec == spec

    k_reloaded = MetalDynamicKernel.from_spec(reloaded_spec)
    assert k_reloaded.kernel_name == k.kernel_name
    assert not k_reloaded.requires_metal4

    rows, cols = 64, 512
    x = torch.randn(rows, cols, device=mps_device, dtype=torch.bfloat16)
    sc = torch.randn(1, cols, device=mps_device, dtype=torch.bfloat16)
    sh = torch.randn(1, cols, device=mps_device, dtype=torch.bfloat16)
    y_orig = hari.rms_adaln(x, sc, sh)
    y_reloaded = torch.empty_like(x)

    meta = cached_int32_meta(rows, cols, rows, rows, rows, 0)
    fmeta = cached_float32_meta(1e-6, 0.0)
    k_reloaded.launch(x, sc, sh, y_reloaded, meta, fmeta, grid=(rows, 1, 1))
    torch.mps.synchronize()
    assert torch.equal(y_orig, y_reloaded)


def test_shader_export_spec_roundtrip_rms_rope(mps_device: torch.device) -> None:
    k = compile_rms_rope_kernel("float16", "float32", "float32", split_half=True, paired=False, inplace=False)
    spec = k.export_spec()
    assert not spec.requires_metal4
    k2 = MetalDynamicKernel.from_spec(ShaderExportSpec.from_dict(spec.to_dict()))

    q = torch.randn(1, 8, 32, 64, device=mps_device, dtype=torch.float16)
    freqs = torch.randn(1, 1, 32, 32, 2, 2, device=mps_device, dtype=torch.float32)
    scale = torch.randn(64, device=mps_device, dtype=torch.float32)

    ref = hari.rms_rope_split_half1(q, freqs, scale)
    out = torch.empty_like(q)
    sx = q.stride()
    so = out.stride()
    sf = (0, 0, freqs.stride(2), freqs.stride(3), freqs.stride(4), freqs.stride(5))
    meta = cached_int32_meta(
        32, 64, 64,
        sx[0], sx[1], sx[2], sx[3],
        so[0], so[1], so[2], so[3],
        sf[0], sf[1], sf[2], sf[3], sf[4], sf[5],
        0, 0, 0,
    )
    fmeta = cached_float32_meta(1e-6, 0.0)
    k2.launch(q, freqs, scale, out, meta, fmeta, grid=(8, 8, 1))
    torch.mps.synchronize()
    assert verify_close(out, ref, rtol=1e-5, atol=1e-5).passed


def test_shader_export_spec_roundtrip_dead_param_elimination(mps_device: torch.device) -> None:
    """Export/reload preserves buffer permutation when TVM drops an unused buffer parameter."""
    k = compile_group_norm_silu_pad3d_kernel(
        "float16", do_norm=True, has_bias=False, param_dtype="float32", silu=False, zero_pad=False, threads=128
    )
    assert "B_arr" in k.python_params
    assert "B_arr" not in k.msl_params
    assert len(k._perm) == len(k.msl_params) < len(k.python_params)

    spec = k.export_spec()
    k2 = MetalDynamicKernel.from_spec(ShaderExportSpec.from_dict(json.loads(json.dumps(spec.to_dict()))))
    assert k2.reordered
    assert k2._perm == k._perm

    x = torch.randn(1, 128, 2, 8, 8, device=mps_device, dtype=torch.float16).contiguous(
        memory_format=torch.channels_last_3d
    )
    w = torch.randn(128, device=mps_device, dtype=torch.float32)
    ref = hari.group_norm_silu_pad3d(x, w, None, 32, 1e-6, (1, 1, 1, 1, 0), silu=False)
    stats = hari.group_norm_stats3d(x, 32, 1e-6)
    out = torch.empty((1, 128, 2, 10, 10), device=mps_device, dtype=torch.float16, memory_format=torch.channels_last_3d)
    meta = cached_int32_meta(1, 128, 2, 8, 8, 32, 4, 1, 1, 1, 1, 0, 2, 10, 10, 10)
    ostride = cached_int32_meta(out.stride(0), out.stride(2), out.stride(3), out.stride(4))
    dummy_b = torch.empty(1, device=mps_device, dtype=torch.float32)
    k2.launch(x, stats, w, dummy_b, out, meta, ostride, grid=(1, 10, 2))
    torch.mps.synchronize()
    assert torch.equal(out, ref)
