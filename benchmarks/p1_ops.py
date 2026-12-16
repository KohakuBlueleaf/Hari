"""Benchmark P1 Metal 3 memory-bound DiT & VAE kernels vs PyTorch MPS / comfy-kitchen eager."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from rich.console import Console
from rich.panel import Panel

import hari
from hari.bench import (
    BenchMetrics,
    benchmark_op,
    print_results,
    save_results_json,
    verify_close,
)
from hari.runtime import get_system_info, require_mps


# =============================================================================
# Eager PyTorch / comfy-kitchen Reference Baselines
# =============================================================================


def _eager_adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.layer_norm(x, x.shape[-1:], eps=eps) * (1 + scale) + shift


def _eager_rms_adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, x.shape[-1:], eps=eps) * (1 + scale) + shift


def _eager_rms_gated_residual(
    x: torch.Tensor,
    w: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    return residual + gate * F.rms_norm(x, (x.shape[-1],), w, eps)


def _eager_group_norm_stats3d(x: torch.Tensor, num_groups: int, eps: float) -> torch.Tensor:
    frames = x.permute(0, 2, 1, 3, 4).reshape(x.shape[0] * x.shape[2], num_groups, -1).float()
    var, mean = torch.var_mean(frames, dim=-1, unbiased=False)
    return torch.stack((mean, torch.rsqrt(var + eps)), dim=-1)


def _eager_group_norm_silu_pad3d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
    eps: float,
    pad: tuple[int, int, int, int, int],
    *,
    silu: bool = True,
    zero_pad: bool = False,
) -> torch.Tensor:
    b, c, t, h, w = x.shape
    y = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    y = F.group_norm(y, num_groups, weight.to(x.dtype), bias.to(x.dtype), eps)
    y = y.view(b, t, c, h, w).permute(0, 2, 1, 3, 4)
    if silu:
        y = F.silu(y)
    left, right, top, bottom, front = pad
    if left or right or top or bottom:
        y = F.pad(y, (left, right, top, bottom, 0, 0), mode="constant" if zero_pad else "reflect")
    if front:
        y = F.pad(y, (0, 0, 0, 0, front, 0))
    return y.contiguous(memory_format=torch.channels_last_3d)


def _eager_apply_rope1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    x_ = x.to(dtype=freqs_cis.dtype).reshape(*x.shape[:-1], -1, 1, 2)
    x_out = freqs_cis[..., 0] * x_[..., 0]
    x_out.addcmul_(freqs_cis[..., 1], x_[..., 1])
    return x_out.reshape(*x.shape).type_as(x)


def _eager_apply_rope_split_half1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    t = x if torch.promote_types(x.dtype, freqs_cis.dtype) == freqs_cis.dtype else x.to(freqs_cis.dtype)
    diagonal = freqs_cis.diagonal(dim1=-2, dim2=-1).movedim(-1, -2)
    out = t.unflatten(-1, (2, -1)) * diagonal
    half = x.shape[-1] // 2
    out[..., 0, :].addcmul_(t[..., half:], freqs_cis[..., 0, 1])
    out[..., 1, :].addcmul_(t[..., :half], freqs_cis[..., 1, 0])
    return out.reshape(x.shape).type_as(x)


def _eager_rms_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    qs: torch.Tensor,
    ks: torch.Tensor,
    *,
    split_half: bool = False,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    qn = F.rms_norm(q, (q.shape[-1],), weight=qs, eps=eps)
    kn = F.rms_norm(k, (k.shape[-1],), weight=ks, eps=eps)
    fn = _eager_apply_rope_split_half1 if split_half else _eager_apply_rope1
    return fn(qn, freqs_cis), fn(kn, freqs_cis)


def _dtype_tag(dtype: torch.dtype) -> str:
    return {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}[dtype]


def _tol(dtype: torch.dtype) -> float:
    return 1.5e-2 if dtype == torch.float16 else 4e-2


# =============================================================================
# Suite 1: Row-wise Normalization, AdaLN & Gated Residual
# =============================================================================


def bench_norm(
    device: torch.device,
    dtypes: list[torch.dtype],
    warmup: int,
    iters: int,
    repeats: int = 10,
) -> list[BenchMetrics]:
    results: list[BenchMetrics] = []
    torch.manual_seed(42)

    for dtype in dtypes:
        tag = _dtype_tag(dtype)
        eb = 2 if dtype in (torch.float16, torch.bfloat16) else 4
        tol = _tol(dtype)

        # 1. RMSNorm: Flux (1, 4096, 3072) & Wan 14B (1, 4096, 5120)
        for b, s, d in [(1, 4096, 3072), (1, 4096, 5120)]:
            x = torch.randn(b, s, d, device=device, dtype=dtype)
            w = torch.randn(d, device=device, dtype=dtype)
            bytes_moved = (2 * b * s * d + d) * eb

            ref_val = F.rms_norm(x, (d,), w, 1e-6)
            torch.mps.synchronize()
            ref_m = benchmark_op(
                name="rmsnorm",
                backend="pytorch-mps",
                shape=f"{b}x{s}x{d}",
                dtype=tag,
                fn=lambda: F.rms_norm(x, (d,), w, 1e-6),
                bytes_moved=bytes_moved,
                warmup=warmup,
                iters=iters,
                repeats=repeats,
            )
            results.append(ref_m)

            got = hari.rmsnorm(x, w, eps=1e-6)
            torch.mps.synchronize()
            ver = verify_close(got, ref_val, rtol=tol, atol=tol)
            results.append(
                benchmark_op(
                    name="rmsnorm",
                    backend="hari-metal3",
                    shape=f"{b}x{s}x{d}",
                    dtype=tag,
                    fn=lambda: hari.rmsnorm(x, w, eps=1e-6),
                    bytes_moved=bytes_moved,
                    ref_ms=ref_m.median_ms,
                    verification=ver,
                    warmup=warmup,
                    iters=iters,
                    repeats=repeats,
                )
            )

        # 2. LayerNorm: Flux (1, 4096, 3072)
        b, s, d = 1, 4096, 3072
        x = torch.randn(b, s, d, device=device, dtype=dtype)
        w = torch.randn(d, device=device, dtype=dtype)
        bias = torch.randn(d, device=device, dtype=dtype)
        bytes_ln = (2 * b * s * d + 2 * d) * eb

        ref_val = F.layer_norm(x, (d,), w, bias, 1e-5)
        torch.mps.synchronize()
        ref_m = benchmark_op(
            name="layernorm",
            backend="pytorch-mps",
            shape=f"{b}x{s}x{d}",
            dtype=tag,
            fn=lambda: F.layer_norm(x, (d,), w, bias, 1e-5),
            bytes_moved=bytes_ln,
            warmup=warmup,
            iters=iters,
            repeats=repeats,
        )
        results.append(ref_m)

        got = hari.layernorm(x, w, bias, eps=1e-5)
        torch.mps.synchronize()
        ver = verify_close(got, ref_val, rtol=tol, atol=tol)
        results.append(
            benchmark_op(
                name="layernorm",
                backend="hari-metal3",
                shape=f"{b}x{s}x{d}",
                dtype=tag,
                fn=lambda: hari.layernorm(x, w, bias, eps=1e-5),
                bytes_moved=bytes_ln,
                ref_ms=ref_m.median_ms,
                verification=ver,
                warmup=warmup,
                iters=iters,
                repeats=repeats,
            )
        )

        # 3. AdaLN & RMS-AdaLN: Flux (1, 4096, 3072) & Wan (1, 4096, 5120)
        for op_name, eager_fn, hari_fn, shape in [
            ("adaln", _eager_adaln, hari.adaln, (1, 4096, 3072)),
            ("rms_adaln", _eager_rms_adaln, hari.rms_adaln, (1, 4096, 3072)),
            ("rms_adaln", _eager_rms_adaln, hari.rms_adaln, (1, 4096, 5120)),
        ]:
            bb, ss, dd = shape
            x = torch.randn(bb, ss, dd, device=device, dtype=dtype)
            sc = torch.randn(bb, 1, dd, device=device, dtype=dtype) * 0.5
            sh = torch.randn(bb, 1, dd, device=device, dtype=dtype) * 0.5
            bytes_m = (2 * bb * ss * dd + 2 * bb * dd) * eb

            ref_val = eager_fn(x, sc, sh, 1e-6)
            torch.mps.synchronize()
            ref_m = benchmark_op(
                name=op_name,
                backend="ck-eager-mps",
                shape=f"{bb}x{ss}x{dd}",
                dtype=tag,
                fn=lambda fn=eager_fn, x=x, sc=sc, sh=sh: fn(x, sc, sh, 1e-6),
                bytes_moved=bytes_m,
                warmup=warmup,
                iters=iters,
                repeats=repeats,
            )
            results.append(ref_m)

            got = hari_fn(x, sc, sh, eps=1e-6)
            torch.mps.synchronize()
            ver = verify_close(got, ref_val, rtol=tol * 1.5, atol=tol * 1.5)
            results.append(
                benchmark_op(
                    name=op_name,
                    backend="hari-metal3",
                    shape=f"{bb}x{ss}x{dd}",
                    dtype=tag,
                    fn=lambda fn=hari_fn, x=x, sc=sc, sh=sh: fn(x, sc, sh, eps=1e-6),
                    bytes_moved=bytes_m,
                    ref_ms=ref_m.median_ms,
                    verification=ver,
                    warmup=warmup,
                    iters=iters,
                    repeats=repeats,
                )
            )

        # 4. RMS Gated Residual: Flux/Wan (1, 4096, 3072)
        b, s, d = 1, 4096, 3072
        x = torch.randn(b, s, d, device=device, dtype=dtype)
        w = torch.randn(d, device=device, dtype=dtype)
        res_t = torch.randn(b, s, d, device=device, dtype=dtype)
        gate = torch.randn(b, 1, d, device=device, dtype=dtype) * 0.5
        bytes_gr = (3 * b * s * d + (b + 1) * d) * eb

        ref_val = _eager_rms_gated_residual(x, w, res_t, gate, 1e-5)
        torch.mps.synchronize()
        ref_m = benchmark_op(
            name="rms_gated_res",
            backend="ck-eager-mps",
            shape=f"{b}x{s}x{d}",
            dtype=tag,
            fn=lambda: _eager_rms_gated_residual(x, w, res_t, gate, 1e-5),
            bytes_moved=bytes_gr,
            warmup=warmup,
            iters=iters,
            repeats=repeats,
        )
        results.append(ref_m)

        got = hari.rms_gated_residual(x, w, res_t, gate, eps=1e-5)
        torch.mps.synchronize()
        ver = verify_close(got, ref_val, rtol=tol * 1.5, atol=tol * 1.5)
        results.append(
            benchmark_op(
                name="rms_gated_res",
                backend="hari-metal3",
                shape=f"{b}x{s}x{d}",
                dtype=tag,
                fn=lambda: hari.rms_gated_residual(x, w, res_t, gate, eps=1e-5),
                bytes_moved=bytes_gr,
                ref_ms=ref_m.median_ms,
                verification=ver,
                warmup=warmup,
                iters=iters,
                repeats=repeats,
            )
        )

    return results


# =============================================================================
# Suite 2: GroupNorm 3D + SiLU + Causal Reflect Pad (Video VAE)
# =============================================================================


def bench_gn3d(
    device: torch.device,
    dtypes: list[torch.dtype],
    warmup: int,
    iters: int,
    repeats: int = 10,
) -> list[BenchMetrics]:
    results: list[BenchMetrics] = []
    torch.manual_seed(43)

    configs = [
        ((1, 128, 17, 64, 64), (1, 1, 1, 1, 2)),  # Wan/LTX VAE causal reflect pad
        ((1, 256, 9, 64, 64), (1, 1, 1, 1, 0)),   # Higher-channel VAE block
    ]

    for dtype in dtypes:
        tag = _dtype_tag(dtype)
        eb = 2 if dtype in (torch.float16, torch.bfloat16) else 4
        tol = _tol(dtype)

        for (b, c, t, h, w), pad in configs:
            x = torch.randn(b, c, t, h, w, device=device, dtype=dtype).contiguous(
                memory_format=torch.channels_last_3d
            )
            weight = torch.randn(c, device=device, dtype=dtype) * 0.5 + 1.0
            bias = torch.randn(c, device=device, dtype=dtype) * 0.2
            shape_str = f"{b}x{c}x{t}x{h}x{w}"

            # 1. group_norm_stats3d
            bytes_st = x.numel() * eb + (b * t * 32 * 2) * 4
            ref_st = _eager_group_norm_stats3d(x, 32, 1e-6)
            torch.mps.synchronize()
            ref_m = benchmark_op(
                name="gn_stats3d",
                backend="ck-eager-mps",
                shape=shape_str,
                dtype=tag,
                fn=lambda x=x: _eager_group_norm_stats3d(x, 32, 1e-6),
                bytes_moved=bytes_st,
                warmup=warmup,
                iters=iters,
                repeats=repeats,
            )
            results.append(ref_m)

            got_st = hari.group_norm_stats3d(x, 32, 1e-6)
            torch.mps.synchronize()
            ver_st = verify_close(got_st, ref_st, rtol=1e-3, atol=1e-3)
            results.append(
                benchmark_op(
                    name="gn_stats3d",
                    backend="hari-metal3",
                    shape=shape_str,
                    dtype=tag,
                    fn=lambda x=x: hari.group_norm_stats3d(x, 32, 1e-6),
                    bytes_moved=bytes_st,
                    ref_ms=ref_m.median_ms,
                    verification=ver_st,
                    warmup=warmup,
                    iters=iters,
                    repeats=repeats,
                )
            )

            # 2. group_norm_silu_pad3d (full fused end-to-end: stats + norm + SiLU + reflect pad)
            left, right, top, bottom, front = pad
            out_elems = b * c * (t + front) * (h + top + bottom) * (w + left + right)
            # Stats read + fused read + padded write
            bytes_gn = (2 * x.numel() + out_elems) * eb

            ref_val = _eager_group_norm_silu_pad3d(x, weight, bias, 32, 1e-6, pad, silu=True, zero_pad=False)
            torch.mps.synchronize()
            ref_m = benchmark_op(
                name="gn_silu_pad3d",
                backend="ck-eager-mps",
                shape=shape_str,
                dtype=tag,
                fn=lambda x=x, weight=weight, bias=bias, pad=pad: _eager_group_norm_silu_pad3d(
                    x, weight, bias, 32, 1e-6, pad, silu=True, zero_pad=False
                ),
                bytes_moved=bytes_gn,
                warmup=warmup,
                iters=iters,
                repeats=repeats,
            )
            results.append(ref_m)

            got = hari.group_norm_silu_pad3d(x, weight, bias, 32, 1e-6, pad, silu=True, zero_pad=False)
            torch.mps.synchronize()
            ver = verify_close(got, ref_val, rtol=tol, atol=tol)
            results.append(
                benchmark_op(
                    name="gn_silu_pad3d",
                    backend="hari-metal3",
                    shape=shape_str,
                    dtype=tag,
                    fn=lambda x=x, weight=weight, bias=bias, pad=pad: hari.group_norm_silu_pad3d(
                        x, weight, bias, 32, 1e-6, pad, silu=True, zero_pad=False
                    ),
                    bytes_moved=bytes_gn,
                    ref_ms=ref_m.median_ms,
                    verification=ver,
                    warmup=warmup,
                    iters=iters,
                    repeats=repeats,
                )
            )

    return results


# =============================================================================
# Suite 3: RoPE & Fused RMS-RoPE (DiT Q/K + Packed-QKV Strided In-Place)
# =============================================================================


def bench_rope(
    device: torch.device,
    dtypes: list[torch.dtype],
    warmup: int,
    iters: int,
    repeats: int = 10,
) -> list[BenchMetrics]:
    results: list[BenchMetrics] = []
    torch.manual_seed(44)

    for dtype in dtypes:
        tag = _dtype_tag(dtype)
        eb = 2 if dtype in (torch.float16, torch.bfloat16) else 4
        tol = _tol(dtype)

        # Flux: (1, 24, 4096, 128)
        b, h, s, d = 1, 24, 4096, 128
        q = torch.randn(b, h, s, d, device=device, dtype=dtype)
        k = torch.randn(b, h, s, d, device=device, dtype=dtype)
        freqs = torch.randn(b, 1, s, d // 2, 2, 2, device=device, dtype=torch.float32)
        qs = torch.randn(d, device=device, dtype=dtype)
        ks = torch.randn(d, device=device, dtype=dtype)

        bytes_qk = 4 * q.numel() * eb + freqs.numel() * 4
        shape_str = f"{b}x{h}x{s}x{d}"

        # 1. apply_rope (interleaved)
        rq, rk = _eager_apply_rope1(q, freqs), _eager_apply_rope1(k, freqs)
        torch.mps.synchronize()
        ref_m = benchmark_op(
            name="apply_rope",
            backend="ck-eager-mps",
            shape=shape_str,
            dtype=tag,
            fn=lambda: (_eager_apply_rope1(q, freqs), _eager_apply_rope1(k, freqs)),
            bytes_moved=bytes_qk,
            warmup=warmup,
            iters=iters,
            repeats=repeats,
        )
        results.append(ref_m)

        gq, gk = hari.apply_rope(q, k, freqs)
        torch.mps.synchronize()
        ver = verify_close(gq, rq, rtol=tol, atol=tol)
        results.append(
            benchmark_op(
                name="apply_rope",
                backend="hari-metal3",
                shape=shape_str,
                dtype=tag,
                fn=lambda: hari.apply_rope(q, k, freqs),
                bytes_moved=bytes_qk,
                ref_ms=ref_m.median_ms,
                verification=ver,
                warmup=warmup,
                iters=iters,
                repeats=repeats,
            )
        )

        # 2. apply_rope_split_half
        rq, rk = _eager_apply_rope_split_half1(q, freqs), _eager_apply_rope_split_half1(k, freqs)
        torch.mps.synchronize()
        ref_m = benchmark_op(
            name="rope_split_half",
            backend="ck-eager-mps",
            shape=shape_str,
            dtype=tag,
            fn=lambda: (_eager_apply_rope_split_half1(q, freqs), _eager_apply_rope_split_half1(k, freqs)),
            bytes_moved=bytes_qk,
            warmup=warmup,
            iters=iters,
            repeats=repeats,
        )
        results.append(ref_m)

        gq, gk = hari.apply_rope_split_half(q, k, freqs)
        torch.mps.synchronize()
        ver = verify_close(gq, rq, rtol=tol, atol=tol)
        results.append(
            benchmark_op(
                name="rope_split_half",
                backend="hari-metal3",
                shape=shape_str,
                dtype=tag,
                fn=lambda: hari.apply_rope_split_half(q, k, freqs),
                bytes_moved=bytes_qk,
                ref_ms=ref_m.median_ms,
                verification=ver,
                warmup=warmup,
                iters=iters,
                repeats=repeats,
            )
        )

        # 3. rms_rope (interleaved)
        rq, rk = _eager_rms_rope(q, k, freqs, qs, ks, split_half=False)
        torch.mps.synchronize()
        ref_m = benchmark_op(
            name="rms_rope",
            backend="ck-eager-mps",
            shape=shape_str,
            dtype=tag,
            fn=lambda: _eager_rms_rope(q, k, freqs, qs, ks, split_half=False),
            bytes_moved=bytes_qk,
            warmup=warmup,
            iters=iters,
            repeats=repeats,
        )
        results.append(ref_m)

        gq, gk = hari.rms_rope(q, k, freqs, qs, ks)
        torch.mps.synchronize()
        ver = verify_close(gq, rq, rtol=tol, atol=tol)
        results.append(
            benchmark_op(
                name="rms_rope",
                backend="hari-metal3",
                shape=shape_str,
                dtype=tag,
                fn=lambda: hari.rms_rope(q, k, freqs, qs, ks),
                bytes_moved=bytes_qk,
                ref_ms=ref_m.median_ms,
                verification=ver,
                warmup=warmup,
                iters=iters,
                repeats=repeats,
            )
        )

        # 4. rms_rope_split_half
        rq, rk = _eager_rms_rope(q, k, freqs, qs, ks, split_half=True)
        torch.mps.synchronize()
        ref_m = benchmark_op(
            name="rms_rope_sh",
            backend="ck-eager-mps",
            shape=shape_str,
            dtype=tag,
            fn=lambda: _eager_rms_rope(q, k, freqs, qs, ks, split_half=True),
            bytes_moved=bytes_qk,
            warmup=warmup,
            iters=iters,
            repeats=repeats,
        )
        results.append(ref_m)

        gq, gk = hari.rms_rope_split_half(q, k, freqs, qs, ks)
        torch.mps.synchronize()
        ver = verify_close(gq, rq, rtol=tol, atol=tol)
        results.append(
            benchmark_op(
                name="rms_rope_sh",
                backend="hari-metal3",
                shape=shape_str,
                dtype=tag,
                fn=lambda: hari.rms_rope_split_half(q, k, freqs, qs, ks),
                bytes_moved=bytes_qk,
                ref_ms=ref_m.median_ms,
                verification=ver,
                warmup=warmup,
                iters=iters,
                repeats=repeats,
            )
        )

        # 5. Packed-QKV strided in-place rms_rope_ (real ComfyUI BNHD QKV slice)
        qkv_ref = torch.randn(b, s, 3 * h, d, device=device, dtype=dtype)
        qkv_hari = qkv_ref.clone()
        freqs_bnhd = torch.randn(b, s, 1, d // 2, 2, 2, device=device, dtype=torch.float32)

        q_ref_v = qkv_ref[:, :, :h, :]
        k_ref_v = qkv_ref[:, :, h : 2 * h, :]
        q_hari_v = qkv_hari[:, :, :h, :]
        k_hari_v = qkv_hari[:, :, h : 2 * h, :]

        # Verify correctness on fresh clone first
        q_check, k_check = _eager_rms_rope(q_ref_v.clone(), k_ref_v.clone(), freqs_bnhd, qs, ks, split_half=False)
        qkv_ver = qkv_ref.clone()
        hari.rms_rope_(qkv_ver[:, :, :h, :], qkv_ver[:, :, h : 2 * h, :], freqs_bnhd, qs, ks)
        torch.mps.synchronize()
        ver_ip = verify_close(qkv_ver[:, :, :h, :], q_check, rtol=tol, atol=tol)

        def _eager_qkv_inplace() -> None:
            qo, ko = _eager_rms_rope(q_ref_v, k_ref_v, freqs_bnhd, qs, ks, split_half=False)
            q_ref_v.copy_(qo)
            k_ref_v.copy_(ko)

        ref_m = benchmark_op(
            name="rms_rope_qkv_",
            backend="ck-eager-mps",
            shape=f"{b}x{s}x[3x{h}]x{d}",
            dtype=tag,
            fn=_eager_qkv_inplace,
            bytes_moved=bytes_qk,
            warmup=warmup,
            iters=iters,
            repeats=repeats,
        )
        results.append(ref_m)

        results.append(
            benchmark_op(
                name="rms_rope_qkv_",
                backend="hari-metal3",
                shape=f"{b}x{s}x[3x{h}]x{d}",
                dtype=tag,
                fn=lambda: hari.rms_rope_(q_hari_v, k_hari_v, freqs_bnhd, qs, ks),
                bytes_moved=bytes_qk,
                ref_ms=ref_m.median_ms,
                verification=ver_ip,
                warmup=warmup,
                iters=iters,
                repeats=repeats,
            )
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Hari P1 Metal 3 ops vs PyTorch MPS / comfy-kitchen eager.")
    parser.add_argument("--suite", choices=["all", "norm", "gn3d", "rope"], default="all")
    parser.add_argument("--dtypes", nargs="+", choices=["fp16", "bf16"], default=["fp16", "bf16"])
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    device = require_mps()
    info = get_system_info()
    console = Console()
    console.print(
        Panel.fit(
            f"[bold]{info.chip}[/bold] ({info.arch}) | macOS {info.macos_version} | "
            f"Metal: {info.metal_family} (MPP int4={info.mpp_int4_available})\n"
            f"PyTorch {info.torch_version} | TileLang {info.tilelang_version}",
            title="Hari P1 Benchmark Environment",
            border_style="cyan",
        )
    )

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16}
    dtypes = [dtype_map[d] for d in args.dtypes]

    results: list[BenchMetrics] = []
    if args.suite in ("all", "norm"):
        results.extend(bench_norm(device, dtypes, args.warmup, args.iters, args.repeats))
    if args.suite in ("all", "gn3d"):
        results.extend(bench_gn3d(device, dtypes, args.warmup, args.iters, args.repeats))
    if args.suite in ("all", "rope"):
        results.extend(bench_rope(device, dtypes, args.warmup, args.iters, args.repeats))

    print_results(results, title="Hari P1 Metal 3 Kernels vs PyTorch MPS / comfy-kitchen Eager")

    if args.json is not None:
        save_results_json(results, args.json, metadata=asdict(info))
        console.print(f"[dim]Saved JSON results to {args.json}[/dim]")


if __name__ == "__main__":
    main()
