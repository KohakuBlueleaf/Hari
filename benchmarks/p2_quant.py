"""Benchmark P2 Quantization (FP8, MXFP8, NVFP4, INT8 & Metal 4 MPP W8A8) vs PyTorch MPS / eager."""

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

_E2M1_LUT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _eager_quantize_fp8(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    temp = x * (1.0 / scale).to(x.dtype)
    temp = torch.clamp(temp, -448.0, 448.0, out=temp)
    return temp.to(torch.float8_e4m3fn)


def _eager_dequantize_fp8(x: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    return x.to(dtype=out_dtype) * scale.to(dtype=out_dtype)


def _eager_dequantize_nvfp4(
    qx: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    block_scales: torch.Tensor,
    output_type: torch.dtype,
) -> torch.Tensor:
    key = (qx.device, output_type)
    lut = _E2M1_LUT_CACHE.get(key)
    if lut is None:
        lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            device=qx.device,
            dtype=output_type,
        ).unsqueeze(1)
        _E2M1_LUT_CACHE[key] = lut
    lo = qx & 0x0F
    hi = qx >> 4
    out = torch.stack([hi, lo], dim=-1).view(*qx.shape[:-1], -1)
    out = F.embedding(out.int(), lut).squeeze(-1)
    m, k = out.shape
    nb = k // 16
    rb = (m + 127) // 128
    cb = (nb + 3) // 4
    unswiz = (
        block_scales.reshape(-1, 32, 16)
        .reshape(-1, 32, 4, 4)
        .transpose(1, 2)
        .reshape(rb, cb, 128, 4)
        .permute(0, 2, 1, 3)
        .reshape(rb * 128, cb * 4)[:m, :nb]
    )
    tot = per_tensor_scale.to(output_type) * unswiz.to(output_type)
    return (out.reshape(m, nb, 16) * tot.unsqueeze(-1)).reshape(m, k)


def _eager_quantize_int8_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    abs_max = x.abs().amax(dim=-1, keepdim=True)
    scale = (abs_max.float() / 127.0).clamp(min=1e-30)
    sc_m = scale.to(x.dtype)
    q = (x / sc_m).round_().clamp_(-128.0, 127.0).to(torch.int8)
    return q, scale


def _eager_int8_linear(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    x_q, x_s = _eager_quantize_int8_rowwise(x)
    acc = torch._int_mm(x_q, w_q.t().contiguous())
    out = (acc.float() * (x_s * w_s.reshape(1, -1))).to(out_dtype)
    if bias is not None:
        out = out + bias.to(out_dtype).reshape(1, -1)
    return out


def _eager_int8_linear_rms_modulated(
    x: torch.Tensor,
    nw: torch.Tensor,
    eps: float,
    mod: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    xn = F.rms_norm(x, (x.shape[-1],), nw, eps) * (1.0 + mod.reshape(1, -1))
    return _eager_int8_linear(xn, w_q, w_s, bias, out_dtype)


# =============================================================================
# Benchmarks
# =============================================================================


def bench_quant_dequant(device: torch.device, warmup: int, iters: int, repeats: int) -> list[BenchMetrics]:
    results: list[BenchMetrics] = []
    torch.manual_seed(101)
    m, k = 4096, 3072
    dtype = torch.bfloat16
    x = torch.randn(m, k, device=device, dtype=dtype)
    shape_str = f"{m}x{k}"

    # 1. FP8 per-tensor quantize & dequantize
    sc_fp8 = (x.abs().max().float() / 448.0).clamp(min=1e-6)
    bytes_fp8 = m * k * (2 + 1)

    ref_q = _eager_quantize_fp8(x, sc_fp8)
    torch.mps.synchronize()
    ref_m = benchmark_op(
        name="quant_fp8", backend="ck-eager-mps", shape=shape_str, dtype="bf16",
        fn=lambda: _eager_quantize_fp8(x, sc_fp8), bytes_moved=bytes_fp8,
        warmup=warmup, iters=iters, repeats=repeats,
    )
    results.append(ref_m)
    got_q = hari.quantize_per_tensor_fp8(x, sc_fp8)
    torch.mps.synchronize()
    ver = verify_close(got_q.float(), ref_q.float(), rtol=1e-4, atol=1e-4)
    results.append(benchmark_op(
        name="quant_fp8", backend="hari-metal3", shape=shape_str, dtype="bf16",
        fn=lambda: hari.quantize_per_tensor_fp8(x, sc_fp8), bytes_moved=bytes_fp8,
        ref_ms=ref_m.median_ms, verification=ver, warmup=warmup, iters=iters, repeats=repeats,
    ))

    ref_dq = _eager_dequantize_fp8(got_q, sc_fp8, dtype)
    torch.mps.synchronize()
    ref_m = benchmark_op(
        name="dequant_fp8", backend="ck-eager-mps", shape=shape_str, dtype="bf16",
        fn=lambda: _eager_dequantize_fp8(got_q, sc_fp8, dtype), bytes_moved=bytes_fp8,
        warmup=warmup, iters=iters, repeats=repeats,
    )
    results.append(ref_m)
    got_dq = hari.dequantize_per_tensor_fp8(got_q, sc_fp8, dtype)
    torch.mps.synchronize()
    ver = verify_close(got_dq, ref_dq, rtol=2e-2, atol=2e-2)
    results.append(benchmark_op(
        name="dequant_fp8", backend="hari-metal3", shape=shape_str, dtype="bf16",
        fn=lambda: hari.dequantize_per_tensor_fp8(got_q, sc_fp8, dtype), bytes_moved=bytes_fp8,
        ref_ms=ref_m.median_ms, verification=ver, warmup=warmup, iters=iters, repeats=repeats,
    ))

    # 2. MXFP8 quantize & dequantize (PyTorch MPS eager does not support e8m0fnu!)
    q_mx, s_mx = hari.quantize_mxfp8(x)
    torch.mps.synchronize()
    bytes_mx = m * k * (2 + 1) + s_mx.numel()
    results.append(benchmark_op(
        name="quant_mxfp8", backend="hari-metal3", shape=shape_str, dtype="bf16",
        fn=lambda: hari.quantize_mxfp8(x), bytes_moved=bytes_mx,
        warmup=warmup, iters=iters, repeats=repeats,
    ))
    results.append(benchmark_op(
        name="dequant_mxfp8", backend="hari-metal3", shape=shape_str, dtype="bf16",
        fn=lambda: hari.dequantize_mxfp8(q_mx, s_mx, dtype), bytes_moved=bytes_mx,
        warmup=warmup, iters=iters, repeats=repeats,
    ))

    # 3. NVFP4 quantize & dequantize
    ts_nv = (x.abs().max().float() / (6.0 * 448.0)).clamp(min=1e-6)
    q_nv, s_nv = hari.quantize_nvfp4(x, ts_nv)
    torch.mps.synchronize()
    bytes_nv = m * k * 2 + q_nv.numel() + s_nv.numel()

    results.append(benchmark_op(
        name="quant_nvfp4", backend="hari-metal3", shape=shape_str, dtype="bf16",
        fn=lambda: hari.quantize_nvfp4(x, ts_nv), bytes_moved=bytes_nv,
        warmup=warmup, iters=iters, repeats=repeats,
    ))

    ref_dq_nv = _eager_dequantize_nvfp4(q_nv, ts_nv, s_nv, dtype)
    torch.mps.synchronize()
    ref_m = benchmark_op(
        name="dequant_nvfp4", backend="ck-eager-mps", shape=shape_str, dtype="bf16",
        fn=lambda: _eager_dequantize_nvfp4(q_nv, ts_nv, s_nv, dtype), bytes_moved=bytes_nv,
        warmup=warmup, iters=iters, repeats=repeats,
    )
    results.append(ref_m)
    got_dq_nv = hari.dequantize_nvfp4(q_nv, ts_nv, s_nv, dtype)
    torch.mps.synchronize()
    ver = verify_close(got_dq_nv, ref_dq_nv, rtol=3e-2, atol=3e-2)
    results.append(benchmark_op(
        name="dequant_nvfp4", backend="hari-metal3", shape=shape_str, dtype="bf16",
        fn=lambda: hari.dequantize_nvfp4(q_nv, ts_nv, s_nv, dtype), bytes_moved=bytes_nv,
        ref_ms=ref_m.median_ms, verification=ver, warmup=warmup, iters=iters, repeats=repeats,
    ))

    # 4. INT8 rowwise quantize
    bytes_i8 = m * k * (2 + 1) + m * 4
    ref_qi8, _ = _eager_quantize_int8_rowwise(x)
    torch.mps.synchronize()
    ref_m = benchmark_op(
        name="quant_int8_row", backend="ck-eager-mps", shape=shape_str, dtype="bf16",
        fn=lambda: _eager_quantize_int8_rowwise(x), bytes_moved=bytes_i8,
        warmup=warmup, iters=iters, repeats=repeats,
    )
    results.append(ref_m)
    got_qi8, _ = hari.quantize_int8_rowwise(x)
    torch.mps.synchronize()
    ver = verify_close(got_qi8.float(), ref_qi8.float(), rtol=1e-2, atol=1.0)
    results.append(benchmark_op(
        name="quant_int8_row", backend="hari-metal3", shape=shape_str, dtype="bf16",
        fn=lambda: hari.quantize_int8_rowwise(x), bytes_moved=bytes_i8,
        ref_ms=ref_m.median_ms, verification=ver, warmup=warmup, iters=iters, repeats=repeats,
    ))

    return results


def bench_quant_linear(device: torch.device, warmup: int, iters: int) -> list[BenchMetrics]:
    results: list[BenchMetrics] = []
    torch.manual_seed(102)
    dtype = torch.bfloat16

    for m, n, k in [(4096, 3072, 3072), (4096, 12288, 3072), (64, 12288, 3072)]:
        flops = 2.0 * m * n * k
        shape_str = f"{m}x{n}x{k}"
        reps = 5 if m <= 128 else 2

        x = torch.randn(m, k, device=device, dtype=dtype)
        w = torch.randn(n, k, device=device, dtype=dtype) * 0.5
        bias = torch.randn(n, device=device, dtype=dtype) * 0.1
        nw = torch.randn(k, device=device, dtype=dtype) * 0.5 + 1.0
        mod = torch.randn(k, device=device, dtype=dtype) * 0.5

        # Reference BF16 F.linear
        bf16_m = benchmark_op(
            name="linear_bf16", backend="pytorch-mps", shape=shape_str, dtype="bf16",
            fn=lambda x=x, w=w, bias=bias: F.linear(x, w, bias), flops=flops,
            warmup=warmup, iters=iters, repeats=reps,
        )
        results.append(bf16_m)

        # 1. int8_linear (eager vs Hari Metal 4 MPP fused)
        w_q, w_s = hari.quantize_int8_tensorwise(w)
        ref_i8 = _eager_int8_linear(x, w_q, w_s, bias, dtype)
        torch.mps.synchronize()
        eager_i8_m = benchmark_op(
            name="int8_linear", backend="ck-eager-mps", shape=shape_str, dtype="bf16",
            fn=lambda x=x, w_q=w_q, w_s=w_s, bias=bias: _eager_int8_linear(x, w_q, w_s, bias, dtype),
            flops=flops, warmup=warmup, iters=iters, repeats=reps,
        )
        results.append(eager_i8_m)

        got_i8 = hari.int8_linear(x, w_q, w_s, bias=bias, out_dtype=dtype)
        torch.mps.synchronize()
        # Compare against exact FP32-quantized INT8 linear (ck-eager divides in BF16)
        xq_exact, xs_exact = hari.quantize_int8_rowwise(x)
        ref_exact = (
            torch._int_mm(xq_exact, w_q.t().contiguous()).float() * (xs_exact * w_s.reshape(1, -1))
        ).to(dtype) + bias.reshape(1, -1)
        ver = verify_close(got_i8, ref_exact, rtol=1e-2, atol=1e-2)
        results.append(benchmark_op(
            name="int8_linear", backend="hari-metal4", shape=shape_str, dtype="bf16",
            fn=lambda x=x, w_q=w_q, w_s=w_s, bias=bias: hari.int8_linear(x, w_q, w_s, bias=bias, out_dtype=dtype),
            flops=flops, ref_ms=eager_i8_m.median_ms, verification=ver,
            warmup=warmup, iters=iters, repeats=reps,
        ))

        # 2. int8_linear_rms_modulated (only at Flux DiT shape)
        if m == 4096 and n == 3072:
            ref_rm = _eager_int8_linear_rms_modulated(x, nw, 1e-6, mod, w_q, w_s, bias, dtype)
            torch.mps.synchronize()
            eager_rm = benchmark_op(
                name="int8_lin_rmsmod", backend="ck-eager-mps", shape=shape_str, dtype="bf16",
                fn=lambda: _eager_int8_linear_rms_modulated(x, nw, 1e-6, mod, w_q, w_s, bias, dtype),
                flops=flops, warmup=warmup, iters=iters, repeats=reps,
            )
            results.append(eager_rm)
            got_rm = hari.int8_linear_rms_modulated(x, nw, 1e-6, mod, w_q, w_s, bias=bias, out_dtype=dtype)
            torch.mps.synchronize()
            xn_f = F.rms_norm(x.float(), (k,), nw.float(), 1e-6) * (1.0 + mod.float().reshape(1, -1))
            ref_rm_exact = hari.int8_linear(xn_f, w_q, w_s, bias=bias, out_dtype=dtype)
            ver_rm = verify_close(got_rm, ref_rm_exact, rtol=2e-2, atol=2e-1)
            results.append(benchmark_op(
                name="int8_lin_rmsmod", backend="hari-metal4", shape=shape_str, dtype="bf16",
                fn=lambda: hari.int8_linear_rms_modulated(x, nw, 1e-6, mod, w_q, w_s, bias=bias, out_dtype=dtype),
                flops=flops, ref_ms=eager_rm.median_ms, verification=ver_rm,
                warmup=warmup, iters=iters, repeats=reps,
            ))

        # 3. scaled_mm_nvfp4 (auto-dispatched: Metal 4 fused at M=64, fast Metal 3 dequant+linear at M=4096)
        tsa = (x.abs().max().float() / (6.0 * 448.0)).clamp(min=1e-6)
        tsb = (w.abs().max().float() / (6.0 * 448.0)).clamp(min=1e-6)
        qa, sa = hari.quantize_nvfp4(x, tsa)
        qb, sb = hari.quantize_nvfp4(w, tsb)
        eager_nv = benchmark_op(
            name="scaled_mm_nvfp4", backend="ck-eager-mps", shape=shape_str, dtype="bf16",
            fn=lambda qa=qa, qb=qb, tsa=tsa, tsb=tsb, sa=sa, sb=sb, bias=bias: F.linear(
                _eager_dequantize_nvfp4(qa, tsa, sa, dtype),
                _eager_dequantize_nvfp4(qb, tsb, sb, dtype),
                bias,
            ),
            flops=flops, warmup=warmup, iters=iters, repeats=reps,
        )
        results.append(eager_nv)

        got_nv = hari.scaled_mm_nvfp4(qa, qb, tsa, tsb, sa, sb, bias=bias, out_dtype=dtype)
        ref_nv = F.linear(
            hari.dequantize_nvfp4(qa, tsa, sa, dtype).float(),
            hari.dequantize_nvfp4(qb, tsb, sb, dtype).float(),
            bias.float(),
        ).to(dtype)
        torch.mps.synchronize()
        ver_nv = verify_close(got_nv, ref_nv, rtol=3e-2, atol=5e-1)
        results.append(benchmark_op(
            name="scaled_mm_nvfp4", backend="hari-auto", shape=shape_str, dtype="bf16",
            fn=lambda qa=qa, qb=qb, tsa=tsa, tsb=tsb, sa=sa, sb=sb, bias=bias: hari.scaled_mm_nvfp4(
                qa, qb, tsa, tsb, sa, sb, bias=bias, out_dtype=dtype
            ),
            flops=flops, ref_ms=eager_nv.median_ms, verification=ver_nv,
            warmup=warmup, iters=iters, repeats=reps,
        ))

        # 4. scaled_mm_mxfp8
        qmx_a, smx_a = hari.quantize_mxfp8(x)
        qmx_b, smx_b = hari.quantize_mxfp8(w)
        results.append(benchmark_op(
            name="scaled_mm_mxfp8", backend="hari-auto", shape=shape_str, dtype="bf16",
            fn=lambda qmx_a=qmx_a, qmx_b=qmx_b, smx_a=smx_a, smx_b=smx_b, bias=bias: hari.scaled_mm_mxfp8(
                qmx_a, qmx_b, smx_a, smx_b, bias=bias, out_dtype=dtype
            ),
            flops=flops, ref_ms=bf16_m.median_ms,
            warmup=warmup, iters=iters, repeats=reps,
        ))

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Hari P2 quantization & W8A8/FP8/NVFP4 ops.")
    parser.add_argument("--suite", choices=["all", "quant", "linear"], default="all")
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    device = require_mps()
    info = get_system_info()
    console = Console()
    console.print(
        Panel.fit(
            f"[bold]{info.chip}[/bold] ({info.arch}) | macOS {info.macos_version} | "
            f"Metal: {info.metal_family} (MPP int4={info.mpp_int4_available})\n"
            f"PyTorch {info.torch_version} | TileLang {info.tilelang_version}",
            title="Hari P2 Quantization Benchmark",
            border_style="cyan",
        )
    )

    results: list[BenchMetrics] = []
    if args.suite in ("all", "quant"):
        results.extend(bench_quant_dequant(device, args.warmup, args.iters, args.repeats))
    if args.suite in ("all", "linear"):
        results.extend(bench_quant_linear(device, args.warmup, args.iters))

    print_results(results, title="Hari P2 Quantization (FP8 / MXFP8 / NVFP4 / INT8 W8A8) on Apple Silicon")

    if args.json is not None:
        save_results_json(results, args.json, metadata=asdict(info))
        console.print(f"[dim]Saved JSON results to {args.json}[/dim]")


if __name__ == "__main__":
    main()
