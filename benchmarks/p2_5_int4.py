"""Benchmark P2.5 INT4 / UINT4 Quantization, W4A16, W4A8, and W8A16 Linear vs PyTorch MPS BF16."""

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
from hari.runtime import get_system_info, has_metal4_support, has_mpp_int4_support, require_mps


def _eager_quantize_int4(x: torch.Tensor, group_size: int, symmetric: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    rows, k = x.shape
    ng = k // group_size
    xg = x.float().reshape(rows, ng, group_size)
    if symmetric:
        sc = (xg.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-30)
        q = torch.round(xg / sc).clamp(-8.0, 7.0).to(torch.int32).reshape(rows, k)
    else:
        vmin = xg.amin(dim=-1, keepdim=True)
        vmax = xg.amax(dim=-1, keepdim=True)
        sc = ((vmax - vmin) / 15.0).clamp(min=1e-30)
        zp = torch.round(-vmin / sc).clamp(0.0, 15.0)
        q = torch.round(xg / sc + zp).clamp(0.0, 15.0).to(torch.int32).reshape(rows, k)
    lo = (q[:, 0::2] & 0xF).to(torch.uint8)
    hi = (q[:, 1::2] & 0xF).to(torch.uint8)
    return (lo | (hi << 4)), sc.squeeze(-1)


def _eager_dequantize_int4(q_packed: torch.Tensor, scales: torch.Tensor, group_size: int, out_dtype: torch.dtype) -> torch.Tensor:
    rows, k_half = q_packed.shape
    k = k_half * 2
    lo = (q_packed & 0x0F).to(torch.int8)
    hi = ((q_packed >> 4) & 0x0F).to(torch.int8)
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = torch.where(hi >= 8, hi - 16, hi)
    q = torch.stack([lo, hi], dim=-1).reshape(rows, k // group_size, group_size)
    return (q.float() * scales.unsqueeze(-1)).reshape(rows, k).to(out_dtype)


def bench_quant_dequant(
    dtype: torch.dtype,
    dtype_str: str,
    warmup: int,
    iters: int,
    repeats: int,
    console: Console,
) -> list[BenchMetrics]:
    results: list[BenchMetrics] = []
    n, k = 12288, 3072
    w = torch.randn(n, k, device="mps", dtype=dtype)
    elem_bytes = w.element_size()

    for gs, sym, tag in [
        (128, True, "quant_int4_g128_sym"),
        (128, False, "quant_int4_g128_asym"),
        (32, True, "quant_int4_g32_sym"),
    ]:
        bytes_q = n * k * elem_bytes + n * (k // 2) + n * (k // gs) * (4 if sym else 8)
        m_ref = benchmark_op(
            name=tag,
            backend="pytorch-eager",
            shape=f"{n}x{k}",
            dtype=dtype_str,
            fn=lambda w=w, gs=gs, sym=sym: _eager_quantize_int4(w, gs, sym),
            warmup=warmup,
            iters=iters,
            repeats=repeats,
            bytes_moved=bytes_q,
        )
        m_hari = benchmark_op(
            name=tag,
            backend="hari-m3",
            shape=f"{n}x{k}",
            dtype=dtype_str,
            fn=lambda w=w, gs=gs, sym=sym: hari.quantize_int4(w, group_size=gs, symmetric=sym),
            warmup=warmup,
            iters=iters,
            repeats=repeats,
            bytes_moved=bytes_q,
            ref_ms=m_ref.median_ms,
        )
        results.append(m_hari)

    q_p, sc, _ = hari.quantize_int4(w, group_size=128, symmetric=True)
    bytes_dq = n * (k // 2) + n * (k // 128) * 4 + n * k * elem_bytes
    m_ref_dq = benchmark_op(
        name="dequant_int4_g128_sym",
        backend="pytorch-eager",
        shape=f"{n}x{k}",
        dtype=dtype_str,
        fn=lambda: _eager_dequantize_int4(q_p, sc, 128, dtype),
        warmup=warmup,
        iters=iters,
        repeats=repeats,
        bytes_moved=bytes_dq,
    )
    m_hari_dq = benchmark_op(
        name="dequant_int4_g128_sym",
        backend="hari-m3",
        shape=f"{n}x{k}",
        dtype=dtype_str,
        fn=lambda: hari.dequantize_int4(q_p, sc, group_size=128, output_type=dtype),
        warmup=warmup,
        iters=iters,
        repeats=repeats,
        bytes_moved=bytes_dq,
        ref_ms=m_ref_dq.median_ms,
    )
    results.append(m_hari_dq)

    q_pa, sca, zpa = hari.quantize_int4(w, group_size=128, symmetric=False)
    m_hari_dqa = benchmark_op(
        name="dequant_int4_g128_asym",
        backend="hari-m3",
        shape=f"{n}x{k}",
        dtype=dtype_str,
        fn=lambda: hari.dequantize_int4(q_pa, sca, zpa, group_size=128, output_type=dtype),
        warmup=warmup,
        iters=iters,
        repeats=repeats,
        bytes_moved=bytes_dq + n * (k // 128) * 4,
        ref_ms=m_ref_dq.median_ms,
    )
    results.append(m_hari_dqa)

    q8, sc8 = hari.quantize_int8_groupwise(w, group_size=128)
    bytes_q8 = n * k * elem_bytes + n * k + n * (k // 128) * 4
    results.append(
        benchmark_op(
            name="quant_int8_g128",
            backend="hari-m3",
            shape=f"{n}x{k}",
            dtype=dtype_str,
            fn=lambda: hari.quantize_int8_groupwise(w, group_size=128),
            warmup=warmup,
            iters=iters,
            repeats=repeats,
            bytes_moved=bytes_q8,
        )
    )
    results.append(
        benchmark_op(
            name="dequant_int8_g128",
            backend="hari-m3",
            shape=f"{n}x{k}",
            dtype=dtype_str,
            fn=lambda: hari.dequantize_int8_groupwise(q8, sc8, group_size=128, output_type=dtype),
            warmup=warmup,
            iters=iters,
            repeats=repeats,
            bytes_moved=bytes_q8,
        )
    )

    print_results(results, title="P2.5 Metal 3 INT4 / INT8 Groupwise Quant & Dequant (vs Eager MPS)")
    return results


def bench_linear(
    dtype: torch.dtype,
    dtype_str: str,
    warmup: int,
    iters: int,
    repeats: int,
    console: Console,
) -> list[BenchMetrics]:
    results: list[BenchMetrics] = []
    n, k = 12288, 3072
    w = torch.randn(n, k, device="mps", dtype=dtype) * 0.05
    bias = torch.randn(n, device="mps", dtype=dtype) * 0.01

    q4_pc, s4_pc, _ = hari.quantize_int4(w, group_size=None, symmetric=True)
    q4_g128, s4_g128, _ = hari.quantize_int4(w, group_size=128, symmetric=True)
    q4_asym, s4_asym, z4_asym = hari.quantize_int4(w, group_size=128, symmetric=False)
    q8_pc, s8_pc = hari.quantize_int8_rowwise(w)
    q8_g128, s8_g128 = hari.quantize_int8_groupwise(w, group_size=128)

    for m in (1, 16, 64, 512, 4096):
        x = torch.randn(m, k, device="mps", dtype=dtype) * 0.1
        x_i8, xs_i8 = hari.quantize_int8_rowwise(x)
        flops = 2.0 * m * n * k
        reps = max(1, repeats // 2) if m == 4096 else repeats
        shape_s = f"{m}x{n}x{k}"

        m_bf16 = benchmark_op(
            name="bf16_linear",
            backend="pytorch-mps",
            shape=shape_s,
            dtype=dtype_str,
            fn=lambda x=x, w=w, b=bias: F.linear(x, w, b),
            warmup=warmup,
            iters=iters,
            repeats=reps,
            flops=flops,
        )
        results.append(m_bf16)

        ver = None
        if m == 64:
            w4_ref = hari.dequantize_int4(q4_g128, s4_g128, group_size=128, output_type=dtype)
            ver = verify_close(
                hari.w4a16_linear(x, q4_g128, s4_g128, bias=bias, group_size=128),
                F.linear(x, w4_ref, bias),
                atol=5e-2,
                rtol=2e-2,
            )
            assert ver.passed, f"w4a16_linear M=64 mismatch: {ver}"

        for name, backend, fn in [
            ("w4a16_pc", "hari-m3/m4", lambda x=x: hari.w4a16_linear(x, q4_pc, s4_pc, bias=bias, group_size=None)),
            ("w4a16_g128_sym", "hari-m3/m4", lambda x=x: hari.w4a16_linear(x, q4_g128, s4_g128, bias=bias, group_size=128)),
            ("w4a16_g128_asym", "hari-m3/m4", lambda x=x: hari.w4a16_linear(x, q4_asym, s4_asym, z4_asym, bias=bias, group_size=128)),
            ("w4a8_pc_e2e", "hari-m4", lambda x=x: hari.w4a8_linear(x, q4_pc, s4_pc, bias=bias, group_size=None)),
            ("w4a8_pc_preq", "hari-m4", lambda x_i8=x_i8, xs=xs_i8: hari.w4a8_linear(x_i8, q4_pc, s4_pc, bias=bias, group_size=None, out_dtype=dtype, x_scale=xs)),
            ("w4a8_g128_e2e", "hari-m4", lambda x=x: hari.w4a8_linear(x, q4_g128, s4_g128, bias=bias, group_size=128)),
            ("w8a16_pc", "hari-m3/m4", lambda x=x: hari.w8a16_linear(x, q8_pc, s8_pc, bias=bias, group_size=None)),
            ("w8a16_g128", "hari-m3/m4", lambda x=x: hari.w8a16_linear(x, q8_g128, s8_g128, bias=bias, group_size=128)),
        ]:
            results.append(
                benchmark_op(
                    name=name,
                    backend=backend,
                    shape=shape_s,
                    dtype=dtype_str,
                    fn=fn,
                    warmup=warmup,
                    iters=iters,
                    repeats=reps,
                    flops=flops,
                    ref_ms=m_bf16.median_ms,
                    verification=(ver if name == "w4a16_g128_sym" and m == 64 else None),
                )
            )

    print_results(results, title="P2.5 W4A16 / W4A8 / W8A16 Linear vs Native BF16 F.linear")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark P2.5 INT4/W4A16/W4A8/W8A16 operators on MPS.")
    parser.add_argument("--suite", choices=["all", "quant", "linear"], default="all")
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    require_mps()
    console = Console()
    info = get_system_info()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    console.print(
        Panel(
            f"[bold]Hari P2.5 Native INT4/UINT4 & W8A16 Benchmark[/bold]\n"
            f"Device: {info.arch} | Metal 4: {has_metal4_support()} | MPP INT4: {has_mpp_int4_support()} | "
            f"dtype: {args.dtype} | repeats: {args.repeats}",
            title="System",
        )
    )

    all_results: list[BenchMetrics] = []
    if args.suite in ("all", "quant"):
        all_results.extend(bench_quant_dequant(dtype, args.dtype, args.warmup, args.iters, args.repeats, console))
    if args.suite in ("all", "linear"):
        all_results.extend(bench_linear(dtype, args.dtype, args.warmup, args.iters, args.repeats, console))

    if args.json is not None:
        save_results_json(all_results, args.json, metadata=asdict(info))
        console.print(f"[green]Saved JSON results to {args.json}[/green]")


if __name__ == "__main__":
    main()
