"""Run TileLang vs PyTorch MPS benchmark suite on Apple Silicon (M5 Max)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from rich.console import Console
from rich.panel import Panel

import hari  # noqa: F401
from hari.runtime import get_system_info, require_mps
from hari.bench import (
    BenchMetrics,
    benchmark_op,
    print_results,
    save_results_json,
    verify_close,
)
from hari.ops import (
    build_gemm_kernel,
    build_rmsnorm_kernel,
    build_silu_mul_kernel,
    build_softmax_kernel,
    build_vector_add_kernel,
)


def bench_elementwise(device: torch.device, warmup: int, iters: int) -> list[BenchMetrics]:
    results: list[BenchMetrics] = []

    # 1. Vector Add (FP32, 16M elements -> 192 MB moved)
    n = 16 * 1024 * 1024
    a = torch.randn(n, device=device, dtype=torch.float32)
    b = torch.randn(n, device=device, dtype=torch.float32)
    out = torch.empty_like(a)
    bytes_moved = 3 * n * 4  # read A, read B, write C

    ref_out = torch.empty_like(a)
    ref = benchmark_op(
        name="vector_add",
        backend="pytorch-mps",
        shape=f"{n:,}",
        dtype="fp32",
        fn=lambda: torch.add(a, b, out=ref_out),
        bytes_moved=bytes_moved,
        warmup=warmup,
        iters=iters,
        repeats=4,
    )
    results.append(ref)

    k_add = build_vector_add_kernel(n, block_n=1024, threads=256, dtype="float32")
    k_add(a, b, out)
    torch.mps.synchronize()
    ver = verify_close(out, ref_out, rtol=1e-5, atol=1e-5)
    results.append(
        benchmark_op(
            name="vector_add",
            backend="tilelang-metal",
            shape=f"{n:,}",
            dtype="fp32",
            fn=lambda: k_add(a, b, out),
            bytes_moved=bytes_moved,
            ref_ms=ref.median_ms,
            verification=ver,
            warmup=warmup,
            iters=iters,
            repeats=4,
        )
    )

    # 2. Fused SiLU * Up (FP16, 16M elements -> 96 MB moved)
    gate = torch.randn(n, device=device, dtype=torch.float16)
    up = torch.randn(n, device=device, dtype=torch.float16)
    out_h = torch.empty_like(gate)
    bytes_h = 3 * n * 2

    ref_silu_val = (F.silu(gate) * up)
    torch.mps.synchronize()
    ref_silu = benchmark_op(
        name="silu_mul",
        backend="pytorch-mps",
        shape=f"{n:,}",
        dtype="fp16",
        fn=lambda: F.silu(gate) * up,
        bytes_moved=bytes_h,
        warmup=warmup,
        iters=iters,
        repeats=4,
    )
    results.append(ref_silu)

    k_silu = build_silu_mul_kernel(n, block_n=1024, threads=256, dtype="float16")
    k_silu(gate, up, out_h)
    torch.mps.synchronize()
    ver_s = verify_close(out_h, ref_silu_val, rtol=5e-3, atol=5e-3)
    results.append(
        benchmark_op(
            name="silu_mul",
            backend="tilelang-metal",
            shape=f"{n:,}",
            dtype="fp16",
            fn=lambda: k_silu(gate, up, out_h),
            bytes_moved=bytes_h,
            ref_ms=ref_silu.median_ms,
            verification=ver_s,
            warmup=warmup,
            iters=iters,
            repeats=4,
        )
    )

    return results


def bench_reduction(device: torch.device, warmup: int, iters: int) -> list[BenchMetrics]:
    results: list[BenchMetrics] = []
    rows, cols = 2048, 4096
    eps = 1e-6

    x = torch.randn(rows, cols, device=device, dtype=torch.float16)
    w = torch.randn(cols, device=device, dtype=torch.float16)
    out = torch.empty_like(x)
    bytes_rms = (2 * rows * cols + cols) * 2

    def _torch_rmsnorm():
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).half()

    ref_rms_val = _torch_rmsnorm()
    torch.mps.synchronize()
    ref_rms = benchmark_op(
        name="rmsnorm",
        backend="pytorch-mps",
        shape=f"{rows}x{cols}",
        dtype="fp16",
        fn=_torch_rmsnorm,
        bytes_moved=bytes_rms,
        warmup=warmup,
        iters=iters,
        repeats=4,
    )
    results.append(ref_rms)

    k_rms = build_rmsnorm_kernel(rows, cols, eps=eps, threads=256, dtype="float16")
    k_rms(x, w, out)
    torch.mps.synchronize()
    ver_r = verify_close(out, ref_rms_val, rtol=5e-3, atol=5e-3)
    results.append(
        benchmark_op(
            name="rmsnorm",
            backend="tilelang-metal",
            shape=f"{rows}x{cols}",
            dtype="fp16",
            fn=lambda: k_rms(x, w, out),
            bytes_moved=bytes_rms,
            ref_ms=ref_rms.median_ms,
            verification=ver_r,
            warmup=warmup,
            iters=iters,
            repeats=4,
        )
    )

    # Softmax
    bytes_sm = 2 * rows * cols * 2
    ref_sm_val = F.softmax(x, dim=-1)
    torch.mps.synchronize()
    ref_sm = benchmark_op(
        name="softmax",
        backend="pytorch-mps",
        shape=f"{rows}x{cols}",
        dtype="fp16",
        fn=lambda: F.softmax(x, dim=-1),
        bytes_moved=bytes_sm,
        warmup=warmup,
        iters=iters,
        repeats=4,
    )
    results.append(ref_sm)

    k_sm = build_softmax_kernel(rows, cols, threads=256, dtype="float16")
    k_sm(x, out)
    torch.mps.synchronize()
    ver_sm = verify_close(out, ref_sm_val, rtol=5e-3, atol=5e-3)
    results.append(
        benchmark_op(
            name="softmax",
            backend="tilelang-metal",
            shape=f"{rows}x{cols}",
            dtype="fp16",
            fn=lambda: k_sm(x, out),
            bytes_moved=bytes_sm,
            ref_ms=ref_sm.median_ms,
            verification=ver_sm,
            warmup=warmup,
            iters=iters,
            repeats=4,
        )
    )

    return results


def bench_gemm(device: torch.device, warmup: int, iters: int, metal4_available: bool) -> list[BenchMetrics]:
    results: list[BenchMetrics] = []
    shapes = [
        (1024, 1024, 1024),
        (2048, 2048, 2048),
        (4096, 4096, 4096),
    ]

    for M, N, K in shapes:
        a = torch.randn(M, K, device=device, dtype=torch.float16) * 0.1
        b = torch.randn(K, N, device=device, dtype=torch.float16) * 0.1
        c = torch.empty(M, N, device=device, dtype=torch.float16)
        flops = 2.0 * M * N * K
        bytes_moved = (M * K + K * N + M * N) * 2
        repeats = 4 if M <= 1024 else 1

        ref_c = torch.matmul(a, b)
        torch.mps.synchronize()
        ref = benchmark_op(
            name="gemm",
            backend="pytorch-mps",
            shape=f"{M}x{N}x{K}",
            dtype="fp16",
            fn=lambda: torch.matmul(a, b),
            flops=flops,
            bytes_moved=bytes_moved,
            warmup=warmup,
            iters=iters,
            repeats=repeats,
        )
        results.append(ref)

        # Metal 3 simdgroup_matrix
        k_m3 = build_gemm_kernel(
            M, N, K, block_M=64, block_N=64, block_K=32, threads=128, dtype="float16", metal4=False, use_shared=True
        )
        k_m3(a, b, c)
        torch.mps.synchronize()
        ver_m3 = verify_close(c, ref_c, rtol=2e-2, atol=2e-2)
        results.append(
            benchmark_op(
                name="gemm",
                backend="tilelang-metal3-ss",
                shape=f"{M}x{N}x{K}",
                dtype="fp16",
                fn=lambda: k_m3(a, b, c),
                flops=flops,
                bytes_moved=bytes_moved,
                ref_ms=ref.median_ms,
                verification=ver_m3,
                warmup=warmup,
                iters=iters,
                repeats=repeats,
            )
        )

        if metal4_available:
            for bm, bn, label in [(64, 64, "tilelang-metal4-64x64"), (128, 128, "tilelang-metal4-128x128")]:
                k_m4 = build_gemm_kernel(
                    M, N, K, block_M=bm, block_N=bn, threads=128, dtype="float16", metal4=True, use_shared=False
                )
                k_m4(a, b, c)
                torch.mps.synchronize()
                ver_m4 = verify_close(c, ref_c, rtol=2e-2, atol=2e-2)
                results.append(
                    benchmark_op(
                        name="gemm",
                        backend=label,
                        shape=f"{M}x{N}x{K}",
                        dtype="fp16",
                        fn=lambda k_fn=k_m4: k_fn(a, b, c),
                        flops=flops,
                        bytes_moved=bytes_moved,
                        ref_ms=ref.median_ms,
                        verification=ver_m4,
                        warmup=warmup,
                        iters=iters,
                        repeats=repeats,
                    )
                )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TileLang Metal kernels vs PyTorch MPS.")
    parser.add_argument(
        "--suite",
        choices=["all", "elementwise", "reduction", "gemm"],
        default="all",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    console = Console()
    info = get_system_info()
    device = require_mps()

    console.print(
        Panel.fit(
            f"[bold]Chip:[/bold] {info.chip}  |  [bold]macOS:[/bold] {info.macos_version}\n"
            f"[bold]TileLang:[/bold] {info.tilelang_version}  |  [bold]PyTorch:[/bold] {info.torch_version}\n"
            f"[bold]Metal:[/bold] {info.metal_available}  |  [bold]Metal 4:[/bold] {info.metal4_available}  |  [bold]MPS:[/bold] {info.mps_available}",
            title="System Environment",
        )
    )

    all_results: list[BenchMetrics] = []
    if args.suite in ("all", "elementwise"):
        all_results.extend(bench_elementwise(device, args.warmup, args.iters))
    if args.suite in ("all", "reduction"):
        all_results.extend(bench_reduction(device, args.warmup, args.iters))
    if args.suite in ("all", "gemm"):
        all_results.extend(bench_gemm(device, args.warmup, args.iters, info.metal4_available))

    print_results(all_results, title=f"TileLang vs PyTorch MPS ({info.chip})")

    if args.json is not None:
        saved = save_results_json(all_results, args.json, metadata=asdict(info))
        console.print(f"[dim]Saved JSON report to {saved}[/dim]")


if __name__ == "__main__":
    main()
