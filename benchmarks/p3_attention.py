"""Benchmark P3 Attention Family (Split-KV Decode, INT8 SageAttn, NA3D, VSA2/Sol-Attn) vs PyTorch SDPA."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from rich.console import Console
from rich.panel import Panel

import hari
from hari.bench import BenchMetrics, benchmark_op, print_results, save_results_json
from hari.runtime import get_system_info, has_metal4_support, require_mps


def bench_decode(dtype: torch.dtype, dtype_str: str, warmup: int, iters: int, repeats: int) -> list[BenchMetrics]:
    results: list[BenchMetrics] = []
    d = 128
    for (b, hq, hkv, lq, lk) in [
        (1, 32, 8, 1, 8192),
        (1, 32, 8, 1, 32768),
        (4, 32, 8, 1, 8192),
        (1, 32, 8, 4, 8192),
    ]:
        q = torch.randn(b, hq, lq, d, device="mps", dtype=dtype) * 0.2
        k = torch.randn(b, hkv, lk, d, device="mps", dtype=dtype) * 0.2
        v = torch.randn(b, hkv, lk, d, device="mps", dtype=dtype) * 0.2
        kv_bytes = 2 * b * hkv * lk * d * q.element_size()
        shape_s = f"B{b}_H{hq}/{hkv}_Q{lq}_K{lk}"
        m_pt = benchmark_op(
            name="sdpa_decode",
            backend="pytorch-mps",
            shape=shape_s,
            dtype=dtype_str,
            fn=lambda q=q, k=k, v=v: F.scaled_dot_product_attention(q, k, v, enable_gqa=True),
            warmup=warmup,
            iters=iters,
            repeats=repeats,
            bytes_moved=kv_bytes,
        )
        m_h = benchmark_op(
            name="flash_attn_decode",
            backend="hari-m3",
            shape=shape_s,
            dtype=dtype_str,
            fn=lambda q=q, k=k, v=v: hari.flash_attention_decode(q, k, v),
            warmup=warmup,
            iters=iters,
            repeats=repeats,
            bytes_moved=kv_bytes,
            ref_ms=m_pt.median_ms,
        )
        results.extend([m_pt, m_h])
    print_results(results, title="P3.2 Metal 3 Split-KV GQA Decode vs PyTorch MPS SDPA")
    return results


def bench_int8_attn(dtype: torch.dtype, dtype_str: str, warmup: int, iters: int) -> list[BenchMetrics]:
    results: list[BenchMetrics] = []
    for (b, hq, hkv, l, d) in [(2, 32, 8, 4096, 128), (1, 16, 16, 8192, 128)]:
        q = torch.randn(b, hq, l, d, device="mps", dtype=dtype) * 0.4
        k = torch.randn(b, hkv, l, d, device="mps", dtype=dtype) * 0.4 + 0.3
        v = torch.randn(b, hkv, l, d, device="mps", dtype=dtype) * 0.4
        flops = 4.0 * b * hq * l * l * d
        shape_s = f"B{b}_H{hq}/{hkv}_L{l}_D{d}"

        m_pt = benchmark_op(
            name="sdpa_dense",
            backend="pytorch-mps",
            shape=shape_s,
            dtype=dtype_str,
            fn=lambda q=q, k=k, v=v: F.scaled_dot_product_attention(q, k, v, enable_gqa=(hq != hkv)),
            warmup=warmup,
            iters=iters,
            flops=flops,
        )
        m_bf = benchmark_op(
            name="flash_attention",
            backend="hari-m4",
            shape=shape_s,
            dtype=dtype_str,
            fn=lambda q=q, k=k, v=v: hari.flash_attention(q, k, v),
            warmup=warmup,
            iters=iters,
            flops=flops,
            ref_ms=m_pt.median_ms,
        )
        pre = hari.prequantize_int8_attention(q, k, v, smooth_k=True, pv_quant="int8")
        m_pre = benchmark_op(
            name="int8_attn_preq",
            backend="hari-m4-i8",
            shape=shape_s,
            dtype=dtype_str,
            fn=lambda pre=pre: hari.int8_attention(pre),
            warmup=warmup,
            iters=iters,
            flops=flops,
            ref_ms=m_pt.median_ms,
        )
        m_e2e = benchmark_op(
            name="int8_attn_e2e",
            backend="hari-m4-i8",
            shape=shape_s,
            dtype=dtype_str,
            fn=lambda q=q, k=k, v=v: hari.int8_attention(q, k, v, smooth_k=True, pv_quant="int8"),
            warmup=warmup,
            iters=iters,
            flops=flops,
            ref_ms=m_pt.median_ms,
        )
        m_hyb = benchmark_op(
            name="int8_attn_sage1",
            backend="hari-m4-i8",
            shape=shape_s,
            dtype=dtype_str,
            fn=lambda q=q, k=k, v=v: hari.int8_attention(q, k, v, smooth_k=True, pv_quant="none"),
            warmup=warmup,
            iters=iters,
            flops=flops,
            ref_ms=m_pt.median_ms,
        )
        results.extend([m_pt, m_bf, m_pre, m_e2e, m_hyb])
    print_results(results, title="P3.3 Metal 4 INT8 Attention (SageAttention) vs PyTorch MPS SDPA")
    return results


def bench_na_and_sparse(dtype: torch.dtype, dtype_str: str, warmup: int, iters: int) -> list[BenchMetrics]:
    results: list[BenchMetrics] = []

    # NA3D video latent (16x32x32, H=16, D=64, ks=3x7x7)
    q3 = torch.randn(1, 16, 32, 32, 16, 64, device="mps", dtype=dtype) * 0.2
    k3 = torch.randn(1, 16, 32, 32, 16, 64, device="mps", dtype=dtype) * 0.2
    v3 = torch.randn(1, 16, 32, 32, 16, 64, device="mps", dtype=dtype) * 0.2
    results.append(
        benchmark_op(
            name="na3d_3x7x7",
            backend="hari-m3",
            shape="16x32x32_H16_D64",
            dtype=dtype_str,
            fn=lambda: hari.na3d(q3, k3, v3, (3, 7, 7)),
            warmup=warmup,
            iters=iters,
            flops=4.0 * 16 * (16 * 32 * 32) * (3 * 7 * 7) * 64,
        )
    )

    # Sparse video attention (B=1, H=16, L=8192 & 16384, D=128)
    for l in (8192, 16384):
        q8 = torch.randn(1, 16, l, 128, device="mps", dtype=dtype) * 0.3
        k8 = torch.randn(1, 16, l, 128, device="mps", dtype=dtype) * 0.3
        v8 = torch.randn(1, 16, l, 128, device="mps", dtype=dtype) * 0.3
        shape_s = f"B1_H16_L{l}_D128"
        m_pt = benchmark_op(
            name="sdpa_dense",
            backend="pytorch-mps",
            shape=shape_s,
            dtype=dtype_str,
            fn=lambda q8=q8, k8=k8, v8=v8: F.scaled_dot_product_attention(q8, k8, v8),
            warmup=warmup,
            iters=iters,
            flops=4.0 * 16 * l * l * 128,
        )
        m_vsa = benchmark_op(
            name="vsa2_topk16",
            backend="hari-m4-sp",
            shape=shape_s,
            dtype=dtype_str,
            fn=lambda q8=q8, k8=k8, v8=v8: hari.vsa2_attn(q8, k8, v8, top_k=16, compress_unselected=False),
            warmup=warmup,
            iters=iters,
            ref_ms=m_pt.median_ms,
        )
        m_vsap = benchmark_op(
            name="vsa2_topk16_pool",
            backend="hari-m4-sp",
            shape=shape_s,
            dtype=dtype_str,
            fn=lambda q8=q8, k8=k8, v8=v8: hari.vsa2_attn(q8, k8, v8, top_k=16, compress_unselected=True),
            warmup=warmup,
            iters=iters,
            ref_ms=m_pt.median_ms,
        )
        m_sol = benchmark_op(
            name="sol_attn_pool",
            backend="hari-m4-sp",
            shape=shape_s,
            dtype=dtype_str,
            fn=lambda q8=q8, k8=k8, v8=v8: hari.sol_attn(q8, k8, v8, top_p=0.5, min_blocks=4, max_blocks=24, use_pooled_tail=True),
            warmup=warmup,
            iters=iters,
            ref_ms=m_pt.median_ms,
        )
        results.extend([m_pt, m_vsa, m_vsap, m_sol])

    print_results(results, title="P3.4 / P3.5 NA3D & Block-Sparse Video Attention (VSA2 / Sol-Attn)")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark P3 Attention Family on MPS.")
    parser.add_argument("--suite", choices=["all", "decode", "int8", "sparse"], default="all")
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    require_mps()
    console = Console()
    info = get_system_info()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    console.print(
        Panel(
            f"[bold]Hari P3 Attention Family Benchmark[/bold]\n"
            f"Device: {info.arch} | Metal 4: {has_metal4_support()} | dtype: {args.dtype}",
            title="System",
        )
    )

    all_results: list[BenchMetrics] = []
    if args.suite in ("all", "decode"):
        all_results.extend(bench_decode(dtype, args.dtype, args.warmup, args.iters, args.repeats))
    if args.suite in ("all", "int8") and has_metal4_support():
        all_results.extend(bench_int8_attn(dtype, args.dtype, args.warmup, args.iters))
    if args.suite in ("all", "sparse"):
        all_results.extend(bench_na_and_sparse(dtype, args.dtype, args.warmup, args.iters))

    if args.json is not None:
        save_results_json(all_results, args.json, metadata=asdict(info))
        console.print(f"[green]Saved JSON results to {args.json}[/green]")


if __name__ == "__main__":
    main()
