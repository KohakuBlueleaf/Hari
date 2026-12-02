"""Inspect generated Metal Shading Language (MSL) source for Hari primitives & FlashAttention kernels."""

from __future__ import annotations

import argparse

import hari  # noqa: F401
from hari.ops import (
    build_gemm_kernel,
    build_rmsnorm_kernel,
    build_silu_mul_kernel,
    build_softmax_kernel,
    build_vector_add_kernel,
    compile_attention_kernel,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump generated MSL source for a TileLang / Metal 4 kernel.")
    parser.add_argument(
        "kernel",
        choices=[
            "vector_add",
            "silu_mul",
            "rmsnorm",
            "softmax",
            "gemm_m4",
            "gemm_m3",
            "attn_engine_a",
            "attn_engine_b",
            "attn_engine_b_masked",
        ],
    )
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--full", action="store_true", help="Include Metal headers and boilerplate.")
    args = parser.parse_args()

    if args.kernel == "vector_add":
        k = build_vector_add_kernel(1 << 20, dtype="float32")
    elif args.kernel == "silu_mul":
        k = build_silu_mul_kernel(1 << 20, dtype="float16")
    elif args.kernel == "rmsnorm":
        k = build_rmsnorm_kernel(1024, 4096, dtype="float16")
    elif args.kernel == "softmax":
        k = build_softmax_kernel(1024, 4096, dtype="float16")
    elif args.kernel == "gemm_m4":
        k = build_gemm_kernel(1024, 1024, 1024, block_M=128, block_N=128, threads=128, metal4=True, use_shared=False)
    elif args.kernel == "gemm_m3":
        k = build_gemm_kernel(1024, 1024, 1024, block_M=64, block_N=64, block_K=32, threads=128, metal4=False, use_shared=True)
    elif args.kernel == "attn_engine_a":
        k, dv_chunk = compile_attention_kernel(64, 64, dtype=args.dtype, has_tail=False)
        print(f"=== {args.kernel} ({args.dtype}, dv_chunk={dv_chunk}) ===")
        print(k.get_kernel_source(kernel_only=not args.full))
        return
    elif args.kernel == "attn_engine_b":
        k, dv_chunk = compile_attention_kernel(128, 128, dtype=args.dtype, has_tail=False)
        print(f"=== {args.kernel} ({args.dtype}, dv_chunk={dv_chunk}) ===")
        print(k.get_kernel_source(kernel_only=not args.full))
        return
    else:
        k, dv_chunk = compile_attention_kernel(128, 128, dtype=args.dtype, has_tail=True)
        print(f"=== {args.kernel} ({args.dtype}, dv_chunk={dv_chunk}) ===")
        print(k.get_kernel_source(kernel_only=not args.full))
        return

    print(f"=== {args.kernel} ===")
    print(f"block_info={k.block_info} grid_info={k.grid_info} py_params={k.python_params} msl_params={k.msl_params} reordered={k.reordered}")
    print(k.get_kernel_source(kernel_only=not args.full))


if __name__ == "__main__":
    main()
