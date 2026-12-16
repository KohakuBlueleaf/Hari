"""Inspect generated Metal Shading Language (MSL) source for Hari kernels."""

import argparse

import hari  # noqa: F401
from hari.ops import (
    build_gemm_kernel,
    build_silu_mul_kernel,
    build_softmax_kernel,
    build_vector_add_kernel,
    compile_adaln_kernel,
    compile_attention_kernel,
    compile_group_norm_silu_pad3d_kernel,
    compile_group_norm_stats3d_kernel,
    compile_layernorm_kernel,
    compile_rms_gated_residual_kernel,
    compile_rms_rope_kernel,
    compile_rmsnorm_kernel,
    compile_rope_kernel,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump generated MSL source for a TileLang / Metal kernel.")
    parser.add_argument(
        "kernel",
        choices=[
            "vector_add",
            "silu_mul",
            "rmsnorm",
            "layernorm",
            "adaln",
            "rms_adaln",
            "rms_gated_residual",
            "gn_stats3d",
            "gn_silu_pad3d",
            "apply_rope",
            "rms_rope",
            "softmax",
            "gemm_m4",
            "gemm_m3",
            "attn_engine_a",
            "attn_engine_b",
            "attn_engine_b_masked",
        ],
    )
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--full", action="store_true", help="Include Metal headers and boilerplate.")
    args = parser.parse_args()

    if args.kernel == "vector_add":
        k = build_vector_add_kernel(1 << 20, dtype="float32")
    elif args.kernel == "silu_mul":
        k = build_silu_mul_kernel(1 << 20, dtype="float16")
    elif args.kernel == "rmsnorm":
        k = compile_rmsnorm_kernel(args.dtype)
    elif args.kernel == "layernorm":
        k = compile_layernorm_kernel(args.dtype)
    elif args.kernel == "adaln":
        k = compile_adaln_kernel(args.dtype, subtract_mean=True)
    elif args.kernel == "rms_adaln":
        k = compile_adaln_kernel(args.dtype, subtract_mean=False)
    elif args.kernel == "rms_gated_residual":
        k = compile_rms_gated_residual_kernel(args.dtype)
    elif args.kernel == "gn_stats3d":
        k = compile_group_norm_stats3d_kernel(args.dtype)
    elif args.kernel == "gn_silu_pad3d":
        k = compile_group_norm_silu_pad3d_kernel(args.dtype)
    elif args.kernel == "apply_rope":
        k = compile_rope_kernel(args.dtype, "float32", paired=True)
    elif args.kernel == "rms_rope":
        k = compile_rms_rope_kernel(args.dtype, "float32", args.dtype, paired=True)
    elif args.kernel == "softmax":
        k = build_softmax_kernel(1024, 4096, dtype="float16")
    elif args.kernel == "gemm_m4":
        k = build_gemm_kernel(1024, 1024, 1024, block_M=128, block_N=128, threads=128, metal4=True, use_shared=False)
    elif args.kernel == "gemm_m3":
        k = build_gemm_kernel(1024, 1024, 1024, block_M=64, block_N=64, block_K=32, threads=128, metal4=False, use_shared=True)
    elif args.kernel == "attn_engine_a":
        attn_dt = "float16" if args.dtype == "float32" else args.dtype
        k, dv_chunk = compile_attention_kernel(64, 64, dtype=attn_dt, has_tail=False)
        print(f"=== {args.kernel} ({attn_dt}, dv_chunk={dv_chunk}) ===")
        print(k.get_kernel_source(kernel_only=not args.full))
        return
    elif args.kernel == "attn_engine_b":
        attn_dt = "float16" if args.dtype == "float32" else args.dtype
        k, dv_chunk = compile_attention_kernel(128, 128, dtype=attn_dt, has_tail=False)
        print(f"=== {args.kernel} ({attn_dt}, dv_chunk={dv_chunk}) ===")
        print(k.get_kernel_source(kernel_only=not args.full))
        return
    else:
        attn_dt = "float16" if args.dtype == "float32" else args.dtype
        k, dv_chunk = compile_attention_kernel(128, 128, dtype=attn_dt, has_tail=True)
        print(f"=== {args.kernel} ({attn_dt}, dv_chunk={dv_chunk}) ===")
        print(k.get_kernel_source(kernel_only=not args.full))
        return

    extra = f" requires_metal4={k.requires_metal4}" if hasattr(k, "requires_metal4") else ""
    print(f"=== {args.kernel} ({args.dtype}) ===")
    print(
        f"block_info={k.block_info} grid_info={k.grid_info} "
        f"py_params={k.python_params} msl_params={k.msl_params} reordered={k.reordered}{extra}"
    )
    print(k.get_kernel_source(kernel_only=not args.full))


if __name__ == "__main__":
    main()
