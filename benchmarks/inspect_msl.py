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
    compile_decode_split_kernel,
    compile_dequantize_fp8_kernel,
    compile_dequantize_int4_kernel,
    compile_dequantize_mxfp8_kernel,
    compile_dequantize_nvfp4_kernel,
    compile_group_norm_silu_pad3d_kernel,
    compile_group_norm_stats3d_kernel,
    compile_int8_attention_kernel,
    compile_int8_mpp_matmul_kernel,
    compile_layernorm_kernel,
    compile_metal3_attention_kernel,
    compile_mxfp8_mpp_gemm_kernel,
    compile_na3d_smem_kernel,
    compile_nvfp4_mpp_gemm_kernel,
    compile_quantize_fp8_kernel,
    compile_quantize_int4_groupwise_kernel,
    compile_quantize_int8_rowwise_kernel,
    compile_quantize_mxfp8_kernel,
    compile_quantize_nvfp4_kernel,
    compile_rms_gated_residual_kernel,
    compile_rms_rope_kernel,
    compile_rmsnorm_kernel,
    compile_rope_kernel,
    compile_sparse_mpp_attention_kernel,
    compile_tree_merge_kernel,
    compile_w4a16_gemv_kernel,
    compile_w4a16_mpp_kernel,
    compile_w4a8_mpp_kernel,
    compile_w8a16_gemv_kernel,
    compile_w8a16_mpp_kernel,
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
            "q_fp8",
            "dq_fp8",
            "q_mxfp8",
            "dq_mxfp8",
            "q_nvfp4",
            "dq_nvfp4",
            "q_int8_row",
            "int8_linear_m4",
            "mxfp8_gemm_m4",
            "nvfp4_gemm_m4",
            "q_int4_g128",
            "dq_int4",
            "w4a16_gemv",
            "w4a16_m4",
            "w4a8_m4",
            "w8a16_gemv",
            "w8a16_m4",
            "softmax",
            "gemm_m4",
            "gemm_m3",
            "attn_engine_a",
            "attn_engine_b",
            "attn_engine_b_masked",
            "attn_m3",
            "attn_decode",
            "attn_tree_merge",
            "attn_int8",
            "attn_na3d",
            "attn_sparse",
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
    elif args.kernel == "q_fp8":
        k = compile_quantize_fp8_kernel(args.dtype, "e4m3fn")
    elif args.kernel == "dq_fp8":
        k = compile_dequantize_fp8_kernel(args.dtype, "e4m3fn")
    elif args.kernel == "q_mxfp8":
        k = compile_quantize_mxfp8_kernel(args.dtype)
    elif args.kernel == "dq_mxfp8":
        k = compile_dequantize_mxfp8_kernel(args.dtype, "e4m3fn")
    elif args.kernel == "q_nvfp4":
        k = compile_quantize_nvfp4_kernel(args.dtype, hi_first=True)
    elif args.kernel == "dq_nvfp4":
        k = compile_dequantize_nvfp4_kernel(args.dtype, hi_first=True)
    elif args.kernel == "q_int8_row":
        k = compile_quantize_int8_rowwise_kernel(args.dtype, mode="rms_modulated")
    elif args.kernel == "int8_linear_m4":
        k = compile_int8_mpp_matmul_kernel(args.dtype, has_bias=True, has_residual=True)
    elif args.kernel == "mxfp8_gemm_m4":
        k = compile_mxfp8_mpp_gemm_kernel(args.dtype, has_bias=True, per_tensor=False)
    elif args.kernel == "nvfp4_gemm_m4":
        k = compile_nvfp4_mpp_gemm_kernel(args.dtype, has_bias=True, hi_first=True)
    elif args.kernel == "q_int4_g128":
        k = compile_quantize_int4_groupwise_kernel(args.dtype, group_size=128, symmetric=True)
    elif args.kernel == "dq_int4":
        k = compile_dequantize_int4_kernel(args.dtype, asymmetric=False, vectorized=True)
    elif args.kernel == "w4a16_gemv":
        dt = "bfloat16" if args.dtype == "float32" else args.dtype
        k = compile_w4a16_gemv_kernel(dt, dt, m_batch=1, asymmetric=False, has_bias=True)
    elif args.kernel == "w4a16_m4":
        dt = "bfloat16" if args.dtype == "float32" else args.dtype
        k = compile_w4a16_mpp_kernel(dt, dt, group_size=128, asymmetric=False, bm=64, bn=64, has_bias=True)
    elif args.kernel == "w4a8_m4":
        k = compile_w4a8_mpp_kernel(args.dtype, group_size=None, bm=64, bn=64, has_bias=True)
    elif args.kernel == "w8a16_gemv":
        dt = "bfloat16" if args.dtype == "float32" else args.dtype
        k = compile_w8a16_gemv_kernel(dt, dt, m_batch=1, has_bias=True)
    elif args.kernel == "w8a16_m4":
        dt = "bfloat16" if args.dtype == "float32" else args.dtype
        k = compile_w8a16_mpp_kernel(dt, dt, group_size=None, bm=64, bn=64, has_bias=True)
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
    elif args.kernel == "attn_m3":
        attn_dt = "float16" if args.dtype == "float32" else args.dtype
        k, _ = compile_metal3_attention_kernel(128, 128, dtype=attn_dt, has_key_mask=False)
    elif args.kernel == "attn_decode":
        attn_dt = "float16" if args.dtype == "float32" else args.dtype
        k = compile_decode_split_kernel(128, 128, dtype=attn_dt, q_per_tg=4, warps=4)
    elif args.kernel == "attn_tree_merge":
        k = compile_tree_merge_kernel(args.dtype, return_lse=True)
    elif args.kernel == "attn_int8":
        attn_dt = "float16" if args.dtype == "float32" else args.dtype
        k, _ = compile_int8_attention_kernel(128, 128, out_dtype=attn_dt, pv_quant="int8", masked=False)
    elif args.kernel == "attn_na3d":
        attn_dt = "float16" if args.dtype == "float32" else args.dtype
        k = compile_na3d_smem_kernel(64, dtype=attn_dt)
    elif args.kernel == "attn_sparse":
        attn_dt = "float16" if args.dtype == "float32" else args.dtype
        k, _ = compile_sparse_mpp_attention_kernel(128, 128, dtype=attn_dt, has_pooled_tail=True)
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
