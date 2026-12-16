"""Quantization, dequantization, and fused quantized linear operators (FP8, MXFP8, NVFP4, INT8)."""

from .fp8 import (
    compile_dequantize_fp8_kernel,
    compile_dequantize_mxfp8_kernel,
    compile_mxfp8_mpp_gemm_kernel,
    compile_quantize_fp8_kernel,
    compile_quantize_mxfp8_kernel,
    dequantize_mxfp8,
    dequantize_per_tensor_fp8,
    quantize_mxfp8,
    quantize_per_tensor_fp8,
    scaled_mm_fp8,
    scaled_mm_mxfp8,
)
from .int8 import (
    compile_dequantize_int8_kernel,
    compile_int8_mpp_matmul_kernel,
    compile_quantize_int8_rowwise_kernel,
    compile_quantize_int8_tensorwise_kernel,
    dequantize_int8_simple,
    int8_linear,
    int8_linear_modulated,
    int8_linear_rms_modulated,
    mm_int8,
    quantize_int8_rowwise,
    quantize_int8_tensorwise,
)
from .nvfp4 import (
    compile_dequantize_nvfp4_kernel,
    compile_nvfp4_mpp_gemm_kernel,
    compile_quantize_nvfp4_kernel,
    dequantize_nvfp4,
    quantize_nvfp4,
    scaled_mm_nvfp4,
)

__all__ = [
    # FP8 & MXFP8
    "compile_quantize_fp8_kernel",
    "compile_dequantize_fp8_kernel",
    "compile_quantize_mxfp8_kernel",
    "compile_dequantize_mxfp8_kernel",
    "compile_mxfp8_mpp_gemm_kernel",
    "quantize_per_tensor_fp8",
    "dequantize_per_tensor_fp8",
    "quantize_mxfp8",
    "dequantize_mxfp8",
    "scaled_mm_fp8",
    "scaled_mm_mxfp8",
    # NVFP4
    "compile_quantize_nvfp4_kernel",
    "compile_dequantize_nvfp4_kernel",
    "compile_nvfp4_mpp_gemm_kernel",
    "quantize_nvfp4",
    "dequantize_nvfp4",
    "scaled_mm_nvfp4",
    # INT8 & W8A8 Linear
    "compile_quantize_int8_rowwise_kernel",
    "compile_quantize_int8_tensorwise_kernel",
    "compile_dequantize_int8_kernel",
    "compile_int8_mpp_matmul_kernel",
    "quantize_int8_rowwise",
    "quantize_int8_tensorwise",
    "dequantize_int8_simple",
    "mm_int8",
    "int8_linear",
    "int8_linear_modulated",
    "int8_linear_rms_modulated",
]
