"""INT4 / UINT4 groupwise & per-channel quantization, Metal 3 GEMV, and Metal 4 MPP W4A16 / W4A8 linear.

Packing contract (matches Apple Metal 4 ``metal::int4b_format`` & ``metal::uint4b_format`` directly):
- Packed weight storage is ``uint8`` of shape ``[..., K // 2]`` (zero repacking for M5+ MPP!).
- Byte ``k // 2`` stores element ``k`` (even) in the low nibble ``byte & 0x0F`` and element
  ``k + 1`` (odd) in the high nibble ``(byte >> 4) & 0x0F``.
- Symmetric mode (``symmetric=True``, ``zeros=None``): 4-bit two's-complement ``[-8, 7]``,
  dequantized as ``w_hat = q * scale``.
- Asymmetric mode (``symmetric=False``, ``zeros`` provided): 4-bit unsigned ``[0, 15]``,
  dequantized as ``w_hat = (q - zero) * scale``.

Execution tiers:
- **Decode (``M <= 4`` on M5+, ``M <= 8`` on M1–M4)**: Metal 3 vectorized ``uint2`` SIMD-group
  W4A16 GEMV (portable M1–M5, >410 GB/s, 3.1x+ faster than BF16 ``F.linear`` at ``M=1``).
- **Metal 4 MPP (M5+, ``has_mpp_int4_support()``)**:
  - Native ``bfloat/half x int4b_format/uint4b_format -> float`` W4A16 cooperative-tensor GEMM
    (up to 58.7 TF prefill, 44.2 TF at M=64, 0 temp weight RAM, fused bias + residual epilogue).
  - Native ``int8_t x int4b_format -> int32_t`` W4A8 cooperative-tensor GEMM
    (up to 84.3 TOPS prefill, 58.3 TOPS at M=64, 4.0x BF16 at M=16, fused scale/bias/residual).
- **Large-M groupwise prefill (``fused=None/False``) & Metal 3 fallback**:
  Fast vectorized Metal 3 ``dequantize_int4`` (~473 GB/s) + ``F.linear``.
"""

from functools import lru_cache

import torch
import torch.nn.functional as F

from hari.runtime import (
    MetalDynamicKernel,
    cached_int32_meta,
    has_mpp_int4_support,
)

from .int8 import quantize_int8_rowwise

_TORCH_TO_MSL_FLOAT = {
    torch.float16: "half",
    torch.bfloat16: "bfloat",
    torch.float32: "float",
}

_TORCH_TO_STR = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


def _pow2_shift(n: int) -> int:
    """Return log2(n) if n is a positive power of 2, else -1."""
    if n > 0 and (n & (n - 1)) == 0:
        return n.bit_length() - 1
    return -1


def _resolve_residual(
    residual: torch.Tensor | None,
    residual_scale: torch.Tensor | float | None,
    m: int,
    n: int,
    device: torch.device,
    out_dtype: torch.dtype,
) -> tuple[bool, torch.Tensor | None, torch.Tensor | None, bool]:
    """Validate optional residual & residual_scale and check whether epilogue fusion applies."""
    if residual is None:
        return False, None, None, False
    if residual_scale is None:
        rs_t = torch.ones((1,), device=device, dtype=out_dtype)
    elif not isinstance(residual_scale, torch.Tensor):
        rs_t = torch.tensor([float(residual_scale)], device=device, dtype=out_dtype)
    else:
        rs_t = residual_scale.to(device=device, dtype=out_dtype).contiguous()

    fuse = residual.numel() == m * n and rs_t.numel() in (1, n)
    if fuse:
        res_c = residual.to(device=device, dtype=out_dtype).reshape(m, n).contiguous()
        rs_c = rs_t.reshape(-1).contiguous()
        return True, res_c, rs_c, (rs_c.numel() == n and n > 1)
    return False, residual, rs_t, False


# =============================================================================
# 1. Metal 3 INT4 / UINT4 Quantize & Dequantize Kernels (M1-M5, Zero-Recompile)
# =============================================================================


@lru_cache(maxsize=64)
def compile_quantize_int4_groupwise_kernel(
    in_dtype: str = "bfloat16",
    group_size: int = 128,
    symmetric: bool = True,
) -> MetalDynamicKernel:
    """Zero-recompile Metal 3 0-SMEM warp-butterfly INT4/UINT4 groupwise quantizer.

    Each SIMD-group (32 threads) processes one group of ``group_size`` elements
    (``group_size`` must be a positive multiple of 64 or equal to 32; specifically
    ``group_size % 32 == 0`` and ``(group_size // 32) % 2 == 0`` or ``group_size == 32``).
    For ``group_size == 32``, each lane handles 1 element and pairs via ``simd_shuffle_xor(q, 1)``
    to pack bytes without shared memory or barriers. For ``group_size >= 64`` (multiples of 64),
    each lane handles ``epl = group_size // 32`` (even!) elements and packs ``epl // 2`` bytes
    directly.

    meta (4 int32): ``[rows, K, n_groups, gx]``
    Grid: ``(min(total_groups, 32768), ceildiv(total_groups, 32768), 1)``, block ``(128, 1, 1)``
    (4 warps = 4 groups per threadgroup).
    """
    if group_size < 32 or group_size % 32 != 0:
        raise ValueError(f"group_size must be a multiple of 32, got {group_size}")
    c_in = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[in_dtype]
    sym_tag = "sym" if symmetric else "asym"
    k_name = f"hari_quant_int4_{in_dtype}_g{group_size}_{sym_tag}"
    epl = group_size // 32  # elements per lane (1 for g32, 2 for g64, 4 for g128, 8 for g256)

    zeros_param = "" if symmetric else "    device float* Zeros [[buffer(3)]],\n"
    meta_buf = 3 if symmetric else 4

    if epl == 1:
        # group_size == 32: 1 element per lane, pair even/odd lanes via simd_shuffle_xor(1)
        if symmetric:
            body = """
    float v = float(X[(size_t)row * K + g_base + lane]);
    float amax = simd_max(fabs(v));
    float sc = max(amax / 7.0f, 1e-30f);
    if (lane == 0) Scales[(size_t)row * n_groups + g] = sc;
    int q = clamp(int(rint(v / sc)), -8, 7) & 0xF;
    int q_hi = simd_shuffle_xor(q, 1);
    if ((lane & 1u) == 0u) {
        Q[(size_t)row * (K >> 1) + ((g_base + lane) >> 1)] = uchar(q | (q_hi << 4));
    }
"""
        else:
            body = """
    float v = float(X[(size_t)row * K + g_base + lane]);
    float vmin = simd_min(v);
    float vmax = simd_max(v);
    float sc = max((vmax - vmin) / 15.0f, 1e-30f);
    float zp = clamp(rint(-vmin / sc), 0.0f, 15.0f);
    if (lane == 0) {
        Scales[(size_t)row * n_groups + g] = sc;
        Zeros[(size_t)row * n_groups + g] = zp;
    }
    int q = clamp(int(rint(v / sc + zp)), 0, 15);
    int q_hi = simd_shuffle_xor(q, 1);
    if ((lane & 1u) == 0u) {
        Q[(size_t)row * (K >> 1) + ((g_base + lane) >> 1)] = uchar(q | (q_hi << 4));
    }
"""
    else:
        # group_size >= 64 (multiple of 64 -> epl is even): each lane owns epl contiguous elements
        # k0 = g_base + lane * epl -> packs epl/2 contiguous bytes with zero cross-lane shuffle!
        if symmetric:
            body = f"""
    const device {c_in}* x_ptr = X + (size_t)row * K + g_base + (int)lane * {epl};
    float vals[{epl}];
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) {{
        vals[i] = float(x_ptr[i]);
        local_max = max(local_max, fabs(vals[i]));
    }}
    float amax = simd_max(local_max);
    float sc = max(amax / 7.0f, 1e-30f);
    if (lane == 0) Scales[(size_t)row * n_groups + g] = sc;
    float inv_sc = 1.0f / sc;
    device uchar* q_ptr = Q + (size_t)row * (K >> 1) + ((g_base + (int)lane * {epl}) >> 1);
    #pragma unroll
    for (int i = 0; i < {epl // 2}; ++i) {{
        int q0 = clamp(int(rint(vals[2 * i] * inv_sc)), -8, 7) & 0xF;
        int q1 = clamp(int(rint(vals[2 * i + 1] * inv_sc)), -8, 7) & 0xF;
        q_ptr[i] = uchar(q0 | (q1 << 4));
    }}
"""
        else:
            body = f"""
    const device {c_in}* x_ptr = X + (size_t)row * K + g_base + (int)lane * {epl};
    float vals[{epl}];
    float local_min = float(x_ptr[0]);
    float local_max = local_min;
    #pragma unroll
    for (int i = 0; i < {epl}; ++i) {{
        vals[i] = float(x_ptr[i]);
        local_min = min(local_min, vals[i]);
        local_max = max(local_max, vals[i]);
    }}
    float vmin = simd_min(local_min);
    float vmax = simd_max(local_max);
    float sc = max((vmax - vmin) / 15.0f, 1e-30f);
    float zp = clamp(rint(-vmin / sc), 0.0f, 15.0f);
    if (lane == 0) {{
        Scales[(size_t)row * n_groups + g] = sc;
        Zeros[(size_t)row * n_groups + g] = zp;
    }}
    float inv_sc = 1.0f / sc;
    device uchar* q_ptr = Q + (size_t)row * (K >> 1) + ((g_base + (int)lane * {epl}) >> 1);
    #pragma unroll
    for (int i = 0; i < {epl // 2}; ++i) {{
        int q0 = clamp(int(rint(vals[2 * i] * inv_sc + zp)), 0, 15);
        int q1 = clamp(int(rint(vals[2 * i + 1] * inv_sc + zp)), 0, 15);
        q_ptr[i] = uchar(q0 | (q1 << 4));
    }}
"""

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_in}* X [[buffer(0)]],
    device uchar* Q [[buffer(1)]],
    device float* Scales [[buffer(2)]],
{zeros_param}    const device int* meta [[buffer({meta_buf})]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int rows = meta[0];
    int K = meta[1];
    int n_groups = meta[2];
    int gx = meta[3];
    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;
    int tg_idx = (int)tgid.y * gx + (int)tgid.x;
    int flat_g = tg_idx * 4 + warp_id;
    int total_g = rows * n_groups;
    if (flat_g >= total_g) return;

    int row = flat_g / n_groups;
    int g = flat_g - row * n_groups;
    int g_base = g * {group_size};
{body}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=32)
def compile_quantize_int4_rowwise_kernel(
    in_dtype: str = "bfloat16",
    symmetric: bool = True,
    threads: int = 256,
) -> MetalDynamicKernel:
    """Zero-recompile Metal 3 per-row (per-channel) INT4/UINT4 quantizer for arbitrary even K.

    meta (4 int32): ``[rows, K, gx, 0]``
    """
    c_in = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[in_dtype]
    sym_tag = "sym" if symmetric else "asym"
    k_name = f"hari_quant_int4_row_{in_dtype}_{sym_tag}_t{threads}"
    num_warps = threads // 32
    zeros_param = "" if symmetric else "    device float* Zeros [[buffer(3)]],\n"
    meta_buf = 3 if symmetric else 4

    if symmetric:
        reduce_body = f"""
    threadgroup float smem[{num_warps}];
    float local_max = 0.0f;
    for (int k = (int)tid * 2; k < K; k += {threads * 2}) {{
        local_max = max(local_max, fabs(float(x_row[k])));
        local_max = max(local_max, fabs(float(x_row[k + 1])));
    }}
    float wmax = simd_max(local_max);
    if (lane == 0u) smem[warp_id] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp_id == 0) {{
        float v = (lane < {num_warps}u) ? smem[lane] : 0.0f;
        float rmax = simd_max(v);
        if (lane == 0u) {{
            float sc = max(rmax / 7.0f, 1e-30f);
            smem[0] = sc;
            Scales[row] = sc;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sc = 1.0f / smem[0];
    for (int b = (int)tid; b < (K >> 1); b += {threads}) {{
        int q0 = clamp(int(rint(float(x_row[b * 2]) * inv_sc)), -8, 7) & 0xF;
        int q1 = clamp(int(rint(float(x_row[b * 2 + 1]) * inv_sc)), -8, 7) & 0xF;
        q_row[b] = uchar(q0 | (q1 << 4));
    }}
"""
    else:
        reduce_body = f"""
    threadgroup float smem_min[{num_warps}];
    threadgroup float smem_max[{num_warps}];
    float local_min = 3.402823466e+38f;
    float local_max = -3.402823466e+38f;
    for (int k = (int)tid * 2; k < K; k += {threads * 2}) {{
        float v0 = float(x_row[k]);
        float v1 = float(x_row[k + 1]);
        local_min = min(local_min, min(v0, v1));
        local_max = max(local_max, max(v0, v1));
    }}
    float wmin = simd_min(local_min);
    float wmax = simd_max(local_max);
    if (lane == 0u) {{
        smem_min[warp_id] = wmin;
        smem_max[warp_id] = wmax;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp_id == 0) {{
        float vmin_l = (lane < {num_warps}u) ? smem_min[lane] : 3.402823466e+38f;
        float vmax_l = (lane < {num_warps}u) ? smem_max[lane] : -3.402823466e+38f;
        float rmin = simd_min(vmin_l);
        float rmax = simd_max(vmax_l);
        if (lane == 0u) {{
            float sc = max((rmax - rmin) / 15.0f, 1e-30f);
            float zp = clamp(rint(-rmin / sc), 0.0f, 15.0f);
            smem_min[0] = sc;
            smem_max[0] = zp;
            Scales[row] = sc;
            Zeros[row] = zp;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sc = 1.0f / smem_min[0];
    float zp = smem_max[0];
    for (int b = (int)tid; b < (K >> 1); b += {threads}) {{
        int q0 = clamp(int(rint(float(x_row[b * 2]) * inv_sc + zp)), 0, 15);
        int q1 = clamp(int(rint(float(x_row[b * 2 + 1]) * inv_sc + zp)), 0, 15);
        q_row[b] = uchar(q0 | (q1 << 4));
    }}
"""

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_in}* X [[buffer(0)]],
    device uchar* Q [[buffer(1)]],
    device float* Scales [[buffer(2)]],
{zeros_param}    const device int* meta [[buffer({meta_buf})]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int rows = meta[0];
    int K = meta[1];
    int gx = meta[2];
    int row = (int)tgid.y * gx + (int)tgid.x;
    if (row >= rows) return;

    int warp_id = (int)(tid >> 5);
    uint lane = tid & 31u;
    const device {c_in}* x_row = X + (size_t)row * K;
    device uchar* q_row = Q + (size_t)row * (K >> 1);
{reduce_body}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(threads, 1, 1), requires_metal4=False
    )


@lru_cache(maxsize=32)
def compile_dequantize_int4_kernel(
    out_dtype: str = "bfloat16",
    asymmetric: bool = False,
    vectorized: bool = True,
) -> MetalDynamicKernel:
    """Zero-recompile Metal 3 INT4/UINT4 dequantizer (supports per-channel & any group_size).

    When ``vectorized=True`` (requires ``K % 16 == 0`` and ``group_size % 16 == 0``), each thread
    loads 8 bytes (``uint2`` = 16 nibbles) and writes 16 output elements (~473 GB/s on M5 Max).
    When ``vectorized=False``, each thread unpacks 1 byte (2 elements) for arbitrary even ``K``.

    meta (6 int32): ``[rows, K, group_size, n_groups, gs_shift, gx]``
    """
    c_out = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[out_dtype]
    asym_tag = "asym" if asymmetric else "sym"
    vec_tag = "vec16" if vectorized else "byte2"
    k_name = f"hari_dequant_int4_{out_dtype}_{asym_tag}_{vec_tag}"

    zeros_param = "    const device float* Zeros [[buffer(2)]],\n" if asymmetric else ""
    out_buf = 3 if asymmetric else 2
    meta_buf = 4 if asymmetric else 3

    if vectorized:
        unpack_lo = (
            "dst[i] = {c_out}((float((p0 >> (i * 4)) & 0xFu) - zp) * sc);".format(c_out=c_out)
            if asymmetric
            else "dst[i] = {c_out}(float(int(((p0 >> (i * 4)) & 0xFu) << 28) >> 28) * sc);".format(c_out=c_out)
        )
        unpack_hi = (
            "dst[8 + i] = {c_out}((float((p1 >> (i * 4)) & 0xFu) - zp) * sc);".format(c_out=c_out)
            if asymmetric
            else "dst[8 + i] = {c_out}(float(int(((p1 >> (i * 4)) & 0xFu) << 28) >> 28) * sc);".format(c_out=c_out)
        )
        zp_load = "    float zp = Zeros[s_idx];" if asymmetric else ""
        body = f"""
    int chunks_per_row = K >> 4;
    int total_chunks = rows * chunks_per_row;
    int idx = ((int)tgid.y * gx + (int)tgid.x) * 256 + (int)tid;
    if (idx >= total_chunks) return;

    int row = idx / chunks_per_row;
    int c = idx - row * chunks_per_row;
    int k = c << 4;
    int g = (n_groups == 1) ? 0 : ((gs_shift >= 0) ? (k >> gs_shift) : (k / gs));
    size_t s_idx = (size_t)row * n_groups + g;
    float sc = Scales[s_idx];
{zp_load}
    uint2 packed = *reinterpret_cast<const device uint2*>(Q + (size_t)row * (K >> 1) + (k >> 1));
    device {c_out}* dst = Out + (size_t)row * K + k;
    uint p0 = packed.x;
    uint p1 = packed.y;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {{
        {unpack_lo}
    }}
    #pragma unroll
    for (int i = 0; i < 8; ++i) {{
        {unpack_hi}
    }}
"""
    else:
        zp_load = "    float zp = Zeros[s_idx];" if asymmetric else ""
        if asymmetric:
            pair_stmt = (
                f"    dst[0] = {c_out}((float(b & 0xFu) - zp) * sc);\n"
                f"    dst[1] = {c_out}((float((b >> 4) & 0xFu) - zp) * sc);"
            )
        else:
            pair_stmt = (
                f"    int q0 = int((b & 0xFu) << 28) >> 28;\n"
                f"    int q1 = int(((b >> 4) & 0xFu) << 28) >> 28;\n"
                f"    dst[0] = {c_out}(float(q0) * sc);\n"
                f"    dst[1] = {c_out}(float(q1) * sc);"
            )
        body = f"""
    int bytes_per_row = K >> 1;
    int total_bytes = rows * bytes_per_row;
    int idx = ((int)tgid.y * gx + (int)tgid.x) * 256 + (int)tid;
    if (idx >= total_bytes) return;

    int row = idx / bytes_per_row;
    int bi = idx - row * bytes_per_row;
    int k = bi << 1;
    int g = (n_groups == 1) ? 0 : ((gs_shift >= 0) ? (k >> gs_shift) : (k / gs));
    size_t s_idx = (size_t)row * n_groups + g;
    float sc = Scales[s_idx];
{zp_load}
    uint b = uint(Q[(size_t)row * bytes_per_row + bi]);
    device {c_out}* dst = Out + (size_t)row * K + k;
{pair_stmt}
"""

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device uchar* Q [[buffer(0)]],
    const device float* Scales [[buffer(1)]],
{zeros_param}    device {c_out}* Out [[buffer({out_buf})]],
    const device int* meta [[buffer({meta_buf})]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int rows = meta[0];
    int K = meta[1];
    int gs = meta[2];
    int n_groups = meta[3];
    int gs_shift = meta[4];
    int gx = meta[5];
{body}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(256, 1, 1), requires_metal4=False
    )


# =============================================================================
# 2. Metal 3 Vectorized SIMD-Group W4A16 GEMV (M1-M5 Decode, M <= 8)
# =============================================================================


@lru_cache(maxsize=64)
def compile_w4a16_gemv_kernel(
    in_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
    m_batch: int = 1,
    asymmetric: bool = False,
    has_bias: bool = False,
    has_residual: bool = False,
    per_channel_res: bool = False,
) -> MetalDynamicKernel:
    """Zero-recompile Metal 3 vectorized ``uint2`` SIMD-group W4A16 GEMV (works on M1–M5).

    Each threadgroup has 4 warps (128 threads), computing 4 output channels ``n``.
    Each lane loads 8 bytes (16 packed 4-bit weights) per K-step (512 K elements per warp step),
    requiring ``K % 16 == 0`` and ``group_size % 16 == 0`` (or per-channel ``n_groups == 1``).

    meta (6 int32): ``[M, N, K, gs, n_groups, gs_shift]``
    """
    c_in = {"float16": "half", "bfloat16": "bfloat"}[in_dtype]
    c_out = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[out_dtype]
    flags = (
        f"m{m_batch}_{'asym' if asymmetric else 'sym'}_"
        f"{'b' if has_bias else 'nb'}_"
        f"{'res' if has_residual else 'nres'}_"
        f"{'pcr' if per_channel_res else 'scr'}"
    )
    k_name = f"hari_gemv_w4a16_{in_dtype}_{out_dtype}_{flags}"

    buf_idx = 3
    extra_params = []
    if asymmetric:
        extra_params.append(f"    const device float* Zeros [[buffer({buf_idx})]],")
        buf_idx += 1
    extra_params.append(f"    device {c_out}* C [[buffer({buf_idx})]],")
    buf_idx += 1
    if has_bias:
        extra_params.append(f"    const device {c_out}* Bias [[buffer({buf_idx})]],")
        buf_idx += 1
    if has_residual:
        extra_params.append(f"    const device {c_out}* Res [[buffer({buf_idx})]],")
        buf_idx += 1
        extra_params.append(f"    const device {c_out}* ResSc [[buffer({buf_idx})]],")
        buf_idx += 1
    extra_params.append(f"    const device int* meta [[buffer({buf_idx})]],")
    extra_str = "\n".join(extra_params)

    z_row_decl = "const device float* z_row = Zeros + (size_t)n * n_groups;" if asymmetric else ""
    zp_expr = "float zp = z_row[g];" if asymmetric else ""
    unpack_0 = (
        "wv[i] = (float((p0 >> (i * 4)) & 0xFu) - zp) * sc;"
        if asymmetric
        else "wv[i] = float(int(((p0 >> (i * 4)) & 0xFu) << 28) >> 28) * sc;"
    )
    unpack_1 = (
        "wv[8 + i] = (float((p1 >> (i * 4)) & 0xFu) - zp) * sc;"
        if asymmetric
        else "wv[8 + i] = float(int(((p1 >> (i * 4)) & 0xFu) << 28) >> 28) * sc;"
    )

    bias_stmt = f"val = float({c_out}(val)) + float(Bias[n]);" if has_bias else ""
    if has_residual:
        rsc_expr = "float(ResSc[n])" if per_channel_res else "float(ResSc[0])"
        store_stmt = (
            f"{c_out} y_lin = {c_out}(val);\n"
            f"                C[(size_t)m * N + n] = {c_out}(float(Res[(size_t)m * N + n]) + {rsc_expr} * float(y_lin));"
        )
    else:
        store_stmt = f"C[(size_t)m * N + n] = {c_out}(val);"

    msl = f"""#include <metal_stdlib>
using namespace metal;

kernel void {k_name}(
    const device {c_in}* A [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device float* Scales [[buffer(2)]],
{extra_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int M = meta[0];
    int N = meta[1];
    int K = meta[2];
    int gs = meta[3];
    int n_groups = meta[4];
    int gs_shift = meta[5];

    uint warp_id = tid >> 5;
    uint lane = tid & 31u;
    int n = (int)(tgid.x * 4u + warp_id);
    if (n >= N) return;

    float acc[{m_batch}];
    #pragma unroll
    for (int m = 0; m < {m_batch}; ++m) acc[m] = 0.0f;

    const device uchar* w_row = W + (size_t)n * (K >> 1);
    const device float* s_row = Scales + (size_t)n * n_groups;
    {z_row_decl}

    for (int k = (int)lane * 16; k < K; k += 512) {{
        int g = (n_groups == 1) ? 0 : ((gs_shift >= 0) ? (k >> gs_shift) : (k / gs));
        float sc = s_row[g];
        {zp_expr}

        uint2 packed = *reinterpret_cast<const device uint2*>(w_row + (k >> 1));
        uint p0 = packed.x;
        uint p1 = packed.y;

        float wv[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {{
            {unpack_0}
        }}
        #pragma unroll
        for (int i = 0; i < 8; ++i) {{
            {unpack_1}
        }}

        #pragma unroll
        for (int m = 0; m < {m_batch}; ++m) {{
            if (m < M) {{
                const device {c_in}* a_ptr = A + (size_t)m * K + k;
                float sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {{
                    sum = fma(float(a_ptr[i]), wv[i], sum);
                }}
                acc[m] += sum;
            }}
        }}
    }}

    #pragma unroll
    for (int m = 0; m < {m_batch}; ++m) {{
        if (m < M) {{
            float val = simd_sum(acc[m]);
            if (lane == 0u) {{
                {bias_stmt}
                {store_stmt}
            }}
        }}
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(128, 1, 1), requires_metal4=False
    )


# =============================================================================
# 3. Metal 4 MPP Native W4A16 Linear (bfloat/half x int4b/uint4b -> float)
# =============================================================================


@lru_cache(maxsize=128)
def compile_w4a16_mpp_kernel(
    in_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
    *,
    group_size: int | None = None,
    asymmetric: bool = False,
    bm: int = 64,
    bn: int = 64,
    has_bias: bool = False,
    has_residual: bool = False,
    per_channel_res: bool = False,
) -> MetalDynamicKernel:
    """Zero-recompile Metal 4 MPP native W4A16 linear kernel.

    Uses Apple M5+ hardware ``metal::int4b_format`` (symmetric) or ``metal::uint4b_format``
    (asymmetric with exact zero-point subtraction via cooperatively computed ``a_sum[BM]``).

    meta (6 int32): ``[M, N, K, gx, gy, n_groups]``
    """
    c_in = {"float16": "half", "bfloat16": "bfloat"}[in_dtype]
    c_out = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[out_dtype]
    b_fmt = "uint4b_format" if asymmetric else "int4b_format"
    g_tag = "pc" if group_size is None else f"g{group_size}"
    flags = (
        f"{g_tag}_{'asym' if asymmetric else 'sym'}_{bm}x{bn}_"
        f"{'b' if has_bias else 'nb'}_"
        f"{'res' if has_residual else 'nres'}_"
        f"{'pcr' if per_channel_res else 'scr'}"
    )
    k_name = f"hari_mpp_w4a16_{in_dtype}_{out_dtype}_{flags}"
    warps = 4
    swiz = 4

    buf_idx = 3
    extra_params = []
    if asymmetric:
        extra_params.append(f"    const device float* Zeros [[buffer({buf_idx})]],")
        buf_idx += 1
    extra_params.append(f"    device {c_out}* C [[buffer({buf_idx})]],")
    buf_idx += 1
    if has_bias:
        extra_params.append(f"    const device {c_out}* Bias [[buffer({buf_idx})]],")
        buf_idx += 1
    if has_residual:
        extra_params.append(f"    const device {c_out}* Res [[buffer({buf_idx})]],")
        buf_idx += 1
        extra_params.append(f"    const device {c_out}* ResSc [[buffer({buf_idx})]],")
        buf_idx += 1
    extra_params.append(f"    const device int* meta [[buffer({buf_idx})]],")
    extra_str = "\n".join(extra_params)

    res_init = "" if (not has_residual or per_channel_res) else "float r_sc0 = float(ResSc[0]);"
    bias_line = f"val = float({c_out}(val)) + float(Bias[col]);" if has_bias else ""
    if has_residual:
        rsc_expr = "float(ResSc[col])" if per_channel_res else "r_sc0"
        store_stmt = (
            f"{c_out} y_lin = {c_out}(val);\n"
            f"                C[(size_t)row * N + col] = {c_out}(float(Res[(size_t)row * N + col]) + {rsc_expr} * float(y_lin));"
        )
    else:
        store_stmt = f"C[(size_t)row * N + col] = {c_out}(val);"

    if group_size is None:
        # Per-channel full dynamic K
        if asymmetric:
            asym_smem = f"    threadgroup float a_sum[{bm}];"
            asym_compute = f"""
    for (int r = (int)tid; r < {bm}; r += {warps * 32}) {{
        int row = bm + r;
        float s = 0.0f;
        if (row < M) {{
            const device {c_in}* a_row = A + (size_t)row * K;
            for (int k = 0; k < K; ++k) s += float(a_row[k]);
        }}
        a_sum[r] = s;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
            val_expr = "(cT[i] - a_sum[idx[1]] * Zeros[col]) * Scales[col]"
        else:
            asym_smem = ""
            asym_compute = ""
            val_expr = "cT[i] * Scales[col]"

        compute_body = f"""
{asym_smem}
    auto tA = tensor<device {c_in}, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device {b_fmt}, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(K, N));
    constexpr auto desc = matmul2d_descriptor({bm}, {bn}, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<{warps}>> op;

    auto mA = tA.slice(0, bm);
    auto mB = tB.slice(0, bn);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }}
    op.run(mA, mB, cT);
{asym_compute}
    {res_init}
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) {{
            auto idx = cT.get_multidimensional_index(i);
            int col = bn + idx[0];
            int row = bm + idx[1];
            if (row < M && col < N) {{
                float val = {val_expr};
                {bias_line}
                {store_stmt}
            }}
        }}
    }}
"""
    else:
        # Groupwise K-loop with BK = group_size (multiple of 32)
        if asymmetric:
            smem_decl = (
                f"    threadgroup float s_buf[{bn}];\n"
                f"    threadgroup float z_buf[{bn}];\n"
                f"    threadgroup float a_sum[{bm}];"
            )
            load_grp_meta = f"""
        if ((int)tid < {bn}) {{
            int col = bn + (int)tid;
            s_buf[tid] = (col < N) ? Scales[(size_t)col * n_groups + g] : 0.0f;
            z_buf[tid] = (col < N) ? Zeros[(size_t)col * n_groups + g] : 0.0f;
        }}
        for (int r = (int)tid; r < {bm}; r += {warps * 32}) {{
            int row = bm + r;
            float s = 0.0f;
            if (row < M) {{
                const device {c_in}* a_row = A + (size_t)row * K + g * {group_size};
                for (int k = 0; k < {group_size}; ++k) s += float(a_row[k]);
            }}
            a_sum[r] = s;
        }}
"""
            acc_stmt = "cAcc[i] = fma(cGrp[i] - a_sum[idx[1]] * z_buf[idx[0]], s_buf[idx[0]], cAcc[i]);"
        else:
            smem_decl = f"    threadgroup float s_buf[{bn}];"
            load_grp_meta = f"""
        if ((int)tid < {bn}) {{
            int col = bn + (int)tid;
            s_buf[tid] = (col < N) ? Scales[(size_t)col * n_groups + g] : 0.0f;
        }}
"""
            acc_stmt = "cAcc[i] = fma(cGrp[i], s_buf[idx[0]], cAcc[i]);"

        compute_body = f"""
{smem_decl}
    auto tA = tensor<device {c_in}, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device {b_fmt}, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(K, N));
    constexpr auto desc = matmul2d_descriptor(
        {bm}, {bn}, {group_size}, false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<{warps}>> op;

    auto mA0 = tA.slice(0, bm);
    auto mB0 = tB.slice(0, bn);
    auto cAcc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    auto cGrp = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }}

    for (int g = 0; g < n_groups; ++g) {{
{load_grp_meta}
        auto mA = tA.slice(g * {group_size}, bm);
        auto mB = tB.slice(g * {group_size}, bn);
        op.run(mA, mB, cGrp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{
            if (cAcc.is_valid_element(i)) {{
                auto idx = cAcc.get_multidimensional_index(i);
                {acc_stmt}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    {res_init}
    #pragma unroll
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{
        if (cAcc.is_valid_element(i)) {{
            auto idx = cAcc.get_multidimensional_index(i);
            int col = bn + idx[0];
            int row = bm + idx[1];
            if (row < M && col < N) {{
                float val = cAcc[i];
                {bias_line}
                {store_stmt}
            }}
        }}
    }}
"""

    msl = f"""#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void {k_name}(
    device {c_in}* A [[buffer(0)]],
    device uchar* B [[buffer(1)]],
    const device float* Scales [[buffer(2)]],
{extra_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int M = meta[0], N = meta[1], K = meta[2];
    int gx_dim = meta[3], gy_dim = meta[4], n_groups = meta[5];
    int group_m = {swiz};
    int flat = (int)tgid.y * gx_dim + (int)tgid.x;
    int num_in_grp = group_m * gx_dim;
    int grp_id = flat / num_in_grp;
    int first_m = grp_id * group_m;
    int grp_size_m = min(gy_dim - first_m, group_m);
    int in_grp = flat % num_in_grp;
    int bm = (first_m + (in_grp % grp_size_m)) * {bm};
    int bn = (in_grp / grp_size_m) * {bn};
    if (bm >= M || bn >= N) return;
{compute_body}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(warps * 32, 1, 1), requires_metal4=True
    )


# =============================================================================
# 4. Metal 4 MPP Native W4A8 Linear (int8_t x int4b_format -> int32_t)
# =============================================================================


@lru_cache(maxsize=128)
def compile_w4a8_mpp_kernel(
    out_dtype: str = "bfloat16",
    *,
    group_size: int | None = None,
    bm: int = 64,
    bn: int = 64,
    has_bias: bool = False,
    has_residual: bool = False,
    per_channel_res: bool = False,
) -> MetalDynamicKernel:
    """Zero-recompile Metal 4 MPP native W4A8 linear kernel (``int8_t x int4b_format -> int32_t``).

    Sustains up to 84.3 TOPS at ``4096x12288x3072`` and 4.0x BF16 ``F.linear`` at ``M=16``.
    Supports per-channel (``group_size=None``) and groupwise (``group_size in (32, 64, 128)``)
    symmetric INT4 weights with per-row FP32 activation scales ``XS`` and fused bias + residual.

    meta (6 int32): ``[M, N, K, gx, gy, n_groups]``
    """
    c_out = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[out_dtype]
    g_tag = "pc" if group_size is None else f"g{group_size}"
    flags = (
        f"{g_tag}_{bm}x{bn}_"
        f"{'b' if has_bias else 'nb'}_"
        f"{'res' if has_residual else 'nres'}_"
        f"{'pcr' if per_channel_res else 'scr'}"
    )
    k_name = f"hari_mpp_w4a8_{out_dtype}_{flags}"
    warps = 4
    swiz = 4

    buf_idx = 5
    extra_params = []
    if has_bias:
        extra_params.append(f"    const device {c_out}* Bias [[buffer({buf_idx})]],")
        buf_idx += 1
    if has_residual:
        extra_params.append(f"    const device {c_out}* Res [[buffer({buf_idx})]],")
        buf_idx += 1
        extra_params.append(f"    const device {c_out}* ResSc [[buffer({buf_idx})]],")
        buf_idx += 1
    extra_params.append(f"    const device int* meta [[buffer({buf_idx})]],")
    extra_str = "\n".join(extra_params)

    res_init = "" if (not has_residual or per_channel_res) else "float r_sc0 = float(ResSc[0]);"
    bias_line = f"val = float({c_out}(val)) + float(Bias[col]);" if has_bias else ""
    if has_residual:
        rsc_expr = "float(ResSc[col])" if per_channel_res else "r_sc0"
        store_stmt = (
            f"{c_out} y_lin = {c_out}(val);\n"
            f"                C[(size_t)row * N + col] = {c_out}(float(Res[(size_t)row * N + col]) + {rsc_expr} * float(y_lin));"
        )
    else:
        store_stmt = f"C[(size_t)row * N + col] = {c_out}(val);"

    if group_size is None:
        compute_body = f"""
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(K, N));
    constexpr auto desc = matmul2d_descriptor({bm}, {bn}, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<{warps}>> op;

    auto mA = tA.slice(0, bm);
    auto mB = tB.slice(0, bn);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) cT[i] = 0;
    }}
    op.run(mA, mB, cT);

    {res_init}
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) {{
            auto idx = cT.get_multidimensional_index(i);
            int col = bn + idx[0];
            int row = bm + idx[1];
            if (row < M && col < N) {{
                float val = float(cT[i]) * (XS[row] * WS[col]);
                {bias_line}
                {store_stmt}
            }}
        }}
    }}
"""
    else:
        compute_body = f"""
    threadgroup float s_buf[{bn}];
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(K, N));
    constexpr auto desc = matmul2d_descriptor(
        {bm}, {bn}, {group_size}, false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<{warps}>> op;

    auto mA0 = tA.slice(0, bm);
    auto mB0 = tB.slice(0, bn);
    auto cAcc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    auto cGrp = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }}

    for (int g = 0; g < n_groups; ++g) {{
        if ((int)tid < {bn}) {{
            int col = bn + (int)tid;
            s_buf[tid] = (col < N) ? WS[(size_t)col * n_groups + g] : 0.0f;
        }}
        auto mA = tA.slice(g * {group_size}, bm);
        auto mB = tB.slice(g * {group_size}, bn);
        op.run(mA, mB, cGrp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{
            if (cAcc.is_valid_element(i)) {{
                auto idx = cAcc.get_multidimensional_index(i);
                cAcc[i] = fma(float(cGrp[i]), s_buf[idx[0]], cAcc[i]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    {res_init}
    #pragma unroll
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{
        if (cAcc.is_valid_element(i)) {{
            auto idx = cAcc.get_multidimensional_index(i);
            int col = bn + idx[0];
            int row = bm + idx[1];
            if (row < M && col < N) {{
                float val = cAcc[i] * XS[row];
                {bias_line}
                {store_stmt}
            }}
        }}
    }}
"""

    msl = f"""#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void {k_name}(
    device int8_t* A [[buffer(0)]],
    device uchar* B [[buffer(1)]],
    const device float* XS [[buffer(2)]],
    const device float* WS [[buffer(3)]],
    device {c_out}* C [[buffer(4)]],
{extra_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int M = meta[0], N = meta[1], K = meta[2];
    int gx_dim = meta[3], gy_dim = meta[4], n_groups = meta[5];
    int group_m = {swiz};
    int flat = (int)tgid.y * gx_dim + (int)tgid.x;
    int num_in_grp = group_m * gx_dim;
    int grp_id = flat / num_in_grp;
    int first_m = grp_id * group_m;
    int grp_size_m = min(gy_dim - first_m, group_m);
    int in_grp = flat % num_in_grp;
    int bm = (first_m + (in_grp % grp_size_m)) * {bm};
    int bn = (in_grp / grp_size_m) * {bn};
    if (bm >= M || bn >= N) return;
{compute_body}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(warps * 32, 1, 1), requires_metal4=True
    )


# =============================================================================
# 5. Public Functional APIs
# =============================================================================


def quantize_int4(
    x: torch.Tensor,
    group_size: int | None = 128,
    symmetric: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize a tensor to packed 4-bit integers in Apple Metal 4 ``int4b_format`` / ``uint4b_format`` layout.

    Args:
        x: Input tensor of shape ``(..., K)`` with ``float16``, ``bfloat16``, or ``float32`` dtype.
           ``K`` must be even (and divisible by ``group_size`` when ``group_size is not None``).
        group_size: Number of contiguous ``K`` elements per quantization group (e.g., ``32``,
           ``64``, ``128``), or ``None`` for per-row / per-channel quantization.
        symmetric: If ``True``, produces signed two's-complement 4-bit weights in ``[-8, 7]``
           with ``zeros = None``. If ``False``, produces unsigned 4-bit weights in ``[0, 15]``
           with float32 integer-rounded ``zeros`` such that ``w_hat = (q - zeros) * scales``.

    Returns:
        ``(q_packed, scales, zeros)`` where ``q_packed`` has shape ``(..., K // 2)`` (``uint8``),
        ``scales`` has shape ``(..., K // group_size)`` (or ``(..., 1)`` when ``group_size=None``)
        in ``float32``, and ``zeros`` is ``None`` (symmetric) or matches ``scales`` (asymmetric).
    """
    if x.dtype not in _TORCH_TO_STR:
        raise ValueError(f"Unsupported input dtype: {x.dtype}")
    if x.ndim < 1:
        raise ValueError(f"quantize_int4 expects at least 1D tensor, got {x.ndim}D")

    orig_shape = x.shape
    k = orig_shape[-1]
    if k % 2 != 0:
        raise ValueError(f"Last dimension K must be even for INT4 packing, got {k}")

    rows = x.numel() // k if k > 0 else 0
    x_c = x.contiguous()
    q_packed = torch.empty((*orig_shape[:-1], k // 2), device=x_c.device, dtype=torch.uint8)

    if group_size is None:
        scales = torch.empty((*orig_shape[:-1], 1), device=x_c.device, dtype=torch.float32)
        zeros = (
            None
            if symmetric
            else torch.empty((*orig_shape[:-1], 1), device=x_c.device, dtype=torch.float32)
        )
        if rows == 0 or k == 0:
            return q_packed, scales, zeros

        threads = 64 if k <= 128 else (128 if k <= 512 else 256)
        gx = min(rows, 32768)
        gy = (rows + gx - 1) // gx
        meta = cached_int32_meta(rows, k, gx, 0)
        kernel = compile_quantize_int4_rowwise_kernel(
            _TORCH_TO_STR[x_c.dtype], symmetric=symmetric, threads=threads
        )
        if symmetric:
            kernel.launch(x_c, q_packed, scales, meta, grid=(gx, gy, 1))
        else:
            assert zeros is not None
            kernel.launch(x_c, q_packed, scales, zeros, meta, grid=(gx, gy, 1))
        return q_packed, scales, zeros

    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f"group_size must be a positive even integer or None, got {group_size}")
    if k % group_size != 0:
        raise ValueError(f"K ({k}) must be divisible by group_size ({group_size})")

    n_groups = k // group_size
    scales = torch.empty((*orig_shape[:-1], n_groups), device=x_c.device, dtype=torch.float32)
    zeros = (
        None
        if symmetric
        else torch.empty((*orig_shape[:-1], n_groups), device=x_c.device, dtype=torch.float32)
    )
    if rows == 0 or k == 0:
        return q_packed, scales, zeros

    # Fast 0-SMEM Metal 3 warp-butterfly kernel for standard group sizes (32, 64, 128, 256, ...)
    if group_size == 32 or (group_size >= 64 and group_size % 64 == 0 and group_size <= 256):
        total_groups = rows * n_groups
        total_tgs = (total_groups + 3) // 4
        gx = min(total_tgs, 32768)
        gy = (total_tgs + gx - 1) // gx
        meta = cached_int32_meta(rows, k, n_groups, gx)
        kernel = compile_quantize_int4_groupwise_kernel(
            _TORCH_TO_STR[x_c.dtype], group_size=group_size, symmetric=symmetric
        )
        if symmetric:
            kernel.launch(x_c, q_packed, scales, meta, grid=(gx, gy, 1))
        else:
            assert zeros is not None
            kernel.launch(x_c, q_packed, scales, zeros, meta, grid=(gx, gy, 1))
        return q_packed, scales, zeros

    # General fallback for non-standard even group sizes: reshape groups into rows and run rowwise kernel!
    x_grp = x_c.reshape(rows * n_groups, group_size)
    q_g, s_g, z_g = quantize_int4(x_grp, group_size=None, symmetric=symmetric)
    return (
        q_g.reshape(*orig_shape[:-1], k // 2),
        s_g.reshape(*orig_shape[:-1], n_groups),
        None if z_g is None else z_g.reshape(*orig_shape[:-1], n_groups),
    )


def dequantize_int4(
    q_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None = None,
    *,
    group_size: int | None = 128,
    output_type: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize packed 4-bit weights back to ``float16``, ``bfloat16``, or ``float32``."""
    if q_packed.dtype != torch.uint8:
        raise ValueError(f"q_packed must be uint8, got {q_packed.dtype}")
    if output_type not in _TORCH_TO_STR:
        raise ValueError(f"Unsupported output_type: {output_type}")
    if q_packed.ndim < 1:
        raise ValueError("q_packed must be at least 1D")

    orig_prefix = q_packed.shape[:-1]
    k_half = q_packed.shape[-1]
    k = k_half * 2
    rows = q_packed.numel() // k_half if k_half > 0 else 0

    out = torch.empty((*orig_prefix, k), device=q_packed.device, dtype=output_type)
    if rows == 0 or k == 0:
        return out

    q_c = q_packed.contiguous()
    s_f32 = scales.to(device=q_c.device, dtype=torch.float32).contiguous()

    # Infer n_groups & group_size cleanly from scales when per-channel or explicit
    if s_f32.numel() == rows:
        n_groups = 1
        eff_gs = k
    else:
        if s_f32.numel() % rows != 0:
            raise ValueError(
                f"scales numel ({s_f32.numel()}) must be divisible by row count ({rows})"
            )
        n_groups = s_f32.numel() // rows
        if k % n_groups != 0:
            raise ValueError(f"K ({k}) must be divisible by n_groups ({n_groups})")
        eff_gs = k // n_groups
        if group_size is not None and group_size != eff_gs:
            raise ValueError(
                f"group_size ({group_size}) disagrees with scales shape ({tuple(scales.shape)}) for K={k}"
            )

    asymmetric = zeros is not None
    z_f32 = None
    if asymmetric:
        assert zeros is not None
        z_f32 = zeros.to(device=q_c.device, dtype=torch.float32).contiguous()
        if z_f32.numel() != rows * n_groups:
            raise ValueError(
                f"zeros numel ({z_f32.numel()}) must match scales numel ({rows * n_groups})"
            )

    gs_shift = _pow2_shift(eff_gs) if n_groups > 1 else -1
    use_vec16 = (k % 16 == 0) and (n_groups == 1 or eff_gs % 16 == 0)
    work_items = rows * (k // 16) if use_vec16 else rows * k_half
    total_tgs = (work_items + 255) // 256
    gx = min(total_tgs, 32768)
    gy = (total_tgs + gx - 1) // gx
    meta = cached_int32_meta(rows, k, eff_gs, n_groups, gs_shift, gx)

    kernel = compile_dequantize_int4_kernel(
        _TORCH_TO_STR[output_type], asymmetric=asymmetric, vectorized=use_vec16
    )
    if asymmetric:
        assert z_f32 is not None
        kernel.launch(q_c, s_f32.reshape(-1), z_f32.reshape(-1), out, meta, grid=(gx, gy, 1))
    else:
        kernel.launch(q_c, s_f32.reshape(-1), out, meta, grid=(gx, gy, 1))
    return out


def _validate_int4_weight_and_scales(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_zero: torch.Tensor | None,
    k: int,
    group_size: int | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, int, int | None]:
    w_c = weight_packed.to(device=device).contiguous()
    if w_c.ndim != 2 or w_c.dtype != torch.uint8:
        raise ValueError(f"weight_packed must be 2D uint8 [N, K//2], got {tuple(w_c.shape)} {w_c.dtype}")
    n, k_half = w_c.shape
    if k_half * 2 != k:
        raise ValueError(f"Input K ({k}) must equal 2 * weight_packed.shape[1] ({k_half * 2})")

    ws = weight_scale.to(device=device, dtype=torch.float32).contiguous()
    if ws.numel() == n:
        n_groups = 1
        eff_gs = None
    else:
        if ws.numel() % n != 0:
            raise ValueError(f"weight_scale numel ({ws.numel()}) must be divisible by N ({n})")
        n_groups = ws.numel() // n
        if k % n_groups != 0:
            raise ValueError(f"K ({k}) must be divisible by n_groups ({n_groups})")
        eff_gs = k // n_groups
        if group_size is not None and group_size != eff_gs:
            raise ValueError(
                f"group_size ({group_size}) disagrees with weight_scale shape ({tuple(weight_scale.shape)}) for K={k}"
            )

    wz = None
    if weight_zero is not None:
        wz = weight_zero.to(device=device, dtype=torch.float32).contiguous()
        if wz.numel() != n * n_groups:
            raise ValueError(
                f"weight_zero numel ({wz.numel()}) must match weight_scale numel ({n * n_groups})"
            )
    return w_c, ws.reshape(-1), (None if wz is None else wz.reshape(-1)), n, n_groups, eff_gs


def w4a16_linear(
    x: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_zero: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    group_size: int | None = 128,
    out_dtype: torch.dtype | None = None,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | float | None = None,
    fused: bool | None = None,
) -> torch.Tensor:
    """W4A16 quantized linear layer: ``Y = X @ dequant(W_4bit)^T + bias`` (with optional residual).

    Automatically selects the fastest engine for the batch size and Apple Silicon generation:
    - ``M <= 4`` (M5+) / ``M <= 8`` (M1–M4): Metal 3 vectorized ``uint2`` SIMD-group GEMV.
    - Metal 4 (M5+) per-channel or small/medium-M groupwise (or ``fused=True``): native MPP
      ``bfloat/half x int4b_format/uint4b_format -> float`` with zero temporary weight RAM.
    - Large-M groupwise prefill (``fused=None/False``) or Metal 3 fallback: fast Metal 3
      ``dequantize_int4`` (~473 GB/s) + ``F.linear``.
    """
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"w4a16_linear expects float16 or bfloat16 activation, got {x.dtype}")
    if x.ndim < 2:
        raise ValueError(f"w4a16_linear expects at least 2D input, got {x.ndim}D")

    resolved_out = x.dtype if out_dtype is None else out_dtype
    if resolved_out not in _TORCH_TO_STR:
        raise ValueError(f"Unsupported out_dtype: {resolved_out}")

    orig_prefix = x.shape[:-1]
    k = x.shape[-1]
    x_2d = x.reshape(-1, k).contiguous()
    m = x_2d.shape[0]

    w_c, ws_1d, wz_1d, n, n_groups, eff_gs = _validate_int4_weight_and_scales(
        weight_packed, weight_scale, weight_zero, k, group_size, x_2d.device
    )
    out_shape = (*orig_prefix, n)
    if m == 0 or n == 0 or k == 0:
        return torch.zeros(out_shape, device=x_2d.device, dtype=resolved_out)

    asymmetric = wz_1d is not None
    has_bias = bias is not None
    bias_c = None if bias is None else bias.to(device=x_2d.device, dtype=resolved_out).reshape(n).contiguous()
    fuse_res, res_arg, rs_arg, pc_res = _resolve_residual(
        residual, residual_scale, m, n, x_2d.device, resolved_out
    )

    m4_int4 = has_mpp_int4_support()
    can_gemv = (k % 16 == 0) and (n_groups == 1 or (eff_gs is not None and eff_gs % 16 == 0))
    gemv_m_limit = 4 if m4_int4 else 8

    # Path 1: Metal 3 SIMD-group GEMV for tiny-batch decode (portable M1-M5, ~3.15x BF16 at M=1!)
    if can_gemv and m <= gemv_m_limit and (fused is not False):
        m_batch = 1 if m == 1 else (4 if m <= 4 else 8)
        eff_gs_int = k if eff_gs is None else eff_gs
        gs_shift = _pow2_shift(eff_gs_int) if n_groups > 1 else -1
        out = torch.empty((m, n), device=x_2d.device, dtype=resolved_out)
        kernel = compile_w4a16_gemv_kernel(
            _TORCH_TO_STR[x_2d.dtype],
            _TORCH_TO_STR[resolved_out],
            m_batch=m_batch,
            asymmetric=asymmetric,
            has_bias=has_bias,
            has_residual=fuse_res,
            per_channel_res=pc_res,
        )
        meta = cached_int32_meta(m, n, k, eff_gs_int, n_groups, gs_shift)
        args: list[torch.Tensor] = [x_2d, w_c, ws_1d]
        if asymmetric:
            assert wz_1d is not None
            args.append(wz_1d)
        args.append(out)
        if has_bias:
            assert bias_c is not None
            args.append(bias_c)
        if fuse_res:
            assert res_arg is not None and rs_arg is not None
            args.extend([res_arg, rs_arg])
        args.append(meta)
        kernel.launch(*args, grid=((n + 3) // 4, 1, 1))
        out = out.reshape(out_shape)
        if residual is not None and not fuse_res:
            assert rs_arg is not None
            out = (residual.to(resolved_out) + rs_arg * out).to(resolved_out)
        return out

    # Path 2: Native Metal 4 MPP (bfloat/half x int4b_format/uint4b_format -> float)
    mpp_group_ok = eff_gs is None or (eff_gs in (32, 64, 128) and k % eff_gs == 0)
    if eff_gs is None:
        mpp_auto = True
    else:
        crossover = {128: 128, 64: 64, 32: 32}.get(eff_gs, 0)
        mpp_auto = m <= crossover
    use_mpp = m4_int4 and mpp_group_ok and (fused is True or (fused is None and mpp_auto))

    if use_mpp:
        if eff_gs is None:
            bm, bn = (16, 64) if m <= 16 else ((32, 64) if m <= 128 else (64, 64))
        else:
            bm, bn = (16, 64) if m <= 16 else (64, 64)
        gx, gy = (n + bn - 1) // bn, (m + bm - 1) // bm
        out = torch.empty((m, n), device=x_2d.device, dtype=resolved_out)
        kernel = compile_w4a16_mpp_kernel(
            _TORCH_TO_STR[x_2d.dtype],
            _TORCH_TO_STR[resolved_out],
            group_size=eff_gs,
            asymmetric=asymmetric,
            bm=bm,
            bn=bn,
            has_bias=has_bias,
            has_residual=fuse_res,
            per_channel_res=pc_res,
        )
        meta = cached_int32_meta(m, n, k, gx, gy, n_groups)
        args = [x_2d, w_c, ws_1d]
        if asymmetric:
            assert wz_1d is not None
            args.append(wz_1d)
        args.append(out)
        if has_bias:
            assert bias_c is not None
            args.append(bias_c)
        if fuse_res:
            assert res_arg is not None and rs_arg is not None
            args.extend([res_arg, rs_arg])
        args.append(meta)
        kernel.launch(*args, grid=(gx, gy, 1))
        out = out.reshape(out_shape)
        if residual is not None and not fuse_res:
            assert rs_arg is not None
            out = (residual.to(resolved_out) + rs_arg * out).to(resolved_out)
        return out

    # Path 3: Fast Metal 3 dequantize_int4 (~473 GB/s) + F.linear (large-M groupwise or Metal 3)
    w_dq = dequantize_int4(
        w_c,
        ws_1d.reshape(n, n_groups),
        None if wz_1d is None else wz_1d.reshape(n, n_groups),
        group_size=eff_gs,
        output_type=x_2d.dtype,
    )
    bias_lin = None if bias_c is None else bias_c.to(x_2d.dtype)
    out = F.linear(x_2d, w_dq, bias_lin).to(resolved_out).reshape(out_shape)
    if residual is not None:
        assert rs_arg is not None
        out = (residual.to(resolved_out) + rs_arg.to(resolved_out) * out).to(resolved_out)
    return out


int4_linear = w4a16_linear


def w4a8_linear(
    x: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    group_size: int | None = None,
    out_dtype: torch.dtype | None = None,
    x_scale: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | float | None = None,
    fused: bool | None = None,
) -> torch.Tensor:
    """W4A8 quantized linear layer: dynamic INT8 activation x native Metal 4 ``int4b_format`` weights.

    Accepts either floating-point ``x`` (quantized per-row on the fly via Metal 3
    ``quantize_int8_rowwise``) or pre-quantized ``int8`` ``x`` together with per-row ``x_scale``.
    Weights must be symmetric signed INT4 (packed via ``quantize_int4(..., symmetric=True)``).

    On M5+ (Metal 4), executes native ``int8_t x int4b_format -> int32_t`` with fused in-register
    scaling, bias, and residual epilogue (up to 84.3 TOPS prefill, 4.0x BF16 at M=16).
    """
    if x.ndim < 2:
        raise ValueError(f"w4a8_linear expects at least 2D input, got {x.ndim}D")

    orig_prefix = x.shape[:-1]
    k = x.shape[-1]

    if x.dtype == torch.int8:
        if x_scale is None:
            raise ValueError("Pre-quantized int8 input requires x_scale")
        x_q = x.reshape(-1, k).contiguous()
        xs_1d = x_scale.to(device=x_q.device, dtype=torch.float32).reshape(-1).contiguous()
        resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    else:
        if x.dtype not in _TORCH_TO_STR:
            raise ValueError(f"Unsupported input dtype: {x.dtype}")
        resolved_out = x.dtype if out_dtype is None else out_dtype
        x_q, xs_t = quantize_int8_rowwise(x.reshape(-1, k))
        xs_1d = xs_t.reshape(-1).contiguous()

    if resolved_out not in _TORCH_TO_STR:
        raise ValueError(f"Unsupported out_dtype: {resolved_out}")

    m = x_q.shape[0]
    w_c, ws_1d, _, n, n_groups, eff_gs = _validate_int4_weight_and_scales(
        weight_packed, weight_scale, None, k, group_size, x_q.device
    )
    if xs_1d.numel() != m:
        raise ValueError(f"x_scale numel ({xs_1d.numel()}) must match M ({m})")

    out_shape = (*orig_prefix, n)
    if m == 0 or n == 0 or k == 0:
        return torch.zeros(out_shape, device=x_q.device, dtype=resolved_out)

    has_bias = bias is not None
    bias_c = None if bias is None else bias.to(device=x_q.device, dtype=resolved_out).reshape(n).contiguous()
    fuse_res, res_arg, rs_arg, pc_res = _resolve_residual(
        residual, residual_scale, m, n, x_q.device, resolved_out
    )

    m4_int4 = has_mpp_int4_support()
    mpp_group_ok = eff_gs is None or (eff_gs in (32, 64, 128) and k % eff_gs == 0)
    if eff_gs is None:
        mpp_auto = True
    else:
        crossover = {128: 256, 64: 128, 32: 64}.get(eff_gs, 0)
        mpp_auto = m <= crossover
    use_mpp = m4_int4 and mpp_group_ok and (fused is True or (fused is None and mpp_auto))

    if use_mpp:
        if eff_gs is None:
            bm, bn = (16, 64) if m <= 16 else (64, 64)
        else:
            bm, bn = (16, 64) if m <= 16 else (64, 64)
        gx, gy = (n + bn - 1) // bn, (m + bm - 1) // bm
        out = torch.empty((m, n), device=x_q.device, dtype=resolved_out)
        kernel = compile_w4a8_mpp_kernel(
            _TORCH_TO_STR[resolved_out],
            group_size=eff_gs,
            bm=bm,
            bn=bn,
            has_bias=has_bias,
            has_residual=fuse_res,
            per_channel_res=pc_res,
        )
        meta = cached_int32_meta(m, n, k, gx, gy, n_groups)
        args: list[torch.Tensor] = [x_q, w_c, xs_1d, ws_1d, out]
        if has_bias:
            assert bias_c is not None
            args.append(bias_c)
        if fuse_res:
            assert res_arg is not None and rs_arg is not None
            args.extend([res_arg, rs_arg])
        args.append(meta)
        kernel.launch(*args, grid=(gx, gy, 1))
        out = out.reshape(out_shape)
        if residual is not None and not fuse_res:
            assert rs_arg is not None
            out = (residual.to(resolved_out) + rs_arg * out).to(resolved_out)
        return out

    # Fallback (Metal 3 or large-M groupwise when fused is not forced): dequant + F.linear
    comp_dtype = torch.bfloat16 if resolved_out == torch.float32 else resolved_out
    x_dq = (x_q.to(torch.float32) * xs_1d.unsqueeze(1)).to(comp_dtype)
    w_dq = dequantize_int4(
        w_c,
        ws_1d.reshape(n, n_groups),
        None,
        group_size=eff_gs,
        output_type=comp_dtype,
    )
    bias_lin = None if bias_c is None else bias_c.to(comp_dtype)
    out = F.linear(x_dq, w_dq, bias_lin).to(resolved_out).reshape(out_shape)
    if residual is not None:
        assert rs_arg is not None
        out = (residual.to(resolved_out) + rs_arg.to(resolved_out) * out).to(resolved_out)
    return out


__all__ = [
    "compile_dequantize_int4_kernel",
    "compile_quantize_int4_groupwise_kernel",
    "compile_quantize_int4_rowwise_kernel",
    "compile_w4a16_gemv_kernel",
    "compile_w4a16_mpp_kernel",
    "compile_w4a8_mpp_kernel",
    "dequantize_int4",
    "int4_linear",
    "quantize_int4",
    "w4a16_linear",
    "w4a8_linear",
]
