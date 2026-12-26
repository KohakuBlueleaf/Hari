"""Metal 4 MPP Grouped MoE GEMM & Prefill FFN (BF16 / FP16 / W8A16 / W4A16 / W4A8).

Uses Apple M5+ hardware ``mpp::tensor_ops::matmul2d`` over ``BM``-padded expert tiles produced
by :func:`moe_align_tokens` with **zero CPU-GPU synchronization** (inactive grid slices read
``num_blocks[0]`` on device and return immediately).
"""

from functools import lru_cache

import torch

from hari.runtime import MetalDynamicKernel, cached_int32_meta

from .align import (
    compile_moe_gather_kernel,
    compile_moe_gather_quant_int8_kernel,
    compile_moe_scatter_combine_kernel,
    compile_moe_silu_mul_kernel,
    moe_align_tokens,
)

_TORCH_TO_STR = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


@lru_cache(maxsize=128)
def compile_moe_grouped_mpp_kernel(
    in_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
    *,
    quant: str = "w4a16",
    group_size: int | None = None,
    asymmetric: bool = False,
    bm: int = 32,
    bn: int = 64,
) -> MetalDynamicKernel:
    """Compile a zero-recompile Metal 4 MPP grouped MoE GEMM kernel.

    Processes ``max_blocks`` tiles along ``tgid.y``, skipping ``blk >= NumBlocks[0]``.
    Each active tile ``blk`` multiplies ``A[blk*BM : (blk+1)*BM, K]`` against expert
    ``e = ExpertIds[blk]`` weights ``B[e, N, K]`` into ``C[blk*BM : (blk+1)*BM, N]``.

    Supported ``quant`` modes:
    - ``"none"``: ``bfloat/half x bfloat/half -> float`` (native Metal 4 BF16/FP16)
    - ``"w8a16"``: ``bfloat/half x int8_t -> float`` (per-channel or groupwise)
    - ``"w4a16"``: ``bfloat/half x int4b_format/uint4b_format -> float`` (sym or asym)
    - ``"w4a8"``: ``int8_t x int4b_format -> int32_t`` (symmetric, per-channel or groupwise)

    meta (4 int32): ``[N, K, n_groups, 0]``
    Grid: ``(ceildiv(N, bn), max_blocks, 1)``, block: ``(128, 1, 1)`` (4 warps).
    """
    if quant not in ("none", "w8a16", "w4a16", "w4a8"):
        raise ValueError(f"Unsupported prefill MPP quant mode: {quant!r}")
    c_in = {"float16": "half", "bfloat16": "bfloat"}[in_dtype]
    c_out = {"float16": "half", "bfloat16": "bfloat", "float32": "float"}[out_dtype]
    asym = asymmetric and (quant == "w4a16")
    warps = 4

    if quant == "none":
        a_dev = c_in
        b_dev = c_in
        b_fmt = c_in
        b_row_stride = "K"
    elif quant == "w8a16":
        a_dev = c_in
        b_dev = "int8_t"
        b_fmt = "int8_t"
        b_row_stride = "K"
    elif quant == "w4a16":
        a_dev = c_in
        b_dev = "uchar"
        b_fmt = "uint4b_format" if asym else "int4b_format"
        b_row_stride = "(K >> 1)"
    else:  # w4a8
        a_dev = "int8_t"
        b_dev = "uchar"
        b_fmt = "int4b_format"
        b_row_stride = "(K >> 1)"

    g_tag = "pc" if group_size is None else f"g{group_size}"
    flags = f"{quant}_{g_tag}_{'asym' if asym else 'sym'}_{bm}x{bn}"
    k_name = f"hari_moe_mpp_{in_dtype}_{out_dtype}_{flags}"

    # Build buffer parameter list
    buf = 2
    params = []
    if quant == "w4a8":
        params.append(f"    const device float* XS [[buffer({buf})]],")
        buf += 1
    if quant != "none":
        params.append(f"    const device float* WS [[buffer({buf})]],")
        buf += 1
    if asym:
        params.append(f"    const device float* Zeros [[buffer({buf})]],")
        buf += 1
    params.append(f"    const device int* ExpertIds [[buffer({buf})]],")
    buf += 1
    params.append(f"    const device int* NumBlocks [[buffer({buf})]],")
    buf += 1
    params.append(f"    device {c_out}* C [[buffer({buf})]],")
    buf += 1
    params.append(f"    const device int* meta [[buffer({buf})]],")
    params_str = "\n".join(params)

    # Determine groupwise BK tile size (multiple of 32, <= 128)
    if group_size is not None:
        if group_size in (32, 64, 128):
            bk = group_size
            sub_per_grp = 1
        elif group_size > 128 and group_size % 128 == 0:
            bk = 128
            sub_per_grp = group_size // 128
        elif group_size % 32 == 0:
            bk = 32
            sub_per_grp = group_size // 32
        else:
            raise ValueError(f"group_size must be a multiple of 32 for Metal 4 MPP, got {group_size}")
    else:
        bk = 0
        sub_per_grp = 1

    if quant == "none":
        compute_body = f"""
    auto tA = tensor<device {a_dev}, dextents<int32_t, 2>, tensor_inline>(A_blk, dextents<int32_t, 2>(K, {bm}));
    auto tB = tensor<device {b_fmt}, dextents<int32_t, 2>, tensor_inline>(B_exp, dextents<int32_t, 2>(K, N));
    constexpr auto desc = matmul2d_descriptor({bm}, {bn}, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<{warps}>> op;

    auto mA = tA.slice(0, 0);
    auto mB = tB.slice(0, bn);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }}
    op.run(mA, mB, cT);

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) {{
            auto idx = cT.get_multidimensional_index(i);
            int col = bn + idx[0];
            int row = bm_off + idx[1];
            if (col < N) {{
                C[(size_t)row * N + col] = {c_out}(cT[i]);
            }}
        }}
    }}
"""
    elif group_size is None:
        # Per-channel full dynamic K
        acc_type = "int32_t" if quant == "w4a8" else "float"
        zero_lit = "0" if quant == "w4a8" else "0.0f"
        ws_decl = "    const device float* ws_exp = WS + (size_t)e * N;"
        if asym:
            asym_smem = f"    threadgroup float a_sum[{bm}];"
            asym_ptr = "    const device float* zs_exp = Zeros + (size_t)e * N;"
            asym_compute = f"""
    for (int r = (int)tid; r < {bm}; r += {warps * 32}) {{
        float s = 0.0f;
        const device {a_dev}* a_row = A_blk + (size_t)r * K;
        for (int k = 0; k < K; ++k) s += float(a_row[k]);
        a_sum[r] = s;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
            val_expr = "(cT[i] - a_sum[idx[1]] * zs_exp[col]) * ws_exp[col]"
        elif quant == "w4a8":
            asym_smem = ""
            asym_ptr = ""
            asym_compute = ""
            val_expr = "float(cT[i]) * (XS[row] * ws_exp[col])"
        else:
            asym_smem = ""
            asym_ptr = ""
            asym_compute = ""
            val_expr = "cT[i] * ws_exp[col]"

        compute_body = f"""
{asym_smem}
{ws_decl}
{asym_ptr}
    auto tA = tensor<device {a_dev}, dextents<int32_t, 2>, tensor_inline>(A_blk, dextents<int32_t, 2>(K, {bm}));
    auto tB = tensor<device {b_fmt}, dextents<int32_t, 2>, tensor_inline>(B_exp, dextents<int32_t, 2>(K, N));
    constexpr auto desc = matmul2d_descriptor({bm}, {bn}, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<{warps}>> op;

    auto mA = tA.slice(0, 0);
    auto mB = tB.slice(0, bn);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), {acc_type}>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) cT[i] = {zero_lit};
    }}
    op.run(mA, mB, cT);
{asym_compute}
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) {{
            auto idx = cT.get_multidimensional_index(i);
            int col = bn + idx[0];
            int row = bm_off + idx[1];
            if (col < N) {{
                C[(size_t)row * N + col] = {c_out}({val_expr});
            }}
        }}
    }}
"""
    else:
        # Groupwise K-loop with BK tile
        grp_acc_type = "int32_t" if quant == "w4a8" else "float"
        ws_decl = "    const device float* ws_exp = WS + (size_t)e * N * n_groups;"
        g_idx_expr = "step" if sub_per_grp == 1 else f"(step / {sub_per_grp})"
        n_steps_expr = "n_groups" if sub_per_grp == 1 else f"(n_groups * {sub_per_grp})"
        if asym:
            smem_decl = (
                f"    threadgroup float s_buf[{bn}];\n"
                f"    threadgroup float z_buf[{bn}];\n"
                f"    threadgroup float a_sum[{bm}];"
            )
            zs_decl = "    const device float* zs_exp = Zeros + (size_t)e * N * n_groups;"
            load_meta = f"""
        if ((int)tid < {bn}) {{
            int col = bn + (int)tid;
            s_buf[tid] = (col < N) ? ws_exp[(size_t)col * n_groups + g] : 0.0f;
            z_buf[tid] = (col < N) ? zs_exp[(size_t)col * n_groups + g] : 0.0f;
        }}
        for (int r = (int)tid; r < {bm}; r += {warps * 32}) {{
            float s = 0.0f;
            const device {a_dev}* a_row = A_blk + (size_t)r * K + step * {bk};
            for (int k = 0; k < {bk}; ++k) s += float(a_row[k]);
            a_sum[r] = s;
        }}
"""
            acc_stmt = "cAcc[i] = fma(cGrp[i] - a_sum[idx[1]] * z_buf[idx[0]], s_buf[idx[0]], cAcc[i]);"
        else:
            smem_decl = f"    threadgroup float s_buf[{bn}];"
            zs_decl = ""
            load_meta = f"""
        if ((int)tid < {bn}) {{
            int col = bn + (int)tid;
            s_buf[tid] = (col < N) ? ws_exp[(size_t)col * n_groups + g] : 0.0f;
        }}
"""
            cast_grp = "float(cGrp[i])" if quant == "w4a8" else "cGrp[i]"
            acc_stmt = f"cAcc[i] = fma({cast_grp}, s_buf[idx[0]], cAcc[i]);"

        final_expr = "cAcc[i] * XS[row]" if quant == "w4a8" else "cAcc[i]"

        compute_body = f"""
{smem_decl}
{ws_decl}
{zs_decl}
    auto tA = tensor<device {a_dev}, dextents<int32_t, 2>, tensor_inline>(A_blk, dextents<int32_t, 2>(K, {bm}));
    auto tB = tensor<device {b_fmt}, dextents<int32_t, 2>, tensor_inline>(B_exp, dextents<int32_t, 2>(K, N));
    constexpr auto desc = matmul2d_descriptor(
        {bm}, {bn}, {bk}, false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<{warps}>> op;

    auto mA0 = tA.slice(0, 0);
    auto mB0 = tB.slice(0, bn);
    auto cAcc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    auto cGrp = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), {grp_acc_type}>();
    #pragma unroll
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }}

    int n_steps = {n_steps_expr};
    for (int step = 0; step < n_steps; ++step) {{
        int g = {g_idx_expr};
{load_meta}
        auto mA = tA.slice(step * {bk}, 0);
        auto mB = tB.slice(step * {bk}, bn);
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

    #pragma unroll
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{
        if (cAcc.is_valid_element(i)) {{
            auto idx = cAcc.get_multidimensional_index(i);
            int col = bn + idx[0];
            int row = bm_off + idx[1];
            if (col < N) {{
                C[(size_t)row * N + col] = {c_out}({final_expr});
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
    device {a_dev}* A [[buffer(0)]],
    device {b_dev}* B [[buffer(1)]],
{params_str}
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int blk = (int)tgid.y;
    if (blk >= NumBlocks[0]) return;

    int N = meta[0];
    int K = meta[1];
    int n_groups = meta[2];
    int e = ExpertIds[blk];
    int bm_off = blk * {bm};
    int bn = (int)tgid.x * {bn};
    if (bn >= N) return;

    device {a_dev}* A_blk = A + (size_t)bm_off * K;
    device {b_dev}* B_exp = B + (size_t)e * (size_t)N * (size_t){b_row_stride};
{compute_body}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(warps * 32, 1, 1), requires_metal4=True
    )


def _select_prefill_bm(total_pairs: int, num_experts: int) -> int:
    avg_per_expert = total_pairs / max(num_experts, 1)
    if avg_per_expert >= 128.0:
        return 64
    if avg_per_expert >= 40.0:
        return 32
    return 16


def moe_ffn_prefill(
    x: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    gate_up_scales: torch.Tensor | None = None,
    gate_up_zeros: torch.Tensor | None = None,
    down_scales: torch.Tensor | None = None,
    down_zeros: torch.Tensor | None = None,
    quant: str = "none",
    group_size: int | None = None,
    shared_output: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    block_size: int | None = None,
) -> torch.Tensor:
    """Zero-sync Metal 4 MPP grouped MoE SwiGLU FFN for prefill / large batches.

    Pipeline: ``moe_align_tokens`` -> ``gather (+ int8 quant for W4A8)`` ->
    ``grouped MPP (gate_up)`` -> ``silu_mul (+ int8 quant for W4A8)`` ->
    ``grouped MPP (down)`` -> ``atomic-free inverse-perm combine (+ shared expert)``.
    """
    if quant not in ("none", "w8a16", "w4a16", "w4a8"):
        raise ValueError(f"Unsupported prefill quant mode: {quant!r}")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"moe_ffn_prefill requires float16 or bfloat16 activations, got {x.dtype}")

    t, h = x.shape
    num_experts = gate_up_weight.shape[0]
    two_i = gate_up_weight.shape[1]
    if two_i % 2 != 0:
        raise ValueError(f"gate_up_weight dim 1 must be even (2*I), got {two_i}")
    inter_dim = two_i // 2
    k_top = topk_ids.shape[1]
    resolved_out = x.dtype if out_dtype is None else out_dtype

    if t == 0:
        return torch.empty((0, h), device=x.device, dtype=resolved_out)

    x_c = x.contiguous()
    w_gu = gate_up_weight.contiguous()
    w_dn = down_weight.contiguous()
    ids_i32 = topk_ids.to(dtype=torch.int32).contiguous()
    tw_c = topk_weights.contiguous()

    asym_gu = quant == "w4a16" and gate_up_zeros is not None
    asym_dn = quant == "w4a16" and down_zeros is not None

    if quant != "none":
        if gate_up_scales is None or down_scales is None:
            raise ValueError(f"quant={quant!r} requires gate_up_scales and down_scales")
        s_gu = gate_up_scales.to(dtype=torch.float32).contiguous()
        s_dn = down_scales.to(dtype=torch.float32).contiguous()
        ng_gu = s_gu.shape[-1] if s_gu.ndim == 3 else 1
        ng_dn = s_dn.shape[-1] if s_dn.ndim == 3 else 1
        eff_gs_gu = None if ng_gu == 1 else (h // ng_gu if group_size is None else group_size)
        eff_gs_dn = None if ng_dn == 1 else (inter_dim // ng_dn if group_size is None else group_size)
        z_gu = gate_up_zeros.to(dtype=torch.float32).contiguous() if asym_gu else None
        z_dn = down_zeros.to(dtype=torch.float32).contiguous() if asym_dn else None
    else:
        s_gu = s_dn = z_gu = z_dn = None
        ng_gu = ng_dn = 1
        eff_gs_gu = eff_gs_dn = None

    total_pairs = t * k_top
    bm = _select_prefill_bm(total_pairs, num_experts) if block_size is None else int(block_size)
    bn = 64

    # 1. Align tokens -> padded expert tiles (zero CPU sync)
    sorted_ids, inv_perm, expert_ids, num_blocks = moe_align_tokens(ids_i32, num_experts, block_size=bm)
    max_blks = expert_ids.shape[0]
    max_padded = max_blks * bm
    gx_rows = min(max_padded, 32768)
    gy_rows = (max_padded + gx_rows - 1) // gx_rows

    # 2. Gather (or gather + rowwise INT8 quant for W4A8)
    if quant == "w4a8":
        x_sorted = torch.empty((max_padded, h), device=x.device, dtype=torch.int8)
        x_scales = torch.empty((max_padded,), device=x.device, dtype=torch.float32)
        g_k = compile_moe_gather_quant_int8_kernel(_TORCH_TO_STR[x.dtype])
        g_meta = cached_int32_meta(total_pairs, k_top, h, bm, gx_rows)
        g_k.launch(x_c, sorted_ids, num_blocks, x_sorted, x_scales, g_meta, grid=(gx_rows, gy_rows, 1))
    else:
        x_sorted = torch.empty((max_padded, h), device=x.device, dtype=x.dtype)
        x_scales = None
        g_k = compile_moe_gather_kernel(_TORCH_TO_STR[x.dtype])
        g_meta = cached_int32_meta(total_pairs, k_top, h, bm, gx_rows)
        g_k.launch(x_c, sorted_ids, num_blocks, x_sorted, g_meta, grid=(gx_rows, gy_rows, 1))

    # 3. Stage 1 Grouped MPP GEMM: gate_up [max_padded, 2*I]
    gate_up_out = torch.empty((max_padded, two_i), device=x.device, dtype=x.dtype)
    k_gu = compile_moe_grouped_mpp_kernel(
        _TORCH_TO_STR[x.dtype],
        _TORCH_TO_STR[x.dtype],
        quant=quant,
        group_size=eff_gs_gu,
        asymmetric=asym_gu,
        bm=bm,
        bn=bn,
    )
    meta_gu = cached_int32_meta(two_i, h, ng_gu, 0)
    args_gu = [x_sorted, w_gu]
    if x_scales is not None:
        args_gu.append(x_scales)
    if s_gu is not None:
        args_gu.append(s_gu)
    if z_gu is not None:
        args_gu.append(z_gu)
    args_gu.extend([expert_ids, num_blocks, gate_up_out, meta_gu])
    k_gu.launch(*args_gu, grid=((two_i + bn - 1) // bn, max_blks, 1))

    # 4. Fused SwiGLU (+ rowwise INT8 quant for W4A8 Stage 2)
    if quant == "w4a8":
        inter_sorted = torch.empty((max_padded, inter_dim), device=x.device, dtype=torch.int8)
        inter_scales = torch.empty((max_padded,), device=x.device, dtype=torch.float32)
        sm_k = compile_moe_silu_mul_kernel(_TORCH_TO_STR[x.dtype], quant_int8=True)
        sm_meta = cached_int32_meta(inter_dim, bm, gx_rows, 0)
        sm_k.launch(gate_up_out, num_blocks, inter_sorted, inter_scales, sm_meta, grid=(gx_rows, gy_rows, 1))
    else:
        inter_sorted = torch.empty((max_padded, inter_dim), device=x.device, dtype=x.dtype)
        inter_scales = None
        sm_k = compile_moe_silu_mul_kernel(_TORCH_TO_STR[x.dtype], quant_int8=False)
        sm_meta = cached_int32_meta(inter_dim, bm, gx_rows, 0)
        sm_k.launch(gate_up_out, num_blocks, inter_sorted, sm_meta, grid=(gx_rows, gy_rows, 1))

    # 5. Stage 2 Grouped MPP GEMM: down [max_padded, H]
    y_sorted = torch.empty((max_padded, h), device=x.device, dtype=resolved_out)
    k_dn = compile_moe_grouped_mpp_kernel(
        _TORCH_TO_STR[x.dtype],
        _TORCH_TO_STR[resolved_out],
        quant=quant,
        group_size=eff_gs_dn,
        asymmetric=asym_dn,
        bm=bm,
        bn=bn,
    )
    meta_dn = cached_int32_meta(h, inter_dim, ng_dn, 0)
    args_dn = [inter_sorted, w_dn]
    if inter_scales is not None:
        args_dn.append(inter_scales)
    if s_dn is not None:
        args_dn.append(s_dn)
    if z_dn is not None:
        args_dn.append(z_dn)
    args_dn.extend([expert_ids, num_blocks, y_sorted, meta_dn])
    k_dn.launch(*args_dn, grid=((h + bn - 1) // bn, max_blks, 1))

    # 6. Atomic-free inverse-perm weighted combine (+ optional gated shared expert)
    has_shared = shared_output is not None
    has_sg = has_shared and shared_gate is not None
    sh_c = shared_output.to(dtype=resolved_out).reshape(t, h).contiguous() if has_shared else None
    sg_c = shared_gate.to(dtype=resolved_out).reshape(t).contiguous() if has_sg else None

    out = torch.empty((t, h), device=x.device, dtype=resolved_out)
    comb_k = compile_moe_scatter_combine_kernel(
        _TORCH_TO_STR[resolved_out],
        _TORCH_TO_STR[tw_c.dtype],
        _TORCH_TO_STR[resolved_out],
        has_shared=has_shared,
        has_shared_gate=has_sg,
    )
    meta_comb = cached_int32_meta(t, h, k_top, 0)
    args_comb = [y_sorted, inv_perm, tw_c, out]
    if sh_c is not None:
        args_comb.append(sh_c)
    if sg_c is not None:
        args_comb.append(sg_c)
    args_comb.append(meta_comb)
    comb_k.launch(*args_comb, grid=((h + 255) // 256, t, 1))

    return out


__all__ = [
    "compile_moe_grouped_mpp_kernel",
    "moe_ffn_prefill",
]
