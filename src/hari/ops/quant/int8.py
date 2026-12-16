"""INT8 quantization, dequantization, and Metal 4 MPP native W8A8 fused linear operators.

Combines:
- **Metal 3 (M1–M5, zero-recompile)** rowwise & tensorwise quantizers (including single-pass
  fused ``rms_norm``, ``modulation``, ``rms_modulated``, ``gelu_tanh``, ``swiglu``, and ``situ``
  pre-quantization activations) and simple INT8 dequantization.
- **Metal 4 MPP (M5+, ~75 TOPS)** native ``int8_t × int8_t → int32_t`` cooperative-tensor
  GEMM (``128×64`` swizzled tiles, ``transpose_right=True`` zero-copy weights) with full
  in-register epilogue fusion (per-row ``x_scale`` × scalar/per-channel ``w_scale`` + ``bias``
  + ``residual + residual_scale * out``) — zero ``int32`` intermediate DRAM buffer.
- Automatic Metal 3 fallback via ``torch._int_mm`` + fused Metal 3 epilogue on M1–M4.
"""

from functools import lru_cache
import math

import torch
import tilelang.language as T

from hari.runtime import (
    MetalDynamicKernel,
    cached_float32_meta,
    cached_int32_meta,
    has_metal4_support,
)

from .fp8 import _to_f32_scalar_buf

_VIRTUAL_ELEMS = 1 << 30
_PASS_CONFIGS = {"tl.disable_safe_memory_legalize": True}

_TORCH_TO_TL_DTYPE = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}

_ACT_HELPERS_MSL = r"""
inline float __hari_gelu_tanh(float x) {
    float c = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh(c));
}

inline float __hari_swiglu(float gate, float up) {
    return (gate / (1.0f + exp(-gate))) * up;
}

inline float __hari_situ(float hidden, float gate) {
    float g = 4.0f * tanh(gate * 0.25f) * (1.0f / (1.0f + exp(-gate)));
    float h = 25.0f * tanh(hidden * 0.04f);
    return h * g;
}
"""

_SUPPORTED_INPUT_ACTS = frozenset({None, "none", "gelu_tanh", "swiglu", "rms_norm", "situ"})


def _round_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _choose_row_threads(cols: int) -> int:
    if cols <= 128:
        return 64
    if cols <= 512:
        return 128
    return 256


# =============================================================================
# 1. Metal 3 Rowwise INT8 Quantizers (Plain + Fused Act / RMSNorm / Modulation)
# =============================================================================


@lru_cache(maxsize=64)
def compile_quantize_int8_rowwise_kernel(
    in_dtype: str = "bfloat16",
    mode: str = "plain",
    *,
    threads: int = 256,
) -> MetalDynamicKernel:
    """Compile zero-recompile Metal 3 per-row INT8 quantizer.

    Modes:
      - ``"plain"``: quantize ``X [rows, cols]`` -> ``(Q [rows, cols], Scale [rows])``
      - ``"modulated"``: quantize ``X * (1 + Mod)`` in 1 kernel
      - ``"rms_norm"``: quantize ``rms_norm(X, W, eps)`` in 1 kernel
      - ``"rms_modulated"``: quantize ``rms_norm(X, W, eps) * (1 + Mod)`` in 1 kernel
      - ``"gelu_tanh"``: quantize ``gelu_tanh(X)`` in 1 kernel
      - ``"swiglu"``: quantize ``silu(X[:, :K]) * X[:, K:]`` -> ``Q [rows, K]``
      - ``"situ"``: quantize MOSS-Image ``situ(X[:, :K], X[:, K:])`` -> ``Q [rows, K]``

    meta (4 int32): ``[rows, out_cols, gx, 0]``
    Grid: ``(min(rows, 32768), ceildiv(rows, 32768), 1)``, block ``(threads, 1, 1)``.
    """
    num_warps = threads // 32

    if mode == "plain":
        @T.prim_func
        def q_i8_row_plain(
            X: T.Tensor((_VIRTUAL_ELEMS,), in_dtype),
            Q: T.Tensor((_VIRTUAL_ELEMS,), "int8"),
            Scale: T.Tensor((_VIRTUAL_ELEMS,), "float32"),
            meta: T.Tensor((4,), "int32"),
        ):
            with T.Kernel(65535, 65535, threads=threads) as (bx, by):
                tid = T.get_thread_binding()
                lane = tid % 32
                warp_id = tid // 32
                rows = meta[0]
                cols = meta[1]
                gx = meta[2]
                row = by * gx + bx

                smem = T.alloc_shared((num_warps,), "float32")
                if row < rows:
                    base = T.alloc_local((3,), "int32")
                    base[0] = row * cols
                    base[1] = cols // (threads * 4)
                    base[2] = base[1] * threads * 4

                    am = T.alloc_local((1,), "float32")
                    am[0] = T.cast(0.0, "float32")
                    for s in T.serial(base[1]):
                        c0 = (s * threads + tid) * 4
                        for k in T.unroll(4):
                            am[0] = T.max(am[0], T.abs(T.cast(X[base[0] + c0 + k], "float32")))
                    c_tail = base[2] + tid
                    if c_tail < cols:
                        for s in T.serial((cols - c_tail + threads - 1) // threads):
                            c = c_tail + s * threads
                            am[0] = T.max(am[0], T.abs(T.cast(X[base[0] + c], "float32")))

                    wm = T.call_extern("float32", "simd_max", am[0])
                    if lane == 0:
                        smem[warp_id] = wm
                    T.sync_threads()

                    if warp_id == 0:
                        v = T.if_then_else(lane < num_warps, smem[lane], T.cast(0.0, "float32"))
                        rm = T.call_extern("float32", "simd_max", v)
                        if lane == 0:
                            sc_val = T.max(rm / T.cast(127.0, "float32"), T.cast(1e-30, "float32"))
                            smem[0] = sc_val
                            Scale[row] = sc_val
                    T.sync_threads()

                    inv_s = T.cast(1.0, "float32") / smem[0]
                    for s in T.serial(base[1]):
                        c0 = (s * threads + tid) * 4
                        for k in T.unroll(4):
                            v = T.cast(X[base[0] + c0 + k], "float32") * inv_s
                            Q[base[0] + c0 + k] = T.cast(
                                T.clamp(
                                    T.call_extern("float32", "rint", v),
                                    T.cast(-128.0, "float32"),
                                    T.cast(127.0, "float32"),
                                ),
                                "int8",
                            )
                    if c_tail < cols:
                        for s in T.serial((cols - c_tail + threads - 1) // threads):
                            c = c_tail + s * threads
                            v = T.cast(X[base[0] + c], "float32") * inv_s
                            Q[base[0] + c] = T.cast(
                                T.clamp(
                                    T.call_extern("float32", "rint", v),
                                    T.cast(-128.0, "float32"),
                                    T.cast(127.0, "float32"),
                                ),
                                "int8",
                            )

        return MetalDynamicKernel.from_tilelang_prim_func(
            q_i8_row_plain, block_size=(threads, 1, 1), dtype=in_dtype, metal4=False, pass_configs=_PASS_CONFIGS
        )

    if mode == "modulated":
        @T.prim_func
        def q_i8_row_mod(
            X: T.Tensor((_VIRTUAL_ELEMS,), in_dtype),
            Mod: T.Tensor((_VIRTUAL_ELEMS,), in_dtype),
            Q: T.Tensor((_VIRTUAL_ELEMS,), "int8"),
            Scale: T.Tensor((_VIRTUAL_ELEMS,), "float32"),
            meta: T.Tensor((4,), "int32"),
        ):
            with T.Kernel(65535, 65535, threads=threads) as (bx, by):
                tid = T.get_thread_binding()
                lane = tid % 32
                warp_id = tid // 32
                rows = meta[0]
                cols = meta[1]
                gx = meta[2]
                row = by * gx + bx

                smem = T.alloc_shared((num_warps,), "float32")
                if row < rows:
                    base = T.alloc_local((3,), "int32")
                    base[0] = row * cols
                    base[1] = cols // (threads * 4)
                    base[2] = base[1] * threads * 4

                    am = T.alloc_local((1,), "float32")
                    am[0] = T.cast(0.0, "float32")
                    for s in T.serial(base[1]):
                        c0 = (s * threads + tid) * 4
                        for k in T.unroll(4):
                            mv = T.cast(X[base[0] + c0 + k], "float32") * (
                                T.cast(1.0, "float32") + T.cast(Mod[c0 + k], "float32")
                            )
                            am[0] = T.max(am[0], T.abs(mv))
                    c_tail = base[2] + tid
                    if c_tail < cols:
                        for s in T.serial((cols - c_tail + threads - 1) // threads):
                            c = c_tail + s * threads
                            mv = T.cast(X[base[0] + c], "float32") * (
                                T.cast(1.0, "float32") + T.cast(Mod[c], "float32")
                            )
                            am[0] = T.max(am[0], T.abs(mv))

                    wm = T.call_extern("float32", "simd_max", am[0])
                    if lane == 0:
                        smem[warp_id] = wm
                    T.sync_threads()

                    if warp_id == 0:
                        v = T.if_then_else(lane < num_warps, smem[lane], T.cast(0.0, "float32"))
                        rm = T.call_extern("float32", "simd_max", v)
                        if lane == 0:
                            sc_val = T.max(rm / T.cast(127.0, "float32"), T.cast(1e-30, "float32"))
                            smem[0] = sc_val
                            Scale[row] = sc_val
                    T.sync_threads()

                    inv_s = T.cast(1.0, "float32") / smem[0]
                    for s in T.serial(base[1]):
                        c0 = (s * threads + tid) * 4
                        for k in T.unroll(4):
                            mv = T.cast(X[base[0] + c0 + k], "float32") * (
                                T.cast(1.0, "float32") + T.cast(Mod[c0 + k], "float32")
                            )
                            Q[base[0] + c0 + k] = T.cast(
                                T.clamp(
                                    T.call_extern("float32", "rint", mv * inv_s),
                                    T.cast(-128.0, "float32"),
                                    T.cast(127.0, "float32"),
                                ),
                                "int8",
                            )
                    if c_tail < cols:
                        for s in T.serial((cols - c_tail + threads - 1) // threads):
                            c = c_tail + s * threads
                            mv = T.cast(X[base[0] + c], "float32") * (
                                T.cast(1.0, "float32") + T.cast(Mod[c], "float32")
                            )
                            Q[base[0] + c] = T.cast(
                                T.clamp(
                                    T.call_extern("float32", "rint", mv * inv_s),
                                    T.cast(-128.0, "float32"),
                                    T.cast(127.0, "float32"),
                                ),
                                "int8",
                            )

        return MetalDynamicKernel.from_tilelang_prim_func(
            q_i8_row_mod, block_size=(threads, 1, 1), dtype=in_dtype, metal4=False, pass_configs=_PASS_CONFIGS
        )

    if mode in ("rms_norm", "rms_modulated"):
        use_mod = mode == "rms_modulated"

        @T.prim_func
        def q_i8_row_rms(
            X: T.Tensor((_VIRTUAL_ELEMS,), in_dtype),
            W: T.Tensor((_VIRTUAL_ELEMS,), in_dtype),
            Mod: T.Tensor((_VIRTUAL_ELEMS,), in_dtype),
            Q: T.Tensor((_VIRTUAL_ELEMS,), "int8"),
            Scale: T.Tensor((_VIRTUAL_ELEMS,), "float32"),
            meta: T.Tensor((4,), "int32"),
            fmeta: T.Tensor((2,), "float32"),
        ):
            with T.Kernel(65535, 65535, threads=threads) as (bx, by):
                tid = T.get_thread_binding()
                lane = tid % 32
                warp_id = tid // 32
                rows = meta[0]
                cols = meta[1]
                gx = meta[2]
                eps = fmeta[0]
                row = by * gx + bx

                smem_sq = T.alloc_shared((num_warps,), "float32")
                smem_mx = T.alloc_shared((num_warps,), "float32")
                if row < rows:
                    base = T.alloc_local((3,), "int32")
                    base[0] = row * cols
                    base[1] = cols // (threads * 4)
                    base[2] = base[1] * threads * 4

                    sq = T.alloc_local((1,), "float32")
                    am = T.alloc_local((1,), "float32")
                    vr = T.alloc_local((1,), "float32")
                    sq[0] = T.cast(0.0, "float32")
                    am[0] = T.cast(0.0, "float32")

                    for s in T.serial(base[1]):
                        c0 = (s * threads + tid) * 4
                        for k in T.unroll(4):
                            vr[0] = T.cast(X[base[0] + c0 + k], "float32")
                            sq[0] = sq[0] + vr[0] * vr[0]
                            eff_w = T.cast(W[c0 + k], "float32")
                            if use_mod:
                                eff_w = eff_w * (T.cast(1.0, "float32") + T.cast(Mod[c0 + k], "float32"))
                            am[0] = T.max(am[0], T.abs(vr[0] * eff_w))
                    c_tail = base[2] + tid
                    if c_tail < cols:
                        for s in T.serial((cols - c_tail + threads - 1) // threads):
                            c = c_tail + s * threads
                            vr[0] = T.cast(X[base[0] + c], "float32")
                            sq[0] = sq[0] + vr[0] * vr[0]
                            eff_w = T.cast(W[c], "float32")
                            if use_mod:
                                eff_w = eff_w * (T.cast(1.0, "float32") + T.cast(Mod[c], "float32"))
                            am[0] = T.max(am[0], T.abs(vr[0] * eff_w))

                    w_sq = T.call_extern("float32", "simd_sum", sq[0])
                    w_mx = T.call_extern("float32", "simd_max", am[0])
                    if lane == 0:
                        smem_sq[warp_id] = w_sq
                        smem_mx[warp_id] = w_mx
                    T.sync_threads()

                    if warp_id == 0:
                        v_sq = T.if_then_else(lane < num_warps, smem_sq[lane], T.cast(0.0, "float32"))
                        v_mx = T.if_then_else(lane < num_warps, smem_mx[lane], T.cast(0.0, "float32"))
                        t_sq = T.call_extern("float32", "simd_sum", v_sq)
                        t_mx = T.call_extern("float32", "simd_max", v_mx)
                        if lane == 0:
                            inv_rms = T.rsqrt(t_sq / T.cast(cols, "float32") + eps)
                            sc_val = T.max((t_mx * inv_rms) / T.cast(127.0, "float32"), T.cast(1e-30, "float32"))
                            smem_sq[0] = inv_rms / sc_val
                            Scale[row] = sc_val
                    T.sync_threads()

                    fac = smem_sq[0]
                    for s in T.serial(base[1]):
                        c0 = (s * threads + tid) * 4
                        for k in T.unroll(4):
                            eff_w = T.cast(W[c0 + k], "float32")
                            if use_mod:
                                eff_w = eff_w * (T.cast(1.0, "float32") + T.cast(Mod[c0 + k], "float32"))
                            v = T.cast(X[base[0] + c0 + k], "float32") * eff_w * fac
                            Q[base[0] + c0 + k] = T.cast(
                                T.clamp(
                                    T.call_extern("float32", "rint", v),
                                    T.cast(-128.0, "float32"),
                                    T.cast(127.0, "float32"),
                                ),
                                "int8",
                            )
                    if c_tail < cols:
                        for s in T.serial((cols - c_tail + threads - 1) // threads):
                            c = c_tail + s * threads
                            eff_w = T.cast(W[c], "float32")
                            if use_mod:
                                eff_w = eff_w * (T.cast(1.0, "float32") + T.cast(Mod[c], "float32"))
                            v = T.cast(X[base[0] + c], "float32") * eff_w * fac
                            Q[base[0] + c] = T.cast(
                                T.clamp(
                                    T.call_extern("float32", "rint", v),
                                    T.cast(-128.0, "float32"),
                                    T.cast(127.0, "float32"),
                                ),
                                "int8",
                            )

        return MetalDynamicKernel.from_tilelang_prim_func(
            q_i8_row_rms, block_size=(threads, 1, 1), dtype=in_dtype, metal4=False, pass_configs=_PASS_CONFIGS
        )

    # Activation-fused modes: gelu_tanh, swiglu, situ
    is_gated = mode in ("swiglu", "situ")
    act_fn = {"gelu_tanh": "__hari_gelu_tanh", "swiglu": "__hari_swiglu", "situ": "__hari_situ"}[mode]

    @T.prim_func
    def q_i8_row_act(
        X: T.Tensor((_VIRTUAL_ELEMS,), in_dtype),
        Q: T.Tensor((_VIRTUAL_ELEMS,), "int8"),
        Scale: T.Tensor((_VIRTUAL_ELEMS,), "float32"),
        meta: T.Tensor((4,), "int32"),
    ):
        with T.Kernel(65535, 65535, threads=threads) as (bx, by):
            tid = T.get_thread_binding()
            lane = tid % 32
            warp_id = tid // 32
            rows = meta[0]
            cols = meta[1]  # output K (input width is 2*cols for swiglu/situ)
            gx = meta[2]
            row = by * gx + bx

            smem = T.alloc_shared((num_warps,), "float32")
            if row < rows:
                base = T.alloc_local((3,), "int32")
                base[0] = row * (cols * 2 if is_gated else cols)
                base[1] = row * cols
                base[2] = (cols + threads - 1) // threads

                am = T.alloc_local((1,), "float32")
                am[0] = T.cast(0.0, "float32")
                for s in T.serial(base[2]):
                    c = s * threads + tid
                    if c < cols:
                        if is_gated:
                            a = T.cast(X[base[0] + c], "float32")
                            b = T.cast(X[base[0] + cols + c], "float32")
                            act_v = T.call_extern("float32", act_fn, a, b)
                        else:
                            a = T.cast(X[base[0] + c], "float32")
                            act_v = T.call_extern("float32", act_fn, a)
                        am[0] = T.max(am[0], T.abs(act_v))

                wm = T.call_extern("float32", "simd_max", am[0])
                if lane == 0:
                    smem[warp_id] = wm
                T.sync_threads()

                if warp_id == 0:
                    v = T.if_then_else(lane < num_warps, smem[lane], T.cast(0.0, "float32"))
                    rm = T.call_extern("float32", "simd_max", v)
                    if lane == 0:
                        sc_val = T.max(rm / T.cast(127.0, "float32"), T.cast(1e-30, "float32"))
                        smem[0] = sc_val
                        Scale[row] = sc_val
                T.sync_threads()

                inv_s = T.cast(1.0, "float32") / smem[0]
                for s in T.serial(base[2]):
                    c = s * threads + tid
                    if c < cols:
                        if is_gated:
                            a = T.cast(X[base[0] + c], "float32")
                            b = T.cast(X[base[0] + cols + c], "float32")
                            act_v = T.call_extern("float32", act_fn, a, b)
                        else:
                            a = T.cast(X[base[0] + c], "float32")
                            act_v = T.call_extern("float32", act_fn, a)
                        Q[base[1] + c] = T.cast(
                            T.clamp(
                                T.call_extern("float32", "rint", act_v * inv_s),
                                T.cast(-128.0, "float32"),
                                T.cast(127.0, "float32"),
                            ),
                            "int8",
                        )

    return MetalDynamicKernel.from_tilelang_prim_func(
        q_i8_row_act,
        block_size=(threads, 1, 1),
        dtype=in_dtype,
        extra_macros=_ACT_HELPERS_MSL,
        metal4=False,
        pass_configs=_PASS_CONFIGS,
    )


# =============================================================================
# 2. Metal 3 Tensorwise Quantize & Simple Dequantize
# =============================================================================


@lru_cache(maxsize=16)
def compile_quantize_int8_tensorwise_kernel(
    in_dtype: str = "bfloat16",
    *,
    threads: int = 256,
) -> MetalDynamicKernel:
    """Compile zero-recompile Metal 3 per-tensor INT8 quantizer (4 elems/thread)."""
    @T.prim_func
    def q_i8_tensorwise(
        X: T.Tensor((_VIRTUAL_ELEMS,), in_dtype),
        Scale: T.Tensor((1,), "float32"),
        Q: T.Tensor((_VIRTUAL_ELEMS,), "int8"),
        meta: T.Tensor((4,), "int32"),
    ):
        with T.Kernel(65535, 65535, threads=threads) as (bx, by):
            tid = T.get_thread_binding()
            n = meta[0]
            gx = meta[1]
            blk = by * gx + bx
            base = (blk * threads + tid) * 4
            inv_s = T.cast(1.0, "float32") / T.max(Scale[0], T.cast(1e-30, "float32"))
            for k in T.unroll(4):
                idx = base + k
                if idx < n:
                    v = T.cast(X[idx], "float32") * inv_s
                    Q[idx] = T.cast(
                        T.clamp(
                            T.call_extern("float32", "rint", v),
                            T.cast(-128.0, "float32"),
                            T.cast(127.0, "float32"),
                        ),
                        "int8",
                    )

    return MetalDynamicKernel.from_tilelang_prim_func(
        q_i8_tensorwise, block_size=(threads, 1, 1), dtype=in_dtype, metal4=False, pass_configs=_PASS_CONFIGS
    )


@lru_cache(maxsize=16)
def compile_dequantize_int8_kernel(
    out_dtype: str = "float32",
    *,
    threads: int = 256,
) -> MetalDynamicKernel:
    """Compile zero-recompile Metal 3 INT8 dequantizer (supports scalar & per-row scales).

    meta (4 int32): ``[rows, cols, scale_row_stride, gx]``
    """
    @T.prim_func
    def dq_i8_simple(
        Q: T.Tensor((_VIRTUAL_ELEMS,), "int8"),
        Scale: T.Tensor((_VIRTUAL_ELEMS,), "float32"),
        Y: T.Tensor((_VIRTUAL_ELEMS,), out_dtype),
        meta: T.Tensor((4,), "int32"),
    ):
        with T.Kernel(65535, 65535, threads=threads) as (bx, by):
            tid = T.get_thread_binding()
            rows = meta[0]
            cols = meta[1]
            s_stride = meta[2]
            gx = meta[3]
            row = by * gx + bx
            if row < rows:
                sc = Scale[row * s_stride]
                base = row * cols
                n_vec = cols // (threads * 4)
                for s in T.serial(n_vec):
                    c0 = (s * threads + tid) * 4
                    for k in T.unroll(4):
                        Y[base + c0 + k] = T.cast(T.cast(Q[base + c0 + k], "float32") * sc, out_dtype)
                c_tail = n_vec * threads * 4 + tid
                if c_tail < cols:
                    for s in T.serial((cols - c_tail + threads - 1) // threads):
                        c = c_tail + s * threads
                        Y[base + c] = T.cast(T.cast(Q[base + c], "float32") * sc, out_dtype)

    return MetalDynamicKernel.from_tilelang_prim_func(
        dq_i8_simple, block_size=(threads, 1, 1), dtype=out_dtype, metal4=False, pass_configs=_PASS_CONFIGS
    )


# =============================================================================
# 3. Metal 4 MPP Native INT8 GEMM (75 TOPS) + In-Register Fused Epilogue
# =============================================================================


@lru_cache(maxsize=64)
def compile_int8_mpp_matmul_kernel(
    out_dtype: str = "bfloat16",
    *,
    transpose_right: bool = True,
    fused_epilogue: bool = True,
    per_channel_w: bool = False,
    has_bias: bool = False,
    has_residual: bool = False,
    per_channel_res: bool = False,
) -> MetalDynamicKernel:
    """Compile Metal 4 MPP ``int8_t × int8_t → int32_t`` matmul (128×64 swizzled, 4 warps).

    When ``fused_epilogue=False`` (``out_dtype="int32"``), writes raw ``int32`` dot products.
    When ``fused_epilogue=True``, dequantizes in-register with per-row ``XS``, scalar or
    per-channel ``WS``, optional ``Bias``, and optional ``Residual + ResScale * out`` before
    writing ``out_dtype`` directly to DRAM (zero ``int32`` intermediate buffer).
    """
    bm, bn, warps, swiz = 128, 64, 4, 4
    tr_str = "true" if transpose_right else "false"

    if not fused_epilogue:
        k_name = f"mpp_int8_mm_{'nt' if transpose_right else 'nn'}"
        b_ext = "dextents<int32_t, 2>(K, N)" if transpose_right else "dextents<int32_t, 2>(N, K)"
        b_slice = "tB.slice(0, bn)" if transpose_right else "tB.slice(bn, 0)"
        msl = f"""#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void {k_name}(
    device int8_t* A [[buffer(0)]],
    device int8_t* B [[buffer(1)]],
    device int32_t* C [[buffer(2)]],
    const device int* meta [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int M = meta[0], N = meta[1], K = meta[2];
    int gx_dim = meta[3], gy_dim = meta[4];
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

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(B, {b_ext});
    constexpr auto desc = matmul2d_descriptor({bm}, {bn}, static_cast<int>(dynamic_extent), false, {tr_str}, false);
    matmul2d<desc, execution_simdgroups<{warps}>> op;

    auto mA = tA.slice(0, bm);
    auto mB = {b_slice};
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) cT[i] = 0;
    }}
    op.run(mA, mB, cT);

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) {{
            auto idx = cT.get_multidimensional_index(i);
            int col = bn + idx[0];
            int row = bm + idx[1];
            if (row < M && col < N) C[row * N + col] = cT[i];
        }}
    }}
}}
"""
        return MetalDynamicKernel.from_msl(
            msl, kernel_name=k_name, block_size=(warps * 32, 1, 1), requires_metal4=True
        )

    c_type = {"bfloat16": "bfloat", "float16": "half", "float32": "float"}[out_dtype]
    flags = (
        f"{'pcw' if per_channel_w else 'scw'}_"
        f"{'b' if has_bias else 'nb'}_"
        f"{'res' if has_residual else 'nres'}_"
        f"{'pcr' if per_channel_res else 'scr'}"
    )
    k_name = f"mpp_int8_linear_{out_dtype}_{flags}"

    # Build buffer list dynamically
    buf_idx = 5
    extra_params = []
    if has_bias:
        extra_params.append(f"    const device {c_type}* Bias [[buffer({buf_idx})]],")
        buf_idx += 1
    if has_residual:
        extra_params.append(f"    const device {c_type}* Res [[buffer({buf_idx})]],")
        buf_idx += 1
        extra_params.append(f"    const device {c_type}* ResSc [[buffer({buf_idx})]],")
        buf_idx += 1
    extra_params.append(f"    const device int* meta [[buffer({buf_idx})]],")
    extra_params_str = "\n".join(extra_params)

    ws_expr = "WS[col]" if per_channel_w else "w_sc0"
    ws_init = "" if per_channel_w else "float w_sc0 = WS[0];"
    res_init = "" if (not has_residual or per_channel_res) else "float r_sc0 = (float)ResSc[0];"
    bias_line = "val = (float)(({c_type})val) + (float)Bias[col];".format(c_type=c_type) if has_bias else ""
    if has_residual:
        rsc_expr = "(float)ResSc[col]" if per_channel_res else "r_sc0"
        store_stmt = (
            f"{c_type} y_lin = ({c_type})val;\n"
            f"                C[row * N + col] = ({c_type})((float)Res[row * N + col] + {rsc_expr} * (float)y_lin);"
        )
    else:
        store_stmt = f"C[row * N + col] = ({c_type})val;"

    msl = f"""#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void {k_name}(
    device int8_t* A [[buffer(0)]],
    device int8_t* B [[buffer(1)]],
    const device float* XS [[buffer(2)]],
    const device float* WS [[buffer(3)]],
    device {c_type}* C [[buffer(4)]],
{extra_params_str}
    uint3 tgid [[threadgroup_position_in_grid]]
) {{
    int M = meta[0], N = meta[1], K = meta[2];
    int gx_dim = meta[3], gy_dim = meta[4];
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

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(K, N));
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

    {ws_init}
    {res_init}
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) {{
            auto idx = cT.get_multidimensional_index(i);
            int col = bn + idx[0];
            int row = bm + idx[1];
            if (row < M && col < N) {{
                float val = (float)cT[i] * (XS[row] * {ws_expr});
                {bias_line}
                {store_stmt}
            }}
        }}
    }}
}}
"""
    return MetalDynamicKernel.from_msl(
        msl, kernel_name=k_name, block_size=(warps * 32, 1, 1), requires_metal4=True
    )


# =============================================================================
# 4. Stochastic Rounding & ConvRot Helpers (100% comfy_kitchen parity)
# =============================================================================


def _round_int8_stochastic(x: torch.Tensor, scale: torch.Tensor, seed: int) -> torch.Tensor:
    scale_math = scale.to(device=x.device, dtype=x.dtype)
    tiny = torch.finfo(x.dtype).tiny
    scale_math = torch.where(scale_math == 0, torch.full_like(scale_math, tiny), scale_math)
    scaled = x / scale_math
    gen = torch.Generator(device=x.device)
    gen.manual_seed(int(seed))
    rng = torch.rand(scaled.shape, dtype=scaled.dtype, device=x.device, generator=gen)
    return scaled.add_(rng).floor_().clamp_(-128.0, 127.0).to(torch.int8)


@lru_cache(maxsize=32)
def _build_hadamard(group_size: int, device_str: str, dtype: torch.dtype) -> torch.Tensor:
    if group_size <= 0 or (group_size & (group_size - 1)) != 0:
        raise ValueError(f"ConvRot group_size must be a positive power of 2, got {group_size}")
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < group_size:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    h = h / math.sqrt(group_size)
    return h.to(device=torch.device(device_str), dtype=dtype).contiguous()


def _rotate_activation(x: torch.Tensor, group_size: int) -> torch.Tensor:
    h = _build_hadamard(group_size, str(x.device), x.dtype)
    orig = x.shape
    return torch.matmul(x.reshape(-1, group_size), h).reshape(orig)


def _int8_mm_metal3_fallback(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    orig_m, k = a.shape
    orig_n = b.shape[1]
    a_c = a.contiguous()
    b_c = b.contiguous()
    pad_k = _round_up(k, 8)
    pad_n = _round_up(orig_n, 8)
    if pad_k != k:
        a_c = torch.cat((a_c, torch.zeros((orig_m, pad_k - k), device=a.device, dtype=torch.int8)), dim=1)
        b_c = torch.cat((b_c, torch.zeros((pad_k - k, orig_n), device=b.device, dtype=torch.int8)), dim=0)
    if pad_n != orig_n:
        b_c = torch.cat((b_c, torch.zeros((pad_k, pad_n - orig_n), device=b.device, dtype=torch.int8)), dim=1)
    res = torch._int_mm(a_c, b_c)
    if res.shape != (orig_m, orig_n):
        res = res[:orig_m, :orig_n]
    return res


# =============================================================================
# 5. Public Functional APIs (Matching comfy_kitchen Contracts)
# =============================================================================


def _launch_rowwise_quantize(
    x: torch.Tensor,
    mode: str = "plain",
    *,
    mod: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported input dtype: {x.dtype}")
    orig_shape = x.shape
    in_cols = orig_shape[-1]
    out_cols = in_cols // 2 if mode in ("swiglu", "situ") else in_cols
    rows = x.numel() // in_cols if in_cols > 0 else 0

    x_c = x.contiguous()
    q = torch.empty((*orig_shape[:-1], out_cols), device=x_c.device, dtype=torch.int8)
    scale = torch.empty((*orig_shape[:-1], 1), device=x_c.device, dtype=torch.float32)
    if rows == 0 or out_cols == 0:
        return q, scale

    threads = _choose_row_threads(out_cols)
    gx = min(rows, 32768)
    gy = (rows + gx - 1) // gx
    meta = cached_int32_meta(rows, out_cols, gx, 0)
    k = compile_quantize_int8_rowwise_kernel(_TORCH_TO_TL_DTYPE[x_c.dtype], mode=mode, threads=threads)

    if mode == "modulated":
        assert mod is not None
        mod_c = mod.to(device=x_c.device, dtype=x_c.dtype).reshape(out_cols).contiguous()
        k.launch(x_c, mod_c, q, scale, meta, grid=(gx, gy, 1))
    elif mode in ("rms_norm", "rms_modulated"):
        assert norm_weight is not None
        w_c = norm_weight.to(device=x_c.device, dtype=x_c.dtype).reshape(out_cols).contiguous()
        mod_c = (
            mod.to(device=x_c.device, dtype=x_c.dtype).reshape(out_cols).contiguous()
            if mod is not None
            else w_c
        )
        fmeta = cached_float32_meta(float(norm_eps), 0.0)
        k.launch(x_c, w_c, mod_c, q, scale, meta, fmeta, grid=(gx, gy, 1))
    else:
        k.launch(x_c, q, scale, meta, grid=(gx, gy, 1))
    return q, scale


def quantize_int8_rowwise(
    x: torch.Tensor,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor to INT8 with per-row float32 scales ``(..., 1)``."""
    if stochastic_rounding is not None and stochastic_rounding > 0:
        abs_max = x.abs().amax(dim=-1, keepdim=True)
        scale = (abs_max.float() / 127.0).clamp(min=1e-30)
        return _round_int8_stochastic(x, scale, stochastic_rounding), scale
    return _launch_rowwise_quantize(x, mode="plain")


def quantize_int8_tensorwise(
    x: torch.Tensor,
    scale: torch.Tensor | float | str | None = None,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor to INT8 with a single scalar float32 scale."""
    if x.dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported input dtype: {x.dtype}")

    if scale is None or (isinstance(scale, str) and scale == "recalculate"):
        scale_t = (x.abs().max().float() / 127.0).clamp(min=1e-30)
    elif not isinstance(scale, torch.Tensor):
        scale_t = torch.tensor(float(scale), device=x.device, dtype=torch.float32)
    else:
        scale_t = scale.to(device=x.device, dtype=torch.float32).reshape(())

    if stochastic_rounding is not None and stochastic_rounding > 0:
        return _round_int8_stochastic(x, scale_t, stochastic_rounding), scale_t

    x_c = x.contiguous()
    q = torch.empty_like(x_c, dtype=torch.int8)
    n = x_c.numel()
    if n == 0:
        return q, scale_t

    threads = 256
    total_blks = (n + threads * 4 - 1) // (threads * 4)
    gx = min(total_blks, 32768)
    gy = (total_blks + gx - 1) // gx
    meta = cached_int32_meta(n, gx, 0, 0)
    k = compile_quantize_int8_tensorwise_kernel(_TORCH_TO_TL_DTYPE[x_c.dtype], threads=threads)
    k.launch(x_c, scale_t.reshape(1).contiguous(), q, meta, grid=(gx, gy, 1))
    return q, scale_t


def dequantize_int8_simple(
    q: torch.Tensor,
    scale: torch.Tensor | float,
    output_type: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize an INT8 tensor using a scalar or per-row scale."""
    if q.dtype != torch.int8:
        raise ValueError(f"dequantize_int8_simple expects int8 tensor, got {q.dtype}")
    if output_type not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported output_type: {output_type}")

    q_c = q.contiguous()
    if not isinstance(scale, torch.Tensor):
        s_f32 = torch.tensor([float(scale)], device=q_c.device, dtype=torch.float32)
        per_row = False
    else:
        s_f32 = scale.to(device=q_c.device, dtype=torch.float32).contiguous()
        per_row = s_f32.numel() > 1

    out = torch.empty(q_c.shape, device=q_c.device, dtype=output_type)
    if q_c.numel() == 0:
        return out

    cols = q_c.shape[-1] if q_c.ndim >= 1 else 1
    rows = q_c.numel() // cols
    if per_row and s_f32.numel() != rows:
        # General broadcast fallback (e.g. arbitrary broadcastable scale shape)
        return (q_c.float() * s_f32).to(output_type)

    threads = _choose_row_threads(cols)
    gx = min(rows, 32768)
    gy = (rows + gx - 1) // gx
    meta = cached_int32_meta(rows, cols, 1 if per_row else 0, gx)
    k = compile_dequantize_int8_kernel(_TORCH_TO_TL_DTYPE[output_type], threads=threads)
    k.launch(q_c, s_f32.reshape(-1), out, meta, grid=(gx, gy, 1))
    return out


def mm_int8(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """INT8 matrix multiplication: ``C[M, N] = A[M, K] @ B[K, N]`` -> ``int32``."""
    if a.dtype != torch.int8 or b.dtype != torch.int8:
        raise ValueError(f"mm_int8 expects int8 inputs, got {a.dtype} and {b.dtype}")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible shapes for mm_int8: {tuple(a.shape)} and {tuple(b.shape)}")

    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), device=a.device, dtype=torch.int32)
    if m == 0 or n == 0 or k == 0:
        return out.zero_()

    if has_metal4_support():
        a_c = a.contiguous()
        # Detect zero-copy transposed weight view: B = W.T where W is contiguous [N, K]
        if b.stride(0) == 1 and b.stride(1) == k:
            b_storage = b.t().contiguous()
            tr_right = True
        else:
            b_storage = b.contiguous()
            tr_right = False
        gx, gy = (n + 63) // 64, (m + 127) // 128
        meta = cached_int32_meta(m, n, k, gx, gy, 0)
        kernel = compile_int8_mpp_matmul_kernel("int32", transpose_right=tr_right, fused_epilogue=False)
        kernel.launch(a_c, b_storage, out, meta, grid=(gx, gy, 1))
        return out

    return _int8_mm_metal3_fallback(a, b)


def _int8_linear_core(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    orig_prefix: tuple[int, ...],
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
    residual: torch.Tensor | None,
    residual_scale: torch.Tensor | None,
) -> torch.Tensor:
    if out_dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported out_dtype: {out_dtype}")
    if residual is not None and residual_scale is None:
        raise ValueError("residual requires residual_scale")

    w_c = weight.to(device=x_q.device).contiguous()
    if w_c.ndim != 2 or w_c.dtype != torch.int8:
        raise ValueError(f"weight must be 2D int8, got {tuple(w_c.shape)} {w_c.dtype}")

    k = x_q.shape[-1]
    n = w_c.shape[0]
    if w_c.shape[1] != k:
        raise ValueError(f"Input and weight inner dimensions must match, got {k} and {w_c.shape[1]}")

    ws = weight_scale.to(device=x_q.device, dtype=torch.float32).reshape(-1).contiguous()
    if ws.numel() not in (1, n):
        raise ValueError(
            f"INT8 weight scale must be scalar or per-output-channel ({n}), got {tuple(weight_scale.shape)}"
        )
    per_channel_w = ws.numel() == n

    x_2d = x_q.reshape(-1, k).contiguous()
    xs_1d = x_scale.reshape(-1).contiguous()
    m = x_2d.shape[0]
    out_shape = (*orig_prefix, n)

    if m == 0 or n == 0:
        return torch.empty(out_shape, device=x_q.device, dtype=out_dtype)

    # Check whether residual can be fused directly into the MPP epilogue
    fuse_res = (
        residual is not None
        and residual_scale is not None
        and residual.numel() == m * n
        and residual_scale.numel() in (1, n)
    )
    per_channel_res = fuse_res and residual_scale.numel() == n

    if has_metal4_support():
        out_2d = torch.empty((m, n), device=x_q.device, dtype=out_dtype)
        gx, gy = (n + 63) // 64, (m + 127) // 128
        meta = cached_int32_meta(m, n, k, gx, gy, 0)
        kernel = compile_int8_mpp_matmul_kernel(
            _TORCH_TO_TL_DTYPE[out_dtype],
            transpose_right=True,
            fused_epilogue=True,
            per_channel_w=per_channel_w,
            has_bias=(bias is not None),
            has_residual=fuse_res,
            per_channel_res=per_channel_res,
        )
        args: list[torch.Tensor] = [x_2d, w_c, xs_1d, ws, out_2d]
        if bias is not None:
            args.append(bias.to(device=x_q.device, dtype=out_dtype).reshape(n).contiguous())
        if fuse_res:
            assert residual is not None and residual_scale is not None
            args.append(residual.to(device=x_q.device, dtype=out_dtype).reshape(m, n).contiguous())
            args.append(residual_scale.to(device=x_q.device, dtype=out_dtype).reshape(-1).contiguous())
        args.append(meta)
        kernel.launch(*args, grid=(gx, gy, 1))
        out = out_2d.reshape(out_shape)
        if residual is not None and not fuse_res:
            assert residual_scale is not None
            out = torch.addcmul(residual.to(out_dtype), out, residual_scale.to(out_dtype))
        return out

    # Portable Metal 3 fallback (M1–M4)
    acc_i32 = _int8_mm_metal3_fallback(x_2d, w_c.t())
    y = (acc_i32.float() * (xs_1d.unsqueeze(1) * ws.reshape(1, -1))).to(out_dtype)
    if bias is not None:
        y = y + bias.to(device=x_q.device, dtype=out_dtype).reshape(1, -1)
    out = y.reshape(out_shape)
    if residual is not None:
        assert residual_scale is not None
        out = torch.addcmul(residual.to(out_dtype), out, residual_scale.to(out_dtype))
    return out


def int8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    convrot: bool = False,
    convrot_groupsize: int = 256,
    input_act: str | None = None,
    input_act_weight: torch.Tensor | None = None,
    input_act_eps: float = 0.0,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused INT8 W8A8 linear layer (Metal 4 MPP 75 TOPS + Metal 3 fallback)."""
    if input_act not in _SUPPORTED_INPUT_ACTS:
        raise ValueError(f"Unsupported input_act: {input_act!r}")

    if convrot:
        # Apply input_act eagerly if combined with ConvRot, then rotate before rowwise quant
        if input_act not in (None, "none"):
            x = _apply_input_act_eager(x, input_act, input_act_weight, input_act_eps)
        if x.shape[-1] % convrot_groupsize != 0:
            raise ValueError(
                f"ConvRot group_size {convrot_groupsize} does not divide features {x.shape[-1]}"
            )
        x = _rotate_activation(x, convrot_groupsize)
        x_q, x_scale = quantize_int8_rowwise(x)
    else:
        mode = "plain" if input_act in (None, "none") else input_act
        if mode == "rms_norm" and input_act_weight is None:
            raise ValueError("input_act 'rms_norm' requires input_act_weight")
        x_q, x_scale = _launch_rowwise_quantize(
            x, mode=mode, norm_weight=input_act_weight, norm_eps=input_act_eps
        )

    return _int8_linear_core(
        x_q, x_scale, tuple(x.shape[:-1]), weight, weight_scale, bias, out_dtype, residual, residual_scale
    )


def _apply_input_act_eager(
    x: torch.Tensor,
    input_act: str | None,
    act_weight: torch.Tensor | None,
    act_eps: float,
) -> torch.Tensor:
    if input_act == "gelu_tanh":
        return torch.nn.functional.gelu(x, approximate="tanh")
    if input_act == "swiglu":
        gate, up = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up
    if input_act == "situ":
        hidden, gate = x.chunk(2, dim=-1)
        gated = 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)
        return (25.0 * torch.tanh(hidden / 25.0)) * gated
    if input_act == "rms_norm":
        if act_weight is None:
            raise ValueError("input_act 'rms_norm' requires input_act_weight")
        return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight=act_weight.to(x.dtype), eps=act_eps)
    return x


def int8_linear_modulated(
    x: torch.Tensor,
    modulation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    convrot: bool = False,
    convrot_groupsize: int = 256,
) -> torch.Tensor:
    """Fused batch-one modulation ``x * (1 + modulation_scale)`` + INT8 linear projection."""
    k = x.shape[-1]
    if modulation_scale.numel() != k:
        raise ValueError(f"modulation_scale must have {k} elements, got {modulation_scale.numel()}")
    if convrot:
        shape = (1,) * (x.ndim - 1) + (k,)
        return int8_linear(
            x * (1.0 + modulation_scale.to(device=x.device, dtype=x.dtype).reshape(shape)),
            weight, weight_scale, bias, out_dtype, convrot=True, convrot_groupsize=convrot_groupsize,
        )
    x_q, x_scale = _launch_rowwise_quantize(x, mode="modulated", mod=modulation_scale)
    return _int8_linear_core(
        x_q, x_scale, tuple(x.shape[:-1]), weight, weight_scale, bias, out_dtype, None, None
    )


def int8_linear_rms_modulated(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    modulation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    convrot: bool = False,
    convrot_groupsize: int = 256,
) -> torch.Tensor:
    """Fused ``rms_norm(x, norm_weight, norm_eps) * (1 + modulation_scale)`` + INT8 linear."""
    k = x.shape[-1]
    if modulation_scale.numel() != k:
        raise ValueError(f"modulation_scale must have {k} elements, got {modulation_scale.numel()}")
    if norm_weight.numel() != k:
        raise ValueError(f"norm_weight must have {k} elements, got {norm_weight.numel()}")
    if convrot:
        normed = torch.nn.functional.rms_norm(x, (k,), norm_weight.to(x.dtype), norm_eps)
        return int8_linear_modulated(
            normed, modulation_scale, weight, weight_scale, bias, out_dtype,
            convrot=True, convrot_groupsize=convrot_groupsize,
        )
    x_q, x_scale = _launch_rowwise_quantize(
        x, mode="rms_modulated", mod=modulation_scale, norm_weight=norm_weight, norm_eps=norm_eps
    )
    return _int8_linear_core(
        x_q, x_scale, tuple(x.shape[:-1]), weight, weight_scale, bias, out_dtype, None, None
    )


__all__ = [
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
