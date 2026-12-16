"""Dynamic zero-recompile row-wise normalization & modulation operators for Apple Metal.

Implements Metal 3-compatible (M1–M5) pure-TileLang fused kernels:
- ``rmsnorm`` (optional affine weight)
- ``layernorm`` (optional affine weight & bias)
- ``adaln`` (LayerNorm + scale/shift modulation with broadcast grouping)
- ``rms_adaln`` (RMSNorm + scale/shift modulation with broadcast grouping)
- ``rms_gated_residual`` (``residual + gate * rms_norm(activation, norm_weight)``)
"""

from functools import lru_cache

import torch
import tilelang.language as T

from hari.runtime import (
    MetalDynamicKernel,
    cached_float32_meta,
    cached_int32_meta,
    prep_adaln_modulation,
)

_VIRTUAL_ELEMS = 1 << 30
_MAX_GRID_X = 65535
_PASS_CONFIGS = {"tl.disable_safe_memory_legalize": True}

_TORCH_TO_TL_DTYPE = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


def _select_threads(cols: int, threads: int | None) -> int:
    if threads is not None:
        if threads <= 0 or (threads & (threads - 1)) != 0 or threads < 32 or threads > 1024:
            raise ValueError(f"threads must be a power of 2 in [32, 1024], got {threads}")
        return threads
    if cols <= 256:
        return 64
    return 256


def _grid_2d(rows: int) -> tuple[int, int]:
    if rows <= 0:
        return 0, 0
    if rows <= _MAX_GRID_X:
        return rows, 1
    gx = _MAX_GRID_X
    gy = (rows + gx - 1) // gx
    return gx, gy


def _validate_float_dtype(dtype: torch.dtype, name: str) -> str:
    if dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported {name} dtype: {dtype}")
    return _TORCH_TO_TL_DTYPE[dtype]


# =============================================================================
# RMSNorm (Zero-Recompile, Vec4-Coalesced + simd_sum Reduction)
# =============================================================================


@lru_cache(maxsize=64)
def compile_rmsnorm_kernel(
    dtype: str = "float16",
    *,
    has_weight: bool = True,
    weight_dtype: str | None = None,
    threads: int = 256,
) -> MetalDynamicKernel:
    """Compile (and cache) a zero-recompile Metal 3 RMSNorm kernel.

    meta: ``[rows, cols, grid_x, 0]`` (int32)
    fmeta: ``[eps, 0.0]`` (float32)
    """
    w_dtype = dtype if weight_dtype is None else weight_dtype
    num_warps = threads // 32
    vec_stride = threads * 4

    if has_weight:
        @T.prim_func
        def rmsnorm_affine(
            X: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            W: T.Tensor((_VIRTUAL_ELEMS,), w_dtype),
            Y: T.Tensor((_VIRTUAL_ELEMS,), dtype),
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

                smem = T.alloc_shared((num_warps,), "float32")
                acc = T.alloc_local((1,), "float32")
                v_reg = T.alloc_local((4,), "float32")
                cfg = T.alloc_local((3,), "int32")

                if row < rows:
                    cfg[0] = row * cols
                    cfg[1] = cols // vec_stride
                    cfg[2] = cfg[1] * vec_stride
                    acc[0] = T.cast(0.0, "float32")

                    for s in T.serial(cfg[1]):
                        c0 = s * vec_stride + tid * 4
                        for j in T.unroll(4):
                            v_reg[j] = T.cast(X[cfg[0] + c0 + j], "float32")
                            acc[0] = acc[0] + v_reg[j] * v_reg[j]

                    rem_steps = (cols - cfg[2] + threads - 1) // threads
                    for s in T.serial(rem_steps):
                        col = cfg[2] + s * threads + tid
                        if col < cols:
                            v_reg[0] = T.cast(X[cfg[0] + col], "float32")
                            acc[0] = acc[0] + v_reg[0] * v_reg[0]

                    w_sum = T.call_extern("float32", "simd_sum", acc[0])
                    if lane == 0:
                        smem[warp_id] = w_sum
                T.sync_threads()

                if row < rows:
                    if warp_id == 0:
                        val = T.if_then_else(lane < num_warps, smem[lane], T.cast(0.0, "float32"))
                        tot = T.call_extern("float32", "simd_sum", val)
                        if lane == 0:
                            smem[0] = T.rsqrt(tot / T.cast(cols, "float32") + eps)
                T.sync_threads()

                if row < rows:
                    rstd = smem[0]
                    for s in T.serial(cfg[1]):
                        c0 = s * vec_stride + tid * 4
                        for j in T.unroll(4):
                            v = T.cast(X[cfg[0] + c0 + j], "float32")
                            w = T.cast(W[c0 + j], "float32")
                            Y[cfg[0] + c0 + j] = T.cast(v * rstd * w, dtype)

                    rem_steps = (cols - cfg[2] + threads - 1) // threads
                    for s in T.serial(rem_steps):
                        col = cfg[2] + s * threads + tid
                        if col < cols:
                            v = T.cast(X[cfg[0] + col], "float32")
                            w = T.cast(W[col], "float32")
                            Y[cfg[0] + col] = T.cast(v * rstd * w, dtype)

        return MetalDynamicKernel.from_tilelang_prim_func(
            rmsnorm_affine, block_size=(threads, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
        )

    @T.prim_func
    def rmsnorm_plain(
        X: T.Tensor((_VIRTUAL_ELEMS,), dtype),
        Y: T.Tensor((_VIRTUAL_ELEMS,), dtype),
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

            smem = T.alloc_shared((num_warps,), "float32")
            acc = T.alloc_local((1,), "float32")
            v_reg = T.alloc_local((4,), "float32")
            cfg = T.alloc_local((3,), "int32")

            if row < rows:
                cfg[0] = row * cols
                cfg[1] = cols // vec_stride
                cfg[2] = cfg[1] * vec_stride
                acc[0] = T.cast(0.0, "float32")

                for s in T.serial(cfg[1]):
                    c0 = s * vec_stride + tid * 4
                    for j in T.unroll(4):
                        v_reg[j] = T.cast(X[cfg[0] + c0 + j], "float32")
                        acc[0] = acc[0] + v_reg[j] * v_reg[j]

                rem_steps = (cols - cfg[2] + threads - 1) // threads
                for s in T.serial(rem_steps):
                    col = cfg[2] + s * threads + tid
                    if col < cols:
                        v_reg[0] = T.cast(X[cfg[0] + col], "float32")
                        acc[0] = acc[0] + v_reg[0] * v_reg[0]

                w_sum = T.call_extern("float32", "simd_sum", acc[0])
                if lane == 0:
                    smem[warp_id] = w_sum
            T.sync_threads()

            if row < rows:
                if warp_id == 0:
                    val = T.if_then_else(lane < num_warps, smem[lane], T.cast(0.0, "float32"))
                    tot = T.call_extern("float32", "simd_sum", val)
                    if lane == 0:
                        smem[0] = T.rsqrt(tot / T.cast(cols, "float32") + eps)
            T.sync_threads()

            if row < rows:
                rstd = smem[0]
                for s in T.serial(cfg[1]):
                    c0 = s * vec_stride + tid * 4
                    for j in T.unroll(4):
                        v = T.cast(X[cfg[0] + c0 + j], "float32")
                        Y[cfg[0] + c0 + j] = T.cast(v * rstd, dtype)

                rem_steps = (cols - cfg[2] + threads - 1) // threads
                for s in T.serial(rem_steps):
                    col = cfg[2] + s * threads + tid
                    if col < cols:
                        v = T.cast(X[cfg[0] + col], "float32")
                        Y[cfg[0] + col] = T.cast(v * rstd, dtype)

    return MetalDynamicKernel.from_tilelang_prim_func(
        rmsnorm_plain, block_size=(threads, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
    )


class _LegacyRMSNormHandle:
    """Backwards-compatible static-signature callable wrapping the dynamic RMSNorm kernel."""

    def __init__(self, rows: int, cols: int, eps: float, threads: int, dtype: str) -> None:
        self._kernel = compile_rmsnorm_kernel(dtype, has_weight=True, threads=threads)
        gx, gy = _grid_2d(rows)
        self._grid = (gx, gy, 1)
        self._meta = cached_int32_meta(rows, cols, gx, 0)
        self._fmeta = cached_float32_meta(float(eps), 0.0)
        self.block_info = list(self._kernel.block_info)
        self.grid_info = [gx, gy, 1]
        self.python_params = list(self._kernel.python_params)
        self.msl_params = list(self._kernel.msl_params)
        self.reordered = self._kernel.reordered

    def __call__(self, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        self._kernel.launch(x, w, out, self._meta, self._fmeta, grid=self._grid)

    def get_kernel_source(self, kernel_only: bool = True) -> str:
        return self._kernel.get_kernel_source(kernel_only=kernel_only)

    def export_spec(self):
        return self._kernel.export_spec()


@lru_cache(maxsize=128)
def build_rmsnorm_kernel(
    rows: int,
    cols: int,
    *,
    eps: float = 1e-6,
    threads: int = 256,
    dtype: str = "float16",
    accum_dtype: str = "float32",
    metal4: bool | None = None,
):
    """Build a callable RMSNorm kernel for ``(rows, cols)`` backed by the zero-recompile shader."""
    del accum_dtype, metal4
    if threads <= 0 or (threads & (threads - 1)) != 0 or threads < 32:
        raise ValueError(f"threads must be a power of 2 >= 32, got {threads}")
    return _LegacyRMSNormHandle(rows, cols, eps, threads, dtype)


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    *,
    threads: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply fused RMSNorm over the last dimension of ``x`` on MPS (zero-recompile)."""
    if x.ndim < 1:
        raise ValueError(f"rmsnorm expects at least 1D input, got {tuple(x.shape)}")
    x_dtype = _validate_float_dtype(x.dtype, "x")
    cols = x.shape[-1]
    if weight is not None:
        if weight.shape != (cols,):
            raise ValueError(f"weight shape {tuple(weight.shape)} must match last dim ({cols},)")
        w_dtype = _validate_float_dtype(weight.dtype, "weight")
    else:
        w_dtype = x_dtype

    orig_shape = x.shape
    x_2d = x.contiguous().view(-1, cols)
    rows = x_2d.shape[0]
    y_2d = out.view(rows, cols) if out is not None else torch.empty_like(x_2d)
    if rows == 0 or cols == 0:
        return y_2d.view(orig_shape)

    th = _select_threads(cols, threads)
    gx, gy = _grid_2d(rows)
    meta = cached_int32_meta(rows, cols, gx, 0)
    fmeta = cached_float32_meta(float(eps), 0.0)

    if weight is not None:
        kernel = compile_rmsnorm_kernel(x_dtype, has_weight=True, weight_dtype=w_dtype, threads=th)
        kernel.launch(x_2d, weight.contiguous(), y_2d, meta, fmeta, grid=(gx, gy, 1))
    else:
        kernel = compile_rmsnorm_kernel(x_dtype, has_weight=False, threads=th)
        kernel.launch(x_2d, y_2d, meta, fmeta, grid=(gx, gy, 1))
    return y_2d.view(orig_shape)


# =============================================================================
# LayerNorm (Zero-Recompile, Vec4-Coalesced + Single-Pass simd_sum)
# =============================================================================


@lru_cache(maxsize=64)
def compile_layernorm_kernel(
    dtype: str = "float16",
    *,
    has_weight: bool = True,
    has_bias: bool = True,
    param_dtype: str | None = None,
    threads: int = 256,
) -> MetalDynamicKernel:
    """Compile (and cache) a zero-recompile Metal 3 LayerNorm kernel."""
    p_dtype = dtype if param_dtype is None else param_dtype
    num_warps = threads // 32
    vec_stride = threads * 4

    if has_weight and has_bias:
        @T.prim_func
        def layernorm_wb(
            X: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            W: T.Tensor((_VIRTUAL_ELEMS,), p_dtype),
            B: T.Tensor((_VIRTUAL_ELEMS,), p_dtype),
            Y: T.Tensor((_VIRTUAL_ELEMS,), dtype),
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

                smem_sum = T.alloc_shared((num_warps,), "float32")
                smem_sq = T.alloc_shared((num_warps,), "float32")
                s1 = T.alloc_local((1,), "float32")
                s2 = T.alloc_local((1,), "float32")
                v_reg = T.alloc_local((4,), "float32")
                cfg = T.alloc_local((3,), "int32")

                if row < rows:
                    cfg[0] = row * cols
                    cfg[1] = cols // vec_stride
                    cfg[2] = cfg[1] * vec_stride
                    s1[0] = T.cast(0.0, "float32")
                    s2[0] = T.cast(0.0, "float32")

                    for s in T.serial(cfg[1]):
                        c0 = s * vec_stride + tid * 4
                        for j in T.unroll(4):
                            v_reg[j] = T.cast(X[cfg[0] + c0 + j], "float32")
                            s1[0] = s1[0] + v_reg[j]
                            s2[0] = s2[0] + v_reg[j] * v_reg[j]

                    rem_steps = (cols - cfg[2] + threads - 1) // threads
                    for s in T.serial(rem_steps):
                        col = cfg[2] + s * threads + tid
                        if col < cols:
                            v_reg[0] = T.cast(X[cfg[0] + col], "float32")
                            s1[0] = s1[0] + v_reg[0]
                            s2[0] = s2[0] + v_reg[0] * v_reg[0]

                    ws1 = T.call_extern("float32", "simd_sum", s1[0])
                    ws2 = T.call_extern("float32", "simd_sum", s2[0])
                    if lane == 0:
                        smem_sum[warp_id] = ws1
                        smem_sq[warp_id] = ws2
                T.sync_threads()

                if row < rows:
                    if warp_id == 0:
                        v1 = T.if_then_else(lane < num_warps, smem_sum[lane], T.cast(0.0, "float32"))
                        v2 = T.if_then_else(lane < num_warps, smem_sq[lane], T.cast(0.0, "float32"))
                        t1 = T.call_extern("float32", "simd_sum", v1)
                        t2 = T.call_extern("float32", "simd_sum", v2)
                        if lane == 0:
                            inv_d = T.cast(1.0, "float32") / T.cast(cols, "float32")
                            mean = t1 * inv_d
                            var = T.max(t2 * inv_d - mean * mean, T.cast(0.0, "float32"))
                            smem_sum[0] = mean
                            smem_sq[0] = T.rsqrt(var + eps)
                T.sync_threads()

                if row < rows:
                    mean = smem_sum[0]
                    rstd = smem_sq[0]
                    for s in T.serial(cfg[1]):
                        c0 = s * vec_stride + tid * 4
                        for j in T.unroll(4):
                            v = T.cast(X[cfg[0] + c0 + j], "float32")
                            w = T.cast(W[c0 + j], "float32")
                            b = T.cast(B[c0 + j], "float32")
                            Y[cfg[0] + c0 + j] = T.cast((v - mean) * rstd * w + b, dtype)

                    rem_steps = (cols - cfg[2] + threads - 1) // threads
                    for s in T.serial(rem_steps):
                        col = cfg[2] + s * threads + tid
                        if col < cols:
                            v = T.cast(X[cfg[0] + col], "float32")
                            w = T.cast(W[col], "float32")
                            b = T.cast(B[col], "float32")
                            Y[cfg[0] + col] = T.cast((v - mean) * rstd * w + b, dtype)

        return MetalDynamicKernel.from_tilelang_prim_func(
            layernorm_wb, block_size=(threads, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
        )

    if has_weight:
        @T.prim_func
        def layernorm_w(
            X: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            W: T.Tensor((_VIRTUAL_ELEMS,), p_dtype),
            Y: T.Tensor((_VIRTUAL_ELEMS,), dtype),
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

                smem_sum = T.alloc_shared((num_warps,), "float32")
                smem_sq = T.alloc_shared((num_warps,), "float32")
                s1 = T.alloc_local((1,), "float32")
                s2 = T.alloc_local((1,), "float32")
                v_reg = T.alloc_local((4,), "float32")
                cfg = T.alloc_local((3,), "int32")

                if row < rows:
                    cfg[0] = row * cols
                    cfg[1] = cols // vec_stride
                    cfg[2] = cfg[1] * vec_stride
                    s1[0] = T.cast(0.0, "float32")
                    s2[0] = T.cast(0.0, "float32")

                    for s in T.serial(cfg[1]):
                        c0 = s * vec_stride + tid * 4
                        for j in T.unroll(4):
                            v_reg[j] = T.cast(X[cfg[0] + c0 + j], "float32")
                            s1[0] = s1[0] + v_reg[j]
                            s2[0] = s2[0] + v_reg[j] * v_reg[j]

                    rem_steps = (cols - cfg[2] + threads - 1) // threads
                    for s in T.serial(rem_steps):
                        col = cfg[2] + s * threads + tid
                        if col < cols:
                            v_reg[0] = T.cast(X[cfg[0] + col], "float32")
                            s1[0] = s1[0] + v_reg[0]
                            s2[0] = s2[0] + v_reg[0] * v_reg[0]

                    ws1 = T.call_extern("float32", "simd_sum", s1[0])
                    ws2 = T.call_extern("float32", "simd_sum", s2[0])
                    if lane == 0:
                        smem_sum[warp_id] = ws1
                        smem_sq[warp_id] = ws2
                T.sync_threads()

                if row < rows:
                    if warp_id == 0:
                        v1 = T.if_then_else(lane < num_warps, smem_sum[lane], T.cast(0.0, "float32"))
                        v2 = T.if_then_else(lane < num_warps, smem_sq[lane], T.cast(0.0, "float32"))
                        t1 = T.call_extern("float32", "simd_sum", v1)
                        t2 = T.call_extern("float32", "simd_sum", v2)
                        if lane == 0:
                            inv_d = T.cast(1.0, "float32") / T.cast(cols, "float32")
                            mean = t1 * inv_d
                            var = T.max(t2 * inv_d - mean * mean, T.cast(0.0, "float32"))
                            smem_sum[0] = mean
                            smem_sq[0] = T.rsqrt(var + eps)
                T.sync_threads()

                if row < rows:
                    mean = smem_sum[0]
                    rstd = smem_sq[0]
                    for s in T.serial(cfg[1]):
                        c0 = s * vec_stride + tid * 4
                        for j in T.unroll(4):
                            v = T.cast(X[cfg[0] + c0 + j], "float32")
                            w = T.cast(W[c0 + j], "float32")
                            Y[cfg[0] + c0 + j] = T.cast((v - mean) * rstd * w, dtype)

                    rem_steps = (cols - cfg[2] + threads - 1) // threads
                    for s in T.serial(rem_steps):
                        col = cfg[2] + s * threads + tid
                        if col < cols:
                            v = T.cast(X[cfg[0] + col], "float32")
                            w = T.cast(W[col], "float32")
                            Y[cfg[0] + col] = T.cast((v - mean) * rstd * w, dtype)

        return MetalDynamicKernel.from_tilelang_prim_func(
            layernorm_w, block_size=(threads, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
        )

    @T.prim_func
    def layernorm_plain(
        X: T.Tensor((_VIRTUAL_ELEMS,), dtype),
        Y: T.Tensor((_VIRTUAL_ELEMS,), dtype),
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

            smem_sum = T.alloc_shared((num_warps,), "float32")
            smem_sq = T.alloc_shared((num_warps,), "float32")
            s1 = T.alloc_local((1,), "float32")
            s2 = T.alloc_local((1,), "float32")
            v_reg = T.alloc_local((4,), "float32")
            cfg = T.alloc_local((3,), "int32")

            if row < rows:
                cfg[0] = row * cols
                cfg[1] = cols // vec_stride
                cfg[2] = cfg[1] * vec_stride
                s1[0] = T.cast(0.0, "float32")
                s2[0] = T.cast(0.0, "float32")

                for s in T.serial(cfg[1]):
                    c0 = s * vec_stride + tid * 4
                    for j in T.unroll(4):
                        v_reg[j] = T.cast(X[cfg[0] + c0 + j], "float32")
                        s1[0] = s1[0] + v_reg[j]
                        s2[0] = s2[0] + v_reg[j] * v_reg[j]

                rem_steps = (cols - cfg[2] + threads - 1) // threads
                for s in T.serial(rem_steps):
                    col = cfg[2] + s * threads + tid
                    if col < cols:
                        v_reg[0] = T.cast(X[cfg[0] + col], "float32")
                        s1[0] = s1[0] + v_reg[0]
                        s2[0] = s2[0] + v_reg[0] * v_reg[0]

                ws1 = T.call_extern("float32", "simd_sum", s1[0])
                ws2 = T.call_extern("float32", "simd_sum", s2[0])
                if lane == 0:
                    smem_sum[warp_id] = ws1
                    smem_sq[warp_id] = ws2
            T.sync_threads()

            if row < rows:
                if warp_id == 0:
                    v1 = T.if_then_else(lane < num_warps, smem_sum[lane], T.cast(0.0, "float32"))
                    v2 = T.if_then_else(lane < num_warps, smem_sq[lane], T.cast(0.0, "float32"))
                    t1 = T.call_extern("float32", "simd_sum", v1)
                    t2 = T.call_extern("float32", "simd_sum", v2)
                    if lane == 0:
                        inv_d = T.cast(1.0, "float32") / T.cast(cols, "float32")
                        mean = t1 * inv_d
                        var = T.max(t2 * inv_d - mean * mean, T.cast(0.0, "float32"))
                        smem_sum[0] = mean
                        smem_sq[0] = T.rsqrt(var + eps)
            T.sync_threads()

            if row < rows:
                mean = smem_sum[0]
                rstd = smem_sq[0]
                for s in T.serial(cfg[1]):
                    c0 = s * vec_stride + tid * 4
                    for j in T.unroll(4):
                        v = T.cast(X[cfg[0] + c0 + j], "float32")
                        Y[cfg[0] + c0 + j] = T.cast((v - mean) * rstd, dtype)

                rem_steps = (cols - cfg[2] + threads - 1) // threads
                for s in T.serial(rem_steps):
                    col = cfg[2] + s * threads + tid
                    if col < cols:
                        v = T.cast(X[cfg[0] + col], "float32")
                        Y[cfg[0] + col] = T.cast((v - mean) * rstd, dtype)

    return MetalDynamicKernel.from_tilelang_prim_func(
        layernorm_plain, block_size=(threads, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
    )


def layernorm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
    *,
    threads: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply fused LayerNorm over the last dimension of ``x`` on MPS (zero-recompile)."""
    if x.ndim < 1:
        raise ValueError(f"layernorm expects at least 1D input, got {tuple(x.shape)}")
    x_dtype = _validate_float_dtype(x.dtype, "x")
    cols = x.shape[-1]
    if weight is not None and weight.shape != (cols,):
        raise ValueError(f"weight shape {tuple(weight.shape)} must match last dim ({cols},)")
    if bias is not None and bias.shape != (cols,):
        raise ValueError(f"bias shape {tuple(bias.shape)} must match last dim ({cols},)")
    if bias is not None and weight is None:
        weight = torch.ones((cols,), device=x.device, dtype=bias.dtype)

    orig_shape = x.shape
    x_2d = x.contiguous().view(-1, cols)
    rows = x_2d.shape[0]
    y_2d = out.view(rows, cols) if out is not None else torch.empty_like(x_2d)
    if rows == 0 or cols == 0:
        return y_2d.view(orig_shape)

    th = _select_threads(cols, threads)
    gx, gy = _grid_2d(rows)
    meta = cached_int32_meta(rows, cols, gx, 0)
    fmeta = cached_float32_meta(float(eps), 0.0)

    if weight is not None and bias is not None:
        if weight.dtype != bias.dtype:
            bias = bias.to(weight.dtype)
        p_dtype = _validate_float_dtype(weight.dtype, "weight")
        kernel = compile_layernorm_kernel(x_dtype, has_weight=True, has_bias=True, param_dtype=p_dtype, threads=th)
        kernel.launch(x_2d, weight.contiguous(), bias.contiguous(), y_2d, meta, fmeta, grid=(gx, gy, 1))
    elif weight is not None:
        p_dtype = _validate_float_dtype(weight.dtype, "weight")
        kernel = compile_layernorm_kernel(x_dtype, has_weight=True, has_bias=False, param_dtype=p_dtype, threads=th)
        kernel.launch(x_2d, weight.contiguous(), y_2d, meta, fmeta, grid=(gx, gy, 1))
    else:
        kernel = compile_layernorm_kernel(x_dtype, has_weight=False, has_bias=False, threads=th)
        kernel.launch(x_2d, y_2d, meta, fmeta, grid=(gx, gy, 1))
    return y_2d.view(orig_shape)


# =============================================================================
# Fused AdaLN & RMS-AdaLN (comfy_kitchen.adaln / comfy_kitchen.rms_adaln)
# =============================================================================


@lru_cache(maxsize=64)
def compile_adaln_kernel(
    dtype: str = "float16",
    *,
    subtract_mean: bool = True,
    mod_dtype: str | None = None,
    threads: int = 256,
) -> MetalDynamicKernel:
    """Compile (and cache) a zero-recompile Metal 3 AdaLN / RMS-AdaLN kernel.

    Computes ``norm(x) * (1 + scale) + shift`` with grouped row broadcast for ``scale`` and ``shift``.
    meta: ``[rows, cols, scale_group, shift_group, grid_x, 0]`` (int32)
    fmeta: ``[eps, 0.0]`` (float32)
    """
    m_dtype = dtype if mod_dtype is None else mod_dtype
    num_warps = threads // 32
    vec_stride = threads * 4

    if subtract_mean:
        @T.prim_func
        def adaln_ln(
            X: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            Scale: T.Tensor((_VIRTUAL_ELEMS,), m_dtype),
            Shift: T.Tensor((_VIRTUAL_ELEMS,), m_dtype),
            Y: T.Tensor((_VIRTUAL_ELEMS,), dtype),
            meta: T.Tensor((6,), "int32"),
            fmeta: T.Tensor((2,), "float32"),
        ):
            with T.Kernel(65535, 65535, threads=threads) as (bx, by):
                tid = T.get_thread_binding()
                lane = tid % 32
                warp_id = tid // 32
                rows = meta[0]
                cols = meta[1]
                s_grp = meta[2]
                sh_grp = meta[3]
                gx = meta[4]
                eps = fmeta[0]
                row = by * gx + bx

                smem_sum = T.alloc_shared((num_warps,), "float32")
                smem_sq = T.alloc_shared((num_warps,), "float32")
                s1 = T.alloc_local((1,), "float32")
                s2 = T.alloc_local((1,), "float32")
                v_reg = T.alloc_local((4,), "float32")
                bases = T.alloc_local((5,), "int32")

                if row < rows:
                    bases[0] = row * cols
                    bases[1] = (row // s_grp) * cols
                    bases[2] = (row // sh_grp) * cols
                    bases[3] = cols // vec_stride
                    bases[4] = bases[3] * vec_stride
                    s1[0] = T.cast(0.0, "float32")
                    s2[0] = T.cast(0.0, "float32")

                    for s in T.serial(bases[3]):
                        c0 = s * vec_stride + tid * 4
                        for j in T.unroll(4):
                            v_reg[j] = T.cast(X[bases[0] + c0 + j], "float32")
                            s1[0] = s1[0] + v_reg[j]
                            s2[0] = s2[0] + v_reg[j] * v_reg[j]

                    rem_steps = (cols - bases[4] + threads - 1) // threads
                    for s in T.serial(rem_steps):
                        col = bases[4] + s * threads + tid
                        if col < cols:
                            v_reg[0] = T.cast(X[bases[0] + col], "float32")
                            s1[0] = s1[0] + v_reg[0]
                            s2[0] = s2[0] + v_reg[0] * v_reg[0]

                    ws1 = T.call_extern("float32", "simd_sum", s1[0])
                    ws2 = T.call_extern("float32", "simd_sum", s2[0])
                    if lane == 0:
                        smem_sum[warp_id] = ws1
                        smem_sq[warp_id] = ws2
                T.sync_threads()

                if row < rows:
                    if warp_id == 0:
                        v1 = T.if_then_else(lane < num_warps, smem_sum[lane], T.cast(0.0, "float32"))
                        v2 = T.if_then_else(lane < num_warps, smem_sq[lane], T.cast(0.0, "float32"))
                        t1 = T.call_extern("float32", "simd_sum", v1)
                        t2 = T.call_extern("float32", "simd_sum", v2)
                        if lane == 0:
                            inv_d = T.cast(1.0, "float32") / T.cast(cols, "float32")
                            mean = t1 * inv_d
                            var = T.max(t2 * inv_d - mean * mean, T.cast(0.0, "float32"))
                            smem_sum[0] = mean
                            smem_sq[0] = T.rsqrt(var + eps)
                T.sync_threads()

                if row < rows:
                    mean = smem_sum[0]
                    rstd = smem_sq[0]
                    for s in T.serial(bases[3]):
                        c0 = s * vec_stride + tid * 4
                        for j in T.unroll(4):
                            v = T.cast(X[bases[0] + c0 + j], "float32")
                            sc = T.cast(Scale[bases[1] + c0 + j], "float32")
                            sh = T.cast(Shift[bases[2] + c0 + j], "float32")
                            Y[bases[0] + c0 + j] = T.cast(
                                (v - mean) * rstd * (T.cast(1.0, "float32") + sc) + sh, dtype
                            )

                    rem_steps = (cols - bases[4] + threads - 1) // threads
                    for s in T.serial(rem_steps):
                        col = bases[4] + s * threads + tid
                        if col < cols:
                            v = T.cast(X[bases[0] + col], "float32")
                            sc = T.cast(Scale[bases[1] + col], "float32")
                            sh = T.cast(Shift[bases[2] + col], "float32")
                            Y[bases[0] + col] = T.cast(
                                (v - mean) * rstd * (T.cast(1.0, "float32") + sc) + sh, dtype
                            )

        return MetalDynamicKernel.from_tilelang_prim_func(
            adaln_ln, block_size=(threads, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
        )

    @T.prim_func
    def adaln_rms(
        X: T.Tensor((_VIRTUAL_ELEMS,), dtype),
        Scale: T.Tensor((_VIRTUAL_ELEMS,), m_dtype),
        Shift: T.Tensor((_VIRTUAL_ELEMS,), m_dtype),
        Y: T.Tensor((_VIRTUAL_ELEMS,), dtype),
        meta: T.Tensor((6,), "int32"),
        fmeta: T.Tensor((2,), "float32"),
    ):
        with T.Kernel(65535, 65535, threads=threads) as (bx, by):
            tid = T.get_thread_binding()
            lane = tid % 32
            warp_id = tid // 32
            rows = meta[0]
            cols = meta[1]
            s_grp = meta[2]
            sh_grp = meta[3]
            gx = meta[4]
            eps = fmeta[0]
            row = by * gx + bx

            smem_sq = T.alloc_shared((num_warps,), "float32")
            s2 = T.alloc_local((1,), "float32")
            v_reg = T.alloc_local((4,), "float32")
            bases = T.alloc_local((5,), "int32")

            if row < rows:
                bases[0] = row * cols
                bases[1] = (row // s_grp) * cols
                bases[2] = (row // sh_grp) * cols
                bases[3] = cols // vec_stride
                bases[4] = bases[3] * vec_stride
                s2[0] = T.cast(0.0, "float32")

                for s in T.serial(bases[3]):
                    c0 = s * vec_stride + tid * 4
                    for j in T.unroll(4):
                        v_reg[j] = T.cast(X[bases[0] + c0 + j], "float32")
                        s2[0] = s2[0] + v_reg[j] * v_reg[j]

                rem_steps = (cols - bases[4] + threads - 1) // threads
                for s in T.serial(rem_steps):
                    col = bases[4] + s * threads + tid
                    if col < cols:
                        v_reg[0] = T.cast(X[bases[0] + col], "float32")
                        s2[0] = s2[0] + v_reg[0] * v_reg[0]

                ws2 = T.call_extern("float32", "simd_sum", s2[0])
                if lane == 0:
                    smem_sq[warp_id] = ws2
            T.sync_threads()

            if row < rows:
                if warp_id == 0:
                    v2 = T.if_then_else(lane < num_warps, smem_sq[lane], T.cast(0.0, "float32"))
                    t2 = T.call_extern("float32", "simd_sum", v2)
                    if lane == 0:
                        smem_sq[0] = T.rsqrt(t2 / T.cast(cols, "float32") + eps)
            T.sync_threads()

            if row < rows:
                rstd = smem_sq[0]
                for s in T.serial(bases[3]):
                    c0 = s * vec_stride + tid * 4
                    for j in T.unroll(4):
                        v = T.cast(X[bases[0] + c0 + j], "float32")
                        sc = T.cast(Scale[bases[1] + c0 + j], "float32")
                        sh = T.cast(Shift[bases[2] + c0 + j], "float32")
                        Y[bases[0] + c0 + j] = T.cast(
                            v * rstd * (T.cast(1.0, "float32") + sc) + sh, dtype
                        )

                rem_steps = (cols - bases[4] + threads - 1) // threads
                for s in T.serial(rem_steps):
                    col = bases[4] + s * threads + tid
                    if col < cols:
                        v = T.cast(X[bases[0] + col], "float32")
                        sc = T.cast(Scale[bases[1] + col], "float32")
                        sh = T.cast(Shift[bases[2] + col], "float32")
                        Y[bases[0] + col] = T.cast(
                            v * rstd * (T.cast(1.0, "float32") + sc) + sh, dtype
                        )

    return MetalDynamicKernel.from_tilelang_prim_func(
        adaln_rms, block_size=(threads, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
    )


def _run_adaln(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
    *,
    subtract_mean: bool,
    threads: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if x.ndim < 1:
        raise ValueError(f"adaln expects at least 1D input, got {tuple(x.shape)}")
    x_dtype = _validate_float_dtype(x.dtype, "x")
    _validate_float_dtype(scale.dtype, "scale")
    _validate_float_dtype(shift.dtype, "shift")

    orig_shape = x.shape
    cols = x.shape[-1]
    rows = x.numel() // cols
    x_flat = x.reshape(rows, cols)
    if not x_flat.is_contiguous():
        x_flat = x_flat.contiguous()

    scale_flat, scale_group = prep_adaln_modulation(scale, x, rows, cols)
    shift_flat, shift_group = prep_adaln_modulation(shift, x, rows, cols)

    mod_torch_dtype = torch.promote_types(scale_flat.dtype, shift_flat.dtype)
    if scale_flat.dtype != mod_torch_dtype:
        scale_flat = scale_flat.to(mod_torch_dtype)
    if shift_flat.dtype != mod_torch_dtype:
        shift_flat = shift_flat.to(mod_torch_dtype)
    mod_dtype = _TORCH_TO_TL_DTYPE[mod_torch_dtype]

    y_flat = out.view(rows, cols) if out is not None else torch.empty_like(x_flat)
    if rows == 0 or cols == 0:
        return y_flat.view(orig_shape)

    th = _select_threads(cols, threads)
    gx, gy = _grid_2d(rows)
    meta = cached_int32_meta(rows, cols, scale_group, shift_group, gx, 0)
    fmeta = cached_float32_meta(float(eps), 0.0)
    kernel = compile_adaln_kernel(x_dtype, subtract_mean=subtract_mean, mod_dtype=mod_dtype, threads=th)
    kernel.launch(x_flat, scale_flat, shift_flat, y_flat, meta, fmeta, grid=(gx, gy, 1))
    return y_flat.view(orig_shape)


def adaln(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    *,
    threads: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Adaptive Layer Normalization: ``layernorm(x) * (1 + scale) + shift``."""
    return _run_adaln(x, scale, shift, eps, subtract_mean=True, threads=threads, out=out)


def rms_adaln(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    *,
    threads: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Adaptive RMS Normalization: ``rmsnorm(x) * (1 + scale) + shift``."""
    return _run_adaln(x, scale, shift, eps, subtract_mean=False, threads=threads, out=out)


# =============================================================================
# Fused RMS-Gated Residual (comfy_kitchen.rms_gated_residual)
# =============================================================================


@lru_cache(maxsize=64)
def compile_rms_gated_residual_kernel(
    dtype: str = "bfloat16",
    *,
    threads: int = 256,
) -> MetalDynamicKernel:
    """Compile (and cache) fused ``residual + gate * rms_norm(activation, norm_weight)``.

    Rounds each intermediate to ``dtype`` to match unfused PyTorch / ``comfy_kitchen`` semantics.
    meta: ``[rows, cols, gate_group, grid_x]`` (int32)
    fmeta: ``[eps, 0.0]`` (float32)
    """
    num_warps = threads // 32
    vec_stride = threads * 4

    @T.prim_func
    def rms_gated_res(
        Act: T.Tensor((_VIRTUAL_ELEMS,), dtype),
        NormW: T.Tensor((_VIRTUAL_ELEMS,), dtype),
        Res: T.Tensor((_VIRTUAL_ELEMS,), dtype),
        Gate: T.Tensor((_VIRTUAL_ELEMS,), dtype),
        Out: T.Tensor((_VIRTUAL_ELEMS,), dtype),
        meta: T.Tensor((4,), "int32"),
        fmeta: T.Tensor((2,), "float32"),
    ):
        with T.Kernel(65535, 65535, threads=threads) as (bx, by):
            tid = T.get_thread_binding()
            lane = tid % 32
            warp_id = tid // 32
            rows = meta[0]
            cols = meta[1]
            g_grp = meta[2]
            gx = meta[3]
            eps = fmeta[0]
            row = by * gx + bx

            smem = T.alloc_shared((num_warps,), "float32")
            s2 = T.alloc_local((1,), "float32")
            v_reg = T.alloc_local((4,), "float32")
            bases = T.alloc_local((4,), "int32")

            if row < rows:
                bases[0] = row * cols
                bases[1] = (row // g_grp) * cols
                bases[2] = cols // vec_stride
                bases[3] = bases[2] * vec_stride
                s2[0] = T.cast(0.0, "float32")

                for s in T.serial(bases[2]):
                    c0 = s * vec_stride + tid * 4
                    for j in T.unroll(4):
                        v_reg[j] = T.cast(Act[bases[0] + c0 + j], "float32")
                        s2[0] = s2[0] + v_reg[j] * v_reg[j]

                rem_steps = (cols - bases[3] + threads - 1) // threads
                for s in T.serial(rem_steps):
                    col = bases[3] + s * threads + tid
                    if col < cols:
                        v_reg[0] = T.cast(Act[bases[0] + col], "float32")
                        s2[0] = s2[0] + v_reg[0] * v_reg[0]

                ws2 = T.call_extern("float32", "simd_sum", s2[0])
                if lane == 0:
                    smem[warp_id] = ws2
            T.sync_threads()

            if row < rows:
                if warp_id == 0:
                    v2 = T.if_then_else(lane < num_warps, smem[lane], T.cast(0.0, "float32"))
                    t2 = T.call_extern("float32", "simd_sum", v2)
                    if lane == 0:
                        smem[0] = T.rsqrt(t2 / T.cast(cols, "float32") + eps)
            T.sync_threads()

            if row < rows:
                rstd = smem[0]
                for s in T.serial(bases[2]):
                    c0 = s * vec_stride + tid * 4
                    for j in T.unroll(4):
                        v = T.cast(Act[bases[0] + c0 + j], "float32")
                        w = T.cast(NormW[c0 + j], "float32")
                        normed = T.cast(v * rstd * w, dtype)
                        gated = T.cast(T.cast(Gate[bases[1] + c0 + j], "float32") * T.cast(normed, "float32"), dtype)
                        Out[bases[0] + c0 + j] = T.cast(
                            T.cast(Res[bases[0] + c0 + j], "float32") + T.cast(gated, "float32"), dtype
                        )

                rem_steps = (cols - bases[3] + threads - 1) // threads
                for s in T.serial(rem_steps):
                    col = bases[3] + s * threads + tid
                    if col < cols:
                        v = T.cast(Act[bases[0] + col], "float32")
                        w = T.cast(NormW[col], "float32")
                        normed = T.cast(v * rstd * w, dtype)
                        gated = T.cast(T.cast(Gate[bases[1] + col], "float32") * T.cast(normed, "float32"), dtype)
                        Out[bases[0] + col] = T.cast(
                            T.cast(Res[bases[0] + col], "float32") + T.cast(gated, "float32"), dtype
                        )

    return MetalDynamicKernel.from_tilelang_prim_func(
        rms_gated_res, block_size=(threads, 1, 1), dtype=dtype, metal4=False, pass_configs=_PASS_CONFIGS
    )


def rms_gated_residual(
    activation: torch.Tensor,
    norm_weight: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1e-5,
    *,
    threads: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute fused ``residual + gate * rms_norm(activation, norm_weight)`` on MPS."""
    if activation.ndim < 1:
        raise ValueError(f"rms_gated_residual expects at least 1D input, got {tuple(activation.shape)}")
    if residual.shape != activation.shape:
        raise ValueError(f"residual shape {tuple(residual.shape)} must match activation {tuple(activation.shape)}")
    cols = activation.shape[-1]
    if norm_weight.shape != (cols,):
        raise ValueError(f"norm_weight shape {tuple(norm_weight.shape)} must match last dim ({cols},)")

    dtype_name = _validate_float_dtype(activation.dtype, "activation")
    orig_shape = activation.shape
    rows = activation.numel() // cols

    act_flat = activation.reshape(rows, cols).contiguous()
    res_flat = residual.to(activation.dtype).reshape(rows, cols).contiguous()
    w_flat = norm_weight.to(activation.dtype).contiguous()
    gate_flat, gate_group = prep_adaln_modulation(gate.to(activation.dtype), activation, rows, cols)
    out_flat = out.view(rows, cols) if out is not None else torch.empty_like(act_flat)

    if rows == 0 or cols == 0:
        return out_flat.view(orig_shape)

    th = _select_threads(cols, threads)
    gx, gy = _grid_2d(rows)
    meta = cached_int32_meta(rows, cols, gate_group, gx)
    fmeta = cached_float32_meta(float(eps), 0.0)
    kernel = compile_rms_gated_residual_kernel(dtype_name, threads=th)
    kernel.launch(act_flat, w_flat, res_flat, gate_flat, out_flat, meta, fmeta, grid=(gx, gy, 1))
    return out_flat.view(orig_shape)


__all__ = [
    "compile_rmsnorm_kernel",
    "build_rmsnorm_kernel",
    "rmsnorm",
    "compile_layernorm_kernel",
    "layernorm",
    "compile_adaln_kernel",
    "adaln",
    "rms_adaln",
    "compile_rms_gated_residual_kernel",
    "rms_gated_residual",
]
