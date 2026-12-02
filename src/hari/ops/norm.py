"""Normalization operators for Apple Metal (RMSNorm, extensible to LayerNorm / QKNorm)."""

# NOTE: Do NOT add `from __future__ import annotations` in TileLang kernel modules.

from functools import lru_cache

import torch
import tilelang
import tilelang.language as T

from hari.runtime import metal_target, wrap_metal_kernel

_TORCH_TO_TL_DTYPE = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


def _reduction_strides(threads: int) -> tuple[int, ...]:
    strides = []
    s = threads // 2
    while s > 0:
        strides.append(s)
        s //= 2
    return tuple(strides)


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
    """Compile (and cache) a row-wise RMSNorm kernel: ``Y = X * rsqrt(mean(X^2) + eps) * W``."""
    if threads <= 0 or (threads & (threads - 1)) != 0:
        raise ValueError(f"threads must be a power of 2, got {threads}")
    target = metal_target(metal4)
    strides = _reduction_strides(threads)

    @tilelang.jit(target=target)
    def _rmsnorm(
        M: int,
        N: int,
        EPS: float,
        THREADS: int,
        DTYPE: str,
        ACCUM: str,
    ):
        num_steps = T.ceildiv(N, THREADS)

        @T.prim_func
        def rmsnorm(
            X: T.Tensor((M, N), DTYPE),
            W: T.Tensor((N,), DTYPE),
            Y: T.Tensor((M, N), DTYPE),
        ):
            with T.Kernel(M, threads=THREADS) as bx:
                tid = T.get_thread_binding()
                smem = T.alloc_shared((THREADS,), ACCUM)
                acc = T.alloc_local((1,), ACCUM)
                acc[0] = T.cast(0.0, ACCUM)

                for s in T.serial(num_steps):
                    col = s * THREADS + tid
                    if col < N:
                        v = T.cast(X[bx, col], ACCUM)
                        acc[0] = acc[0] + v * v

                smem[tid] = acc[0]
                T.sync_threads()

                for stride in strides:
                    if tid < stride:
                        smem[tid] = smem[tid] + smem[tid + stride]
                    T.sync_threads()

                rstd = T.rsqrt(smem[0] / T.cast(N, ACCUM) + T.cast(EPS, ACCUM))

                for s in T.serial(num_steps):
                    col = s * THREADS + tid
                    if col < N:
                        v = T.cast(X[bx, col], ACCUM)
                        w = T.cast(W[col], ACCUM)
                        Y[bx, col] = T.cast(v * rstd * w, DTYPE)

        return rmsnorm

    return wrap_metal_kernel(_rmsnorm(rows, cols, eps, threads, dtype, accum_dtype))


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    threads: int = 256,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply fused RMSNorm over the last dimension of ``x`` on MPS."""
    if x.ndim < 1:
        raise ValueError(f"rmsnorm expects at least 1D input, got {tuple(x.shape)}")
    cols = x.shape[-1]
    if weight.shape != (cols,):
        raise ValueError(f"weight shape {tuple(weight.shape)} must match last dim ({cols},)")
    if x.dtype != weight.dtype or x.dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported or mismatched dtypes: x={x.dtype}, weight={weight.dtype}")

    orig_shape = x.shape
    x_2d = x.contiguous().view(-1, cols)
    w_c = weight.contiguous()
    rows = x_2d.shape[0]
    y_2d = out.view(rows, cols) if out is not None else torch.empty_like(x_2d)

    kernel = build_rmsnorm_kernel(
        rows,
        cols,
        eps=eps,
        threads=threads,
        dtype=_TORCH_TO_TL_DTYPE[x.dtype],
    )
    kernel(x_2d, w_c, y_2d)
    return y_2d.view(orig_shape)


__all__ = ["rmsnorm", "build_rmsnorm_kernel"]
