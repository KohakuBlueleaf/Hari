"""Row-wise reduction operators for Apple Metal (Softmax, extensible to TopK / ArgMax)."""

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
def build_softmax_kernel(
    rows: int,
    cols: int,
    *,
    threads: int = 256,
    dtype: str = "float16",
    accum_dtype: str = "float32",
    metal4: bool | None = None,
):
    """Compile (and cache) a numerically stable row-wise Softmax kernel."""
    if threads <= 0 or (threads & (threads - 1)) != 0:
        raise ValueError(f"threads must be a power of 2, got {threads}")
    target = metal_target(metal4)
    strides = _reduction_strides(threads)

    @tilelang.jit(target=target)
    def _softmax(
        M: int,
        N: int,
        THREADS: int,
        DTYPE: str,
        ACCUM: str,
    ):
        num_steps = T.ceildiv(N, THREADS)

        @T.prim_func
        def softmax(
            X: T.Tensor((M, N), DTYPE),
            Y: T.Tensor((M, N), DTYPE),
        ):
            with T.Kernel(M, threads=THREADS) as bx:
                tid = T.get_thread_binding()
                smem = T.alloc_shared((THREADS,), ACCUM)
                local_max = T.alloc_local((1,), ACCUM)
                local_sum = T.alloc_local((1,), ACCUM)

                # Pass 1: row max
                local_max[0] = T.cast(-1e30, ACCUM)
                for s in T.serial(num_steps):
                    col = s * THREADS + tid
                    if col < N:
                        v = T.cast(X[bx, col], ACCUM)
                        local_max[0] = T.max(local_max[0], v)

                smem[tid] = local_max[0]
                T.sync_threads()

                for stride in strides:
                    if tid < stride:
                        smem[tid] = T.max(smem[tid], smem[tid + stride])
                    T.sync_threads()

                row_max = smem[0]
                T.sync_threads()

                # Pass 2: sum(exp(x - row_max))
                local_sum[0] = T.cast(0.0, ACCUM)
                for s in T.serial(num_steps):
                    col = s * THREADS + tid
                    if col < N:
                        v = T.cast(X[bx, col], ACCUM)
                        local_sum[0] = local_sum[0] + T.exp(v - row_max)

                smem[tid] = local_sum[0]
                T.sync_threads()

                for stride in strides:
                    if tid < stride:
                        smem[tid] = smem[tid] + smem[tid + stride]
                    T.sync_threads()

                inv_sum = T.cast(1.0, ACCUM) / smem[0]

                # Pass 3: normalize and store
                for s in T.serial(num_steps):
                    col = s * THREADS + tid
                    if col < N:
                        v = T.cast(X[bx, col], ACCUM)
                        Y[bx, col] = T.cast(T.exp(v - row_max) * inv_sum, DTYPE)

        return softmax

    return wrap_metal_kernel(_softmax(rows, cols, threads, dtype, accum_dtype))


def softmax(
    x: torch.Tensor,
    *,
    threads: int = 256,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute numerically stable Softmax along the last dimension of ``x`` on MPS."""
    if x.ndim < 1:
        raise ValueError(f"softmax expects at least 1D input, got {tuple(x.shape)}")
    if x.dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported dtype: {x.dtype}")

    orig_shape = x.shape
    cols = x.shape[-1]
    x_2d = x.contiguous().view(-1, cols)
    rows = x_2d.shape[0]
    y_2d = out.view(rows, cols) if out is not None else torch.empty_like(x_2d)

    kernel = build_softmax_kernel(
        rows,
        cols,
        threads=threads,
        dtype=_TORCH_TO_TL_DTYPE[x.dtype],
    )
    kernel(x_2d, y_2d)
    return y_2d.view(orig_shape)


__all__ = ["softmax", "build_softmax_kernel"]
