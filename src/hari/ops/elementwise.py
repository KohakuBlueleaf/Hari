"""Memory-bandwidth-bound elementwise operators for Apple Metal."""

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


@lru_cache(maxsize=128)
def build_vector_add_kernel(
    n: int,
    *,
    block_n: int = 1024,
    threads: int = 256,
    dtype: str = "float32",
    metal4: bool | None = None,
):
    """Compile (and cache) a tiled 1D vector addition kernel: ``C[i] = A[i] + B[i]``."""
    target = metal_target(metal4)

    @tilelang.jit(target=target)
    def _vec_add(
        N: int,
        BLK: int,
        THREADS: int,
        DTYPE: str,
    ):
        @T.prim_func
        def vector_add(
            A: T.Tensor((N,), DTYPE),
            B: T.Tensor((N,), DTYPE),
            C: T.Tensor((N,), DTYPE),
        ):
            with T.Kernel(T.ceildiv(N, BLK), threads=THREADS) as bx:
                for i in T.Parallel(BLK):
                    idx = bx * BLK + i
                    if idx < N:
                        C[idx] = A[idx] + B[idx]

        return vector_add

    return wrap_metal_kernel(_vec_add(n, block_n, threads, dtype))


def vector_add(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    block_n: int = 1024,
    threads: int = 256,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute elementwise ``a + b`` on MPS."""
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: a={tuple(a.shape)} vs b={tuple(b.shape)}")
    if a.dtype != b.dtype or a.dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported or mismatched dtypes: a={a.dtype}, b={b.dtype}")

    orig_shape = a.shape
    a_1d = a.contiguous().view(-1)
    b_1d = b.contiguous().view(-1)
    c_1d = out.view(-1) if out is not None else torch.empty_like(a_1d)

    kernel = build_vector_add_kernel(
        a_1d.numel(),
        block_n=block_n,
        threads=threads,
        dtype=_TORCH_TO_TL_DTYPE[a.dtype],
    )
    kernel(a_1d, b_1d, c_1d)
    return c_1d.view(orig_shape)


__all__ = ["vector_add", "build_vector_add_kernel"]
