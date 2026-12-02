"""Tiled GEMM operators for Apple Metal 4 (cooperative tensor) & Metal 3 (simdgroup)."""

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
def build_gemm_kernel(
    M: int,
    N: int,
    K: int,
    *,
    block_M: int = 64,
    block_N: int = 64,
    block_K: int = 32,
    threads: int = 128,
    dtype: str = "float16",
    accum_dtype: str = "float32",
    metal4: bool | None = None,
    use_shared: bool | None = None,
):
    """Compile (and cache) a tiled matrix multiplication kernel: ``C = A @ B``.

    - **Metal 4 cooperative tensor GG** (default when ``metal4=True`` / auto,
      ``use_shared=False``): Emits Apple Metal 4 ``mpp::tensor_ops::matmul2d``
      directly from global memory with FP32 register accumulation.
    - **Metal 3 ``simdgroup_matrix`` SS** (``metal4=False``, ``use_shared=True``):
      Stages ``A_shared`` / ``B_shared`` tiles in threadgroup memory and runs
      8x8 ``simdgroup_multiply_accumulate``.
    """
    target = metal_target(metal4)
    if use_shared is None:
        use_shared = metal4 is False

    if not use_shared:

        @tilelang.jit(target=target)
        def _gemm_gg(
            m: int,
            n: int,
            k: int,
            bm: int,
            bn: int,
            num_threads: int,
            in_dtype: str,
        ):
            @T.prim_func
            def gemm_gg(
                A: T.Tensor((m, k), in_dtype),
                B: T.Tensor((k, n), in_dtype),
                C: T.Tensor((m, n), in_dtype),
            ):
                with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm), threads=num_threads) as (bx, by):
                    T.gemm(
                        A[by * bm : by * bm + bm, 0:k],
                        B[0:k, bx * bn : bx * bn + bn],
                        C[by * bm : by * bm + bm, bx * bn : bx * bn + bn],
                        clear_accum=True,
                    )

            return gemm_gg

        return wrap_metal_kernel(_gemm_gg(M, N, K, block_M, block_N, threads, dtype))

    @tilelang.jit(target=target)
    def _gemm_m3_ss(
        m: int,
        n: int,
        k: int,
        bm: int,
        bn: int,
        bk: int,
        num_threads: int,
        in_dtype: str,
        acc_dtype: str,
    ):
        @T.prim_func
        def gemm_m3_ss(
            A: T.Tensor((m, k), in_dtype),
            B: T.Tensor((k, n), in_dtype),
            C: T.Tensor((m, n), in_dtype),
        ):
            with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm), threads=num_threads) as (bx, by):
                A_shared = T.alloc_shared((bm, bk), in_dtype)
                B_shared = T.alloc_shared((bk, bn), in_dtype)
                C_local = T.alloc_fragment((bm, bn), acc_dtype)
                C_shared = T.alloc_shared((bm, bn), acc_dtype)

                T.clear(C_local)
                for ko in T.serial(T.ceildiv(k, bk)):
                    T.copy(A[by * bm, ko * bk], A_shared)
                    T.copy(B[ko * bk, bx * bn], B_shared)
                    T.gemm(A_shared, B_shared, C_local)

                T.copy(C_local, C_shared)
                T.copy(C_shared, C[by * bm, bx * bn])

        return gemm_m3_ss

    return wrap_metal_kernel(_gemm_m3_ss(M, N, K, block_M, block_N, block_K, threads, dtype, accum_dtype))


def gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 32,
    threads: int = 128,
    metal4: bool | None = None,
    use_shared: bool | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``C = A @ B`` on MPS using Hari's cached Metal 4 / Metal 3 GEMM kernel."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"gemm expects 2D tensors, got {tuple(a.shape)} and {tuple(b.shape)}")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"Inner dimensions mismatch: {tuple(a.shape)} @ {tuple(b.shape)}")
    if a.dtype != b.dtype:
        raise ValueError(f"Dtype mismatch: {a.dtype} vs {b.dtype}")
    if a.dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported dtype: {a.dtype}")

    a_c = a.contiguous()
    b_c = b.contiguous()
    M, K = a_c.shape
    _, N = b_c.shape
    c = out if out is not None else torch.empty((M, N), device=a_c.device, dtype=a_c.dtype)

    kernel = build_gemm_kernel(
        M,
        N,
        K,
        block_M=block_m,
        block_N=block_n,
        block_K=block_k,
        threads=threads,
        dtype=_TORCH_TO_TL_DTYPE[a_c.dtype],
        metal4=metal4,
        use_shared=use_shared,
    )
    kernel(a_c, b_c, c)
    return c


__all__ = ["gemm", "build_gemm_kernel"]
