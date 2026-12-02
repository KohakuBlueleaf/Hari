"""Fused activation operators for Apple Metal (SwiGLU / SiLU*Up, extensible to GeGLU / RoPE)."""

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
def build_silu_mul_kernel(
    n: int,
    *,
    block_n: int = 1024,
    threads: int = 256,
    dtype: str = "float16",
    metal4: bool | None = None,
):
    """Compile (and cache) a fused SwiGLU elementwise kernel: ``Out = silu(Gate) * Up``."""
    target = metal_target(metal4)

    @tilelang.jit(target=target)
    def _silu_mul(
        N: int,
        BLK: int,
        THREADS: int,
        DTYPE: str,
    ):
        @T.prim_func
        def silu_mul(
            Gate: T.Tensor((N,), DTYPE),
            Up: T.Tensor((N,), DTYPE),
            Out: T.Tensor((N,), DTYPE),
        ):
            with T.Kernel(T.ceildiv(N, BLK), threads=THREADS) as bx:
                for i in T.Parallel(BLK):
                    idx = bx * BLK + i
                    if idx < N:
                        g = T.cast(Gate[idx], "float32")
                        u = T.cast(Up[idx], "float32")
                        s = g / (1.0 + T.exp(-g))
                        Out[idx] = T.cast(s * u, DTYPE)

        return silu_mul

    return wrap_metal_kernel(_silu_mul(n, block_n, threads, dtype))


def silu_mul(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    block_n: int = 1024,
    threads: int = 256,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute fused ``silu(gate) * up`` (SwiGLU) on MPS."""
    if gate.shape != up.shape:
        raise ValueError(f"Shape mismatch: gate={tuple(gate.shape)} vs up={tuple(up.shape)}")
    if gate.dtype != up.dtype or gate.dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported or mismatched dtypes: gate={gate.dtype}, up={up.dtype}")

    orig_shape = gate.shape
    g_1d = gate.contiguous().view(-1)
    u_1d = up.contiguous().view(-1)
    y_1d = out.view(-1) if out is not None else torch.empty_like(g_1d)

    kernel = build_silu_mul_kernel(
        g_1d.numel(),
        block_n=block_n,
        threads=threads,
        dtype=_TORCH_TO_TL_DTYPE[gate.dtype],
    )
    kernel(g_1d, u_1d, y_1d)
    return y_1d.view(orig_shape)


__all__ = ["silu_mul", "build_silu_mul_kernel"]
