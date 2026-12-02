"""Correctness tests for elementwise TileLang Metal kernels."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from hari.bench import verify_close
from hari.ops import build_silu_mul_kernel, build_vector_add_kernel


@pytest.mark.parametrize("n", [1024, 10000, 1 << 18])
@pytest.mark.parametrize("dtype_name,torch_dtype", [("float32", torch.float32), ("float16", torch.float16)])
def test_vector_add(mps_device, n: int, dtype_name: str, torch_dtype: torch.dtype):
    kernel = build_vector_add_kernel(n, dtype=dtype_name)
    a = torch.randn(n, device=mps_device, dtype=torch_dtype)
    b = torch.randn(n, device=mps_device, dtype=torch_dtype)
    out = torch.empty_like(a)

    kernel(a, b, out)
    torch.mps.synchronize()

    ref = a + b
    tol = 1e-5 if torch_dtype == torch.float32 else 1e-3
    res = verify_close(out, ref, rtol=tol, atol=tol)
    assert res.passed, f"vector_add mismatch: {res}"
    assert "kernel void" in kernel.get_kernel_source() or "[[kernel" in kernel.get_kernel_source()


@pytest.mark.parametrize("n", [4096, 1 << 18])
@pytest.mark.parametrize("dtype_name,torch_dtype", [("float32", torch.float32), ("float16", torch.float16)])
def test_silu_mul(mps_device, n: int, dtype_name: str, torch_dtype: torch.dtype):
    kernel = build_silu_mul_kernel(n, dtype=dtype_name)
    gate = torch.randn(n, device=mps_device, dtype=torch_dtype)
    up = torch.randn(n, device=mps_device, dtype=torch_dtype)
    out = torch.empty_like(gate)

    kernel(gate, up, out)
    torch.mps.synchronize()

    ref = (F.silu(gate.float()) * up.float()).to(torch_dtype)
    tol = 1e-4 if torch_dtype == torch.float32 else 5e-3
    res = verify_close(out, ref, rtol=tol, atol=tol)
    assert res.passed, f"silu_mul mismatch: {res}"
