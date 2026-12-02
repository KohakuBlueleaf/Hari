"""Correctness tests for row-wise reduction TileLang Metal kernels (RMSNorm & Softmax)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from hari.bench import verify_close
from hari.ops import build_rmsnorm_kernel, build_softmax_kernel


@pytest.mark.parametrize("rows,cols", [(64, 512), (256, 2048), (128, 4096)])
@pytest.mark.parametrize("dtype_name,torch_dtype", [("float32", torch.float32), ("float16", torch.float16)])
def test_rmsnorm(mps_device, rows: int, cols: int, dtype_name: str, torch_dtype: torch.dtype):
    eps = 1e-6
    kernel = build_rmsnorm_kernel(rows, cols, eps=eps, dtype=dtype_name)
    x = torch.randn(rows, cols, device=mps_device, dtype=torch_dtype)
    w = torch.randn(cols, device=mps_device, dtype=torch_dtype)
    out = torch.empty_like(x)

    kernel(x, w, out)
    torch.mps.synchronize()

    xf = x.float()
    ref = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(torch_dtype)
    tol = 1e-4 if torch_dtype == torch.float32 else 5e-3
    res = verify_close(out, ref, rtol=tol, atol=tol)
    assert res.passed, f"rmsnorm mismatch: {res}"


@pytest.mark.parametrize("rows,cols", [(64, 512), (256, 2048), (128, 4096)])
@pytest.mark.parametrize("dtype_name,torch_dtype", [("float32", torch.float32), ("float16", torch.float16)])
def test_softmax(mps_device, rows: int, cols: int, dtype_name: str, torch_dtype: torch.dtype):
    kernel = build_softmax_kernel(rows, cols, dtype=dtype_name)
    x = torch.randn(rows, cols, device=mps_device, dtype=torch_dtype)
    out = torch.empty_like(x)

    kernel(x, out)
    torch.mps.synchronize()

    ref = F.softmax(x.float(), dim=-1).to(torch_dtype)
    tol = 1e-4 if torch_dtype == torch.float32 else 5e-3
    res = verify_close(out, ref, rtol=tol, atol=tol)
    assert res.passed, f"softmax mismatch: {res}"
