"""Correctness tests for TileLang Metal GEMM kernels (Metal 4 cooperative tensor & Metal 3 simdgroup)."""

from __future__ import annotations

import pytest
import torch

from hari.runtime import get_system_info
from hari.bench import verify_close
from hari.ops import build_gemm_kernel


@pytest.mark.parametrize("M,N,K", [(256, 256, 256), (512, 512, 512), (1024, 1024, 1024)])
def test_gemm_metal3_simdgroup_fp16(mps_device, M: int, N: int, K: int):
    kernel = build_gemm_kernel(
        M,
        N,
        K,
        block_M=64,
        block_N=64,
        block_K=32,
        threads=128,
        dtype="float16",
        accum_dtype="float32",
        metal4=False,
        use_shared=True,
    )
    a = torch.randn(M, K, device=mps_device, dtype=torch.float16) * 0.1
    b = torch.randn(K, N, device=mps_device, dtype=torch.float16) * 0.1
    c = torch.empty(M, N, device=mps_device, dtype=torch.float16)

    kernel(a, b, c)
    torch.mps.synchronize()

    ref = (a.float() @ b.float()).half()
    res = verify_close(c, ref, rtol=1e-2, atol=1e-2)
    assert res.passed, f"gemm metal3-simdgroup mismatch: {res}"
    assert "simdgroup_multiply_accumulate" in kernel.get_kernel_source()


@pytest.mark.parametrize("M,N,K", [(256, 256, 256), (512, 512, 512), (1024, 1024, 1024)])
@pytest.mark.parametrize("block_M,block_N,threads", [(64, 64, 128), (64, 128, 128), (128, 128, 128)])
def test_gemm_metal4_cooperative_tensor_fp16(
    mps_device, M: int, N: int, K: int, block_M: int, block_N: int, threads: int
):
    if not get_system_info().metal4_available:
        pytest.skip("Metal 4 is not available on this machine")

    kernel = build_gemm_kernel(
        M,
        N,
        K,
        block_M=block_M,
        block_N=block_N,
        threads=threads,
        dtype="float16",
        metal4=True,
        use_shared=False,
    )
    a = torch.randn(M, K, device=mps_device, dtype=torch.float16) * 0.1
    b = torch.randn(K, N, device=mps_device, dtype=torch.float16) * 0.1
    c = torch.empty(M, N, device=mps_device, dtype=torch.float16)

    kernel(a, b, c)
    torch.mps.synchronize()

    ref = (a.float() @ b.float()).half()
    res = verify_close(c, ref, rtol=1e-2, atol=1e-2)
    assert res.passed, f"gemm metal4-gg mismatch: {res}"
    assert "mpp::tensor_ops::matmul2d" in kernel.get_kernel_source()
