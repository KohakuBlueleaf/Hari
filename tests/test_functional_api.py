"""Tests for Hari's top-level PyTorch-style functional operator APIs."""

from __future__ import annotations

import torch
import torch.nn.functional as F

import hari
from hari.bench import verify_close


def test_functional_vector_add(mps_device: torch.device) -> None:
    a = torch.randn(64, 128, device=mps_device, dtype=torch.float32)
    b = torch.randn(64, 128, device=mps_device, dtype=torch.float32)
    out = hari.vector_add(a, b)
    assert out.shape == a.shape
    assert verify_close(out, a + b, rtol=1e-5, atol=1e-5).passed


def test_functional_silu_mul(mps_device: torch.device) -> None:
    gate = torch.randn(32, 256, device=mps_device, dtype=torch.float16)
    up = torch.randn(32, 256, device=mps_device, dtype=torch.float16)
    out = hari.silu_mul(gate, up)
    ref = F.silu(gate.float()) * up.float()
    assert out.shape == gate.shape
    assert verify_close(out, ref.half(), rtol=5e-3, atol=5e-3).passed


def test_functional_rmsnorm_3d(mps_device: torch.device) -> None:
    x = torch.randn(4, 32, 512, device=mps_device, dtype=torch.float16)
    w = torch.randn(512, device=mps_device, dtype=torch.float16)
    out = hari.rmsnorm(x, w, eps=1e-6)
    xf = x.float()
    ref = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).half()
    assert out.shape == x.shape
    assert verify_close(out, ref, rtol=5e-3, atol=5e-3).passed


def test_functional_softmax_3d(mps_device: torch.device) -> None:
    x = torch.randn(4, 16, 256, device=mps_device, dtype=torch.float16)
    out = hari.softmax(x)
    ref = F.softmax(x.float(), dim=-1).half()
    assert out.shape == x.shape
    assert verify_close(out, ref, rtol=5e-3, atol=5e-3).passed


def test_functional_gemm(mps_device: torch.device) -> None:
    a = torch.randn(256, 256, device=mps_device, dtype=torch.float16) * 0.1
    b = torch.randn(256, 256, device=mps_device, dtype=torch.float16) * 0.1
    out = hari.gemm(a, b)
    ref = torch.matmul(a, b)
    assert out.shape == (256, 256)
    assert verify_close(out, ref, rtol=2e-2, atol=2e-2).passed
