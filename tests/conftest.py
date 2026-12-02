"""Pytest fixtures and TileLang cache bootstrap."""

from __future__ import annotations

import pytest
import torch

import hari  # noqa: F401  # sets repo-local TILELANG_CACHE_DIR


@pytest.fixture(scope="session")
def mps_device() -> torch.device:
    if not torch.backends.mps.is_available():
        pytest.skip("PyTorch MPS device is not available")
    return torch.device("mps")
