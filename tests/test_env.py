"""Environment sanity checks for TileLang on Apple Silicon / M5 Max."""

from __future__ import annotations

from hari.runtime import get_system_info


def test_metal_backend_detected():
    info = get_system_info()
    assert info.arch == "arm64"
    assert info.metal_available is True
    assert "metal" in info.auto_target


def test_mps_available(mps_device):
    assert mps_device.type == "mps"
