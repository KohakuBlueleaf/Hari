"""Apple Silicon hardware, macOS, PyTorch MPS, and Metal target detection."""

from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass
from typing import Any

import torch
import tilelang
from tilelang.backend.target import determine_target
from tilelang.metal.target import check_metal4_availability, check_metal_availability


@dataclass(frozen=True)
class SystemInfo:
    chip: str
    macos_version: str
    arch: str
    python_version: str
    torch_version: str
    tilelang_version: str
    mps_available: bool
    metal_available: bool
    metal4_available: bool
    auto_target: str


def _sysctl(key: str) -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return "unknown"


def get_system_info() -> SystemInfo:
    mac_ver, _, arch = platform.mac_ver()
    return SystemInfo(
        chip=_sysctl("machdep.cpu.brand_string"),
        macos_version=mac_ver or platform.platform(),
        arch=arch or platform.machine(),
        python_version=platform.python_version(),
        torch_version=torch.__version__,
        tilelang_version=tilelang.__version__,
        mps_available=torch.backends.mps.is_available(),
        metal_available=check_metal_availability(),
        metal4_available=check_metal4_availability(),
        auto_target=str(determine_target("auto")),
    )


def has_metal4_support() -> bool:
    return bool(check_metal4_availability())


def metal_target(metal4: bool | None = None) -> str | dict[str, Any]:
    """Return a TileLang Metal target specification.

    - ``metal4=None``: auto-detect (enables Metal 4 on Apple M5+ / macOS 26+).
    - ``metal4=True``: explicitly request Metal 4 cooperative tensors.
    - ``metal4=False``: force legacy Metal 3 ``simdgroup_matrix`` path.
    """
    if metal4 is None:
        return "metal"
    keys = ["metal", "gpu", "metal4"] if metal4 else ["metal", "gpu"]
    return {"kind": "metal", "keys": keys}


def require_mps() -> torch.device:
    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "PyTorch MPS is not available in this process. "
            "Ensure you are running on Apple Silicon macOS with GPU access."
        )
    return torch.device("mps")


__all__ = [
    "SystemInfo",
    "get_system_info",
    "has_metal4_support",
    "metal_target",
    "require_mps",
]
