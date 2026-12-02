"""Metal / Metal 4 kernel compilation, patching, and dynamic-grid dispatch runtime."""

from __future__ import annotations

import re
from typing import Any

import torch
import tilelang

from .device import metal_target

_BUFFER_BINDING_RE = re.compile(r"\b(\w+)\s*\[\[\s*buffer\((\d+)\)\s*\]\]")


class MetalKernelRunner:
    """Thin wrapper around a static-grid TileLang Metal ``JITKernel``.

    Works around a TileLang 0.1.16 ``MetalKernelAdapter`` issue where TVM's
    ``SplitHostDevice`` can reorder ``[[ buffer(i) ]]`` arguments relative to
    the Python ``@T.prim_func`` parameter order. This wrapper inspects the
    generated MSL signature once at init and permutes positional arguments so
    callers always use the declared Python parameter order.
    """

    def __init__(self, kernel: Any) -> None:
        self.kernel = kernel
        self.adapter = kernel.adapter
        self.block_info = list(kernel.adapter.block_info)
        self.grid_info = list(kernel.adapter.grid_info)

        py_names = [p.name.removesuffix("_handle") for p in kernel.prim_func.params]
        msl = kernel.get_kernel_source(kernel_only=True)
        bindings = sorted(
            ((int(idx), name) for name, idx in _BUFFER_BINDING_RE.findall(msl)),
            key=lambda item: item[0],
        )
        msl_names = [name for _, name in bindings]

        self.python_params = py_names
        self.msl_params = msl_names
        if len(msl_names) == len(py_names) and set(msl_names) == set(py_names):
            self._perm: tuple[int, ...] = tuple(py_names.index(name) for name in msl_names)
        else:
            self._perm = tuple(range(len(py_names)))
        self.reordered = self._perm != tuple(range(len(self._perm)))

    def __call__(self, *args: torch.Tensor):
        if self.reordered:
            return self.kernel(*(args[i] for i in self._perm))
        return self.kernel(*args)

    def get_kernel_source(self, kernel_only: bool = True) -> str:
        return self.kernel.get_kernel_source(kernel_only=kernel_only)


class MetalDynamicKernel(MetalKernelRunner):
    """Metal kernel runner supporting dynamic runtime grid dispatch without recompiling.

    Compiles the MSL shader once via ``torch.mps.compile_shader`` and allows callers
    to supply ``grid=(gx, gy, gz)`` per invocation so changing batch/head/sequence
    dimensions triggers zero shader recompilations.
    """

    def __init__(self, kernel: Any) -> None:
        super().__init__(kernel)
        self._msl_full = kernel.get_kernel_source(kernel_only=False)
        self._shader_lib = torch.mps.compile_shader(self._msl_full)
        self._shader_fn = getattr(self._shader_lib, kernel.adapter.kernel_name)

    @classmethod
    def from_tilelang_prim_func(
        cls,
        prim_func: Any,
        *,
        block_size: tuple[int, int, int],
        dtype: str = "float16",
        extra_macros: str = "",
        metal4: bool = True,
    ) -> MetalDynamicKernel:
        """Lower a TileLang ``PrimFunc`` directly to MSL, apply Metal 4 patches, and compile once.

        Avoids double-compilation via ``MetalKernelAdapter`` and patches TileLang 0.1.16's
        BF16 ``get_{left,right}_input_cooperative_tensor<half, half, float>()`` codegen bug.
        """
        artifact = tilelang.lower(prim_func, target=metal_target(metal4))
        msl = artifact.kernel_source

        if dtype == "bfloat16":
            msl = msl.replace(
                "get_left_input_cooperative_tensor<half, half, float>()",
                "get_left_input_cooperative_tensor<bfloat, bfloat, float>()",
            ).replace(
                "get_right_input_cooperative_tensor<half, half, float>()",
                "get_right_input_cooperative_tensor<bfloat, bfloat, float>()",
            )

        if extra_macros:
            msl = msl.replace("using namespace metal;\n", "using namespace metal;\n" + extra_macros, 1)

        obj = cls.__new__(cls)
        obj.kernel = None
        obj.adapter = None
        obj.block_info = list(block_size)
        obj.grid_info = [1, 1, 1]

        py_names = [p.name.removesuffix("_handle") for p in prim_func.params]
        bindings = sorted(
            ((int(idx), name) for name, idx in _BUFFER_BINDING_RE.findall(msl)),
            key=lambda item: item[0],
        )
        msl_names = [name for _, name in bindings]
        obj.python_params = py_names
        obj.msl_params = msl_names
        if len(msl_names) == len(py_names) and set(msl_names) == set(py_names):
            obj._perm = tuple(py_names.index(name) for name in msl_names)
        else:
            obj._perm = tuple(range(len(py_names)))
        obj.reordered = obj._perm != tuple(range(len(obj._perm)))

        kernel_name = str(prim_func.attrs["global_symbol"]) + "_kernel"
        obj._msl_full = msl
        obj._shader_lib = torch.mps.compile_shader(msl)
        obj._shader_fn = getattr(obj._shader_lib, kernel_name)
        return obj

    @classmethod
    def from_msl(
        cls,
        msl: str,
        *,
        kernel_name: str,
        block_size: tuple[int, int, int],
    ) -> MetalDynamicKernel:
        """Compile a raw Metal / Metal 4 MSL kernel into a dynamic-grid runner."""
        obj = cls.__new__(cls)
        obj.kernel = None
        obj.adapter = None
        obj.block_info = list(block_size)
        obj.grid_info = [1, 1, 1]
        obj.python_params = []
        obj.msl_params = []
        obj._perm = ()
        obj.reordered = False
        obj._msl_full = msl
        obj._shader_lib = torch.mps.compile_shader(msl)
        obj._shader_fn = getattr(obj._shader_lib, kernel_name)
        return obj

    def get_kernel_source(self, kernel_only: bool = True) -> str:
        if kernel_only:
            idx = self._msl_full.find("[[kernel")
            if idx < 0:
                idx = self._msl_full.find("kernel void ")
            if idx >= 0:
                return self._msl_full[idx:]
        return self._msl_full

    def launch(self, *args: torch.Tensor, grid: tuple[int, int, int]) -> None:
        gx, gy, gz = grid
        bx, by, bz = self.block_info
        ordered = tuple(args[i] for i in self._perm) if self.reordered else args
        self._shader_fn(
            *ordered,
            threads=[gx * bx, gy * by, gz * bz],
            group_size=[bx, by, bz],
        )


def wrap_metal_kernel(kernel: Any) -> MetalKernelRunner:
    return MetalKernelRunner(kernel)


def wrap_metal_dynamic_kernel(kernel: Any) -> MetalDynamicKernel:
    return MetalDynamicKernel(kernel)


__all__ = [
    "MetalKernelRunner",
    "MetalDynamicKernel",
    "wrap_metal_kernel",
    "wrap_metal_dynamic_kernel",
]
