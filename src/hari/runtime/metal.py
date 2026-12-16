"""Metal / Metal 4 kernel compilation, patching, export, and dynamic-grid dispatch runtime."""

from dataclasses import dataclass
import re
from typing import Any, Self

import torch
import tilelang

from .device import metal_target

_BUFFER_BINDING_RE = re.compile(r"\b(\w+)\s*\[\[\s*buffer\((\d+)\)\s*\]\]")


@dataclass(frozen=True)
class ShaderExportSpec:
    """Self-contained Metal shader payload loadable via ``torch.mps.compile_shader`` without TileLang."""

    kernel_name: str
    msl_source: str
    block_size: tuple[int, int, int]
    param_perm: tuple[int, ...] = ()
    python_params: tuple[str, ...] = ()
    msl_params: tuple[str, ...] = ()
    requires_metal4: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel_name": self.kernel_name,
            "msl_source": self.msl_source,
            "block_size": list(self.block_size),
            "param_perm": list(self.param_perm),
            "python_params": list(self.python_params),
            "msl_params": list(self.msl_params),
            "requires_metal4": self.requires_metal4,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        bx, by, bz = data["block_size"]
        return cls(
            kernel_name=str(data["kernel_name"]),
            msl_source=str(data["msl_source"]),
            block_size=(int(bx), int(by), int(bz)),
            param_perm=tuple(int(i) for i in data.get("param_perm", ())),
            python_params=tuple(str(p) for p in data.get("python_params", ())),
            msl_params=tuple(str(p) for p in data.get("msl_params", ())),
            requires_metal4=bool(data.get("requires_metal4", False)),
        )


def _compute_param_permutation(py_names: list[str], msl: str) -> tuple[list[str], tuple[int, ...], bool]:
    bindings = sorted(
        ((int(idx), name) for name, idx in _BUFFER_BINDING_RE.findall(msl)),
        key=lambda item: item[0],
    )
    msl_names = [name for _, name in bindings]
    if msl_names and len(msl_names) <= len(py_names) and set(msl_names).issubset(py_names):
        perm = tuple(py_names.index(name) for name in msl_names)
    else:
        perm = tuple(range(len(py_names)))
    reordered = perm != tuple(range(len(py_names)))
    return msl_names, perm, reordered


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
        msl_names, perm, reordered = _compute_param_permutation(py_names, msl)

        self.python_params = py_names
        self.msl_params = msl_names
        self._perm: tuple[int, ...] = perm
        self.reordered = reordered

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
        self._kernel_name = kernel.adapter.kernel_name
        self._msl_full = kernel.get_kernel_source(kernel_only=False)
        self._requires_metal4 = "MetalPerformancePrimitives" in self._msl_full
        self._shader_lib = torch.mps.compile_shader(self._msl_full)
        self._shader_fn = getattr(self._shader_lib, self._kernel_name)

    @classmethod
    def from_tilelang_prim_func(
        cls,
        prim_func: Any,
        *,
        block_size: tuple[int, int, int],
        dtype: str = "float16",
        extra_macros: str = "",
        metal4: bool = True,
        pass_configs: dict[str, Any] | None = None,
    ) -> Self:
        """Lower a TileLang ``PrimFunc`` directly to MSL, apply patches, and compile once.

        Avoids double-compilation via ``MetalKernelAdapter`` and patches TileLang 0.1.16's
        BF16 ``get_{left,right}_input_cooperative_tensor<half, half, float>()`` and
        ``bfloat`` literal codegen bugs.
        """
        if pass_configs:
            with tilelang.tvm.transform.PassContext(config=pass_configs):
                artifact = tilelang.lower(prim_func, target=metal_target(metal4))
        else:
            artifact = tilelang.lower(prim_func, target=metal_target(metal4))
        msl = artifact.kernel_source

        if dtype == "bfloat16" or "bfloat" in msl:
            msl = msl.replace(
                "get_left_input_cooperative_tensor<half, half, float>()",
                "get_left_input_cooperative_tensor<bfloat, bfloat, float>()",
            ).replace(
                "get_right_input_cooperative_tensor<half, half, float>()",
                "get_right_input_cooperative_tensor<bfloat, bfloat, float>()",
            )
            # TileLang 0.1.16 emits half literals (e.g. 0.000000e+00h) even for bfloat16 constants.
            if "half" not in msl:
                msl = re.sub(r"(-?\d+\.\d+e[+-]\d+)h\b", r"((bfloat)\1f)", msl)

        if extra_macros:
            msl = msl.replace("using namespace metal;\n", "using namespace metal;\n" + extra_macros, 1)

        obj = cls.__new__(cls)
        obj.kernel = None
        obj.adapter = None
        obj.block_info = list(block_size)
        obj.grid_info = [1, 1, 1]

        py_names = [p.name.removesuffix("_handle") for p in prim_func.params]
        msl_names, perm, reordered = _compute_param_permutation(py_names, msl)
        obj.python_params = py_names
        obj.msl_params = msl_names
        obj._perm = perm
        obj.reordered = reordered

        kernel_name = str(prim_func.attrs["global_symbol"]) + "_kernel"
        obj._kernel_name = kernel_name
        obj._msl_full = msl
        obj._requires_metal4 = bool(metal4) or ("MetalPerformancePrimitives" in msl)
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
        requires_metal4: bool | None = None,
    ) -> Self:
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
        obj._kernel_name = kernel_name
        obj._msl_full = msl
        obj._requires_metal4 = (
            ("MetalPerformancePrimitives" in msl) if requires_metal4 is None else bool(requires_metal4)
        )
        obj._shader_lib = torch.mps.compile_shader(msl)
        obj._shader_fn = getattr(obj._shader_lib, kernel_name)
        return obj

    @classmethod
    def from_spec(cls, spec: ShaderExportSpec) -> Self:
        """Compile a previously exported :class:`ShaderExportSpec` without invoking TileLang."""
        obj = cls.__new__(cls)
        obj.kernel = None
        obj.adapter = None
        obj.block_info = list(spec.block_size)
        obj.grid_info = [1, 1, 1]
        obj.python_params = list(spec.python_params)
        obj.msl_params = list(spec.msl_params)
        obj._perm = tuple(spec.param_perm)
        obj.reordered = bool(obj._perm) and (
            len(obj._perm) != len(obj.python_params) or obj._perm != tuple(range(len(obj._perm)))
        )
        obj._kernel_name = spec.kernel_name
        obj._msl_full = spec.msl_source
        obj._requires_metal4 = spec.requires_metal4
        obj._shader_lib = torch.mps.compile_shader(spec.msl_source)
        obj._shader_fn = getattr(obj._shader_lib, spec.kernel_name)
        return obj

    @property
    def kernel_name(self) -> str:
        return self._kernel_name

    @property
    def requires_metal4(self) -> bool:
        return self._requires_metal4

    def export_spec(self) -> ShaderExportSpec:
        """Export this compiled kernel as a self-contained pure-MSL :class:`ShaderExportSpec`."""
        bx, by, bz = self.block_info
        return ShaderExportSpec(
            kernel_name=self._kernel_name,
            msl_source=self._msl_full,
            block_size=(int(bx), int(by), int(bz)),
            param_perm=tuple(self._perm),
            python_params=tuple(self.python_params),
            msl_params=tuple(self.msl_params),
            requires_metal4=self._requires_metal4,
        )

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
    "ShaderExportSpec",
    "MetalKernelRunner",
    "MetalDynamicKernel",
    "wrap_metal_kernel",
    "wrap_metal_dynamic_kernel",
]
