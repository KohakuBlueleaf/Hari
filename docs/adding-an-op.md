# Adding a New Operator to Hari

Hari separates shared Metal 4 runtime infrastructure (`src/hari/runtime/`) from self-contained operator modules (`src/hari/ops/`), so adding a new operator (e.g., RoPE, LayerNorm, MoE, quantized matmul, PagedAttention) takes four clean steps.

## 1. Choose Single-File vs Subpackage under `src/hari/ops/`

- **Single-file operator family** (`src/hari/ops/<family>.py`): use for concise operators like `norm.py`, `activation.py`, `gemm.py`, or a new `rope.py`.
- **Multi-file subpackage** (`src/hari/ops/<family>/`): use when an operator has multiple engines, forward/backward passes, or complex dispatch logic (see `src/hari/ops/attention/`).

## 2. Build on `hari.runtime`

Import shared compilation & dispatch primitives from `hari.runtime` rather than calling `torch.mps.compile_shader` or `tilelang.compile` directly:

- **Static-grid TileLang kernel:** decorate with `@tilelang.jit(target=metal_target(metal4))` and return `wrap_metal_kernel(...)`. This automatically fixes TileLang `0.1.16`'s `SplitHostDevice` buffer-reordering bug.
- **Dynamic-grid zero-recompile kernel (TileLang):** use `MetalDynamicKernel.from_tilelang_prim_func(prim_func, block_size=(...), dtype=dtype, metal4=True)`. This compiles once via `tilelang.lower`, automatically patches TileLang `0.1.16`'s BF16 cooperative-tensor bug, and dispatches with runtime `grid=(gx, gy, gz)`.
- **Dynamic-grid raw Metal 4 MPP C++ kernel:** use `MetalDynamicKernel.from_msl(msl, kernel_name=..., block_size=(...))`.

> **Important:** Never place `from __future__ import annotations` in a module that defines `@T.prim_func` kernels; TileLang evaluates tensor dtype annotations against closure locals.

## 3. Expose Both Functional & Builder APIs

Every operator module should provide:
1. A cached low-level builder (`@lru_cache` around `build_<op>_kernel(...)` or `compile_<op>_kernel(...)`) for power users, MSL inspection, and microbenchmarks.
2. A PyTorch-style high-level functional wrapper (`<op>(x, ..., out=None) -> torch.Tensor`) that validates shapes/dtypes, allocates output on MPS when `out is None`, and invokes the cached kernel.

Re-export both in `src/hari/ops/__init__.py` and expose the functional wrapper in `src/hari/__init__.py`.

## 4. Add Tests & Benchmarks

- Add FP16 / BF16 / FP32 correctness tests in `tests/test_<family>.py` using `hari.bench.verify_close` against a PyTorch FP32 reference.
- Optionally add a benchmark case in `benchmarks/` using `hari.bench.benchmark_op` and register an inspection target in `benchmarks/inspect_msl.py`.
- Keep any saved JSON benchmark outputs inside gitignored `results/`.
