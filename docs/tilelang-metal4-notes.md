# Apple M5 Max Hardware Profile & TileLang `0.1.16` Metal 4 Notes

This document summarizes the measured hardware characteristics of **Apple M5 Max** (`Mac17,7`) and the exact compiler/runtime findings encountered while pushing **TileLang `0.1.16`** to >53 TFLOPS on Metal 4.

## Apple M5 Max (`Mac17,7`) Hardware & MAMF Ceiling

Apple does not publish raw GPU clock or TFLOPS specifications for M5 Max. Combining the observed architecture (40 GPU cores with per-core Metal 4 Neural Accelerators executing `1024 FLOPs/cycle/core` at ~1.62–1.71 GHz) with local microbenchmarks establishes the practical roof:

| Metric | Value | Source / Notes |
|---|---|---|
| GPU Architecture | 40-core Apple Silicon GPU + Metal 4 Neural Accelerators | `Mac17,7`, macOS 26.7.1, Xcode 26 SDK |
| Unified Memory | 128 GB, **614 GB/s** theoretical bandwidth | Measured `vector_add` reaches **471.7 GB/s** (77%) |
| Theoretical FP16 / BF16 Dense MMA Peak | **~66–70 TFLOPS** | `40 cores × 1024 FLOPs/cyc × ~1.62–1.71 GHz` |
| Theoretical FP32 ALU Peak | **~16.6–17.0 TFLOPS** | 1/4 of Neural Accelerator dense MMA rate |
| Measured MAMF GEMM Peak (PyTorch MPS, FP16) | **58.8 TF** median (**62.2 TF** max) | Local MAMF finder across square/rectangular shapes |
| Measured MAMF GEMM Peak (PyTorch MPS, BF16) | **59.9 TF** median (**61.6 TF** max) | Native `bfloat × bfloat -> float` (`MPPTensorOpsMatMul2d.h`) |
| Measured MAMF GEMM Peak (MLX, BF16 / FP16) | **59.2 TF** BF16 / **50.5 TF** FP16 | Local MAMF finder comparison |
| **Our FlashAttention v6 Peak (Dense / Blk-Causal)** | **53.61 TF** Dense / **52.65 TF** Blk-Causal | **89.5% of MAMF GEMM**, **1.07× / 2.63× PyTorch 2.15** |

**Key takeaway on BF16:** On M5 Max Metal 4, BF16 is **full native speed** — Apple's `<MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>` implements native `bfloat × bfloat -> float` cooperative MMA instructions, and in MAMF sweeps BF16 is actually slightly more consistent than FP16 at large shapes (`59.9 TF` vs `58.8 TF` median).

## TileLang `0.1.16` Metal 4 Findings & Workarounds

All workarounds below are cleanly encapsulated in `src/hari/runtime/metal.py` (`MetalKernelRunner` and `MetalDynamicKernel`) so every operator under `src/hari/ops/` stays concise and readable.

### 1. BF16 Cooperative Tensor Codegen Bug (Patched in `MetalDynamicKernel`)
- **Symptom:** In TileLang `0.1.16`, `codegen_metal.cc` (lines 734–737) hardcodes `get_left_input_cooperative_tensor<half, half, float>()` and `get_right_input_cooperative_tensor<half, half, float>()` even when the input TileLang buffers are `bfloat16`. Compiling a BF16 cooperative-tensor kernel fails MSL typechecking.
- **Workaround:** `MetalDynamicKernel.from_tilelang_prim_func` detects `bfloat16` inputs and patches those emitted cooperative-tensor template arguments to `<bfloat, bfloat, float>` once before compiling the Metal shader. Verified across all 124 attention tests in both FP16 and BF16.

### 2. TVM `SplitHostDevice` Buffer Reordering (`wrap_metal_kernel`)
- **Symptom:** TVM's `SplitHostDevice` pass can reorder `[[ buffer(i) ]]` parameters in emitted MSL relative to the Python `@T.prim_func` signature (e.g., `(Gate, Up, Out)` emitted as `(Gate, Out, Up)`).
- **Workaround:** `MetalKernelRunner` and `MetalDynamicKernel` inspect the emitted MSL parameter bindings once at compile time and build an index permutation that maps positional Python arguments back to exact MSL buffer slots.

### 3. Single-Compile Path via `tilelang.lower`
- **Symptom:** Calling `tilelang.compile(..., target="metal")` followed by inspecting/rewriting MSL compiles the shader twice and slows cold start.
- **Workaround:** `MetalDynamicKernel.from_tilelang_prim_func` runs `tilelang.lower(...)` once, extracts the MSL directly from the lowered module, applies macro/BF16 patches, and compiles a single `torch.mps.compile_shader(...)` library.

### 4. TVM TIR `Simplify` Exponential AST Blowup on Nested `T.if_then_else`
- **Symptom:** When adding SWA + Sink + Varlen boundary logic to Engine A's TileLang TIR, reusing deeply nested `T.if_then_else` expressions (`kv_end`, `kv_win_start`, `kv_sink_hi`, `kr`) across unrolled loops caused TVM's `Simplify` pass to hang for >240 seconds.
- **Workaround:** Materialize computed warp bounds into small `T.alloc_local` scalar slots (`w_cfg[10]`, `kv_plan[4]`, `kr_slot[1]`) before entering the unrolled loop, and replace repetitive per-element `if/elif` masks with compact MSL helper macros (`__TL_PCT_MASK0/1`, `__TL_PCT_MONLY0/1`). Compile time dropped from >240s to **1.35s** (`D=64`).

### 5. `metal.cooperative_tensor` + `shared` Memory Conflict
- **Symptom:** In TileLang `0.1.16`, mixing `metal.cooperative_tensor` with `T.alloc_shared` in the same `@T.prim_func` triggers `unknown storage scope metal.cooperative_tensor` inside TVM's `MergeSharedMemoryAllocations`.
- **Workaround:**
  - For pure TileLang Metal 4 kernels (`gemm.py` GG mode, Attention **Engine A**), use **0 bytes of shared memory** (direct global cooperative loads into registers).
  - For hybrid kernels that need both `8 KB P_smem` and 4-warp `execution_simdgroups<4>` cooperative tensors (Attention **Engine B**), emit clean Metal 4 MPP C++ through `MetalDynamicKernel.from_msl`.

### 6. High-Level `T.reduce_sum` / `T.reduce_max` Not Registered for Metal
- **Symptom:** `tl.reduce` ops are not yet registered for `target="metal"` in `0.1.16`.
- **Workaround:** Use explicit `T.alloc_shared` + `T.get_thread_binding()` + `T.sync_threads()` tree reductions (`src/hari/ops/norm.py` and `src/hari/ops/reduction.py`), `simd_shuffle_xor` (Attention Engine A), or native `mpp::tensor_ops::reduce_rows` (Attention Engine B).

### 7. Explicit Outputs & No PEP 563 (`from __future__ import annotations`)
- `MetalKernelAdapter` dispatches directly to `torch.mps.compile_shader(...)` and does not auto-allocate outputs from `out_idx`; callers pass pre-allocated MPS tensors (`kernel(a, b, out)`).
- Avoid `from __future__ import annotations` in `@T.prim_func` kernel files because TileLang evaluates tensor dtype annotations against closure locals.

### 8. MPS Host Dispatch Overhead (`@lru_cache` Metadata)
- Allocating tiny `meta` (`int32[16]`) and `scale_buf` (`float32[1]`) tensors on MPS per forward call added **~0.30 ms** of CPU-GPU synchronization overhead on short shapes.
- Caching `(meta, scale_buf)` via `@lru_cache` eliminated that overhead completely.
