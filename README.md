# Hari

### High-performance Metal 4 operator library for Apple Silicon

**Hari** is a GPU operator library for Apple Silicon (Metal 4 Neural Accelerators), built with [TileLang](https://github.com/tile-ai/tilelang) and Metal 4 Performance Primitives.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/teaser-dark.svg">
  <img src="docs/images/teaser-light.svg" width="1040" alt="Hari on Apple M5 Max: 40-Core Metal 4 GPU grid with Unified Memory and SLC on the left, zoomed single GPU core 4-warp Metal 4 pipeline on the right, and sustained full-chip TFLOPS efficiency and speedups below.">
</picture>

Its flagship operator is **Metal 4 FlashAttention** — a dual-engine, **FP16 & BF16**, zero-recompile implementation covering **Dense**, **Token-Causal** (`bottom_right` & `top_left`), **Block-Causal** (`P >= 1`), **Sliding Window + Attention Sinks (StreamingLLM)**, **Varlen / Document Packing**, **MHA / GQA**, and asymmetric **DeepSeek MLA** (`192/128`, `576/512`) — alongside Metal 4 **GEMM**, fused **RMSNorm**, **SwiGLU (`silu_mul`)**, **Softmax**, and **Elementwise** primitives.

Measured on Apple M5 Max (`Mac17,7`, 40-core GPU, 128 GB Unified Memory / 614 GB/s, macOS 26.7.1, Xcode 26 SDK, `tilelang==0.1.16`, `torch==2.15.0`, median over 20 runs on exact active FLOPs):

| Operator / Workload | Shape / Config | Dtype | PyTorch 2.15 MPS | **Hari (Metal 4)** | Speedup |
|---|---|---|---:|---:|---:|
| **Dense Attention** | `2×32/8 × 4096 × 4096 (D=128)` | FP16 / BF16 | 50.25 / 50.27 TF | **53.61 / 53.13 TF** | **1.07× / 1.06×** |
| **Causal Attention** | `1×32/8 × 8192 × 8192 (D=128)` | FP16 / BF16 | 51.24 / 51.06 TF | **50.24 / 49.71 TF** | 0.98× / 0.97× |
| **Causal Attention (D=64)** | `1×16/16 × 4096 × 4096 (D=64)` | FP16 / BF16 | 38.31 / 37.90 TF | **43.49 / 41.72 TF** | **1.14× / 1.10×** |
| **Block-Causal (`P=128`)** | `2×32/8 × 4096 × 4096 (D=128)` | FP16 / BF16 | 20.05 / 19.23 TF | **52.65 / 48.68 TF** | **2.63× / 2.53×** |
| **Block-Causal (`P=64`)** | `1×16/16 × 4096 × 4096 (D=64)` | FP16 / BF16 | 16.98 / 17.97 TF | **41.15 / 45.16 TF** | **2.42× / 2.51×** |
| **DeepSeek MLA Causal** | `2×16/16 × 2048 × 2048 (192/128)` | FP16 / BF16 | 3.48 / 3.48 TF | **36.65 / 35.43 TF** | **10.54× / 10.18×** |
| **SWA-512 (`W=(512,0)`)** | `1×32/8 × 8192 × 8192 (D=128)` | FP16 / BF16 | 28.54 / 27.85 ms | **2.70 / 2.70 ms** | **10.59× / 10.31×** |
| **StreamingLLM (`SWA+Sink4`)** | `2×16/16 × 2048 × 2048 (192/128)` | FP16 / BF16 | 12.25 / 12.25 ms | **0.93 / 0.95 ms** | **13.20× / 12.85×** |
| **Varlen 8-doc MLA / D64** | Packed `4096` tokens, single call | FP16 | 4.00 / 0.47 ms | **0.78 / 0.30 ms** | **5.14× / 1.54×** |
| **Fused RMSNorm** | `2048 × 4096` | FP16 | 37.4 GB/s (0.90 ms) | **381.6 GB/s (0.09 ms)** | **10.19×** |
| **Fused SwiGLU (`silu_mul`)** | `16,777,216` elements | FP16 | 281.3 GB/s (0.36 ms) | **422.9 GB/s (0.24 ms)** | **1.50×** |
| **FP16 GEMM (Metal 4 vs M3)** | `4096 × 4096 × 4096` | FP16 | 57.40 TF (M3: 14.65) | **48.48 TF** (`1024³`: **1.10× PT**) | **3.31× vs M3** |

> **Hardware ceiling:** Apple M5 Max's 40 GPU cores with Metal 4 Neural Accelerators give **~66–70 TFLOPS** theoretical dense FP16/BF16 MMA peak; local MAMF GEMM sweeps peak at **58.8 TF FP16 / 59.9 TF BF16** median (**62.2 TF** max). Sustained **53.61 TF** in `hari.flash_attention` is **89.5% of achievable GEMM throughput**.

## Install

Requires Apple Silicon with Metal 4 support (M5 family, macOS 26+, Xcode 26 SDK) and Python 3.12+. The distribution package is `hari-metal`; the Python module is `hari`.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python tilelang torch numpy pytest rich
uv pip install --python .venv/bin/python --no-deps -e .
```

In an editable checkout, `import hari` automatically isolates `TILELANG_CACHE_DIR` inside `.cache/tilelang` so compiled shaders don't pollute `~/.tilelang`.

## Usage

All operators take standard **PyTorch MPS** tensors (`torch.float16` / `torch.bfloat16`, plus `torch.float32` for elementwise/norm/reduction ops):

```python
import torch
import hari

device = "mps"
dtype = torch.bfloat16  # or torch.float16

# 1. FlashAttention (MHA / GQA / MLA) — Dense, Causal, Block-Causal, SWA + Attention Sinks
q = torch.randn(2, 32, 4096, 128, device=device, dtype=dtype)  # [B, H_q, L_q, D_K]
k = torch.randn(2, 8,  4096, 128, device=device, dtype=dtype)  # [B, H_kv, L_k, D_K]
v = torch.randn(2, 8,  4096, 128, device=device, dtype=dtype)  # [B, H_kv, L_k, D_V]

out = hari.flash_attention(q, k, v)                                        # Dense
out = hari.flash_attention(q, k, v, is_causal=True)                        # Causal (bottom_right)
out = hari.flash_attention(q, k, v, block_causal_size=64)                  # Block-Causal (P=64)
out = hari.flash_attention(q, k, v, window_size=(512, 0), sink_tokens=4)   # StreamingLLM (SWA+Sink)

# 2. Variable-length packed documents (single dispatch, zero cross-document leakage)
cu_seqlens = torch.tensor([0, 512, 1536, 4096], device=device, dtype=torch.int32)
q_pack = torch.randn(4096, 32, 128, device=device, dtype=dtype)  # [total_q, H_q, D_K]
k_pack = torch.randn(4096, 8,  128, device=device, dtype=dtype)  # [total_k, H_kv, D_K]
v_pack = torch.randn(4096, 8,  128, device=device, dtype=dtype)  # [total_k, H_kv, D_V]

out_pack = hari.flash_attention_varlen(
    q_pack, k_pack, v_pack,
    cu_seqlens, cu_seqlens,
    max_seqlen_q=2560, max_seqlen_k=2560,
    is_causal=True, window_size=(256, 0), sink_tokens=4,
)

# 3. General-purpose Metal 4 operators
x = torch.randn(2048, 4096, device=device, dtype=torch.float16)
w = torch.ones(4096, device=device, dtype=torch.float16)
y_norm = hari.rmsnorm(x, w, eps=1e-6)
y_prob = hari.softmax(x)

gate = torch.randn(2048, 4096, device=device, dtype=torch.float16)
up   = torch.randn(2048, 4096, device=device, dtype=torch.float16)
y_act = hari.silu_mul(gate, up)

a = torch.randn(2048, 2048, device=device, dtype=torch.float16)
b = torch.randn(2048, 2048, device=device, dtype=torch.float16)
y_mm = hari.gemm(a, b)
```

### Operator Coverage

| Operator Family | Functional API | Metal 4 / Hardware Features |
|---|---|---|
| **Attention** (`hari.ops.attention`) | `flash_attention`, `flash_attention_varlen` | Dual-engine FP16 & native BF16; Dense, Causal (`bottom_right` / `top_left`), Block-Causal, SWA + `sink_tokens`, Varlen packing, MHA/GQA, asymmetric DeepSeek MLA (`192/128`, `576/512`), zero-recompile |
| **GEMM** (`hari.ops.gemm`) | `gemm` | Metal 4 cooperative tensor direct GG (`mpp::tensor_ops::matmul2d`) & Metal 3 `simdgroup_matrix` SS |
| **Normalization** (`hari.ops.norm`) | `rmsnorm` | Single-pass FP32-accumulated threadgroup tree reduction (**381.6 GB/s**, **10.19×** eager PyTorch) |
| **Activations** (`hari.ops.activation`) | `silu_mul` | Fused SwiGLU (`silu(gate) * up`) in single DRAM pass (**422.9 GB/s**, **1.50×** PyTorch) |
| **Reductions** (`hari.ops.reduction`) | `softmax` | Numerically stable 3-pass threadgroup tree Softmax (**304.4 GB/s**, **1.13×** PyTorch) |
| **Elementwise** (`hari.ops.elementwise`) | `vector_add` | Tiled FP32/FP16 vector addition (**471.7 GB/s**, 77% of 614 GB/s peak) |

## Architecture

Hari cleanly separates shared Metal 4 runtime infrastructure (`hari.runtime`) from modular operator families (`hari.ops`). Inside `hari.ops.attention`, FlashAttention dispatches automatically between two specialized Metal 4 engines depending on `D_V`, sharing a single `@lru_cache` runtime metadata protocol so changing sequence lengths, batch sizes, head counts, or masking modes triggers **zero shader recompilation**:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.svg">
  <img src="docs/images/architecture-light.svg" width="940" alt="Dual-Engine Metal 4 FlashAttention Architecture and 3-Segment Scheduling">
</picture>

- **Engine A (`engine_tilelang.py`, `D_V <= 64` or `D_V = 96`) — Pure TileLang 0-SMEM / 0-Barrier:** Keeps `Q` pre-scaled and `O` resident in warp cooperative-tensor registers (`__pct_c2/c3`), runs 4-lane `simd_shuffle_xor` online softmax, uses **0 bytes of threadgroup memory** and **0 barriers**, and serves all masking modes from a single compiled shader.
- **Engine B (`engine_mpp.py`, `D_V >= 128`, `128 | D_V`) — Metal 4 Native Hybrid MPP:** Runs 4 warps (128 threads, `BM=64, BN=64`) with per-warp `execution_simdgroup` `Q @ K^T` into FP32 cooperative registers (**0 B `S_smem`**), hardware `mpp::tensor_ops::reduce_rows` for exact FP32 online softmax, `8 KB P_smem`, and cooperative 4-warp `execution_simdgroups<4>` `P @ V` directly into distributed FP32 `cO`. Precomputes a `256 B` `row_min_k / row_max_k` table once per threadgroup (0 divisions in hot loops) and exploits online-softmax commutativity to run a branch-free interior loop followed by a compact 3-segment boundary/sink loop.

Full design details are in [docs/architecture.md](docs/architecture.md). To add a new operator family to `hari.ops`, see [docs/adding-an-op.md](docs/adding-an-op.md).

### Optimization Trajectory

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/evolution-dark.svg">
  <img src="docs/images/evolution-light.svg" width="880" alt="FlashAttention Optimization Trajectory on Apple M5 Max">
</picture>

## Benchmarks

### 1. Dense, Causal & Block-Causal Attention (FP16 & BF16)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/attention-dark.svg">
  <img src="docs/images/attention-light.svg" width="880" alt="Dense, Causal and Block-Causal TFLOPS vs PyTorch 2.15 MPS">
</picture>

<details>
<summary>Full verified Dense, Causal & Block-Causal table (FP16 & BF16, 34 runs, 14 unique cached shaders, 700 cache hits)</summary>

| Case | Shape `(B×Hq/Hkv×Lq×Lk (Dk/Dv))` | FP16 PT | **FP16 Hari** | FP16 × | BF16 PT | **BF16 Hari** | BF16 × | Max Err (FP16 / BF16) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `dense:sdxl-4k-d64` | `1×10/10×4096×4096 (64/64)` | 43.55 TF | **42.41 TF** | 0.97× | 45.54 TF | **41.91 TF** | 0.92× | `3.1e-5` / `1.2e-4` |
| `dense:mha-2k-d128` | `2×16/16×2048×2048 (128/128)` | 41.19 TF | **42.53 TF** | **1.03×** | 41.58 TF | **43.01 TF** | **1.03×** | `3.1e-5` / `2.4e-4` |
| `dense:gqa-4k-d128` | `2×32/8×4096×4096 (128/128)` | 50.25 TF | **53.05 TF** | **1.06×** | 50.27 TF | **53.13 TF** | **1.06×** | `3.1e-5` / `2.4e-4` |
| `dense:mha-4k-d256` | `1×16/16×4096×4096 (256/256)` | 15.74 TF | **33.96 TF** | **2.16×** | 15.18 TF | **33.57 TF** | **2.21×** | `3.1e-5` / `2.4e-4` |
| `dense:mla-2k-192x128` | `2×16/16×2048×2048 (192/128)` | 8.29 TF | **42.19 TF** | **5.09×** | 8.32 TF | **42.50 TF** | **5.11×** | `3.1e-5` / `2.4e-4` |
| `causal:mha-4k-d64` | `1×16/16×4096×4096 (64/64)` | 38.31 TF | **43.49 TF** | **1.14×** | 37.90 TF | **41.72 TF** | **1.10×** | `9.8e-4` / `3.9e-3` |
| `causal:mha-2k-d128` | `2×16/16×2048×2048 (128/128)` | 34.49 TF | **33.51 TF** | 0.97× | 31.35 TF | **33.58 TF** | **1.07×** | `4.9e-4` / `7.8e-3` |
| `causal:gqa-4k-d128` | `2×32/8×4096×4096 (128/128)` | 49.50 TF | **47.62 TF** | 0.96× | 49.28 TF | **47.69 TF** | 0.97× | `9.8e-4` / `7.8e-3` |
| `causal:gqa-8k-d128` | `1×32/8×8192×8192 (128/128)` | 51.24 TF | **50.24 TF** | 0.98× | 51.06 TF | **49.71 TF** | 0.97× | `4.9e-4` / `7.8e-3` |
| `causal:chunk-512x4k` | `2×32/8×512×4096 (128/128)` | 28.25 TF | **36.41 TF** | **1.29×** | 29.39 TF | **36.21 TF** | **1.23×** | `3.1e-5` / `2.4e-4` |
| `causal:mha-4k-d256` | `1×16/16×4096×4096 (256/256)` | 12.33 TF | **31.74 TF** | **2.57×** | 12.37 TF | **31.92 TF** | **2.58×** | `9.8e-4` / `7.8e-3` |
| `causal:mla-2k-192x128` | `2×16/16×2048×2048 (192/128)` | 3.48 TF | **36.65 TF** | **10.54×** | 3.48 TF | **35.43 TF** | **10.18×** | `9.8e-4` / `7.8e-3` |
| `blk128:gqa-4k-d128` | `2×32/8×4096×4096 (128/128)` | 20.05 TF | **52.65 TF** | **2.63×** | 19.23 TF | **48.68 TF** | **2.53×** | `1.2e-4` / `9.8e-4` |
| `blk64:gqa-4k-d128` | `2×32/8×4096×4096 (128/128)` | 19.74 TF | **52.21 TF** | **2.64×** | 20.17 TF | **52.19 TF** | **2.59×** | `2.4e-4` / `2.0e-3` |
| `blk32:gqa-4k-d128` | `2×32/8×4096×4096 (128/128)` | 16.16 TF | **46.20 TF** | **2.86×** | 17.85 TF | **44.11 TF** | **2.47×** | `2.4e-4` / `2.0e-3` |
| `blk64:mha-4k-d64` | `1×16/16×4096×4096 (64/64)` | 16.98 TF | **41.15 TF** | **2.42×** | 17.97 TF | **45.16 TF** | **2.51×** | `1.2e-4` / `9.8e-4` |
| `blk64:mla-2k-192x128` | `2×16/16×2048×2048 (192/128)` | 3.67 TF | **38.60 TF** | **10.53×** | 3.67 TF | **39.84 TF** | **10.85×** | `2.4e-4` / `2.0e-3` |

</details>

### 2. Sliding Window + Attention Sinks & Varlen Document Packing

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/swa_varlen-dark.svg">
  <img src="docs/images/swa_varlen-light.svg" width="880" alt="Sliding Window + Attention Sinks and Varlen Document Packing Latency vs PyTorch">
</picture>

<details>
<summary>Full verified SWA+Sink & Varlen table (FP16 & BF16, 20 runs, 6 unique cached shaders, 414 cache hits)</summary>

| Case | Shape | FP16 PT | **FP16 Hari** | FP16 × | BF16 PT | **BF16 Hari** | BF16 × |
|---|---|---:|---:|---:|---:|---:|---:|
| `swa512:gqa-8k-d128` | `1×32/8×8192×8192 (128/128)` | 28.54 ms | **2.70 ms** | **10.59×** | 27.85 ms | **2.70 ms** | **10.31×** |
| `swa512+s4:gqa-8k-d128` | `1×32/8×8192×8192 (128/128)` | 28.71 ms | **2.99 ms** | **9.61×** | 28.18 ms | **2.98 ms** | **9.45×** |
| `swa256+s4:gqa-4k-d128` | `2×32/8×4096×4096 (128/128)` | 14.27 ms | **2.18 ms** | **6.55×** | 13.89 ms | **2.19 ms** | **6.35×** |
| `swa256+s4:mha-4k-d64` | `1×16/16×4096×4096 (64/64)` | 1.96 ms | **0.93 ms** | **2.10×** | 1.88 ms | **0.62 ms** | **3.02×** |
| `swa256+s4:mla-2k-192x128` | `2×16/16×2048×2048 (192/128)` | 12.25 ms | **0.93 ms** | **13.20×** | 12.25 ms | **0.95 ms** | **12.85×** |
| `varlen:8doc-4k-causal` | `8 docs, 4096 tok, 32/8 (128)` | 1.13 ms | **1.07 ms** | **1.06×** | 1.13 ms | **1.07 ms** | **1.06×** |
| `varlen:16doc-4k-causal` | `16 docs, 4096 tok, 32/8 (128)` | 1.01 ms | 1.16 ms | 0.87× | 1.04 ms | 1.17 ms | 0.89× |
| `varlen:8doc-4k-swa256+4` | `8 docs, 4096 tok, 32/8 (128)` | 1.86 ms | **0.99 ms** | **1.88×** | 1.81 ms | **0.98 ms** | **1.85×** |
| `varlen:8doc-4k-d64-caus` | `8 docs, 4096 tok, 16/16 (64)` | 0.47 ms | **0.30 ms** | **1.54×** | 0.45 ms | **0.29 ms** | **1.53×** |
| `varlen:8doc-4k-mla192` | `8 docs, 4096 tok, 16/16 (192/128)` | 4.00 ms | **0.78 ms** | **5.14×** | 4.07 ms | **0.82 ms** | **4.98×** |

</details>

### 3. Primitives: Elementwise, Norm, Reduction & GEMM (Metal 3 vs Metal 4)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/primitives-dark.svg">
  <img src="docs/images/primitives-light.svg" width="880" alt="Hari Primitives Bandwidth and FP16 GEMM Metal 3 vs Metal 4 vs PyTorch">
</picture>

## Key TileLang `0.1.16` + Metal 4 Findings

Full technical notes are in [docs/tilelang-metal4-notes.md](docs/tilelang-metal4-notes.md):

1. **Native BF16 codegen patch:** TileLang `0.1.16`'s `codegen_metal.cc` hardcodes `<half, half, float>` for cooperative tensor inputs; `hari.runtime.MetalDynamicKernel` patches this to `<bfloat, bfloat, float>` so BF16 runs at full native Neural Accelerator speed (~53.1 TF).
2. **`SplitHostDevice` buffer reordering:** TVM can reorder `[[ buffer(i) ]]` bindings in emitted MSL relative to the Python signature; `hari.runtime.MetalKernelRunner` inspects emitted MSL bindings once at compile time and permutes arguments transparently.
3. **Avoid nested `T.if_then_else` in unrolled TIR loops:** Materializing per-warp loop bounds into `T.alloc_local` slots avoids exponential AST blowup in TVM `Simplify` (dropping Engine A compile time from >240s to `1.35s`).
4. **Known `0.1.16` Metal gaps:** `tl.reduce` (`T.reduce_sum`/`max`) is not yet registered for Metal, and mixing `metal.cooperative_tensor` with `T.alloc_shared` hits `MergeSharedMemoryAllocations` — solved via explicit tree/shuffle reductions and the Engine A (0-SMEM TileLang) / Engine B (Hybrid MPP) split.

## Repository Map

```text
.
├── pyproject.toml                   # Distribution metadata (hari-metal -> import hari)
├── src/hari/
│   ├── __init__.py                  # Top-level functional API + cache isolation
│   ├── runtime/                     # Shared Metal 3 & Metal 4 runtime used by all operators
│   │   ├── cache.py                 # Repo-local TILELANG_CACHE_DIR isolation
│   │   ├── device.py                # Apple Silicon / Metal 4 detection, SystemInfo
│   │   └── metal.py                 # MetalKernelRunner, MetalDynamicKernel (BF16 patch, reorder)
│   ├── ops/                         # Modular operator families (add new ops here)
│   │   ├── attention/               # Dual-Engine Metal 4 FlashAttention
│   │   │   ├── common.py            # Shared constants, MSL macros, window normalization
│   │   │   ├── engine_tilelang.py   # Engine A: Pure TileLang 0-SMEM / 0-Barrier (D_V <= 64, 96)
│   │   │   ├── engine_mpp.py        # Engine B: Metal 4 Hybrid MPP 4-warp + reduce_rows (D_V >= 128)
│   │   │   └── dispatch.py          # Zero-recompile dispatch, masking, SWA+Sink & Varlen packing
│   │   ├── gemm.py                  # gemm() — Metal 4 cooperative tensor GG & Metal 3 SS
│   │   ├── norm.py                  # rmsnorm() — Fused row-wise RMSNorm
│   │   ├── activation.py            # silu_mul() — Fused SwiGLU
│   │   ├── reduction.py             # softmax() — Numerically stable row-wise Softmax
│   │   └── elementwise.py           # vector_add() — Bandwidth-bound elementwise
│   └── bench/
│       └── harness.py               # Verification, MPS timing, Rich table & JSON export
├── benchmarks/
│   ├── attention.py                 # FlashAttention benchmark suite (--mode, --dtype, --json)
│   ├── primitives.py                # Elementwise, Norm, Reduction & GEMM benchmarks
│   └── inspect_msl.py               # Dump generated MSL for primitives & Engine A / B
├── docs/
│   ├── architecture.md              # Dual-Engine architecture, 3-segment scheduling, optimization stages
│   ├── adding-an-op.md              # Contributor guide: adding a new operator to hari.ops
│   ├── tilelang-metal4-notes.md     # M5 Max MAMF ceiling & TileLang 0.1.16 Metal 4 notes
│   └── images/                      # Stdlib-only dual-theme SVG generators + 12 SVGs
└── tests/
    ├── test_env.py                  # Metal 4 / MPS / TileLang environment checks
    ├── test_functional_api.py       # High-level hari.* functional API tests
    ├── test_attention.py            # 124 tests: Dense/Causal/Block/SWA+Sink/Varlen/zero-recompile
    ├── test_gemm.py                 # Metal 3 & Metal 4 GEMM tests
    ├── test_reduction.py            # RMSNorm & Softmax kernel tests
    └── test_elementwise.py          # Vector Add & SwiGLU kernel tests
```

## Reproducing

```bash
# Run the full 165-test FP16 & BF16 verification suite on MPS
.venv/bin/python -m pytest

# Benchmark FlashAttention (modes: dense, causal, block-causal, swa, varlen, swa-varlen, all)
.venv/bin/python benchmarks/attention.py --mode all --dtype both --json results/attention.json

# Benchmark primitives (elementwise, reduction, GEMM Metal 3 & Metal 4)
.venv/bin/python benchmarks/primitives.py --suite all --json results/primitives.json

# Inspect generated Metal Shading Language (MSL)
.venv/bin/python benchmarks/inspect_msl.py attn_engine_a
.venv/bin/python benchmarks/inspect_msl.py attn_engine_b --dtype bfloat16
.venv/bin/python benchmarks/inspect_msl.py gemm_m4

# Regenerate all light/dark SVG figures (stdlib only, no matplotlib required)
.venv/bin/python docs/images/generate_all.py
```

Raw benchmark JSON outputs under `results/` are intentionally gitignored so the repository stays clean and lightweight.

## License

Apache-2.0. See [LICENSE](LICENSE).
