# Metal 4 FlashAttention Architecture

This document details the dual-engine design, on-chip memory hierarchy, 3-segment tile scheduling, numerical invariants, and step-by-step optimization trajectory of `src/hari/ops/attention/` on **Apple M5 Max** (`Mac17,7`, 40-core GPU with Metal 4 Neural Accelerators).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/architecture-dark.svg">
  <img src="images/architecture-light.svg" width="940" alt="Dual-Engine Dispatch & On-Chip Dataflow and 3-Segment Online-Softmax Scheduling">
</picture>

## Why a Dual-Engine Architecture?

Apple M5 Max's Metal 4 Neural Accelerators (`<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`, `mpp::tensor_ops::matmul2d`) exhibit two distinct performance regimes depending on the value head dimension `D_V`:

1. **Small / non-128-aligned heads (`D_V <= 64` or `D_V = 96`) → Engine A (Pure TileLang):**
   - The entire output accumulator tile `O[BM, D_V]` fits inside a single warp's cooperative tensor registers (`__pct_c2 / __pct_c3` for `D_V = 64`), and `Q` can be preloaded and pre-scaled once per query tile.
   - Threadgroup memory usage is **0 bytes** with **0 threadgroup barriers**.
   - Row-wise softmax reductions (`max` and `sum`) run entirely across 4-lane groups using `simd_shuffle_xor`.
   - One unified compiled shader handles Dense, Causal, Block-Causal, Sliding Window + Sink Tokens, and Varlen Document Packing with zero recompilation.
   - Peak measured throughput: **45.16 TFLOPS** (`2.51×` PyTorch) on Block-Causal `D=64` and **43.49 TFLOPS** (`1.14×` PyTorch) on Causal `D=64`.

2. **Standard & wide heads (`D_V >= 128`, `128 | D_V`, including DeepSeek MLA `192/128`, `576/512`, `D=128`, `D=256`) → Engine B (Metal 4 Native Hybrid MPP):**
   - At `D_V >= 128`, per-warp `execution_simdgroup` `P @ V` spills registers and leaves Neural Accelerators under-fed.
   - Engine B switches to a **4-warp (128-thread), `BM = 64, BN = 64`** hybrid MPP pipeline:
     - **`Q @ K^T`:** 4 warps run independent `execution_simdgroup` `16 × 64` matmuls in parallel, keeping the FP32 score tile `cS` directly in cooperative tensor registers (**0 bytes `S_smem`**).
     - **Online Softmax:** Hardware-accelerated `mpp::tensor_ops::reduce_rows` computes exact FP32 per-row max and sum directly on `cS`, rescales `cO` in FP32, and writes only the `64 × 64` probabilities `P` (`8 KB` in FP16/BF16) to threadgroup memory `P_smem`.
     - **`P @ V`:** All 4 warps cooperatively execute `execution_simdgroups<4>` `P_smem @ V` directly into a distributed FP32 cooperative accumulator `cO`, eliminating cross-warp stalls and cutting register pressure by 4×.
   - Engine B caches two shader variants per `(D_K, D_V, dtype)`:
     - **`clean` shader:** Completely branch-free inner loop for Dense attention and 64-aligned Block-Causal (`block_causal_size % 64 == 0` with `Lk % 64 == 0`).
     - **`masked` shader:** Handles arbitrary Causal (`bottom_right` & `top_left`), non-64-aligned Block-Causal, Sliding Window (`window_size`), Attention Sinks (`sink_tokens`), and Varlen Document Packing.
   - Peak measured throughput: **53.61 TFLOPS** (`1.07×` PyTorch) Dense `gqa-4k-d128`, **52.65 TFLOPS** (`2.63×`) Block-Causal-128, **50.24 TFLOPS** (`0.98×`) Causal 8K, **10.59×** SWA-512 8K, and **13.20×** SWA+Sink MLA `192/128`.

## Exact 3-Segment Online-Softmax Scheduling

A naive FlashAttention mask checks every `(q, k)` score inside the inner KV loop, injecting integer divisions (`// block_causal_size`) and divergent branches into the hot path. Engine B (`masked` shader) and Engine A eliminate both bottlenecks:

1. **Zero-division precomputed bounds (`256 B` threadgroup table):**
   - Once per threadgroup, 64 threads compute exact inclusive/exclusive `[row_min_k[r], row_max_k[r]]` for each query row `r ∈ [0, 64)` covering Causal alignment (`offset = Lk - Lq` for `bottom_right`, `0` for `top_left`), arbitrary `block_causal_size = P`, asymmetric `window_size = (W_L, W_R)`, and per-document Varlen boundaries.
   - Every inner KV tile reads only flat `int` bounds from fast threadgroup memory — **0 divisions** inside the hot loop.

2. **Split branch-free interior + 3-segment boundary loop:**
   - Online softmax is associative/commutative with respect to block processing order: rescaling `(m, l, O)` across arbitrary subsets of KV tiles produces the exact same output as left-to-right traversal.
   - For each 64-row query tile, we compute the guaranteed-unmasked interior span `[kv_full_start, kv_full_end)` (where every row in the tile sees every key in the block) and run a **branch-free interior loop** first.
   - A compact boundary loop then visits **at most three non-empty segments**:
     1. **Attention Sinks:** `[0, sink_hi)` (only when `sink_tokens > 0` and disconnected from the window)
     2. **Left window boundary:** `[win_start, kv_full_start)`
     3. **Right diagonal / causal boundary:** `[kv_full_end, kv_end)`
   - The **dead gap `[sink_hi, win_start)`** between Attention Sinks and the Sliding Window is **never loaded from DRAM and never computed**, cutting 8K StreamingLLM latency from `28.71 ms` (PyTorch) down to `2.99 ms` (`9.61×`).

3. **Fast-math safe masking (`-1e35f` / `-1e20f`):**
   - Metal shaders compile with fast-math enabled by default (`-ffast-math`), where `-INFINITY - (-INFINITY)` produces `NaN` on fully masked rows (e.g., `Lq > Lk` with `bottom_right` alignment, or empty Varlen documents where `lk_doc == 0`).
   - Using finite sentinels `_MASK_VAL = -1e35f` and `_M_INIT = -1e20f` guarantees `exp2(-1e35f - (-1e20f)) == 0.0f` cleanly in IEEE/fast-math, and the epilogue zeros rows with `l == 0.0f`.

## Zero-Recompile Shader Caching & Runtime Metadata

All shape and masking parameters — `(B, H_q, H_kv, L_q, L_k, causal_mode, block_causal_size, causal_align, W_L, W_R, sink_tokens, is_varlen)` — are passed in a compact `int32[16]` metadata buffer cached via `@lru_cache` on MPS. Shader compilation is keyed solely on `(D_K, D_V, dtype, engine, masked)`:

- **34 benchmark runs** (Dense, Causal, Block-Causal across FP16 & BF16) compile only **14 unique Metal shaders** with **700 cache hits**.
- **20 SWA+Sink & Varlen runs** compile only **6 unique Metal shaders** with **414 cache hits**.
- In `flash_attention_varlen`, Q/K/V padding to a multiple of 64 is guarded so it only triggers if the **last non-empty document's** length is not 64-aligned, and `O` is never copied/padded — eliminating ~0.50 ms of redundant MPS copies.

## Optimization Trajectory

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/evolution-dark.svg">
  <img src="images/evolution-light.svg" width="880" alt="FlashAttention optimization trajectory on Apple M5 Max">
</picture>

| Stage | Key Architectural Change | `gqa-4k-d128` (FP16) | `mha-2k-d128` (FP16) | `sdxl-4k-d64` (FP16) | Speedup |
|---|---|---:|---:|---:|---:|
| **Stage 1** | Naive tiled scalar baseline in TileLang | 1.65 TF | 1.86 TF | 1.95 TF | 1.0× |
| **Stage 2** | Cooperative tensor `Q @ K^T` MMA (Metal 4) | 3.80 TF | 4.50 TF | 5.03 TF | 2.3× |
| **Stage 3** | Zero-SMEM / zero-barrier warp-independent layout | 8.01 TF | 7.65 TF | 7.37 TF | 4.9× |
| **Stage 4** | Register-resident pre-scaled `Q` and `O` accumulators | 20.52 TF | 16.73 TF | 16.58 TF | 12.4× |
| **Stage 5** | Hybrid MPP with 2-warp `Q @ K^T` + `P_smem` | 41.37 TF | 29.42 TF | 26.10 TF | 25.1× |
| **Stage 6** | **4-warp MPP (`execution_simdgroups<4>`) + HW `reduce_rows` + Dual-Engine** | **53.61 TF** | **43.20 TF** | **43.70 TF** | **32.5×** |

At **53.61 TFLOPS**, Hari's FlashAttention sustains **89.5% of M5 Max's measured MAMF GEMM peak (59.9 TF)** and **~79% of theoretical dense MMA peak (~66–70 TF)** while performing full FP32 online softmax and DRAM streaming.
