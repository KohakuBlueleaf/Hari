# Hari

### High-performance Metal 3 & Metal 4 operator library for Apple Silicon

**Hari** is a GPU operator library for Apple Silicon — combining **Metal 4 Neural Accelerator** compute kernels (M5+) with **Metal 3 portable** memory-bound DiT & Video-VAE kernels (**M1–M5**), built with [TileLang](https://github.com/tile-ai/tilelang) and Metal Performance Primitives.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/teaser-dark.svg">
  <img src="docs/images/teaser-light.svg" width="1040" alt="Hari on Apple M5 Max: 40-Core Metal 4 GPU grid with Unified Memory and SLC on the left, zoomed single GPU core 4-warp Metal 4 pipeline on the right, and sustained full-chip TFLOPS efficiency and speedups below.">
</picture>

Hari covers two complementary operator tiers — all zero-recompile and exportable to standalone MSL via `ShaderExportSpec` (zero TileLang dependency at inference time):

- **Metal 4 (M5+):** Dual-engine **FP16 & BF16 FlashAttention** (Dense, Token-Causal `bottom_right`/`top_left`, Block-Causal `P >= 1`, Sliding Window + Attention Sinks / StreamingLLM, Varlen Document Packing, MHA/GQA, asymmetric DeepSeek MLA `192/128` & `576/512`), **native INT8 W8A8 Linear** (`int8_linear`, `int8_linear_modulated`, `int8_linear_rms_modulated`, `mm_int8` — **89.8 TOPS**, 1.43× faster than BF16 `F.linear`), on-the-fly SMEM-dequant **NVFP4 / MXFP8 / FP8** MPP GEMM, and cooperative-tensor **GEMM**.
- **Metal 3 (M1–M5):** Zero-recompile DiT, Video-VAE & Quantization kernels — **RMSNorm / LayerNorm**, **AdaLN / RMS-AdaLN**, **RMS Gated Residual**, **GroupNorm3D + SiLU + Causal Reflect/Zero Pad** (`channels_last_3d`), all **16 RoPE & fused RMS-RoPE** variants, **FP8 (`e4m3fn` & `e5m2`) / MXFP8 (`e8m0fnu`) / NVFP4 (block-16 E2M1) / INT8** quantize & dequantize, **SwiGLU (`silu_mul`)**, **Softmax**, **Metal 3 GEMM**, and **Elementwise** primitives.

Measured on Apple M5 Max (`Mac17,7`, 40-core GPU, 128 GB Unified Memory / 614 GB/s, macOS 26.7.1, Xcode 26 SDK, `tilelang==0.1.16`, `torch==2.15.0`):

| Operator / Workload | Tier | Shape / Config | Dtype | Baseline (PyTorch / Eager) | **Hari** | Speedup |
|---|---|---|---|---:|---:|---:|
| **Dense Attention** | Metal 4 | `2×32/8 × 4096 × 4096 (D=128)` | FP16 / BF16 | 50.25 / 50.27 TF | **53.61 / 53.13 TF** | **1.07× / 1.06×** |
| **Causal Attention (D=64)** | Metal 4 | `1×16/16 × 4096 × 4096 (D=64)` | FP16 / BF16 | 38.31 / 37.90 TF | **43.49 / 41.72 TF** | **1.14× / 1.10×** |
| **Block-Causal (`P=128`)** | Metal 4 | `2×32/8 × 4096 × 4096 (D=128)` | FP16 / BF16 | 20.05 / 19.23 TF | **52.65 / 48.68 TF** | **2.63× / 2.53×** |
| **DeepSeek MLA Causal** | Metal 4 | `2×16/16 × 2048 × 2048 (192/128)` | FP16 / BF16 | 3.48 / 3.48 TF | **36.65 / 35.43 TF** | **10.54× / 10.18×** |
| **StreamingLLM (`SWA+Sink4`)** | Metal 4 | `2×16/16 × 2048 × 2048 (192/128)` | FP16 / BF16 | 12.25 / 12.25 ms | **0.93 / 0.95 ms** | **13.20× / 12.85×** |
| **Varlen 8-doc MLA / D64** | Metal 4 | Packed `4096` tokens, single call | FP16 | 4.00 / 0.47 ms | **0.78 / 0.30 ms** | **5.14× / 1.54×** |
| **FP16 GEMM (M4 vs M3)** | Metal 4 | `4096 × 4096 × 4096` | FP16 | 57.40 TF (M3: 14.65) | **48.48 TF** (`1024³`: **1.10× PT**) | **3.31× vs M3** |
| **Fused RMS-AdaLN** | Metal 3 | `1×4096×3072` (Flux DiT) | FP16 / BF16 | 1.81 / 1.81 ms | **0.107 / 0.098 ms** (`512.5 GB/s`) | **16.93× / 18.43×** |
| **Fused AdaLN** | Metal 3 | `1×4096×3072` (Flux DiT) | FP16 / BF16 | 0.98 / 0.98 ms | **0.099 / 0.103 ms** (`510.7 GB/s`) | **9.92× / 9.47×** |
| **Fused RMS Gated Residual** | Metal 3 | `1×4096×3072` (Flux/Wan) | FP16 / BF16 | 0.69 / 0.68 ms | **0.166 / 0.167 ms** (`455.0 GB/s`) | **4.14× / 4.09×** |
| **LayerNorm** | Metal 3 | `1×4096×3072` | FP16 / BF16 | 0.123 / 0.123 ms | **0.106 / 0.100 ms** (`503.6 GB/s`) | **1.16× / 1.23×** |
| **GroupNorm3D Stats** | Metal 3 | `1×256×9×64×64` (Video VAE) | FP16 / BF16 | 0.521 / 0.515 ms | **0.052 / 0.052 ms** (`365.1 GB/s`) | **10.08× / 9.87×** |
| **GroupNorm3D + SiLU + Pad** | Metal 3 | `1×128×17×64×64` (Causal Reflect) | FP16 / BF16 | 0.721 / 0.721 ms | **0.157 / 0.158 ms** (`363.0 GB/s`) | **4.60× / 4.58×** |
| **Apply RoPE (Paired)** | Metal 3 | `1×24×4096×128` (Flux) | FP16 / BF16 | 2.14 / 2.18 ms | **0.226 / 0.226 ms** (`463.7 GB/s`) | **9.46× / 9.63×** |
| **Fused RMS-RoPE (Packed QKV `_`)** | Metal 3 | `1×4096×[3×24]×128` in-place | FP16 / BF16 | 3.03 / 3.02 ms | **0.316 / 0.312 ms** (`336.2 GB/s`) | **9.61× / 9.69×** |
| **INT8 W8A8 Linear (`int8_linear`)** | Metal 4 | `4096×12288×3072` (Flux FFN) | BF16 | 9.01 ms (`BF16`: 4.94 ms) | **3.44 ms (`89.8 TOPS`)** | **2.62× ck / 1.43× BF16** |
| **INT8 Linear + RMSNorm + Mod** | Metal 4 | `4096×3072×3072` (Flux DiT) | BF16 | 3.34 ms (`BF16`: 1.35 ms) | **1.02 ms (`75.9 TOPS`)** | **3.28× ck / 1.32× BF16** |
| **NVFP4 Scaled MM (Large / Small M)** | M3 / M4 | `4096×12288×3072` / `64×12288×3072` | BF16 | 9.11 / 3.51 ms | **5.19 ms (`59.6 TF`) / 0.36 ms** | **1.75× / 9.87×** |
| **Dequant NVFP4 / Quant INT8 Row** | Metal 3 | `4096×3072` | BF16 | 0.99 / 0.74 ms | **0.078 / 0.072 ms** (`411 / 523 GB/s`) | **12.61× / 10.26×** |
| **Fused SwiGLU (`silu_mul`)** | Metal 3 | `16,777,216` elements | FP16 | 281.3 GB/s (0.36 ms) | **422.9 GB/s (0.24 ms)** | **1.50×** |

> **Hardware ceiling:** Apple M5 Max's 40 GPU cores with Metal 4 Neural Accelerators give **~66–70 TFLOPS** theoretical dense FP16/BF16 MMA peak; local MAMF GEMM sweeps peak at **58.8 TF FP16 / 59.9 TF BF16** median (**62.2 TF** max). Sustained **53.61 TF** in `hari.flash_attention` is **89.5% of achievable GEMM throughput**.

## Install

Requires Apple Silicon (`M1–M5`) and Python 3.12+. All **Metal 3** operators (Norm, AdaLN, GroupNorm3D, RoPE/RMS-RoPE, SwiGLU, Softmax, Elementwise, M3 GEMM) run across M1–M5; **Metal 4** operators (FlashAttention, M4 GEMM) require M5+ with macOS 26+ / Xcode 26 SDK. The distribution package is `hari-metal`; the Python module is `hari`.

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

# 3. Fused DiT / Video-VAE Metal 3 operators (M1–M5, zero-recompile)
x = torch.randn(1, 4096, 3072, device=device, dtype=dtype)
scale = torch.randn(1, 1, 3072, device=device, dtype=dtype)
shift = torch.randn(1, 1, 3072, device=device, dtype=dtype)
w = torch.ones(3072, device=device, dtype=dtype)

y_rms  = hari.rmsnorm(x, w, eps=1e-6)
y_ln   = hari.layernorm(x, w, eps=1e-5)
y_ada  = hari.adaln(x, scale, shift, eps=1e-6)
y_rada = hari.rms_adaln(x, scale, shift, eps=1e-6)
y_res  = hari.rms_gated_residual(x, w, residual=x, gate=scale, eps=1e-5)

# Fused 3D GroupNorm + SiLU + causal reflect/zero padding (Video VAE, channels_last_3d)
vid = torch.randn(1, 128, 17, 64, 64, device=device, dtype=dtype).contiguous(
    memory_format=torch.channels_last_3d
)
gn_w = torch.ones(128, device=device, dtype=dtype)
gn_b = torch.zeros(128, device=device, dtype=dtype)
vid_out = hari.group_norm_silu_pad3d(vid, gn_w, gn_b, num_groups=32, eps=1e-6, pad=(1, 1, 1, 1, 2))

# Fused RMSNorm + RoPE in-place on non-contiguous packed-QKV views (leaves V untouched)
qkv = torch.randn(1, 4096, 3 * 24, 128, device=device, dtype=dtype)
freqs = torch.randn(1, 4096, 1, 64, 2, 2, device=device, dtype=torch.float32)
qs, ks = torch.ones(128, device=device, dtype=dtype), torch.ones(128, device=device, dtype=dtype)
hari.rms_rope_(qkv[:, :, :24, :], qkv[:, :, 24:48, :], freqs, qs, ks)

# 4. P2 Quantization: FP8 (E4M3FN/E5M2), MXFP8 (E8M0), NVFP4 & 89.8 TOPS Metal 4 INT8 Linear
w_bf = torch.randn(3072, 3072, device=device, dtype=dtype)
w_i8, w_scale = hari.quantize_int8_tensorwise(w_bf)
y_i8 = hari.int8_linear(x, w_i8, w_scale, out_dtype=dtype)                           # Metal 4 MPP W8A8
y_i8_mod = hari.int8_linear_rms_modulated(x, w, 1e-6, scale, w_i8, w_scale)          # Fused RMS+Mod+INT8

ts = (w_bf.abs().max().float() / (6.0 * 448.0)).clamp(min=1e-6)
q_nv4, s_nv4 = hari.quantize_nvfp4(w_bf, ts)                                         # Block-16 E2M1 + swizzled FP8
w_dq = hari.dequantize_nvfp4(q_nv4, ts, s_nv4, output_type=dtype)                    # 411 GB/s Metal 3

q_mx, s_mx = hari.quantize_mxfp8(w_bf)                                               # Native e8m0fnu on MPS!
y_mx = hari.scaled_mm_mxfp8(q_mx, q_mx, s_mx, s_mx, out_dtype=dtype)

# 5. General-purpose & Metal 4 GEMM / Activation / Reduction primitives
y_prob = hari.softmax(x.reshape(-1, 3072))
y_act  = hari.silu_mul(x, x)
y_mm   = hari.gemm(torch.randn(2048, 2048, device=device, dtype=torch.float16),
                   torch.randn(2048, 2048, device=device, dtype=torch.float16))

# 6. Export any dynamic kernel to standalone MSL JSON (reload without TileLang)
from hari.ops.norm import compile_adaln_kernel
from hari.runtime import MetalDynamicKernel, ShaderExportSpec

spec = compile_adaln_kernel("bfloat16", subtract_mean=False).export_spec()
reloaded = MetalDynamicKernel.from_spec(ShaderExportSpec.from_dict(spec.to_dict()))
```

### Operator Coverage

| Operator Family | Tier | Zero-Recompile | Pure-MSL Export | Functional API | Hardware / Kernel Highlights |
|---|---|---:|---:|---|---|
| **Attention** (`hari.ops.attention`) | Metal 4 (M5+) | Yes | Yes | `flash_attention`, `flash_attention_varlen` | Dual-engine FP16 & BF16; Dense, Causal (`bottom_right` / `top_left`), Block-Causal, SWA + `sink_tokens`, Varlen packing, MHA/GQA, asymmetric DeepSeek MLA (`192/128`, `576/512`) |
| **Norm & Modulation** (`hari.ops.norm`) | Metal 3 (M1–M5) | Yes | Yes | `rmsnorm`, `layernorm`, `adaln`, `rms_adaln`, `rms_gated_residual` | Vec4-coalesced `simd_sum` row kernels; up to **533 GB/s** (**18.4×** `rms_adaln`, **9.9×** `adaln`, **4.1×** `rms_gated_residual`, **1.23×** `layernorm`) |
| **GroupNorm3D** (`hari.ops.norm`) | Metal 3 (M1–M5) | Yes | Yes | `group_norm_stats3d`, `group_norm_silu_pad3d`, `group_norm_silu_pad3d_out` | 2-stage coalesced spatial-split stats (**10.1×**) + 3D-grid `w_tile=16` hoisted-FMA GroupNorm+SiLU+reflect/zero pad (**4.6×**), `channels_last_3d` / `NCDHW`, row-strip `stats`, `out` frame views |
| **RoPE & RMS-RoPE** (`hari.ops.rope`) | Metal 3 (M1–M5) | Yes | Yes | `apply_rope{1,}{_,}`, `apply_rope_split_half{1,}{_,}`, `rms_rope{1,}{_,}`, `rms_rope_split_half{1,}{_,}` (16 ops) | 4-warp / 0-SMEM / 0-barrier strided kernels; native packed-QKV in-place (**9.7×**), GQA, partial `rot_dim`, 2D–6D `freqs_cis` broadcast, overlap & autograd safety checks |
| **Quantization — FP8 & MXFP8** (`hari.ops.quant`) | Metal 3 + M4 | Yes | Yes | `quantize_per_tensor_fp8`, `dequantize_per_tensor_fp8`, `quantize_mxfp8`, `dequantize_mxfp8`, `scaled_mm_fp8`, `scaled_mm_mxfp8` | Bit-exact IEEE E4M3FN, **E5M2**, and **MXFP8 E8M0** via zero-copy `uint8` views (unlocks formats PyTorch MPS lacks); up to **489 GB/s** (**3.8×**) & **58.1 TF** `scaled_mm_mxfp8` |
| **Quantization — NVFP4** (`hari.ops.quant`) | Metal 3 + M4 | Yes | Yes | `quantize_nvfp4`, `dequantize_nvfp4`, `scaled_mm_nvfp4` | 0-SMEM half-warp butterfly E2M1 RTNE quantizer + fused `SWIZZLE_32_4_4` dequantizer (**411 GB/s**, **12.6×**); auto-dispatched Metal 4 SMEM-dequant (**9.9×** small-M, 0 temp RAM) & **59.6 TF** large-M |
| **Quantization — INT8 W8A8** (`hari.ops.quant`) | Metal 3 + M4 | Yes | Yes | `quantize_int8_rowwise`, `quantize_int8_tensorwise`, `dequantize_int8_simple`, `mm_int8`, `int8_linear`, `int8_linear_modulated`, `int8_linear_rms_modulated` | **523 GB/s** rowwise quantizer (**10.3×**) w/ fused `rms_norm`/`gelu_tanh`/`swiglu`/`situ`/`modulation`; **89.8 TOPS** Metal 4 MPP `int8×int8→int32` w/ 0 weight copy & fused scale/bias/residual epilogue (**1.43× native BF16**) |
| **GEMM** (`hari.ops.gemm`) | Metal 4 / M3 | Static | — | `gemm` | Metal 4 cooperative tensor direct GG (`mpp::tensor_ops::matmul2d`) & Metal 3 `simdgroup_matrix` SS |
| **Activations** (`hari.ops.activation`) | Metal 3 (M1–M5) | Static | — | `silu_mul` | Fused SwiGLU (`silu(gate) * up`) in single DRAM pass (**422.9 GB/s**, **1.50×** PyTorch) |
| **Reductions** (`hari.ops.reduction`) | Metal 3 (M1–M5) | Static | — | `softmax` | Numerically stable 3-pass threadgroup tree Softmax (**304.4 GB/s**, **1.13×** PyTorch) |
| **Elementwise** (`hari.ops.elementwise`) | Metal 3 (M1–M5) | Static | — | `vector_add` | Tiled FP32/FP16 vector addition (**471.7 GB/s**, 77% of 614 GB/s peak) |

## Architecture

Hari cleanly separates shared Metal 4 runtime infrastructure (`hari.runtime`) from modular operator families (`hari.ops`). Inside `hari.ops.attention`, FlashAttention dispatches automatically between two specialized Metal 4 engines depending on `D_V`, sharing a single `@lru_cache` runtime metadata protocol so changing sequence lengths, batch sizes, head counts, or masking modes triggers **zero shader recompilation**:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.svg">
  <img src="docs/images/architecture-light.svg" width="940" alt="Dual-Engine Metal 4 FlashAttention Architecture and 3-Segment Scheduling">
</picture>

- **Engine A (`engine_tilelang.py`, `D_V <= 64` or `D_V = 96`) — Pure TileLang 0-SMEM / 0-Barrier:** Keeps `Q` pre-scaled and `O` resident in warp cooperative-tensor registers (`__pct_c2/c3`), runs 4-lane `simd_shuffle_xor` online softmax, uses **0 bytes of threadgroup memory** and **0 barriers**, and serves all masking modes from a single compiled shader.
- **Engine B (`engine_mpp.py`, `D_V >= 128`, `128 | D_V`) — Metal 4 Native Hybrid MPP:** Runs 4 warps (128 threads, `BM=64, BN=64`) with per-warp `execution_simdgroup` `Q @ K^T` into FP32 cooperative registers (**0 B `S_smem`**), hardware `mpp::tensor_ops::reduce_rows` for exact FP32 online softmax, `8 KB P_smem`, and cooperative 4-warp `execution_simdgroups<4>` `P @ V` directly into distributed FP32 `cO`. Precomputes a `256 B` `row_min_k / row_max_k` table once per threadgroup (0 divisions in hot loops) and exploits online-softmax commutativity to run a branch-free interior loop followed by a compact 3-segment boundary/sink loop.

Full design details are in [docs/architecture.md](docs/architecture.md). To add a new operator family to `hari.ops`, see [docs/adding-an-op.md](docs/adding-an-op.md).

## Benchmarks

### 1. FlashAttention Scaling vs Sequence Length (FP16 & BF16)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/seqlen-dark.svg">
  <img src="docs/images/seqlen-light.svg" width="920" alt="Hari Metal 4 FlashAttention Throughput vs Sequence Length (Dense, Causal, Block-Causal, SWA+Sink)">
</picture>

### 2. FlashAttention Scaling vs Head Dimension (Including DeepSeek MLA 192/128)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/headdim-dark.svg">
  <img src="docs/images/headdim-light.svg" width="920" alt="Hari Metal 4 FlashAttention Throughput vs Head Dimension (64, 96, 128, 192/128 MLA, 256)">
</picture>

<details>
<summary>Full verified Attention tables (Dense, Causal, Block-Causal, SWA+Sink & Varlen; FP16 & BF16)</summary>

#### Dense, Causal & Block-Causal

| Case | Shape `(B×Hq/Hkv×Lq×Lk (Dk/Dv))` | FP16 PT | **FP16 Hari** | FP16 × | BF16 PT | **BF16 Hari** | BF16 × | Max Err (FP16 / BF16) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `dense:sdxl-4k-d64` | `1×10/10×4096×4096 (64/64)` | 43.55 TF | **42.41 TF** | 0.97× | 45.54 TF | **41.91 TF** | 0.92× | `3.1e-5` / `1.2e-4` |
| `dense:mha-2k-d128` | `2×16/16×2048×2048 (128/128)` | 41.19 TF | **42.53 TF** | **1.03×** | 41.58 TF | **43.01 TF** | **1.03×** | `3.1e-5` / `2.4e-4` |
| `dense:gqa-4k-d128` | `2×32/8×4096×4096 (128/128)` | 50.25 TF | **53.05 TF** | **1.06×** | 50.27 TF | **53.13 TF** | **1.06×** | `3.1e-5` / `2.4e-4` |
| `dense:mha-4k-d256` | `1×16/16×4096×4096 (256/256)` | 15.74 TF | **33.96 TF** | **2.16×** | 15.18 TF | **33.57 TF** | **2.21×** | `3.1e-5` / `2.4e-4` |
| `dense:mla-2k-192x128` | `2×16/16×2048×2048 (192/128)` | 8.29 TF | **42.19 TF** | **5.09×** | 8.32 TF | **42.50 TF** | **5.11×** | `3.1e-5` / `2.4e-4` |
| `causal:mha-4k-d64` | `1×16/16×4096×4096 (64/64)` | 38.31 TF | **43.49 TF** | **1.14×** | 37.90 TF | **41.72 TF** | **1.10×** | `9.8e-4` / `3.9e-3` |
| `causal:mha-2k-d128` | `2×16/16×2048×2048 (128/128)` | 34.49 TF | **33.51 TF** | 0.97× | 31.35 TF | **33.58 TF** | **1.07×** | `4.9e-4` / `7.8e-3` |
| `causal:gqa-4k-d128` | `2×32/8×4096×4096 (128/128)` | 49.50 TF | **47.87 TF** | 0.97× | 49.28 TF | **47.69 TF** | 0.97× | `9.8e-4` / `7.8e-3` |
| `causal:gqa-8k-d128` | `1×32/8×8192×8192 (128/128)` | 51.24 TF | **50.24 TF** | 0.98× | 51.06 TF | **49.71 TF** | 0.97× | `4.9e-4` / `7.8e-3` |
| `causal:chunk-512x4k` | `2×32/8×512×4096 (128/128)` | 28.25 TF | **36.41 TF** | **1.29×** | 29.39 TF | **36.21 TF** | **1.23×** | `3.1e-5` / `2.4e-4` |
| `causal:mha-4k-d256` | `1×16/16×4096×4096 (256/256)` | 12.33 TF | **31.74 TF** | **2.57×** | 12.37 TF | **31.92 TF** | **2.58×** | `9.8e-4` / `7.8e-3` |
| `causal:mla-2k-192x128` | `2×16/16×2048×2048 (192/128)` | 3.48 TF | **36.65 TF** | **10.54×** | 3.48 TF | **35.43 TF** | **10.18×** | `9.8e-4` / `7.8e-3` |
| `blk128:gqa-4k-d128` | `2×32/8×4096×4096 (128/128)` | 20.05 TF | **52.65 TF** | **2.63×** | 19.23 TF | **48.68 TF** | **2.53×** | `1.2e-4` / `9.8e-4` |
| `blk64:gqa-4k-d128` | `2×32/8×4096×4096 (128/128)` | 19.74 TF | **52.21 TF** | **2.64×** | 20.17 TF | **52.19 TF** | **2.59×** | `2.4e-4` / `2.0e-3` |
| `blk32:gqa-4k-d128` | `2×32/8×4096×4096 (128/128)` | 16.16 TF | **46.20 TF** | **2.86×** | 17.85 TF | **44.11 TF** | **2.47×** | `2.4e-4` / `2.0e-3` |
| `blk64:mha-4k-d64` | `1×16/16×4096×4096 (64/64)` | 16.98 TF | **41.15 TF** | **2.42×** | 17.97 TF | **45.16 TF** | **2.51×** | `1.2e-4` / `9.8e-4` |
| `blk64:mla-2k-192x128` | `2×16/16×2048×2048 (192/128)` | 3.67 TF | **38.60 TF** | **10.53×** | 3.67 TF | **39.84 TF** | **10.85×** | `2.4e-4` / `2.0e-3` |

#### Sliding Window + Attention Sinks & Varlen Document Packing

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

### 3. P1 Metal 3 DiT & Video-VAE Kernels (BF16 & FP16, M1–M5 Portable)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/p1-ops-dark.svg">
  <img src="docs/images/p1-ops-light.svg" width="920" alt="Hari P1 Metal 3 DiT and Video-VAE Effective Memory Bandwidth and Speedup on Apple M5 Max (BF16)">
</picture>

<details>
<summary>Full verified P1 Metal 3 table (Norm, AdaLN, GroupNorm3D & RoPE / RMS-RoPE; FP16 & BF16, repeats=10)</summary>

| Operator | Shape | Baseline | FP16 Ref | **FP16 Hari** | FP16 × | BF16 Ref | **BF16 Hari** | BF16 × | Hari GB/s (BF16) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `rmsnorm` | `1×4096×3072` | `F.rms_norm` | 0.094 ms | **0.094 ms** | 0.99× | 0.091 ms | **0.098 ms** | 0.92× | 513.5 |
| `rmsnorm` | `1×4096×5120` | `F.rms_norm` | 0.171 ms | **0.181 ms** | 0.95× | 0.174 ms | **0.182 ms** | 0.95× | 459.9 |
| `layernorm` | `1×4096×3072` | `F.layer_norm` | 0.123 ms | **0.106 ms** | **1.16×** | 0.123 ms | **0.100 ms** | **1.23×** | 503.6 |
| `adaln` | `1×4096×3072` | `ck-eager` | 0.978 ms | **0.099 ms** | **9.92×** | 0.978 ms | **0.103 ms** | **9.47×** | 487.7 |
| `rms_adaln` | `1×4096×3072` | `ck-eager` | 1.807 ms | **0.107 ms** | **16.93×** | 1.810 ms | **0.098 ms** | **18.43×** | 512.5 |
| `rms_adaln` | `1×4096×5120` | `ck-eager` | 2.965 ms | **0.185 ms** | **16.01×** | 2.969 ms | **0.184 ms** | **16.14×** | 456.1 |
| `rms_gated_residual` | `1×4096×3072` | `ck-eager` | 0.687 ms | **0.166 ms** | **4.14×** | 0.683 ms | **0.167 ms** | **4.09×** | 452.5 |
| `group_norm_stats3d` | `1×128×17×64×64` | `ck-eager` | 0.489 ms | **0.056 ms** | **8.74×** | 0.487 ms | **0.084 ms** | **5.76×** | 211.1 |
| `group_norm_stats3d` | `1×256×9×64×64` | `ck-eager` | 0.521 ms | **0.052 ms** | **10.08×** | 0.515 ms | **0.052 ms** | **9.87×** | 362.0 |
| `group_norm_silu_pad3d` | `1×128×17×64×64` | `ck-eager` | 0.721 ms | **0.157 ms** | **4.60×** | 0.721 ms | **0.158 ms** | **4.58×** | 360.9 |
| `group_norm_silu_pad3d` | `1×256×9×64×64` | `ck-eager` | 0.670 ms | **0.162 ms** | **4.13×** | 0.669 ms | **0.161 ms** | **4.16×** | 359.6 |
| `apply_rope` | `1×24×4096×128` | `ck-eager` | 2.140 ms | **0.226 ms** | **9.46×** | 2.179 ms | **0.226 ms** | **9.63×** | 463.7 |
| `apply_rope_split_half` | `1×24×4096×128` | `ck-eager` | 2.321 ms | **0.250 ms** | **9.30×** | 2.334 ms | **0.250 ms** | **9.33×** | 419.4 |
| `rms_rope` | `1×24×4096×128` | `ck-eager` | 2.361 ms | **0.337 ms** | **7.01×** | 2.364 ms | **0.325 ms** | **7.28×** | 322.9 |
| `rms_rope_split_half` | `1×24×4096×128` | `ck-eager` | 2.524 ms | **0.329 ms** | **7.67×** | 2.527 ms | **0.318 ms** | **7.94×** | 329.6 |
| `rms_rope_` (packed QKV) | `1×4096×[3×24]×128` | `ck-eager` | 3.034 ms | **0.316 ms** | **9.61×** | 3.022 ms | **0.312 ms** | **9.69×** | 336.2 |

</details>

### 4. P2 Quantization (FP8 / MXFP8 / NVFP4 / INT8 W8A8)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/p2-quant-dark.svg">
  <img src="docs/images/p2-quant-light.svg" width="920" alt="Hari P2 Quantization Bandwidth and Metal 4 INT8 W8A8, NVFP4, MXFP8 Throughput on Apple M5 Max">
</picture>

<details>
<summary>Full verified P2 Quantization table (Apple M5 Max · BF16 · FP8 / MXFP8 / NVFP4 / INT8 W8A8)</summary>

| Operator | Shape | Tier | Baseline | Ref | **Hari** | Metric | Speedup |
|---|---|---|---|---:|---:|---:|---:|
| `quantize_per_tensor_fp8` | `4096×3072` | Metal 3 | `ck-eager` | 0.295 ms | **0.077 ms** | 488.9 GB/s | **3.82×** |
| `dequantize_per_tensor_fp8` | `4096×3072` | Metal 3 | `ck-eager` | 0.193 ms | **0.081 ms** | 464.8 GB/s | **2.38×** |
| `quantize_mxfp8` | `4096×3072` | Metal 3 | *(MPS unsupported)* | — | **0.173 ms** | 220.6 GB/s | **native MPS** |
| `dequantize_mxfp8` | `4096×3072` | Metal 3 | *(MPS unsupported)* | — | **0.111 ms** | 342.7 GB/s | **native MPS** |
| `quantize_nvfp4` | `4096×3072` | Metal 3 | — | — | **0.264 ms** | 122.3 GB/s | bit-exact |
| `dequantize_nvfp4` | `4096×3072` | Metal 3 | `ck-eager` | 0.989 ms | **0.078 ms** | 411.3 GB/s | **12.61×** |
| `quantize_int8_rowwise` | `4096×3072` | Metal 3 | `ck-eager` | 0.741 ms | **0.072 ms** | 522.7 GB/s | **10.26×** |
| `int8_linear` | `4096×3072×3072` | Metal 4 | `ck-eager` / `BF16` | 2.857 / 1.346 ms | **1.014 ms** | **76.24 TOPS** | **2.82× / 1.33×** |
| `int8_linear_rms_modulated` | `4096×3072×3072` | Metal 4 | `ck-eager` / `BF16` | 3.338 / 1.346 ms | **1.019 ms** | **75.87 TOPS** | **3.28× / 1.32×** |
| `int8_linear` | `4096×12288×3072` | Metal 4 | `ck-eager` / `BF16` | 9.006 / 4.938 ms | **3.444 ms** | **89.79 TOPS** | **2.62× / 1.43×** |
| `int8_linear` (decode) | `64×12288×3072` | Metal 4 | `ck-eager` / `BF16` | 0.970 / 0.221 ms | **0.149 ms** | **32.50 TOPS** | **6.52× / 1.48×** |
| `scaled_mm_nvfp4` | `4096×3072×3072` | M3+MPS | `ck-eager` | 3.123 ms | **1.462 ms** | **52.87 TF** | **2.14×** |
| `scaled_mm_nvfp4` | `4096×12288×3072` | M3+MPS | `ck-eager` | 9.108 ms | **5.190 ms** | **59.58 TF** | **1.75×** |
| `scaled_mm_nvfp4` (decode) | `64×12288×3072` | Metal 4 | `ck-eager` | 3.507 ms | **0.355 ms** | **13.59 TF** | **9.87×** |
| `scaled_mm_mxfp8` | `4096×12288×3072` | M3+MPS | *(MPS unsupported)* | — | **5.322 ms** | **58.11 TF** | **93% BF16** |

</details>

### 5. Primitives Scaling: GEMM (vs N) & RMSNorm / Softmax (vs Hidden Dim D)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/primitives-dark.svg">
  <img src="docs/images/primitives-light.svg" width="920" alt="Hari GEMM, RMSNorm and Softmax Scaling Line Plots on Apple M5 Max">
</picture>

## Key TileLang `0.1.16` + Metal 4 Findings

Full technical notes are in [docs/tilelang-metal4-notes.md](docs/tilelang-metal4-notes.md):

1. **Native BF16 codegen & safe-access patch:** TileLang `0.1.16`'s `codegen_metal.cc` hardcodes `<half, half, float>` for cooperative tensor inputs and `LegalizeSafeMemoryAccess` emits `0.0h` fallback literals for `bfloat16` dynamic buffers; `hari.runtime.MetalDynamicKernel` patches cooperative tensor types to `<bfloat, bfloat, float>` and passes `tl.disable_safe_memory_legalize=True` via TVM `PassContext` so BF16 compiles cleanly and runs at full native Neural Accelerator & DRAM bandwidth speed.
2. **`SplitHostDevice` buffer reordering & dead-parameter elimination:** TVM can both reorder `[[ buffer(i) ]]` bindings and drop unused optional buffers (e.g., `has_bias=False`) relative to the Python signature; `hari.runtime.MetalKernelRunner` / `MetalDynamicKernel` computes an exact subset permutation once at compile time and serializes it inside `ShaderExportSpec`.
3. **Avoid nested `T.if_then_else` in unrolled TIR loops:** Materializing per-warp loop bounds into `T.alloc_local` slots avoids exponential AST blowup in TVM `Simplify` (dropping Engine A compile time from >240s to `1.35s`).
4. **Known `0.1.16` Metal gaps:** `tl.reduce` (`T.reduce_sum`/`max`) is not yet registered for Metal (solved via hardware `T.call_extern("float32", "simd_sum", ...)` + tree/shuffle reductions), and mixing `metal.cooperative_tensor` with `T.alloc_shared` hits `MergeSharedMemoryAllocations` (solved via the Engine A / Engine B split).

## Repository Map

```text
.
├── pyproject.toml                   # Distribution metadata (hari-metal v0.2.0 -> import hari)
├── src/hari/
│   ├── __init__.py                  # Top-level functional API + cache isolation
│   ├── runtime/                     # Shared Metal 3 & Metal 4 runtime used by all operators
│   │   ├── cache.py                 # Repo-local TILELANG_CACHE_DIR isolation
│   │   ├── device.py                # Apple Silicon / Metal 3/4 / MPP int4 detection, SystemInfo
│   │   ├── meta.py                  # LRU MPS int32/fp32 meta buffers + prep_adaln_modulation
│   │   └── metal.py                 # MetalKernelRunner, MetalDynamicKernel, ShaderExportSpec
│   ├── ops/                         # Modular operator families (add new ops here)
│   │   ├── attention/               # Dual-Engine Metal 4 FlashAttention
│   │   │   ├── common.py            # Shared constants, MSL macros, window normalization
│   │   │   ├── engine_tilelang.py   # Engine A: Pure TileLang 0-SMEM / 0-Barrier (D_V <= 64, 96)
│   │   │   ├── engine_mpp.py        # Engine B: Metal 4 Hybrid MPP 4-warp + reduce_rows (D_V >= 128)
│   │   │   └── dispatch.py          # Zero-recompile dispatch, masking, SWA+Sink & Varlen packing
│   │   ├── norm/                    # Metal 3 zero-recompile Normalization, AdaLN & GroupNorm3D
│   │   │   ├── rowwise.py           # rmsnorm, layernorm, adaln, rms_adaln, rms_gated_residual
│   │   │   └── group_norm3d.py      # group_norm_stats3d, group_norm_silu_pad3d(_out)
│   │   ├── rope.py                  # All 16 RoPE & fused RMS-RoPE ops (strided / in-place / GQA)
│   │   ├── quant/                   # P2 Quantization (Metal 3 M1–M5 + Metal 4 MPP M5+)
│   │   │   ├── fp8.py               # Per-tensor FP8 (E4M3FN/E5M2), MXFP8 (E8M0) & scaled_mm_*
│   │   │   ├── nvfp4.py             # Block-16 E2M1 NVFP4 quant/dequant & scaled_mm_nvfp4
│   │   │   └── int8.py              # Row/tensor INT8 quant/dequant, mm_int8 & 89.8 TOPS int8_linear*
│   │   ├── gemm.py                  # gemm() — Metal 4 cooperative tensor GG & Metal 3 SS
│   │   ├── activation.py            # silu_mul() — Fused SwiGLU
│   │   ├── reduction.py             # softmax() — Numerically stable row-wise Softmax
│   │   └── elementwise.py           # vector_add() — Bandwidth-bound elementwise
│   └── bench/
│       └── harness.py               # Verification, MPS timing, Rich table & JSON export
├── benchmarks/
│   ├── attention.py                 # FlashAttention benchmark suite (--mode, --dtype, --json)
│   ├── p1_ops.py                    # P1 Metal 3 DiT & VAE benchmark suite (--suite, --dtypes, --repeats)
│   ├── p2_quant.py                  # P2 Quantization & W8A8/NVFP4/MXFP8 benchmark suite
│   ├── sweep.py                     # Sequence-length & head-dimension scaling sweeps
│   ├── primitives.py                # Elementwise, Norm, Reduction & GEMM benchmarks
│   └── inspect_msl.py               # Dump generated MSL for primitives, P1/P2 kernels & Engine A / B
├── docs/
│   ├── architecture.md              # Dual-Engine architecture & 3-segment scheduling
│   ├── adding-an-op.md              # Contributor guide: adding a new operator to hari.ops
│   ├── tilelang-metal4-notes.md     # M5 Max MAMF ceiling & TileLang 0.1.16 Metal 4 notes
│   └── images/                      # Stdlib-only dual-theme SVG generators + 14 SVGs
└── tests/
    ├── test_env.py                  # Metal 4 / MPS / TileLang environment checks
    ├── test_runtime_export.py       # P0 meta buffers, capabilities & pure-MSL ShaderExportSpec
    ├── test_functional_api.py       # High-level hari.* functional API tests
    ├── test_attention.py            # 124 tests: Dense/Causal/Block/SWA+Sink/Varlen/zero-recompile
    ├── test_norm.py                 # 128 tests: RMSNorm/LayerNorm/AdaLN/Residual/GroupNorm3D
    ├── test_rope.py                 # 159 tests: all 16 RoPE/RMS-RoPE ops, packed QKV, GQA, safety
    ├── test_quant.py                # 74 tests: FP8/MXFP8/NVFP4/INT8, Metal 4 MPP linear & export
    ├── test_gemm.py                 # Metal 3 & Metal 4 GEMM tests
    ├── test_reduction.py            # RMSNorm & Softmax kernel tests
    └── test_elementwise.py          # Vector Add & SwiGLU kernel tests
```

## Reproducing

```bash
# Run the full 532-test FP16 & BF16 verification suite on MPS
.venv/bin/python -m pytest

# Benchmark P1 Metal 3 DiT & Video-VAE kernels (suites: all, norm, gn3d, rope)
.venv/bin/python benchmarks/p1_ops.py --suite all --dtypes fp16 bf16 --repeats 10 --json results/p1_ops.json

# Benchmark P2 Quantization & Metal 4 INT8 W8A8 / NVFP4 / MXFP8 linear
.venv/bin/python benchmarks/p2_quant.py --suite all --repeats 10 --json results/p2_quant.json

# Run sequence-length and head-dimension scaling sweeps
.venv/bin/python benchmarks/sweep.py --json results/sweep.json

# Benchmark FlashAttention (modes: dense, causal, block-causal, swa, varlen, swa-varlen, all)
.venv/bin/python benchmarks/attention.py --mode all --dtype both --json results/attention.json

# Benchmark primitives (elementwise, reduction, GEMM Metal 3 & Metal 4)
.venv/bin/python benchmarks/primitives.py --suite all --json results/primitives.json

# Inspect generated Metal Shading Language (MSL)
.venv/bin/python benchmarks/inspect_msl.py attn_engine_b --dtype bfloat16
.venv/bin/python benchmarks/inspect_msl.py rms_adaln --dtype bfloat16
.venv/bin/python benchmarks/inspect_msl.py rms_rope --dtype bfloat16
.venv/bin/python benchmarks/inspect_msl.py gn_silu_pad3d --dtype float16

# Regenerate all light/dark SVG figures (stdlib only, no matplotlib required)
.venv/bin/python docs/images/generate_all.py
```

Raw benchmark JSON outputs under `results/` are intentionally gitignored so the repository stays clean and lightweight.

## License

Apache-2.0. See [LICENSE](LICENSE).
