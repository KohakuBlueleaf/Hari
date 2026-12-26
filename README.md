# Hari

### High-performance Metal 3 & Metal 4 operator library for Apple Silicon

**Hari** is a GPU operator library for Apple Silicon built with [TileLang](https://github.com/tile-ai/tilelang) and Metal Performance Primitives — combining **Metal 4 Neural Accelerator** kernels (M5+) with **Metal 3** fused kernels (**M1–M5**). All dynamic kernels are zero-recompile and exportable to standalone MSL via `ShaderExportSpec` (zero TileLang runtime dependency at inference).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/teaser-dark.svg">
  <img src="docs/images/teaser-light.svg" width="1040" alt="Hari on Apple M5 Max: 40-Core Metal 4 GPU grid with Unified Memory and SLC on the left, zoomed single GPU core 4-warp Metal 4 pipeline on the right, and sustained full-chip TFLOPS efficiency and speedups below.">
</picture>

## Supported Operators

| Category | Tier | Operators |
|---|---|---|
| **Attention** | M3 / M4 | `flash_attention` (Dense, Causal, Block-Causal, SWA+Sinks, MHA/GQA/MLA, `key_padding_mask`, M3/M4), `flash_attention_varlen`, `flash_attention_decode` (`decode_gqa`), `tree_merge`, `write_paged_kv`, `paged_attention_decode`, `paged_attention_prefill`, `int8_attention`, `prequantize_int8_attention`, `na2d`, `na3d`, `window_attention`, `block_sparse_attention`, `vsa2_attn`, `sol_attn` |
| **Sparse MoE** | M3 / M4 | `moe_topk_router`, `moe_align_tokens`, `moe_ffn`, `moe_ffn_decode` (W4A16/W8A16/BF16), `moe_ffn_prefill` (M4 MPP W4A8/W4A16/W8A16/BF16) |
| **Conv1d & GDN** | Metal 3 | `causal_conv1d`, `causal_conv1d_step`, `causal_conv1d_varlen` (arbitrary dilation), `gdn_recurrent_step` (`fp32`/`bf16`/`int8` state, MTP multi-step), `gdn_chunk_prefill`, `gdn_rms_norm_gated` |
| **Norm & Modulation** | Metal 3 | `rmsnorm`, `layernorm`, `adaln`, `rms_adaln`, `rms_gated_residual`, `group_norm_stats3d`, `group_norm_silu_pad3d`, `group_norm_silu_pad3d_out` |
| **RoPE** | Metal 3 | `apply_rope{1,}{_,}`, `apply_rope_split_half{1,}{_,}`, `rms_rope{1,}{_,}`, `rms_rope_split_half{1,}{_,}` |
| **FP8 / MXFP8 / NVFP4** | M3 / M4 | `quantize_per_tensor_fp8`, `dequantize_per_tensor_fp8`, `scaled_mm_fp8`, `quantize_mxfp8`, `dequantize_mxfp8`, `scaled_mm_mxfp8`, `quantize_nvfp4`, `dequantize_nvfp4`, `scaled_mm_nvfp4` |
| **INT8 (W8A8 / W8A16)** | M3 / M4 | `quantize_int8_rowwise`, `quantize_int8_tensorwise`, `quantize_int8_groupwise`, `dequantize_int8_simple`, `dequantize_int8_groupwise`, `mm_int8`, `int8_linear`, `int8_linear_modulated`, `int8_linear_rms_modulated`, `w8a16_linear` |
| **INT4 (W4A16 / W4A8)** | M3 / M4 | `quantize_int4`, `dequantize_int4`, `w4a16_linear` (`int4_linear`), `w4a8_linear` |
| **Primitives** | M3 / M4 | `gemm`, `silu_mul`, `softmax`, `vector_add` |
| **Arch (`hari.arch.qwen4`)** | Metal 3 | `gated_residual_norm`, `gated_residual_read`, `gated_residual_write`, `gated_residual_write_norm`, `ple_ngram_hash_params`, `ple_ngram_hash_gather`, `ple_gate_fuse`, `qsa_compress_kv`, `qsa_indexer_topk`, `qsa_sparse_attention` *(explicit import; not re-exported at top-level `hari`)* |

## Install

Requires Apple Silicon (`M1–M5`) and Python 3.12+. All **Metal 3** operators run across M1–M5; **Metal 4** operators (FlashAttention, native MPP INT8/GEMM) require M5+ with macOS 26+ / Xcode 26 SDK. The distribution package is `hari-metal`; the Python module is `hari`.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python tilelang torch numpy pytest rich
uv pip install --python .venv/bin/python --no-deps -e .
```

In an editable checkout, `import hari` automatically isolates `TILELANG_CACHE_DIR` inside `.cache/tilelang` so compiled shaders don't pollute `~/.tilelang`.

## Usage

All operators take standard **PyTorch MPS** tensors (`torch.float16` / `torch.bfloat16`, plus `torch.float32` for norm/quant/elementwise ops):

```python
import torch
import hari

device = "mps"
dtype = torch.bfloat16  # or torch.float16

# 1. FlashAttention, Split-KV Decode, INT8 SageAttention, NA3D & Sparse Video Attention
q = torch.randn(2, 32, 4096, 128, device=device, dtype=dtype)
k = torch.randn(2, 8,  4096, 128, device=device, dtype=dtype)
v = torch.randn(2, 8,  4096, 128, device=device, dtype=dtype)

out = hari.flash_attention(q, k, v, is_causal=True)
out = hari.flash_attention(q, k, v, window_size=(512, 0), sink_tokens=4)
out_dec = hari.flash_attention_decode(q[:, :, :1], k, v)          # Metal 3 Split-KV GQA decode
out_i8 = hari.int8_attention(q, k, v)                             # Metal 4 72-TOPS INT8 SageAttention
out_sp = hari.vsa2_attn(q, k, v, top_k=16, compress_unselected=True)  # Block-sparse + pooled tail

# 2. Fused Norm, AdaLN, GroupNorm3D & RoPE (Metal 3, M1–M5)
x = torch.randn(1, 4096, 3072, device=device, dtype=dtype)
scale = torch.randn(1, 1, 3072, device=device, dtype=dtype)
shift = torch.randn(1, 1, 3072, device=device, dtype=dtype)
w = torch.ones(3072, device=device, dtype=dtype)

y = hari.rms_adaln(x, scale, shift, eps=1e-6)
y = hari.rms_gated_residual(x, w, residual=x, gate=scale, eps=1e-5)

vid = torch.randn(1, 128, 17, 64, 64, device=device, dtype=dtype).contiguous(
    memory_format=torch.channels_last_3d
)
vid_out = hari.group_norm_silu_pad3d(
    vid, torch.ones(128, device=device, dtype=dtype), torch.zeros(128, device=device, dtype=dtype),
    num_groups=32, eps=1e-6, pad=(1, 1, 1, 1, 2),
)

qkv = torch.randn(1, 4096, 3 * 24, 128, device=device, dtype=dtype)
freqs = torch.randn(1, 4096, 1, 64, 2, 2, device=device, dtype=torch.float32)
qs, ks = torch.ones(128, device=device, dtype=dtype), torch.ones(128, device=device, dtype=dtype)
hari.rms_rope_(qkv[:, :, :24, :], qkv[:, :, 24:48, :], freqs, qs, ks)

# 3. Quantization & Native INT8 / INT4 Linear (FP8 / MXFP8 / NVFP4 / INT8 / INT4)
w_bf = torch.randn(3072, 3072, device=device, dtype=dtype)
w_i8, w_scale = hari.quantize_int8_tensorwise(w_bf)
y_i8 = hari.int8_linear(x, w_i8, w_scale, out_dtype=dtype)
y_i8 = hari.int8_linear_rms_modulated(x, w, 1e-6, scale, w_i8, w_scale)

w_i8g, w_s8g = hari.quantize_int8_groupwise(w_bf, group_size=128)
y_w8a16 = hari.w8a16_linear(x, w_i8g, w_s8g, group_size=128)

w_i4, w_s4, w_z4 = hari.quantize_int4(w_bf, group_size=128, symmetric=False)
y_w4a16 = hari.w4a16_linear(x, w_i4, w_s4, w_z4, group_size=128)
w_i4_sym, w_s4_sym, _ = hari.quantize_int4(w_bf, group_size=None, symmetric=True)
y_w4a8 = hari.w4a8_linear(x, w_i4_sym, w_s4_sym, group_size=None)

ts = (w_bf.abs().max().float() / (6.0 * 448.0)).clamp(min=1e-6)
q_nv4, s_nv4 = hari.quantize_nvfp4(w_bf, ts)
w_dq = hari.dequantize_nvfp4(q_nv4, ts, s_nv4, output_type=dtype)

q_mx, s_mx = hari.quantize_mxfp8(w_bf)
y_mx = hari.scaled_mm_mxfp8(q_mx, q_mx, s_mx, s_mx, out_dtype=dtype)

# 4. Sparse MoE, Gated DeltaNet & Architecture-Specialized Ops (Qwen4)
tw, tids = hari.moe_topk_router(torch.randn(1, 256, device=device, dtype=dtype), top_k=8)
y_moe = hari.moe_ffn(
    x[:, :1, :2048], q_gu, q_dn, tw, tids,
    gate_up_scales=s_gu, down_scales=s_dn, quant="w4a16", group_size=128,
)

y_gdn, state = hari.gdn_chunk_prefill(q_gdn, k_gdn, v_gdn, a=a_gdn, b=b_gdn, A_log=a_log, dt_bias=dt_bias)
from hari.arch.qwen4 import gated_residual_read, ple_ngram_hash_gather, qsa_sparse_attention

# 5. Standalone MSL export (reload via torch.mps.compile_shader without TileLang)
from hari.ops.norm import compile_adaln_kernel
from hari.runtime import MetalDynamicKernel, ShaderExportSpec

spec = compile_adaln_kernel("bfloat16", subtract_mean=False).export_spec()
reloaded = MetalDynamicKernel.from_spec(ShaderExportSpec.from_dict(spec.to_dict()))
```

## Benchmarks

Measured on Apple M5 Max (`Mac17,7`, 40-core GPU, 128 GB Unified Memory / 614 GB/s, macOS 26.7.1, Xcode 26 SDK, `tilelang==0.1.16`, `torch==2.15.0`). Hardware ceiling: **58.8 TF FP16 / 59.9 TF BF16** median GEMM (`62.2 TF` max).

### 1. Attention — FlashAttention, INT8 SageAttention, Sparse Video & Split-KV Decode

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/seqlen-dark.svg">
  <img src="docs/images/seqlen-light.svg" width="920" alt="Hari Metal 4 FlashAttention Throughput vs Sequence Length (Dense, Causal, Block-Causal, SWA+Sink)">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/headdim-dark.svg">
  <img src="docs/images/headdim-light.svg" width="920" alt="Hari Metal 4 FlashAttention Throughput vs Head Dimension (64, 96, 128, 192/128 MLA, 256)">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/attn-family-dark.svg">
  <img src="docs/images/attn-family-light.svg" width="920" alt="Hari INT8 SageAttention, Block-Sparse Video (VSA2/Sol-Attn) and Metal 3 Split-KV Decode on Apple M5 Max">
</picture>

### 2. Fused Norm, GroupNorm3D & RoPE (Metal 3, M1–M5)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/fused-ops-dark.svg">
  <img src="docs/images/fused-ops-light.svg" width="920" alt="Hari Metal 3 Fused Norm, GroupNorm3D and RoPE Effective Memory Bandwidth and Speedup on Apple M5 Max (BF16)">
</picture>

### 3. Quantization & Native INT8 / INT4 Linear (FP8 / MXFP8 / NVFP4 / W8A8 / W8A16 / W4A16 / W4A8)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/quant-dark.svg">
  <img src="docs/images/quant-light.svg" width="920" alt="Hari Quantization Bandwidth and Metal 4 INT8, INT4 W4A16/W4A8, W8A16, NVFP4, MXFP8 Throughput and Decode Speedup on Apple M5 Max">
</picture>

### 4. Sparse MoE, Gated DeltaNet, Paged KV & Qwen4 Architecture Ops

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/p4-qwen4-dark.svg">
  <img src="docs/images/p4-qwen4-light.svg" width="920" alt="Hari P4 Quantized Sparse MoE, Gated DeltaNet, Paged KV and Qwen4 Architecture Ops on Apple M5 Max">
</picture>

### 5. Primitives Scaling — GEMM, RMSNorm & Softmax

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/primitives-dark.svg">
  <img src="docs/images/primitives-light.svg" width="920" alt="Hari GEMM, RMSNorm and Softmax Scaling Line Plots on Apple M5 Max">
</picture>

## Architecture

Hari cleanly separates shared Metal 3 / Metal 4 runtime infrastructure (`hari.runtime`) from general operator families (`hari.ops`, re-exported at top-level `hari`) and architecture-specialized kernels (`hari.arch.<family>`, imported explicitly without polluting top-level `hari`). Inside `hari.ops.attention`, FlashAttention dispatches automatically between two specialized Metal 4 engines depending on `D_V`, sharing a single `@lru_cache` runtime metadata protocol so changing sequence lengths, batch sizes, head counts, or masking modes triggers **zero shader recompilation**:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.svg">
  <img src="docs/images/architecture-light.svg" width="940" alt="Dual-Engine Metal 4 FlashAttention Architecture and 3-Segment Scheduling">
</picture>

- **Engine A (`engine_tilelang.py`, `D_V <= 64` or `D_V = 96`) — Pure TileLang 0-SMEM / 0-Barrier:** Keeps `Q` pre-scaled and `O` resident in warp cooperative-tensor registers (`__pct_c2/c3`), runs 4-lane `simd_shuffle_xor` online softmax, and serves all masking modes from one compiled shader.
- **Engine B (`engine_mpp.py`, `D_V >= 128`, `128 | D_V`) — Metal 4 Native Hybrid MPP:** Runs 4 warps (`BM=64, BN=64`) with per-warp `Q @ K^T` into FP32 cooperative registers (**0 B `S_smem`**), hardware `mpp::tensor_ops::reduce_rows` online softmax, `8 KB P_smem`, cooperative 4-warp `P @ V`, and a branch-free interior loop + 3-segment boundary/sink loop.

Full design details are in [docs/architecture.md](docs/architecture.md) and [docs/tilelang-metal4-notes.md](docs/tilelang-metal4-notes.md). To add a new operator family, see [docs/adding-an-op.md](docs/adding-an-op.md).

## Key TileLang `0.1.16` + Metal Notes

1. **BF16 codegen & safe-access patch:** `MetalDynamicKernel` patches TileLang `0.1.16`'s hardcoded `<half, half, float>` cooperative-tensor types to `<bfloat, bfloat, float>` and passes `tl.disable_safe_memory_legalize=True` via TVM `PassContext` to avoid `0.0h` literal errors on BF16 dynamic buffers.
2. **Buffer reordering & dead-parameter elimination:** `MetalKernelRunner` / `MetalDynamicKernel` computes the exact Python-to-MSL subset permutation once at compile time and preserves it in `ShaderExportSpec`.
3. **Avoid nested `T.if_then_else` in unrolled loops:** Materializing loop bounds into `T.alloc_local` avoids TVM `Simplify` AST blowup.
4. **Metal 3/4 reductions & zero-copy FP8/E8M0:** Hardware `simd_sum` / `simd_max` / `simd_shuffle_xor` replace unregistered `tl.reduce`, while raw `uint8` views enable bit-exact `float8_e5m2` and `float8_e8m0fnu` natively on MPS.

## Repository Map

```text
.
├── pyproject.toml                   # Distribution metadata (hari-metal v0.2.0 -> import hari)
├── src/hari/
│   ├── __init__.py                  # Top-level functional API + cache isolation
│   ├── runtime/                     # Shared Metal 3 & Metal 4 runtime
│   │   ├── cache.py                 # Repo-local TILELANG_CACHE_DIR isolation
│   │   ├── device.py                # Apple Silicon / Metal 3/4 / MPP int4 detection
│   │   ├── meta.py                  # LRU MPS int32/fp32 meta buffers + modulation helpers
│   │   └── metal.py                 # MetalKernelRunner, MetalDynamicKernel, ShaderExportSpec
│   ├── ops/                         # Tier-1 general operator families (re-exported at top-level hari)
│   │   ├── attention/               # FlashAttn (M3/M4), Split-KV Decode, Paged KV, INT8 SageAttn, NA2D/3D, VSA2/Sol-Attn
│   │   ├── moe/                     # Router, zero-sync align, M3 W4A16/W8A16/BF16 decode, M4 MPP W4A8/W4A16 prefill
│   │   ├── conv/                    # Dilated causal depthwise Conv1d (varlen + fused decode step)
│   │   ├── linear_attn/             # Gated DeltaNet (fp32/bf16/int8 state decode + MTP, BT=32 WY prefill, RMSNormGated)
│   │   ├── norm/                    # rowwise.py (RMS/Layer/AdaLN/Res) & group_norm3d.py
│   │   ├── rope.py                  # 16 RoPE & fused RMS-RoPE ops (strided / in-place / GQA)
│   │   ├── quant/                   # fp8.py, nvfp4.py, int8.py, int4.py, w8a16.py (M3 + M4 MPP)
│   │   ├── gemm.py                  # Metal 4 GG & Metal 3 SS GEMM
│   │   ├── activation.py            # Fused SwiGLU (silu_mul)
│   │   ├── reduction.py             # Row-wise Softmax
│   │   └── elementwise.py           # Vector addition
│   ├── arch/                        # Tier-2 architecture-specialized kernels (explicit import only)
│   │   └── qwen4/                   # gated_residual.py (4-rail), ple.py (N-gram INT4/INT8/BF16), qsa.py (micro-block-4 sparse)
│   └── bench/harness.py             # Verification, MPS timing, Rich table & JSON export
├── benchmarks/                      # attention.py, p1_ops.py, p2_quant.py, p2_5_int4.py, p3_attention.py, p4_{moe,gdn,qwen4_arch}.py, sweep.py, primitives.py, inspect_msl.py
├── docs/                            # architecture.md, adding-an-op.md, tilelang-metal4-notes.md, images/ (18 SVGs)
└── tests/                           # 1,009 FP16/BF16/FP32 MPS tests across all general and arch-specialized families
```

## Reproducing

```bash
# Run the full 1,009-test verification suite on MPS
.venv/bin/python -m pytest

# Benchmarks
.venv/bin/python benchmarks/attention.py --mode all --dtype both --json results/attention.json
.venv/bin/python benchmarks/p3_attention.py --suite all --json results/p3_attention.json
.venv/bin/python benchmarks/p4_moe.py
.venv/bin/python benchmarks/p4_gdn.py
.venv/bin/python benchmarks/p4_qwen4_arch.py
.venv/bin/python benchmarks/p1_ops.py --suite all --dtypes fp16 bf16 --repeats 10 --json results/p1_ops.json
.venv/bin/python benchmarks/p2_quant.py --suite all --repeats 10 --json results/p2_quant.json
.venv/bin/python benchmarks/p2_5_int4.py --suite all --repeats 10 --json results/p2_5_int4.json
.venv/bin/python benchmarks/sweep.py --json results/sweep.json
.venv/bin/python benchmarks/primitives.py --suite all --json results/primitives.json

# Inspect generated Metal Shading Language (MSL)
.venv/bin/python benchmarks/inspect_msl.py attn_engine_b --dtype bfloat16
.venv/bin/python benchmarks/inspect_msl.py rms_rope --dtype bfloat16
.venv/bin/python benchmarks/inspect_msl.py int8_linear_m4 --dtype bfloat16

# Regenerate all light/dark SVG figures (stdlib only)
.venv/bin/python docs/images/generate_all.py
```

## License

Apache-2.0. See [LICENSE](LICENSE).
