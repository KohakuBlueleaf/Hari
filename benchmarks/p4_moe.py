"""Benchmark P4.1 Quantized Sparse MoE kernels on Qwen4-35B-A3B shapes (E=256, K=8, H=2048, I=512)."""

import time

import torch
import torch.nn.functional as F

import hari
from hari.ops.moe import moe_ffn, moe_topk_router


def _bench_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.mps.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _eager_moe_loop(x, w_gu, w_dn, tw, tids):
    t, h = x.shape
    out = torch.zeros_like(x)
    for ti in range(t):
        for ks in range(tids.shape[1]):
            e = int(tids[ti, ks].item())
            gu = F.linear(x[ti : ti + 1], w_gu[e])
            g, u = gu.chunk(2, dim=-1)
            y = F.linear(F.silu(g) * u, w_dn[e])
            out[ti : ti + 1] += tw[ti, ks] * y
    return out


def main():
    e, k, h, inter = 256, 8, 2048, 512
    gs = 128
    print(f"=== P4.1 MoE Benchmark (Qwen4-35B-A3B: E={e}, K={k}, H={h}, I={inter}, gs={gs}) ===")

    # Allocate BF16 + W4 quantized expert weights
    w_gu_bf16 = torch.randn(e, 2 * inter, h, device="mps", dtype=torch.bfloat16) * 0.02
    w_dn_bf16 = torch.randn(e, h, inter, device="mps", dtype=torch.bfloat16) * 0.02
    q_gu, s_gu, _ = hari.quantize_int4(w_gu_bf16, group_size=gs, symmetric=True)
    q_dn, s_dn, _ = hari.quantize_int4(w_dn_bf16, group_size=gs, symmetric=True)
    torch.mps.synchronize()

    # 1. Router benchmark
    for t in (1, 16, 256, 2048):
        logits = torch.randn(t, e, device="mps", dtype=torch.bfloat16)
        ms_h = _bench_ms(lambda: moe_topk_router(logits, k))
        ms_e = _bench_ms(
            lambda: (
                lambda p: (
                    lambda v, i: (v / v.sum(-1, keepdim=True), i)
                )(*torch.topk(p, k, dim=-1))
            )(F.softmax(logits.float(), dim=-1))
        )
        print(f"[Router T={t:4d}] Hari: {ms_h*1000:6.1f} us | PyTorch: {ms_e*1000:7.1f} us | {ms_e/ms_h:5.2f}x")

    # 2. Decode & Prefill MoE FFN sweep
    print("\n--- MoE FFN Sweep (Decode GEMV vs Prefill MPP, BF16 / W4A16 / W4A8) ---")
    for t in (1, 4, 8, 16, 64, 256, 512, 1024):
        x = torch.randn(t, h, device="mps", dtype=torch.bfloat16) * 0.5
        logits = torch.randn(t, e, device="mps", dtype=torch.bfloat16)
        tw, tids = moe_topk_router(logits, k)

        ms_bf16_dec = _bench_ms(
            lambda: moe_ffn(x, w_gu_bf16, w_dn_bf16, tw, tids, quant="none", backend="decode"),
            warmup=5,
            iters=25,
        )
        ms_w4_dec = _bench_ms(
            lambda: moe_ffn(
                x, q_gu, q_dn, tw, tids, gate_up_scales=s_gu, down_scales=s_dn, quant="w4a16", group_size=gs, backend="decode"
            ),
            warmup=5,
            iters=25,
        )
        ms_bf16_pre = _bench_ms(
            lambda: moe_ffn(x, w_gu_bf16, w_dn_bf16, tw, tids, quant="none", backend="prefill"),
            warmup=5,
            iters=25,
        )
        ms_w4a16_pre = _bench_ms(
            lambda: moe_ffn(
                x, q_gu, q_dn, tw, tids, gate_up_scales=s_gu, down_scales=s_dn, quant="w4a16", group_size=gs, backend="prefill"
            ),
            warmup=5,
            iters=25,
        )
        ms_w4a8_pre = _bench_ms(
            lambda: moe_ffn(
                x, q_gu, q_dn, tw, tids, gate_up_scales=s_gu, down_scales=s_dn, quant="w4a8", group_size=gs, backend="prefill"
            ),
            warmup=5,
            iters=25,
        )
        # Active weight bytes for T=1 W4A16 (8 * (2*512*2048 + 2048*512) * 0.5 B = 12.58 MB)
        extra = ""
        if t == 1:
            ms_py = _bench_ms(lambda: _eager_moe_loop(x, w_gu_bf16, w_dn_bf16, tw, tids), warmup=3, iters=10)
            bw_gbs = (k * 3 * h * inter * 0.5) / (ms_w4_dec * 1e6)
            extra = f" | EagerLoop={ms_py:.3f}ms ({ms_py/ms_w4_dec:.1f}x) | W4-Dec={bw_gbs:.0f} GB/s"
        else:
            flops = 2.0 * t * k * 3 * h * inter
            best_ms = min(ms_bf16_dec, ms_w4_dec, ms_bf16_pre, ms_w4a16_pre, ms_w4a8_pre)
            extra = f" | Best={flops / (best_ms * 1e9):.1f} TF/TOPS"

        print(
            f"T={t:4d} | Dec[BF16={ms_bf16_dec:6.3f}ms W4A16={ms_w4_dec:6.3f}ms] | "
            f"Pre[BF16={ms_bf16_pre:6.3f}ms W4A16={ms_w4a16_pre:6.3f}ms W4A8={ms_w4a8_pre:6.3f}ms]{extra}"
        )


if __name__ == "__main__":
    main()
