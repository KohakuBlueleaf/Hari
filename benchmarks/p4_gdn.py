"""Benchmark P4.2 Dilated Causal Conv1d & Gated DeltaNet on Qwen4-35B-A3B shapes."""

import time

import torch
import torch.nn.functional as F

from hari.ops.conv import causal_conv1d, causal_conv1d_step
from hari.ops.linear_attn import (
    gdn_chunk_prefill,
    gdn_recurrent_step,
    gdn_rms_norm_gated,
    gdn_state_shape,
)


def _bench_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.mps.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main():
    print("=== P4.2 Conv1d & Gated DeltaNet Benchmark (Qwen4-35B-A3B shapes) ===")
    # 1. Causal Conv1d: GDN (D=8192, W=4, d=1) and PLE (D=8192, W=4, d=3)
    for label, d, w_k, dil in [("GDN Conv1d", 8192, 4, 1), ("PLE Dilated Conv1d", 8192, 4, 3)]:
        w = torch.randn(d, w_k, device="mps", dtype=torch.bfloat16) * 0.1
        state = torch.zeros(1, d, (w_k - 1) * dil, device="mps", dtype=torch.bfloat16)
        x_dec = torch.randn(1, d, device="mps", dtype=torch.bfloat16)
        ms_dec = _bench_ms(lambda: causal_conv1d_step(x_dec, w, state, dilation=dil))
        x_pre = torch.randn(1, 2048, d, device="mps", dtype=torch.bfloat16)
        ms_pre = _bench_ms(
            lambda: causal_conv1d(x_pre, w, state=state, dilation=dil), warmup=5, iters=20
        )
        bw_pre = (2 * 2048 * d * 2) / (ms_pre * 1e6)
        print(f"[{label:18s} D={d} W={w_k} dil={dil}] Decode(B=1): {ms_dec*1000:5.1f} us | Prefill(2048): {ms_pre:6.3f} ms ({bw_pre:.0f} GB/s)")

    # 2. GDN Decode Step: Hk=16, Hv=32, dk=128, dv=128
    hk, hv, dk, dv = 16, 32, 128, 128
    A_log = torch.randn(hv, device="mps", dtype=torch.float32) - 1.0
    dt_bias = torch.randn(hv, device="mps", dtype=torch.float32) * 0.1
    print(f"\n--- GDN Decode (Hk={hk}, Hv={hv}, D={dk}) ---")
    for fmt in ("fp32", "bf16", "int8"):
        st_shape, st_dtype = gdn_state_shape(hv, dv, dk, fmt)
        for bsz, l_step in [(1, 1), (1, 4), (8, 1)]:
            st = torch.zeros((bsz, *st_shape), device="mps", dtype=st_dtype)
            q = torch.randn(bsz, l_step, hk, dk, device="mps", dtype=torch.bfloat16)
            k = torch.randn(bsz, l_step, hk, dk, device="mps", dtype=torch.bfloat16)
            v = torch.randn(bsz, l_step, hv, dv, device="mps", dtype=torch.bfloat16)
            a = torch.randn(bsz, l_step, hv, device="mps", dtype=torch.bfloat16)
            b_r = torch.randn(bsz, l_step, hv, device="mps", dtype=torch.bfloat16)
            ms = _bench_ms(
                lambda: gdn_recurrent_step(q, k, v, st, a=a, b=b_r, A_log=A_log, dt_bias=dt_bias, state_format=fmt),
                warmup=8,
                iters=40,
            )
            bytes_rw = 2 * st.numel() * st.element_size()
            bw = bytes_rw / (ms * 1e6)
            print(f"  fmt={fmt:4s} B={bsz} L={l_step} | {ms*1000:6.1f} us | {bw:5.0f} GB/s")

    # 3. GDN Chunked Prefill: Hk=16, Hv=32, D=128
    print(f"\n--- GDN Chunked WY Prefill (Hk={hk}, Hv={hv}, D={dk}) ---")
    for seq_len in (512, 2048, 4096):
        q = torch.randn(1, seq_len, hk, dk, device="mps", dtype=torch.bfloat16) * 0.4
        k = torch.randn(1, seq_len, hk, dk, device="mps", dtype=torch.bfloat16) * 0.4
        v = torch.randn(1, seq_len, hv, dv, device="mps", dtype=torch.bfloat16) * 0.4
        a = torch.randn(1, seq_len, hv, device="mps", dtype=torch.bfloat16) * 0.3
        b_r = torch.randn(1, seq_len, hv, device="mps", dtype=torch.bfloat16) * 0.3
        ms = _bench_ms(
            lambda: gdn_chunk_prefill(q, k, v, a=a, b=b_r, A_log=A_log, dt_bias=dt_bias),
            warmup=5,
            iters=20,
        )
        tok_s = seq_len / (ms * 1e-3)
        print(f"  L={seq_len:4d} | {ms:6.3f} ms | {tok_s/1e3:6.1f} K tok/s")

    # 4. GDN RMSNormGated
    o = torch.randn(2048, hv, dv, device="mps", dtype=torch.bfloat16)
    z = torch.randn(2048, hv, dv, device="mps", dtype=torch.bfloat16)
    wn = torch.ones(dv, device="mps", dtype=torch.bfloat16)
    ms_ng = _bench_ms(lambda: gdn_rms_norm_gated(o, z, wn), warmup=5, iters=30)
    bw_ng = (3 * o.numel() * 2) / (ms_ng * 1e6)
    print(f"\n[GDN RMSNormGated L=2048] {ms_ng*1000:5.1f} us ({bw_ng:.0f} GB/s)")


if __name__ == "__main__":
    main()
