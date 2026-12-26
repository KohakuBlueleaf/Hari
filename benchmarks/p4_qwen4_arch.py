"""Benchmark P4.3 + P4.4 Qwen4-35B-A3B specialized kernels (GatedResidual, PLE, Paged KV, QSA)."""

import time

import torch
import torch.nn.functional as F

import hari
from hari.arch.qwen4 import (
    gated_residual_read,
    gated_residual_write_norm,
    ple_gate_fuse,
    ple_ngram_hash_gather,
    ple_ngram_hash_params,
    qsa_compress_kv,
    qsa_indexer_topk,
    qsa_sparse_attention,
)
from hari.ops.attention import paged_attention_decode, write_paged_kv


def _bench_ms(fn, warmup: int = 8, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.mps.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main():
    print("=== P4.3 & P4.4 Qwen4-35B-A3B Architecture Benchmark ===")

    # 1. GatedResidual (hc=4, D=2048, rank=256)
    hc, d, rank = 4, 2048, 256
    w_norm = torch.randn(hc * d, device="mps", dtype=torch.bfloat16) * 0.1
    w_down = torch.randn(rank, hc * d, device="mps", dtype=torch.bfloat16) * 0.02
    w_up = torch.randn(hc * d, rank, device="mps", dtype=torch.bfloat16) * 0.02
    w_inj = torch.randn(hc, hc * d, device="mps", dtype=torch.bfloat16) * 0.02
    for t in (1, 4, 512, 2048):
        x = torch.randn(1, t, hc * d, device="mps", dtype=torch.bfloat16)
        sub = torch.randn(1, t, d, device="mps", dtype=torch.bfloat16)
        mixed, inj = gated_residual_read(x, w_norm, w_down, w_up, w_inj, hc_count=hc)
        ms_r = _bench_ms(lambda: gated_residual_read(x, w_norm, w_down, w_up, w_inj, hc_count=hc))
        ms_wn = _bench_ms(lambda: gated_residual_write_norm(x, sub, inj, w_norm, hc_count=hc))
        print(f"[GatedResidual T={t:4d}] read={ms_r*1000:6.1f} us | write+next_norm={ms_wn*1000:6.1f} us")

    # 2. PLE N-gram Gather (BF16 vs INT4, 16 heads x 128d) + PLE Gate Fuse
    mults, sizes, offsets, pad_v = ple_ngram_hash_params(
        248320, ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=20000, divisible_by=512, device="mps"
    )
    tbl_bf16 = torch.randn(pad_v, 128, device="mps", dtype=torch.bfloat16) * 0.1
    tbl_q4, sc_q4, _ = hari.quantize_int4(tbl_bf16, group_size=None, symmetric=True)
    sc_q4 = sc_q4.reshape(-1)
    for t in (1, 2048):
        ids = torch.randint(0, 248320, (1, t), device="mps", dtype=torch.int64)
        ms_bf16 = _bench_ms(
            lambda: ple_ngram_hash_gather(ids, tbl_bf16, mults, sizes, offsets, eos_token_id=248044)
        )
        ms_q4 = _bench_ms(
            lambda: ple_ngram_hash_gather(
                ids, tbl_q4, mults, sizes, offsets, eos_token_id=248044, quant="int4", scales=sc_q4
            )
        )
        h = torch.randn(1, t, hc * d, device="mps", dtype=torch.bfloat16)
        kp = torch.randn(1, t, hc * d, device="mps", dtype=torch.bfloat16)
        vp = torch.randn(1, t, d, device="mps", dtype=torch.bfloat16)
        ms_gf = _bench_ms(lambda: ple_gate_fuse(h, kp, vp, w_norm, w_norm, w_norm, hc_count=hc))
        print(f"[PLE T={t:4d}] gather BF16={ms_bf16*1000:5.1f} us | gather INT4={ms_q4*1000:5.1f} us | gate_fuse={ms_gf*1000:5.1f} us")

    # 3. Paged KV Decode vs QSA Sparse Decode (Hq=16, Hkv=2, D=256, budget=2048) across long contexts!
    hq, hkv, hd = 16, 2, 256
    h_idx, d_idx, cr = 4, 128, 4
    print("\n--- Long-Context Decode: Dense Paged KV vs QSA Sparse Attention (Hq=16, Hkv=2, D=256, budget=2048) ---")
    for ctx in (2048, 8192, 32768, 65536):
        p_size = 16
        n_pages = ctx // p_size + 2
        k_cache = torch.randn(n_pages, p_size, hkv, hd, device="mps", dtype=torch.bfloat16) * 0.2
        v_cache = torch.randn(n_pages, p_size, hkv, hd, device="mps", dtype=torch.bfloat16) * 0.2
        pt = torch.zeros(2, n_pages, device="mps", dtype=torch.int32)
        pt[1, : ctx // p_size] = torch.arange(1, ctx // p_size + 1, device="mps", dtype=torch.int32)
        slots = torch.tensor([1], device="mps", dtype=torch.int32)
        kv_lens = torch.tensor([ctx], device="mps", dtype=torch.int32)

        q = torch.randn(1, 1, hq, hd, device="mps", dtype=torch.bfloat16) * 0.4
        og = torch.randn(1, 1, hq, hd, device="mps", dtype=torch.bfloat16) * 0.4
        q_idx = torch.randn(1, 1, h_idx, d_idx, device="mps", dtype=torch.bfloat16) * 0.4
        k_comp = torch.randn(1, ctx // cr, d_idx, device="mps", dtype=torch.bfloat16) * 0.4

        ms_dense = _bench_ms(
            lambda: paged_attention_decode(q[:, 0], k_cache, v_cache, slots, kv_lens, pt, out_gate=og[:, 0]),
            warmup=5, iters=25,
        )
        ms_idx = _bench_ms(
            lambda: qsa_indexer_topk(q_idx, k_comp, kv_lens=kv_lens, token_budget=2048, compress_ratio=cr),
            warmup=5, iters=25,
        )
        topk_g = qsa_indexer_topk(q_idx, k_comp, kv_lens=kv_lens, token_budget=2048, compress_ratio=cr)
        ms_qsa = _bench_ms(
            lambda: qsa_sparse_attention(
                q, k_cache, v_cache, topk_g, kv_lens=kv_lens, compress_ratio=cr, out_gate=og, slots=slots, page_table=pt
            ),
            warmup=5, iters=25,
        )
        tot_qsa = ms_idx + ms_qsa
        print(
            f"  ctx={ctx:5d} | DensePaged={ms_dense:6.3f} ms | "
            f"QSA(idx={ms_idx:5.3f}ms + attn={ms_qsa:5.3f}ms = {tot_qsa:6.3f}ms) | Speedup={ms_dense/tot_qsa:4.2f}x"
        )


if __name__ == "__main__":
    main()
