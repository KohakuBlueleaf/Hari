"""Unit tests for P4.4 Paged KV Attention (hari.ops.attention.paged) & QSA (hari.arch.qwen4.qsa)."""

import math

import pytest
import torch
import torch.nn.functional as F

import hari
from hari.arch.qwen4 import qsa_compress_kv, qsa_indexer_topk, qsa_sparse_attention
from hari.ops.attention import paged_attention_decode, paged_attention_prefill, write_paged_kv

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    r = cos.shape[-1]
    xr, rest = x[..., :r], x[..., r:]
    xr = (xr.float() * cos.float() + _rotate_half(xr).float() * sin.float()).to(x.dtype)
    return torch.cat([xr, rest], dim=-1)


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6, unit_offset: bool = True):
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    sc = (1.0 + w.float()) if unit_offset else w.float()
    return (xf * rstd * sc).to(x.dtype)


def _ref_sdpa_single(q, k, v, *, scale=None, window=None, softcap=None, out_gate=None):
    # q: [Hq, D], k/v: [Sk, Hkv, D]
    hq, d = q.shape
    hkv = k.shape[1]
    rep = hq // hkv
    sc = (d**-0.5) if scale is None else scale
    kf = k.float().repeat_interleave(rep, dim=1)  # [Sk, Hq, D]
    vf = v.float().repeat_interleave(rep, dim=1)
    if window is not None and kf.shape[0] > window:
        kf = kf[-window:]
        vf = vf[-window:]
    scores = torch.einsum("hd,shd->hs", q.float(), kf) * sc
    if softcap is not None:
        scores = softcap * torch.tanh(scores / softcap)
    probs = F.softmax(scores, dim=-1)
    out = torch.einsum("hs,shd->hd", probs, vf)
    if out_gate is not None:
        out = out * torch.sigmoid(out_gate.float())
    return out.to(q.dtype)


class TestPagedKVAttention:
    @pytest.mark.parametrize("head_dim", [128, 256])
    @pytest.mark.parametrize("window,softcap", [(None, None), (32, None), (None, 30.0)])
    def test_write_prefill_and_decode_mtp(self, head_dim: int, window: int | None, softcap: float | None):
        torch.manual_seed(42 + head_dim)
        hq, hkv, page_size = 16, 2, 16
        num_pages, num_slots, max_pages = 64, 5, 16
        k_cache = torch.zeros(num_pages, page_size, hkv, head_dim, device="mps", dtype=torch.bfloat16)
        v_cache = torch.zeros_like(k_cache)
        page_table = torch.zeros(num_slots, max_pages, device="mps", dtype=torch.int32)

        # Assign shuffled non-zero physical pages to slots 1 and 3 (slot 0 is null)
        perm_pages = torch.randperm(num_pages - 1, device="mps", dtype=torch.int32) + 1
        page_table[1, :10] = perm_pages[:10]
        page_table[3, :10] = perm_pages[10:20]

        lens = [53, 37]
        total_pre = sum(lens)
        q_pre = torch.randn(total_pre, hq, head_dim, device="mps", dtype=torch.bfloat16) * 0.4
        k_pre = torch.randn(total_pre, hkv, head_dim, device="mps", dtype=torch.bfloat16) * 0.4
        v_pre = torch.randn(total_pre, hkv, head_dim, device="mps", dtype=torch.bfloat16) * 0.4
        og_pre = torch.randn(total_pre, hq, head_dim, device="mps", dtype=torch.bfloat16) * 0.5

        cu_q = torch.tensor([0, 53, 90], device="mps", dtype=torch.int32)
        slots_seq = torch.tensor([1, 3], device="mps", dtype=torch.int32)
        kv_lens = torch.tensor(lens, device="mps", dtype=torch.int32)

        slots_tok = torch.repeat_interleave(slots_seq, torch.tensor(lens, device="mps"))
        pos_tok = torch.cat([torch.arange(l, device="mps", dtype=torch.int32) for l in lens])
        write_paged_kv(k_pre, v_pre, k_cache, v_cache, slots_tok, pos_tok, page_table)

        out_pre = paged_attention_prefill(
            q_pre, k_cache, v_cache, cu_q, slots_seq, kv_lens, page_table,
            sliding_window=window, softcap=softcap, out_gate=og_pre,
        )
        # Spot check several positions in both sequences against exact SDPA
        for seq_i, (s0, length) in enumerate([(0, 53), (53, 37)]):
            for p in (0, 15, 16, length - 1):
                ref = _ref_sdpa_single(
                    q_pre[s0 + p],
                    k_pre[s0 : s0 + p + 1],
                    v_pre[s0 : s0 + p + 1],
                    window=window,
                    softcap=softcap,
                    out_gate=og_pre[s0 + p],
                )
                cos = F.cosine_similarity(out_pre[s0 + p].float().flatten(), ref.float().flatten(), dim=0).item()
                assert cos > 0.999, f"prefill seq={seq_i} p={p} cos={cos}"

        # Append 3 multi-query MTP decode tokens to each sequence + include null slot 0!
        lq = 3
        k_new = torch.randn(2, lq, hkv, head_dim, device="mps", dtype=torch.bfloat16) * 0.4
        v_new = torch.randn(2, lq, hkv, head_dim, device="mps", dtype=torch.bfloat16) * 0.4
        slots_new = slots_seq.repeat_interleave(lq)
        pos_new = torch.cat([
            torch.arange(lens[0], lens[0] + lq, device="mps", dtype=torch.int32),
            torch.arange(lens[1], lens[1] + lq, device="mps", dtype=torch.int32),
        ])
        write_paged_kv(
            k_new.reshape(-1, hkv, head_dim),
            v_new.reshape(-1, hkv, head_dim),
            k_cache, v_cache, slots_new, pos_new, page_table,
        )

        q_dec = torch.randn(3, lq, hq, head_dim, device="mps", dtype=torch.bfloat16) * 0.4
        og_dec = torch.randn(3, lq, hq, head_dim, device="mps", dtype=torch.bfloat16) * 0.5
        dec_slots = torch.tensor([1, 0, 3], device="mps", dtype=torch.int32)
        dec_lens = torch.tensor([lens[0] + lq, 0, lens[1] + lq], device="mps", dtype=torch.int32)

        out_dec = paged_attention_decode(
            q_dec, k_cache, v_cache, dec_slots, dec_lens, page_table,
            sliding_window=window, softcap=softcap, out_gate=og_dec,
        )
        # Null slot 0 -> zeros
        assert torch.equal(out_dec[1].cpu(), torch.zeros_like(out_dec[1]).cpu())
        # Verify slots 1 and 3 across all 3 causal MTP queries
        for b_idx, (s0, length, new_i) in [(0, (0, 53, 0)), (2, (53, 37, 1))]:
            k_full = torch.cat([k_pre[s0 : s0 + length], k_new[new_i]], dim=0)
            v_full = torch.cat([v_pre[s0 : s0 + length], v_new[new_i]], dim=0)
            for l in range(lq):
                ref = _ref_sdpa_single(
                    q_dec[b_idx, l],
                    k_full[: length + l + 1],
                    v_full[: length + l + 1],
                    window=window,
                    softcap=softcap,
                    out_gate=og_dec[b_idx, l],
                )
                cos = F.cosine_similarity(out_dec[b_idx, l].float().flatten(), ref.float().flatten(), dim=0).item()
                assert cos > 0.999, f"decode b={b_idx} l={l} cos={cos}"


class TestQwen4QSA:
    def test_qsa_not_exported_at_top_level(self):
        assert not hasattr(hari, "qsa_sparse_attention")
        assert not hasattr(hari, "qsa_indexer_topk")
        assert hasattr(hari, "paged_attention_decode")

    def test_qsa_compress_kv_streaming_equivalence(self):
        """Prefill + single-token streaming compression with tail must match full batch compression."""
        torch.manual_seed(17)
        bsz, l_tot, d_idx, rot_dim, cr = 2, 23, 128, 64, 4
        k_idx = torch.randn(bsz, l_tot, d_idx, device="mps", dtype=torch.bfloat16) * 0.5
        angles = torch.randn(bsz, l_tot, rot_dim // 2, device="mps", dtype=torch.float32)
        emb = torch.cat([angles, angles], dim=-1)
        cos = emb.cos().to(torch.bfloat16)
        sin = emb.sin().to(torch.bfloat16)
        norm_w = torch.randn(d_idx, device="mps", dtype=torch.bfloat16) * 0.1

        # Exact HF reference
        ng = l_tot // cr
        groups = k_idx[:, : ng * cr].view(bsz, ng, cr, d_idx)
        k_mean = groups.float().mean(dim=2).to(torch.bfloat16)
        k_norm = _ref_rmsnorm(k_mean, norm_w, unit_offset=True)
        ref_comp = _apply_partial_rope(k_norm, cos[:, : ng * cr : cr], sin[:, : ng * cr : cr])

        # Streaming: prefill 15 tokens (3 groups + 3 tail), then stream 8 tokens one-by-one!
        c0, tk, tc, ts, tlen = qsa_compress_kv(k_idx[:, :15], cos[:, :15], sin[:, :15], norm_w, compress_ratio=cr)
        assert c0.shape == (bsz, 3, d_idx) and tlen == 3
        comps = [c0]
        for p in range(15, l_tot):
            cp, tk, tc, ts, tlen = qsa_compress_kv(
                k_idx[:, p : p + 1], cos[:, p : p + 1], sin[:, p : p + 1], norm_w,
                compress_ratio=cr, tail_k=tk, tail_cos=tc, tail_sin=ts, tail_len=tlen,
            )
            if cp.shape[1] > 0:
                comps.append(cp)
        stream_comp = torch.cat(comps, dim=1)
        assert stream_comp.shape == ref_comp.shape and tlen == l_tot % cr
        torch.testing.assert_close(stream_comp.float().cpu(), ref_comp.float().cpu(), atol=2e-2, rtol=2e-2)

    @pytest.mark.parametrize("paged", [False, True])
    @pytest.mark.parametrize("sq,s_kv,budget", [(1, 127, 64), (4, 130, 64), (37, 131, 64), (1, 35, 64)])
    def test_qsa_indexer_and_sparse_attention_exact(self, paged: bool, sq: int, s_kv: int, budget: int):
        """End-to-end QSA ReLU-sum indexer + micro-block-4 sparse attention vs exact HF PyTorch math."""
        torch.manual_seed(2026 + sq + s_kv + int(paged))
        bsz, hq, hkv, d = 2, 16, 2, 256
        h_idx, d_idx, cr = 4, 128, 4
        ng = s_kv // cr

        q = torch.randn(bsz, sq, hq, d, device="mps", dtype=torch.bfloat16) * 0.4
        k_full = torch.randn(bsz, s_kv, hkv, d, device="mps", dtype=torch.bfloat16) * 0.4
        v_full = torch.randn(bsz, s_kv, hkv, d, device="mps", dtype=torch.bfloat16) * 0.4
        og = torch.randn(bsz, sq, hq, d, device="mps", dtype=torch.bfloat16) * 0.5

        q_idx = torch.randn(bsz, sq, h_idx, d_idx, device="mps", dtype=torch.bfloat16) * 0.5
        k_comp = torch.randn(bsz, ng, d_idx, device="mps", dtype=torch.bfloat16) * 0.5
        kv_lens = torch.full((bsz,), s_kv, device="mps", dtype=torch.int32)

        # 1. Indexer Top-K
        topk_groups = qsa_indexer_topk(
            q_idx, k_comp, kv_lens=kv_lens, token_budget=budget, compress_ratio=cr
        )
        assert topk_groups.shape == (bsz, sq, budget // cr)

        # Verify scores & Top-K set against exact HF einsum ReLU-sum formula
        ref_scores = torch.einsum("bqhd,bgd->bqhg", q_idx.float(), k_comp.float()).relu().sum(dim=-2) / math.sqrt(d_idx)
        for b_i in range(bsz):
            for q_i in range(sq):
                q_pos = s_kv - sq + q_i
                complete = (q_pos + 1) // cr
                got_set = {int(g) for g in topk_groups[b_i, q_i].cpu().tolist() if g >= 0}
                if ng <= budget // cr:
                    assert got_set == set(range(complete))
                else:
                    sc_row = ref_scores[b_i, q_i].clone()
                    sc_row[complete:] = float("-inf")
                    k_eff = min(budget // cr, complete)
                    _, ref_top = torch.topk(sc_row, k_eff)
                    # Scores of chosen set must match top-k threshold
                    min_got = min(sc_row[g].item() for g in got_set) if got_set else 0.0
                    min_ref = min(sc_row[int(g)].item() for g in ref_top.cpu().tolist()) if k_eff > 0 else 0.0
                    assert len(got_set) == k_eff
                    assert min_got >= min_ref - 2e-2

        # 2. Sparse attention (contiguous or paged)
        if paged:
            p_size = 16
            max_pages = (s_kv + p_size - 1) // p_size + 2
            num_pages = max_pages * (bsz + 1) + 4
            k_cache = torch.zeros(num_pages, p_size, hkv, d, device="mps", dtype=torch.bfloat16)
            v_cache = torch.zeros_like(k_cache)
            page_table = torch.zeros(bsz + 2, max_pages, device="mps", dtype=torch.int32)
            perm = torch.randperm(num_pages - 1, device="mps", dtype=torch.int32) + 1
            slots = torch.tensor([1, 2], device="mps", dtype=torch.int32)
            for b_i in range(bsz):
                page_table[b_i + 1, :max_pages] = perm[b_i * max_pages : (b_i + 1) * max_pages]
                write_paged_kv(
                    k_full[b_i], v_full[b_i], k_cache, v_cache,
                    torch.full((s_kv,), b_i + 1, device="mps", dtype=torch.int32),
                    torch.arange(s_kv, device="mps", dtype=torch.int32),
                    page_table,
                )
            out = qsa_sparse_attention(
                q, k_cache, v_cache, topk_groups, kv_lens=kv_lens,
                compress_ratio=cr, out_gate=og, slots=slots, page_table=page_table,
            )
        else:
            out = qsa_sparse_attention(
                q, k_full, v_full, topk_groups, kv_lens=kv_lens,
                compress_ratio=cr, out_gate=og,
            )

        # 3. Verify output against exact gathered SDPA (selected micro-blocks + unfinished tail!)
        for b_i in range(bsz):
            for q_i in (0, sq - 1):
                q_pos = s_kv - sq + q_i
                complete = (q_pos + 1) // cr
                sel_tokens = []
                for g in topk_groups[b_i, q_i].cpu().tolist():
                    if g >= 0:
                        sel_tokens.extend(range(g * cr, g * cr + cr))
                sel_tokens.extend(range(complete * cr, q_pos + 1))
                idx_t = torch.tensor(sel_tokens, device="mps", dtype=torch.long)
                ref = _ref_sdpa_single(
                    q[b_i, q_i],
                    k_full[b_i].index_select(0, idx_t),
                    v_full[b_i].index_select(0, idx_t),
                    out_gate=og[b_i, q_i],
                )
                cos = F.cosine_similarity(out[b_i, q_i].float().flatten(), ref.float().flatten(), dim=0).item()
                assert cos > 0.999, f"paged={paged} b={b_i} q={q_i} cos={cos}"
