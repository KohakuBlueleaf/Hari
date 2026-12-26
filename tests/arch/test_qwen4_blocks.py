"""Unit tests for P4.3 Qwen4 specialized blocks (hari.arch.qwen4.gated_residual & ple)."""

import math

import pytest
import torch
import torch.nn.functional as F

import hari
from hari.arch.qwen4 import (
    gated_residual_norm,
    gated_residual_read,
    gated_residual_write,
    gated_residual_write_norm,
    ple_gate_fuse,
    ple_ngram_hash_gather,
    ple_ngram_hash_params,
)
from hari.ops.conv import causal_conv1d

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")


def _ref_grouped_rmsnorm(x: torch.Tensor, w: torch.Tensor, hc: int, eps: float = 1e-6, unit_offset: bool = True):
    d = x.shape[-1] // hc
    xf = x.float().unflatten(-1, (hc, d))
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    scale = (1.0 + w.float()) if unit_offset else w.float()
    return ((xf * rstd).flatten(-2) * scale).to(x.dtype)


def _ref_gated_residual(x, w_norm, w_down, w_up, w_inject, hc=4, eps=1e-6):
    hn = _ref_grouped_rmsnorm(x, w_norm, hc, eps, unit_offset=True)
    low = F.silu(F.linear(hn, w_down) / hc)
    mix_w = torch.sigmoid(F.linear(low, w_up)).unflatten(-1, (hc, -1))
    mixed = (mix_w * hn.unflatten(-1, (hc, -1))).mean(dim=-2)
    inj = 2.0 * torch.sigmoid(F.linear(hn, w_inject) / hc)
    return mixed, inj


def _ref_shift_right_ignore_eos(token_ids: torch.Tensor, shift: int, eos_id: int) -> torch.Tensor:
    if shift == 0:
        return token_ids
    bsz, seq_len = token_ids.shape
    pos = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
    eos_pos = torch.where(token_ids == eos_id, pos, -1)
    prev_eos_inc = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat([eos_pos.new_full((bsz, 1), -1), prev_eos_inc[:, :-1]], dim=1)
    seg_start = prev_eos + 1
    pos_in_seg = pos.unsqueeze(0) - seg_start
    src_pos = pos - shift
    gathered = token_ids.gather(dim=1, index=src_pos.clamp_min(0).unsqueeze(0).expand(bsz, -1))
    valid = (pos_in_seg >= shift) & (src_pos.unsqueeze(0) >= 0)
    return torch.where(valid, gathered, token_ids.new_full((), eos_id))


def _ref_ple_ngram_gather(input_ids, table, mults, sizes, offsets, eos_id, ngram_size=3, heads_per_ngram=8, prev_ctx=None):
    bsz, seq_len = input_ids.shape
    ctx_len = ngram_size - 1
    ids = input_ids.long()
    if prev_ctx is None:
        prev = ids.new_full((bsz, ctx_len), eos_id)
    else:
        prev = prev_ctx.long()
    hist = torch.cat([prev, ids], dim=1)
    shifted = [_ref_shift_right_ignore_eos(hist, s, eos_id) for s in range(ngram_size)]
    blocks = []
    for ng in range(2, ngram_size + 1):
        s_i = (ng - 2) * heads_per_ngram
        e_i = s_i + heads_per_ngram
        mixed = shifted[0] * mults[0]
        for p in range(1, ng):
            mixed = torch.bitwise_xor(mixed, shifted[p] * mults[p])
        ng_ids = torch.remainder(mixed.unsqueeze(-1), sizes[s_i:e_i].view(1, 1, -1))
        blocks.append(ng_ids + offsets[s_i:e_i].view(1, 1, -1))
    all_ids = torch.cat(blocks, dim=-1)[:, -seq_len:]
    return F.embedding(all_ids, table).flatten(-2)


class TestNamespaceIsolation:
    def test_arch_not_exported_at_top_level(self):
        """Confirm Tier-2 Qwen4 ops do NOT pollute top-level `import hari` (policy 1A)."""
        assert not hasattr(hari, "gated_residual_read")
        assert not hasattr(hari, "ple_ngram_hash_gather")
        assert hasattr(hari, "moe_ffn")
        assert hasattr(hari, "gdn_chunk_prefill")
        assert hasattr(hari, "causal_conv1d")


class TestQwen4GatedResidual:
    @pytest.mark.parametrize("t", [1, 4, 37])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_read_write_and_fused_write_norm(self, t: int, dtype: torch.dtype):
        torch.manual_seed(10 + t)
        hc, d, rank = 4, 512, 64
        x = torch.randn(1, t, hc * d, device="mps", dtype=dtype) * 0.5
        w_norm = torch.randn(hc * d, device="mps", dtype=dtype) * 0.1
        w_down = torch.randn(rank, hc * d, device="mps", dtype=dtype) * 0.05
        w_up = torch.randn(hc * d, rank, device="mps", dtype=dtype) * 0.05
        w_inj = torch.randn(hc, hc * d, device="mps", dtype=dtype) * 0.05

        mixed, inj = gated_residual_read(x, w_norm, w_down, w_up, w_inj, hc_count=hc)
        ref_mixed, ref_inj = _ref_gated_residual(x, w_norm, w_down, w_up, w_inj, hc=hc)
        cos_m = F.cosine_similarity(mixed.float().flatten(), ref_mixed.float().flatten(), dim=0).item()
        assert cos_m > 0.999, f"cos_m={cos_m}"
        torch.testing.assert_close(inj.float().cpu(), ref_inj.float().cpu(), atol=2e-2, rtol=2e-2)

        # Write + fused next-norm vs separate reference
        sub_out = torch.randn(1, t, d, device="mps", dtype=dtype) * 0.4
        w_next = torch.randn(hc * d, device="mps", dtype=dtype) * 0.1
        h_w = gated_residual_write(x, sub_out, inj, hc_count=hc)
        h_wn, n_wn = gated_residual_write_norm(x, sub_out, inj, w_next, hc_count=hc)

        ref_h = x + (sub_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        ref_n = _ref_grouped_rmsnorm(ref_h, w_next, hc, unit_offset=True)

        tol = 3e-2 if dtype == torch.bfloat16 else 5e-3
        torch.testing.assert_close(h_w.float().cpu(), ref_h.float().cpu(), atol=tol, rtol=tol)
        torch.testing.assert_close(h_wn.float().cpu(), ref_h.float().cpu(), atol=tol, rtol=tol)
        torch.testing.assert_close(n_wn.float().cpu(), ref_n.float().cpu(), atol=tol, rtol=tol)

        # Verify passing precomputed hyper_normed skips hc_norm cleanly
        mixed2, inj2 = gated_residual_read(h_wn, None, w_down, w_up, w_inj, hc_count=hc, hyper_normed=n_wn)
        ref_m2, _ = _ref_gated_residual(ref_h, w_next, w_down, w_up, w_inj, hc=hc)
        assert F.cosine_similarity(mixed2.float().flatten(), ref_m2.float().flatten(), dim=0).item() > 0.999


class TestQwen4PLE:
    @pytest.mark.parametrize("quant", ["none", "int8", "int4_sym", "int4_asym"])
    def test_ple_ngram_hash_gather_with_eos_and_context(self, quant: str):
        torch.manual_seed(42)
        vocab = 2000
        eos_id = 999
        ngram_size, heads_per_ngram, head_dim = 3, 8, 128
        mults, sizes, offsets, pad_v = ple_ngram_hash_params(
            vocab,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per_ngram,
            ngram_vocab_size_base=500,
            divisible_by=64,
            device="mps",
        )
        table_bf16 = torch.randn(pad_v, head_dim, device="mps", dtype=torch.bfloat16) * 0.3

        if quant == "none":
            tbl, sc, zp, qmode, tbl_ref = table_bf16, None, None, "none", table_bf16
        elif quant == "int8":
            tbl, sc = hari.quantize_int8_rowwise(table_bf16)
            sc = sc.reshape(-1)
            zp, qmode = None, "int8"
            tbl_ref = (tbl.float() * sc.unsqueeze(-1)).to(torch.bfloat16)
        elif quant == "int4_sym":
            tbl, sc, zp = hari.quantize_int4(table_bf16, group_size=None, symmetric=True)
            sc = sc.reshape(-1)
            qmode = "int4"
            tbl_ref = hari.dequantize_int4(tbl, sc.unsqueeze(-1), None, group_size=None, output_type=torch.bfloat16)
        else:
            tbl, sc, zp = hari.quantize_int4(table_bf16, group_size=None, symmetric=False)
            sc = sc.reshape(-1)
            zp = zp.reshape(-1)
            qmode = "int4"
            tbl_ref = hari.dequantize_int4(
                tbl, sc.unsqueeze(-1), zp.unsqueeze(-1), group_size=None, output_type=torch.bfloat16
            )

        # Include explicit EOS tokens mid-sequence to test exact boundary reset + prefill->decode context!
        ids_full = torch.randint(0, vocab, (2, 11), device="mps", dtype=torch.int64)
        ids_full[0, 4] = eos_id
        ids_full[1, 0] = eos_id
        ids_full[1, 7] = eos_id

        ref_full = _ref_ple_ngram_gather(
            ids_full, tbl_ref, mults, sizes, offsets, eos_id, ngram_size, heads_per_ngram
        )

        # Prefill 8 tokens, then decode 3 tokens carrying prev_context
        ctx = torch.full((2, ngram_size - 1), eos_id, device="mps", dtype=torch.int64)
        e_pre = ple_ngram_hash_gather(
            ids_full[:, :8],
            tbl,
            mults,
            sizes,
            offsets,
            eos_token_id=eos_id,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per_ngram,
            prev_context=ctx,
            quant=qmode,
            scales=sc,
            zeros=zp,
            out_dtype=torch.bfloat16,
        )
        e_decs = []
        for pos in range(8, 11):
            e_decs.append(
                ple_ngram_hash_gather(
                    ids_full[:, pos : pos + 1],
                    tbl,
                    mults,
                    sizes,
                    offsets,
                    eos_token_id=eos_id,
                    ngram_size=ngram_size,
                    heads_per_ngram=heads_per_ngram,
                    prev_context=ctx,
                    quant=qmode,
                    scales=sc,
                    zeros=zp,
                    out_dtype=torch.bfloat16,
                )
            )
        e_all = torch.cat([e_pre] + e_decs, dim=1)
        torch.testing.assert_close(e_all.float().cpu(), ref_full.float().cpu(), atol=1e-2, rtol=1e-2)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_ple_gate_fuse_and_dilated_conv(self, dtype: torch.dtype):
        torch.manual_seed(88)
        bsz, seq_len, hc, d = 2, 16, 4, 512
        h = torch.randn(bsz, seq_len, hc * d, device="mps", dtype=dtype) * 0.5
        kp = torch.randn(bsz, seq_len, hc * d, device="mps", dtype=dtype) * 0.5
        vp = torch.randn(bsz, seq_len, d, device="mps", dtype=dtype) * 0.5
        wk = torch.randn(hc * d, device="mps", dtype=dtype) * 0.1
        wq = torch.randn(hc * d, device="mps", dtype=dtype) * 0.1
        wc = torch.randn(hc * d, device="mps", dtype=dtype) * 0.1

        gv, gvn = ple_gate_fuse(h, kp, vp, wk, wq, wc, hc_count=hc)

        # Reference matching modeling_qwen4_moe.py L972-978
        kn = _ref_grouped_rmsnorm(kp, wk, hc).unflatten(-1, (hc, d))
        qn = _ref_grouped_rmsnorm(h, wq, hc).unflatten(-1, (hc, d))
        gate = (kn.float() * qn.float()).sum(dim=-1, keepdim=True) / math.sqrt(d)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        ref_gv = (torch.sigmoid(gate) * vp.float().unsqueeze(-2)).flatten(-2).to(dtype)
        ref_gvn = _ref_grouped_rmsnorm(ref_gv, wc, hc)

        tol = 3e-2 if dtype == torch.bfloat16 else 5e-3
        torch.testing.assert_close(gv.float().cpu(), ref_gv.float().cpu(), atol=tol, rtol=tol)
        torch.testing.assert_close(gvn.float().cpu(), ref_gvn.float().cpu(), atol=tol, rtol=tol)

        # Verify seamless composition with dilated Conv1d (W=4, dilation=3)
        conv_w = torch.randn(hc * d, 4, device="mps", dtype=dtype) * 0.1
        out = gv + causal_conv1d(gvn, conv_w, dilation=3, activation="silu")
        assert out.shape == h.shape and torch.isfinite(out).all()
