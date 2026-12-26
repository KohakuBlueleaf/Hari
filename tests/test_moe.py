"""Unit tests for P4.1 Sparse Mixture-of-Experts (MoE) kernels (hari.ops.moe)."""

import pytest
import torch
import torch.nn.functional as F

import hari
from hari.ops.moe import (
    moe_align_tokens,
    moe_ffn,
    moe_ffn_decode,
    moe_ffn_prefill,
    moe_topk_router,
)

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")


def _ref_router(
    logits: torch.Tensor,
    top_k: int,
    *,
    norm_topk_prob: bool = True,
    scoring: str = "softmax",
    bias: torch.Tensor | None = None,
    scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    lf = logits.float()
    probs = F.softmax(lf, dim=-1) if scoring == "softmax" else torch.sigmoid(lf)
    sel_scores = probs + bias.float() if bias is not None else probs
    _, idx = torch.topk(sel_scores, top_k, dim=-1, largest=True, sorted=True)
    w = probs.gather(-1, idx)
    if norm_topk_prob:
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    w = w * scaling_factor
    return w.to(logits.dtype), idx.to(torch.int32)


def _ref_moe_ffn(
    x: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    shared_output: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    xf = x.float()
    wf_gu = w_gu.float()
    wf_dn = w_dn.float()
    twf = topk_weights.float()
    t, h = xf.shape
    out = torch.zeros((t, h), device=x.device, dtype=torch.float32)
    for ti in range(t):
        for ks in range(topk_ids.shape[1]):
            e = int(topk_ids[ti, ks].item())
            gu = xf[ti] @ wf_gu[e].T
            g, u = gu.chunk(2, dim=-1)
            inter = F.silu(g) * u
            y = inter @ wf_dn[e].T
            out[ti] += twf[ti, ks] * y
    if shared_output is not None:
        sh = shared_output.float()
        if shared_gate is not None:
            sh = torch.sigmoid(shared_gate.float().reshape(t, 1)) * sh
        out = out + sh
    return out.to(x.dtype)


class TestMoERouter:
    @pytest.mark.parametrize("e,k", [(8, 2), (64, 4), (128, 8), (256, 8), (512, 10)])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_softmax_router(self, e: int, k: int, dtype: torch.dtype):
        torch.manual_seed(42 + e)
        logits = torch.randn(37, e, device="mps", dtype=dtype) * 2.0
        w, idx = moe_topk_router(logits, k, norm_topk_prob=True, scoring="softmax")
        ref_w, ref_idx = _ref_router(logits, k, norm_topk_prob=True, scoring="softmax")
        assert idx.dtype == torch.int32
        assert w.dtype == dtype
        assert torch.equal(idx.cpu(), ref_idx.cpu())
        torch.testing.assert_close(w.float().cpu(), ref_w.float().cpu(), atol=5e-3, rtol=1e-2)

    @pytest.mark.parametrize("use_bias", [False, True])
    def test_sigmoid_router_deepseek_style(self, use_bias: bool):
        torch.manual_seed(7)
        logits = torch.randn(2, 19, 256, device="mps", dtype=torch.bfloat16)
        bias = torch.randn(256, device="mps", dtype=torch.float32) * 0.1 if use_bias else None
        w, idx = moe_topk_router(
            logits, 8, norm_topk_prob=True, scoring="sigmoid", bias=bias, scaling_factor=2.5
        )
        ref_w, ref_idx = _ref_router(
            logits, 8, norm_topk_prob=True, scoring="sigmoid", bias=bias, scaling_factor=2.5
        )
        assert w.shape == (2, 19, 8)
        assert torch.equal(idx.cpu(), ref_idx.cpu())
        torch.testing.assert_close(w.float().cpu(), ref_w.float().cpu(), atol=1e-2, rtol=1e-2)

    def test_router_empty(self):
        logits = torch.empty(0, 256, device="mps", dtype=torch.bfloat16)
        w, idx = moe_topk_router(logits, 8)
        assert w.shape == (0, 8) and idx.shape == (0, 8)


class TestMoEAlign:
    @pytest.mark.parametrize("t,e,k,bm", [(1, 256, 8, 32), (17, 64, 4, 16), (128, 256, 8, 32), (64, 512, 10, 64)])
    def test_align_invariants(self, t: int, e: int, k: int, bm: int):
        torch.manual_seed(123 + t)
        ids = torch.randint(0, e, (t, k), device="mps", dtype=torch.int32)
        sorted_ids, inv_perm, expert_ids, num_blocks = moe_align_tokens(ids, e, block_size=bm)
        nb = int(num_blocks.item())
        total_pairs = t * k
        assert nb >= (total_pairs + bm - 1) // bm
        assert nb <= expert_ids.shape[0]

        s_cpu = sorted_ids[: nb * bm].cpu().tolist()
        inv_cpu = inv_perm.cpu().tolist()
        exp_cpu = expert_ids[:nb].cpu().tolist()
        ids_flat = ids.reshape(-1).cpu().tolist()

        # Verify bijection on valid pairs & exact expert ownership per block
        seen = set()
        for pair_idx, pos in enumerate(inv_cpu):
            assert 0 <= pos < nb * bm
            assert s_cpu[pos] == pair_idx
            assert exp_cpu[pos // bm] == ids_flat[pair_idx]
            seen.add(pos)
        assert len(seen) == total_pairs
        # Verify every other slot is sentinel == total_pairs
        for pos, val in enumerate(s_cpu):
            if pos not in seen:
                assert val == total_pairs


class TestMoEFFN:
    @pytest.mark.parametrize("backend", ["decode", "prefill"])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_dense_moe_ffn(self, backend: str, dtype: torch.dtype):
        if backend == "prefill" and not hari.has_metal4_support():
            pytest.skip("Metal 4 required for prefill MPP")
        torch.manual_seed(10)
        t, e, k, h, inter = (4 if backend == "decode" else 48), 16, 4, 256, 128
        x = torch.randn(t, h, device="mps", dtype=dtype) * 0.5
        w_gu = torch.randn(e, 2 * inter, h, device="mps", dtype=dtype) * 0.05
        w_dn = torch.randn(e, h, inter, device="mps", dtype=dtype) * 0.05
        logits = torch.randn(t, e, device="mps", dtype=dtype)
        tw, tids = moe_topk_router(logits, k)
        sh = torch.randn(t, h, device="mps", dtype=dtype) * 0.2
        sg = torch.randn(t, 1, device="mps", dtype=dtype)

        out = moe_ffn(
            x, w_gu, w_dn, tw, tids, quant="none", shared_output=sh, shared_gate=sg, backend=backend
        )
        ref = _ref_moe_ffn(x, w_gu, w_dn, tw, tids, shared_output=sh, shared_gate=sg)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.9995, f"cos={cos}"
        torch.testing.assert_close(out.float().cpu(), ref.float().cpu(), atol=5e-2, rtol=5e-2)

    @pytest.mark.parametrize("backend", ["decode", "prefill"])
    @pytest.mark.parametrize("symmetric", [True, False])
    @pytest.mark.parametrize("group_size", [None, 64, 128])
    def test_w4a16_moe_ffn(self, backend: str, symmetric: bool, group_size: int | None):
        if backend == "prefill" and not hari.has_mpp_int4_support():
            pytest.skip("Metal 4 MPP INT4 required")
        torch.manual_seed(20 + (0 if group_size is None else group_size))
        t, e, k, h, inter = (3 if backend == "decode" else 40), 16, 4, 256, 128
        x = torch.randn(t, h, device="mps", dtype=torch.bfloat16) * 0.5
        w_gu_f = torch.randn(e, 2 * inter, h, device="mps", dtype=torch.bfloat16) * 0.05
        w_dn_f = torch.randn(e, h, inter, device="mps", dtype=torch.bfloat16) * 0.05

        q_gu, s_gu, z_gu = hari.quantize_int4(w_gu_f, group_size=group_size, symmetric=symmetric)
        q_dn, s_dn, z_dn = hari.quantize_int4(w_dn_f, group_size=group_size, symmetric=symmetric)
        w_gu_dq = hari.dequantize_int4(q_gu, s_gu, z_gu, group_size=group_size, output_type=torch.bfloat16)
        w_dn_dq = hari.dequantize_int4(q_dn, s_dn, z_dn, group_size=group_size, output_type=torch.bfloat16)

        logits = torch.randn(t, e, device="mps", dtype=torch.bfloat16)
        tw, tids = moe_topk_router(logits, k)
        sh = torch.randn(t, h, device="mps", dtype=torch.bfloat16) * 0.1

        out = moe_ffn(
            x,
            q_gu,
            q_dn,
            tw,
            tids,
            gate_up_scales=s_gu,
            gate_up_zeros=z_gu,
            down_scales=s_dn,
            down_zeros=z_dn,
            quant="w4a16",
            group_size=group_size,
            shared_output=sh,
            backend=backend,
        )
        ref = _ref_moe_ffn(x, w_gu_dq, w_dn_dq, tw, tids, shared_output=sh)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.999, f"cos={cos}"
        torch.testing.assert_close(out.float().cpu(), ref.float().cpu(), atol=5e-2, rtol=5e-2)

    @pytest.mark.parametrize("group_size", [None, 128])
    def test_w4a8_moe_prefill(self, group_size: int | None):
        if not hari.has_mpp_int4_support():
            pytest.skip("Metal 4 MPP INT4 required")
        torch.manual_seed(33)
        t, e, k, h, inter = 64, 16, 4, 256, 128
        x = torch.randn(t, h, device="mps", dtype=torch.bfloat16) * 0.5
        w_gu_f = torch.randn(e, 2 * inter, h, device="mps", dtype=torch.bfloat16) * 0.05
        w_dn_f = torch.randn(e, h, inter, device="mps", dtype=torch.bfloat16) * 0.05

        q_gu, s_gu, _ = hari.quantize_int4(w_gu_f, group_size=group_size, symmetric=True)
        q_dn, s_dn, _ = hari.quantize_int4(w_dn_f, group_size=group_size, symmetric=True)
        w_gu_dq = hari.dequantize_int4(q_gu, s_gu, group_size=group_size, output_type=torch.bfloat16)
        w_dn_dq = hari.dequantize_int4(q_dn, s_dn, group_size=group_size, output_type=torch.bfloat16)

        logits = torch.randn(t, e, device="mps", dtype=torch.bfloat16)
        tw, tids = moe_topk_router(logits, k)

        out = moe_ffn(
            x,
            q_gu,
            q_dn,
            tw,
            tids,
            gate_up_scales=s_gu,
            down_scales=s_dn,
            quant="w4a8",
            group_size=group_size,
            backend="prefill",
        )
        ref = _ref_moe_ffn(x, w_gu_dq, w_dn_dq, tw, tids)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.995, f"cos={cos}"

    @pytest.mark.parametrize("backend", ["decode", "prefill"])
    @pytest.mark.parametrize("group_size", [None, 128])
    def test_w8a16_moe_ffn(self, backend: str, group_size: int | None):
        if backend == "prefill" and not hari.has_metal4_support():
            pytest.skip("Metal 4 required")
        torch.manual_seed(44)
        t, e, k, h, inter = (3 if backend == "decode" else 48), 16, 4, 256, 128
        x = torch.randn(t, h, device="mps", dtype=torch.bfloat16) * 0.5
        w_gu_f = torch.randn(e, 2 * inter, h, device="mps", dtype=torch.bfloat16) * 0.05
        w_dn_f = torch.randn(e, h, inter, device="mps", dtype=torch.bfloat16) * 0.05

        if group_size is None:
            q_gu, s_gu = hari.quantize_int8_rowwise(w_gu_f)
            q_dn, s_dn = hari.quantize_int8_rowwise(w_dn_f)
            w_gu_dq = (q_gu.float() * s_gu.reshape(*w_gu_f.shape[:-1], 1)).to(torch.bfloat16)
            w_dn_dq = (q_dn.float() * s_dn.reshape(*w_dn_f.shape[:-1], 1)).to(torch.bfloat16)
            s_gu = s_gu.reshape(*w_gu_f.shape[:-1])
            s_dn = s_dn.reshape(*w_dn_f.shape[:-1])
        else:
            q_gu, s_gu = hari.quantize_int8_groupwise(w_gu_f, group_size=group_size)
            q_dn, s_dn = hari.quantize_int8_groupwise(w_dn_f, group_size=group_size)
            w_gu_dq = hari.dequantize_int8_groupwise(q_gu, s_gu, group_size=group_size, output_type=torch.bfloat16)
            w_dn_dq = hari.dequantize_int8_groupwise(q_dn, s_dn, group_size=group_size, output_type=torch.bfloat16)

        logits = torch.randn(t, e, device="mps", dtype=torch.bfloat16)
        tw, tids = moe_topk_router(logits, k)

        out = moe_ffn(
            x,
            q_gu,
            q_dn,
            tw,
            tids,
            gate_up_scales=s_gu,
            down_scales=s_dn,
            quant="w8a16",
            group_size=group_size,
            backend=backend,
        )
        ref = _ref_moe_ffn(x, w_gu_dq, w_dn_dq, tw, tids)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.999, f"cos={cos}"

    def test_qwen4_realistic_shape_decode_and_auto(self):
        """Smoke test exact Qwen4-35B-A3B MoE geometry (E=256, K=8, H=2048, I=512)."""
        torch.manual_seed(99)
        e, k, h, inter = 256, 8, 2048, 512
        # Allocate directly as INT4 packed weights (~805 MB total -> easy on Apple Silicon)
        w_gu_q = torch.randint(0, 256, (e, 2 * inter, h // 2), device="mps", dtype=torch.uint8)
        w_dn_q = torch.randint(0, 256, (e, h, inter // 2), device="mps", dtype=torch.uint8)
        s_gu = torch.full((e, 2 * inter, h // 128), 0.01, device="mps", dtype=torch.float32)
        s_dn = torch.full((e, h, inter // 128), 0.01, device="mps", dtype=torch.float32)

        for t in (1, 4):
            x = torch.randn(1, t, h, device="mps", dtype=torch.bfloat16) * 0.5
            logits = torch.randn(1, t, e, device="mps", dtype=torch.bfloat16)
            tw, tids = moe_topk_router(logits, k)
            out = moe_ffn(
                x,
                w_gu_q,
                w_dn_q,
                tw,
                tids,
                gate_up_scales=s_gu,
                down_scales=s_dn,
                quant="w4a16",
                group_size=128,
            )
            assert out.shape == (1, t, h)
            assert torch.isfinite(out).all()
