"""Unit tests for P4.2 Dilated Causal Conv1d (hari.ops.conv) and Gated DeltaNet (hari.ops.linear_attn)."""

import pytest
import torch
import torch.nn.functional as F

from hari.ops.conv import causal_conv1d, causal_conv1d_step, causal_conv1d_varlen
from hari.ops.linear_attn import (
    gdn_chunk_prefill,
    gdn_recurrent_step,
    gdn_rms_norm_gated,
    gdn_state_dequantize,
    gdn_state_quantize,
    gdn_state_shape,
)

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")


def _ref_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    dilation: int = 1,
    activation: str | None = "silu",
) -> torch.Tensor:
    # x: [B, L, D], weight: [D, W]
    b, seq_len, d = x.shape
    w = weight.shape[-1]
    pad = (w - 1) * dilation
    xf = x.float().transpose(1, 2)  # [B, D, L]
    xf_pad = F.pad(xf, (pad, 0))
    y = F.conv1d(
        xf_pad,
        weight.float().unsqueeze(1),
        bias.float() if bias is not None else None,
        dilation=dilation,
        groups=d,
    )
    if activation == "silu":
        y = F.silu(y)
    return y.transpose(1, 2).to(x.dtype)


def _ref_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    init_state: torch.Tensor | None = None,
    scale: float | None = None,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, L, Hk, dk], v: [B, L, Hv, dv], g, beta: [B, L, Hv]
    bsz, seq_len, hk, dk = q.shape
    hv, dv = v.shape[2], v.shape[3]
    rep = hv // hk
    qf = q.float()
    kf = k.float()
    vf = v.float()
    if use_qk_l2norm:
        qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
        kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    sc = (dk**-0.5) if scale is None else scale
    qf = qf * sc
    if rep > 1:
        qf = qf.repeat_interleave(rep, dim=2)
        kf = kf.repeat_interleave(rep, dim=2)
    h = (
        torch.zeros((bsz, hv, dv, dk), device=q.device, dtype=torch.float32)
        if init_state is None
        else init_state.float().clone()
    )
    outs = []
    for t in range(seq_len):
        gt = torch.exp(g[:, t, :].float())[:, :, None, None]
        bt = beta[:, t, :].float()[:, :, None]
        kt = kf[:, t, :, :]  # [B, Hv, dk]
        qt = qf[:, t, :, :]  # [B, Hv, dk]
        vt = vf[:, t, :, :]  # [B, Hv, dv]
        h = h * gt
        kv_mem = torch.einsum("bhvk,bhk->bhv", h, kt)
        delta = (vt - kv_mem) * bt
        h = h + torch.einsum("bhv,bhk->bhvk", delta, kt)
        ot = torch.einsum("bhvk,bhk->bhv", h, qt)
        outs.append(ot)
    return torch.stack(outs, dim=1).to(v.dtype), h


class TestCausalConv1d:
    @pytest.mark.parametrize("width,dilation", [(4, 1), (4, 3), (3, 2)])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    @pytest.mark.parametrize("use_bias", [False, True])
    def test_prefill_then_step_equivalence(self, width: int, dilation: int, dtype: torch.dtype, use_bias: bool):
        """Prefill first half then step-by-step second half must match full reference Conv1d."""
        torch.manual_seed(11 + width * 10 + dilation)
        b, l_pre, l_dec, d = 3, 19, 11, 512
        l_tot = l_pre + l_dec
        x = torch.randn(b, l_tot, d, device="mps", dtype=dtype) * 0.5
        w = torch.randn(d, width, device="mps", dtype=dtype) * 0.2
        bias = torch.randn(d, device="mps", dtype=dtype) * 0.1 if use_bias else None

        ref = _ref_causal_conv1d(x, w, bias=bias, dilation=dilation, activation="silu")

        state_len = (width - 1) * dilation
        state = torch.zeros(b, d, state_len, device="mps", dtype=dtype)
        y_pre = causal_conv1d(x[:, :l_pre, :], w, bias=bias, state=state, dilation=dilation, activation="silu")

        y_dec_list = []
        for t in range(l_pre, l_tot):
            yt = causal_conv1d_step(x[:, t, :], w, state, bias=bias, dilation=dilation, activation="silu")
            y_dec_list.append(yt.unsqueeze(1))
        y_full = torch.cat([y_pre] + y_dec_list, dim=1)

        tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
        torch.testing.assert_close(y_full.float().cpu(), ref.float().cpu(), atol=tol, rtol=tol)

    def test_varlen_packed_with_slot_pool(self):
        """Tokenomos-style packed sequences with 1-indexed slot pool and null slot 0."""
        torch.manual_seed(42)
        d, width, dilation = 256, 4, 3
        state_len = (width - 1) * dilation
        lens = [7, 15, 4]
        cu = torch.tensor([0, 7, 22, 26], device="mps", dtype=torch.int32)
        x = torch.randn(sum(lens), d, device="mps", dtype=torch.bfloat16) * 0.5
        w = torch.randn(d, width, device="mps", dtype=torch.bfloat16) * 0.2

        pool = torch.zeros(6, d, state_len, device="mps", dtype=torch.bfloat16)
        slots = torch.tensor([3, 1, 5], device="mps", dtype=torch.int32)
        init = torch.zeros(3, device="mps", dtype=torch.int32)

        y = causal_conv1d_varlen(x, w, cu, state=pool, slots=slots, init=init, dilation=dilation)
        for s_idx, (a, b_end) in enumerate(zip([0, 7, 22], [7, 22, 26])):
            ref_s = _ref_causal_conv1d(x[a:b_end].unsqueeze(0), w, dilation=dilation)[0]
            torch.testing.assert_close(y[a:b_end].float().cpu(), ref_s.float().cpu(), atol=2e-2, rtol=2e-2)

        # Verify decode step using slot pool (including null slot 0 -> zeros)
        x_next = torch.randn(4, d, device="mps", dtype=torch.bfloat16) * 0.5
        dec_slots = torch.tensor([3, 0, 5, 1], device="mps", dtype=torch.int32)
        y_step = causal_conv1d_step(x_next, w, pool, dilation=dilation, slots=dec_slots)
        assert torch.equal(y_step[1].cpu(), torch.zeros(d, dtype=torch.bfloat16))
        # Sequence 0 (slot 3) step must match reference appended by 1 token
        seq0_full = torch.cat([x[0:7], x_next[0:1]], dim=0).unsqueeze(0)
        ref0 = _ref_causal_conv1d(seq0_full, w, dilation=dilation)[0, -1]
        torch.testing.assert_close(y_step[0].float().cpu(), ref0.float().cpu(), atol=2e-2, rtol=2e-2)


class TestGDN:
    @pytest.mark.parametrize("state_format", ["fp32", "bf16", "int8"])
    @pytest.mark.parametrize("seq_len", [1, 4])
    def test_recurrent_step_and_mtp_multistep(self, state_format: str, seq_len: int):
        torch.manual_seed(77 + seq_len)
        bsz, hk, hv, dk, dv = 2, 4, 8, 128, 128
        q = torch.randn(bsz, seq_len, hk, dk, device="mps", dtype=torch.bfloat16) * 0.5
        k = torch.randn(bsz, seq_len, hk, dk, device="mps", dtype=torch.bfloat16) * 0.5
        v = torch.randn(bsz, seq_len, hv, dv, device="mps", dtype=torch.bfloat16) * 0.5
        a = torch.randn(bsz, seq_len, hv, device="mps", dtype=torch.bfloat16) * 0.3
        b_raw = torch.randn(bsz, seq_len, hv, device="mps", dtype=torch.bfloat16) * 0.3
        A_log = torch.randn(hv, device="mps", dtype=torch.float32) * 0.2 - 1.0
        dt_bias = torch.randn(hv, device="mps", dtype=torch.float32) * 0.1

        init_fp32 = torch.randn(bsz, hv, dv, dk, device="mps", dtype=torch.float32) * 0.1
        state = gdn_state_quantize(init_fp32, state_format)
        init_dq = gdn_state_dequantize(state, dk, state_format)

        g_ref = -torch.exp(A_log) * F.softplus(a.float() + dt_bias)
        beta_ref = torch.sigmoid(b_raw.float())
        ref_out, ref_h = _ref_gdn(q, k, v, g_ref, beta_ref, init_state=init_dq)

        out = gdn_recurrent_step(
            q, k, v, state, a=a, b=b_raw, A_log=A_log, dt_bias=dt_bias, state_format=state_format
        )
        final_dq = gdn_state_dequantize(state, dk, state_format)

        cos_o = F.cosine_similarity(out.float().flatten(), ref_out.float().flatten(), dim=0).item()
        cos_h = F.cosine_similarity(final_dq.flatten(), ref_h.flatten(), dim=0).item()
        min_cos = 0.995 if state_format == "int8" else 0.9995
        assert cos_o > min_cos, f"state_format={state_format}, cos_o={cos_o}"
        assert cos_h > min_cos, f"state_format={state_format}, cos_h={cos_h}"

    def test_recurrent_step_slot_pool_with_null_slot(self):
        torch.manual_seed(55)
        hk, hv, dk, dv = 4, 8, 64, 64
        st_shape, st_dtype = gdn_state_shape(hv, dv, dk, "int8")
        pool = torch.zeros((5, *st_shape), device="mps", dtype=st_dtype)
        # Initialize slots 2 and 4
        init2 = torch.randn(1, hv, dv, dk, device="mps", dtype=torch.float32) * 0.1
        pool[2].copy_(gdn_state_quantize(init2, "int8")[0])

        q = torch.randn(2, hk, dk, device="mps", dtype=torch.bfloat16) * 0.5
        k = torch.randn(2, hk, dk, device="mps", dtype=torch.bfloat16) * 0.5
        v = torch.randn(2, hv, dv, device="mps", dtype=torch.bfloat16) * 0.5
        g = -torch.rand(2, hv, device="mps", dtype=torch.float32) * 0.5
        beta = torch.rand(2, hv, device="mps", dtype=torch.float32) * 0.5
        slots = torch.tensor([2, 0], device="mps", dtype=torch.int32)

        out = gdn_recurrent_step(q, k, v, pool, g=g, beta=beta, state_format="int8", slots=slots)
        assert torch.equal(out[1].cpu(), torch.zeros(hv, dv, dtype=torch.bfloat16))
        ref_out, _ = _ref_gdn(
            q[0:1].unsqueeze(1),
            k[0:1].unsqueeze(1),
            v[0:1].unsqueeze(1),
            g[0:1].unsqueeze(1),
            beta[0:1].unsqueeze(1),
            init_state=gdn_state_dequantize(gdn_state_quantize(init2, "int8"), dk, "int8"),
        )
        cos = F.cosine_similarity(out[0].float().flatten(), ref_out[0, 0].float().flatten(), dim=0).item()
        assert cos > 0.998

    @pytest.mark.parametrize("seq_len", [17, 32, 75, 128])
    @pytest.mark.parametrize("dk,dv", [(64, 64), (128, 128)])
    @pytest.mark.parametrize("has_init", [False, True])
    def test_chunk_prefill_batched_and_decode_continuity(self, seq_len: int, dk: int, dv: int, has_init: bool):
        """Chunked WY prefill must match exact recurrent reference AND continue seamlessly into decode!"""
        torch.manual_seed(100 + seq_len + dk)
        bsz, hk, hv = 2, 4, 8
        q = torch.randn(bsz, seq_len + 2, hk, dk, device="mps", dtype=torch.bfloat16) * 0.4
        k = torch.randn(bsz, seq_len + 2, hk, dk, device="mps", dtype=torch.bfloat16) * 0.4
        v = torch.randn(bsz, seq_len + 2, hv, dv, device="mps", dtype=torch.bfloat16) * 0.4
        a = torch.randn(bsz, seq_len + 2, hv, device="mps", dtype=torch.bfloat16) * 0.3
        b_raw = torch.randn(bsz, seq_len + 2, hv, device="mps", dtype=torch.bfloat16) * 0.3
        A_log = torch.randn(hv, device="mps", dtype=torch.float32) * 0.2 - 1.5
        dt_bias = torch.randn(hv, device="mps", dtype=torch.float32) * 0.1
        init_st = (
            torch.randn(bsz, hv, dv, dk, device="mps", dtype=torch.float32) * 0.1 if has_init else None
        )

        g_ref = -torch.exp(A_log) * F.softplus(a.float() + dt_bias)
        beta_ref = torch.sigmoid(b_raw.float())
        ref_full, ref_h_full = _ref_gdn(q, k, v, g_ref, beta_ref, init_state=init_st)

        # Prefill first seq_len tokens via chunked WY kernel
        y_pre, st = gdn_chunk_prefill(
            q[:, :seq_len],
            k[:, :seq_len],
            v[:, :seq_len],
            a=a[:, :seq_len],
            b=b_raw[:, :seq_len],
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=init_st,
            output_final_state=True,
        )
        # Continue last 2 tokens via recurrent decode kernel
        y_dec = gdn_recurrent_step(
            q[:, seq_len:],
            k[:, seq_len:],
            v[:, seq_len:],
            st,
            a=a[:, seq_len:],
            b=b_raw[:, seq_len:],
            A_log=A_log,
            dt_bias=dt_bias,
        )
        y_all = torch.cat([y_pre, y_dec], dim=1)

        cos_o = F.cosine_similarity(y_all.float().flatten(), ref_full.float().flatten(), dim=0).item()
        cos_h = F.cosine_similarity(st.float().flatten(), ref_h_full.float().flatten(), dim=0).item()
        assert cos_o > 0.999, f"cos_o={cos_o}"
        assert cos_h > 0.999, f"cos_h={cos_h}"

    def test_chunk_prefill_varlen_packed(self):
        torch.manual_seed(202)
        lens = [13, 64, 37]
        hk, hv, dk, dv = 4, 8, 128, 128
        total = sum(lens)
        cu = torch.tensor([0, 13, 77, 114], device="mps", dtype=torch.int32)
        q = torch.randn(total, hk, dk, device="mps", dtype=torch.bfloat16) * 0.4
        k = torch.randn(total, hk, dk, device="mps", dtype=torch.bfloat16) * 0.4
        v = torch.randn(total, hv, dv, device="mps", dtype=torch.bfloat16) * 0.4
        g = -torch.rand(total, hv, device="mps", dtype=torch.float32) * 0.4
        beta = torch.rand(total, hv, device="mps", dtype=torch.float32) * 0.4

        out, fin = gdn_chunk_prefill(q, k, v, g=g, beta=beta, cu_seqlens=cu, output_final_state=True)
        assert fin.shape == (3, hv, dv, dk)
        for idx, (s, e) in enumerate(zip([0, 13, 77], [13, 77, 114])):
            ref_o, ref_h = _ref_gdn(
                q[s:e].unsqueeze(0),
                k[s:e].unsqueeze(0),
                v[s:e].unsqueeze(0),
                g[s:e].unsqueeze(0),
                beta[s:e].unsqueeze(0),
            )
            cos_o = F.cosine_similarity(out[s:e].float().flatten(), ref_o[0].float().flatten(), dim=0).item()
            cos_h = F.cosine_similarity(fin[idx].float().flatten(), ref_h[0].float().flatten(), dim=0).item()
            assert cos_o > 0.999 and cos_h > 0.999

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_gdn_rms_norm_gated(self, dtype: torch.dtype):
        torch.manual_seed(303)
        o = torch.randn(17, 32, 128, device="mps", dtype=dtype) * 0.5
        z = torch.randn(17, 32, 128, device="mps", dtype=dtype) * 0.5
        w = torch.randn(128, device="mps", dtype=dtype) * 0.5 + 1.0

        y = gdn_rms_norm_gated(o, z, w, eps=1e-6)
        of = o.float()
        rstd = torch.rsqrt(of.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        ref = (of * rstd * w.float() * F.silu(z.float())).to(dtype)
        tol = 2e-2 if dtype == torch.bfloat16 else 3e-3
        torch.testing.assert_close(y.float().cpu(), ref.float().cpu(), atol=tol, rtol=tol)
