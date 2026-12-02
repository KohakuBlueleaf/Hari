"""Sweep FlashAttention throughput across sequence lengths and head dimensions on Apple Silicon.

Produces the exact measurements plotted in docs/images/seqlen-{light,dark}.svg
and docs/images/headdim-{light,dark}.svg.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from rich.console import Console

import hari  # noqa: F401
from hari.bench import measure_mps_ms
from hari.ops.attention import _normalize_window_size, flash_attention
from hari.runtime import get_system_info, require_mps


def _bool_mask(
    lq: int,
    lk: int,
    *,
    device: torch.device,
    is_causal: bool = False,
    block_causal_size: int | None = None,
    window_size: tuple[int, int] | None = None,
    sink_tokens: int = 0,
) -> torch.Tensor | None:
    is_c = is_causal or (block_causal_size is not None)
    wl, wr = _normalize_window_size(window_size, is_causal_or_block=is_c)
    if not is_c and wl < 0 and wr < 0:
        return None
    q_pos = torch.arange(lq, device=device).unsqueeze(1) + (lk - lq)
    k_pos = torch.arange(lk, device=device).unsqueeze(0)
    mask = torch.ones((lq, lk), device=device, dtype=torch.bool)
    if block_causal_size is not None and block_causal_size > 1:
        mask &= (q_pos >= 0) & ((k_pos // block_causal_size) <= (q_pos // block_causal_size))
    elif is_c:
        mask &= (q_pos >= 0) & (k_pos <= q_pos)
    if wr >= 0:
        mask &= (q_pos + wr >= 0) & (k_pos <= q_pos + wr)
    if wl >= 0:
        in_win = k_pos >= (q_pos - wl)
        in_sink = (k_pos < sink_tokens) if sink_tokens > 0 else torch.zeros_like(in_win)
        mask &= in_win | in_sink
    return mask


def _active_flops(
    b: int,
    hq: int,
    s: int,
    dk: int,
    dv: int,
    *,
    is_causal: bool = False,
    block_causal_size: int | None = None,
    window_size: tuple[int, int] | None = None,
    sink_tokens: int = 0,
) -> float:
    mask = _bool_mask(
        s, s,
        device=torch.device("cpu"),
        is_causal=is_causal,
        block_causal_size=block_causal_size,
        window_size=window_size,
        sink_tokens=sink_tokens,
    )
    active = int(mask.sum().item()) if mask is not None else s * s
    return 2.0 * b * hq * active * (dk + dv)


def _time_pair(
    b: int,
    hq: int,
    hkv: int,
    s: int,
    dk: int,
    dv: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    is_causal: bool = False,
    block_causal_size: int | None = None,
    window_size: tuple[int, int] | None = None,
    sink_tokens: int = 0,
    warmup: int = 6,
    iters: int = 16,
) -> tuple[float, float, float, float]:
    """Return (pt_ms, hari_ms, pt_tf, hari_tf)."""
    q = torch.randn(b, hq, s, dk, device=device, dtype=dtype) * 0.2
    k = torch.randn(b, hkv, s, dk, device=device, dtype=dtype) * 0.2
    v = torch.randn(b, hkv, s, dv, device=device, dtype=dtype) * 0.2
    out = torch.empty((b, hq, s, dv), device=device, dtype=dtype)

    flops = _active_flops(
        b, hq, s, dk, dv,
        is_causal=is_causal,
        block_causal_size=block_causal_size,
        window_size=window_size,
        sink_tokens=sink_tokens,
    )

    use_native_causal = is_causal and block_causal_size is None and window_size is None and sink_tokens == 0
    attn_mask = None if (use_native_causal or (not is_causal and block_causal_size is None and window_size is None)) else _bool_mask(
        s, s,
        device=device,
        is_causal=is_causal,
        block_causal_size=block_causal_size,
        window_size=window_size,
        sink_tokens=sink_tokens,
    )

    if dk == dv:
        def pt_fn():
            return F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                is_causal=use_native_causal,
                enable_gqa=(hq != hkv),
            )
    else:
        def pt_fn():
            k_e = k.repeat_interleave(hq // hkv, dim=1) if hq != hkv else k
            v_e = v.repeat_interleave(hq // hkv, dim=1) if hq != hkv else v
            scores = torch.matmul(q, k_e.transpose(-2, -1)) * (dk ** -0.5)
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            elif use_native_causal:
                cm = torch.tril(torch.ones((s, s), device=device, dtype=torch.bool))
                scores = scores.masked_fill(~cm, float("-inf"))
            p = torch.softmax(scores.float(), dim=-1).to(dtype)
            return torch.matmul(p, v_e)

    def hari_fn():
        return flash_attention(
            q, k, v,
            is_causal=is_causal,
            block_causal_size=block_causal_size,
            window_size=window_size,
            sink_tokens=sink_tokens,
            out=out,
        )

    repeats = 3 if s <= 1024 else 1
    pt_ms = measure_mps_ms(pt_fn, warmup=warmup, iters=iters, repeats=repeats)[0]
    hari_ms = measure_mps_ms(hari_fn, warmup=warmup, iters=iters, repeats=repeats)[0]
    pt_tf = flops / (pt_ms * 1e-3) / 1e12
    hari_tf = flops / (hari_ms * 1e-3) / 1e12
    return pt_ms, hari_ms, pt_tf, hari_tf


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep seq_len and head_dim for Hari FlashAttention.")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    console = Console()
    device = require_mps()
    info = get_system_info()

    # 1. Sequence-length sweep (GQA 32/8, D=128, fixed 8192 tokens/call)
    seq_lens = [512, 1024, 2048, 4096, 8192]
    seq_modes = [
        ("dense", dict(is_causal=False, block_causal_size=None, window_size=None, sink_tokens=0)),
        ("causal", dict(is_causal=True, block_causal_size=None, window_size=None, sink_tokens=0)),
        ("blk64", dict(is_causal=False, block_causal_size=64, window_size=None, sink_tokens=0)),
        ("swa512+s4", dict(is_causal=True, block_causal_size=None, window_size=(512, 0), sink_tokens=4)),
    ]
    seq_rows = []
    console.print("[bold cyan]=== Sequence-Length Sweep (GQA 32/8, D=128, 8192 tok/call) ===[/bold cyan]")
    for mode, kw in seq_modes:
        for s in seq_lens:
            b = max(1, 8192 // s)
            pt16_ms, h16_ms, pt16_tf, h16_tf = _time_pair(b, 32, 8, s, 128, 128, torch.float16, device, **kw)
            ptb_ms, hb_ms, ptb_tf, hb_tf = _time_pair(b, 32, 8, s, 128, 128, torch.bfloat16, device, **kw)
            row = dict(
                mode=mode, s=s, b=b,
                pt_fp16_ms=pt16_ms, hari_fp16_ms=h16_ms, pt_fp16_tf=pt16_tf, hari_fp16_tf=h16_tf,
                pt_bf16_ms=ptb_ms, hari_bf16_ms=hb_ms, pt_bf16_tf=ptb_tf, hari_bf16_tf=hb_tf,
            )
            seq_rows.append(row)
            console.print(
                f"{mode:10s} S={s:4d} (B={b:2d}) | "
                f"FP16 PT {pt16_tf:5.2f} TF ({pt16_ms:5.2f}ms) vs Hari {h16_tf:5.2f} TF ({h16_ms:5.2f}ms, {pt16_ms/h16_ms:5.2f}x) | "
                f"BF16 PT {ptb_tf:5.2f} vs Hari {hb_tf:5.2f} TF ({ptb_ms/hb_ms:5.2f}x)"
            )

    # 2. Head-dimension sweep (B=2, 16/16 heads, S=2048)
    head_dims = [
        ("64", 64, 64),
        ("96", 96, 96),
        ("128", 128, 128),
        ("192/128", 192, 128),
        ("256", 256, 256),
    ]
    dim_rows = []
    console.print("\n[bold cyan]=== Head-Dimension Sweep (B=2, 16/16 heads, S=2048) ===[/bold cyan]")
    for is_causal in (False, True):
        mode = "causal" if is_causal else "dense"
        for lbl, dk, dv in head_dims:
            pt16_ms, h16_ms, pt16_tf, h16_tf = _time_pair(2, 16, 16, 2048, dk, dv, torch.float16, device, is_causal=is_causal)
            ptb_ms, hb_ms, ptb_tf, hb_tf = _time_pair(2, 16, 16, 2048, dk, dv, torch.bfloat16, device, is_causal=is_causal)
            row = dict(
                mode=mode, label=lbl, dk=dk, dv=dv,
                pt_fp16_ms=pt16_ms, hari_fp16_ms=h16_ms, pt_fp16_tf=pt16_tf, hari_fp16_tf=h16_tf,
                pt_bf16_ms=ptb_ms, hari_bf16_ms=hb_ms, pt_bf16_tf=ptb_tf, hari_bf16_tf=hb_tf,
            )
            dim_rows.append(row)
            console.print(
                f"{mode:7s} D={lbl:7s} | "
                f"FP16 PT {pt16_tf:5.2f} TF vs Hari {h16_tf:5.2f} TF ({pt16_ms/h16_ms:5.2f}x) | "
                f"BF16 PT {ptb_tf:5.2f} TF vs Hari {hb_tf:5.2f} TF ({ptb_ms/hb_ms:5.2f}x)"
            )

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"metadata": asdict(info), "seqlen": seq_rows, "headdim": dim_rows}, indent=2))
        console.print(f"[dim]Saved sweep JSON to {args.json}[/dim]")


if __name__ == "__main__":
    main()
