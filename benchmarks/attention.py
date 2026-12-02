"""Benchmark Metal 4 FlashAttention v6 (Dense, Causal, Block-Causal, SWA+Sink & Varlen; FP16 & BF16) vs PyTorch MPS SDPA."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from rich.console import Console
from rich.panel import Panel

import hari  # noqa: F401
from hari.runtime import get_system_info, require_mps
from hari.bench import (
    BenchMetrics,
    benchmark_op,
    print_results,
    save_results_json,
    verify_close,
)
from hari.ops.attention import (
    _normalize_window_size,
    compile_attention_kernel,
    flash_attention,
    flash_attention_varlen,
)


def _build_bool_mask(
    lq: int,
    lk: int,
    *,
    device: torch.device,
    is_causal: bool = False,
    block_causal_size: int | None = None,
    causal_align: str = "bottom_right",
    window_size: tuple[int, int] | int | None = None,
    sink_tokens: int = 0,
) -> torch.Tensor | None:
    is_causal_or_blk = is_causal or (block_causal_size is not None)
    wl, wr = _normalize_window_size(window_size, is_causal_or_block=is_causal_or_blk)
    has_window = (wl >= 0 or wr >= 0)
    if not is_causal_or_blk and not has_window:
        return None
    offset = (lk - lq) if causal_align == "bottom_right" else 0
    q_pos = torch.arange(lq, device=device).unsqueeze(1) + offset
    k_pos = torch.arange(lk, device=device).unsqueeze(0)
    allowed_upper = torch.ones((lq, lk), device=device, dtype=torch.bool)
    if block_causal_size is not None and block_causal_size > 1:
        allowed_upper &= (q_pos >= 0) & ((k_pos // block_causal_size) <= (q_pos // block_causal_size))
    elif is_causal_or_blk:
        allowed_upper &= (q_pos >= 0) & (k_pos <= q_pos)
    if wr >= 0:
        allowed_upper &= (q_pos + wr >= 0) & (k_pos <= q_pos + wr)
    if wl >= 0:
        in_win = k_pos >= (q_pos - wl)
        in_sink = (k_pos < sink_tokens) if sink_tokens > 0 else torch.zeros_like(in_win)
        return allowed_upper & (in_win | in_sink)
    return allowed_upper


def _valid_qk_pairs(
    lq: int,
    lk: int,
    *,
    is_causal: bool = False,
    block_causal_size: int | None = None,
    causal_align: str = "bottom_right",
    window_size: tuple[int, int] | int | None = None,
    sink_tokens: int = 0,
) -> int:
    is_causal_or_blk = is_causal or (block_causal_size is not None)
    wl, wr = _normalize_window_size(window_size, is_causal_or_block=is_causal_or_blk)
    has_window = (wl >= 0 or wr >= 0)
    if not is_causal_or_blk and not has_window:
        return lq * lk
    offset = (lk - lq) if causal_align == "bottom_right" else 0
    total = 0
    for r in range(lq):
        pos = r + offset
        lim = lk - 1
        if block_causal_size is not None and block_causal_size > 1:
            if pos < 0:
                continue
            lim = min(lim, ((pos // block_causal_size) + 1) * block_causal_size - 1)
        elif is_causal_or_blk:
            if pos < 0:
                continue
            lim = min(lim, pos)
        if wr >= 0:
            if pos + wr < 0:
                continue
            lim = min(lim, pos + wr)
        if lim < 0:
            continue
        if wl >= 0:
            lo = max(0, pos - wl)
            cnt_win = max(0, lim - lo + 1)
            cnt_sink = max(0, min(sink_tokens, lo, lim + 1)) if sink_tokens > 0 else 0
            total += cnt_win + cnt_sink
        else:
            total += lim + 1
    return total


def _ref_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = False,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    b, hq, lq, dk = q.shape
    _, hkv, lk, dv = v.shape
    if dk == dv and hasattr(F, "scaled_dot_product_attention"):
        if attn_mask is not None:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, enable_gqa=(hq != hkv))
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=(hq != hkv))
    scale = 1.0 / math.sqrt(dk)
    kf = k.repeat_interleave(hq // hkv, dim=1) if hq != hkv else k
    vf = v.repeat_interleave(hq // hkv, dim=1) if hq != hkv else v
    scores = torch.matmul(q, kf.transpose(-2, -1)) * scale
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    elif is_causal:
        m = _build_bool_mask(lq, lk, device=q.device, is_causal=True, causal_align="bottom_right")
        scores = scores.masked_fill(~m.unsqueeze(0).unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0).to(q.dtype)
    return torch.matmul(probs, vf)


def _ref_varlen_pytorch_loop(
    q_hf: torch.Tensor,
    k_hf: torch.Tensor,
    v_hf: torch.Tensor,
    cu_seqlens: list[int],
    *,
    is_causal: bool = False,
    per_doc_masks: list[torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """PyTorch MPS baseline for Varlen packing: per-document SDPA loop over packed (H, total, D)."""
    outs = []
    for d in range(len(cu_seqlens) - 1):
        s, e = cu_seqlens[d], cu_seqlens[d + 1]
        qd = q_hf[:, s:e, :].unsqueeze(0)
        kd = k_hf[:, s:e, :].unsqueeze(0)
        vd = v_hf[:, s:e, :].unsqueeze(0)
        m = per_doc_masks[d] if per_doc_masks is not None else None
        od = _ref_attention(qd, kd, vd, is_causal=(is_causal and m is None), attn_mask=m).squeeze(0)
        outs.append(od)
    return torch.cat(outs, dim=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Metal 4 FlashAttention v6.")
    parser.add_argument("--dtype", choices=["fp16", "bf16", "both"], default="both")
    parser.add_argument(
        "--mode",
        choices=["dense", "causal", "block-causal", "swa", "varlen", "swa-varlen", "all"],
        default="all",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    console = Console()
    info = get_system_info()
    device = require_mps()

    dtype_list = (
        [("fp16", torch.float16), ("bf16", torch.bfloat16)]
        if args.dtype == "both"
        else [("fp16", torch.float16)] if args.dtype == "fp16" else [("bf16", torch.bfloat16)]
    )

    console.print(
        Panel.fit(
            f"[bold]Chip:[/bold] {info.chip}  |  [bold]macOS:[/bold] {info.macos_version}\n"
            f"[bold]TileLang:[/bold] {info.tilelang_version}  |  [bold]PyTorch:[/bold] {info.torch_version}\n"
            f"[bold]Metal 4:[/bold] {info.metal4_available}  |  [bold]Mode:[/bold] {args.mode}  |  [bold]Dtypes:[/bold] {[d for d, _ in dtype_list]}",
            title="FlashAttention v6 Benchmark Environment",
        )
    )

    # Tuple: (label, B, Hq, Hkv, Lq, Lk, DK, DV, is_causal, block_causal_size, align, window_size, sink_tokens)
    batched_cases: list[tuple] = []
    if args.mode in ("dense", "all"):
        batched_cases.extend([
            ("dense:sdxl-4k-d64",    1, 10, 10, 4096, 4096,  64,  64, False, None, "bottom_right", None, 0),
            ("dense:mha-2k-d128",    2, 16, 16, 2048, 2048, 128, 128, False, None, "bottom_right", None, 0),
            ("dense:gqa-4k-d128",    2, 32,  8, 4096, 4096, 128, 128, False, None, "bottom_right", None, 0),
            ("dense:mha-4k-d256",    1, 16, 16, 4096, 4096, 256, 256, False, None, "bottom_right", None, 0),
            ("dense:mla-2k-192x128", 2, 16, 16, 2048, 2048, 192, 128, False, None, "bottom_right", None, 0),
        ])
    if args.mode in ("causal", "all"):
        batched_cases.extend([
            ("causal:mha-4k-d64",    1, 16, 16, 4096, 4096,  64,  64, True, None, "bottom_right", None, 0),
            ("causal:mha-2k-d128",   2, 16, 16, 2048, 2048, 128, 128, True, None, "bottom_right", None, 0),
            ("causal:gqa-4k-d128",   2, 32,  8, 4096, 4096, 128, 128, True, None, "bottom_right", None, 0),
            ("causal:gqa-8k-d128",   1, 32,  8, 8192, 8192, 128, 128, True, None, "bottom_right", None, 0),
            ("causal:chunk-512x4k",  2, 32,  8,  512, 4096, 128, 128, True, None, "bottom_right", None, 0),
            ("causal:mha-4k-d256",   1, 16, 16, 4096, 4096, 256, 256, True, None, "bottom_right", None, 0),
            ("causal:mla-2k-192x128",2, 16, 16, 2048, 2048, 192, 128, True, None, "bottom_right", None, 0),
        ])
    if args.mode in ("block-causal", "all"):
        batched_cases.extend([
            ("blk64:gqa-4k-d128",    2, 32,  8, 4096, 4096, 128, 128, False,  64, "bottom_right", None, 0),
            ("blk128:gqa-4k-d128",   2, 32,  8, 4096, 4096, 128, 128, False, 128, "bottom_right", None, 0),
            ("blk32:gqa-4k-d128",    2, 32,  8, 4096, 4096, 128, 128, False,  32, "bottom_right", None, 0),
            ("blk64:mha-4k-d64",     1, 16, 16, 4096, 4096,  64,  64, False,  64, "bottom_right", None, 0),
            ("blk64:mla-2k-192x128", 2, 16, 16, 2048, 2048, 192, 128, False,  64, "bottom_right", None, 0),
        ])
    if args.mode in ("swa", "swa-varlen", "all"):
        batched_cases.extend([
            ("swa512:gqa-8k-d128",      1, 32,  8, 8192, 8192, 128, 128, True, None, "bottom_right", 512, 0),
            ("swa512+s4:gqa-8k-d128",   1, 32,  8, 8192, 8192, 128, 128, True, None, "bottom_right", 512, 4),
            ("swa256+s4:gqa-4k-d128",   2, 32,  8, 4096, 4096, 128, 128, True, None, "bottom_right", 256, 4),
            ("swa256+s4:mha-4k-d64",    1, 16, 16, 4096, 4096,  64,  64, True, None, "bottom_right", 256, 4),
            ("swa256+s4:mla-2k-192x128",2, 16, 16, 2048, 2048, 192, 128, True, None, "bottom_right", 256, 4),
        ])

    # Varlen cases: (label, Hq, Hkv, DK, DV, doc_lens, is_causal, blk, win, sink)
    varlen_cases: list[tuple] = []
    if args.mode in ("varlen", "swa-varlen", "all"):
        docs8 = [128, 256, 384, 512, 512, 640, 768, 896]   # sum = 4096
        docs16 = [64, 96, 128, 160, 192, 224, 256, 256, 256, 288, 320, 320, 352, 384, 384, 416]  # sum = 4096
        varlen_cases.extend([
            ("varlen:8doc-4k-causal",   32,  8, 128, 128, docs8,  True,  None, None, 0),
            ("varlen:16doc-4k-causal",  32,  8, 128, 128, docs16, True,  None, None, 0),
            ("varlen:8doc-4k-swa256+4", 32,  8, 128, 128, docs8,  True,  None,  256, 4),
            ("varlen:8doc-4k-d64-caus", 16, 16,  64,  64, docs8,  True,  None, None, 0),
            ("varlen:8doc-4k-mla192",   16, 16, 192, 128, docs8,  True,  None, None, 0),
        ])

    compile_attention_kernel.cache_clear()
    results: list[BenchMetrics] = []

    for dtype_label, td in dtype_list:
        tol = 2e-2 if td == torch.float16 else 4e-2

        for label, b, hq, hkv, lq, lk, dk, dv, is_causal, blk_sz, align, win, sink in batched_cases:
            q = torch.randn(b, hq, lq, dk, device=device, dtype=td) * 0.5
            k = torch.randn(b, hkv, lk, dk, device=device, dtype=td) * 0.5
            v = torch.randn(b, hkv, lk, dv, device=device, dtype=td) * 0.5
            out = torch.empty(b, hq, lq, dv, device=device, dtype=td)

            valid_pairs = _valid_qk_pairs(
                lq, lk, is_causal=is_causal, block_causal_size=blk_sz, causal_align=align,
                window_size=win, sink_tokens=sink,
            )
            flops = 2.0 * b * hq * valid_pairs * (dk + dv)
            bytes_moved = 2.0 * (b * hq * lq * dk + b * hkv * lk * (dk + dv) + b * hq * lq * dv)
            shape_str = f"{b}x{hq}/{hkv}x{lq}x{lk} ({dk}/{dv})"

            need_pt_mask = (blk_sz is not None) or (win is not None) or (is_causal and lq != lk)
            pt_mask = (
                _build_bool_mask(
                    lq, lk, device=device, is_causal=is_causal, block_causal_size=blk_sz,
                    causal_align=align, window_size=win, sink_tokens=sink,
                )
                if need_pt_mask
                else None
            )

            ref_out = _ref_attention(q, k, v, is_causal=(is_causal and not need_pt_mask), attn_mask=pt_mask)
            torch.mps.synchronize()
            ref = benchmark_op(
                name=label,
                backend="pytorch-mps",
                shape=shape_str,
                dtype=dtype_label,
                fn=lambda: _ref_attention(q, k, v, is_causal=(is_causal and not need_pt_mask), attn_mask=pt_mask),
                flops=flops,
                bytes_moved=bytes_moved,
                warmup=args.warmup,
                iters=args.iters,
            )
            results.append(ref)

            flash_attention(
                q, k, v, is_causal=is_causal, block_causal_size=blk_sz, causal_align=align,
                window_size=win, sink_tokens=sink, out=out,
            )
            torch.mps.synchronize()
            tl_ver = verify_close(out, ref_out, rtol=tol, atol=tol)
            results.append(
                benchmark_op(
                    name=label,
                    backend="tilelang-metal4",
                    shape=shape_str,
                    dtype=dtype_label,
                    fn=lambda: flash_attention(
                        q, k, v, is_causal=is_causal, block_causal_size=blk_sz, causal_align=align,
                        window_size=win, sink_tokens=sink, out=out,
                    ),
                    flops=flops,
                    bytes_moved=bytes_moved,
                    ref_ms=ref.median_ms,
                    verification=tl_ver,
                    warmup=args.warmup,
                    iters=args.iters,
                )
            )

        for label, hq, hkv, dk, dv, doc_lens, is_causal, blk_sz, win, sink in varlen_cases:
            cu = [0]
            for ln in doc_lens:
                cu.append(cu[-1] + ln)
            total_tok = cu[-1]

            # Use head_first=True so both PyTorch per-doc SDPA and our varlen kernel avoid transpose noise
            q_hf = torch.randn(hq, total_tok, dk, device=device, dtype=td) * 0.5
            k_hf = torch.randn(hkv, total_tok, dk, device=device, dtype=td) * 0.5
            v_hf = torch.randn(hkv, total_tok, dv, device=device, dtype=td) * 0.5

            valid_pairs = sum(
                _valid_qk_pairs(ln, ln, is_causal=is_causal, block_causal_size=blk_sz, window_size=win, sink_tokens=sink)
                for ln in doc_lens
            )
            flops = 2.0 * hq * valid_pairs * (dk + dv)
            bytes_moved = 2.0 * (hq * total_tok * (dk + dv) + hkv * total_tok * (dk + dv))
            shape_str = f"{len(doc_lens)}d:{total_tok}x{hq}/{hkv} ({dk}/{dv})"

            per_doc_masks = None
            if blk_sz is not None or win is not None:
                per_doc_masks = [
                    _build_bool_mask(ln, ln, device=device, is_causal=is_causal, block_causal_size=blk_sz, window_size=win, sink_tokens=sink)
                    for ln in doc_lens
                ]

            ref_out = _ref_varlen_pytorch_loop(q_hf, k_hf, v_hf, cu, is_causal=is_causal, per_doc_masks=per_doc_masks)
            torch.mps.synchronize()
            ref = benchmark_op(
                name=label,
                backend="pytorch-mps-loop",
                shape=shape_str,
                dtype=dtype_label,
                fn=lambda: _ref_varlen_pytorch_loop(q_hf, k_hf, v_hf, cu, is_causal=is_causal, per_doc_masks=per_doc_masks),
                flops=flops,
                bytes_moved=bytes_moved,
                warmup=args.warmup,
                iters=args.iters,
            )
            results.append(ref)

            tl_out = flash_attention_varlen(
                q_hf, k_hf, v_hf, cu, cu,
                is_causal=is_causal, block_causal_size=blk_sz, window_size=win, sink_tokens=sink, head_first=True,
            )
            torch.mps.synchronize()
            tl_ver = verify_close(tl_out, ref_out, rtol=tol, atol=tol)
            results.append(
                benchmark_op(
                    name=label,
                    backend="tilelang-metal4",
                    shape=shape_str,
                    dtype=dtype_label,
                    fn=lambda: flash_attention_varlen(
                        q_hf, k_hf, v_hf, cu, cu,
                        is_causal=is_causal, block_causal_size=blk_sz, window_size=win, sink_tokens=sink, head_first=True,
                    ),
                    flops=flops,
                    bytes_moved=bytes_moved,
                    ref_ms=ref.median_ms,
                    verification=tl_ver,
                    warmup=args.warmup,
                    iters=args.iters,
                )
            )

    print_results(results, title=f"FlashAttention v6 Benchmark — {info.chip}")
    cinfo = compile_attention_kernel.cache_info()
    total_runs = (len(batched_cases) + len(varlen_cases)) * len(dtype_list)
    console.print(
        f"[bold]Shader cache summary:[/bold] {cinfo.misses} unique shaders compiled, "
        f"{cinfo.hits} cache hits across {total_runs} shape×mode×dtype runs."
    )

    if args.json is not None:
        saved = save_results_json(results, args.json, metadata=asdict(info))
        console.print(f"[dim]Saved JSON report to {saved}[/dim]")


if __name__ == "__main__":
    main()
