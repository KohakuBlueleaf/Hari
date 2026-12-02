"""Public Metal 4 FlashAttention dispatch, caching, masking, SWA+Sink & Varlen packing."""

from __future__ import annotations

from functools import lru_cache
import math

import torch
import torch.nn.functional as F

from hari.runtime import MetalDynamicKernel
from .common import (
    _BM,
    _BN,
    _DTYPE_MAP,
    _LOG2E,
    _MASK_BLOCK_CAUSAL,
    _MASK_CAUSAL,
    _MASK_DENSE,
    _dummy_tile_desc,
    _normalize_window_size,
    _use_mpp_hybrid,
)
from .engine_mpp import _build_mpp_hybrid
from .engine_tilelang import _build_tilelang_zero_smem


@lru_cache(maxsize=64)
def compile_dense_attention_kernel(
    head_dim_k: int,
    head_dim_v: int,
    *,
    dtype: str = "float16",
    metal4: bool | None = True,
    has_tail: int | bool = False,
) -> tuple[MetalDynamicKernel, int]:
    """Compile (and cache) a dynamic-shape Metal 4 FlashAttention kernel.

    - ``has_tail=0`` / ``False``: branch-free clean shader (64-aligned Dense & Block-Causal).
    - ``has_tail=1`` / ``True``: fast low-register Causal / arbitrary Block-Causal / tail shader.
    - ``has_tail=2``: unified SWA+Sink & Varlen shader (3-segment dead-gap skipping).
      Engine A folds all tiers into a single unified shader.

    Returns ``(runner, dv_chunk)``.
    """
    if dtype not in ("float16", "bfloat16"):
        raise ValueError(f"Metal 4 attention supports float16/bfloat16, got {dtype}")
    if head_dim_k <= 0 or head_dim_k % 16 != 0:
        raise ValueError(f"head_dim_k must be a positive multiple of 16, got {head_dim_k}")
    if head_dim_v <= 0 or head_dim_v % 32 != 0:
        raise ValueError(f"head_dim_v must be a positive multiple of 32, got {head_dim_v}")

    use_m4 = True if metal4 is None else bool(metal4)
    if _use_mpp_hybrid(head_dim_k, head_dim_v):
        return _build_mpp_hybrid(head_dim_k, head_dim_v, dtype=dtype, masked=int(has_tail))
    return _build_tilelang_zero_smem(head_dim_k, head_dim_v, dtype=dtype, metal4=use_m4)


compile_attention_kernel = compile_dense_attention_kernel


@lru_cache(maxsize=256)
def _cached_meta_and_scale(
    hq: int,
    hkv: int,
    stride_q: int,
    stride_k: int,
    num_kv_blocks: int,
    lk: int,
    lq: int,
    mask_mode: int,
    block_size: int,
    causal_offset: int,
    num_q_blocks: int,
    win_left: int,
    win_right: int,
    sink_tokens: int,
    is_varlen: int,
    scale_log2e: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache small MPS metadata buffers to avoid ~0.30 ms per-call H2D allocation overhead."""
    meta = torch.tensor(
        [
            hq,
            hkv,
            stride_q,
            stride_k,
            hq // hkv,
            num_kv_blocks,
            lk,
            lq,
            mask_mode,
            block_size,
            causal_offset,
            num_q_blocks,
            win_left,
            win_right,
            sink_tokens,
            is_varlen,
        ],
        device="mps",
        dtype=torch.int32,
    )
    scale_buf = torch.tensor([scale_log2e], device="mps", dtype=torch.float32)
    return meta, scale_buf


def _pad_seq_dim(x: torch.Tensor, mult: int) -> tuple[torch.Tensor, int]:
    seq_len = x.shape[2]
    rem = seq_len % mult
    if rem == 0:
        return x.contiguous(), seq_len
    pad = mult - rem
    return F.pad(x, (0, 0, 0, pad)).contiguous(), seq_len + pad


def _resolve_mask_params(
    *,
    is_causal: bool,
    block_causal_size: int | None,
    causal_align: str,
    window_size: tuple[int, int] | int | None,
    sink_tokens: int,
) -> tuple[int, int, int, int, int]:
    if causal_align not in ("bottom_right", "top_left"):
        raise ValueError(f"causal_align must be 'bottom_right' or 'top_left', got {causal_align!r}")
    if block_causal_size is not None and block_causal_size <= 0:
        raise ValueError(f"block_causal_size must be a positive integer, got {block_causal_size}")
    if sink_tokens < 0:
        raise ValueError(f"sink_tokens must be >= 0, got {sink_tokens}")

    if block_causal_size is not None:
        if block_causal_size == 1:
            mask_mode = _MASK_CAUSAL
            blk_size = 1
        else:
            mask_mode = _MASK_BLOCK_CAUSAL
            blk_size = int(block_causal_size)
    elif is_causal:
        mask_mode = _MASK_CAUSAL
        blk_size = 1
    else:
        mask_mode = _MASK_DENSE
        blk_size = 0

    win_left, win_right = _normalize_window_size(
        window_size, is_causal_or_block=(mask_mode != _MASK_DENSE)
    )
    return mask_mode, blk_size, win_left, win_right, int(sink_tokens)


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    block_causal_size: int | None = None,
    causal_align: str = "bottom_right",
    window_size: tuple[int, int] | int | None = None,
    sink_tokens: int = 0,
    out: torch.Tensor | None = None,
    metal4: bool | None = True,
) -> torch.Tensor:
    """Run Metal 4 FlashAttention (Dense, Causal, Block-Causal, or SWA + Sink) on 4D MPS tensors.

    Parameters
    ----------
    q : ``(B, H_q, L_q, D_K)`` ``float16`` or ``bfloat16`` MPS tensor
    k : ``(B, H_kv, L_k, D_K)`` matching dtype MPS tensor
    v : ``(B, H_kv, L_k, D_V)`` matching dtype MPS tensor
    scale : softmax scaling factor (default ``1 / sqrt(D_K)``)
    is_causal : enable standard autoregressive causal mask (ignored if ``block_causal_size`` is set)
    block_causal_size : optional block size ``B >= 1`` for Block-Causal attention
    causal_align : ``"bottom_right"`` (default: ``pos_q = r + (L_k - L_q)``) or ``"top_left"`` (``pos_q = r``)
    window_size : optional Sliding Window specification:
        - ``(left, right)`` tuple (FlashAttention-2 convention: ``pos_q - left <= c <= pos_q + right``,
          ``-1`` = unbounded)
        - ``int W``: ``(W - 1, -1)`` for causal/block-causal (window of ``W`` recent tokens) or
          ``(W, W)`` for dense (symmetric half-width ``W``)
    sink_tokens : number of leading sink tokens ``S >= 0`` that always remain visible (subject to
        upper causal/window bound) even when outside ``window_size``
    out : optional pre-allocated ``(B, H_q, L_q, D_V)`` contiguous output tensor
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be 4D tensors of shape (B, H, L, D)")
    if q.device.type != "mps" or k.device.type != "mps" or v.device.type != "mps":
        raise ValueError("q, k, v must be MPS tensors")
    if q.dtype not in _DTYPE_MAP or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(
            f"flash_attention requires matching float16 or bfloat16 tensors, "
            f"got q={q.dtype}, k={k.dtype}, v={v.dtype}"
        )

    mask_mode, blk_size, win_left, win_right, sink_n = _resolve_mask_params(
        is_causal=is_causal,
        block_causal_size=block_causal_size,
        causal_align=causal_align,
        window_size=window_size,
        sink_tokens=sink_tokens,
    )

    dtype_name = _DTYPE_MAP[q.dtype]
    b, hq, lq, dk = q.shape
    bk, hkv, lk, dkk = k.shape
    bv, hvv, lvv, dv = v.shape
    if b != bk or b != bv:
        raise ValueError(f"Batch mismatch: q={b}, k={bk}, v={bv}")
    if hkv != hvv or lk != lvv or dk != dkk:
        raise ValueError(f"Shape mismatch: q={q.shape}, k={k.shape}, v={v.shape}")
    if hq % hkv != 0:
        raise ValueError(f"GQA requires H_q ({hq}) divisible by H_kv ({hkv})")

    has_window = (win_left >= 0 or win_right >= 0)
    use_br_offset = (causal_align == "bottom_right") and (mask_mode != _MASK_DENSE or has_window)
    causal_offset = (lk - lq) if use_br_offset else 0

    qc, lq_pad = _pad_seq_dim(q, _BM)
    kc, lk_pad = _pad_seq_dim(k, _BN)
    vc, _ = _pad_seq_dim(v, _BN)

    if lq_pad == lq and out is not None:
        if out.shape != (b, hq, lq, dv) or not out.is_contiguous() or out.dtype != q.dtype:
            raise ValueError(f"out must be contiguous {q.dtype} with shape {(b, hq, lq, dv)}")
        out_pad = out
    else:
        out_pad = torch.empty((b, hq, lq_pad, dv), device=q.device, dtype=q.dtype)

    if scale is None:
        scale = 1.0 / math.sqrt(dk)

    if _use_mpp_hybrid(dk, dv):
        is_clean_dense = (mask_mode == _MASK_DENSE and not has_window and lk % _BN == 0)
        is_clean_block_causal = (
            mask_mode == _MASK_BLOCK_CAUSAL
            and not has_window
            and blk_size % _BN == 0
            and causal_offset >= 0
            and causal_offset % _BN == 0
            and lk % _BN == 0
        )
        if has_window:
            mask_tier = 2
        elif is_clean_dense or is_clean_block_causal:
            mask_tier = 0
        else:
            mask_tier = 1
    else:
        mask_tier = 0

    runner, dv_chunk = compile_dense_attention_kernel(
        dk, dv, dtype=dtype_name, metal4=metal4, has_tail=mask_tier
    )

    num_q_blocks = lq_pad // _BM
    num_kv_blocks = lk_pad // _BN
    meta, scale_buf = _cached_meta_and_scale(
        hq,
        hkv,
        lq_pad,
        lk_pad,
        num_kv_blocks,
        lk,
        lq,
        mask_mode,
        blk_size,
        causal_offset,
        num_q_blocks,
        win_left,
        win_right,
        sink_n,
        0,
        float(scale * _LOG2E),
    )

    grid = (
        num_q_blocks,
        b * hq,
        dv // dv_chunk,
    )
    runner.launch(
        qc.view(-1, dk),
        kc.view(-1, dk),
        vc.view(-1, dv),
        out_pad.view(-1, dv),
        meta,
        scale_buf,
        _dummy_tile_desc(),
        grid=grid,
    )

    if lq_pad == lq:
        return out_pad
    result = out_pad[:, :, :lq, :].contiguous()
    if out is not None:
        out.copy_(result)
        return out
    return result


@lru_cache(maxsize=128)
def _build_varlen_tile_desc(
    cu_q_tuple: tuple[int, ...],
    cu_k_tuple: tuple[int, ...],
    mask_mode: int,
    blk_size: int,
    br_align: int,
    win_left: int,
) -> tuple[torch.Tensor, int]:
    """Build load-balanced ``(num_tiles, 5)`` int32 descriptor table on MPS for Varlen packing.

    Each row is ``[q_doc_start, lq_doc, k_doc_start, lk_doc, local_q_block_idx]``.
    Tiles are sorted by descending estimated KV block work to eliminate GPU tail-wave imbalance.
    """
    tiles: list[tuple[int, int, int, int, int, int]] = []
    num_docs = len(cu_q_tuple) - 1
    for d in range(num_docs):
        qs, qe = cu_q_tuple[d], cu_q_tuple[d + 1]
        ks, ke = cu_k_tuple[d], cu_k_tuple[d + 1]
        lq_doc = qe - qs
        lk_doc = ke - ks
        if lq_doc <= 0:
            continue
        n_q_blks = (lq_doc + _BM - 1) // _BM
        off = (lk_doc - lq_doc) if br_align else 0
        for lb in range(n_q_blks):
            r_hi = min((lb + 1) * _BM - 1, lq_doc - 1)
            if mask_mode == _MASK_DENSE:
                work = lk_doc
            else:
                pos = r_hi + off
                if pos < 0:
                    work = 0
                elif mask_mode == _MASK_CAUSAL:
                    work = min(lk_doc, pos + 1)
                else:
                    work = min(lk_doc, ((pos // blk_size) + 1) * blk_size)
            if win_left >= 0 and work > win_left + _BM:
                work = win_left + _BM
            tiles.append((work, qs, lq_doc, ks, lk_doc, lb))

    # Schedule heaviest tiles first across M5 Max GPU cores
    tiles.sort(key=lambda t: t[0], reverse=True)
    if not tiles:
        return _dummy_tile_desc(), 0
    rows = [[t[1], t[2], t[3], t[4], t[5]] for t in tiles]
    return torch.tensor(rows, device="mps", dtype=torch.int32), len(rows)


def flash_attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor | list[int] | tuple[int, ...],
    cu_seqlens_k: torch.Tensor | list[int] | tuple[int, ...],
    *,
    scale: float | None = None,
    is_causal: bool = False,
    block_causal_size: int | None = None,
    causal_align: str = "bottom_right",
    window_size: tuple[int, int] | int | None = None,
    sink_tokens: int = 0,
    head_first: bool = False,
    metal4: bool | None = True,
) -> torch.Tensor:
    """Run Metal 4 Varlen / Document-Packing FlashAttention with zero cross-document leakage.

    Parameters
    ----------
    q : ``(total_q, H_q, D_K)`` (default) or ``(H_q, total_q, D_K)`` when ``head_first=True``
    k : ``(total_k, H_kv, D_K)`` (default) or ``(H_kv, total_k, D_K)`` when ``head_first=True``
    v : ``(total_k, H_kv, D_V)`` (default) or ``(H_kv, total_k, D_V)`` when ``head_first=True``
    cu_seqlens_q : cumulative document start offsets of length ``num_docs + 1``
    cu_seqlens_k : cumulative key/value offsets of length ``num_docs + 1``
    is_causal, block_causal_size, causal_align, window_size, sink_tokens :
        same masking semantics as ``flash_attention()``, applied independently inside each document
    head_first : set ``True`` for zero-copy ``(H, total_tokens, D)`` layout; default ``False``
        accepts standard FlashAttention ``(total_tokens, H, D)`` layout.
    """
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("Varlen q, k, v must be 3D tensors: (total, H, D) or (H, total, D) if head_first=True")
    if q.device.type != "mps" or k.device.type != "mps" or v.device.type != "mps":
        raise ValueError("q, k, v must be MPS tensors")
    if q.dtype not in _DTYPE_MAP or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(
            f"flash_attention_varlen requires matching float16 or bfloat16 tensors, "
            f"got q={q.dtype}, k={k.dtype}, v={v.dtype}"
        )

    cu_q = tuple(int(x) for x in (cu_seqlens_q.tolist() if isinstance(cu_seqlens_q, torch.Tensor) else cu_seqlens_q))
    cu_k = tuple(int(x) for x in (cu_seqlens_k.tolist() if isinstance(cu_seqlens_k, torch.Tensor) else cu_seqlens_k))
    if len(cu_q) != len(cu_k) or len(cu_q) < 2:
        raise ValueError(f"cu_seqlens_q and cu_seqlens_k must have identical length >= 2, got {len(cu_q)} and {len(cu_k)}")

    mask_mode, blk_size, win_left, win_right, sink_n = _resolve_mask_params(
        is_causal=is_causal,
        block_causal_size=block_causal_size,
        causal_align=causal_align,
        window_size=window_size,
        sink_tokens=sink_tokens,
    )

    if head_first:
        hq, total_q, dk = q.shape
        hkv, total_k, dkk = k.shape
        hvv, total_v, dv = v.shape
        q_hf, k_hf, v_hf = q.contiguous(), k.contiguous(), v.contiguous()
    else:
        total_q, hq, dk = q.shape
        total_k, hkv, dkk = k.shape
        total_v, hvv, dv = v.shape
        q_hf = q.transpose(0, 1).contiguous()
        k_hf = k.transpose(0, 1).contiguous()
        v_hf = v.transpose(0, 1).contiguous()

    if hkv != hvv or total_k != total_v or dk != dkk:
        raise ValueError(f"Shape mismatch: q={q.shape}, k={k.shape}, v={v.shape}")
    if hq % hkv != 0:
        raise ValueError(f"GQA requires H_q ({hq}) divisible by H_kv ({hkv})")
    if cu_q[0] != 0 or cu_k[0] != 0 or cu_q[-1] != total_q or cu_k[-1] != total_k:
        raise ValueError(
            f"cu_seqlens must start at 0 and end at total tokens: "
            f"cu_q=({cu_q[0]}..{cu_q[-1]}) vs {total_q}, cu_k=({cu_k[0]}..{cu_k[-1]}) vs {total_k}"
        )

    if total_q == 0:
        return torch.empty((hq, 0, dv) if head_first else (0, hq, dv), device=q.device, dtype=q.dtype)

    # Only pad the tail of Q / K / V by 64 guard rows when the LAST non-empty document's
    # length is not a multiple of BM/BN (prevents out-of-bounds vector/tile reads at buffer end).
    # Output never needs padding because every write is guarded by `q_row + r < lq_doc`!
    last_lq = 0
    last_lk = 0
    for d in range(len(cu_q) - 2, -1, -1):
        if cu_q[d + 1] > cu_q[d]:
            last_lq = cu_q[d + 1] - cu_q[d]
            break
    for d in range(len(cu_k) - 2, -1, -1):
        if cu_k[d + 1] > cu_k[d]:
            last_lk = cu_k[d + 1] - cu_k[d]
            break

    if last_lq % _BM != 0:
        q_pad = F.pad(q_hf, (0, 0, 0, _BM)).contiguous()
        stride_q = total_q + _BM
    else:
        q_pad = q_hf
        stride_q = total_q

    if last_lk % _BN != 0:
        k_pad = F.pad(k_hf, (0, 0, 0, _BN)).contiguous()
        v_pad = F.pad(v_hf, (0, 0, 0, _BN)).contiguous()
        stride_k = total_k + _BN
    else:
        k_pad = k_hf
        v_pad = v_hf
        stride_k = total_k

    # Note: Engine A uses stride_q for both Q and O; allocate O with stride_q only when Q was padded
    out_hf = torch.empty((hq, stride_q, dv), device=q.device, dtype=q.dtype)

    has_window = (win_left >= 0 or win_right >= 0)
    br_align = 1 if (causal_align == "bottom_right" and (mask_mode != _MASK_DENSE or has_window)) else 0
    tile_desc, num_tiles = _build_varlen_tile_desc(cu_q, cu_k, mask_mode, blk_size, br_align, win_left)

    if scale is None:
        scale = 1.0 / math.sqrt(dk)

    dtype_name = _DTYPE_MAP[q.dtype]
    mask_tier = 2 if _use_mpp_hybrid(dk, dv) else 0
    runner, dv_chunk = compile_dense_attention_kernel(
        dk, dv, dtype=dtype_name, metal4=metal4, has_tail=mask_tier
    )

    meta, scale_buf = _cached_meta_and_scale(
        hq,
        hkv,
        stride_q,
        stride_k,
        0,
        total_k,
        total_q,
        mask_mode,
        blk_size,
        br_align,
        num_tiles,
        win_left,
        win_right,
        sink_n,
        1,
        float(scale * _LOG2E),
    )

    if num_tiles > 0:
        runner.launch(
            q_pad.view(-1, dk),
            k_pad.view(-1, dk),
            v_pad.view(-1, dv),
            out_hf.view(-1, dv),
            meta,
            scale_buf,
            tile_desc,
            grid=(num_tiles, hq, dv // dv_chunk),
        )

    if head_first:
        return out_hf if stride_q == total_q else out_hf[:, :total_q, :].contiguous()
    return out_hf[:, :total_q, :].transpose(0, 1).contiguous()


def dense_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    out: torch.Tensor | None = None,
    metal4: bool | None = True,
) -> torch.Tensor:
    """Backward-compatible wrapper for Dense FlashAttention (``is_causal=False``)."""
    return flash_attention(q, k, v, scale=scale, is_causal=False, out=out, metal4=metal4)
