"""Generate all Komorebi / Komorebi-Prism style dual-theme SVG figures for docs/images/.

usage: python docs/images/generate_all.py [output_dir]    (standard library only)

Every number is taken from verified Apple M5 Max (Mac17,7, 40-core GPU, Metal 4,
macOS 26.7.1, TileLang 0.1.16, PyTorch 2.15.0) benchmark runs.
"""

from __future__ import annotations

import sys
from pathlib import Path

from draw import Svg, axis_x, chip, legend, panel, width, write_figures

# ---------------------------------------------------------------------------
# Verified benchmark data (Apple M5 Max, 40-core GPU, 128 GB / 614 GB/s)
# ---------------------------------------------------------------------------

# Step-by-step FP16 optimization stages on key shapes (TFLOPS)
EVOLUTION = [
    ("Stage 1", "Scalar tile\nbaseline", 1.65, 1.86, 1.95),
    ("Stage 2", "Cooperative\nQ@K^T MMA", 3.80, 4.50, 5.03),
    ("Stage 3", "Zero-SMEM\n0-barrier", 8.01, 7.65, 7.37),
    ("Stage 4", "Reg-resident\nQ & O", 20.52, 16.73, 16.58),
    ("Stage 5", "Hybrid MPP\n2-warp Q@K", 41.37, 29.42, 26.10),
    ("Stage 6", "4-warp MPP +\nHW reduce_rows", 53.61, 43.20, 43.70),
]

# Dense & Causal (FP16 & BF16) — TFLOPS: (label, shape_sub, pt_fp16, tl_fp16, pt_bf16, tl_bf16)
DENSE_CAUSAL = [
    ("dense: gqa-4k-d128", "2×32/8 · 4K · D128", 50.25, 53.05, 50.27, 53.13),
    ("dense: mha-2k-d128", "2×16/16 · 2K · D128", 41.19, 42.53, 41.58, 43.01),
    ("dense: sdxl-4k-d64", "1×10/10 · 4K · D64", 43.55, 42.41, 45.54, 41.91),
    ("dense: mla-2k-192/128", "2×16/16 · 2K · MLA", 8.29, 42.19, 8.32, 42.50),
    ("dense: mha-4k-d256", "1×16/16 · 4K · D256", 15.74, 33.96, 15.18, 33.57),
    ("causal: gqa-8k-d128", "1×32/8 · 8K · D128", 51.24, 50.24, 51.06, 49.71),
    ("causal: gqa-4k-d128", "2×32/8 · 4K · D128", 49.50, 47.62, 49.28, 47.69),
    ("causal: mha-4k-d64", "1×16/16 · 4K · D64", 38.31, 43.49, 37.90, 41.72),
    ("causal: chunk-512×4k", "2×32/8 · BR align", 28.25, 36.41, 29.39, 36.21),
    ("causal: mla-2k-192/128", "2×16/16 · 2K · MLA", 3.48, 36.65, 3.48, 35.43),
    ("causal: mha-4k-d256", "1×16/16 · 4K · D256", 12.33, 31.74, 12.37, 31.92),
]

# Block-Causal (FP16 & BF16) — TFLOPS
BLOCK_CAUSAL = [
    ("blk128: gqa-4k-d128", "P=128 · 2×32/8 · 4K", 20.05, 52.65, 19.23, 48.68),
    ("blk64: gqa-4k-d128", "P=64 · 2×32/8 · 4K", 19.74, 52.21, 20.17, 52.19),
    ("blk32: gqa-4k-d128", "P=32 · 2×32/8 · 4K", 16.16, 46.20, 17.85, 44.11),
    ("blk64: mha-4k-d64", "P=64 · 1×16/16 · 4K", 16.98, 41.15, 17.97, 45.16),
    ("blk64: mla-2k-192/128", "P=64 · 2×16/16 · MLA", 3.67, 38.60, 3.67, 39.84),
]

# Sliding Window + Sink Tokens — latency ms (lower is better): (label, sub, pt_fp16, tl_fp16, pt_bf16, tl_bf16)
SWA_SINK = [
    ("swa512: gqa-8k-d128", "W=(512,0) · 8K", 28.539, 2.696, 27.846, 2.700),
    ("swa512+s4: gqa-8k-d128", "StreamingLLM · 8K", 28.706, 2.986, 28.183, 2.982),
    ("swa256+s4: gqa-4k-d128", "W=(256,0)+4 · 2×4K", 14.273, 2.179, 13.885, 2.185),
    ("swa256+s4: mla-2k", "192/128 · 2×2K", 12.254, 0.929, 12.246, 0.953),
    ("swa256+s4: mha-4k-d64", "Engine A · D64 · 4K", 1.963, 0.934, 1.880, 0.623),
]

# Varlen Document Packing — latency ms (lower is better)
VARLEN = [
    ("8doc-4k: mla 192/128", "causal · 16/16", 4.004, 0.779, 4.074, 0.817),
    ("8doc-4k: swa256+s4", "SWA+Sink · 32/8", 1.859, 0.988, 1.805, 0.976),
    ("8doc-4k: d128 causal", "GQA 32/8 · D128", 1.129, 1.066, 1.134, 1.072),
    ("16doc-4k: d128 causal", "short docs · 32/8", 1.010, 1.163, 1.040, 1.166),
    ("8doc-4k: d64 causal", "Engine A · 16/16", 0.469, 0.305, 0.447, 0.293),
]

# Starter kernels: Memory-bound GB/s (vs 614 GB/s peak)
MEM_PRIMITIVES = [
    ("vector_add", "16M · FP32", 465.0, 471.7),
    ("silu_mul (SwiGLU)", "16M · FP16", 281.3, 422.9),
    ("rmsnorm", "2048×4096 · FP16", 37.4, 381.6),
    ("softmax", "2048×4096 · FP16", 270.6, 304.4),
]

# GEMM FP16 (TFLOPS): (shape, pt, m3_ss, m4_64, m4_128)
GEMM_PRIMITIVES = [
    ("1024 × 1024 × 1024", 24.27, 9.45, 26.79, 14.75),
    ("2048 × 2048 × 2048", 36.08, 12.57, 35.33, 28.89),
    ("4096 × 4096 × 4096", 57.40, 14.65, 48.48, 42.52),
]


# ---------------------------------------------------------------------------
# Figure 0: Apple M5 Max 40-Core GPU Architecture & FlashAttention Teaser
# ---------------------------------------------------------------------------

def draw_teaser(theme: str) -> str:
    W = 1040
    s = Svg(theme, "Hari — Apple M5 Max 40-Core GPU Metal 4 Architecture and FlashAttention mapping", W)
    c = s.c

    # Outer header band
    s.text(20, 30, "Hari — Apple M5 Max 40-Core Metal 4 GPU Architecture", 16.5, c["fg"], bold=True)
    s.text(
        W - 20,
        30,
        "40 cores · Neural Accelerators · 128 GB Unified Memory (614 GB/s) · ~66–70 TF peak",
        11.2,
        c["mute"],
        anchor="end",
    )

    # -----------------------------------------------------------------------
    # Top-Left: 40-Core GPU Die (2 × 20-core halves) + Unified Memory / SLC
    # -----------------------------------------------------------------------
    lx, ly, lw, lh = 20, 44, 520, 336
    s.rect(lx, ly, lw, lh, c["box"], c["line"], rx=7, sw=1.2, layer=0)
    s.text(lx + 14, ly + 22, "40-Core GPU Grid (wave-scheduled across all cores)", 13.0, c["b"][0], bold=True)
    s.text(lx + lw - 14, ly + 22, "e.g. gqa-4k: 4,096 threadgroups", 10.8, c["mute"], anchor="end")

    # Unified Memory + SLC bars across top of die
    mx, my, mw = lx + 14, ly + 34, lw - 28
    s.rect(mx, my, mw, 26, c["dram"], c["rule"], rx=4, sw=1.0)
    s.text(mx + mw / 2, my + 17, "128 GB Unified Memory  ·  512-bit LPDDR5X  ·  614 GB/s", 11.0, c["fg"], bold=True, anchor="middle")

    sy = my + 32
    s.rect(mx, sy, mw, 24, c["y"][2], c["y"][0], rx=4, sw=1.0)
    s.text(mx + mw / 2, sy + 15.5, "System-Level Cache (SLC)  —  GQA K, V tiles shared across 4 Q-head groups", 10.6, c["y"][0], bold=True, anchor="middle")

    # Arrows from SLC down to the two 20-core clusters
    for ax_pos in (lx + 138, lx + 382):
        s.line(ax_pos, sy + 24, ax_pos, sy + 42, "y", sw=1.5)

    # Two 20-core GPU clusters (each 5 cols × 4 rows = 20 cores -> 40 cores total)
    cl_y = sy + 44
    cl_w = 236
    cl_h = 166
    cell_w, cell_h = 40, 31
    gap_x, gap_y = 5, 5

    # Color pattern representing 4 GQA head-groups executing simultaneously across all 40 cores
    group_colors = ("b", "w", "m", "r")
    zoom_core_xy = None

    for cl_idx, cl_x in enumerate((lx + 14, lx + 270)):
        s.rect(cl_x, cl_y, cl_w, cl_h, c["bg"], c["line"], rx=5, sw=1.0, layer=0)
        s.text(
            cl_x + 8,
            cl_y + 15,
            f"GPU Half {cl_idx}  (20 cores · 20 Neural Accel.)",
            10.2,
            c["mute"],
            bold=True,
        )
        gx0 = cl_x + 8
        gy0 = cl_y + 22
        for r in range(4):
            for col_i in range(5):
                cid = cl_idx * 20 + r * 5 + col_i
                cx = gx0 + col_i * (cell_w + gap_x)
                cy = gy0 + r * (cell_h + gap_y)
                gclr = group_colors[(r + cl_idx * 2) % 4]
                is_zoom = (cl_idx == 1 and r == 1 and col_i == 4)  # Core 29 (right edge, clean connector!)
                edge, mid, pale = c[gclr]
                if is_zoom:
                    s.rect(cx - 1.5, cy - 1.5, cell_w + 3, cell_h + 3, c["a"][1], c["a"][0], rx=4, sw=2.0)
                    zoom_core_xy = (cx + cell_w + 1.5, cy + cell_h / 2)
                else:
                    s.rect(cx, cy, cell_w, cell_h, pale, edge, rx=3, sw=1.0)
                # Core label + tiny Neural Accelerator bar inside each core
                s.text(cx + cell_w / 2, cy + 12.5, f"C{cid:02d}", 9.2, c["fg"], bold=is_zoom, mono=True, anchor="middle")
                na_fill = c["a"][0] if is_zoom else edge
                s.rect(cx + 5, cy + 18, cell_w - 10, 7, na_fill, rx=1.5, opacity=0.85 if is_zoom else 0.55)
                s.text(cx + cell_w / 2, cy + 24, "NA", 6.8, c["ink"], bold=True, mono=True, anchor="middle")

    # Compact legend tucked strictly inside left panel (lx+14 .. lx+506)
    leg_y = cl_y + cl_h + 18
    cx_leg = lx + 14
    for lbl_l, clr_l in (
        ("GQA Groups 0–3 (40 cores)", "b"),
        ("NA: Neural Accel.", "w"),
        ("Zoomed core", "a"),
    ):
        edge, mid, _ = c[clr_l]
        s.rect(cx_leg, leg_y - 9, 11, 11, mid, edge, rx=2, sw=1)
        s.text(cx_leg + 15, leg_y, lbl_l, 10.6, c["fg"])
        cx_leg += 24 + width(lbl_l, 10.6)
    s.text(
        lx + 14,
        ly + lh - 11,
        "Grid (Q_tiles, B×H_q) saturates all 40 cores; causal/SWA dead tiles early-skip without loading K, V.",
        10.2,
        c["mute"],
    )

    # -----------------------------------------------------------------------
    # Top-Right: Zoomed Inside 1 M5 Max GPU Core (Metal 4 Threadgroup)
    # -----------------------------------------------------------------------
    rx, ry, rw, rh = 576, 44, 444, 336
    s.rect(rx, ry, rw, rh, c["box"], c["a"][0], rx=7, sw=1.5, layer=0)
    s.text(rx + 14, ry + 22, "Inside 1 GPU Core (Metal 4)", 13.0, c["a"][0], bold=True)
    s.text(rx + rw - 14, ry + 22, "4 warps · 128 th · 64×64", 10.4, c["mute"], mono=True, anchor="end")

    # Zoom connector arrow from Core 29 to the magnified Core box
    if zoom_core_xy is not None:
        zx, zy = zoom_core_xy
        s.poly([(zx, zy), (lx + lw + 18, zy), (lx + lw + 18, ry + 110), (rx - 3, ry + 110)], "a", sw=2.0, dash="4 2")

    # Engine B primary on-core pipeline (3 clean vertical stages)
    ix = rx + 14
    iw = rw - 28

    # Stage 1: 4 SIMD-groups Q @ K^T -> FP32 cS registers
    st1_y = ry + 36
    s.rect(ix, st1_y, iw, 68, c["b"][2], c["b"][0], rx=5, sw=1.2)
    s.text(ix + 10, st1_y + 17, "1. Q @ K^T  —  4× SIMD-Group Neural Accelerators", 11.4, c["b"][0], bold=True)
    s.text(ix + iw - 10, st1_y + 17, "0 B S_smem", 10.2, c["r"][0], bold=True, mono=True, anchor="end")
    for w_i in range(4):
        wx = ix + 10 + w_i * 100
        chip(s, wx, st1_y + 25, 92, 34, f"Warp {w_i}", "b", sub="16×64 FP32 cS", mono=True, size=10.2)

    s.line(ix + iw / 2, st1_y + 68, ix + iw / 2, st1_y + 84, "y", sw=1.7)

    # Stage 2: Hardware reduce_rows + Threadgroup SRAM
    st2_y = st1_y + 86
    s.rect(ix, st2_y, iw, 68, c["y"][2], c["y"][0], rx=5, sw=1.2)
    s.text(ix + 10, st2_y + 17, "2. Online Softmax & On-Chip Threadgroup SRAM", 11.4, c["y"][0], bold=True)
    s.text(ix + iw - 10, st2_y + 17, "8.25 KB total", 10.2, c["y"][0], bold=True, mono=True, anchor="end")
    chip(s, ix + 10, st2_y + 25, 166, 34, "HW reduce_rows", "y", sub="exact FP32 max & sum", mono=True, size=10.2)
    s.line(ix + 178, st2_y + 42, ix + 194, st2_y + 42, "y", sw=1.5)
    chip(s, ix + 196, st2_y + 25, 114, 34, "P_smem (8 KB)", "y", sub="64×64 fp16/bf16", mono=True, size=9.8)
    chip(s, ix + 318, st2_y + 25, 88, 34, "bounds", "m", sub="256 B table", mono=True, size=9.8)

    s.line(ix + iw / 2, st2_y + 68, ix + iw / 2, st2_y + 84, "r", sw=1.7)

    # Stage 3: Cooperative 4-warp P @ V -> FP32 cO registers
    st3_y = st2_y + 86
    s.rect(ix, st3_y, iw, 58, c["r"][2], c["r"][0], rx=5, sw=1.2)
    s.text(ix + 10, st3_y + 17, "3. P @ V  —  Cooperative 4-Warp MMA (execution_simdgroups<4>)", 11.2, c["r"][0], bold=True)
    s.text(ix + 10, st3_y + 34, "All 4 warps share P_smem × V directly into distributed FP32 cO registers", 10.4, c["fg"])
    s.text(ix + 10, st3_y + 49, "Native FP16 & BF16 (bfloat×bfloat→float) · 1× final write to Unified RAM", 10.2, c["mute"])

    # Compact Engine A note at bottom of core panel
    ea_y = st3_y + 65
    s.rect(ix, ea_y, iw, 34, c["w"][2], c["w"][0], rx=5, sw=1.0)
    s.text(ix + 10, ea_y + 14, "Engine A fast path (D_V <= 64 or 96 · Pure TileLang):", 10.4, c["w"][0], bold=True)
    s.text(ix + 10, ea_y + 27, "0 B threadgroup SMEM · 0 barriers · Q & O stay in warp registers (45.2 TF)", 10.0, c["fg"])

    # -----------------------------------------------------------------------
    # Bottom Strip: M5 Max Sustained Compute Ladder + Multi-Core Speedups
    # -----------------------------------------------------------------------
    by, bh = ly + lh + 14, 152
    s.rect(20, by, W - 40, bh, c["box"], c["line"], rx=7, sw=1.2, layer=0)
    s.text(34, by + 22, "Measured Full-Chip Efficiency on Apple M5 Max (40 Cores · FP16 / BF16)", 13.0, c["fg"], bold=True)
    s.text(W - 34, by + 22, "89.5% of achievable MAMF GEMM peak", 11.2, c["r"][0], bold=True, anchor="end")

    # Left half: Horizontal compute utilization bar (0 -> 70 TF)
    gx0, gx1 = 34, 520
    gy_bar = by + 56
    bar_h = 20
    vmax = 70.0
    kx = (gx1 - gx0) / vmax

    # Background track (0..70 TF)
    s.rect(gx0, gy_bar, gx1 - gx0, bar_h, c["cell"], c["line"], rx=4, sw=1.0)
    # Metal 3 fill (14.65 TF)
    s.rect(gx0, gy_bar, 14.65 * kx, bar_h, c["g"][1], c["g"][0], rx=3, sw=0.8)
    # Hari FlashAttention fill (53.61 TF)
    s.rect(gx0 + 14.65 * kx, gy_bar, (53.61 - 14.65) * kx, bar_h, c["b"][1], c["b"][0], rx=0, sw=0.9)
    # Outer highlight frame up to 53.61 TF
    s.rect(gx0, gy_bar, 53.61 * kx, bar_h, "none", c["b"][0], rx=3, sw=1.4)

    # Milestone ticks (staggered top/bottom so zero collisions!)
    top_marks = [
        (14.65, "M3 GEMM 14.7", "g"),
        (53.61, "Hari FlashAttn · 53.6 TF", "b"),
        (68.0, "HW ~68 TF", "y"),
    ]
    bot_marks = [
        (48.48, "M4 GEMM 48.5", "w"),
        (59.9, "MAMF 59.9 TF", "a"),
    ]
    for val, lbl, clr in top_marks:
        vx = gx0 + val * kx
        s.rule(vx, gy_bar - 7, vx, gy_bar + bar_h, sw=1.3, colour=c[clr][0], layer=2)
        if val == 53.61:
            s.text(vx - 3, gy_bar - 11, lbl, 9.8, c[clr][0], bold=True, anchor="end")
        elif val > 62:
            s.text(vx, gy_bar - 11, lbl, 9.8, c[clr][0], bold=False, anchor="end")
        else:
            s.text(vx, gy_bar - 11, lbl, 9.8, c[clr][0], bold=False, anchor="middle")
    for val, lbl, clr in bot_marks:
        vx = gx0 + val * kx
        s.rule(vx, gy_bar, vx, gy_bar + bar_h + 7, sw=1.3, dash="2 2", colour=c[clr][0], layer=2)
        anc = "end" if val < 52 else "start"
        dx_t = -4 if anc == "end" else 4
        s.text(vx + dx_t, gy_bar + bar_h + 18, lbl, 9.8, c[clr][0], bold=True, anchor=anc)

    # Axis ticks 0, 20, 40, 60
    for tv in (0, 20, 40, 60):
        tx = gx0 + tv * kx
        s.text(tx, gy_bar + bar_h + 36, f"{tv} TF", 9.6, c["mute"], anchor="middle" if tv > 0 else "start")

    s.text(
        gx0,
        by + bh - 12,
        "PyTorch 2.15 SDPA dense peaks at 50.25 TF; Hari reaches 53.61 TF (1.07×) FP16 & 53.13 TF (1.06×) BF16.",
        10.0,
        c["mute"],
    )

    # Right half: 5 crisp headline result pills (speedups vs PyTorch 2.15)
    px0 = 548
    cards = [
        ("Dense D128", "53.61 TF", "1.07× PT", "b"),
        ("Block-Causal", "52.65 TF", "2.63× PT", "r"),
        ("MLA 192/128", "36.65 TF", "10.54× PT", "p"),
        ("SWA-512 8K", "2.70 ms", "10.59× PT", "m"),
        ("SWA+Sink MLA", "0.93 ms", "13.20× PT", "a"),
    ]
    cw = 88
    cgap = 6
    cy_card = by + 40
    ch_card = 74
    for i, (title_c, main_v, sp_v, clr) in enumerate(cards):
        cx = px0 + i * (cw + cgap)
        edge, _, pale = c[clr]
        s.rect(cx, cy_card, cw, ch_card, pale, edge, rx=5, sw=1.2)
        s.text(cx + cw / 2, cy_card + 18, title_c, 9.8, c["fg"], bold=True, anchor="middle")
        s.text(cx + cw / 2, cy_card + 42, main_v, 12.2, edge, bold=True, anchor="middle")
        s.text(cx + cw / 2, cy_card + 62, sp_v, 10.2, c["r"][0], bold=True, anchor="middle")

    s.text(
        px0,
        by + bh - 12,
        "Also: Varlen 8-doc 5.14× · Fused RMSNorm 382 GB/s (10.19×) · 165/165 tests.",
        10.0,
        c["mute"],
    )

    return s.finish(by + bh + 14)


# ---------------------------------------------------------------------------
# Figure 1: Dual-Engine Architecture & 3-Segment Scheduling
# ---------------------------------------------------------------------------

def draw_architecture(theme: str) -> str:
    W = 940
    s = Svg(theme, "Metal 4 FlashAttention dual-engine architecture and 3-segment scheduling", W)
    c = s.c

    # Panel 1: Dual-Engine Dataflow
    p1_y, p1_h = 14, 344
    panel(
        s,
        16,
        p1_y,
        W - 32,
        p1_h,
        "1. Dual-Engine Dispatch & On-Chip Dataflow",
        "b",
        "Zero recompile across (B, H, Lq, Lk, mask, SWA, varlen)",
    )

    # Input / Dispatch box
    dx, dy, dw, dh = 32, p1_y + 42, 168, 250
    s.rect(dx, dy, dw, dh, c["bg"], c["line"], rx=6, sw=1.2)
    s.text(dx + 12, dy + 22, "flash_attention*", 12.5, c["fg"], bold=True, mono=True)
    s.text(dx + 12, dy + 38, "FP16 / BF16 · MPS", 11, c["mute"])
    chip(s, dx + 10, dy + 50, dw - 20, 36, "Q, K, V", "g", sub="device unified RAM", mono=True, size=11)
    chip(s, dx + 10, dy + 96, dw - 20, 36, "meta[16]", "y", sub="cached @lru_cache", mono=True, size=11)
    chip(s, dx + 10, dy + 142, dw - 20, 36, "doc_desc", "p", sub="varlen (B_doc, offsets)", mono=True, size=10.8)
    s.text(dx + 12, dy + 202, "Shader cache key:", 10.8, c["fg"], bold=True)
    s.text(dx + 12, dy + 218, "(D_K, D_V, dtype,", 10.4, c["mute"], mono=True)
    s.text(dx + 12, dy + 233, " engine, masked)", 10.4, c["mute"], mono=True)

    # Engine A lane (top right)
    ax, ay, aw, ah = 248, p1_y + 42, 660, 114
    s.rect(ax, ay, aw, ah, c["w"][2], c["w"][0], rx=6, sw=1.3)
    s.text(ax + 12, ay + 20, "Engine A — Pure TileLang 0-SMEM / 0-Barrier Cooperative Tensor", 12.8, c["w"][0], bold=True)
    s.text(ax + aw - 12, ay + 20, "D_V <= 64 or D_V = 96", 11.2, c["w"][0], bold=True, mono=True, anchor="end")

    chip(s, ax + 12, ay + 34, 134, 44, "Preload Q", "w", sub="pre-scaled in regs", mono=False, size=11.5)
    s.line(ax + 148, ay + 56, ax + 168, ay + 56, "w", sw=1.7)
    chip(s, ax + 170, ay + 34, 144, 44, "Q @ K^T (MMA)", "w", sub="16×32×16 coop", mono=True, size=11)
    s.line(ax + 316, ay + 56, ax + 336, ay + 56, "w", sw=1.7)
    chip(s, ax + 338, ay + 34, 148, 44, "Online Softmax", "m", sub="4-lane shuffle_xor", mono=False, size=11.5)
    s.line(ax + 488, ay + 56, ax + 508, ay + 56, "w", sw=1.7)
    chip(s, ax + 510, ay + 34, 138, 44, "P @ V -> O", "r", sub="__pct_c2/c3 regs", mono=True, size=11)
    s.text(ax + 12, ay + 98, "0 B threadgroup SMEM · 0 barriers · 1 unified shader (Dense, Causal, Block-Causal, SWA+Sink, Varlen)", 10.4, c["mute"])

    # Engine B lane (bottom right)
    bx, by, bw, bh = 248, p1_y + 170, 660, 154
    s.rect(bx, by, bw, bh, c["b"][2], c["b"][0], rx=6, sw=1.3)
    s.text(bx + 12, by + 20, "Engine B — Metal 4 Native Hybrid MPP (4 warps / 128 threads, BM=64, BN=64)", 12.8, c["b"][0], bold=True)
    s.text(bx + bw - 12, by + 20, "D_V >= 128, 128 | D_V", 11.2, c["b"][0], bold=True, mono=True, anchor="end")

    chip(s, bx + 12, by + 36, 144, 46, "Q @ K^T", "b", sub="execution_simdgroup", mono=True, size=11.5)
    s.line(bx + 158, by + 59, bx + 176, by + 59, "b", sw=1.7)
    chip(s, bx + 178, by + 36, 144, 46, "reduce_rows", "y", sub="HW FP32 max & sum", mono=True, size=11.2)
    s.line(bx + 324, by + 59, bx + 342, by + 59, "y", sw=1.7)
    chip(s, bx + 344, by + 36, 124, 46, "P_smem", "y", sub="8 KB half/bf16", mono=True, size=11.2)
    s.line(bx + 470, by + 59, bx + 488, by + 59, "r", sw=1.7)
    chip(s, bx + 490, by + 36, 158, 46, "P @ V -> cO", "r", sub="execution_simdgroups<4>", mono=True, size=10.8)

    # Sub-chips for clean vs masked shader split
    chip(s, bx + 12, by + 94, 306, 30, "clean shader: branch-free (Dense & 64-aligned Blk)", "r", mono=False, size=10.8)
    chip(s, bx + 332, by + 94, 316, 30, "masked shader: 256 B row_min/max + 3-segment skip", "m", mono=False, size=10.8)
    s.text(bx + 12, by + 142, "0 B S_smem (scores in FP32 coop tensor) · 100% FP32 online softmax · native BF16 bfloat×bfloat→float", 10.4, c["mute"])

    # Router arrows
    s.poly([(dx + dw, dy + 72), (dx + dw + 24, dy + 72), (dx + dw + 24, ay + 56), (ax - 3, ay + 56)], "w", sw=2.0)
    s.poly([(dx + dw, dy + 176), (dx + dw + 24, dy + 176), (dx + dw + 24, by + 68), (bx - 3, by + 68)], "b", sw=2.0)

    # Panel 2: 3-Segment Exact SWA + Sink & Block-Causal / Varlen Scheduling
    p2_y, p2_h = p1_y + p1_h + 14, 304
    panel(
        s,
        16,
        p2_y,
        W - 32,
        p2_h,
        "2. 3-Segment Online-Softmax Schedule (Causal · Block-Causal · SWA+Sink · Varlen)",
        "m",
        "0 divisions · fast-math safe",
    )

    # Left: Schematic Attention Matrix (8x8 KV blocks)
    gx, gy = 38, p2_y + 56
    cell = 22
    N = 8
    s.text(gx + N * cell / 2, gy - 14, "Key / Value tiles (BN = 64)", 11.2, c["fg"], bold=True, anchor="middle")
    s.text(gx - 8, gy + N * cell / 2, "Q", 11.5, c["fg"], bold=True, anchor="end")

    # Classify cells for SWA(window=3 blocks) + Sink(col 0, 4 tokens) + Causal
    for r in range(N):
        for col_i in range(N):
            cx, cy = gx + col_i * cell, gy + r * cell
            if col_i > r:
                fill, stroke, lbl = c["cell"], c["line"], ""
            elif col_i == r:
                fill, stroke, lbl = c["m"][1], c["m"][0], "B"
            elif col_i == 0 and r >= 4:
                fill, stroke, lbl = c["y"][1], c["y"][0], "S"
            elif col_i >= r - 2:
                if col_i == r - 2 and r >= 3:
                    fill, stroke, lbl = c["m"][1], c["m"][0], "B"
                else:
                    fill, stroke, lbl = c["r"][1], c["r"][0], "F"
            else:
                fill, stroke, lbl = c["bg"], c["line"], "×"
            s.rect(cx + 1, cy + 1, cell - 2, cell - 2, fill, stroke, rx=2, sw=0.9)
            if lbl:
                tcol = c["mute"] if lbl == "×" else c["fg"]
                s.text(cx + cell / 2, cy + 14.5, lbl, 10, tcol, bold=(lbl != "×"), mono=True, anchor="middle")

    # Compact 2x2 Matrix legend tucked strictly under the 8x8 grid (x=34..232)
    ly = gy + N * cell + 18
    for idx_l, (lbl_l, clr_l) in enumerate([
        ("S: Sink", "y"),
        ("×: Skipped gap", "g"),
        ("B: Boundary", "m"),
        ("F: Branch-free", "r"),
    ]):
        lx_i = 34 + (idx_l % 2) * 102
        ly_i = ly + (idx_l // 2) * 20
        edge, mid, _ = c[clr_l]
        s.rect(lx_i, ly_i - 10, 12, 12, mid, edge, rx=2, sw=1)
        s.text(lx_i + 17, ly_i, lbl_l, 10.8, c["fg"])

    # Right: 3-Segment Execution Pipeline & Commutativity explanation
    rx = 258
    ry = p2_y + 44
    rw = W - 32 - (rx - 16) - 14
    s.text(rx, ry + 14, "How one Query tile (64 rows) executes in Engine B (masked shader):", 12.0, c["fg"], bold=True)

    # Step boxes (explicit clean 2-line descriptions guaranteed to fit rw=636)
    steps = [
        (
            "Precompute (once per threadgroup)",
            "y",
            "Fill 256 B threadgroup table row_min_k[64] / row_max_k[64] for Causal, Block-Causal P,",
            "SWA (W_L, W_R), and Varlen doc bounds — zero integer divisions in any KV loop.",
        ),
        (
            "Loop 1 — Branch-Free Interior [kv_full_start, kv_full_end)",
            "r",
            "Every (q, k) inside this span is guaranteed unmasked → skips all score-mask checks.",
            "Delivers near-dense throughput (~50.24 TF on 8K Causal, 52.65 TF on Block-Causal).",
        ),
        (
            "Loop 2 — Compact 3-Segment Boundary & Sink",
            "m",
            "Walks only: (1) Sink [0, sink_hi), (2) Left window edge [win_start, kv_full_start),",
            "(3) Right diagonal [kv_full_end, kv_end). Skips dead gap [sink_hi, win_start) completely.",
        ),
        (
            "Online-Softmax Commutativity & Fast-Math Safety",
            "b",
            "Associative rescaling lets interior tiles run before boundary/sink tiles with exact results.",
            "_MASK_VAL = -1e35f with _M_INIT = -1e20f avoids Metal fast-math NaNs on fully masked rows.",
        ),
    ]
    sy = ry + 26
    for title, clr, line1, line2 in steps:
        bh_i = 48
        edge, _, pale = c[clr]
        s.rect(rx, sy, rw, bh_i, pale, edge, rx=5, sw=1.1)
        s.text(rx + 10, sy + 16, title, 11.4, edge, bold=True)
        s.text(rx + 10, sy + 30, line1, 10.4, c["fg"])
        s.text(rx + 10, sy + 43, line2, 10.4, c["mute"])
        sy += bh_i + 7

    return s.finish(p2_y + p2_h + 14)


# ---------------------------------------------------------------------------
# Figure 3: Optimization Trajectory (Stage 1 -> Stage 6)
# ---------------------------------------------------------------------------

def draw_evolution(theme: str) -> str:
    W = 880
    H = 446
    s = Svg(theme, "FlashAttention optimization trajectory on Apple M5 Max", W)
    c = s.c

    panel(
        s,
        16,
        14,
        W - 32,
        H - 28,
        "FlashAttention Optimization Trajectory on Apple M5 Max (FP16)",
        "b",
        "1.65 → 53.61 TF (32.5×) · 89.5% of MAMF peak",
    )

    legend(
        s,
        30,
        58,
        [
            ("gqa-4k-d128 (Engine B)", "b"),
            ("mha-2k-d128", "w"),
            ("sdxl-4k-d64 (Engine A)", "m"),
            ("PyTorch SDPA", "a"),
            ("MAMF / HW peak", "y"),
        ],
    )

    x0, x1 = 72, W - 64
    y_top, y_bot = 82, 354
    vmax = 72.0

    # Horizontal gridlines (TFLOPS)
    for v in range(0, 73, 10):
        yy = y_bot - (v / vmax) * (y_bot - y_top)
        s.rule(
            x0,
            yy,
            x1,
            yy,
            sw=1.0 if v == 0 else 0.7,
            dash=None if v == 0 else "2 3",
            colour=c["rule"] if v == 0 else c["line"],
        )
        s.text(x0 - 10, yy + 4, f"{v}", 10.8, c["mute"], anchor="end")
    s.text(x0 - 10, y_top - 8, "TFLOPS", 10.5, c["mute"], anchor="end")

    # Hardware / Reference horizontal bands
    refs = [
        (68.0, "M5 Max theoretical MMA (~66–70 TF)", "y", "5 4"),
        (59.9, "Measured MAMF GEMM (59.9 TF BF16 / 58.8 FP16)", "y", "3 3"),
        (50.25, "PyTorch 2.15 MPS SDPA (50.25 TF on gqa-4k-d128)", "a", "4 3"),
    ]
    for val, lbl, clr, dash in refs:
        yy = y_bot - (val / vmax) * (y_bot - y_top)
        s.rule(x0, yy, x1, yy, sw=1.3, dash=dash, colour=c[clr][0], layer=1)
        s.text(x0 + 8, yy - 5, lbl, 10.4, c[clr][0], bold=True)

    # X positions for Stage 1..6
    n = len(EVOLUTION)
    pad = 46
    xs = [x0 + pad + i * ((x1 - x0 - 2 * pad) / (n - 1)) for i in range(n)]

    # Draw subtle bars for gqa-4k-d128 + polylines for all 3 series
    pts_gqa, pts_mha, pts_d64 = [], [], []
    for i, (ver, desc, gqa, mha, d64) in enumerate(EVOLUTION):
        cx = xs[i]
        yg = y_bot - (gqa / vmax) * (y_bot - y_top)
        ym = y_bot - (mha / vmax) * (y_bot - y_top)
        yd = y_bot - (d64 / vmax) * (y_bot - y_top)
        pts_gqa.append((cx, yg))
        pts_mha.append((cx, ym))
        pts_d64.append((cx, yd))

        # Subtle column bar behind gqa
        s.rect(cx - 18, yg, 36, y_bot - yg, c["b"][2], c["b"][0], rx=3, sw=0.8, opacity=0.75)

        # X axis labels
        s.text(cx, y_bot + 16, ver, 12, c["fg"], bold=True, mono=True, anchor="middle")
        for li, line in enumerate(desc.split("\n")):
            s.text(cx, y_bot + 30 + li * 13, line, 10.2, c["mute"], anchor="middle")

    s.poly(pts_d64, "m", sw=2.0, head=False)
    s.poly(pts_mha, "w", sw=2.0, head=False)
    s.poly(pts_gqa, "b", sw=2.8, head=False)

    # Nodes & value labels
    for i, (ver, _, gqa, mha, d64) in enumerate(EVOLUTION):
        cx = xs[i]
        yg, ym, yd = pts_gqa[i][1], pts_mha[i][1], pts_d64[i][1]
        s.circle(cx, yd, 3.8, c["m"][0], c["bg"], sw=1.2)
        s.circle(cx, ym, 3.8, c["w"][0], c["bg"], sw=1.2)
        s.circle(cx, yg, 5.0, c["b"][0], c["bg"], sw=1.6)
        s.text(cx, yg - 9, f"{gqa:.2f}", 11.2, c["b"][0], bold=True, anchor="middle")
        if ver == "Stage 6":
            s.text(cx + 12, yd + 3, f"{d64:.1f}", 10.2, c["m"][0], bold=True)
            s.text(cx + 12, ym + 13, f"{mha:.1f}", 10.2, c["w"][0], bold=True)

    s.text(
        30,
        H - 22,
        "Stages 1–3 measured on gqa-2k-d128 (4K matched within 2%); Stages 4–6 on gqa-4k-d128. Peak dense hit 53.61 TF (1.07× PT).",
        10.8,
        c["mute"],
    )
    return s.finish(H)


# ---------------------------------------------------------------------------
# Figure 4: Dense, Causal & Block-Causal TFLOPS (FP16 & BF16)
# ---------------------------------------------------------------------------

def _grouped_tflops_panel(
    s: Svg,
    top: float,
    title: str,
    colour: str,
    note: str,
    rows: list[tuple[str, str, float, float, float, float]],
    vmax: float,
    step: float,
    footer: str,
) -> float:
    W = s.w
    c = s.c
    row_h = 38
    bar_h = 9
    h = 92 + row_h * len(rows) + 46
    panel(s, 16, top, W - 32, h, title, colour, note)
    legend(
        s,
        30,
        top + 46,
        [
            ("PyTorch 2.15 MPS (FP16)", "a"),
            ("Hari · Metal 4 (FP16)", "b"),
            ("Hari · Metal 4 (BF16)", "m"),
        ],
    )
    s.text(W - 30, top + 46, "FP16 / BF16", 11, c["mute"], anchor="end")

    x0, x1 = 210, W - 122
    y0 = top + 62
    k = axis_x(s, x0, x1, y0 + row_h * len(rows) + 2, y0, vmax, step, "effective TFLOPS (higher is better)")

    for i, (name, sub, pt16, tl16, ptb, tlb) in enumerate(rows):
        y = y0 + i * row_h + 3
        s.text(x0 - 10, y + 12, name, 11.2, c["fg"], bold=True, anchor="end")
        s.text(x0 - 10, y + 25, sub, 10.0, c["mute"], anchor="end")
        for j, (val, clr) in enumerate(((pt16, "a"), (tl16, "b"), (tlb, "m"))):
            yy = y + j * (bar_h + 2)
            edge, mid, _ = c[clr]
            s.rect(x0, yy, val * k, bar_h, mid, edge, rx=1.5, sw=0.9)
            s.text(x0 + val * k + 5, yy + bar_h - 1, f"{val:.1f}", 9.8, edge, bold=(j > 0))
        sp16 = tl16 / pt16
        spb = tlb / ptb
        sp_clr = c["r"][0] if sp16 >= 1.0 else c["mute"]
        s.text(W - 30, y + 13, f"{sp16:.2f}×", 11.2, sp_clr, bold=(sp16 >= 1.0), anchor="end")
        spb_clr = c["r"][0] if spb >= 1.0 else c["mute"]
        s.text(W - 30, y + 27, f"{spb:.2f}×", 10.4, spb_clr, bold=(spb >= 1.0), anchor="end")

    s.text(30, top + h - 12, footer, 10.5, c["mute"])
    return top + h


def draw_attention(theme: str) -> str:
    W = 880
    s = Svg(theme, "Hari Metal 4 FlashAttention Dense, Causal & Block-Causal TFLOPS vs PyTorch 2.15 MPS", W)
    y = _grouped_tflops_panel(
        s,
        14,
        "Dense & Token-Causal Attention (FP16 & BF16)",
        "b",
        "Apple M5 Max · median of 20 runs · exact active FLOPs",
        DENSE_CAUSAL,
        60.0,
        10.0,
        "14 unique cached shaders across all 34 dense/causal/block-causal cases (700 cache hits). PyTorch BF16 within 2% of PyTorch FP16.",
    )
    y = _grouped_tflops_panel(
        s,
        y + 12,
        "Block-Causal Attention (block_causal_size = 32, 64, 128)",
        "r",
        "PyTorch uses materialized bool mask · Ours uses zero-mask early skip",
        BLOCK_CAUSAL,
        60.0,
        10.0,
        "Block-causal matches dense throughput (~52.6 TF) with 2.42×–10.85× speedup over PyTorch 2.15 MPS SDPA.",
    )
    return s.finish(y + 14)


# ---------------------------------------------------------------------------
# Figure 5: SWA + Sink Tokens & Varlen Document Packing (Latency ms)
# ---------------------------------------------------------------------------

def _latency_panel(
    s: Svg,
    top: float,
    title: str,
    colour: str,
    note: str,
    rows: list[tuple[str, str, float, float, float, float]],
    vmax: float,
    step: float,
    ref_label: str,
    footer: str,
) -> float:
    W = s.w
    c = s.c
    row_h = 40
    bar_h = 10
    h = 92 + row_h * len(rows) + 46
    panel(s, 16, top, W - 32, h, title, colour, note)
    legend(
        s,
        30,
        top + 46,
        [
            (ref_label, "a"),
            ("Hari · Metal 4 (FP16)", "r"),
            ("Hari · Metal 4 (BF16)", "m"),
        ],
    )
    s.text(W - 30, top + 46, "speedup", 11, c["mute"], anchor="end")

    x0, x1 = 210, W - 122
    y0 = top + 62
    k = axis_x(s, x0, x1, y0 + row_h * len(rows) + 2, y0, vmax, step, "latency ms (lower is better)")

    for i, (name, sub, pt16, tl16, ptb, tlb) in enumerate(rows):
        y = y0 + i * row_h + 3
        s.text(x0 - 10, y + 13, name, 11.2, c["fg"], bold=True, anchor="end")
        s.text(x0 - 10, y + 26, sub, 10.0, c["mute"], anchor="end")
        for j, (val, clr) in enumerate(((pt16, "a"), (tl16, "r"), (tlb, "m"))):
            yy = y + j * (bar_h + 2)
            edge, mid, _ = c[clr]
            s.rect(x0, yy, val * k, bar_h, mid, edge, rx=1.5, sw=0.9)
            s.text(x0 + val * k + 5, yy + bar_h - 1.5, f"{val:.2f} ms", 9.8, edge, bold=(j > 0))
        sp16 = pt16 / tl16
        spb = ptb / tlb
        c16 = c["r"][0] if sp16 >= 1.0 else c["a"][0]
        cb = c["r"][0] if spb >= 1.0 else c["a"][0]
        s.text(W - 30, y + 14, f"{sp16:.2f}×", 11.4, c16, bold=True, anchor="end")
        s.text(W - 30, y + 28, f"{spb:.2f}× (bf16)", 9.8, cb, anchor="end")

    s.text(30, top + h - 12, footer, 10.5, c["mute"])
    return top + h


def draw_swa_varlen(theme: str) -> str:
    W = 880
    s = Svg(theme, "Sliding Window + Sink Tokens and Varlen Document Packing latency vs PyTorch", W)
    y = _latency_panel(
        s,
        14,
        "Sliding Window Attention (SWA) + Attention Sinks (StreamingLLM)",
        "m",
        "Apple M5 Max · lower ms is better",
        SWA_SINK,
        32.0,
        5.0,
        "PyTorch 2.15 MPS (masked SDPA, FP16)",
        "Dead gap [sink_hi, win_start) is never loaded or computed: 2.70 ms vs 28.54 ms (10.59×) on 8K GQA, 13.20× on MLA 192/128.",
    )
    y = _latency_panel(
        s,
        y + 12,
        "Varlen / Document Packing (Single-Launch Packed Batch)",
        "p",
        "vs PyTorch per-document MPS SDPA loop · zero cross-doc leakage",
        VARLEN,
        4.5,
        0.5,
        "PyTorch 2.15 MPS per-doc loop (FP16)",
        "6 unique cached shaders across all 20 SWA+Varlen benchmarks (414 cache hits). 16-doc 256-tok avg has 4 tiles/doc (0.87×).",
    )
    return s.finish(y + 14)


# ---------------------------------------------------------------------------
# Figure 6: Starter Kernels (Elementwise, Reduction & GEMM M3 vs M4)
# ---------------------------------------------------------------------------

def draw_primitives(theme: str) -> str:
    W = 880
    s = Svg(theme, "TileLang starter kernels on Apple M5 Max: Bandwidth and Metal 4 GEMM", W)
    c = s.c

    # Panel 1: Memory-bound kernels (GB/s)
    top1 = 14
    row_h = 36
    bar_h = 11
    h1 = 90 + row_h * len(MEM_PRIMITIVES) + 46
    panel(
        s,
        16,
        top1,
        W - 32,
        h1,
        "Memory-Bound Primitives — Effective Unified Memory Bandwidth",
        "w",
        "Apple M5 Max · 614 GB/s theoretical peak",
    )
    legend(s, 30, top1 + 46, [("PyTorch 2.15 MPS", "a"), ("Hari (TileLang Metal)", "w")])
    s.text(W - 30, top1 + 46, "speedup", 11, c["mute"], anchor="end")

    x0, x1 = 196, W - 110
    y0 = top1 + 62
    k = axis_x(s, x0, x1, y0 + row_h * len(MEM_PRIMITIVES) + 2, y0, 640.0, 100.0, "GB/s (higher is better)")
    # 614 GB/s ceiling
    cx_614 = x0 + 614.0 * k
    s.rule(cx_614, y0, cx_614, y0 + row_h * len(MEM_PRIMITIVES) + 2, sw=1.3, dash="4 3", colour=c["y"][0], layer=2)
    s.text(cx_614 - 4, y0 + 11, "614 GB/s peak", 9.8, c["y"][0], bold=True, anchor="end")

    for i, (name, sub, pt_gb, tl_gb) in enumerate(MEM_PRIMITIVES):
        y = y0 + i * row_h + 3
        s.text(x0 - 10, y + 12, name, 11.2, c["fg"], bold=True, anchor="end")
        s.text(x0 - 10, y + 25, sub, 10.0, c["mute"], anchor="end")
        for j, (val, clr) in enumerate(((pt_gb, "a"), (tl_gb, "w"))):
            yy = y + j * (bar_h + 3)
            edge, mid, _ = c[clr]
            s.rect(x0, yy, val * k, bar_h, mid, edge, rx=1.5, sw=0.9)
            s.text(x0 + val * k + 5, yy + bar_h - 2, f"{val:.1f}", 10.0, edge, bold=(j == 1))
        sp = tl_gb / pt_gb
        s.text(W - 30, y + 17, f"{sp:.2f}×", 11.5, c["r"][0], bold=True, anchor="end")

    s.text(
        30,
        top1 + h1 - 12,
        "Fused TileLang RMSNorm avoids eager PyTorch's intermediate FP32 passes (0.088 ms vs 0.896 ms → 10.19×).",
        10.5,
        c["mute"],
    )

    # Panel 2: GEMM Metal 3 vs Metal 4 vs PyTorch
    top2 = top1 + h1 + 12
    row_g = 52
    bar_g = 9
    h2 = 90 + row_g * len(GEMM_PRIMITIVES) + 46
    panel(
        s,
        16,
        top2,
        W - 32,
        h2,
        "FP16 GEMM — Metal 3 simdgroup_matrix vs Metal 4 Cooperative Tensor",
        "b",
        "M5 Max Neural Accelerators deliver 3.31× over Metal 3",
    )
    legend(
        s,
        30,
        top2 + 46,
        [
            ("PyTorch 2.15 MPS", "a"),
            ("Hari Metal 4 GG (64×64)", "b"),
            ("Hari Metal 4 GG (128×128)", "w"),
            ("Hari Metal 3 SS", "g"),
        ],
    )
    s.text(W - 30, top2 + 46, "M4 / M3", 11, c["mute"], anchor="end")

    yg0 = top2 + 62
    kg = axis_x(s, x0, x1, yg0 + row_g * len(GEMM_PRIMITIVES) + 2, yg0, 64.0, 10.0, "TFLOPS (higher is better)")
    for i, (shape, pt, m3, m4_64, m4_128) in enumerate(GEMM_PRIMITIVES):
        y = yg0 + i * row_g + 3
        s.text(x0 - 10, y + 20, shape, 11.2, c["fg"], bold=True, mono=True, anchor="end")
        s.text(x0 - 10, y + 34, "FP16 · M×N×K", 10.0, c["mute"], anchor="end")
        for j, (val, clr) in enumerate(((pt, "a"), (m4_64, "b"), (m4_128, "w"), (m3, "g"))):
            yy = y + j * (bar_g + 2)
            edge, mid, _ = c[clr]
            s.rect(x0, yy, val * kg, bar_g, mid, edge, rx=1.5, sw=0.9)
            s.text(x0 + val * kg + 5, yy + bar_g - 1, f"{val:.2f}", 9.6, edge, bold=(j == 1))
        ratio = m4_64 / m3
        s.text(W - 30, y + 20, f"{ratio:.2f}×", 11.4, c["r"][0], bold=True, anchor="end")
        s.text(W - 30, y + 34, f"{m4_64 / pt:.2f}× PT", 10.0, c["mute"], anchor="end")

    s.text(
        30,
        top2 + h2 - 12,
        "At 1024³, Metal 4 64×64 reaches 26.79 TF (1.10× PyTorch). At 4096³, 48.48 TF (3.31× Metal 3's 14.65 TF).",
        10.5,
        c["mute"],
    )

    return s.finish(top2 + h2 + 14)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    figures = {
        "teaser": draw_teaser,
        "architecture": draw_architecture,
        "evolution": draw_evolution,
        "attention": draw_attention,
        "swa_varlen": draw_swa_varlen,
        "primitives": draw_primitives,
    }
    paths = write_figures(figures, out)
    print(f"Generated {len(paths)} SVGs in {paths[0].parent}")


if __name__ == "__main__":
    main()
