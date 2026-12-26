"""Generate all Komorebi-Prism style dual-theme SVG figures for Hari docs/images/.

usage: python docs/images/generate_all.py [output_dir]    (standard library only)

Every number comes from verified Apple M5 Max (Mac17,7, 40-core GPU, Metal 4,
macOS 26.7.1, TileLang 0.1.16, PyTorch 2.15.0) sweeps (`benchmarks/sweep.py`).
"""

import sys
from pathlib import Path

from draw import Svg, axis_x, chip, legend, line_subplot, panel, width, write_figures

# ---------------------------------------------------------------------------
# Verified Apple M5 Max scaling sweep data (benchmarks/sweep.py)
# ---------------------------------------------------------------------------

SEQ_LABELS = ["512", "1K", "2K", "4K", "8K"]

# (mode_title, pt_fp16, hari_fp16, hari_bf16, y_max, y_step, ref_line)
SEQLEN_PANELS = [
    (
        "Dense Attention (GQA 32/8, D=128)",
        [47.17, 49.48, 48.88, 50.23, 50.44],
        [49.01, 52.27, 51.83, 52.91, 53.30],
        [49.05, 52.53, 52.03, 53.05, 44.68],
        65.0,
        15.0,
        (59.9, "MAMF 59.9 TF", "y"),
    ),
    (
        "Causal Attention (GQA 32/8, D=128)",
        [34.38, 43.25, 42.28, 37.82, 44.12],
        [31.84, 38.70, 40.06, 35.40, 39.08],
        [31.87, 37.48, 39.90, 41.78, 33.43],
        65.0,
        15.0,
        (59.9, "MAMF 59.9 TF", "y"),
    ),
    (
        "Block-Causal P=64 (GQA 32/8, D=128)",
        [16.91, 15.02, 17.05, 16.61, 14.17],
        [34.93, 37.39, 36.49, 42.93, 45.77],
        [34.79, 43.71, 42.04, 35.09, 37.57],
        55.0,
        10.0,
        None,
    ),
    (
        "Sliding Window 512 + Sink 4 (StreamingLLM)",
        [13.12, 12.91, 7.29, 3.66, 1.57],
        [20.54, 18.02, 19.38, 18.57, 17.08],
        [21.08, 20.68, 18.94, 18.23, 16.64],
        25.0,
        5.0,
        None,
    ),
]

DIM_LABELS = ["64", "96", "128", "192/128", "256"]

HEADDIM_PANELS = [
    (
        "Dense Attention (B=2, 16/16 heads, S=2048)",
        [36.48, 43.36, 41.72, 10.17, 15.08],
        [32.84, 40.19, 43.04, 43.06, 30.74],
        [33.90, 40.42, 43.36, 42.69, 31.07],
        50.0,
        10.0,
    ),
    (
        "Causal Attention (B=2, 16/16 heads, S=2048)",
        [32.49, 32.64, 34.35, 4.17, 11.86],
        [33.29, 33.20, 33.93, 35.02, 27.38],
        [33.58, 32.25, 33.28, 35.58, 26.99],
        50.0,
        10.0,
    ),
]

GEMM_LABELS = ["512", "1024", "2048", "4096"]
GEMM_PT = [1.46, 7.63, 16.65, 57.46]
GEMM_M4 = [2.66, 26.40, 34.61, 49.23]
GEMM_M3 = [3.66, 9.41, 12.58, 14.91]

NORM_LABELS = ["512", "1K", "2K", "4K", "8K"]
RMS_PT = [28.0, 20.0, 24.3, 34.3, 35.7]
RMS_HARI = [79.2, 154.4, 256.9, 270.1, 299.8]
SM_PT = [89.8, 134.8, 208.7, 205.7, 272.8]
SM_HARI = [72.8, 131.7, 213.5, 233.7, 284.7]


# ---------------------------------------------------------------------------
# Figure 1: Apple M5 Max 40-Core GPU Architecture Teaser
# ---------------------------------------------------------------------------

def draw_teaser(theme: str) -> str:
    W = 1040
    s = Svg(theme, "Hari — Apple M5 Max 40-Core GPU Metal 4 Architecture and FlashAttention mapping", W)
    c = s.c

    s.text(20, 30, "Hari — Apple M5 Max 40-Core Metal 4 GPU Architecture", 16.5, c["fg"], bold=True)
    s.text(
        W - 20,
        30,
        "40 cores · Neural Accelerators · 128 GB Unified Memory (614 GB/s) · ~66–70 TF peak",
        11.2,
        c["mute"],
        anchor="end",
    )

    # Top-Left: 40-Core GPU Die (2 x 20-core halves) + Unified Memory / SLC
    lx, ly, lw, lh = 20, 44, 520, 336
    s.rect(lx, ly, lw, lh, c["box"], c["line"], rx=7, sw=1.2, layer=0)
    s.text(lx + 14, ly + 22, "40-Core GPU Grid (wave-scheduled across all cores)", 13.0, c["b"][0], bold=True)
    s.text(lx + lw - 14, ly + 22, "e.g. gqa-4k: 4,096 threadgroups", 10.8, c["mute"], anchor="end")

    mx, my, mw = lx + 14, ly + 34, lw - 28
    s.rect(mx, my, mw, 26, c["dram"], c["rule"], rx=4, sw=1.0)
    s.text(mx + mw / 2, my + 17, "128 GB Unified Memory  ·  512-bit LPDDR5X  ·  614 GB/s", 11.0, c["fg"], bold=True, anchor="middle")

    sy = my + 32
    s.rect(mx, sy, mw, 24, c["y"][2], c["y"][0], rx=4, sw=1.0)
    s.text(mx + mw / 2, sy + 15.5, "System-Level Cache (SLC)  —  GQA K, V tiles shared across 4 Q-head groups", 10.6, c["y"][0], bold=True, anchor="middle")

    for ax_pos in (lx + 138, lx + 382):
        s.line(ax_pos, sy + 24, ax_pos, sy + 42, "y", sw=1.5)

    cl_y = sy + 44
    cl_w, cl_h = 236, 166
    cell_w, cell_h = 40, 31
    gap_x, gap_y = 5, 5
    group_colors = ("b", "w", "m", "r")
    zoom_core_xy = None

    for cl_idx, cl_x in enumerate((lx + 14, lx + 270)):
        s.rect(cl_x, cl_y, cl_w, cl_h, c["bg"], c["line"], rx=5, sw=1.0, layer=0)
        s.text(cl_x + 8, cl_y + 15, f"GPU Half {cl_idx}  (20 cores · 20 Neural Accel.)", 10.2, c["mute"], bold=True)
        gx0, gy0 = cl_x + 8, cl_y + 22
        for r in range(4):
            for col_i in range(5):
                cid = cl_idx * 20 + r * 5 + col_i
                cx = gx0 + col_i * (cell_w + gap_x)
                cy = gy0 + r * (cell_h + gap_y)
                gclr = group_colors[(r + cl_idx * 2) % 4]
                is_zoom = (cl_idx == 1 and r == 1 and col_i == 4)
                edge, _, pale = c[gclr]
                if is_zoom:
                    s.rect(cx - 1.5, cy - 1.5, cell_w + 3, cell_h + 3, c["a"][1], c["a"][0], rx=4, sw=2.0)
                    zoom_core_xy = (cx + cell_w + 1.5, cy + cell_h / 2)
                else:
                    s.rect(cx, cy, cell_w, cell_h, pale, edge, rx=3, sw=1.0)
                s.text(cx + cell_w / 2, cy + 12.5, f"C{cid:02d}", 9.2, c["fg"], bold=is_zoom, mono=True, anchor="middle")
                na_fill = c["a"][0] if is_zoom else edge
                s.rect(cx + 5, cy + 18, cell_w - 10, 7, na_fill, rx=1.5, opacity=0.85 if is_zoom else 0.55)
                s.text(cx + cell_w / 2, cy + 24, "NA", 6.8, c["ink"], bold=True, mono=True, anchor="middle")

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

    # Top-Right: Zoomed Inside 1 M5 Max GPU Core
    rx, ry, rw, rh = 576, 44, 444, 336
    s.rect(rx, ry, rw, rh, c["box"], c["a"][0], rx=7, sw=1.5, layer=0)
    s.text(rx + 14, ry + 22, "Inside 1 GPU Core (Metal 4)", 13.0, c["a"][0], bold=True)
    s.text(rx + rw - 14, ry + 22, "4 warps · 128 th · 64×64", 10.4, c["mute"], mono=True, anchor="end")

    if zoom_core_xy is not None:
        zx, zy = zoom_core_xy
        s.poly([(zx, zy), (lx + lw + 18, zy), (lx + lw + 18, ry + 110), (rx - 3, ry + 110)], "a", sw=2.0, dash="4 2")

    ix, iw = rx + 14, rw - 28
    st1_y = ry + 36
    s.rect(ix, st1_y, iw, 68, c["b"][2], c["b"][0], rx=5, sw=1.2)
    s.text(ix + 10, st1_y + 17, "1. Q @ K^T  —  4× SIMD-Group Neural Accelerators", 11.4, c["b"][0], bold=True)
    s.text(ix + iw - 10, st1_y + 17, "0 B S_smem", 10.2, c["r"][0], bold=True, mono=True, anchor="end")
    for w_i in range(4):
        chip(s, ix + 10 + w_i * 100, st1_y + 25, 92, 34, f"Warp {w_i}", "b", sub="16×64 FP32 cS", mono=True, size=10.2)

    s.line(ix + iw / 2, st1_y + 68, ix + iw / 2, st1_y + 84, "y", sw=1.7)
    st2_y = st1_y + 86
    s.rect(ix, st2_y, iw, 68, c["y"][2], c["y"][0], rx=5, sw=1.2)
    s.text(ix + 10, st2_y + 17, "2. Online Softmax & On-Chip Threadgroup SRAM", 11.4, c["y"][0], bold=True)
    s.text(ix + iw - 10, st2_y + 17, "8.25 KB total", 10.2, c["y"][0], bold=True, mono=True, anchor="end")
    chip(s, ix + 10, st2_y + 25, 166, 34, "HW reduce_rows", "y", sub="exact FP32 max & sum", mono=True, size=10.2)
    s.line(ix + 178, st2_y + 42, ix + 194, st2_y + 42, "y", sw=1.5)
    chip(s, ix + 196, st2_y + 25, 114, 34, "P_smem (8 KB)", "y", sub="64×64 fp16/bf16", mono=True, size=9.8)
    chip(s, ix + 318, st2_y + 25, 88, 34, "bounds", "m", sub="256 B table", mono=True, size=9.8)

    s.line(ix + iw / 2, st2_y + 68, ix + iw / 2, st2_y + 84, "r", sw=1.7)
    st3_y = st2_y + 86
    s.rect(ix, st3_y, iw, 58, c["r"][2], c["r"][0], rx=5, sw=1.2)
    s.text(ix + 10, st3_y + 17, "3. P @ V  —  Cooperative 4-Warp MMA (execution_simdgroups<4>)", 11.2, c["r"][0], bold=True)
    s.text(ix + 10, st3_y + 34, "All 4 warps share P_smem × V directly into distributed FP32 cO registers", 10.4, c["fg"])
    s.text(ix + 10, st3_y + 49, "Native FP16 & BF16 (bfloat×bfloat→float) · 1× final write to Unified RAM", 10.2, c["mute"])

    ea_y = st3_y + 65
    s.rect(ix, ea_y, iw, 34, c["w"][2], c["w"][0], rx=5, sw=1.0)
    s.text(ix + 10, ea_y + 14, "Engine A fast path (D_V <= 64 or 96 · Pure TileLang):", 10.4, c["w"][0], bold=True)
    s.text(ix + 10, ea_y + 27, "0 B threadgroup SMEM · 0 barriers · Q & O stay in warp registers (45.2 TF)", 10.0, c["fg"])

    # Bottom Strip: Full-Chip Compute Ladder + Speedup Summary
    by, bh = ly + lh + 14, 152
    s.rect(20, by, W - 40, bh, c["box"], c["line"], rx=7, sw=1.2, layer=0)
    s.text(34, by + 22, "Measured Full-Chip Efficiency on Apple M5 Max (40 Cores · FP16 / BF16)", 13.0, c["fg"], bold=True)
    s.text(W - 34, by + 22, "89.5% of achievable MAMF GEMM peak", 11.2, c["r"][0], bold=True, anchor="end")

    gx0, gx1 = 34, 520
    gy_bar, bar_h = by + 56, 20
    kx = (gx1 - gx0) / 70.0

    s.rect(gx0, gy_bar, gx1 - gx0, bar_h, c["cell"], c["line"], rx=4, sw=1.0)
    s.rect(gx0, gy_bar, 14.65 * kx, bar_h, c["g"][1], c["g"][0], rx=3, sw=0.8)
    s.rect(gx0 + 14.65 * kx, gy_bar, (53.61 - 14.65) * kx, bar_h, c["b"][1], c["b"][0], rx=0, sw=0.9)
    s.rect(gx0, gy_bar, 53.61 * kx, bar_h, "none", c["b"][0], rx=3, sw=1.4)

    for val, lbl, clr in (
        (14.65, "M3 GEMM 14.7", "g"),
        (53.61, "Hari FlashAttn · 53.6 TF", "b"),
        (68.0, "HW ~68 TF", "y"),
    ):
        vx = gx0 + val * kx
        s.rule(vx, gy_bar - 7, vx, gy_bar + bar_h, sw=1.3, colour=c[clr][0], layer=2)
        if val == 53.61:
            s.text(vx - 3, gy_bar - 11, lbl, 9.8, c[clr][0], bold=True, anchor="end")
        elif val > 62:
            s.text(vx, gy_bar - 11, lbl, 9.8, c[clr][0], anchor="end")
        else:
            s.text(vx, gy_bar - 11, lbl, 9.8, c[clr][0], anchor="middle")

    for val, lbl, clr in ((48.48, "M4 GEMM 48.5", "w"), (59.9, "MAMF 59.9 TF", "a")):
        vx = gx0 + val * kx
        s.rule(vx, gy_bar, vx, gy_bar + bar_h + 7, sw=1.3, dash="2 2", colour=c[clr][0], layer=2)
        anc = "end" if val < 52 else "start"
        s.text(vx + (-4 if anc == "end" else 4), gy_bar + bar_h + 18, lbl, 9.8, c[clr][0], bold=True, anchor=anc)

    for tv in (0, 20, 40, 60):
        s.text(gx0 + tv * kx, gy_bar + bar_h + 36, f"{tv} TF", 9.6, c["mute"], anchor="middle" if tv > 0 else "start")

    s.text(
        gx0,
        by + bh - 12,
        "PyTorch 2.15 SDPA dense peaks at 50.25 TF; Hari reaches 53.61 TF (1.07×) FP16 & 53.13 TF (1.06×) BF16.",
        10.0,
        c["mute"],
    )

    px0 = 548
    cards = [
        ("Dense D128", "53.61 TF", "1.07× PT", "b"),
        ("Block-Causal", "52.65 TF", "2.63× PT", "r"),
        ("MLA 192/128", "36.65 TF", "10.54× PT", "p"),
        ("SWA-512 8K", "2.70 ms", "10.59× PT", "m"),
        ("SWA+Sink MLA", "0.93 ms", "13.20× PT", "a"),
    ]
    cw, cgap, cy_card, ch_card = 88, 6, by + 40, 74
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
        "Also: INT8 Attn 72.2 TOPS · W8A8 89.8 TOPS · W4A8 86.8 TOPS · 889/889 tests.",
        9.8,
        c["mute"],
    )
    return s.finish(by + bh + 14)


# ---------------------------------------------------------------------------
# Figure 2: Dual-Engine Architecture & 3-Segment Scheduling
# ---------------------------------------------------------------------------

def draw_architecture(theme: str) -> str:
    W = 940
    s = Svg(theme, "Metal 4 FlashAttention dual-engine architecture and 3-segment scheduling", W)
    c = s.c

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

    dx, dy, dw, dh = 32, p1_y + 42, 168, 250
    s.rect(dx, dy, dw, dh, c["bg"], c["line"], rx=6, sw=1.2)
    s.text(dx + 12, dy + 22, "flash_attention*", 12.5, c["fg"], bold=True, mono=True)
    s.text(dx + 12, dy + 38, "FP16 / BF16 · MPS", 11, c["mute"])
    chip(s, dx + 10, dy + 50, dw - 20, 36, "Q, K, V", "g", sub="device unified RAM", mono=True, size=11)
    chip(s, dx + 10, dy + 96, dw - 20, 36, "meta[16]", "y", sub="cached @lru_cache", mono=True, size=11)
    chip(s, dx + 10, dy + 142, dw - 20, 36, "tile_desc", "p", sub="varlen (doc offsets)", mono=True, size=10.8)
    s.text(dx + 12, dy + 202, "Shader cache key:", 10.8, c["fg"], bold=True)
    s.text(dx + 12, dy + 218, "(D_K, D_V, dtype,", 10.4, c["mute"], mono=True)
    s.text(dx + 12, dy + 233, " engine, tier)", 10.4, c["mute"], mono=True)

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

    chip(s, bx + 12, by + 94, 200, 30, "tier 0: clean (Dense / Blk)", "r", mono=False, size=10.5)
    chip(s, bx + 220, by + 94, 206, 30, "tier 1: fast Causal / tail", "b", mono=False, size=10.5)
    chip(s, bx + 434, by + 94, 214, 30, "tier 2: SWA+Sink / Varlen", "m", mono=False, size=10.5)
    s.text(bx + 12, by + 142, "0 B S_smem (scores in FP32 coop tensor) · 100% FP32 online softmax · native BF16 bfloat×bfloat→float", 10.4, c["mute"])

    s.poly([(dx + dw, dy + 72), (dx + dw + 24, dy + 72), (dx + dw + 24, ay + 56), (ax - 3, ay + 56)], "w", sw=2.0)
    s.poly([(dx + dw, dy + 176), (dx + dw + 24, dy + 176), (dx + dw + 24, by + 68), (bx - 3, by + 68)], "b", sw=2.0)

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

    gx, gy = 38, p2_y + 56
    cell, N = 22, 8
    s.text(gx + N * cell / 2, gy - 14, "Key / Value tiles (BN = 64)", 11.2, c["fg"], bold=True, anchor="middle")
    s.text(gx - 8, gy + N * cell / 2, "Q", 11.5, c["fg"], bold=True, anchor="end")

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

    rx = 258
    ry = p2_y + 44
    rw = W - 32 - (rx - 16) - 14
    s.text(rx, ry + 14, "How one Query tile (64 rows) executes in Engine B:", 12.0, c["fg"], bold=True)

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
            "Delivers near-dense throughput across Causal and Block-Causal workloads.",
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
# Figure 3: Sequence-Length Scaling Line Plots (2x2 small multiples)
# ---------------------------------------------------------------------------

def draw_seqlen(theme: str) -> str:
    W = 920
    H = 548
    s = Svg(theme, "Hari Metal 4 FlashAttention throughput vs sequence length (FP16 & BF16)", W)
    c = s.c

    panel(
        s,
        16,
        14,
        W - 32,
        H - 28,
        "FlashAttention Throughput vs Sequence Length (GQA 32/8, D = 128)",
        "b",
        "Apple M5 Max · 8,192 tokens/call · higher TFLOPS is better",
    )
    legend(
        s,
        30,
        58,
        [
            ("PyTorch 2.15 MPS (FP16)", "a"),
            ("Hari · Metal 4 (FP16)", "b"),
            ("Hari · Metal 4 (BF16)", "m"),
        ],
    )

    cw = (W - 32 - 28 - 14) / 2
    ch = 204
    for idx, (title, pt16, h16, hb, ymax, ystep, ref) in enumerate(SEQLEN_PANELS):
        col_i = idx % 2
        row_i = idx // 2
        sx = 30 + col_i * (cw + 14)
        sy = 72 + row_i * (ch + 14)
        line_subplot(
            s,
            sx,
            sy,
            cw,
            ch,
            title=title,
            x_labels=SEQ_LABELS,
            series=[
                ("PyTorch 2.15 MPS", "a", pt16, "diamond"),
                ("Hari FP16", "b", h16, "circle"),
                ("Hari BF16", "m", hb, "square"),
            ],
            y_max=ymax,
            y_step=ystep,
            y_unit="TFLOPS",
            x_title="sequence length S (log2)" if row_i == 1 else "",
            ref_line=ref,
        )

    s.text(
        30,
        H - 22,
        "B = 8192 / S (fixed 8K tokens/call). Effective TFLOPS counts exact active (unmasked) FLOPs; SWA-512+Sink4 hits 10.88× at S=8K.",
        10.5,
        c["mute"],
    )
    return s.finish(H)


# ---------------------------------------------------------------------------
# Figure 4: Head-Dimension Scaling Line Plots (1x2 small multiples)
# ---------------------------------------------------------------------------

def draw_headdim(theme: str) -> str:
    W = 920
    H = 336
    s = Svg(theme, "Hari Metal 4 FlashAttention throughput vs head dimension (FP16 & BF16)", W)
    c = s.c

    panel(
        s,
        16,
        14,
        W - 32,
        H - 28,
        "FlashAttention Throughput vs Head Dimension D (B = 2, 16/16 heads, S = 2048)",
        "m",
        "Apple M5 Max · includes asymmetric DeepSeek MLA 192/128",
    )
    legend(
        s,
        30,
        58,
        [
            ("PyTorch 2.15 MPS (FP16)", "a"),
            ("Hari · Metal 4 (FP16)", "b"),
            ("Hari · Metal 4 (BF16)", "m"),
        ],
    )

    cw = (W - 32 - 28 - 14) / 2
    ch = 212
    for idx, (title, pt16, h16, hb, ymax, ystep) in enumerate(HEADDIM_PANELS):
        sx = 30 + idx * (cw + 14)
        line_subplot(
            s,
            sx,
            72,
            cw,
            ch,
            title=title,
            x_labels=DIM_LABELS,
            series=[
                ("PyTorch 2.15 MPS", "a", pt16, "diamond"),
                ("Hari FP16", "b", h16, "circle"),
                ("Hari BF16", "m", hb, "square"),
            ],
            y_max=ymax,
            y_step=ystep,
            y_unit="TFLOPS",
            x_title="head dimension D_K / D_V",
        )

    s.text(
        30,
        H - 22,
        "Engine A handles D=64, 96 (0 B SMEM); Engine B handles D=128, MLA 192/128 (up to 8.53× PT), and D=256 (up to 2.31× PT).",
        10.5,
        c["mute"],
    )
    return s.finish(H)


# ---------------------------------------------------------------------------
# Figure 5: Primitives Scaling Line Plots (GEMM vs N, RMSNorm & Softmax vs D)
# ---------------------------------------------------------------------------

def draw_primitives(theme: str) -> str:
    W = 920
    H = 348
    s = Svg(theme, "Hari GEMM, RMSNorm and Softmax scaling line plots on Apple M5 Max", W)
    c = s.c

    panel(
        s,
        16,
        14,
        W - 32,
        H - 28,
        "Primitives Scaling — GEMM (TFLOPS vs N) & RMSNorm / Softmax (GB/s vs Hidden Dim D)",
        "w",
        "Apple M5 Max · FP16 · higher is better",
    )

    cw = (W - 32 - 28 - 14) / 2
    ch = 204
    lx = 30
    rx = 30 + cw + 14

    # Left legend & GEMM line plot
    legend(
        s,
        lx,
        58,
        [
            ("PyTorch MPS", "a"),
            ("Hari M4 GG", "b"),
            ("Hari M3 SS", "g"),
        ],
    )
    line_subplot(
        s,
        lx,
        72,
        cw,
        ch,
        title="FP16 GEMM (N × N × N)",
        x_labels=GEMM_LABELS,
        series=[
            ("PyTorch MPS", "a", GEMM_PT, "diamond"),
            ("Hari Metal 3 SS", "g", GEMM_M3, "square"),
            ("Hari Metal 4 GG", "b", GEMM_M4, "circle"),
        ],
        y_max=65.0,
        y_step=15.0,
        y_unit="TFLOPS",
        x_title="matrix size N (log2)",
        ref_line=(59.9, "MAMF 59.9 TF", "y"),
    )

    # Right legend & RMSNorm / Softmax line plot
    legend(
        s,
        rx,
        58,
        [
            ("Hari RMSNorm", "w"),
            ("PT RMSNorm", "a"),
            ("Hari Softmax", "r"),
            ("PT Softmax", "g"),
        ],
    )
    line_subplot(
        s,
        rx,
        72,
        cw,
        ch,
        title="RMSNorm & Softmax (2,048 rows, FP16)",
        x_labels=NORM_LABELS,
        series=[
            ("PT RMSNorm", "a", RMS_PT, "diamond"),
            ("PT Softmax", "g", SM_PT, "square"),
            ("Hari Softmax", "r", SM_HARI, "square"),
            ("Hari RMSNorm", "w", RMS_HARI, "circle"),
        ],
        y_max=350.0,
        y_step=50.0,
        y_unit="GB/s",
        x_title="hidden dimension D (log2)",
    )

    s.text(
        30,
        H - 22,
        "Metal 4 cooperative tensors deliver 3.3× over Metal 3 at 4096³ (and >2× PyTorch at 1K–2K). Fused RMSNorm sustains 8–10× over eager PyTorch.",
        10.4,
        c["mute"],
    )
    return s.finish(H)


# ---------------------------------------------------------------------------
# Figure 6: Fused Norm, GroupNorm3D & RoPE (Metal 3, M1–M5, BF16)
# ---------------------------------------------------------------------------

# Verified Apple M5 Max BF16 results (benchmarks/p1_ops.py --repeats 10)
# (label, ref_gbps, hari_gbps, speedup, hari_ms)
FUSED_OPS_BF16 = [
    ("rms_adaln (3072)", 27.8, 512.5, 18.43, 0.098),
    ("gn_stats3d (256c)", 36.7, 362.0, 9.87, 0.052),
    ("rms_rope_ (QKV)", 34.7, 336.2, 9.69, 0.312),
    ("apply_rope (24h)", 48.1, 463.7, 9.63, 0.226),
    ("adaln (3072)", 51.5, 487.7, 9.47, 0.103),
    ("rms_rope_sh (24h)", 41.5, 329.6, 7.94, 0.318),
    ("rms_rope (24h)", 44.4, 322.9, 7.28, 0.325),
    ("gn_silu_pad3d", 78.8, 360.9, 4.58, 0.158),
    ("rms_gated_res", 110.6, 452.5, 4.09, 0.167),
    ("layernorm (3072)", 410.2, 503.6, 1.23, 0.100),
]


def draw_fused_ops(theme: str) -> str:
    W = 920
    H = 468
    s = Svg(theme, "Hari Metal 3 Fused Norm, GroupNorm3D & RoPE Bandwidth and Speedup on Apple M5 Max (BF16)", W)
    c = s.c

    panel(
        s,
        16,
        14,
        W - 32,
        H - 28,
        "Fused Norm, GroupNorm3D & RoPE — Metal 3 (M1–M5 Portable, BF16)",
        "b",
        "Apple M5 Max · zero-recompile · repeats=10",
    )
    legend(
        s,
        30,
        56,
        [
            ("Hari Metal 3 (BF16)", "b"),
            ("PyTorch MPS (Eager)", "a"),
            ("Speedup vs Baseline", "r"),
            ("M5 Max Peak 614 GB/s", "y"),
        ],
    )

    y_top = 86
    dy = 31
    y_bot = y_top + len(FUSED_OPS_BF16) * dy

    # Left axis: Effective DRAM Bandwidth (GB/s)
    bx0, bx1 = 192.0, 558.0
    bw_max = 650.0
    s.text(bx0, y_top - 6, "Effective Memory Bandwidth", 11.0, c["fg"], bold=True)
    kb = axis_x(s, bx0, bx1, y_bot, y_top + 2, bw_max, 150.0, "GB/s")
    peak_x = bx0 + 614.0 * kb
    s.rule(peak_x, y_top + 2, peak_x, y_bot, sw=1.2, dash="4 3", colour=c["y"][0], layer=1)
    s.text(peak_x - 3, y_top + 13, "614", 9.0, c["y"][0], bold=True, anchor="end", layer=2)

    # Right axis: Speedup (x)
    sx0, sx1 = 594.0, 774.0
    sp_max = 20.0
    s.text(sx0, y_top - 6, "Speedup vs Baseline", 11.0, c["fg"], bold=True)
    s.text(838, y_top - 6, "Ratio", 10.5, c["mute"], anchor="end")
    s.text(892, y_top - 6, "Median", 10.5, c["mute"], anchor="end")
    ks = axis_x(s, sx0, sx1, y_bot, y_top + 2, sp_max, 5.0, "× speedup")

    for idx, (label, ref_bw, hari_bw, spd, ms) in enumerate(FUSED_OPS_BF16):
        cy = y_top + 16 + idx * dy
        if idx % 2 == 1:
            s.rect(28, cy - 15, W - 56, dy, c["cell"], rx=3, sw=0, layer=0, opacity=0.45)

        s.text(bx0 - 10, cy + 3, label, 10.8, c["fg"], bold=True, mono=True, anchor="end")

        # Bandwidth bars (Hari top, Baseline bottom)
        s.rect(bx0, cy - 11, hari_bw * kb, 11, c["b"][1], c["b"][0], rx=2, sw=1.0)
        s.rect(bx0, cy + 2, ref_bw * kb, 8, c["a"][1], c["a"][0], rx=2, sw=0.9)
        s.text(bx0 + hari_bw * kb + 5, cy - 2, f"{hari_bw:.0f}", 9.5, c["b"][0], bold=True, mono=True)

        # Speedup bar + ratio + latency
        clr = "r" if spd >= 1.5 else "w"
        s.rect(sx0, cy - 7, min(spd, sp_max) * ks, 14, c[clr][1], c[clr][0], rx=2.5, sw=1.0)
        s.text(838, cy + 3.5, f"{spd:.2f}×", 10.5, c[clr][0], bold=True, mono=True, anchor="end")
        s.text(892, cy + 3.5, f"{ms:.2f} ms", 9.8, c["mute"], mono=True, anchor="end")

    s.text(
        30,
        H - 22,
        "Fused AdaLN / RMS-AdaLN sustain 488–513 GB/s (80–84% of 614 GB/s DRAM peak). Standalone rmsnorm hits 514–533 GB/s (0.92–0.99× F.rms_norm).",
        10.2,
        c["mute"],
    )
    return s.finish(H)


# ---------------------------------------------------------------------------
# Figure 7: Quantization Bandwidth & Metal 4 INT8/INT4/NVFP4/MXFP8 Linear
# ---------------------------------------------------------------------------

# (label, ref_gbps or None, hari_gbps, badge)
QUANT_QD_BF16 = [
    ("quant_int8_row", 51.0, 522.7, "10.3×"),
    ("quant_fp8", 128.0, 488.9, "3.82×"),
    ("quant_int8_g128", None, 473.0, "M3"),
    ("quant_int4_g128", 16.5, 466.6, "28.3×"),
    ("dequant_int4_g128", 23.3, 425.3, "18.3×"),
    ("dequant_nvfp4", 32.6, 411.3, "12.6×"),
    ("dequant_mxfp8", None, 342.7, "MPS*"),
]

# (label, ref_tf_or_none, bf16_tf_or_none, hari_tf, badge)
QUANT_LIN_BF16 = [
    ("int8 W8A8 4K", 34.3, 62.6, 89.8, "1.43×"),
    ("w4a8_pc 512", None, 57.7, 84.8, "1.47×"),
    ("int8+rmsmod 4K", 23.2, 57.4, 75.9, "1.32×"),
    ("nvfp4 4K", 34.0, 62.6, 59.6, "1.75×"),
    ("w4a16_pc 512", None, 57.7, 57.5, "1.00×"),
    ("w4a8_pc 64", None, 23.8, 48.5, "2.03×"),
    ("w8a16_pc 64", None, 23.8, 38.3, "1.61×"),
]

# Decode speedup vs native BF16 F.linear (12288x3072, BF16): (label, m1_spd, m16_spd, m1_ms)
QUANT_DECODE_BF16 = [
    ("w4a8_pc", 3.02, 3.36, "0.055 ms"),
    ("w4a16_g128_asym", 3.20, 1.74, "0.052 ms"),
    ("w4a16_g128_sym", 2.92, 1.80, "0.057 ms"),
    ("w4a16_pc", 2.87, 2.48, "0.058 ms"),
    ("w8a16_pc", 2.18, 1.57, "0.076 ms"),
]


def draw_quant(theme: str) -> str:
    W = 920
    H = 540
    s = Svg(theme, "Hari Quantization (FP8, MXFP8, NVFP4, INT8, INT4 W4A16/W4A8/W8A16) on Apple M5 Max", W)
    c = s.c

    panel(
        s,
        16,
        14,
        W - 32,
        H - 28,
        "Quantization & Native INT4 / INT8 Linear — Metal 3 (M1–M5) & Metal 4 MPP (M5+)",
        "m",
        "Apple M5 Max · BF16 · zero-recompile",
    )
    legend(
        s,
        30,
        56,
        [
            ("Hari (Metal 3 / Metal 4)", "b"),
            ("PyTorch BF16 F.linear", "m"),
            ("PyTorch MPS (Eager)", "a"),
            ("Decode M=1", "r"),
            ("Decode M=16", "w"),
        ],
    )

    y_top = 86
    dy = 33
    y_bot = y_top + len(QUANT_QD_BF16) * dy

    # Top-Left: Quant / Dequant Bandwidth (GB/s)
    lx0, lx1 = 158.0, 404.0
    s.text(lx0, y_top - 6, "Quant / Dequant Bandwidth", 10.8, c["fg"], bold=True)
    kl = axis_x(s, lx0, lx1, y_bot, y_top + 2, 600.0, 150.0, "GB/s")

    for idx, (lbl, ref_bw, hari_bw, badge) in enumerate(QUANT_QD_BF16):
        cy = y_top + 17 + idx * dy
        if idx % 2 == 1:
            s.rect(28, cy - 16, 424, dy, c["cell"], rx=3, sw=0, layer=0, opacity=0.45)
        s.text(lx0 - 8, cy + 3, lbl, 10.0, c["fg"], bold=True, mono=True, anchor="end")
        s.rect(lx0, cy - 11, hari_bw * kl, 11, c["b"][1], c["b"][0], rx=2, sw=1.0)
        if ref_bw is not None:
            s.rect(lx0, cy + 2, ref_bw * kl, 7, c["a"][1], c["a"][0], rx=1.8, sw=0.9)
        b_clr = "r" if badge.endswith("×") else "w"
        s.text(448, cy + 2, badge, 9.8, c[b_clr][0], bold=True, mono=True, anchor="end")
        s.text(lx0 + hari_bw * kl + 4, cy - 2, f"{hari_bw:.0f}", 8.8, c["b"][0], bold=True, mono=True)

    # Top-Right: Quantized Linear Throughput (TOPS / TFLOPS)
    rx0, rx1 = 588.0, 842.0
    s.text(rx0, y_top - 6, "Quantized Linear Throughput (12K×3K)", 10.8, c["fg"], bold=True)
    kr = axis_x(s, rx0, rx1, y_bot, y_top + 2, 100.0, 25.0, "TOPS / TFLOPS")

    for idx, (lbl, ref_tf, bf_tf, hari_tf, badge) in enumerate(QUANT_LIN_BF16):
        cy = y_top + 17 + idx * dy
        if idx % 2 == 1:
            s.rect(466, cy - 16, 426, dy, c["cell"], rx=3, sw=0, layer=0, opacity=0.45)
        s.text(rx0 - 8, cy + 3, lbl, 10.0, c["fg"], bold=True, mono=True, anchor="end")
        s.rect(rx0, cy - 12, hari_tf * kr, 10, c["b"][1], c["b"][0], rx=2, sw=1.0)
        if bf_tf is not None:
            s.rect(rx0, cy - 1, bf_tf * kr, 6.5, c["m"][1], c["m"][0], rx=1.5, sw=0.8)
        if ref_tf is not None:
            s.rect(rx0, cy + 6.5, ref_tf * kr, 6, c["a"][1], c["a"][0], rx=1.5, sw=0.8)
        b_clr = "r" if float(badge[:-1]) >= 1.2 else "w"
        s.text(888, cy + 2, badge, 9.8, c[b_clr][0], bold=True, mono=True, anchor="end")
        s.text(rx0 + hari_tf * kr + 4, cy - 4, f"{hari_tf:.1f}", 8.8, c["b"][0], bold=True, mono=True)

    # Bottom Strip: Small-Batch Decode Speedup vs Native BF16 F.linear (M=1 & M=16)
    dy_top = y_bot + 44
    s.rule(28, dy_top - 12, W - 28, dy_top - 12, sw=0.8, colour=c["line"])
    s.text(
        30,
        dy_top + 4,
        "Decode Speedup vs Native BF16 F.linear (12288×3072 · 0.166 ms @ M=1, 0.184 ms @ M=16)",
        10.8,
        c["fg"],
        bold=True,
    )
    card_y = dy_top + 16
    card_h = 112
    gap = 10
    card_w = (W - 60 - gap * (len(QUANT_DECODE_BF16) - 1)) / len(QUANT_DECODE_BF16)
    max_sp = 3.6
    bar_max_h = 48.0
    bar_base_y = card_y + 78

    for idx, (lbl, sp1, sp16, m1_ms) in enumerate(QUANT_DECODE_BF16):
        cx = 30 + idx * (card_w + gap)
        s.rect(cx, card_y, card_w, card_h, c["bg"], c["line"], rx=5, sw=0.9, layer=0)
        s.text(cx + card_w / 2, card_y + 15, lbl, 9.8, c["fg"], bold=True, mono=True, anchor="middle")

        # 1.0x reference line
        ref_y = bar_base_y - (1.0 / max_sp) * bar_max_h
        s.rule(cx + 12, ref_y, cx + card_w - 12, ref_y, sw=0.8, dash="3 2", colour=c["m"][0], layer=1)

        # Two vertical bars: M=1 (green) and M=16 (blue)
        bw = 34.0
        x1 = cx + card_w / 2 - bw - 6
        x2 = cx + card_w / 2 + 6
        h1 = (sp1 / max_sp) * bar_max_h
        h2 = (sp16 / max_sp) * bar_max_h
        s.rect(x1, bar_base_y - h1, bw, h1, c["r"][1], c["r"][0], rx=2.5, sw=1.0)
        s.rect(x2, bar_base_y - h2, bw, h2, c["w"][1], c["w"][0], rx=2.5, sw=1.0)
        s.text(x1 + bw / 2, bar_base_y - h1 - 4, f"{sp1:.2f}×", 9.0, c["r"][0], bold=True, mono=True, anchor="middle")
        s.text(x2 + bw / 2, bar_base_y - h2 - 4, f"{sp16:.2f}×", 9.0, c["w"][0], bold=True, mono=True, anchor="middle")
        s.text(x1 + bw / 2, bar_base_y + 12, "M=1", 8.5, c["mute"], mono=True, anchor="middle")
        s.text(x2 + bw / 2, bar_base_y + 12, "M=16", 8.5, c["mute"], mono=True, anchor="middle")
        s.text(cx + card_w / 2, card_y + card_h - 7, f"M=1: {m1_ms}", 8.8, c["mute"], mono=True, anchor="middle")

    s.text(
        30,
        H - 22,
        "*MXFP8 (e8m0fnu) & FP8 E5M2 run natively via zero-copy uint8 views where PyTorch MPS eager fails. Badges on top-right show ratio vs BF16 F.linear (nvfp4 vs eager).",
        9.6,
        c["mute"],
    )
    return s.finish(H)


# ---------------------------------------------------------------------------
# Figure 8: Attention Extensions — INT8 SageAttention, Sparse Video & Decode
# ---------------------------------------------------------------------------

# (label, pt_tf, hari_tf, badge)
ATTN_INT8_BF16 = [
    ("int8_attn preq 4K", 48.1, 72.2, "1.50×"),
    ("int8_attn preq 8K", 45.1, 68.7, "1.52×"),
    ("int8_attn e2e 4K", 48.1, 66.7, "1.39×"),
    ("int8_attn e2e 8K", 45.1, 62.8, "1.39×"),
    ("int8_sage1 e2e 4K", 48.1, 59.2, "1.23×"),
    ("flash_attn bf16 4K", 48.1, 50.2, "1.04×"),
]

# (label, speedup_vs_sdpa, hari_ms, note)
ATTN_SPARSE_DEC = [
    ("vsa2_topk16 (16K)", 7.23, "6.97 ms", "M4"),
    ("vsa2+pool (16K)", 4.37, "11.5 ms", "M4"),
    ("vsa2_topk16 (8K)", 3.59, "3.34 ms", "M4"),
    ("sol_attn+pool (16K)", 3.41, "14.7 ms", "M4"),
    ("decode Q4 K8K", 1.53, "0.17 ms", "M3"),
    ("decode Q1 K32K", 1.30, "0.32 ms", "M3"),
]


def draw_attn_family(theme: str) -> str:
    W = 920
    H = 382
    s = Svg(theme, "Hari INT8 SageAttention, Block-Sparse Video (VSA2/Sol-Attn) & Split-KV Decode on Apple M5 Max", W)
    c = s.c

    panel(
        s,
        16,
        14,
        W - 32,
        H - 28,
        "Attention Extensions — INT8 SageAttention (M4), Sparse Video (VSA2 / Sol-Attn) & Decode (M3)",
        "b",
        "Apple M5 Max · BF16 · D=128 · zero-recompile",
    )
    legend(
        s,
        30,
        56,
        [
            ("Hari Metal 4 (INT8 / Sparse)", "b"),
            ("Hari Metal 3 (M1–M5 Decode)", "w"),
            ("PyTorch 2.15 MPS SDPA", "a"),
            ("Speedup vs PyTorch SDPA", "r"),
        ],
    )

    y_top = 86
    dy = 37
    y_bot = y_top + len(ATTN_INT8_BF16) * dy

    # Left: INT8 SageAttention Throughput (TOPS / TFLOPS)
    lx0, lx1 = 166.0, 404.0
    s.text(lx0, y_top - 6, "INT8 SageAttention Throughput", 10.8, c["fg"], bold=True)
    kl = axis_x(s, lx0, lx1, y_bot, y_top + 2, 80.0, 20.0, "TOPS / TFLOPS")

    for idx, (lbl, pt_tf, hari_tf, badge) in enumerate(ATTN_INT8_BF16):
        cy = y_top + 19 + idx * dy
        if idx % 2 == 1:
            s.rect(28, cy - 18, 424, dy, c["cell"], rx=3, sw=0, layer=0, opacity=0.45)
        s.text(lx0 - 8, cy + 3, lbl, 10.0, c["fg"], bold=True, mono=True, anchor="end")
        s.rect(lx0, cy - 12, hari_tf * kl, 11.5, c["b"][1], c["b"][0], rx=2, sw=1.0)
        s.rect(lx0, cy + 2, pt_tf * kl, 7.5, c["a"][1], c["a"][0], rx=1.8, sw=0.9)
        b_clr = "r" if float(badge[:-1]) >= 1.2 else "w"
        s.text(448, cy + 2, badge, 9.8, c[b_clr][0], bold=True, mono=True, anchor="end")
        s.text(lx0 + hari_tf * kl + 4, cy - 3, f"{hari_tf:.1f}", 8.8, c["b"][0], bold=True, mono=True)

    # Right: Sparse Video & Split-KV Decode Speedup vs PyTorch Dense SDPA
    rx0, rx1 = 602.0, 790.0
    s.text(rx0, y_top - 6, "Sparse Video & Decode Speedup", 10.8, c["fg"], bold=True)
    s.text(840, y_top - 6, "Ratio", 10.0, c["mute"], anchor="end")
    s.text(892, y_top - 6, "Median", 10.0, c["mute"], anchor="end")
    kr = axis_x(s, rx0, rx1, y_bot, y_top + 2, 8.0, 2.0, "× vs SDPA")

    for idx, (lbl, spd, ms_s, tier) in enumerate(ATTN_SPARSE_DEC):
        cy = y_top + 19 + idx * dy
        if idx % 2 == 1:
            s.rect(466, cy - 18, 426, dy, c["cell"], rx=3, sw=0, layer=0, opacity=0.45)
        s.text(rx0 - 8, cy + 3, lbl, 10.0, c["fg"], bold=True, mono=True, anchor="end")
        clr = "r" if tier == "M4" else "w"
        s.rect(rx0, cy - 7, min(spd, 8.0) * kr, 14, c[clr][1], c[clr][0], rx=2.5, sw=1.0)
        s.text(840, cy + 3, f"{spd:.2f}×", 9.8, c[clr][0], bold=True, mono=True, anchor="end")
        s.text(892, cy + 3, ms_s, 9.2, c["mute"], mono=True, anchor="end")

    s.text(
        30,
        H - 22,
        "INT8 SageAttention reaches 72.2 TOPS preq / 66.7 TOPS e2e (cos 0.99995). Pooled-tail VSA2/Sol-Attn reach 3.4–4.4× at 16K (cos 0.996). NA3D 16×32×32 (3×7×7): 5.21 ms.",
        9.4,
        c["mute"],
    )
    return s.finish(H)


# ---------------------------------------------------------------------------
# Figure 9: P4 — Quantized Sparse MoE, Gated DeltaNet & Qwen4 Architecture Ops
# ---------------------------------------------------------------------------

# Qwen4-35B-A3B MoE (E=256, K=8, H=2048, I=512, gs=128) — effective TOPS / TFLOPS across T
P4_MOE_SWEEP = [
    ("T=1  W4A16 Dec", 1.689, 0.044, "38.1×"),
    ("T=64 W4A8 BM16", 1.471, 1.207, "1.22×"),
    ("T=256 W4A8 BM16", 5.805, 1.346, "4.31×"),
    ("T=512 W4A8 BM16", 11.542, 1.692, "6.82×"),
    ("T=1024 W4A8 BM16", 23.078, 2.677, "8.62×"),
]

# Right panel: GDN, PLE, and QSA vs Dense Paged Decode (ms / us summary & speedups)
P4_QWEN4_OPS = [
    ("QSA vs Paged 64K", 4.57, "0.36 ms", "M3"),
    ("QSA vs Paged 32K", 2.31, "0.37 ms", "M3"),
    ("GDN MTP L=4/L=1", 2.67, "21.9 us", "M3"),
    ("MoE Router T=256", 2.01, "11.6 us", "M3"),
    ("GatedRes Decode", 1.78, "111 us", "M3"),
    ("GDN WY 4K (360K/s)", 3.60, "11.4 ms", "M4"),
]


def draw_p4_qwen4(theme: str) -> str:
    W = 920
    H = 382
    s = Svg(theme, "Hari P4 Quantized Sparse MoE, Gated DeltaNet, Paged KV & Qwen4 Ops on Apple M5 Max", W)
    c = s.c

    panel(
        s,
        16,
        14,
        W - 32,
        H - 28,
        "Sparse MoE (W4A16/W4A8), Gated DeltaNet, Paged KV & Qwen4 Architecture Ops",
        "b",
        "Apple M5 Max · Qwen4-35B-A3B shapes (E=256 K=8 H=2048 I=512, D=256 QSA)",
    )
    legend(
        s,
        30,
        56,
        [
            ("Hari Metal 4 MPP (W4A8 Grouped MoE / GDN)", "b"),
            ("Hari Metal 3 (Decode GEMV / GDN / QSA / PLE)", "w"),
            ("Baseline (Eager Loop @ T=1; GEMV @ T>=64)", "a"),
            ("Speedup / Throughput", "r"),
        ],
    )

    y_top = 86
    dy = 42
    y_bot = y_top + len(P4_MOE_SWEEP) * dy

    # Left: MoE Latency Speedup vs Baseline (log-friendly horizontal bar of speedup ratio, cap 10x + T=1 callout)
    lx0, lx1 = 162.0, 396.0
    s.text(lx0, y_top - 6, "Sparse MoE Speedup (E=256, K=8)", 10.8, c["fg"], bold=True)
    s.text(448, y_top - 6, "Hari", 10.0, c["mute"], anchor="end")
    kl = axis_x(s, lx0, lx1, y_bot, y_top + 2, 10.0, 2.0, "× speedup (T=1: 38.1×)")

    for idx, (lbl, base_ms, hari_ms, badge) in enumerate(P4_MOE_SWEEP):
        cy = y_top + 21 + idx * dy
        if idx % 2 == 1:
            s.rect(28, cy - 20, 424, dy, c["cell"], rx=3, sw=0, layer=0, opacity=0.45)
        s.text(lx0 - 8, cy + 3, lbl, 9.8, c["fg"], bold=True, mono=True, anchor="end")
        spd = base_ms / hari_ms
        clr = "w" if idx == 0 else "b"
        bar_w = min(spd, 10.0) * kl
        s.rect(lx0, cy - 8, bar_w, 15, c[clr][1], c[clr][0], rx=2.5, sw=1.0)
        s.text(lx0 + min(bar_w + 5, 190.0), cy + 3, badge, 9.5, c["r"][0], bold=True, mono=True)
        ms_txt = f"{hari_ms*1000:.0f} us" if hari_ms < 0.2 else f"{hari_ms:.2f} ms"
        s.text(448, cy + 3, ms_txt, 9.2, c["mute"], mono=True, anchor="end")

    # Right: QSA, GDN, PLE & GatedResidual Highlights
    dy_r = 35
    y_bot_r = y_top + len(P4_QWEN4_OPS) * dy_r
    rx0, rx1 = 602.0, 788.0
    s.text(rx0, y_top - 6, "GDN, QSA & Qwen4 Block Ratios", 10.8, c["fg"], bold=True)
    s.text(838, y_top - 6, "Metric", 10.0, c["mute"], anchor="end")
    s.text(892, y_top - 6, "Median", 10.0, c["mute"], anchor="end")
    kr = axis_x(s, rx0, rx1, y_bot_r, y_top + 2, 5.0, 1.0, "× speedup (or ×100K tok/s)")

    for idx, (lbl, val, ms_s, tier) in enumerate(P4_QWEN4_OPS):
        cy = y_top + 18 + idx * dy_r
        if idx % 2 == 1:
            s.rect(466, cy - 17, 426, dy_r, c["cell"], rx=3, sw=0, layer=0, opacity=0.45)
        s.text(rx0 - 8, cy + 3, lbl, 9.6, c["fg"], bold=True, mono=True, anchor="end")
        clr = "b" if tier == "M4" else ("r" if val >= 2.3 else "w")
        s.rect(rx0, cy - 7, min(val, 5.0) * kr, 13.5, c[clr][1], c[clr][0], rx=2.5, sw=1.0)
        lbl_m = f"{val*100:.0f}K/s" if "4K" in lbl else f"{val:.2f}×"
        s.text(838, cy + 3, lbl_m, 9.5, c[clr][0], bold=True, mono=True, anchor="end")
        s.text(892, cy + 3, ms_s, 9.0, c["mute"], mono=True, anchor="end")

    s.text(
        30,
        H - 22,
        "MoE W4A16 decode: 44 us (~300 GB/s); W4A8 BM=16 prefill: 19.2 TOPS @ T=1024. GDN decode: 14.6 us (691 GB/s @ B=8); RMSNormGated: 637 GB/s. PLE INT4 gather: 16.9 us.",
        9.2,
        c["mute"],
    )
    return s.finish(H)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    figures = {
        "teaser": draw_teaser,
        "architecture": draw_architecture,
        "seqlen": draw_seqlen,
        "headdim": draw_headdim,
        "attn-family": draw_attn_family,
        "primitives": draw_primitives,
        "fused-ops": draw_fused_ops,
        "quant": draw_quant,
        "p4-qwen4": draw_p4_qwen4,
    }
    paths = write_figures(figures, out)
    print(f"Generated {len(paths)} SVGs in {paths[0].parent}")


if __name__ == "__main__":
    main()
