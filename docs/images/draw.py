"""Shared dual-theme SVG primitives in the Komorebi / Komorebi-Prism visual style.

Standard library only. Every figure emits both `<name>-light.svg` and `<name>-dark.svg`
so GitHub `<picture>` blocks adapt automatically to the reader's color scheme.
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

REPO = Path(__file__).resolve().parents[2]

THEMES = {
    "light": {
        "bg": "#ffffff",
        "fg": "#1f2328",
        "mute": "#59636e",
        "box": "#f6f8fa",
        "line": "#d1d9e0",
        "cell": "#eaeef2",
        "dram": "#d5dde6",
        "rule": "#818b98",
        "ink": "#ffffff",
        # (edge/text, mid fill, pale tint)
        "a": ("#bc4c00", "#ffc999", "#fff1e5"),  # orange (PyTorch / warning / accent)
        "b": ("#1b7c83", "#a6e0e3", "#dff5f5"),  # teal (Engine B / Metal 4 MPP)
        "m": ("#8250df", "#d8c5fb", "#f1e8ff"),  # purple (BF16 / SWA+Sink)
        "w": ("#0969da", "#a5d4ff", "#ddf4ff"),  # blue (Engine A / FP16 / TileLang)
        "r": ("#1a7f37", "#a6e3b5", "#dafbe1"),  # green (Fastest / speedup / pass)
        "p": ("#bf3989", "#f7c0de", "#ffeff7"),  # pink (Varlen / MLA)
        "y": ("#9a6700", "#ffe27a", "#fff8c5"),  # amber (SMEM / hardware ceiling)
        "g": ("#656d76", "#d8dee4", "#f6f8fa"),  # neutral gray
    },
    "dark": {
        "bg": "#0d1117",
        "fg": "#e6edf3",
        "mute": "#9198a1",
        "box": "#161b22",
        "line": "#3d444d",
        "cell": "#21262d",
        "dram": "#2d3540",
        "rule": "#6e7681",
        "ink": "#0d1117",
        "a": ("#f0883e", "#6b3a14", "#2d1a0c"),
        "b": ("#39c5cf", "#14555a", "#0b2f33"),
        "m": ("#a371f7", "#4a2f85", "#2a1a4d"),
        "w": ("#4493f8", "#1d4b99", "#0c2d6b"),
        "r": ("#3fb950", "#1b5e2e", "#0f2d1a"),
        "p": ("#db61a2", "#7a2a57", "#3a1229"),
        "y": ("#e3b341", "#6b4e0a", "#2e2508"),
        "g": ("#8b949e", "#30363d", "#161b22"),
    },
}

SANS = "-apple-system, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'DejaVu Sans Mono', monospace"
MONO_WIDTH = 0.602


def width(text: str, size: float = 12, bold: bool = False, mono: bool = False) -> float:
    """Generous text width estimate in px for layout and chip sizing."""
    if mono:
        return MONO_WIDTH * size * len(text)
    return (0.60 if bold else 0.55) * size * len(text)


class Svg:
    """Three-layer SVG builder (0: frames/rules, 1: bars/shapes/text, 2: arrows/chips)."""

    def __init__(self, theme: str, title: str, w: int, markers: str = "abmwrpyg"):
        self.theme = theme
        self.c = THEMES[theme]
        self.title = title
        self.w = w
        self.markers = markers
        self.layers: list[list[str]] = [[], [], []]

    def add(self, elem: str, layer: int = 1) -> None:
        self.layers[layer].append(elem)

    def finish(self, height: int | float) -> str:
        c = self.c
        h = int(round(height))
        defs = "".join(
            f'<marker id="h{name}" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{c[name][0]}"/></marker>'
            for name in self.markers
        )
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" '
            f'height="{h}" viewBox="0 0 {self.w} {h}" role="img">\n'
            f"<title>{escape(self.title)}</title>\n"
            f"<defs>{defs}</defs>\n"
            f'<rect width="{self.w}" height="{h}" rx="8" fill="{c["bg"]}"/>'
        )
        body = [line for layer in self.layers for line in layer]
        return "\n".join([head, *body, "</svg>"])

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        stroke: str = "none",
        rx: float = 4,
        sw: float = 1,
        dash: str | None = None,
        layer: int = 1,
        opacity: float | None = None,
    ) -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        if opacity is not None:
            extra += f' fill-opacity="{opacity}"'
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{max(h, 0):.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{extra}/>',
            layer,
        )

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str,
        stroke: str = "none",
        sw: float = 1.5,
        layer: int = 2,
    ) -> None:
        self.add(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>',
            layer,
        )

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float = 12,
        fill: str | None = None,
        bold: bool = False,
        mono: bool = False,
        anchor: str = "start",
        layer: int = 1,
    ) -> None:
        family = MONO if mono else SANS
        weight = ' font-weight="600"' if bold else ""
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" '
            f'font-size="{size}"{weight} fill="{fill or self.c["fg"]}" '
            f'text-anchor="{anchor}" xml:space="preserve">{escape(s)}</text>',
            layer,
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        colour: str,
        sw: float = 1.8,
        dash: str | None = None,
        head: bool = True,
        tail: bool = False,
        layer: int = 2,
    ) -> None:
        stroke = self.c[colour][0] if colour in self.markers else colour
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        if head and colour in self.markers:
            extra += f' marker-end="url(#h{colour})"'
        if tail and colour in self.markers:
            extra += f' marker-start="url(#h{colour})"'
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{extra}/>',
            layer,
        )

    def poly(
        self,
        points: list[tuple[float, float]],
        colour: str,
        sw: float = 2.0,
        dash: str | None = None,
        head: bool = True,
        layer: int = 2,
    ) -> None:
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)
        stroke = self.c[colour][0] if colour in self.markers else colour
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        if head and colour in self.markers:
            extra += f' marker-end="url(#h{colour})"'
        self.add(
            f'<path d="{d}" fill="none" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"{extra}/>',
            layer,
        )

    def rule(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        sw: float = 1.0,
        dash: str | None = None,
        colour: str | None = None,
        layer: int = 0,
    ) -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        stroke = colour or self.c["line"]
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{extra}/>',
            layer,
        )

    def slot(
        self,
        x: float,
        y: float,
        name: str,
        colour: str = "y",
        anchor: str = "start",
        size: float = 11.0,
    ) -> float:
        w = width(name, size, mono=True) + 12
        left = x - w if anchor == "end" else x - w / 2 if anchor == "middle" else x
        edge, _, pale = self.c[colour]
        self.rect(left, y - 12, w, 17, pale, edge, rx=8, sw=1, layer=2)
        self.text(left + 6, y + 0.5, name, size, self.c["fg"], mono=True, layer=2)
        return left + w


def panel(
    s: Svg,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    colour: str,
    note: str = "",
) -> None:
    c = s.c
    s.rect(x, y, w, h, c["box"], c["line"], rx=6, sw=1.1, layer=0)
    s.text(x + 14, y + 22, title, 14, c[colour][0], bold=True)
    if note:
        s.text(x + w - 14, y + 22, note, 11.5, c["mute"], anchor="end")


def chip(
    s: Svg,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    colour: str,
    sub: str | None = None,
    mono: bool = True,
    size: float = 11.5,
) -> None:
    c = s.c
    edge, _, pale = c[colour]
    s.rect(x, y, w, h, pale, edge, rx=5, sw=1.2)
    if sub:
        s.text(x + 9, y + 16, label, size, c["fg"], bold=True, mono=mono)
        s.text(x + 9, y + 31, sub, 10.5, c["mute"])
    else:
        s.text(
            x + w / 2,
            y + h / 2 + 4,
            label,
            size,
            c["fg"],
            bold=True,
            mono=mono,
            anchor="middle",
        )


def legend(s: Svg, x: float, y: float, items: list[tuple[str, str]]) -> None:
    c = s.c
    cx = x
    for name, colour in items:
        edge, mid, _ = c[colour]
        s.rect(cx, y - 10, 12, 12, mid, edge, rx=2, sw=1)
        s.text(cx + 17, y, name, 11.5, c["fg"])
        cx += 28 + width(name, 11.5)


def axis_x(
    s: Svg,
    x0: float,
    x1: float,
    y_bot: float,
    y_top: float,
    vmax: float,
    step: float,
    unit: str,
) -> float:
    """Horizontal numeric axis with vertical dashed gridlines; returns px/unit."""
    c = s.c
    k = (x1 - x0) / vmax
    v = 0.0
    while v <= vmax + 1e-9:
        x = x0 + v * k
        s.rule(
            x,
            y_top,
            x,
            y_bot,
            sw=1.0 if v == 0 else 0.7,
            dash=None if v == 0 else "2 3",
            colour=c["rule"] if v == 0 else c["line"],
        )
        s.text(x, y_bot + 14, f"{v:g}", 10.5, c["mute"], anchor="middle")
        v += step
    s.text(x1, y_bot + 29, unit, 10.5, c["mute"], anchor="end")
    return k


def write_figures(figures: dict, out: Path | None = None) -> list[Path]:
    """Emit `<name>-light.svg` and `<name>-dark.svg` for every figure in `figures`."""
    out_dir = Path(out) if out else REPO / "docs" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for theme in THEMES:
        for name, draw_fn in figures.items():
            path = out_dir / f"{name}-{theme}.svg"
            path.write_text(draw_fn(theme) + "\n", encoding="utf-8")
            written.append(path)
    return written


def line_subplot(
    s: Svg,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    title: str,
    x_labels: list[str],
    series: list[tuple[str, str, list[float], str]],  # (name, colour, ys, marker: circle|square|diamond)
    y_max: float,
    y_step: float,
    y_unit: str,
    x_title: str = "",
    ref_line: tuple[float, str, str] | None = None,
    annotate_last: bool = False,
) -> None:
    """Draw a crisp Komorebi-Prism styled line subplot inside (x, y, w, h)."""
    c = s.c
    s.rect(x, y, w, h, c["bg"], c["line"], rx=5, sw=1.0, layer=0)
    s.text(x + 12, y + 19, title, 12.0, c["fg"], bold=True)
    s.text(x + w - 12, y + 19, y_unit, 10.0, c["mute"], anchor="end")

    px0 = x + 42
    px1 = x + w - 16
    py0 = y + 34
    py1 = y + h - (34 if x_title else 22)

    # Horizontal gridlines & Y ticks
    v = 0.0
    while v <= y_max + 1e-9:
        yy = py1 - (v / y_max) * (py1 - py0)
        s.rule(
            px0,
            yy,
            px1,
            yy,
            sw=1.0 if v == 0 else 0.65,
            dash=None if v == 0 else "2 3",
            colour=c["rule"] if v == 0 else c["line"],
        )
        s.text(px0 - 7, yy + 3.5, f"{v:g}", 9.8, c["mute"], anchor="end")
        v += y_step

    # Optional horizontal reference line (e.g. MAMF 59.9 TF or 614 GB/s)
    if ref_line is not None:
        rval, rlbl, rclr = ref_line
        if rval <= y_max:
            ry = py1 - (rval / y_max) * (py1 - py0)
            s.rule(px0, ry, px1, ry, sw=1.1, dash="4 3", colour=c[rclr][0], layer=1)
            s.text(px1 - 2, ry - 4, rlbl, 9.2, c[rclr][0], bold=True, anchor="end")

    # X positions (evenly spaced for log2 / categorical axis)
    n = len(x_labels)
    x_pad = 14
    xs = [px0 + x_pad + i * ((px1 - px0 - 2 * x_pad) / max(n - 1, 1)) for i in range(n)]
    for cx, xl in zip(xs, x_labels):
        s.rule(cx, py0, cx, py1, sw=0.5, dash="2 4", colour=c["line"])
        s.text(cx, py1 + 13, xl, 9.8, c["mute"], mono=True, anchor="middle")
    if x_title:
        s.text((px0 + px1) / 2, py1 + 26, x_title, 9.8, c["mute"], anchor="middle")

    # Draw series polylines + markers
    for s_idx, (sname, clr, ys, marker) in enumerate(series):
        pts = [(xs[i], py1 - (min(ys[i], y_max) / y_max) * (py1 - py0)) for i in range(len(ys))]
        is_dashed = (clr == "a" and marker == "diamond")
        sw = 2.3 if s_idx >= len(series) - 2 else 1.8
        s.poly(pts, clr, sw=sw, dash="4 3" if is_dashed else None, head=False)
        edge = c[clr][0]
        for cx, cy in pts:
            if marker == "circle":
                s.circle(cx, cy, 4.0, edge, c["bg"], sw=1.3)
            elif marker == "square":
                s.rect(cx - 3.5, cy - 3.5, 7.0, 7.0, edge, c["bg"], rx=1.0, sw=1.2, layer=2)
            else:  # diamond
                d = f"M{cx:.1f},{cy - 4.4:.1f} L{cx + 4.4:.1f},{cy:.1f} L{cx:.1f},{cy + 4.4:.1f} L{cx - 4.4:.1f},{cy:.1f} Z"
                s.add(f'<path d="{d}" fill="{edge}" stroke="{c["bg"]}" stroke-width="1.2"/>', 2)
        if annotate_last and pts:
            lx, ly = pts[-1]
            s.text(lx - 4, ly - 7, f"{ys[-1]:.1f}", 9.2, edge, bold=True, anchor="end", layer=2)

