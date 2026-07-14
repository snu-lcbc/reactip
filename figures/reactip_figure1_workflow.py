#!/usr/bin/env python
"""Generate an editable ReactIP Figure 1 workflow diagram.

Outputs:
  - reactip_figure1_workflow.svg: editable vector master
  - reactip_figure1_workflow.png: raster preview
"""

from __future__ import annotations

import html
from pathlib import Path
import textwrap

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:  # pragma: no cover - SVG generation should still work.
    Image = ImageDraw = ImageFont = None


OUT_DIR = Path(__file__).resolve().parent
SVG_PATH = OUT_DIR / "reactip_figure1_workflow.svg"
PNG_PATH = OUT_DIR / "reactip_figure1_workflow.png"

W, H = 1800, 1150

COLORS = {
    "ink": "#1f2933",
    "muted": "#5f6b7a",
    "line": "#c9d3df",
    "panel": "#ffffff",
    "bg": "#f7f9fb",
    "blue": "#2f6db2",
    "blue_soft": "#e8f1fb",
    "amber": "#b7791f",
    "amber_soft": "#fff4dc",
    "purple": "#7056b8",
    "purple_soft": "#f0ecfb",
    "green": "#2f8f5b",
    "green_soft": "#e6f5ed",
    "red": "#c74646",
    "red_soft": "#fdeaea",
    "slate_soft": "#edf2f7",
}


def esc(value: str) -> str:
    return html.escape(value, quote=True)


def wrap_lines(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width=width, break_long_words=False)


class Svg:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def add(self, text: str) -> None:
        self.parts.append(text)

    def group(self, group_id: str, label: str) -> None:
        self.add(
            f'<g id="{esc(group_id)}" inkscape:groupmode="layer" '
            f'inkscape:label="{esc(label)}">'
        )

    def end_group(self) -> None:
        self.add("</g>")

    def rect(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        *,
        fill: str = "white",
        stroke: str = COLORS["line"],
        radius: int = 18,
        klass: str = "",
        dash: str = "",
        width: float = 2,
    ) -> None:
        extra = f' class="{klass}"' if klass else ""
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<rect{extra} x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"{dash_attr}/>'
        )

    def line(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        stroke: str = COLORS["line"],
        width: float = 3,
        marker: bool = False,
        dash: str = "",
    ) -> None:
        marker_attr = ' marker-end="url(#arrow)"' if marker else ""
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{stroke}" stroke-width="{width}" stroke-linecap="round"'
            f'{marker_attr}{dash_attr}/>'
        )

    def path(
        self,
        d: str,
        *,
        stroke: str = COLORS["line"],
        fill: str = "none",
        width: float = 3,
        marker: bool = False,
        dash: str = "",
    ) -> None:
        marker_attr = ' marker-end="url(#arrow)"' if marker else ""
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<path d="{esc(d)}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"'
            f'{marker_attr}{dash_attr}/>'
        )

    def circle(
        self,
        cx: int,
        cy: int,
        r: int,
        *,
        fill: str,
        stroke: str = "white",
        width: float = 2,
    ) -> None:
        self.add(
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{width}"/>'
        )

    def text(
        self,
        x: int,
        y: int,
        text: str,
        *,
        size: int = 28,
        weight: int = 400,
        color: str = COLORS["ink"],
        anchor: str = "start",
        style: str = "",
    ) -> None:
        style_attr = f" {style}" if style else ""
        self.add(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}" text-anchor="{anchor}"{style_attr}>{esc(text)}</text>'
        )

    def raw_text(self, markup: str) -> None:
        self.add(markup)

    def text_block(
        self,
        x: int,
        y: int,
        text: str,
        *,
        width: int,
        size: int = 24,
        line_height: int = 32,
        color: str = COLORS["muted"],
        weight: int = 400,
        anchor: str = "start",
    ) -> None:
        chars = max(12, int(width / (size * 0.56)))
        for i, line in enumerate(wrap_lines(text, chars)):
            self.text(
                x,
                y + i * line_height,
                line,
                size=size,
                weight=weight,
                color=color,
                anchor=anchor,
            )

    def chip(
        self,
        x: int,
        y: int,
        text: str,
        *,
        fill: str,
        stroke: str,
        color: str = COLORS["ink"],
        w: int | None = None,
    ) -> None:
        chip_w = w if w is not None else 24 + len(text) * 13
        self.rect(x, y, chip_w, 38, fill=fill, stroke=stroke, radius=16, width=1.5)
        self.text(x + chip_w // 2, y + 25, text, size=17, weight=700, color=color, anchor="middle")


def add_defs(svg: Svg) -> None:
    svg.add(
        """
<defs>
  <marker id="arrow" markerWidth="14" markerHeight="14" refX="10" refY="5"
          orient="auto" markerUnits="strokeWidth">
    <path d="M0,0 L10,5 L0,10 z" fill="#5f6b7a"/>
  </marker>
  <filter id="softShadow" x="-10%" y="-10%" width="120%" height="130%">
    <feDropShadow dx="0" dy="5" stdDeviation="7" flood-color="#1f2933" flood-opacity="0.10"/>
  </filter>
</defs>
"""
    )


def molecule_icon(svg: Svg, x: int, y: int, scale: float = 1.0) -> None:
    pts = {
        "C1": (x, y),
        "C2": (x + int(56 * scale), y - int(30 * scale)),
        "O": (x + int(116 * scale), y),
        "Cl": (x + int(166 * scale), y - int(34 * scale)),
        "H1": (x - int(36 * scale), y - int(44 * scale)),
        "H2": (x + int(54 * scale), y + int(48 * scale)),
    }
    for a, b in [("C1", "C2"), ("C2", "O"), ("O", "Cl"), ("C1", "H1"), ("C2", "H2")]:
        svg.line(*pts[a], *pts[b], stroke="#8a96a5", width=4)
    atoms = {
        "C1": ("C", "#2d3748"),
        "C2": ("C", "#2d3748"),
        "O": ("O", "#c74646"),
        "Cl": ("Cl", "#2f8f5b"),
        "H1": ("H", "#a0aec0"),
        "H2": ("H", "#a0aec0"),
    }
    for key, (label, fill) in atoms.items():
        cx, cy = pts[key]
        r = 22 if label != "Cl" else 26
        svg.circle(cx, cy, r, fill=fill)
        svg.text(cx, cy + 7, label, size=17, weight=700, color="white", anchor="middle")


def mini_path(svg: Svg, x: int, y: int, color: str, label: str, high: int = 0) -> None:
    svg.path(
        f"M{x},{y + 64} C{x + 42},{y - 10 - high} {x + 94},{y - 10 - high} {x + 134},{y + 64}",
        stroke=color,
        width=4,
    )
    for i, (cx, cy) in enumerate(
        [
            (x, y + 64),
            (x + 32, y + 35 - high // 3),
            (x + 68, y + 18 - high),
            (x + 103, y + 35 - high // 3),
            (x + 134, y + 64),
        ]
    ):
        svg.circle(cx, cy, 7 if i != 2 else 10, fill=color, stroke="white", width=2)
    svg.text(x + 67, y + 96, label, size=17, color=COLORS["muted"], anchor="middle")


def boltzmann_svg(svg: Svg, x: int, y: int) -> None:
    svg.raw_text(
        f'<text x="{x}" y="{y}" font-size="18" font-weight="700" fill="{COLORS["green"]}">'
        f'<tspan>w</tspan><tspan baseline-shift="sub" font-size="12">i</tspan>'
        f'<tspan> &#8733; exp(-&#916;E</tspan><tspan baseline-shift="sub" font-size="12">i</tspan>'
        f'<tspan>/RT)</tspan></text>'
    )


def delta_e_svg(svg: Svg, x: int, y: int, value: str) -> None:
    svg.raw_text(
        f'<text x="{x}" y="{y}" font-size="17" fill="{COLORS["muted"]}">'
        f'<tspan>&#916;E = {esc(value)}</tspan></text>'
    )


def draw_svg() -> None:
    svg = Svg()
    svg.add(
        f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
     width="180mm" height="115mm" viewBox="0 0 {W} {H}" version="1.1">
<title>ReactIP workflow overview</title>
<desc>Editable vector overview of the ReactIP sampled reaction-pathway workflow.</desc>
<style>
  text {{ font-family: Arial, Helvetica, sans-serif; dominant-baseline: alphabetic; }}
  .panel {{ filter: url(#softShadow); }}
</style>'''
    )
    add_defs(svg)
    svg.rect(0, 0, W, H, fill=COLORS["bg"], stroke=COLORS["bg"], radius=0, width=0)

    svg.group("layer_title", "Title")
    svg.text(80, 74, "ReactIP workflow for reaction-pathway exploration", size=36, weight=800)
    svg.text(
        80,
        112,
        "ML interatomic potential + SE-GSM search + sampled product ranking",
        size=22,
        color=COLORS["muted"],
    )
    svg.end_group()

    # Main panels.
    panels = {
        "input": (80, 165, 305, 300),
        "candidate": (445, 165, 335, 300),
        "segsm": (840, 165, 390, 300),
        "ranking": (1290, 165, 350, 300),
        "loop": (445, 545, 785, 415),
        "outputs": (1290, 545, 350, 415),
        "safeguards": (80, 545, 305, 415),
    }

    svg.group("layer_main_flow", "Main workflow")
    for key, (x, y, w, h) in panels.items():
        fill = {
            "input": COLORS["blue_soft"],
            "candidate": COLORS["amber_soft"],
            "segsm": COLORS["purple_soft"],
            "ranking": COLORS["green_soft"],
            "loop": "#ffffff",
            "outputs": "#ffffff",
            "safeguards": "#ffffff",
        }[key]
        svg.rect(x, y, w, h, fill=fill, klass="panel")

    # Arrows between main panels.
    svg.line(395, 315, 433, 315, marker=True, stroke=COLORS["muted"])
    svg.line(790, 315, 828, 315, marker=True, stroke=COLORS["muted"])
    svg.line(1240, 315, 1278, 315, marker=True, stroke=COLORS["muted"])
    svg.path("M1465,465 C1465,520 1185,512 1080,545", stroke=COLORS["green"], marker=True, dash="8 8")
    svg.path("M635,545 C550,505 520,480 520,468", stroke=COLORS["amber"], marker=True, dash="8 8")

    # Input + energy model.
    x, y, w, h = panels["input"]
    svg.text(x + 24, y + 42, "1. Reactant + MLIP", size=23, weight=800)
    molecule_icon(svg, x + 76, y + 155, 0.78)
    svg.chip(x + 24, y + 238, "reactant.xyz", fill="#ffffff", stroke=COLORS["blue"], color=COLORS["blue"], w=128)
    svg.chip(x + 164, y + 238, "ReactIP MLIP", fill="#ffffff", stroke=COLORS["blue"], color=COLORS["blue"], w=135)

    # Candidate generation.
    x, y, w, h = panels["candidate"]
    svg.text(x + 24, y + 42, "2. Candidate pool", size=23, weight=800)
    svg.chip(x + 28, y + 78, "ADD i j", fill="#ffffff", stroke=COLORS["green"], color=COLORS["green"], w=92)
    svg.chip(x + 132, y + 78, "BREAK i j", fill="#ffffff", stroke=COLORS["red"], color=COLORS["red"], w=116)
    svg.chip(x + 260, y + 78, "exchange", fill="#ffffff", stroke=COLORS["amber"], color=COLORS["amber"], w=105)
    for n, text in enumerate(
        [
            "Valence-bounded bond changes",
            "Elementary-step complexity limits",
            "Symmetry-reduced graph candidates",
            "Optional exhaustive enumeration",
        ]
    ):
        yy = y + 144 + n * 42
        svg.circle(x + 36, yy - 7, 8, fill=COLORS["amber"])
        svg.text(x + 58, yy, text, size=18, color=COLORS["ink"])

    # SE-GSM panel.
    x, y, w, h = panels["segsm"]
    svg.text(x + 24, y + 42, "3. SE-GSM searches", size=23, weight=800)
    mini_path(svg, x + 44, y + 86, COLORS["purple"], "cand_0001", 6)
    mini_path(svg, x + 198, y + 86, COLORS["purple"], "cand_0002", 28)
    mini_path(svg, x + 120, y + 187, "#8a72d6", "cand_0003", 14)
    svg.rect(x + 246, y + 196, 118, 62, fill="#ffffff", stroke=COLORS["purple"], radius=14, width=2)
    svg.text(x + 305, y + 222, "E, F", size=22, weight=800, color=COLORS["purple"], anchor="middle")
    svg.text(x + 305, y + 247, "ReactIP", size=15, color=COLORS["muted"], anchor="middle")
    svg.path(f"M{x + 246},{y + 227} C{x + 210},{y + 230} {x + 203},{y + 190} {x + 222},{y + 168}", stroke=COLORS["purple"], marker=True, dash="5 6")

    # Ranking.
    x, y, w, h = panels["ranking"]
    svg.text(x + 24, y + 42, "4. Product ranking", size=23, weight=800)
    boltzmann_svg(svg, x + 24, y + 79)
    product_rows = [
        ("P1", "-12.4", "0.91", 188),
        ("P2", "-10.9", "0.07", 84),
        ("P3", "-8.8", "0.02", 36),
    ]
    for idx, (label, de, pop, bar) in enumerate(product_rows):
        yy = y + 116 + idx * 58
        svg.rect(x + 24, yy, 294, 42, fill="#ffffff", stroke="#cfe4d7", radius=10, width=1.5)
        svg.text(x + 43, yy + 27, label, size=18, weight=800, color=COLORS["ink"])
        delta_e_svg(svg, x + 92, yy + 27, de)
        bar_x, bar_w = x + 212, 48
        svg.rect(bar_x, yy + 13, bar_w, 14, fill="#dbe7df", stroke="#dbe7df", radius=7, width=0)
        svg.rect(bar_x, yy + 13, int(bar * bar_w / 188), 14, fill=COLORS["green"], stroke=COLORS["green"], radius=7, width=0)
        svg.text(x + 306, yy + 27, pop, size=16, color=COLORS["green"], anchor="end")
    svg.text(x + 24, y + 289, "Relative scores, not yields.", size=15, color=COLORS["muted"])

    # Safeguards panel.
    x, y, w, h = panels["safeguards"]
    svg.text(x + 24, y + 42, "Quality controls", size=23, weight=800)
    safeguard_items = [
        ("Path quality gate", COLORS["purple"]),
        ("Out-of-domain guards", COLORS["red"]),
        ("Duplicate product merge", COLORS["green"]),
        ("TS frequency check", COLORS["blue"]),
        ("Null-reaction exclusion", COLORS["amber"]),
    ]
    for idx, (text, color) in enumerate(safeguard_items):
        yy = y + 88 + idx * 57
        svg.rect(x + 24, yy, 257, 42, fill=COLORS["slate_soft"], stroke="#d7dee8", radius=12, width=1)
        svg.circle(x + 48, yy + 21, 8, fill=color)
        svg.text(x + 66, yy + 27, text, size=17, color=COLORS["ink"])
    svg.text_block(
        x + 24,
        y + 379,
        "Low-quality candidates are recorded, not ranked.",
        width=258,
        size=16,
        line_height=22,
    )

    # Recursive loop panel.
    x, y, w, h = panels["loop"]
    svg.text(x + 24, y + 42, "Recursive multi-step expansion", size=23, weight=800)
    svg.text(x + 24, y + 76, "Top-k products seed next iterations.", size=18, color=COLORS["muted"])
    nodes = [
        ("root", x + 90, y + 220, COLORS["blue"]),
        ("P1", x + 275, y + 155, COLORS["green"]),
        ("P2", x + 275, y + 285, COLORS["green"]),
        ("P1a", x + 485, y + 120, COLORS["purple"]),
        ("P1b", x + 485, y + 190, COLORS["purple"]),
        ("P2a", x + 485, y + 260, COLORS["purple"]),
        ("P2b", x + 485, y + 330, COLORS["purple"]),
        ("ranked", x + 670, y + 220, COLORS["green"]),
    ]
    edges = [
        ("root", "P1"),
        ("root", "P2"),
        ("P1", "P1a"),
        ("P1", "P1b"),
        ("P2", "P2a"),
        ("P2", "P2b"),
        ("P1a", "ranked"),
        ("P1b", "ranked"),
        ("P2a", "ranked"),
        ("P2b", "ranked"),
    ]
    pos = {name: (cx, cy) for name, cx, cy, _ in nodes}
    for a, b in edges:
        ax, ay = pos[a]
        bx, by = pos[b]
        svg.line(ax + 30, ay, bx - 30, by, stroke="#aeb8c5", marker=True, width=2.5)
    for name, cx, cy, color in nodes:
        svg.circle(cx, cy, 30, fill="#ffffff", stroke=color, width=3)
        svg.text(cx, cy + 6, name, size=16, weight=800, color=color, anchor="middle")
    svg.chip(x + 23, y + 312, "sample-count N", fill=COLORS["amber_soft"], stroke=COLORS["amber"], color=COLORS["amber"], w=150)
    svg.chip(x + 23, y + 356, "resample top-k", fill=COLORS["green_soft"], stroke=COLORS["green"], color=COLORS["green"], w=150)

    # Outputs panel.
    x, y, w, h = panels["outputs"]
    svg.text(x + 24, y + 42, "Outputs for analysis", size=23, weight=800)
    svg.rect(x + 24, y + 72, 302, 58, fill=COLORS["slate_soft"], stroke="#d7dee8", radius=12, width=1)
    svg.text(x + 48, y + 108, "candidate_search_summary.json", size=15, weight=700, color=COLORS["ink"])
    # Tiny report cards.
    card_y = y + 158
    card_labels = [
        ("ranked table", COLORS["green"]),
        ("population plot", COLORS["green"]),
        ("2D reaction network", COLORS["purple"]),
        ("pathway energy diagram", COLORS["blue"]),
    ]
    for idx, (label, color) in enumerate(card_labels):
        yy = card_y + idx * 58
        svg.rect(x + 24, yy, 302, 42, fill="#ffffff", stroke="#d7dee8", radius=10, width=1)
        svg.circle(x + 48, yy + 21, 7, fill=color)
        svg.text(x + 66, yy + 27, label, size=17, color=COLORS["ink"])
    # Mini network icon.
    for cx, cy, c in [
        (x + 250, y + 334, COLORS["blue"]),
        (x + 216, y + 374, COLORS["green"]),
        (x + 286, y + 374, COLORS["green"]),
    ]:
        svg.circle(cx, cy, 15, fill=c)
    svg.line(x + 250, y + 334, x + 216, y + 374, stroke="#9aa6b2", width=2)
    svg.line(x + 250, y + 334, x + 286, y + 374, stroke="#9aa6b2", width=2)

    svg.end_group()

    svg.group("layer_footer", "Footer notes")
    svg.text_block(
        80,
        1040,
        "Core data flow: reactant geometry -> candidate bond changes -> one SE-GSM run per candidate -> accepted product endpoints -> ranked products and pathway figures.",
        width=1600,
        size=19,
        line_height=26,
        color=COLORS["ink"],
    )
    svg.text(
        80,
        1110,
        "Editable master: text and shapes are native SVG objects; generated by figures/reactip_figure1_workflow.py.",
        size=17,
        color=COLORS["muted"],
    )
    svg.end_group()

    svg.add("</svg>\n")
    SVG_PATH.write_text("\n".join(svg.parts), encoding="utf-8")


def load_font(size: int, bold: bool = False):
    if ImageFont is None:
        return None
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_png() -> bool:
    if Image is None or ImageDraw is None or ImageFont is None:
        return False

    scale = 2
    img = Image.new("RGB", (W * scale, H * scale), COLORS["bg"])
    draw = ImageDraw.Draw(img)

    def s(v: int | float) -> int:
        return int(round(v * scale))

    def rect(x, y, w, h, fill, outline=COLORS["line"], radius=18, width=2):
        draw.rounded_rectangle(
            [s(x), s(y), s(x + w), s(y + h)],
            radius=s(radius),
            fill=fill,
            outline=outline,
            width=s(width),
        )

    def line(x1, y1, x2, y2, fill=COLORS["line"], width=3):
        draw.line([s(x1), s(y1), s(x2), s(y2)], fill=fill, width=s(width))

    def text(x, y, value, size=24, fill=COLORS["ink"], bold=False, anchor=None):
        font = load_font(s(size), bold)
        draw.text((s(x), s(y)), value, fill=fill, font=font, anchor=anchor)

    def boltzmann_png(x, y):
        text(x, y, "wᵢ ∝ exp(-ΔEᵢ/RT)", size=18, fill=COLORS["green"], bold=True)

    def text_block(x, y, value, width, size=18, fill=COLORS["muted"], line_height=25, bold=False):
        chars = max(12, int(width / (size * 0.56)))
        for i, chunk in enumerate(wrap_lines(value, chars)):
            text(x, y + i * line_height, chunk, size=size, fill=fill, bold=bold)

    def circle(cx, cy, r, fill, outline="white", width=2):
        draw.ellipse([s(cx - r), s(cy - r), s(cx + r), s(cy + r)], fill=fill, outline=outline, width=s(width))

    def chip(x, y, value, fill, outline, color=COLORS["ink"], w=None):
        chip_w = w if w is not None else 24 + len(value) * 13
        rect(x, y, chip_w, 38, fill, outline, radius=16, width=1)
        text(x + chip_w / 2, y + 9, value, size=17, fill=color, bold=True, anchor="ma")

    text(80, 38, "ReactIP workflow for reaction-pathway exploration", size=36, bold=True)
    text(80, 86, "ML interatomic potential + SE-GSM search + sampled product ranking", size=22, fill=COLORS["muted"])

    panels = {
        "input": (80, 165, 305, 300, COLORS["blue_soft"]),
        "candidate": (445, 165, 335, 300, COLORS["amber_soft"]),
        "segsm": (840, 165, 390, 300, COLORS["purple_soft"]),
        "ranking": (1290, 165, 350, 300, COLORS["green_soft"]),
        "loop": (445, 545, 785, 415, "#ffffff"),
        "outputs": (1290, 545, 350, 415, "#ffffff"),
        "safeguards": (80, 545, 305, 415, "#ffffff"),
    }
    for x, y, w, h, fill in panels.values():
        rect(x, y, w, h, fill)

    # Flow arrows as simple lines.
    for x1, y1, x2, y2 in [(395, 315, 433, 315), (790, 315, 828, 315), (1240, 315, 1278, 315)]:
        line(x1, y1, x2, y2, COLORS["muted"], 4)
        draw.polygon([(s(x2), s(y2)), (s(x2 - 14), s(y2 - 8)), (s(x2 - 14), s(y2 + 8))], fill=COLORS["muted"])

    x, y, w, h, _ = panels["input"]
    text(x + 24, y + 19, "1. Reactant + MLIP", size=23, bold=True)
    line(x + 76, y + 155, x + 120, y + 131, "#8a96a5", 4)
    line(x + 120, y + 131, x + 167, y + 155, "#8a96a5", 4)
    line(x + 167, y + 155, x + 205, y + 129, "#8a96a5", 4)
    for cx, cy, r, label, c in [
        (x + 76, y + 155, 18, "C", "#2d3748"),
        (x + 120, y + 131, 18, "C", "#2d3748"),
        (x + 167, y + 155, 18, "O", COLORS["red"]),
        (x + 205, y + 129, 22, "Cl", COLORS["green"]),
    ]:
        circle(cx, cy, r, c)
        text(cx, cy - 11, label, size=14, fill="white", bold=True, anchor="ma")
    chip(x + 24, y + 238, "reactant.xyz", "#ffffff", COLORS["blue"], COLORS["blue"], 128)
    chip(x + 164, y + 238, "ReactIP MLIP", "#ffffff", COLORS["blue"], COLORS["blue"], 135)

    x, y, w, h, _ = panels["candidate"]
    text(x + 24, y + 19, "2. Candidate pool", size=23, bold=True)
    chip(x + 28, y + 78, "ADD i j", "#ffffff", COLORS["green"], COLORS["green"], 92)
    chip(x + 132, y + 78, "BREAK i j", "#ffffff", COLORS["red"], COLORS["red"], 116)
    chip(x + 260, y + 78, "exchange", "#ffffff", COLORS["amber"], COLORS["amber"], 105)
    for n, value in enumerate(
        [
            "Valence-bounded bond changes",
            "Elementary-step complexity limits",
            "Symmetry-reduced graph candidates",
            "Optional exhaustive enumeration",
        ]
    ):
        yy = y + 128 + n * 42
        circle(x + 36, yy, 8, COLORS["amber"], COLORS["amber"])
        text(x + 58, yy - 12, value, size=18)

    x, y, w, h, _ = panels["segsm"]
    text(x + 24, y + 19, "3. SE-GSM searches", size=23, bold=True)
    for offset, label in [(44, "cand_0001"), (198, "cand_0002"), (120, "cand_0003")]:
        px, py = x + offset, y + (92 if offset != 120 else 195)
        draw.arc([s(px), s(py), s(px + 134), s(py + 120)], 190, 350, fill=COLORS["purple"], width=s(4))
        for t in [0, 34, 68, 102, 134]:
            circle(px + t, py + 64 - abs(68 - t) / 4, 6, COLORS["purple"])
        text(px + 67, py + 82, label, size=17, fill=COLORS["muted"], anchor="ma")
    rect(x + 246, y + 196, 118, 62, "#ffffff", COLORS["purple"], radius=14)
    text(x + 305, y + 207, "E, F", size=22, fill=COLORS["purple"], bold=True, anchor="ma")
    text(x + 305, y + 233, "ReactIP", size=15, fill=COLORS["muted"], anchor="ma")

    x, y, w, h, _ = panels["ranking"]
    text(x + 24, y + 19, "4. Product ranking", size=23, bold=True)
    boltzmann_png(x + 24, y + 59)
    for idx, (label, de, pop, bar) in enumerate([("P1", "-12.4", "0.91", 188), ("P2", "-10.9", "0.07", 84), ("P3", "-8.8", "0.02", 36)]):
        yy = y + 116 + idx * 58
        rect(x + 24, yy, 294, 42, "#ffffff", "#cfe4d7", radius=10, width=1)
        text(x + 43, yy + 10, label, size=18, bold=True)
        text(x + 92, yy + 10, f"ΔE = {de}", size=17, fill=COLORS["muted"])
        bar_x, bar_w = x + 212, 48
        rect(bar_x, yy + 13, bar_w, 14, "#dbe7df", "#dbe7df", radius=7, width=1)
        rect(bar_x, yy + 13, int(bar * bar_w / 188), 14, COLORS["green"], COLORS["green"], radius=7, width=1)
        text(x + 306, yy + 10, pop, size=16, fill=COLORS["green"], anchor="ra")
    text(x + 24, y + 272, "Relative scores, not yields.", size=15, fill=COLORS["muted"])

    x, y, w, h, _ = panels["safeguards"]
    text(x + 24, y + 19, "Quality controls", size=23, bold=True)
    for idx, (value, c) in enumerate(
        [
            ("Path quality gate", COLORS["purple"]),
            ("Out-of-domain guards", COLORS["red"]),
            ("Duplicate product merge", COLORS["green"]),
            ("TS frequency check", COLORS["blue"]),
            ("Null-reaction exclusion", COLORS["amber"]),
        ]
    ):
        yy = y + 88 + idx * 57
        rect(x + 24, yy, 257, 42, COLORS["slate_soft"], "#d7dee8", radius=12, width=1)
        circle(x + 48, yy + 21, 8, c, c)
        text(x + 66, yy + 9, value, size=17)
    text_block(
        x + 24,
        y + 365,
        "Low-quality candidates are recorded, not ranked.",
        258,
        size=16,
        line_height=22,
    )

    x, y, w, h, _ = panels["loop"]
    text(x + 24, y + 19, "Recursive multi-step expansion", size=23, bold=True)
    text(x + 24, y + 56, "Top-k products seed next iterations.", size=18, fill=COLORS["muted"])
    nodes = [
        ("root", x + 90, y + 220, COLORS["blue"]),
        ("P1", x + 275, y + 155, COLORS["green"]),
        ("P2", x + 275, y + 285, COLORS["green"]),
        ("P1a", x + 485, y + 120, COLORS["purple"]),
        ("P1b", x + 485, y + 190, COLORS["purple"]),
        ("P2a", x + 485, y + 260, COLORS["purple"]),
        ("P2b", x + 485, y + 330, COLORS["purple"]),
        ("ranked", x + 670, y + 220, COLORS["green"]),
    ]
    pos = {name: (cx, cy) for name, cx, cy, _ in nodes}
    for a, b in [("root", "P1"), ("root", "P2"), ("P1", "P1a"), ("P1", "P1b"), ("P2", "P2a"), ("P2", "P2b"), ("P1a", "ranked"), ("P1b", "ranked"), ("P2a", "ranked"), ("P2b", "ranked")]:
        ax, ay = pos[a]
        bx, by = pos[b]
        line(ax + 30, ay, bx - 30, by, "#aeb8c5", 3)
    for name, cx, cy, c in nodes:
        circle(cx, cy, 30, "#ffffff", c, 3)
        text(cx, cy - 11, name, size=16, fill=c, bold=True, anchor="ma")
    chip(x + 23, y + 312, "sample-count N", COLORS["amber_soft"], COLORS["amber"], COLORS["amber"], 150)
    chip(x + 23, y + 356, "resample top-k", COLORS["green_soft"], COLORS["green"], COLORS["green"], 150)

    x, y, w, h, _ = panels["outputs"]
    text(x + 24, y + 19, "Outputs for analysis", size=23, bold=True)
    rect(x + 24, y + 72, 302, 58, COLORS["slate_soft"], "#d7dee8", radius=12, width=1)
    text(x + 48, y + 91, "candidate_search_summary.json", size=15, bold=True)
    for idx, (value, c) in enumerate(
        [
            ("ranked table", COLORS["green"]),
            ("population plot", COLORS["green"]),
            ("2D reaction network", COLORS["purple"]),
            ("pathway energy diagram", COLORS["blue"]),
        ]
    ):
        yy = y + 158 + idx * 58
        rect(x + 24, yy, 302, 42, "#ffffff", "#d7dee8", radius=10, width=1)
        circle(x + 48, yy + 21, 7, c, c)
        text(x + 66, yy + 9, value, size=17)
    text_block(
        80,
        1030,
        "Core data flow: reactant geometry -> candidate bond changes -> one SE-GSM run per candidate -> accepted product endpoints -> ranked products and pathway figures.",
        1600,
        size=19,
        line_height=26,
        fill=COLORS["ink"],
    )
    text(80, 1110, "Editable master: text and shapes are native SVG objects; generated by figures/reactip_figure1_workflow.py.", size=17, fill=COLORS["muted"])

    img.save(PNG_PATH)
    return True


def main() -> None:
    draw_svg()
    png_written = draw_png()
    print(f"Wrote {SVG_PATH}")
    if png_written:
        print(f"Wrote {PNG_PATH}")
    else:
        print("Pillow is unavailable; skipped PNG preview")


if __name__ == "__main__":
    main()
