"""
Setzt einen Mechanismus als ein zusammenhaengendes Reaktionsschema im
ChemDraw-Stil: Zustaende nebeneinander, dazwischen Reaktionspfeile mit
Reagenzien darueber und abgespaltenen Teilchen darunter, Zeilenumbruch bei
Ueberbreite (der umgebrochene Pfeil steht am Anfang der neuen Zeile).

Die einzelnen Zustaende kommen fertig gezeichnet aus :func:`core.draw.render`
und werden als verschachtelte SVGs eingesetzt -- ihre ACS-Proportionen bleiben
dadurch unangetastet.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

ARROW_LENGTH = 150.0
ARROW_PAD = 28.0          # Abstand Pfeil <-> Struktur
ROW_GAP = 40.0
LABEL_SIZE = 26.0         # px, passend zur ACS-Schrift bei DISPLAY_SCALE


@dataclass
class Panel:
    svg: str
    width: float
    height: float


@dataclass
class ReactionArrow:
    above: str = ""
    below: str = ""


def _panel(svg: str) -> Panel:
    svg = svg.strip()
    if svg.startswith("<?xml"):
        svg = svg[svg.find("?>") + 2:].strip()
    match = re.search(r"width='([\d.]+)px'\s+height='([\d.]+)px'", svg)
    if not match:
        match = re.search(r'width="([\d.]+)"\s+height="([\d.]+)"', svg)
    width, height = (float(match.group(1)), float(match.group(2))) if match else (200.0, 150.0)
    return Panel(svg, width, height)


def formula_markup(text: str) -> str:
    """'H2O' -> H<sub>2</sub>O, 'Br-' -> Br<sup>⊖</sup> -- als SVG-tspans."""
    out = []
    for token in re.findall(r"[A-Za-z()\[\]]+|\d+|[+-]$|[+-](?=\s|$)|\s+|.", text):
        if token.isdigit() and out and not out[-1].endswith(" "):
            out.append(f'<tspan baseline-shift="sub" font-size="70%">{token}</tspan>')
        elif token in ("+", "-") and out:
            sign = "+" if token == "+" else "−"
            out.append(f'<tspan baseline-shift="super" font-size="70%">{sign}</tspan>')
        else:
            out.append(html.escape(token))
    return "".join(out)


def _text_width(text: str) -> float:
    plain = re.sub(r"\d", "", text)
    return LABEL_SIZE * (0.62 * len(plain) + 0.45 * (len(text) - len(plain)))


def _arrow_width(arrow: ReactionArrow) -> float:
    return max(ARROW_LENGTH, _text_width(arrow.above) + 30, _text_width(arrow.below) + 30)


def compose(states: Sequence[str], arrows: Sequence[ReactionArrow], dark_mode: bool = True,
            max_width: float = 1300.0) -> str:
    """``states`` sind gezeichnete Zustaende, ``arrows[i]`` steht zwischen
    ``states[i]`` und ``states[i + 1]``."""
    panels = [_panel(s) for s in states]
    colour = "#EFF4F9" if dark_mode else "#0D1219"

    # Elemente in Zeilen verteilen: ("state", i) oder ("arrow", i)
    rows: List[List[Tuple[str, int, float]]] = [[]]
    width = 0.0
    for i, panel in enumerate(panels):
        items = []
        if i > 0:
            items.append(("arrow", i - 1, _arrow_width(arrows[i - 1]) + 2 * ARROW_PAD))
        items.append(("state", i, panel.width))
        needed = sum(w for _, _, w in items)
        if rows[-1] and width + needed > max_width:
            rows.append([])
            width = 0.0
        rows[-1].extend(items)
        width += needed

    parts: List[str] = []
    y = 0.0
    total_width = 0.0
    for row in rows:
        row_height = max((panels[i].height for kind, i, _ in row if kind == "state"), default=120.0)
        row_height = max(row_height, 2.6 * LABEL_SIZE + 40)
        mid = y + row_height / 2.0
        x = 0.0
        for kind, i, w in row:
            if kind == "state":
                panel = panels[i]
                top = mid - panel.height / 2.0
                svg = re.sub(r"<svg ", f"<svg x='{x:.1f}' y='{top:.1f}' ", panel.svg, count=1)
                parts.append(svg)
            else:
                arrow = arrows[i]
                x0, x1 = x + ARROW_PAD, x + w - ARROW_PAD
                head = 16.0
                parts.append(
                    f'<line x1="{x0:.1f}" y1="{mid:.1f}" x2="{x1 - head * 0.8:.1f}" y2="{mid:.1f}" '
                    f'stroke="{colour}" stroke-width="2.2" />'
                    f'<polygon points="{x1:.1f},{mid:.1f} {x1 - head:.1f},{mid - head * 0.38:.1f} '
                    f'{x1 - head:.1f},{mid + head * 0.38:.1f}" fill="{colour}" />')
                cx = (x0 + x1) / 2.0
                font = (f'font-family="Helvetica, Arial, sans-serif" font-size="{LABEL_SIZE:.0f}" '
                        f'fill="{colour}" text-anchor="middle"')
                if arrow.above:
                    parts.append(f'<text x="{cx:.1f}" y="{mid - 12:.1f}" {font}>'
                                 f'{formula_markup(arrow.above)}</text>')
                if arrow.below:
                    parts.append(f'<text x="{cx:.1f}" y="{mid + LABEL_SIZE + 6:.1f}" {font}>'
                                 f'{formula_markup(arrow.below)}</text>')
            x += w
        total_width = max(total_width, x)
        y += row_height + ROW_GAP

    height = y - ROW_GAP
    background = "none" if dark_mode else "#FFFFFF"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_width:.1f} {height:.1f}" '
            f'width="{total_width:.1f}" height="{height:.1f}">'
            f'<rect width="100%" height="100%" fill="{background}" />'
            + "\n".join(parts) + "</svg>")
