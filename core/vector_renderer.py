import math
from typing import Dict, List, Optional, Sequence, Tuple

Point = Tuple[float, float]


class VectorRenderer:
    """
    Rendert geparste CDXML-Daten direkt als SVG, ohne RDKit.

    Kalibrierung nach ACS-Vorbild:
    - Schrift Helvetica/Arial, 12 px
    - Bindungsstrichstaerke 1.8 px
    - Bindungslaenge auf TARGET_BOND_LENGTH normiert
    - Hell/Dunkel-Modus, automatisch berechnete Bounding-Box

    Zwei Dinge macht dieser Renderer bewusst selbst, statt sie den Eingabedaten
    zu ueberlassen:

    1. **Bindungen werden an beschrifteten Atomen gekuerzt.** Frueher lag ein
       deckender Rechteck-"Radiergummi" ueber dem Strich. Der war auf genau eine
       Hintergrundfarbe geeicht und wurde auf jedem Verlauf als dunkler Kasten
       sichtbar. Gekuerzte Striche funktionieren auf jedem Untergrund.

    2. **Die Kruemmung der Elektronenpfeile wird berechnet.** Liegt der
       Kontrollpunkt der Eingabedaten auf der Sehne, entartet der quadratische
       Bezier zur Geraden -- ein gerader Elektronenpfeil ist aber kein
       Elektronenpfeil. Der Renderer setzt dann einen eigenen Kontrollpunkt
       senkrecht zur Sehne und waehlt die Seite, auf der mehr Platz ist.
    """

    #: Zielbindungslaenge in px; alle Koordinaten werden darauf skaliert
    TARGET_BOND_LENGTH = 30.0
    BOND_WIDTH = 1.8
    FONT_SIZE = 12.0

    #: Abstand des Pfeils vom Start- bzw. Zielanker, damit die Spitze nicht
    #: auf der Atombeschriftung klebt
    ARROW_GAP_START = 5.0
    ARROW_GAP_END = 7.0
    #: Bauch der Kurve relativ zur Sehne, begrenzt auf sinnvolle Absolutwerte
    ARROW_SAGITTA_RATIO = 0.26
    ARROW_SAGITTA_MIN = 6.0
    ARROW_SAGITTA_MAX = 22.0
    #: Ab dieser relativen Abweichung gilt ein mitgelieferter Kontrollpunkt als
    #: bewusst gesetzt und wird uebernommen statt neu berechnet
    ARROW_HINT_THRESHOLD = 0.06

    ATOM_INFO = {
        1:  {"symbol": "H",  "dark_color": "#e2e8f0", "light_color": "#334155"},
        6:  {"symbol": "C",  "dark_color": "#f8fafc", "light_color": "#0f172a"},
        7:  {"symbol": "N",  "dark_color": "#38bdf8", "light_color": "#0369a1"},
        8:  {"symbol": "O",  "dark_color": "#f43f5e", "light_color": "#be123c"},
        9:  {"symbol": "F",  "dark_color": "#34d399", "light_color": "#047857"},
        15: {"symbol": "P",  "dark_color": "#fb923c", "light_color": "#c2410c"},
        16: {"symbol": "S",  "dark_color": "#fbbf24", "light_color": "#b45309"},
        17: {"symbol": "Cl", "dark_color": "#10b981", "light_color": "#047857"},
        35: {"symbol": "Br", "dark_color": "#f87171", "light_color": "#b91c1c"},
        53: {"symbol": "I",  "dark_color": "#c084fc", "light_color": "#6d28d9"},
    }

    _SUPERSCRIPT_DIGITS = {
        "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
        "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
    }
    _CHARGE_GLYPHS = "⁺⁻+-"
    _SUPERSCRIPT_CHARS = "⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹"

    # ------------------------------------------------------------------ Text

    @classmethod
    def _charge_suffix(cls, charge: int) -> str:
        if charge == 0:
            return ""
        sign = "⁺" if charge > 0 else "⁻"
        magnitude = abs(charge)
        if magnitude == 1:
            return sign
        return "".join(cls._SUPERSCRIPT_DIGITS[d] for d in str(magnitude)) + sign

    @classmethod
    def _atom_label(cls, atom: dict, symbol: str) -> str:
        """Beschriftung eines Atoms.

        Ein mitgeliefertes ``label`` gilt als vollstaendig. Frueher wurde die
        Ladung zusaetzlich angehaengt, wodurch ein label "H⁻" mit charge -1
        als "H⁻⁻" erschien.
        """
        label = atom.get("label")
        if label:
            if any(glyph in label for glyph in cls._CHARGE_GLYPHS):
                return label
            return label + cls._charge_suffix(int(atom.get("charge", 0)))
        return symbol + cls._charge_suffix(int(atom.get("charge", 0)))

    @classmethod
    def _text_half_extents(cls, label: str) -> Tuple[float, float]:
        """Grobe Halbmasse der Beschriftung in px (Helvetica bold, 12 px)."""
        width = 0.0
        for char in label:
            if char in cls._SUPERSCRIPT_CHARS:
                width += 4.2
            elif char.islower():
                width += 6.7
            else:
                width += 8.0
        return width / 2.0, cls.FONT_SIZE / 2.0

    # --------------------------------------------------------------- Geometry

    @staticmethod
    def _trim_to_box(start: Point, end: Point, half_w: float, half_h: float,
                     pad: float = 2.0) -> Point:
        """Kuerzt die Strecke start->end so, dass sie am Rand der Box um ``end``
        endet, statt bis in die Beschriftung zu laufen."""
        dx, dy = start[0] - end[0], start[1] - end[1]
        distance = math.hypot(dx, dy)
        if distance < 1e-9:
            return end
        ux, uy = dx / distance, dy / distance
        box_w, box_h = half_w + pad, half_h + pad
        candidates = []
        if abs(ux) > 1e-9:
            candidates.append(box_w / abs(ux))
        if abs(uy) > 1e-9:
            candidates.append(box_h / abs(uy))
        if not candidates:
            return end
        t = min(min(candidates), distance * 0.9)
        return end[0] + ux * t, end[1] + uy * t

    @staticmethod
    def _quadratic_point(p0: Point, control: Point, p1: Point, t: float) -> Point:
        inv = 1.0 - t
        x = inv * inv * p0[0] + 2 * inv * t * control[0] + t * t * p1[0]
        y = inv * inv * p0[1] + 2 * inv * t * control[1] + t * t * p1[1]
        return x, y

    @classmethod
    def _arc_clearance(cls, p0: Point, control: Point, p1: Point,
                       obstacles: Sequence[Point]) -> float:
        """Kleinster Abstand des Bogens zu einem Atomzentrum."""
        if not obstacles:
            return math.inf
        clearance = math.inf
        for t in (0.2, 0.35, 0.5, 0.65, 0.8):
            px, py = cls._quadratic_point(p0, control, p1, t)
            for ox, oy in obstacles:
                clearance = min(clearance, math.hypot(px - ox, py - oy))
        return clearance

    @classmethod
    def _arrow_path(cls, points: List[Point], obstacles: Sequence[Point]) -> Optional[str]:
        """Baut den Pfad eines gekruemmten Elektronenpfeils.

        Erster und letzter Punkt sind Start- und Zielanker. Ein mittlerer Punkt
        wird nur uebernommen, wenn er sichtbar neben der Sehne liegt; sonst
        entstuende eine gerade Linie.
        """
        start, end = points[0], points[-1]
        hint = points[1] if len(points) >= 3 else None

        dx, dy = end[0] - start[0], end[1] - start[1]
        chord = math.hypot(dx, dy)
        if chord < 1e-6:
            return None

        # Enden freistellen, damit die Spitze nicht in der Beschriftung sitzt
        ux, uy = dx / chord, dy / chord
        gap_start = min(cls.ARROW_GAP_START, chord * 0.25)
        gap_end = min(cls.ARROW_GAP_END, chord * 0.25)
        p0 = (start[0] + ux * gap_start, start[1] + uy * gap_start)
        p1 = (end[0] - ux * gap_end, end[1] - uy * gap_end)

        dx2, dy2 = p1[0] - p0[0], p1[1] - p0[1]
        chord2 = math.hypot(dx2, dy2)
        if chord2 < 1e-6:
            return None
        nx, ny = -dy2 / chord2, dx2 / chord2

        sagitta = min(max(chord2 * cls.ARROW_SAGITTA_RATIO, cls.ARROW_SAGITTA_MIN),
                      cls.ARROW_SAGITTA_MAX)
        sagitta = min(sagitta, chord2 * 0.6)

        side = None
        if hint is not None:
            # Vorzeichenbehafteter Abstand des Hinweispunkts zur Sehne
            cross = dx2 * (p0[1] - hint[1]) - (p0[0] - hint[0]) * dy2
            deviation = abs(cross) / chord2
            if deviation > chord2 * cls.ARROW_HINT_THRESHOLD:
                side = 1.0 if cross > 0 else -1.0
                sagitta = min(max(deviation, cls.ARROW_SAGITTA_MIN), cls.ARROW_SAGITTA_MAX)

        # Der Bauch einer quadratischen Bezierkurve ist die halbe Auslenkung
        # des Kontrollpunkts -- deshalb der Faktor 2.
        offset = sagitta * 2.0
        midpoint = ((p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0)

        if side is None:
            # Seite mit mehr Abstand zum Molekuelgeruest waehlen
            best_side, best_clearance = 1.0, -math.inf
            for candidate in (1.0, -1.0):
                control = (midpoint[0] + nx * candidate * offset,
                           midpoint[1] + ny * candidate * offset)
                clearance = cls._arc_clearance(p0, control, p1, obstacles)
                if clearance > best_clearance:
                    best_clearance, best_side = clearance, candidate
            side = best_side

        control = (midpoint[0] + nx * side * offset, midpoint[1] + ny * side * offset)
        return (f"M {p0[0]:.1f},{p0[1]:.1f} Q {control[0]:.1f},{control[1]:.1f} "
                f"{p1[0]:.1f},{p1[1]:.1f}")

    # ----------------------------------------------------------------- Render

    @classmethod
    def _scale_factor(cls, atoms: List[dict], bonds: List[dict]) -> float:
        """Skaliert die Eingabekoordinaten auf die Zielbindungslaenge. Nur so
        stimmt das Verhaeltnis von Bindungslaenge zu Schriftgroesse unabhaengig
        davon, in welchen Einheiten die CDXML-Quelle rechnet."""
        positions = {a["id"]: (a["x"], a["y"]) for a in atoms}
        lengths = []
        for bond in bonds:
            begin, end = positions.get(bond["begin"]), positions.get(bond["end"])
            if begin and end:
                length = math.dist(begin, end)
                if length > 1e-6:
                    lengths.append(length)
        if not lengths:
            return 1.0
        lengths.sort()
        median = lengths[len(lengths) // 2]
        factor = cls.TARGET_BOND_LENGTH / median
        # Groteske Skalierungen (kaputte Quelldaten) lieber unveraendert lassen
        if not 0.2 <= factor <= 5.0:
            return 1.0
        return factor

    @classmethod
    def render_to_svg(cls, cdxml_data: dict, dark_mode: bool = True) -> str:
        atoms = cdxml_data.get("atoms", [])
        bonds = cdxml_data.get("bonds", [])
        arrows = cdxml_data.get("arrows", [])

        if not atoms:
            bg = "transparent" if dark_mode else "#ffffff"
            return (f'<svg width="400" height="400" xmlns="http://www.w3.org/2000/svg" '
                    f'style="background: {bg};"></svg>')

        scale = cls._scale_factor(atoms, bonds)

        xs = [a["x"] * scale for a in atoms]
        ys = [a["y"] * scale for a in atoms]
        for arrow in arrows:
            for px, py in arrow.get("points", []):
                xs.append(px * scale)
                ys.append(py * scale)

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        width = max(max_x - min_x, 40.0)
        height = max(max_y - min_y, 40.0)

        padding = 40.0
        svg_width = width + padding * 2
        svg_height = height + padding * 2

        def to_svg(x: float, y: float) -> Point:
            # CDXML rechnet kartesisch (y nach oben), SVG in Bildschirm-
            # koordinaten (y nach unten) -- deshalb die Spiegelung.
            return (x * scale - min_x + padding, max_y - y * scale + padding)

        coords: Dict[str, Point] = {a["id"]: to_svg(a["x"], a["y"]) for a in atoms}

        stroke_color = "#f8fafc" if dark_mode else "#0f172a"
        bg_color = "transparent" if dark_mode else "#ffffff"

        # Beschriftungen vorab bestimmen: die Bindungen muessen davor enden
        labels: Dict[str, dict] = {}
        for atom in atoms:
            info = cls.ATOM_INFO.get(atom["element"],
                                     {"symbol": "?", "dark_color": "#ffffff",
                                      "light_color": "#000000"})
            symbol = info["symbol"]
            charge = int(atom.get("charge", 0))
            # Kohlenstoff bleibt im Skelettformelstil unbeschriftet
            if symbol == "C" and charge == 0 and not atom.get("label"):
                continue
            text = cls._atom_label(atom, symbol)
            half_w, half_h = cls._text_half_extents(text)
            labels[atom["id"]] = {
                "text": text,
                "half_w": half_w,
                "half_h": half_h,
                "color": info["dark_color"] if dark_mode else info["light_color"],
            }

        svg_elements: List[str] = []

        # --- Bindungen -----------------------------------------------------
        for bond in bonds:
            begin_id, end_id = bond["begin"], bond["end"]
            if begin_id not in coords or end_id not in coords:
                continue

            p1, p2 = coords[begin_id], coords[end_id]
            # An beschrifteten Enden kuerzen statt zu ueberdecken
            if end_id in labels:
                info = labels[end_id]
                p2 = cls._trim_to_box(p1, p2, info["half_w"], info["half_h"])
            if begin_id in labels:
                info = labels[begin_id]
                p1 = cls._trim_to_box(p2, p1, info["half_w"], info["half_h"])

            x1, y1 = p1
            x2, y2 = p2
            dx, dy = x2 - x1, y2 - y1
            distance = math.hypot(dx, dy)
            if distance < 1e-6:
                continue
            ux, uy = dx / distance, dy / distance
            px, py = -uy, ux

            display = bond.get("display", "")
            order = float(bond.get("order", 1.0))

            if display == "WedgeBegin":
                points_str = (f"{x1:.1f},{y1:.1f} "
                              f"{x2 + px * 3.0:.1f},{y2 + py * 3.0:.1f} "
                              f"{x2 - px * 3.0:.1f},{y2 - py * 3.0:.1f}")
                svg_elements.append(f'<polygon points="{points_str}" fill="{stroke_color}" />')

            elif display == "HashBegin":
                num_hashes = 8
                for i in range(num_hashes):
                    t = i / (num_hashes - 1)
                    hx, hy = x1 + t * dx, y1 + t * dy
                    half = t * 3.0
                    svg_elements.append(
                        f'<line x1="{hx + px * half:.1f}" y1="{hy + py * half:.1f}" '
                        f'x2="{hx - px * half:.1f}" y2="{hy - py * half:.1f}" '
                        f'stroke="{stroke_color}" stroke-width="1.2" />')

            elif order == 2.0:
                offset = 3.2
                for sign in (1.0, -1.0):
                    svg_elements.append(
                        f'<line x1="{x1 + px * offset * sign:.1f}" y1="{y1 + py * offset * sign:.1f}" '
                        f'x2="{x2 + px * offset * sign:.1f}" y2="{y2 + py * offset * sign:.1f}" '
                        f'stroke="{stroke_color}" stroke-width="{cls.BOND_WIDTH}" stroke-linecap="round" />')

            elif order == 3.0:
                offset = 4.0
                for shift in (offset, 0.0, -offset):
                    svg_elements.append(
                        f'<line x1="{x1 + px * shift:.1f}" y1="{y1 + py * shift:.1f}" '
                        f'x2="{x2 + px * shift:.1f}" y2="{y2 + py * shift:.1f}" '
                        f'stroke="{stroke_color}" stroke-width="{cls.BOND_WIDTH}" stroke-linecap="round" />')

            else:
                svg_elements.append(
                    f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                    f'stroke="{stroke_color}" stroke-width="{cls.BOND_WIDTH}" stroke-linecap="round" />')

        # --- Beschriftungen -------------------------------------------------
        # Kein deckendes Rechteck mehr: die Bindungen enden bereits davor.
        for atom_id, info in labels.items():
            x, y = coords[atom_id]
            svg_elements.append(
                f'<text x="{x:.1f}" y="{y:.1f}" dominant-baseline="central" '
                f'text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
                f'font-size="{cls.FONT_SIZE:.0f}" font-weight="bold" '
                f'fill="{info["color"]}">{info["text"]}</text>')

        # --- Elektronenpfeile ------------------------------------------------
        obstacles = list(coords.values())
        used_markers = set()
        arrow_elements: List[str] = []

        for arrow in arrows:
            raw_points = arrow.get("points", [])
            if len(raw_points) < 2:
                continue
            mapped = [to_svg(px, py) for px, py in raw_points]
            path_d = cls._arrow_path(mapped, obstacles)
            if path_d is None:
                continue
            color = arrow.get("color", "#ef4444")
            marker_id = "vec-head-" + color.lstrip("#")
            used_markers.add((marker_id, color))
            arrow_elements.append(
                f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="2.0" '
                f'stroke-linecap="round" marker-end="url(#{marker_id})" />')

        svg_elements.extend(arrow_elements)

        markers = "\n    ".join(
            f'<marker id="{marker_id}" markerUnits="userSpaceOnUse" markerWidth="9" '
            f'markerHeight="6" refX="8" refY="3" orient="auto">'
            f'<polygon points="0 0, 9 3, 0 6" fill="{color}" /></marker>'
            for marker_id, color in sorted(used_markers)
        )
        markers_def = f"<defs>\n    {markers}\n  </defs>" if markers else ""

        svg_content = "\n  ".join(svg_elements)
        return (
            f'<svg width="{svg_width:.1f}" height="{svg_height:.1f}" '
            f'viewBox="0 0 {svg_width:.1f} {svg_height:.1f}" '
            f'xmlns="http://www.w3.org/2000/svg" style="background: {bg_color};">\n'
            f"  {markers_def}\n"
            f"  {svg_content}\n"
            f"</svg>"
        )
