"""
Zeichnet Molekuelzustaende im ACS-Stil und legt die Elektronenpfeile darueber.

Die Struktur zeichnet RDKit im ACS-1996-Modus. Der setzt Bindungslaenge,
Schriftgroesse, Strichstaerken und Abstaende auf die Werte des
ACS-Publikationsstandards -- also genau die Proportionen, die ChemDraw
ausgibt. Das ist der Grund, warum hier nicht mehr selbst gestrichelt und
positioniert wird.

Die gekruemmten Elektronenpfeile kann RDKit nicht zeichnen. Sie werden als
SVG-Overlay ergaenzt, verankert an den echten Zeichenkoordinaten der Atome
(``GetDrawCoords``), damit Struktur und Pfeil nicht auseinanderlaufen koennen.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from rdkit import Chem, rdBase
from rdkit.Chem import rdAbbreviations, rdMolTransforms
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point3D

from core.depict import layout, mean_bond_length
from core.electron_flow import UID_PROP, Arrow

Point = Tuple[float, float]

#: Vergroesserung der ACS-Zeichnung fuer die Bildschirmdarstellung. Rein
#: vektoriell ueber width/height bei unveraenderter viewBox -- die
#: ACS-Proportionen bleiben damit exakt erhalten.
DISPLAY_SCALE = 2.6

#: Abstand zwischen nebeneinandergestellten Spezies, in Bindungslaengen
#: (Platz fuer das "+" dazwischen)
FRAGMENT_GAP = 3.0

#: Eingekreiste Formalladungen wie in ChemDraw (Radius in Bindungslaengen)
CHARGE_RADIUS = 0.21
#: Gruppen, die als Abkuerzung gezeichnet werden, solange keines ihrer Atome
#: an einem Pfeil beteiligt ist
ABBREVIATIONS = rdAbbreviations.ParseAbbreviations(
    "Ph *c1ccccc1\n"
    "MgBr *[Mg]Br\n"
    "MgCl *[Mg]Cl\n"
    "MgI *[Mg]I\n"
    "Ts *S(=O)(=O)c1ccc(C)cc1\n"
    "Boc *C(=O)OC(C)(C)C\n"
    "TMS *[Si](C)(C)C\n"
    "OTs *OS(=O)(=O)c1ccc(C)cc1\n")

#: Faktor auf die ACS-Schriftgroesse. 1.0 ist die Norm (10 pt auf 0.2 in
#: Bindungslaenge); kleinere Werte machen mehrbuchstabige Gruppen wie "NH2"
#: kompakter, weichen dafuer vom Standard ab.
LABEL_SCALE = 1.0

# Saemtliche Pfeilmasse sind Vielfache der gezeichneten Bindungslaenge, nicht
# absolute Pixel. Der ACS-Modus zeichnet mit rund 14 px Bindungslaenge -- feste
# Pixelwerte, die fuer 30-44 px gedacht waren, ergaben dort riesige Schlaufen.
ARROW_GAP_START = 0.30      # vom Elektronenpaar weg
ARROW_GAP_END = 0.34        # vor dem Zielatom
ARROW_SAGITTA_RATIO = 0.30  # Bauch relativ zur Sehne
ARROW_SAGITTA_MIN = 0.28    # in Bindungslaengen
ARROW_SAGITTA_MAX = 1.00
#: Mindestabstand des Bogens zur Struktur, in Bindungslaengen. Wird er
#: unterschritten, wird der Bauch schrittweise vergroessert, bis der Pfeil frei
#: liegt -- nur die Seite zu waehlen genuegt nicht, wenn beide belegt sind.
ARROW_CLEARANCE = 0.30
ARROW_BULGE_STEPS = (0.7, 1.0, 1.4, 1.9, 2.5, 3.2, 4.2)
ARROW_WIDTH = 0.055
ARROW_HEAD_LENGTH = 0.42
#: Abstand des Pfeilansatzes vom Rand der Beschriftung (in Bindungslaengen).
#: Gemessen wird ab dem Label, nicht ab dem Atomzentrum -- sonst setzt der
#: Pfeil einer NH2-Gruppe irgendwo im "H2" an statt sichtbar am Stickstoff.
LABEL_CLEARANCE = 0.20
#: Seitlicher Versatz des Ansatzpunktes bei Bindungsbruch-Pfeilen, in
#: Bindungslaengen. Genau auf der Bindungsmitte zu beginnen laesst den Pfeil
#: auf dem Bindungsstrich liegen; ChemDraw setzt ihn daneben an.
BOND_ANCHOR_OFFSET = 0.26
#: Zeichenbreite je Glyphe als Vielfaches der Schriftgroesse (Helvetica)
_GLYPH_WIDTH = {"upper": 0.72, "lower": 0.56, "digit": 0.56, "super": 0.42}

#: Freie Elektronenpaare
LONE_PAIR_RADIUS = 0.055    # Punktradius in Bindungslaengen
LONE_PAIR_SPREAD = 0.11     # Abstand der beiden Punkte eines Paares
LONE_PAIR_OFFSET = 0.17     # Abstand des Paares vom Label-Rand
#: Elemente, an denen freie Paare gezeichnet werden
LONE_PAIR_ELEMENTS = {"N", "O", "P", "S", "F", "Cl", "Br", "I"}

#: Monochrom, wie ChemDraw es standardmaessig ausgibt: alle Elemente in einer
#: Farbe. Elementfarben sind eine Bildschirmkonvention, kein ACS-Merkmal.
DARK_FOREGROUND = (0.94, 0.96, 0.98)
LIGHT_FOREGROUND = (0.05, 0.07, 0.10)


# ------------------------------------------------------------------ Aufbau

def combine_species(species: Sequence[Chem.Mol],
                    reference: Optional[Chem.Mol] = None) -> Chem.Mol:
    """Legt mehrere Spezies nebeneinander in ein gemeinsames Layout."""
    laid_out = [layout(mol, reference=reference) for mol in species]
    if not laid_out:
        return Chem.Mol()

    unit = max((mean_bond_length(m) for m in laid_out if m.GetNumBonds()), default=1.0)
    gap = unit * FRAGMENT_GAP

    combined = None
    cursor = 0.0
    for mol in laid_out:
        conf = mol.GetConformer()
        xs = [conf.GetAtomPosition(i).x for i in range(mol.GetNumAtoms())]
        ys = [conf.GetAtomPosition(i).y for i in range(mol.GetNumAtoms())]
        # Nach links buendig, vertikal zentriert
        shift_x = cursor - min(xs)
        shift_y = -(min(ys) + max(ys)) / 2.0
        for i in range(mol.GetNumAtoms()):
            position = conf.GetAtomPosition(i)
            conf.SetAtomPosition(i, Point3D(position.x + shift_x,
                                            position.y + shift_y, 0.0))
        cursor += (max(xs) - min(xs)) + gap
        combined = mol if combined is None else Chem.CombineMols(combined, mol)

    return combined


def _label_text(atom) -> str:
    """Naeherung der Beschriftung, die RDKit fuer dieses Atom zeichnet."""
    if atom.HasProp("_displayLabel"):
        return re.sub(r"<[^>]+>", "", atom.GetProp("_displayLabel"))
    symbol = atom.GetSymbol()
    if symbol == "C" and atom.GetFormalCharge() == 0 and atom.GetDegree() > 0:
        return ""
    text = symbol
    hydrogens = atom.GetTotalNumHs()
    if hydrogens == 1:
        text += "H"
    elif hydrogens > 1:
        text += f"H{hydrogens}"
    charge = atom.GetFormalCharge()
    if charge:
        text += ("+" if charge > 0 else "-") * min(abs(charge), 2)
    return text


def _label_half_extents(text: str, font_size: float) -> Tuple[float, float]:
    """Halbe Breite und Hoehe der Beschriftung in Zeicheneinheiten."""
    if not text:
        return 0.0, 0.0
    width = 0.0
    for char in text:
        if char in "+-":
            width += _GLYPH_WIDTH["super"]
        elif char.isdigit():
            width += _GLYPH_WIDTH["digit"]
        elif char.islower():
            width += _GLYPH_WIDTH["lower"]
        else:
            width += _GLYPH_WIDTH["upper"]
    return width * font_size / 2.0, font_size * 0.55


def _exit_label(center: Point, direction: Point, half_w: float, half_h: float,
                pad: float) -> Point:
    """Punkt auf dem Rand der Label-Box in Richtung ``direction``, plus ``pad``."""
    ux, uy = direction
    norm = math.hypot(ux, uy)
    if norm < 1e-9:
        return center
    ux, uy = ux / norm, uy / norm
    box_w, box_h = half_w + pad, half_h + pad
    candidates = []
    if abs(ux) > 1e-9:
        candidates.append(box_w / abs(ux))
    if abs(uy) > 1e-9:
        candidates.append(box_h / abs(uy))
    distance = min(candidates) if candidates else pad
    return (center[0] + ux * distance, center[1] + uy * distance)


def _uid_index(mol: Chem.Mol) -> Dict[int, int]:
    return {
        atom.GetIntProp(UID_PROP): atom.GetIdx()
        for atom in mol.GetAtoms() if atom.HasProp(UID_PROP)
    }


# ----------------------------------------------------------------- Pfeile

def _anchor_point(anchor, uid_to_idx, coords_of) -> Optional[Point]:
    points = [coords_of(uid_to_idx[uid]) for uid in anchor.uids if uid in uid_to_idx]
    if len(points) != len(anchor.uids):
        return None
    return (sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points))


def _open_direction(mol: Chem.Mol, idx: int, coords_of,
                    toward: Optional[Point] = None) -> Point:
    """Freie Richtung neben einem Atom, weg von seinen Bindungspartnern."""
    own = coords_of(idx)
    neighbours = [coords_of(n.GetIdx())
                  for n in mol.GetAtomWithIdx(idx).GetNeighbors()]

    dx = dy = 0.0
    if neighbours:
        dx = sum(own[0] - n[0] for n in neighbours)
        dy = sum(own[1] - n[1] for n in neighbours)
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        dx, dy, norm = 0.0, -1.0, 1.0
    ux, uy = dx / norm, dy / norm

    if toward is not None:
        tx, ty = toward[0] - own[0], toward[1] - own[1]
        tnorm = math.hypot(tx, ty)
        if tnorm > 1e-6:
            tx, ty = tx / tnorm, ty / tnorm
            if ux * tx + uy * ty < 0.0:
                # Abgewandte Seite zeigt vom Ziel weg: zur Zielseite kippen
                ux, uy = tx, ty
    return (ux, uy)


def _anchor_beside_label(mol: Chem.Mol, idx: int, coords_of, font_size: float,
                         unit: float, toward: Optional[Point] = None) -> Point:
    """Ansatzpunkt eines Pfeils direkt neben der Beschriftung des Atoms.

    Gemessen wird ab dem Rand der Label-Box, nicht ab dem Atomzentrum. Sonst
    beginnt der Pfeil einer NH2-Gruppe mitten in der Beschriftung und es ist
    nicht erkennbar, dass er vom Stickstoff ausgeht.
    """
    own = coords_of(idx)
    direction = _open_direction(mol, idx, coords_of, toward=toward)
    half_w, half_h = _label_half_extents(_label_text(mol.GetAtomWithIdx(idx)),
                                         font_size)
    return _exit_label(own, direction, half_w, half_h, LABEL_CLEARANCE * unit)


def _lone_pair_count(atom) -> int:
    """Zahl der freien Elektronenpaare aus Valenzelektronen minus Bindungen."""
    table = Chem.GetPeriodicTable()
    try:
        outer = table.GetNOuterElecs(atom.GetAtomicNum())
    except Exception:
        return 0
    bonds = sum(b.GetBondTypeAsDouble() for b in atom.GetBonds())
    used = bonds + atom.GetTotalNumHs()
    free = outer - atom.GetFormalCharge() - used
    return max(0, int(free // 2))


def _lone_pair_positions(mol: Chem.Mol, coords_of, font_size: float,
                         unit: float) -> Dict[int, List[Point]]:
    """Positionen der freien Elektronenpaare je Atom.

    Dieselbe Berechnung versorgt die gezeichneten Punkte und den Pfeilansatz --
    nur so geht ein Pfeil garantiert von dem Paar aus, das man sieht.

    Die Richtung, in der RDKit die impliziten Wasserstoffe schreibt, gilt als
    belegt. Sonst landet das Paar einer NH2-Gruppe mitten im "H2", weil die
    H genau auf der bindungsabgewandten Seite stehen -- also dort, wo ohne
    diese Sperre auch das Elektronenpaar hinwandern wuerde.
    """
    offset = LONE_PAIR_OFFSET * unit
    positions: Dict[int, List[Point]] = {}

    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in LONE_PAIR_ELEMENTS and atom.GetFormalCharge() >= 0:
            continue
        count = _lone_pair_count(atom)
        if not count:
            continue

        idx = atom.GetIdx()
        centre = coords_of(idx)
        half_w, half_h = _label_half_extents(_label_text(atom), font_size)

        blocked = []
        for neighbour in atom.GetNeighbors():
            nx, ny = coords_of(neighbour.GetIdx())
            blocked.append(math.atan2(ny - centre[1], nx - centre[0]))
        if atom.GetTotalNumHs():
            hx, hy = _open_direction(mol, idx, coords_of)
            blocked.append(math.atan2(hy, hx))

        chosen: List[float] = []
        for _ in range(count):
            best_angle, best_score = None, -math.inf
            for step in range(36):
                angle = step * math.pi / 18.0
                score = min((abs(_angle_gap(angle, b)) for b in blocked),
                            default=math.pi)
                for taken in chosen:
                    score = min(score, abs(_angle_gap(angle, taken)) * 0.8)
                if score > best_score:
                    best_score, best_angle = score, angle
            if best_angle is None:
                break
            chosen.append(best_angle)
            blocked.append(best_angle)

        positions[idx] = [
            _exit_label(centre, (math.cos(a), math.sin(a)), half_w, half_h, offset)
            for a in chosen
        ]
    return positions


def _lone_pair_marks(mol: Chem.Mol, positions: Dict[int, List[Point]],
                     coords_of, unit: float, colour: str) -> str:
    """Zeichnet die Elektronenpaare als Punktpaare, quer zur Auswaertsrichtung."""
    radius = LONE_PAIR_RADIUS * unit
    spread = LONE_PAIR_SPREAD * unit
    dots: List[str] = []
    for idx, points in positions.items():
        centre = coords_of(idx)
        for px, py in points:
            dx, dy = px - centre[0], py - centre[1]
            norm = math.hypot(dx, dy) or 1.0
            ox, oy = -dy / norm, dx / norm
            for sign in (1.0, -1.0):
                dots.append(
                    f'<circle cx="{px + ox * spread * sign / 2:.2f}" '
                    f'cy="{py + oy * spread * sign / 2:.2f}" '
                    f'r="{radius:.2f}" fill="{colour}" />')
    return "\n".join(dots)


def _angle_gap(a: float, b: float) -> float:
    """Kleinste Winkeldifferenz zwischen zwei Richtungen."""
    diff = (a - b) % (2 * math.pi)
    return diff - 2 * math.pi if diff > math.pi else diff


def _quadratic_point(p0: Point, control: Point, p1: Point, t: float) -> Point:
    inv = 1.0 - t
    return (inv * inv * p0[0] + 2 * inv * t * control[0] + t * t * p1[0],
            inv * inv * p0[1] + 2 * inv * t * control[1] + t * t * p1[1])


def _clearance(p0: Point, control: Point, p1: Point,
               obstacles: Sequence[Tuple[float, float, float]]) -> float:
    """Kleinster Abstand des Bogens zu den Hindernissen ``(x, y, radius)``.

    Haengt der Pfeil an einem Hindernis, wird nicht das Hindernis
    uebersprungen, sondern nur der Bogenabschnitt an seinen Enden. Ein
    Angriffspfeil endet am Rand einer Beschriftung -- schloesse man diese
    ganz aus, duerfte der Bogen mitten durch sie hindurchlaufen.
    """
    samples = [step / 24.0 for step in range(1, 24)]
    worst = math.inf
    for ox, oy, radius in obstacles:
        slack = radius + 0.35
        anchored = (math.dist((ox, oy), p0) <= slack
                    or math.dist((ox, oy), p1) <= slack)
        low, high = (0.30, 0.70) if anchored else (0.0, 1.0)
        for t in samples:
            if not low <= t <= high:
                continue
            px, py = _quadratic_point(p0, control, p1, t)
            worst = min(worst, math.hypot(px - ox, py - oy) - radius)
    return worst


def _structure_obstacles(mol: Chem.Mol, coords_of, font_size: float,
                         ignore: Sequence[int] = ()
                         ) -> List[Tuple[float, float, float]]:
    """Hindernisse fuer die Pfeilfuehrung als ``(x, y, radius)``.

    Beschriftete Atome bekommen den Radius ihrer Label-Box. Ein "Cl" oder
    "NH2" belegt deutlich mehr Flaeche als sein Mittelpunkt -- genau dort
    schnitten die Pfeile vorher hindurch. Zusaetzlich werden Stuetzpunkte auf
    den Bindungen gesetzt, weil ein Bogen eine Bindung kreuzen kann, ohne
    einem Atom nahe zu kommen.
    """
    skip = set(ignore)
    obstacles: List[Tuple[float, float, float]] = []
    for index in range(mol.GetNumAtoms()):
        if index in skip:
            continue
        x, y = coords_of(index)
        text = _label_text(mol.GetAtomWithIdx(index))
        if text:
            half_w, half_h = _label_half_extents(text, font_size)
            obstacles.append((x, y, math.hypot(half_w, half_h)))
        else:
            obstacles.append((x, y, 0.0))
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if begin in skip or end in skip:
            continue
        a, b = coords_of(begin), coords_of(end)
        for fraction in (0.25, 0.5, 0.75):
            obstacles.append((a[0] + (b[0] - a[0]) * fraction,
                              a[1] + (b[1] - a[1]) * fraction, 0.0))
    return obstacles


def _arrow_path(start: Point, end: Point, obstacles, unit: float,
                trim_start: bool = True) -> Optional[Tuple[str, float]]:
    """``unit`` ist die gezeichnete Bindungslaenge; alle Masse skalieren damit."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    chord = math.hypot(dx, dy)
    if chord < 1e-6:
        return None
    ux, uy = dx / chord, dy / chord

    # Sitzt der Start bereits auf einem gezeichneten Elektronenpaar, darf er
    # nicht weggekuerzt werden -- der Pfeil soll sichtbar dort beginnen.
    gap_start = 0.0 if not trim_start else min(ARROW_GAP_START * unit, chord * 0.18)
    gap_end = min(ARROW_GAP_END * unit, chord * 0.18)
    p0 = (start[0] + ux * gap_start, start[1] + uy * gap_start)
    p1 = (end[0] - ux * gap_end, end[1] - uy * gap_end)

    dx2, dy2 = p1[0] - p0[0], p1[1] - p0[1]
    chord2 = math.hypot(dx2, dy2)
    if chord2 < 1e-6:
        return None
    nx, ny = -dy2 / chord2, dx2 / chord2

    base = min(max(chord2 * ARROW_SAGITTA_RATIO, ARROW_SAGITTA_MIN * unit),
               ARROW_SAGITTA_MAX * unit)
    base = min(base, chord2 * 0.6)
    mid = ((p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0)
    required = ARROW_CLEARANCE * unit

    # Erst Seite und Bauch suchen, bei denen der Bogen frei liegt. Erst wenn
    # keine Kombination das schafft, die mit dem groessten Abstand nehmen.
    best_control = None
    best_clear = -math.inf
    for factor in ARROW_BULGE_STEPS:
        # Bauch einer quadr. Bezierkurve = halbe Auslenkung des Kontrollpunkts
        offset = base * factor * 2.0
        for side in (1.0, -1.0):
            control = (mid[0] + nx * side * offset, mid[1] + ny * side * offset)
            value = _clearance(p0, control, p1, obstacles)
            if value > best_clear:
                best_clear, best_control = value, control
        if best_clear >= required:
            break

    control = best_control if best_control else mid
    path = (f"M {p0[0]:.2f},{p0[1]:.2f} Q {control[0]:.2f},{control[1]:.2f} "
            f"{p1[0]:.2f},{p1[1]:.2f}")
    return path, best_clear


# ---------------------------------------------------------------- Rendern

def abbreviate(mol: Chem.Mol, protected: Sequence[int] = ()) -> Chem.Mol:
    """Fasst Standardgruppen (Ph, MgBr, ...) zusammen, wenn keines ihrer Atome
    an einem Pfeil beteiligt ist."""
    protected = set(protected)
    with rdBase.BlockLogs():
        try:
            condensed = rdAbbreviations.CondenseMolAbbreviations(
                Chem.Mol(mol), ABBREVIATIONS, maxCoverage=0.95)
        except Exception:
            return mol
    before = {a.GetIntProp(UID_PROP) for a in mol.GetAtoms() if a.HasProp(UID_PROP)}
    after = {a.GetIntProp(UID_PROP) for a in condensed.GetAtoms() if a.HasProp(UID_PROP)}
    if (before - after) & protected:
        return mol
    # Auch das Ankeratom, das die Abkuerzung traegt, darf nicht reagieren
    # (z.B. die wandernde Arylgruppe der Beckmann-Umlagerung)
    for atom in condensed.GetAtoms():
        if atom.HasProp("_displayLabel") and atom.HasProp(UID_PROP) \
                and atom.GetIntProp(UID_PROP) in protected:
            return mol
    return condensed


def _charge_labels(mol: Chem.Mol) -> Dict[int, int]:
    """Beschriftung geladener Atome ohne Ladungszeichen -- die Ladung wird als
    eingekreistes Symbol separat gesetzt. Kohlenstoff mit Bindungspartnern
    bleibt eine unbeschriftete Ecke (wie in ChemDraw)."""
    charged: Dict[int, int] = {}
    for atom in mol.GetAtoms():
        charge = atom.GetFormalCharge()
        if not charge or atom.HasProp("_displayLabel"):
            continue
        charged[atom.GetIdx()] = charge
        symbol = atom.GetSymbol()
        hs = atom.GetTotalNumHs()
        if symbol == "C" and atom.GetDegree() > 0:
            atom.SetProp("_displayLabel", "")
            atom.SetProp("_displayLabelW", "")
            continue
        h = "" if not hs else "H" if hs == 1 else f"H<sub>{hs}</sub>"
        atom.SetProp("_displayLabel", symbol + h)
        atom.SetProp("_displayLabelW", h + symbol)
    return charged


def _charge_marks(mol: Chem.Mol, charged: Dict[int, int], coords_of, font_size: float,
                  unit: float, colour: str, lone_pairs: Dict[int, List[Point]]) -> str:
    radius = CHARGE_RADIUS * unit
    marks: List[str] = []
    for idx, charge in charged.items():
        atom = mol.GetAtomWithIdx(idx)
        centre = coords_of(idx)
        text = _label_text(atom)
        half_w, half_h = _label_half_extents(text, font_size) if text else (0.0, 0.0)
        if text and len(text) > len(atom.GetSymbol()) and atom.GetDegree():
            # RDKit schreibt "H3Al" nach links, wenn die Bindungen rechts liegen:
            # die Beschriftung ist dann nicht um das Atom zentriert
            sym_w, _ = _label_half_extents(atom.GetSymbol(), font_size)
            mean_dx = sum(coords_of(n.GetIdx())[0] - centre[0]
                          for n in atom.GetNeighbors()) / atom.GetDegree()
            shift = (half_w - sym_w) * (-1.0 if mean_dx > 0 else 1.0)
            centre = (centre[0] + shift, centre[1])
        blocked = []
        for neighbour in atom.GetNeighbors():
            nx, ny = coords_of(neighbour.GetIdx())
            blocked.append(math.atan2(ny - centre[1], nx - centre[0]))
        for px, py in lone_pairs.get(idx, ()):
            blocked.append(math.atan2(py - centre[1], px - centre[0]))
        best, best_score = -math.pi / 4, -math.inf
        for step in range(16):
            angle = step * math.pi / 8.0
            score = min((abs(_angle_gap(angle, b)) for b in blocked), default=math.pi)
            # ChemDraw setzt Ladungen bevorzugt rechts oben
            score -= 0.15 * abs(_angle_gap(angle, -math.pi / 4))
            if score > best_score:
                best, best_score = angle, score
        direction = (math.cos(best), math.sin(best))
        if text:
            edge = _exit_label(centre, direction, half_w, half_h, radius * 0.6)
        else:
            edge = (centre[0] + direction[0] * radius * 1.2,
                    centre[1] + direction[1] * radius * 1.2)
        cx, cy = edge[0] + direction[0] * radius, edge[1] + direction[1] * radius
        stroke = ARROW_WIDTH * unit * 0.8
        arm = radius * 0.58
        sign = (f'<line x1="{cx - arm:.2f}" y1="{cy:.2f}" x2="{cx + arm:.2f}" y2="{cy:.2f}" '
                f'stroke="{colour}" stroke-width="{stroke:.2f}" />')
        if charge > 0:
            sign += (f'<line x1="{cx:.2f}" y1="{cy - arm:.2f}" x2="{cx:.2f}" '
                     f'y2="{cy + arm:.2f}" stroke="{colour}" stroke-width="{stroke:.2f}" />')
        marks.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{radius:.2f}" fill="none" '
                     f'stroke="{colour}" stroke-width="{stroke:.2f}" />' + sign)
    return "\n".join(marks)


def _plus_signs(mol: Chem.Mol, coords_of, font_size: float, unit: float,
                colour: str) -> str:
    """Setzt "+" zwischen nebeneinanderstehende Spezies."""
    with rdBase.BlockLogs():
        fragments = Chem.GetMolFrags(mol)
    if len(fragments) < 2:
        return ""
    boxes = []
    for frag in fragments:
        xs0, xs1, ys = [], [], []
        for idx in frag:
            x, y = coords_of(idx)
            half_w, _ = _label_half_extents(_label_text(mol.GetAtomWithIdx(idx)), font_size)
            xs0.append(x - half_w)
            xs1.append(x + half_w)
            ys.append(y)
        boxes.append((min(xs0), max(xs1), sum(ys) / len(ys)))
    boxes.sort()
    size = font_size * 1.25
    signs = []
    for (l0, r0, y0), (l1, r1, y1) in zip(boxes, boxes[1:]):
        if l1 - r0 < size:
            continue
        x = (r0 + l1) / 2.0
        y = (y0 + y1) / 2.0
        arm = size * 0.32
        stroke = ARROW_WIDTH * unit * 0.9
        signs.append(f'<line x1="{x - arm:.2f}" y1="{y:.2f}" x2="{x + arm:.2f}" y2="{y:.2f}" '
                     f'stroke="{colour}" stroke-width="{stroke:.2f}" />'
                     f'<line x1="{x:.2f}" y1="{y - arm:.2f}" x2="{x:.2f}" y2="{y + arm:.2f}" '
                     f'stroke="{colour}" stroke-width="{stroke:.2f}" />')
    return "\n".join(signs)


def render(species: Sequence[Chem.Mol], arrows: Sequence[Arrow] = (),
           dark_mode: bool = True, reference: Optional[Chem.Mol] = None,
           scale: float = DISPLAY_SCALE, show_lone_pairs: bool = True,
           label_scale: float = LABEL_SCALE, circled_charges: bool = True,
           plus_signs: bool = True, abbreviations: bool = True) -> Tuple[str, Chem.Mol]:
    """Liefert das SVG des Zustands und das verwendete Layout.

    Das Layout wird zurueckgegeben, damit der naechste Schritt sich daran
    ausrichten kann.
    """
    if abbreviations:
        protected = {uid for arrow in arrows
                     for uid in arrow.source.uids + arrow.target.uids}
        species = [abbreviate(m, protected) for m in species]
    combined = combine_species(species, reference=reference)
    if combined is None or not combined.GetNumAtoms():
        return ('<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"></svg>',
                Chem.Mol())

    with rdBase.BlockLogs():
        drawable = rdMolDraw2D.PrepareMolForDrawing(combined, kekulize=True)
    charged = _charge_labels(drawable) if circled_charges else {}

    drawer = rdMolDraw2D.MolDraw2DSVG(-1, -1)
    options = drawer.drawOptions()
    # Einzelatome (Mg, Br-) haben keine Bindung -> Standardlaenge 1.5 wie CoordGen
    rdMolDraw2D.SetACS1996Mode(options, rdMolDraw2D.MeanBondLength(drawable) or 1.5)

    if label_scale != 1.0:
        options.fixedFontSize = max(4, int(round(options.fixedFontSize * label_scale)))
        options.minFontSize = min(options.minFontSize, options.fixedFontSize)

    if dark_mode:
        rdMolDraw2D.SetMonochromeMode(options, DARK_FOREGROUND, (0.0, 0.0, 0.0, 0.0))
    else:
        rdMolDraw2D.SetMonochromeMode(options, LIGHT_FOREGROUND, (1.0, 1.0, 1.0, 1.0))

    drawer.DrawMolecule(drawable)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()

    def coords_of(idx: int) -> Point:
        point = drawer.GetDrawCoords(idx)
        return (point.x, point.y)

    font_size = float(options.fixedFontSize)
    unit = drawn_bond_length(drawable, coords_of)
    structure_colour = ("#EFF4F9" if dark_mode else "#0D1219")

    lone_pairs = _lone_pair_positions(drawable, coords_of, font_size, unit)

    layers = []
    if show_lone_pairs:
        layers.append(_lone_pair_marks(drawable, lone_pairs, coords_of, unit,
                                       structure_colour))
    if charged:
        layers.append(_charge_marks(drawable, charged, coords_of, font_size, unit,
                                    structure_colour, lone_pairs))
    if plus_signs:
        layers.append(_plus_signs(drawable, coords_of, font_size, unit, structure_colour))
    layers.append(_arrow_overlay(drawable, arrows, coords_of, font_size, unit,
                                 dark_mode, lone_pairs))
    overlay = "\n".join(layer for layer in layers if layer)
    if overlay:
        svg = svg.replace("</svg>", overlay + "\n</svg>")
        svg = _fit_viewbox(svg, overlay, margin=0.25 * unit)

    return _scaled(svg, scale), combined


def drawn_bond_length(mol: Chem.Mol, coords_of) -> float:
    """Median der tatsaechlich gezeichneten Bindungslaengen in SVG-Einheiten."""
    lengths = []
    for bond in mol.GetBonds():
        a = coords_of(bond.GetBeginAtomIdx())
        b = coords_of(bond.GetEndAtomIdx())
        lengths.append(math.hypot(a[0] - b[0], a[1] - b[1]))
    if not lengths:
        return 14.4
    lengths.sort()
    return lengths[len(lengths) // 2]


def _beside_bond(anchor, uid_to_idx, coords_of, midpoint: Point,
                 target: Point, unit: float) -> Point:
    """Versetzt den Ansatzpunkt senkrecht neben die Bindung.

    Die Seite ist die, auf der das Ziel liegt -- der Pfeil laeuft dann von der
    Bindung weg zum Ziel, statt ueber den Strich zu kriechen.
    """
    points = [coords_of(uid_to_idx[uid]) for uid in anchor.uids
              if uid in uid_to_idx]
    if len(points) != 2:
        return midpoint
    (ax, ay), (bx, by) = points
    dx, dy = bx - ax, by - ay
    norm = math.hypot(dx, dy)
    if norm < 1e-9:
        return midpoint
    nx, ny = -dy / norm, dx / norm
    side = 1.0 if ((target[0] - midpoint[0]) * nx +
                   (target[1] - midpoint[1]) * ny) >= 0 else -1.0
    distance = BOND_ANCHOR_OFFSET * unit
    return (midpoint[0] + nx * side * distance, midpoint[1] + ny * side * distance)


def _atom_obstacle(mol: Chem.Mol, idx: int, coords_of,
                   font_size: float) -> Tuple[float, float, float]:
    x, y = coords_of(idx)
    text = _label_text(mol.GetAtomWithIdx(idx))
    if not text:
        return (x, y, 0.0)
    half_w, half_h = _label_half_extents(text, font_size)
    return (x, y, math.hypot(half_w, half_h))


def _arrow_overlay(mol: Chem.Mol, arrows: Sequence[Arrow], coords_of,
                   font_size: float, unit: float, dark_mode: bool,
                   lone_pairs: Dict[int, List[Point]]) -> str:
    if not arrows:
        return ""

    uid_to_idx = _uid_index(mol)
    colour = "#ef4444" if dark_mode else "#c0392b"
    paths: List[str] = []

    for arrow in arrows:
        started_on_pair = False
        target = _anchor_point(arrow.target, uid_to_idx, coords_of)
        if target is None:
            continue
        target_atom = (None if arrow.target.is_bond
                       else uid_to_idx.get(arrow.target.uids[0]))
        if arrow.kind == "break" and target_atom is not None:
            target = _anchor_beside_label(mol, target_atom, coords_of,
                                          font_size, unit)

        candidates: List[Point] = []
        start: Optional[Point] = None
        if arrow.source.is_bond:
            start = _anchor_point(arrow.source, uid_to_idx, coords_of)
            if start is not None:
                start = _beside_bond(arrow.source, uid_to_idx, coords_of,
                                     start, target, unit)
        else:
            uid = arrow.source.uids[0]
            if uid not in uid_to_idx:
                continue
            donor_idx = uid_to_idx[uid]
            # Der Pfeil geht von einem der gezeichneten Elektronenpaare aus --
            # von dem, das dem Ziel am naechsten liegt. Ein frei berechneter
            # Ansatzpunkt saehe sonst so aus, als kaeme der Pfeil aus dem Nichts.
            candidates = list(lone_pairs.get(donor_idx, ()))
            if candidates:
                started_on_pair = True
            else:
                target_idx = {uid_to_idx[u] for u in arrow.target.uids
                              if u in uid_to_idx}
                adjacent = donor_idx in target_idx or any(
                    n.GetIdx() in target_idx
                    for n in mol.GetAtomWithIdx(donor_idx).GetNeighbors())
                start = _anchor_beside_label(
                    mol, donor_idx, coords_of, font_size, unit,
                    toward=None if adjacent else target)
        if start is None and not candidates:
            continue

        # Angriffspfeil endet am Rand der Zielbeschriftung. Zeigte er auf das
        # Atomzentrum, lag die Spitze mitten im "Cl" oder "O".
        if arrow.kind == "attack" and target_atom is not None:
            centre = coords_of(target_atom)
            half_w, half_h = _label_half_extents(
                _label_text(mol.GetAtomWithIdx(target_atom)), font_size)
            reference_point = start if start is not None else candidates[0]
            if half_w or half_h:
                direction = (centre[0] - reference_point[0],
                             centre[1] - reference_point[1])
                target = _exit_label(centre, (-direction[0], -direction[1]),
                                     half_w, half_h, LABEL_CLEARANCE * unit * 0.5)

        obstacles = _structure_obstacles(mol, coords_of, font_size)

        # Mehrere moegliche Ansatzpunkte durchprobieren und den Weg mit dem
        # groessten Abstand zur Struktur nehmen. Das naechstliegende freie
        # Elektronenpaar ist nicht immer das, von dem aus der Bogen frei laeuft.
        starts = candidates if started_on_pair else [start]
        best = None
        for option in starts:
            attempt = _arrow_path(option, target, obstacles, unit,
                                  trim_start=not started_on_pair)
            if attempt and (best is None or attempt[1] > best[1]):
                best = attempt
        path = best[0] if best else None
        if path:
            paths.append(f'<path d="{path}" fill="none" stroke="{colour}" '
                         f'stroke-width="{ARROW_WIDTH * unit:.2f}" stroke-linecap="round" '
                         f'marker-end="url(#{"mech-half" if arrow.half else "mech-head"})" />')

    if not paths:
        return ""

    head = ARROW_HEAD_LENGTH * unit
    width = head * 0.62
    marker = (f'<defs><marker id="mech-head" markerUnits="userSpaceOnUse" '
              f'markerWidth="{head:.2f}" markerHeight="{width:.2f}" '
              f'refX="{head * 0.9:.2f}" refY="{width / 2:.2f}" '
              f'orient="auto"><polygon points="0 0, {head:.2f} {width / 2:.2f}, '
              f'0 {width:.2f}" fill="{colour}" /></marker>'
              # Fischhaken: nur die aeussere Haelfte der Spitze
              f'<marker id="mech-half" markerUnits="userSpaceOnUse" '
              f'markerWidth="{head:.2f}" markerHeight="{width:.2f}" '
              f'refX="{head * 0.9:.2f}" refY="{width / 2:.2f}" '
              f'orient="auto"><polygon points="0 0, {head:.2f} {width / 2:.2f}, '
              f'0 {width / 2:.2f}" fill="{colour}" /></marker></defs>')
    return marker + "\n" + "\n".join(paths)


def _fit_viewbox(svg: str, overlay: str, margin: float) -> str:
    """Vergroessert die viewBox, damit Pfeilboegen und Ladungskreise, die
    ueber die Struktur hinausragen, nicht abgeschnitten werden."""
    box = re.search(r"viewBox='([-\d.]+) ([-\d.]+) ([\d.]+) ([\d.]+)'", svg)
    size = re.search(r"width='([\d.]+)px'\s+height='([\d.]+)px'", svg)
    if not box or not size:
        return svg
    x0, y0, w, h = (float(v) for v in box.groups())
    xs, ys = [x0, x0 + w], [y0, y0 + h]
    for d in re.findall(r'd="([^"]+)"', overlay):
        numbers = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", d)]
        xs += numbers[0::2]
        ys += numbers[1::2]
    for cx, cy, r in re.findall(r'cx="([-\d.]+)" cy="([-\d.]+)" r="([\d.]+)"', overlay):
        xs += [float(cx) - float(r), float(cx) + float(r)]
        ys += [float(cy) - float(r), float(cy) + float(r)]
    nx0, ny0 = min(xs) - margin, min(ys) - margin
    nx1, ny1 = max(xs) + margin, max(ys) + margin
    if nx0 >= x0 and ny0 >= y0 and nx1 <= x0 + w and ny1 <= y0 + h:
        return svg
    nx0, ny0 = min(nx0, x0), min(ny0, y0)
    nx1, ny1 = max(nx1, x0 + w), max(ny1, y0 + h)
    svg = svg.replace(box.group(0),
                      f"viewBox='{nx0:.1f} {ny0:.1f} {nx1 - nx0:.1f} {ny1 - ny0:.1f}'", 1)
    return svg.replace(size.group(0),
                       f"width='{nx1 - nx0:.1f}px' height='{ny1 - ny0:.1f}px'", 1)


def _scaled(svg: str, scale: float) -> str:
    """Vergroessert die Darstellung ueber width/height bei gleicher viewBox.

    Rein vektoriell: alle ACS-Proportionen bleiben exakt erhalten, die Grafik
    ist auf dem Bildschirm nur groesser.
    """
    if scale == 1.0:
        return svg
    match = re.search(r"width='([\d.]+)px'\s+height='([\d.]+)px'", svg)
    if not match:
        return svg
    width, height = float(match.group(1)), float(match.group(2))
    return svg.replace(
        match.group(0),
        f"width='{width * scale:.1f}px' height='{height * scale:.1f}px'", 1)
