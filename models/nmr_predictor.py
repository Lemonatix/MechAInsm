"""
Vorhersage von 1H- und 13C-NMR-Verschiebungen.

Zwei Quellen, klar getrennt:

1. **Kuratierte Referenzspektren** fuer Molekuele, die im Praktikum
   vorkommen. Zuordnung ueber den InChIKey-Skelettblock, nicht ueber
   Zeichenkettenvergleich auf dem SMILES -- dasselbe Molekuel laesst sich
   auf viele Arten schreiben.

2. **Regelbasierte Abschaetzung** fuer alles andere: Basiswerte nach
   Bindungsumgebung plus additive Inkremente fuer Substituenten, Aufspaltung
   nach der n+1-Regel. Jedes so erzeugte Signal traegt ``estimated: True``.

Kein Netzwerkzugriff und kein Sprachmodell. Was die Regeln nicht hergeben,
wird als Abschaetzung gekennzeichnet und nicht als Messwert ausgegeben.
"""

from typing import Any, Dict, List, Optional

from rdkit import Chem, rdBase

# --------------------------------------------------------------------------
# Kuratierte Referenzspektren, adressiert ueber den InChIKey-Skelettblock
# (erster Block, ohne Stereodeskriptoren).
# --------------------------------------------------------------------------

ISOBORNEOL_NMR: Dict[str, Any] = {
    "source": "reference",
    "compound": "Isoborneol (Bornan-2-ol)",
    "note": (
        "Literaturwerte fuer Isoborneol in CDCl3. Die OH-Verschiebung ist "
        "konzentrations- und temperaturabhaengig; C-6 bitte gegen die eigene "
        "Quelle pruefen."
    ),
    "1H": [
        {"shift": 3.61, "multiplicity": "dd", "coupling": "J = 10.1, 3.4 Hz",
         "integration": 1, "assignment": "H-2 (exo, CH-OH)"},
        {"shift": 1.75, "multiplicity": "m", "coupling": "", "integration": 2,
         "assignment": "H-3 (CH2)"},
        {"shift": 1.62, "multiplicity": "m", "coupling": "", "integration": 1,
         "assignment": "H-4 (Brueckenkopf-CH)"},
        {"shift": 1.50, "multiplicity": "m", "coupling": "", "integration": 2,
         "assignment": "H-5 (CH2)"},
        {"shift": 1.35, "multiplicity": "br s", "coupling": "", "integration": 1,
         "assignment": "OH (austauschbar)"},
        {"shift": 1.15, "multiplicity": "m", "coupling": "", "integration": 2,
         "assignment": "H-6 (CH2)"},
        {"shift": 1.05, "multiplicity": "s", "coupling": "", "integration": 3,
         "assignment": "CH3-10"},
        {"shift": 0.91, "multiplicity": "s", "coupling": "", "integration": 3,
         "assignment": "CH3-8"},
        {"shift": 0.81, "multiplicity": "s", "coupling": "", "integration": 3,
         "assignment": "CH3-9"},
    ],
    "13C": [
        {"shift": 79.7, "assignment": "C-2 (CH-OH)"},
        {"shift": 48.7, "assignment": "C-1 (quartaer)"},
        {"shift": 45.0, "assignment": "C-7 (Brueckenkopf)"},
        {"shift": 40.2, "assignment": "C-3 (CH2)"},
        {"shift": 33.8, "assignment": "C-4 (CH)"},
        {"shift": 30.8, "assignment": "C-6 (CH2)"},
        {"shift": 27.3, "assignment": "C-5 (CH2)"},
        {"shift": 20.1, "assignment": "C-8 (CH3)"},
        {"shift": 20.0, "assignment": "C-9 (CH3)"},
        {"shift": 11.2, "assignment": "C-10 (CH3)"},
    ],
}

#: Skelett-InChIKey -> Referenzspektrum
_REFERENCE_SMILES = {
    "OC1CC2CCC1(C)C2(C)C": ISOBORNEOL_NMR,
}


def _parse(smiles: str):
    if not smiles or not isinstance(smiles, str) or not smiles.strip():
        return None
    with rdBase.BlockLogs():
        return Chem.MolFromSmiles(smiles.strip())


def _skeleton_key(mol) -> Optional[str]:
    """Erster Block des InChIKey: die Konstitution ohne Stereodeskriptoren."""
    if mol is None:
        return None
    with rdBase.BlockLogs():
        try:
            key = Chem.MolToInchiKey(mol)
        except Exception:
            return None
    return key.split("-")[0] if key else None


def _build_reference_index() -> Dict[str, Dict[str, Any]]:
    index = {}
    for smiles, data in _REFERENCE_SMILES.items():
        key = _skeleton_key(_parse(smiles))
        if key:
            index[key] = data
    return index


_REFERENCE_INDEX = _build_reference_index()


# --------------------------------------------------------------------------
# Regelbasierte Abschaetzung
# --------------------------------------------------------------------------

#: Basiswerte 13C nach Zahl der gebundenen H am sp3-Kohlenstoff
_C13_SP3_BASE = {3: 14.0, 2: 25.0, 1: 33.0, 0: 38.0}
#: Inkremente 13C je direkt gebundenem Heteroatom
_C13_INCREMENT = {8: 33.0, 7: 22.0, 9: 45.0, 17: 25.0, 35: 12.0, 53: -10.0, 16: 11.0}

#: Basiswerte 1H am sp3-Kohlenstoff
_H1_SP3_BASE = {3: 0.90, 2: 1.30, 1: 1.50}
#: Inkremente 1H je direkt gebundenem Heteroatom am selben Kohlenstoff
_H1_INCREMENT = {8: 2.40, 7: 1.50, 9: 3.40, 17: 2.20, 35: 2.40, 53: 2.30, 16: 1.20}

_MULTIPLICITY_BY_NEIGHBOURS = {
    0: "s", 1: "d", 2: "t", 3: "q", 4: "quint", 5: "sext", 6: "sept",
}


def _carbonyl_kind(atom) -> Optional[str]:
    """Klassifiziert einen Carbonylkohlenstoff anhand seiner Nachbarn."""
    if atom.GetSymbol() != "C":
        return None
    has_double_o = any(
        b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(atom).GetSymbol() == "O"
        for b in atom.GetBonds()
    )
    if not has_double_o:
        return None
    single_neighbours = [
        b.GetOtherAtom(atom) for b in atom.GetBonds()
        if b.GetBondTypeAsDouble() == 1.0
    ]
    symbols = [n.GetSymbol() for n in single_neighbours]
    if "Cl" in symbols:
        return "acylchlorid"
    if "N" in symbols:
        return "amid"
    for neighbour in single_neighbours:
        if neighbour.GetSymbol() == "O":
            return "saeure" if neighbour.GetTotalNumHs() > 0 else "ester"
    if atom.GetTotalNumHs() >= 1:
        return "aldehyd"
    return "keton"


#: Wirkung eines benachbarten Carbonyls auf ein sp3-C (beta-Effekt)
_C13_CARBONYL_BETA = {
    "keton": 16.0, "aldehyd": 16.0,
    "saeure": 7.0, "ester": 7.0, "amid": 7.0, "acylchlorid": 7.0,
}

_CARBONYL_C13 = {
    "aldehyd": 200.0, "keton": 207.0, "saeure": 178.0,
    "ester": 171.0, "amid": 172.0, "acylchlorid": 170.0,
}


def _estimate_c13(atom) -> float:
    kind = _carbonyl_kind(atom)
    if kind:
        return _CARBONYL_C13[kind]

    if atom.GetIsAromatic():
        neighbours = [n.GetSymbol() for n in atom.GetNeighbors() if not n.GetIsAromatic()]
        if "O" in neighbours:
            return 155.0
        if "N" in neighbours:
            return 148.0
        return 128.5 if atom.GetTotalNumHs() else 137.0

    hybridisation = atom.GetHybridization()
    if hybridisation == Chem.HybridizationType.SP2:
        hydrogens = atom.GetTotalNumHs()
        return {2: 115.0, 1: 128.0}.get(hydrogens, 135.0)
    if hybridisation == Chem.HybridizationType.SP:
        return 75.0

    shift = _C13_SP3_BASE.get(atom.GetTotalNumHs(), 38.0)
    for neighbour in atom.GetNeighbors():
        shift += _C13_INCREMENT.get(neighbour.GetAtomicNum(), 0.0)
        shift += _C13_CARBONYL_BETA.get(_carbonyl_kind(neighbour), 0.0)
        if neighbour.GetIsAromatic():
            shift += 7.0   # benzylische Position
    return round(shift, 1)


def _estimate_h1(atom) -> Optional[float]:
    """Verschiebung der an ``atom`` gebundenen Protonen."""
    if atom.GetTotalNumHs() == 0:
        return None

    symbol = atom.GetSymbol()
    if symbol == "O":
        # Carbonsaeure-OH liegt weit tiefer als ein Alkohol-OH
        for neighbour in atom.GetNeighbors():
            if _carbonyl_kind(neighbour) == "saeure":
                return 11.50
        return 2.00
    if symbol == "N":
        return 1.60
    if symbol != "C":
        return None

    if _carbonyl_kind(atom) == "aldehyd":
        return 9.75
    if atom.GetIsAromatic():
        return 7.26
    if atom.GetHybridization() == Chem.HybridizationType.SP2:
        return 5.00 if atom.GetTotalNumHs() == 2 else 5.30

    shift = _H1_SP3_BASE.get(atom.GetTotalNumHs(), 1.50)
    for neighbour in atom.GetNeighbors():
        if neighbour.GetAtomicNum() in _H1_INCREMENT:
            # Der Heteroatom-Beitrag erfasst den Effekt bereits vollstaendig;
            # zusaetzlich noch die Hybridisierung zu werten, zaehlte doppelt.
            if (neighbour.GetSymbol() == "O"
                    and any(_carbonyl_kind(n) for n in neighbour.GetNeighbors())):
                shift += 2.90   # Acyl-Sauerstoff (Ester)
            else:
                shift += _H1_INCREMENT[neighbour.GetAtomicNum()]
            continue
        if neighbour.GetSymbol() != "C":
            continue
        if _carbonyl_kind(neighbour):
            shift += 1.20
        elif neighbour.GetIsAromatic():
            shift += 1.40
        elif neighbour.GetHybridization() == Chem.HybridizationType.SP2:
            shift += 0.70
        elif any(n.GetAtomicNum() in _H1_INCREMENT
                 for n in neighbour.GetNeighbors() if n.GetIdx() != atom.GetIdx()):
            # beta-Effekt: der Nachbarkohlenstoff traegt selbst ein Heteroatom
            shift += 0.30
    return round(shift, 2)


def _neighbour_hydrogens(atom, classes: List[int]) -> int:
    """Zahl der koppelnden Nachbarprotonen (n+1-Regel).

    Zwei Einschraenkungen: OH- und NH-Protonen koppeln in CDCl3 wegen des
    schnellen Austauschs nicht sichtbar, und symmetrieaequivalente Protonen
    spalten einander nicht auf -- sonst erschiene Benzol als Triplett statt
    als Singulett.
    """
    own_class = classes[atom.GetIdx()]
    total = 0
    for neighbour in atom.GetNeighbors():
        if neighbour.GetSymbol() != "C":
            continue
        if classes[neighbour.GetIdx()] == own_class:
            continue
        total += neighbour.GetTotalNumHs()
    return total


def _environment_label(atom) -> str:
    symbol = atom.GetSymbol()
    hydrogens = atom.GetTotalNumHs()
    if symbol == "O":
        return "OH"
    if symbol == "N":
        return "NH" if hydrogens == 1 else f"NH{hydrogens}"
    if atom.GetIsAromatic():
        return "Ar-H"
    if _carbonyl_kind(atom) == "aldehyd":
        return "CHO"
    return {3: "CH3", 2: "CH2", 1: "CH"}.get(hydrogens, "C")


def _estimate_spectrum(mol) -> Dict[str, Any]:
    """Erzeugt ein abgeschaetztes Spektrum fuer ein beliebiges Molekuel."""
    # Symmetrieaequivalente Atome ergeben ein gemeinsames Signal
    classes = list(Chem.CanonicalRankAtoms(mol, breakTies=False))

    proton_groups: Dict[int, Dict[str, Any]] = {}
    carbon_groups: Dict[int, Dict[str, Any]] = {}

    for atom in mol.GetAtoms():
        symmetry = classes[atom.GetIdx()]

        if atom.GetSymbol() == "C":
            carbon_groups.setdefault(symmetry, {
                "shift": _estimate_c13(atom),
                "assignment": _environment_label(atom),
                "estimated": True,
            })

        hydrogens = atom.GetTotalNumHs()
        if hydrogens:
            shift = _estimate_h1(atom)
            if shift is None:
                continue
            group = proton_groups.get(symmetry)
            if group:
                group["integration"] += hydrogens
                continue
            exchangeable = atom.GetSymbol() in ("O", "N")
            neighbours = 0 if exchangeable else _neighbour_hydrogens(atom, classes)
            multiplicity = ("br s" if exchangeable
                            else _MULTIPLICITY_BY_NEIGHBOURS.get(neighbours, "m"))
            proton_groups[symmetry] = {
                "shift": shift,
                "multiplicity": multiplicity,
                "coupling": "" if multiplicity in ("s", "br s", "m") else "J = 7.0 Hz",
                "integration": hydrogens,
                "assignment": _environment_label(atom),
                "estimated": True,
            }

    protons = sorted(proton_groups.values(), key=lambda p: -p["shift"])
    carbons = sorted(carbon_groups.values(), key=lambda p: -p["shift"])

    return {
        "source": "estimate",
        "note": (
            "Grenzen des Verfahrens: ortho-, meta- und para-Positionen eines "
            "Aromaten werden nicht unterschieden, Stereochemie und "
            "Ringstromeffekte gehen nicht ein, und die Kopplungskonstanten sind "
            "auf 7 Hz gesetzt."
        ),
        "1H": protons,
        "13C": carbons,
    }


class NMRPredictor:
    """Sagt 1H- und 13C-NMR-Daten fuer ein Molekuel voraus."""

    @classmethod
    def predict_nmr(cls, smiles: str) -> Dict[str, Any]:
        """Liefert ``{"1H": [...], "13C": [...], "source": ...}``.

        ``source`` ist ``reference`` fuer kuratierte Literaturspektren,
        ``estimate`` fuer regelbasierte Abschaetzungen und ``error``, wenn das
        SMILES nicht gelesen werden konnte. Frueher wurde in diesem Fall ein
        generisches Ethyl-Spektrum zurueckgegeben, das mit dem Molekuel nichts
        zu tun hatte.
        """
        mol = _parse(smiles)
        if mol is None:
            return {
                "source": "error",
                "error_message": f"SMILES konnte nicht gelesen werden: {smiles!r}",
                "1H": [],
                "13C": [],
            }

        reference = _REFERENCE_INDEX.get(_skeleton_key(mol))
        if reference:
            return reference

        return _estimate_spectrum(mol)
