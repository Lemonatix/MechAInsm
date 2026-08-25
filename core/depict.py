"""
2D-Layout von Molekuelen.

Die Koordinaten erzeugt CoordGen (dieselbe Bibliothek, die auch Maestro
verwendet). Sie liefert die ringtemplatebasierten, winkeltreuen Layouts, die
man von ChemDraw kennt -- im Gegensatz zu handgesetzten Koordinaten, bei denen
Bindungslaengen und -winkel auseinanderlaufen.

Zwischen aufeinanderfolgenden Mechanismus-Schritten wird das Layout an der
groessten gemeinsamen Teilstruktur ausgerichtet. Ohne das springt und rotiert
das Molekuel von Schritt zu Schritt und der Leser verliert die Zuordnung.
"""

from __future__ import annotations

from typing import Optional

from rdkit import Chem, rdBase
from rdkit.Chem import rdCoordGen, rdDepictor, rdFMCS


def layout(mol: Chem.Mol, reference: Optional[Chem.Mol] = None) -> Chem.Mol:
    """Erzeugt 2D-Koordinaten. ``reference`` haelt die Orientierung stabil."""
    prepared = Chem.Mol(mol)
    with rdBase.BlockLogs():
        rdCoordGen.AddCoords(prepared)
        if reference is not None and reference.GetNumConformers():
            _align_to(prepared, reference)
    return prepared


def _align_to(mol: Chem.Mol, reference: Chem.Mol) -> None:
    """Richtet ``mol`` an der gemeinsamen Teilstruktur von ``reference`` aus."""
    # Aus CombineMols zusammengesetzte Molekuele tragen keine Ringinformation;
    # ohne sie brechen Substruktursuche und MCS ab.
    for molecule in (mol, reference):
        try:
            Chem.FastFindRings(molecule)
        except Exception:
            return
    try:
        mcs = rdFMCS.FindMCS(
            [reference, mol],
            timeout=5,
            matchValences=False,
            ringMatchesRingOnly=True,
            completeRingsOnly=False,
        )
    except Exception:
        return
    if not mcs or mcs.numAtoms < 3 or mcs.canceled:
        return

    pattern = Chem.MolFromSmarts(mcs.smartsString)
    if pattern is None:
        return

    if not reference.GetSubstructMatch(pattern) or not mol.GetSubstructMatch(pattern):
        return

    try:
        rdDepictor.GenerateDepictionMatching2DStructure(
            mol, reference, refPatt=pattern, acceptFailure=True
        )
    except Exception:
        # Ausrichtung ist Komfort, kein Muss -- das CoordGen-Layout bleibt gueltig
        return


def mean_bond_length(mol: Chem.Mol) -> float:
    """Mittlere Bindungslaenge in den Koordinateneinheiten des Molekuels."""
    conf = mol.GetConformer()
    total, count = 0.0, 0
    for bond in mol.GetBonds():
        begin = conf.GetAtomPosition(bond.GetBeginAtomIdx())
        end = conf.GetAtomPosition(bond.GetEndAtomIdx())
        total += ((begin.x - end.x) ** 2 + (begin.y - end.y) ** 2) ** 0.5
        count += 1
    return total / count if count else 1.0
