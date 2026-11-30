"""
Ableitung der Elektronenpfeile aus zwei aufeinanderfolgenden Zustaenden.

Ein Pfeil wird nicht gezeichnet, weil jemand Koordinaten hingeschrieben hat,
sondern weil sich zwischen den Zustaenden eine Bindungsordnung oder eine
Formalladung geaendert hat. Die Pfeile koennen damit nicht mehr von der
Struktur abweichen -- sie sind aus ihr abgeleitet.

Atome werden ueber eine bleibende ``uid`` verfolgt. RDKit verwirft eigene
Properties an Atomen, die aus dem Produkt-Template stammen, setzt dort aber
``react_atom_idx``; darueber laesst sich die uid zurueckholen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from rdkit import Chem

UID_PROP = "mech_uid"

#: Elektronegative Atome, die bei einer Bindungsspaltung das Elektronenpaar behalten
_ELECTRON_KEEPERS = {"O", "N", "F", "Cl", "Br", "I", "S"}


@dataclass(frozen=True)
class Anchor:
    """Anker eines Pfeilendes: ein Atom oder die Mitte einer Bindung."""
    uids: Tuple[int, ...]

    @property
    def is_bond(self) -> bool:
        return len(self.uids) == 2


@dataclass(frozen=True)
class Arrow:
    source: Anchor
    target: Anchor
    kind: str          # "attack" | "break"
    color: str = "#ef4444"
    #: Einelektronen-Pfeil (Fischhaken, halbe Spitze)
    half: bool = False


def assign_uids(species: Sequence[Chem.Mol], start: int = 0) -> int:
    """Vergibt fortlaufende uids an alle Atome. Gibt die naechste freie uid."""
    counter = start
    for mol in species:
        for atom in mol.GetAtoms():
            atom.SetIntProp(UID_PROP, counter)
            counter += 1
    return counter


def template_of_mapno(rxn) -> Dict[int, int]:
    """Ordnet jede Mapping-Nummer ihrem Edukt-Template zu."""
    mapping: Dict[int, int] = {}
    for index in range(rxn.GetNumReactantTemplates()):
        for atom in rxn.GetReactantTemplate(index).GetAtoms():
            number = atom.GetAtomMapNum()
            if number:
                mapping[number] = index
    return mapping


def propagate_uids(products: Sequence[Chem.Mol], rxn,
                   reactants: Sequence[Chem.Mol], next_uid: int) -> int:
    """Uebertraegt uids von den Edukten auf die Produkte einer Reaktion.

    Zwei Faelle. Unveraendert uebernommene Atome bringen ihre uid als Property
    selbst mit. Atome, die aus dem Produkt-Template stammen, verlieren sie --
    sie tragen aber ``old_mapno`` und ``react_atom_idx``.

    ``react_atom_idx`` allein genuegt nicht: Bei zwei Edukten zeigen zwei
    verschiedene Atome auf denselben Index, weil er sich jeweils auf das eigene
    Edukt bezieht und ``reactant_idx`` nicht gesetzt wird. Erst die
    Mapping-Nummer sagt, welches Template -- und damit welches Edukt -- gemeint
    ist.
    """
    mapno_to_template = template_of_mapno(rxn)

    for mol in products:
        for atom in mol.GetAtoms():
            if atom.HasProp(UID_PROP):
                continue
            if atom.HasProp("old_mapno") and atom.HasProp("react_atom_idx"):
                template = mapno_to_template.get(atom.GetIntProp("old_mapno"))
                if template is not None and template < len(reactants):
                    source = reactants[template].GetAtomWithIdx(
                        atom.GetIntProp("react_atom_idx"))
                    if source.HasProp(UID_PROP):
                        atom.SetIntProp(UID_PROP, source.GetIntProp(UID_PROP))
                        continue
            atom.SetIntProp(UID_PROP, next_uid)
            next_uid += 1
    return next_uid


def _uid_of(atom) -> Optional[int]:
    return atom.GetIntProp(UID_PROP) if atom.HasProp(UID_PROP) else None


def _bond_orders(species: Sequence[Chem.Mol]) -> Dict[Tuple[int, int], float]:
    orders: Dict[Tuple[int, int], float] = {}
    for mol in species:
        for bond in mol.GetBonds():
            a = _uid_of(bond.GetBeginAtom())
            b = _uid_of(bond.GetEndAtom())
            if a is None or b is None:
                continue
            orders[tuple(sorted((a, b)))] = bond.GetBondTypeAsDouble()
    return orders


def _charges(species: Sequence[Chem.Mol]) -> Dict[int, int]:
    charges: Dict[int, int] = {}
    for mol in species:
        for atom in mol.GetAtoms():
            uid = _uid_of(atom)
            if uid is not None:
                charges[uid] = atom.GetFormalCharge()
    return charges


def _symbols(species: Sequence[Chem.Mol]) -> Dict[int, str]:
    symbols: Dict[int, str] = {}
    for mol in species:
        for atom in mol.GetAtoms():
            uid = _uid_of(atom)
            if uid is not None:
                symbols[uid] = atom.GetSymbol()
    return symbols


def derive_arrows(before: Sequence[Chem.Mol], after: Sequence[Chem.Mol]) -> List[Arrow]:
    """Vergleicht zwei Zustaende und leitet die Elektronenpfeile ab.

    - Bindung entsteht oder wird staerker -> Angriffspfeil vom Elektronenpaar
      des Nucleophils auf das elektrophile Atom.
    - Bindung bricht oder wird schwaecher -> Pfeil von der Bindungsmitte zu dem
      Atom, das das Elektronenpaar behaelt.
    """
    before_bonds = _bond_orders(before)
    after_bonds = _bond_orders(after)
    before_charges, after_charges = _charges(before), _charges(after)
    symbols = _symbols(before)

    def charge_shift(uid: int) -> int:
        return after_charges.get(uid, 0) - before_charges.get(uid, 0)

    arrows: List[Arrow] = []

    for pair in set(before_bonds) | set(after_bonds):
        old = before_bonds.get(pair, 0.0)
        new = after_bonds.get(pair, 0.0)
        first, second = pair

        if new > old:
            # Wer gibt das Elektronenpaar? Wer positiver wird, war der Donor.
            donor, acceptor = first, second
            if charge_shift(second) > charge_shift(first):
                donor, acceptor = second, first
            elif charge_shift(second) == charge_shift(first):
                # Ohne Ladungsaenderung entscheidet die Elektronegativitaet
                if symbols.get(second) in _ELECTRON_KEEPERS and \
                        symbols.get(first) not in _ELECTRON_KEEPERS:
                    donor, acceptor = second, first
            # Bestand die Bindung schon und wird nur staerker, wird aus einem
            # freien Elektronenpaar eine pi-Bindung. Der Pfeil zeigt dann auf
            # die Bindungsmitte, nicht auf das Atom -- so wird es gezeichnet.
            target = Anchor(pair) if old > 0.0 else Anchor((acceptor,))
            arrows.append(Arrow(Anchor((donor,)), target, "attack"))

        elif new < old and first in symbols and second in symbols:
            # Das Elektronenpaar bleibt beim Atom, das negativer wird
            keeper = first
            if charge_shift(second) < charge_shift(first):
                keeper = second
            elif charge_shift(second) == charge_shift(first):
                if symbols.get(second) in _ELECTRON_KEEPERS and \
                        symbols.get(first) not in _ELECTRON_KEEPERS:
                    keeper = second
            arrows.append(Arrow(Anchor(pair), Anchor((keeper,)), "break"))

    # Deterministische Reihenfolge fuer reproduzierbare Ausgabe
    arrows.sort(key=lambda a: (a.kind, a.source.uids, a.target.uids))
    return arrows
