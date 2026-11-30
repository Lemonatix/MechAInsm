"""
Einlesen des mech-USPTO-31k-Datensatzes (Chen et al., Sci. Data 2024, CC BY 4.0).

Jede Zeile enthaelt eine atomgemappte Reaktion (``updated_reaction``, inklusive
der fuer den Mechanismus noetigen Reagenzien) und eine Pfeilfolge
(``mechanistic_label``) in folgender Notation:

- ``n``       Atom mit Mapping-Nummer n (bzw. dessen freies Elektronenpaar)
- ``n.1``     ein H-Atom, das gerade an Atom n gebunden ist
- ``[a, b]``  die Bindung a-b
- ``(Quelle, Ziel)`` ein Pfeil

Die Pfeile werden in :class:`mechai.state.Move` uebersetzt und Schritt fuer
Schritt nachgespielt. Nur Reaktionen, deren Nachspielen exakt das
Datensatz-Produkt liefert, werden uebernommen -- damit lernt das Modell
keine inkonsistenten Beispiele.
"""

from __future__ import annotations

import ast
import csv
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

from rdkit import Chem, rdBase

from mechai.state import MechState, Move, MoveError, canonical_smiles

Ref = Union[int, float]


@dataclass
class MechExample:
    """Ein vollstaendiger Mechanismus: Startzustand und Pfeilfolge."""
    state: MechState
    moves: List[Move]
    label: str           # Mechanismusklasse
    source: str          # "uspto" | "rules"
    reaction: str = ""


class _Resolver:
    """Uebersetzt Datensatz-Referenzen in uids des aktuellen Zustands."""

    def __init__(self, state: MechState):
        self.map_to_uid = {m: u for u, m in state.mapno.items()}
        self.last_h: Dict[int, int] = {}   # Eltern-uid -> zuletzt bewegtes H

    def atom(self, ref: Ref, state: MechState) -> int:
        number = int(round(ref)) if abs(ref - round(ref)) < 1e-6 else int(ref)
        is_h = abs(ref - int(ref)) > 1e-6
        if number not in self.map_to_uid:
            raise MoveError(f"Mapping-Nummer {number} unbekannt")
        parent = self.map_to_uid[number]
        if not is_h:
            return parent
        hydrogens = [n for n in state.neighbors(parent) if state.symbols[n] == "H"]
        if not hydrogens:
            raise MoveError(f"Kein H an Atom {number}")
        preferred = self.last_h.get(parent)
        h = preferred if preferred in hydrogens else hydrogens[0]
        return h

    def touch(self, state: MechState, *uids: int) -> None:
        for uid in uids:
            if state.symbols.get(uid) == "H":
                for parent in state.neighbors(uid):
                    self.last_h[parent] = uid


def _to_radical_move(arrow, state: MechState, res: _Resolver) -> Move:
    """Erweiterte Notation fuer Einelektronen-Pfeile: (Quelle, Ziel, Art) mit
    Art in set | homolysis | combine | radical_attack."""
    source, target, kind = arrow
    if kind == "homolysis":
        a, b = (res.atom(x, state) for x in source)
        res.touch(state, a, b)
        return Move(target=b, source_bond=(a, b), kind="homolysis")
    if kind == "set":
        c = res.atom(target, state)
        if isinstance(source, (list, tuple)):
            a, b = (res.atom(x, state) for x in source)
            res.touch(state, a, b, c)
            return Move(target=c, source_bond=(a, b), kind="set")
        s = res.atom(source, state)
        res.touch(state, s, c)
        return Move(target=c, source_atom=s, kind="set")
    s = res.atom(source, state)
    if kind == "combine":
        c = res.atom(target, state)
        res.touch(state, s, c)
        return Move(target=c, source_atom=s, kind="combine")
    if kind == "radical_attack":
        b, c = (res.atom(x, state) for x in target)
        res.touch(state, s, b, c)
        return Move(target=b, source_atom=s, kind="radical_attack", target_bond=(b, c))
    raise MoveError(f"Unbekannte Pfeilart {kind}")


def _to_move(arrow, state: MechState, res: _Resolver) -> Move:
    if len(arrow) == 3:
        return _to_radical_move(arrow, state, res)
    source, target = arrow
    if isinstance(source, (list, tuple)):
        a, b = (res.atom(x, state) for x in source)
        if isinstance(target, (list, tuple)):
            x, y = (res.atom(t, state) for t in target)
            if b in (x, y):
                pivot, other = b, a
            elif a in (x, y):
                pivot, other = a, b
            else:
                raise MoveError("Bindung->Bindung ohne gemeinsames Atom")
            c = y if x == pivot else x
            move = Move(target=c, source_bond=(other, pivot))
        else:
            c = res.atom(target, state)
            if c == a:
                move = Move(target=c, source_bond=(b, a))
            elif c == b:
                move = Move(target=c, source_bond=(a, b))
            else:
                move = Move(target=c, source_bond=(a, b))
        res.touch(state, a, b, move.target)
        return move

    s = res.atom(source, state)
    if isinstance(target, (list, tuple)):
        x, y = (res.atom(t, state) for t in target)
        if s not in (x, y):
            raise MoveError("Paar->Bindung, Quelle nicht in Bindung")
        c = y if x == s else x
    else:
        c = res.atom(target, state)
    res.touch(state, s, c)
    return Move(target=c, source_atom=s)


def parse_row(updated_reaction: str, label: str) -> Tuple[MechState, List[Move], MechState]:
    """Liefert Startzustand, Pfeile und Endzustand. Wirft MoveError bei Inkonsistenz."""
    reactants, _, product = updated_reaction.partition(">>")
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(reactants)
    if mol is None:
        raise MoveError("Edukt-SMILES nicht lesbar")
    Chem.RemoveStereochemistry(mol)
    state0 = MechState.from_mol(mol)

    arrows = ast.literal_eval(label)
    res = _Resolver(state0)
    state = state0
    moves: List[Move] = []
    for arrow in arrows:
        move = _to_move(arrow, state, res)
        state = state.apply(move)
        res.touch(state, move.target)
        moves.append(move)

    if not state.is_closed_shell():
        raise MoveError("Endzustand nicht valenzkorrekt")

    wanted = canonical_smiles(product, neutral=True)
    if wanted is None:
        raise MoveError("Produkt-SMILES nicht lesbar")
    have = [canonical_smiles(state.subset_smiles(f), neutral=True) for f in state.fragments()]
    for frag in wanted.split("."):
        if frag in have:
            have.remove(frag)
        else:
            raise MoveError("Nachgespieltes Produkt weicht ab")
    return state0, moves, state


def load(path: str, limit: Optional[int] = None, verbose: bool = True) -> List[MechExample]:
    csv.field_size_limit(10 ** 9)
    examples: List[MechExample] = []
    failures: Dict[str, int] = {}
    with open(path, newline="") as handle:
        for i, row in enumerate(csv.DictReader(handle)):
            if limit is not None and i >= limit:
                break
            try:
                state0, moves, _ = parse_row(row["updated_reaction"], row["mechanistic_label"])
            except (MoveError, ValueError, SyntaxError, KeyError, RuntimeError) as exc:
                key = str(exc).split(":")[0][:50]
                failures[key] = failures.get(key, 0) + 1
                continue
            examples.append(MechExample(state0, moves, row["mechanistic_class"], "uspto",
                                        row["updated_reaction"]))
    if verbose:
        total = len(examples) + sum(failures.values())
        print(f"mech-USPTO: {len(examples)}/{total} Reaktionen konsistent nachgespielt")
        for key, n in sorted(failures.items(), key=lambda kv: -kv[1])[:8]:
            print(f"  verworfen ({n}): {key}")
    return examples
