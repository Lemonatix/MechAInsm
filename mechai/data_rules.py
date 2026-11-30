"""
Synthetische Trainingsmechanismen aus der eigenen Regelbibliothek.

Die Regeln in :mod:`core.reactions` beschreiben Mechanismen als Folge
atomgemappter Reaktions-SMARTS (H implizit). Hier werden sie auf viele
automatisch erzeugte Substrate angewendet und jeder Schritt in explizite
Elektronenpfeile uebersetzt:

1. Die Engine liefert den naechsten Zustand (Schweratome mit uid, H als Anzahl).
2. Daraus wird der H-explizite Zielzustand gebaut; wandernde Protonen werden
   vom Donor zum Akzeptor umgehaengt. Katalytische Protonen kommen aus einem
   Hydronium-Ion bzw. gehen an Wasser zurueck.
3. Die Bindungs- und Ladungsdifferenz wird als Pfeilfolge ausgedrueckt und
   nachgespielt. Nur wenn das Nachspielen exakt den Zielzustand ergibt, wird
   das Beispiel verwendet.
"""

from __future__ import annotations

import itertools
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from rdkit import Chem, rdBase

from core.engine import RuleError, apply_step_tracked, matches
from core.electron_flow import UID_PROP, assign_uids
from core.reactions import RULES
from mechai.data_uspto import MechExample
from mechai.state import MechState, Move, MoveError, bond_key

H_BASE = 1_000_000          # uids fuer explizit hinzugefuegte H-Atome
CATALYST_BASE = 2_000_000   # uids fuer das katalytische Hydronium

_ELECTRONEGATIVE = {"O": 3.4, "N": 3.0, "F": 4.0, "Cl": 3.2, "Br": 3.0, "I": 2.7,
                    "S": 2.6, "C": 2.5, "H": 2.2, "P": 2.2, "B": 2.0}

# --------------------------------------------------------------- Substrate

_R = ["C", "CC", "CCC", "CC(C)", "CCCC", "CC(C)C", "CCCCC", "C1CCCCC1", "c1ccccc1",
      "c1ccccc1C", "COc1ccc(cc1)", "Clc1ccc(cc1)", "Cc1ccc(cc1)", "C=CC", "COCC",
      "C1CCC1", "CC(C)(C)C", "FC(F)(F)c1ccc(cc1)", "c1ccc2ccccc2c1", "CCOC(=O)CC",
      "N#CCC", "O=[N+]([O-])c1ccc(cc1)"]

_TEMPLATES = [
    "{R}C(=O)O", "{R}O", "{R}C(C)O", "{R}Br", "{R}Cl", "{R}I", "{R}C(C)Br",
    "CC(C)({R})Br", "CC(C)({R})Cl", "{R}C(=O)Cl", "{R}C(=O)OC", "{R}C(=O)OCC",
    "{R}C=O", "{R}C(=O)C", "C=C{R}", "{R}CN", "{R}N", "[O-]C{R}", "[O-]C",
    "[O-]CC", "[O-]C(C)C",
]

_SMALL = ["[OH-]", "O", "Cl", "Br", "I", "CO", "CCO", "CC(C)O", "CCCO", "OCCO",
          "C[O-]", "CC[O-]", "CC(C)(C)[O-]", "CN", "CCN", "NCc1ccccc1"]


def substrate_pool() -> List[str]:
    pool = set(_SMALL)
    for template in _TEMPLATES:
        for r in _R:
            smiles = template.format(R=r)
            with rdBase.BlockLogs():
                mol = Chem.MolFromSmiles(smiles)
            if mol is not None and mol.GetNumHeavyAtoms() <= 24:
                pool.add(Chem.MolToSmiles(mol))
    return sorted(pool)


# --------------------------------------------------------------- Umrechnung

def _state_of(species: Sequence[Chem.Mol], next_h: List[int]) -> MechState:
    """H-expliziter Zustand aus Engine-Spezies (Schweratome tragen uids)."""
    merged = MechState({}, {}, {})
    for mol in species:
        uid_of = {a.GetIdx(): a.GetIntProp(UID_PROP) for a in mol.GetAtoms()}
        part = MechState.from_mol(mol, start_uid=next_h[0], uid_of=uid_of)
        next_h[0] = max([next_h[0]] + [u + 1 for u in part.symbols if u >= H_BASE])
        merged.symbols.update(part.symbols)
        merged.charges.update(part.charges)
        merged.bonds.update(part.bonds)
    return merged


def _h_attached(state: MechState, parent: int) -> List[int]:
    return [n for n in state.neighbors(parent)
            if state.symbols[n] == "H" and n >= H_BASE]


def _target_state(cur: MechState, after: Sequence[Chem.Mol],
                  catalyst: Optional[int]) -> MechState:
    """Zielzustand: Schweratomgraph aus der Engine, H-Atome umgehaengt."""
    engine_atoms: Dict[int, Chem.Atom] = {}
    engine_bonds: Dict[Tuple[int, int], int] = {}
    for mol in after:
        for atom in mol.GetAtoms():
            engine_atoms[atom.GetIntProp(UID_PROP)] = atom
        for bond in mol.GetBonds():
            a = bond.GetBeginAtom().GetIntProp(UID_PROP)
            b = bond.GetEndAtom().GetIntProp(UID_PROP)
            order = bond.GetBondTypeAsDouble()
            if order == 1.5 and bond_key(a, b) in cur.bonds:
                # Aromatischer Ring, vom Schritt unberuehrt: Kekule-Form behalten
                order = float(cur.bonds[bond_key(a, b)])
            if order not in (1.0, 2.0, 3.0):
                raise MoveError("aromatische Bindung im Engine-Zustand")
            engine_bonds[bond_key(a, b)] = int(order)

    engine_uids = {u for u in cur.symbols if u < H_BASE}
    if set(engine_atoms) != engine_uids:
        raise MoveError("Engine-Zustand hat andere Atome")

    target = cur.copy()
    # Schweratom-Bindungen ersetzen, H-Anbindungen behalten
    target.bonds = {k: o for k, o in cur.bonds.items()
                    if k[0] >= H_BASE or k[1] >= H_BASE}
    target.bonds.update(engine_bonds)
    for uid, atom in engine_atoms.items():
        target.charges[uid] = atom.GetFormalCharge()

    donors: List[int] = []
    acceptors: List[int] = []
    for uid, atom in engine_atoms.items():
        delta = atom.GetTotalNumHs() - len(_h_attached(cur, uid))
        donors += [uid] * max(0, -delta)
        acceptors += [uid] * max(0, delta)

    while len(acceptors) > len(donors):
        if catalyst is None:
            raise MoveError("Proton ohne Herkunft")
        donors.append(catalyst)
        target.charges[catalyst] -= 1
    while len(donors) > len(acceptors):
        if catalyst is None:
            raise MoveError("Proton ohne Abnehmer")
        acceptors.append(catalyst)
        target.charges[catalyst] += 1

    for donor, acceptor in zip(donors, acceptors):
        hs = [h for h in _h_attached(target, donor)]
        if not hs:
            raise MoveError("Donor ohne H")
        h = hs[0]
        del target.bonds[bond_key(donor, h)]
        target.bonds[bond_key(acceptor, h)] = 1
    return target


def moves_between(cur: MechState, target: MechState) -> List[Move]:
    """Pfeilfolge, die ``cur`` in ``target`` ueberfuehrt (oder MoveError)."""
    units: List[Tuple[int, int, int]] = []     # (a, b, +1|-1)
    for key in set(cur.bonds) | set(target.bonds):
        delta = target.bonds.get(key, 0) - cur.bonds.get(key, 0)
        units += [(key[0], key[1], 1 if delta > 0 else -1)] * abs(delta)
    if not units or len(units) > 10:
        raise MoveError("keine oder zu viele Bindungsaenderungen")

    need = {u: target.charges[u] - cur.charges[u] for u in cur.symbols}

    best = None
    for flips in itertools.product((0, 1), repeat=len(units)):
        shift: Dict[int, int] = {}
        cost = 0
        for (a, b, sign), flip in zip(units, flips):
            first, second = (a, b) if flip == 0 else (b, a)
            # Angriff: first gibt Paar, second nimmt auf.  Bruch: second behaelt.
            shift[first] = shift.get(first, 0) + 1
            shift[second] = shift.get(second, 0) - 1
            if sign > 0 and cur.symbols[first] == "H":
                cost += 5
            if sign < 0:
                keeper = second
                if cur.symbols[keeper] == "H":
                    cost += 5
                if _ELECTRONEGATIVE.get(cur.symbols[keeper], 2.0) < \
                        _ELECTRONEGATIVE.get(cur.symbols[first], 2.0):
                    cost += 1
        if any(shift.get(u, 0) != n for u, n in need.items()) or \
                any(u not in need for u in shift):
            continue
        if best is None or cost < best[0]:
            best = (cost, flips)
    if best is None:
        raise MoveError("keine ladungskonsistente Pfeilzuordnung")

    attacks: List[Tuple[int, int]] = []
    breaks: List[Tuple[int, int]] = []        # (Partner, Behaltendes Atom)
    for (a, b, sign), flip in zip(units, best[1]):
        first, second = (a, b) if flip == 0 else (b, a)
        (attacks if sign > 0 else breaks).append((first, second))

    moves: List[Move] = []
    fused: List[Move] = []
    for donor, acceptor in attacks:
        partner = next((br for br in breaks if br[1] == donor), None)
        if partner is not None:
            breaks.remove(partner)
            fused.append(Move(target=acceptor, source_bond=(partner[0], donor)))
        else:
            moves.append(Move(target=acceptor, source_atom=donor))
    moves += fused
    moves += [Move(target=keeper, source_bond=(other, keeper)) for other, keeper in breaks]

    replay = cur
    for move in moves:
        replay = replay.apply(move)
    if replay.bonds != target.bonds or replay.charges != target.charges:
        raise MoveError("Nachspielen ergibt nicht den Zielzustand")
    return moves


def run_rule(rule, educt: Chem.Mol, reagent: Chem.Mol) -> MechExample:
    species = [Chem.Mol(educt), Chem.Mol(reagent)]
    for extra in rule.extra_species:
        species.append(Chem.MolFromSmiles(extra))
    next_uid = assign_uids(species)
    next_h = [H_BASE]
    cur = _state_of(species, next_h)

    catalyst = None
    if rule.proton_catalysis:
        # Ein Hydronium-Ion als katalytische Protonenquelle und -senke
        hydronium = MechState.from_mol(Chem.MolFromSmiles("[OH3+]"), start_uid=CATALYST_BASE)
        cur.symbols.update(hydronium.symbols)
        cur.charges.update(hydronium.charges)
        cur.bonds.update(hydronium.bonds)
        catalyst = CATALYST_BASE

    start = cur.copy()
    all_moves: List[Move] = []
    for step in rule.steps:
        species, _used, _rxn, next_uid = apply_step_tracked(species, step.smarts, next_uid)
        target = _target_state(cur, species, catalyst)
        all_moves += moves_between(cur, target)
        cur = target
    if not cur.is_closed_shell():
        raise MoveError("Endzustand nicht valenzkorrekt")
    smiles = ".".join(Chem.MolToSmiles(m) for m in (educt, reagent))
    return MechExample(start, all_moves, rule.key, "rules", smiles)


def generate(per_rule: int = 400, seed: int = 0, verbose: bool = True) -> List[MechExample]:
    rng = random.Random(seed)
    pool = [Chem.MolFromSmiles(s) for s in substrate_pool()]
    examples: List[MechExample] = []
    for rule in RULES:
        educts = [m for m in pool if matches(m, rule.educt_smarts)]
        reagents = [m for m in pool if matches(m, rule.reagent_smarts)]
        pairs = [(e, r) for e in educts for r in reagents if e is not r]
        rng.shuffle(pairs)
        ok = failed = 0
        for educt, reagent in pairs[: per_rule * 2]:
            if ok >= per_rule:
                break
            try:
                with rdBase.BlockLogs():
                    examples.append(run_rule(rule, educt, reagent))
                ok += 1
            except (MoveError, RuleError, ValueError, RuntimeError):
                failed += 1
        if verbose:
            print(f"  Regel {rule.key:22s} {ok:4d} Beispiele ({failed} verworfen, "
                  f"{len(educts)} Edukte x {len(reagents)} Reagenzien)")
    return examples
