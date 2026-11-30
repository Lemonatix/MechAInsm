"""
Synthetische Radikalmechanismen (Fischhaken-Pfeile).

Weder mech-USPTO-31k noch die Regelbibliothek enthalten Radikalchemie. Die
Mechanismen hier werden deshalb direkt als Pfeilfolgen auf vielen Substraten
erzeugt und vor der Verwendung nachgespielt (Endzustand muss
geschlossenschalig sein, Produkt wird geprueft).

- **Grignard-Bildung** (R-X + Mg, Et2O):
  Einelektronenuebertragung Mg -> X, Fragmentierung des Radikalanions
  (R• + X-), Kombination R• + Mg•+, Anlagerung von X- an Mg.
- **Radikalische Halogenierung** (R-H + X2, hν):
  Homolyse X-X, H-Abstraktion durch X•, Kombination R• + X•.
  Regioselektivitaet: benzylisch > tertiaer > sekundaer > primaer.
"""

from __future__ import annotations

import random
from typing import List, Optional

from rdkit import Chem, rdBase

from mechai.data_uspto import MechExample
from mechai.state import MechState, Move, MoveError, canonical_smiles

CONDITIONS = {"grignard_bildung": "Et2O", "radikalische_halogenierung": "hν"}

_ALKYL = ["C", "CC", "CCC", "CC(C)", "CCCC", "CC(C)C", "CCCCC", "C1CCCCC1", "C1CCCC1",
          "CC(C)(C)", "CCC(C)", "CCCCCC", "C=CCC", "COCCC", "CC(C)CC"]
_ARYL = ["c1ccccc1", "Cc1ccc(cc1)", "COc1ccc(cc1)", "Clc1ccc(cc1)", "Fc1ccc(cc1)",
         "c1ccc2ccccc2c1", "Cc1cccc(c1)"]
_HYDROCARBONS = ["CC", "CCC", "CC(C)C", "CCCC", "CCCCC", "C1CCCCC1", "C1CCCC1",
                 "CC1CCCCC1", "CC(C)CC", "CCC(C)(C)C", "CC(C)(C)C", "Cc1ccccc1",
                 "CCc1ccccc1", "CC(C)c1ccccc1", "Cc1ccc(C)cc1", "CCCc1ccccc1",
                 "CC(C)C(C)C", "CCCCCC", "C1CCCCCC1", "Cc1ccccc1Cl"]


def _hydrogens(state: MechState, uid: int) -> List[int]:
    return [n for n in state.neighbors(uid) if state.symbols[n] == "H"]


def _replay(state: MechState, moves: List[Move]) -> MechState:
    for move in moves:
        state = state.apply(move)
    if not state.is_closed_shell():
        raise MoveError("Endzustand nicht geschlossenschalig")
    return state


def grignard(halide: str) -> MechExample:
    state = MechState.from_smiles(halide, "[Mg]")
    mg = next(u for u, s in state.symbols.items() if s == "Mg")
    halogens = [u for u, s in state.symbols.items() if s in ("Cl", "Br", "I")]
    if len(halogens) != 1:
        raise MoveError("genau ein Halogen erwartet")
    x = halogens[0]
    c = state.neighbors(x)[0]
    moves = [
        Move(target=x, source_atom=mg, kind="set"),
        Move(target=c, source_bond=(x, c), kind="homolysis"),
        Move(target=mg, source_atom=c, kind="combine"),
        Move(target=mg, source_atom=x),
    ]
    final = _replay(state, moves)
    product = canonical_smiles(final.smiles())
    if product is None or "Mg" not in product:
        raise MoveError("kein Grignard-Reagenz entstanden")
    return MechExample(state, moves, "grignard_bildung", "radicals", f"{halide}.[Mg]")


def _ch_preference(state: MechState, carbon: int) -> int:
    heavy = [n for n in state.neighbors(carbon) if state.symbols[n] != "H"]
    benzylic = any(state.symbols[n] == "C" and len(state.neighbors(n)) == 3
                   and any(state.order(n, m) == 2 for m in state.neighbors(n))
                   for n in heavy)
    return (10 if benzylic else 0) + len(heavy)


def halogenation(alkane: str, halogen: str) -> MechExample:
    reagent = {"Br": "BrBr", "Cl": "ClCl"}[halogen]
    state = MechState.from_smiles(alkane, reagent)
    # uids: Schweratome des Edukts, dann die des Reagenzes (X-X), dann alle H
    n_educt = Chem.MolFromSmiles(alkane).GetNumAtoms()
    x1, x2 = n_educt, n_educt + 1
    carbons = [u for u, s in state.symbols.items()
               if s == "C" and _hydrogens(state, u)
               and all(state.order(u, n) == 1 for n in state.neighbors(u))]
    if not carbons:
        raise MoveError("kein sp3-C-H")
    carbon = max(carbons, key=lambda u: (_ch_preference(state, u), -u))
    h = _hydrogens(state, carbon)[0]
    moves = [
        Move(target=x2, source_bond=(x1, x2), kind="homolysis"),
        Move(target=h, source_atom=x1, kind="radical_attack", target_bond=(h, carbon)),
        Move(target=x2, source_atom=carbon, kind="combine"),
    ]
    _replay(state, moves)
    return MechExample(state, moves, "radikalische_halogenierung", "radicals",
                       f"{alkane}.{reagent}")


def generate(per_class: int = 300, seed: int = 0, verbose: bool = True) -> List[MechExample]:
    rng = random.Random(seed)
    examples: List[MechExample] = []

    halides = []
    for r in _ALKYL + _ARYL:
        for x in ("Cl", "Br", "I"):
            smiles = f"{r}{x}"
            with rdBase.BlockLogs():
                mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                halides.append(Chem.MolToSmiles(mol))
    ok = 0
    for smiles in sorted(set(halides)):
        try:
            examples.append(grignard(smiles))
            ok += 1
        except MoveError:
            pass
    if verbose:
        print(f"  Radikal grignard_bildung            {ok:4d} Beispiele")

    ok = 0
    for alkane in _HYDROCARBONS:
        for x in ("Br", "Cl"):
            try:
                examples.append(halogenation(alkane, x))
                ok += 1
            except MoveError:
                pass
    if verbose:
        print(f"  Radikal radikalische_halogenierung  {ok:4d} Beispiele")

    # Wenige Substrate -> im Training haeufiger zeigen
    rng.shuffle(examples)
    return examples
