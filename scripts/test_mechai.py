#!/usr/bin/env python3
"""
Tests fuer MechAI: Pfeil-Semantik, Datensatz-Einlesen, Regel-Umrechnung und
(falls ein trainiertes Modell vorliegt) Vorhersagen fuer die Standardbeispiele.

Ausfuehrung:
    python scripts/test_mechai.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rdkit import Chem  # noqa: E402

from core.reactions import RULES  # noqa: E402
from mechai.data_rules import run_rule  # noqa: E402
from mechai.data_uspto import parse_row  # noqa: E402
from mechai.features import trajectory  # noqa: E402
from mechai.predictor import MechAI  # noqa: E402
from mechai.state import MechState, Move, canonical_smiles  # noqa: E402

failures = []


def check(name, condition, detail=""):
    print(f"  {'OK ' if condition else 'FAIL'} {name}{'' if condition else ' -- ' + str(detail)}")
    if not condition:
        failures.append(name)


def test_sn2_by_hand():
    # Bromethan (C0 C1 Br2) + Hydroxid (O3): O3 -> C0, [C0-Br2] -> Br2
    state = MechState.from_smiles("BrCC", "[OH-]")
    br = next(u for u, s in state.symbols.items() if s == "Br")
    c = state.neighbors(br)[0]
    o = next(u for u, s in state.symbols.items() if s == "O")
    state = state.apply(Move(target=c, source_atom=o))
    check("SN2: Zwischenstufe nicht valenzkorrekt", not state.is_closed_shell())
    state = state.apply(Move(target=br, source_bond=(c, br)))
    check("SN2: Endzustand valenzkorrekt", state.is_closed_shell())
    frags = sorted(canonical_smiles(state.subset_smiles(f)) for f in state.fragments())
    check("SN2: Produkte Ethanol + Bromid", frags == ["CCO", "[Br-]"], frags)


def test_radical_moves():
    # Br2 -> 2 Br•  (Homolyse), dann Kombination zurueck
    state = MechState.from_smiles("BrBr")
    a, b = sorted(u for u, s in state.symbols.items() if s == "Br")
    split = state.apply(Move(target=b, source_bond=(a, b), kind="homolysis"))
    check("Homolyse: zwei Radikale, gueltig", split.radicals() == [a, b] and split.is_valid())
    check("Homolyse: nicht geschlossenschalig", not split.is_closed_shell())
    back = split.apply(Move(target=b, source_atom=a, kind="combine"))
    check("Kombination: wieder Br2", back.is_closed_shell() and back.order(a, b) == 1)
    # Grignard-Bildung als Pfeilfolge
    from mechai.data_radicals import grignard
    example = grignard("CCCCBr")
    final = example.state
    for move in example.moves:
        final = final.apply(move)
    check("Grignard-Bildung: Produkt BuMgBr",
          canonical_smiles(final.smiles()) == canonical_smiles("CCCC[Mg]Br"), final.smiles())


def test_dataset_row():
    reaction = ("[CH3:1][CH2:2][Br:3].[OH-:4]>>[CH3:1][CH2:2][OH:4]")
    _, moves, final = parse_row(reaction, "[(4, 2), ([2, 3], 3)]")
    check("Datensatz-Notation: 2 Pfeile", len(moves) == 2)
    check("Datensatz-Notation: Endzustand korrekt", final.is_closed_shell())


def test_rules_roundtrip():
    samples = {
        "fischer_veresterung": ("CC(=O)O", "CCO"),
        "sn2_hydroxid": ("CCBr", "[OH-]"),
        "acylchlorid_amin": ("CC(=O)Cl", "CCN"),
        "e2_alkoholat": ("CC(C)(C)Br", "CC[O-]"),
    }
    by_key = {r.key: r for r in RULES}
    for key, (educt, reagent) in samples.items():
        example = run_rule(by_key[key], Chem.MolFromSmiles(educt), Chem.MolFromSmiles(reagent))
        traj = trajectory(example.state, example.moves)
        check(f"Regel {key}: {len(example.moves)} Pfeile, Trajektorie featurisierbar",
              len(traj) == len(example.moves) + 1)


def test_model_predictions():
    if not MechAI.available():
        print("  -- kein trainiertes Modell (models/mechai.pt), Vorhersagetests uebersprungen")
        return
    from mechai.present import predict
    expected = {
        ("CC(=O)O", "CCO"): "CCOC(C)=O",
        ("CCBr", "[OH-]"): "CCO",
        ("CC(=O)Cl", "CCN"): "CCNC(C)=O",
        ("CC(C)(C)Br", "O"): "CC(C)(C)O",
        ("CCCBr", "C[O-]"): "CCCOC",
        ("CCCCBr", "[Mg]"): "CCCC[Mg]Br",
        ("CC(C)C", "BrBr"): "CC(C)(C)Br",
    }
    for (educt, reagent), product in expected.items():
        out = predict(educt, reagent)
        got = out.get("product_smiles")
        check(f"Vorhersage {educt} + {reagent} -> {product} ({out.get('origin')})",
              out.get("status") == "success" and got == canonical_smiles(product), got)


if __name__ == "__main__":
    for test in (test_sn2_by_hand, test_radical_moves, test_dataset_row, test_rules_roundtrip, test_model_predictions):
        print(test.__name__)
        test()
    print(f"\n{len(failures)} Fehler" if failures else "\nAlle Tests bestanden")
    sys.exit(1 if failures else 0)
