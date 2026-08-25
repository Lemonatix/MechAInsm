#!/usr/bin/env python3
"""
Regressionstest fuer die Mechanismus-Regelbibliothek.

Geprueft wird fuer jede Regel:
  1. Auswahl    -- predict_mechanism waehlt tatsaechlich diese Regel (testet die
                   Prioritaetsreihenfolge, nicht nur die Ausfuehrbarkeit)
  2. Produkt    -- das Hauptprodukt stimmt mit der Erwartung ueberein
  3. Massenbilanz  -- Summenformel von Start- und Endzustand sind identisch
  4. Ladungsbilanz -- Gesamtladung bleibt erhalten
  5. Intermediate  -- jede Zwischenstufe ist ein von RDKit lesbares Molekuel
  6. Rollentausch  -- vertauschte Eingabe liefert dasselbe Ergebnis

Ausfuehrung:
    python scripts/validate_rules.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rdkit import Chem, rdBase

from core.engine import matches, molecular_formula, run_rule, total_charge, RuleError
from core.reactions import RULES, rule_by_key


def predict_mechanism(edukt_smiles: str, reagenz_smiles: str) -> dict:
    """Regelauswahl und -ausfuehrung.

    Bewusst lokal im Testskript: core/mechanism.py gehoert inzwischen zu einer
    anderen Engine mit abweichender Signatur.
    """
    educt = Chem.MolFromSmiles(edukt_smiles.strip())
    reagent = Chem.MolFromSmiles(reagenz_smiles.strip())
    if educt is None or reagent is None:
        return {"status": "invalid_input", "error_message": "SMILES nicht lesbar"}

    for rule in RULES:
        for first, second, swapped in ((educt, reagent, False), (reagent, educt, True)):
            if matches(first, rule.educt_smarts) and matches(second, rule.reagent_smarts):
                try:
                    prediction = run_rule(rule, first, second)
                except RuleError as exc:
                    return {"status": "error", "error_message": str(exc)}
                prediction["roles_swapped"] = swapped
                return {"status": "success", "prediction": prediction}

    return {"status": "no_match", "error_message": "keine Regel gefunden"}

#: rule_key -> (Edukt, Reagenz, erwartetes Hauptprodukt)
CASES = {
    "saeure_base":         ("CC(=O)O",    "[OH-]",   "CC(=O)[O-]"),
    "fischer_veresterung": ("CC(=O)O",    "CCO",     "CCOC(C)=O"),
    "ester_verseifung":    ("CC(=O)OCC",  "[OH-]",   "CC(=O)[O-]"),
    "acylchlorid_alkohol": ("CC(=O)Cl",   "CCO",     "CCOC(C)=O"),
    "acylchlorid_amin":    ("CC(=O)Cl",   "CCN",     "CCNC(C)=O"),
    "halbacetal":          ("CC=O",       "CO",      "COC(C)O"),
    "sn2_hydroxid":        ("CCCBr",      "[OH-]",   "CCCO"),
    "williamson":          ("CCBr",       "CC[O-]",  "CCOCC"),
    "sn1_hydrolyse":       ("CC(C)(C)Br", "O",       "CC(C)(C)O"),
    "e2_alkoholat":        ("CC(C)(C)Br", "CC[O-]",  "C=C(C)C"),
    "hx_addition":         ("CC=C",       "Br",      "CC(C)Br"),
}

#: Eingaben, fuer die bewusst KEINE Regel greifen darf
NON_CASES = [
    ("c1ccccc1", "CCCC"),   # Benzol + Butan: keine Reaktion hinterlegt
    ("CCO", "CCO"),         # zwei Alkohole ohne Katalysator
]


def canonical(smiles: str) -> str | None:
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol else None


def check_rule(key: str) -> list[str]:
    """Liefert die Liste der Fehlermeldungen fuer eine Regel (leer = bestanden)."""
    problems: list[str] = []
    rule = rule_by_key(key)
    educt_smiles, reagent_smiles, expected = CASES[key]

    result = predict_mechanism(educt_smiles, reagent_smiles)
    if result["status"] != "success":
        return [f"Status {result['status']}: {result.get('error_message', '')}"]

    pred = result["prediction"]

    if pred["rule_key"] != key:
        problems.append(f"falsche Regel gewaehlt: {pred['rule_key']} statt {key}")

    if canonical(pred["product_smiles"]) != canonical(expected):
        problems.append(
            f"Produkt {pred['product_smiles']} statt erwartet {canonical(expected)}"
        )

    # Bilanzen ueber den Gesamtzyklus
    start = [Chem.MolFromSmiles(educt_smiles), Chem.MolFromSmiles(reagent_smiles)]
    start += [Chem.MolFromSmiles(s) for s in rule.extra_species]
    end = [Chem.MolFromSmiles(pred["product_smiles"])]
    end += [Chem.MolFromSmiles(s) for s in pred["byproduct_smiles"]]

    if molecular_formula(start) != molecular_formula(end):
        problems.append(
            f"Massenbilanz verletzt: {molecular_formula(start)} -> {molecular_formula(end)}"
        )
    if total_charge(start) != total_charge(end):
        problems.append(
            f"Ladungsbilanz verletzt: {total_charge(start)} -> {total_charge(end)}"
        )

    for step in pred["pathway"]:
        if canonical(step["intermediate_smiles"]) is None:
            problems.append(
                f"Schritt {step['step']}: unlesbares Intermediat "
                f"{step['intermediate_smiles']}"
            )

    # Vertauschte Eingabe muss dasselbe Produkt liefern
    swapped = predict_mechanism(reagent_smiles, educt_smiles)
    if swapped["status"] != "success":
        problems.append("Rollentausch schlaegt fehl")
    elif canonical(swapped["prediction"]["product_smiles"]) != canonical(expected):
        problems.append("Rollentausch liefert ein anderes Produkt")

    return problems


def main() -> int:
    failures = 0

    print(f"Pruefe {len(RULES)} Regeln\n")
    missing = [rule.key for rule in RULES if rule.key not in CASES]
    if missing:
        print(f"  Ohne Testfall: {', '.join(missing)}\n")
        failures += len(missing)

    for rule in RULES:
        if rule.key not in CASES:
            continue
        problems = check_rule(rule.key)
        if problems:
            failures += 1
            print(f"  FEHLER  {rule.key}")
            for problem in problems:
                print(f"            {problem}")
        else:
            print(f"  ok      {rule.key:22s} {rule.name}")

    print("\nNegativtests (es darf keine Regel greifen)")
    for educt, reagent in NON_CASES:
        status = predict_mechanism(educt, reagent)["status"]
        if status == "no_match":
            print(f"  ok      {educt} + {reagent}")
        else:
            failures += 1
            print(f"  FEHLER  {educt} + {reagent}: Status {status} statt no_match")

    print("\nUngueltige Eingabe")
    status = predict_mechanism("XYZ", "CCO")["status"]
    if status == "invalid_input":
        print("  ok      unlesbares SMILES wird als invalid_input gemeldet")
    else:
        failures += 1
        print(f"  FEHLER  Status {status} statt invalid_input")

    print()
    if failures:
        print(f"{failures} Pruefung(en) fehlgeschlagen.")
        return 1
    print("Alle Pruefungen bestanden.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
