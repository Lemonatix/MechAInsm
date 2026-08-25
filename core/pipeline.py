"""
Baut aus einem Eduktpaar den vollstaendigen, gezeichneten Mechanismus.

Verbindet die drei Ebenen: Chemie (core.reactions / core.engine),
Elektronenfluss (core.electron_flow) und Darstellung (core.draw).

Die Pfeile eines Schrittes gehoeren auf das Bild des Zustands *davor* -- sie
zeigen die Elektronenbewegung, die zum naechsten Zustand fuehrt. Genau so
werden Mechanismen in Lehrbuechern und in ChemDraw gesetzt.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from rdkit import Chem, rdBase

from core.draw import render
from core.electron_flow import assign_uids, derive_arrows
from core.engine import RuleError, apply_step_tracked, main_species, matches
from core.reactions import RULES


def _parse(smiles: str) -> Optional[Chem.Mol]:
    if not smiles or not smiles.strip():
        return None
    with rdBase.BlockLogs():
        return Chem.MolFromSmiles(smiles.strip())


def _find_rule(educt, reagent):
    for rule in RULES:
        for first, second, swapped in ((educt, reagent, False), (reagent, educt, True)):
            if matches(first, rule.educt_smarts) and matches(second, rule.reagent_smarts):
                return rule, first, second, swapped
    return None, None, None, False


def build_mechanism(edukt_smiles: str, reagenz_smiles: str,
                    dark_mode: bool = True, show_lone_pairs: bool = True,
                    label_scale: float = 1.0) -> Dict:
    """Liefert Regel, Schritte mit SVG und Pfeilen sowie Produkt und Nebenprodukte."""
    educt, reagent = _parse(edukt_smiles), _parse(reagenz_smiles)
    if educt is None or reagent is None:
        missing = [name for name, mol in (("Edukt", educt), ("Reagenz", reagent))
                   if mol is None]
        return {"status": "invalid_input",
                "error_message": f"SMILES nicht lesbar: {' und '.join(missing)}."}

    rule, first, second, swapped = _find_rule(educt, reagent)
    if rule is None:
        return {"status": "no_match",
                "error_message": ("Fuer diese Kombination ist kein Mechanismus "
                                  "hinterlegt."),
                "supported": [r.name for r in RULES]}

    species: List[Chem.Mol] = [first, second]
    for extra in rule.extra_species:
        molecule = _parse(extra)
        if molecule is not None:
            species.append(molecule)
    next_uid = assign_uids(species)

    steps: List[Dict] = []
    reference: Optional[Chem.Mol] = None

    try:
        for number, step in enumerate(rule.steps, start=1):
            before = [Chem.Mol(m) for m in species]
            species, _used, _rxn, next_uid = apply_step_tracked(
                species, step.smarts, next_uid)
            arrows = derive_arrows(before, species)
            svg, reference = render(before, arrows, dark_mode=dark_mode,
                                    reference=reference,
                                    show_lone_pairs=show_lone_pairs,
                                    label_scale=label_scale)
            steps.append({
                "step": number,
                "description": step.description,
                "svg": svg,
                "arrow_count": len(arrows),
                "state_smiles": ".".join(sorted(Chem.MolToSmiles(m) for m in before)),
            })
    except RuleError as exc:
        return {"status": "error",
                "error_message": f"Regel '{rule.name}' brach ab: {exc}"}

    # Endzustand ohne Pfeile
    final_svg, _ = render(species, (), dark_mode=dark_mode, reference=reference,
                          show_lone_pairs=show_lone_pairs, label_scale=label_scale)
    product = main_species(species)

    return {
        "status": "success",
        "rule_name": rule.name,
        "reaction_type": rule.reaction_type,
        "conditions": rule.conditions,
        "note": rule.note,
        "roles_swapped": swapped,
        "steps": steps,
        "final_svg": final_svg,
        "product_smiles": Chem.MolToSmiles(product),
        "byproduct_smiles": sorted(Chem.MolToSmiles(m) for m in species if m is not product),
    }
