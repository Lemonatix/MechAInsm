"""
Deterministische Mechanismus-Engine fuer MechAInsm.

Die Engine fuehrt einen Reaktionsmechanismus als Folge elementarer Schritte aus.
Jeder Schritt ist eine atomgemappte Reaktions-SMARTS, die auf den aktuellen
Zustand (eine Liste koexistierender Spezies) angewendet wird.

Kernpunkt: RDKit verwirft bei RunReactants alle Fragmente, die von keinem
Reaktanten-Template getroffen werden. Der Zustand wird deshalb hier in Python
als Spezies-Liste gefuehrt; nicht umgesetzte Spezies werden explizit
weitergereicht statt sie RDKit zu ueberlassen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdMolDescriptors


@dataclass(frozen=True)
class Step:
    """Ein elementarer Mechanismus-Schritt."""
    description: str
    smarts: str


@dataclass(frozen=True)
class Rule:
    """Ein vollstaendiger Mechanismus fuer eine Reaktionsklasse."""
    key: str
    name: str
    reaction_type: str
    conditions: str
    educt_smarts: str
    reagent_smarts: str
    steps: tuple[Step, ...]
    educt_role: str = "Edukt"
    reagent_role: str = "Reagenz"
    note: str = ""
    #: True, wenn ein katalytisches Proton aufgenommen und spaeter wieder
    #: abgegeben wird (Massenbilanz nur ueber den Gesamtzyklus ausgeglichen).
    proton_catalysis: bool = False
    #: Zusaetzliche Spezies im Startzustand, z.B. ein zweites Loesungsmittel-
    #: molekuel, das ein Proton aufnimmt. Ohne sie waere die Bilanz unvollstaendig.
    extra_species: tuple[str, ...] = ()


class RuleError(RuntimeError):
    """Eine Regel liess sich nicht bis zum Ende ausfuehren."""


@lru_cache(maxsize=256)
def _pattern(smarts: str):
    pat = Chem.MolFromSmarts(smarts)
    if pat is None:
        raise RuleError(f"Ungueltiges SMARTS-Muster: {smarts}")
    return pat


@lru_cache(maxsize=256)
def _reaction(smarts: str):
    rxn = AllChem.ReactionFromSmarts(smarts)
    if rxn is None:
        raise RuleError(f"Ungueltige Reaktions-SMARTS: {smarts}")
    rxn.Initialize()
    return rxn


def _sanitized(mol):
    """Kopiert und sanitisiert ein Molekuel; None wenn chemisch unmoeglich."""
    try:
        copy = Chem.Mol(mol)
        Chem.SanitizeMol(copy)
        return copy
    except Exception:
        return None


def canonical(mol) -> str:
    return Chem.MolToSmiles(mol)


def _heavy_atoms(mol) -> int:
    return mol.GetNumHeavyAtoms()


def main_species(species: list) -> object:
    """Waehlt die Hauptspezies: meiste Schweratome, bei Gleichstand
    alphabetisch nach kanonischem SMILES (fuer Reproduzierbarkeit)."""
    return max(species, key=lambda m: (_heavy_atoms(m), canonical(m)))


def _index_options(rxn, species: list) -> list[list[int]]:
    """Fuer jedes Reaktanten-Template: welche Spezies passen darauf?"""
    options = []
    for i in range(rxn.GetNumReactantTemplates()):
        template = rxn.GetReactantTemplate(i)
        options.append([j for j, s in enumerate(species) if s.HasSubstructMatch(template)])
    return options


def _distinct_combinations(options: list[list[int]], prefix: tuple = ()):
    """Alle Zuordnungen Template -> Spezies-Index, ohne eine Spezies doppelt
    zu verbrauchen. Deterministische Reihenfolge (Index-Reihenfolge)."""
    if not options:
        yield prefix
        return
    for index in options[0]:
        if index in prefix:
            continue
        yield from _distinct_combinations(options[1:], prefix + (index,))


def apply_step(species: list, smarts: str) -> list:
    """Wendet einen Schritt auf den Zustand an und liefert den neuen Zustand.

    Nicht umgesetzte Spezies bleiben erhalten. Loest RuleError aus, wenn der
    Schritt auf diesem Zustand nicht anwendbar ist.
    """
    rxn = _reaction(smarts)
    options = _index_options(rxn, species)
    if any(not choices for choices in options):
        raise RuleError(f"Kein passender Reaktionspartner fuer Schritt: {smarts}")

    with rdBase.BlockLogs():
        for combo in _distinct_combinations(options):
            reactants = tuple(species[j] for j in combo)
            for product_set in rxn.RunReactants(reactants):
                sanitized = [_sanitized(p) for p in product_set]
                if any(p is None for p in sanitized):
                    continue
                spectators = [s for j, s in enumerate(species) if j not in combo]
                return sanitized + spectators

    raise RuleError(f"Schritt lieferte kein sanitisierbares Produkt: {smarts}")


def apply_step_tracked(species: list, smarts: str, next_uid: int):
    """Wie :func:`apply_step`, fuehrt aber die Atom-Identitaeten mit.

    Liefert ``(neuer_zustand, verbrauchte_edukte, reaktion, naechste_uid)``.
    Die verbrauchten Edukte werden mitgegeben, weil die Zuordnung der uids
    ueber die Template-Indizes der Reaktion laeuft.
    """
    from core.electron_flow import propagate_uids

    rxn = _reaction(smarts)
    options = _index_options(rxn, species)
    if any(not choices for choices in options):
        raise RuleError(f"Kein passender Reaktionspartner fuer Schritt: {smarts}")

    with rdBase.BlockLogs():
        for combo in _distinct_combinations(options):
            reactants = tuple(species[j] for j in combo)
            for product_set in rxn.RunReactants(reactants):
                sanitized = [_sanitized(p) for p in product_set]
                if any(p is None for p in sanitized):
                    continue
                next_uid = propagate_uids(sanitized, rxn, reactants, next_uid)
                spectators = [s for j, s in enumerate(species) if j not in combo]
                return sanitized + spectators, list(reactants), rxn, next_uid

    raise RuleError(f"Schritt lieferte kein sanitisierbares Produkt: {smarts}")


def molecular_formula(species: list) -> dict[str, int]:
    """Summenformel des Gesamtzustands als Element -> Anzahl (inkl. H)."""
    counts: dict[str, int] = {}
    for mol in species:
        with_hs = Chem.AddHs(mol)
        for atom in with_hs.GetAtoms():
            symbol = atom.GetSymbol()
            counts[symbol] = counts.get(symbol, 0) + 1
    return counts


def total_charge(species: list) -> int:
    return sum(Chem.GetFormalCharge(m) for m in species)


def matches(mol, smarts: str) -> bool:
    return mol.HasSubstructMatch(_pattern(smarts))


def run_rule(rule: Rule, educt, reagent) -> dict:
    """Fuehrt alle Schritte einer Regel aus und liefert das Ergebnis."""
    species = [educt, reagent]
    for smiles in rule.extra_species:
        extra = Chem.MolFromSmiles(smiles)
        if extra is None:
            raise RuleError(f"Ungueltige Zusatzspezies in Regel {rule.key}: {smiles}")
        species.append(extra)
    pathway = []

    for number, step in enumerate(rule.steps, start=1):
        species = apply_step(species, step.smarts)
        highlight = main_species(species)
        pathway.append({
            "step": number,
            "description": step.description,
            "intermediate_smiles": canonical(highlight),
            "state_smiles": ".".join(sorted(canonical(s) for s in species)),
        })

    product = main_species(species)
    product_smiles = canonical(product)
    byproducts = sorted(canonical(s) for s in species if s is not product)

    return {
        "rule_key": rule.key,
        "rule_name": rule.name,
        "reaction_type": rule.reaction_type,
        "conditions": rule.conditions,
        "product_smiles": product_smiles,
        "byproduct_smiles": byproducts,
        "pathway": pathway,
        "note": rule.note,
    }
