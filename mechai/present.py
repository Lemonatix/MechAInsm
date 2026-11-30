"""
Aufbereitung eines vorhergesagten Mechanismus fuer die Oberflaeche:
Elementarschritte mit Titel, Beschreibung, gezeichneten Pfeilen und Produkt.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from rdkit import Chem, rdBase

from core.draw import render
from core.scheme import ReactionArrow, compose
from core.electron_flow import Anchor, Arrow
from core.engine import RuleError, matches
from core.reactions import RULES
from mechai.predictor import (MechAI, Pathway, main_fragment, neutral_smiles,
                              split_steps)
from mechai.state import MechState, Move, MoveError, bond_key, canonical_smiles

_NAMES = {"H": "Wasserstoff", "C": "Kohlenstoff", "N": "Stickstoff", "O": "Sauerstoff",
          "S": "Schwefel", "P": "Phosphor", "F": "Fluor", "Cl": "Chlor", "Br": "Brom",
          "I": "Iod", "B": "Bor", "Al": "Aluminium", "Li": "Lithium", "Na": "Natrium",
          "K": "Kalium", "Mg": "Magnesium", "Si": "Silicium", "Zn": "Zink"}

#: Lesbare Namen der Mechanismusklassen (Datensatz + eigene Regeln)
_CLASS_NAMES = {rule.key: rule.name for rule in RULES}
_CLASS_NAMES.update({
    "SN2": "SN2-Substitution", "SN1": "SN1-Substitution",
    "SN2_alcohol(thiol)": "SN2 mit Alkohol/Thiol",
    "SN2_with_tosylate": "SN2 an Tosylat",
    "DCC_condensation": "Amid-/Esterkupplung (Carbodiimid)",
    "nucleophilic_attack_to_(thio)carbonyl_or_sulfonyl":
        "Nucleophiler Angriff an Carbonyl/Sulfonyl",
    "alcohol_attack_to_carbonyl_or_sulfonyl": "Alkohol-Angriff an Carbonyl/Sulfonyl",
    "Boc_deprotection": "Boc-Entschuetzung", "Cbz_deprotection": "Cbz-Entschuetzung",
    "reductive_amination": "Reduktive Aminierung", "carbonyl_reduction": "Carbonylreduktion",
    "ester_reduction": "Esterreduktion", "imine_formation": "Iminbildung",
    "aldol_condensation": "Aldolkondensation", "Grignard": "Grignard-Reaktion",
    "Wittig": "Wittig-Reaktion", "Mitsunobu": "Mitsunobu-Reaktion",
    "Swern_oxidation": "Swern-Oxidation", "Jones_oxidation": "Jones-Oxidation",
    "base_cat_ester_hydrolysis": "Basische Esterhydrolyse",
    "SNAr(ortho)": "SNAr (ortho-aktiviert)", "SNAr(para)": "SNAr (para-aktiviert)",
    "O_demethylation": "O-Demethylierung",
    "Friedel_Crafts_acylation": "Friedel-Crafts-Acylierung",
    "grignard_bildung": "Grignard-Bildung (Einelektronenübertragung)",
    "radikalische_halogenierung": "Radikalische Halogenierung",
})


def class_name(key: str) -> str:
    return _CLASS_NAMES.get(key, key.replace("_", " "))


# ----------------------------------------------------------------- Texte

def _name(state: MechState, uid: int) -> str:
    return f"{state.symbols[uid]}-Atom"


def _describe_radical(state: MechState, move: Move) -> Tuple[str, str]:
    if move.kind == "set" and move.source_bond is not None:
        a, b = move.source_bond
        return "set", (f"Einelektronenübertragung: Die {state.symbols[a]}–{state.symbols[b]}-"
                       f"Bindung gibt ein Elektron an das {_name(state, move.target)} ab; "
                       f"es entsteht ein Radikalkation.")
    if move.kind == "set":
        return "set", (f"Einelektronenübertragung: Das {_name(state, move.source_atom)} gibt "
                       f"ein Elektron an das {_name(state, move.target)} ab.")
    if move.kind == "homolysis":
        a, b = move.source_bond
        return "homolysis", (f"Die {state.symbols[a]}–{state.symbols[b]}-Bindung bricht "
                             f"homolytisch; jedes Atom behält ein Elektron (Radikale).")
    if move.kind == "combine":
        return "combine", (f"Die Radikale am {_name(state, move.source_atom)} und am "
                           f"{_name(state, move.target)} vereinigen sich zu einer Bindung.")
    b, c = move.target_bond
    if state.symbols[b] == "H":
        return "abstraction", (f"Das Radikal am {_name(state, move.source_atom)} abstrahiert "
                               f"ein H-Atom vom {_name(state, c)}; dort entsteht ein Radikal.")
    return "radical_add", (f"Das Radikal am {_name(state, move.source_atom)} greift das "
                           f"{_name(state, b)} an; das ungepaarte Elektron wandert zum "
                           f"{_name(state, c)}.")


def _describe_move(state: MechState, move: Move) -> Tuple[str, str]:
    """(Kategorie, Satz) fuer einen Pfeil im Zustand vor dem Pfeil."""
    if move.kind != "pair":
        return _describe_radical(state, move)
    c = move.target
    if move.source_bond is None:
        s = move.source_atom
        if state.symbols[c] == "H":
            parent = [n for n in state.neighbors(c) if n != s]
            src = f" vom {_name(state, parent[0])}" if parent else ""
            return "proton", (f"Das {_name(state, s)} nimmt mit einem freien Elektronenpaar "
                              f"ein Proton{src} auf.")
        if state.order(s, c) > 0:
            return "pi", (f"Ein freies Elektronenpaar am {_name(state, s)} bildet eine "
                          f"Mehrfachbindung zum {_name(state, c)}.")
        charge = ", negativ geladen," if state.charges[s] < 0 else ""
        return "attack", (f"Das freie Elektronenpaar am {_name(state, s)}{charge} greift "
                          f"das {_name(state, c)} nucleophil an; eine neue Bindung entsteht.")

    a, b = move.source_bond
    order = state.order(a, b)
    sep = "=" if order == 2 else "≡" if order == 3 else "–"
    bond = f"{state.symbols[a]}{sep}{state.symbols[b]}"
    if c == b:
        if state.symbols[a] == "H":
            return "proton_leave", ""
        if order > 1:
            return "pi_break", (f"Die π-Elektronen der {bond}-Bindung klappen zum "
                                f"{_name(state, b)} um.")
        return "leave", (f"Die {bond}-Bindung bricht heterolytisch; das {_name(state, b)} "
                         f"behält das Elektronenpaar und verlässt das Molekül als Abgangsgruppe.")
    if state.symbols[b] == "H" and state.symbols[a] != "H":
        return "hydride", (f"Hydridübertragung: Das H-Atom wandert mit dem "
                           f"Bindungselektronenpaar vom {_name(state, a)} zum {_name(state, c)}.")
    if order > 1:
        return "pi_attack", (f"Die π-Elektronen der {bond}-Bindung greifen das "
                             f"{_name(state, c)} an.")
    return "shift", (f"Das Elektronenpaar der {bond}-Bindung verschiebt sich und bildet "
                     f"eine Bindung zwischen {_name(state, b)} und {_name(state, c)}.")


_TITLES = [
    ({"set"}, "Einelektronenübertragung (SET)"),
    ({"homolysis", "combine"}, "Fragmentierung und Radikalkombination"),
    ({"homolysis"}, "Homolyse (Radikalbildung)"),
    ({"abstraction"}, "H-Abstraktion"),
    ({"radical_add"}, "Radikalische Addition"),
    ({"combine"}, "Radikalkombination"),
    ({"proton"}, "Protonenübertragung"),
    ({"hydride"}, "Hydridübertragung"),
    ({"attack", "leave"}, "Nucleophile Substitution"),
    ({"attack", "pi_break"}, "Nucleophile Addition"),
    ({"pi", "leave"}, "Eliminierung der Abgangsgruppe"),
    ({"pi_attack"}, "Elektrophiler Angriff"),
    ({"attack"}, "Nucleophiler Angriff"),
    ({"leave"}, "Heterolytische Bindungsspaltung"),
    ({"pi", "shift"}, "Umlagerung der Elektronen"),
]


def describe_step(state: MechState, moves: Sequence[Move]) -> Tuple[str, str]:
    kinds = []
    sentences = []
    current = state
    for move in moves:
        kind, text = _describe_move(current, move)
        kinds.append(kind)
        if text:
            sentences.append(text)
        try:
            current = current.apply(move)
        except MoveError:
            break
    kind_set = set(kinds) - {"proton_leave"}
    title = "Elementarschritt"
    if kind_set == {"proton"}:
        title = "Protonenübertragung"
    else:
        for needed, name in _TITLES:
            if needed <= kind_set:
                title = name
                break
    if "proton" in kind_set and title != "Protonenübertragung":
        title += " mit Protonenübertragung"
    return title, " ".join(sentences)


# ----------------------------------------------------------------- Zeichnung

def arrows_for(state: MechState, moves: Sequence[Move]) -> List[Arrow]:
    arrows = []
    for move in moves:
        c = move.target
        if move.kind == "set" and move.source_bond is not None:
            bond = Anchor(tuple(sorted(move.source_bond)))
            arrows.append(Arrow(bond, Anchor((c,)), "attack", half=True))
        elif move.kind == "set":
            arrows.append(Arrow(Anchor((move.source_atom,)), Anchor((c,)), "attack", half=True))
        elif move.kind == "homolysis":
            a, b = move.source_bond
            bond = Anchor(tuple(sorted((a, b))))
            arrows.append(Arrow(bond, Anchor((a,)), "break", half=True))
            arrows.append(Arrow(bond, Anchor((b,)), "break", half=True))
        elif move.kind == "combine":
            # Die Partner stehen oft in getrennten Molekuelen weit auseinander;
            # die Mitte zwischen ihnen laege dann irgendwo in der Struktur.
            # Jeder Fischhaken zeigt deshalb auf den Partner.
            s = move.source_atom
            arrows.append(Arrow(Anchor((s,)), Anchor((c,)), "attack", half=True))
            arrows.append(Arrow(Anchor((c,)), Anchor((s,)), "attack", half=True))
        elif move.kind == "radical_attack":
            s = move.source_atom
            b, other = move.target_bond
            old_bond = Anchor(tuple(sorted((b, other))))
            arrows.append(Arrow(Anchor((s,)), Anchor((b,)), "attack", half=True))
            arrows.append(Arrow(old_bond, Anchor((s,)), "attack", half=True))
            arrows.append(Arrow(old_bond, Anchor((other,)), "break", half=True))
        elif move.source_bond is None:
            s = move.source_atom
            target = Anchor(tuple(sorted((s, c)))) if state.order(s, c) else Anchor((c,))
            arrows.append(Arrow(Anchor((s,)), target, "attack"))
        else:
            a, b = move.source_bond
            source = Anchor(tuple(sorted((a, b))))
            if c == b:
                arrows.append(Arrow(source, Anchor((b,)), "break"))
            elif state.order(b, c):
                arrows.append(Arrow(source, Anchor(tuple(sorted((b, c)))), "attack"))
            else:
                # Neue Bindung, oft zu einem anderen Molekuel: Pfeil auf das
                # angegriffene Atom (die Mitte laege irgendwo dazwischen)
                arrows.append(Arrow(source, Anchor((c,)), "attack"))
    return arrows


def _involved(moves: Sequence[Move]) -> Set[int]:
    out: Set[int] = set()
    for move in moves:
        out.add(move.target)
        if move.source_atom is not None:
            out.add(move.source_atom)
        if move.source_bond is not None:
            out.update(move.source_bond)
        if move.target_bond is not None:
            out.update(move.target_bond)
    return out


def render_smiles(smiles: str, dark_mode: bool = True) -> str:
    try:
        state = MechState.from_smiles(smiles)
    except MoveError:
        return ""
    svg, _ = render(state.species(keep=()), (), dark_mode=dark_mode, show_lone_pairs=False)
    return svg


# ----------------------------------------------------------------- Schema

_SHORT = {"[Br-]": "Br-", "[Cl-]": "Cl-", "[I-]": "I-", "[F-]": "F-", "O": "H2O",
          "[OH-]": "HO-", "Cl": "HCl", "Br": "HBr", "I": "HI", "[OH3+]": "H3O+",
          "CO": "MeOH", "CCO": "EtOH", "C[O-]": "MeO-", "CC[O-]": "EtO-",
          "CC(C)(C)[O-]": "tBuO-", "CC(C)O": "iPrOH", "[Na+]": "Na+", "[Li+]": "Li+",
          "[K+]": "K+", "N": "NH3", "[NH4+]": "NH4+", "O=C=O": "CO2", "[H+]": "H+",
          "CC(=O)O": "AcOH", "CC(=O)[O-]": "AcO-", "O=S(=O)(O)O": "H2SO4",
          "O=P(Cl)(Cl)Cl": "POCl3", "ClP(Cl)(Cl)(Cl)Cl": "PCl5", "Cl[Al](Cl)Cl": "AlCl3",
          "Cl[Al-](Cl)(Cl)Cl": "AlCl4-", "O=NO": "HNO2", "O=N[O-]": "NO2-",
          "BrC(Br)Br": "CHBr3", "ClC(Cl)Cl": "CHCl3", "OI": "HOI", "CI": "MeI", "CCI": "EtI",
          "[Mg]": "Mg", "O[Mg]Br": "MgBrOH", "[Cu]": "Cu", "I[Cu]": "CuI",
          "[AlH3]": "AlH3", "[Li+]": "Li+"}


def short_label(smiles: str) -> str:
    """Kurzform fuer Reagenzien/Nebenprodukte am Reaktionspfeil."""
    key = canonical_smiles(smiles) or smiles
    for raw, label in _SHORT.items():
        if canonical_smiles(raw) == key:
            return label
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(key)
    if mol is not None and mol.GetNumHeavyAtoms() <= 6:
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        formula = CalcMolFormula(mol)
        return formula
    return key


_UMLAUT_WORDS = {"Rueckfluss": "Rückfluss", "waessrig": "wässrig", "Loesung": "Lösung",
                 "Loesungsmittel": "Lösungsmittel", "erhoehte": "erhöhte",
                 "Saeure": "Säure", "stoechiometrisch": "stöchiometrisch",
                 "Erwaermen": "Erwärmen", "Ueberschuss": "Überschuss",
                 "Aminueberschuss": "Aminüberschuss", "trockenem": "trockenem"}


def display_text(text: str) -> str:
    """Umlaute fuer die Anzeige (die Regeltexte sind ASCII)."""
    for plain, nice in _UMLAUT_WORDS.items():
        text = re.sub(rf"\b{plain}\b", nice, text)
    return text


def _drawn_species(state: MechState, frags: Sequence[Set[int]], keep: Set[int]):
    return [state.subset(f).to_mol(keep=keep) for f in frags]


def build_scheme(path: Pathway, edukt_atoms: Set[int], dark_mode: bool,
                 show_lone_pairs: bool, conditions: str = "",
                 workup_product: Optional[str] = None, stereo=None) -> str:
    """Ein Reaktionsschema wie in ChemDraw: je Elementarschritt ein Zustand mit
    Elektronenpfeilen, dazwischen Reaktionspfeile; abgespaltene Teilchen
    stehen als "– X" unter dem Pfeil."""
    steps = split_steps(path)
    svgs: List[str] = []
    labels: List[ReactionArrow] = []
    reference = None
    drawn_atoms: Set[int] = set()

    def later_involved(from_step: int) -> Set[int]:
        out: Set[int] = set()
        for i, j in steps[from_step:]:
            out |= _involved(path.moves[i:j])
        return out

    def leaving(state: MechState, chosen: Sequence[Set[int]], future: Set[int]) -> List[str]:
        out = []
        for frag in state.fragments():
            if frag in chosen or not (frag & drawn_atoms) or (frag & future):
                continue
            out.append(short_label(state.subset_smiles(frag)))
        return out

    from mechai.stereo import apply_to

    def with_stereo(index: int) -> MechState:
        return apply_to(path.states[index], stereo, index) if stereo else path.states[index]

    for number, (i, j) in enumerate(steps):
        state = with_stereo(i)
        moves = path.moves[i:j]
        involved = _involved(moves)
        main = main_fragment(state, edukt_atoms)
        chosen = [f for f in state.fragments() if f & involved or f == main]
        chosen.sort(key=min)
        if number > 0:
            gone = leaving(state, chosen, later_involved(number))
            labels.append(ReactionArrow(below=" ".join(f"– {g}" for g in gone)))
        species = _drawn_species(state, chosen, involved)
        svg, reference = render(species, arrows_for(state, moves), dark_mode=dark_mode,
                                reference=reference, show_lone_pairs=show_lone_pairs)
        svgs.append(svg)
        drawn_atoms = set().union(*chosen)

    final = with_stereo(len(path.states) - 1)
    main = main_fragment(final, edukt_atoms)
    gone = leaving(final, [main], set())
    labels.append(ReactionArrow(below=" ".join(f"– {g}" for g in gone)))
    svg, reference = render(_drawn_species(final, [main], set()), (), dark_mode=dark_mode,
                            reference=reference, show_lone_pairs=show_lone_pairs)
    svgs.append(svg)

    if workup_product:
        labels.append(ReactionArrow(above="H2O", below="Aufarbeitung"))
        svgs.append(render_smiles(workup_product, dark_mode=dark_mode))

    if conditions and labels:
        labels[0].above = conditions
    return compose(svgs, labels, dark_mode=dark_mode)


def neutral_stereo_smiles(state: MechState, frag: Set[int]) -> str:
    """Hauptprodukt mit Stereochemie, Protonierungszustand ausgeglichen."""
    smi = state.stereo_smiles(frag)
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return smi
        try:
            from rdkit.Chem.MolStandardize import rdMolStandardize
            mol = rdMolStandardize.Uncharger().uncharge(mol)
            for atom in mol.GetAtoms():
                if atom.GetFormalCharge() > 0 and atom.GetTotalNumHs() > 0 \
                        and atom.GetSymbol() in ("N", "O", "S", "P"):
                    atom.SetNumExplicitHs(atom.GetTotalNumHs() - atom.GetFormalCharge())
                    atom.SetFormalCharge(0)
                    atom.SetNoImplicit(True)
            Chem.SanitizeMol(mol)
        except Exception:
            return smi
        return Chem.MolToSmiles(mol)


# ----------------------------------------------------------------- Regeln

def _rule_for(educt: Chem.Mol, reagent: Chem.Mol):
    for rule in RULES:
        for first, second in ((educt, reagent), (reagent, educt)):
            if matches(first, rule.educt_smarts) and matches(second, rule.reagent_smarts):
                return rule, first, second
    return None, None, None


def rule_pathway(edukt: str, reagenz: str) -> Tuple[Optional[object], Optional[Pathway]]:
    """Mechanismus aus der Regelbibliothek (Pruefer und Rueckfallebene)."""
    from mechai.data_rules import run_rule
    with rdBase.BlockLogs():
        educt, reagent = Chem.MolFromSmiles(edukt), Chem.MolFromSmiles(reagenz)
    if educt is None or reagent is None:
        return None, None
    rule, first, second = _rule_for(educt, reagent)
    if rule is None:
        return None, None
    try:
        example = run_rule(rule, first, second)
    except (MoveError, RuleError, ValueError, RuntimeError):
        return rule, None
    states = [example.state]
    for move in example.moves:
        states.append(states[-1].apply(move))
    return rule, Pathway(example.moves, states, 0.0, origin="rules")


# ----------------------------------------------------------------- Gesamt

def predict(edukt: str, reagenz: str, dark_mode: bool = True,
            show_lone_pairs: bool = False, beam_width: int = 8, zusatz: str = "") -> Dict:
    """Mechanismus aus Edukt, Reagenz und optionalen Zusaetzen (Katalysator,
    Hilfsbase, Wasser zur Aufarbeitung; mehrere durch '.' getrennt)."""
    edukt, reagenz, zusatz = edukt.strip(), reagenz.strip(), (zusatz or "").strip()
    try:
        start = MechState.from_smiles(edukt, reagenz, zusatz)
    except MoveError as exc:
        return {"status": "invalid_input", "error_message": str(exc)}

    rule, rule_path = rule_pathway(edukt, reagenz)
    ai = MechAI.get() if MechAI.available() else None

    # Saeurekatalysierte Reaktionen brauchen eine Protonenquelle. Steht keine
    # in der Eingabe, wird -- wie in der Regel hinterlegt -- H3O+ ergaenzt.
    added_catalyst = None
    if rule is not None and rule.proton_catalysis and "+" not in edukt + reagenz + zusatz:
        added_catalyst = "[OH3+]"
        start = MechState.from_smiles(edukt, reagenz, zusatz, added_catalyst)

    paths: List[Pathway] = []
    classes: List[Tuple[str, float]] = []
    if ai is not None:
        paths = ai.search(start, beam_width=beam_width)
        classes = ai.classify(start)

    # Regel-Mechanismus nutzt eigene uids; Edukt-Atome sind dort die ersten
    if not paths and rule_path is not None:
        paths = [rule_path]
    if not paths:
        return {"status": "no_match",
                "error_message": ("Das Modell fand keinen vollstaendigen, valenzkorrekten "
                                  "Mechanismus, und keine Regel passt auf diese Kombination."),
                "classes": [(class_name(k), p) for k, p in classes]}

    best = paths[0]
    # uids: zuerst die Schweratome des Edukts, dann die des Reagenzes, dann alle H
    with rdBase.BlockLogs():
        edukt_heavy = Chem.MolFromSmiles(edukt).GetNumAtoms()
    edukt_atoms = set(range(edukt_heavy))
    if best.origin == "rules":
        edukt_atoms = {u for u in best.states[0].uids if u < 1_000_000}

    # Wahrscheinlichkeiten der gefundenen Alternativen relativ zueinander
    import math
    top = paths[:5]
    norm = sum(math.exp(p.logp - top[0].logp) for p in top)
    alternatives = []
    for p in top:
        frag = main_fragment(p.final, edukt_atoms)
        alternatives.append({
            "product_smiles": neutral_smiles(p.final.subset_smiles(frag)),
            "share": math.exp(p.logp - top[0].logp) / norm,
            "arrows": len(p.moves),
        })

    steps = []
    for number, (i, j) in enumerate(split_steps(best), start=1):
        state = best.states[i]
        moves = best.moves[i:j]
        title, text = describe_step(state, moves)
        steps.append({"step": number, "name": title, "description": text,
                      "arrow_count": len(moves), "state_smiles": state.smiles()})

    final = best.final
    frag = main_fragment(final, edukt_atoms)
    product_raw = final.subset_smiles(frag)
    product = neutral_smiles(product_raw)
    workup = product if canonical_smiles(product_raw) != canonical_smiles(product) else None
    conditions = ""
    from mechai.data_radicals import CONDITIONS as RADICAL_CONDITIONS
    if classes and classes[0][0] in RADICAL_CONDITIONS and any(m.is_radical for m in best.moves):
        conditions = RADICAL_CONDITIONS[classes[0][0]]
    if rule is not None:
        conditions = display_text(", ".join(part.strip()
                                            for part in rule.conditions.split(",")[:2]))
    from mechai.oclab import lookup
    practical = lookup(edukt, reagenz, zusatz)
    if practical is not None:
        conditions = practical.conditions
    # Stereochemie: Regeln je Elementarschritt, Seitenwahl aus der 3D-Struktur
    from mechai.stereo import apply_to, assign
    outcomes = assign(best, split_steps(best))
    last = len(best.states) - 1
    stereo_products: Dict[str, float] = {}
    for outcome in outcomes:
        fin = apply_to(best.final, outcome, last)
        smi = neutral_stereo_smiles(fin, main_fragment(fin, edukt_atoms))
        stereo_products[smi] = stereo_products.get(smi, 0.0) + outcome.share
    top = outcomes[0] if outcomes else None
    if workup and top is not None:
        fin = apply_to(best.final, top, last)
        workup = neutral_stereo_smiles(fin, main_fragment(fin, edukt_atoms))
    racemic = bool(outcomes) and all(o.racemic_choices > 0 for o in outcomes) and len(outcomes) > 1
    scheme_svg = build_scheme(best, edukt_atoms, dark_mode, show_lone_pairs,
                              conditions=conditions, workup_product=workup, stereo=top)
    byproducts = sorted(canonical_smiles(final.subset_smiles(f)) or ""
                        for f in final.fragments() if f != frag)

    rule_check = None
    if rule is not None:
        agrees = None
        if rule_path is not None:
            rfrag = main_fragment(rule_path.final,
                                  {u for u in rule_path.states[0].uids if u < 1_000_000})
            agrees = neutral_smiles(rule_path.final.subset_smiles(rfrag)) == product
        rule_check = {"rule_name": rule.name, "agrees": agrees,
                      "conditions": rule.conditions, "note": rule.note}

    return {
        "status": "success",
        "origin": best.origin,
        "model_metadata": {
            "name": "MechAI" if best.origin == "model" else "Regelbibliothek (Rueckfall)",
            "description": "Graph-Netz, Pfeil-fuer-Pfeil-Vorhersage, trainiert auf "
                           "mech-USPTO-31k und der eigenen Regelbibliothek",
        },
        "classes": [(class_name(k), p) for k, p in classes],
        "confidence": alternatives[0]["share"] if best.origin == "model" else 1.0,
        "sequence_probability": math.exp(best.logp) if best.origin == "model" else 1.0,
        "steps": steps,
        "scheme_svg": scheme_svg,
        "stereo_products": sorted(stereo_products.items(), key=lambda kv: -kv[1]),
        "stereo_racemic": racemic,
        "stereo_relative": bool(top and top.relative),
        "product_smiles": product,
        "product_raw_smiles": canonical_smiles(product_raw) or product_raw,
        "byproduct_smiles": [b for b in byproducts if b],
        "alternatives": alternatives,
        "rule_check": rule_check,
        "added_catalyst": added_catalyst,
        "practical": (f"{practical.key} – {practical.title}" if practical else None),
        "arrow_count": len(best.moves),
    }
