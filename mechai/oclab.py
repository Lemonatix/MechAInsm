"""
Referenz-Mechanismen aus dem OC-Praktikum (Repository OC-lab, Branches P1-P14,
Zeichnungen ``drawings/P*_M.pdf``). P11 hat keinen Mechanismus.

Jeder Eintrag enthaelt
- die Eingabe wie in der App: Edukt, Reagenz, Zusatz (atomgemappte SMILES;
  aromatische Ringe, an denen Pfeile ansetzen, in Kekule-Schreibweise),
- die Pfeilfolge nach der Zeichnung in der Notation von mech-USPTO-31k
  (``n`` Atom/freies Paar, ``n.1`` ein H an Atom n, ``[a, b]`` Bindung) plus
  Einelektronen-Pfeile als ``(Quelle, Ziel, Art)``,
- das erwartete Hauptprodukt und die Reaktionsbedingungen,
- Varianten mit anderen Substraten (gleiche Mapping-Nummern), die als
  Trainingsdaten dienen. Die erste Variante ist das Original aus dem Praktikum;
  sie bleibt als Test zurueckgehalten.

Abweichungen von den Zeichnungen, wo das Modell (noch) nichts anderes kann:
- Stereochemie wird nicht in der Pfeilfolge kodiert, sondern von
  mechai/stereo.py je Schritt bestimmt (P8: Isoborneol/Borneol),
- Partialladungen (δ+/δ-) als echte Formalladungen eines Lewis-Addukts,
- konzertierte Schritte als Folge einzelner Pfeile,
- P10: Addition ueber einen Vierring statt des dimeren Sechsring-Uebergangszustands,
- P7: CAN als vier Ce(IV)-Ionen plus Nitrat.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from rdkit import Chem, rdBase

from mechai.data_uspto import MechExample, _Resolver, _to_move
from mechai.state import MechState, Move, MoveError, canonical_smiles


@dataclass
class Variant:
    edukt: str
    reagenz: str
    zusatz: str = ""


@dataclass
class Practical:
    key: str
    title: str
    conditions: str
    arrows: list
    product: str                       # Hauptprodukt der Originalvariante
    variants: List[Variant] = field(default_factory=list)

    @property
    def original(self) -> Variant:
        return self.variants[0]


def _p(key, title, conditions, arrows, product, variants):
    return Practical(key, title, conditions, arrows, product,
                     [Variant(*v) for v in variants])


PRACTICALS: List[Practical] = [
    _p("P1", "Friedel-Crafts-Acylierung", "AlCl3, DCM",
       [(4, 10), ([2, 4], 4),                       # Acylium-Ion + AlCl4-
        ([31, 32], 2),                              # Angriff des Aromaten (σ-Komplex)
        (11, 32.1), ([32.1, 32], 31), ([10, 11], 11)],   # Rearomatisierung, - HCl
       "CC(=O)c1ccc(C)cc1C",
       [("[CH3:30][C:31]1=[CH:32][CH:33]=[CH:34][C:35]([CH3:36])=[CH:37]1",
         "C[C:2](=[O:3])[Cl:4]", "[Cl:11][Al:10]([Cl:12])[Cl:13]"),
        ("[CH3:30][C:31]1=[CH:32][CH:33]=[CH:34][C:35]([CH3:36])=[CH:37]1",
         "CC[C:2](=[O:3])[Cl:4]", "[Cl:11][Al:10]([Cl:12])[Cl:13]"),
        ("[CH3:30][C:31]1=[CH:32][CH:33]=[CH:34][C:35]([CH3:36])=[CH:37]1",
         "CC(C)[C:2](=[O:3])[Cl:4]", "[Cl:11][Al:10]([Cl:12])[Cl:13]"),
        ("[CH3:30][C:31]1=[CH:32][CH:33]=[CH:34][C:35]([CH3:36])=[CH:37]1",
         "C1=CC=C(C=C1)[C:2](=[O:3])[Cl:4]", "[Cl:11][Al:10]([Cl:12])[Cl:13]"),
        ("[CH3:30][C:31]1=[CH:32][CH:33]=[CH:34][C:35]([CH2:36]C)=[CH:37]1",
         "C[C:2](=[O:3])[Cl:4]", "[Cl:11][Al:10]([Cl:12])[Cl:13]"),
        ("[CH3:30][C:31]1=[CH:32][CH:33]=[CH:34][C:35]([CH3:36])=[CH:37]1",
         "CCCC[C:2](=[O:3])[Cl:4]", "[Cl:11][Al:10]([Cl:12])[Cl:13]")]),

    _p("P2", "Dichlorcarben-Addition an Styrol", "NaOH, TEBA, 50 °C",
       [(10, 2.1), ([2.1, 2], 2),                   # Deprotonierung von CHCl3
        ([2, 4], 4),                                # α-Eliminierung -> :CCl2
        ([22, 21], 2), (2, 22)],                    # [2+1]-Cycloaddition
       "ClC1(Cl)CC1c1ccccc1",
       [("[CH2:21]=[CH:22]C1=CC=CC=C1", "[Cl:1][CH:2]([Cl:3])[Cl:4]", "[OH-:10]"),
        ("[CH2:21]=[CH:22]C1=CC=C(C)C=C1", "[Cl:1][CH:2]([Cl:3])[Cl:4]", "[OH-:10]"),
        ("[CH2:21]=[CH:22]CCCC", "[Cl:1][CH:2]([Cl:3])[Cl:4]", "[OH-:10]"),
        ("[CH2:21]=[CH:22]C1=CC=C(Cl)C=C1", "[Cl:1][CH:2]([Cl:3])[Cl:4]", "[OH-:10]"),
        ("[CH2:21]=[C:22](C)C1=CC=CC=C1", "[Cl:1][CH:2]([Cl:3])[Cl:4]", "[OH-:10]"),
        ("[CH2:21]=[CH:22]C(C)(C)C", "[Cl:1][CH:2]([Cl:3])[Cl:4]", "[OH-:10]")]),

    _p("P3", "Phosphoniumsalz (SN2)", "Toluol, 115 °C",
       [(1, 11), ([11, 12], 12)],
       "c1ccc(C[P+](c2ccccc2)(c2ccccc2)c2ccccc2)cc1",
       [("[P:1](C1=CC=CC=C1)(C1=CC=CC=C1)C1=CC=CC=C1", "[CH2:11]([Br:12])C1=CC=CC=C1"),
        ("[P:1](C1=CC=CC=C1)(C1=CC=CC=C1)C1=CC=CC=C1", "[CH3:11][Br:12]"),
        ("[P:1](C1=CC=CC=C1)(C1=CC=CC=C1)C1=CC=CC=C1", "[CH2:11]([Br:12])C"),
        ("[P:1](C1=CC=CC=C1)(C1=CC=CC=C1)C1=CC=CC=C1", "[CH2:11]([Br:12])C=C"),
        ("[P:1](C1=CC=CC=C1)(C1=CC=CC=C1)C1=CC=CC=C1", "[CH2:11]([Br:12])C1=CC=C(C)C=C1"),
        ("[P:1](CCCC)(CCCC)CCCC", "[CH2:11]([Br:12])C1=CC=CC=C1")]),

    _p("P4", "Oximbildung", "H+, 80 °C",
       [(10, 2), ([2, 3], 3),                       # Angriff von NH2OH
        (3, 10.1), ([10.1, 10], 10),                # Protonenuebertragung N -> O
        (3, 20.1), ([20.1, 20], 20),                # Protonierung der OH-Gruppe
        ([2, 3], 3), (10, 2),                       # - H2O, Iminium
        (20, 10.1), ([10.1, 10], 10)],              # - H+
       "CC(=NO)c1ccccc1",
       [("[CH3:1][C:2](=[O:3])C1=CC=CC=C1", "[NH2:10][OH:11]", "[OH3+:20]"),
        ("[CH3:1][C:2](=[O:3])C1=CC=C(C)C=C1", "[NH2:10][OH:11]", "[OH3+:20]"),
        ("C1CC[C:2](=[O:3])CC1", "[NH2:10][OH:11]", "[OH3+:20]"),
        ("[CH3:1][C:2](=[O:3])CC", "[NH2:10][OH:11]", "[OH3+:20]"),
        ("[CH:2](=[O:3])C1=CC=CC=C1", "[NH2:10][OH:11]", "[OH3+:20]"),
        ("[CH3:1][C:2](=[O:3])C", "[NH2:10][OH:11]", "[OH3+:20]")]),

    _p("P5", "Beckmann-Umlagerung", "PCl5, Et2O, 10 °C",
       [(4, 10), ([10, 11], 11),                    # O greift P an, Cl- verlaesst
        (11, 4.1), ([4.1, 4], 4),                   # - HCl
        ([2, 5], 3), ([3, 4], 4),                   # Arylwanderung, OPCl4- verlaesst
        (3, 2),                                     # Nitrilium-Ion
        (4, [4, 10]), ([10, 12], 12),               # OPCl4- -> POCl3 + Cl-
        (20, 2), ([2, 3], 3),                       # Angriff von Wasser
        (12, 20.1), ([20.1, 20], 20),               # - HCl
        (3, 20.1), ([20.1, 20], 2), ([2, 3], 3)],   # Tautomerie -> Amid
       "CC(=O)Nc1ccccc1",
       [("[CH3:1][C:2](=[N:3][OH:4])[C:5]1=CC=CC=C1",
         "[P:10]([Cl:11])([Cl:12])(Cl)(Cl)Cl", "[OH2:20]"),
        ("[CH3:1][C:2](=[N:3][OH:4])[C:5]1=CC=C(C)C=C1",
         "[P:10]([Cl:11])([Cl:12])(Cl)(Cl)Cl", "[OH2:20]"),
        ("[CH3:1][C:2](=[N:3][OH:4])[C:5]1=CC=C(Cl)C=C1",
         "[P:10]([Cl:11])([Cl:12])(Cl)(Cl)Cl", "[OH2:20]"),
        ("C[CH2:1][C:2](=[N:3][OH:4])[C:5]1=CC=CC=C1",
         "[P:10]([Cl:11])([Cl:12])(Cl)(Cl)Cl", "[OH2:20]"),
        ("[CH3:1][C:2](=[N:3][OH:4])[C:5]1=CC=C(OC)C=C1",
         "[P:10]([Cl:11])([Cl:12])(Cl)(Cl)Cl", "[OH2:20]")]),

    _p("P6", "Dehydratisierung mit Iod (E1)", "I2, 115–160 °C",
       [(4, 20), ([20, 21], 21),                    # Iod als Lewis-Saeure
        ([2, 4], 4),                                # - HOI, Carbokation
        (21, 5.1), ([5.1, 5], 2)],                  # - H+ (Mesityloxid)
       "CC(C)=CC(C)=O",
       [("[CH3:7][C:2]([CH3:8])([OH:4])[CH2:5][C:9](=[O:10])[CH3:11]", "[I:20][I:21]"),
        ("[CH3:7][C:2]([CH3:8])([OH:4])[CH2:5][C:9](=[O:10])[CH2:11]C", "[I:20][I:21]"),
        ("[CH3:7][C:2]([CH3:8])([OH:4])[CH2:5][C:9](=[O:10])C1=CC=CC=C1", "[I:20][I:21]"),
        ("[CH3:7][C:2]([CH2:8]C)([OH:4])[CH2:5][C:9](=[O:10])[CH3:11]", "[I:20][I:21]"),
        ("[CH3:7][C:2]([CH3:8])([OH:4])[CH2:5][C:9](=[O:10])OC", "[I:20][I:21]")]),

    _p("P7", "Oxidation von Anthracen mit CAN", "THF, 20 °C",
       [([10, 12], 50, "set"),                      # SET aus dem π-System
        (12, [11, 9], "radical_attack"),            # Radikalkation 9/10
        (30, 10),                                   # Nitrat greift C10 an
        (9, 51, "set"),                             # zweite Oxidation -> C9+
        ([10.1, 10], 30), ([30, 31], 31),           # - HNO2 -> C10=O
        (40, 9), (41, 40.1), ([40.1, 40], 40),      # Wasser, - H+
        ([9.1, 9], 52, "set"), (9, 53, "set"),      # 2 CAN, - H+
        (40, [40, 9]), (32, 40.1), ([40.1, 40], 40)],
       "O=C1c2ccccc2C(=O)c2ccccc12",
       [("C1=CC=C2C(=C1)[CH:9]=[C:11]3C=CC=C[C:12]3=[CH:10]2",
         "[Ce+4:50].[Ce+4:51].[Ce+4:52].[Ce+4:53].[O-:30][N+:31](=O)[O-:32]",
         "[OH2:40].[OH2:41]"),
        ("CC1=CC=C2C(=C1)[CH:9]=[C:11]3C=CC=C[C:12]3=[CH:10]2",
         "[Ce+4:50].[Ce+4:51].[Ce+4:52].[Ce+4:53].[O-:30][N+:31](=O)[O-:32]",
         "[OH2:40].[OH2:41]"),
        ("ClC1=CC=C2C(=C1)[CH:9]=[C:11]3C=CC=C[C:12]3=[CH:10]2",
         "[Ce+4:50].[Ce+4:51].[Ce+4:52].[Ce+4:53].[O-:30][N+:31](=O)[O-:32]",
         "[OH2:40].[OH2:41]")]),

    _p("P8", "Reduktion von Campher mit LiAlH4", "LiAlH4, Et2O, 35 °C; H2O",
       [([10, 10.1], 2), ([2, 3], 3),               # Hydridangriff
        (3, 20.1), ([20.1, 20], 20)],               # Aufarbeitung
       "CC1(C)C2CCC1(C)C(O)C2",
       [("CC1(C)C2CCC1(C)[C:2](=[O:3])C2", "[Li+].[AlH4-:10]", "[OH2:20]"),
        ("[CH3:1][C:2](=[O:3])C1=CC=CC=C1", "[Li+].[AlH4-:10]", "[OH2:20]"),
        ("C1CC[C:2](=[O:3])CC1", "[Li+].[AlH4-:10]", "[OH2:20]"),
        ("C[C:2](=[O:3])CC", "[Li+].[AlH4-:10]", "[OH2:20]"),
        ("C1=CC=C(C=C1)[C:2](=[O:3])C1=CC=CC=C1", "[Li+].[AlH4-:10]", "[OH2:20]"),
        ("[CH:2](=[O:3])C1=CC=CC=C1", "[Li+].[AlH4-:10]", "[OH2:20]"),
        ("CC1(C)CCCC[C:2]1=[O:3]", "[Li+].[AlH4-:10]", "[OH2:20]")]),

    _p("P9", "Haloform-Reaktion", "Br2, NaOH, 1,4-Dioxan, 10 °C; H+",
       [(20, 1.1), ([1.1, 1], [1, 2]), ([2, 3], 3),     # Enolat
        (3, 2), ([2, 1], 11), ([11, 12], 12),           # Bromierung 1
        (21, 1.1), ([1.1, 1], [1, 2]), ([2, 3], 3),
        (3, 2), ([2, 1], 13), ([13, 14], 14),           # Bromierung 2
        (22, 1.1), ([1.1, 1], [1, 2]), ([2, 3], 3),
        (3, 2), ([2, 1], 15), ([15, 16], 16),           # Bromierung 3
        (23, 2), ([2, 3], 3),                           # OH- greift an
        (3, 2), ([2, 1], 1),                            # CBr3- verlaesst
        (1, 23.1), ([23.1, 23], 23),                    # -> Carboxylat + CHBr3
        (23, 30.1), ([30.1, 30], 30)],                  # + H+
       "O=C(O)c1ccc(Br)cc1",
       [("[CH3:1][C:2](=[O:3])C1=CC=C(Br)C=C1",
         "[Br:11][Br:12].[Br:13][Br:14].[Br:15][Br:16]",
         "[OH-:20].[OH-:21].[OH-:22].[OH-:23].[OH3+:30]"),
        ("[CH3:1][C:2](=[O:3])C1=CC=CC=C1",
         "[Br:11][Br:12].[Br:13][Br:14].[Br:15][Br:16]",
         "[OH-:20].[OH-:21].[OH-:22].[OH-:23].[OH3+:30]"),
        ("[CH3:1][C:2](=[O:3])C1=CC=C(C)C=C1",
         "[Br:11][Br:12].[Br:13][Br:14].[Br:15][Br:16]",
         "[OH-:20].[OH-:21].[OH-:22].[OH-:23].[OH3+:30]"),
        ("[CH3:1][C:2](=[O:3])C1=CC=C(Cl)C=C1",
         "[Br:11][Br:12].[Br:13][Br:14].[Br:15][Br:16]",
         "[OH-:20].[OH-:21].[OH-:22].[OH-:23].[OH3+:30]"),
        ("[CH3:1][C:2](=[O:3])C1=CC=C(OC)C=C1",
         "[Br:11][Br:12].[Br:13][Br:14].[Br:15][Br:16]",
         "[OH-:20].[OH-:21].[OH-:22].[OH-:23].[OH3+:30]")]),

    _p("P10", "Grignard-Reaktion", "Et2O, 40 °C; H2O",
       [(3, 2, "set"), ([2, 1], None, "homolysis"),     # Grignard-Bildung
        (1, 3, "combine"), (2, 3),
        ([3, 1], 10), ([10, 11], 11), (11, 3),          # Addition an C=O
        (11, 20.1), ([20.1, 20], 20), ([3, 11], 11), (20, 3)],   # Aufarbeitung, - MgBrOH
       "CCCCC(O)c1ccccc1",
       [("CCC[CH2:1][Br:2]", "[Mg:3].[CH:10](=[O:11])C1=CC=CC=C1", "[OH2:20]"),
        ("C[CH2:1][Br:2]", "[Mg:3].[CH:10](=[O:11])C1=CC=CC=C1", "[OH2:20]"),
        ("CCC[CH2:1][Br:2]", "[Mg:3].[CH:10](=[O:11])C", "[OH2:20]"),
        ("[Br:2][C:1]1=CC=CC=C1", "[Mg:3].[CH:10](=[O:11])C1=CC=CC=C1", "[OH2:20]"),
        ("CC[CH2:1][Br:2]", "[Mg:3].[C:10](=[O:11])(C)C", "[OH2:20]"),
        ("CCC[CH2:1][Br:2]", "[Mg:3].C1CC[C:10](=[O:11])CC1", "[OH2:20]")]),

    _p("P12", "Cu-vermittelte Radikaladdition und Lactonisierung", "Cu, MTBE, 130 °C",
       [(50, 36, "set"), ([35, 36], None, "homolysis"), (36, 50),   # Radikal + CuI
        (35, [41, 42], "radical_attack"),                           # Addition an das Alken
        (42, 50, "set"), ([50, 36], 36),                            # Oxidation -> Kation
        (34, 42),                                                   # Ringschluss
        (36, 31), ([31, 32], 32),                                   # I- spaltet Ethyl ab
        (32, [32, 33]), ([33, 34], 34)],
       "CCCCCCC1CCC(=O)O1",
       [("[CH3:30][CH2:31][O:32][C:33](=[O:34])[CH2:35][I:36]", "[CH2:41]=[CH:42]CCCCCC", "[Cu:50]"),
        ("[CH3:30][CH2:31][O:32][C:33](=[O:34])[CH2:35][I:36]", "[CH2:41]=[CH:42]CCCC", "[Cu:50]"),
        ("[CH3:31][O:32][C:33](=[O:34])[CH2:35][I:36]", "[CH2:41]=[CH:42]CCCCCC", "[Cu:50]"),
        ("[CH3:30][CH2:31][O:32][C:33](=[O:34])[CH2:35][I:36]", "[CH2:41]=[CH:42]CC", "[Cu:50]"),
        ("[CH3:30][CH2:31][O:32][C:33](=[O:34])[CH2:35][I:36]", "[CH2:41]=[CH:42]C1CCCCC1", "[Cu:50]")]),

    _p("P13", "N-Benzylmaleimid", "AcOH, 140 °C",
       [(10, 2), ([2, 1], 1),                       # Amin greift Anhydrid an
        (1, [1, 2]), ([2, 3], 3),                   # Ringoeffnung
        (3, 10.1), ([10.1, 10], 10),                # Protonenuebertragung
        (8, 20.1), ([20.1, 20], 20),                # Protonierung durch AcOH
        (10, 4), ([4, 8], 8),                       # Ringschluss
        (8, 10.1), ([10.1, 10], 10),                # Protonenuebertragung
        (20, 3.1), ([3.1, 3], [3, 4]), ([4, 8], 8)],    # - H2O
       "O=C1C=CC(=O)N1Cc1ccccc1",
       [("[O:1]=[C:2]1[O:3][C:4](=[O:8])[CH:5]=[CH:6]1", "[NH2:10][CH2:11]C1=CC=CC=C1",
         "C[C:23](=[O:21])[OH:20]"),
        ("[O:1]=[C:2]1[O:3][C:4](=[O:8])[CH:5]=[CH:6]1", "[NH2:10][CH2:11]CCC",
         "C[C:23](=[O:21])[OH:20]"),
        ("[O:1]=[C:2]1[O:3][C:4](=[O:8])[CH:5]=[CH:6]1", "[NH2:10][CH3:11]",
         "C[C:23](=[O:21])[OH:20]"),
        ("[O:1]=[C:2]1[O:3][C:4](=[O:8])[CH:5]=[CH:6]1", "[NH2:10][C:11]1=CC=CC=C1",
         "C[C:23](=[O:21])[OH:20]"),
        ("[O:1]=[C:2]1[O:3][C:4](=[O:8])[CH2:5][CH2:6]1", "[NH2:10][CH2:11]C1=CC=CC=C1",
         "C[C:23](=[O:21])[OH:20]"),
        ("[O:1]=[C:2]1[O:3][C:4](=[O:8])[CH:5]=[CH:6]1", "[NH2:10][CH2:11]C1=CC=C(OC)C=C1",
         "C[C:23](=[O:21])[OH:20]")]),

    _p("P14", "Fischer-Veresterung", "H2SO4, CHCl3, 100 °C",
       [(1, 20.1), ([20.1, 20], 20),                # Protonierung C=O
        (10, 2), ([2, 1], 1),                       # Alkohol greift an
        (20, 10.1), ([10.1, 10], 10),               # ± H+
        (3, 20.1), ([20.1, 20], 20),
        (1, [1, 2]), ([2, 3], 3),                   # - H2O
        (3, 1.1), ([1.1, 1], 1)],                   # - H+
       "CCOC(=O)c1ccccc1",
       [("[OH:3][C:2](=[O:1])C1=CC=CC=C1", "[OH:10][CH2:11]C", "[OH3+:20]"),
        ("[OH:3][C:2](=[O:1])C", "[OH:10][CH2:11]C", "[OH3+:20]"),
        ("[OH:3][C:2](=[O:1])CC", "[OH:10][CH3:11]", "[OH3+:20]"),
        ("[OH:3][C:2](=[O:1])C1=CC=C(C)C=C1", "[OH:10][CH2:11]C", "[OH3+:20]"),
        ("[OH:3][C:2](=[O:1])C1=CC=CC=C1", "[OH:10][CH2:11]CC", "[OH3+:20]"),
        ("[OH:3][C:2](=[O:1])C1=CC=C(Cl)C=C1", "[OH:10][CH3:11]", "[OH3+:20]")]),
]


# --------------------------------------------------------------------- Aufbau

def mapped_state(*smiles: str) -> MechState:
    """Zustand aus atomgemappten SMILES; Kekule-Schreibweise bleibt erhalten,
    damit die Pfeile auf genau die gezeichneten Doppelbindungen zeigen."""
    joined = ".".join(s for s in smiles if s)
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(joined, sanitize=False)
        if mol is None:
            raise MoveError(f"SMILES nicht lesbar: {joined}")
        Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL
                         ^ Chem.SanitizeFlags.SANITIZE_SETAROMATICITY)
    Chem.RemoveStereochemistry(mol)
    return MechState.from_mol(mol)


def plain(smiles: str) -> str:
    """Eingabe ohne Mapping, wie man sie in der App eintippt."""
    if not smiles:
        return ""
    return canonical_smiles(smiles) or smiles


def replay(practical: Practical, variant: Variant) -> Tuple[MechState, List[Move], List[MechState]]:
    state = mapped_state(variant.edukt, variant.reagenz, variant.zusatz)
    res = _Resolver(state)
    states = [state]
    moves: List[Move] = []
    for arrow in practical.arrows:
        move = _to_move(arrow, states[-1], res)
        nxt = states[-1].apply(move)
        res.touch(nxt, move.target)
        moves.append(move)
        states.append(nxt)
    if not states[-1].is_closed_shell():
        raise MoveError(f"{practical.key}: Endzustand nicht geschlossenschalig "
                        f"(Atome {states[-1].bad_atoms()}, Radikale {states[-1].radicals()})")
    return state, moves, states


def main_product(final: MechState, edukt_smiles: str) -> str:
    """Hauptprodukt: groesstes Fragment mit Edukt-Atomen (mapno des Edukts)."""
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(edukt_smiles, sanitize=False)
    edukt_maps = {a.GetAtomMapNum() for a in mol.GetAtoms() if a.GetAtomMapNum()}
    prefer = {u for u, m in final.mapno.items() if m in edukt_maps}
    best, best_key = None, None
    for frag in final.fragments():
        heavy = sum(1 for u in frag if final.symbols[u] != "H")
        key = (len(frag & prefer) > 0, heavy)
        if best_key is None or key > best_key:
            best, best_key = frag, key
    return canonical_smiles(final.subset_smiles(best), neutral=True)


def examples(include_original: bool = False, verbose: bool = True) -> List[MechExample]:
    """Trainingsbeispiele aus allen Varianten (Original standardmaessig ohne)."""
    out: List[MechExample] = []
    for practical in PRACTICALS:
        variants = practical.variants if include_original else practical.variants[1:]
        ok = 0
        for variant in variants:
            try:
                state, moves, _ = replay(practical, variant)
            except (MoveError, KeyError, ValueError) as exc:
                if verbose:
                    print(f"  {practical.key} Variante verworfen: {exc}")
                continue
            out.append(MechExample(state, moves, f"oclab_{practical.key}", "oclab",
                                   f"{variant.edukt}.{variant.reagenz}.{variant.zusatz}"))
            ok += 1
        if verbose:
            print(f"  OC-lab {practical.key:4s} {ok} Varianten")
    return out


def lookup(edukt: str, reagenz: str, zusatz: str = "") -> Optional[Practical]:
    """Praktikum, dessen Originaleingabe zu dieser Eingabe passt (fuer Bedingungen)."""
    key = (plain(edukt), plain(reagenz), plain(zusatz))
    for practical in PRACTICALS:
        v = practical.original
        if (plain(v.edukt), plain(v.reagenz), plain(v.zusatz)) == key:
            return practical
    return None


# --------------------------------------------------------------------- Benchmark

def state_key(state: MechState) -> str:
    """Kanonischer Gesamtzustand (Fragmente sortiert, Aromaten erkannt) --
    unabhaengig von der Kekule-Schreibweise."""
    parts = sorted(canonical_smiles(state.subset_smiles(f)) or "?" for f in state.fragments())
    return ".".join(parts)


def _boundaries(states) -> List[str]:
    return [state_key(s) for s in states[1:] if s.is_valid()]


def benchmark(ai, beam: int = 8, only: Optional[Sequence[str]] = None) -> List[Dict]:
    """Laesst ``ai`` (ein MechAI) die Originale der Praktika vorhersagen.

    Je Praktikum: Produkt richtig (top1), unter den besten drei (top3), Anteil
    der Zwischenstufen der Zeichnung im besten Pfad (inter)."""
    import time
    from mechai.predictor import main_fragment, neutral_smiles

    results = []
    for practical in PRACTICALS:
        if only and practical.key not in only:
            continue
        v = practical.original
        _, ref_moves, ref_states = replay(practical, v)
        want = canonical_smiles(practical.product, neutral=True)
        ref_keys = _boundaries(ref_states)

        edukt, reagenz, zusatz = plain(v.edukt), plain(v.reagenz), plain(v.zusatz)
        t0 = time.time()
        start = MechState.from_smiles(edukt, reagenz, zusatz)
        with rdBase.BlockLogs():
            edukt_atoms = set(range(Chem.MolFromSmiles(edukt).GetNumAtoms()))
        paths = ai.search(start, beam_width=beam)
        got = [neutral_smiles(p.final.subset_smiles(main_fragment(p.final, edukt_atoms)))
               for p in paths[:3]]
        inter = 0.0
        if paths and ref_keys:
            pred_keys = set(_boundaries(paths[0].states))
            inter = sum(k in pred_keys for k in ref_keys) / len(ref_keys)
        results.append({
            "key": practical.key, "title": practical.title,
            "top1": bool(got) and got[0] == want, "top3": want in got,
            "inter": inter, "arrows": len(paths[0].moves) if paths else 0,
            "ref_arrows": len(ref_moves), "got": got[0] if got else None, "want": want,
            "seconds": time.time() - t0,
        })
    return results


def summary(results: Sequence[Dict]) -> Dict[str, float]:
    n = max(len(results), 1)
    return {"top1": sum(r["top1"] for r in results), "top3": sum(r["top3"] for r in results),
            "inter": sum(r["inter"] for r in results) / n, "n": len(results)}
