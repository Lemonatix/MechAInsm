# DEPRECATED: This module is legacy RDKit rule-based code.
# The active production path now runs RDKit-free via core/templates.py and models/chem_ai.py.

from rdkit import Chem
from rdkit.Chem import rdChemReactions

class ReactionRule:
    def __init__(self, name, description_de, smarts_string, expected_reagents=None):
        self.name = name
        self.description_de = description_de
        self.smarts_string = smarts_string
        self.expected_reagents = expected_reagents or []
        self.rxn = rdChemReactions.ReactionFromSmarts(smarts_string)

# Catalog of reaction pathways.
# Each pathway is a sequence of ReactionRules with explicit charge changes.
PATHWAYS = {
    "esterification": [
        ReactionRule(
            name="Protonierung der Carbonylgruppe",
            description_de="Protonierung der Carbonylgruppe der Carbonsäure zur Erhöhung der Elektrophilie des Carbonylkohlenstoffs.",
            smarts_string="[C:1](=[O:2])[O:3][H:4].[H+:5] >> [C:1](=[O+:2][H:5])[O:3][H:4]"
        ),
        ReactionRule(
            name="Nucleophiler Angriff",
            description_de="Nucleophiler Angriff des Alkohol-Sauerstoffatoms an den aktivierten Carbonylkohlenstoff unter Bildung eines tetraedrischen Intermediats.",
            smarts_string="[C:1](=[O+:2][H:5])[O:3][H:4].[C:6][O:7][H:8] >> [C:1]([O+0:2][H:5])([O:3][H:4])([O+:7]([H:8])[C:6])"
        ),
        ReactionRule(
            name="Protonentransfer",
            description_de="Intramolekularer Protonentransfer von der Alkyloxygruppe auf eine der Hydroxylgruppen, um Wasser als gute Abgangsgruppe vorzubereiten.",
            smarts_string="[C:1]([O:2][H:5])([O:3][H:4])([O+:7]([H:8])[C:6]) >> [C:1]([O:2][H:5])([O+:3]([H:4])[H:8])([O+0:7][C:6])"
        ),
        ReactionRule(
            name="Wasser-Eliminierung",
            description_de="Eliminierung von Wasser als Abgangsgruppe unter Rückbildung der Doppelbindung zum protonierten Ester.",
            smarts_string="[C:1]([O:2][H:5])([O+:3]([H:4])[H:8])([O:7][C:6]) >> [C:1](=[O+:2][H:5])([O:7][C:6]).[O+0:3]([H:4])[H:8]"
        ),
        ReactionRule(
            name="Deprotonierung",
            description_de="Abspaltung des Protons vom Ester-Sauerstoff zur Rückbildung des Katalysators und Freisetzung des neutralen Esters.",
            smarts_string="[C:1](=[O+:2][H:5])([O:7][C:6]) >> [C:1](=[O+0:2])([O:7][C:6]).[H+:5]"
        )
    ],
    "aldol_addition": [
        ReactionRule(
            name="Enolatbildung (Deprotonierung)",
            description_de="Abspaltung eines alpha-Protons der Carbonylverbindung durch eine Base zur Bildung des resonanzstabilisierten Enolat-Ions.",
            smarts_string="[C:1]([H:2])[C:3](=[O:4])[C:5].[O-:6][H:7] >> [C-:1][C:3](=[O:4])[C:5].[O+0:6]([H:2])[H:7]"
        ),
        ReactionRule(
            name="Aldol-Addition (C-C Knüpfung)",
            description_de="Nucleophiler Angriff des Enolat-Kohlenstoffs an das Carbonylkohlenstoffatom der zweiten Carbonylverbindung.",
            smarts_string="[C-:1][C:3](=[O:4])[C:5].[C:8](=[O:9])([C:10])[C:11] >> [C+0:1]([C:3](=[O:4])[C:5])[C:8]([O-:9])([C:10])[C:11]"
        ),
        ReactionRule(
            name="Protonierung des Alkoxids",
            description_de="Protonierung des Alkoxid-Sauerstoffs durch Wasser zur Bildung des neutralen beta-Hydroxycarbonyl-Produkts (Aldol) und Rückgewinnung der Base.",
            smarts_string="[C:1]([C:3](=[O:4])[C:5])[C:8]([O-:9])([C:10])[C:11].[O:12]([H:13])[H:14] >> [C:1]([C:3](=[O:4])[C:5])[C:8]([O+0:9][H:13])([C:10])[C:11].[O-:12][H:14]"
        )
    ],
    "sn2_finkelstein": [
        ReactionRule(
            name="Finkelstein-Substitution (SN2)",
            description_de="Konzertierter Rückseitenangriff des Iodid-Ions auf das Halogenalkan unter Austritt des Chlorids/Bromids.",
            smarts_string="[C:1]([Cl,Br:3]).[I-:4] >> [C:1]([I+0:4]).[Cl,Br-:3]"
        )
    ],
    "sn2_hydroxide": [
        ReactionRule(
            name="Hydroxid-Substitution (SN2)",
            description_de="Konzertierter Angriff des Hydroxid-Ions auf das Halogenalkan unter Bildung eines Alkohols und Austritt des Halogenids.",
            smarts_string="[C:1]([Cl,Br,I:3]).[O-:4][H:5] >> [C:1]([O+0:4][H:5]).[Cl,Br,I-:3]"
        )
    ]
}

def detect_pathway(reactant_smiles: str, reagent_smiles: str) -> str:
    """
    Analyzes reactant and reagent SMILES to identify which pathway matches.
    """
    try:
        r_mol = Chem.MolFromSmiles(reactant_smiles)
        reag_mol = Chem.MolFromSmiles(reagent_smiles)
        if r_mol is None or reag_mol is None:
            return None
            
        # 1. Check for Esterification: Carboxylic acid + Alcohol (usually under acid or heating)
        acid_pat = Chem.MolFromSmarts("[CX3](=O)[OX2H]")
        alcohol_pat = Chem.MolFromSmarts("[OX2H][CX4]")
        
        has_acid = r_mol.HasSubstructMatch(acid_pat) or reag_mol.HasSubstructMatch(acid_pat)
        has_alcohol = r_mol.HasSubstructMatch(alcohol_pat) or reag_mol.HasSubstructMatch(alcohol_pat)
        
        if has_acid and has_alcohol:
            return "esterification"
            
        # 2. Check for Aldol addition: Carbonyl compound with alpha hydrogen + base/nucleophile
        # [CH3,CH2,CH1] correctly matches carbons with implicit/explicit hydrogens
        alpha_h_pat = Chem.MolFromSmarts("[CH3,CH2,CH1][CX3](=O)")
        carbonyl_pat = Chem.MolFromSmarts("[CX3](=O)")
        
        has_alpha_h = r_mol.HasSubstructMatch(alpha_h_pat) or reag_mol.HasSubstructMatch(alpha_h_pat)
        is_basic = reagent_smiles in ["OH-", "[OH-]", "NaOH", "KOH", "NaOEt", "KOtBu", "O-", "[O-]"]
        
        if has_alpha_h and (is_basic or reag_mol.HasSubstructMatch(carbonyl_pat)):
            return "aldol_addition"
            
        # 3. Check for SN2 substitution: Alkyl halide + Nucleophile
        halide_pat = Chem.MolFromSmarts("[CX4][Cl,Br,I]")
        if r_mol.HasSubstructMatch(halide_pat):
            if reagent_smiles in ["I-", "[I-]", "NaI", "KI"]:
                return "sn2_finkelstein"
            elif reagent_smiles in ["OH-", "[OH-]", "NaOH", "KOH"]:
                return "sn2_hydroxide"
            
    except Exception:
        pass
    return None
