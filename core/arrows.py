# DEPRECATED: This module is legacy RDKit rule-based code.
# The active production path now runs RDKit-free via core/cdxml_parser.py.

from rdkit import Chem

def extract_arrows(reactants_list, product_mol):
    """
    Compares the reactant molecules and the product molecule.
    All molecules must have atomMapNum set to track atoms.
    
    Returns a list of dicts:
    [
       {
          "source": atom_idx (int) or (atom_1_idx, atom_2_idx) (tuple of ints),
          "target": atom_idx (int),
          "color": str (hex color code)
       }
    ]
    Note: Atom indices in the returned dict refer to the REACTANT molecules
    (specifically within a merged representation of the reactants, or index in the first reactant).
    For simplicity, since the reactants are rendered as a single layout in our step visualization,
    we will assume the indices refer to the first reactant if we merge them, or simply to the reactant mol.
    """
    # 1. Combine reactants into a single molecule to match the SVG drawing
    # If there are multiple reactants, we combine them into a single Mol object
    if len(reactants_list) > 1:
        combined = reactants_list[0]
        for other in reactants_list[1:]:
            combined = Chem.CombineMols(combined, other)
        reactant_mol = combined
    else:
        reactant_mol = reactants_list[0]
        
    reactant_mol = Chem.Mol(reactant_mol)
    product_mol = Chem.Mol(product_mol)
    
    # Map from atomMapNum to index in reactant and product
    react_map = {}
    for atom in reactant_mol.GetAtoms():
        m = atom.GetAtomMapNum()
        if m > 0:
            react_map[m] = atom.GetIdx()
            
    prod_map = {}
    for atom in product_mol.GetAtoms():
        m = atom.GetAtomMapNum()
        if m > 0:
            prod_map[m] = atom.GetIdx()
            
    arrows = []
    
    # Keep track of bond changes
    # A bond is represented by a sorted tuple of map numbers (m1, m2)
    react_bonds = {}
    for bond in reactant_mol.GetBonds():
        m1 = bond.GetBeginAtom().GetAtomMapNum()
        m2 = bond.GetEndAtom().GetAtomMapNum()
        if m1 > 0 and m2 > 0:
            m_pair = tuple(sorted((m1, m2)))
            react_bonds[m_pair] = bond.GetBondTypeAsDouble()
            
    prod_bonds = {}
    for bond in product_mol.GetBonds():
        m1 = bond.GetBeginAtom().GetAtomMapNum()
        m2 = bond.GetEndAtom().GetAtomMapNum()
        if m1 > 0 and m2 > 0:
            m_pair = tuple(sorted((m1, m2)))
            prod_bonds[m_pair] = bond.GetBondTypeAsDouble()
            
    # Charge changes
    react_charges = {}
    for atom in reactant_mol.GetAtoms():
        m = atom.GetAtomMapNum()
        if m > 0:
            react_charges[m] = atom.GetFormalCharge()
            
    prod_charges = {}
    for atom in product_mol.GetAtoms():
        m = atom.GetAtomMapNum()
        if m > 0:
            prod_charges[m] = atom.GetFormalCharge()
            
    # Determine all map numbers involved
    all_maps = set(react_map.keys()).union(prod_map.keys())
    
    # 1. Identify Formed or Strengthened Bonds
    formed_or_strengthened = []
    all_bond_pairs = set(react_bonds.keys()).union(prod_bonds.keys())
    for m_pair in all_bond_pairs:
        bo_react = react_bonds.get(m_pair, 0.0)
        bo_prod = prod_bonds.get(m_pair, 0.0)
        if bo_prod > bo_react:
            formed_or_strengthened.append((m_pair, bo_react, bo_prod))
            
    # 2. Identify Broken or Weakened Bonds
    broken_or_weakened = []
    for m_pair in all_bond_pairs:
        bo_react = react_bonds.get(m_pair, 0.0)
        bo_prod = prod_bonds.get(m_pair, 0.0)
        if bo_prod < bo_react:
            broken_or_weakened.append((m_pair, bo_react, bo_prod))

    # Charge difference helper
    def get_charge_diff(m):
        return prod_charges.get(m, 0) - react_charges.get(m, 0)

    # Helper to resolve map to atom index in reactant_mol
    def idx_of(m):
        return react_map.get(m, None)

    # List of map numbers whose charge became more positive (electron donors/nucleophiles)
    donors = [m for m in all_maps if get_charge_diff(m) > 0]
    # List of map numbers whose charge became more negative (electron acceptors)
    acceptors = [m for m in all_maps if get_charge_diff(m) < 0]

    # Rule-based matching of arrows
    # A. Attack Arrows (From nucleophile to electrophile)
    for (m1, m2), bo_react, bo_prod in formed_or_strengthened:
        a1_idx = idx_of(m1)
        a2_idx = idx_of(m2)
        if a1_idx is None or a2_idx is None:
            continue
            
        # Determine the source (nucleophile/donor) and target (electrophile)
        # Oxygen and Nitrogen are strong donors. Or look at charge differences.
        s1 = reactant_mol.GetAtomWithIdx(a1_idx).GetSymbol()
        s2 = reactant_mol.GetAtomWithIdx(a2_idx).GetSymbol()
        
        # Default assignment
        source_m, target_m = m1, m2
        
        # Base it on charge change or electronegativity
        if m1 in donors and m2 not in donors:
            source_m, target_m = m1, m2
        elif m2 in donors and m1 not in donors:
            source_m, target_m = m2, m1
        elif s1 in ["O", "N", "F", "Cl", "Br", "I"] and s2 == "C":
            source_m, target_m = m1, m2
        elif s2 in ["O", "N", "F", "Cl", "Br", "I"] and s1 == "C":
            source_m, target_m = m2, m1
        elif s1 in ["O", "N"] and s2 == "H":
            source_m, target_m = m1, m2
        elif s2 in ["O", "N"] and s1 == "H":
            source_m, target_m = m2, m1
            
        arrows.append({
            "source": idx_of(source_m),
            "target": idx_of(target_m),
            "color": "#ef4444" # Red for nucleophilic addition/protonation
        })

    # B. Leaving Group / Bond-Breaking Arrows (From a broken/weakened bond to an atom)
    for (m1, m2), bo_react, bo_prod in broken_or_weakened:
        a1_idx = idx_of(m1)
        a2_idx = idx_of(m2)
        if a1_idx is None or a2_idx is None:
            continue
            
        # The electrons go to the more electronegative atom, or the one whose charge becomes more negative
        s1 = reactant_mol.GetAtomWithIdx(a1_idx).GetSymbol()
        s2 = reactant_mol.GetAtomWithIdx(a2_idx).GetSymbol()
        
        target_m = m1
        if m1 in acceptors:
            target_m = m1
        elif m2 in acceptors:
            target_m = m2
        elif s1 in ["O", "N", "Cl", "Br", "I", "F"] and s2 in ["C", "H"]:
            target_m = m1
        elif s2 in ["O", "N", "Cl", "Br", "I", "F"] and s1 in ["C", "H"]:
            target_m = m2
            
        # The arrow starts from the bond midpoint (represented by a tuple of atom indices)
        arrows.append({
            "source": (a1_idx, a2_idx),
            "target": idx_of(target_m),
            "color": "#ef4444" # Red for elimination / bond-breaking
        })

    return arrows
