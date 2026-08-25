# DEPRECATED: This module is legacy GNN/RDKit rule-based code.
# The active production path now runs RDKit-free via models/chem_ai.py and core/vector_renderer.py.

import math
from rdkit import Chem
from rdkit.Chem import rdChemReactions, rdDepictor
from core.renderer import smiles_to_chemdraw_svg
from core.rules import PATHWAYS, detect_pathway
from core.arrows import extract_arrows


def load_env(env_path=".env"):
    """Loads environment variables from a .env file if it exists."""
    if os.path.exists(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        if "=" in line:
                            key, val = line.split("=", 1)
                            os.environ[key.strip()] = val.strip().strip('"').strip("'")
        except Exception:
            pass


def clean_mol_for_drawing(mol, active_indices=None):
    """
    Cleans up a molecule for rendering: deletes non-polar C-H hydrogens
    except those that actively participate in the reaction step (contained in active_indices).
    Returns the cleaned Mol object and a dictionary mapping original atom indices to new indices.
    """
    if active_indices is None:
        active_indices = set()
    mol_copy = Chem.RWMol(mol)
    to_delete = []
    for atom in mol_copy.GetAtoms():
        if atom.GetSymbol() == "H":
            neighbors = atom.GetNeighbors()
            if neighbors:
                nbr = neighbors[0]
                # Delete C-H hydrogen unless it is in active_indices
                if nbr.GetSymbol() == "C" and atom.GetIdx() not in active_indices:
                    to_delete.append(atom.GetIdx())
                    
    idx_map = {}
    deleted_count = 0
    deleted_set = set(to_delete)
    for idx in range(mol.GetNumAtoms()):
        if idx in deleted_set:
            idx_map[idx] = None
            deleted_count += 1
        else:
            idx_map[idx] = idx - deleted_count
            
    for idx in sorted(to_delete, reverse=True):
        mol_copy.RemoveAtom(idx)
        
    return mol_copy.GetMol(), idx_map

def translate_arrows(arrows, idx_map):
    """
    Translates arrow source and target atom indices from the full hydrogen-replete mol
    to the cleaned mol using the idx_map.
    """
    translated = []
    for arr in arrows:
        src = arr['source']
        tgt = arr['target']
        color = arr['color']
        
        # Translate source
        if isinstance(src, tuple):
            s1 = idx_map.get(src[0], None)
            s2 = idx_map.get(src[1], None)
            if s1 is None or s2 is None:
                continue
            new_src = (s1, s2)
        else:
            new_src = idx_map.get(src, None)
            if new_src is None:
                continue
                
        # Translate target
        new_tgt = idx_map.get(tgt, None)
        if new_tgt is None:
            continue
            
        translated.append({
            "source": new_src,
            "target": new_tgt,
            "color": color
        })
    return translated

def transfer_map_numbers(involved_reactants, product_mols):
    """
    Transfers global atomMapNum from reactants to products using react_idx and react_atom_idx props.
    """
    for prod_mol in product_mols:
        for atom in prod_mol.GetAtoms():
            if atom.HasProp("react_idx") and atom.HasProp("react_atom_idx"):
                react_idx = int(atom.GetProp("react_idx"))
                react_atom_idx = int(atom.GetProp("react_atom_idx"))
                if 0 <= react_idx < len(involved_reactants):
                    orig_map = involved_reactants[react_idx].GetAtomWithIdx(react_atom_idx).GetAtomMapNum()
                    if orig_map > 0:
                        atom.SetAtomMapNum(orig_map)

def run_rule_engine(pathway_name: str, edukt_smiles: str, reagenz_smiles: str, dark_mode: bool = True) -> dict:
    """
    Runs the step-by-step simulation using the local expert rule engine.
    Calculates intermediates, atom maps, electron-pushing arrows, and renders SVGs.
    """
    rules = PATHWAYS[pathway_name]
    
    # 1. Initialize reactants based on pathway requirements
    acid_pat = Chem.MolFromSmiles(edukt_smiles)
    reag_pat = Chem.MolFromSmiles(reagenz_smiles)
    
    if acid_pat is None or reag_pat is None:
        return {
            "status": "error",
            "error_message": "Ungültiges SMILES-Format."
        }
        
    # Run the simulation on full hydrogen-replete molecules
    acid = Chem.AddHs(acid_pat)
    reag = Chem.AddHs(reag_pat)
    
    mixture = [acid, reag]
    
    # Pathway-specific setup: Add catalyst if needed
    if pathway_name == "esterification":
        h_plus = Chem.AddHs(Chem.MolFromSmiles("[H+]"))
        mixture.append(h_plus)
    elif pathway_name == "aldol_addition":
        is_basic = reagenz_smiles in ["OH-", "[OH-]", "NaOH", "KOH", "NaOEt", "KOtBu", "O-", "[O-]"]
        # Aldol is a dimerization, so we add a second molecule of the reactant
        mixture.append(Chem.AddHs(acid_pat))
        if not is_basic:
            oh_minus = Chem.AddHs(Chem.MolFromSmiles("[OH-]"))
            mixture.append(oh_minus)
    elif pathway_name in ["sn2_finkelstein", "sn2_hydroxide"]:
        # Ensure reagent has Hs if it's hydroxide or other protic nucleophile
        pass

    # 2. Assign unique global map numbers to ALL atoms including hydrogens
    global_map = 1
    for mol in mixture:
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(global_map)
            global_map += 1

    pathway_steps = []
    
    # 3. Simulate step-by-step
    for step_idx, rule in enumerate(rules):
        num_templates = rule.rxn.GetNumReactantTemplates()
        matched = False
        involved_reactants = []
        product_mols = []
        
        # Match molecules against reactant templates
        if num_templates == 1:
            for idx, mol in enumerate(mixture):
                products = rule.rxn.RunReactants((mol,))
                if products:
                    product_mols = list(products[0])
                    for pm in product_mols:
                        Chem.SanitizeMol(pm)
                    involved_reactants = [mol]
                    transfer_map_numbers(involved_reactants, product_mols)
                    mixture = [m for j, m in enumerate(mixture) if j != idx] + product_mols
                    matched = True
                    break
        elif num_templates == 2:
            for i, mol1 in enumerate(mixture):
                for j, mol2 in enumerate(mixture):
                    if i == j:
                        continue
                    products = rule.rxn.RunReactants((mol1, mol2))
                    if products:
                        product_mols = list(products[0])
                        for pm in product_mols:
                            Chem.SanitizeMol(pm)
                        involved_reactants = [mol1, mol2]
                        transfer_map_numbers(involved_reactants, product_mols)
                        mixture = [m for k, m in enumerate(mixture) if k != i and k != j] + product_mols
                        matched = True
                        break
                if matched:
                    break
                    
        if not matched:
            return {
                "status": "error",
                "error_message": f"Konnte Schritt {step_idx+1} ({rule.name}) nicht anwenden."
            }

        # 4. Generate combined reactants molecule
        if len(involved_reactants) > 1:
            combined_react = involved_reactants[0]
            for other in involved_reactants[1:]:
                combined_react = Chem.CombineMols(combined_react, other)
        else:
            combined_react = involved_reactants[0]
            
        # 5. Generate combined products molecule
        if len(product_mols) > 1:
            combined_prod = product_mols[0]
            for other in product_mols[1:]:
                combined_prod = Chem.CombineMols(combined_prod, other)
        else:
            combined_prod = product_mols[0]
            
        # 6. Extract electron-pushing arrows (on full H-replete molecules)
        arrows = extract_arrows(involved_reactants, combined_prod)
        
        # 7. Collect active indices to preserve them in drawing
        active_indices = set()
        active_maps = set()
        for arr in arrows:
            src = arr['source']
            tgt = arr['target']
            if isinstance(src, tuple):
                active_indices.add(src[0])
                active_indices.add(src[1])
                active_maps.add(combined_react.GetAtomWithIdx(src[0]).GetAtomMapNum())
                active_maps.add(combined_react.GetAtomWithIdx(src[1]).GetAtomMapNum())
            else:
                active_indices.add(src)
                active_maps.add(combined_react.GetAtomWithIdx(src).GetAtomMapNum())
            active_indices.add(tgt)
            active_maps.add(combined_react.GetAtomWithIdx(tgt).GetAtomMapNum())
            
        prod_active_indices = {
            atom.GetIdx() for atom in combined_prod.GetAtoms() 
            if atom.GetAtomMapNum() in active_maps
        }
        
        # 8. Clean molecules for rendering and translate arrow indices
        cleaned_react, react_idx_map = clean_mol_for_drawing(combined_react, active_indices)
        cleaned_prod, _ = clean_mol_for_drawing(combined_prod, prod_active_indices)
        
        translated_arrows = translate_arrows(arrows, react_idx_map)
        
        # Compute coordinates for cleaned molecules
        rdDepictor.Compute2DCoords(cleaned_react)
        rdDepictor.Compute2DCoords(cleaned_prod)
        
        # 9. Render SVGs
        reactant_svg = smiles_to_chemdraw_svg(cleaned_react, arrows=translated_arrows, dark_mode=dark_mode)
        intermediate_svg = smiles_to_chemdraw_svg(cleaned_prod, dark_mode=dark_mode)
        
        # Format intermediate smiles (cleaned of map numbers and Hs for user presentation)
        inter_smiles_list = []
        for pm in product_mols:
            clean_pm = Chem.Mol(pm)
            for atom in clean_pm.GetAtoms():
                atom.SetAtomMapNum(0)
            clean_pm = Chem.RemoveHs(clean_pm)
            inter_smiles_list.append(Chem.MolToSmiles(clean_pm))
            
        intermediate_smiles = ".".join(inter_smiles_list)
        
        pathway_steps.append({
            "step": step_idx + 1,
            "name": rule.name,
            "description": rule.description_de,
            "reactant_svg": reactant_svg,
            "intermediate_smiles": intermediate_smiles,
            "intermediate_svg": intermediate_svg
        })

    # Find the final main product smiles
    final_organic_mols = []
    for mol in mixture:
        clean_pm = Chem.Mol(mol)
        for atom in clean_pm.GetAtoms():
            atom.SetAtomMapNum(0)
        clean_pm = Chem.RemoveHs(clean_pm)
        smiles = Chem.MolToSmiles(clean_pm)
        if smiles not in ["O", "[H+]", "[OH-]", "[H]O[H]", ""]:
            final_organic_mols.append(smiles)
            
    product_smiles = final_organic_mols[0] if final_organic_mols else "O"
    byproduct_smiles = "O" if pathway_name == "esterification" or pathway_name == "aldol_addition" else ""

    return {
        "status": "success",
        "model_metadata": {
            "name": "Expert-Rule-Engine-3D",
            "version": "2.0",
            "description": f"Lokales Expertensystem für: {pathway_name}."
        },
        "prediction": {
            "product_smiles": product_smiles,
            "byproduct_smiles": byproduct_smiles,
            "confidence_score": 1.0,
            "pathway": pathway_steps
        }
    }

def predict_mechanism(edukt_smiles: str, reagenz_smiles: str, dark_mode: bool = True) -> dict:
    """Sagt einen Reaktionsmechanismus ueber die lokale Regel-Engine voraus.

    Kein LLM-Fallback: Deckt keine Regel die Kombination ab, wird das gemeldet.
    Eine geratene Vorhersage waere hier schlechter als keine.
    """
    pathway = detect_pathway(edukt_smiles.strip(), reagenz_smiles.strip())
    if pathway:
        return run_rule_engine(pathway, edukt_smiles.strip(), reagenz_smiles.strip(),
                               dark_mode=dark_mode)

    return {
        "status": "no_match",
        "error_message": (
            "Fuer diese Kombination ist kein Mechanismus hinterlegt. "
            f"Bekannt sind: {', '.join(sorted(PATHWAYS))}."
        ),
    }
