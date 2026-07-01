import re
from typing import Dict, List, Tuple

class ChemicalValidator:
    """
    Symbolic chemical validator that enforces:
    - Atom valency limits (e.g. no 5-valent carbons).
    - Charge conservation across a reaction step.
    - Mass conservation (element balances) across a reaction step.
    """
    
    # Max allowed valencies for common organic elements
    VALENCY_LIMITS = {
        1:  1,  # H (Hydrogen)
        6:  4,  # C (Carbon)
        7:  4,  # N (Nitrogen)
        8:  3,  # O (Oxygen) - allowed 3 for oxonium ions
        9:  1,  # F (Fluorine)
        15: 5,  # P (Phosphorus)
        16: 6,  # S (Sulfur)
        17: 1,  # Cl (Chlorine)
        35: 1,  # Br (Bromine)
        53: 1,  # I (Iodine)
    }

    @staticmethod
    def parse_formula(formula: str) -> Tuple[Dict[str, int], int]:
        """
        Parses a chemical formula string (e.g. "H2O", "AlH3", "H+", "OH-")
        and returns:
        - A dictionary of element counts (e.g., {"H": 2, "O": 1})
        - The formal charge (e.g., +1, -1, 0)
        """
        if not formula or formula.strip() == "":
            return {}, 0
            
        formula = formula.strip()
        
        # 1. Parse Charge
        charge = 0
        if formula.endswith("+"):
            charge = 1
            formula = formula[:-1]
            if formula and formula[-1].isdigit():
                # Handles multiple charges like H2++ or similar (rare, but good to handle)
                match = re.search(r'(\d+)$', formula)
                if match:
                    charge = int(match.group(1))
                    formula = formula[:-len(match.group(1))]
        elif formula.endswith("-"):
            charge = -1
            formula = formula[:-1]
            if formula and formula[-1].isdigit():
                match = re.search(r'(\d+)$', formula)
                if match:
                    charge = -int(match.group(1))
                    formula = formula[:-len(match.group(1))]
                    
        # Clean potential brackets like "[H+]" -> "H"
        formula = re.sub(r'[\[\]]', '', formula)
        if formula == "H":
            # If it was H+ or H- and now is just H
            return {"H": 1}, charge
        if formula == "OH":
            return {"O": 1, "H": 1}, charge
            
        # 2. Parse Elements and counts
        counts = {}
        # Matches ElementSymbol followed by optional count, e.g. "Al", "H3", "C", "O2"
        pattern = re.compile(r'([A-Z][a-z]*)(\d*)')
        matches = pattern.findall(formula)
        
        for element, count_str in matches:
            count = int(count_str) if count_str else 1
            counts[element] = counts.get(element, 0) + count
            
        return counts, charge

    @classmethod
    def get_cdxml_formula_and_charge(cls, cdxml_data: dict) -> Tuple[Dict[str, int], int]:
        """
        Calculates the net empirical formula and total charge of parsed CDXML structures.
        """
        atoms = cdxml_data.get("atoms", [])
        counts = {}
        total_charge = 0
        
        # Atomic number to element symbol mapping
        elem_symbols = {
            1: "H", 6: "C", 7: "N", 8: "O", 9: "F",
            15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"
        }
        
        
        for atom in atoms:
            el_num = atom["element"]
            sym = elem_symbols.get(el_num, "C")
            counts[sym] = counts.get(sym, 0) + 1
            total_charge += atom.get("charge", 0)
            
        return counts, total_charge

    @classmethod
    def validate_valency(cls, cdxml_data: dict) -> List[str]:
        """
        Validates that no atom in the CDXML data violates standard organic valency limits.
        Returns a list of error strings (empty if valid).
        """
        atoms = cdxml_data.get("atoms", [])
        bonds = cdxml_data.get("bonds", [])
        
        # Map atom ID to atomic number
        atom_elements = {a["id"]: a["element"] for a in atoms}
        atom_valencies = {a["id"]: 0.0 for a in atoms}
        
        # Sum bond orders for each atom
        for bond in bonds:
            b = bond["begin"]
            e = bond["end"]
            order = bond.get("order", 1.0)
            
            if b in atom_valencies:
                atom_valencies[b] += order
            if e in atom_valencies:
                atom_valencies[e] += order
                
        errors = []
        elem_symbols = {1: "H", 6: "C", 7: "N", 8: "O", 17: "Cl", 35: "Br"}
        
        for atom in atoms:
            a_id = atom["id"]
            element = atom["element"]
            valency = atom_valencies[a_id]
            
            # Check valence limit
            max_allowed = cls.VALENCY_LIMITS.get(element, 4)
            if valency > max_allowed:
                sym = elem_symbols.get(element, f"Atom(Element={element})")
                errors.append(
                    f"Valenzüberschreitung: {sym} (ID={a_id}) hat eine Valenz von {valency:.1f} (Maximum ist {max_allowed})."
                )
                
        return errors

    @classmethod
    def get_main_component_formula(cls, cdxml_data: dict) -> Tuple[Dict[str, int], int]:
        """
        Finds the connected components of the CDXML graph.
        Returns the empirical formula and charge of ONLY the main organic reactant/product component
        (excluding any detached reacting reagents like H- or H2O drawn on the canvas).
        """
        atoms = cdxml_data.get("atoms", [])
        bonds = cdxml_data.get("bonds", [])
        
        if not atoms:
            return {}, 0
            
        # Build adjacency list
        adj = {a["id"]: [] for a in atoms}
        for bond in bonds:
            b = bond["begin"]
            e = bond["end"]
            if b in adj and e in adj:
                adj[b].append(e)
                adj[e].append(b)
                
        # Find components using DFS
        visited = set()
        components = []
        
        for atom in atoms:
            a_id = atom["id"]
            if a_id not in visited:
                comp = []
                # Simple DFS
                stack = [a_id]
                while stack:
                    curr = stack.pop()
                    if curr not in visited:
                        visited.add(curr)
                        comp.append(curr)
                        for neighbor in adj[curr]:
                            if neighbor not in visited:
                                stack.append(neighbor)
                components.append(comp)
                
        # The main component is the one with the most Carbon atoms (or most atoms if no Carbon)
        atom_by_id = {a["id"]: a for a in atoms}
        main_comp = []
        max_carbons = -1
        max_atoms = -1
        
        for comp in components:
            carbons = sum(1 for a_id in comp if atom_by_id[a_id]["element"] == 6)
            total_atoms = len(comp)
            if carbons > max_carbons or (carbons == max_carbons and total_atoms > max_atoms):
                max_carbons = carbons
                max_atoms = total_atoms
                main_comp = comp
                
        # Sum formula of the main component
        elem_symbols = {
            1: "H", 6: "C", 7: "N", 8: "O", 9: "F",
            15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"
        }
        counts = {}
        total_charge = 0
        
        for a_id in main_comp:
            atom = atom_by_id[a_id]
            el_num = atom["element"]
            sym = elem_symbols.get(el_num, "C")
            counts[sym] = counts.get(sym, 0) + 1
            total_charge += atom.get("charge", 0)
            
        return counts, total_charge

    @classmethod
    def get_main_component_data(cls, cdxml_data: dict) -> dict:
        """
        Extracts only the main organic component (atoms and bonds) from the CDXML dictionary,
        excluding detached reagent/byproduct molecules.
        """
        atoms = cdxml_data.get("atoms", [])
        bonds = cdxml_data.get("bonds", [])
        
        if not atoms:
            return {"atoms": [], "bonds": [], "arrows": []}
            
        # Build adjacency list
        adj = {a["id"]: [] for a in atoms}
        for bond in bonds:
            b = bond["begin"]
            e = bond["end"]
            if b in adj and e in adj:
                adj[b].append(e)
                adj[e].append(b)
                
        # Find components using DFS
        visited = set()
        components = []
        for atom in atoms:
            a_id = atom["id"]
            if a_id not in visited:
                comp = []
                stack = [a_id]
                while stack:
                    curr = stack.pop()
                    if curr not in visited:
                        visited.add(curr)
                        comp.append(curr)
                        for neighbor in adj[curr]:
                            if neighbor not in visited:
                                stack.append(neighbor)
                components.append(comp)
                
        # Main component is the one with the most Carbon atoms (or most total atoms)
        atom_by_id = {a["id"]: a for a in atoms}
        main_comp_ids = []
        max_carbons = -1
        max_atoms = -1
        
        for comp in components:
            carbons = sum(1 for a_id in comp if atom_by_id[a_id]["element"] == 6)
            total_atoms = len(comp)
            if carbons > max_carbons or (carbons == max_carbons and total_atoms > max_atoms):
                max_carbons = carbons
                max_atoms = total_atoms
                main_comp_ids = comp
                
        # Filter atoms and bonds
        main_comp_set = set(main_comp_ids)
        main_atoms = [a for a in atoms if a["id"] in main_comp_set]
        main_bonds = [b for b in bonds if b["begin"] in main_comp_set and b["end"] in main_comp_set]
        
        return {
            "atoms": main_atoms,
            "bonds": main_bonds,
            "arrows": []
        }

    @classmethod
    def validate_step_conservation(
        cls, 
        reactants_cdxml: dict, 
        reagent_str: str, 
        byproduct_str: str, 
        products_cdxml: dict
    ) -> List[str]:
        """
        Enforces both Mass and Charge conservation across a single reaction step:
        Main Reactant + Reagents = Main Product + Byproducts
        Returns a list of error strings (empty if valid).
        """
        errors = []
        
        # 1. Gather starting counts and charges of ONLY the main organic component
        r_counts, r_charge = cls.get_main_component_formula(reactants_cdxml)
        reag_counts, reag_charge = cls.parse_formula(reagent_str)
        
        start_counts = {**r_counts}
        for el, cnt in reag_counts.items():
            start_counts[el] = start_counts.get(el, 0) + cnt
        start_charge = r_charge + reag_charge
        
        # 2. Gather ending counts and charges of ONLY the main organic component
        p_counts, p_charge = cls.get_main_component_formula(products_cdxml)
        byp_counts, byp_charge = cls.parse_formula(byproduct_str)
        
        end_counts = {**p_counts}
        for el, cnt in byp_counts.items():
            end_counts[el] = end_counts.get(el, 0) + cnt
        end_charge = p_charge + byp_charge
        
        # 3. Validate charge conservation
        if start_charge != end_charge:
            errors.append(
                f"Ladungs-Erhaltungsfehler: Gesamtladung links ({start_charge:+}) stimmt nicht mit rechts ({end_charge:+}) überein."
            )
            
        # 4. Validate mass conservation for major organic elements (ignore H and spectator metals)
        major_elements = {"C", "O", "N", "S", "P", "F", "Cl", "Br", "I"}
        for el in major_elements:
            start_cnt = start_counts.get(el, 0)
            end_cnt = end_counts.get(el, 0)
            if start_cnt != end_cnt:
                errors.append(
                    f"Massen-Erhaltungsfehler: Element '{el}' ist unbalanciert (Links: {start_cnt}, Rechts: {end_cnt})."
                )
                
        return errors
