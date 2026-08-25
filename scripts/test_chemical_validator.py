import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.validator import ChemicalValidator

def test_validator():
    # 1. Test formula parsing
    h2o_atoms, h2o_charge = ChemicalValidator.parse_formula("H2O")
    assert h2o_atoms == {"H": 2, "O": 1}
    assert h2o_charge == 0
    
    hplus_atoms, hplus_charge = ChemicalValidator.parse_formula("H+")
    assert hplus_atoms == {"H": 1}
    assert hplus_charge == 1
    
    ohminus_atoms, ohminus_charge = ChemicalValidator.parse_formula("OH-")
    assert ohminus_atoms == {"O": 1, "H": 1}
    assert ohminus_charge == -1

    alh3_atoms, alh3_charge = ChemicalValidator.parse_formula("AlH3")
    assert alh3_atoms == {"Al": 1, "H": 3}
    assert alh3_charge == 0
    
    print("Formula parsing tests: OK")

    # 2. Test valency limits
    valid_mol = {
        "atoms": [
            {"id": "1", "element": 6, "charge": 0}, # C
            {"id": "2", "element": 8, "charge": 0}, # O
        ],
        "bonds": [
            {"begin": "1", "end": "2", "order": 2.0} # C=O double bond
        ]
    }
    valid_errors = ChemicalValidator.validate_valency(valid_mol)
    assert len(valid_errors) == 0, f"Expected no valency errors, got {valid_errors}"
    
    invalid_mol = {
        "atoms": [
            {"id": "1", "element": 6, "charge": 0}, # C
            {"id": "2", "element": 8, "charge": 0}, # O
            {"id": "3", "element": 6, "charge": 0}, # C
            {"id": "4", "element": 6, "charge": 0}, # C
            {"id": "5", "element": 6, "charge": 0}, # C
            {"id": "6", "element": 6, "charge": 0}, # C
        ],
        "bonds": [
            {"begin": "1", "end": "2", "order": 2.0},
            {"begin": "1", "end": "3", "order": 1.0},
            {"begin": "1", "end": "4", "order": 1.0},
            {"begin": "1", "end": "5", "order": 1.0},
            {"begin": "1", "end": "6", "order": 1.0}, # Total valency of C1 = 6 (carbon is 6-valent!)
        ]
    }
    invalid_errors = ChemicalValidator.validate_valency(invalid_mol)
    assert len(invalid_errors) == 1
    assert "Valenzüberschreitung" in invalid_errors[0]
    print("Valency checker tests: OK")

    # 3. Test conservation laws
    reactants = {
        "atoms": [{"id": "1", "element": 6, "charge": 0}] # C
    }
    products = {
        "atoms": [{"id": "1", "element": 6, "charge": 0}] # C
    }
    
    # C + H+ -> C + H+ (conserved)
    errors = ChemicalValidator.validate_step_conservation(reactants, "H+", "H+", products)
    assert len(errors) == 0, f"Expected no conservation errors, got {errors}"
    
    # C + O- -> C + (missing O- on right side!)
    errors = ChemicalValidator.validate_step_conservation(reactants, "O-", "", products)
    assert len(errors) == 2 # 1 charge error, 1 mass error
    
    print("Step conservation tests: OK")
    print("\nAll ChemicalValidator unit tests passed successfully!")

if __name__ == "__main__":
    test_validator()
