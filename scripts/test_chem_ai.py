import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.chem_ai import ChemAI
from models.validator import ChemicalValidator

def test_chem_ai_template():
    # Query with Camphor and LiAlH4 SMILES
    edukt = "CC1(C)C2CCC1(C)C(=O)C2"  # Camphor
    reagenz = "LiAlH4"
    
    result = ChemAI.predict_mechanism(edukt, reagenz)
    
    assert result["status"] == "success"
    pred = result["prediction"]
    assert len(pred["pathway"]) == 2
    
    # Verify first step valencies and conservation rules
    step1 = pred["pathway"][0]
    assert step1["reagent"] == "LiAlH4"
    assert step1["byproduct"] == "AlH3.Li+"
    
    reactant_state = step1["reactant_state"]
    product_state = step1["product_state"]
    
    # 1. Valency check
    v_errors_r = ChemicalValidator.validate_valency(reactant_state)
    v_errors_p = ChemicalValidator.validate_valency(product_state)
    assert len(v_errors_r) == 0, f"Reactant valency errors: {v_errors_r}"
    assert len(v_errors_p) == 0, f"Product valency errors: {v_errors_p}"
    
    # 2. Conservation check
    cons_errors = ChemicalValidator.validate_step_conservation(
        reactant_state, 
        step1["reagent"], 
        step1["byproduct"], 
        product_state
    )
    assert len(cons_errors) == 0, f"Conservation errors in step 1: {cons_errors}"
    
    # Verify second step valencies and conservation
    step2 = pred["pathway"][1]
    assert step2["reagent"] == "H2O"
    assert step2["byproduct"] == "OH-"
    
    r_state2 = step2["reactant_state"]
    p_state2 = step2["product_state"]
    
    v_errors_r2 = ChemicalValidator.validate_valency(r_state2)
    v_errors_p2 = ChemicalValidator.validate_valency(p_state2)
    assert len(v_errors_r2) == 0, f"Step 2 reactant valency errors: {v_errors_r2}"
    assert len(v_errors_p2) == 0, f"Step 2 product valency errors: {v_errors_p2}"
    
    cons_errors2 = ChemicalValidator.validate_step_conservation(
        r_state2, 
        step2["reagent"], 
        step2["byproduct"], 
        p_state2
    )
    assert len(cons_errors2) == 0, f"Step 2 conservation errors: {cons_errors2}"
    
    print("ChemAI Camphor template valency and conservation tests: PASSED")
    print("All ChemAI tests passed successfully!")

if __name__ == "__main__":
    test_chem_ai_template()
