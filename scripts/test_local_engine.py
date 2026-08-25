import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.chem_ai import ChemAI
from models.validator import ChemicalValidator

def test_local_engine_pathways():
    # 1. Camphor Reduction
    res_camphor = ChemAI.predict_mechanism("O=C1CC2CCC1(C)C2", "LiAlH4")
    assert res_camphor["status"] == "success"
    validate_pathway(res_camphor["prediction"]["pathway"], "Camphor Reduction")
    
    # 2. Esterification
    res_ester = ChemAI.predict_mechanism("CC(=O)O", "CCO")
    assert res_ester["status"] == "success"
    validate_pathway(res_ester["prediction"]["pathway"], "Esterification")
    
    # 3. Aldol Addition
    res_aldol = ChemAI.predict_mechanism("CC(=O)C", "OH-")
    assert res_aldol["status"] == "success"
    validate_pathway(res_aldol["prediction"]["pathway"], "Aldol Addition")
    
    # 4. SN2 Substitution
    res_sn2 = ChemAI.predict_mechanism("CC(Cl)C", "OH-")
    assert res_sn2["status"] == "success"
    validate_pathway(res_sn2["prediction"]["pathway"], "SN2 Substitution")

def validate_pathway(pathway, name):
    print(f"\nValidating pathway: {name}")
    for idx, step in enumerate(pathway):
        step_num = step["step"]
        r_state = step["reactant_state"]
        p_state = step["product_state"]
        reag = step["reagent"]
        byp = step["byproduct"]
        
        # A. Valency check
        v_errs_r = ChemicalValidator.validate_valency(r_state)
        v_errs_p = ChemicalValidator.validate_valency(p_state)
        assert len(v_errs_r) == 0, f"Reactant valency errors in step {step_num}: {v_errs_r}"
        assert len(v_errs_p) == 0, f"Product valency errors in step {step_num}: {v_errs_p}"
        
        # B. Conservation check
        cons_errs = ChemicalValidator.validate_step_conservation(r_state, reag, byp, p_state)
        assert len(cons_errs) == 0, f"Conservation errors in step {step_num}: {cons_errs}"
        
        print(f"  Step {step_num} ({step['name']}): PASSED")

if __name__ == "__main__":
    test_local_engine_pathways()
    print("\nAll Local Graph-Rewriting Engine pathways are 100% chemically valid!")
