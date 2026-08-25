import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.nmr_predictor import NMRPredictor
from core.nmr_renderer import NMRRenderer

def test_nmr_predictions_and_plots():
    smiles = "OC1CC2CCC1(C)C2(C)C" # Isoborneol
    
    # 1. Test Prediction
    nmr_data = NMRPredictor.predict_nmr(smiles)
    print("Predicted NMR Data:")
    print(nmr_data)
    
    assert "1H" in nmr_data
    assert "13C" in nmr_data
    assert len(nmr_data["1H"]) > 0
    assert len(nmr_data["13C"]) > 0
    
    # 2. Test Rendering 1H Figure
    fig_1h = NMRRenderer.render_1h_spectrum(nmr_data["1H"])
    assert fig_1h is not None
    assert len(fig_1h.data) == 1
    print("1H-NMR Plotly graph created successfully.")
    
    # 3. Test Rendering 13C Figure
    fig_13c = NMRRenderer.render_13c_spectrum(nmr_data["13C"])
    assert fig_13c is not None
    assert len(fig_13c.data) == 1
    print("13C-NMR Plotly graph created successfully.")
    
    print("\nNMR Spectrometer Simulation Unit Tests: PASSED")

if __name__ == "__main__":
    test_nmr_predictions_and_plots()
