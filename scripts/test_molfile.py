import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.cdxml_parser import CDXMLParser

def test_molfile_roundtrip():
    # A simple water molecule in Molfile format
    mol_sample = """Water Molecule
  ChemAI  2.0
Created for scientific publication compatibility
  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
   10.0000   10.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  -10.0000   10.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  1  3  1  0  0  0  0
M  CHG  1   1  -1
M  END
"""
    
    # 1. Parse Molfile
    parsed = CDXMLParser.parse_molfile(mol_sample)
    print("Parsed Molfile:")
    print(parsed)
    assert len(parsed["atoms"]) == 3
    assert len(parsed["bonds"]) == 2
    assert parsed["atoms"][0]["element"] == 8
    assert parsed["atoms"][0]["charge"] == -1
    
    # 2. Serialize back to Molfile
    serialized = CDXMLParser.to_molfile(parsed)
    print("\nSerialized Molfile:")
    print(serialized)
    assert "V2000" in serialized
    assert "M  CHG" in serialized
    assert "M  END" in serialized
    
    # 3. Parse roundtrip
    roundtrip = CDXMLParser.parse_molfile(serialized)
    assert len(roundtrip["atoms"]) == 3
    assert len(roundtrip["bonds"]) == 2
    assert roundtrip["atoms"][0]["charge"] == -1
    
    print("\nMolfile V2000 Serialization Roundtrip: OK")

if __name__ == "__main__":
    test_molfile_roundtrip()
