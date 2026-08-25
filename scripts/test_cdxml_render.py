import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.cdxml_parser import CDXMLParser
from core.vector_renderer import VectorRenderer

def test_render():
    cdxml_sample = """<?xml version="1.0" encoding="UTF-8" ?>
    <CDXML>
      <page>
        <fragment>
          <n id="1" p="100.0 100.0" Element="6" />
          <n id="2" p="130.0 100.0" Element="8" Charge="-1" />
          <b id="3" B="1" E="2" Order="1" />
        </fragment>
        <arrow id="4" ArrowType="Curved" CurvePoints="105.0 105.0 115.0 115.0 125.0 105.0" Color="#ef4444" />
      </page>
    </CDXML>
    """
    
    # 1. Parse CDXML
    parsed = CDXMLParser.parse(cdxml_sample)
    print("Parsed output:")
    print(parsed)
    assert len(parsed["atoms"]) == 2
    assert len(parsed["bonds"]) == 1
    assert len(parsed["arrows"]) == 1
    
    # 2. Serialize back to CDXML XML string
    xml_serialized = CDXMLParser.to_xml(parsed)
    print("\nSerialized CDXML:")
    print(xml_serialized)
    assert "<CDXML>" in xml_serialized
    assert '<n id="1"' in xml_serialized
    assert 'Charge="-1"' in xml_serialized
    
    # 3. Parse serialized XML to verify roundtrip integrity
    parsed_roundtrip = CDXMLParser.parse(xml_serialized)
    assert len(parsed_roundtrip["atoms"]) == 2
    assert len(parsed_roundtrip["bonds"]) == 1
    assert len(parsed_roundtrip["arrows"]) == 1
    assert parsed_roundtrip["atoms"][1]["charge"] == -1
    print("\nCDXML Serialization Roundtrip: OK")
    
    # 4. Render SVG
    svg_out = VectorRenderer.render_to_svg(parsed_roundtrip, dark_mode=True)
    print("\nRendered SVG:")
    print(svg_out)
    assert "<svg" in svg_out
    assert "</svg>" in svg_out
    assert 'fill="#ef4444"' in svg_out or 'stroke="#ef4444"' in svg_out
    
    print("\nAll CDXML parsing, rendering, and serialization tests passed successfully!")

if __name__ == "__main__":
    test_render()
