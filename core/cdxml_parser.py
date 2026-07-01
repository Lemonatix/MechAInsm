import xml.etree.ElementTree as ET
import re

class CDXMLParser:
    """
    Parses standard ChemDraw XML (CDXML) files/strings to extract:
    - Atoms (nodes): id, x, y coordinates, element, charge, map number.
    - Bonds: id, begin node, end node, order, display style (wedge/hash).
    - Curved Arrows: id, type, curve control points.
    """
    
    @staticmethod
    def parse(cdxml_str: str) -> dict:
        if not cdxml_str:
            return {"atoms": [], "bonds": [], "arrows": []}
            
        # Clean potential XML prefixes or namespace declarations to simplify parsing
        cdxml_str = re.sub(r'\sxmlns="[^"]+"', '', cdxml_str)
        
        try:
            root = ET.fromstring(cdxml_str)
        except Exception as e:
            # If parsing fails, return empty structure instead of crashing
            return {"atoms": [], "bonds": [], "arrows": [], "error": str(e)}
            
        atoms = []
        bonds = []
        arrows = []
        
        # Helper to parse coordinates string e.g. "120.5 310.2" -> (120.5, 310.2)
        def parse_coords(coord_str: str):
            if not coord_str:
                return 0.0, 0.0
            parts = coord_str.strip().split()
            if len(parts) >= 2:
                try:
                    return float(parts[0]), float(parts[1])
                except ValueError:
                    pass
            return 0.0, 0.0
            
        # Iterate all nodes (<n>) in the XML
        for node in root.findall(".//n"):
            node_id = node.get("id")
            if not node_id:
                continue
                
            p_str = node.get("p", "0.0 0.0")
            x, y = parse_coords(p_str)
            
            # Element defaults to Carbon (6) in CDXML if not specified
            element_str = node.get("Element", "6")
            try:
                element = int(element_str)
            except ValueError:
                element = 6  # fallback to Carbon
                
            charge_str = node.get("Charge", "0")
            try:
                charge = int(charge_str)
            except ValueError:
                charge = 0
                
            map_num_str = node.get("AtomMapNum", "0")
            try:
                map_num = int(map_num_str)
            except ValueError:
                map_num = 0
                
            atoms.append({
                "id": node_id,
                "x": x,
                "y": y,
                "element": element,
                "charge": charge,
                "map_num": map_num,
                "label": node.get("Node_Type", "")
            })
            
        # Iterate all bonds (<b>) in the XML
        for bond in root.findall(".//b"):
            bond_id = bond.get("id")
            begin = bond.get("B")
            end = bond.get("E")
            if not bond_id or not begin or not end:
                continue
                
            # Default bond order is 1 (single)
            order_str = bond.get("Order", "1")
            try:
                order = float(order_str)
            except ValueError:
                order = 1.0
                
            bonds.append({
                "id": bond_id,
                "begin": begin,
                "end": end,
                "order": order,
                "display": bond.get("Display", "")
            })
            
        # Iterate all arrows (<arrow>) in the XML
        for arrow in root.findall(".//arrow"):
            arrow_id = arrow.get("id")
            if not arrow_id:
                continue
                
            arrow_type = arrow.get("ArrowType", "Curved")
            points_str = arrow.get("CurvePoints", "")
            points = []
            
            if points_str:
                parts = points_str.strip().split()
                # Parse flat list of float coordinates [x1, y1, x2, y2, ...]
                for i in range(0, len(parts) - 1, 2):
                    try:
                        points.append((float(parts[i]), float(parts[i+1])))
                    except ValueError:
                        pass
                        
            arrows.append({
                "id": arrow_id,
                "type": arrow_type,
                "points": points,
                "color": arrow.get("Color", "#ef4444")
            })
            
        return {
            "atoms": atoms,
            "bonds": bonds,
            "arrows": arrows
        }
        
    @staticmethod
    def to_xml(cdxml_data: dict) -> str:
        """
        Serializes a Python dict of atoms, bonds, and arrows back into a standard CDXML XML string.
        """
        root = ET.Element("CDXML")
        page = ET.SubElement(root, "page")
        frag = ET.SubElement(page, "fragment")
        
        for atom in cdxml_data.get("atoms", []):
            node = ET.SubElement(frag, "n")
            node.set("id", str(atom["id"]))
            node.set("p", f"{atom['x']:.2f} {atom['y']:.2f}")
            node.set("Element", str(atom.get("element", 6)))
            if atom.get("charge", 0) != 0:
                node.set("Charge", str(atom["charge"]))
            if atom.get("map_num", 0) != 0:
                node.set("AtomMapNum", str(atom["map_num"]))
            if atom.get("label"):
                node.set("Node_Type", atom["label"])
                
        for bond in cdxml_data.get("bonds", []):
            b = ET.SubElement(frag, "b")
            b.set("id", str(bond["id"]))
            b.set("B", str(bond["begin"]))
            b.set("E", str(bond["end"]))
            if bond.get("order", 1.0) != 1.0:
                # Convert float order (e.g. 2.0) to int string (e.g. "2") if integer
                order_val = bond["order"]
                order_str = str(int(order_val)) if order_val.is_integer() else str(order_val)
                b.set("Order", order_str)
            if bond.get("display"):
                b.set("Display", bond["display"])
                
        for arrow in cdxml_data.get("arrows", []):
            arr = ET.SubElement(page, "arrow")
            arr.set("id", str(arrow["id"]))
            arr.set("ArrowType", arrow.get("type", "Curved"))
            pts = arrow.get("points", [])
            pts_str = " ".join(f"{x:.2f} {y:.2f}" for x, y in pts)
            arr.set("CurvePoints", pts_str)
            if arrow.get("color"):
                arr.set("Color", arrow["color"])
                
        # Serialize XML to string
        try:
            xml_str = ET.tostring(root, encoding="utf-8").decode("utf-8")
            return '<?xml version="1.0" encoding="UTF-8" ?>\n' + xml_str
        except Exception as e:
            return f"<!-- Error during serialization: {str(e)} -->"

    @staticmethod
    def parse_molfile(mol_str: str) -> dict:
        """
        Parses an MDL Molfile (V2000) string into the standard atoms/bonds dictionary structure.
        """
        atoms = []
        bonds = []
        
        if not mol_str:
            return {"atoms": [], "bonds": [], "arrows": []}
            
        lines = mol_str.splitlines()
        if len(lines) < 4:
            return {"atoms": [], "bonds": [], "arrows": []}
            
        # Parse counts line (line 4)
        counts_line = lines[3]
        if len(counts_line) < 6:
            return {"atoms": [], "bonds": [], "arrows": []}
            
        try:
            num_atoms = int(counts_line[0:3].strip())
            num_bonds = int(counts_line[3:6].strip())
        except ValueError:
            return {"atoms": [], "bonds": [], "arrows": []}
            
        atom_start = 4
        bond_start = atom_start + num_atoms
        
        # 1. Parse Atom Block
        for i in range(num_atoms):
            line_idx = atom_start + i
            if line_idx >= len(lines):
                break
            line = lines[line_idx]
            if len(line) < 34:
                continue
                
            try:
                x = float(line[0:10].strip())
                y = float(line[10:20].strip())
                symbol = line[31:34].strip()
            except ValueError:
                continue
                
            # Map symbol to atomic number
            symbol_to_elem = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "Cl": 17, "Br": 35, "I": 53}
            element = symbol_to_elem.get(symbol, 6)
            
            # Molfile atom indices are 1-based in bonds, we save them as string IDs
            atoms.append({
                "id": str(i + 1),
                "x": x,
                "y": y,
                "element": element,
                "charge": 0,  # parsed from properties block later
                "map_num": 0,
                "label": "" if symbol == "C" else symbol
            })
            
        # 2. Parse Bond Block
        for i in range(num_bonds):
            line_idx = bond_start + i
            if line_idx >= len(lines):
                break
            line = lines[line_idx]
            if len(line) < 9:
                continue
                
            try:
                b = line[0:3].strip()
                e = line[3:6].strip()
                order_code = int(line[6:9].strip())
            except ValueError:
                continue
                
            # Map order codes: 1 -> single, 2 -> double, 3 -> triple, 4 -> aromatic
            order = float(order_code)
            
            bonds.append({
                "id": f"b{i+1}",
                "begin": b,
                "end": e,
                "order": order,
                "display": ""
            })
            
        # 3. Parse Properties (e.g. Charges)
        atom_by_id = {a["id"]: a for a in atoms}
        for line in lines[bond_start + num_bonds:]:
            if line.startswith("M  CHG"):
                # Format: M  CHG num_entries entry1_idx entry1_val ...
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        num_entries = int(parts[2])
                        for idx in range(num_entries):
                            atom_idx = parts[3 + idx*2]
                            charge_val = int(parts[4 + idx*2])
                            if atom_idx in atom_by_id:
                                # In MDL molfiles, charges are stored as absolute values or delta-coded.
                                # E.g., charge_val = 1 is +1, -1 is -1.
                                atom_by_id[atom_idx]["charge"] = charge_val
                    except (ValueError, IndexError):
                        pass
                        
        return {
            "atoms": atoms,
            "bonds": bonds,
            "arrows": []  # Molfiles do not natively support mechanism arrows
        }

    @staticmethod
    def to_molfile(cdxml_data: dict) -> str:
        """
        Serializes a Python dict of atoms and bonds into a standard MDL Molfile (V2000) string.
        """
        atoms = cdxml_data.get("atoms", [])
        bonds = cdxml_data.get("bonds", [])
        
        # Header
        lines = [
            "MechAInsm Generated",
            "  ChemAI  2.0",
            "Created for scientific publication compatibility",
        ]
        
        # Counts line
        num_atoms = len(atoms)
        num_bonds = len(bonds)
        lines.append(f"{num_atoms:3d}{num_bonds:3d}  0  0  0  0  0  0  0  0999 V2000")
        
        # Map original IDs (which might be arbitrary strings) to 1-based integer indices
        id_map = {}
        elem_symbols = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}
        
        # 1. Atom Block
        for idx, atom in enumerate(atoms):
            id_map[atom["id"]] = idx + 1
            x = atom.get("x", 0.0)
            y = atom.get("y", 0.0)
            el_num = atom.get("element", 6)
            sym = elem_symbols.get(el_num, "C")
            
            # Format atom line: x, y, z (0.0), symbol, etc.
            lines.append(f"{x:10.4f}{y:10.4f}    0.0000 {sym:<3s} 0  0  0  0  0  0  0  0  0  0  0  0")
            
        # 2. Bond Block
        for idx, bond in enumerate(bonds):
            b = id_map.get(bond["begin"])
            e = id_map.get(bond["end"])
            if not b or not e:
                continue
            order_val = bond.get("order", 1.0)
            # Map order float to integer code
            order_code = int(order_val) if order_val.is_integer() else 1
            
            lines.append(f"{b:3d}{e:3d}{order_code:3d}  0  0  0  0")
            
        # 3. Charge Block (M CHG property)
        charge_entries = []
        for idx, atom in enumerate(atoms):
            charge = atom.get("charge", 0)
            if charge != 0:
                charge_entries.append((idx + 1, charge))
                
        if charge_entries:
            # Group charges in lines of maximum 8 entries
            for i in range(0, len(charge_entries), 8):
                chunk = charge_entries[i:i+8]
                line_parts = ["M  CHG", f"{len(chunk):3d}"]
                for atom_idx, val in chunk:
                    line_parts.append(f"{atom_idx:4d}")
                    line_parts.append(f"{val:4d}")
                lines.append(" ".join(line_parts))
                
        lines.append("M  END")
        return "\n".join(lines) + "\n"
