# DEPRECATED: This module is legacy RDKit rule-based code.
# The active production path now runs RDKit-free via core/vector_renderer.py.

# pyrefly: ignore [missing-import]
from rdkit import Chem
# pyrefly: ignore [missing-import]
from rdkit.Chem import rdDepictor
# pyrefly: ignore [missing-import]
from rdkit.Chem.Draw import rdMolDraw2D

def is_valid_smiles(smiles: str) -> bool:
    """
    Checks if a SMILES string is syntactically and chemically valid according to RDKit.
    """
    if not smiles or not isinstance(smiles, str) or smiles.strip() == "":
        return False
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol is not None
    except Exception:
        return False

def smiles_to_chemdraw_svg(mol_input, arrows=None, dark_mode=True) -> str:
    """
    Converts a SMILES string or RDKit Mol object into a ChemDraw-style SVG.
    Strictly calibrated to academic standards (similar to ACS Document 1996):
    - bondLength = 30
    - lineWidth = 1.8
    - fontSize = 12
    - sans-serif font
    - white background
    - pre-kekulized molecule
    Supports drawing curved electron-pushing arrows by post-processing the SVG.
    """
    import math
    if mol_input is None:
        return ""
        
    if isinstance(mol_input, str):
        if mol_input.strip() == "":
            return ""
        mol = Chem.MolFromSmiles(mol_input)
        if mol is None:
            # Return a clean error SVG rather than failing
            return (
                f'<svg width="400" height="400" viewBox="0 0 400 400" xmlns="http://www.w3.org/2000/svg">'
                f'<rect width="100%" height="100%" fill="white"/>'
                f'<text x="50%" y="50%" dominant-baseline="middle" text-anchor="middle" '
                f'font-family="sans-serif" font-size="14" fill="#d9534f">Ungültiges SMILES: {mol_input}</text>'
                f'</svg>'
            )
    else:
        # It's already a Mol object
        mol = mol_input

    # Make a copy and kekulize the molecule
    mol = Chem.Mol(mol)
    try:
        Chem.Kekulize(mol)
    except Exception:
        # Fallback to original aromatic molecule if kekulization fails
        pass

    # Compute 2D coordinates for drawing if not already present
    if mol.GetNumConformers() == 0:
        rdDepictor.Compute2DCoords(mol)

    # Initialize the SVG drawing canvas (400x400)
    drawer = rdMolDraw2D.MolDraw2DSVG(400, 400)
    opts = drawer.drawOptions()

    # Apply strict academic rendering options (ACS style)
    opts.fixedBondLength = 30.0
    opts.bondLineWidth = 1.8
    opts.minFontSize = 12
    opts.fixedFontSize = 12
    
    if dark_mode:
        # Transparent background for seamless dark integration
        opts.setBackgroundColour((0.0, 0.0, 0.0, 0.0))
        opts.clearBackground = True

        # Custom atom palette for dark mode contrast (inspired by mika-riesterer.de theme)
        opts.updateAtomPalette({
            1: (0.9, 0.9, 0.9),       # Hydrogen: light gray
            6: (0.97, 0.98, 0.99),   # Carbon/Bonds: off-white
            7: (0.22, 0.74, 0.97),   # Nitrogen: cyan-blue
            8: (0.96, 0.25, 0.37),   # Oxygen: red-rose
            9: (0.2, 0.83, 0.60),    # Fluorine: green-mint
            15: (0.98, 0.57, 0.24),  # Phosphorus: orange
            16: (0.98, 0.75, 0.14),  # Sulfur: yellow-gold
            17: (0.06, 0.73, 0.50),  # Chlorine: green
            35: (0.97, 0.44, 0.44),  # Bromine: light-red
            53: (0.75, 0.52, 0.99),  # Iodine: purple
        })
    else:
        # Solid white background for publication layout
        opts.setBackgroundColour((1.0, 1.0, 1.0, 1.0))
        opts.clearBackground = True

        # Dark atom palette for white background contrast
        opts.updateAtomPalette({
            1: (0.25, 0.25, 0.25),   # Hydrogen: dark gray
            6: (0.05, 0.05, 0.05),   # Carbon/Bonds: near black
            7: (0.0, 0.35, 0.85),    # Nitrogen: deep blue
            8: (0.85, 0.0, 0.15),    # Oxygen: bright red
            9: (0.0, 0.65, 0.35),    # Fluorine: forest green
            15: (0.85, 0.45, 0.0),   # Phosphorus: dark orange
            16: (0.75, 0.55, 0.0),   # Sulfur: dark gold
            17: (0.0, 0.55, 0.25),   # Chlorine: green
            35: (0.75, 0.25, 0.25),  # Bromine: brown-red
            53: (0.55, 0.25, 0.75),  # Iodine: deep purple
        })

    # Render molecule to SVG
    drawer.DrawMolecule(mol)
    
    # Get canvas coordinates of atoms before finishing drawing
    atom_coords = {}
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        try:
            pt = drawer.GetDrawCoords(idx)
            atom_coords[idx] = (pt.x, pt.y)
        except Exception:
            pass

    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()

    # If there are arrows to draw, inject them into the SVG text
    if arrows and atom_coords:
        markers_def = """
        <defs>
            <marker id="arrowhead-red" markerUnits="userSpaceOnUse" markerWidth="6.5" markerHeight="4.5" refX="5.5" refY="2.25" orient="auto">
                <polygon points="0 0, 6.5 2.25, 0 4.5" fill="#ef4444" />
            </marker>
            <marker id="arrowhead-cyan" markerUnits="userSpaceOnUse" markerWidth="6.5" markerHeight="4.5" refX="5.5" refY="2.25" orient="auto">
                <polygon points="0 0, 6.5 2.25, 0 4.5" fill="#00f0ff" />
            </marker>
            <marker id="arrowhead-purple" markerUnits="userSpaceOnUse" markerWidth="6.5" markerHeight="4.5" refX="5.5" refY="2.25" orient="auto">
                <polygon points="0 0, 6.5 2.25, 0 4.5" fill="#c084fc" />
            </marker>
            <marker id="arrowhead-green" markerUnits="userSpaceOnUse" markerWidth="6.5" markerHeight="4.5" refX="5.5" refY="2.25" orient="auto">
                <polygon points="0 0, 6.5 2.25, 0 4.5" fill="#10b981" />
            </marker>
        </defs>
        """
        
        arrow_paths = []
        for arrow in arrows:
            src = arrow.get("source")
            tgt = arrow.get("target")
            color = arrow.get("color", "#ef4444")
            
            # Map color to marker ID
            marker_id = "arrowhead-red"
            if color == "#00f0ff":
                marker_id = "arrowhead-cyan"
            elif color == "#c084fc":
                marker_id = "arrowhead-purple"
            elif color == "#10b981":
                marker_id = "arrowhead-green"
                
            # Get start coordinates
            if isinstance(src, tuple):
                # Bond midpoint
                idx1, idx2 = src
                if idx1 in atom_coords and idx2 in atom_coords:
                    x1 = (atom_coords[idx1][0] + atom_coords[idx2][0]) / 2.0
                    y1 = (atom_coords[idx1][1] + atom_coords[idx2][1]) / 2.0
                else:
                    continue
            else:
                # Single atom
                if src in atom_coords:
                    x1, y1 = atom_coords[src]
                else:
                    continue
                    
            # Get target coordinates
            if tgt in atom_coords:
                x2, y2 = atom_coords[tgt]
            else:
                continue
                
            # Calculate distance and directional vector
            dx = x2 - x1
            dy = y2 - y1
            dist = math.sqrt(dx*dx + dy*dy)
            if dist == 0:
                continue
                
            # Adjust endpoints to start slightly after the source and end before the target label
            start_offset = 6.0 if isinstance(src, tuple) else 10.0
            target_offset = 14.0
            
            if dist > (start_offset + target_offset + 5):
                ux = dx / dist
                uy = dy / dist
                x1_adj = x1 + ux * start_offset
                y1_adj = y1 + uy * start_offset
                x2_adj = x2 - ux * target_offset
                y2_adj = y2 - uy * target_offset
            else:
                x1_adj, y1_adj = x1, y1
                x2_adj, y2_adj = x2, y2
                
            # Recalculate direction and perpendicular curving vector for adjusted points
            dx_adj = x2_adj - x1_adj
            dy_adj = y2_adj - y1_adj
            dist_adj = math.sqrt(dx_adj*dx_adj + dy_adj*dy_adj)
            
            xm = (x1_adj + x2_adj) / 2.0
            ym = (y1_adj + y2_adj) / 2.0
            
            if dist_adj > 0:
                px = -dy_adj / dist_adj
                py = dx_adj / dist_adj
            else:
                px, py = 0, 0
            
            # Curve offset (curviness): 18 pixels perpendicular offset
            curve_offset = 18.0
            
            # Select the curving direction that curves AWAY from the rest of the molecule
            xc1 = xm + px * curve_offset
            yc1 = ym + py * curve_offset
            xc2 = xm - px * curve_offset
            yc2 = ym - py * curve_offset
            
            excluded_indices = {tgt}
            if isinstance(src, tuple):
                excluded_indices.update(src)
            else:
                excluded_indices.add(src)
                
            def min_dist_to_others(xc, yc):
                min_d = 9999.0
                for idx, (ax, ay) in atom_coords.items():
                    if idx not in excluded_indices:
                        d = math.sqrt((xc - ax)**2 + (yc - ay)**2)
                        if d < min_d:
                            min_d = d
                return min_d
                
            d1 = min_dist_to_others(xc1, yc1)
            d2 = min_dist_to_others(xc2, yc2)
            
            if d1 >= d2:
                xc, yc = xc1, yc1
            else:
                xc, yc = xc2, yc2
            
            # Construct SVG path with adjusted coordinates
            path = f'<path d="M {x1_adj:.1f},{y1_adj:.1f} Q {xc:.1f},{yc:.1f} {x2_adj:.1f},{y2_adj:.1f}" fill="none" stroke="{color}" stroke-width="2.5" marker-end="url(#{marker_id})" />'
            arrow_paths.append(path)
            
        if arrow_paths:
            # Inject markers and paths before the closing </svg> tag
            idx_svg_close = svg.rfind("</svg>")
            if idx_svg_close != -1:
                injected = markers_def + "\n" + "\n".join(arrow_paths) + "\n"
                svg = svg[:idx_svg_close] + injected + svg[idx_svg_close:]

    return svg
