import math
from typing import Dict, List

class VectorRenderer:
    """
    Renders parsed CDXML data directly to a clean, publication-quality SVG.
    Strictly calibrated to ACS standards without RDKit dependencies:
    - Font: Helvetica/Arial (12px)
    - Bond line width: 1.8px
    - Target bond length: ~30px
    - Supports dynamic light/dark mode styling
    - Automatically computes optimal bounding box
    """
    
    # Map atomic numbers to standard label symbols and colors
    ATOM_INFO = {
        1:  {"symbol": "H",  "dark_color": "#e2e8f0", "light_color": "#334155"},
        6:  {"symbol": "C",  "dark_color": "#f8fafc", "light_color": "#0f172a"},
        7:  {"symbol": "N",  "dark_color": "#38bdf8", "light_color": "#0369a1"},
        8:  {"symbol": "O",  "dark_color": "#f43f5e", "light_color": "#be123c"},
        9:  {"symbol": "F",  "dark_color": "#34d399", "light_color": "#047857"},
        15: {"symbol": "P",  "dark_color": "#fb923c", "light_color": "#c2410c"},
        16: {"symbol": "S",  "dark_color": "#fbbf24", "light_color": "#b45309"},
        17: {"symbol": "Cl", "dark_color": "#10b981", "light_color": "#047857"},
        35: {"symbol": "Br", "dark_color": "#f87171", "light_color": "#b91c1c"},
        53: {"symbol": "I",  "dark_color": "#c084fc", "light_color": "#6d28d9"},
    }

    @classmethod
    def render_to_svg(cls, cdxml_data: dict, dark_mode: bool = True) -> str:
        atoms = cdxml_data.get("atoms", [])
        bonds = cdxml_data.get("bonds", [])
        arrows = cdxml_data.get("arrows", [])
        
        # If no atoms, return an empty placeholder SVG
        if not atoms:
            bg_color = "transparent" if dark_mode else "#ffffff"
            return f'<svg width="400" height="400" xmlns="http://www.w3.org/2000/svg" style="background: {bg_color};"></svg>'
            
        # 1. Bounding Box & Coordinate Flipping
        # CDXML Y-coordinates are cartesian (up is positive), SVG is screen space (down is positive).
        # We flip Y-coords to make them right-side up.
        xs = [a["x"] for a in atoms]
        ys = [a["y"] for a in atoms]
        
        # Also include arrow control points in the bounding box if they exist
        for arrow in arrows:
            for px, py in arrow.get("points", []):
                xs.append(px)
                ys.append(py)
                
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        
        width = max(max_x - min_x, 40)
        height = max(max_y - min_y, 40)
        
        padding = 40.0
        svg_width = width + padding * 2
        svg_height = height + padding * 2
        
        # Map to SVG positive coordinate space
        coords = {}
        for atom in atoms:
            ax = atom["x"] - min_x + padding
            ay = max_y - atom["y"] + padding  # Flipping Y
            coords[atom["id"]] = (ax, ay)
            
        # Theme colors
        stroke_color = "#f8fafc" if dark_mode else "#0f172a"
        bg_color = "transparent" if dark_mode else "#ffffff"
        text_mask_color = "#030508" if dark_mode else "#ffffff"  # to mask behind letters
        
        svg_elements = []
        
        # 2. Draw Bonds
        for bond in bonds:
            b_id = bond["begin"]
            e_id = bond["end"]
            if b_id not in coords or e_id not in coords:
                continue
                
            x1, y1 = coords[b_id]
            x2, y2 = coords[e_id]
            
            dx = x2 - x1
            dy = y2 - y1
            dist = math.sqrt(dx*dx + dy*dy)
            if dist == 0:
                continue
                
            ux = dx / dist
            uy = dy / dist
            px = -uy
            py = ux
            
            display = bond.get("display", "")
            order = bond.get("order", 1.0)
            
            if display == "WedgeBegin":
                # Solid stereochemical wedge
                w_x1 = x2 + px * 3.0
                w_y1 = y2 + py * 3.0
                w_x2 = x2 - px * 3.0
                w_y2 = y2 - py * 3.0
                points_str = f"{x1:.1f},{y1:.1f} {w_x1:.1f},{w_y1:.1f} {w_x2:.1f},{w_y2:.1f}"
                svg_elements.append(f'<polygon points="{points_str}" fill="{stroke_color}" />')
                
            elif display == "HashBegin":
                # Hashed stereochemical wedge
                num_hashes = 8
                for i in range(num_hashes):
                    t = i / (num_hashes - 1)
                    hx = x1 + t * dx
                    hy = y1 + t * dy
                    h_w = t * 3.0  # grows wider towards the end
                    hx1 = hx + px * h_w
                    hy1 = hy + py * h_w
                    hx2 = hx - px * h_w
                    hy2 = hy - py * h_w
                    svg_elements.append(f'<line x1="{hx1:.1f}" y1="{hy1:.1f}" x2="{hx2:.1f}" y2="{hy2:.1f}" stroke="{stroke_color}" stroke-width="1.2" />')
                    
            elif order == 2.0:
                # Double bond
                offset = 3.2
                # Calculate double bond coordinates
                lx1 = x1 + px * offset
                ly1 = y1 + py * offset
                lx2 = x2 + px * offset
                ly2 = y2 + py * offset
                rx1 = x1 - px * offset
                ry1 = y1 - py * offset
                rx2 = x2 - px * offset
                ry2 = y2 - py * offset
                svg_elements.append(f'<line x1="{lx1:.1f}" y1="{ly1:.1f}" x2="{lx2:.1f}" y2="{ly2:.1f}" stroke="{stroke_color}" stroke-width="1.8" stroke-linecap="round" />')
                svg_elements.append(f'<line x1="{rx1:.1f}" y1="{ry1:.1f}" x2="{rx2:.1f}" y2="{ry2:.1f}" stroke="{stroke_color}" stroke-width="1.8" stroke-linecap="round" />')
                
            else:
                # Regular single bond
                svg_elements.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke_color}" stroke-width="1.8" stroke-linecap="round" />')
                
        # 3. Draw Atoms / Text Labels
        for atom in atoms:
            node_id = atom["id"]
            x, y = coords[node_id]
            element = atom["element"]
            charge = atom["charge"]
            
            # Skeletal carbon C atoms are not drawn unless they are specifically labeled, mapped, or charged
            info = cls.ATOM_INFO.get(element, {"symbol": "?", "dark_color": "#ffffff", "light_color": "#000000"})
            symbol = info["symbol"]
            
            # Hide C (Carbon) labels in skeletal style unless it has charge/mapping
            if symbol == "C" and charge == 0 and not atom.get("label"):
                continue
                
            color = info["dark_color"] if dark_mode else info["light_color"]
            
            # Formulate label (e.g. O, OH, NH2, NH, H)
            label = atom.get("label") or symbol
            if charge > 0:
                label += "⁺" if charge == 1 else f"^{charge}+"
            elif charge < 0:
                label += "⁻" if charge == -1 else f"^{abs(charge)}-"
                
            # Render a background rectangle to mask out bond lines passing through the label
            rect_w = len(label) * 8 + 4
            rect_h = 14
            rx = x - rect_w / 2
            ry = y - rect_h / 2
            svg_elements.append(f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rect_w:.1f}" height="{rect_h:.1f}" fill="{text_mask_color}" rx="2" />')
            
            # Render text
            svg_elements.append(
                f'<text x="{x:.1f}" y="{y:.1f}" dominant-baseline="middle" text-anchor="middle" '
                f'font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="{color}">{label}</text>'
            )
            
        # 4. Draw Curved Mechanisms Arrows
        for arrow in arrows:
            pts = arrow["points"]
            color = arrow.get("color", "#ef4444")
            
            if len(pts) < 2:
                continue
                
            # Map arrow coordinates to SVG flipped viewport space
            mapped_pts = []
            for px, py in pts:
                sx = px - min_x + padding
                sy = max_y - py + padding  # Flipping Y
                mapped_pts.append((sx, sy))
                
            # Format marker ID based on color
            marker_color_name = "red"
            if color == "#00f0ff":
                marker_color_name = "cyan"
            elif color == "#c084fc":
                marker_color_name = "purple"
            elif color == "#10b981":
                marker_color_name = "green"
                
            marker_id = f"vec-arrowhead-{marker_color_name}"
            
            # Build Bezier path string
            if len(mapped_pts) == 2:
                # Straight line
                x1, y1 = mapped_pts[0]
                x2, y2 = mapped_pts[1]
                path_d = f"M {x1:.1f},{y1:.1f} L {x2:.1f},{y2:.1f}"
            elif len(mapped_pts) == 3:
                # Quadratic Bezier
                x1, y1 = mapped_pts[0]
                xc, yc = mapped_pts[1]
                x2, y2 = mapped_pts[2]
                path_d = f"M {x1:.1f},{y1:.1f} Q {xc:.1f},{yc:.1f} {x2:.1f},{y2:.1f}"
            else:
                # Cubic Bezier (4 points) or Polyline fallback
                x1, y1 = mapped_pts[0]
                xc1, yc1 = mapped_pts[1]
                xc2, yc2 = mapped_pts[2]
                x2, y2 = mapped_pts[3]
                path_d = f"M {x1:.1f},{y1:.1f} C {xc1:.1f},{yc1:.1f} {xc2:.1f},{yc2:.1f} {x2:.1f},{y2:.1f}"
                
            svg_elements.append(
                f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="2.2" '
                f'marker-end="url(#{marker_id})" />'
            )
            
        # 5. Build Final SVG String
        markers_def = f"""
        <defs>
            <marker id="vec-arrowhead-red" markerUnits="userSpaceOnUse" markerWidth="6.5" markerHeight="4.5" refX="5.5" refY="2.25" orient="auto">
                <polygon points="0 0, 6.5 2.25, 0 4.5" fill="#ef4444" />
            </marker>
            <marker id="vec-arrowhead-cyan" markerUnits="userSpaceOnUse" markerWidth="6.5" markerHeight="4.5" refX="5.5" refY="2.25" orient="auto">
                <polygon points="0 0, 6.5 2.25, 0 4.5" fill="#00f0ff" />
            </marker>
            <marker id="vec-arrowhead-purple" markerUnits="userSpaceOnUse" markerWidth="6.5" markerHeight="4.5" refX="5.5" refY="2.25" orient="auto">
                <polygon points="0 0, 6.5 2.25, 0 4.5" fill="#c084fc" />
            </marker>
            <marker id="vec-arrowhead-green" markerUnits="userSpaceOnUse" markerWidth="6.5" markerHeight="4.5" refX="5.5" refY="2.25" orient="auto">
                <polygon points="0 0, 6.5 2.25, 0 4.5" fill="#10b981" />
            </marker>
        </defs>
        """
        
        svg_content = "\n  ".join(svg_elements)
        svg_str = (
            f'<svg width="{svg_width:.1f}" height="{svg_height:.1f}" viewBox="0 0 {svg_width:.1f} {svg_height:.1f}" '
            f'xmlns="http://www.w3.org/2000/svg" style="background: {bg_color};">\n'
            f"  {markers_def}\n"
            f"  {svg_content}\n"
            f"</svg>"
        )
        return svg_str
