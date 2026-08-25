import streamlit as st
from models.chem_ai import ChemAI
from core.vector_renderer import VectorRenderer
from core.cdxml_parser import CDXMLParser
from models.validator import ChemicalValidator
from models.nmr_predictor import NMRPredictor
from core.nmr_renderer import NMRRenderer


@st.cache_data(show_spinner="Berechne NMR-Spektren...")
def predict_nmr_cached(smiles: str) -> dict:
    """Die NMR-Vorhersage haengt nur am SMILES. Ohne Cache lief sie bei jedem
    Rerun erneut, also bei jedem Klick irgendwo in der App."""
    return NMRPredictor.predict_nmr(smiles)

def is_valid_smiles(smiles: str) -> bool:
    """
    Basic syntactical check for user input validation (RDKit-free).
    """
    if not smiles or not isinstance(smiles, str) or smiles.strip() == "":
        return False
    return True

# Set page configuration
st.set_page_config(
    page_title="MechAInsm - Chemische Reaktionsmechanismen",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

def clean_html(html_str: str) -> str:
    """
    Strips leading/trailing whitespace from each line and removes blank lines.
    This prevents the Streamlit Markdown parser from treating indented HTML blocks
    as Markdown preformatted code blocks.
    """
    lines = [line.strip() for line in html_str.splitlines()]
    return "\n".join(line for line in lines if line)

# Inject custom CSS for premium mika-riesterer.de styling
st.markdown(clean_html("""
<style>
    /* Google Fonts Import */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=EB+Garamond:ital,wght@0,400..800;1,400..800&family=JetBrains+Mono:wght@300;400;500;700&display=swap');
    
    /* Global Styles */
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgba(0, 240, 255, 0.04) 0%, transparent 40%),
                    radial-gradient(circle at 90% 80%, rgba(192, 132, 252, 0.06) 0%, transparent 50%),
                    #07090e !important;
        font-family: 'Outfit', sans-serif !important;
        color: #f8fafc !important;
    }
    
    /* Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #07090e;
    }
    ::-webkit-scrollbar-thumb {
        background: #0d111c;
        border-radius: 10px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #161c2d;
    }
    
    /* Navbar Mockup */
    .navbar {
        width: 100%;
        background: rgba(7, 9, 14, 0.65);
        backdrop-filter: blur(15px);
        -webkit-backdrop-filter: blur(15px);
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 2.5rem;
        border-radius: 12px;
    }
    .nav-container {
        max-width: 1100px;
        margin: 0 auto;
        padding: 1rem 2rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .nav-logo {
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        font-size: 1.5rem;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        background: linear-gradient(90deg, #00f0ff, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-decoration: none;
    }
    .nav-links {
        display: flex;
        gap: 2rem;
    }
    .nav-links a {
        font-family: 'Outfit', sans-serif;
        font-size: 0.95rem;
        font-weight: 500;
        color: #94a3b8;
        position: relative;
        padding: 0.25rem 0;
        text-decoration: none;
        transition: all 0.35s ease;
    }
    .nav-links a:hover, .nav-links a.active {
        color: #f8fafc;
    }
    .nav-links a::after {
        content: '';
        position: absolute;
        bottom: 0;
        left: 0;
        width: 0;
        height: 2px;
        background: linear-gradient(90deg, #00f0ff, #c084fc);
        transition: all 0.35s ease;
    }
    .nav-links a:hover::after, .nav-links a.active::after {
        width: 100%;
    }
    
    /* Hero Title and Subtitle */
    .hero-name {
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        font-size: 3.8rem;
        line-height: 1.1;
        background: linear-gradient(90deg, #00f0ff, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        letter-spacing: -1px;
    }
    .hero-subtitle {
        font-family: 'Outfit', sans-serif;
        font-size: 1.2rem;
        color: #94a3b8;
        margin-bottom: 1.5rem;
        line-height: 1.6;
    }
    
    /* Typing Container mimicking site typing animation style */
    .typing-container {
        display: flex;
        align-items: center;
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.15rem;
        color: #00f0ff;
        min-height: 2rem;
        margin-bottom: 1rem;
    }
    .typing-container span::after {
        content: '_';
        animation: blink 0.8s infinite;
        font-weight: bold;
        color: #00f0ff;
    }
    @keyframes blink {
        0%, 100% { opacity: 1; }
        50% { opacity: 0; }
    }
    
    /* Features grid */
    .features-container {
        display: flex;
        gap: 1rem;
        margin-top: 1rem;
        flex-wrap: wrap;
    }
    .feature-badge {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.85rem;
        color: #94a3b8;
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        padding: 0.4rem 0.75rem;
    }
    .feature-badge svg {
        color: #00f0ff;
    }
    
    /* Atomic Orbit Animation styles */
    .profile-orbit-wrapper {
        width: 240px;
        height: 240px;
        margin: 0 auto;
        position: relative;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .profile-svg {
        width: 100%;
        height: 100%;
        display: block;
    }
    .orbit-path {
        stroke-dasharray: 6 6;
        opacity: 0.25;
        transition: all 0.35s ease;
    }
    .profile-orbit-wrapper:hover .orbit-path {
        opacity: 0.55;
    }
    .nucleus-glow {
        filter: drop-shadow(0 0 8px #c084fc);
        animation: pulse-glow 4s ease-in-out infinite;
        transform-origin: center;
    }
    @keyframes pulse-glow {
        0%, 100% { opacity: 0.75; transform: scale(1); }
        50% { opacity: 1; transform: scale(1.02); }
    }
    .electron-group-1 {
        transform-origin: 110px 110px;
        transform: rotate(30deg);
    }
    .electron-group-2 {
        transform-origin: 110px 110px;
        transform: rotate(-30deg);
    }
    .electron-group-3 {
        transform-origin: 110px 110px;
        transform: rotate(90deg);
    }
    .electron {
        offset-path: path('M 15 110 a 95 32 0 1 0 190 0 a 95 32 0 1 0 -190 0');
        offset-rotate: auto;
        animation: travel-orbit 6s linear infinite;
    }
    .electron-1 {
        animation-duration: 5s;
        animation-delay: 0s;
        filter: drop-shadow(0 0 5px #00f0ff);
    }
    .electron-2 {
        animation-duration: 7s;
        animation-delay: -2s;
        filter: drop-shadow(0 0 5px #c084fc);
    }
    .electron-3 {
        animation-duration: 6s;
        animation-delay: -4s;
        filter: drop-shadow(0 0 5px #10b981);
    }
    @keyframes travel-orbit {
        0% { offset-distance: 0%; }
        100% { offset-distance: 100%; }
    }
    
    /* Form & Card styling (Glassmorphism) */
    div[data-testid="stForm"], .st-key-result-container {
        background: rgba(13, 17, 28, 0.7) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 16px !important;
        backdrop-filter: blur(12px) !important;
        -webkit-backdrop-filter: blur(12px) !important;
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.05) !important;
        padding: 2.5rem !important;
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1) !important;
        margin-top: 2rem !important;
    }
    div[data-testid="stForm"]:hover, .st-key-result-container:hover {
        border-color: rgba(255, 255, 255, 0.15) !important;
        box-shadow: 0 25px 50px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
    }
    
    /* Input formatting override */
    div[data-baseweb="input"] {
        background-color: #030508 !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 8px !important;
        color: #f8fafc !important;
        transition: all 0.3s ease !important;
    }
    div[data-baseweb="input"]:focus-within {
        border-color: #00f0ff !important;
        box-shadow: 0 0 15px rgba(0, 240, 255, 0.2) !important;
    }
    input {
        color: #f8fafc !important;
        font-family: 'JetBrains Mono', monospace !important;
    }
    
    /* Submit Button styling */
    div[data-testid="stFormSubmitButton"] button, 
    button[kind="secondaryFormSubmit"], 
    .stButton > button {
        background: linear-gradient(90deg, #00f0ff, #c084fc) !important;
        color: #07090e !important;
        border: none !important;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.5rem !important;
        box-shadow: 0 4px 14px rgba(0, 240, 255, 0.2) !important;
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    div[data-testid="stFormSubmitButton"] button:hover,
    button[kind="secondaryFormSubmit"]:hover,
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(0, 240, 255, 0.4) !important;
        color: #07090e !important;
    }
    
    /* Custom Periodic Element Milestone Tile */
    .element-tile {
        width: 72px;
        height: 72px;
        border: 2px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        background: rgba(255, 255, 255, 0.015);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        position: relative;
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.3);
        cursor: pointer;
    }
    .element-tile:hover {
        transform: scale(1.1);
        box-shadow: 0 0 15px var(--tile-color);
        border-color: var(--tile-color);
    }
    .element-tile .atomic-number {
        position: absolute;
        top: 3px;
        left: 5px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.65rem;
        color: #94a3b8;
    }
    .element-tile .element-symbol {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        font-size: 1.7rem;
        line-height: 1.1;
        color: var(--tile-color);
    }
    .element-tile .element-name {
        font-size: 0.55rem;
        text-transform: uppercase;
        letter-spacing: 0.2px;
        color: #94a3b8;
        margin-top: 1px;
    }
    .group-nonmetal {
        --tile-color: #00f0ff;
        border-color: rgba(0, 240, 255, 0.25);
    }
    .group-alkali {
        --tile-color: #c084fc;
        border-color: rgba(192, 132, 252, 0.25);
    }
    .group-nonmetal-c {
        --tile-color: #10b981;
        border-color: rgba(16, 185, 129, 0.25);
    }
    
    /* LaTeX / Milestone text card styling */
    .latex-card {
        border-left: 2px solid rgba(255, 255, 255, 0.04) !important;
        padding-left: 1.5rem !important;
        transition: all 0.35s ease !important;
        margin-bottom: 1.5rem !important;
    }
    .latex-card:hover {
        border-left-color: var(--tile-color) !important;
    }
    
    /* Info badges */
    .badge {
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 500;
        background-color: rgba(255, 255, 255, 0.04) !important;
        border: 1px solid rgba(255, 255, 255, 0.08);
        color: #94a3b8 !important;
        margin-right: 0.5rem;
        font-family: 'Outfit', sans-serif;
    }
    .badge-confidence {
        background-color: rgba(16, 185, 129, 0.1) !important;
        border: 1px solid rgba(16, 185, 129, 0.2);
        color: #10b981 !important;
    }
    
    /* Horizontal scroll mechanism layout styling */
    .mechanism-scroll-container {
        display: flex;
        flex-direction: row;
        overflow-x: auto;
        align-items: stretch;
        gap: 0.5rem;
        padding: 1.5rem 1rem;
        background: rgba(13, 17, 28, 0.45);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        margin: 2rem 0;
        box-shadow: inset 0 2px 8px rgba(0, 0, 0, 0.6);
        min-height: 480px;
    }
    .mechanism-state-card {
        display: flex;
        flex-direction: column;
        background: rgba(3, 5, 8, 0.65);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        padding: 1rem;
        min-width: 320px;
        max-width: 320px;
        transition: all 0.35s ease;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.4);
    }
    .mechanism-state-card:hover {
        border-color: #ef4444;
        box-shadow: 0 12px 30px rgba(239, 68, 68, 0.15);
    }
    .mechanism-state-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        padding-bottom: 0.5rem;
        margin-bottom: 0.75rem;
    }
    .mechanism-state-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
        font-size: 0.95rem;
        color: #f8fafc;
    }
    .mechanism-state-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        background: rgba(239, 68, 68, 0.1);
        border: 1px solid rgba(239, 68, 68, 0.2);
        color: #ef4444;
        padding: 0.15rem 0.4rem;
        border-radius: 4px;
    }
    .mechanism-svg-wrapper {
        flex-grow: 1;
        display: flex;
        justify-content: center;
        align-items: center;
        background: #ffffff;
        border-radius: 8px;
        padding: 0.25rem;
        min-height: 280px;
        max-height: 280px;
        overflow: hidden;
    }
    .mechanism-svg-wrapper svg {
        width: 100%;
        height: 100%;
        max-height: 280px;
    }
    .mechanism-state-desc {
        font-size: 0.8rem;
        color: #94a3b8;
        line-height: 1.4;
        margin-top: 0.75rem;
        min-height: 60px;
        max-height: 60px;
        overflow-y: auto;
    }
    .mechanism-arrow-card {
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        min-width: 95px;
        max-width: 95px;
        padding: 0 0.5rem;
        text-align: center;
    }
    .mechanism-arrow-reagent {
        font-family: 'Outfit', sans-serif;
        font-size: 0.8rem;
        font-weight: 600;
        color: #38bdf8;
        margin-bottom: 0.25rem;
        white-space: nowrap;
        text-overflow: ellipsis;
        overflow: hidden;
        max-width: 100%;
    }
    .mechanism-arrow-svg {
        width: 60px;
        height: 20px;
    }
    .mechanism-arrow-byproduct {
        font-family: 'Outfit', sans-serif;
        font-size: 0.75rem;
        font-weight: 500;
        color: #f43f5e;
        margin-top: 0.25rem;
        white-space: nowrap;
        text-overflow: ellipsis;
        overflow: hidden;
        max-width: 100%;
    }
    
    /* Hide Streamlit default Deploy button, Header, Footer, and Hamburger Menu */
    .stDeployButton, header[data-testid="stHeader"], footer, #MainMenu {
        visibility: hidden !important;
        display: none !important;
    }
</style>
"""), unsafe_allow_html=True)

# Sticky navigation bar at the top (mocked)
st.markdown(clean_html("""
<header class="navbar">
    <div class="nav-container">
        <a href="#" class="nav-logo">MechAInsm</a>
        <nav class="nav-links">
            <a href="#" class="active">Home</a>
            <a href="#">Predictor</a>
            <a href="#">Models</a>
            <a href="https://github.com/Lemonatix" target="_blank">Github</a>
        </nav>
    </div>
</header>
"""), unsafe_allow_html=True)

# Hero Section (Side-by-side Layout: Title Block & Rotating Orbits Animation)
h_col1, h_col2 = st.columns([5, 3])
with h_col1:
    st.markdown(clean_html("""
    <div style="padding-top: 1rem;">
        <h1 class="hero-name">MechAInsm.</h1>
        <div class="typing-container">
            <span>Predicting chemical mechanisms</span>
        </div>
        <p class="hero-subtitle">
            An artificial intelligence for determining and creating interactive vizualisations 
            of chemical reaction mechanisms.
        </p>
        <div class="features-container">
            <div class="feature-badge">
                <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <polygon points="5 3 19 12 5 21 5 3"></polygon>
                </svg>
                GNN-Transformer
            </div>
            <div class="feature-badge">
                <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <circle cx="12" cy="12" r="10"></circle>
                    <polyline points="12 6 12 12 16 14"></polyline>
                </svg>
                Echtzeit
            </div>
            <div class="feature-badge">
                <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"></path>
                </svg>
                SVG Export
            </div>
        </div>
    </div>
    """), unsafe_allow_html=True)
    
with h_col2:
    st.markdown(clean_html("""
    <div class="profile-orbit-wrapper">
        <svg class="profile-svg" viewBox="0 0 220 220" width="100%" height="100%">
            <defs>
                <linearGradient id="glow-grad" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stop-color="#00f0ff" />
                    <stop offset="50%" stop-color="#c084fc" />
                    <stop offset="100%" stop-color="#10b981" />
                </linearGradient>
            </defs>
            <g class="electron-group-1">
                <ellipse class="orbit-path" cx="110" cy="110" rx="95" ry="32" fill="none" stroke="url(#glow-grad)" stroke-width="1.5" />
                <circle class="electron electron-1" r="6" fill="#00f0ff" />
            </g>
            <g class="electron-group-2">
                <ellipse class="orbit-path" cx="110" cy="110" rx="95" ry="32" fill="none" stroke="url(#glow-grad)" stroke-width="1.5" />
                <circle class="electron electron-2" r="6" fill="#c084fc" />
            </g>
            <g class="electron-group-3">
                <ellipse class="orbit-path" cx="110" cy="110" rx="95" ry="32" fill="none" stroke="url(#glow-grad)" stroke-width="1.5" />
                <circle class="electron electron-3" r="6" fill="#10b981" />
            </g>
            <circle cx="110" cy="110" r="68" fill="none" stroke="url(#glow-grad)" stroke-width="2.5" class="nucleus-glow" />
            <circle cx="110" cy="110" r="65" fill="none" stroke="rgba(255,255,255,0.15)" stroke-width="1" />
            <!-- Solid glowing nuclear node inside central orbit -->
            <circle cx="110" cy="110" r="12" fill="url(#glow-grad)" style="filter: drop-shadow(0 0 8px #c084fc);" />
        </svg>
    </div>
    """), unsafe_allow_html=True)
st.write("---")

# Sidebar for API Key and info
st.sidebar.markdown(clean_html("""
<div style="padding-top: 1rem;">
    <h3 style="font-family: 'Outfit', sans-serif; font-weight: 700; color: #f8fafc; margin-bottom: 0.5rem;">Einstellungen</h3>
</div>
"""), unsafe_allow_html=True)


visual_style_input = st.sidebar.selectbox(
    "Darstellungs-Stil",
    options=["Dark-Mode (Modern)", "Journal-Mode (ACS / ChemDraw)"],
    help="Wählen Sie, ob die Moleküle im modernen Dunkelmodus oder im klassischen wissenschaftlichen Publikationsstil (Schwarz auf Weiß) dargestellt werden."
)

st.sidebar.markdown("---")
st.sidebar.markdown(clean_html("""
<div style="font-size: 0.85rem; color: #94a3b8; line-height: 1.5;">
    <p><strong>Lokale Engine:</strong> Mechanismus- und NMR-Vorhersage laufen vollständig auf Ihrem System — kein API-Schlüssel, kein Modell-Dienst.</p>
    <p>Deckt keine Regel die Kombination ab, wird das gemeldet, statt eine Vorhersage zu raten.</p>
    <p style="color: #64748b;">Einzige Ausnahme: der Struktur-Editor im zweiten Tab lädt JSME von einem externen CDN.</p>
</div>
"""), unsafe_allow_html=True)

# HTML wrappers to center and display SVGs inside white frame cards
def wrap_svg(svg_content: str, title: str, smiles: str, accent_color: str, dark_mode: bool = True) -> str:
    if not svg_content:
        return ""
    # Inject styling to make SVG fit its container correctly
    svg_content = svg_content.replace('<svg ', '<svg style="width: 100%; height: 100%; max-height: 380px;" ')
    
    # Theme-dependent styling
    if dark_mode:
        card_bg = "rgba(13, 17, 28, 0.7)"
        card_border = "rgba(255, 255, 255, 0.08)"
        title_color = "#f8fafc"
        smiles_bg = "rgba(3, 5, 8, 0.8)"
        smiles_border = "rgba(255, 255, 255, 0.05)"
        smiles_color = "#94a3b8"
    else:
        card_bg = "#ffffff"
        card_border = "rgba(0, 0, 0, 0.12)"
        title_color = "#0f172a"
        smiles_bg = "#f1f5f9"
        smiles_border = "rgba(0, 0, 0, 0.06)"
        smiles_color = "#475569"
        
    return clean_html(f"""
    <!DOCTYPE html>
    <html>
    <head>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@500;600&family=JetBrains+Mono:wght@400&display=swap" rel="stylesheet">
        <style>
            body {{
                margin: 0;
                padding: 8px;
                box-sizing: border-box;
                background: transparent;
                overflow: hidden;
                display: flex;
                justify-content: center;
                align-items: center;
                height: 100vh;
            }}
            .card {{
                box-sizing: border-box;
                background: {card_bg};
                border: 1px solid {card_border};
                border-radius: 12px;
                padding: 1.5rem;
                backdrop-filter: blur(12px);
                -webkit-backdrop-filter: blur(12px);
                transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1);
                box-shadow: 0 10px 30px rgba(0,0,0,0.2);
                text-align: center;
                height: 100%;
                width: 100%;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
            }}
            .card:hover {{
                border-color: {accent_color};
                box-shadow: 0 0 15px {accent_color}33, 0 15px 35px rgba(0,0,0,0.3);
                transform: translateY(-4px);
            }}
            .title {{
                font-family: 'Outfit', sans-serif;
                font-weight: 600;
                font-size: 1.05rem;
                color: {title_color};
                margin-bottom: 0.75rem;
            }}
            .svg-container {{
                display: flex;
                justify-content: center;
                align-items: center;
                flex-grow: 1;
                height: 320px;
                background: transparent;
            }}
            .smiles {{
                font-family: 'JetBrains Mono', monospace;
                font-size: 0.8rem;
                color: {smiles_color};
                background: {smiles_bg};
                border: 1px solid {smiles_border};
                padding: 0.4rem;
                border-radius: 6px;
                word-break: break-all;
                margin-top: 0.75rem;
            }}
        </style>
    </head>
    <body>
        <div class="card">
            <div>
                <div class="title">{title}</div>
                <div class="svg-container">
                    {svg_content}
                </div>
            </div>
            <div class="smiles">{smiles}</div>
        </div>
    </body>
    </html>
    """)

# Reactive inputs container (Glassmorphism layout)
with st.form(key="reaktionsparameter_form"):
    st.write("### Reaktionsparameter")
    
    col1, col2 = st.columns(2)
    with col1:
        edukt_input = st.text_input(
            "Edukt-SMILES (Ausgangsstoff)", 
            value="CC(=O)O", 
            help="Geben Sie den SMILES-String des Edukts ein (z.B. CC(=O)O für Essigsäure)"
        )
        edukt_valid = is_valid_smiles(edukt_input)
        if not edukt_valid and edukt_input.strip() != "":
            st.markdown('<p style="color: #ff6b6b; font-size: 0.85rem; margin-top: 0.25rem;">⚠️ Ungültiges SMILES-Format für das Edukt</p>', unsafe_allow_html=True)

    with col2:
        reagenz_input = st.text_input(
            "Reagenz-SMILES", 
            value="CCO", 
            help="Geben Sie den SMILES-String des Reagenzes ein (z.B. CCO für Ethanol)"
        )
        reagenz_valid = is_valid_smiles(reagenz_input)
        if not reagenz_valid and reagenz_input.strip() != "":
            st.markdown('<p style="color: #ff6b6b; font-size: 0.85rem; margin-top: 0.25rem;">⚠️ Ungültiges SMILES-Format für das Reagenz</p>', unsafe_allow_html=True)

    # Enable button only if both inputs are valid and not empty
    is_valid_run = edukt_valid and reagenz_valid and edukt_input.strip() != "" and reagenz_input.strip() != ""
    
    submit_button = st.form_submit_button("Mechanismus generieren", disabled=not is_valid_run)

# Initialize session state for prediction caching
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None
if "last_inputs" not in st.session_state:
    st.session_state.last_inputs = (None, None)

if submit_button:
    with st.spinner("Berechne Reaktionsmechanismus..."):
        dark_mode = (visual_style_input == "Dark-Mode (Modern)")
        prediction_result = ChemAI.predict_mechanism(edukt_input, reagenz_input)
        st.session_state.prediction_result = prediction_result
        st.session_state.last_inputs = (edukt_input, reagenz_input)

# Display prediction result if cached
if st.session_state.prediction_result is not None:
    prediction_result = st.session_state.prediction_result
    last_edukt, last_reagenz = st.session_state.last_inputs
    
    if prediction_result.get("status") == "no_match":
        st.warning(prediction_result.get("error_message", "Keine passende Regel gefunden."))
    elif prediction_result.get("status") == "error":
        st.error(prediction_result.get("error_message", "Unbekannter Fehler."))
    elif prediction_result.get("status") == "success":
        # Extract product details
        pred = prediction_result.get("prediction", {})
        product_smiles = pred.get("product_smiles", last_edukt)
        confidence = pred.get("confidence_score", 0.0)
        
        # Generate ChemDraw-style SVGs
        dark_mode = (visual_style_input == "Dark-Mode (Modern)")
        
        steps = pred.get("pathway", [])
        if steps:
            step1 = steps[0]
            final_step = steps[-1]
            
            # Find main components for start and final states
            edukt_cdxml = ChemicalValidator.get_main_component_data(step1["reactant_state"])
            produkt_cdxml = ChemicalValidator.get_main_component_data(final_step["product_state"])
            
            edukt_svg = VectorRenderer.render_to_svg(edukt_cdxml, dark_mode=dark_mode)
            produkt_svg = VectorRenderer.render_to_svg(produkt_cdxml, dark_mode=dark_mode)
            
            # Since reagent is represented as a string, render a basic label placeholder
            reagenz_svg = f"""
            <svg width="400" height="400" xmlns="http://www.w3.org/2000/svg" style="background: transparent;">
                <text x="50%" y="50%" dominant-baseline="middle" text-anchor="middle" 
                font-family="sans-serif" font-size="28" font-weight="bold" fill='{"#f8fafc" if dark_mode else "#0f172a"}'>{last_reagenz}</text>
            </svg>
            """
        else:
            edukt_svg, reagenz_svg, produkt_svg = "", "", ""
            
        # Result Section
        with st.container():
            st.write("")
            st.markdown(clean_html('<div class="result-header" style="font-size: 1.6rem; font-weight: 600; color: #f8fafc; border-bottom: 1px solid rgba(255, 255, 255, 0.08); padding-bottom: 0.75rem; margin-bottom: 1.5rem; font-family: \'Outfit\', sans-serif;">Vorhergesagter Reaktionsmechanismus</div>'), unsafe_allow_html=True)
            
            # Dynamic CSS override for horizontal scroll container background based on theme
            wrapper_bg = "#030508" if dark_mode else "#ffffff"
            st.markdown(clean_html(f"""
            <style>
                .mechanism-svg-wrapper {{
                    background: {wrapper_bg} !important;
                }}
            </style>
            """), unsafe_allow_html=True)
            
            # Metadata Row
            model_info = prediction_result.get("model_metadata", {})
            st.markdown(clean_html(f"""
            <div>
                <span class="badge">Modell: {model_info.get("name", "GNN-Transformer")} ({model_info.get("version", "1.0")})</span>
                <span class="badge badge-confidence">Konfidenz: {confidence * 100:.1f}%</span>
            </div><br>"""), unsafe_allow_html=True)
            
            # Side-by-side molecular columns
            m_col1, m_col2, m_col3 = st.columns(3)
            
            with m_col1:
                st.iframe(wrap_svg(edukt_svg, "Edukt (Ausgangsstoff)", last_edukt, "#00f0ff", dark_mode=dark_mode), height=540)
                
            with m_col2:
                st.iframe(wrap_svg(reagenz_svg, "Reagenz", last_reagenz, "#c084fc", dark_mode=dark_mode), height=540)
                
            with m_col3:
                st.iframe(wrap_svg(produkt_svg, "Erwartetes Produkt", product_smiles, "#10b981", dark_mode=dark_mode), height=540)
                
            # Create Tabs for different views: Pathway, Editor & Validation, and NMR Spectroscopy
            tab1, tab2, tab3 = st.tabs([
                "📁 Reaktionsschritt-Kette (Horizontal)",
                "✏️ Interaktiver Editor & ACS-Validierung",
                "📊 NMR-Spektroskopie (Vorhersage)"
            ])
            
            with tab1:
                st.write("### Reaktionsschritt-Kette (Horizontaler Pfad mit Elektronenpfeilen)")
                
                if steps:
                    html_parts = []
                    html_parts.append('<div class="mechanism-scroll-container">')
                    
                    for idx, step in enumerate(steps):
                        step_num = step.get("step", idx + 1)
                        step_name = step.get("name", "Schritt")
                        desc = step.get("description", "")
                        
                        # Render SVGs from CDXML data structures
                        r_state = step.get("reactant_state", {})
                        
                        reactant_svg = VectorRenderer.render_to_svg(r_state, dark_mode=dark_mode)
                        
                        if reactant_svg.startswith("<?xml"):
                            idx_header_end = reactant_svg.find("?>")
                            if idx_header_end != -1:
                                reactant_svg = reactant_svg[idx_header_end + 2:].strip()
                                
                        reactant_svg = reactant_svg.replace('<svg ', '<svg style="width: 100%; height: 100%;" ')
                        
                        # 1. State card for reactant with arrows
                        html_parts.append(f"""
                        <div class="mechanism-state-card">
                            <div class="mechanism-state-header">
                                <span class="mechanism-state-title">{step_name}</span>
                                <span class="mechanism-state-badge">Schritt {step_num}</span>
                            </div>
                            <div class="mechanism-svg-wrapper">
                                {reactant_svg}
                            </div>
                            <div class="mechanism-state-desc">
                                {desc}
                            </div>
                        </div>
                        """)
                        
                        # 2. Reaction progress arrow
                        reagent = step.get("reagent", "")
                        byproduct = step.get("byproduct", "")
                        if byproduct:
                            byproduct = f"- {byproduct}"
                            
                        # Replace plus signs and formatting to HTML
                        reagent = reagent.replace("+", "<sup>+</sup>").replace("-", "<sup>-</sup>")
                        byproduct = byproduct.replace("+", "<sup>+</sup>").replace("-", "<sup>-</sup>")
                            
                        html_parts.append(f"""
                        <div class="mechanism-arrow-card">
                            <div class="mechanism-arrow-reagent">{reagent}</div>
                            <svg class="mechanism-arrow-svg" viewBox="0 0 60 20">
                                <defs>
                                    <marker id="react-arrowhead" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
                                        <polygon points="0 0, 6 3, 0 6" fill="#f8fafc" />
                                    </marker>
                                </defs>
                                <line x1="5" y1="10" x2="50" y2="10" stroke="#f8fafc" stroke-width="2" marker-end="url(#react-arrowhead)" />
                            </svg>
                            <div class="mechanism-arrow-byproduct">{byproduct}</div>
                        </div>
                        """)
                        
                    # 3. Final product state card
                    final_step = steps[-1]
                    p_state = final_step.get("product_state", {})
                    intermediate_svg = VectorRenderer.render_to_svg(p_state, dark_mode=dark_mode)
                        
                    if intermediate_svg.startswith("<?xml"):
                        idx_header_end = intermediate_svg.find("?>")
                        if idx_header_end != -1:
                            intermediate_svg = intermediate_svg[idx_header_end + 2:].strip()
                    intermediate_svg = intermediate_svg.replace('<svg ', '<svg style="width: 100%; height: 100%;" ')
                    
                    html_parts.append(f"""
                    <div class="mechanism-state-card">
                        <div class="mechanism-state-header">
                            <span class="mechanism-state-title">Endprodukt</span>
                            <span class="mechanism-state-badge" style="background: rgba(16, 185, 129, 0.1); border-color: rgba(16, 185, 129, 0.2); color: #10b981;">Ergebnis</span>
                        </div>
                        <div class="mechanism-svg-wrapper">
                            {intermediate_svg}
                        </div>
                        <div class="mechanism-state-desc">
                            Erwartetes Endprodukt der Reaktionssequenz (SMILES: <code>{product_smiles}</code>).
                        </div>
                    </div>
                    """)
                    
                    html_parts.append('</div>')
                    st.markdown(clean_html("\n".join(html_parts)), unsafe_allow_html=True)
                    
                    # Provide download buttons for CDXML files
                    st.write("### 📥 Publikationsreife Downloads")
                    down_col1, down_col2 = st.columns(2)
                    with down_col1:
                        # Serialize final product to CDXML
                        final_cdxml_xml = CDXMLParser.to_xml(final_step["product_state"])
                        st.download_button(
                            label="Download Endprodukt als ChemDraw (.cdxml)",
                            data=final_cdxml_xml,
                            file_name="product_chemdraw.cdxml",
                            mime="chemical/x-cdxml",
                            help="Laden Sie das Endprodukt im nativem ChemDraw-Format herunter, um es direkt in der Desktop-App zu öffnen."
                        )
                    with down_col2:
                        # Serialize final product to MOL V2000
                        final_molfile = CDXMLParser.to_molfile(final_step["product_state"])
                        st.download_button(
                            label="Download Endprodukt als MOL-File (.mol)",
                            data=final_molfile,
                            file_name="product_mdl.mol",
                            mime="chemical/x-mdl-molfile",
                            help="Laden Sie die Produkt-Struktur im Standard-MOL-Format herunter."
                        )
                else:
                    st.info("Kein Reaktionspfad verfügbar.")
                    
            with tab2:
                st.write("### ✏️ Interaktiver Molekül-Editor & ACS-Validierung")
                
                # Fetch default structure as Molfile
                if steps:
                    default_cdxml = final_step["product_state"]
                    default_mol = CDXMLParser.to_molfile(default_cdxml)
                else:
                    default_mol = ""
                    
                # Embed JSME Editor using custom HTML component
                jsme_html = f"""
                <!DOCTYPE html>
                <html>
                <head>
                    <script type="text/javascript" src="https://jsme-editor.github.io/dist/jsme/jsme.nocache.js"></script>
                    <style>
                        body {{ margin: 0; padding: 0; background: transparent; overflow: hidden; }}
                        #jsme_container {{ width: 100%; height: 420px; border-radius: 8px; overflow: hidden; }}
                        .btn-row {{ display: flex; gap: 8px; margin-top: 10px; }}
                        .btn {{
                            font-family: 'Outfit', sans-serif;
                            font-size: 0.85rem;
                            font-weight: 600;
                            padding: 8px 16px;
                            border-radius: 6px;
                            border: none;
                            cursor: pointer;
                            background: #c084fc;
                            color: #030508;
                            transition: all 0.2s ease;
                        }}
                        .btn:hover {{ background: #a855f7; }}
                    </style>
                    <script>
                        var jsmeApplet;
                        function jsmeOnLoad() {{
                            jsmeApplet = new JSME.JSME("jsme_container", "100%", "420px", {{
                                "options" : "query,depict,reaction,valence"
                            }});
                            
                            // Load initial molecule
                            var initialMol = document.getElementById("init_mol").value;
                            if (initialMol.trim() !== "") {{
                                jsmeApplet.readGenericMolecularInput(initialMol);
                            }}
                        }}
                        
                        function downloadMolFile() {{
                            var mol = jsmeApplet.molFile();
                            var blob = new Blob([mol], {{type: "chemical/x-mdl-molfile"}});
                            var a = document.createElement("a");
                            a.href = URL.createObjectURL(blob);
                            a.download = "jsme_edited_structure.mol";
                            a.click();
                        }}
                    </script>
                </head>
                <body>
                    <textarea id="init_mol" style="display:none;">{default_mol.replace('\n', '\\n')}</textarea>
                    <div id="jsme_container"></div>
                    <div class="btn-row">
                        <button class="btn" onclick="downloadMolFile()">✏️ Struktur als MOL herunterladen</button>
                    </div>
                </body>
                </html>
                """
                
                edit_col1, edit_col2 = st.columns([2, 1])
                with edit_col1:
                    st.components.v1.html(jsme_html, height=480)
                    st.caption("Verwenden Sie das Zeichenbrett oben, um die Struktur zu modifizieren. Klicken Sie auf den Button, um das MOL-File herunterzuladen.")
                    
                with edit_col2:
                    st.write("#### 🛡️ ACS Chemical Validator")
                    st.markdown("""
                    Pfeifen Sie Ihre gezeichnete Struktur aus der Zwischenablage hier hinein, um sie auf **Formale Ladungen, Valenz-Verletzungen und Erhaltungsregeln** zu validieren:
                    """)
                    
                    user_mol_input = st.text_area("MOL-File hier einfügen:", height=200, placeholder="Fügen Sie das MDL Molfile (V2000) hier ein...")
                    
                    if user_mol_input.strip() != "":
                        # Parse Molfile
                        user_parsed = CDXMLParser.parse_molfile(user_mol_input)
                        
                        # Run validations
                        errors = ChemicalValidator.validate_valency(user_parsed)
                        
                        if errors:
                            for err in errors:
                                st.error(f"❌ {err}")
                        else:
                            st.success("✅ Valenzprüfung bestanden! Die Struktur ist chemisch valide.")
                            
                            # Provide converted CDXML download
                            user_cdxml_xml = CDXMLParser.to_xml(user_parsed)
                            st.download_button(
                                label="Download als CDXML (ChemDraw)",
                                data=user_cdxml_xml,
                                file_name="jsme_converted.cdxml",
                                mime="chemical/x-cdxml",
                                help="Laden Sie Ihre modifizierte Struktur im nativem ChemDraw-Format herunter."
                            )
                            
            with tab3:
                st.write("### NMR-Spektroskopie (Spektren-Vorhersage)")
                if steps:
                    nmr_data = predict_nmr_cached(product_smiles)

                    source = nmr_data.get("source")
                    if source == "error":
                        st.error(nmr_data.get("error_message", "NMR-Vorhersage fehlgeschlagen."))
                    else:
                        # Woher die Werte stammen, gehört sichtbar in die Oberfläche:
                        # ein abgeschätztes Spektrum ist kein Messwert.
                        if source == "reference":
                            st.success(
                                f"Kuratiertes Literaturspektrum: {nmr_data.get('compound', '')}")
                        else:
                            st.info(
                                "Regelbasierte Abschätzung — Größenordnung und Reihenfolge "
                                "sind belastbar, die Einzelwerte nicht auf die zweite "
                                "Nachkommastelle.")
                        if nmr_data.get("note"):
                            st.caption(nmr_data["note"])

                        st.plotly_chart(
                            NMRRenderer.render_1h_spectrum(nmr_data.get("1H", []), dark_mode=dark_mode),
                            use_container_width=True)
                        st.plotly_chart(
                            NMRRenderer.render_13c_spectrum(nmr_data.get("13C", []), dark_mode=dark_mode),
                            use_container_width=True)
                else:
                    st.info("Generieren Sie zuerst einen Mechanismus, um die NMR-Vorhersage des Produkts zu sehen.")
