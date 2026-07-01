# MechAInsm

**MechAInsm** (Mechanical AI for Chemistry) ist eine interaktive Streamlit-Webanwendung zur Vorhersage chemischer Reaktionsmechanismen und zur automatischen Visualisierung von Molekülstrukturen im akademischen ChemDraw-Stil (ACS-Dokument-1996-Standard).

Die Anwendung läuft vollständig **RDKit-frei** unter Verwendung einer direkten Vektor-Rendering-Pipeline und bietet eine Live-Validierung formaler Ladungen und Valenzen sowie simulierte NMR-Spektren.

---

## Features

- **ACS-konforme Vektor-Visualisierung**: Automatische Generierung hochauflösender SVG-Moleküldarstellungen aus ChemDraw-kompatiblen CDXML-Koordinaten.
- **Elektronenverschiebungs-Pfeile**: Präzise, gekrümmte Pfeile (Curved Arrows) zur Darstellung des Elektronenflusses in den mechanistischen Reaktionsschritten.
- **🛡️ Connected-Components Chemical Validator**: DFS-basierter Valenzprüfer, der formale Ladungs- und Massenbilanzen überwacht und Detektions-Komponenten trennt, um Doppelzählungen von Reagenzien zu verhindern.
- **✏️ Interaktiver Molekül-Editor**: Integrierter JSME-Zeichenbereich unter dem Editor-Tab zum manuellen Modifizieren von Molekülen inklusive live Validierungsprüfung und CDXML-Download.
- **📊 Simuliertes NMR-Spektrometer**: Interaktive $^1\text{H}$-NMR und $^{13}\text{C}$-NMR Peaks und Kurven (unter Verwendung von Plotly und Lorentzian-Verteilungsfunktionen) inklusive Kopplungssplittings und funktionellen Zuordnungen.

---

## Projektstruktur

```text
MechAInsm/
├── app.py                  # Hauptdatei der Streamlit-Anwendung (UI & Layout)
├── core/
│   ├── cdxml_parser.py     # Parser & Serializer für CDXML und MOL V2000 Formate
│   ├── vector_renderer.py  # ACS-konformer, RDKit-freier SVG-Vektor-Renderer
│   ├── nmr_renderer.py     # Simuliert und plottet NMR-Kurven (Plotly)
│   └── templates.py        # Baseline ACS-Koordinaten für Cyclohexan, Benzol, Norbornyl etc.
├── models/
│   ├── chem_ai.py          # Custom AI Prediction Engine & Self-Correction-Loops
│   ├── validator.py        # Chemischer Massen-, Ladungs- und Valenz-Validator
│   └── nmr_predictor.py    # NMR Peak-Schätzer (Literaturdaten & Gemini)
└── requirements.txt        # Python-Paketabhängigkeiten (RDKit-frei)
```

---

## Installation & Ausführung

### Voraussetzungen
Stelle sicher, dass Python 3.9+ installiert ist.

### 1. Repository klonen & Verzeichnis wechseln
```bash
git clone <repository-url>
cd MechAInsm
```

### 2. Virtuelle Umgebung einrichten & Abhängigkeiten installieren
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 3. Anwendung starten
```bash
.venv/bin/streamlit run app.py
```
Die Anwendung öffnet sich daraufhin automatisch in deinem Standardbrowser unter `http://localhost:8501`.