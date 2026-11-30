# MechAInsm

**MechAInsm** (Mechanical AI for Chemistry) ist eine interaktive Streamlit-Webanwendung, die Reaktionsmechanismen mit einem selbst trainierten neuronalen Netz vorhersagt und sie im akademischen ChemDraw-Stil (ACS-1996-Standard) mit Elektronenpfeilen zeichnet.

---

## Features

- **MechAI – lernendes Mechanismusmodell**: Ein Graph-Netz sagt den Mechanismus Pfeil für Pfeil voraus („arrow pushing“). Bindungsordnungen und Formalladungen folgen exakt aus jedem Pfeil, die Zwischenstufen sind deshalb immer konsistent mit den gezeichneten Pfeilen.
- **Beam-Search mit Chemie-Prüfung**: Mehrere Pfade werden parallel verfolgt. Chemisch unsinnige Zustände werden verworfen, und ein Mechanismus darf nur in einem valenzkorrekten Zustand enden. Alternative Produkte werden mit ihrem Anteil angezeigt.
- **Regelbibliothek als Prüfer und Rückfallebene**: Die SMARTS-Regeln in `core/reactions.py` erzeugen Trainingsdaten, prüfen das vorhergesagte Produkt und springen ein, wenn das Modell keinen Mechanismus findet.
- **ACS-konforme Darstellung**: RDKit im ACS-1996-Modus, gekrümmte Elektronenpfeile und freie Elektronenpaare als SVG-Overlay.
- **🛡️ Chemical Validator** und **✏️ Molekül-Editor** (JSME) zum manuellen Prüfen von Strukturen.
- **📊 NMR-Abschätzung** des Produkts (¹H und ¹³C).

---

## Wie MechAI funktioniert

Ein Zustand ist der Graph aller Atome (H explizit, Aromaten kekulisiert). Ein Pfeil hat eine von zwei Formen:

| Pfeil | Wirkung |
|---|---|
| freies Elektronenpaar an `s` → Atom `c` | Bindung s–c entsteht bzw. wird um eins erhöht; `s` +1, `c` −1 |
| Bindung `a–b` → Atom `c` | a–b wird um eins schwächer; ist `c = b`, behält `b` das Paar (heterolytische Spaltung), sonst entsteht b–c; `a` +1, `c` −1 |

Für Radikalmechanismen gibt es Einelektronen-Pfeile (Fischhaken): Einelektronenübertragung (SET), Homolyse, Radikalkombination und Radikalangriff auf eine Bindung (H-Abstraktion, Addition an C=C). Radikale werden nicht gespeichert, sondern folgen aus der Elektronenbilanz jedes Atoms.

Das Netz (`mechai/model.py`, reines PyTorch, ~0,9 M Parameter) bewertet in jedem Zustand alle möglichen Quellen (freie Paare, gerichtete Bindungen, STOP) und anschließend alle Ziele. Ein Elementarschritt endet, sobald der Zustand wieder valenzkorrekt ist.

**Trainingsdaten**

- [mech-USPTO-31k](https://figshare.com/articles/dataset/mech-USPTO-31k_reaction_dataset/24797220) (Chen et al., *Sci. Data* 2024, CC BY 4.0): ~31 000 Patentreaktionen mit Pfeilfolgen in 63 Mechanismusklassen. Übernommen werden nur Reaktionen, deren Nachspielen exakt das Datensatzprodukt ergibt (~97 %).
- Synthetische Mechanismen: Die 11 Regeln der Regelbibliothek, angewendet auf automatisch erzeugte Substrate und in explizite Pfeile umgerechnet.
- Synthetische Radikalmechanismen (`mechai/data_radicals.py`): Grignard-Bildung (R–X + Mg) und radikalische Halogenierung (R–H + X₂, hν).

---

## Stereochemie

Das Netz sagt die Pfeile vorher; die räumliche Folge jedes Elementarschritts bestimmt `mechai/stereo.py` nach festen Regeln:

- **Retention** an Zentren, deren Nachbarn unverändert bleiben
- **Inversion** bei SN2 (Bindung bildet sich und bricht im selben Schritt)
- **Verlust** an trigonalen Zwischenstufen (Carbokation, Carbonyl)
- **Angriff an einem trigonalen Zentrum**: enantiotope Seiten → Racemat 50 : 50; diastereotope Seiten → Anteil nach der sterischen Abschirmung beider Seiten in einer 3D-Struktur (RDKit ETKDG). Kalibriert an Campher + LiAlH₄ (P8): 91 % Isoborneol, Praktikum 89 %.
- **E/Z**: neu gebildete, nicht ringständige C=C-Bindungen werden E-konfiguriert.

Starre, verbrückte Bicyclen ohne Stereoangabe in der Eingabe erhalten ihre relative Konfiguration aus der 3D-Struktur. Die App zeichnet Keile und listet die Stereoisomere mit Anteilen.

---

## OC-Praktikum (P1–P14)

`mechai/oclab.py` enthält die Mechanismen aus dem OC-Praktikum (Repository OC-lab, `drawings/P*_M.pdf`) Pfeil für Pfeil: Friedel-Crafts-Acylierung, Dichlorcarben, Phosphoniumsalz, Oxim, Beckmann-Umlagerung, E1 mit Iod, CAN-Oxidation, LiAlH₄-Reduktion, Haloform-Reaktion, Grignard-Reaktion, Cu-vermittelte Lactonisierung, Maleimid und Fischer-Veresterung (P11 hat keinen Mechanismus).

Zu jedem Praktikum gibt es Varianten mit anderen Substraten. Sie gehen ins Training, die Originale nicht. Ob MechAI die Originale aus Edukt, Reagenz und Zusätzen reproduziert, misst:

```bash
.venv/bin/python scripts/eval_oclab.py
```

Abweichungen von den Zeichnungen: δ+/δ− als Formalladungen eines Lewis-Addukts, konzertierte Schritte als Folge einzelner Pfeile, P10 über einen Vierring statt des dimeren Übergangszustands.

---

## Projektstruktur

```text
MechAInsm/
├── app.py                   # Streamlit-Oberfläche
├── mechai/
│   ├── state.py             # Zustand, Pfeil-Semantik, Valenzprüfung
│   ├── data_uspto.py        # Einlesen von mech-USPTO-31k
│   ├── data_rules.py        # Synthetische Mechanismen aus der Regelbibliothek
│   ├── data_radicals.py     # Synthetische Radikalmechanismen
│   ├── oclab.py             # Referenz-Mechanismen OC-Praktikum P1–P14
│   ├── stereo.py            # Stereochemie je Elementarschritt
│   ├── features.py          # Graph-Merkmale, Quell-/Zielkandidaten
│   ├── model.py             # Graph-Netz (Message Passing + Pfeil-Köpfe)
│   ├── training.py          # Datensatzaufbau, Verlustfunktion
│   ├── predictor.py         # Beam-Search, Zerlegung in Elementarschritte
│   └── present.py           # Schritttexte, Zeichnung, Regelabgleich
├── core/
│   ├── engine.py            # Regel-Engine (atomgemappte SMARTS)
│   ├── reactions.py         # Regelbibliothek
│   ├── electron_flow.py     # Atom-uids, Pfeil-Anker
│   ├── draw.py / depict.py  # ACS-Zeichnung mit Elektronenpfeilen
│   ├── cdxml_parser.py      # CDXML/MOL-Ein- und Ausgabe
│   └── nmr_renderer.py      # NMR-Plots
├── models/
│   ├── mechai.pt            # trainiertes Modell
│   ├── validator.py         # Valenz-/Ladungsprüfung
│   └── nmr_predictor.py     # NMR-Abschätzung
└── scripts/
    ├── train_mechai.py      # Training
    ├── eval_mechai.py       # Auswertung auf dem Testsplit
    ├── eval_oclab.py        # Benchmark OC-Praktikum
    ├── test_mechai.py       # Tests
    └── validate_rules.py    # Regressionstest der Regelbibliothek
```

---

## Installation & Ausführung

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Die App läuft dann unter `http://localhost:8501`.

### Modell neu trainieren

```bash
mkdir -p data/external
curl -L -o data/external/mech-USPTO-31k.csv https://ndownloader.figshare.com/files/44708185
.venv/bin/python scripts/train_mechai.py            # nutzt automatisch CUDA/MPS, sonst CPU
.venv/bin/python scripts/eval_mechai.py --n 300
.venv/bin/python scripts/test_mechai.py
```

- Auf der CPU dauert eine Epoche rund eine Stunde (8 Kerne). Mit GPU lohnen sich größere Batches und ein größeres Modell, z. B. `--device cuda --max-nodes 20000 --dim 160 --layers 6`. Für CUDA muss die passende PyTorch-Version installiert sein (siehe pytorch.org).
- Die aufbereiteten Daten werden in `data/cache/examples.pkl` zwischengespeichert. Nach Änderungen an `mechai/data_*.py` diese Datei löschen.
- Nach jeder Epoche zeigt das Log die Validierung, den OC-Praktikums-Benchmark (z. B. `P1✓ P2✓ … P9✗`) und die geschätzte Restzeit; `models/mechai.log.json` wird laufend fortgeschrieben. Der Benchmark kostet je Epoche etwa 30–60 s; bei langen Läufen `--oclab-every 5`. Er dient nur der Beobachtung — gespeichert wird nach der Validierung.
- Das Modell wird immer auf der CPU gespeichert und läuft in der App ohne GPU.
- `train_mechai.py --limit 2000 --epochs 1` trainiert ein kleines Modell für einen Schnelltest.
- Abbildungen: Nach jeder Epoche zeichnet das Training ausgewählte Mechanismen (OC-Praktika P1, P4, P7, P9, P14 und drei Validierungsreaktionen, jeweils neben der Referenz) und die Lernkurven nach `models/snapshots/<Datum-Uhrzeit>/`. `index.html` darin im Browser öffnen; die Seite lädt sich alle 2 Minuten neu. Optionen: `--snapshot-steps 1000` (zusätzlich alle N Schritte), `--snapshot-cases P2,P8`, `--snapshot-val 5`, `--no-snapshots`. Ein Zwischenstand kostet mit trainiertem Modell etwa 5–10 s, ganz am Anfang des Trainings bis zu einer Minute.
- `scripts/snapshot_mechai.py` erzeugt dieselben Abbildungen für ein gespeichertes Modell (Standard `models/mechai.pt` plus `models/mechai.log.json`), auch während ein Training läuft.
