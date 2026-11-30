"""
Abbildungen waehrend des Trainings: vorhergesagte Mechanismen und Lernkurven.

Ein :class:`Snapshotter` schreibt in einen Ordner (Standard
``models/snapshots/<Datum-Uhrzeit>/``)

- ``referenz/<key>.svg``  -- die Referenzmechanismen (einmal),
- ``<tag>/<key>.svg``     -- die Vorhersage des aktuellen Modells je Zwischenstand
  (``tag`` z.B. ``epoche01`` oder ``schritt002500``),
- ``progress.png``        -- Lernkurven (Trainings-Loss, Genauigkeiten,
  Validierung, OC-Praktikum),
- ``index.html``          -- Uebersicht zum Durchklicken im Browser.

Die Schemata sind dieselben wie in der App (:func:`mechai.present.build_scheme`).
SVG statt PNG, weil die Umwandlung unter Windows eine Cairo-Installation braucht;
jeder Browser zeigt die SVGs direkt an.

Fehler beim Zeichnen landen in der Uebersicht, brechen aber nie das Training ab.
"""

from __future__ import annotations

import html
import json
import math
import random
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

from rdkit import Chem, rdBase

from mechai.predictor import MechAI, Pathway, main_fragment, neutral_smiles
from mechai.state import MechState

DEFAULT_PRACTICALS = ("P1", "P4", "P7", "P9", "P14")


@dataclass
class Case:
    """Ein Mechanismus, der bei jedem Zwischenstand neu vorhergesagt wird."""
    key: str
    title: str
    start: MechState
    edukt_atoms: Set[int]
    conditions: str
    want: str                      # erwartetes Hauptprodukt (neutral, kanonisch)
    reference: Optional[Pathway]
    ref_atoms: Set[int]            # Edukt-Atome im Referenzpfad (fuers Zeichnen)


# ------------------------------------------------------------------ Faelle

def practical_cases(keys: Sequence[str]) -> List[Case]:
    """Originale aus dem OC-Praktikum (nicht im Training)."""
    from mechai import oclab
    from mechai.state import canonical_smiles
    cases = []
    for practical in oclab.PRACTICALS:
        if keys and practical.key not in keys:
            continue
        v = practical.original
        edukt = oclab.plain(v.edukt)
        start = MechState.from_smiles(edukt, oclab.plain(v.reagenz), oclab.plain(v.zusatz))
        with rdBase.BlockLogs():
            edukt_atoms = set(range(Chem.MolFromSmiles(edukt).GetNumAtoms()))
        reference, ref_atoms = None, set()
        try:
            ref_start, moves, states = oclab.replay(practical, v)
            with rdBase.BlockLogs():
                mol = Chem.MolFromSmiles(v.edukt, sanitize=False)
            maps = {a.GetAtomMapNum() for a in mol.GetAtoms() if a.GetAtomMapNum()}
            ref_atoms = {u for u, m in ref_start.mapno.items() if m in maps}
            reference = Pathway(moves, states, 0.0, origin="rules")
        except Exception:
            pass
        cases.append(Case(practical.key, f"{practical.key}: {practical.title}", start,
                          edukt_atoms, practical.conditions,
                          canonical_smiles(practical.product, neutral=True) or "",
                          reference, ref_atoms))
    return cases


def example_cases(examples, count: int, seed: int = 0) -> List[Case]:
    """Feste Stichprobe aus den Validierungsdaten (USPTO bevorzugt, 3-12 Pfeile)."""
    pool = [ex for ex in examples if ex.source == "uspto" and 3 <= len(ex.moves) <= 12]
    if len(pool) < count:
        pool = [ex for ex in examples if 2 <= len(ex.moves) <= 12]
    pool = sorted(pool, key=lambda ex: ex.reaction)
    chosen = random.Random(seed).sample(pool, min(count, len(pool)))
    cases = []
    for number, ex in enumerate(chosen, start=1):
        states = [ex.state]
        try:
            for move in ex.moves:
                states.append(states[-1].apply(move))
        except Exception:
            continue
        reference = Pathway(list(ex.moves), states, 0.0, origin="rules")
        final = states[-1]
        want = neutral_smiles(final.subset_smiles(main_fragment(final)))
        cases.append(Case(f"V{number}", f"V{number}: {ex.label} ({ex.source}, Validierung)",
                          ex.state, set(), "", want, reference, set()))
    return cases


# ------------------------------------------------------------------ Zeichnen

def _scheme(path: Pathway, edukt_atoms: Set[int], conditions: str) -> str:
    from mechai.present import build_scheme
    return build_scheme(path, edukt_atoms, dark_mode=False, show_lone_pairs=False,
                        conditions=conditions)


def _error_svg(message: str) -> str:
    lines = [html.escape(line) for line in message.strip().splitlines()[-6:]]
    texts = "".join(f'<text x="10" y="{24 + 18 * i}" font-family="monospace" font-size="13" '
                    f'fill="#B00020">{line}</text>' for i, line in enumerate(lines))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{40 + 18 * len(lines)}">'
            f'<rect width="100%" height="100%" fill="#FFF" />{texts}</svg>')


# ------------------------------------------------------------------ Lernkurven

def plot_progress(steps: Sequence[Dict], epochs: Sequence[Dict], out: Path) -> Optional[Path]:
    """Vier Felder: Trainings-Loss, Pfeil-Genauigkeit, Validierungs-Loss, OC-Praktikum."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib fehlt -- keine Lernkurven; pip install matplotlib)")
        return None

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    ax_loss, ax_acc, ax_val, ax_lab = axes.ravel()
    epoch_steps = [e.get("step") for e in epochs]
    has_steps = bool(steps) and all(s is not None for s in epoch_steps)
    x_epoch = epoch_steps if has_steps else [e["epoch"] for e in epochs]
    x_label = "Schritt" if has_steps else "Epoche"

    if steps:
        xs = [s["step"] for s in steps]
        ax_loss.plot(xs, [s["loss"] for s in steps], color="#1f77b4", lw=1.2)
        if all(s["loss"] > 0 for s in steps):
            ax_loss.set_yscale("log")
        ax_acc.plot(xs, [s["move_acc"] for s in steps], color="#1f77b4", lw=1.0,
                    alpha=0.7, label="Training (letzte 100 Schritte)")
        if "lr" in steps[0]:
            twin = ax_loss.twinx()
            twin.plot(xs, [s["lr"] for s in steps], color="#999", lw=0.8, ls="--")
            twin.set_ylabel("Lernrate", color="#777")
            twin.tick_params(axis="y", colors="#777")
    else:
        ax_loss.text(0.5, 0.5, "keine Schritt-Daten\n(nur im laufenden Training)",
                     ha="center", va="center", transform=ax_loss.transAxes, color="#777")
    ax_loss.set_title("Trainings-Loss")
    ax_loss.set_xlabel("Schritt")

    if epochs:
        for key, label, colour in (("move_acc", "Val. Pfeil", "#d62728"),
                                   ("src_acc", "Val. Quelle", "#2ca02c"),
                                   ("tgt_acc", "Val. Ziel", "#9467bd")):
            ax_acc.plot(x_epoch, [e[key] for e in epochs], "o-", color=colour, label=label)
        ax_val.plot([e["epoch"] for e in epochs], [e["loss"] for e in epochs], "o-",
                    color="#d62728")
        lab = [e for e in epochs if "oclab_top1" in e]
        if lab:
            n = max(len(lab[-1].get("oclab", {})), 1)
            ax_lab.plot([e["epoch"] for e in lab], [e["oclab_top1"] for e in lab], "o-",
                        label="Produkt richtig (Top-1)")
            if all("oclab_top3" in e for e in lab):
                ax_lab.plot([e["epoch"] for e in lab], [e["oclab_top3"] for e in lab], "s--",
                            label="unter Top-3")
            if all("oclab_inter" in e for e in lab):
                ax_lab.plot([e["epoch"] for e in lab], [e["oclab_inter"] * n for e in lab],
                            "^:", label=f"Zwischenstufen (Anteil × {n})")
            ax_lab.set_ylim(0, n + 0.5)
            ax_lab.legend(loc="lower right", fontsize=9)
    ax_acc.set_title("Genauigkeit")
    ax_acc.set_xlabel(x_label if epochs else "Schritt")
    ax_acc.set_ylim(top=1.0)
    ax_acc.legend(loc="lower right", fontsize=9)
    ax_val.set_title("Validierungs-Loss")
    ax_val.set_xlabel("Epoche")
    ax_lab.set_title("OC-Praktikum (Originale, nicht im Training)")
    ax_lab.set_xlabel("Epoche")
    integer_axes = [ax_val, ax_lab] + ([] if has_steps else [ax_acc])
    for ax in integer_axes:
        ax.xaxis.get_major_locator().set_params(integer=True)
    ax_val.ticklabel_format(axis="y", useOffset=False, style="plain")
    for ax in axes.ravel():
        ax.grid(alpha=0.3)

    fig.suptitle(f"MechAI-Training – Stand {time.strftime('%d.%m.%Y %H:%M')}")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ Hauptklasse

class Snapshotter:
    def __init__(self, out_dir, cases: Sequence[Case], beam: int = 8):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cases = list(cases)
        self.beam = beam
        self.tags: List[Dict] = []          # je Zwischenstand: tag, Text, Ergebnisse
        self._load_state()
        self._write_references()

    # -- Zustand (damit die Uebersicht einen Neustart des Skripts uebersteht)
    def _state_file(self) -> Path:
        return self.dir / "snapshots.json"

    def _load_state(self):
        if self._state_file().exists():
            try:
                self.tags = json.loads(self._state_file().read_text(encoding="utf-8"))
            except ValueError:
                self.tags = []

    def _save_state(self):
        self._state_file().write_text(json.dumps(self.tags, indent=1, ensure_ascii=False),
                                      encoding="utf-8")

    def _write_references(self):
        ref_dir = self.dir / "referenz"
        ref_dir.mkdir(exist_ok=True)
        for case in self.cases:
            target = ref_dir / f"{case.key}.svg"
            if target.exists() or case.reference is None:
                continue
            try:
                svg = _scheme(case.reference, case.ref_atoms, case.conditions)
            except Exception:
                svg = _error_svg(traceback.format_exc())
            target.write_text(svg, encoding="utf-8")

    # -- ein Zwischenstand
    def mechanisms(self, model, classes, tag: str, label: str = "") -> List[Dict]:
        """Sagt alle Faelle mit ``model`` vorher und speichert die Schemata."""
        t0 = time.time()
        ai = MechAI.from_model(model, classes)
        folder = self.dir / tag
        folder.mkdir(exist_ok=True)
        results = []
        for case in self.cases:
            entry = {"key": case.key, "title": case.title, "ok": False, "got": None,
                     "arrows": 0, "error": None}
            try:
                paths = ai.search(case.start, beam_width=self.beam)
                if paths:
                    best = paths[0]
                    frag = main_fragment(best.final, case.edukt_atoms)
                    entry["got"] = neutral_smiles(best.final.subset_smiles(frag))
                    entry["ok"] = entry["got"] == case.want
                    entry["arrows"] = len(best.moves)
                    svg = _scheme(best, case.edukt_atoms, case.conditions)
                else:
                    entry["error"] = "kein vollstaendiger Mechanismus gefunden"
                    svg = _error_svg(entry["error"])
            except Exception:
                entry["error"] = traceback.format_exc().strip().splitlines()[-1]
                svg = _error_svg(traceback.format_exc())
            (folder / f"{case.key}.svg").write_text(svg, encoding="utf-8")
            results.append(entry)
        self.tags = [t for t in self.tags if t["tag"] != tag]
        self.tags.append({"tag": tag, "label": label or tag, "time": time.strftime("%H:%M"),
                          "results": results})
        self._save_state()
        self.write_index()
        hits = sum(r["ok"] for r in results)
        print(f"  Abbildungen {tag}: {hits}/{len(results)} Produkte richtig "
              f"({time.time() - t0:.0f} s) -> {folder}", flush=True)
        return results

    def progress(self, steps: Sequence[Dict], epochs: Sequence[Dict]):
        try:
            plot_progress(steps, epochs, self.dir / "progress.png")
        except Exception:
            print("  Lernkurven fehlgeschlagen:\n" + traceback.format_exc(), flush=True)
        self.write_index()

    # -- Uebersicht
    def write_index(self):
        cases = {c.key: c for c in self.cases}
        parts = ["<!DOCTYPE html><html lang='de'><head><meta charset='utf-8'>",
                 "<title>MechAI – Trainingsabbildungen</title>",
                 "<meta http-equiv='refresh' content='120'>",
                 "<style>body{font-family:system-ui,sans-serif;margin:24px;color:#111}"
                 "img{max-width:100%;background:#fff}"
                 "details{margin:10px 0;border:1px solid #ddd;border-radius:6px;padding:8px 12px}"
                 "summary{cursor:pointer;font-weight:600}"
                 ".ok{color:#1a7f37}.bad{color:#cf222e}"
                 ".pair{margin:8px 0 22px}.ref{border:none;padding:0 0 0 4px;margin:4px 0}"
                 ".ref summary{font-weight:400}"
                 "h3{margin:18px 0 4px}small{color:#666}</style></head><body>",
                 "<h1>MechAI – Trainingsabbildungen</h1>",
                 "<p><small>Seite lädt alle 2 Minuten neu. Neueste Zwischenstände oben.</small></p>"]
        if (self.dir / "progress.png").exists():
            parts.append(f"<h2>Lernkurven</h2><img src='progress.png?{int(time.time())}'>")
        parts.append("<h2>Mechanismen</h2>")
        for number, snap in enumerate(reversed(self.tags)):
            hits = sum(r["ok"] for r in snap["results"])
            open_attr = " open" if number == 0 else ""
            parts.append(f"<details{open_attr}><summary>{html.escape(snap['label'])} "
                         f"<small>({snap['time']} Uhr, {hits}/{len(snap['results'])} Produkte "
                         f"richtig)</small></summary>")
            for r in snap["results"]:
                css, mark = ("ok", "✓") if r["ok"] else ("bad", "✗")
                info = r["error"] or f"{r['arrows']} Pfeile, Produkt {r['got']}"
                parts.append(f"<h3><span class='{css}'>{mark}</span> {html.escape(r['title'])}</h3>"
                             f"<small>{html.escape(info)}</small><div class='pair'>"
                             f"<img src='{snap['tag']}/{r['key']}.svg'>")
                case = cases.get(r["key"])
                if case is not None and case.reference is not None:
                    parts.append(f"<details class='ref'><summary><small>Referenz "
                                 f"(Produkt {html.escape(case.want)})</small></summary>"
                                 f"<img src='referenz/{r['key']}.svg'></details>")
                parts.append("</div>")
            parts.append("</details>")
        parts.append("</body></html>")
        (self.dir / "index.html").write_text("\n".join(parts), encoding="utf-8")
