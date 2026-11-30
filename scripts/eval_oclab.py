#!/usr/bin/env python3
"""
Benchmark: reproduziert MechAI die Mechanismen aus dem OC-Praktikum (P1-P14)?

Eingabe ist jeweils die Originalvariante ohne Atom-Mapping -- genau das, was
man in der App eintippt. Diese Varianten sind vom Training ausgeschlossen.

Gemessen wird
  Produkt     Hauptprodukt des besten Pfads == Produkt der Zeichnung
  Top-3       Produkt unter den drei besten Pfaden
  Zwischenst. Anteil der Zwischenstufen der Zeichnung (valenzkorrekte
              Zustaende), die im besten Pfad vorkommen -- unabhaengig von der
              Kekule-Schreibweise

Aufruf:
  python scripts/eval_oclab.py
  python scripts/eval_oclab.py --model models/mechai.pt --only P4 P14
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rdkit import Chem, rdBase  # noqa: E402

from mechai.oclab import PRACTICALS, plain, replay  # noqa: E402
from mechai.predictor import MechAI, main_fragment, neutral_smiles  # noqa: E402
from mechai.state import MechState, canonical_smiles  # noqa: E402


def state_key(state: MechState) -> str:
    """Kanonischer Gesamtzustand (Fragmente sortiert, Aromaten erkannt)."""
    parts = sorted(canonical_smiles(state.subset_smiles(f)) or "?" for f in state.fragments())
    return ".".join(parts)


def boundaries(states):
    return [state_key(s) for s in states[1:] if s.is_valid()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(ROOT / "models/mechai.pt"))
    parser.add_argument("--beam", type=int, default=8)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()

    ai = MechAI(args.model)
    totals = {"n": 0, "top1": 0, "top3": 0, "inter": 0.0}
    print(f"{'P':4s} {'Produkt':8s} {'Top-3':6s} {'Zwischenst.':12s} {'Pfeile':>7s}  Reaktion")
    for practical in PRACTICALS:
        if args.only and practical.key not in args.only:
            continue
        v = practical.original
        _, ref_moves, ref_states = replay(practical, v)
        want = canonical_smiles(practical.product, neutral=True)
        ref_keys = boundaries(ref_states)

        edukt, reagenz, zusatz = plain(v.edukt), plain(v.reagenz), plain(v.zusatz)
        t0 = time.time()
        start = MechState.from_smiles(edukt, reagenz, zusatz)
        with rdBase.BlockLogs():
            edukt_atoms = set(range(Chem.MolFromSmiles(edukt).GetNumAtoms()))
        paths = ai.search(start, beam_width=args.beam)
        got = [neutral_smiles(p.final.subset_smiles(main_fragment(p.final, edukt_atoms)))
               for p in paths[:3]]
        top1 = bool(got) and got[0] == want
        top3 = want in got
        inter = 0.0
        if paths and ref_keys:
            pred_keys = set(boundaries(paths[0].states))
            inter = sum(k in pred_keys for k in ref_keys) / len(ref_keys)
        n_arrows = len(paths[0].moves) if paths else 0

        totals["n"] += 1
        totals["top1"] += top1
        totals["top3"] += top3
        totals["inter"] += inter
        print(f"{practical.key:4s} {'✓' if top1 else '✗':8s} {'✓' if top3 else '✗':6s} "
              f"{inter:11.0%}  {n_arrows:3d}/{len(ref_moves):<3d}  {practical.title}"
              f"  ({time.time() - t0:.1f} s)"
              + ("" if top1 else f"\n       erhalten: {got[0] if got else '—'}\n       erwartet: {want}"))

    n = max(totals["n"], 1)
    print(f"\nProdukt {totals['top1']}/{n}, Top-3 {totals['top3']}/{n}, "
          f"Zwischenstufen im Mittel {totals['inter'] / n:.0%}")


if __name__ == "__main__":
    main()
