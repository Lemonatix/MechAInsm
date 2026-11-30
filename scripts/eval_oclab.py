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
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mechai.oclab import benchmark, summary  # noqa: E402
from mechai.predictor import MechAI  # noqa: E402


def print_table(results) -> None:
    print(f"{'P':4s} {'Produkt':8s} {'Top-3':6s} {'Zwischenst.':12s} {'Pfeile':>7s}  Reaktion")
    for r in results:
        print(f"{r['key']:4s} {'✓' if r['top1'] else '✗':8s} {'✓' if r['top3'] else '✗':6s} "
              f"{r['inter']:11.0%}  {r['arrows']:3d}/{r['ref_arrows']:<3d}  {r['title']}"
              f"  ({r['seconds']:.1f} s)"
              + ("" if r["top1"] else f"\n       erhalten: {r['got'] or '—'}\n       erwartet: {r['want']}"))
    total = summary(results)
    print(f"\nProdukt {total['top1']}/{total['n']}, Top-3 {total['top3']}/{total['n']}, "
          f"Zwischenstufen im Mittel {total['inter']:.0%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(ROOT / "models/mechai.pt"))
    parser.add_argument("--beam", type=int, default=8)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    print_table(benchmark(MechAI(args.model), beam=args.beam, only=args.only))


if __name__ == "__main__":
    main()
