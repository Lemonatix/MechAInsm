#!/usr/bin/env python3
"""
Abbildungen fuer ein gespeichertes Modell: vorhergesagte Mechanismen
(neben der Referenz) und Lernkurven aus dem Epochen-Log.

Funktioniert auch, waehrend train_mechai.py noch laeuft -- es liest nur
models/mechai.pt (zuletzt gespeichertes bestes Modell) und models/mechai.log.json.

Aufruf:
  python scripts/snapshot_mechai.py                      # P1,P4,P7,P9,P14 + Lernkurven
  python scripts/snapshot_mechai.py --cases P2,P8 --val 5
  python scripts/snapshot_mechai.py --model models/anderes.pt --out models/snapshots/test
Ergebnis: <out>/index.html im Browser oeffnen.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mechai.model import load  # noqa: E402
from mechai.snapshots import (DEFAULT_PRACTICALS, Snapshotter, example_cases,  # noqa: E402
                              practical_cases)
from mechai.training import split_of  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(ROOT / "models/mechai.pt"))
    parser.add_argument("--log", default=None, help="Epochen-Log (Standard: <model>.log.json)")
    parser.add_argument("--out", default=None,
                        help="Zielordner (Standard: models/snapshots/einzeln-<Datum-Uhrzeit>)")
    parser.add_argument("--cases", default=",".join(DEFAULT_PRACTICALS),
                        help="OC-Praktika, z.B. P1,P4,P9 (leer = keine)")
    parser.add_argument("--val", type=int, default=3,
                        help="Anzahl Validierungs-Mechanismen (braucht data/cache/examples.pkl)")
    parser.add_argument("--cache", default=str(ROOT / "data/cache/examples.pkl"))
    parser.add_argument("--beam", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model, classes, extra = load(args.model)
    print(f"Modell: {args.model} ({len(classes)} Klassen)")

    keys = [k.strip() for k in args.cases.split(",") if k.strip()]
    cases = practical_cases(keys) if keys else []
    if args.val > 0:
        if Path(args.cache).exists():
            import pickle
            with open(args.cache, "rb") as handle:
                examples = pickle.load(handle)
            val = [ex for ex in examples if split_of(ex) == "val"]
            cases += example_cases(val, args.val, args.seed)
        else:
            print(f"  {args.cache} fehlt -- ohne Validierungs-Mechanismen")

    out = Path(args.out) if args.out else ROOT / "models/snapshots" / f"einzeln-{time.strftime('%Y%m%d-%H%M')}"
    snap = Snapshotter(out, cases, beam=args.beam)

    log_path = Path(args.log) if args.log else Path(args.model).with_suffix(".log.json")
    epochs = json.loads(log_path.read_text()) if log_path.exists() else []
    epoch = epochs[-1]["epoch"] if epochs else None
    move_acc = (extra.get("val") or {}).get("move_acc")
    label = "Gespeichertes Modell" + (f", bestes bis Epoche {epoch}" if epoch else "") \
        + (f" (Pfeil {move_acc:.3f})" if move_acc is not None else "")
    snap.mechanisms(model, classes, "modell", label)
    snap.progress([], epochs)
    print(f"Fertig: {snap.dir / 'index.html'}")


if __name__ == "__main__":
    main()
