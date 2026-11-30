#!/usr/bin/env python3
"""
Bewertet das trainierte MechAI-Modell auf dem zurueckgehaltenen Testsplit.

Gemessen wird mit voller Beam-Search (wie in der App), nicht mit Teacher Forcing:
  - Produkt top-1/top-3: Hauptprodukt der besten (bzw. einer der drei besten)
    Pfeilfolgen stimmt mit dem Datensatz ueberein (Protonierungszustand
    ausgeglichen)
  - Mechanismus exakt: die beste Pfeilfolge fuehrt durch genau dieselben
    Zustaende wie die Referenz

Aufruf:
  python scripts/eval_mechai.py --n 300
"""

from __future__ import annotations

import argparse
import collections
import pickle
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mechai.predictor import MechAI, main_fragment, neutral_smiles  # noqa: E402
from mechai.training import split_of  # noqa: E402


def state_key(state):
    return (tuple(sorted(state.bonds.items())), tuple(sorted(state.charges.items())))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=str(ROOT / "data/cache/examples.pkl"))
    parser.add_argument("--model", default=str(ROOT / "models/mechai.pt"))
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--beam", type=int, default=8)
    args = parser.parse_args()

    with open(args.cache, "rb") as handle:
        examples = pickle.load(handle)
    test = [ex for ex in examples if split_of(ex) == "test"]
    random.Random(0).shuffle(test)
    test = test[: args.n]

    ai = MechAI(args.model)
    stats = collections.defaultdict(lambda: collections.Counter())
    t0 = time.time()
    for ex in test:
        ref = ex.state
        ref_states = [state_key(ref)]
        for move in ex.moves:
            ref = ref.apply(move)
            ref_states.append(state_key(ref))
        heavy = {u for u in ex.state.uids if ex.state.symbols[u] != "H"}
        want = neutral_smiles(ref.subset_smiles(main_fragment(ref, heavy)))

        paths = ai.search(ex.state, beam_width=args.beam)
        got = [neutral_smiles(p.final.subset_smiles(main_fragment(p.final, heavy)))
               for p in paths[:3]]
        exact = bool(paths) and [state_key(s) for s in paths[0].states] == ref_states

        for group in ("gesamt", ex.source):
            c = stats[group]
            c["n"] += 1
            c["top1"] += int(bool(got) and got[0] == want)
            c["top3"] += int(want in got)
            c["exakt"] += int(exact)
            c["kein_pfad"] += int(not paths)

    print(f"{len(test)} Testreaktionen in {time.time() - t0:.0f} s (Beam {args.beam})")
    for group, c in stats.items():
        n = c["n"]
        print(f"  {group:8s} n={n:4d}  Produkt top-1 {c['top1'] / n:6.1%}  top-3 {c['top3'] / n:6.1%}  "
              f"Mechanismus exakt {c['exakt'] / n:6.1%}  ohne Ergebnis {c['kein_pfad'] / n:5.1%}")


if __name__ == "__main__":
    main()
