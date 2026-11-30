#!/usr/bin/env python3
"""
Trainiert MechAI, das Pfeil-fuer-Pfeil-Mechanismusmodell.

Daten:
  - mech-USPTO-31k (Chen et al., Sci. Data 2024, CC BY 4.0) unter
    data/external/mech-USPTO-31k.csv, Download:
    https://figshare.com/articles/dataset/mech-USPTO-31k_reaction_dataset/24797220
  - synthetische Mechanismen aus core/reactions.py

Aufruf:
  python scripts/train_mechai.py                       # GPU wird automatisch genutzt
  python scripts/train_mechai.py --device cuda --max-nodes 20000 --dim 160 --layers 6
  python scripts/train_mechai.py --limit 3000 --epochs 1      # Schnelltest
  python scripts/train_mechai.py --snapshot-steps 1000        # zusaetzlich alle 1000 Schritte Abbildungen

Abbildungen (vorhergesagte Mechanismen + Lernkurven) landen nach jeder Epoche in
models/snapshots/<Datum-Uhrzeit>/index.html, siehe mechai/snapshots.py.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from mechai.model import MechanismNet, save  # noqa: E402
from mechai.oclab import benchmark, summary  # noqa: E402
from mechai.predictor import MechAI  # noqa: E402
from mechai.snapshots import (DEFAULT_PRACTICALS, Snapshotter, example_cases,  # noqa: E402
                              practical_cases)
from mechai.training import (batches, build_samples, compute_loss, load_examples, split_of) # noqa: E402

def evaluate(model, samples, max_nodes, rng):
    model.eval()
    totals = {"loss": 0.0, "src_acc": 0.0, "tgt_acc": 0.0, "move_acc": 0.0}
    count = 0
    with torch.no_grad():
        for batch in batches(samples, max_nodes, False, rng):
            _, stats = compute_loss(model, batch)
            for key in totals:
                totals[key] += stats[key] * stats["n"]
            count += stats["n"]
    model.train()
    return {k: v / max(count, 1) for k, v in totals.items()}

def duration(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {s:02d} s"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(ROOT / "data/external/mech-USPTO-31k.csv"))
    parser.add_argument("--cache", default=str(ROOT / "data/cache/examples.pkl"))
    parser.add_argument("--out", default=str(ROOT / "models/mechai.pt"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--max-nodes", type=int, default=4000, help="Atome pro Batch")
    parser.add_argument("--rules-weight", type=int, default=2, help="Wie oft die Regel-Mechanismen pro Epoche vorkommen")
    parser.add_argument("--radicals-weight", type=int, default=6, help="Wie oft die (wenigen) Radikal-Mechanismen pro Epoche vorkommen")
    parser.add_argument("--oclab-weight", type=int, default=15, help="Wie oft die OC-Praktikums-Varianten pro Epoche vorkommen")
    parser.add_argument("--limit", type=int, default=None, help="nur N USPTO-Reaktionen")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:1 | mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--snapshots", default=str(ROOT / "models/snapshots"),
                        help="Ordner fuer Abbildungen (je Lauf ein Unterordner)")
    parser.add_argument("--snapshot-steps", type=int, default=0,
                        help="Abbildungen zusaetzlich alle N Schritte (0 = nur nach jeder Epoche)")
    parser.add_argument("--snapshot-cases", default=",".join(DEFAULT_PRACTICALS),
                        help="OC-Praktika fuer die Abbildungen, z.B. P1,P4,P9")
    parser.add_argument("--snapshot-val", type=int, default=3,
                        help="Anzahl Validierungs-Mechanismen fuer die Abbildungen")
    parser.add_argument("--no-snapshots", action="store_true", help="keine Abbildungen")
    parser.add_argument("--oclab-every", type=int, default=1,
                        help="OC-Praktikums-Benchmark alle N Epochen (0 = aus). Nur Anzeige: "
                             "die Originale sind Testdaten und beeinflussen das Speichern nicht.")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    if args.device == "auto":
        args.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Geraet: {args.device}")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    cache = args.cache if args.limit is None else args.cache.replace(".pkl", f"_{args.limit}.pkl")
    examples = load_examples(args.csv, cache, limit=args.limit)
    classes = sorted({ex.label for ex in examples})
    class_index = {c: i for i, c in enumerate(classes)}

    split = {"train": [], "val": [], "test": []}
    for ex in examples:
        split[split_of(ex)].append(ex)
    train_ex = (split["train"]
                + [ex for ex in split["train"] if ex.source == "rules"] * (args.rules_weight - 1)
                + [ex for ex in split["train"] if ex.source == "radicals"] * (args.radicals_weight - 1)
                + [ex for ex in split["train"] if ex.source == "oclab"] * (args.oclab_weight - 1))
    print(f"Reaktionen: {len(split['train'])} Training, {len(split['val'])} Validierung, "f"{len(split['test'])} Test, {len(classes)} Klassen")

    t0 = time.time()
    train = build_samples(train_ex, class_index)
    val = build_samples(split["val"], class_index)
    print(f"Zustaende: {len(train)} Training, {len(val)} Validierung "f"({time.time() - t0:.0f} s Featurisierung)")

    snap = None
    if not args.no_snapshots:
        keys = [k.strip() for k in args.snapshot_cases.split(",") if k.strip()]
        cases = practical_cases(keys) + example_cases(split["val"], args.snapshot_val, args.seed)
        snap = Snapshotter(Path(args.snapshots) / time.strftime("%Y%m%d-%H%M"), cases)
        print(f"Abbildungen: {snap.dir / 'index.html'} ({len(cases)} Mechanismen)")

    model = MechanismNet(dim=args.dim, layers=args.layers, num_classes=len(classes)).to(args.device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Modell: {params / 1e6:.2f} M Parameter")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = sum(1 for _ in batches(train, args.max_nodes, False, rng))
    total = steps_per_epoch * args.epochs
    warmup = min(500, total // 20 + 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

    best = -1.0
    log = []
    step_log = []                       # gleitende Werte alle 100 Schritte (Lernkurven)
    window = {"loss": 0.0, "move_acc": 0.0, "n": 0}
    step = 0
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t_epoch = time.time()
        running = {"loss": 0.0, "move_acc": 0.0, "n": 0}
        for batch in batches(train, args.max_nodes, True, rng):
            loss, stats = compute_loss(model, batch)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            step += 1
            running["loss"] += stats["loss"] * stats["n"]
            running["move_acc"] += stats["move_acc"] * stats["n"]
            running["n"] += stats["n"]
            window["loss"] += stats["loss"] * stats["n"]
            window["move_acc"] += stats["move_acc"] * stats["n"]
            window["n"] += stats["n"]
            if step % 100 == 0:
                wn = max(window["n"], 1)
                step_log.append({"step": step, "epoch": epoch, "loss": window["loss"] / wn,
                                 "move_acc": window["move_acc"] / wn,
                                 "lr": scheduler.get_last_lr()[0]})
                window = {"loss": 0.0, "move_acc": 0.0, "n": 0}
                n = running["n"]
                rate = n / (time.time() - t_epoch)
                # Restzeit aus dem bisherigen Tempo (inkl. Validierung/Benchmark frueherer Epochen)
                per_step = (time.time() - t_start) / step
                print(f"  Epoche {epoch} Schritt {step}/{total}  loss {running['loss'] / n:.3f}  "
                      f"Pfeil-Genauigkeit {running['move_acc'] / n:.3f}  ({rate:.0f} Zustaende/s, "
                      f"Rest ca. {duration(per_step * (total - step))})", flush=True)
            if snap and args.snapshot_steps and step % args.snapshot_steps == 0:
                snap.mechanisms(model, classes, f"schritt{step:06d}",
                                f"Epoche {epoch}, Schritt {step}/{total}")
                snap.progress(step_log, log)
        metrics = evaluate(model, val, args.max_nodes, rng)
        metrics["epoch"] = epoch
        metrics["step"] = step
        log.append(metrics)
        print(f"Epoche {epoch}: Validierung loss {metrics['loss']:.3f}  Quelle {metrics['src_acc']:.3f}  "
              f"Ziel {metrics['tgt_acc']:.3f}  Pfeil {metrics['move_acc']:.3f}  "f"({time.time() - t_epoch:.0f} s)", flush=True)
        if args.oclab_every and epoch % args.oclab_every == 0:
            t_bench = time.time()
            results = benchmark(MechAI.from_model(model, classes))
            total_bench = summary(results)
            metrics["oclab"] = {r["key"]: {"top1": r["top1"], "inter": round(r["inter"], 3)}
                                for r in results}
            metrics["oclab_top1"] = total_bench["top1"]
            metrics["oclab_top3"] = total_bench["top3"]
            metrics["oclab_inter"] = total_bench["inter"]
            print(f"  OC-Praktikum: Produkt {total_bench['top1']}/{total_bench['n']}, "
                  f"Top-3 {total_bench['top3']}/{total_bench['n']}, Zwischenstufen "
                  f"{total_bench['inter']:.0%}  [" + " ".join(
                      f"{r['key']}{'✓' if r['top1'] else '✗'}" for r in results)
                  + f"]  ({time.time() - t_bench:.0f} s)", flush=True)
        elapsed = time.time() - t_start
        print(f"  bisher {duration(elapsed)}, Rest ca. "
              f"{duration(elapsed / epoch * (args.epochs - epoch))}", flush=True)
        if metrics["move_acc"] > best:
            best = metrics["move_acc"]
            save(model, args.out, classes, {"val": metrics, "args": vars(args)})
            print(f"  gespeichert: {args.out}")
        # Nach jeder Epoche, damit ein abgebrochener Lauf seine Werte behaelt
        Path(args.out).with_suffix(".log.json").write_text(json.dumps(log, indent=2))
        if snap:
            snap.mechanisms(model, classes, f"epoche{epoch:02d}",
                            f"Epoche {epoch}/{args.epochs} (Pfeil {metrics['move_acc']:.3f})")
            snap.progress(step_log, log)
            (snap.dir / "steps.json").write_text(json.dumps(step_log))



if __name__ == "__main__":
    main()