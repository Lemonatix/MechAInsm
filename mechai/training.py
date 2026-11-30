"""Datensatz-Aufbau und Verlustfunktion fuer das Training von MechAI."""

from __future__ import annotations

import hashlib
import os
import pickle
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from mechai.data_uspto import MechExample
from mechai.features import (HOMOLYSIS, PAIR_ATOM, PAIR_BOND, SINGLE_ATOM, Graph, source_atoms,
                             trajectory)
from mechai.model import MechanismNet, collate, global_source_index, segment_log_softmax


@dataclass
class Sample:
    graph: Graph
    src: int
    tgt: int                      # -1 bei STOP
    dist: Optional[np.ndarray]
    order: Optional[np.ndarray]
    tmask: Optional[np.ndarray]
    cls: int                      # Klassenindex (nur im ersten Zustand >= 0)


def _compact(graph: Graph) -> Graph:
    graph.x = graph.x.astype(np.int8)
    graph.edge_index = graph.edge_index.astype(np.int16)
    graph.edge_attr = graph.edge_attr.astype(np.int8)
    return graph


def split_of(example: MechExample) -> str:
    """Deterministische Aufteilung nach Reaktion: 92 % Training, 4 % Validierung, 4 % Test.
    OC-Praktikums-Varianten gehen immer ins Training (die Originale sind gar
    nicht im Datensatz, sie testet scripts/eval_oclab.py)."""
    if example.source == "oclab":
        return "train"
    digest = int(hashlib.md5((example.reaction or str(id(example))).encode()).hexdigest()[:8], 16)
    bucket = digest % 100
    return "test" if bucket < 4 else "val" if bucket < 8 else "train"


def build_samples(examples: Sequence[MechExample], classes: Dict[str, int]) -> List[Sample]:
    samples: List[Sample] = []
    for ex in examples:
        try:
            traj = trajectory(ex.state, ex.moves)
        except Exception:
            continue
        for i, (graph, src, tgt, dist, order, mask) in enumerate(traj):
            samples.append(Sample(
                _compact(graph), src, tgt,
                None if dist is None else dist.astype(np.int8),
                None if order is None else order.astype(np.int8),
                mask, classes.get(ex.label, -1) if i == 0 else -1))
    return samples


def load_examples(csv_path: str, cache: str, rules_per_rule: int = 400,
                  limit: Optional[int] = None) -> List[MechExample]:
    if os.path.exists(cache):
        with open(cache, "rb") as handle:
            return pickle.load(handle)
    from mechai import data_radicals, data_rules, data_uspto
    examples = data_uspto.load(csv_path, limit=limit)
    print("Synthetische Mechanismen aus den Regeln:")
    examples += data_rules.generate(per_rule=rules_per_rule)
    print("Synthetische Radikalmechanismen:")
    examples += data_radicals.generate()
    from mechai import oclab
    print("OC-Praktikum (Varianten, Originale bleiben Test):")
    examples += oclab.examples()
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "wb") as handle:
        pickle.dump(examples, handle)
    return examples


def compute_loss(model: MechanismNet, samples: Sequence[Sample],
                 class_weight: float = 0.1) -> Tuple[torch.Tensor, Dict[str, float]]:
    graphs = [s.graph for s in samples]
    dev = next(model.parameters()).device
    cpu_batch = collate(graphs)          # Indexrechnungen auf der CPU
    batch = {k: v.to(dev, non_blocking=True) for k, v in cpu_batch.items()}
    h, e, vnode = model.encode(batch)
    num_graphs = len(graphs)

    # --- Quelle
    logits = model.source_logits(h, e, vnode, batch)
    logp = segment_log_softmax(logits, batch["source_segment"], num_graphs)
    gold = torch.tensor([global_source_index(cpu_batch, i, g, s.src)
                         for i, (g, s) in enumerate(zip(graphs, samples))], device=dev)
    src_loss = -logp[gold].mean()
    with torch.no_grad():
        pred = _segment_argmax(logits, batch["source_segment"], num_graphs)
        src_correct = (pred == gold)

    # --- Ziel polarer Pfeile (Teacher Forcing mit der richtigen Quelle)
    move_idx = [i for i, s in enumerate(samples)
                if s.tgt >= 0 and s.graph.source_kind(s.src) in (PAIR_ATOM, PAIR_BOND)]
    tgt_loss = torch.zeros((), device=dev)
    tgt_correct = torch.zeros(0, dtype=torch.bool, device=dev)
    if move_idx:
        num_nodes = int(cpu_batch["num_nodes"])
        node_off = cpu_batch["node_offsets"]
        edge_off = cpu_batch["edge_offsets"]
        origin = torch.zeros(num_graphs, dtype=torch.long)
        pivot = torch.zeros(num_graphs, dtype=torch.long)
        edge_of_source = torch.full((num_graphs,), -1, dtype=torch.long)
        kind = torch.zeros(num_graphs, dtype=torch.bool)
        dist = np.zeros(num_nodes, dtype=np.int64)
        order = np.zeros(num_nodes, dtype=np.int64)
        tmask = np.zeros(num_nodes, dtype=bool)
        gold_t = []
        for i in move_idx:
            s, g = samples[i], graphs[i]
            off = int(node_off[i])
            if s.src < g.n:
                origin[i] = pivot[i] = off + s.src
            else:
                edge = s.src - g.n
                origin[i] = off + int(g.edge_index[0, edge])
                pivot[i] = off + int(g.edge_index[1, edge])
                edge_of_source[i] = int(edge_off[i]) + edge
                kind[i] = True
            dist[off: off + g.n] = s.dist
            order[off: off + g.n] = s.order
            tmask[off: off + g.n] = s.tmask
            gold_t.append(off + s.tgt)
        tlogits = model.target_logits(h, e, batch, kind.to(dev), origin.to(dev), pivot.to(dev),
                                      edge_of_source.to(dev), batch["batch"],
                                      torch.from_numpy(dist).to(dev),
                                      torch.from_numpy(order).to(dev))
        tlogits = tlogits.masked_fill(~torch.from_numpy(tmask).to(dev), -1e9)
        tlogp = segment_log_softmax(tlogits, batch["batch"], num_graphs)
        gold_t = torch.tensor(gold_t, device=dev)
        tgt_loss = -tlogp[gold_t].mean()
        with torch.no_grad():
            tpred = _segment_argmax(tlogits, batch["batch"], num_graphs)
            tgt_correct = tpred[torch.tensor(move_idx, device=dev)] == gold_t

    # --- Ziel von Einzelelektron-Pfeilen (selten: je Graph einzeln)
    single_idx = [i for i, s in enumerate(samples)
                  if s.tgt >= 0 and s.graph.source_kind(s.src) in (SINGLE_ATOM, HOMOLYSIS)]
    single_losses, single_correct = [], []
    for i in single_idx:
        s, g = samples[i], graphs[i]
        no, eo = int(cpu_batch["node_offsets"][i]), int(cpu_batch["edge_offsets"][i])
        origin, pivot = source_atoms(g, s.src)
        dist = torch.from_numpy(s.dist.astype(np.int64)).to(dev)
        order = torch.from_numpy(s.order.astype(np.int64)).to(dev)
        if g.source_kind(s.src) == HOMOLYSIS:
            edge = s.src - 2 * g.n - g.e
            sl = model.bond_single_target_logits(h[no:no + g.n], e[eo + edge],
                                                 origin, pivot, dist, order)
        else:
            sl = model.single_target_logits(
                h[no:no + g.n], e[eo:eo + g.e],
                torch.from_numpy(g.edge_index.astype(np.int64)).to(dev), origin, dist, order)
        sl = sl.masked_fill(~torch.from_numpy(s.tmask).to(dev), -1e9)
        lp = torch.log_softmax(sl, -1)
        single_losses.append(-lp[s.tgt])
        single_correct.append(int(lp.argmax()) == s.tgt)
    if single_losses:
        n_pair = len(move_idx)
        pair_sum = tgt_loss * n_pair
        tgt_loss = (pair_sum + torch.stack(single_losses).sum()) / (n_pair + len(single_losses))
    target_ok = {i: bool(c) for i, c in zip(move_idx, tgt_correct.tolist())}
    target_ok.update(zip(single_idx, single_correct))

    # --- Klasse (nur Startzustaende)
    cls_idx = [i for i, s in enumerate(samples) if s.cls >= 0]
    cls_loss = torch.zeros((), device=dev)
    if cls_idx:
        cls_logits = model.classifier(vnode[torch.tensor(cls_idx, device=dev)])
        cls_loss = F.cross_entropy(cls_logits, torch.tensor([samples[i].cls for i in cls_idx],
                                                            device=dev))

    loss = src_loss + tgt_loss + class_weight * cls_loss
    joint = src_correct.clone()
    for i, ok in target_ok.items():
        if not ok:
            joint[i] = False
    stats = {
        "loss": float(loss.detach()),
        "src_acc": float(src_correct.float().mean()),
        "tgt_acc": (sum(target_ok.values()) / len(target_ok)) if target_ok else 1.0,
        "move_acc": float(joint.float().mean()),
        "n": len(samples),
    }
    return loss, stats


def _segment_argmax(logits: torch.Tensor, segment: torch.Tensor, num: int) -> torch.Tensor:
    dev = logits.device
    maxima = torch.full((num,), -1e30, device=dev).scatter_reduce(0, segment, logits, reduce="amax",
                                                       include_self=True)
    is_max = logits >= maxima[segment]
    positions = torch.arange(logits.shape[0], device=dev)
    candidate = torch.where(is_max, positions, torch.full_like(positions, logits.shape[0]))
    return torch.full((num,), logits.shape[0], dtype=torch.long, device=dev).scatter_reduce(
        0, segment, candidate, reduce="amin", include_self=True)


def batches(samples: List[Sample], max_nodes: int, shuffle: bool, rng: random.Random):
    """Batches mit begrenzter Gesamtknotenzahl (Graphen sind unterschiedlich gross)."""
    order = list(range(len(samples)))
    if shuffle:
        rng.shuffle(order)
    current, nodes = [], 0
    for i in order:
        n = samples[i].graph.n
        if current and nodes + n > max_nodes:
            yield [samples[j] for j in current]
            current, nodes = [], 0
        current.append(i)
        nodes += n
    if current:
        yield [samples[j] for j in current]
