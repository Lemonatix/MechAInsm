"""
Inferenz: aus Edukt und Reagenz einen vollstaendigen Mechanismus vorhersagen.

Ablauf:
1. Startzustand aus den SMILES (H explizit, kekulisiert).
2. Beam-Search ueber Elektronenpfeile. Jeder Pfeil wird sofort ausgefuehrt;
   chemisch unsinnige Zustaende (Ladung > 2, Bindungsordnung > 3, zu viele
   valenzwidrige Atome) werden verworfen. STOP ist nur in einem
   valenzkorrekten Zustand erlaubt.
3. Die Pfeilfolge wird in Elementarschritte zerlegt: ein Schritt endet,
   sobald der Zustand wieder valenzkorrekt ist.

Die Regel-Engine dient als Pruefer (stimmt das Produkt mit der hinterlegten
Regel ueberein?) und als Rueckfallebene, wenn das Modell keinen Mechanismus
findet.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from mechai.features import (HOMOLYSIS, SINGLE_ATOM, STOP, History, decode_move,
                             featurize, source_atoms, target_features)
from mechai.model import collate, load, segment_log_softmax, source_positions
from mechai.state import OUTER, MechState, Move, MoveError, canonical_smiles

DEFAULT_MODEL = os.environ.get("MECHAI_MODEL") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "models", "mechai.pt")


@dataclass
class Pathway:
    moves: List[Move]
    states: List[MechState]          # states[i] = Zustand vor moves[i]; states[-1] = Ende
    logp: float
    origin: str = "model"            # "model" | "rules"

    @property
    def final(self) -> MechState:
        return self.states[-1]


@dataclass
class _Beam:
    logp: float
    state: MechState
    history: History
    moves: List[Move] = field(default_factory=list)
    states: List[MechState] = field(default_factory=list)


def _state_key(state: MechState) -> Tuple:
    return (tuple(sorted(state.bonds.items())), tuple(sorted(state.charges.items())))


def _plausible(state: MechState) -> bool:
    # Metallionen (Ce4+, ...) duerfen hoeher geladen sein
    if any(abs(c) > 2 for u, c in state.charges.items() if state.symbols[u] in OUTER):
        return False
    if len(state.bad_atoms()) > 3 or len(state.radicals()) > 4:
        return False
    vals = state.valences()
    for uid, v in vals.items():
        if state.symbols[uid] == "H" and v > 2:
            return False
        if state.symbols[uid] in ("C", "N", "O") and v > 5:
            return False
    return True


class MechAI:
    """Laedt das trainierte Modell einmal und sagt Mechanismen voraus."""

    _instances: Dict[str, "MechAI"] = {}

    def __init__(self, path: str = DEFAULT_MODEL):
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        self.model, self.classes, self.extra = load(path)
        self.path = path

    @classmethod
    def from_model(cls, model, classes) -> "MechAI":
        """Vorhersage mit einem Modell im Speicher (z.B. waehrend des Trainings).
        Die Suche laeuft auf der CPU, daher eine CPU-Kopie im Eval-Modus."""
        import copy
        ai = cls.__new__(cls)
        ai.model = copy.deepcopy(model).cpu().eval()
        ai.classes, ai.extra, ai.path = list(classes), {}, "<speicher>"
        return ai

    @classmethod
    def get(cls, path: str = DEFAULT_MODEL) -> "MechAI":
        if path not in cls._instances:
            cls._instances[path] = cls(path)
        return cls._instances[path]

    @staticmethod
    def available(path: str = DEFAULT_MODEL) -> bool:
        return os.path.exists(path)

    # ----------------------------------------------------------- Klasse

    @torch.no_grad()
    def classify(self, state: MechState, top: int = 3) -> List[Tuple[str, float]]:
        graph = featurize(state, History())
        batch = collate([graph])
        _, _, vnode = self.model.encode(batch)
        probs = torch.softmax(self.model.classifier(vnode)[0], -1)
        values, indices = probs.topk(min(top, probs.shape[0]))
        return [(self.classes[i], float(v)) for v, i in zip(values, indices)]

    # ----------------------------------------------------------- Suche

    @torch.no_grad()
    def search(self, start: MechState, beam_width: int = 8, max_moves: int = 40,
               top_sources: int = 6, top_targets: int = 3) -> List[Pathway]:
        beams = [_Beam(0.0, start, History(), [], [start])]
        start_key = _state_key(start)
        finished: List[Pathway] = []

        for _ in range(max_moves + 1):
            if not beams:
                break
            graphs = [featurize(b.state, b.history) for b in beams]
            batch = collate(graphs)
            h, e, vnode = self.model.encode(batch)
            logits = self.model.source_logits(h, e, vnode, batch)
            logp = segment_log_softmax(logits, batch["source_segment"], len(graphs))

            candidates: List[_Beam] = []
            for gi, (beam, graph) in enumerate(zip(beams, graphs)):
                node_off = int(batch["node_offsets"][gi])
                edge_off = int(batch["edge_offsets"][gi])
                n, m = graph.n, graph.e
                local = logp[torch.from_numpy(source_positions(batch, gi, graph))]
                k = min(top_sources, int((local > -1e8).sum()))
                values, order = local.topk(k)
                for lp_src, src in zip(values.tolist(), order.tolist()):
                    if lp_src < -30:
                        continue
                    kind = graph.source_kind(src)
                    if kind == STOP:
                        # Ohne Nettoreaktion (Endzustand = Start) ist es kein Mechanismus
                        if beam.moves and _state_key(beam.state) != start_key:
                            finished.append(Pathway(beam.moves, beam.states, beam.logp + lp_src))
                        continue
                    dist, ordr, mask = target_features(graph, src)
                    origin, pivot = source_atoms(graph, src)
                    hs = h[node_off: node_off + n]
                    if kind == HOMOLYSIS:
                        edge = src - 2 * n - m
                        tl = self.model.bond_single_target_logits(
                            hs, e[edge_off + edge], origin, pivot,
                            torch.from_numpy(dist), torch.from_numpy(ordr))
                    elif kind == SINGLE_ATOM:
                        tl = self.model.single_target_logits(
                            hs, e[edge_off: edge_off + m],
                            torch.from_numpy(graph.edge_index.astype(np.int64)), origin,
                            torch.from_numpy(dist), torch.from_numpy(ordr))
                    else:
                        is_bond = torch.tensor([src >= n])
                        edge_idx = torch.tensor([edge_off + (src - n) if src >= n else -1])
                        tl = self.model.target_logits(
                            hs, e, None, is_bond, torch.tensor([origin]),
                            torch.tensor([pivot]), edge_idx,
                            torch.zeros(n, dtype=torch.long),
                            torch.from_numpy(dist), torch.from_numpy(ordr))
                    if not mask.any():
                        continue
                    tl = tl.masked_fill(~torch.from_numpy(mask), -1e9)
                    tlp = torch.log_softmax(tl, -1)
                    kt = min(top_targets, int(mask.sum()))
                    tv, ti = tlp.topk(kt)
                    options = list(zip(tv.tolist(), ti.tolist()))
                    for lp_t, tgt in options:
                        move = decode_move(graph, src, tgt)
                        try:
                            new_state = beam.state.apply(move)
                        except MoveError:
                            continue
                        if not _plausible(new_state):
                            continue
                        # Kein Zurueck zu einem schon durchlaufenen Zustand (Leerlauf-Zyklen)
                        if any(_state_key(new_state) == _state_key(prev)
                               for prev in beam.states[:-1]):
                            continue
                        candidates.append(_Beam(beam.logp + lp_src + lp_t, new_state,
                                                beam.history.after(move),
                                                beam.moves + [move],
                                                beam.states + [new_state]))

            # Duplikate (gleicher Zustand nach gleich vielen Pfeilen) zusammenfassen
            candidates.sort(key=lambda b: -b.logp)
            seen = set()
            beams = []
            for cand in candidates:
                key = _state_key(cand.state)
                if key in seen:
                    continue
                seen.add(key)
                beams.append(cand)
                if len(beams) >= beam_width:
                    break
            best_done = max((p.logp for p in finished), default=-math.inf)
            if beams and beams[0].logp < best_done - 6.0:
                break

        finished.sort(key=lambda p: -p.logp)
        unique: List[Pathway] = []
        keys = set()
        for path in finished:
            key = _state_key(path.final)
            if key not in keys:
                keys.add(key)
                unique.append(path)
        return unique


# ------------------------------------------------------------------ Schritte

def split_steps(path: Pathway) -> List[Tuple[int, int]]:
    """Zerlegt die Pfeilfolge in Elementarschritte: (erster, letzter+1) Pfeil-Index."""
    steps = []
    start = 0
    for i in range(len(path.moves)):
        if path.states[i + 1].is_valid():
            steps.append((start, i + 1))
            start = i + 1
    if start < len(path.moves):
        steps.append((start, len(path.moves)))
    return steps


def main_fragment(state: MechState, prefer: Sequence[int] = ()) -> set:
    """Hauptprodukt: Fragment mit den meisten Schweratomen (bevorzugt mit Edukt-Atomen)."""
    prefer = set(prefer)
    best, best_key = set(), None
    for frag in state.fragments():
        heavy = sum(1 for u in frag if state.symbols[u] != "H")
        key = (len(frag & prefer) > 0, heavy)
        if best_key is None or key > best_key:
            best, best_key = frag, key
    return best


def neutral_smiles(smiles: str) -> str:
    return canonical_smiles(smiles, neutral=True) or smiles
