"""
Uebersetzung eines Mechanismus-Zustands in Modell-Eingaben.

Knoten = Atome (H explizit), Kanten = Bindungen in beide Richtungen.
Alle Merkmale sind kategorial und werden im Modell eingebettet.

Kandidaten fuer die Quelle eines Pfeils:
  ``0 .. N-1``          freies Elektronenpaar an Atom i
  ``N .. N+2B-1``       gerichtete Kante k: Bindungselektronen wandern zu ihrem Ende
  ``N+2B``              STOP (Mechanismus abgeschlossen)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from mechai.state import MechState, Move, bond_key

ELEMENTS = ["H", "C", "N", "O", "F", "Cl", "Br", "I", "S", "P", "B", "Si", "Li",
            "Na", "K", "Cs", "Mg", "Al", "Zn", "Cu", "Pd", "Sn", "Ti", "Se", "Mn",
            "Cr", "Os", "Ru", "Fe", "Ni", "Hg", "Ag", "Ca", "Ba", "Ce", "Pt", "Rh"]
ELEMENT_INDEX = {e: i + 1 for i, e in enumerate(ELEMENTS)}   # 0 = unbekannt

_OUTER = {"H": 1, "B": 3, "C": 4, "N": 5, "O": 6, "F": 7, "Si": 4, "P": 5, "S": 6,
          "Cl": 7, "Br": 7, "I": 7, "Se": 6, "Li": 1, "Na": 1, "K": 1, "Cs": 1,
          "Mg": 2, "Al": 3, "Zn": 2}

# Anzahl Kategorien je Knotenmerkmal (Reihenfolge = Spalten von x)
NODE_VOCAB = [len(ELEMENTS) + 1,  # Element
              7,    # Ladung + 3
              7,    # Grad
              5,    # H-Nachbarn
              9,    # Valenzsumme
              5,    # freie Paare (4 = unbekannt)
              2,    # Valenz in Ordnung
              2,    # im Ring
              5,    # Rolle im letzten Pfeil
              2,    # schon veraendert
              ]
EDGE_VOCAB = [4,    # Ordnung
              2,    # Ring
              2,    # schon veraendert
              ]
DIST_BUCKETS = 8    # 0..5, 6 = weiter, 7 = anderes Fragment
MAX_STEP = 24


def lone_pairs(symbol: str, charge: int, valence: int) -> Optional[int]:
    outer = _OUTER.get(symbol)
    if outer is None:
        return None
    free = outer - charge - valence
    return max(0, free // 2)


def _ring_atoms_and_bonds(n: int, adj: List[List[int]]) -> Tuple[Set[int], Set[Tuple[int, int]]]:
    """Atome/Bindungen in Ringen = alles, was keine Bruecke ist (Tarjan, iterativ)."""
    disc = [-1] * n
    low = [0] * n
    bridges: Set[Tuple[int, int]] = set()
    timer = 0
    for root in range(n):
        if disc[root] != -1:
            continue
        stack = [(root, -1, iter(adj[root]))]
        disc[root] = low[root] = timer
        timer += 1
        while stack:
            node, parent, it = stack[-1]
            advanced = False
            for nxt in it:
                if nxt == parent:
                    continue
                if disc[nxt] == -1:
                    disc[nxt] = low[nxt] = timer
                    timer += 1
                    stack.append((nxt, node, iter(adj[nxt])))
                    advanced = True
                    break
                low[node] = min(low[node], disc[nxt])
            if not advanced:
                stack.pop()
                if parent != -1:
                    low[parent] = min(low[parent], low[node])
                    if low[node] > disc[parent]:
                        bridges.add((min(node, parent), max(node, parent)))
    ring_bonds = set()
    ring_atoms: Set[int] = set()
    for i in range(n):
        for j in adj[i]:
            if i < j and (i, j) not in bridges:
                ring_bonds.add((i, j))
                ring_atoms.update((i, j))
    return ring_atoms, ring_bonds


@dataclass
class Graph:
    uids: List[int]
    x: np.ndarray            # (N, F) int64
    edge_index: np.ndarray   # (2, E) int64, E = 2B, gerichtet
    edge_attr: np.ndarray    # (E, 3) int64
    source_mask: np.ndarray  # (N + E + 1,) bool
    glob: np.ndarray         # (3,) int64: Schritt, geschlossen, #fehlerhafte Atome
    closed_shell: bool

    @property
    def n(self) -> int:
        return len(self.uids)

    @property
    def num_sources(self) -> int:
        return self.n + self.edge_index.shape[1] + 1


@dataclass
class History:
    """Was bisher passiert ist: letzter Pfeil und veraenderte Atome/Bindungen."""
    last: Optional[Move] = None
    touched_atoms: frozenset = frozenset()
    touched_bonds: frozenset = frozenset()
    step: int = 0

    def after(self, move: Move) -> "History":
        atoms = set(self.touched_atoms)
        bonds = set(self.touched_bonds)
        if move.source_bond is None:
            atoms.update((move.source_atom, move.target))
            bonds.add(bond_key(move.source_atom, move.target))
        else:
            a, b = move.source_bond
            atoms.update((a, b, move.target))
            bonds.add(bond_key(a, b))
            if move.target != b:
                bonds.add(bond_key(b, move.target))
        return History(move, frozenset(atoms), frozenset(bonds), self.step + 1)


def featurize(state: MechState, history: History) -> Graph:
    uids = state.uids
    index = {u: i for i, u in enumerate(uids)}
    n = len(uids)
    adj: List[List[int]] = [[] for _ in range(n)]
    for a, b in state.bonds:
        adj[index[a]].append(index[b])
        adj[index[b]].append(index[a])
    ring_atoms, ring_bonds = _ring_atoms_and_bonds(n, adj)
    valences = state.valences()

    role: Dict[int, int] = {}
    last = history.last
    if last is not None:
        if last.source_bond is None:
            role[last.source_atom] = 1
        else:
            role[last.source_bond[0]] = 3
            role[last.source_bond[1]] = 4
        role.setdefault(last.target, 2)

    x = np.zeros((n, len(NODE_VOCAB)), dtype=np.int64)
    source_mask = np.ones(n + 2 * len(state.bonds) + 1, dtype=bool)
    bad = 0
    for i, uid in enumerate(uids):
        sym = state.symbols[uid]
        charge = state.charges[uid]
        val = valences[uid]
        h_count = sum(1 for j in adj[i] if state.symbols[uids[j]] == "H")
        lp = lone_pairs(sym, charge, val)
        ok = state.atom_ok(uid, val)
        bad += 0 if ok else 1
        x[i] = [ELEMENT_INDEX.get(sym, 0), min(max(charge + 3, 0), 6), min(len(adj[i]), 6),
                min(h_count, 4), min(val, 8), 4 if lp is None else min(lp, 3), int(ok),
                int(i in ring_atoms), role.get(uid, 0), int(uid in history.touched_atoms)]
        if lp == 0:
            source_mask[i] = False

    src, dst, attr = [], [], []
    for (a, b), order in state.bonds.items():
        i, j = index[a], index[b]
        ring = int((min(i, j), max(i, j)) in ring_bonds)
        touched = int((a, b) in history.touched_bonds)
        for p, q in ((i, j), (j, i)):
            src.append(p)
            dst.append(q)
            attr.append([order, ring, touched])
    edge_index = np.array([src, dst], dtype=np.int64).reshape(2, -1)
    edge_attr = np.array(attr, dtype=np.int64).reshape(-1, 3)

    closed = bad == 0
    source_mask[-1] = closed and history.step > 0
    glob = np.array([min(history.step, MAX_STEP), int(closed), min(bad, 4)], dtype=np.int64)
    return Graph(uids, x, edge_index, edge_attr, source_mask, glob, closed)


def source_index(graph: Graph, move: Optional[Move]) -> int:
    """Index des Quell-Kandidaten fuer einen Pfeil (None = STOP)."""
    if move is None:
        return graph.num_sources - 1
    pos = {u: i for i, u in enumerate(graph.uids)}
    if move.source_bond is None:
        return pos[move.source_atom]
    a, b = pos[move.source_bond[0]], pos[move.source_bond[1]]
    src, dst = graph.edge_index
    hits = np.nonzero((src == a) & (dst == b))[0]
    if len(hits) == 0:
        raise KeyError("Quellbindung nicht im Graphen")
    return graph.n + int(hits[0])


def source_atoms(graph: Graph, src: int) -> Tuple[int, int]:
    """(Ursprungsatom, Pivot) als Knotenindizes. Pivot = Atom, an dem die neue
    Bindung entsteht bzw. das die Elektronen erhaelt."""
    if src < graph.n:
        return src, src
    edge = src - graph.n
    return int(graph.edge_index[0, edge]), int(graph.edge_index[1, edge])


def target_features(graph: Graph, src: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuer eine gewaehlte Quelle: Distanz-Bucket und Bindungsordnung jedes
    Atoms zum Pivot sowie die Maske erlaubter Ziele."""
    origin, pivot = source_atoms(graph, src)
    n = graph.n
    adj: List[List[int]] = [[] for _ in range(n)]
    order_to_pivot = np.zeros(n, dtype=np.int64)
    s, d = graph.edge_index
    for e in range(s.shape[0]):
        adj[s[e]].append(d[e])
        if s[e] == pivot:
            order_to_pivot[d[e]] = graph.edge_attr[e, 0]
    dist = np.full(n, 7, dtype=np.int64)
    dist[pivot] = 0
    queue = deque([pivot])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if dist[v] == 7:
                dist[v] = min(dist[u] + 1, 6) if dist[u] < 6 else 6
                queue.append(v)
    mask = np.ones(n, dtype=bool)
    mask[origin] = False
    if src < n:
        mask[pivot] = False
    return dist, order_to_pivot, mask


def move_from_indices(graph: Graph, src: int, tgt: int) -> Optional[Move]:
    if src == graph.num_sources - 1:
        return None
    origin, pivot = source_atoms(graph, src)
    if src < graph.n:
        return Move(target=graph.uids[tgt], source_atom=graph.uids[origin])
    return Move(target=graph.uids[tgt],
                source_bond=(graph.uids[origin], graph.uids[pivot]))


def trajectory(state: MechState, moves: Sequence[Move]):
    """Erzeugt (Graph, Quell-Index, Ziel-Index, Distanz, Ordnung, Zielmaske)
    fuer jeden Pfeil einer Pfeilfolge und abschliessend STOP."""
    history = History()
    out = []
    for move in list(moves) + [None]:
        graph = featurize(state, history)
        src = source_index(graph, move)
        if move is None:
            out.append((graph, src, -1, None, None, None))
            break
        dist, order, mask = target_features(graph, src)
        tgt = graph.uids.index(move.target)
        out.append((graph, src, tgt, dist, order, mask))
        state = state.apply(move)
        history = history.after(move)
    return out
