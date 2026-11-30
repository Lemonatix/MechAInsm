"""
Uebersetzung eines Mechanismus-Zustands in Modell-Eingaben.

Knoten = Atome (H explizit), Kanten = Bindungen in beide Richtungen (E = 2B).
Alle Merkmale sind kategorial und werden im Modell eingebettet.

Quell-Kandidaten eines Pfeils (lokale Indizes je Graph):
  ``[0, N)``             freies Elektronenpaar an Atom i            (polar)
  ``[N, N+E)``           gerichtete Kante: Paar wandert zu ihrem Ende (polar)
  ``[N+E, 2N+E)``        einzelnes Elektron an Atom i             (Radikal: set,
                         combine, radical_attack)
  ``[2N+E, 2N+2E)``      Einzelelektron aus der Kante (a -> b): Homolyse oder
                         Einelektronenuebertragung aus der Bindung (a wird Kation)
  ``2N+2E``              STOP

Ziel-Kandidaten:
  polare Quelle:         ``[0, N)`` Atome
  Einzelelektron-Quelle: ``[0, N)`` set-Ziel, ``[N, 2N)`` combine-Partner,
                         ``[2N, 2N+E)`` angegriffene Kante (b -> c), Angriff an b
  Einzelelektron-Kante:  ``[0, N)`` set-Ziel, ``N`` Homolyse (nur Richtung
                         klein -> gross, damit jede Bindung einmal vorkommt)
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
              2,    # Radikal (ungepaartes Elektron)
              ]
EDGE_VOCAB = [4,    # Ordnung
              2,    # Ring
              2,    # schon veraendert
              ]
DIST_BUCKETS = 8    # 0..5, 6 = weiter, 7 = anderes Fragment
MAX_STEP = 24

# Quellarten
PAIR_ATOM, PAIR_BOND, SINGLE_ATOM, HOMOLYSIS, STOP = range(5)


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
    x: np.ndarray            # (N, F)
    edge_index: np.ndarray   # (2, E), gerichtet
    edge_attr: np.ndarray    # (E, 3)
    source_mask: np.ndarray  # (2N + 2E + 1,) bool
    radical: np.ndarray      # (N,) bool
    glob: np.ndarray         # (3,): Schritt, geschlossenschalig, #fehlerhafte Atome
    closed_shell: bool

    @property
    def n(self) -> int:
        return len(self.uids)

    @property
    def e(self) -> int:
        return self.edge_index.shape[1]

    @property
    def num_sources(self) -> int:
        return 2 * self.n + 2 * self.e + 1

    def source_kind(self, src: int) -> int:
        n, e = self.n, self.e
        if src < n:
            return PAIR_ATOM
        if src < n + e:
            return PAIR_BOND
        if src < 2 * n + e:
            return SINGLE_ATOM
        if src < 2 * n + 2 * e:
            return HOMOLYSIS
        return STOP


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
        atoms.add(move.target)
        if move.source_atom is not None:
            atoms.add(move.source_atom)
            if move.kind in ("pair", "combine"):
                bonds.add(bond_key(move.source_atom, move.target))
        if move.source_bond is not None:
            a, b = move.source_bond
            atoms.update((a, b))
            bonds.add(bond_key(a, b))
            if move.kind == "pair" and move.target != b:
                bonds.add(bond_key(b, move.target))
        if move.target_bond is not None:
            atoms.update(move.target_bond)
            bonds.add(bond_key(*move.target_bond))
            bonds.add(bond_key(move.source_atom, move.target))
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
        if last.source_atom is not None:
            role[last.source_atom] = 1
        if last.source_bond is not None:
            role[last.source_bond[0]] = 3
            role[last.source_bond[1]] = 4
        role.setdefault(last.target, 2)

    e = 2 * len(state.bonds)
    x = np.zeros((n, len(NODE_VOCAB)), dtype=np.int64)
    radical = np.zeros(n, dtype=bool)
    source_mask = np.ones(2 * n + 2 * e + 1, dtype=bool)
    bad = 0
    any_radical = False
    for i, uid in enumerate(uids):
        sym = state.symbols[uid]
        charge = state.charges[uid]
        val = valences[uid]
        h_count = sum(1 for j in adj[i] if state.symbols[uids[j]] == "H")
        free = state.nonbonding(uid, val)
        lp = None if free is None else max(0, free // 2)
        rad = free is not None and free % 2 == 1
        radical[i] = rad
        any_radical |= rad
        ok = state.atom_ok(uid, val)
        bad += 0 if ok else 1
        x[i] = [ELEMENT_INDEX.get(sym, 0), min(max(charge + 3, 0), 6), min(len(adj[i]), 6),
                min(h_count, 4), min(val, 8), 4 if lp is None else min(lp, 3), int(ok),
                int(i in ring_atoms), role.get(uid, 0), int(uid in history.touched_atoms),
                int(rad)]
        if lp == 0:
            source_mask[i] = False
        if free is not None and free < 1:
            source_mask[n + e + i] = False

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

    closed = bad == 0 and not any_radical
    source_mask[-1] = closed and history.step > 0
    glob = np.array([min(history.step, MAX_STEP), int(closed), min(bad, 4)], dtype=np.int64)
    return Graph(uids, x, edge_index, edge_attr, source_mask, radical, glob, closed)


def _edge_lookup(graph: Graph, a: int, b: int) -> int:
    src, dst = graph.edge_index
    hits = np.nonzero((src == a) & (dst == b))[0]
    if len(hits) == 0:
        raise KeyError("Kante nicht im Graphen")
    return int(hits[0])


def encode_move(graph: Graph, move: Optional[Move]) -> Tuple[int, int]:
    """(Quellindex, Zielindex) eines Pfeils; Ziel -1 bei STOP und Homolyse."""
    n, e = graph.n, graph.e
    if move is None:
        return graph.num_sources - 1, -1
    pos = {u: i for i, u in enumerate(graph.uids)}
    if move.kind == "pair":
        if move.source_bond is None:
            return pos[move.source_atom], pos[move.target]
        a, b = (pos[u] for u in move.source_bond)
        return n + _edge_lookup(graph, a, b), pos[move.target]
    if move.kind == "homolysis":
        a, b = sorted(pos[u] for u in move.source_bond)
        return 2 * n + e + _edge_lookup(graph, a, b), n
    if move.kind == "set" and move.source_bond is not None:
        a, b = (pos[u] for u in move.source_bond)
        return 2 * n + e + _edge_lookup(graph, a, b), pos[move.target]
    s = n + e + pos[move.source_atom]
    if move.kind == "set":
        return s, pos[move.target]
    if move.kind == "combine":
        return s, n + pos[move.target]
    b, c = (pos[u] for u in move.target_bond)
    return s, 2 * n + _edge_lookup(graph, b, c)


def source_atoms(graph: Graph, src: int) -> Tuple[int, int]:
    """(Ursprungsatom, Pivot) als Knotenindizes. Pivot = Atom, an dem die neue
    Bindung entsteht bzw. das die Elektronen erhaelt."""
    n, e = graph.n, graph.e
    kind = graph.source_kind(src)
    if kind == PAIR_ATOM:
        return src, src
    if kind == PAIR_BOND:
        edge = src - n
    elif kind == SINGLE_ATOM:
        i = src - n - e
        return i, i
    else:
        edge = src - 2 * n - e
    return int(graph.edge_index[0, edge]), int(graph.edge_index[1, edge])


def target_features(graph: Graph, src: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuer eine gewaehlte Quelle: Distanz-Bucket und Bindungsordnung jedes
    Atoms zum Pivot sowie die Maske erlaubter Ziele (Laenge N bzw. 2N+E)."""
    origin, pivot = source_atoms(graph, src)
    n = graph.n
    adj: List[List[int]] = [[] for _ in range(n)]
    order_to_pivot = np.zeros(n, dtype=np.int64)
    s, d = graph.edge_index
    for k in range(s.shape[0]):
        adj[s[k]].append(d[k])
        if s[k] == pivot:
            order_to_pivot[d[k]] = graph.edge_attr[k, 0]
    dist = np.full(n, 7, dtype=np.int64)
    dist[pivot] = 0
    queue = deque([pivot])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if dist[v] == 7:
                dist[v] = min(dist[u] + 1, 6)
                queue.append(v)

    kind = graph.source_kind(src)
    if kind == HOMOLYSIS:
        mask = np.ones(n + 1, dtype=bool)
        mask[origin] = mask[pivot] = False
        mask[n] = origin < pivot
        return dist, order_to_pivot, mask
    if kind == SINGLE_ATOM:
        set_mask = np.ones(n, dtype=bool)
        set_mask[origin] = False
        combine_mask = graph.radical.copy()
        combine_mask[origin] = False
        if not graph.radical[origin]:
            combine_mask[:] = False
        edge_mask = (s != origin) & (d != origin) & bool(graph.radical[origin])
        return dist, order_to_pivot, np.concatenate([set_mask, combine_mask, edge_mask])

    mask = np.ones(n, dtype=bool)
    mask[origin] = False
    if kind == PAIR_ATOM:
        mask[pivot] = False
    return dist, order_to_pivot, mask


def decode_move(graph: Graph, src: int, tgt: int) -> Optional[Move]:
    n, e = graph.n, graph.e
    kind = graph.source_kind(src)
    uid = graph.uids
    if kind == STOP:
        return None
    origin, pivot = source_atoms(graph, src)
    if kind == PAIR_ATOM:
        return Move(target=uid[tgt], source_atom=uid[origin])
    if kind == PAIR_BOND:
        return Move(target=uid[tgt], source_bond=(uid[origin], uid[pivot]))
    if kind == HOMOLYSIS:
        if tgt == n:
            return Move(target=uid[pivot], source_bond=(uid[origin], uid[pivot]),
                        kind="homolysis")
        return Move(target=uid[tgt], source_bond=(uid[origin], uid[pivot]), kind="set")
    if tgt < n:
        return Move(target=uid[tgt], source_atom=uid[origin], kind="set")
    if tgt < 2 * n:
        return Move(target=uid[tgt - n], source_atom=uid[origin], kind="combine")
    edge = tgt - 2 * n
    b, c = int(graph.edge_index[0, edge]), int(graph.edge_index[1, edge])
    return Move(target=uid[b], source_atom=uid[origin], kind="radical_attack",
                target_bond=(uid[b], uid[c]))


def trajectory(state: MechState, moves: Sequence[Move]):
    """(Graph, Quelle, Ziel, Distanz, Ordnung, Zielmaske) fuer jeden Pfeil
    einer Pfeilfolge und abschliessend STOP."""
    history = History()
    out = []
    for move in list(moves) + [None]:
        graph = featurize(state, history)
        src, tgt = encode_move(graph, move)
        if move is None:
            out.append((graph, src, -1, None, None, None))
            break
        dist, order, mask = target_features(graph, src)
        out.append((graph, src, tgt, dist, order, mask))
        state = state.apply(move)
        history = history.after(move)
    return out
