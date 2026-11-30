"""
Graph-Netz, das den naechsten Elektronenpfeil vorhersagt.

Aufbau:
- Einbettung kategorialer Atom-/Bindungsmerkmale
- L Message-Passing-Schichten (GINE-artig, Kantenmerkmale in der Nachricht)
  mit einem virtuellen Knoten je Graph, damit getrennte Molekuele (Substrat
  und Reagenz) voneinander wissen
- Quellkopf: Punktzahl fuer jedes freie Elektronenpaar, jede gerichtete
  Bindung und STOP -- Softmax ueber alle Kandidaten eines Graphen
- Zielkopf: gegeben die Quelle, Punktzahl fuer jedes Atom (mit Distanz und
  Bindungsordnung zum Pivot-Atom als Paarmerkmal)
- Klassenkopf: Mechanismusklasse aus dem Startzustand (nur zur Anzeige)

Reines PyTorch, keine weiteren Abhaengigkeiten.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mechai.features import DIST_BUCKETS, EDGE_VOCAB, MAX_STEP, NODE_VOCAB, Graph


def _mlp(inp: int, hidden: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hidden), nn.SiLU(), nn.Linear(hidden, out))


class CategoricalEmbedding(nn.Module):
    def __init__(self, vocab: Sequence[int], dim: int):
        super().__init__()
        self.tables = nn.ModuleList(nn.Embedding(v, dim) for v in vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sum(table(x[:, i]) for i, table in enumerate(self.tables))


class Layer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.edge = nn.Linear(dim, dim)
        self.update = _mlp(dim, 2 * dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.virtual = _mlp(dim, dim, dim)
        self.vnorm = nn.LayerNorm(dim)

    def forward(self, h, e, edge_index, batch, vnode, num_graphs):
        h = h + vnode[batch]
        src, dst = edge_index
        msg = F.silu(h[src] + self.edge(e))
        agg = torch.zeros_like(h).index_add_(0, dst, msg)
        h = self.norm(h + self.update(h + agg))
        pooled = torch.zeros(num_graphs, h.shape[1], device=h.device).index_add_(0, batch, h)
        counts = torch.bincount(batch, minlength=num_graphs).clamp(min=1).unsqueeze(1)
        vnode = self.vnorm(vnode + self.virtual(pooled / counts))
        return h, vnode


class MechanismNet(nn.Module):
    def __init__(self, dim: int = 160, layers: int = 6, num_classes: int = 1):
        super().__init__()
        self.config = {"dim": dim, "layers": layers, "num_classes": num_classes}
        self.node_embed = CategoricalEmbedding(NODE_VOCAB, dim)
        self.edge_embed = CategoricalEmbedding(EDGE_VOCAB, dim)
        self.glob_embed = CategoricalEmbedding([MAX_STEP + 1, 2, 5], dim)
        self.layers = nn.ModuleList(Layer(dim) for _ in range(layers))
        # Quellen
        self.atom_source = _mlp(dim, dim, 1)
        self.bond_source = _mlp(3 * dim, dim, 1)
        self.single_source = _mlp(dim, dim, 1)
        self.homolysis_source = _mlp(3 * dim, dim, 1)
        self.stop = _mlp(2 * dim, dim, 1)
        # Ziele polarer Pfeile
        self.query_atom = _mlp(dim, dim, dim)
        self.query_bond = _mlp(3 * dim, dim, dim)
        self.dist_embed = nn.Embedding(DIST_BUCKETS, dim)
        self.order_embed = nn.Embedding(4, dim)
        self.target = _mlp(3 * dim, dim, 1)
        # Ziele von Einzelelektron-Pfeilen
        self.query_single = _mlp(dim, dim, dim)
        self.set_target = _mlp(3 * dim, dim, 1)
        self.combine_target = _mlp(3 * dim, dim, 1)
        self.attack_target = _mlp(5 * dim, dim, 1)
        # Ziele von Einzelelektron-Bindungsquellen (SET aus Bindung, Homolyse)
        self.query_bond_single = _mlp(3 * dim, dim, dim)
        self.bond_set_target = _mlp(3 * dim, dim, 1)
        self.homolysis_option = _mlp(dim, dim, 1)
        self.classifier = _mlp(dim, dim, num_classes)

    # ---------------------------------------------------------------- Kodierung

    def encode(self, batch: Dict[str, torch.Tensor]):
        h = self.node_embed(batch["x"])
        e = self.edge_embed(batch["edge_attr"])
        num_graphs = batch["glob"].shape[0]
        vnode = self.glob_embed(batch["glob"])
        for layer in self.layers:
            h, vnode = layer(h, e, batch["edge_index"], batch["batch"], vnode, num_graphs)
        return h, e, vnode

    def source_logits(self, h, e, vnode, batch) -> torch.Tensor:
        """Logits aller Quell-Kandidaten in der Batch-Reihenfolge
        [Paar-Atome, Paar-Kanten, Einzelelektron-Atome, Homolyse-Kanten, STOPs]."""
        src, dst = batch["edge_index"]
        atom = self.atom_source(h).squeeze(-1)
        bond = self.bond_source(torch.cat([h[src], h[dst], e], -1)).squeeze(-1)
        single = self.single_source(h).squeeze(-1)
        homolysis = self.homolysis_source(torch.cat([h[src] + h[dst], h[src] * h[dst], e],
                                                    -1)).squeeze(-1)
        pooled = torch.zeros_like(vnode).index_add_(0, batch["batch"], h)
        counts = torch.bincount(batch["batch"], minlength=vnode.shape[0]).clamp(min=1)
        stop = self.stop(torch.cat([vnode, pooled / counts.unsqueeze(1)], -1)).squeeze(-1)
        logits = torch.cat([atom, bond, single, homolysis, stop])
        return logits.masked_fill(~batch["source_mask"], -1e9)

    def target_logits(self, h, e, batch, src_kind, origin, pivot, edge_of_source,
                      target_graph, dist, order) -> torch.Tensor:
        """Ziel-Logits polarer Pfeile fuer alle Atome. ``origin``/``pivot`` je
        Graph (globale Knotenindizes); ``target_graph`` ordnet jedes Atom seinem
        Graphen zu."""
        q_atom = self.query_atom(h[pivot])
        q_bond = self.query_bond(torch.cat([h[origin], h[pivot],
                                            e[edge_of_source.clamp(min=0)]], -1))
        q = torch.where(src_kind.unsqueeze(1), q_bond, q_atom)
        pair = torch.cat([q[target_graph], h, self.dist_embed(dist) + self.order_embed(order)], -1)
        return self.target(pair).squeeze(-1)

    def single_target_logits(self, h, e, edge_index, origin: int, dist, order) -> torch.Tensor:
        """Ziel-Logits eines Einzelelektron-Pfeils in EINEM Graphen (lokale
        Indizes): [set-Ziele N | combine-Partner N | angegriffene Kanten E]."""
        q = self.query_single(h[origin]).unsqueeze(0)
        n = h.shape[0]
        rel = self.dist_embed(dist) + self.order_embed(order)
        pair = torch.cat([q.expand(n, -1), h, rel], -1)
        set_logits = self.set_target(pair).squeeze(-1)
        combine_logits = self.combine_target(pair).squeeze(-1)
        b, c = edge_index
        edge_in = torch.cat([q.expand(b.shape[0], -1), h[b], h[c], e, rel[b]], -1)
        attack_logits = self.attack_target(edge_in).squeeze(-1)
        return torch.cat([set_logits, combine_logits, attack_logits])

    def bond_single_target_logits(self, h, e_edge, origin: int, pivot: int,
                                  dist, order) -> torch.Tensor:
        """Ziel-Logits einer Einzelelektron-Bindungsquelle in EINEM Graphen:
        [set-Ziele N | Homolyse 1]. ``e_edge`` ist das Merkmal der Quellkante."""
        q = self.query_bond_single(torch.cat([h[origin], h[pivot], e_edge], -1)).unsqueeze(0)
        n = h.shape[0]
        rel = self.dist_embed(dist) + self.order_embed(order)
        set_logits = self.bond_set_target(torch.cat([q.expand(n, -1), h, rel], -1)).squeeze(-1)
        return torch.cat([set_logits, self.homolysis_option(q[0]).reshape(1)])


# -------------------------------------------------------------------- Batches

def segment_log_softmax(logits: torch.Tensor, segment: torch.Tensor, num: int) -> torch.Tensor:
    maxima = torch.full((num,), -1e30, device=logits.device).scatter_reduce(
        0, segment, logits, reduce="amax", include_self=True)
    shifted = logits - maxima[segment]
    sums = torch.zeros(num, device=logits.device).index_add_(0, segment, shifted.exp())
    return shifted - sums.log()[segment]


def collate(graphs: Sequence[Graph]) -> Dict[str, torch.Tensor]:
    """Fasst Graphen zu einem Batch zusammen. Quell-Kandidaten liegen in der
    Reihenfolge [Paar-Atome, Paar-Kanten, Einzel-Atome, Homolyse-Kanten, STOPs];
    :func:`source_positions` uebersetzt lokale Indizes."""
    xs, eis, eas, globs, batch = [], [], [], [], []
    m_atom, m_edge, m_single, m_homo, m_stop = [], [], [], [], []
    node_offset = edge_offset = 0
    node_offsets, edge_offsets = [], []
    for gi, g in enumerate(graphs):
        n, e = g.n, g.e
        xs.append(g.x)
        eis.append(g.edge_index.astype(np.int64) + node_offset)
        eas.append(g.edge_attr)
        m_atom.append(g.source_mask[:n])
        m_edge.append(g.source_mask[n:n + e])
        m_single.append(g.source_mask[n + e:2 * n + e])
        m_homo.append(g.source_mask[2 * n + e:2 * n + 2 * e])
        m_stop.append(g.source_mask[-1:])
        globs.append(g.glob)
        batch.append(np.full(n, gi, dtype=np.int64))
        node_offsets.append(node_offset)
        edge_offsets.append(edge_offset)
        node_offset += n
        edge_offset += e
    num_nodes, num_edges = node_offset, edge_offset
    node_batch = np.concatenate(batch)
    edge_batch = np.concatenate([np.full(g.e, i, dtype=np.int64)
                                 for i, g in enumerate(graphs)]) if num_edges else np.zeros(0, np.int64)
    return {
        "x": torch.from_numpy(np.concatenate(xs).astype(np.int64)),
        "edge_index": torch.from_numpy(np.concatenate(eis, axis=1).astype(np.int64)),
        "edge_attr": torch.from_numpy(np.concatenate(eas).astype(np.int64)),
        "glob": torch.from_numpy(np.stack(globs).astype(np.int64)),
        "batch": torch.from_numpy(node_batch),
        "source_mask": torch.from_numpy(np.concatenate(m_atom + m_edge + m_single + m_homo + m_stop)),
        "source_segment": torch.from_numpy(np.concatenate(
            [node_batch, edge_batch, node_batch, edge_batch,
             np.arange(len(graphs), dtype=np.int64)])),
        "node_offsets": torch.tensor(node_offsets),
        "edge_offsets": torch.tensor(edge_offsets),
        "num_nodes": torch.tensor(num_nodes),
        "num_edges": torch.tensor(num_edges),
    }


def source_positions(batch, graph_index: int, graph: Graph) -> np.ndarray:
    """Position jedes lokalen Quell-Kandidaten in den Batch-Logits."""
    nn_, ne = int(batch["num_nodes"]), int(batch["num_edges"])
    no = int(batch["node_offsets"][graph_index])
    eo = int(batch["edge_offsets"][graph_index])
    n, e = graph.n, graph.e
    return np.concatenate([
        np.arange(no, no + n),
        nn_ + np.arange(eo, eo + e),
        nn_ + ne + np.arange(no, no + n),
        2 * nn_ + ne + np.arange(eo, eo + e),
        [2 * nn_ + 2 * ne + graph_index]]).astype(np.int64)


def global_source_index(batch, graph_index: int, graph: Graph, local: int) -> int:
    """Lokaler Quellindex eines Graphen -> Position in den Batch-Logits."""
    return int(source_positions(batch, graph_index, graph)[local])


def save(model: MechanismNet, path: str, classes: List[str], extra: Optional[dict] = None):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "config": model.config,
                "classes": classes, "extra": extra or {}}, path)


def load(path: str, device: str = "cpu"):
    blob = torch.load(path, map_location=device, weights_only=False)
    model = MechanismNet(**blob["config"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob["classes"], blob.get("extra", {})
