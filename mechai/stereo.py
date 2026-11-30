"""
Stereochemie eines vorhergesagten Mechanismus.

Das Netz sagt die Elektronenpfeile vorher; die raeumliche Folge jedes
Elementarschritts ergibt sich hier aus festen Regeln:

- **Retention**: Ein Stereozentrum, dessen Nachbarn unveraendert bleiben,
  behaelt seine Konfiguration.
- **Inversion**: Bildet sich in einem Schritt eine Bindung zum Zentrum und
  bricht eine andere (SN2, Rueckseitenangriff), kehrt sich die Konfiguration um.
- **Verlust**: Wird das Zentrum trigonal (Carbokation, Carbonyl), ist die
  Information weg.
- **Angriff an einem trigonalen Zentrum** (C=O, C=N, Carbokation):
  - Hat das Molekuel keine Stereoelemente, sind beide Seiten enantiotop
    -> Racemat 50 : 50.
  - Sonst sind die Seiten diastereotop. Die Selektivitaet folgt aus der
    sterischen Abschirmung beider Seiten in einer 3D-Struktur (RDKit ETKDG):
    Atome, die vor einer Seite liegen, behindern den Angriff von dort.
- **Doppelbindungen**: Eine neu gebildete, nicht ringstaendige C=C-Bindung
  wird E-konfiguriert (die beiden groessten Substituenten trans).

Starre, verbrueckte Bicyclen (Campher) haben feste relative Konfigurationen.
Fehlen in der Eingabe Stereoangaben, werden sie aus der 3D-Struktur gesetzt;
das Ergebnis gilt dann als relative Konfiguration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from mechai.state import UID_PROP, MechState, permutation_sign, read_parity

#: Steilheit der Seitenwahl: Anteil ∝ exp(-K * Abschirmung). Kalibriert an der
#: LiAlH4-Reduktion von Campher (OC-Praktikum P8: 89 % Isoborneol).
FACE_K = 6.0
#: Atome weiter weg als das zaehlen nicht zur Abschirmung (Angstrom)
SHIELD_RADIUS = 4.5
#: Stereo-Varianten mit weniger Anteil werden verworfen
MIN_SHARE = 0.02

Stereo = Dict[int, Tuple[int, Tuple[int, ...]]]


@dataclass
class StereoOutcome:
    share: float
    #: Stereo-Angaben je Zustandsindex des Pfads (nur Schrittgrenzen und Ende)
    per_state: Dict[int, Stereo] = field(default_factory=dict)
    double_bonds: Dict[int, Dict[Tuple[int, int], Tuple[int, int, str]]] = field(default_factory=dict)
    racemic_choices: int = 0
    relative: bool = False


# --------------------------------------------------------------- Hilfen

def _sp3_center(state: MechState, uid: int) -> bool:
    nbrs = state.neighbors(uid)
    return (len(nbrs) == 4 and state.symbols[uid] in ("C", "Si", "N", "P", "S")
            and all(state.order(uid, n) == 1 for n in nbrs)
            and (state.symbols[uid] != "N" or state.charges[uid] == 1))


def _distinct_neighbors(state: MechState, uid: int, frag: Set[int]) -> bool:
    """Vier verschiedene Substituenten? (kanonische Raenge ohne Stereo)"""
    sub = state.subset(frag)
    sub.stereo = {}
    mol = sub.to_mol(keep=None)
    uid_idx = {a.GetIntProp(UID_PROP): a.GetIdx() for a in mol.GetAtoms()}
    with rdBase.BlockLogs():
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    nb = [ranks[uid_idx[n]] for n in state.neighbors(uid)]
    return len(set(nb)) == 4


def _fragment_of(state: MechState, uid: int) -> Set[int]:
    for frag in state.fragments():
        if uid in frag:
            return frag
    return {uid}


def _embed(mol: Chem.Mol, n_conf: int = 3) -> List[int]:
    with rdBase.BlockLogs():
        params = AllChem.ETKDGv3()
        params.randomSeed = 0xC0FFEE
        ids = list(AllChem.EmbedMultipleConfs(mol, n_conf, params))
        if not ids:
            params.useRandomCoords = True
            ids = list(AllChem.EmbedMultipleConfs(mol, n_conf, params))
    return ids


def _mol_3d(state: MechState, frag: Set[int]) -> Tuple[Optional[Chem.Mol], Dict[int, int], List[int]]:
    mol = state.subset(frag).to_mol(keep=None)
    with rdBase.BlockLogs():
        mol.UpdatePropertyCache(strict=False)
        Chem.AssignStereochemistry(mol, cleanIt=False, force=True)
    ids = _embed(mol)
    uid_idx = {a.GetIntProp(UID_PROP): a.GetIdx() for a in mol.GetAtoms()}
    return (mol if ids else None), uid_idx, ids


# --------------------------------------------------------------- Startzustand

def rigid_centers(state: MechState) -> Tuple[Stereo, bool]:
    """Setzt fehlende Konfigurationen verbrueckter Bicyclen aus der 3D-Struktur."""
    out: Stereo = {}
    for frag in state.fragments():
        if len(frag) < 6:
            continue
        mol = state.subset(frag).to_mol(keep=None)
        with rdBase.BlockLogs():
            Chem.FastFindRings(mol)
        ri = mol.GetRingInfo()
        rings = [set(r) for r in ri.AtomRings()]
        bridged = set()
        for i in range(len(rings)):
            for j in range(i + 1, len(rings)):
                shared = rings[i] & rings[j]
                if len(shared) >= 3:
                    bridged |= {a for a in shared
                                if mol.GetAtomWithIdx(a).GetDegree() >= 3}
        candidates = [a for a in bridged
                      if mol.GetAtomWithIdx(a).GetIntProp(UID_PROP) not in state.stereo
                      and mol.GetAtomWithIdx(a).GetDegree() == 4]
        if not candidates:
            continue
        ids = _embed(mol, 1)
        if not ids:
            continue
        with rdBase.BlockLogs():
            Chem.AssignStereochemistryFrom3D(mol, confId=ids[0])
        uid_of = {a.GetIdx(): a.GetIntProp(UID_PROP) for a in mol.GetAtoms()}
        for a in candidates:
            parity = read_parity(mol.GetAtomWithIdx(a), uid_of)
            if parity is not None:
                uid = uid_of[a]
                out[uid] = (parity, tuple(sorted(state.neighbors(uid))))
    return out, bool(out)


# --------------------------------------------------------------- Seitenwahl

def face_options(state: MechState, center: int, newcomer: int) -> List[Tuple[float, int]]:
    """Fuer einen Angriff von ``newcomer`` am trigonalen ``center``: Liste
    (Anteil, Haendigkeit des neuen Zentrums), eine je Seite."""
    frag = _fragment_of(state, center)
    mol, uid_idx, conf_ids = _mol_3d(state, frag)
    if mol is None:
        return [(0.5, 1), (0.5, -1)]
    c_idx = uid_idx[center]
    nbr_idx = [uid_idx[n] for n in state.neighbors(center)]
    if len(nbr_idx) != 3:
        return [(0.5, 1), (0.5, -1)]

    scores = {1: 0.0, -1: 0.0}
    parity_of_side: Dict[int, int] = {}
    for cid in conf_ids:
        conf = mol.GetConformer(cid)
        pos = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                         conf.GetAtomPosition(i).z] for i in range(mol.GetNumAtoms())])
        c = pos[c_idx]
        normal = np.cross(pos[nbr_idx[0]] - c, pos[nbr_idx[1]] - c)
        normal /= (np.linalg.norm(normal) or 1.0)
        skip = {c_idx, *nbr_idx}
        for side in (1, -1):
            f = side * normal
            total = 0.0
            for j in range(mol.GetNumAtoms()):
                if j in skip:
                    continue
                v = pos[j] - c
                d = float(np.linalg.norm(v))
                if d < 1e-6 or d > SHIELD_RADIUS:
                    continue
                cos = float(v @ f) / d
                if cos <= 0.2:
                    continue
                weight = 1.0 if mol.GetAtomWithIdx(j).GetAtomicNum() > 1 else 0.45
                total += weight * cos * cos / (d * d) * 4.0
            scores[side] += total / len(conf_ids)
            if side not in parity_of_side:
                parity_of_side[side] = _parity_for_side(mol, cid, c_idx, c + 1.6 * f,
                                                        newcomer, state)
    if None in parity_of_side.values() or parity_of_side[1] == parity_of_side[-1]:
        return [(0.5, 1), (0.5, -1)]
    lo = min(scores.values())
    weights = {s: math.exp(-FACE_K * (scores[s] - lo)) for s in scores}
    norm = sum(weights.values())
    return [(weights[s] / norm, parity_of_side[s]) for s in (1, -1)]


def _parity_for_side(mol: Chem.Mol, conf_id: int, c_idx: int, where: np.ndarray,
                     newcomer: int, state: MechState) -> Optional[int]:
    """Setzt ein Platzhalteratom an die Angriffsposition und liest die
    entstehende Konfiguration aus der 3D-Struktur."""
    rw = Chem.RWMol(Chem.Mol(mol, confId=conf_id))
    probe = Chem.Atom(9)
    probe.SetIntProp(UID_PROP, newcomer)
    p_idx = rw.AddAtom(probe)
    rw.AddBond(c_idx, p_idx, Chem.BondType.SINGLE)
    conf = rw.GetConformer()
    conf.SetAtomPosition(p_idx, Point3D(*map(float, where)))
    probe_mol = rw.GetMol()
    with rdBase.BlockLogs():
        probe_mol.UpdatePropertyCache(strict=False)
        for atom in probe_mol.GetAtoms():
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        Chem.AssignStereochemistryFrom3D(probe_mol, confId=conf.GetId())
    centre = probe_mol.GetAtomWithIdx(c_idx)
    if centre.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
        # RDKit haelt das Zentrum fuer nicht stereogen -> Tag direkt aus dem Volumen
        _tag_from_volume(probe_mol, conf.GetId(), c_idx)
    uid_of = {a.GetIdx(): a.GetIntProp(UID_PROP) for a in probe_mol.GetAtoms()}
    return read_parity(probe_mol.GetAtomWithIdx(c_idx), uid_of)


def _tag_from_volume(mol: Chem.Mol, conf_id: int, idx: int) -> None:
    conf = mol.GetConformer(conf_id)
    atom = mol.GetAtomWithIdx(idx)
    nbrs = [b.GetOtherAtomIdx(idx) for b in atom.GetBonds()]
    if len(nbrs) != 4:
        return
    p = [np.array(list(conf.GetAtomPosition(i))) for i in [idx] + nbrs]
    vol = np.dot(p[1] - p[4], np.cross(p[2] - p[4], p[3] - p[4]))
    atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW if vol > 0
                      else Chem.ChiralType.CHI_TETRAHEDRAL_CW)


# --------------------------------------------------------------- Doppelbindungen

def _branch_size(state: MechState, start: int, exclude: int) -> int:
    seen, stack = {exclude, start}, [start]
    size = 0
    while stack:
        u = stack.pop()
        if state.symbols[u] != "H":
            size += 1
        for v in state.neighbors(u):
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return size


def _new_double_bonds(before: MechState, after: MechState) -> Dict[Tuple[int, int], Tuple[int, int, str]]:
    out = {}
    ring_atoms = None
    for (a, b), order in after.bonds.items():
        if order != 2 or before.bonds.get((a, b), 0) == 2:
            continue
        if after.symbols[a] != "C" or after.symbols[b] != "C":
            continue
        sa = [n for n in after.neighbors(a) if n != b]
        sb = [n for n in after.neighbors(b) if n != a]
        if len(sa) != 2 or len(sb) != 2:
            continue
        size_a = [_branch_size(after, n, a) for n in sa]
        size_b = [_branch_size(after, n, b) for n in sb]
        if size_a[0] == size_a[1] or size_b[0] == size_b[1]:
            continue                       # zwei gleiche Substituenten: kein E/Z
        if ring_atoms is None:
            ring_atoms = _ring_bond_set(after)
        if (a, b) in ring_atoms:
            continue
        ra = sa[int(size_a[1] > size_a[0])]
        rb = sb[int(size_b[1] > size_b[0])]
        out[(a, b)] = (ra, rb, "trans")
    return out


def _ring_bond_set(state: MechState) -> Set[Tuple[int, int]]:
    from mechai.features import _ring_atoms_and_bonds
    uids = state.uids
    pos = {u: i for i, u in enumerate(uids)}
    adj = [[] for _ in uids]
    for a, b in state.bonds:
        adj[pos[a]].append(pos[b])
        adj[pos[b]].append(pos[a])
    _, rb = _ring_atoms_and_bonds(len(uids), adj)
    return {tuple(sorted((uids[i], uids[j]))) for i, j in rb}


# --------------------------------------------------------------- Pfad

def assign(path, steps: Sequence[Tuple[int, int]], max_outcomes: int = 4) -> List[StereoOutcome]:
    """Stereochemie entlang eines Pfads. Liefert die Stereo-Varianten mit Anteil."""
    start = path.states[0]
    base = dict(start.stereo)
    added, relative = rigid_centers(start)
    base.update(added)
    outcomes = [StereoOutcome(1.0, {0: base}, {0: {}}, 0, relative)]

    for i, j in steps:
        before, after = path.states[i], path.states[j]
        new_outcomes: List[StereoOutcome] = []
        for out in outcomes:
            current = out.per_state[i]
            b = before.copy()
            b.stereo = current
            kept: Stereo = {}
            choices: List[Tuple[int, List[Tuple[float, int]], bool]] = []
            for uid in after.uids:
                if not _sp3_center(after, uid):
                    continue
                nb_a = tuple(sorted(after.neighbors(uid)))
                nb_b = tuple(sorted(before.neighbors(uid)))
                frag_a = _fragment_of(after, uid)
                if uid in current and current[uid][1] == nb_b:
                    parity = current[uid][0]
                    if nb_b == nb_a:
                        kept[uid] = (parity, nb_a)
                    elif len(nb_b) == 4 and len(set(nb_b) & set(nb_a)) == 3:
                        # SN2: Rueckseitenangriff -> Inversion
                        x = (set(nb_b) - set(nb_a)).pop()
                        y = (set(nb_a) - set(nb_b)).pop()
                        order = [y if n == x else n for n in nb_b]
                        kept[uid] = (-parity * permutation_sign(order), nb_a)
                    continue
                if len(nb_b) == 3 and set(nb_b) < set(nb_a) \
                        and _distinct_neighbors(after, uid, frag_a):
                    y = (set(nb_a) - set(nb_b)).pop()
                    frag_b = _fragment_of(before, uid)
                    chiral_env = any(u in frag_b for u in current)
                    if chiral_env:
                        options = face_options(b, uid, y)
                    else:
                        options = [(0.5, 1), (0.5, -1)]
                    choices.append((uid, options, not chiral_env))

            variants = [(out.share, kept, out.racemic_choices)]
            for uid, options, racemic in choices:
                nb_a = tuple(sorted(after.neighbors(uid)))
                expanded = []
                for share, st, rac in variants:
                    for p, parity in options:
                        if share * p < MIN_SHARE:
                            continue
                        st2 = dict(st)
                        st2[uid] = (parity, nb_a)
                        expanded.append((share * p, st2, rac + int(racemic)))
                variants = expanded or variants
            dbl = _new_double_bonds(before, after)
            for share, st, rac in variants:
                per_state = dict(out.per_state)
                per_state[j] = st
                dbs = dict(out.double_bonds)
                prev = dict(dbs.get(i, {}))
                prev = {k: v for k, v in prev.items() if after.bonds.get(k) == 2}
                prev.update(dbl)
                dbs[j] = prev
                new_outcomes.append(StereoOutcome(share, per_state, dbs, rac, out.relative))
        new_outcomes.sort(key=lambda o: -o.share)
        outcomes = new_outcomes[:max_outcomes]
        total = sum(o.share for o in outcomes) or 1.0
        for o in outcomes:
            o.share /= total
    return outcomes


def apply_to(state: MechState, outcome: StereoOutcome, index: int) -> MechState:
    """Zustand mit den Stereo-Angaben einer Variante (fuer Zeichnung/SMILES)."""
    out = state.copy()
    keys = [k for k in outcome.per_state if k <= index]
    if keys:
        out.stereo = dict(outcome.per_state[max(keys)])
    dkeys = [k for k in outcome.double_bonds if k <= index]
    out.double_bond_stereo = dict(outcome.double_bonds[max(dkeys)]) if dkeys else {}
    return out
