"""
Zustand eines Mechanismus und die Elektronenbewegungen, die ihn veraendern.

Ein Zustand ist ein Graph aller beteiligten Atome (Wasserstoff explizit,
aromatische Systeme kekulisiert) mit Bindungsordnungen und Formalladungen.
Jedes Atom traegt eine bleibende ``uid``, damit Pfeile und Zeichnung ueber
mehrere Schritte dasselbe Atom meinen.

Ein Pfeil (``Move``) hat genau zwei Formen:

- **Elektronenpaar -> Atom** (``source_atom=s, target=c``): das freie Paar von
  ``s`` bildet eine Bindung zu ``c`` (oder erhoeht eine bestehende um eins).
  Ladung: ``s`` +1, ``c`` -1.
- **Bindung -> Atom** (``source_bond=(a, b), target=c``): die Elektronen der
  Bindung a-b wandern zu ``b`` hin. Ist ``c == b``, bricht die Bindung und
  ``b`` behaelt das Paar (heterolytische Spaltung). Sonst entsteht eine
  Bindung b-c. Ladung: ``a`` +1, ``c`` -1.

Mehr braucht polares "arrow pushing" nicht; beide Formen decken auch die
Notation des mech-USPTO-31k-Datensatzes vollstaendig ab.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from rdkit import Chem, rdBase

UID_PROP = "mech_uid"   # identisch mit core.electron_flow.UID_PROP

BondKey = Tuple[int, int]

_BOND_TYPES = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
               3: Chem.BondType.TRIPLE}

#: Erlaubte Bindungsvalenzen (Summe der Bindungsordnungen) je Element und Ladung.
#: Elemente, die hier fehlen (Uebergangsmetalle u.a.), werden nicht geprueft.
_VALENCE: Dict[str, Dict[int, Set[int]]] = {
    "H": {0: {1}, 1: {0}, -1: {0}},
    "B": {0: {3}, -1: {4}},
    "C": {0: {4}, 1: {3}, -1: {3}},
    "N": {0: {3}, 1: {4}, -1: {2}},
    "O": {0: {2}, 1: {3}, -1: {1}},
    "F": {0: {1}, -1: {0}},
    "Si": {0: {4}},
    "P": {0: {3, 5}, 1: {4}, -1: {2}},
    "S": {0: {2, 4, 6}, 1: {3, 5}, -1: {1}},
    "Cl": {0: {1, 3, 5, 7}, 1: {2}, -1: {0}},
    "Br": {0: {1, 3, 5}, 1: {2}, -1: {0}},
    "I": {0: {1, 3, 5}, 1: {2}, -1: {0}},
    "Li": {0: {1}, 1: {0}},
    "Na": {0: {1}, 1: {0}},
    "K": {0: {1}, 1: {0}},
    "Cs": {0: {1}, 1: {0}},
    "Mg": {0: {2}, 1: {1}, 2: {0}},
    "Al": {0: {3}, -1: {4}},
    "Zn": {0: {2}, 1: {1}, 2: {0}},
}


class MoveError(ValueError):
    """Ein Pfeil ist auf diesem Zustand nicht ausfuehrbar."""


def bond_key(a: int, b: int) -> BondKey:
    return (a, b) if a < b else (b, a)


@dataclass(frozen=True)
class Move:
    """Ein Elektronenpfeil. Genau eines von ``source_atom``/``source_bond``."""
    target: int
    source_atom: Optional[int] = None
    source_bond: Optional[Tuple[int, int]] = None   # gerichtet: (a, b), Elektronen wandern zu b

    @property
    def is_bond_source(self) -> bool:
        return self.source_bond is not None

    def describe(self) -> str:
        if self.source_bond is None:
            return f"{self.source_atom} -> {self.target}"
        a, b = self.source_bond
        return f"[{a}-{b}] -> {self.target}"


@dataclass
class MechState:
    symbols: Dict[int, str]
    charges: Dict[int, int]
    bonds: Dict[BondKey, int]
    #: Atom-Mapping-Nummern aus einem Datensatz (nur fuer Auswertung)
    mapno: Dict[int, int] = field(default_factory=dict)

    # ------------------------------------------------------------ Aufbau

    def copy(self) -> "MechState":
        return MechState(dict(self.symbols), dict(self.charges), dict(self.bonds),
                         self.mapno)

    @classmethod
    def from_mol(cls, mol: Chem.Mol, start_uid: int = 0,
                 uid_of: Optional[Dict[int, int]] = None) -> "MechState":
        """Baut einen Zustand aus einem RDKit-Molekuel (wird H-explizit und
        kekulisiert). ``uid_of`` kann Atomindizes feste uids vorgeben."""
        work = Chem.AddHs(mol)
        Chem.Kekulize(work, clearAromaticFlags=True)
        symbols, charges, bonds, mapno = {}, {}, {}, {}
        index_uid: Dict[int, int] = {}
        next_uid = start_uid
        for atom in work.GetAtoms():
            if uid_of is not None and atom.GetIdx() in uid_of:
                uid = uid_of[atom.GetIdx()]
            else:
                uid = next_uid
                next_uid += 1
            index_uid[atom.GetIdx()] = uid
            symbols[uid] = atom.GetSymbol()
            charges[uid] = atom.GetFormalCharge()
            if atom.GetAtomMapNum():
                mapno[uid] = atom.GetAtomMapNum()
        for bond in work.GetBonds():
            order = int(round(bond.GetBondTypeAsDouble()))
            if order not in _BOND_TYPES:
                raise MoveError(f"Bindungstyp nicht unterstuetzt: {bond.GetBondType()}")
            bonds[bond_key(index_uid[bond.GetBeginAtomIdx()],
                           index_uid[bond.GetEndAtomIdx()])] = order
        return cls(symbols, charges, bonds, mapno)

    @classmethod
    def from_smiles(cls, *smiles: str) -> "MechState":
        """Zustand aus einem oder mehreren SMILES (durch '.' oder Argumente)."""
        joined = ".".join(s.strip() for s in smiles if s and s.strip())
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(joined)
        if mol is None:
            raise MoveError(f"SMILES nicht lesbar: {joined}")
        return cls.from_mol(mol)

    # ------------------------------------------------------------ Abfragen

    @property
    def uids(self) -> List[int]:
        return sorted(self.symbols)

    def neighbors(self, uid: int) -> List[int]:
        return [b if a == uid else a for (a, b) in self.bonds if uid in (a, b)]

    def adjacency(self) -> Dict[int, List[int]]:
        adj: Dict[int, List[int]] = {u: [] for u in self.symbols}
        for a, b in self.bonds:
            adj[a].append(b)
            adj[b].append(a)
        return adj

    def order(self, a: int, b: int) -> int:
        return self.bonds.get(bond_key(a, b), 0)

    def valence(self, uid: int) -> int:
        return sum(o for (a, b), o in self.bonds.items() if uid in (a, b))

    def valences(self) -> Dict[int, int]:
        out = {u: 0 for u in self.symbols}
        for (a, b), o in self.bonds.items():
            out[a] += o
            out[b] += o
        return out

    def atom_ok(self, uid: int, valence: Optional[int] = None) -> bool:
        table = _VALENCE.get(self.symbols[uid])
        if table is None:
            return True
        allowed = table.get(self.charges[uid])
        if allowed is None:
            return False
        return (self.valence(uid) if valence is None else valence) in allowed

    def is_closed_shell(self) -> bool:
        """True, wenn jedes Atom eine erlaubte Valenz fuer seine Ladung hat --
        ein Zustand, den man als Zwischenstufe zeichnen wuerde."""
        vals = self.valences()
        return all(self.atom_ok(u, vals[u]) for u in self.symbols)

    def bad_atoms(self) -> List[int]:
        vals = self.valences()
        return [u for u in self.symbols if not self.atom_ok(u, vals[u])]

    def total_charge(self) -> int:
        return sum(self.charges.values())

    # ------------------------------------------------------------ Pfeile

    def apply(self, move: Move) -> "MechState":
        """Fuehrt einen Pfeil aus und liefert den neuen Zustand."""
        new = self.copy()
        c = move.target
        if c not in new.symbols:
            raise MoveError(f"Zielatom {c} existiert nicht")
        if move.source_bond is None:
            s = move.source_atom
            if s is None or s not in new.symbols or s == c:
                raise MoveError(f"Ungueltige Quelle {s}")
            key = bond_key(s, c)
            new.bonds[key] = new.bonds.get(key, 0) + 1
            if new.bonds[key] > 3:
                raise MoveError("Bindungsordnung > 3")
            new.charges[s] += 1
            new.charges[c] -= 1
            return new

        a, b = move.source_bond
        key = bond_key(a, b)
        if key not in new.bonds:
            raise MoveError(f"Bindung {a}-{b} existiert nicht")
        new.bonds[key] -= 1
        if new.bonds[key] == 0:
            del new.bonds[key]
        if c == a:
            raise MoveError("Bindungselektronen koennen nicht zum Ursprungsatom wandern")
        if c != b:
            nk = bond_key(b, c)
            new.bonds[nk] = new.bonds.get(nk, 0) + 1
            if new.bonds[nk] > 3:
                raise MoveError("Bindungsordnung > 3")
        new.charges[a] += 1
        new.charges[c] -= 1
        return new

    # ------------------------------------------------------------ RDKit

    def to_mol(self, keep: Optional[Iterable[int]] = None,
               sanitize: bool = True) -> Chem.Mol:
        """RDKit-Molekuel des Zustands. Mit ``keep`` werden alle anderen H-Atome
        an Kohlenstoff/Heteroatomen als implizite H zusammengefasst -- so wird
        gezeichnet: nur reagierende H stehen explizit da."""
        keep_set = set(keep) if keep is not None else None
        drop: Set[int] = set()
        if keep_set is not None:
            for uid, sym in self.symbols.items():
                if sym != "H" or uid in keep_set:
                    continue
                nbrs = self.neighbors(uid)
                if len(nbrs) == 1 and self.symbols[nbrs[0]] != "H" \
                        and self.order(uid, nbrs[0]) == 1 and self.charges[uid] == 0:
                    drop.add(uid)

        rw = Chem.RWMol()
        index: Dict[int, int] = {}
        hcount: Dict[int, int] = {}
        for uid in self.uids:
            if uid in drop:
                parent = self.neighbors(uid)[0]
                hcount[parent] = hcount.get(parent, 0) + 1
        for uid in self.uids:
            if uid in drop:
                continue
            atom = Chem.Atom(self.symbols[uid])
            atom.SetFormalCharge(self.charges[uid])
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(hcount.get(uid, 0))
            atom.SetIntProp(UID_PROP, uid)
            if uid in self.mapno:
                atom.SetIntProp("mapno", self.mapno[uid])
            index[uid] = rw.AddAtom(atom)
        for (a, b), order in self.bonds.items():
            if a in drop or b in drop:
                continue
            rw.AddBond(index[a], index[b], _BOND_TYPES[order])
        mol = rw.GetMol()
        if sanitize:
            with rdBase.BlockLogs():
                try:
                    Chem.SanitizeMol(mol)
                except Exception:
                    mol.UpdatePropertyCache(strict=False)
                    Chem.FastFindRings(mol)
        return mol

    def species(self, keep: Optional[Iterable[int]] = ()) -> List[Chem.Mol]:
        """Einzelne Molekuele des Zustands (fuer die Zeichnung)."""
        mol = self.to_mol(keep=keep)
        with rdBase.BlockLogs():
            return list(Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False))

    def smiles(self) -> str:
        """Kanonisches SMILES ohne Mapping (H implizit)."""
        mol = self.to_mol(keep=())
        with rdBase.BlockLogs():
            try:
                return Chem.MolToSmiles(Chem.RemoveHs(mol))
            except Exception:
                return Chem.MolToSmiles(mol)

    def fragments(self) -> List[Set[int]]:
        """Zusammenhaengende Komponenten als uid-Mengen."""
        adj = self.adjacency()
        seen: Set[int] = set()
        out: List[Set[int]] = []
        for start in self.uids:
            if start in seen:
                continue
            comp = {start}
            stack = [start]
            while stack:
                u = stack.pop()
                for v in adj[u]:
                    if v not in comp:
                        comp.add(v)
                        stack.append(v)
            seen |= comp
            out.append(comp)
        return out

    def subset(self, uids: Set[int]) -> "MechState":
        return MechState({u: self.symbols[u] for u in uids},
                         {u: self.charges[u] for u in uids},
                         {k: o for k, o in self.bonds.items() if k[0] in uids and k[1] in uids},
                         {u: m for u, m in self.mapno.items() if u in uids})

    def subset_smiles(self, uids: Set[int]) -> str:
        return self.subset(uids).smiles()


def canonical_smiles(smiles: str, neutral: bool = False) -> Optional[str]:
    """Kanonisches SMILES ohne Mapping und Stereochemie, Fragmente sortiert.

    ``neutral=True`` gleicht den Protonierungszustand aus (Ammonium -> Amin,
    Phenolat -> Phenol). So wird ein Produkt erkannt, auch wenn ein Mechanismus
    vor der abschliessenden Saeure-Base-Aufarbeitung endet."""
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        Chem.RemoveStereochemistry(mol)
        if neutral:
            try:
                mol = _uncharger().uncharge(mol)
                # Uncharger laesst kationische Onium-Ionen mit H stehen
                for atom in mol.GetAtoms():
                    if atom.GetFormalCharge() > 0 and atom.GetTotalNumHs() > 0 \
                            and atom.GetSymbol() in ("N", "O", "S", "P"):
                        atom.SetNumExplicitHs(atom.GetTotalNumHs() - atom.GetFormalCharge())
                        atom.SetFormalCharge(0)
                        atom.SetNoImplicit(True)
                Chem.SanitizeMol(mol)
            except Exception:
                return None
        parts = sorted(Chem.MolToSmiles(mol).split("."))
    return ".".join(parts)


_UNCHARGER = None


def _uncharger():
    global _UNCHARGER
    if _UNCHARGER is None:
        from rdkit.Chem.MolStandardize import rdMolStandardize
        _UNCHARGER = rdMolStandardize.Uncharger()
    return _UNCHARGER
