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

Radikalmechanismen (Einelektronen- bzw. Fischhaken-Pfeile) kommen mit vier
weiteren Arten (``Move.kind``) hinzu:

- ``set``      Einelektronenuebertragung s -> c. Ladung: ``s`` +1, ``c`` -1.
               Mit ``source_bond=(a, b)`` stammt das Elektron aus der Bindung
               a-b (z.B. Oxidation eines Aromaten): die Bindung wird um eins
               schwaecher, ``a`` +1 (Kation), ``b`` behaelt ein Elektron.
- ``homolysis`` Bindung a-b bricht, jedes Atom behaelt ein Elektron.
- ``combine``  zwei Radikale s und c bilden eine Bindung.
- ``radical_attack`` Radikal s greift Atom b einer Bindung b-c an: s-b
  entsteht, b-c wird um eins schwaecher, ``c`` wird Radikal
  (H-Abstraktion, Addition an C=C).

Radikale werden nicht gespeichert, sondern folgen aus der Elektronenbilanz:
nichtbindende Elektronen = Valenzelektronen - Ladung - Bindungsordnungen;
eine ungerade Zahl bedeutet ein ungepaartes Elektron. Polare Pfeile aendern
diese Paritaet nie, nur die Radikal-Pfeile.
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
    "C": {0: {4, 2}, 1: {3}, -1: {3}},   # 2 = Singulett-Carben (:CCl2)
    "N": {0: {3}, 1: {4}, -1: {2}},
    "O": {0: {2}, 1: {3}, -1: {1}},
    "F": {0: {1}, -1: {0}},
    "Si": {0: {4}},
    "P": {0: {3, 5}, 1: {4}, -1: {2}},
    "S": {0: {2, 4, 6}, 1: {3, 5}, -1: {1}},
    "Cl": {0: {1, 3, 5, 7}, 1: {2}, -1: {0}},
    "Br": {0: {1, 3, 5}, 1: {2}, -1: {0}},
    "I": {0: {1, 3, 5}, 1: {2}, -1: {0}},
    "Li": {0: {0, 1}, 1: {0}},
    "Na": {0: {0, 1}, 1: {0}},
    "K": {0: {0, 1}, 1: {0}},
    "Cs": {0: {0, 1}, 1: {0}},
    "Mg": {0: {0, 2}, 1: {1}, 2: {0}},
    "Al": {0: {3}, -1: {4}},
    "Zn": {0: {0, 2}, 1: {1}, 2: {0}},
}

#: Valenzelektronen (fuer die Elektronenbilanz und Radikale)
OUTER = {"H": 1, "B": 3, "C": 4, "N": 5, "O": 6, "F": 7, "Si": 4, "P": 5, "S": 6,
         "Cl": 7, "Br": 7, "I": 7, "Se": 6, "Li": 1, "Na": 1, "K": 1, "Cs": 1,
         "Mg": 2, "Al": 3, "Zn": 2}

#: Halogene duerfen als Radikalanion einer intakten Bindung auftreten
#: (R-X  + e-  ->  [R-X]•-, Zwischenstufe der Grignard-Bildung)
_RADICAL_ANION_OK = {"F", "Cl", "Br", "I"}

MOVE_KINDS = ("pair", "set", "homolysis", "combine", "radical_attack")


class MoveError(ValueError):
    """Ein Pfeil ist auf diesem Zustand nicht ausfuehrbar."""


def bond_key(a: int, b: int) -> BondKey:
    return (a, b) if a < b else (b, a)


@dataclass(frozen=True)
class Move:
    """Ein Elektronenpfeil (oder ein Satz Fischhaken-Pfeile, siehe Modul-Doku).
    Genau eines von ``source_atom``/``source_bond``."""
    target: int
    source_atom: Optional[int] = None
    source_bond: Optional[Tuple[int, int]] = None   # gerichtet: (a, b), Elektronen wandern zu b
    kind: str = "pair"
    #: nur bei ``radical_attack``: angegriffene Bindung (b, c), b = target
    target_bond: Optional[Tuple[int, int]] = None

    @property
    def is_bond_source(self) -> bool:
        return self.source_bond is not None

    @property
    def is_radical(self) -> bool:
        return self.kind != "pair"

    def describe(self) -> str:
        prefix = "" if self.kind == "pair" else f"{self.kind}: "
        if self.kind == "radical_attack":
            return f"{prefix}{self.source_atom} -> {self.target_bond}"
        if self.source_bond is None:
            return f"{prefix}{self.source_atom} -> {self.target}"
        a, b = self.source_bond
        return f"{prefix}[{a}-{b}] -> {self.target}"


@dataclass
class MechState:
    symbols: Dict[int, str]
    charges: Dict[int, int]
    bonds: Dict[BondKey, int]
    #: Atom-Mapping-Nummern aus einem Datensatz (nur fuer Auswertung)
    mapno: Dict[int, int] = field(default_factory=dict)
    #: Tetraedrische Stereozentren: uid -> (Haendigkeit, Nachbar-uids aufsteigend).
    #: Haendigkeit +1 = gegen den Uhrzeigersinn (RDKit CHI_TETRAHEDRAL_CCW) fuer
    #: die Nachbarn in aufsteigender uid-Reihenfolge. Gilt nur, solange das Atom
    #: genau diese Nachbarn hat -- aendern sie sich, ist die Angabe hinfaellig.
    stereo: Dict[int, Tuple[int, Tuple[int, ...]]] = field(default_factory=dict)
    #: Doppelbindungen mit E/Z: (a, b) -> (Referenz an a, Referenz an b, "trans"|"cis")
    double_bond_stereo: Dict[BondKey, Tuple[int, int, str]] = field(default_factory=dict)

    # ------------------------------------------------------------ Aufbau

    def copy(self) -> "MechState":
        return MechState(dict(self.symbols), dict(self.charges), dict(self.bonds),
                         self.mapno, dict(self.stereo), dict(self.double_bond_stereo))

    def stereo_valid(self, uid: int) -> Optional[int]:
        """Haendigkeit des Zentrums, falls die Angabe zu den aktuellen Nachbarn passt."""
        entry = self.stereo.get(uid)
        if entry is None:
            return None
        parity, nbrs = entry
        return parity if tuple(sorted(self.neighbors(uid))) == nbrs else None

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
        stereo = {}
        for atom in work.GetAtoms():
            parity = read_parity(atom, index_uid)
            if parity is not None:
                uid = index_uid[atom.GetIdx()]
                stereo[uid] = (parity, tuple(sorted(index_uid[n.GetIdx()]
                                                    for n in atom.GetNeighbors())))
        return cls(symbols, charges, bonds, mapno, stereo)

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

    def nonbonding(self, uid: int, valence: Optional[int] = None) -> Optional[int]:
        """Zahl der nichtbindenden Elektronen (None bei unbekanntem Element)."""
        outer = OUTER.get(self.symbols[uid])
        if outer is None:
            return None
        return outer - self.charges[uid] - (self.valence(uid) if valence is None else valence)

    def is_radical(self, uid: int, valence: Optional[int] = None) -> bool:
        n = self.nonbonding(uid, valence)
        return n is not None and n % 2 == 1

    def radicals(self) -> List[int]:
        vals = self.valences()
        return [u for u in self.symbols if self.is_radical(u, vals[u])]

    def atom_ok(self, uid: int, valence: Optional[int] = None) -> bool:
        """Erlaubte Valenz fuer die Ladung -- geschlossenschalig oder als Radikal."""
        symbol = self.symbols[uid]
        table = _VALENCE.get(symbol)
        if table is None:
            return True
        val = self.valence(uid) if valence is None else valence
        charge = self.charges[uid]
        if val in table.get(charge, ()):
            return True
        n = self.nonbonding(uid, val)
        if n is None or n < 0 or n % 2 == 0:
            return False
        # Radikal: mit einer Bindung mehr waere das Atom abgesaettigt (C•, Br•,
        # Mg•+), oder ein Halogen traegt ein ueberzaehliges Elektron ([R-Br]•-)
        if val + 1 in table.get(charge, ()):
            return True
        return symbol in _RADICAL_ANION_OK and val in table.get(charge + 1, ())

    def is_valid(self) -> bool:
        """Jedes Atom hat eine erlaubte Valenz (Radikale eingeschlossen) -- ein
        Zustand, den man als Zwischenstufe zeichnen wuerde."""
        vals = self.valences()
        return all(self.atom_ok(u, vals[u]) for u in self.symbols)

    def is_closed_shell(self) -> bool:
        """Gueltig und ohne ungepaarte Elektronen -- hier darf ein Mechanismus enden."""
        vals = self.valences()
        return all(self.atom_ok(u, vals[u]) and not self.is_radical(u, vals[u])
                   for u in self.symbols)

    def bad_atoms(self) -> List[int]:
        vals = self.valences()
        return [u for u in self.symbols if not self.atom_ok(u, vals[u])]

    def total_charge(self) -> int:
        return sum(self.charges.values())

    # ------------------------------------------------------------ Pfeile

    def apply(self, move: Move) -> "MechState":
        """Fuehrt einen Pfeil aus und liefert den neuen Zustand."""
        if move.kind != "pair":
            return self._apply_radical(move)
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

    def _bond_change(self, a: int, b: int, delta: int) -> None:
        key = bond_key(a, b)
        order = self.bonds.get(key, 0) + delta
        if order < 0:
            raise MoveError(f"Bindung {a}-{b} existiert nicht")
        if order > 3:
            raise MoveError("Bindungsordnung > 3")
        if order == 0:
            self.bonds.pop(key, None)
        else:
            self.bonds[key] = order

    def _needs_electron(self, uid: int) -> None:
        n = self.nonbonding(uid)
        if n is not None and n < 1:
            raise MoveError(f"Atom {uid} hat kein Elektron abzugeben")

    def _apply_radical(self, move: Move) -> "MechState":
        new = self.copy()
        for uid in (move.target, move.source_atom) + tuple(move.source_bond or ()) \
                + tuple(move.target_bond or ()):
            if uid is not None and uid not in new.symbols:
                raise MoveError(f"Atom {uid} existiert nicht")
        if move.kind == "set" and move.source_bond is not None:
            a, b = move.source_bond
            c = move.target
            if c in (a, b):
                raise MoveError("Ungueltiges Ziel")
            new._bond_change(a, b, -1)
            new.charges[a] += 1
            new.charges[c] -= 1
        elif move.kind == "set":
            s, c = move.source_atom, move.target
            if s is None or s == c:
                raise MoveError("Ungueltige Quelle")
            self._needs_electron(s)
            new.charges[s] += 1
            new.charges[c] -= 1
        elif move.kind == "homolysis":
            if move.source_bond is None:
                raise MoveError("Homolyse braucht eine Bindung")
            new._bond_change(*move.source_bond, -1)
        elif move.kind == "combine":
            s, c = move.source_atom, move.target
            if s is None or s == c or not self.is_radical(s) or not self.is_radical(c):
                raise MoveError("Kombination braucht zwei Radikale")
            new._bond_change(s, c, +1)
        elif move.kind == "radical_attack":
            s = move.source_atom
            if s is None or move.target_bond is None or not self.is_radical(s):
                raise MoveError("Radikalangriff braucht ein Radikal und eine Bindung")
            b, c = move.target_bond
            if s in (b, c) or b != move.target:
                raise MoveError("Ungueltiger Radikalangriff")
            new._bond_change(b, c, -1)
            new._bond_change(s, b, +1)
        else:
            raise MoveError(f"Unbekannte Pfeilart {move.kind}")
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
                        and self.order(uid, nbrs[0]) == 1 and self.charges[uid] == 0 \
                        and self.stereo_valid(nbrs[0]) is None:
                    # H an Stereozentren bleibt stehen (wie in ChemDraw)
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
            if self.is_radical(uid):
                atom.SetNumRadicalElectrons(1)
            atom.SetIntProp(UID_PROP, uid)
            if uid in self.mapno:
                atom.SetIntProp("mapno", self.mapno[uid])
            index[uid] = rw.AddAtom(atom)
        for (a, b), order in self.bonds.items():
            if a in drop or b in drop:
                continue
            rw.AddBond(index[a], index[b], _BOND_TYPES[order])
        uid_of_index = {i: u for u, i in index.items()}
        for uid, idx in index.items():
            parity = self.stereo_valid(uid)
            if parity is not None:
                write_parity(rw.GetAtomWithIdx(idx), parity, uid_of_index)
        for (a, b), (ra, rb, kind) in self.double_bond_stereo.items():
            if self.bonds.get((a, b)) != 2 or not all(u in index for u in (a, b, ra, rb)):
                continue
            bond = rw.GetBondBetweenAtoms(index[a], index[b])
            bond.SetStereoAtoms(index[ra], index[rb])
            bond.SetStereo(Chem.BondStereo.STEREOTRANS if kind == "trans"
                           else Chem.BondStereo.STEREOCIS)
        mol = rw.GetMol()
        if sanitize:
            with rdBase.BlockLogs():
                try:
                    Chem.SanitizeMol(mol)
                except Exception:
                    mol.UpdatePropertyCache(strict=False)
                    Chem.FastFindRings(mol)
        # Radikale aus der eigenen Elektronenbilanz -- RDKit vergibt z.B. einem
        # nackten Mg-Atom sonst zwei ungepaarte Elektronen
        for atom in mol.GetAtoms():
            atom.SetNumRadicalElectrons(1 if self.is_radical(atom.GetIntProp(UID_PROP)) else 0)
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
                         {u: m for u, m in self.mapno.items() if u in uids},
                         {u: st for u, st in self.stereo.items() if u in uids},
                         {k: v for k, v in self.double_bond_stereo.items()
                          if k[0] in uids and k[1] in uids})

    def subset_smiles(self, uids: Set[int]) -> str:
        return self.subset(uids).smiles()

    def stereo_smiles(self, uids: Optional[Set[int]] = None) -> str:
        """SMILES mit Stereochemie (Stereozentren mit gueltiger Angabe)."""
        sub = self if uids is None else self.subset(uids)
        mol = sub.to_mol(keep=())
        with rdBase.BlockLogs():
            try:
                mol = Chem.RemoveHs(mol)
                Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
                return Chem.MolToSmiles(mol)
            except Exception:
                return Chem.MolToSmiles(mol)


# ------------------------------------------------------------------ Stereo

def permutation_sign(seq: Sequence[int]) -> int:
    """+1 fuer eine gerade, -1 fuer eine ungerade Permutation (gegen sortiert)."""
    inversions = sum(1 for i in range(len(seq)) for j in range(i + 1, len(seq))
                     if seq[i] > seq[j])
    return -1 if inversions % 2 else 1


def read_parity(atom, uid_of_index: Dict[int, int]) -> Optional[int]:
    """Haendigkeit (relativ zu aufsteigenden Nachbar-uids) aus dem RDKit-Tag."""
    tag = atom.GetChiralTag()
    if tag not in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
        return None
    if atom.GetDegree() != 4:
        return None
    order = [uid_of_index[b.GetOtherAtomIdx(atom.GetIdx())] for b in atom.GetBonds()]
    base = 1 if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW else -1
    return base * permutation_sign(order)


def write_parity(atom, parity: int, uid_of_index: Dict[int, int]) -> None:
    order = [uid_of_index[b.GetOtherAtomIdx(atom.GetIdx())] for b in atom.GetBonds()]
    if len(order) != 4:
        return
    base = parity * permutation_sign(order)
    atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW if base > 0
                      else Chem.ChiralType.CHI_TETRAHEDRAL_CW)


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
