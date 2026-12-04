"""Bond-graph and geometric topology for the all-atom refactor.

``Topology`` is the read-only query layer shared by every group detector and by
the ordinary (atom-level) site stage.  It owns:

* the bond adjacency graph and a few graph helpers (heavy neighbours, explicit
  hydrogens, topological distance);
* SSSR rings with aromaticity / planarity / fused-small flags, plus merged rings
  for fused aromatic systems;
* metal ions and geometry-only metal coordination;
* physicochemical atom predicates that need topology (amide nitrogen, acceptor
  capacity, hydrophobicity, halogen partners).

No chemical role is stored here; roles belong to groups and sites.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from openbabel import pybel

from fplip.basic import config

ResKey = Tuple[str, str, int]


@dataclass
class Ring:
    """One ring (SSSR member or merged fused ring)."""
    id: int
    atoms: Tuple[int, ...]
    center: np.ndarray
    normal: np.ndarray
    aromatic: bool
    planar: bool
    size: int
    is_fused_small: bool = False
    is_fused: bool = False
    sub_rings: Tuple[int, ...] = ()


class Topology:
    """Read-only topology view over an ``AtomContainer``."""

    def __init__(self, atom_container):
        self.container = atom_container
        self.atoms = list(atom_container)
        self.heavy_atoms = [a for a in self.atoms if not a.is_hydrogen]

        self.neighbors: Dict[int, Set[int]] = {}
        self._topol_dist_cache: Dict[Tuple[int, int, int], Optional[int]] = {}
        self._build_bond_adjacency()

        self.residue_atom_counts = Counter(
            (a.resname, a.chain, a.resnum) for a in self.atoms)
        self.metals: Set[int] = {a.idx for a in self.atoms if self.is_metal_ion(a.idx)}
        # Atoms carrying a formal charge; used by single-atom role detection.
        self.charged_atom_idxs: Set[int] = {a.idx for a in self.atoms
                                            if a.formal_charge != 0}
        self.rings: List[Ring] = []
        self.sssr_rings: List[Ring] = []
        self.ring_system: Dict[int, int] = {}
        self.ring_atoms: Set[int] = set()
        self._build_rings()

    # ------------------------------------------------------------------ graph
    def _build_bond_adjacency(self):
        obmol = None
        for atom in self.atoms:
            if atom.obatom is not None:
                obmol = atom.obatom.GetParent()
                break
        if obmol is None:
            return
        for bond in pybel.ob.OBMolBondIter(obmol):
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            self.neighbors.setdefault(i, set()).add(j)
            self.neighbors.setdefault(j, set()).add(i)

    def atom(self, idx: int):
        return self.container[idx]

    def z(self, idx: int) -> int:
        return self.container[idx].atomic_num

    def coords(self, idx: int) -> np.ndarray:
        return self.container[idx].coords

    def formal_charge(self, idx: int) -> int:
        return self.container[idx].formal_charge

    def residue_key(self, idx: int) -> ResKey:
        atom = self.container[idx]
        return (atom.resname, atom.chain, atom.resnum)

    def neighbor_indices(self, idx: int) -> Set[int]:
        return self.neighbors.get(idx, set())

    def heavy_neighbors(self, idx: int, exclude_metals: bool = False) -> List[int]:
        """Heavy (non-hydrogen) neighbours.

        ``exclude_metals`` drops metal ions.  Metal-ligand contacts are bonds in
        the OpenBabel graph (CONECT records / distance perception), but they are
        coordination bonds, so chemistry rules that ask "is this atom terminal"
        must ignore them.
        """
        return sorted(n for n in self.neighbor_indices(idx)
                      if self.z(n) != 1 and not (exclude_metals and n in self.metals))

    def explicit_h(self, idx: int) -> List[int]:
        return sorted(n for n in self.neighbor_indices(idx) if self.z(n) == 1)

    def first_heavy_neighbor(self, idx: int) -> int:
        heavy = self.heavy_neighbors(idx)
        return heavy[0] if heavy else -1

    def bond_order(self, i: int, j: int) -> int:
        a, b = self.container[i], self.container[j]
        if a.obatom is None or b.obatom is None:
            return 1
        bond = a.obatom.GetBond(b.obatom)
        return int(bond.GetBondOrder()) if bond is not None else 1

    def topological_distance(self, idx_a: int, idx_b: int,
                             max_dist: int = 4) -> Optional[int]:
        """Shortest bond-graph distance, or None when greater than ``max_dist``."""
        if idx_a == idx_b:
            return 0
        key = (min(idx_a, idx_b), max(idx_a, idx_b), max_dist)
        if key in self._topol_dist_cache:
            return self._topol_dist_cache[key]

        dist = None
        visited = {key[0]}
        frontier = {key[0]}
        for depth in range(1, max_dist + 1):
            nxt = set()
            for atom_idx in frontier:
                nxt |= self.neighbor_indices(atom_idx)
            if key[1] in nxt:
                dist = depth
                break
            nxt -= visited
            visited |= nxt
            frontier = nxt
            if not frontier:
                break
        self._topol_dist_cache[key] = dist
        return dist

    # --------------------------------------------------------------- metals
    def is_metal_ion(self, idx: int) -> bool:
        """True for a single-atom residue whose element is a metal.

        Element+single-atom is robust to residue-name aliases (CA, CAL, CA2,
        ZN1, ...) and excludes protein C-alpha atoms and multi-atom metal
        complexes.
        """
        atom = self.container[idx]
        if atom.atomic_num not in config.METAL_ELEMENT_NUMS:
            return False
        key = (atom.resname, atom.chain, atom.resnum)
        return self.residue_atom_counts.get(key, 0) == 1

    @staticmethod
    def metal_cutoff(atomic_num: int) -> float:
        return config.METAL_DIST_THRESHOLDS_BY_Z.get(atomic_num, config.METAL_DIST_MAX)

    def metal_coordinated(self, idx: int) -> bool:
        """True when the atom lies within coordination distance of any metal."""
        if not self.metals:
            return False
        coords = self.coords(idx)
        for metal_idx in self.metals:
            metal = self.container[metal_idx]
            if np.linalg.norm(coords - metal.coords) <= self.metal_cutoff(metal.atomic_num):
                return True
        return False

    # ----------------------------------------------------------------- rings
    def _build_rings(self):
        obatoms = [a.obatom for a in self.atoms if a.obatom is not None]
        if not obatoms:
            return
        obmol = obatoms[0].GetParent()
        sssr = list(obmol.GetSSSR())
        paths = [list(r._path) for r in sssr]
        paths = [p for p in paths if all(i in self.container.atoms for i in p)]

        rings: List[Ring] = []
        for ri, path in enumerate(paths):
            obring = [obmol.GetAtom(i) for i in path]
            aromatic = bool(obring) and all(o.IsAromatic() for o in obring)
            coords = np.array([self.coords(i) for i in path])
            planar, normal = check_ring_planarity(coords)
            is_fused_small = False
            for rj, other in enumerate(paths):
                if rj == ri or len(other) > 8:
                    continue
                if len(set(path) & set(other)) >= 2:
                    is_fused_small = True
                    break
            rings.append(Ring(
                id=len(rings), atoms=tuple(path), center=np.mean(coords, axis=0),
                normal=normal, aromatic=aromatic, planar=planar,
                size=len(path), is_fused_small=is_fused_small,
            ))
        self.sssr_rings = list(rings)
        self.rings = rings
        self.ring_atoms = {atom_idx for ring in rings for atom_idx in ring.atoms}
        self._build_ring_systems(self.sssr_rings)

        if config.DETECT_FUSED_RINGS:
            self._add_fused_rings()

    def _build_ring_systems(self, sssr_rings: List[Ring]):
        """Merge small rings sharing atoms into rigid ring systems.

        ``self.ring_system`` maps atom index -> system id.  Only small rings
        (3..config.HYDROPH_MAX_RING_SIZE) are considered; atoms outside them
        are absent.  Used to reject hydrophobic contacts within one rigid ring
        system (e.g. two peri atoms of naphthalene).
        """
        small = [r for r in sssr_rings
                 if 3 <= r.size <= config.HYDROPH_MAX_RING_SIZE]
        if not small:
            return

        parents = list(range(len(small)))

        def find(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i

        atom_rings: Dict[int, List[int]] = {}
        for ring_idx, ring in enumerate(small):
            for atom_idx in ring.atoms:
                atom_rings.setdefault(atom_idx, []).append(ring_idx)

        for ring_idxs in atom_rings.values():
            root = find(ring_idxs[0])
            for other in ring_idxs[1:]:
                other_root = find(other)
                if other_root != root:
                    parents[other_root] = root

        self.ring_system = {atom_idx: find(ring_idxs[0])
                            for atom_idx, ring_idxs in atom_rings.items()}

    def _add_fused_rings(self):
        """Append merged rings for fused systems (pi-stacking convenience)."""
        base = [r for r in self.rings if r.aromatic or r.planar]
        n = len(base)
        if n < 2:
            return
        adjacency = [[] for _ in range(n)]
        for i in range(n):
            si = set(base[i].atoms)
            for j in range(i + 1, n):
                if len(si & set(base[j].atoms)) >= 2:
                    adjacency[i].append(j)
                    adjacency[j].append(i)

        visited = [False] * n
        for i in range(n):
            if visited[i] or not adjacency[i]:
                continue
            component = []
            stack = [i]
            while stack:
                k = stack.pop()
                if not visited[k]:
                    visited[k] = True
                    component.append(k)
                    stack.extend(nb for nb in adjacency[k] if not visited[nb])
            if len(component) < 2:
                continue
            atoms: Set[int] = set()
            for k in component:
                atoms.update(base[k].atoms)
            merged_center = np.mean([base[k].center for k in component], axis=0)
            self.rings.append(Ring(
                id=len(self.rings), atoms=tuple(sorted(atoms)),
                center=merged_center, normal=base[component[0]].normal,
                aromatic=all(base[k].aromatic for k in component),
                planar=all(base[k].planar for k in component),
                size=len(atoms), is_fused=True,
                sub_rings=tuple(base[k].id for k in component),
            ))

    def ring_neighbor(self, idx: int, ring_atoms: Tuple[int, ...]) -> int:
        """A heavy ring neighbour of ``idx`` (used as acceptor Y atom)."""
        ring_set = set(ring_atoms)
        for n in self.heavy_neighbors(idx):
            if n in ring_set and n != idx:
                return n
        return -1

def check_ring_planarity(coords: np.ndarray) -> Tuple[bool, np.ndarray]:
    """Return (is_planar, unit normal) for a ring's coordinates."""
    n = len(coords)
    if n < 4:
        if n >= 3:
            v1 = coords[1] - coords[0]
            v2 = coords[2] - coords[0]
            normal = np.cross(v1, v2)
            norm = np.linalg.norm(normal)
            normal = normal / norm if norm > 1e-10 else np.array([0.0, 0.0, 1.0])
        else:
            normal = np.array([0.0, 0.0, 1.0])
        return True, normal

    if n <= 6:
        v1 = coords[1] - coords[0]
        v2 = coords[2] - coords[0]
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        if norm > 1e-10:
            normal = normal / norm
            distances = np.abs(np.dot(coords - coords[0], normal))
            return bool(np.max(distances) < config.AROMATIC_PLANARITY_DISTANCE), normal

    centroid = np.mean(coords, axis=0)
    centered = coords - centroid
    _, _, vh = np.linalg.svd(centered)
    normal = vh[-1]
    distances = np.abs(np.dot(centered, normal))
    return bool(np.max(distances) < config.AROMATIC_PLANARITY_DISTANCE), normal
