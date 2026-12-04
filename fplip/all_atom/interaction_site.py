"""Typed interaction sites.

Each interaction family gets its own dataclass because downstream detectors
consume one specific branch (H-bond, salt bridge, pi-stacking, ...).  Sharing a
single role-tagged dataclass would force every detector to re-check the role.

A site stores atom indices only (plus derived geometry); it never copies
``AtomInfo`` so that trajectory coordinate updates cannot invalidate it.

``SiteContainer`` additionally owns the derived views consumed by detection:
the per-atom lookup tables (donors, acceptors, charges, ...), the ring views,
and the per-residue re-bucketing.  Keeping them here means the detector reads
one chemistry source instead of re-deriving properties on its own.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Iterator, List, Optional, Set, Tuple

import numpy as np

if TYPE_CHECKING:
    from fplip.all_atom.atom_container import AtomContainer
    from fplip.all_atom.chemical_groups.base import ChemicalGroup
    from fplip.all_atom.residue import Residue
    from fplip.all_atom.topology import Topology


@dataclass
class InteractionSite:
    atoms: Tuple[int, ...]
    group_id: int = -1
    kind: str = ''


@dataclass
class HbondDonorSite(InteractionSite):
    """One D-H arm.  A donor with several hydrogens emits several sites."""
    h_atom: int = -1


@dataclass
class HbondAcceptorSite(InteractionSite):
    capacity: int = 1
    y_atom: int = -1
    hybridization: int = 0


@dataclass
class RingSite(InteractionSite):
    center: Optional[np.ndarray] = None
    normal: Optional[np.ndarray] = None
    aromatic: bool = True


@dataclass
class ChargeSite(InteractionSite):
    charge: int = 0
    center: Optional[np.ndarray] = None


@dataclass
class HydrophobicSite(InteractionSite):
    pass


@dataclass
class HalogenDonorSite(InteractionSite):
    c_atom: int = -1
    halogen: str = ''


@dataclass
class HalogenAcceptorSite(InteractionSite):
    y_atom: int = -1


@dataclass
class MetalSite(InteractionSite):
    pass


@dataclass
class MetalBindingSite(InteractionSite):
    pass


@dataclass
class SiteContainer:
    """Role-bucketed site store; the detector entry point."""

    donors: List[HbondDonorSite] = field(default_factory=list)
    acceptors: List[HbondAcceptorSite] = field(default_factory=list)
    rings: List[RingSite] = field(default_factory=list)
    positive: List[ChargeSite] = field(default_factory=list)
    negative: List[ChargeSite] = field(default_factory=list)
    hydrophobic: List[HydrophobicSite] = field(default_factory=list)
    halogen_donors: List[HalogenDonorSite] = field(default_factory=list)
    halogen_acceptors: List[HalogenAcceptorSite] = field(default_factory=list)
    metals: List[MetalSite] = field(default_factory=list)
    metal_binding: List[MetalBindingSite] = field(default_factory=list)

    def add(self, site: InteractionSite):
        if isinstance(site, HbondDonorSite):
            self.donors.append(site)
        elif isinstance(site, HbondAcceptorSite):
            self.acceptors.append(site)
        elif isinstance(site, RingSite):
            self.rings.append(site)
        elif isinstance(site, ChargeSite):
            (self.positive if site.charge > 0 else self.negative).append(site)
        elif isinstance(site, HydrophobicSite):
            self.hydrophobic.append(site)
        elif isinstance(site, HalogenDonorSite):
            self.halogen_donors.append(site)
        elif isinstance(site, HalogenAcceptorSite):
            self.halogen_acceptors.append(site)
        elif isinstance(site, MetalSite):
            self.metals.append(site)
        elif isinstance(site, MetalBindingSite):
            self.metal_binding.append(site)
        else:
            raise TypeError(f'Unsupported site type: {type(site).__name__}')

    def extend(self, sites):
        for site in sites:
            self.add(site)

    def __iter__(self) -> Iterator[InteractionSite]:
        for bucket in (self.donors, self.acceptors, self.rings, self.positive,
                       self.negative, self.hydrophobic, self.halogen_donors,
                       self.halogen_acceptors, self.metals, self.metal_binding):
            yield from bucket

    def __len__(self) -> int:
        return sum(len(b) for b in (
            self.donors, self.acceptors, self.rings, self.positive, self.negative,
            self.hydrophobic, self.halogen_donors, self.halogen_acceptors,
            self.metals, self.metal_binding))

    # ------------------------------------------------------------- site views
    def build_views(self, topol: 'Topology',
                    chemical_groups: List['ChemicalGroup']) -> 'SiteContainer':
        """Flatten the typed sites into the lookup tables used by detection.

        Called once by ``MoleculeComplex.build_chemistry`` after every site has
        been emitted.  Only atom indices and ring geometry are stored; all
        coordinates are read back through ``AtomContainer``, so a trajectory
        frame cannot invalidate a view.

        The views are plain attribute assignments rather than dataclass fields
        on purpose: reading one before ``build_views`` raises ``AttributeError``
        instead of silently returning an empty mapping.
        """
        self._build_atom_views()
        self._build_ring_views(topol, chemical_groups)
        self.ring_system: Dict[int, int] = topol.ring_system
        return self

    def _build_atom_views(self):
        # One site per D-H arm -> donor atom -> [H atom indices].  Donors
        # without an explicit hydrogen stay registered with an empty list.
        donors_by_atom: Dict[int, List[int]] = {}
        for site in self.donors:
            donor_idx = site.atoms[0]
            donors_by_atom.setdefault(donor_idx, [])
            if site.h_atom >= 0:
                donors_by_atom[donor_idx].append(site.h_atom)
        for h_indices in donors_by_atom.values():
            h_indices.sort()
        self.donors_by_atom = donors_by_atom

        self.acceptor_atoms: Set[int] = {s.atoms[0] for s in self.acceptors}
        self.acceptor_capacity: Dict[int, int] = {
            s.atoms[0]: s.capacity for s in self.acceptors}
        self.acceptor_y_atom: Dict[int, int] = {
            s.atoms[0]: s.y_atom for s in self.acceptors if s.y_atom >= 0}
        self.acceptor_hybridization: Dict[int, int] = {
            s.atoms[0]: s.hybridization for s in self.acceptors}

        self.positive_atoms: Dict[int, str] = {}
        for site in self.positive:
            for idx in site.atoms:
                self.positive_atoms[idx] = site.kind or 'positive'
        self.negative_atoms: Dict[int, str] = {}
        for site in self.negative:
            for idx in site.atoms:
                self.negative_atoms[idx] = site.kind or 'negative'

        self.hydrophobic_atoms: Set[int] = {s.atoms[0] for s in self.hydrophobic}
        self.metal_atoms: Set[int] = {s.atoms[0] for s in self.metals}
        self.metal_binding_atoms: Set[int] = {
            s.atoms[0] for s in self.metal_binding}

        self.halogen_donor_by_atom: Dict[int, str] = {
            s.atoms[0]: s.halogen for s in self.halogen_donors}
        self.halogen_acceptor_atoms: Set[int] = {
            s.atoms[0] for s in self.halogen_acceptors}
        self.halogen_donor_c_atom: Dict[int, int] = {
            s.atoms[0]: s.c_atom for s in self.halogen_donors if s.c_atom >= 0}
        self.halogen_acceptor_y_atom: Dict[int, int] = {
            s.atoms[0]: s.y_atom for s in self.halogen_acceptors if s.y_atom >= 0}

    def _build_ring_views(self, topol: 'Topology',
                          chemical_groups: List['ChemicalGroup']):
        """Ring views needed by pi-stacking, pi-cation and hydrophobic filtering.

        Two sets are kept because they answer different questions:
        ``ring_views`` holds aromatic/planar/fused rings (stacking partners),
        ``sssr_ring_views`` holds every SSSR ring so that intra-ring hydrophobic
        contacts are filtered even in saturated rings.
        """
        imidazole_by_atoms = {}
        for chemical_group in chemical_groups:
            if chemical_group.kind != 'imidazole':
                continue
            state = chemical_group.state
            imidazole_by_atoms[frozenset(chemical_group.ring_atoms)] = (
                chemical_group.charge > 0, list(state.get('n', ())))

        kept_rings = [r for r in topol.rings
                      if r.aromatic or r.planar or r.is_fused]
        ring_id_to_pos = {r.id: pos for pos, r in enumerate(kept_rings)}
        self.ring_views: List[Dict] = []
        for ring in kept_rings:
            imidazole = imidazole_by_atoms.get(frozenset(ring.atoms))
            self.ring_views.append({
                'indices': list(ring.atoms),
                'center': ring.center,
                'normal': ring.normal,
                'is_aromatic': ring.aromatic,
                'planar': ring.planar,
                'size': ring.size,
                'is_imidazolium': bool(imidazole and imidazole[0]),
                'imidazolium_n_indices': imidazole[1] if imidazole else [],
                'is_fused': ring.is_fused,
                'sub_rings': [ring_id_to_pos[s] for s in ring.sub_rings
                              if s in ring_id_to_pos],
            })

        self.sssr_ring_views: List[Dict] = [
            {'indices': list(r.atoms), 'size': r.size}
            for r in topol.sssr_rings
        ]

    # ------------------------------------------------------- per-residue views
    def aggregate_to_residues(self, residues: List['Residue'],
                              atom_container: 'AtomContainer'):
        """Re-bucket the site views by residue.

        ``Residue`` stays the ownership unit; the per-residue lists are rebuilt
        from scratch so repeated calls are idempotent.
        """
        for residue in residues:
            residue.hbond_acceptors = []
            residue.hbond_donors = []
            residue.pos_charged = []
            residue.neg_charged = []
            residue.hydrophobic_atoms = []
            residue.rings = []
            residue.metal_atoms = []
            residue.metal_binding_atoms = []
            residue.halogen_donors = []
            residue.halogen_acceptors = []
            residue.pos_charged_groups = {}
            residue.neg_charged_groups = {}

        for residue in residues:
            for atom in residue.atoms:
                atom_idx = atom.idx

                # H-bond acceptors
                if atom_idx in self.acceptor_atoms:
                    residue.hbond_acceptors.append(atom)

                # H-bond donors
                if atom_idx in self.donors_by_atom:
                    h_atoms = [atom_container[h_idx]
                               for h_idx in self.donors_by_atom[atom_idx]]
                    residue.hbond_donors.append((atom, h_atoms))

                # Charges
                if atom_idx in self.positive_atoms:
                    residue.pos_charged.append(atom)
                if atom_idx in self.negative_atoms:
                    residue.neg_charged.append(atom)

                # Hydrophobic
                if atom_idx in self.hydrophobic_atoms:
                    residue.hydrophobic_atoms.append(atom)

                # Metals
                if atom_idx in self.metal_atoms:
                    residue.metal_atoms.append(atom)
                    residue.is_ion = True

                # Metal binding
                if atom_idx in self.metal_binding_atoms:
                    residue.metal_binding_atoms.append(atom)

                # Halogen
                if atom_idx in self.halogen_donor_by_atom:
                    halogen_type = self.halogen_donor_by_atom[atom_idx]
                    residue.halogen_donors.append((atom, halogen_type))
                if atom_idx in self.halogen_acceptor_atoms:
                    residue.halogen_acceptors.append(atom)

        self._aggregate_rings_to_residues(residues, atom_container)

    def _aggregate_rings_to_residues(self, residues: List['Residue'],
                                     atom_container: 'AtomContainer'):
        """Aggregate rings to residues using each atom's residue back-reference.

        Instead of checking every atom against every ring (O(N_atoms x
        N_rings)), rings are walked once and assigned to the residues that
        contain at least one of their atoms, so a ring spanning several residues
        is attached to each of them.
        """
        # Track which rings have been added to each residue (by first atom index)
        residue_ring_ids = {residue: set() for residue in residues}

        for ring in self.ring_views:
            ring_id = ring['indices'][0]  # Use first atom as ring identifier

            # Find all residues that contain atoms from this ring
            ring_residues = set()
            for atom_idx in ring['indices']:
                atom = atom_container[atom_idx]
                if atom.residue_obj:
                    ring_residues.add(atom.residue_obj)

            # Add ring to each residue that contains at least one of its atoms
            for residue in ring_residues:
                if ring_id not in residue_ring_ids[residue]:
                    residue.rings.append(ring)
                    residue_ring_ids[residue].add(ring_id)

    def attach_charge_groups(self, atom_container: 'AtomContainer'):
        """Attach charge sites to residues as functional-group entries.

        Each ``ChargeSite`` already represents one functional group (one
        carboxylate, one guanidinium, one imidazolium, ...), so this is a
        grouping step only; no chemistry is re-derived here.
        """
        for site in self.positive:
            if not site.atoms:
                continue
            rep = atom_container[site.atoms[0]]
            residue = rep.residue_obj
            if residue is None:
                continue
            key = (rep.resname, rep.chain, rep.resnum,
                   site.kind or 'positive', rep.idx)
            atoms = [atom_container[i] for i in site.atoms]
            center = site.center if site.center is not None else rep.coords
            residue.pos_charged_groups[key] = (atoms, center)

        for site in self.negative:
            if not site.atoms:
                continue
            rep = atom_container[site.atoms[0]]
            residue = rep.residue_obj
            if residue is None:
                continue
            key = (rep.resname, rep.chain, rep.resnum,
                   site.kind or 'negative', rep.idx)
            atoms = [atom_container[i] for i in site.atoms]
            center = site.center if site.center is not None else rep.coords
            residue.neg_charged_groups[key] = (atoms, center)
