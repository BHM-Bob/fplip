"""Generic aromatic / planar ring group (ring seed).

This is the fallback ring group: any aromatic or planar SSSR ring not already
claimed by a more specific ring group (e.g. ``imidazole``) becomes an
``aromatic_ring`` group that emits a single ``RingSite`` for pi-stacking and
pi-cation detection.

It declares ``CLAIMS_ATOMS = False``: the ring role is owned here, but the ring
atoms remain available to single-atom groups (aromatic carbons are
hydrophobic, pyridine-like nitrogens are acceptors, ...).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

from ..interaction_site import InteractionSite, RingSite
from .base import ChemicalGroup

if TYPE_CHECKING:
    from ..topology import Ring, Topology

SEED = 'ring'
CLAIMS_ATOMS = False


def detect(ring: Ring, topol: Topology) -> Optional[ChemicalGroup]:
    if not (ring.aromatic or ring.planar):
        return None
    return ChemicalGroup(
        kind='aromatic_ring',
        atoms=tuple(ring.atoms),
        residue_key=topol.residue_key(ring.atoms[0]),
        state={'aromatic': ring.aromatic, 'planar': ring.planar,
               'size': ring.size},
        ring_atoms=tuple(ring.atoms),
        ring_center=ring.center,
        ring_normal=ring.normal,
        ring_aromatic=ring.aromatic,
    )


def emit(chemical_group: ChemicalGroup, topol: Topology) -> List[InteractionSite]:
    return [
        RingSite(atoms=chemical_group.ring_atoms,
                 group_id=chemical_group.gid,
                 center=chemical_group.ring_center,
                 normal=chemical_group.ring_normal,
                 aromatic=chemical_group.ring_aromatic,
                 kind='aromatic')
    ]
