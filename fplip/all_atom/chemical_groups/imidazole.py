"""Imidazole / imidazolium group (ring seed).

Classification priority (same as the legacy implementation): explicit ring
hydrogens > formal charge > residue-name hint > config default.  A ring nitrogen
without a hydrogen that sits within metal coordination distance is not an
acceptor; it becomes a metal-binding site instead.

This is a *special* aromatic ring: it is tried before the generic
``aromatic_ring`` module and claims its own nitrogen donor/acceptor roles.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import numpy as np

from fplip.basic import config

from ..interaction_site import (ChargeSite, HbondAcceptorSite, HbondDonorSite,
                     InteractionSite, MetalBindingSite, RingSite)
from .base import ChemicalGroup

if TYPE_CHECKING:
    from ..topology import Ring, Topology

SEED = 'ring'


def detect(ring: Ring, topol: Topology) -> Optional[ChemicalGroup]:
    if ring.size != 5 or ring.is_fused_small:
        return None
    n_indices = [i for i in ring.atoms if topol.z(i) == 7]
    if len(n_indices) != 2:
        return None

    state = _classify(topol, ring, n_indices)
    charge = state['charge']
    charge_center = None
    charge_atoms = ()
    if charge:
        charge_atoms = tuple(n_indices)
        charge_center = np.mean([topol.coords(i) for i in n_indices], axis=0)

    return ChemicalGroup(
        kind='imidazole',
        atoms=tuple(ring.atoms),
        residue_key=topol.residue_key(ring.atoms[0]),
        state=state,
        charge=charge,
        charge_atoms=charge_atoms,
        charge_center=charge_center,
        ring_atoms=tuple(ring.atoms),
        ring_center=ring.center,
        ring_normal=ring.normal,
        ring_aromatic=True,
    )


def _classify(topol: Topology, ring: Ring, n_indices: List[int]) -> dict:
    resname = topol.atom(n_indices[0]).resname.upper()
    h_by_n = {i: topol.explicit_h(i) for i in n_indices}
    total_h = sum(len(h) for h in h_by_n.values())
    ring_has_h = any(topol.explicit_h(i) for i in ring.atoms)
    formal_pos = any(topol.formal_charge(i) > 0 for i in n_indices)
    hint = config.PROTONATION_HINTS.get(resname)

    if total_h >= 2:
        kind, charge = 'HIP', 1
    elif total_h == 1:
        protonated = next(i for i in n_indices if h_by_n[i])
        name = topol.atom(protonated).atom_name
        if name == 'ND1':
            kind = 'HID'
        elif name == 'NE2':
            kind = 'HIE'
        else:
            kind = 'neutral'
        charge = 0
    elif ring_has_h:
        kind, charge = 'neutral', 0
    elif formal_pos:
        kind, charge = 'HIP', 1
    elif hint:
        kind, charge = hint, 1 if hint == 'HIP' else 0
    elif config.IMIDAZOLE_NO_H_DEFAULT == 'protonated':
        kind, charge = 'protonated_default', 1
    else:
        kind, charge = 'neutral_default', 0

    donors = {i: sorted(h) for i, h in h_by_n.items() if h}

    hint_protonated = None
    if hint == 'HID':
        hint_protonated = next((i for i in n_indices
                                if topol.atom(i).atom_name == 'ND1'), None)
    elif hint == 'HIE':
        hint_protonated = next((i for i in n_indices
                                if topol.atom(i).atom_name == 'NE2'), None)

    acceptors = []
    if charge == 0:
        for i in n_indices:
            if h_by_n[i]:
                continue
            if i == hint_protonated:
                continue
            has_heavy_substituent = any(
                topol.z(nb) != 1 and nb not in ring.atoms
                for nb in topol.neighbor_indices(i)
            )
            if has_heavy_substituent:
                continue
            if topol.metal_coordinated(i):
                continue
            acceptors.append(i)

    return {
        'protonation': kind,
        'ring': list(ring.atoms),
        'n': list(n_indices),
        'charge': charge,
        'donors': donors,
        'accepting': tuple(acceptors),
    }


def emit(chemical_group: ChemicalGroup, topol: Topology) -> List[InteractionSite]:
    sites: List[InteractionSite] = [
        RingSite(atoms=tuple(chemical_group.ring_atoms),
                 group_id=chemical_group.gid,
                 center=chemical_group.ring_center,
                 normal=chemical_group.ring_normal,
                 aromatic=True, kind='imidazole')
    ]
    if chemical_group.charge:
        sites.append(ChargeSite(
            atoms=chemical_group.charge_atoms, group_id=chemical_group.gid,
            charge=chemical_group.charge, center=chemical_group.charge_center,
            kind='imidazolium'))

    state = chemical_group.state
    for n_idx in state['n']:
        for h_idx in state['donors'].get(n_idx, ()):
            sites.append(HbondDonorSite(atoms=(n_idx,),
                                        group_id=chemical_group.gid,
                                        h_atom=h_idx, kind='imidazole'))
        if n_idx in state['accepting']:
            sites.append(HbondAcceptorSite(
                atoms=(n_idx,), group_id=chemical_group.gid, capacity=1,
                y_atom=topol.ring_neighbor(n_idx, chemical_group.ring_atoms),
                hybridization=2, kind='imidazole'))
        if topol.metal_coordinated(n_idx) and not topol.explicit_h(n_idx):
            sites.append(MetalBindingSite(atoms=(n_idx,),
                                          group_id=chemical_group.gid,
                                          kind='imidazole'))
    return sites
