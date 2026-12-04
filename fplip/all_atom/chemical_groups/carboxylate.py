"""Carboxylate / carboxylic acid group (carbon seed)."""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import numpy as np

from fplip.basic import config

from ..interaction_site import (ChargeSite, HbondAcceptorSite, HbondDonorSite,
                                InteractionSite, MetalBindingSite)
from .base import ChemicalGroup

if TYPE_CHECKING:
    from ..atom_container import AtomInfo
    from ..topology import Topology

SEED = 'atom'


def detect(carbon: AtomInfo, topol: Topology) -> Optional[ChemicalGroup]:
    if topol.z(carbon.idx) != 6:
        return None
    c_idx = carbon.idx
    o_neighbors = [n for n in topol.heavy_neighbors(c_idx) if topol.z(n) == 8]
    if len(o_neighbors) != 2:
        return None
    # Both oxygens must be terminal (bonded to this carbon only, H excluded).
    # This rejects esters and amides, which also have a carbon with two oxygens.
    # Metal ions are skipped: a metal-coordinated carboxylate oxygen is still a
    # carboxylate, and the metal bond comes from CONECT records / OB perception.
    for o_idx in o_neighbors:
        if topol.heavy_neighbors(o_idx, exclude_metals=True) != [c_idx]:
            return None

    resname = topol.atom(c_idx).resname.upper()
    protonated_o = tuple(o for o in o_neighbors if topol.explicit_h(o))
    o_formal = [topol.formal_charge(o) for o in o_neighbors]

    # Standard ASP/GLU are deprotonated at physiological pH.  Protonation
    # tools may nevertheless add a hydrogen to one oxygen; the residue name is
    # the more reliable hint here (same priority scheme as imidazole).
    if resname in ('ASP', 'GLU'):
        charge = -1
    elif resname in ('ASH', 'GLH'):
        charge = 0
    elif protonated_o:
        charge = 0
    elif any(c < 0 for c in o_formal):
        charge = -1
    else:
        # No explicit hydrogen and no formal charge: default to the
        # deprotonated carboxylate, matching the legacy behaviour.
        charge = -1

    o_coords = np.array([topol.coords(o) for o in o_neighbors])
    return ChemicalGroup(
        kind='carboxylate',
        atoms=(c_idx, *o_neighbors),
        residue_key=topol.residue_key(c_idx),
        state={'charge': charge, 'o': tuple(o_neighbors),
               'protonated_o': protonated_o,
               'c': c_idx},
        charge=charge,
        charge_atoms=tuple(o_neighbors) if charge else (),
        charge_center=np.mean(o_coords, axis=0) if charge else None,
    )


def emit(chemical_group: ChemicalGroup, topol: Topology) -> List[InteractionSite]:
    sites: List[InteractionSite] = []
    c_idx = chemical_group.state['c']
    o_atoms = chemical_group.state['o']

    if chemical_group.charge:
        sites.append(ChargeSite(
            atoms=chemical_group.charge_atoms, group_id=chemical_group.gid,
            charge=chemical_group.charge, center=chemical_group.charge_center,
            kind='carboxylate'))

    for o_idx in o_atoms:
        for h_idx in topol.explicit_h(o_idx):
            sites.append(HbondDonorSite(atoms=(o_idx,),
                                        group_id=chemical_group.gid,
                                        h_atom=h_idx, kind='carboxylate'))
        sites.append(HbondAcceptorSite(
            atoms=(o_idx,), group_id=chemical_group.gid,
            capacity=config.HBOND_ACCEPTOR_MAX,
            y_atom=c_idx, hybridization=topol.atom(o_idx).hybridization,
            kind='carboxylate'))
        sites.append(MetalBindingSite(atoms=(o_idx,),
                                      group_id=chemical_group.gid,
                                      kind='carboxylate'))
    return sites
