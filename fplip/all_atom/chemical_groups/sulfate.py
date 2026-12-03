"""Sulfate / sulfonate group (sulfur seed).

Both are anionic sulfur oxyanions and are modelled as a single group with one
negative charge (the legacy implementation identified charge *type*, not
charge magnitude, so this keeps parity):

* sulfonate ``R-SO3-``   -- S bonded to 3 terminal O and 1 C
* sulfate   ``R-OSO3-``  -- S bonded to 4 O, one of them bridging to C
* sulfate   ``SO4(2-)``  -- S bonded to >=3 O and no C (free oxyanion)

As with phosphate, the oxyanion is treated as deprotonated by default: a
hydrogen added by a protonation tool on a terminal oxygen only turns that
oxygen into a donor, it does not neutralise the group.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

from fplip.basic import config

from ..interaction_site import (ChargeSite, HbondAcceptorSite, HbondDonorSite,
                                InteractionSite, MetalBindingSite)
from .base import ChemicalGroup

if TYPE_CHECKING:
    from ..atom_container import AtomInfo
    from ..topology import Topology

SEED = 'atom'


def detect(atom: AtomInfo, topol: Topology) -> Optional[ChemicalGroup]:
    if topol.z(atom.idx) != 16:
        return None
    s_idx = atom.idx
    oxygens = [n for n in topol.heavy_neighbors(s_idx) if topol.z(n) == 8]
    if len(oxygens) < 3:
        return None
    carbons = [n for n in topol.heavy_neighbors(s_idx) if topol.z(n) == 6]

    if len(carbons) == 1 and len(oxygens) == 3:
        kind = 'sulfonate'
    elif len(carbons) == 1 and len(oxygens) == 4:
        kind = 'sulfate'
    elif not carbons:
        kind = 'sulfate'
    else:
        return None

    # Terminal oxygens carry the charge; a bridging O (O-C) stays neutral, and
    # the sulfur itself is strongly delta-positive, so it is not a charge atom.
    terminal = [o_idx for o_idx in oxygens
                if not any(topol.z(n) == 6
                           for n in topol.heavy_neighbors(o_idx))]
    if not terminal:
        return None

    return ChemicalGroup(
        kind=kind,
        atoms=(s_idx, *oxygens),
        residue_key=topol.residue_key(s_idx),
        state={'s': s_idx, 'o': tuple(oxygens), 'terminal': tuple(terminal)},
        charge=-1,
        charge_atoms=tuple(terminal),
        charge_center=topol.coords(s_idx).copy(),
    )


def emit(chemical_group: ChemicalGroup, topol: Topology) -> List[InteractionSite]:
    sites: List[InteractionSite] = [
        ChargeSite(atoms=chemical_group.charge_atoms,
                   group_id=chemical_group.gid,
                   charge=chemical_group.charge,
                   center=chemical_group.charge_center,
                   kind=chemical_group.kind)
    ]
    for o_idx in chemical_group.state['terminal']:
        for h_idx in topol.explicit_h(o_idx):
            sites.append(HbondDonorSite(atoms=(o_idx,),
                                        group_id=chemical_group.gid,
                                        h_atom=h_idx, kind=chemical_group.kind))
        sites.append(HbondAcceptorSite(
            atoms=(o_idx,), group_id=chemical_group.gid,
            capacity=config.HBOND_ACCEPTOR_MAX,
            y_atom=chemical_group.state['s'],
            hybridization=topol.atom(o_idx).hybridization,
            kind=chemical_group.kind))
        sites.append(MetalBindingSite(atoms=(o_idx,),
                                      group_id=chemical_group.gid,
                                      kind=chemical_group.kind))
    return sites
