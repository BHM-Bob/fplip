"""Metal ion group (element seed).

A single-atom residue whose element is a metal is a metal ion, independent of
the residue-name alias (CA, CAL, CA2, ZN1, ...).  Metal ions emit a single
``MetalSite``; candidate binding atoms are emitted by the other groups and by
the single-atom group as ``MetalBindingSite``.  The actual distance/geometry
filtering happens in the detector.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

from ..interaction_site import InteractionSite, MetalSite
from .base import ChemicalGroup

if TYPE_CHECKING:
    from ..atom_container import AtomInfo
    from ..topology import Topology

SEED = 'metal'


def detect(atom: AtomInfo, topol: Topology) -> Optional[ChemicalGroup]:
    if not topol.is_metal_ion(atom.idx):
        return None
    return ChemicalGroup(
        kind='metal',
        atoms=(atom.idx,),
        residue_key=topol.residue_key(atom.idx),
        state={'resname': atom.resname.upper(), 'atomic_num': atom.atomic_num},
        charge=atom.formal_charge,
    )


def emit(chemical_group: ChemicalGroup, topol: Topology) -> List[InteractionSite]:
    return [MetalSite(atoms=chemical_group.atoms, group_id=chemical_group.gid,
                      kind=chemical_group.state['resname'])]
