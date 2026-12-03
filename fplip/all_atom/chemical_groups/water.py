"""Water group (oxygen seed).

Water is detected by component type rather than by residue name, so it also
works for MDAnalysis water atoms that have no OpenBabel residue.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

from ..interaction_site import (HbondAcceptorSite, HbondDonorSite,
                                InteractionSite, MetalBindingSite)
from .base import ChemicalGroup

if TYPE_CHECKING:
    from ..atom_container import AtomInfo
    from ..topology import Topology

SEED = 'atom'


def detect(atom: AtomInfo, topol: Topology) -> Optional[ChemicalGroup]:
    if topol.z(atom.idx) != 8 or atom.component_type != 'water':
        return None
    hydrogens = _water_hydrogens(topol, atom)
    return ChemicalGroup(
        kind='water',
        atoms=(atom.idx, *hydrogens),
        residue_key=topol.residue_key(atom.idx),
        state={'o': atom.idx, 'h': tuple(hydrogens)},
    )


def _water_hydrogens(topol: Topology, atom: AtomInfo) -> List[int]:
    hs = topol.explicit_h(atom.idx)
    if hs:
        return hs
    # MDAnalysis water oxygen carries no OB bond graph; fall back to the
    # residue's hydrogen atoms.
    if atom.residue_obj is not None:
        return [a.idx for a in atom.residue_obj.atoms if a.atomic_num == 1]
    return []


def emit(chemical_group: ChemicalGroup, topol: Topology) -> List[InteractionSite]:
    o_idx = chemical_group.state['o']
    hydrogens = list(chemical_group.state['h'])
    sites: List[InteractionSite] = []
    for h_idx in hydrogens:
        sites.append(HbondDonorSite(atoms=(o_idx,),
                                    group_id=chemical_group.gid,
                                    h_atom=h_idx, kind='water'))
    y_atom = hydrogens[0] if hydrogens else -1
    sites.append(HbondAcceptorSite(atoms=(o_idx,),
                                   group_id=chemical_group.gid,
                                   capacity=2, y_atom=y_atom, hybridization=3,
                                   kind='water'))
    sites.append(MetalBindingSite(atoms=(o_idx,), group_id=chemical_group.gid,
                                 kind='water'))
    return sites
