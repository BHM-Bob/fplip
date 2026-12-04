"""Pyridinium group (aromatic nitrogen seed).

A positively charged aromatic nitrogen (protonated pyridine-like N).  Ring
systems that already own their nitrogens, such as imidazolium, are claimed by
the ring stage first, so this module only sees free aromatic N+.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

from ..interaction_site import ChargeSite, HbondDonorSite, InteractionSite
from .base import ChemicalGroup

if TYPE_CHECKING:
    from ..atom_container import AtomInfo
    from ..topology import Topology

SEED = 'atom'


def detect(atom: AtomInfo, topol: Topology) -> Optional[ChemicalGroup]:
    if topol.z(atom.idx) != 7 or not atom.is_aromatic:
        return None
    if topol.formal_charge(atom.idx) <= 0:
        return None
    # Pyridine N-oxide is internally charge compensated (N+ / O-), not a cation.
    if any(topol.z(n) == 8 for n in topol.neighbor_indices(atom.idx)):
        return None

    return ChemicalGroup(
        kind='pyridinium',
        atoms=(atom.idx,),
        residue_key=topol.residue_key(atom.idx),
        state={'n': atom.idx},
        charge=1,
        charge_atoms=(atom.idx,),
        charge_center=topol.coords(atom.idx).copy(),
    )


def emit(chemical_group: ChemicalGroup, topol: Topology) -> List[InteractionSite]:
    n_idx = chemical_group.state['n']
    sites: List[InteractionSite] = [
        ChargeSite(atoms=chemical_group.charge_atoms,
                   group_id=chemical_group.gid,
                   charge=chemical_group.charge,
                   center=chemical_group.charge_center,
                   kind='pyridinium')
    ]
    for h_idx in topol.explicit_h(n_idx):
        sites.append(HbondDonorSite(atoms=(n_idx,),
                                    group_id=chemical_group.gid,
                                    h_atom=h_idx, kind='pyridinium'))
    return sites
