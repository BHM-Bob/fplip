"""Anilinium group (nitrogen seed).

A positively charged, non-aromatic nitrogen bonded to exactly one aromatic
carbon and carrying at least two hydrogens: a protonated aniline.  It must be
tried before ``ammonium``, which would otherwise claim any N+ via its formal
charge branch.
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
    if topol.z(atom.idx) != 7 or atom.is_aromatic:
        return None
    n_idx = atom.idx
    if topol.formal_charge(n_idx) <= 0:
        return None

    heavy = topol.heavy_neighbors(n_idx, exclude_metals=True)
    if len(heavy) != 1:
        return None
    carbon = topol.atom(heavy[0])
    if carbon.atomic_num != 6 or not carbon.is_aromatic:
        return None
    if len(topol.explicit_h(n_idx)) < 2:
        return None

    return ChemicalGroup(
        kind='anilinium',
        atoms=(n_idx,),
        residue_key=topol.residue_key(n_idx),
        state={'n': n_idx, 'c': heavy[0]},
        charge=1,
        charge_atoms=(n_idx,),
        charge_center=topol.coords(n_idx).copy(),
    )


def emit(chemical_group: ChemicalGroup, topol: Topology) -> List[InteractionSite]:
    n_idx = chemical_group.state['n']
    sites: List[InteractionSite] = [
        ChargeSite(atoms=chemical_group.charge_atoms,
                   group_id=chemical_group.gid,
                   charge=chemical_group.charge,
                   center=chemical_group.charge_center,
                   kind='anilinium')
    ]
    for h_idx in topol.explicit_h(n_idx):
        sites.append(HbondDonorSite(atoms=(n_idx,),
                                    group_id=chemical_group.gid,
                                    h_atom=h_idx, kind='anilinium'))
    return sites
