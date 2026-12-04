"""Guanidinium group (carbon seed with three nitrogens)."""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

from ..interaction_site import ChargeSite, HbondDonorSite, InteractionSite
from .base import ChemicalGroup

if TYPE_CHECKING:
    from ..atom_container import AtomInfo
    from ..topology import Topology

SEED = 'atom'


def detect(carbon: AtomInfo, topol: Topology) -> Optional[ChemicalGroup]:
    if topol.z(carbon.idx) != 6:
        return None
    c_idx = carbon.idx
    # A guanidinium carbon is exocyclic; the same C(N)(N)(N) pattern inside a
    # ring is a 2-aminopyrimidine / 2-aminopteridine, which is not a guanidinium.
    if c_idx in topol.ring_atoms:
        return None
    n_neighbors = [n for n in topol.heavy_neighbors(c_idx, exclude_metals=True)
                   if topol.z(n) == 7]
    if len(n_neighbors) != 3:
        return None
    # Require at least one terminal nitrogen (only bonded to this carbon), which
    # distinguishes guanidinium/amidinium from a plain tertiary amine.
    has_terminal_n = any(
        len(topol.heavy_neighbors(n, exclude_metals=True)) == 1 for n in n_neighbors)
    if not has_terminal_n:
        return None

    return ChemicalGroup(
        kind='guanidinium',
        atoms=(c_idx, *n_neighbors),
        residue_key=topol.residue_key(c_idx),
        state={'charge': 1, 'n': tuple(n_neighbors), 'c': c_idx},
        charge=1,
        charge_atoms=tuple(n_neighbors),
        charge_center=topol.coords(c_idx).copy(),
    )


def emit(chemical_group: ChemicalGroup, topol: Topology) -> List[InteractionSite]:
    sites: List[InteractionSite] = [
        ChargeSite(atoms=chemical_group.charge_atoms,
                   group_id=chemical_group.gid,
                   charge=chemical_group.charge,
                   center=chemical_group.charge_center,
                   kind='guanidinium')
    ]
    for n_idx in chemical_group.state['n']:
        for h_idx in topol.explicit_h(n_idx):
            sites.append(HbondDonorSite(atoms=(n_idx,),
                                        group_id=chemical_group.gid,
                                        h_atom=h_idx, kind='guanidinium'))
    return sites
