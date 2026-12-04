"""Thiolate group (sulfur seed).

A sulfur with exactly one carbon neighbour is a thiol derivative.  It is only
anionic when the input already carries a negative formal charge, or when the
sulfur has no hydrogen at all (explicit *and* implicit): OpenBabel supplies an
implicit hydrogen for PDB sulfurs without coordinates, so "no H in the file" is
not evidence of deprotonation.  Disulfides and oxidised sulfur are excluded
because they do not have exactly one carbon neighbour.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

from ..interaction_site import ChargeSite, InteractionSite, MetalBindingSite
from .base import ChemicalGroup

if TYPE_CHECKING:
    from ..atom_container import AtomInfo
    from ..topology import Topology

SEED = 'atom'


def detect(atom: AtomInfo, topol: Topology) -> Optional[ChemicalGroup]:
    if topol.z(atom.idx) != 16:
        return None
    s_idx = atom.idx
    # Metal bonds are deliberately *not* skipped here: a metal-coordinated
    # sulfur is already reported as a metal interaction, so calling it a free
    # thiolate as well would double-count it as a salt-bridge partner.
    heavy = topol.heavy_neighbors(s_idx)
    if len(heavy) != 1 or topol.z(heavy[0]) != 6:
        return None
    obatom = atom.obatom
    if obatom is None:
        return None

    if obatom.GetFormalCharge() >= 0:
        n_hydrogen = len(topol.explicit_h(s_idx)) + obatom.GetImplicitHCount()
        if n_hydrogen > 0:
            return None

    return ChemicalGroup(
        kind='thiolate',
        atoms=(s_idx,),
        residue_key=topol.residue_key(s_idx),
        state={'s': s_idx, 'c': heavy[0]},
        charge=-1,
        charge_atoms=(s_idx,),
        charge_center=topol.coords(s_idx).copy(),
    )


def emit(chemical_group: ChemicalGroup, topol: Topology) -> List[InteractionSite]:
    s_idx = chemical_group.state['s']
    return [
        ChargeSite(atoms=chemical_group.charge_atoms,
                   group_id=chemical_group.gid,
                   charge=chemical_group.charge,
                   center=chemical_group.charge_center,
                   kind='thiolate'),
        MetalBindingSite(atoms=(s_idx,), group_id=chemical_group.gid,
                         kind='thiolate'),
    ]
