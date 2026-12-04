"""Phenolate group (oxygen seed).

A terminal oxygen bonded to an aromatic carbon and carrying no hydrogen is a
deprotonated phenol (Ar-O-).  A phenolic OH keeps its hydrogen and is handled
by the single-atom group as a neutral donor/acceptor instead.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

from fplip.basic import config

from ..interaction_site import (ChargeSite, HbondAcceptorSite,
                                InteractionSite, MetalBindingSite)
from .base import ChemicalGroup

if TYPE_CHECKING:
    from ..atom_container import AtomInfo
    from ..topology import Topology

SEED = 'atom'


def detect(atom: AtomInfo, topol: Topology) -> Optional[ChemicalGroup]:
    if topol.z(atom.idx) != 8:
        return None
    o_idx = atom.idx
    heavy = topol.heavy_neighbors(o_idx, exclude_metals=True)
    if len(heavy) != 1:
        return None
    c_idx = heavy[0]
    carbon = topol.atom(c_idx)
    if carbon.atomic_num != 6 or not carbon.is_aromatic:
        return None
    if topol.explicit_h(o_idx):
        return None
    # Only a single-bonded Ar-O(-) is a phenolate.  An aromatic ring carbon can
    # also carry a carbonyl oxygen (uracil/lactam, pyridone, ...), which has
    # bond order 2 and no charge.
    if topol.bond_order(o_idx, c_idx) != 1:
        return None

    return ChemicalGroup(
        kind='phenolate',
        atoms=(o_idx,),
        residue_key=topol.residue_key(o_idx),
        state={'o': o_idx, 'c': c_idx},
        charge=-1,
        charge_atoms=(o_idx,),
        charge_center=topol.coords(o_idx).copy(),
    )


def emit(chemical_group: ChemicalGroup, topol: Topology) -> List[InteractionSite]:
    o_idx = chemical_group.state['o']
    return [
        ChargeSite(atoms=chemical_group.charge_atoms,
                   group_id=chemical_group.gid,
                   charge=chemical_group.charge,
                   center=chemical_group.charge_center,
                   kind='phenolate'),
        HbondAcceptorSite(atoms=(o_idx,), group_id=chemical_group.gid,
                          capacity=config.HBOND_ACCEPTOR_MAX,
                          y_atom=chemical_group.state['c'],
                          hybridization=topol.atom(o_idx).hybridization,
                          kind='phenolate'),
        MetalBindingSite(atoms=(o_idx,), group_id=chemical_group.gid,
                         kind='phenolate'),
    ]
