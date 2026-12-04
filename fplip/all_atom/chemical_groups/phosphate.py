"""Phosphate group (phosphorus seed).

Each deprotonation state is one group instance: the charge is derived from the
number of terminal oxygens that are single-bonded and carry no hydrogen.
Formal charges win when the input already provides them.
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
    if topol.z(atom.idx) != 15:
        return None
    p_idx = atom.idx
    oxygens = [n for n in topol.heavy_neighbors(p_idx) if topol.z(n) == 8]
    if len(oxygens) < 3:
        return None

    terminal = []
    ester = []
    for o_idx in oxygens:
        # Metal bonds are coordination bonds, not ester bonds.
        heavy = topol.heavy_neighbors(o_idx, exclude_metals=True)
        if heavy == [p_idx]:
            terminal.append(o_idx)
        else:
            ester.append(o_idx)

    protonated_o = tuple(o for o in oxygens if topol.explicit_h(o))
    deprotonated = _deprotonated_terminal_oxygens(topol, p_idx, terminal)
    charge = -len(deprotonated)

    return ChemicalGroup(
        kind='phosphate',
        atoms=(p_idx, *oxygens),
        residue_key=topol.residue_key(p_idx),
        state={'charge': charge, 'p': p_idx, 'o': tuple(oxygens),
               'terminal': tuple(terminal), 'ester': tuple(ester),
               'protonated_o': protonated_o,
               'deprotonated_o': tuple(deprotonated)},
        charge=charge,
        charge_atoms=tuple(deprotonated) if charge else (),
        charge_center=topol.coords(p_idx).copy() if charge else None,
    )


def _deprotonated_terminal_oxygens(topol: Topology, p_idx: int,
                                   terminal: List[int]) -> List[int]:
    """Terminal oxygens that carry a negative charge."""
    # Formal charges, when present, are authoritative.
    formal = [o for o in terminal if topol.formal_charge(o) < 0]
    if formal or any(topol.formal_charge(o) != 0 for o in terminal):
        return formal
    # Otherwise a terminal single-bonded oxygen is deprotonated; the P=O
    # oxygen (bond order 2) is not.  Hydrogens added by protonation tools are
    # ignored here: phosphate groups in PDB structures are anionic by default.
    deprotonated = []
    for o_idx in terminal:
        if topol.bond_order(p_idx, o_idx) == 2:
            continue
        deprotonated.append(o_idx)
    return deprotonated


def emit(chemical_group: ChemicalGroup, topol: Topology) -> List[InteractionSite]:
    sites: List[InteractionSite] = []
    p_idx = chemical_group.state['p']
    protonated = set(chemical_group.state['protonated_o'])

    if chemical_group.charge:
        sites.append(ChargeSite(
            atoms=chemical_group.charge_atoms, group_id=chemical_group.gid,
            charge=chemical_group.charge, center=chemical_group.charge_center,
            kind='phosphate'))

    for o_idx in chemical_group.state['o']:
        if o_idx in protonated:
            for h_idx in topol.explicit_h(o_idx):
                sites.append(HbondDonorSite(atoms=(o_idx,),
                                            group_id=chemical_group.gid,
                                            h_atom=h_idx, kind='phosphate'))
        sites.append(HbondAcceptorSite(
            atoms=(o_idx,), group_id=chemical_group.gid,
            capacity=config.HBOND_ACCEPTOR_MAX,
            y_atom=topol.first_heavy_neighbor(o_idx),
            hybridization=topol.atom(o_idx).hybridization, kind='phosphate'))
        sites.append(MetalBindingSite(atoms=(o_idx,),
                                      group_id=chemical_group.gid,
                                      kind='phosphate'))
    return sites
