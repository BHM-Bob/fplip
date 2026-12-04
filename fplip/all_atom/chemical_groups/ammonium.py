"""Ammonium group (nitrogen seed).

Only *charged* ammonium is modelled as a group.  Neutral amines (primary,
secondary, tertiary, amide, aniline) fall through to the single-atom group,
which emits correct donor/acceptor sites from OpenBabel.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

from ..interaction_site import ChargeSite, HbondDonorSite, InteractionSite
from .base import ChemicalGroup

if TYPE_CHECKING:
    from ..atom_container import AtomInfo
    from ..topology import Topology

SEED = 'atom'


def _is_amide_nitrogen(topol: Topology, idx: int) -> bool:
    """True for amide/thioamide nitrogen (lone pair delocalised).

    Local copy kept so the ammonium module is self-contained.  Bond orders are
    deliberately not used: peptide bonds may be represented as the
    enol-imidate tautomer, so the pattern is matched topologically.
    """
    if topol.z(idx) != 7:
        return False
    for c_idx in topol.neighbor_indices(idx):
        carbon = topol.atom(c_idx)
        if carbon.atomic_num != 6 or carbon.is_aromatic:
            continue
        heavy = [i for i in topol.neighbor_indices(c_idx) if topol.z(i) != 1]
        if len(heavy) != 3:
            continue
        if any(topol.z(i) in (8, 16) for i in heavy):
            return True
    return False


def detect(atom: AtomInfo, topol: Topology) -> Optional[ChemicalGroup]:
    if topol.z(atom.idx) != 7:
        return None
    idx = atom.idx
    if atom.is_aromatic or _is_amide_nitrogen(topol, idx):
        return None
    # Nitro / nitrate (>=2 O) and aromatic N-oxides are internally charge
    # compensated: the formal +1 on N is not a cation centre.  An amine oxide
    # (one O, e.g. trimethylamine N-oxide) keeps its cationic nitrogen.
    o_neighbors = [n for n in topol.neighbor_indices(idx) if topol.z(n) == 8]
    if o_neighbors and (len(o_neighbors) >= 2 or atom.is_aromatic):
        return None

    heavy = topol.heavy_neighbors(idx)
    hydrogens = topol.explicit_h(idx)
    total_bonds = len(heavy) + len(hydrogens)

    # An sp3 nitrogen can carry at most three bonds when neutral; four bonds
    # mean a formal positive charge.  An sp3 nitrogen with three or more bonded
    # atoms is treated as protonated as well (legacy parity: Lys NZ, N-termini,
    # piperidine/tertiary amines).  Amide/thioamide nitrogens are excluded
    # explicitly because altloc-duplicated neighbours can inflate the bond
    # count.  The LYS NZ hint covers structures without explicit hydrogens.
    is_ammonium = (
        topol.formal_charge(idx) > 0
        or total_bonds >= 4
        or (atom.hybridization == 3
            and len(topol.neighbor_indices(idx)) >= 3)
        or (atom.resname.upper() == 'LYS' and atom.atom_name == 'NZ')
    )
    if not is_ammonium:
        return None

    return ChemicalGroup(
        kind='ammonium',
        atoms=(idx,),
        residue_key=topol.residue_key(idx),
        state={'charge': 1, 'n': idx},
        charge=1,
        charge_atoms=(idx,),
        charge_center=topol.coords(idx).copy(),
    )


def emit(chemical_group: ChemicalGroup, topol: Topology) -> List[InteractionSite]:
    n_idx = chemical_group.state['n']
    sites: List[InteractionSite] = [
        ChargeSite(atoms=(n_idx,), group_id=chemical_group.gid, charge=1,
                   center=chemical_group.charge_center, kind='ammonium')
    ]
    for h_idx in topol.explicit_h(n_idx):
        sites.append(HbondDonorSite(atoms=(n_idx,),
                                    group_id=chemical_group.gid,
                                    h_atom=h_idx, kind='ammonium'))
    return sites
