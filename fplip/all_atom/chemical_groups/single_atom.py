"""Single-atom chemical group (atom seed, fallback).

An atom that is not owned by a multi-atom group is still modelled as a
``ChemicalGroup``.  Its ``state['roles']`` records every role the atom carries
(donor, acceptor, hydrophobic, halogen donor/acceptor, metal-binding), and
``emit`` turns those roles into typed sites.

All single-atom physicochemical rules live in this module: chemical groups are
meant to be self-contained, so there is no shared ``rules`` module.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

from fplip.basic import config

from ..interaction_site import (HalogenAcceptorSite, HalogenDonorSite, HbondAcceptorSite,
                     HbondDonorSite, HydrophobicSite, InteractionSite,
                     MetalBindingSite)
from .base import ChemicalGroup

if TYPE_CHECKING:
    from ..atom_container import AtomInfo
    from ..topology import Topology

SEED = 'atom'

# Main-group valence electron counts, used to derive lone pairs.
_VALENCE_ELECTRONS = {
    1: 1, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7,
    14: 4, 15: 5, 16: 6, 17: 7, 35: 7, 53: 7,
}
# Halogen-bond donors. Fluorine is deliberately absent: C-F is a very weak
# halogen-bond donor with a high false-positive rate, and F is modelled as a
# polar hydrophobe instead (see ``_is_hydrophobic``).
_HALOGEN_SYMBOLS = {17: 'Cl', 35: 'Br', 53: 'I'}


def detect(atom: AtomInfo, topol: Topology) -> Optional[ChemicalGroup]:
    if atom.is_hydrogen or atom.obatom is None:
        return None
    roles = _detect_roles(atom, topol)
    if not roles:
        return None
    return ChemicalGroup(
        kind='atom',
        atoms=(atom.idx,),
        residue_key=topol.residue_key(atom.idx),
        state={'idx': atom.idx, 'roles': roles},
    )


def _detect_roles(atom: AtomInfo, topol: Topology) -> Dict[str, Any]:
    idx = atom.idx
    obatom = atom.obatom
    charged = topol.charged_atom_idxs
    roles = {}

    hydrogens = topol.explicit_h(idx)
    if obatom.IsHbondDonor() and hydrogens:
        roles['donor'] = tuple(hydrogens)

    if (obatom.IsHbondAcceptor()
            and not _is_amide_nitrogen(topol, idx)
            and not _is_saturated_nitrogen(atom, topol)
            and idx not in charged):
        capacity = _acceptor_capacity(topol, idx)
        if capacity > 0:
            roles['acceptor'] = {
                'capacity': capacity,
                'y_atom': topol.first_heavy_neighbor(idx),
                'hybridization': atom.hybridization,
            }

    if _is_hydrophobic(topol, idx, charged):
        roles['hydrophobic'] = True

    c_idx = _halogen_donor_carbon(topol, idx)
    if c_idx >= 0:
        roles['halogen_donor'] = {
            'c_atom': c_idx,
            'halogen': _HALOGEN_SYMBOLS[atom.atomic_num],
        }

    y_idx = _halogen_acceptor_y(topol, idx)
    if y_idx >= 0:
        roles['halogen_acceptor'] = {'y_atom': y_idx}

    if atom.atomic_num in (7, 8, 16):
        roles['metal_binding'] = True

    return roles


def emit(chemical_group: ChemicalGroup, topol: Topology) -> List[InteractionSite]:
    idx = chemical_group.state['idx']
    roles = chemical_group.state['roles']
    gid = chemical_group.gid
    sites: List[InteractionSite] = []

    for h_idx in roles.get('donor', ()):
        sites.append(HbondDonorSite(atoms=(idx,), group_id=gid,
                                    h_atom=h_idx, kind='atom'))

    acceptor = roles.get('acceptor')
    if acceptor:
        sites.append(HbondAcceptorSite(
            atoms=(idx,), group_id=gid, capacity=acceptor['capacity'],
            y_atom=acceptor['y_atom'],
            hybridization=acceptor['hybridization'], kind='atom'))

    if roles.get('hydrophobic'):
        sites.append(HydrophobicSite(atoms=(idx,), group_id=gid, kind='atom'))

    halogen_donor = roles.get('halogen_donor')
    if halogen_donor:
        sites.append(HalogenDonorSite(
            atoms=(idx,), group_id=gid, c_atom=halogen_donor['c_atom'],
            halogen=halogen_donor['halogen'], kind='halogen'))

    halogen_acceptor = roles.get('halogen_acceptor')
    if halogen_acceptor:
        sites.append(HalogenAcceptorSite(
            atoms=(idx,), group_id=gid, y_atom=halogen_acceptor['y_atom'],
            kind='halogen'))

    if roles.get('metal_binding'):
        sites.append(MetalBindingSite(atoms=(idx,), group_id=gid, kind='atom'))

    return sites


# ------------------------------------------------------- physicochemical rules
def _is_saturated_nitrogen(atom: AtomInfo, topol: Topology) -> bool:
    """Legacy parity: an sp3 nitrogen with three or more bonds is treated as
    protonated/tertiary and is not an H-bond acceptor.

    This covers N-termini and chain-break artefacts that OpenBabel otherwise
    reports as acceptors; neutral amines were handled the same way before the
    migration.
    """
    return (topol.z(atom.idx) == 7
            and atom.hybridization == 3
            and len(topol.neighbor_indices(atom.idx)) >= 3)


def _is_amide_nitrogen(topol: Topology, idx: int) -> bool:
    """True for amide/thioamide nitrogen (lone pair delocalised).

    Bond orders are deliberately not used: peptide bonds may be represented as
    the enol-imidate tautomer, so the pattern is matched topologically.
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


def _acceptor_capacity(topol: Topology, idx: int) -> int:
    """Maximum number of H-bonds from the lone-pair count, clamped by config."""
    valence = _VALENCE_ELECTRONS.get(topol.z(idx))
    if valence is None:
        return 1
    bond_order_sum = sum(topol.bond_order(idx, n)
                         for n in topol.neighbor_indices(idx))
    lone_pairs = (valence - topol.formal_charge(idx) - bond_order_sum) // 2
    return max(0, min(lone_pairs, config.HBOND_ACCEPTOR_MAX))


def _is_hydrophobic(topol: Topology, idx: int, charged_idxs: Set[int]) -> bool:
    """Physicochemical hydrophobicity of a single atom."""
    if idx in charged_idxs:
        return False
    atomic_num = topol.z(idx)
    excluded_halogens = set(config.HYDROPH_C_EXCLUDED_HALOGENS)
    hydroph_halogens = set(config.HYDROPH_HALOGEN_ATOMS)

    if atomic_num in hydroph_halogens:
        return True
    if atomic_num == 9:
        return _count_fluorines_on_carbon(topol, idx) >= config.HYDROPH_POLYFLUORO_MIN_F

    neighbor_nums = [topol.z(n) for n in topol.neighbor_indices(idx)]
    if atomic_num == 6:
        return not any(n in (7, 8, 15, 16) or n in excluded_halogens
                       for n in neighbor_nums)
    if atomic_num == 16:
        if any(n in (7, 8, 16) for n in neighbor_nums):
            return False
        obatom = topol.atom(idx).obatom
        if obatom is None or obatom.GetFormalCharge() != 0:
            return False
        return obatom.GetTotalValence() <= config.HYDROPH_SULFUR_MAX_VALENCE
    return False


def _count_fluorines_on_carbon(topol: Topology, f_idx: int) -> int:
    total = 0
    for c_idx in topol.neighbor_indices(f_idx):
        if topol.z(c_idx) != 6:
            continue
        total += sum(1 for n in topol.neighbor_indices(c_idx) if topol.z(n) == 9)
    return total


def _halogen_donor_carbon(topol: Topology, idx: int) -> int:
    """Carbon attached to a Cl/Br/I halogen donor (exactly one C neighbour).

    Returns -1 for everything else, including fluorine: F is not a halogen-bond
    donor in this model, so no ``HalogenDonorSite`` is emitted for it.
    """
    if topol.z(idx) not in _HALOGEN_SYMBOLS:
        return -1
    carbons = [n for n in topol.neighbor_indices(idx) if topol.z(n) == 6]
    return carbons[0] if len(carbons) == 1 else -1


def _halogen_acceptor_y(topol: Topology, idx: int) -> int:
    """Proximal C/N/P/S of a halogen acceptor (exactly one), else -1."""
    if topol.z(idx) not in (7, 8, 16):
        return -1
    ys = [n for n in topol.neighbor_indices(idx) if topol.z(n) in (6, 7, 15, 16)]
    return ys[0] if len(ys) == 1 else -1
