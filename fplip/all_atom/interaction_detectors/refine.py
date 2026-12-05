"""Post-processing / refinement for every interaction type.

Extracted from ``UnifiedInteractionDetector._remove_duplicates``,
``_remove_subring_duplicates``, ``_refine_hbonds`` and ``_refine_hydrophobic``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fplip.basic import config
from fplip.basic.logger import logger

if TYPE_CHECKING:
    from fplip.all_atom.interaction_detector import UnifiedInteractionDetector


def remove_duplicates(detector: UnifiedInteractionDetector):
    """Remove duplicate interactions (A-B and B-A)"""
    for itype in detector.interactions:
        seen = set()
        unique = []
        for inter in detector.interactions[itype]:
            # Create canonical key (sorted by atom indices)
            key = tuple(sorted([inter.atom_a_idx, inter.atom_b_idx]))
            if key not in seen:
                seen.add(key)
                unique.append(inter)
        detector.interactions[itype] = unique


def remove_subring_duplicates(detector: UnifiedInteractionDetector):
    """Remove pi-stacking interactions involving sub-rings when the parent fused ring also detected the same interaction.

    Scientific rationale: Fused ring systems (e.g., indole, purine, naphthalene) have
    delocalized π electrons across the entire fused system. When a partner ring stacks
    on a fused system, the interaction is with the entire π system, not just one sub-ring.
    Therefore, the fused ring (merged ring) should be reported instead of individual sub-rings.
    """
    if not config.DETECT_FUSED_RINGS:
        return

    pistacking = detector.interactions['pistacking']
    if not pistacking:
        return

    all_rings = detector.sites.ring_views
    fused_rings = [r for r in all_rings if r.get('is_fused', False)]
    if not fused_rings:
        return

    # Build reverse mapping: sub_ring atom set -> fused ring atom set
    sub_to_fused = {}
    for fused in fused_rings:
        fused_atoms = frozenset(fused['indices'])
        for sub_idx in fused['sub_rings']:
            sub_atoms = frozenset(all_rings[sub_idx]['indices'])
            sub_to_fused[sub_atoms] = fused_atoms

    # Find sub-ring interactions to remove
    to_remove = set()
    for idx, ps in enumerate(pistacking):
        ring_a_atoms = frozenset(ps.details.get('ring_a_atoms', []))
        ring_b_atoms = frozenset(ps.details.get('ring_b_atoms', []))

        # Check if ring_a is a sub-ring of a fused ring
        if ring_a_atoms in sub_to_fused:
            fused_atoms = sub_to_fused[ring_a_atoms]
            # Check if the parent fused ring also detected this interaction
            for other_idx, other_ps in enumerate(pistacking):
                if other_idx == idx:
                    continue
                other_a = frozenset(other_ps.details.get('ring_a_atoms', []))
                other_b = frozenset(other_ps.details.get('ring_b_atoms', []))
                if (other_a == fused_atoms and other_b == ring_b_atoms) or \
                   (other_b == fused_atoms and other_a == ring_b_atoms):
                    to_remove.add(idx)
                    break

        # Check if ring_b is a sub-ring of a fused ring
        if ring_b_atoms in sub_to_fused:
            fused_atoms = sub_to_fused[ring_b_atoms]
            for other_idx, other_ps in enumerate(pistacking):
                if other_idx == idx:
                    continue
                other_a = frozenset(other_ps.details.get('ring_a_atoms', []))
                other_b = frozenset(other_ps.details.get('ring_b_atoms', []))
                if (other_a == fused_atoms and other_b == ring_a_atoms) or \
                   (other_b == fused_atoms and other_a == ring_a_atoms):
                    to_remove.add(idx)
                    break

    if to_remove:
        detector.interactions['pistacking'] = [ps for idx, ps in enumerate(pistacking) if idx not in to_remove]
        logger.info(f'Removed {len(to_remove)} sub-ring pi-stacking interaction(s) in favor of fused ring')


def refine_hbonds(detector: UnifiedInteractionDetector):
    """Split geometrically valid H-bonds into 'hbond' and 'hbond_possible'.

    No H-bond is discarded here: every candidate that survived the distance
    and angle criteria of ``detect_hbonds`` ends up in exactly one of the
    two buckets, so ``len(hbond) + len(hbond_possible)`` equals the number of
    raw candidates. The split is a one-pass greedy assignment over two
    mutually independent capacity constraints:

    1. **Donor side** — one H-bond per donor-hydrogen arm, i.e. per
       ``(donor_idx, h_idx)`` pair. A heavy-atom donor with several hydrogens
       (Arg NH1/NH2, Lys NZ, Asn ND2, ...) and a water oxygen can therefore
       donate as many H-bonds as it has hydrogens.
    2. **Acceptor side** — at most ``SiteContainer.acceptor_capacity``
       H-bonds per acceptor atom, which is derived from its lone-pair count
       (O/S = 2, N = 1) and clamped to ``config.HBOND_ACCEPTOR_MAX``.

    Candidates are visited in decreasing angle order (then increasing
    distance, then atom indices for determinism), so the weakest member of an
    over-subscribed group is the one demoted to 'hbond_possible'.

    Salt bridges are deliberately **not** consulted: a charged H-bond inside a
    salt bridge is a genuine H-bond, and reporting both is not double counting
    — they describe the same contact from two different angles. Downstream
    consumers can filter by interaction type if they want a unique view.
    """
    if not detector.interactions['hbond']:
        return

    candidates = sorted(
        detector.interactions['hbond'],
        key=lambda hb: (
            -(hb.angle if hb.angle is not None else 0.0),
            hb.distance,
            hb.details.get('donor_idx') if hb.details.get('donor_idx') is not None else -1,
            hb.details.get('acceptor_idx') if hb.details.get('acceptor_idx') is not None else -1,
            hb.details.get('h_idx') if hb.details.get('h_idx') is not None else -1,
        ),
    )

    used_arms = set()
    used_acceptor_slots = {}
    confirmed_hbonds = []
    possible_hbonds = []

    for hbond in candidates:
        donor_idx = hbond.details.get('donor_idx')
        if donor_idx is None:
            # Heavy-atom-only entries lack donor_idx/h_idx and cannot be
            # deduplicated; keep them as possible rather than dropping them.
            possible_hbonds.append(hbond)
            continue

        arm = (donor_idx, hbond.details.get('h_idx'))
        acceptor_idx = hbond.details.get('acceptor_idx')
        capacity = detector.sites.acceptor_capacity.get(
            acceptor_idx, config.HBOND_ACCEPTOR_MAX)
        used = used_acceptor_slots.get(acceptor_idx, 0)

        if arm in used_arms or used >= capacity:
            possible_hbonds.append(hbond)
            continue

        used_arms.add(arm)
        used_acceptor_slots[acceptor_idx] = used + 1
        confirmed_hbonds.append(hbond)

    detector.interactions['hbond'] = confirmed_hbonds
    detector.interactions['hbond_possible'] = possible_hbonds

    if possible_hbonds:
        logger.info(f'  Refined H-bonds: {len(confirmed_hbonds)} confirmed, {len(possible_hbonds)} possible')


def refine_hydrophobic(detector: UnifiedInteractionDetector):
    """Remove hydrophobic contacts that are not hydrophobic contacts at all.

    Hydrophobic association is an entropic effect: it comes from burying
    apolar surface, not from a directional attractive force. There is
    therefore no geometric observable that singles out one "correct" contact
    out of many, and every close apolar atom pair contributes to the buried
    area. Refinement consequently does *not* collapse the contact list to one
    entry per residue pair; it only discards pairs that cannot be non-covalent
    hydrophobic contacts:

    1. Halogen-bond exclusion: when a hydrophobic halogen atom (Br/I by
       default, see ``config.HYDROPH_HALOGEN_ATOMS``) forms a halogen bond
       with a given atom, that pair is a directional sigma-hole interaction
       and is already reported as a halogen bond. The same pair must not
       additionally be counted as an entropy-driven hydrophobic contact.
       Other hydrophobic contacts of that halogen are genuine and are kept.

    2. Pi-stacking exclusion: when two specific rings stack, the ring-ring
       interaction is already described by the pi-stacking, so contacts
       between atoms of *those two rings* are dropped. The test is applied to
       each stacking pair separately: a global union of all ring atoms would
       also delete contacts between two unrelated rings merely because both
       happen to participate in some stacking elsewhere.

    3. Ring-system exclusion: atoms belonging to the same ring system (a ring
       or a fused/bridged/spiro assembly, which is rigid) cannot be in
       hydrophobic contact with each other. Fused systems need this: two peri
       atoms of naphthalene are ~4-6 bonds apart, so a bond-graph cutoff
       alone does not reject them.

    4. Covalent connectivity: atoms separated by fewer than
       ``config.HYDROPH_MIN_TOPOLOGICAL_DIST`` bonds (1-2 bonded, 1-3
       geminal, 1-4 vicinal) are excluded. Within a flexible ligand the
       shortest contacts are plain covalent bonds (~1.5 A), which the
       distance cutoff cannot distinguish from a genuine contact, and 1-3/1-4
       pairs are geometrically trivial.
    """
    hydrophobic = detector.interactions.get('hydrophobic', [])
    if not hydrophobic:
        return

    # Atoms of the same ring system (fused/bridged/spiro rings merged)
    ring_system = detector.sites.ring_system
    min_topo_dist = config.HYDROPH_MIN_TOPOLOGICAL_DIST

    # Step 1: atom pairs already described by a halogen bond
    halogen_bonded_pairs = set()
    for hb in detector.interactions.get('halogen', []):
        halogen_bonded_pairs.add(frozenset((hb.atom_a_idx, hb.atom_b_idx)))

    # Step 2: stacking pairs (two rings per interaction, not a global union)
    stacking_pairs = []
    for ps in detector.interactions.get('pistacking', []):
        ring_a = frozenset(ps.details.get('ring_a_atoms', []))
        ring_b = frozenset(ps.details.get('ring_b_atoms', []))
        if ring_a and ring_b:
            stacking_pairs.append((ring_a, ring_b))

    refined = []
    n_halogen = 0
    n_stacking = 0
    n_ring = 0
    n_topology = 0
    for h in hydrophobic:
        a_idx, b_idx = h.atom_a_idx, h.atom_b_idx

        # 1. Same atom pair already reported as a halogen bond
        if frozenset((a_idx, b_idx)) in halogen_bonded_pairs:
            n_halogen += 1
            continue

        # 2. Ring atoms of one and the same pi-stacked ring pair
        if any((a_idx in ra and b_idx in rb) or (a_idx in rb and b_idx in ra)
               for ra, rb in stacking_pairs):
            n_stacking += 1
            continue

        # 3. Same (fused) ring system
        sys_a = ring_system.get(a_idx)
        if sys_a is not None and sys_a == ring_system.get(b_idx):
            n_ring += 1
            continue

        # 4. Covalently connected / geminal / vicinal
        topo_dist = detector.topological_distance(a_idx, b_idx, max_dist=min_topo_dist - 1)
        if topo_dist is not None:
            n_topology += 1
            continue

        refined.append(h)

    removed = len(hydrophobic) - len(refined)
    if removed:
        logger.info(f'  Refined hydrophobic: {len(refined)} (removed {removed}: '
                    f'{n_halogen} halogen-bonded, {n_stacking} pi-stacking, '
                    f'{n_ring} intra-ring-system, '
                    f'{n_topology} covalently connected)')

    detector.interactions['hydrophobic'] = refined
