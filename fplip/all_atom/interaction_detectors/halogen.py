"""Halogen bond detection.

Extracted from ``UnifiedInteractionDetector._detect_halogen`` and
``_get_halogen_bond_angles``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.distance import cdist

from fplip.all_atom.interaction_container import Interaction
from fplip.basic import config
from fplip.basic.supplemental import vecangle, vector

if TYPE_CHECKING:
    from fplip.all_atom.interaction_detector import UnifiedInteractionDetector
    from fplip.all_atom.residue import Residue


def get_halogen_bond_angles(detector: UnifiedInteractionDetector, donor, acceptor):
    """Calculate donor and acceptor angles for halogen bond.

    Following PLIP's approach:
    - Donor angle: C-X⋯O (angle between X->C vector and X->O vector)
    - Acceptor angle: Y-O⋯X (angle between O->Y vector and O->X vector)

    NOTE: This implementation uses pre-computed C and Y atoms from the
    interaction sites, which are determined during initialization following
    PLIP's approach of only
    considering atoms with exactly one proximal neighbor. This ensures:
    1. Unambiguous angle calculation (no need to choose between multiple candidates)
    2. Alignment with main PLIP's behavior
    3. Scientific validity (halogen bonds typically involve well-defined single bonds)

    Returns:
        (don_angle, acc_angle) or (None, None) if angles cannot be calculated
    """
    # Get pre-computed C atom for the halogen donor
    c_atom_idx = detector.sites.halogen_donor_c_atom.get(donor.idx)
    if c_atom_idx is None:
        # No pre-computed C atom (donor has 0 or >1 C neighbors)
        return None, None

    c_atom = detector.atom_container[c_atom_idx]
    c_coords = c_atom.coords

    # Calculate donor angle (C-X⋯O)
    # Vector from X to C (donor to carbon)
    vec_xc = vector(donor.coords, c_coords)
    # Vector from X to O (donor to acceptor)
    vec_xo = vector(donor.coords, acceptor.coords)
    don_angle = vecangle(vec_xc, vec_xo)

    # Get pre-computed Y atom for the acceptor
    y_atom_idx = detector.sites.halogen_acceptor_y_atom.get(acceptor.idx)
    if y_atom_idx is None:
        # No pre-computed Y atom (acceptor has 0 or >1 proximal atoms)
        return don_angle, None

    y_atom = detector.atom_container[y_atom_idx]
    y_coords = y_atom.coords

    # Calculate acceptor angle (Y-O⋯X)
    # Vector from O to Y (acceptor to proximal)
    vec_oy = vector(acceptor.coords, y_coords)
    # Vector from O to X (acceptor to donor)
    vec_ox = vector(acceptor.coords, donor.coords)
    acc_angle = vecangle(vec_oy, vec_ox)

    return don_angle, acc_angle


def detect_halogen(detector: UnifiedInteractionDetector, residue: Residue):
    """Detect halogen bonds following PLIP's criteria.

    Uses pre-computed halogen bond donors and acceptors from _precompute_cached_data.
    Optimized: Uses vectorized distance calculation to filter pairs before angle calculation.

    Halogen bond criteria:
    - Distance: halogen-specific thresholds (I: 4.0 Å, Br: 3.8 Å, Cl: 3.5 Å)
    - Donors are Cl/Br/I only; fluorine never yields a donor site
      (see ``chemical_groups/single_atom.py``)
    - Donor angle: C-X···O > HALOGEN_DON_ANGLE - HALOGEN_ANGLE_DEV
    - Acceptor angle: Y-O···X within HALOGEN_ACC_ANGLE ± HALOGEN_ANGLE_DEV
    """
    if not (residue.halogen_donors or residue.halogen_acceptors):
        return

    # Use pre-computed donors, acceptors, and their coordinates
    all_donors = detector._all_halogen_donors
    all_acceptors = detector._all_halogen_acceptors
    acceptor_coords = detector._all_halogen_acceptor_coords
    donor_coords = detector._all_halogen_donor_coords

    # Halogen-specific distance thresholds
    HALOGEN_DIST_THRESHOLDS = {
        'I': config.HALOGEN_DIST_MAX_I,
        'Br': config.HALOGEN_DIST_MAX_BR,
        'Cl': config.HALOGEN_DIST_MAX_CL,
    }

    # Case 1: Residue is donor
    if residue.halogen_donors and all_acceptors and len(acceptor_coords) > 0:
        res_donor_coords = np.array([donor.coords for donor, _ in residue.halogen_donors])

        # Vectorized distance calculation using cdist
        dist_matrix = cdist(res_donor_coords, acceptor_coords)

        # Use most permissive threshold for initial vectorized filter
        valid_mask = (dist_matrix > config.MIN_DIST) & (dist_matrix < config.HALOGEN_DIST_MAX_I)
        valid_indices = np.argwhere(valid_mask)

        for i, j in valid_indices:
            donor, htype = residue.halogen_donors[i]
            acc = all_acceptors[j]

            # Skip if same residue (unless it's a ligand)
            if detector._should_skip_interaction(residue, donor, acc):
                continue

            # Apply halogen-specific distance threshold
            dist_threshold = HALOGEN_DIST_THRESHOLDS.get(htype, config.HALOGEN_DIST_MAX)
            distance = float(dist_matrix[i, j])
            if distance >= dist_threshold:
                continue

            # Calculate both angles
            don_angle, acc_angle = get_halogen_bond_angles(detector, donor, acc)

            if don_angle is None:
                continue

            # Check donor angle
            if not (config.HALOGEN_DON_ANGLE - config.HALOGEN_ANGLE_DEV < don_angle):
                continue

            # Check acceptor angle (if available)
            if acc_angle is not None:
                if not (config.HALOGEN_ACC_ANGLE - config.HALOGEN_ANGLE_DEV < acc_angle <
                        config.HALOGEN_ACC_ANGLE + config.HALOGEN_ANGLE_DEV):
                    continue

            interaction = Interaction(
                type='halogen',
                res_a_name=donor.resname,
                res_a_chain=donor.chain,
                res_a_num=donor.resnum,
                res_b_name=acc.resname,
                res_b_chain=acc.chain,
                res_b_num=acc.resnum,
                atom_a_name=donor.atom_name,
                atom_a_idx=donor.idx,
                atom_b_name=acc.atom_name,
                atom_b_idx=acc.idx,
                distance=distance,
                angle=don_angle,
                details={
                    'halogen_type': htype,
                    'don_angle': don_angle,
                    'acc_angle': acc_angle
                }
            )
            detector.interactions['halogen'].append(interaction)
