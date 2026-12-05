"""Hydrogen bond detection.

Extracted from ``UnifiedInteractionDetector._detect_hbonds`` and
``_detect_hbonds_case1_vectorized``.  Only the donor side is enumerated: every
(donor, acceptor) pair is visited once, when the residue owning the donor is
processed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

import numpy as np
from scipy.spatial.distance import cdist

from fplip.all_atom.interaction_container import Interaction
from fplip.basic import config

if TYPE_CHECKING:
    from fplip.all_atom.interaction_detector import UnifiedInteractionDetector
    from fplip.all_atom.residue import Residue


def detect_hbonds(detector: UnifiedInteractionDetector, residue: Residue):
    """Detect H-bonds from the residue's donor D-H arms.

    Only the explicit-hydrogen path exists: a donor without a hydrogen is
    registered with an empty H list, so an unprotonated structure simply
    yields no D-H pair here.  The acceptor side is covered by case 1 of the
    partner residue (see ``detect_hbonds_case1_vectorized``).
    """
    if not residue.hbond_donors:
        return
    detect_hbonds_case1_vectorized(detector, residue, detector._all_hba)


def detect_hbonds_case1_vectorized(detector: UnifiedInteractionDetector,
                                   residue: Residue, all_hba: List):
    """Case 1: Residue is donor, other is acceptor (vectorized with sparse angle calculation)"""
    # Flatten all (donor, h_atom) pairs from residue
    donor_h_pairs = []
    for donor, h_atoms in residue.hbond_donors:
        for h_atom in h_atoms:
            donor_h_pairs.append((donor, h_atom))

    if not donor_h_pairs or not all_hba:
        return

    # Pre-extract coordinates as numpy arrays (residue-specific)
    don_coords = detector.atom_container.get_atom_coords_array_from_atoms([pair[0] for pair in donor_h_pairs])  # [n_pairs, 3]
    h_coords = detector.atom_container.get_atom_coords_array_from_atoms([pair[1] for pair in donor_h_pairs])    # [n_pairs, 3]
    # Use cached all_hba coordinates (global, pre-computed)
    acc_coords = detector._all_hba_coords  # [n_acc, 3]

    # Vectorized distance calculation using cdist
    # dist_ad[i, j] = distance between donor i and acceptor j
    dist_ad_matrix = cdist(don_coords, acc_coords)  # [n_pairs, n_acc]

    # Filter by distance criteria
    dist_mask = (dist_ad_matrix > config.MIN_DIST) & (dist_ad_matrix < config.HBOND_DIST_MAX)

    # Get indices of pairs that passed distance filter
    pair_indices, acc_indices = np.where(dist_mask)

    if len(pair_indices) == 0:
        return

    # Sparse angle calculation: only for pairs that passed distance filter
    # Vector from H to D: don_coords - h_coords
    vec_hd = don_coords - h_coords  # [n_pairs, 3]

    # Extract only the vectors needed for angle calculation
    vec_hd_sparse = vec_hd[pair_indices]  # [N, 3]
    vec_ha_sparse = acc_coords[acc_indices] - h_coords[pair_indices]  # [N, 3]

    # Compute H-A distance from vec_ha_sparse (reusing the vector, no extra cdist needed)
    dist_ah_sparse = np.linalg.norm(vec_ha_sparse, axis=1)  # [N]

    # Compute donor angles using dot product (only for sparse pairs)
    norm_hd_sparse = np.linalg.norm(vec_hd_sparse, axis=1)  # [N]
    norm_ha_sparse = dist_ah_sparse  # Reuse H-A distance as norm of vec_ha_sparse

    # Avoid division by zero
    norm_hd_safe = np.where(norm_hd_sparse == 0, 1, norm_hd_sparse)
    norm_ha_safe = np.where(norm_ha_sparse == 0, 1, norm_ha_sparse)

    # Dot product for donor angle (D-H···A)
    dot_product_sparse = np.sum(vec_ha_sparse * vec_hd_sparse, axis=1)  # [N]

    cos_angle_sparse = dot_product_sparse / (norm_hd_safe * norm_ha_safe)
    cos_angle_sparse = np.clip(cos_angle_sparse, -1.0, 1.0)  # Clip to avoid numerical errors
    angle_sparse = np.degrees(np.arccos(cos_angle_sparse))  # [N]

    # Filter by donor angle criteria
    angle_mask_sparse = angle_sparse > config.HBOND_DON_ANGLE_MIN

    # Get final valid indices after donor angle filter
    valid_pair_indices = pair_indices[angle_mask_sparse]
    valid_acc_indices = acc_indices[angle_mask_sparse]
    valid_angles = angle_sparse[angle_mask_sparse]
    valid_dist_ah = dist_ah_sparse[angle_mask_sparse]

    if len(valid_pair_indices) == 0:
        return

    # Acceptor angle calculation (H···A-Y)
    # For each valid pair, compute the angle between H->A vector and A->Y vector
    # Y is the atom covalently bonded to the acceptor
    if detector._hba_y_coords is not None:
        # Get Y atom coordinates for the valid acceptor indices
        y_coords_sparse = detector._hba_y_coords[valid_acc_indices]  # [N, 3]
        hyb_sparse = detector._hba_hybridization[valid_acc_indices]  # [N]

        # Vector from A to H (reverse of vec_ha)
        vec_ah_sparse = -vec_ha_sparse[angle_mask_sparse]  # [N, 3]
        # Vector from A to Y
        vec_ay_sparse = y_coords_sparse - acc_coords[valid_acc_indices]  # [N, 3]

        # Compute acceptor angle
        norm_ah_sparse = np.linalg.norm(vec_ah_sparse, axis=1)
        norm_ay_sparse = np.linalg.norm(vec_ay_sparse, axis=1)

        norm_ah_safe = np.where(norm_ah_sparse == 0, 1, norm_ah_sparse)
        norm_ay_safe = np.where(norm_ay_sparse == 0, 1, norm_ay_sparse)

        dot_acc_sparse = np.sum(vec_ah_sparse * vec_ay_sparse, axis=1)
        cos_acc_sparse = dot_acc_sparse / (norm_ah_safe * norm_ay_safe)
        cos_acc_sparse = np.clip(cos_acc_sparse, -1.0, 1.0)
        acc_angle_sparse = np.degrees(np.arccos(cos_acc_sparse))  # [N]

        # Apply hybridization-specific acceptor angle thresholds
        # sp2 acceptors (e.g., C=O carbonyl): H···A-Y > 90°
        # sp3 acceptors (e.g., -OH hydroxyl): H···A-Y > 100°
        # Default: H···A-Y > 90°
        acc_angle_mask = np.ones(len(acc_angle_sparse), dtype=bool)
        sp3_mask = hyb_sparse == 3
        sp2_mask = hyb_sparse == 2
        acc_angle_mask[sp3_mask] = acc_angle_sparse[sp3_mask] > config.HBOND_ACC_ANGLE_SP3_MIN
        acc_angle_mask[sp2_mask] = acc_angle_sparse[sp2_mask] > config.HBOND_ACC_ANGLE_SP2_MIN
        # Default (sp, unknown): use default threshold
        default_mask = ~(sp3_mask | sp2_mask)
        acc_angle_mask[default_mask] = acc_angle_sparse[default_mask] > config.HBOND_ACC_ANGLE_MIN

        # Apply acceptor angle filter
        valid_pair_indices = valid_pair_indices[acc_angle_mask]
        valid_acc_indices = valid_acc_indices[acc_angle_mask]
        valid_angles = valid_angles[acc_angle_mask]
        valid_dist_ah = valid_dist_ah[acc_angle_mask]

    if len(valid_pair_indices) == 0:
        return

    # Process only valid pairs
    for i, (pair_idx, acc_idx) in enumerate(zip(valid_pair_indices, valid_acc_indices)):
        donor, h_atom = donor_h_pairs[pair_idx]
        hba = all_hba[acc_idx]

        # Skip if same residue (unless it's a ligand)
        if detector._should_skip_interaction(residue, donor, hba):
            continue

        dist_ad = dist_ad_matrix[pair_idx, acc_idx]
        dist_ah = valid_dist_ah[i]
        angle = valid_angles[i]

        # Three-level strength classification
        if dist_ad < config.HBOND_STRONG_DIST and angle > config.HBOND_STRONG_ANGLE:
            htype = 'strong'
        elif dist_ad < config.HBOND_MODERATE_DIST and angle > config.HBOND_MODERATE_ANGLE:
            htype = 'moderate'
        else:
            htype = 'weak'

        interaction = Interaction(
            type='hbond',
            res_a_name=donor.resname,
            res_a_chain=donor.chain,
            res_a_num=donor.resnum,
            res_b_name=hba.resname,
            res_b_chain=hba.chain,
            res_b_num=hba.resnum,
            atom_a_name=donor.atom_name,
            atom_a_idx=donor.idx,
            atom_b_name=hba.atom_name,
            atom_b_idx=hba.idx,
            distance=dist_ad,
            angle=angle,
            details={
                'h_atom': h_atom.atom_name,
                'h_idx': h_atom.idx,
                'dist_ah': dist_ah,
                'type': htype,
                'donor_idx': donor.idx,
                'acceptor_idx': hba.idx
            },
            objs={'donor': donor, 'h_atom': h_atom, 'acceptor': hba}
        )
        detector.interactions['hbond'].append(interaction)
