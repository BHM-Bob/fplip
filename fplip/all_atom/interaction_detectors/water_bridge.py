"""Water bridge detection (strict H-bond based and PLIP-style).

Extracted from ``UnifiedInteractionDetector._detect_water_bridges``,
``_create_water_bridge_interaction`` and ``_detect_water_bridges_plip_style``.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.distance import cdist
from tqdm import tqdm

from fplip.all_atom.interaction_container import Interaction
from fplip.basic import config
from fplip.basic.supplemental import euclidean3d, vecangle, vector

if TYPE_CHECKING:
    from fplip.all_atom.interaction_detector import UnifiedInteractionDetector


def create_water_bridge_interaction(detector: UnifiedInteractionDetector,
                                    water_res, water_o, water_o_coords,
                                    pa_key, pa_info, pb_key, pb_info):
    """Create a water bridge interaction between two partner atoms.

    Parameters
    ----------
    water_res : Residue
        The water residue mediating the bridge
    water_o : AtomInfo
        The water oxygen atom
    water_o_coords : np.ndarray
        Coordinates of water oxygen
    pa_key, pb_key : tuple
        Partner keys: (resname, chain, resnum, atom_name, atom_idx)
    pa_info, pb_info : dict
        Partner info containing 'hbond' and 'side'
    """
    # Extract partner atom coordinates
    pa_atom = detector.atom_container[pa_key[4]]
    pb_atom = detector.atom_container[pb_key[4]]
    pa_coords = pa_atom.coords
    pb_coords = pb_atom.coords

    # Calculate distances from partners to water oxygen
    dist_aw = euclidean3d(pa_coords, water_o_coords)
    dist_bw = euclidean3d(pb_coords, water_o_coords)

    # Calculate water bridge distance (sum of both distances)
    bridge_distance = dist_aw + dist_bw

    # Calculate water angle (A-O-B angle)
    w_angle = vecangle(vector(water_o_coords, pa_coords), vector(water_o_coords, pb_coords))

    # Create interaction
    interaction = Interaction(
        type='water_bridge',
        res_a_name=pa_key[0],
        res_a_chain=pa_key[1],
        res_a_num=pa_key[2],
        res_b_name=pb_key[0],
        res_b_chain=pb_key[1],
        res_b_num=pb_key[2],
        atom_a_name=pa_key[3],
        atom_a_idx=pa_key[4],
        atom_b_name=pb_key[3],
        atom_b_idx=pb_key[4],
        distance=bridge_distance,
        angle=w_angle,
        details={
            'water_residue': water_res.resid,
            'water_atom_idx': water_o.idx,
            'distance_aw': dist_aw,
            'distance_bw': dist_bw,
        }
    )
    detector.interactions['water_bridge'].append(interaction)


def detect_water_bridges(detector: UnifiedInteractionDetector, verbose=False):
    """Detect water bridges (water mediating between two molecules)"""
    # Find water residues (sorted for deterministic ordering)
    # Skip water residues marked as distant (is_skip=True) for performance
    water_residues = {r._hash: r for r in detector.residues if r.is_water and not r.is_skip}
    if not water_residues:
        return
    # Only explicit-hydrogen H-bonds can participate in water bridges
    all_hbonds = [
        hb for hb in detector.interactions['hbond']
        if hb.objs['donor'].residue_obj.is_water or hb.objs['acceptor'].residue_obj.is_water
    ]
    res2hbonds = defaultdict(list)
    for hb in all_hbonds:
        if hb.objs['acceptor'].residue_obj._hash in water_residues:
            res2hbonds[hb.objs['acceptor'].residue_obj._hash].append(hb)
        if hb.objs['donor'].residue_obj._hash in water_residues:
            res2hbonds[hb.objs['donor'].residue_obj._hash].append(hb)
    for water_res in water_residues.values():
        # all H-bonds involving this water residue
        water_hbonds = res2hbonds[water_res._hash]
        # Check if water bridges two different residues
        if len(water_hbonds) >= 2:
            # Build partner info with atom-level keys to handle ligand internal water bridges
            partner_info = {}
            for hb in water_hbonds:
                # res_a side (if not water)
                if hb.res_a_name != water_res.resname:
                    key = (hb.res_a_name, hb.res_a_chain, hb.res_a_num, hb.atom_a_name, hb.atom_a_idx)
                    if key not in partner_info:
                        partner_info[key] = {'hbond': hb, 'side': 'a'}
                # res_b side (if not water)
                if hb.res_b_name != water_res.resname:
                    key = (hb.res_b_name, hb.res_b_chain, hb.res_b_num, hb.atom_b_name, hb.atom_b_idx)
                    if key not in partner_info:
                        partner_info[key] = {'hbond': hb, 'side': 'b'}

            partner_keys = list(partner_info.keys())
            if len(partner_keys) >= 2:
                # Get water oxygen atom and its coordinates
                water_o = None
                for atom in water_res.atoms:
                    if atom.atomic_num == 8:  # Oxygen
                        water_o = atom
                        break

                if water_o is None:
                    continue

                water_o_coords = water_o.coords

                # Build water bridge interactions for each pair of partners
                if len(partner_keys) == 2:
                    # Common case: exactly 2 partners
                    pa_key, pb_key = partner_keys
                    create_water_bridge_interaction(
                        detector, water_res, water_o, water_o_coords,
                        pa_key, partner_info[pa_key],
                        pb_key, partner_info[pb_key]
                    )
                else:
                    # Rare case: more than 2 partners, use combinations
                    import itertools
                    for pa_key, pb_key in itertools.combinations(partner_keys, 2):
                        create_water_bridge_interaction(
                            detector, water_res, water_o, water_o_coords,
                            pa_key, partner_info[pa_key],
                            pb_key, partner_info[pb_key]
                        )


def detect_water_bridges_plip_style(detector: UnifiedInteractionDetector,
                                    verbose: bool = False):
    """Detect water bridges using PLIP-style distance+angle criteria

    This method implements the PLIP water bridge detection approach:
    - Acceptor-water: distance check only (2.5-4.1 Å)
    - Donor-water: distance + angle check
    - Water bridge: same water molecule mediates between two residues
    - Water angle: calculated using donor hydrogen (A-O-H_donor)

    Results are stored in 'water_bridge_possible' to distinguish from
    the stricter H-bond-based water_bridge detection.

    Fully vectorized implementation:
    1. Pre-extract all coordinates (waters, acceptors, donors+Hs)
    2. Batch distance calculations using cdist
    3. Batch angle calculations using vectorized dot product
    4. Mask filtering for efficient pair identification

    Note: All arrays are sorted by atom indices for deterministic behavior.
    """
    # Find water residues and extract oxygen atoms (sorted for deterministic ordering)
    # Skip water residues marked as distant (is_skip=True) for performance
    water_residues = sorted([r for r in detector.residues if r.is_water and not r.is_skip],
                            key=lambda r: (r.chain, r.resnum))

    if not water_residues:
        return

    # Extract water oxygen atoms and coordinates
    water_objects = []  # List of (water_res, water_o_atom)
    water_o_coords_list = []
    for water_res in water_residues:
        for atom in water_res.atoms:
            if atom.atomic_num == 8:  # Oxygen
                water_objects.append((water_res, atom))
                water_o_coords_list.append(atom.coords)
                break

    if not water_objects:
        return

    water_o_coords = np.array(water_o_coords_list)  # [n_water, 3]

    # Get all H-bond acceptors
    all_hba = detector._all_hba  # Already cached in _precompute_cached_data
    if not all_hba:
        return

    acc_coords = detector._all_hba_coords  # [n_acc, 3], cached

    # Get all H-bond donors with hydrogens
    # Use cached _all_hbd_pairs which contains (donor, h_atom) tuples
    if not detector._all_hbd_pairs:
        # Fallback: build from atom_props if not cached
        donor_h_pairs = []
        for donor_idx, h_indices in detector.sites.donors_by_atom.items():
            if h_indices:
                first_h_idx = sorted(h_indices)[0]
                donor = detector.atom_container[donor_idx]
                h_atom = detector.atom_container[first_h_idx]
                donor_h_pairs.append((donor, h_atom))
    else:
        donor_h_pairs = detector._all_hbd_pairs

    if not donor_h_pairs:
        return

    don_coords = detector._all_hbd_don_coords  # [n_don, 3], cached
    don_h_coords = detector._all_hbd_h_coords   # [n_don, 3], cached

    # Build residue identity lookup for self-filtering
    # water_res_idx -> set of (resname, chain, resnum)
    water_res_identities = []
    for water_res, _ in water_objects:
        water_res_identities.append((water_res.resname, water_res.chain, water_res.resnum))

    # Batch distance calculation: water oxygens vs all acceptors
    # dist_aw[water_i, acc_j] = distance between water_i oxygen and acceptor_j
    dist_aw_matrix = cdist(water_o_coords, acc_coords)

    # Batch distance calculation: water oxygens vs all donors
    # dist_dw[water_i, don_j] = distance between water_i oxygen and donor_j
    dist_dw_matrix = cdist(water_o_coords, don_coords)

    # Filter by distance criteria for acceptors
    acc_dist_mask = (dist_aw_matrix >= config.WATER_BRIDGE_MINDIST) & \
                    (dist_aw_matrix <= config.WATER_BRIDGE_MAXDIST)

    # Filter by distance criteria for donors
    don_dist_mask = (dist_dw_matrix >= config.WATER_BRIDGE_MINDIST) & \
                    (dist_dw_matrix <= config.WATER_BRIDGE_MAXDIST)

    # Sparse donor angle calculation (D-H···O)
    # Only calculate angles for pairs that passed distance filter
    vec_dh = don_coords - don_h_coords  # [n_don, 3]

    # Get indices of pairs that passed distance filter
    water_indices, don_indices = np.where(don_dist_mask)

    if len(water_indices) == 0:
        return

    # Extract only the vectors needed for angle calculation
    vec_dh_sparse = vec_dh[don_indices]  # [N, 3]
    vec_do_sparse = water_o_coords[water_indices] - don_coords[don_indices]  # [N, 3]

    # Compute donor angles using dot product (only for sparse pairs)
    norm_dh_sparse = np.linalg.norm(vec_dh_sparse, axis=1)  # [N]
    norm_do_sparse = np.linalg.norm(vec_do_sparse, axis=1)  # [N]

    # Avoid division by zero
    norm_dh_safe = np.where(norm_dh_sparse == 0, 1, norm_dh_sparse)
    norm_do_safe = np.where(norm_do_sparse == 0, 1, norm_do_sparse)

    # Dot product
    dot_dh_do_sparse = np.sum(vec_do_sparse * vec_dh_sparse, axis=1)  # [N]

    cos_d_angle_sparse = dot_dh_do_sparse / (norm_dh_safe * norm_do_safe)
    cos_d_angle_sparse = np.clip(cos_d_angle_sparse, -1.0, 1.0)
    d_angle_sparse = np.degrees(np.arccos(cos_d_angle_sparse))  # [N]

    # Filter by donor angle
    don_angle_mask_sparse = d_angle_sparse > config.WATER_BRIDGE_THETA_MIN

    # Create full angle matrix for compatibility with downstream code
    # Initialize with zeros and fill in calculated values
    d_angle_matrix = np.zeros((len(water_objects), len(donor_h_pairs)))
    valid_indices = np.where(don_angle_mask_sparse)[0]
    for idx in valid_indices:
        w_idx = water_indices[idx]
        d_idx = don_indices[idx]
        d_angle_matrix[w_idx, d_idx] = d_angle_sparse[idx]

    # Combined donor mask (full matrix for compatibility)
    don_valid_mask = np.zeros((len(water_objects), len(donor_h_pairs)), dtype=bool)
    for idx in valid_indices:
        w_idx = water_indices[idx]
        d_idx = don_indices[idx]
        don_valid_mask[w_idx, d_idx] = True

    # Find valid water-acc-don combinations using broadcasting
    # For each water, get valid acceptors and donors
    for water_idx in tqdm(range(len(water_objects)), desc="Detecting PLIP style water bridges",
                          disable=not verbose, leave=False):
        water_res, water_o = water_objects[water_idx]
        water_o_coord = water_o_coords[water_idx]
        water_identity = water_res_identities[water_idx]

        # Get valid acceptors for this water
        valid_acc_indices = np.where(acc_dist_mask[water_idx])[0]

        # Get valid donors for this water
        valid_don_indices = np.where(don_valid_mask[water_idx])[0]

        if len(valid_acc_indices) == 0 or len(valid_don_indices) == 0:
            continue

        # Pre-compute acceptor coords for this water
        acc_coords_water = acc_coords[valid_acc_indices]  # [n_valid_acc, 3]
        dist_aw_valid = dist_aw_matrix[water_idx, valid_acc_indices]  # [n_valid_acc]

        # Pre-compute donor data for this water (only need hydrogen coords for water angle)
        don_h_coords_water = don_h_coords[valid_don_indices]  # [n_valid_don, 3]
        dist_dw_valid = dist_dw_matrix[water_idx, valid_don_indices]  # [n_valid_don]
        d_angle_valid = d_angle_matrix[water_idx, valid_don_indices]  # [n_valid_don]

        # Sparse water angle calculation (A-O-H_donor)
        # For each acc-don pair, calculate angle between A-O and H_donor-O vectors
        # Only compute angles for pairs that will be checked
        vec_ao = acc_coords_water - water_o_coord  # [n_valid_acc, 3]
        vec_ho = don_h_coords_water - water_o_coord  # [n_valid_don, 3]

        # Compute norms for all vectors first (needed for angle calculation)
        norm_ao = np.linalg.norm(vec_ao, axis=1)  # [n_valid_acc]
        norm_ho = np.linalg.norm(vec_ho, axis=1)  # [n_valid_don]

        # Create all combinations of acc-don pairs using broadcasting
        # For sparse calculation, we compute the full angle matrix but it's now
        # [n_valid_acc, n_valid_don] which is much smaller than original [n_acc, n_don]
        # where n_acc/n_don are the global counts
        vec_ao_expanded = vec_ao[:, np.newaxis, :]  # [n_valid_acc, 1, 3]
        vec_ho_expanded = vec_ho[np.newaxis, :, :]  # [1, n_valid_don, 3]

        norm_ao_expanded = norm_ao[:, np.newaxis]  # [n_valid_acc, 1]
        norm_ho_expanded = norm_ho[np.newaxis, :]  # [1, n_valid_don]

        norm_ao_safe = np.where(norm_ao_expanded == 0, 1, norm_ao_expanded)
        norm_ho_safe = np.where(norm_ho_expanded == 0, 1, norm_ho_expanded)

        dot_ao_ho = np.sum(vec_ao_expanded * vec_ho_expanded, axis=2)  # [n_valid_acc, n_valid_don]

        cos_w_angle = dot_ao_ho / (norm_ao_safe * norm_ho_safe)
        cos_w_angle = np.clip(cos_w_angle, -1.0, 1.0)
        w_angle_matrix = np.degrees(np.arccos(cos_w_angle))  # [n_valid_acc, n_valid_don]

        # Filter by water angle criteria
        w_angle_mask = (w_angle_matrix > config.WATER_BRIDGE_OMEGA_MIN) & \
                       (w_angle_matrix < config.WATER_BRIDGE_OMEGA_MAX)

        # Get all valid combinations
        valid_combinations = np.argwhere(w_angle_mask)

        for acc_offset, don_offset in valid_combinations:
            acc_idx = valid_acc_indices[acc_offset]
            don_idx = valid_don_indices[don_offset]

            acc = all_hba[acc_idx]
            don, _ = donor_h_pairs[don_idx]

            # Skip if same residue (water's own atoms already filtered, but check partners)
            acc_identity = (acc.resname, acc.chain, acc.resnum)
            don_identity = (don.resname, don.chain, don.resnum)

            if acc_identity == water_identity or don_identity == water_identity:
                continue

            dist_aw = float(dist_aw_valid[acc_offset])
            dist_dw = float(dist_dw_valid[don_offset])
            d_angle = float(d_angle_valid[don_offset])
            w_angle = float(w_angle_matrix[acc_offset, don_offset])

            # is_donor_a = False since acc is acceptor, don is donor
            is_donor_a = False

            interaction = Interaction(
                type='water_bridge_possible',
                res_a_name=acc.resname,
                res_a_chain=acc.chain,
                res_a_num=acc.resnum,
                res_b_name=don.resname,
                res_b_chain=don.chain,
                res_b_num=don.resnum,
                atom_a_name=acc.atom_name,
                atom_a_idx=acc.idx,
                atom_b_name=don.atom_name,
                atom_b_idx=don.idx,
                distance=dist_aw + dist_dw,
                angle=w_angle,
                details={
                    'distance_aw': dist_aw,
                    'distance_dw': dist_dw,
                    'd_angle': d_angle,
                    'w_angle': w_angle,
                    'water_residue': water_res.resid,
                    'water_atom_idx': water_o.idx,  # Add water oxygen atom index for visualization
                    'is_donor_a': is_donor_a,
                    'protisdon': True
                }
            )
            detector.interactions['water_bridge_possible'].append(interaction)
