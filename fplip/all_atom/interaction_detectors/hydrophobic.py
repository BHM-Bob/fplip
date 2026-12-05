"""Hydrophobic contact detection.

Extracted from ``UnifiedInteractionDetector._detect_hydrophobic``; the detector
instance is passed in explicitly so the code can also be exercised standalone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.distance import cdist

from fplip.all_atom.interaction_container import Interaction
from fplip.basic import config

if TYPE_CHECKING:
    from fplip.all_atom.interaction_detector import UnifiedInteractionDetector
    from fplip.all_atom.residue import Residue


def detect_hydrophobic(detector: UnifiedInteractionDetector, residue: Residue):
    """Detect hydrophobic interactions

    Optimized: Uses vectorized numpy operations and pre-computed masks
    for fast distance calculations without euclidean3d calls.
    """
    if not residue.hydrophobic_atoms:
        return

    # Get coordinates for residue's hydrophobic atoms
    res_hydrophobic_coords = detector.atom_container.get_atom_coords_array_from_atoms(residue.hydrophobic_atoms)

    # Compute distances using cdist for better performance
    dist_matrix_hydrophobic = cdist(res_hydrophobic_coords, detector._hydrophobic_coords)

    # Apply distance filter using vectorized operations
    valid_mask = (dist_matrix_hydrophobic < config.HYDROPH_DIST_MAX) & \
                 (dist_matrix_hydrophobic > config.MIN_DIST)

    # Get indices of valid pairs
    valid_pairs = np.argwhere(valid_mask)

    # Process valid pairs
    for i, j in valid_pairs:
        atom_a = residue.hydrophobic_atoms[i]
        atom_b = detector._hydrophobic_atoms_list[j]

        # Skip if same residue (unless it's a ligand)
        if detector._should_skip_interaction(residue, atom_a, atom_b):
            continue

        # Skip if both atoms belong to the same 3~6 ring
        rings_a = detector._small_ring_atom_sets.get(atom_a.idx, set())
        rings_b = detector._small_ring_atom_sets.get(atom_b.idx, set())
        if rings_a & rings_b:  # intersection - same 3~6 ring
            continue

        # Skip if one atom is connected to the other's aromatic ring via chemical bond
        # (e.g., S attached to benzene ring - S cannot form hydrophobic interaction with ring atoms)
        # A connected to ring R means: A is not in R, but A has a neighbor atom that is in R
        # This filters out 1-3 and 1-4 invalid interaction
        if rings_b:
            neighbors_a = detector.topology.neighbors.get(atom_a.idx, set())
            ring_atoms_b = set()
            for ring_idx in rings_b:
                ring_atoms_b.update(detector._small_rings[ring_idx]['indices'])
            if neighbors_a & ring_atoms_b:
                continue
        if rings_a:
            neighbors_b = detector.topology.neighbors.get(atom_b.idx, set())
            ring_atoms_a = set()
            for ring_idx in rings_a:
                ring_atoms_a.update(detector._small_rings[ring_idx]['indices'])
            if neighbors_b & ring_atoms_a:
                continue

        interaction = Interaction(
            type='hydrophobic',
            res_a_name=atom_a.resname,
            res_a_chain=atom_a.chain,
            res_a_num=atom_a.resnum,
            res_b_name=atom_b.resname,
            res_b_chain=atom_b.chain,
            res_b_num=atom_b.resnum,
            atom_a_name=atom_a.atom_name,
            atom_a_idx=atom_a.idx,
            atom_b_name=atom_b.atom_name,
            atom_b_idx=atom_b.idx,
            distance=dist_matrix_hydrophobic[i, j],
            angle=None,
            details={
                'strength': 'strong' if dist_matrix_hydrophobic[i, j] < config.HYDROPH_DIST_STRONG else 'moderate'
            }
        )
        detector.interactions['hydrophobic'].append(interaction)
