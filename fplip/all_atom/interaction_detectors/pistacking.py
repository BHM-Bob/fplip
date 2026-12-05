"""Pi-stacking detection.

Extracted from ``UnifiedInteractionDetector._detect_pistacking``.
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


def detect_pistacking(detector: UnifiedInteractionDetector, residue: Residue):
    """Detect pi-stacking interactions using vectorized calculations.

    Optimized: Uses pre-computed ring data and vectorized numpy operations
    for distance, angle, and offset calculations.
    """
    if not residue.rings:
        return

    all_rings = detector.sites.ring_views
    if not all_rings:
        return

    # Pre-compute residue ring data
    res_ring_centers = np.array([r['center'] for r in residue.rings])
    res_ring_normals = np.array([r['normal'] for r in residue.rings])

    # Use pre-computed all rings data (cached in _precompute_cached_data)
    all_ring_centers = detector._all_ring_centers
    all_ring_normals = detector._all_ring_normals

    # Vectorized distance calculation using cdist
    dist_matrix = cdist(res_ring_centers, all_ring_centers)

    # Filter by distance
    valid_dist_mask = dist_matrix <= config.PISTACK_DIST_MAX

    # Vectorized angle calculation between normals
    # dot_products[i, j] = dot(res_ring_normals[i], all_ring_normals[j])
    dot_products = np.sum(res_ring_normals[:, np.newaxis, :] *
                          all_ring_normals[np.newaxis, :, :], axis=2)
    angles = np.arccos(np.clip(dot_products, -1.0, 1.0)) * 180 / np.pi

    # Determine stacking type
    parallel_mask = (angles < config.PISTACK_ANG_DEV) | (angles > (180 - config.PISTACK_ANG_DEV))
    perp_mask = ((90 - config.PISTACK_ANG_DEV) < angles) & (angles < (90 + config.PISTACK_ANG_DEV))
    valid_angle_mask = parallel_mask | perp_mask

    # Combined mask
    valid_mask = valid_dist_mask & valid_angle_mask

    # Get valid pairs
    valid_indices = np.argwhere(valid_mask)

    for i, j in valid_indices:
        ring_a = residue.rings[i]
        ring_b = all_rings[j]

        # Skip rings belonging to the same pi system.
        # Two rings that share any atom are the same ring (identical indices),
        # or a fused system and one of its sub-rings (e.g. the merged 13-atom
        # ring of a purine and its 5/6-membered components). A pi system cannot
        # stack on itself, so these pairs are geometrically degenerate
        # (centers nearly coincide, normals parallel) and must be dropped.
        if not frozenset(ring_a['indices']).isdisjoint(ring_b['indices']):
            continue

        # Get representative atoms
        atom_a = detector.atom_container[ring_a['indices'][0]]
        atom_b = detector.atom_container[ring_b['indices'][0]]

        # Skip if same residue
        if detector._should_skip_interaction(residue, atom_a, atom_b):
            continue

        distance = float(dist_matrix[i, j])
        angle = float(angles[i, j])

        # Determine type
        if angle < config.PISTACK_ANG_DEV or angle > (180 - config.PISTACK_ANG_DEV):
            ptype = 'parallel'
        else:
            ptype = 'perpendicular'

        # Calculate offset (vectorized projection)
        # Project ring A center onto ring B plane
        vec_ab = ring_a['center'] - ring_b['center']
        proj_dist = np.dot(vec_ab, ring_b['normal'])
        proj1 = ring_a['center'] - proj_dist * ring_b['normal']
        offset1 = np.linalg.norm(proj1 - ring_b['center'])

        # Project ring B center onto ring A plane
        vec_ba = ring_b['center'] - ring_a['center']
        proj_dist = np.dot(vec_ba, ring_a['normal'])
        proj2 = ring_b['center'] - proj_dist * ring_a['normal']
        offset2 = np.linalg.norm(proj2 - ring_a['center'])

        offset = min(offset1, offset2)

        if offset > config.PISTACK_OFFSET_MAX:
            continue

        interaction = Interaction(
            type='pistacking',
            res_a_name=atom_a.resname,
            res_a_chain=atom_a.chain,
            res_a_num=atom_a.resnum,
            res_b_name=atom_b.resname,
            res_b_chain=atom_b.chain,
            res_b_num=atom_b.resnum,
            atom_a_name='RING',
            atom_a_idx=ring_a['indices'][0],
            atom_b_name='RING',
            atom_b_idx=ring_b['indices'][0],
            distance=distance,
            angle=angle,
            details={
                'type': ptype,
                'offset': float(offset),
                'ring_center': ring_a['center'],
                'ring_a_atoms': ring_a['indices'],
                'ring_b_atoms': ring_b['indices']
            }
        )
        detector.interactions['pistacking'].append(interaction)
