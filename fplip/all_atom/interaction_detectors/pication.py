"""Pi-cation detection.

Extracted from ``UnifiedInteractionDetector._detect_pication``.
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


def detect_pication(detector: UnifiedInteractionDetector, residue: Residue):
    """Detect pi-cation interactions using vectorized calculations.

    Geometric criteria:
    - Distance: < PICATION_DIST_MAX (6.0 Å)
    - Offset: < PICATION_OFFSET_MAX (1.5 Å)
      Offset is the distance from the projection of the charge onto the ring plane
      to the ring center. This ensures the charge is positioned above the ring face.
    - Strength classification: offset < PICATION_OFFSET_STRONG (1.0 Å) → 'strong'

    Optimized: Uses pre-computed data and vectorized numpy operations
    for distance and offset calculations.
    """
    if not (residue.rings or residue.pos_charged):
        return

    all_rings = detector.sites.ring_views
    all_pos = detector.get_pos_charged()

    if not all_rings or not all_pos:
        return

    # Use pre-computed aromatic ring data (cached in _precompute_cached_data)
    aromatic_rings = detector._aromatic_rings
    if not aromatic_rings:
        return

    # # Use pre-computed filtered ring centers (aromatic only)
    # ring_centers = self._all_ring_centers[self._aromatic_ring_mask]

    # Case 1: Residue has ring, other has positive charge
    if residue.rings:
        res_aromatic_rings = [r for r in residue.rings if r.get('is_aromatic', False)]
        if res_aromatic_rings and all_pos:
            res_ring_centers = np.array([r['center'] for r in res_aromatic_rings])

            # Use pre-computed positive charge coordinates (cached in _precompute_cached_data)
            pos_coords = detector._pos_coords

            # Vectorized distance calculation using cdist
            dist_matrix = cdist(res_ring_centers, pos_coords)

            # Filter by distance
            valid_dist_mask = dist_matrix < config.PICATION_DIST_MAX
            valid_indices = np.argwhere(valid_dist_mask)

            for i, j in valid_indices:
                ring = res_aromatic_rings[i]
                pos_atom = all_pos[j]

                # Skip if same residue
                atom_a = detector.atom_container[ring['indices'][0]]
                if detector._should_skip_interaction(residue, atom_a, pos_atom):
                    continue

                distance = float(dist_matrix[i, j])

                # Calculate offset: projection of charge onto ring plane to ring center
                vec = pos_atom.coords - ring['center']
                proj_dist = np.dot(vec, ring['normal'])
                proj = pos_atom.coords - proj_dist * ring['normal']
                offset = np.linalg.norm(proj - ring['center'])

                if offset >= config.PICATION_OFFSET_MAX:
                    continue

                # Strength classification based on offset
                strength = 'strong' if offset < config.PICATION_OFFSET_STRONG else 'moderate'

                interaction = Interaction(
                    type='pication',
                    res_a_name=atom_a.resname,
                    res_a_chain=atom_a.chain,
                    res_a_num=atom_a.resnum,
                    res_b_name=pos_atom.resname,
                    res_b_chain=pos_atom.chain,
                    res_b_num=pos_atom.resnum,
                    atom_a_name='RING',
                    atom_a_idx=ring['indices'][0],
                    atom_b_name=pos_atom.atom_name,
                    atom_b_idx=pos_atom.idx,
                    distance=distance,
                    angle=None,
                    details={'ring_center': ring['center'], 'offset': float(offset), 'strength': strength}
                )
                detector.interactions['pication'].append(interaction)
