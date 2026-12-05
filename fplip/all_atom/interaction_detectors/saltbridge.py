"""Salt bridge detection.

Extracted from ``UnifiedInteractionDetector._detect_saltbridges``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fplip.all_atom.interaction_container import Interaction
from fplip.basic import config

if TYPE_CHECKING:
    from fplip.all_atom.interaction_detector import UnifiedInteractionDetector
    from fplip.all_atom.residue import Residue


def detect_saltbridges(detector: UnifiedInteractionDetector, residue: Residue):
    """Detect salt bridges between charged residues using vectorized distance calculation.

    Uses pre-computed grouped charged atoms and charge centers:
    1. residue.pos_charged_groups (this residue's functional groups)
    2. detector._neg_grouped_* (all residues' negative functional groups)

    Vectorized distance calculation: computes all distances at once using NumPy.

    NOTE: Each functional group pair generates only ONE salt bridge record.
    For example, if ARG's guanidinium group interacts with ASP's carboxylate group,
    only one salt bridge is recorded (not multiple atom-pair salt bridges).
    This aligns with the chemical reality that salt bridges are interactions between
    charge centers, not individual atoms.
    """
    if not (residue.pos_charged or residue.neg_charged):
        return

    # Only detect from positive residues to avoid duplicates
    # Each functional group pair should generate only one salt bridge
    if residue.pos_charged and residue.pos_charged_groups and len(detector._neg_grouped_centers) > 0:
        for pos_key, (pos_atoms, pos_center) in residue.pos_charged_groups.items():
            # Vectorized distance calculation (all at once)
            distances = np.linalg.norm(detector._neg_grouped_centers - pos_center, axis=1)

            # Find all pairs within distance threshold
            valid_indices = np.where(distances < config.SALTBRIDGE_DIST_MAX)[0]

            for idx in valid_indices:
                neg_atoms = detector._neg_grouped_atoms[idx]
                neg_key = detector._neg_grouped_keys[idx]
                distance = distances[idx]

                # Get representative atoms for residue/atom identification
                pos_atom = pos_atoms[0]
                neg_atom = neg_atoms[0]

                # Skip if same residue (unless it's a ligand) - consistent with other interaction types
                if detector._should_skip_interaction(residue, pos_atom, neg_atom):
                    continue

                interaction = Interaction(
                    type='saltbridge',
                    res_a_name=pos_atom.resname,
                    res_a_chain=pos_atom.chain,
                    res_a_num=pos_atom.resnum,
                    res_b_name=neg_atom.resname,
                    res_b_chain=neg_atom.chain,
                    res_b_num=neg_atom.resnum,
                    atom_a_name=pos_atom.atom_name,
                    atom_a_idx=pos_atom.idx,
                    atom_b_name=neg_atom.atom_name,
                    atom_b_idx=neg_atom.idx,
                    distance=float(distance),
                    angle=None,
                    details={
                        'charge_type': 'pos-neg',
                        'positive_atoms': [a.idx for a in pos_atoms],
                        'negative_atoms': [a.idx for a in neg_atoms],
                        'positive_group_key': str(pos_key),
                        'negative_group_key': str(neg_key)
                    }
                )
                detector.interactions['saltbridge'].append(interaction)
