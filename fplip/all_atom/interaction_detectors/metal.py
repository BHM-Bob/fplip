"""Metal coordination detection and geometry grading.

Extracted from ``UnifiedInteractionDetector._detect_metal``,
``_analyze_metal_geometry``, ``_classify_ionic_metal`` and
``_copy_metal_interaction``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import TYPE_CHECKING, List

import numpy as np
from scipy.spatial.distance import cdist

from fplip.all_atom.interaction_container import Interaction
from fplip.basic import config
from fplip.basic.logger import logger

if TYPE_CHECKING:
    from fplip.all_atom.interaction_detector import UnifiedInteractionDetector
    from fplip.all_atom.residue import Residue


def detect_metal(detector: UnifiedInteractionDetector, residue: Residue):
    """Detect metal complexation using vectorized distance calculation.

    Uses metal-specific distance thresholds:
    - Zn/Mg/Fe: 2.5 Å (tighter, avoids false positives with transition metals)
    - K: 3.2 Å (looser, avoids false negatives for larger K+ ion)
    - Other metals: 3.0 Å (default)

    Optimized: Uses pre-computed coordinates and vectorized numpy operations
    for distance calculations instead of individual euclidean3d calls.
    """
    if not (residue.metal_atoms or residue.metal_binding_atoms):
        return

    all_metals = detector.get_metals()
    all_binding = detector.get_metal_binding()

    # Early return if no metals or binding atoms in structure
    if not all_metals or not all_binding:
        return

    # Use pre-computed coordinates (cached in _precompute_cached_data)
    # metals_coords = detector._metals_coords
    binding_coords = detector._binding_coords

    # Case 1: Residue is metal
    if residue.metal_atoms:
        res_metals_coords = detector.atom_container.get_atom_coords_array_from_atoms(residue.metal_atoms)

        # Vectorized distance calculation using cdist
        dist_matrix = cdist(res_metals_coords, binding_coords)

        # Use most permissive threshold for initial vectorized filter
        valid_mask = dist_matrix < config.METAL_DIST_MAX_K
        valid_indices = np.argwhere(valid_mask)

        for i, j in valid_indices:
            metal = residue.metal_atoms[i]
            binding = all_binding[j]

            # Apply element-specific distance threshold
            dist_threshold = config.METAL_DIST_THRESHOLDS_BY_Z.get(
                metal.atomic_num, config.METAL_DIST_MAX)
            distance = float(dist_matrix[i, j])
            if distance >= dist_threshold:
                continue

            # Skip if same residue (unless it's a ligand)
            if detector._should_skip_interaction(residue, metal, binding):
                continue

            interaction = Interaction(
                type='metal',
                res_a_name=metal.resname,
                res_a_chain=metal.chain,
                res_a_num=metal.resnum,
                res_b_name=binding.resname,
                res_b_chain=binding.chain,
                res_b_num=binding.resnum,
                atom_a_name=metal.atom_name,
                atom_a_idx=metal.idx,
                atom_b_name=binding.atom_name,
                atom_b_idx=binding.idx,
                distance=distance,
                angle=None,
                details={}
            )
            detector.interactions['metal'].append(interaction)


def analyze_metal_geometry(detector: UnifiedInteractionDetector):
    """Grade metal coordination geometry and split metal / metal_possible.

    This method performs post-processing on detected metal interactions:
    1. Groups metal interactions by metal ion
    2. For each metal with >= 2 ligands, calculates all ligand-metal-ligand angles
    3. Matches observed angles against ideal geometry templates
    4. Computes RMS deviation from the best-matching template
    5. Interactions with RMS > METAL_GEOM_RMS_MAX are moved to 'metal_possible'
    6. Remaining interactions are annotated with geometry information

    Ideal geometry templates (angles in degrees):
    - Linear (CN=2): 180
    - Trigonal planar (CN=3): 120
    - Tetrahedral (CN=4): 109.5
    - Trigonal bipyramidal (CN=5): 90, 120, 180
    - Octahedral (CN=6): 90, 180

    This is a post-processing step that uses real-time coordinates,
    making it fully compatible with MD trajectory analysis.
    """
    metal_inters = detector.interactions.get('metal', [])
    if not metal_inters:
        return

    # Step 1: Group interactions by metal ion (atom_a_idx is the metal)
    metal_groups = defaultdict(list)
    for inter in metal_inters:
        metal_groups[inter.atom_a_idx].append(inter)

    # Carboxylate O -> group id.  The two O atoms of one carboxylate are a
    # single chelate; their O-M-O bite angle must not be scored against an
    # ideal polyhedron (it is ~55-60 degrees by construction).
    carboxylate_group = {}
    for group in detector.chemical_groups:
        if group.kind == 'carboxylate':
            for o_idx in group.state.get('o', ()):
                carboxylate_group[o_idx] = group.gid

    # Ideal geometry templates: coordination_number -> list of ideal angles
    # For each CN, generate all unique ligand-metal-ligand angles
    geometry_templates = {
        2: [180.0],  # Linear: 1 angle
        3: [120.0, 120.0, 120.0],  # Trigonal planar: 3 angles
        4: [109.5, 109.5, 109.5, 109.5, 109.5, 109.5],  # Tetrahedral: 6 angles
        5: [90.0, 90.0, 90.0, 90.0,  # Trigonal bipyramidal: equatorial-equatorial (4)
            120.0, 120.0, 120.0,  # equatorial-equatorial (3)
            90.0, 90.0, 90.0, 90.0, 90.0, 90.0,  # axial-equatorial (6)
            180.0, 180.0],  # axial-axial (2)
        6: [90.0] * 12 + [180.0] * 3,  # Octahedral: 12 cis (90°) + 3 trans (180°)
    }

    geometry_names = {
        2: 'linear',
        3: 'trigonal_planar',
        4: 'tetrahedral',
        5: 'trigonal_bipyramidal',
        6: 'octahedral',
    }

    confirmed = []
    possible = []

    for metal_idx, interactions in metal_groups.items():
        # Ionic metals (Na/Mg/K/Ca) have flexible, irregular coordination;
        # grade by CN/distance/BVS instead of ideal-polyhedron RMS.
        if detector.atom_container[metal_idx].atomic_num in config.IONIC_METAL_ELEMENTS:
            ionic_confirmed, ionic_possible = classify_ionic_metal(
                detector, metal_idx, interactions)
            confirmed.extend(ionic_confirmed)
            possible.extend(ionic_possible)
            continue

        n_ligands = len(interactions)
        if n_ligands < 2:
            # Single-ligand metals: no geometry to check, keep as confirmed
            for inter in interactions:
                confirmed.append(inter)
            continue

        # Get metal coordinates
        metal_atom = detector.atom_container[metal_idx]
        metal_coords = metal_atom.coords

        # Get ligand atom coordinates
        ligand_coords = []
        ligand_idxs = []
        for inter in interactions:
            ligand_atom = detector.atom_container[inter.atom_b_idx]
            ligand_coords.append(ligand_atom.coords)
            ligand_idxs.append(inter.atom_b_idx)
        ligand_coords = np.array(ligand_coords, dtype=np.float64)

        # Calculate all unique ligand-metal-ligand angles
        observed_angles = []
        for i in range(n_ligands):
            for j in range(i + 1, n_ligands):
                # Skip the chelate bite angle of one carboxylate
                if (ligand_idxs[i] in carboxylate_group
                        and carboxylate_group.get(ligand_idxs[i])
                        == carboxylate_group.get(ligand_idxs[j])):
                    continue
                vec_i = ligand_coords[i] - metal_coords
                vec_j = ligand_coords[j] - metal_coords
                norm_i = np.linalg.norm(vec_i)
                norm_j = np.linalg.norm(vec_j)
                if norm_i == 0 or norm_j == 0:
                    continue
                cos_angle = np.dot(vec_i, vec_j) / (norm_i * norm_j)
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.degrees(np.arccos(cos_angle))
                observed_angles.append(angle)

        if not observed_angles:
            for inter in interactions:
                confirmed.append(inter)
            continue

        observed_angles = np.array(observed_angles, dtype=np.float64)
        observed_sorted = np.sort(observed_angles)

        # Find best-matching geometry template
        best_rms = float('inf')
        best_geometry = None

        # Consider CN = n_ligands as primary, but also allow CN = n_ligands - 1
        # (e.g., if one ligand is very far, the effective CN might be lower)
        candidate_cns = [n_ligands]
        if n_ligands > 2:
            candidate_cns.append(n_ligands - 1)

        for cn in candidate_cns:
            if cn not in geometry_templates:
                continue
            template = np.array(geometry_templates[cn], dtype=np.float64)
            template_sorted = np.sort(template)

            # Compute RMS deviation between observed and template angles
            # If observed has more angles than template, use template size
            # If observed has fewer angles, pad template
            min_len = min(len(observed_sorted), len(template_sorted))
            if min_len == 0:
                continue
            rms = np.sqrt(np.mean((observed_sorted[:min_len] - template_sorted[:min_len]) ** 2))
            if rms < best_rms:
                best_rms = rms
                best_geometry = geometry_names.get(cn, f'cn_{cn}')

        # Classify based on RMS deviation
        if best_rms <= config.METAL_GEOM_RMS_MAX:
            # Good geometry: keep as confirmed with geometry annotation
            details = {
                'geometry': best_geometry,
                'geometry_rms': float(best_rms),
                'n_ligands': n_ligands,
            }
            for inter in interactions:
                confirmed.append(copy_metal_interaction(
                    inter, 'metal', dict(details)))
        else:
            # Poor geometry: move to possible
            details = {
                'geometry': best_geometry or 'unknown',
                'geometry_rms': float(best_rms),
                'n_ligands': n_ligands,
                'filter_reason': (f'geometry_rms_{best_rms:.1f}_'
                                  f'exceeds_max_{config.METAL_GEOM_RMS_MAX}'),
            }
            for inter in interactions:
                possible.append(copy_metal_interaction(
                    inter, 'metal_possible', dict(details)))

    # Update interactions
    detector.interactions['metal'] = confirmed
    detector.interactions['metal_possible'] = possible

    if possible:
        logger.info(f'  Metal geometry analysis: {len(confirmed)} confirmed, '
                   f'{len(possible)} moved to possible (geometry mismatch)')


def classify_ionic_metal(detector: UnifiedInteractionDetector, metal_idx: int,
                         interactions: List[Interaction]):
    """Grade an ionic metal by CN/distance/BVS instead of polyhedron RMS.

    Ionic metals (Na/Mg/K/Ca) have flexible and often irregular
    coordination spheres, so ideal-polyhedron matching is not chemically
    meaningful.  A metal is confirmed when its coordination number is in
    the expected range and its bond-valence sum matches the oxidation
    state; otherwise all its interactions move to ``metal_possible``.
    """
    atom = detector.atom_container[metal_idx]
    znum = atom.atomic_num
    cn = len(interactions)

    cn_range = config.METAL_CN_RANGES.get(znum)
    cn_ok = cn_range is not None and cn_range[0] <= cn <= cn_range[1]

    expected = config.METAL_OXIDATION_STATES.get(znum)
    bvs = 0.0
    n_terms = 0
    for inter in interactions:
        donor = detector.atom_container[inter.atom_b_idx]
        r0 = config.METAL_BVS_R0.get((znum, donor.atomic_num))
        if r0 is not None:
            bvs += math.exp((r0 - inter.distance) / config.METAL_BVS_B)
            n_terms += 1

    # Only use BVS when every ligand has a parameter; otherwise fall back
    # to CN/distance grading.
    bvs_val = bvs if (n_terms == cn and n_terms > 0) else None
    if bvs_val is None or expected is None:
        bvs_ok = True
    else:
        bvs_ok = abs(bvs_val - expected) <= config.METAL_BVS_TOL

    base_details = {
        'geometry': 'irregular',
        'coordination_number': cn,
        'n_ligands': cn,
        'cn_range': cn_range,
        'cn_ok': cn_ok,
        'bvs': bvs_val,
        'bvs_expected': expected,
        'bvs_ok': bvs_ok,
        'mean_distance': float(np.mean([i.distance for i in interactions])),
    }

    if cn_ok and bvs_ok:
        return ([copy_metal_interaction(i, 'metal', dict(base_details))
                 for i in interactions], [])

    reasons = []
    if not cn_ok:
        reasons.append(f'cn_{cn}_outside_{cn_range}')
    if not bvs_ok:
        reasons.append(f'bvs_{bvs_val:.2f}_expected_{expected}')
    base_details['filter_reason'] = '; '.join(reasons)
    return ([], [copy_metal_interaction(i, 'metal_possible',
                                        dict(base_details))
                 for i in interactions])


def copy_metal_interaction(inter: Interaction, itype: str,
                           details: dict) -> Interaction:
    """Copy a metal Interaction with a new type and merged details."""
    data = inter._asdict()
    merged = dict(data['details'])
    merged.update(details)
    return Interaction(
        type=itype,
        res_a_name=data['res_a_name'],
        res_a_chain=data['res_a_chain'],
        res_a_num=data['res_a_num'],
        res_b_name=data['res_b_name'],
        res_b_chain=data['res_b_chain'],
        res_b_num=data['res_b_num'],
        atom_a_name=data['atom_a_name'],
        atom_a_idx=data['atom_a_idx'],
        atom_b_name=data['atom_b_name'],
        atom_b_idx=data['atom_b_idx'],
        distance=data['distance'],
        angle=data['angle'],
        details=merged,
        objs=data['objs'],
    )
