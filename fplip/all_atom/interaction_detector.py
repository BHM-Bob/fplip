"""
Interaction Detector Module - Residue-based Unified Detection

Provides unified interaction detection using a residue-based approach:
- Iterate over each residue
- Build MxN distance matrix (M=residue atoms, N=all atoms)
- Detect interactions with smart self-filtering

The per-interaction-type implementations live in ``interaction_detectors``; the
methods on this class are thin delegations, kept as methods so subclasses (the
CUDA detector) can still override them by name.
"""

from typing import TYPE_CHECKING, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from fplip.all_atom.interaction_container import Interaction
from fplip.all_atom.interaction_detectors import (analyze_metal_geometry,
                                                 classify_ionic_metal,
                                                 copy_metal_interaction,
                                                 create_water_bridge_interaction,
                                                 detect_halogen,
                                                 detect_hbonds,
                                                 detect_hydrophobic,
                                                 detect_metal,
                                                 detect_pication,
                                                 detect_pistacking,
                                                 detect_saltbridges,
                                                 detect_water_bridges,
                                                 detect_water_bridges_plip_style,
                                                 get_halogen_bond_angles,
                                                 refine_hbonds,
                                                 refine_hydrophobic,
                                                 remove_duplicates,
                                                 remove_subring_duplicates)
from fplip.all_atom.residue import Residue
from fplip.basic.logger import logger

if TYPE_CHECKING:
    from fplip.all_atom.molecule_complex import MoleculeComplex


class UnifiedInteractionDetector:
    """
    Unified interaction detector using residue-based approach.
    
    For each residue:
    1. Build MxN distance matrix (M=residue atoms, N=all atoms)
    2. Apply distance thresholds
    3. Smart self-filtering (protein residues filter self, ligands don't)
    4. Detect all interaction types
    """
    
    def __init__(self, molecule: 'MoleculeComplex'):
        """Create a detector from a fully built MoleculeComplex.

        All chemistry is consumed from ``molecule.interaction_sites`` and
        ``molecule.topology``; no separate atom-property pass is performed.
        """
        if molecule.topology is None or molecule.interaction_sites is None:
            molecule.build_chemistry()

        self.molecule = molecule
        self.atom_container = molecule.atom_container
        self.residues = molecule.residues
        self.topology = molecule.topology
        self.sites = molecule.interaction_sites
        self.chemical_groups = molecule.chemical_groups

        # Pre-compute all atom coordinates for fast distance calculation
        self.all_coords = self.atom_container.coords_array
        self.idx_to_pos = self.atom_container.idx_to_array_pos
        self.idx_to_pos_array = self.atom_container.idx_to_array_pos_array
        
        # Results storage
        self.interactions: Dict[str, List[Interaction]] = {
            'hydrophobic': [],
            'hbond': [],
            'hbond_possible': [],  # H-bonds filtered by refinement (salt bridge, duplicate donors)
            'hbond_heavy_atom': [],  # Reserved for compatibility; all-atom no longer emits these
            'saltbridge': [],
            'pistacking': [],
            'pication': [],
            'halogen': [],
            'metal': [],
            'metal_possible': [],  # Metal interactions filtered by geometry analysis
            'water_bridge': [],
            'water_bridge_possible': [],  # PLIP-style water bridges (distance-based)
        }

    def topological_distance(self, idx_a: int, idx_b: int, max_dist: int = 4):
        return self.topology.topological_distance(idx_a, idx_b, max_dist=max_dist)

    def _filter_remain(self, atoms: List) -> List:
        remain = self.atom_container.remain_atom_idxs_set
        if remain is None:
            return atoms
        return [a for a in atoms if a.idx in remain]

    def get_hydrophobic(self) -> List:
        return self._filter_remain(
            [self.atom_container[i] for i in sorted(self.sites.hydrophobic_atoms)])

    def get_hba(self) -> List:
        return self._filter_remain(
            [self.atom_container[i] for i in sorted(self.sites.acceptor_atoms)])

    def get_hbd(self) -> List[Tuple]:
        remain = self.atom_container.remain_atom_idxs_set
        donors_by_atom = self.sites.donors_by_atom
        result = []
        for idx in sorted(donors_by_atom):
            if remain is not None and idx not in remain:
                continue
            h_atoms = [self.atom_container[h] for h in donors_by_atom[idx]
                       if remain is None or h in remain]
            result.append((self.atom_container[idx], h_atoms))
        return result

    def get_pos_charged(self) -> List:
        return self._filter_remain(
            [self.atom_container[i] for i in sorted(self.sites.positive_atoms)])

    def get_metals(self) -> List:
        return self._filter_remain(
            [self.atom_container[i] for i in sorted(self.sites.metal_atoms)])

    def get_metal_binding(self) -> List:
        return self._filter_remain(
            [self.atom_container[i] for i in sorted(self.sites.metal_binding_atoms)])
    
    def detect_all(self, verbose: bool = False) -> Dict[str, List[Interaction]]:
        """Main entry point for detection"""
        logger.info(f'Starting unified interaction detection for {len(self.residues)} residues...')
        
        # First, aggregate properties to residues
        self._aggregate_properties_to_residues()
        
        # Pre-compute charge groups for all residues (for salt bridge detection)
        self._precompute_residue_charge_groups()
        
        # Pre-compute cached data for performance
        self._precompute_cached_data()

        # Detect interactions for each residue
        for residue in tqdm(self.residues, desc='Processing residues', disable=not verbose, leave=False):
            if residue.is_skip:
                continue
            self._detect_for_residue(residue)

        # Remove duplicates (each interaction detected twice: A-B and B-A)
        self._remove_duplicates()

        # Remove sub-ring pi-stacking interactions in favor of fused ring interactions
        # Fused ring systems (e.g., indole) have delocalized π electrons across the entire system,
        # so the merged ring is the correct unit for reporting π-π stacking.
        self._remove_subring_duplicates()

        # Refine hydrogen bonds (filter by salt bridges and duplicate donors)
        self._refine_hbonds()

        # Refine hydrophobic interactions (stacking exclusion and nearest distance)
        self._refine_hydrophobic()

        # Analyze metal coordination geometry (post-processing)
        self._analyze_metal_geometry()

        # Detect water bridges (H-bond based)
        self._detect_water_bridges(verbose)

        # Detect PLIP-style water bridges (distance+angle based)
        self._detect_water_bridges_plip_style(verbose)

        self._log_summary()

        return self.interactions
    
    def _aggregate_properties_to_residues(self):
        """Re-bucket the site views by residue.

        The work lives on ``SiteContainer``; this wrapper keeps the detector
        entry point stable for the trajectory analyser.
        """
        self.sites.aggregate_to_residues(self.residues, self.atom_container)

    def _precompute_residue_charge_groups(self):
        """Attach charge sites to residues as functional-group entries."""
        self.sites.attach_charge_groups(self.atom_container)
    
    def _precompute_cached_data(self):
        """Pre-compute and cache data for performance optimization.
        
        This method is called once before processing all residues to cache
        expensive-to-compute data structures.
        """        
        # Cache hydrophobic atoms for _detect_hydrophobic
        all_hydrophobic = self.get_hydrophobic()
        self._hydrophobic_atoms_list = all_hydrophobic
        self._hydrophobic_coords = self.atom_container.get_atom_coords_array_from_atoms(all_hydrophobic)
        
        # Cache H-bond donors and acceptors for _detect_hbonds
        self._all_hba = self.get_hba()
        self._all_hbd = self.get_hbd()
        # Pre-compute whether we have explicit hydrogens
        self._has_explicit_h = any(len(h_atoms) > 0 for _, h_atoms in self._all_hbd)

        # Pre-compute H-bond related coordinates for vectorized operations
        # Cache all_hba coordinates (used by _detect_hbonds_with_h)
        if self._all_hba:
            self._all_hba_coords = self.atom_container.get_atom_coords_array_from_atoms(self._all_hba)
        else:
            self._all_hba_coords = np.array([]).reshape(0, 3)

        # Pre-compute HBA mask
        self._hba_mask = self._create_atom_mask([atom.idx for atom in self._all_hba])

        # Pre-compute HBA Y atom coordinates and hybridization for acceptor angle checking
        self._hba_y_coords = None
        self._hba_hybridization = None
        if self._all_hba:
            y_coords_list = []
            hyb_list = []
            for hba in self._all_hba:
                y_idx = self.sites.acceptor_y_atom.get(hba.idx)
                if y_idx is not None:
                    y_atom = self.atom_container[y_idx]
                    y_coords_list.append(y_atom.coords)
                else:
                    # Fallback: use acceptor's own position (angle check will be skipped)
                    y_coords_list.append(hba.coords)
                hyb_list.append(self.sites.acceptor_hybridization.get(hba.idx, 3))
            self._hba_y_coords = np.array(y_coords_list, dtype=np.float64)
            self._hba_hybridization = np.array(hyb_list, dtype=np.int32)

        self._all_hbd_pairs = []
        if self._has_explicit_h:
            # Flatten and cache all_hbd pairs for detection
            for donor, h_atoms in self._all_hbd:
                for h_atom in h_atoms:
                    self._all_hbd_pairs.append((donor, h_atom))

            if self._all_hbd_pairs:
                self._all_hbd_don_coords = self.atom_container.get_atom_coords_array_from_atoms([pair[0] for pair in self._all_hbd_pairs])
                self._all_hbd_h_coords = self.atom_container.get_atom_coords_array_from_atoms([pair[1] for pair in self._all_hbd_pairs])
            else:
                self._all_hbd_don_coords = np.array([]).reshape(0, 3)
                self._all_hbd_h_coords = np.array([]).reshape(0, 3)
        
        # Salt-bridge charge groups come from Residue.pos_charged_groups /
        # neg_charged_groups: one entry per functional group (each carboxylate,
        # each phosphate, each imidazole ring), so ligands with several charged
        # groups keep separate charge centers. The negative side is consumed by
        # the CPU detector; both sides are consumed by the CUDA detector, which
        # runs one global vectorised pass.
        self._pos_grouped_keys, self._pos_grouped_atoms, pos_centers = [], [], []
        self._neg_grouped_keys, self._neg_grouped_atoms, neg_centers = [], [], []
        for res in self.residues:
            for key, (atoms, center) in res.pos_charged_groups.items():
                self._pos_grouped_keys.append(key)
                self._pos_grouped_atoms.append(atoms)
                pos_centers.append(center)
            for key, (atoms, center) in res.neg_charged_groups.items():
                self._neg_grouped_keys.append(key)
                self._neg_grouped_atoms.append(atoms)
                neg_centers.append(center)
        self._pos_grouped_centers = (np.array(pos_centers, dtype=np.float64)
                                     if pos_centers else np.array([]).reshape(0, 3))
        self._neg_grouped_centers = (np.array(neg_centers, dtype=np.float64)
                                     if neg_centers else np.array([]).reshape(0, 3))
        
        # # Pre-compute metal and metal-binding atom masks
        self.all_metals_atoms = self.get_metals()
        self.all_metal_binding_atoms = self.get_metal_binding()
        
        # Pre-compute halogen bond donors and acceptors
        # This avoids recomputing these for every residue in _detect_halogen
        self._all_halogen_donors = [(self.atom_container[idx], htype) 
                                     for idx, htype in self.sites.halogen_donor_by_atom.items()]
        self._all_halogen_acceptors = [self.atom_container[idx] 
                                        for idx in self.sites.halogen_acceptor_atoms]
        
        # Pre-compute halogen donor and acceptor coordinates for vectorized operations
        if self._all_halogen_acceptors:
            self._all_halogen_acceptor_coords = self.atom_container.get_atom_coords_array_from_atoms(self._all_halogen_acceptors)
        else:
            self._all_halogen_acceptor_coords = np.array([])
        
        if self._all_halogen_donors:
            self._all_halogen_donor_coords = self.atom_container.get_atom_coords_array_from_atoms([donor for donor, _ in self._all_halogen_donors])
        else:
            self._all_halogen_donor_coords = np.array([])
        
        # Pre-compute metal and metal-binding atom coordinates
        if self.all_metals_atoms:
            self._metals_coords = self.atom_container.get_atom_coords_array_from_atoms(self.all_metals_atoms)
        else:
            self._metals_coords = np.array([]).reshape(0, 3)
        if self.all_metal_binding_atoms:
            self._binding_coords = self.atom_container.get_atom_coords_array_from_atoms(self.all_metal_binding_atoms)
        else:
            self._binding_coords = np.array([]).reshape(0, 3)
        
        # Pre-compute ring data for pistacking and pication detection
        all_rings = self.sites.ring_views
        if all_rings:
            self._all_ring_centers = np.array([r['center'] for r in all_rings], dtype=np.float64)
            self._all_ring_normals = np.array([r['normal'] for r in all_rings], dtype=np.float64)
            self._aromatic_ring_mask = np.array([r.get('is_aromatic', False) for r in all_rings], dtype=bool)
            # Pre-compute aromatic rings list to avoid rebuilding in _detect_pication
            self._aromatic_rings = [r for r in all_rings if r.get('is_aromatic', False)]
        else:
            self._all_ring_centers = np.array([]).reshape(0, 3)
            self._all_ring_normals = np.array([]).reshape(0, 3)
            self._aromatic_ring_mask = np.array([])
            self._aromatic_rings = []

        # Pre-compute 3~6 ring membership for hydrophobic interaction filtering
        # Use all_sssr_rings to include non-aromatic, non-planar rings (e.g., saturated rings in ligands)
        # self.sites.ring_views only stores aromatic/planar/imidazolium rings, which is insufficient
        # for filtering intra-ring hydrophobic interactions in non-aromatic rings.
        all_sssr_rings = self.sites.sssr_ring_views
        self._small_rings = [r for r in all_sssr_rings if 3 <= len(r['indices']) <= 6]
        self._small_ring_atom_sets = {}
        for ring_idx, ring in enumerate(self._small_rings):
            for atom_idx in ring['indices']:
                if atom_idx not in self._small_ring_atom_sets:
                    self._small_ring_atom_sets[atom_idx] = set()
                self._small_ring_atom_sets[atom_idx].add(ring_idx)
        # # Pre-compute aromatic ring membership for hydrophobic interaction filtering
        # # atom_idx -> set of aromatic ring indices (for filtering intra-ring hydrophobic interactions)
        # self._aromatic_ring_atom_sets = {}
        # for ring_idx, ring in enumerate(self._aromatic_rings):
        #     for atom_idx in ring['indices']:
        #         if atom_idx not in self._aromatic_ring_atom_sets:
        #             self._aromatic_ring_atom_sets[atom_idx] = set()
        #         self._aromatic_ring_atom_sets[atom_idx].add(ring_idx)

        # Pre-compute positive charge coordinates for pication detection
        all_pos = self.get_pos_charged()
        if all_pos:
            self._pos_coords = np.array([p.coords for p in all_pos], dtype=np.float64)
        else:
            self._pos_coords = np.array([]).reshape(0, 3)
    
    def _create_atom_mask(self, atom_idxs: List[int]) -> np.ndarray:
        """Create a boolean mask for specified atom indices using array-based indexing.
        
        Args:
            atom_idxs: List of OpenBabel atom indices
            
        Returns:
            Boolean array where True indicates the atom is in the list
        """
        if self.idx_to_pos_array is None or len(atom_idxs) == 0:
            return np.array([], dtype=bool)
        
        mask = np.zeros(len(self.idx_to_pos_array), dtype=bool)
        # Filter valid indices
        valid_idxs = [idx for idx in atom_idxs if idx < len(self.idx_to_pos_array)]
        if valid_idxs:
            mask[valid_idxs] = True
        return mask
    
    def _detect_for_residue(self, residue: Residue):
        """Detect all interactions for a single residue"""
        if not residue.atoms:
            return
        
        # Detect each interaction type using vectorized operations
        self._detect_hydrophobic(residue)
        self._detect_hbonds(residue)
        self._detect_saltbridges(residue)
        self._detect_pistacking(residue)
        self._detect_pication(residue)
        self._detect_halogen(residue)
        self._detect_metal(residue)
    
    def _is_same_residue(self, atom_a, atom_b) -> bool:
        """Check if two atoms belong to the same residue
        
        Optimization: Uses residue_obj reverse reference for O(1) comparison
        instead of O(3) attribute comparisons (resname, chain, resnum).
        Falls back to attribute comparison if residue_obj is not available.
        """
        # Fast path: use object identity if both atoms have residue_obj
        if atom_a.residue_obj is not None and atom_b.residue_obj is not None:
            return atom_a.residue_obj is atom_b.residue_obj
        
        # Fallback: compare by attributes (should not happen in practice)
        return (atom_a.resname == atom_b.resname and 
                atom_a.chain == atom_b.chain and 
                atom_a.resnum == atom_b.resnum)
    
    def _should_skip_interaction(self, residue: Residue, atom_a, atom_b) -> bool:
        """Determine if an interaction should be skipped due to self-filtering"""
        # check if is ligand (not a standered amino acid), if is ligand, do not skip self-interaction
        if not residue.should_filter_self():
            return False  # Ligands don't filter self
        # if is standard amino acid, skip self-interaction if same residue
        return self._is_same_residue(atom_a, atom_b)

    # ------------------------------------------------------------------
    # Per-interaction-type implementation (see ``interaction_detectors``).
    # These stay as methods so subclasses can override them by name.
    # ------------------------------------------------------------------

    def _detect_hydrophobic(self, residue: Residue):
        return detect_hydrophobic(self, residue)

    def _detect_hbonds(self, residue: Residue):
        return detect_hbonds(self, residue)

    def _detect_saltbridges(self, residue: Residue):
        return detect_saltbridges(self, residue)

    def _detect_pistacking(self, residue: Residue):
        return detect_pistacking(self, residue)

    def _detect_pication(self, residue: Residue):
        return detect_pication(self, residue)

    def _detect_halogen(self, residue: Residue):
        return detect_halogen(self, residue)

    def _get_halogen_bond_angles(self, donor, acceptor):
        return get_halogen_bond_angles(self, donor, acceptor)

    def _detect_metal(self, residue: Residue):
        return detect_metal(self, residue)

    def _analyze_metal_geometry(self):
        return analyze_metal_geometry(self)

    def _classify_ionic_metal(self, metal_idx: int,
                              interactions: List[Interaction]):
        return classify_ionic_metal(self, metal_idx, interactions)

    @staticmethod
    def _copy_metal_interaction(inter: Interaction, itype: str,
                                details: dict) -> Interaction:
        return copy_metal_interaction(inter, itype, details)

    def _create_water_bridge_interaction(self, water_res, water_o, water_o_coords,
                                         pa_key, pa_info, pb_key, pb_info):
        return create_water_bridge_interaction(
            self, water_res, water_o, water_o_coords,
            pa_key, pa_info, pb_key, pb_info)

    def _detect_water_bridges(self, verbose=False):
        return detect_water_bridges(self, verbose)

    def _detect_water_bridges_plip_style(self, verbose: bool = False):
        return detect_water_bridges_plip_style(self, verbose)

    def _remove_duplicates(self):
        return remove_duplicates(self)

    def _remove_subring_duplicates(self):
        return remove_subring_duplicates(self)

    def _refine_hbonds(self):
        return refine_hbonds(self)

    def _refine_hydrophobic(self):
        return refine_hydrophobic(self)

    def _get_atom_name(self, atom_info) -> str:
        """Get atom name from OBAtom"""
        residue = atom_info.obatom.GetResidue()
        if residue:
            return residue.GetAtomID(atom_info.obatom).strip()
        return str(atom_info.atomic_num)
    
    def _log_summary(self):
        """Log summary of detected interactions"""
        logger.info('Interaction detection complete:')
        for itype, interactions in self.interactions.items():
            if interactions:
                logger.info(f'  {itype}: {len(interactions)}')

    def update_coords(self, mda_coords: np.ndarray):
        """Update coordinates from MDAnalysis coordinates array.

        This method updates atom coordinates and refreshes all cached coordinate
        arrays for rapid trajectory analysis.

        Parameters
        ----------
        mda_coords : np.ndarray
            MDA atoms positions array, shape (n_atoms, 3)
        """
        self.atom_container.update_coords_from_mda(mda_coords, aligned_only=True)
        self.atom_container.rebuild_coords_array()
        self.all_coords = self.atom_container.coords_array
