"""
Trajectory Analyzer Module

Provides fast trajectory analysis using MDAnalysis for coordinate loading
and OpenBabel for interaction detection.
"""
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import numpy as np
import polars as pl
from lazydock.gmx.mda.utils import filter_atoms_by_chains
from MDAnalysis import Universe
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from tqdm import tqdm

from fplip.all_atom.atom_container import MDWAtomInfo
from fplip.all_atom.interaction_detector import (Interaction,
                                                 UnifiedInteractionDetector)
from fplip.all_atom.molecule_complex import MoleculeComplex
from fplip.all_atom.residue import Residue
from fplip.basic import config
from fplip.exchange.tar import append_to_tar, read_from_tar


class TrajectoryAnalyzer:
    """Analyzer for MD trajectories using MDAnalysis + OpenBabel.

    This class provides fast trajectory analysis by:
    1. Using MDAnalysis to load trajectory coordinates (efficient)
    2. Using OpenBabel for structure loading and property initialization (once)
    3. Using KD-tree for fast coordinate alignment (once)
    4. Rapidly updating coordinates for each frame (fast)
    """

    COLS = [
            'type',              # Interaction type
            'res_a_name',        # Residue A name
            'res_a_chain',       # Residue A chain
            'res_a_num',         # Residue A number
            'res_b_name',        # Residue B name
            'res_b_chain',       # Residue B chain
            'res_b_num',         # Residue B number
            'atom_a_name',       # Atom A name
            'atom_a_idx',        # Atom A index
            'atom_b_name',       # Atom B name
            'atom_b_idx',        # Atom B index
            'distance',          # Distance
            'angle',             # Angle (if applicable))
        ]

    HYDROPHOBIC_COLS = [
            'strength',
        ]

    HBOND_COLS = [
            'h_atom',
            'h_idx',
            'dist_ah',
            'type',
            'donor_idx',
            'acceptor_idx',
        ]

    HBOND_HEAVY_ATOM_COLS = [
            'type',
            'note',
            'donor_idx',
            'acceptor_idx',
        ]

    SALTBRIDGE_COLS = [
            'charge_type',
            'positive_atoms',
            'negative_atoms',
            'positive_group_key',
            'negative_group_key',
        ]

    PISTACKING_COLS = [
            'type',
            'offset',
            'ring_center',
            'ring_a_atoms',
            'ring_b_atoms',
        ]

    PICATION_COLS = [
            'ring_center',
            'offset',
            'strength',
        ]

    HALOGEN_COLS = [
            'halogen_type',
            'don_angle',
            'acc_angle',
        ]

    METAL_COLS = [
        ]

    WATER_BRIDGE_COLS = [
            'water_residue',
            'water_atom_idx',
            'distance_aw',
            'distance_bw',
        ]

    WATER_BRIDGE_POSSIBLE_COLS = [
            'distance_aw',
            'distance_dw',
            'd_angle',
            'w_angle',
            'water_residue',
            'water_atom_idx',
            'is_donor_a',
            'protisdon',
        ]

    def __init__(
        self,
        tpr_file: str,
        xtc_file: str,
        gro_file: Optional[str] = None,
        pdb_str: Optional[str] = None,
        tolerance: float = 1e-4
    ):
        """Initialize TrajectoryAnalyzer.

        Parameters
        ----------
        tpr_file : str
            Path to GROMACS TPR file (provides topology)
        xtc_file : str
            Path to GROMACS XTC file (provides coordinates)
        gro_file : str, optional
            Path to GROMACS GRO file (provides residue IDs, preferred)
        pdb_str : str, optional
            PDB string for OpenBabel loading (if not using gro_file)
        tolerance : float
            KD-tree tolerance for coordinate matching (default 1e-4)
        """
        self.tpr_file = tpr_file
        self.xtc_file = xtc_file
        self.gro_file = gro_file
        self.tolerance = tolerance

        self.u: Optional[Universe] = None
        self.u2: Optional[Universe] = None
        self.mol: Optional[MoleculeComplex] = None
        self.detector: Optional[UnifiedInteractionDetector] = None
        self.kdtree: Optional[cKDTree] = None
        self._aligned = False
        self._detector_precomputed = False
        
        # result storage
        self.df = None
        self.df_pack = {key: [] for key in ['idx', 'frame'] + self.COLS}
        self.detail_packs = {
            'hydrophobic': {key: [] for key in ['idx', 'frame'] + self.HYDROPHOBIC_COLS},
            'hbond': {key: [] for key in ['idx', 'frame'] + self.HBOND_COLS},
            'hbond_heavy_atom': {key: [] for key in ['idx', 'frame'] + self.HBOND_HEAVY_ATOM_COLS},
            'saltbridge': {key: [] for key in ['idx', 'frame'] + self.SALTBRIDGE_COLS},
            'pistacking': {key: [] for key in ['idx', 'frame'] + self.PISTACKING_COLS},
            'pication': {key: [] for key in ['idx', 'frame'] + self.PICATION_COLS},
            'halogen': {key: [] for key in ['idx', 'frame'] + self.HALOGEN_COLS},
            'water_bridge': {key: [] for key in ['idx', 'frame'] + self.WATER_BRIDGE_COLS},
            'water_bridge_possible': {key: [] for key in ['idx', 'frame'] + self.WATER_BRIDGE_POSSIBLE_COLS},
        }

    def load_universe(self):
        """Load MDA Universe from GROMACS files."""
        if self.gro_file:
            self.u = Universe(self.tpr_file, self.xtc_file)
            self.u2 = Universe(self.gro_file)
            self.u.atoms.residues.resids = self.u2.atoms.residues.resids  # pyright: ignore[reportAttributeAccessIssue]
        else:
            self.u = Universe(self.tpr_file, self.xtc_file)
        return self.u

    def load_molecule(self, pdb_str: str, as_string: bool = True, fix_pdb: bool = True):
        """Load OpenBabel molecule from PDB string.

        Parameters
        ----------
        pdb_str : str
            PDB format string
        as_string : bool
            Whether pdb_str is a string (True) or file path (False)
        """
        config.NOHYDRO = True
        self.mol = MoleculeComplex()
        self.mol.load_pdb(pdb_str, as_string=as_string, fix_pdb=fix_pdb)
        return self.mol
    
    def load_waters(self, water_chain: Union[str, List[str]]):
        """Load water residues from MDA universe via PyMol parser.
        Due to extreme low performance of OpenBabel and extreme number of waters in MD system,
        and, if number of water residues is more than 10000, it will cause resi number overflow in PDB file.
        So it is recommended to load water residues separately.
        
        Parameters
        ----------
        water_chain : str|list[str]
            Chain ID for water residues (default 'W')
        """
        if self.detector is not None:
            raise RuntimeError(
                'call load_waters() before setup_detector(): loading waters '
                'rebuilds the chemistry layer and would leave the existing '
                'detector holding stale topology/sites.')

        water_chain = [water_chain] if isinstance(water_chain, str) else water_chain
        self.water_ags = filter_atoms_by_chains(self.u.atoms, water_chain)
        self.water_atoms = []
        idx = max(self.mol.atom_container.atoms.keys()) + 1
        org_idx = max(self.mol.atom_container.atoms_by_orig_idx.keys()) + 1
        # resids and resnames are per residue, so repeat them for HOH atom
        resis = self.water_ags.resids
        resns = self.water_ags.resnames
        if len(np.unique(resis))*3 != len(resns):
            resis = np.arange(1, len(resns)+1).reshape(1, -1).repeat(3, axis=0).T.flatten()
        coords = self.water_ags.positions
        chains = self.water_ags.chainIDs
        a_types = self.water_ags.names
        a_names = self.water_ags.elements
        a_ids = self.water_ags.ids
        for resi, resn, coord, chain, atype, aname, aid in zip(resis, resns, coords, chains, a_types, a_names, a_ids):
            atom_info = MDWAtomInfo(idx, org_idx, 'water', None, {
                'resid': resi,
                'resname': resn,
                'coords': coord,
                'chain': chain,
                'atom_type': atype,
                'atom_name': aname,
                'mda_idx': aid
            })
            idx += 1
            org_idx += 1
            self.water_atoms.append(atom_info)
            self.mol.atom_container.add_atom(atom_info)
            # Track chains and residues
            self.mol.chains.add(atom_info.chain)
            res_key = (atom_info.resname, atom_info.chain, atom_info.resnum)
            if res_key not in self.mol.residues_info:
                self.mol.residues_info[res_key] = {
                    'name': atom_info.resname,
                    'chain': atom_info.chain,
                    'num': atom_info.resnum,
                    'component_type': atom_info.component_type
                }
        # Build coordinate array again after load_pdb
        self.mol.atom_container.build_coordinate_array()
        # Build residues
        ## Group atoms by residue
        self.water_residues_dict = defaultdict(list)
        for atom in self.water_atoms:
            res_key = (atom.resname, atom.chain, atom.resnum)
            self.mol.residue_groups[res_key].append(atom)
            self.water_residues_dict[res_key].append(atom)
        ## Create water residue objects
        for res_key in self.water_residues_dict.keys():
            atoms = self.water_residues_dict[res_key]
            resname, chain, resnum = res_key
            residue = Residue(resname, chain, resnum)

            for atom in atoms:
                residue.add_atom(atom)
                # Set back-reference from atom to residue for efficient lookup
                atom.residue_obj = residue
            residue.finalize()
            self.mol.residues.append(residue)

        # The waters are added after load_pdb already built the chemistry layer,
        # so rebuild it: without this the water atoms have no topology entry and
        # no interaction sites, which silently disables every water-mediated
        # interaction (H-bonds, water bridges, metal coordination).
        self.mol.build_chemistry()

    def align_with_mda(self, frame: int = 0) -> bool:
        """Align OpenBabel molecule with MDA universe using KD-tree.

        This method builds a KD-tree from MDA coordinates and matches
        OpenBabel atoms to MDA atoms based on coordinate proximity.

        Parameters
        ----------
        frame : int
            Frame index to use for alignment (default 0)

        Returns
        -------
        bool
            True if all atoms were aligned, False otherwise
        """
        if self.u is None:
            raise RuntimeError("Universe not loaded. Call load_universe() first.")
        if self.mol is None:
            raise RuntimeError("Molecule not loaded. Call load_molecule() first.")

        self.u.trajectory[frame]
        mda_coords = self.u.atoms.positions.copy()

        self.kdtree = cKDTree(mda_coords)

        matched = 0
        for atom in self.mol.atom_container:
            dist, idx = self.kdtree.query(atom.coords)
            if dist < self.tolerance:
                atom.mda_idx = idx
                matched += 1
            else:
                atom.mda_idx = None

        self._aligned = (matched == len(self.mol.atom_container))
        return self._aligned

    def setup_detector(self):
        """Setup interaction detector after alignment.

        The detector consumes ``MoleculeComplex`` directly; all chemistry comes
        from the chemical-group pipeline built by ``MoleculeComplex``.
        """
        if self.mol is None:
            raise RuntimeError("Molecule not loaded. Call load_molecule() first.")

        self.detector = UnifiedInteractionDetector(self.mol)
        # pre-collect data for distant water filter
        self.water_residues = [r for r in self.detector.residues if r.is_water]
        return self.detector

    def precompute_detector_once(self):
        """One-time initialization of detector.

        Calls the property aggregation and precomputation methods that only
        need to run once. After this, use detect_frame_fast() for subsequent
        frames.
        """
        if self.detector is None:
            raise RuntimeError("Detector not setup. Call setup_detector() first.")

        if self._detector_precomputed:
            return

        self.detector._aggregate_properties_to_residues()
        self.detector._precompute_residue_charge_groups()

        self._detector_precomputed = True

    def detect_frame_fast(self, frame_idx: int, filter_waters: Optional[float] = None,
                          detect_water_bridges_plip_style: bool = True,
                          verbose: bool = False) -> Dict[str, List]:
        """Detect interactions for a frame using cached setup.

        Assumes setup_detector_once() has been called. This method skips
        the one-time setup methods and only does:
        - Coordinate update
        - Per-residue detection
        - Post-processing (dedup, refine, water bridges)

        Parameters
        ----------
        frame_idx : int
            Frame index to process
        filter_waters : Optional[float]
            Distance threshold to filter out distant molecules (default None, no filter)
        detect_water_bridges_plip_style : bool
            Whether to detect PLIP-style water bridges (default True)
        verbose : bool
            Whether to show progress bars

        Returns
        -------
        Dict[str, List]
            Dictionary of detected interactions
        """
        if self.detector is None:
            raise RuntimeError("Detector not setup. Call setup_detector() first.")

        if not self._detector_precomputed:
            self.precompute_detector_once()

        self.update_frame(frame_idx, filter_waters, precompute_coords=True, verbose=verbose)

        self.detector.interactions = {
            'hydrophobic': [],
            'hbond': [],
            'hbond_possible': [],
            'hbond_heavy_atom': [],
            'saltbridge': [],
            'pistacking': [],
            'pication': [],
            'halogen': [],
            'metal': [],
            'metal_possible': [],
            'water_bridge': [],
            'water_bridge_possible': [],
        }

        for residue in tqdm(self.detector.residues, desc="Processing residues",
                            disable=not verbose, leave=False):
            # Same guard as UnifiedInteractionDetector.detect_all: distant waters
            # marked by filter_distant_waters must not initiate detection either,
            # otherwise they still leak in as donors of H-bonds.
            if residue.is_skip:
                continue
            self.detector._detect_for_residue(residue)

        self.detector._remove_duplicates()
        self.detector._remove_subring_duplicates()
        self.detector._refine_hbonds()
        self.detector._refine_hydrophobic()
        self.detector._analyze_metal_geometry()
        self.detector._detect_water_bridges()
        if detect_water_bridges_plip_style:
            self.detector._detect_water_bridges_plip_style()

        return self.detector.interactions

    def update_frame(self, frame_idx: int, filter_waters: Optional[float] = 5.0,
                     precompute_coords: bool = True, verbose: bool = False):
        """Update coordinates for a specific frame.

        Parameters
        ----------
        frame_idx : int
            Frame index to load
        filter_waters : Optional[float]
            Distance threshold to filter out distant molecules (default None, no filter)
        precompute_coords : bool
            Whether to precompute coordinates, call self.detector._precompute_cached_data() if True
        verbose : bool
            Whether to show progress bars
        """
        if self.detector is None:
            raise RuntimeError("Detector not setup. Call setup_detector() first.")

        # ``_precompute_cached_data`` reads the per-residue charge groups, which
        # only exist after the one-time aggregation step.
        if not self._detector_precomputed:
            self.precompute_detector_once()

        self.u.trajectory[frame_idx]
        mda_coords = self.u.atoms.positions
        self.detector.update_coords(mda_coords)
        if filter_waters is not None:
            info = self.filter_distant_waters(distance_threshold=filter_waters)
            if verbose:
                print(info)
        if precompute_coords:
            self.detector._precompute_cached_data()

    def filter_distant_waters(self, distance_threshold: float = 5.0) -> Dict[str, int]:
        """Filter out water molecules distant from other molecules.

        This method should be called after update_frame() has been executed.
        It marks water residues with is_skip=True if their oxygen atom is
        farther than distance_threshold from any non-water atom.

        This method does NOT update coordinates - it reuses the coordinates
        that were already updated by update_frame().

        Parameters
        ----------
        distance_threshold : float
            Maximum distance (Angstroms) between water oxygen and
            nearest non-water atom to keep the water (default 5.0)

        Returns
        -------
        Dict[str, int]
            Statistics: {"total": total_water_count, "filtered": filtered_count, "kept": kept_count}
        """
        if self.detector is None:
            raise RuntimeError("Detector not setup. Call setup_detector() first.")

        if not self.water_residues:
            return {"total": 0, "filtered": 0, "kept": 0}

        non_water_coords = []
        for atom in self.mol.atom_container:
            if not atom.residue_obj.is_water:
                non_water_coords.append(atom.coords)

        if not non_water_coords:
            for water_res in self.water_residues:
                water_res.is_skip = True
            return {"total": len(self.water_residues), "filtered": len(self.water_residues), "kept": 0}

        filtered, kept = 0, 0
        o_coords = []
        for water_res in self.water_residues:
            for atom in water_res.atoms:
                if atom.atomic_num == 8:
                    o_coords.append(atom.coords)
                    break
            else:
                water_res.is_skip = True
                filtered += 1
                continue
        o_coords = np.array(o_coords)
        dist = cdist(o_coords, np.array(non_water_coords)).min(axis=1)
        for i, water_res in enumerate(self.water_residues):
            if dist[i] > distance_threshold:
                water_res.is_skip = True
                filtered += 1
            else:
                water_res.is_skip = False
                kept += 1

        # Publish the kept-atom bookkeeping that AtomProperties.filter_remain_atoms
        # and the detector consume, so skipped waters drop out of the cached H-bond
        # donor/acceptor lists without rebuilding the detector.
        container = self.mol.atom_container
        keep_mask = np.ones(len(container.sorted_indices), dtype=bool)
        for water_res in self.water_residues:
            if water_res.is_skip:
                positions = [container.idx_to_array_pos[idx] for idx in water_res.atom_idxs]
                keep_mask[positions] = False
        container.remain_atom_mask = keep_mask
        container.remain_atom_idxs = np.nonzero(keep_mask)[0]
        container.remain_atom_idxs_set = {idx for idx, keep in zip(container.sorted_indices, keep_mask)
                                          if keep}

        return {"total": len(self.water_residues), "filtered": filtered, "kept": kept}

    def detect_all(self, frame_idx: int, verbose: bool = False) -> Dict[str, List]:
        """Update coordinates and detect interactions for a frame.

        Parameters
        ----------
        frame_idx : int
            Frame index to process
        verbose : bool
            Whether to show progress bars

        Returns
        -------
        Dict[str, List]
            Dictionary of detected interactions
        """
        self.update_frame(frame_idx)
        return self.detector.detect_all(verbose=verbose)

    def iterate_frames(
        self,
        start: int = 0,
        stop: Optional[int] = None,
        step: int = 1,
        filter_waters: Optional[float] = 5,
        verbose2: bool = False,
        progress_callback: Optional[Callable[[int, Dict], None]] = None,
        detect_water_bridges_plip_style: bool = True,
        verbose: bool = False
    ):
        """Iterate over frames and detect interactions.

        Parameters
        ----------
        start : int
            Starting frame index
        stop : int, optional
            Stopping frame index (exclusive)
        step : int
            Frame step
        verbose2 : bool
            Whether to show progress bars for each residue
        progress_callback : Callable, optional
            Callback function called after each frame with (frame_idx, interactions)
        detect_water_bridges_plip_style : bool
            Whether to detect PLIP-style water bridges (default True)
        verbose : bool
            Whether to show progress bars for each frame

        Yields
        ------
        Tuple[int, Dict[str, List]]
            (frame_index, interactions_dict) for each frame
        """
        if self.detector is None:
            raise RuntimeError("Detector not setup. Call setup_detector() first.")

        frame_indices = list(range(start, stop or len(self.u.trajectory), step))
        self.precompute_detector_once()
        for frame_idx in tqdm(frame_indices, desc="Processing frames", disable=not verbose):
            interactions = self.detect_frame_fast(frame_idx, filter_waters=filter_waters,
                                                  detect_water_bridges_plip_style=detect_water_bridges_plip_style,
                                                  verbose=verbose2)
            if progress_callback:
                progress_callback(frame_idx, interactions)
            yield frame_idx, interactions

    def get_alignment_stats(self) -> Dict[str, int]:
        """Get alignment statistics.

        Returns
        -------
        Dict[str, int]
            Statistics about alignment: total_atoms, matched_atoms, unmatched_atoms
        """
        if self.mol is None:
            return {"total_atoms": 0, "matched_atoms": 0, "unmatched_atoms": 0}

        total = len(self.mol.atom_container)
        matched = sum(1 for atom in self.mol.atom_container if atom.mda_idx is not None)

        return {
            "total_atoms": total,
            "matched_atoms": matched,
            "unmatched_atoms": total - matched
        }
        
    def add_record(self, inter_data: Dict[str, Interaction], frame: int,
                   exclude_types: List[str] = ['hbond_possible', 'water_bridge_possible']):

        for inter_type in inter_data:
            if inter_type in exclude_types:
                continue
            for inter_value in inter_data[inter_type]:
                idx = len(self.df_pack['idx'])
                self.df_pack['idx'].append(idx)
                self.df_pack['frame'].append(frame)
                for key in self.COLS:
                    self.df_pack[key].append(getattr(inter_value, key))
                if inter_type != 'metal' and inter_type in self.detail_packs:
                    detail_pack = self.detail_packs[inter_type]
                    detail_pack['idx'].append(idx)
                    detail_pack['frame'].append(frame)
                    for col in detail_pack.keys():
                        if col not in ('idx', 'frame'):
                            detail_pack[col].append(inter_value.details.get(col, None))
                    
    def save_records(self, path: str = 'fplip.tar'):
        """Save all records (main + per-type details) into a single TAR file.

        The TAR archive contains one Snappy-compressed Parquet entry per table:
          - ``main``          the primary interaction table
          - ``detail_<type>`` one detail table per interaction type, even if
                              the table is empty (so the schema stays stable).

        Parameters
        ----------
        path : str, default 'fplip.tar'
            Path to the output TAR file. The path is used as-is, no suffix
            is added automatically.
        """
        self.df = pl.DataFrame(self.df_pack)
        append_to_tar(path, 'main', self.df, mode='w')
        for inter_type, detail_pack in self.detail_packs.items():
            detail_df = pl.DataFrame(detail_pack)
            append_to_tar(path, f'detail_{inter_type}', detail_df, mode='a')

    def read_records(self, path: str = 'fplip.tar', restore_dict: bool = False):
        """Read all tables from a TAR archive and populate the analyzer state.

        Populates ``self.df``, ``self.df_pack`` and ``self.detail_packs``.
        By default (``restore_dict=False``), tables are kept as Polars DataFrames
        for memory efficiency. Set ``restore_dict=True`` to restore the original
        ``{col: list}`` dictionary format.

        Parameters
        ----------
        path : str, default 'fplip.tar'
            Path to the TAR file written by :meth:`save_records`.
        restore_dict : bool, default False
            If True, restore ``df_pack`` and ``detail_packs`` as ``{col: list}``
            dictionaries. If False, keep them as Polars DataFrames for efficiency.

        Returns
        -------
        TrajectoryAnalyzer
            Returns ``self`` for method chaining.
        """
        tables = read_from_tar(path, name=None)

        main_df = tables.get('main')
        if main_df is None:
            raise KeyError(f"'main' table not found in archive '{path}'.")
        self.df = main_df

        if restore_dict:
            self.df_pack = {col: main_df[col].to_list() for col in main_df.columns}
        else:
            self.df_pack = main_df

        for inter_type in self.detail_packs.keys():
            detail_name = f'detail_{inter_type}'
            if detail_name in tables:
                detail_df = tables[detail_name]
                if restore_dict:
                    detail_cols = ['idx', 'frame'] + getattr(self, f'{inter_type.upper()}_COLS')
                    self.detail_packs[inter_type] = {
                        col: detail_df[col].to_list() if col in detail_df.columns else []
                        for col in detail_cols
                    }
                else:
                    self.detail_packs[inter_type] = detail_df
            else:
                if restore_dict:
                    detail_cols = ['idx', 'frame'] + getattr(self, f'{inter_type.upper()}_COLS')
                    self.detail_packs[inter_type] = {col: [] for col in detail_cols}
                else:
                    self.detail_packs[inter_type] = None

        return self


if __name__ == "__main__":
    from lazydock.gmx.mda.convert import PDBConverter
    test_data_dir = Path(__file__).parent.parent.parent / 'test_data/pull'
    tpr = str(test_data_dir / "pull.tpr")
    xtc = str(test_data_dir / "pull_center.xtc")
    gro = str(test_data_dir / "pull.gro")
    analyzer = TrajectoryAnalyzer(tpr, xtc, gro, tolerance=1e-4)
    analyzer.load_universe()
    analyzer.u.trajectory[0]
    converter = PDBConverter(filter_atoms_by_chains(analyzer.u.atoms, ['A', 'B', 'CL']), reindex=False)
    pdb_str = converter.fast_convert()
    analyzer.load_molecule(pdb_str, as_string=True)
    analyzer.align_with_mda(frame=0)
    analyzer.load_waters('SOL')
    analyzer.setup_detector()
    analyzer.precompute_detector_once()

    analyzer.update_frame(0)
    interactions = analyzer.detector.detect_all(verbose=True)
    analyzer.add_record(interactions, 0)
    interactions = analyzer.detect_frame_fast(0, verbose=True)
    pass