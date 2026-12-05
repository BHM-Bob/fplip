"""
All-Atom CUDA Module Trajectory Analyzer Performance Tests

Performance benchmarks for trajectory analysis:
- Alignment performance
- Coordinate update performance
- Frame iteration performance
- Water loading performance
"""
import os
import time
import unittest
from pathlib import Path

import numpy as np
from lazydock.gmx.mda.convert import PDBConverter
from lazydock.gmx.mda.utils import filter_atoms_by_chains
from tqdm import tqdm

from fplip.all_atom_cuda.cupy_backend import CuPyBackend
from fplip.all_atom_cuda.numpy_backend import NumPyBackend
from fplip.all_atom_cuda.torch_backend import TorchBackend
from fplip.all_atom_cuda.trajectory_analyzer import TrajectoryAnalyzer

# Try to use Torch backend; it is only usable when a CUDA device is present
try:
    import torch
    TORCH_AVAILABLE = torch.cuda.is_available()
except Exception:
    TORCH_AVAILABLE = False

# Try to use CuPy backend; it is only usable when a CUDA device is present
try:
    import cupy as cp
    CUPY_AVAILABLE = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    CUPY_AVAILABLE = False

# Default backend for benchmarks: torch first, then cupy, then numpy.
# ALL_ATOM_CUDA_TEST_BACKEND overrides the auto-detection.
DEFAULT_BACKEND = os.environ.get('ALL_ATOM_CUDA_TEST_BACKEND') or (
    'torch' if TORCH_AVAILABLE else 'cupy' if CUPY_AVAILABLE else 'numpy')


def get_backend(backend_name=None):
    """Get compute backend by name.

    Args:
        backend_name: Backend name ('numpy', 'cupy', 'torch') or None for default

    Returns:
        ComputeBackend instance
    """
    name = backend_name or DEFAULT_BACKEND

    if name == 'numpy':
        return NumPyBackend()
    elif name == 'cupy':
        return CuPyBackend()
    elif name == 'torch':
        return TorchBackend()
    else:
        raise ValueError(f"Unknown backend: {name}")

TEST_DATA_DIR = Path(__file__).parent.parent.parent.parent / 'test_data'

class TrajectoryAnalyzerPerformanceTest(unittest.TestCase):
    """Performance test for trajectory analyzer."""

    @classmethod
    def setUpClass(cls):
        """Set up test fixtures with GPCR-peptide trajectory."""
        cls.tpr = str(TEST_DATA_DIR / "pull/pull.tpr")
        cls.xtc = str(TEST_DATA_DIR / "pull/pull_center.xtc")
        cls.gro = str(TEST_DATA_DIR / "pull/pull.gro")

    def setUp(self):
        """Each benchmark needs a pristine analyzer.

        ``load_waters()`` appends atoms to the chemistry layer and refuses to run
        once a detector exists, so the analyzer cannot be shared across test
        methods.
        """
        self.analyzer = TrajectoryAnalyzer(self.tpr, self.xtc, self.gro, tolerance=1e-4)

    def test_universe_loading_performance(self):
        """Benchmark MDA universe loading."""
        times = []
        for _ in range(3):
            analyzer = TrajectoryAnalyzer(self.tpr, self.xtc, self.gro, tolerance=1e-4)
            start = time.perf_counter()
            analyzer.load_universe()
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        print(f"\n[PERF] Universe loading:")
        print(f"  Average: {np.mean(times)*1000:.2f} ms")
        print(f"  Min: {np.min(times)*1000:.2f} ms")
        print(f"  Max: {np.max(times)*1000:.2f} ms")

    def test_pdb_conversion_performance(self):
        """Benchmark PDB conversion from MDA to OpenBabel format."""
        self.analyzer.load_universe()
        self.analyzer.u.trajectory[0]

        times = []
        for _ in range(3):
            start = time.perf_counter()
            converter = PDBConverter(filter_atoms_by_chains(self.analyzer.u.atoms, ['A', 'B', 'CL']))
            pdb_str = converter.fast_convert()
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        print(f"\n[PERF] PDB conversion (frame 0, filtered chains A/B/CL):")
        print(f"  Average: {np.mean(times)*1000:.2f} ms")
        print(f"  Min: {np.min(times)*1000:.2f} ms")
        print(f"  Max: {np.max(times)*1000:.2f} ms")
        print(f"  PDB string length: {len(pdb_str)} chars")

    def test_molecule_loading_performance(self):
        """Benchmark OpenBabel molecule loading."""
        self.analyzer.load_universe()
        self.analyzer.u.trajectory[0]
        converter = PDBConverter(filter_atoms_by_chains(self.analyzer.u.atoms, ['A', 'B', 'CL']))
        pdb_str = converter.fast_convert()

        times = []
        for _ in range(3):
            start = time.perf_counter()
            self.analyzer.load_molecule(pdb_str, as_string=True)
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        print(f"\n[PERF] Molecule loading (OpenBabel):")
        print(f"  Average: {np.mean(times)*1000:.2f} ms")
        print(f"  Min: {np.min(times)*1000:.2f} ms")
        print(f"  Max: {np.max(times)*1000:.2f} ms")
        print(f"  Atoms: {len(self.analyzer.mol.atom_container)}")

    def test_kdtree_alignment_performance(self):
        """Benchmark KD-tree based alignment."""
        self.analyzer.load_universe()
        self.analyzer.u.trajectory[0]
        converter = PDBConverter(filter_atoms_by_chains(self.analyzer.u.atoms, ['A', 'B', 'CL']))
        pdb_str = converter.fast_convert()
        self.analyzer.load_molecule(pdb_str, as_string=True)

        build_times = []
        align_times = []
        total_times = []

        for _ in range(3):
            start = time.perf_counter()
            self.analyzer.u.trajectory[0]
            mda_coords = self.analyzer.u.atoms.positions

            from scipy.spatial import cKDTree
            build_start = time.perf_counter()
            tree = cKDTree(mda_coords)
            build_elapsed = time.perf_counter() - build_start

            align_start = time.perf_counter()
            matched, unmatched = 0, 0
            for atom in self.analyzer.mol.atom_container:
                dist, idx = tree.query(atom.coords)
                if dist < 1e-4:
                    atom.mda_idx = idx
                    matched += 1
                else:
                    atom.mda_idx = None
                    unmatched += 1
            align_elapsed = time.perf_counter() - align_start
            total_elapsed = time.perf_counter() - start

            build_times.append(build_elapsed)
            align_times.append(align_elapsed)
            total_times.append(total_elapsed)

        print(f"\n[PERF] KD-tree alignment (filtered chains A/B/CL):")
        print(f"  Tree building:")
        print(f"    Average: {np.mean(build_times)*1000:.2f} ms")
        print(f"    Min: {np.min(build_times)*1000:.2f} ms")
        print(f"  Atom alignment:")
        print(f"    Average: {np.mean(align_times)*1000:.2f} ms")
        print(f"    Min: {np.min(align_times)*1000:.2f} ms")
        print(f"  Total (tree + alignment):")
        print(f"    Average: {np.mean(total_times)*1000:.2f} ms")
        print(f"    Min: {np.min(total_times)*1000:.2f} ms")
        print(f"  Matched atoms: {matched}")
        print(f"  Unmatched atoms: {unmatched}")

    def test_coordinate_update_performance(self):
        """Benchmark coordinate update for a single frame."""
        self.analyzer.load_universe()
        self.analyzer.u.trajectory[0]
        converter = PDBConverter(filter_atoms_by_chains(self.analyzer.u.atoms, ['A', 'B', 'CL']))
        pdb_str = converter.fast_convert()
        self.analyzer.load_molecule(pdb_str, as_string=True)
        self.analyzer.align_with_mda(frame=0)
        self.analyzer.load_waters('SOL')
        self.analyzer.setup_detector(backend=get_backend())

        read_times, times, water_filter_times = [], [], []
        for frame_idx in tqdm(range(10), desc="test_coordinate_update_performance"):
            start = time.perf_counter()
            self.analyzer.u.trajectory[frame_idx]
            mda_coords = self.analyzer.u.atoms.positions
            read_times.append(time.perf_counter() - start)

            start = time.perf_counter()
            self.analyzer.detector.update_coords(mda_coords)
            times.append(time.perf_counter() - start)

            start = time.perf_counter()
            self.analyzer.filter_distant_waters()
            water_filter_times.append(time.perf_counter() - start)

        print(f"\n[PERF] Coordinate update per frame (with waters):")
        print(f"  Read Average: {np.mean(read_times)*1000:.2f} ms")
        print(f"  Read Min: {np.min(read_times)*1000:.2f} ms")
        print(f"  Update coords Average: {np.mean(times)*1000:.2f} ms")
        print(f"  Update coords Min: {np.min(times)*1000:.2f} ms")
        print(f"  Filter water Average: {np.mean(water_filter_times)*1000:.2f} ms")
        print(f"  Filter water Min: {np.min(water_filter_times)*1000:.2f} ms")

    def test_detect_all_performance(self):
        """Benchmark detect_all for a single frame."""
        self.analyzer.load_universe()
        self.analyzer.u.trajectory[0]
        converter = PDBConverter(filter_atoms_by_chains(self.analyzer.u.atoms, ['A', 'B', 'CL']))
        pdb_str = converter.fast_convert()
        self.analyzer.load_molecule(pdb_str, as_string=True)
        self.analyzer.align_with_mda(frame=0)
        self.analyzer.load_waters('SOL')
        self.analyzer.setup_detector(backend=get_backend())
        self.analyzer.update_frame(0)

        times = []
        for _ in tqdm(range(5), desc="test_detect_all_performance"):
            start = time.perf_counter()
            interactions = self.analyzer.detector.detect_all(verbose=True)
            times.append(time.perf_counter() - start)

        total_interactions = sum(len(v) for v in interactions.values())

        print(f"\n[PERF] detect_all per frame (with waters):")
        print(f"  Average: {np.mean(times)*1000:.2f} ms")
        print(f"  Min: {np.min(times)*1000:.2f} ms")
        print(f"  Max: {np.max(times)*1000:.2f} ms")
        print(f"  Interactions detected: {total_interactions}")

    def test_water_loading_performance(self):
        """Benchmark water molecule loading via load_waters()."""
        self.analyzer.load_universe()
        self.analyzer.u.trajectory[0]
        converter = PDBConverter(filter_atoms_by_chains(self.analyzer.u.atoms, ['A', 'B', 'CL']))
        pdb_str = converter.fast_convert()
        self.analyzer.load_molecule(pdb_str, as_string=True)
        self.analyzer.align_with_mda(frame=0)

        times = []
        for _ in range(3):
            start = time.perf_counter()
            self.analyzer.load_waters('SOL')
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        n_waters = len(self.analyzer.water_atoms)
        # ``water_residues`` only exists after setup_detector(); load_waters()
        # publishes the residues as ``water_residues_dict``.
        n_water_residues = len(self.analyzer.water_residues_dict)

        print(f"\n[PERF] Water loading (load_waters):")
        print(f"  Average: {np.mean(times)*1000:.2f} ms")
        print(f"  Min: {np.min(times)*1000:.2f} ms")
        print(f"  Max: {np.max(times)*1000:.2f} ms")
        print(f"  Water atoms loaded: {n_waters}")
        print(f"  Water residues loaded: {n_water_residues}")

    def test_full_iteration_performance(self):
        """Benchmark full iteration over multiple frames."""
        self.analyzer.load_universe()
        self.analyzer.u.trajectory[0]
        converter = PDBConverter(filter_atoms_by_chains(self.analyzer.u.atoms, ['A', 'B', 'CL']))
        pdb_str = converter.fast_convert()
        self.analyzer.load_molecule(pdb_str, as_string=True)
        self.analyzer.align_with_mda(frame=0)
        self.analyzer.load_waters('SOL')
        self.analyzer.setup_detector(backend=get_backend())
        self.analyzer.precompute_detector_once()

        n_frames = 10
        frame_times = []
        detect_times = []

        for frame_idx in tqdm(range(n_frames), desc="test_full_iteration_performance"):
            start = time.perf_counter()
            self.analyzer.update_frame(frame_idx)
            frame_times.append(time.perf_counter() - start)

            start = time.perf_counter()
            interactions = self.analyzer.detector.detect_all(verbose=True)
            detect_times.append(time.perf_counter() - start)

        total_interactions = sum(len(v) for v in interactions.values())

        print(f"\n[PERF] Full iteration ({n_frames} frames, with waters):")
        print(f"  Coordinate update:")
        print(f"    Average per frame: {np.mean(frame_times)*1000:.2f} ms")
        print(f"  detect_all:")
        print(f"    Average per frame: {np.mean(detect_times)*1000:.2f} ms")
        print(f"  Total per frame (update + detect):")
        print(f"    Average: {(np.mean(frame_times) + np.mean(detect_times))*1000:.2f} ms")
        print(f"  Final frame interactions: {total_interactions}")


    def precompute_detector_once(self):
        """Benchmark the overhead of precompute_detector_once."""
        self.analyzer.load_universe()
        self.analyzer.u.trajectory[0]
        converter = PDBConverter(filter_atoms_by_chains(self.analyzer.u.atoms, ['A', 'B', 'CL']))
        pdb_str = converter.fast_convert()
        self.analyzer.load_molecule(pdb_str, as_string=True)
        self.analyzer.align_with_mda(frame=0)
        self.analyzer.load_waters('SOL')
        self.analyzer.setup_detector(backend=get_backend())

        start = time.perf_counter()
        self.analyzer.precompute_detector_once()
        elapsed = time.perf_counter() - start
        self.analyzer._detector_precomputed = False

        print(f"\n[PERF] setup_detector_once overhead:")
        print(f"  : {elapsed*1000:.2f} ms")


if __name__ == '__main__':
    unittest.main(verbosity=2)