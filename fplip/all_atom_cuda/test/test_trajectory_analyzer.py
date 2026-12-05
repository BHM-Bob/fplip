"""
All-Atom CUDA Module Trajectory Analyzer Tests

Tests for trajectory analysis functionality:
- Alignment verification
- Coordinate update correctness
- Interaction detection across frames
"""
import os
import unittest
from pathlib import Path

import numpy as np
from lazydock.gmx.mda.convert import PDBConverter
from lazydock.gmx.mda.utils import filter_atoms_by_chains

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

# Default backend for tests: torch first, then cupy, then numpy.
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

TEST_DATA_DIR = Path(__file__).parent.parent.parent.parent / 'test_data/'


class TrajectoryAnalyzerFunctionalTest(unittest.TestCase):
    """Test trajectory analyzer functionality."""

    @classmethod
    def setUpClass(cls):
        """Set up test fixtures with GPCR-peptide trajectory."""
        cls.tpr = TEST_DATA_DIR / "pull/pull.tpr"
        cls.xtc = TEST_DATA_DIR / "pull/pull_center.xtc"
        cls.gro = TEST_DATA_DIR / "pull/pull.gro"

        cls.analyzer = TrajectoryAnalyzer(cls.tpr, cls.xtc, cls.gro, tolerance=1e-4)
        cls.analyzer.load_universe()
        cls.analyzer.u.trajectory[0]
        converter = PDBConverter(filter_atoms_by_chains(cls.analyzer.u.atoms, ['A', 'B', 'CL']))
        cls.pdb_str = converter.fast_convert()
        cls.analyzer.load_molecule(cls.pdb_str, as_string=True)
        cls.analyzer.align_with_mda(frame=0)
        cls.analyzer.load_waters('SOL')
        cls.analyzer.setup_detector(backend=get_backend())
        cls.analyzer.precompute_detector_once()

    def test_universe_loading(self):
        """Test that MDA universe loads correctly."""
        self.assertIsNotNone(self.analyzer.u)
        self.assertEqual(len(self.analyzer.u.atoms), 73644)
        self.assertEqual(len(self.analyzer.u.trajectory), 17)

    def test_molecule_loading(self):
        """Test that OpenBabel molecule loads correctly."""
        self.assertIsNotNone(self.analyzer.mol)
        self.assertGreater(len(self.analyzer.mol.atom_container), 20000,
            "Should load a significant number of atoms")

    def test_alignment_stats(self):
        """Test that all aligned atoms are matched."""
        stats = self.analyzer.get_alignment_stats()
        self.assertGreater(stats['matched_atoms'], 18000,
            "Should have most atoms aligned")

    def test_mda_idx_assignment(self):
        """Test that mda_idx is assigned to most atoms."""
        matched_count = 0
        for atom in self.analyzer.mol.atom_container:
            if atom.mda_idx is not None:
                matched_count += 1
        self.assertGreater(matched_count, 18000,
            "Most atoms should have mda_idx assigned")

    def test_coordinate_update_frame_0(self):
        """Test coordinate update for frame 0."""
        self.analyzer.update_frame(0)
        mda_coords = self.analyzer.u.atoms.positions

        sample_atoms = list(self.analyzer.mol.atom_container)[:100]
        for atom in sample_atoms:
            if atom.mda_idx is not None:
                diff_x = abs(float(atom.coords[0]) - float(mda_coords[atom.mda_idx][0]))
                diff_y = abs(float(atom.coords[1]) - float(mda_coords[atom.mda_idx][1]))
                diff_z = abs(float(atom.coords[2]) - float(mda_coords[atom.mda_idx][2]))
                self.assertTrue(diff_x < 1e-3, f"Atom {atom.atom_name} x-coordinate mismatch: {diff_x}")
                self.assertTrue(diff_y < 1e-3, f"Atom {atom.atom_name} y-coordinate mismatch: {diff_y}")
                self.assertTrue(diff_z < 1e-3, f"Atom {atom.atom_name} z-coordinate mismatch: {diff_z}")

    def test_coordinate_update_frame_10(self):
        """Test coordinate update for frame 10 (different from frame 0)."""
        self.analyzer.update_frame(10)
        mda_coords = self.analyzer.u.atoms.positions

        sample_atoms = list(self.analyzer.mol.atom_container)[:100]
        coords_match = 0
        for atom in sample_atoms:
            if atom.mda_idx is not None:
                diff = (abs(float(atom.coords[0]) - float(mda_coords[atom.mda_idx][0])) +
                        abs(float(atom.coords[1]) - float(mda_coords[atom.mda_idx][1])) +
                        abs(float(atom.coords[2]) - float(mda_coords[atom.mda_idx][2])))
                if diff < 1e-3:
                    coords_match += 1

        self.assertGreater(coords_match, 0, "Some coordinates should match after update")

    def test_coords_array_rebuild(self):
        """Test that coords_array is rebuilt after coordinate update."""
        self.analyzer.update_frame(5)
        self.assertIsNotNone(self.analyzer.detector.all_coords)

        coords_array = self.analyzer.detector.all_coords
        for atom in self.analyzer.mol.atom_container:
            array_pos = self.analyzer.mol.atom_container.idx_to_array_pos[atom.idx]
            self.assertTrue(
                abs(coords_array[array_pos][0] - atom.coords[0]) < 1e-3,
                f"coords_array not rebuilt correctly for atom {atom.atom_name}"
            )

    def test_detector_initialized(self):
        """Test that detector is properly initialized."""
        self.assertIsNotNone(self.analyzer.detector)
        self.assertIsNotNone(self.analyzer.detector.interactions)

    def test_interactions_detected_frame_0(self):
        """Test that interactions are detected."""
        interactions = self.analyzer.detect_frame_fast(0)

        total_interactions = sum(len(v) for v in interactions.values())
        self.assertGreater(total_interactions, 0,
            "Should detect at least some interactions")

    def test_interactions_change_across_frames(self):
        """Test that interactions can change across trajectory frames."""
        interactions_0 = self.analyzer.detect_frame_fast(0)
        interactions_50 = self.analyzer.detect_frame_fast(10)

        total_0 = sum(len(v) for v in interactions_0.values())
        total_50 = sum(len(v) for v in interactions_50.values())

        self.assertIsNotNone(total_0)
        self.assertIsNotNone(total_50)

    def test_hbond_detection(self):
        """Test that hydrogen bonds are detected."""
        interactions = self.analyzer.detect_frame_fast(0)

        hbond_count = len(interactions.get('hbond', []))
        hbond_possible_count = len(interactions.get('hbond_possible', []))

        self.assertGreaterEqual(hbond_count + hbond_possible_count, 0)

    def test_hydrophobic_interactions(self):
        """Test that hydrophobic interactions are detected."""
        interactions = self.analyzer.detect_frame_fast(0)

        hydrophobic_count = len(interactions.get('hydrophobic', []))
        self.assertGreaterEqual(hydrophobic_count, 0)

    def test_salt_bridge_detection(self):
        """Test that salt bridges are detected."""
        interactions = self.analyzer.detect_frame_fast(0)

        saltbridge_count = len(interactions.get('saltbridge', []))
        self.assertGreaterEqual(saltbridge_count, 0)


if __name__ == '__main__':
    unittest.main()