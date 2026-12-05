"""
All-Atom CUDA Module Salt Bridge Detection Tests

Tests for salt bridge detection in the all-atom-cuda module,
aligned with original PLIP test cases.

Default backend: torch (CUDA)
"""

import os
import unittest
from pathlib import Path

from fplip.all_atom.molecule_complex import MoleculeComplex
from fplip.all_atom_cuda import CudaInteractionDetector
from fplip.all_atom_cuda.numpy_backend import NumPyBackend

# Try to import Torch backend; it is only usable when a CUDA device is present
try:
    import torch

    from fplip.all_atom_cuda.torch_backend import TorchBackend
    TORCH_AVAILABLE = torch.cuda.is_available()
except Exception:
    TORCH_AVAILABLE = False

# Try to import CuPy backend; it is only usable when a CUDA device is present
try:
    import cupy as cp

    from fplip.all_atom_cuda.cupy_backend import CuPyBackend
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
        if not CUPY_AVAILABLE:
            raise ImportError("CuPy is not available")
        return CuPyBackend()
    elif name == 'torch':
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is not available")
        return TorchBackend()
    else:
        raise ValueError(f"Unknown backend: {name}")

TEST_DIR = Path(__file__).parent.parent.parent / 'test'

class AllAtomCUDASaltBridgeTest(unittest.TestCase):
    """Test salt bridge detection in all-atom-cuda module."""

    def setUp(self):
        """Set up test fixtures."""
        self.test_data_dir = str(TEST_DIR / 'pdb') + '/'
        self.backend = get_backend()

    def _analyze_complex(self, pdb_file: str):
        """Helper method to analyze a PDB file using CudaInteractionDetector."""
        mol = MoleculeComplex()
        mol.load_pdb(self.test_data_dir + pdb_file)
        detector = CudaInteractionDetector(mol, backend=self.backend)
        interactions = detector.detect_all()
        return interactions, mol

    def test_4yb0_phosphate_groups(self):
        """Test phosphate group detection for nucleic acid ligand C2E (4yb0).

        C2E (c-di-GMP) contains phosphate groups that should be identified
        as negatively charged.
        """
        mol = MoleculeComplex()
        mol.load_pdb(self.test_data_dir + '4yb0.pdb')

        # Should identify phosphate groups. The negative charge sits on the
        # deprotonated oxygens, not on the phosphorus itself.
        neg_charged = [mol.atom_container[idx]
                       for idx in mol.interaction_sites.negative_atoms]

        # Find the phosphate oxygens of C2E (c-di-GMP)
        c2e_phosphate_o = [atom for atom in neg_charged
                          if atom.resname == 'C2E' and atom.atomic_num == 8]

        self.assertTrue(len(c2e_phosphate_o) > 0,
                       "Should identify phosphate oxygen atoms in C2E")

        # Phosphorus is strongly delta-positive and is not a charge atom
        c2e_phosphorus = [atom for atom in neg_charged
                         if atom.resname == 'C2E' and atom.atomic_num == 15]

        self.assertEqual(c2e_phosphorus, [],
                         "Phosphorus should not be reported as a charge atom")

    def test_1vsn_saltbridge_detection(self):
        """Test salt bridge detection for 1vsn.

        1vsn contains charged residues (ARG, LYS, ASP, GLU)
        that may form salt bridges.
        """
        interactions, _ = self._analyze_complex('1vsn.pdb')
        saltbridges = interactions.get('saltbridge', [])

        # Should detect salt bridges
        self.assertTrue(len(saltbridges) > 0,
                       "Should detect salt bridges in 1vsn")

    def test_saltbridge_geometry(self):
        """Test that detected salt bridges have reasonable geometry."""
        interactions, _ = self._analyze_complex('1vsn.pdb')
        saltbridges = interactions.get('saltbridge', [])

        for sb in saltbridges:
            # Salt bridge distance should be < 5.5 Å
            self.assertTrue(sb.distance < 5.5,
                          f"Salt bridge distance {sb.distance} too large")

            # Should involve charged residues
            charged_pos = {'ARG', 'LYS', 'HIS'}
            charged_neg = {'ASP', 'GLU'}

            has_pos = sb.res_a_name in charged_pos or sb.res_b_name in charged_pos
            has_neg = sb.res_a_name in charged_neg or sb.res_b_name in charged_neg

            # Note: In all-atom mode, we don't distinguish ligand/receptor
            # So both could be protein residues
            self.assertTrue(has_pos or has_neg,
                          "Salt bridge should involve charged residues")

    def test_charge_identification(self):
        """Test that charged groups are correctly identified."""
        mol = MoleculeComplex()
        mol.load_pdb(self.test_data_dir + '1vsn.pdb')

        # Should identify positive charges
        pos_charged = [mol.atom_container[idx]
                       for idx in mol.interaction_sites.positive_atoms]
        self.assertTrue(len(pos_charged) > 0,
                       "Should identify positively charged groups")

        # Should identify negative charges
        neg_charged = [mol.atom_container[idx]
                       for idx in mol.interaction_sites.negative_atoms]
        self.assertTrue(len(neg_charged) > 0,
                       "Should identify negatively charged groups")

        # Check for specific charged residues
        pos_residues = set(atom.resname for atom in pos_charged)
        neg_residues = set(atom.resname for atom in neg_charged)

        expected_pos = {'ARG', 'LYS', 'HIS'}
        expected_neg = {'ASP', 'GLU'}

        self.assertTrue(len(pos_residues & expected_pos) > 0,
                       "Should identify ARG, LYS, or HIS as positive")
        self.assertTrue(len(neg_residues & expected_neg) > 0,
                       "Should identify ASP or GLU as negative")

    def test_1x0n_saltbridge(self):
        """Test salt bridge detection for 1x0n with DTF ligand.

        Original PLIP test case for salt bridges.
        """
        interactions, _ = self._analyze_complex('1x0n_state_1.pdb')
        saltbridges = interactions.get('saltbridge', [])

        # Should detect salt bridges
        self.assertTrue(len(saltbridges) > 0,
                       "Should detect salt bridges in 1x0n")

        # Find salt bridges involving DTF ligand
        dtf_bridges = [sb for sb in saltbridges
                      if sb.res_a_name == 'DTF' or sb.res_b_name == 'DTF']

        # DTF is a charged ligand, should form salt bridges
        self.assertTrue(len(dtf_bridges) > 0,
                       "Should detect salt bridges with DTF ligand")

    def test_saltbridge_consistency(self):
        """Test that salt bridge detection is consistent."""
        counts = []

        for _ in range(3):
            interactions, _ = self._analyze_complex('1vsn.pdb')
            saltbridges = interactions.get('saltbridge', [])
            counts.append(len(saltbridges))

        # Should get consistent results
        self.assertEqual(len(set(counts)), 1,
                        "Salt bridge detection should be consistent")


if __name__ == '__main__':
    unittest.main()
