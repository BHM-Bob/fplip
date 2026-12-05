"""CPU vs CUDA parity test.

The CUDA detector only replaces the compute-heavy parts (distance / angle
calculations) and must therefore produce exactly the same interactions as the
CPU detector for the same molecule.  This test pins that contract down: both
detectors run on the same PDB and their interaction sets are compared as
multisets of (unordered residue/atom pair, rounded distance).

Runs on the NumPy backend, so no GPU is required.
"""
import unittest
from collections import Counter
from pathlib import Path

from fplip.all_atom.interaction_detector import UnifiedInteractionDetector
from fplip.all_atom.molecule_complex import MoleculeComplex
from fplip.all_atom_cuda.cuda_detector import CudaInteractionDetector
from fplip.all_atom_cuda.numpy_backend import NumPyBackend
from fplip.basic import config


def _entry_key(inter):
    """Order-independent identity of one interaction."""
    left = (inter.res_a_name, inter.res_a_chain, inter.res_a_num, inter.atom_a_name)
    right = (inter.res_b_name, inter.res_b_chain, inter.res_b_num, inter.atom_b_name)
    distance = None if inter.distance is None else round(float(inter.distance), 2)
    return (inter.type,) + tuple(sorted((left, right))) + (distance,)


class TestCpuCudaParity(unittest.TestCase):
    """Every interaction type must match between the CPU and CUDA pipelines."""

    test_data_dir = str(Path(__file__).resolve().parent.parent.parent / 'test' / 'pdb') + '/'
    repo_root = Path(__file__).resolve().parents[3]
    # 1rmd: Zn coordination; 2zoz: salt bridges / pi-cation;
    # GPCR_pep: peptide complex with the full H-bond / water pipeline.
    cases = {
        '1rmd': Path(test_data_dir) / '1rmd.pdb',
        '2zoz': Path(test_data_dir) / '2zoz.pdb',
        'GPCR_pep': repo_root / 'test_data' / 'GPCR_pep.pdb',
    }

    @classmethod
    def setUpClass(cls):
        cls._nohydro = config.NOHYDRO
        config.NOHYDRO = True

    @classmethod
    def tearDownClass(cls):
        config.NOHYDRO = cls._nohydro

    def _run_both(self, pdb_file: Path):
        mol = MoleculeComplex()
        mol.load_pdb(str(pdb_file))
        cpu = UnifiedInteractionDetector(mol).detect_all()
        cuda = CudaInteractionDetector(mol, backend=NumPyBackend()).detect_all()
        return cpu, cuda

    def test_interaction_sets_match(self):
        for case, pdb_file in self.cases.items():
            with self.subTest(pdb=case):
                cpu, cuda = self._run_both(pdb_file)
                for itype in sorted(set(cpu) | set(cuda)):
                    cpu_entries = Counter(_entry_key(i) for i in cpu.get(itype, []))
                    cuda_entries = Counter(_entry_key(i) for i in cuda.get(itype, []))
                    if cpu_entries == cuda_entries:
                        continue
                    only_cpu = sorted((cpu_entries - cuda_entries).elements())[:5]
                    only_cuda = sorted((cuda_entries - cpu_entries).elements())[:5]
                    self.fail(
                        f'{case} [{itype}] mismatch: '
                        f'cpu={sum(cpu_entries.values())} cuda={sum(cuda_entries.values())}; '
                        f'only cpu={only_cpu}; only cuda={only_cuda}')

    def test_backend_is_accessible(self):
        """The detector keeps the backend it was built with, so parallel
        workers can rebuild it with the same backend/device."""
        backend = NumPyBackend()
        mol = MoleculeComplex()
        mol.load_pdb(str(self.cases['1rmd']))
        detector = CudaInteractionDetector(mol, backend=backend)
        self.assertIs(detector.backend, backend)
        self.assertEqual(detector.backend.name, 'numpy')


if __name__ == '__main__':
    unittest.main()
