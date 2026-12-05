"""
All-Atom Module Halogen Bond Detection Tests

Tests for halogen bonds (D-X...A, X = Cl/Br/I) in the all-atom module.

Covered properties:

- Only chlorine, bromine and iodine act as halogen-bond donors; fluorine never
  does, so a fluorine-only ligand yields no halogen bond (3shy / 5FO).
- The X...A distance obeys the per-halogen threshold
  (``config.HALOGEN_DIST_MAX_{CL,BR,I}``).
- The C-X...A donor angle and Y-O...X acceptor angle obey
  ``HALOGEN_DON_ANGLE`` / ``HALOGEN_ACC_ANGLE`` within ``HALOGEN_ANGLE_DEV``.

Fixtures are literature-validated complexes: 2w0s (BVP bromine to Asn65),
4agl (P84 iodine to Leu145) and 1p5e (TBS bromines to Ile10/Leu83).
"""

import unittest
from pathlib import Path

from fplip.all_atom.interaction_detector import UnifiedInteractionDetector
from fplip.all_atom.molecule_complex import MoleculeComplex
from fplip.basic import config

TEST_DIR = Path(__file__).parent.parent.parent / 'test'

# atomic number -> halogen bond donor element
HALOGEN_Z = {17: 'Cl', 35: 'Br', 53: 'I'}

HALOGEN_DIST_MAX = {
    'Cl': config.HALOGEN_DIST_MAX_CL,
    'Br': config.HALOGEN_DIST_MAX_BR,
    'I': config.HALOGEN_DIST_MAX_I,
}


def _donor_and_acceptor(inter, mol):
    """Split one halogen bond into (donor side, acceptor side).

    Each side is ``(resname, resnum, atom_name, atomic_num)``.

    ``_detect_halogen`` can find the same bond from the donor side and from the
    acceptor side, and ``_remove_duplicates`` keeps whichever record was created
    first, so the ``res_a``/``res_b`` order depends on residue iteration order.
    Normalising on the halogen atom keeps these tests about chemistry instead of
    about enumeration order.
    """
    sides = (
        (inter.res_a_name, inter.res_a_num, inter.atom_a_name,
         mol.atom_container[inter.atom_a_idx].atomic_num),
        (inter.res_b_name, inter.res_b_num, inter.atom_b_name,
         mol.atom_container[inter.atom_b_idx].atomic_num),
    )
    donors = [side for side in sides if side[3] in HALOGEN_Z]
    acceptors = [side for side in sides if side[3] not in HALOGEN_Z]
    if len(donors) != 1 or len(acceptors) != 1:
        raise AssertionError(f'halogen bond without exactly one halogen atom: {sides}')
    return donors[0], acceptors[0]


class AllAtomHalogenBondTest(unittest.TestCase):
    """Test halogen bond detection in all-atom module."""

    def setUp(self):
        """Set up test fixtures."""
        self.test_data_dir = str(TEST_DIR / 'pdb') + '/'
        # The halogen fixtures are the same complexes used by the
        # literature-validated tests, which run with automatic protonation.
        config.NOHYDRO = False

    def _analyze_complex(self, pdb_file: str):
        """Helper method to analyze a PDB file."""
        mol = MoleculeComplex()
        mol.load_pdb(self.test_data_dir + pdb_file)
        detector = UnifiedInteractionDetector(mol)
        interactions = detector.detect_all()
        return interactions, mol

    def _halogen_bonds(self, pdb_file: str):
        interactions, mol = self._analyze_complex(pdb_file)
        return interactions.get('halogen', []), mol

    def test_2w0s_bromine_bond_to_asn65(self):
        """BVP bromine ... Asn65 OD1, one bond per copy of the dimer."""
        bonds, mol = self._halogen_bonds('2w0s.pdb')

        self.assertEqual(len(bonds), 2,
                         "Should detect one Br...OD1 bond per dimer copy")

        for bond in bonds:
            donor, acceptor = _donor_and_acceptor(bond, mol)
            self.assertEqual(donor[0], 'BVP', "Donor should be the BVP bromine")
            self.assertEqual(donor[1], 1207)
            self.assertEqual(donor[3], 35, "Donor atom should be bromine")
            self.assertEqual(bond.details['halogen_type'], 'Br')
            self.assertEqual(acceptor[0], 'ASN')
            self.assertEqual(acceptor[1], 65)
            self.assertEqual(acceptor[2], 'OD1')
            self.assertLess(bond.distance, HALOGEN_DIST_MAX['Br'])
            self.assertGreater(bond.distance, config.MIN_DIST)

    def test_4agl_iodine_bond_to_leu145(self):
        """P84 iodine ... Leu145 backbone carbonyl oxygen."""
        bonds, mol = self._halogen_bonds('4agl.pdb')

        self.assertEqual(len(bonds), 2, "Should detect one I...O bond per copy")

        for bond in bonds:
            donor, acceptor = _donor_and_acceptor(bond, mol)
            self.assertEqual(donor[0], 'P84')
            self.assertEqual(donor[1], 400)
            self.assertEqual(donor[3], 53, "Donor atom should be iodine")
            self.assertEqual(bond.details['halogen_type'], 'I')
            self.assertEqual(acceptor[0], 'LEU')
            self.assertEqual(acceptor[1], 145)
            self.assertEqual(acceptor[2], 'O')
            self.assertLess(bond.distance, HALOGEN_DIST_MAX['I'])
            self.assertGreater(bond.distance, config.MIN_DIST)

    def test_1p5e_bromine_bonds_to_ile10_and_leu83(self):
        """TBS bromines ... Ile10 and Leu83 backbone oxygens."""
        bonds, mol = self._halogen_bonds('1p5e.pdb')

        self.assertEqual(len(bonds), 3, "Should detect three TBS Br...O bonds")

        partners = set()
        for bond in bonds:
            donor, acceptor = _donor_and_acceptor(bond, mol)
            self.assertEqual(donor[0], 'TBS')
            self.assertEqual(donor[3], 35)
            self.assertEqual(bond.details['halogen_type'], 'Br')
            self.assertEqual(acceptor[2], 'O')
            partners.add(acceptor[1])
            self.assertLess(bond.distance, HALOGEN_DIST_MAX['Br'])

        self.assertEqual(partners, {10, 83},
                         "Bromines should contact Ile10 and Leu83")

    def test_fluorine_only_ligand_has_no_halogen_bond(self):
        """5FO in 3shy only carries fluorine, which is never a donor."""
        bonds, _ = self._halogen_bonds('3shy.pdb')
        self.assertEqual(bonds, [],
                         "Fluorine-only ligands must not produce halogen bonds")

    def test_fluorine_never_acts_as_donor(self):
        """No detected bond may be donated by fluorine."""
        for pdb_file in ('2w0s.pdb', '4agl.pdb', '1p5e.pdb'):
            bonds, mol = self._halogen_bonds(pdb_file)
            self.assertTrue(bonds, f"{pdb_file} should contain halogen bonds")
            for bond in bonds:
                donor, _ = _donor_and_acceptor(bond, mol)
                self.assertNotEqual(donor[3], 9,
                                    "Fluorine must be excluded as a halogen donor")
                self.assertIn(bond.details['halogen_type'], HALOGEN_DIST_MAX)

    def test_distance_and_angle_criteria(self):
        """Every bond satisfies the per-element distance and angle criteria."""
        max_dev = config.HALOGEN_ANGLE_DEV

        for pdb_file in ('2w0s.pdb', '4agl.pdb', '1p5e.pdb'):
            bonds, _ = self._halogen_bonds(pdb_file)

            for bond in bonds:
                htype = bond.details['halogen_type']
                self.assertLess(bond.distance, HALOGEN_DIST_MAX[htype],
                                f"{pdb_file}: {htype} distance {bond.distance:.2f} "
                                f"exceeds {HALOGEN_DIST_MAX[htype]}")
                self.assertGreater(bond.distance, config.MIN_DIST)

                don_angle = bond.details['don_angle']
                self.assertGreater(don_angle,
                                   config.HALOGEN_DON_ANGLE - max_dev,
                                   f"{pdb_file}: donor angle {don_angle:.1f} too small")

                acc_angle = bond.details['acc_angle']
                if acc_angle is not None:
                    self.assertGreater(acc_angle, config.HALOGEN_ACC_ANGLE - max_dev)
                    self.assertLess(acc_angle, config.HALOGEN_ACC_ANGLE + max_dev)


if __name__ == '__main__':
    unittest.main()
