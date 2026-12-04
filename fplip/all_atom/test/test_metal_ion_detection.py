"""Metal-ion identification and ionic-metal grading tests.

Covers:
- element + single-atom residue recognition (CA, CAL aliases);
- exclusion of protein C-alpha and multi-atom metal residues;
- water O as a metal-binding candidate;
- Na/Mg/K/Ca ionic grading by CN/BVS instead of ideal-polyhedron RMS.
"""
import unittest

from fplip.all_atom import MoleculeComplex
from fplip.all_atom.interaction_detector import UnifiedInteractionDetector
from fplip.basic import config


def _atom(serial, name, resname, chain, resseq, x, y, z, element,
          record='HETATM'):
    """Format one fixed-column PDB atom record."""
    return (f"{record:<6}{serial:>5} {name:<4} {resname:>3} {chain:1}"
            f"{resseq:>4}    {x:>8.3f}{y:>8.3f}{z:>8.3f}"
            f"{1.0:>6.2f}{0.0:>6.2f}          {element:>2}")


class MetalIonDetectionTest(unittest.TestCase):
    def setUp(self):
        self._nohydro = config.NOHYDRO
        config.NOHYDRO = True

    def tearDown(self):
        config.NOHYDRO = self._nohydro

    def _load(self, pdb_text):
        return MoleculeComplex.from_pdb(
            pdb_text, as_string=True, fix_pdb=False)

    def test_single_atom_ca_and_cal_are_metal_ions(self):
        lines = [
            _atom(1, 'CA', 'CAL', 'A', 278, 0.0, 0.0, 0.0, 'CA'),
            _atom(2, 'CA', 'CA', 'B', 279, 10.0, 0.0, 0.0, 'CA'),
            # Protein C-alpha: element C, not a metal.
            _atom(3, 'CA', 'ALA', 'C', 280, 20.0, 0.0, 0.0, 'C', record='ATOM'),
            # Multi-atom residue containing Ca: not a single-atom ion.
            _atom(4, 'CA', 'LIG', 'D', 281, 30.0, 0.0, 0.0, 'CA'),
            _atom(5, 'C1', 'LIG', 'D', 281, 31.5, 0.0, 0.0, 'C'),
            'END',
        ]
        mol = self._load('\n'.join(lines))
        atoms = {(a.resname, a.chain, a.resnum): a
                 for a in mol.atom_container}

        self.assertEqual(atoms[('CAL', 'A', 278)].component_type, 'ion')
        self.assertEqual(atoms[('CA', 'B', 279)].component_type, 'ion')
        self.assertNotEqual(atoms[('ALA', 'C', 280)].component_type, 'ion')
        self.assertNotEqual(atoms[('LIG', 'D', 281)].component_type, 'ion')

        metal_keys = {(mol.atom_container[i].resname,
                       mol.atom_container[i].chain,
                       mol.atom_container[i].resnum)
                      for i in mol.topology.metals}
        self.assertEqual(metal_keys, {('CAL', 'A', 278), ('CA', 'B', 279)})
        self.assertEqual(len(mol.interaction_sites.metals), 2)

    def test_ionic_calcium_uses_cn_bvs_grading(self):
        # One Ca with an octahedral shell of water oxygens at 2.4 A.
        lines = [_atom(1, 'CA', 'CAL', 'A', 278, 0.0, 0.0, 0.0, 'CA')]
        waters = [
            (2.4, 0.0, 0.0), (-2.4, 0.0, 0.0),
            (0.0, 2.4, 0.0), (0.0, -2.4, 0.0),
            (0.0, 0.0, 2.4), (0.0, 0.0, -2.4),
        ]
        for serial, (x, y, z) in enumerate(waters, start=2):
            lines.append(_atom(serial, 'O', 'HOH', 'W', serial,
                               x, y, z, 'O'))
        lines.append('END')

        mol = self._load('\n'.join(lines))
        self.assertEqual(len(mol.topology.metals), 1)
        # Water O must be a metal-binding candidate.
        self.assertEqual(len(mol.interaction_sites.metal_binding), 6)

        detector = UnifiedInteractionDetector(mol)
        interactions = detector.detect_all()

        self.assertEqual(len(interactions['metal']), 6)
        self.assertEqual(len(interactions['metal_possible']), 0)
        for inter in interactions['metal']:
            self.assertEqual(inter.details['geometry'], 'irregular')
            self.assertEqual(inter.details['coordination_number'], 6)
            self.assertTrue(inter.details['cn_ok'])
            self.assertIsNotNone(inter.details['bvs'])


if __name__ == '__main__':
    unittest.main()
