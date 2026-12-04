"""Chemical group / protonation-state classification tests.

Covers the imidazole chemical group (``chemical_groups/imidazole.py``):
histidine tautomers with explicit ring hydrogens, the no-hydrogen default,
metal coordination, and ligand imidazoles built from SMILES.
"""

import os
import tempfile
import unittest
from pathlib import Path

from openbabel import pybel

from fplip.all_atom.interaction_detector import UnifiedInteractionDetector
from fplip.all_atom.molecule_complex import MoleculeComplex
from fplip.basic import config

TEST_DIR = Path(__file__).parent.parent.parent / 'test'


def _imidazole_states(mol):
    """Imidazole group states, flattened into a legacy-shaped dict view."""
    states = []
    for group in mol.chemical_groups:
        if group.kind != 'imidazole':
            continue
        state = group.state
        states.append({
            'ring': list(group.ring_atoms),
            'n': list(state['n']),
            'kind': state['protonation'],
            'charge': group.charge,
            'donors': state['donors'],
            'acceptors': list(state['accepting']),
        })
    return states


class ImidazoleTestBase(unittest.TestCase):
    def setUp(self):
        self._nohydro = config.NOHYDRO
        config.NOHYDRO = True  # use only the hydrogens present in the input

    def tearDown(self):
        config.NOHYDRO = self._nohydro

    @staticmethod
    def _pdb_from_smiles(smiles):
        mol = pybel.readstring('smi', smiles)
        mol.addh()
        mol.make3D()
        return mol.write('pdb')

    def _analyse_pdb_text(self, pdb_text):
        fd, path = tempfile.mkstemp(suffix='.pdb')
        os.close(fd)
        try:
            with open(path, 'w') as fh:
                fh.write(pdb_text)
            mol = MoleculeComplex()
            mol.load_pdb(path)
        finally:
            os.unlink(path)
        return mol, _imidazole_states(mol)

    def _single_state(self, states, mol):
        self.assertEqual(len(states), 1,
                         'expected exactly one imidazole ring')
        state = states[0]
        self.assertEqual(len(state['n']), 2, 'imidazole ring has two nitrogens')
        return state


class LigandImidazoleTest(ImidazoleTestBase):
    """Neutral, N-substituted and cationic imidazoles from SMILES."""

    def test_neutral_imidazole_one_donor_one_acceptor(self):
        mol, states = self._analyse_pdb_text(self._pdb_from_smiles('c1ncc[nH]1'))
        state = self._single_state(states, mol)
        self.assertEqual(state['charge'], 0)
        self.assertEqual(len(state['donors']), 1, 'one N-H -> one donor')
        self.assertEqual(len(state['acceptors']), 1, 'the other N -> one acceptor')
        self.assertNotEqual(set(state['donors']), set(state['acceptors']))

    def test_n_methylimidazole_is_neutral_without_donor(self):
        mol, states = self._analyse_pdb_text(self._pdb_from_smiles('Cn1ccnc1'))
        state = self._single_state(states, mol)
        self.assertEqual(state['charge'], 0)
        self.assertEqual(state['donors'], {}, 'N-methyl nitrogen cannot donate')
        self.assertEqual(len(state['acceptors']), 1,
                         'only the bare pyridine-like N accepts')

    def test_imidazolium_is_positive_with_two_donors(self):
        mol, states = self._analyse_pdb_text(self._pdb_from_smiles('c1c[nH+]c[nH]1'))
        state = self._single_state(states, mol)
        self.assertEqual(state['kind'], 'HIP')
        self.assertEqual(state['charge'], 1)
        self.assertEqual(len(state['donors']), 2, 'both N-H groups donate')
        self.assertEqual(state['acceptors'], [], 'imidazolium has no acceptor')
        positive = mol.interaction_sites.positive_atoms
        charged = [i for i in state['n'] if positive.get(i) == 'imidazolium']
        self.assertEqual(len(charged), 2, 'charge is delocalised over both N')


class HistidineStateTest(ImidazoleTestBase):
    """Tautomers and the no-hydrogen default in real structures."""

    @classmethod
    def setUpClass(cls):
        cls._nohydro_cls = config.NOHYDRO
        config.NOHYDRO = True
        cls.mol = MoleculeComplex()
        cls.mol.load_pdb(TEST_DIR / 'pdb' / '4gql.pdb')
        cls.states = _imidazole_states(cls.mol)

    @classmethod
    def tearDownClass(cls):
        config.NOHYDRO = cls._nohydro_cls

    def _state_for(self, resnum):
        states = [s for s in self.states
                  if self.mol.atom_container[s['n'][0]].resnum == resnum]
        self.assertTrue(states, f'no imidazole state for residue {resnum}')
        state = states[0]
        donor_names = {self.mol.atom_container[k].atom_name for k in state['donors']}
        acceptor_names = {self.mol.atom_container[i].atom_name for i in state['acceptors']}
        return state, donor_names, acceptor_names

    def test_hie_has_ne2_donor_nd1_acceptor(self):
        state, donors, acceptors = self._state_for(112)
        self.assertEqual(state['kind'], 'HIE')
        self.assertEqual(state['charge'], 0)
        self.assertEqual(donors, {'NE2'})
        self.assertEqual(acceptors, {'ND1'})

    def test_hid_has_nd1_donor(self):
        for resnum in (168, 218, 222, 228):
            state, donors, acceptors = self._state_for(resnum)
            self.assertEqual(state['kind'], 'HID', f'residue {resnum}')
            self.assertEqual(state['charge'], 0, f'residue {resnum}')
            self.assertEqual(donors, {'ND1'}, f'residue {resnum}')
            self.assertEqual(acceptors, set(),
                             f'residue {resnum}: NE2 coordinates Zn, so no acceptor')

    def test_metal_coordinated_nitrogen_is_excluded(self):
        state, _, _ = self._state_for(168)
        ne2 = next(i for i in state['n']
                   if self.mol.atom_container[i].atom_name == 'NE2')
        self.assertTrue(self.mol.topology.metal_coordinated(ne2),
                        'NE2 of His168 should be within Zn coordination distance')

    def test_no_ring_hydrogen_defaults_to_protonated(self):
        mol = MoleculeComplex()
        mol.load_pdb(TEST_DIR / 'pdb' / '1rmd.pdb')
        states = [s for s in _imidazole_states(mol)
                  if mol.atom_container[s['n'][0]].resnum == 108]
        self.assertTrue(states, 'His108 imidazole ring should be classified')
        state = states[0]
        self.assertEqual(state['kind'], 'protonated_default')
        self.assertEqual(state['charge'], 1)
        self.assertEqual(state['donors'], {}, 'no H coordinates -> no donor')
        self.assertEqual(state['acceptors'], [], 'imidazolium has no acceptor')


class SaltBridgeProtonationTest(ImidazoleTestBase):
    """HID/HIE must not form a salt bridge; the default protonated His must."""

    # 4gql residues that carry an explicit ring hydrogen and are therefore neutral.
    NEUTRAL_HIS = {112, 168, 172, 196, 206, 218, 222, 228}

    def test_neutral_his_does_not_form_salt_bridge(self):
        mol = MoleculeComplex()
        mol.load_pdb(TEST_DIR / 'pdb' / '4gql.pdb')
        det = UnifiedInteractionDetector(mol)
        inter = det.detect_all()
        neutral_saltbridges = [
            i for i in inter['saltbridge']
            if (i.res_a_name == 'HIS' and i.res_a_num in self.NEUTRAL_HIS)
            or (i.res_b_name == 'HIS' and i.res_b_num in self.NEUTRAL_HIS)
        ]
        self.assertEqual(neutral_saltbridges, [],
                         'HID/HIE histidines are neutral and cannot form salt bridges')

    def test_no_hydrogen_his_keeps_salt_bridge(self):
        mol = MoleculeComplex()
        mol.load_pdb(TEST_DIR / 'pdb' / '1rmd.pdb')
        det = UnifiedInteractionDetector(mol)
        inter = det.detect_all()
        his_saltbridges = [i for i in inter['saltbridge'] if i.res_a_num == 108]
        self.assertTrue(his_saltbridges,
                        'His108 has no ring hydrogen, defaults to imidazolium')


if __name__ == '__main__':
    unittest.main()
