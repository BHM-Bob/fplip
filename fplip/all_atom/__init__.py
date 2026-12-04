"""
All-Atom Interaction Detection Module for PLIP

This module provides comprehensive interaction detection capabilities
for all atoms in a molecular structure, including:
- Intra-molecular interactions (within ligands, proteins, etc.)
- Inter-molecular interactions (ligand-protein, protein-protein, etc.)
"""
from typing import Dict, Any

from fplip.all_atom.atom_container import AtomContainer, AtomInfo
from fplip.all_atom.chemical_groups.base import ChemicalGroup
from fplip.all_atom.interaction_catalog import InteractionCatalog
from fplip.all_atom.interaction_detector import (Interaction,
                                                 UnifiedInteractionDetector)
from fplip.all_atom.molecule_complex import MoleculeComplex
from fplip.all_atom.residue import Residue
from fplip.all_atom.sasa import (SasaResult, buried_area, compute_sasa,
                                 hydrophobic_mask, hydrophobic_sasa,
                                 load_complex)
from fplip.all_atom.simple_report import SimpleReport
from fplip.all_atom.interaction_site import SiteContainer
from fplip.all_atom.topology import Ring, Topology

__all__ = [
    'AtomContainer',
    'AtomInfo',
    'ChemicalGroup',
    'MoleculeComplex',
    'Residue',
    'Ring',
    'SiteContainer',
    'Topology',
    'UnifiedInteractionDetector',
    'Interaction',
    'InteractionCatalog',
    'SimpleReport',
    'SasaResult',
    'buried_area',
    'compute_sasa',
    'hydrophobic_mask',
    'hydrophobic_sasa',
    'load_complex',
]

def _analyze_complex(pdb_file: str, as_string: bool = False,
                     cfg_kwgs: Dict[str, Any] = None):
    """Helper method to analyze a PDB file."""
    mol = MoleculeComplex(cfg_kwgs)
    mol.load_pdb(pdb_file, as_string=as_string)
    detector = UnifiedInteractionDetector(mol)
    interactions = detector.detect_all()
    return interactions, mol


if __name__ == '__main__':
    # interactions, mol, props = _analyze_complex('test_data/GPCR_pep.pdb')
    interactions, mol = _analyze_complex('fplip/test/pdb/1vsn.pdb')
    print(interactions)