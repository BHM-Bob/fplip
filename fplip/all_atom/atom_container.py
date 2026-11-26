"""
Atom Container Module

Provides unified storage and management of atom information
for all molecular components (proteins, ligands, DNA/RNA, etc.)
"""
from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Union

import numpy as np
from MDAnalysis.core import AtomGroup as MDAtomGroup

from fplip.basic import config

if TYPE_CHECKING:
    from fplip.all_atom.residue import Residue

class AtomInfo:
    """Lightweight class to store atom information"""
    _TYPE = 'AtomInfo'
    def __init__(self, idx: int, obatom, orig_idx: int):
        self.idx = idx
        self.obatom = obatom
        self.orig_idx = orig_idx
        self.coords = np.array([obatom.GetX(), obatom.GetY(), obatom.GetZ()])

        # Residue information (from OpenBabel)
        residue = obatom.GetResidue()
        self.residue = residue
        self.resname = residue.GetName() if residue else "UNK"
        self.resnum = residue.GetNum() if residue else 0
        self.chain = residue.GetChain() if residue else " "

        # Back-reference to Residue object (set by InteractionDetector after residue creation)
        self.residue_obj: Optional['Residue'] = None
        
        # Atom properties
        self.atom_type: str = obatom.GetType()
        self.atomic_num: int = obatom.GetAtomicNum()
        self.is_hydrogen = self.atomic_num == 1
        # Immutable OpenBabel-derived properties, pre-stored so that later
        # property detection does not have to go back to the OBAtom.
        self.is_aromatic: bool = obatom.IsAromatic()
        self.formal_charge: int = obatom.GetFormalCharge()
        self.hybridization: int = obatom.GetHyb()
        
        # Atom name from residue
        if residue:
            self.atom_name: str = residue.GetAtomID(obatom).strip()
        else:
            self.atom_name: str = self.atom_type
        
        # Component type (protein, ligand, dna, rna, water, ion)
        self.component_type = self._determine_component_type()

        # MDA index for trajectory coordinate updates (set by align_with_mda)
        self.mda_idx: Optional[int] = None
        
    def _determine_component_type(self) -> str:
        """Determine the type of molecular component this atom belongs to"""
        if not self.residue:
            return "unknown"
        
        res_name = self.resname.strip()
        
        # Check for water
        if self.residue.GetResidueProperty(9):  # 9 is water
            return "water"
        
        # Check for standard amino acids. OpenBabel does not know the
        # protonation-state residue names (HID/HIE/HIP, ...), so treat them
        # as protein residues explicitly.
        if self.residue.GetResidueProperty(0) or res_name in config.PROTEIN_RESIDUE_ALIASES:  # 0 is amino acid
            return "protein"
        
        # Check for DNA/RNA
        if res_name in config.DNA:
            return "dna"
        if res_name in config.RNA:
            return "rna"
        
        # Check for metal ions
        if res_name in config.METAL_IONS:
            return "ion"
        
        # Everything else is considered a ligand
        return "ligand"
    
    def __le__(self, other: 'AtomInfo') -> bool:
        return self.idx <= other.idx
    
    def __lt__(self, other: 'AtomInfo') -> bool:
        return self.idx < other.idx
    
    def __gt__(self, other: 'AtomInfo') -> bool:
        return self.idx > other.idx
    
    def __ge__(self, other: 'AtomInfo') -> bool:
        return self.idx >= other.idx
    
    def __eq__(self, other: 'AtomInfo') -> bool:
        return self.idx == other.idx
    
    def __repr__(self):
        return f"AtomInfo(idx={self.idx}, orig_idx={self.orig_idx}, {self.resname}:{self.chain}:{self.resnum}:{self.atom_name})"


class MDWAtomInfo(AtomInfo):
    """MDAnalysis atom information for water molecules"""
    _TYPE = 'MDWAtomInfo'
    ELEMENT2NUM = {'H': 1, 'O': 8, 'N': 7, 'C': 6, 'S': 16, 'P': 15, 'Cl': 17, 'CL': 17}
    def __init__(self, idx: int, org_idx: int, component_type: str, atom: MDAtomGroup, atom_dict: Dict):
        self.idx = idx
        self.orig_idx = org_idx

        self.obatom = None # do not mix OB atom with MDA atom
        self.residue = None # do not mix OB residue with MDA residue
        if atom:
            self.coords = atom.position
            residue = atom.residue
            self.resname = residue.resname
            self.resnum = residue.resnum
            self.chain = atom.chainID if atom.chainID else " "
            self.atom_type = atom.name
            self.atom_name = atom.element
            self.mda_idx = atom.id
        else:
            self.coords = atom_dict['coords']
            self.resname = atom_dict['resname']
            self.resnum = atom_dict['resid']
            self.chain = atom_dict['chain']
            self.atom_type = atom_dict['atom_type']
            self.atom_name = atom_dict['atom_name']
            self.mda_idx = atom_dict['mda_idx']

        # Back-reference to Residue object (set by InteractionDetector after residue creation)
        self.residue_obj: Optional['Residue'] = None
        # Atom properties
        self.atomic_num = self.ELEMENT2NUM[self.atom_name]
        self.is_hydrogen = self.atomic_num == 1
        # MDW atoms carry no OBAtom; mirror the AtomInfo fields with water
        # defaults so that shared property code can read them unconditionally.
        self.is_aromatic = False
        self.formal_charge = 0
        # Water oxygen is sp3; hydrogens have no meaningful hybridisation.
        self.hybridization = 3 if self.atomic_num == 8 else 0
        # Component type (protein, ligand, dna, rna, water, ion)
        self.component_type = component_type


class AtomContainer:
    """
    Container for managing all atoms in a molecular structure.
    Provides unified access to atoms regardless of their component type.
    """
    
    def __init__(self):
        # All atoms storage
        self.atoms: Dict[int, AtomInfo] = {}  # idx -> AtomInfo
        self.atoms_by_orig_idx: Dict[int, AtomInfo] = {}  # orig_idx -> AtomInfo
        self.remain_atom_mask: Optional[np.ndarray] = None
        self.remain_atom_idxs: Optional[np.ndarray] = None
        self.remain_atom_idxs_set: Optional[Set[int]] = None
        
        # Component-based organization
        self.component_atoms: Dict[str, List[int]] = {
            "protein": [],
            "ligand": [],
            "dna": [],
            "rna": [],
            "water": [],
            "ion": [],
            "unknown": []
        }
        
        # Residue-based organization
        ## residue-atom access is proveided in MoleculeComplex.residue_groups
        
        # Chain-based organization
        self.chain_atoms: Dict[str, Set[int]] = defaultdict(set)
        
        # Coordinates array for vectorized operations
        self.coords_array: Optional[np.ndarray] = None
        self.idx_to_array_pos: Dict[int, int] = {}
        # Array-based index mapping for O(1) lookup: idx_to_array_pos_array[ob_idx] = array_pos
        # -1 means the atom doesn't exist
        self.idx_to_array_pos_array: Optional[np.ndarray] = None
        self.array_pos_to_idx_array: Optional[np.ndarray] = None
        
    def add_atom(self, atom_info: AtomInfo):
        """Add an atom to the container"""
        self.atoms[atom_info.idx] = atom_info
        self.atoms_by_orig_idx[atom_info.orig_idx] = atom_info
        
        # Add to component sets
        self.component_atoms[atom_info.component_type].append(atom_info.idx)
        
        # Add to residue sets
        ## residue-atom access is proveided in MoleculeComplex.residue_groups
    
    def build_coordinate_array(self):
        """Build numpy array of coordinates for vectorized operations"""
        self.sorted_indices = sorted(self.atoms.keys())
        self.coords_array = np.array([self.atoms[idx].coords for idx in self.sorted_indices])
        self.idx_to_array_pos = {idx: i for i, idx in enumerate(self.sorted_indices)}
        
        # Build array-based index mapping for O(1) lookup
        if self.sorted_indices:
            max_idx = max(self.sorted_indices)
            self.idx_to_array_pos_array = np.full(max_idx + 1, -1, dtype=np.int32)
            for array_pos, ob_idx in enumerate(self.sorted_indices):
                self.idx_to_array_pos_array[ob_idx] = array_pos
        # Build array-based index mapping for arr-pos-idx to ob-idx
        self.array_pos_to_idx_array = np.array(self.sorted_indices)
    
    def get_atoms_by_component(self, component_type: str) -> List[AtomInfo]:
        """Get all atoms of a specific component type"""
        return [self.atoms[idx] for idx in sorted(self.component_atoms.get(component_type, set()))]
    
    def get_heavy_atoms(self) -> List[AtomInfo]:
        """Get all non-hydrogen atoms"""
        return [self.atoms[idx] for idx in sorted(self.atoms.keys()) if not self.atoms[idx].is_hydrogen]
    
    def get_atom_coords_array(self, indices: Optional[List[int]] = None) -> Optional[np.ndarray]:
        """Get coordinates array for specified atoms (or all atoms if None)"""
        if indices is None:
            return self.coords_array

        positions = [self.idx_to_array_pos[idx] for idx in indices if idx in self.idx_to_array_pos]
        if not positions:
            return None
        return self.coords_array[positions]
    
    def get_atom_coords_array_from_atoms(self, atoms: List[AtomInfo]) -> Optional[np.ndarray]:
        """Get coordinates array for specified atoms"""
        return self.get_atom_coords_array([atom.idx for atom in atoms])
    
    def get_atom_coords_idxs_from_atoms(self, atoms: List[AtomInfo], return_np: bool = False) -> Union[np.ndarray, List[int]]:
        """Get coordinates idxs for specified atoms"""
        if return_np:
            return np.array([self.idx_to_array_pos[atom.idx] for atom in atoms], dtype=np.int32)
        return [self.idx_to_array_pos[atom.idx] for atom in atoms]

    def update_coords_from_mda(self, mda_coords: np.ndarray, aligned_only: bool = True):
        """Update atom coordinates from MDAnalysis coordinates array.

        Parameters
        ----------
        mda_coords : np.ndarray
            MDA atoms positions array, shape (n_atoms, 3)
        aligned_only : bool
            If True, only update atoms with mda_idx set (already aligned)
            If False, update all atoms
        """
        for atom in self.atoms.values():
            if aligned_only and atom.mda_idx is None:
                continue
            atom.coords = mda_coords[atom.mda_idx]

    def rebuild_coords_array(self):
        """Rebuild coords_array after coordinate updates.

        This should be called after update_coords_from_mda() before
        running detect_all() if using cached coordinates.
        """
        self.coords_array = np.array([self.atoms[idx].coords for idx in self.sorted_indices])

    def __len__(self):
        return len(self.atoms)
    
    def __iter__(self):
        return iter([self.atoms[idx] for idx in self.sorted_indices])
    
    def __getitem__(self, idx: int) -> AtomInfo:
        return self.atoms[idx]
