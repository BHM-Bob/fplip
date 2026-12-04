"""
Residue Module

Defines the Residue class as the ownership/self-filtering unit for interaction
detection.  It holds atom references and chemical-group ids only; chemistry
(donors, acceptors, charges, rings, ...) is produced by the chemical-group
pipeline and consumed as interaction sites, not stored here.
"""

from typing import TYPE_CHECKING, List, Set, Tuple

if TYPE_CHECKING:
    from fplip.all_atom.atom_container import AtomInfo


class Residue:
    """
    Residue class representing a group of atoms.
    
    For proteins: standard amino acid residue
    For ligands: the entire small molecule as one residue
    For DNA/RNA: each nucleotide as a residue
    For ions: each ion as a residue
    For water: each water molecule as a residue
    """
    
    def __init__(self, resname: str, chain: str, resnum: int):
        self.resname = resname
        self.chain = chain
        self.resnum = resnum
        
        # Unique identifier
        self.resid = f"{resname}:{chain}:{resnum}"
        self._hash = hash(self.resid)
        
        # Atoms in this residue
        self.atoms: List['AtomInfo'] = []
        self.atom_idxs: List[int] = []

        # Chemical groups anchored on this residue (ids into MoleculeComplex.chemical_groups)
        self.group_ids: List[int] = []
        
        # Residue type flags
        self.is_protein = False
        self.is_peptide = False
        self.is_ligand = False
        self.is_water = False
        self.is_ion = False
        self.is_dna = False
        self.is_rna = False
        self.is_skip = False # Skip flag for distant water filtering in trajectory analysis
        self._type_repr = None

    @property
    def key(self) -> Tuple[str, str, int]:
        return (self.resname, self.chain, self.resnum)
    
    def add_atom(self, atom_info):
        """Add an atom to this residue"""
        self.atoms.append(atom_info)
    
    def finalize(self, precompute_charge_groups: bool = False):
        """Finalize residue after all atoms are added.

        ``precompute_charge_groups`` is accepted for backwards compatibility
        with trajectory code; charge groups now live on chemical groups and are
        no longer precomputed here.
        """
        if self.atoms:
            self._determine_residue_type()
            self.atom_idxs = [atom.idx for atom in self.atoms]

    def _determine_residue_type(self):
        """Determine the type of this residue from its first atom."""
        if self.atoms:
            comp_type = self.atoms[0].component_type
            
            if comp_type == 'protein':
                self.is_protein = True
                self.is_peptide = True
            elif comp_type == 'ligand':
                self.is_ligand = True
            elif comp_type == 'water':
                self.is_water = True
            elif comp_type == 'ion':
                self.is_ion = True
            elif comp_type == 'dna':
                self.is_dna = True
            elif comp_type == 'rna':
                self.is_rna = True
    
    def should_filter_self(self) -> bool:
        """
        Check if this residue should filter interactions with itself.
        
        Protein/peptide residues filter self (no intra-residue interactions).
        Ligands do not filter self (detect intra-ligand interactions).
        """
        return self.is_protein or self.is_peptide
    
    def get_atom_indices(self) -> Set[int]:
        """Get all atom indices in this residue"""
        return {atom.idx for atom in self.atoms}
    
    def get_atom_by_name(self, atom_name: str):
        """Get atom by name (e.g., 'CA', 'N', 'O')"""
        for atom in self.atoms:
            if atom.atom_name == atom_name:
                return atom
        return None
    
    def _get_type_repr(self):
        """Get type representation for this residue"""
        if self._type_repr is None:
            if self.is_protein:
                self._type_repr = 'protein'
            elif self.is_ligand:
                self._type_repr = 'ligand'
            elif self.is_water:
                self._type_repr = 'water'
            elif self.is_ion:
                self._type_repr = 'ion'
            elif self.is_dna:
                self._type_repr = 'dna'
            elif self.is_rna:
                self._type_repr = 'rna'
            else:
                self._type_repr = 'other'
        return self._type_repr
    
    def __repr__(self):
        return f"Residue({self.resid}, atoms={len(self.atoms)}, type={self._get_type_repr()})"
    
    def __hash__(self):
        return self._hash
    
    def __eq__(self, other):
        if isinstance(other, Residue):
            return self._hash == other._hash
        return False
