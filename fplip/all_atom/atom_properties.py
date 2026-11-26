"""
Atom Properties Module

Provides identification of atom properties for interaction detection:
- Hydrogen bond donors and acceptors
- Charged groups (positive and negative)
- Hydrophobic atoms
- Aromatic rings
- Metal binding sites
- Halogen bond donors
"""

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from openbabel import pybel

from fplip.basic import config
from fplip.basic.logger import logger
from fplip.basic.supplemental import ring_is_planar

from .atom_container import AtomContainer, AtomInfo


class AtomProperties:
    """
    Identifies and stores atom properties for interaction detection.
    """

    # Main-group valence electron counts, used to derive the lone-pair count of
    # an H-bond acceptor from its formal charge and bond-order sum.
    VALENCE_ELECTRONS = {
        1: 1, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7,
        14: 4, 15: 5, 16: 6, 17: 7, 35: 7, 53: 7,
    }
    
    def __init__(self, atom_container: AtomContainer):
        self.atom_container = atom_container
        
        # Property storage
        self.hbond_acceptors: Set[int] = set()
        self.hbond_donors: Dict[int, List[int]] = {}  # donor_idx -> [h_idx1, h_idx2, ...]
        
        self.pos_charged: Dict[int, str] = {}  # idx -> charge type
        self.neg_charged: Dict[int, str] = {}  # idx -> charge type
        
        self.hydrophobic_atoms: Set[int] = set()

        # Bond adjacency built once from the OpenBabel bond list.
        # atom_idx -> set of bonded atom indices (all atoms, not only C/S).
        # Building it with OBMolBondIter is O(n_bonds) and replaces thousands of
        # per-atom OBAtomAtomIter calls.
        self.atom_neighbors: Dict[int, Set[int]] = {}
        # Cache of topological (bond graph) distances, key -> distance or None
        self._topo_dist_cache: Dict[Tuple[int, int], Optional[int]] = {}

        self.rings: List[Dict] = []  # Aromatic/planar/imidazolium rings for pi-stacking and pi-cation detection
        self.all_sssr_rings: List[Dict] = []  # All SSSR rings (including non-aromatic, non-planar) for hydrophobic filtering
        # Imidazole states (see _classify_imidazole) and atom -> ring id lookup.
        self.imidazole_rings: List[Dict] = []
        self.atom_to_imidazole_ring: Dict[int, Tuple[int, ...]] = {}
        # atom_idx -> ring-system id. Rings fused/bridged/spiro (sharing >= 1 atom) are
        # merged into one rigid system; atoms outside small rings are absent.
        self.ring_system: Dict[int, int] = {}
        
        self.metal_binding: Set[int] = set()
        self.metals: Set[int] = set()
        
        self.halogen_donors: Dict[int, str] = {}  # idx -> halogen type (Cl, Br, I)
        self.halogen_acceptors: Set[int] = set()
        
        # Pre-computed C and Y atoms for halogen bond angle calculation
        # Following PLIP's approach: only atoms with exactly one proximal atom are used
        # halogen_donor_c_atoms: halogen_idx -> c_atom_idx (C atom bonded to halogen)
        # halogen_acceptor_y_atoms: acceptor_idx -> y_atom_idx (Y atom bonded to acceptor, Y in C,N,P,S)
        self.halogen_donor_c_atoms: Dict[int, int] = {}
        self.halogen_acceptor_y_atoms: Dict[int, int] = {}

        # Pre-computed Y atoms and hybridization for H-bond acceptor angle checking
        # hbond_acceptor_y_atoms: acceptor_idx -> y_atom_idx (atom covalently bonded to acceptor)
        # hbond_acceptor_hybridization: acceptor_idx -> hybridization (2 for sp2, 3 for sp3)
        self.hbond_acceptor_y_atoms: Dict[int, int] = {}
        self.hbond_acceptor_hybridization: Dict[int, int] = {}
        # hbond_acceptor_capacity: acceptor_idx -> max number of H-bonds it may take.
        # Derived from the lone-pair count (see _acceptor_capacity) and clamped to
        # config.HBOND_ACCEPTOR_MAX. Used by UnifiedInteractionDetector._refine_hbonds.
        self.hbond_acceptor_capacity: Dict[int, int] = {}
        
        # Initialize
        self._identify_all_properties()
        
        # Pre-compute atom lists for performance
        self._precompute_atom_lists()
    
    def _identify_all_properties(self):
        """Identify all atom properties"""
        logger.info('Identifying atom properties...')

        # Bond adjacency is needed by several property detectors and by the
        # hydrophobic topological filter; build it once from the bond list.
        self._build_bond_adjacency()

        # Metals are needed by the imidazole classifier: a deprotonated ring
        # nitrogen whose lone pair coordinates a metal cannot be an acceptor.
        self._identify_metals()
        self._identify_rings()  # Rings before charges, provides imidazole states
        self._identify_charges()  # Charges before hbond to filter pos_charged from acceptors
        self._identify_hbond_properties()  # H-bond after charges to use pos_charged filter
        self._identify_hydrophobic()
        self._identify_halogen()
        
        logger.info(f'Properties identified: '
                   f'{len(self.hbond_acceptors)} HBA, '
                   f'{len(self.hbond_donors)} HBD, '
                   f'{len(self.pos_charged)} pos, '
                   f'{len(self.neg_charged)} neg, '
                   f'{len(self.hydrophobic_atoms)} hydrophobic, '
                   f'{len(self.rings)} rings ({len(self.all_sssr_rings)} SSSR), '
                   f'{len(self.metals)} metals')

    def _build_bond_adjacency(self):
        """Build the bond graph for all atoms in a single pass over OBMol bonds.

        Iterating bonds with ``OBMolBondIter`` costs O(n_bonds) and is much
        cheaper than calling ``OBAtomAtomIter`` once per atom: for a protein of
        N atoms the latter is O(N) Python-level iterations with individual
        SWIG calls, whereas the bond list is a flat iteration of ~N bonds.
        The resulting adjacency is reused by every property detector.
        """
        self.atom_neighbors = {}
        obatom = None
        for atom in self.atom_container:
            if atom.obatom is not None:
                obatom = atom.obatom
                break
        if obatom is None:
            return
        obmol = obatom.GetParent()
        if obmol is None:
            return

        for bond in pybel.ob.OBMolBondIter(obmol):
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            self.atom_neighbors.setdefault(i, set()).add(j)
            self.atom_neighbors.setdefault(j, set()).add(i)
        self._topo_dist_cache = {}

    def topological_distance(self, idx_a: int, idx_b: int,
                             max_dist: int = 4) -> Optional[int]:
        """Shortest bond-graph distance between two atoms, or None if > max_dist.

        Uses breadth-first search over the cached bond adjacency and memoises
        the result. Used to discard hydrophobic contacts that are covalently
        connected (1-2), geminal (1-3) or vicinal (1-4).
        """
        if idx_a == idx_b:
            return 0
        # The cached value is bounded by max_dist, so max_dist is part of the key.
        key = (min(idx_a, idx_b), max(idx_a, idx_b), max_dist)
        if key in self._topo_dist_cache:
            return self._topo_dist_cache[key]

        dist = None
        visited = {key[0]}
        frontier = {key[0]}
        for depth in range(1, max_dist + 1):
            next_frontier = set()
            for atom_idx in frontier:
                next_frontier |= self.atom_neighbors.get(atom_idx, set())
            if key[1] in next_frontier:
                dist = depth
                break
            next_frontier -= visited
            visited |= next_frontier
            frontier = next_frontier
            if not frontier:
                break
        self._topo_dist_cache[key] = dist
        return dist
    
    def _precompute_atom_lists(self):
        """Pre-compute atom lists for fast access.
        
        This avoids repeatedly creating lists in get_* methods,
        which is expensive when called many times.
        """
        # Pre-compute H-bond acceptors
        self._hba_list = [self.atom_container[idx] for idx in sorted(self.hbond_acceptors)]
        
        # Pre-compute H-bond donors (as list of (donor, h_atoms) tuples)
        self._hbd_list = []
        for idx, h_indices in sorted(self.hbond_donors.items()):
            donor = self.atom_container[idx]
            h_atoms = [self.atom_container[h_idx] for h_idx in h_indices]
            self._hbd_list.append((donor, h_atoms))
        
        # Pre-compute charged atoms
        self._pos_charged_list = [self.atom_container[idx] for idx in sorted(self.pos_charged)]
        self._neg_charged_list = [self.atom_container[idx] for idx in sorted(self.neg_charged)]
        
        # Pre-compute hydrophobic atoms
        self._hydrophobic_list = [self.atom_container[idx] for idx in sorted(self.hydrophobic_atoms)]
        
        # Pre-compute metals and metal-binding atoms
        self._metals_list = [self.atom_container[idx] for idx in sorted(self.metals)]
        self._metal_binding_list = [self.atom_container[idx] for idx in sorted(self.metal_binding)]
    
    def _is_amide_nitrogen(self, atom: AtomInfo) -> bool:
        """Return True for amide/thioamide nitrogen atoms.

        Such a nitrogen is bonded to a trigonal carbon that carries exocyclic O
        or S. Its lone pair is delocalised into the C=O / C=S pi system, so it
        cannot act as an H-bond acceptor; OpenBabel nonetheless reports it as
        one, so it is filtered out explicitly here.

        Bond orders are deliberately not used: for peptide bonds OpenBabel may
        represent the linkage as the enol-imidate tautomer (C=N double, C-O
        single), so the pattern is matched topologically instead.

        Requires the carbon to have exactly three heavy neighbours and to be
        non-aromatic, which excludes amino alcohols (two heavy neighbours) and
        phenolic carbons (aromatic) from being mistaken for amides.
        """
        if atom.atomic_num != 7:
            return False
        for carbon_idx in self.atom_neighbors.get(atom.idx, ()):
            carbon = self.atom_container[carbon_idx]
            if carbon.atomic_num != 6 or carbon.is_aromatic:
                continue
            heavy = [idx for idx in self.atom_neighbors.get(carbon_idx, ())
                     if self.atom_container[idx].atomic_num != 1]
            if len(heavy) != 3:
                continue
            if any(self.atom_container[idx].atomic_num in (8, 16) for idx in heavy):
                return True
        return False

    def _acceptor_capacity(self, atom) -> int:
        """Maximum number of H-bonds this acceptor atom can take.

        The limit is the number of lone pairs:

            lone_pairs = (valence_electrons - formal_charge - bond_order_sum) / 2

        and the result is clamped to ``config.HBOND_ACCEPTOR_MAX``. The clamp
        matters because some delocalisation is invisible to the formal bond
        orders (carboxylate O- would otherwise report three lone pairs) while no
        acceptor is observed to take more than two H-bonds.

        ``bond_order_sum`` is summed on the fly: it is only needed once per
        acceptor, so caching it would cost more memory than it saves.
        """
        valence = self.VALENCE_ELECTRONS.get(atom.atomic_num)
        if valence is None:
            return 1
        bond_order_sum = 0
        for neighbor_idx in self.atom_neighbors.get(atom.idx, ()):
            bond_order_sum += atom.obatom.GetBond(
                self.atom_container[neighbor_idx].obatom).GetBondOrder()
        lone_pairs = (valence - atom.formal_charge - bond_order_sum) // 2
        return max(0, min(lone_pairs, config.HBOND_ACCEPTOR_MAX))

    def _identify_hbond_properties(self):
        """Identify hydrogen bond donors and acceptors"""
        for atom in self.atom_container:
            obatom = atom.obatom
            
            # Skip hydrogens
            if atom.is_hydrogen:
                continue
            
            # Decide whether this atom is an H-bond acceptor. The checks form a
            # ladder: an atom must pass every level before it is registered.
            #
            # Level 1 - water: the oxygen of an MDWAtomInfo water is an acceptor
            #   by construction. It has no OpenBabel atom, so the chemical checks
            #   below cannot be applied to it.
            # Level 2 - OpenBabel perception: for every other atom, trust
            #   IsHbondAcceptor().
            # Level 3 - amide/thioamide nitrogen: reject; its lone pair is
            #   delocalised into the adjacent C=O / C=S.
            # Level 4 - positively charged atom: reject; the lone pair is either
            #   used by a bond or consumed by a proton (Lys NZ, Arg NE/NH1/NH2,
            #   charged imidazolium ring nitrogen).
            # Level 5 - zero lone pairs: reject atoms whose computed capacity is
            #   0 (e.g. N-oxide) even if OpenBabel still flags them.
            # Level 6 - register: store the atom and its capacity, which
            #   _refine_hbonds later uses to cap how many H-bonds it may take.
            is_water_oxygen = atom._TYPE == 'MDWAtomInfo' and atom.atomic_num == 8
            is_acceptor = is_water_oxygen or (
                obatom.IsHbondAcceptor() and not self._is_amide_nitrogen(atom))
            # Level 4
            if is_acceptor and atom.idx in self.pos_charged:
                is_acceptor = False
            if is_acceptor:
                # Level 5
                capacity = (config.HBOND_ACCEPTOR_MAX if is_water_oxygen
                            else self._acceptor_capacity(atom))
                if capacity <= 0:
                    is_acceptor = False
                else:
                    # Level 6
                    self.hbond_acceptors.add(atom.idx)
                    self.hbond_acceptor_capacity[atom.idx] = capacity
            if is_acceptor:
                # Pre-compute Y atom and hybridization for acceptor angle checking
                if atom._TYPE == 'MDWAtomInfo':
                    # Water oxygen carries no OpenBabel atom, so the generic Y lookup
                    # cannot run for it. The lone pairs of a water oxygen point away
                    # from both O-H bonds, so one of its hydrogens serves as Y and the
                    # acceptor is treated as sp3 (A-O-H > 100 deg).
                    for h_idx in sorted(a.idx for a in atom.residue_obj.atoms
                                        if a.atomic_num == 1):
                        self.hbond_acceptor_y_atoms[atom.idx] = h_idx
                        self.hbond_acceptor_hybridization[atom.idx] = 3
                        break
                else:
                    self._precompute_acceptor_y_atom(atom)
            
            # Check if atom is H-bond donor. OpenBabel's IsHbondDonor() already
            # reflects the explicit hydrogens, so only donors with attached H
            # are registered. No topology fallback is needed: a donor without
            # H coordinates cannot contribute to H-bond detection.
            if (atom._TYPE == 'MDWAtomInfo' and atom.atomic_num == 8) or obatom.IsHbondDonor():
                # Find attached hydrogens
                if atom._TYPE == 'MDWAtomInfo':
                    attached_h = [a.idx for a in atom.residue_obj.atoms if a.atomic_num == 1]
                else:
                    attached_h = [idx for idx in self.atom_neighbors.get(atom.idx, ())
                                  if self.atom_container[idx].is_hydrogen]
                if attached_h:
                    self.hbond_donors[atom.idx] = sorted(attached_h)

        # Imidazole roles are decided by the ring classifier rather than by
        # OpenBabel, whose perception breaks down for metal-coordinated rings.
        self._apply_imidazole_hbonds()
    
    def _precompute_acceptor_y_atom(self, atom: AtomInfo):
        """Pre-compute the Y atom (covalently bonded heavy atom) for an H-bond acceptor.
        
        The Y atom defines the direction of the acceptor's lone pair for H···A-Y angle calculation.
        For sp2 acceptors (e.g., carbonyl C=O), the lone pair is perpendicular to the A-Y bond,
        so H···A-Y > 90° is expected.
        For sp3 acceptors (e.g., hydroxyl -OH), the lone pair follows tetrahedral geometry,
        so H···A-Y > 100° is expected.
        
        Uses the first non-H neighbor (by ascending atom index, for
        determinism) as the Y atom. In the vast majority of biological cases,
        acceptors have exactly one heavy atom neighbor (e.g., C=O, C-O-H, C=N).
        """
        for neighbor_idx in sorted(self.atom_neighbors.get(atom.idx, ())):
            if self.atom_container[neighbor_idx].atomic_num != 1:
                self.hbond_acceptor_y_atoms[atom.idx] = neighbor_idx
                self.hbond_acceptor_hybridization[atom.idx] = atom.hybridization
                break
    
    def _identify_charges(self):
        """Identify charged groups.

        Detection priority:
        1. Use OpenBabel formal charge if available (most reliable)
        2. Fall back to topology-based detection for standard residues
        """
        # First pass: detect by formal charge
        self._find_charges_by_formal_charge()

        # Second pass: topology-based detection for groups not caught by formal charge
        # Group atoms by residue
        residue_atoms = defaultdict(list)
        for atom in self.atom_container:
            res_key = (atom.resname, atom.chain, atom.resnum)
            residue_atoms[res_key].append(atom)

        for res_key, atoms in residue_atoms.items():
            resname = res_key[0]
            if atoms[0]._TYPE == 'MDWAtomInfo':
                continue
            # Identify positive charges (skip atoms already identified)
            self._find_positive_charges(atoms, resname)

            # Identify negative charges (skip atoms already identified)
            self._find_negative_charges(atoms, resname)

        # Third pass: apply imidazole charges decided by the ring classifier
        self._apply_imidazole_charges()

    def _find_charges_by_formal_charge(self):
        """Identify charged atoms using OpenBabel formal charges.

        This is the most reliable method when formal charges are present
        in the input structure (e.g., from protonation tools).
        """
        for atom in self.atom_container:
            if atom._TYPE == 'MDWAtomInfo':
                continue
            obatom = atom.obatom
            formal_charge = obatom.GetFormalCharge()
            
            if formal_charge == 0:
                continue
            elif formal_charge > 0:
                # Determine charge group type based on topology
                charge_type = self._classify_positive_charge(atom)
                self.pos_charged[atom.idx] = charge_type
            elif formal_charge < 0:
                # Determine charge group type based on topology
                charge_type = self._classify_negative_charge(atom)
                self.neg_charged[atom.idx] = charge_type

    def _classify_positive_charge(self, atom) -> str:
        """Classify a positively charged atom into a charge group type.

        Uses topology to determine the specific type of positive charge.
        """
        atomic_num = atom.atomic_num
        resname = atom.resname
        atom_name = atom.atom_name

        # Nitrogen-based positive charges
        if atomic_num == 7:
            # HIS imidazolium
            if resname == 'HIS' and atom_name in ['ND1', 'NE2']:
                return 'imidazolium'

            # LYS ammonium
            if resname == 'LYS' and atom_name == 'NZ':
                return 'ammonium'

            # ARG guanidinium N atoms
            if resname == 'ARG' and atom_name in ['NE', 'NH1', 'NH2']:
                return 'guanidinium'

            # Check for quaternary ammonium (4 non-H neighbors)
            neighbors = list(pybel.ob.OBAtomAtomIter(atom.obatom))
            non_h_neighbors = [n for n in neighbors if n.GetAtomicNum() != 1]
            if len(non_h_neighbors) == 4:
                return 'ammonium'

            # Check for imidazolium ring membership (non-standard residues)
            for state in getattr(self, 'imidazole_rings', []):
                if atom.idx in state['n']:
                    return 'imidazolium'

            # Default for positive N
            return 'tertamine'

        # Sulfur-based positive charges (sulfonium)
        if atomic_num == 16:
            return 'sulfonium'

        # Default fallback
        return 'formal_positive'

    def _classify_negative_charge(self, atom) -> str:
        """Classify a negatively charged atom into a charge group type.

        Uses topology to determine the specific type of negative charge.
        """
        atomic_num = atom.atomic_num
        resname = atom.resname
        atom_name = atom.atom_name

        # Oxygen-based negative charges
        if atomic_num == 8:
            # ASP/GLU carboxylate oxygens
            if resname == 'ASP' and atom_name in ['OD1', 'OD2']:
                return 'asp_carboxylate'
            if resname == 'GLU' and atom_name in ['OE1', 'OE2']:
                return 'glu_carboxylate'

            # Check if attached to phosphorus (phosphate)
            neighbors = list(pybel.ob.OBAtomAtomIter(atom.obatom))
            has_p_neighbor = any(n.GetAtomicNum() == 15 for n in neighbors)
            if has_p_neighbor:
                return 'phosphate'

            # Check if attached to sulfur (sulfate/sulfonate)
            has_s_neighbor = any(n.GetAtomicNum() == 16 for n in neighbors)
            if has_s_neighbor:
                return 'sulfonate'

            # Check if attached to aromatic carbon (phenolate)
            has_aromatic_c = any(n.GetAtomicNum() == 6 and n.IsAromatic() 
                                for n in neighbors)
            if has_aromatic_c:
                # Check if O has no H neighbors (deprotonated)
                h_neighbors = [n for n in neighbors if n.GetAtomicNum() == 1]
                if len(h_neighbors) == 0:
                    return 'phenolate'

            # Default for negative O (carboxylate-like)
            return 'carboxylate'

        # Phosphorus-based (phosphate center)
        if atomic_num == 15:
            return 'phosphate'

        # Sulfur-based negative charges (thiolate)
        if atomic_num == 16:
            return 'thiolate'

        # Default fallback
        return 'formal_negative'
    
    def _find_positive_charges(self, atoms: List[AtomInfo], resname: str):
        """Find positively charged groups in a residue.
        
        All-atom design: Unified detection based on chemical topology.
        Uses residue context for standard amino acids to ensure correct
        protonation state detection even when H atoms are missing in PDB.
        
        Detection priority:
        1. Formal charge detection (most reliable when available)
        2. Guanidinium: C connected to 3 N atoms (Arg, ligands)
        3. Ammonium: N with 4 non-H neighbors OR standard Lys NZ
        4. Tertamine: sp3 N with 3+ neighbors (can be protonated)
        5. Sulfonium: S with 3 non-H neighbors
        6. Imidazolium: decided by the ring classifier (_classify_imidazole)
        """
        # Group atoms by element for efficient processing
        carbon_atoms = [a for a in atoms if a.atomic_num == 6]
        nitrogen_atoms = [a for a in atoms if a.atomic_num == 7]
        sulfur_atoms = [a for a in atoms if a.atomic_num == 16]
        
        # 0. First pass: Formal charge-based detection (most reliable)
        # Pyridinium: Aromatic N with positive formal charge
        # Anilinium: NH3+ attached to aromatic ring (positive formal charge)
        for atom in nitrogen_atoms:
            if atom.obatom.GetFormalCharge() > 0:
                neighbors = list(pybel.ob.OBAtomAtomIter(atom.obatom))
                non_h_neighbors = [n for n in neighbors if n.GetAtomicNum() != 1]
                
                # Check if aromatic N (pyridinium)
                if atom.obatom.IsAromatic():
                    self.pos_charged[atom.idx] = 'pyridinium'
                    continue
                
                # Check if connected to aromatic carbon (anilinium)
                has_aromatic_c = any(n.IsAromatic() and n.GetAtomicNum() == 6
                                    for n in non_h_neighbors)
                if has_aromatic_c and len(non_h_neighbors) == 1:
                    h_neighbors = [n for n in neighbors if n.GetAtomicNum() == 1]
                    if len(h_neighbors) >= 2:
                        self.pos_charged[atom.idx] = 'anilinium'
                        continue
        
        # 1. Detect Guanidinium (C-centered)
        # Chemical definition: C connected to 3 N atoms, at least one terminal N
        # Note: Only N atoms carry the positive charge (delocalized), not the C atom
        # This matches main PLIP's behavior and chemical reality
        if len(nitrogen_atoms) >= 3:
            for atom in carbon_atoms:
                if atom.idx in self.pos_charged:
                    continue
                neighbors = list(pybel.ob.OBAtomAtomIter(atom.obatom))
                n_neighbors = [n for n in neighbors if n.GetAtomicNum() == 7]
                if len(n_neighbors) == 3:
                    # Check for terminal N (only connected to this C, can pick up H)
                    has_terminal_n = any(
                        len([nb for nb in pybel.ob.OBAtomAtomIter(n)
                            if nb.GetAtomicNum() != 1]) == 1
                        for n in n_neighbors
                    )
                    if has_terminal_n:
                        # Only mark N atoms as charged (not the C atom)
                        # The positive charge is delocalized over the 3 N atoms
                        for n in n_neighbors:
                            if n.GetIdx() not in self.pos_charged:
                                self.pos_charged[n.GetIdx()] = 'guanidinium'
        
        # 2. Detect Ammonium (N-centered)
        # For standard residues: Lys NZ is always ammonium (protonated at physiological pH)
        # For non-standard: use topology-based detection
        if resname == 'LYS':
            # In standard Lys, the NZ atom is the ammonium nitrogen
            for atom in nitrogen_atoms:
                if atom.atom_name == 'NZ' and atom.idx not in self.pos_charged:
                    self.pos_charged[atom.idx] = 'ammonium'
        
        # Topology-based detection for all N atoms (including non-standard residues)
        for atom in nitrogen_atoms:
            if atom.idx in self.pos_charged:
                continue
            neighbors = list(pybel.ob.OBAtomAtomIter(atom.obatom))
            non_h_neighbors = [n for n in neighbors if n.GetAtomicNum() != 1]
            
            if len(non_h_neighbors) == 4:
                # Quaternary ammonium - permanently charged
                self.pos_charged[atom.idx] = 'ammonium'
            elif atom.obatom.GetHyb() == 3 and len(neighbors) >= 3:
                # Tertiary amine - can pick up H to become ammonium
                self.pos_charged[atom.idx] = 'tertamine'
        
        # 3. Detect Sulfonium (S-centered)
        # A sulfonium is a positively charged sulfur with three carbon
        # substituents (R3S+). Requiring all three non-H neighbours to be carbon
        # is essential: a sulfoxide (R2S=O, also three non-H neighbours) and a
        # sulfonamide (R-S(=O)2-N) are neutral and must not be flagged.
        for atom in sulfur_atoms:
            if atom.idx in self.pos_charged:
                continue
            neighbor_nums = [self.atom_container.atoms[n].atomic_num
                             for n in self.atom_neighbors.get(atom.idx, ())
                             if n in self.atom_container.atoms]
            non_h_nums = [n for n in neighbor_nums if n != 1]
            if len(non_h_nums) != 3 or any(n != 6 for n in non_h_nums):
                continue
            obatom = atom.obatom
            if obatom is None or obatom.GetTotalValence() != 3:
                continue
            self.pos_charged[atom.idx] = 'sulfonium'
        
        # 4. Imidazolium is decided by the ring classifier
        # (see _classify_imidazole / _apply_imidazole_charges) and therefore
        # intentionally has no residue-name branch here.

        # N-terminus detection would require additional context

    def _find_negative_charges(self, atoms: List[AtomInfo], resname: str):
        """Find negatively charged groups in a residue"""
        # Carboxylate (Asp, Glu)
        if resname in ['ASP', 'GLU']:
            # Find carboxyl carbons
            for atom in atoms:
                if atom.atomic_num == 6:  # Carbon
                    neighbors = [n for n in pybel.ob.OBAtomAtomIter(atom.obatom)]
                    o_neighbors = [n for n in neighbors if n.GetAtomicNum() == 8]
                    if len(o_neighbors) == 2:
                        self.neg_charged[atom.idx] = f'{resname.lower()}_carboxylate'
                        for o in o_neighbors:
                            self.neg_charged[o.GetIdx()] = f'{resname.lower()}_carboxylate'
        
        # Phosphate groups
        phosphate_atoms = [a for a in atoms if a.atomic_num == 15]  # Phosphorus
        for p_atom in phosphate_atoms:
            self.neg_charged[p_atom.idx] = 'phosphate'
            neighbors = [n for n in pybel.ob.OBAtomAtomIter(p_atom.obatom)]
            for n in neighbors:
                if n.GetAtomicNum() == 8:  # Oxygen
                    self.neg_charged[n.GetIdx()] = 'phosphate'
        
        # Sulfonate and Sulfate detection
        sulfur_atoms = [a for a in atoms if a.atomic_num == 16]  # Sulfur
        for s_atom in sulfur_atoms:
            if s_atom.idx in self.neg_charged:
                continue
            neighbors = list(pybel.ob.OBAtomAtomIter(s_atom.obatom))
            o_neighbors = [n for n in neighbors if n.GetAtomicNum() == 8]
            c_neighbors = [n for n in neighbors if n.GetAtomicNum() == 6]
            
            if len(o_neighbors) >= 3:
                if len(c_neighbors) == 1 and len(o_neighbors) == 3:
                    # Sulfonate: -SO3- (S directly connected to C)
                    self.neg_charged[s_atom.idx] = 'sulfonate'
                    for o in o_neighbors:
                        self.neg_charged[o.GetIdx()] = 'sulfonate'
                elif len(c_neighbors) == 1 and len(o_neighbors) == 4:
                    # Sulfate: -OSO3- (one O connected to C, S connected to 4 O)
                    self.neg_charged[s_atom.idx] = 'sulfate'
                    for o in o_neighbors:
                        # Check if this O is connected to C (linking O)
                        o_neighbors_of_o = [nb for nb in pybel.ob.OBAtomAtomIter(o)
                                           if nb.GetAtomicNum() == 6]
                        if o_neighbors_of_o:
                            continue  # Skip linking O
                        self.neg_charged[o.GetIdx()] = 'sulfate'
                elif len(c_neighbors) == 0 and len(o_neighbors) >= 3:
                    # Free sulfate/sulfonate (e.g., inorganic sulfate)
                    self.neg_charged[s_atom.idx] = 'sulfate'
                    for o in o_neighbors:
                        self.neg_charged[o.GetIdx()] = 'sulfate'
        
        # Phenolate detection (deprotonated phenolic OH)
        # Ar-O- where Ar is aromatic carbon AND O has no H (deprotonated)
        oxygen_atoms = [a for a in atoms if a.atomic_num == 8]
        for o_atom in oxygen_atoms:
            if o_atom.idx in self.neg_charged:
                continue
            neighbors = list(pybel.ob.OBAtomAtomIter(o_atom.obatom))
            c_neighbors = [n for n in neighbors if n.GetAtomicNum() == 6]
            h_neighbors = [n for n in neighbors if n.GetAtomicNum() == 1]
            # Check if connected to aromatic carbon and has no H (deprotonated)
            # If O has H, it's neutral phenolic OH, not phenolate
            for c in c_neighbors:
                if c.IsAromatic() and len(h_neighbors) == 0:
                    self.neg_charged[o_atom.idx] = 'phenolate'
                    break
        
        # Thiolate detection (deprotonated thiol)
        # R-S- where S has negative formal charge or is an explicitly
        # deprotonated thiol.
        #
        # A sulfur carrying any hydrogen (explicit or implicit) is a neutral
        # thiol and must NOT be reported as thiolate. This matters because
        # OpenBabel supplies an implicit hydrogen on PDB sulfur atoms that have
        # no hydrogen in the file, so "no H in the PDB" is not evidence of
        # deprotonation. Disulfide sulfur (S-S) and oxidised sulfur are also
        # excluded: they are covalent/polar, not anionic.
        for s_atom in sulfur_atoms:
            if s_atom.idx in self.neg_charged:
                continue
            neighbor_nums = [self.atom_container.atoms[n].atomic_num
                             for n in self.atom_neighbors.get(s_atom.idx, ())
                             if n in self.atom_container.atoms]
            non_h_nums = [n for n in neighbor_nums if n != 1]
            if len(non_h_nums) != 1 or non_h_nums[0] != 6:
                continue
            obatom = s_atom.obatom
            if obatom is None:
                continue
            if obatom.GetFormalCharge() >= 0:
                n_hydrogen = sum(1 for n in neighbor_nums if n == 1)
                n_hydrogen += obatom.GetImplicitHCount()
                if n_hydrogen > 0:
                    continue  # neutral thiol R-SH
            self.neg_charged[s_atom.idx] = 'thiolate'

    def _identify_hydrophobic(self):
        """Identify hydrophobic atoms.

        Physicochemical criteria:

        * Carbon is hydrophobic only if it has no polar heavy neighbour
          (N, O, P, S) and no strongly electron-withdrawing halogen neighbour
          listed in ``config.HYDROPH_C_EXCLUDED_HALOGENS`` (F by default: the
          fluorine vdW sphere shields the attached carbon, and the C-F group is
          a weak orientation-dependent "polar hydrophobe" rather than a plain
          apolar surface). Hydrogens are ignored.
        * Halogen atoms listed in ``config.HYDROPH_HALOGEN_ATOMS`` (Br and I by
          default) are themselves apolar surface and count as hydrophobic.
          Br and I are large and highly polarisable, so they expose a genuine
          apolar surface.
        * Fluorine is handled separately and only counts when it is part of a
          poly-fluorinated carbon: at least ``config.HYDROPH_POLYFLUORO_MIN_F``
          (2) F atoms share the same carbon. A single C-F is strongly polar
          (pi = +0.14) and its F sphere shields the carbon, so a mono-fluorinated
          group contributes no apolar surface; with two or three F on one carbon
          the C-F dipoles largely cancel and the perfluoro shell is apolar
          (pi of -CF3 = +0.88, far above 3 x +0.14). The carbon is never
          hydrophobic in either case (see HYDROPH_C_EXCLUDED_HALOGENS).
        * Sulfur is hydrophobic only if it is neutral, has no O/N/S neighbour and
          its total valence does not exceed ``config.HYDROPH_SULFUR_MAX_VALENCE``
          (2). This keeps thioether/thiol/aromatic sulfur and rejects
          sulfoxide (S=O, valence 4), sulfone/sulfonamide/sulfonate/sulfate
          (valence 6), sulfonium (3 substituents) and disulfide (S-S neighbour).
        * Anything carrying a formal or topology-derived charge (including
          thiolate R-S-) is never hydrophobic.
        """
        excluded_halogens = set(config.HYDROPH_C_EXCLUDED_HALOGENS)
        hydroph_halogens = set(config.HYDROPH_HALOGEN_ATOMS)
        polyfluoro_min = config.HYDROPH_POLYFLUORO_MIN_F
        charged_idxs = set(self.pos_charged) | set(self.neg_charged)

        for atom in self.atom_container:
            atomic_num = atom.atomic_num
            is_carbon_or_sulfur = atomic_num in (6, 16)
            is_halogen = atomic_num in hydroph_halogens
            is_fluorine = atomic_num == 9
            if not (is_carbon_or_sulfur or is_halogen or is_fluorine):
                continue
            if atom.idx in charged_idxs:
                continue

            # Apolar halogen atoms are hydrophobic as-is; their polarity is set
            # by the element, not by their neighbours.
            if is_halogen:
                self.hydrophobic_atoms.add(atom.idx)
                continue

            if is_fluorine:
                # A C-F fluorine is apolar only when the attached carbon carries
                # several fluorines (dipoles cancel). Mono-fluorinated fluorine
                # stays polar and is not counted.
                if self._count_fluorines_on_carbon(atom.idx) >= polyfluoro_min:
                    self.hydrophobic_atoms.add(atom.idx)
                continue

            neighbor_nums = []
            for n_idx in self.atom_neighbors.get(atom.idx, ()):
                n_atom = self.atom_container.atoms.get(n_idx)
                if n_atom is not None:
                    neighbor_nums.append(n_atom.atomic_num)

            if atomic_num == 6:
                # Polar if bonded to N/O/P/S (classic apolar carbon definition)
                # or to an electron-withdrawing halogen (C-F by default).
                # NOTE: this rejects the carbon of EVERY C-F group, mono- or
                # poly-fluorinated alike - the fluorine sphere always shields the
                # carbon, so the carbon is never a reachable apolar surface. The
                # mono/poly distinction in the F branch above only decides whether
                # the fluorine atoms themselves count as apolar surface.
                is_polar = any(n in (7, 8, 15, 16) or n in excluded_halogens
                               for n in neighbor_nums)
                if not is_polar:
                    self.hydrophobic_atoms.add(atom.idx)

            else:  # Sulfur
                # Oxidised or heteroatom-bonded sulfur is polar (sulfoxide,
                # sulfone, sulfonamide, sulfonate, sulfate, disulfide).
                if any(n in (7, 8, 16) for n in neighbor_nums):
                    continue
                obatom = atom.obatom
                if obatom is None:
                    continue
                # Charged sulfur (sulfonium / thiolate) is not hydrophobic.
                if obatom.GetFormalCharge() != 0:
                    continue
                # Valence 2 covers thioether, thiol and aromatic S; sulfonium
                # (3) and oxidised species (4/6) are excluded.
                if obatom.GetTotalValence() > config.HYDROPH_SULFUR_MAX_VALENCE:
                    continue
                self.hydrophobic_atoms.add(atom.idx)

    def _count_fluorines_on_carbon(self, f_idx: int) -> int:
        """Number of fluorine atoms bonded to the carbon carrying ``f_idx``.

        Returns 0 when the fluorine is not attached to a carbon.
        """
        total = 0
        for c_idx in self.atom_neighbors.get(f_idx, ()):
            c_atom = self.atom_container.atoms.get(c_idx)
            if c_atom is None or c_atom.atomic_num != 6:
                continue
            for n_idx in self.atom_neighbors.get(c_idx, ()):
                n_atom = self.atom_container.atoms.get(n_idx)
                if n_atom is not None and n_atom.atomic_num == 9:
                    total += 1
        return total
    
    def _explicit_h_neighbors(self, atom_idx: int) -> List[int]:
        """Indices of explicit hydrogens bonded to this atom."""
        return [i for i in self.atom_neighbors.get(atom_idx, ())
                if self.atom_container[i].is_hydrogen]

    @staticmethod
    def _metal_cutoff(resname: str) -> float:
        """Coordination cutoff for a metal residue name."""
        return config.METAL_DIST_THRESHOLDS.get(resname.upper(), config.METAL_DIST_MAX)

    def _is_metal_coordinated(self, atom_idx: int) -> bool:
        """True when this atom lies within coordination distance of a metal.

        Geometry only: OpenBabel may leave the metal unbonded, so distance is
        used instead of the bond graph.
        """
        if not self.metals:
            return False
        coords = self.atom_container[atom_idx].coords
        for metal_idx in self.metals:
            metal = self.atom_container[metal_idx]
            if np.linalg.norm(coords - metal.coords) <= self._metal_cutoff(metal.resname):
                return True
        return False

    def _classify_imidazole(self, ring_indices: List[int], n_indices: List[int]) -> Dict:
        """Classify a 5-membered ring with two nitrogens.

        Priority: explicit ring hydrogens > formal charge > residue-name hint >
        config default. Explicit hydrogens are decisive; formal charges are only
        consulted when the ring carries no hydrogen at all.

        Returns a dict with ``kind``, ``charge``, ``donors`` (idx -> H indices)
        and ``acceptors`` (indices). A ring nitrogen with no hydrogen and a
        metal within coordination distance is neither donor nor acceptor.
        """
        resname = self.atom_container[n_indices[0]].resname.upper()
        h_by_n = {i: self._explicit_h_neighbors(i) for i in n_indices}
        total_h = sum(len(h) for h in h_by_n.values())
        # Do the ring atoms carry explicit hydrogens at all? If yes, the
        # hydrogenation state is informative and the topology decides. If no,
        # the structure simply lacks ring hydrogens and we fall back to formal
        # charge, residue-name hint, or the global default.
        ring_has_h = any(self._explicit_h_neighbors(i) for i in ring_indices)
        formal_pos = any(self.atom_container[i].obatom.GetFormalCharge() > 0
                         for i in n_indices)
        hint = config.PROTONATION_HINTS.get(resname)

        if total_h >= 2:
            kind, charge = 'HIP', 1
        elif total_h == 1:
            protonated = next(i for i in n_indices if h_by_n[i])
            name = self.atom_container[protonated].atom_name
            if name == 'ND1':
                kind = 'HID'
            elif name == 'NE2':
                kind = 'HIE'
            else:
                kind = 'neutral'
            charge = 0
        elif ring_has_h:
            # Ring hydrogens are modelled but neither nitrogen carries one:
            # the ring is deprotonated or N-substituted, so it is neutral.
            kind, charge = 'neutral', 0
        elif formal_pos:
            kind, charge = 'HIP', 1
        elif hint:
            kind, charge = hint, 1 if hint == 'HIP' else 0
        elif config.IMIDAZOLE_NO_H_DEFAULT == 'protonated':
            kind, charge = 'protonated_default', 1
        else:
            kind, charge = 'neutral_default', 0

        donors = {i: sorted(h) for i, h in h_by_n.items() if h}

        # Ring nitrogen that carries the proton even when its hydrogen is not
        # modelled (residue-name hint only); it cannot be an acceptor.
        hint_protonated = None
        if hint == 'HID':
            hint_protonated = next((i for i in n_indices
                                    if self.atom_container[i].atom_name == 'ND1'), None)
        elif hint == 'HIE':
            hint_protonated = next((i for i in n_indices
                                    if self.atom_container[i].atom_name == 'NE2'), None)

        acceptors = []
        if charge == 0:
            for i in n_indices:
                if h_by_n[i]:
                    continue
                if i == hint_protonated:
                    continue
                # N-alkylated (or otherwise substituted) ring nitrogen: the
                # lone pair is part of the ring pi system, not available.
                has_heavy_substituent = any(
                    self.atom_container[nb].atomic_num != 1 and nb not in ring_indices
                    for nb in self.atom_neighbors.get(i, ())
                )
                if has_heavy_substituent:
                    continue
                if self._is_metal_coordinated(i):
                    continue
                acceptors.append(i)

        return {
            'ring': list(ring_indices),
            'n': list(n_indices),
            'kind': kind,
            'charge': charge,
            'donors': donors,
            'acceptors': acceptors,
        }

    def _apply_imidazole_charges(self):
        """Apply the charge of every imidazole state to ``pos_charged``.

        Explicit ring hydrogens are decisive: a neutral classification also
        removes any charge that the formal-charge pass may have put on a ring
        nitrogen.
        """
        for state in self.imidazole_rings:
            if state['charge'] > 0:
                for n_idx in state['n']:
                    self.pos_charged[n_idx] = 'imidazolium'
            else:
                for n_idx in state['n']:
                    self.pos_charged.pop(n_idx, None)

    def _apply_imidazole_hbonds(self):
        """Write the imidazole donor/acceptor roles explicitly.

        OpenBabel's perception is normally correct for a kekulized ring, but it
        fails when a ring nitrogen also coordinates a metal, so the roles are
        derived from the classifier instead of being left to OpenBabel.
        """
        for state in self.imidazole_rings:
            for n_idx in state['n']:
                h_indices = state['donors'].get(n_idx)
                if h_indices:
                    self.hbond_donors[n_idx] = h_indices
                else:
                    self.hbond_donors.pop(n_idx, None)

                if n_idx in state['acceptors']:
                    self.hbond_acceptors.add(n_idx)
                    self.hbond_acceptor_capacity[n_idx] = 1
                    self._precompute_acceptor_y_atom(self.atom_container[n_idx])
                else:
                    self.hbond_acceptors.discard(n_idx)
                    self.hbond_acceptor_capacity.pop(n_idx, None)
                    self.hbond_acceptor_y_atoms.pop(n_idx, None)
                    self.hbond_acceptor_hybridization.pop(n_idx, None)

    def _identify_rings(self):
        """Identify aromatic rings and imidazolium rings."""
        # Get all atoms as OBAtom list
        obatoms = [atom.obatom for atom in self.atom_container if atom._TYPE == 'AtomInfo']
        if not obatoms:
            return

        # Get the OBMol
        obmol = obatoms[0].GetParent()

        # Get all rings first for fused ring detection
        all_rings_data = list(obmol.GetSSSR())

        # Find all rings
        rings = []
        # Store all SSSR rings (including non-aromatic, non-planar) for hydrophobic filtering
        # self.rings only stores aromatic/planar/imidazolium rings needed for pi-stacking and
        # pi-cation detection. Non-aromatic, non-planar rings (e.g., saturated rings in ligands)
        # are excluded from self.rings but are needed for intra-ring hydrophobic filtering.
        self.all_sssr_rings = []
        # Imidazole states for charge and H-bond assignment, plus a fast
        # atom -> ring lookup used to group imidazolium charge centers.
        self.imidazole_rings: List[Dict] = []
        self.atom_to_imidazole_ring: Dict[int, Tuple[int, ...]] = {}

        for ring in all_rings_data:
            # Use ring._path to get the actual atom indices in the ring
            ring_indices = list(ring._path)
            ring_atoms = [obmol.GetAtom(idx) for idx in ring_indices]

            # Check if all atoms are in our container
            if not all(idx in self.atom_container.atoms for idx in ring_indices):
                continue
            
            # Store all rings for hydrophobic filtering
            self.all_sssr_rings.append({
                'indices': ring_indices,
                'size': len(ring_indices),
            })

            # Check aromaticity
            is_aromatic = all(atom.IsAromatic() for atom in ring_atoms)

            # Check planarity using simplified method and get normal vector
            coords = np.array([self.atom_container[idx].coords for idx in ring_indices])
            is_planar, normal = self._check_ring_planarity(coords)

            # Detect imidazole-family rings (5-membered, exactly two N atoms).
            # Fused rings (e.g. purine) are excluded: their 5-ring shares two
            # atoms with a small neighbouring ring. Metal-mediated macrocycles
            # are ignored, otherwise a Zn-bridged ring would look "fused".
            is_imidazolium = False
            imidazolium_n_indices = []
            if len(ring_indices) == 5:
                n_indices = [idx for idx in ring_indices
                             if self.atom_container[idx].atomic_num == 7]
                if len(n_indices) == 2:
                    is_fused = False
                    for other_ring in all_rings_data:
                        if other_ring is ring:
                            continue
                        other_indices = set(other_ring._path)
                        if len(other_indices) > 8:
                            continue  # metal-mediated macrocycle, not a fused ring
                        if len(set(ring_indices) & other_indices) >= 2:
                            is_fused = True
                            break

                    if not is_fused:
                        state = self._classify_imidazole(ring_indices, n_indices)
                        state['ring_id'] = tuple(sorted(ring_indices))
                        self.imidazole_rings.append(state)
                        for n_idx in n_indices:
                            self.atom_to_imidazole_ring[n_idx] = state['ring_id']
                        is_imidazolium = state['charge'] > 0
                        imidazolium_n_indices = n_indices

            if is_aromatic or is_planar or is_imidazolium:
                # Calculate ring center
                center = np.mean(coords, axis=0)

                # Normal vector is already computed by _check_ring_planarity

                rings.append({
                    'indices': ring_indices,
                    'center': center,
                    'normal': normal,
                    'is_aromatic': is_aromatic,
                    'size': len(ring_indices),
                    'is_imidazolium': is_imidazolium,
                    'imidazolium_n_indices': imidazolium_n_indices
                })

        self.rings = rings

        # Merge rings into rigid ring systems for hydrophobic filtering
        self._build_ring_systems()

        # Detect fused ring systems and add merged rings for pi-stacking detection
        # Merged rings represent the union of fused sub-rings (e.g., indole = 5-ring + 6-ring),
        # allowing pi-stacking detection when a partner ring stacks on the junction of the fused system
        # where individual sub-ring offsets might exceed the threshold.
        if config.DETECT_FUSED_RINGS:
            self._detect_fused_rings()

    def _build_ring_systems(self):
        """Merge rings into rigid ring systems.

        Rings that share at least one atom (fused, bridged or spiro) form one
        rigid ring system; atoms inside such a system cannot be in hydrophobic
        contact with each other. Only small rings
        (3..config.HYDROPH_MAX_RING_SIZE members) are considered: larger rings
        are not rigid, so an atom pair across a macrocycle is a genuine
        non-bonded contact.

        The result is stored in ``self.ring_system`` (atom_idx -> system id).
        It depends only on the bond topology, so it is computed once here and
        reused for every frame.
        """
        rings = [r for r in self.all_sssr_rings
                 if 3 <= len(r['indices']) <= config.HYDROPH_MAX_RING_SIZE]
        if not rings:
            return

        parents = list(range(len(rings)))

        def find(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i

        atom_rings = defaultdict(list)
        for ring_idx, ring in enumerate(rings):
            for atom_idx in ring['indices']:
                atom_rings[atom_idx].append(ring_idx)

        for ring_idxs in atom_rings.values():
            root = find(ring_idxs[0])
            for other in ring_idxs[1:]:
                other_root = find(other)
                if other_root != root:
                    parents[other_root] = root

        self.ring_system = {atom_idx: find(ring_idxs[0])
                            for atom_idx, ring_idxs in atom_rings.items()}

    def _detect_fused_rings(self):
        """Detect fused ring systems and add merged rings to self.rings.
        
        Fused rings are groups of rings that share >= 2 atoms (i.e., share an edge).
        For each fused group, a merged ring is computed as the union of all sub-ring atoms,
        with center at the centroid of sub-ring centers and normal from the first sub-ring.
        
        This allows pi-stacking detection when a partner ring stacks on the junction
        of a fused system (e.g., indole, purine, naphthalene), where individual sub-ring
        offsets might exceed PISTACK_OFFSET_MAX but the merged ring offset is within range.
        """
        rings = self.rings
        n_rings = len(rings)
        if n_rings < 2:
            return

        # Build adjacency: two rings are fused if they share >= 2 atoms
        adjacency = [[] for _ in range(n_rings)]
        for i in range(n_rings):
            ring_i_set = set(rings[i]['indices'])
            for j in range(i + 1, n_rings):
                shared = ring_i_set.intersection(rings[j]['indices'])
                if len(shared) >= 2:
                    adjacency[i].append(j)
                    adjacency[j].append(i)

        # Find connected components (fused ring groups) via BFS
        visited = [False] * n_rings
        for i in range(n_rings):
            if visited[i] or not adjacency[i]:
                continue
            # BFS to find all rings in this fused group
            group = []
            stack = [i]
            while stack:
                idx = stack.pop()
                if not visited[idx]:
                    visited[idx] = True
                    group.append(idx)
                    for nb in adjacency[idx]:
                        if not visited[nb]:
                            stack.append(nb)

            if len(group) < 2:
                continue

            # Compute merged ring properties
            all_indices = set()
            for ri in group:
                all_indices.update(rings[ri]['indices'])
            all_indices = sorted(all_indices)

            # Merged center = centroid of all sub-ring centers
            merged_center = np.mean([rings[ri]['center'] for ri in group], axis=0)

            # Normal = normal of first sub-ring (fused aromatic systems are coplanar)
            merged_normal = rings[group[0]]['normal']

            # is_aromatic = True only if ALL sub-rings are aromatic
            merged_aromatic = all(rings[ri].get('is_aromatic', False) for ri in group)

            rings.append({
                'indices': all_indices,
                'center': merged_center,
                'normal': merged_normal,
                'is_aromatic': merged_aromatic,
                'size': len(all_indices),
                'is_fused': True,
                'sub_rings': group,  # Indices into self.rings for the sub-rings
            })

        self.rings = rings

    def _check_ring_planarity(self, coords: np.ndarray) -> tuple[bool, np.ndarray]:
        """
        Check if a ring is planar by computing the deviation from the best-fit plane.

        Uses a fast path for small rings (4-6 atoms) to avoid expensive SVD computation.
        Falls back to SVD for larger rings.

        Parameters
        ----------
        coords : np.ndarray
            Coordinates of ring atoms [n, 3]

        Returns
        -------
        tuple[bool, np.ndarray]
            (is_planar, normal_vector) where is_planar is True if the ring is planar
            enough to be considered aromatic, and normal_vector is the normalized
            normal vector of the best-fit plane
        """
        n = len(coords)
        if n < 4:
            # Small rings are always considered planar, use simple cross product for normal
            if n >= 3:
                v1 = coords[1] - coords[0]
                v2 = coords[2] - coords[0]
                normal = np.cross(v1, v2)
                norm = np.linalg.norm(normal)
                if norm > 1e-10:
                    normal = normal / norm
                else:
                    normal = np.array([0, 0, 1])
            else:
                normal = np.array([0, 0, 1])
            return True, normal

        # Fast path for small rings (4-6 atoms): use cross product instead of SVD
        if n <= 6:
            # Use first three non-collinear points to define the reference plane
            v1 = coords[1] - coords[0]
            v2 = coords[2] - coords[0]
            normal = np.cross(v1, v2)
            norm = np.linalg.norm(normal)

            if norm > 1e-10:  # Ensure vectors are not parallel
                normal = normal / norm
                # Calculate distances from all points to the plane through coords[0]
                centered = coords - coords[0]
                distances = np.abs(np.dot(centered, normal))
                max_distance = np.max(distances)
                is_planar = max_distance < config.AROMATIC_PLANARITY_DISTANCE
                return is_planar, normal
            else:
                # Points are nearly collinear, fall back to SVD
                pass

        # SVD path for larger rings or when fast path fails
        centroid = np.mean(coords, axis=0)
        centered_coords = coords - centroid

        # SVD to find the normal of the best-fit plane
        _, _, vh = np.linalg.svd(centered_coords)
        normal = vh[-1]  # Last row is the normal vector

        # Compute distances from all points to the plane
        distances = np.abs(np.dot(centered_coords, normal))
        max_distance = np.max(distances)

        # Check if all atoms are within the planarity threshold
        is_planar = max_distance < config.AROMATIC_PLANARITY_DISTANCE
        return is_planar, normal

    def _identify_metals(self):
        """Identify metal ions and metal-binding atoms."""
        metals, metal_bindings = [], []
        for atom in self.atom_container:
            # Metal ions
            if atom.resname in config.METAL_IONS:
                metals.append(atom.idx)

            # Metal-binding atoms (O, N, S with lone pairs)
            if atom.atomic_num in [7, 8, 16]:  # N, O, S
                metal_bindings.append(atom.idx)
        self.metals = set(metals)
        self.metal_binding = set(metal_bindings)
    
    def _identify_halogen(self):
        """Identify halogen bond donors and acceptors with pre-computed C and Y atoms.
        
        NOTE: Following PLIP's approach, only atoms with exactly one proximal atom are used
        for angle calculation. This ensures unambiguous angle calculation and aligns with
        the chemical reality that halogen bonds typically involve well-defined single bonds.
        
        For donors (X-C): The C atom is the one bonded to the halogen. Most halogens in
        biological systems are bonded to exactly one carbon (e.g., C-X in aryl halides,
        alkyl halides). Cases with multiple C neighbors (rare, e.g., bridgehead halogens)
        are excluded to avoid ambiguity.
        
        For acceptors (Y-O/N/S): The Y atom is the proximal atom (C, N, P, or S) bonded
        to the acceptor. Following PLIP, only acceptors with exactly one such proximal
        atom are considered, ensuring clear receptor angle calculation.
        """
        for atom in self.atom_container:
            if atom._TYPE == 'MDWAtomInfo':
                continue
            atomic_num = atom.atomic_num

            # Halogen donors (F, Cl, Br, I bonded to carbon)
            # Note: F is weaker but can still form halogen bonds in some contexts
            if atomic_num in [9, 17, 35, 53]:  # F, Cl, Br, I
                # Find all carbon neighbors
                c_neighbors = []
                for neighbor in pybel.ob.OBAtomAtomIter(atom.obatom):
                    if neighbor.GetAtomicNum() == 6:  # Carbon
                        c_neighbors.append(neighbor.GetIdx())
                
                # Following PLIP: only use halogens with exactly one C neighbor
                # This avoids ambiguity in angle calculation and covers >95% of biological cases
                if len(c_neighbors) == 1:
                    halogen_type = {9: 'F', 17: 'Cl', 35: 'Br', 53: 'I'}.get(atomic_num, 'X')
                    self.halogen_donors[atom.idx] = halogen_type
                    self.halogen_donor_c_atoms[atom.idx] = c_neighbors[0]

            # Halogen acceptors (Y-{O|P|N|S}, with Y=C,P,N,S)
            # Following PLIP's definition: acceptor must have a neighboring C, P, N, or S atom
            if atomic_num in [7, 8, 16]:  # N, O, S
                # Find all proximal atoms (C, N, P, S)
                y_neighbors = []
                for neighbor in pybel.ob.OBAtomAtomIter(atom.obatom):
                    if neighbor.GetAtomicNum() in [6, 7, 15, 16]:  # C, N, P, S
                        y_neighbors.append(neighbor.GetIdx())
                
                # Following PLIP: only use acceptors with exactly one proximal atom
                # This ensures unambiguous receptor angle calculation
                if len(y_neighbors) == 1:
                    self.halogen_acceptors.add(atom.idx)
                    self.halogen_acceptor_y_atoms[atom.idx] = y_neighbors[0]
                    
    def filter_remain_atoms(self, atoms: List[AtomInfo]) -> List[AtomInfo]:
        """Filter atoms to remain atoms."""
        if self.atom_container.remain_atom_idxs_set is None:
            return atoms
        return [a for a in atoms if a.idx in self.atom_container.remain_atom_idxs_set]
    
    # Accessor methods - return pre-computed lists for performance
    def get_hba(self) -> List[AtomInfo]:
        """Get all hydrogen bond acceptors (pre-computed)"""
        return self.filter_remain_atoms(self._hba_list)
    
    def get_hbd(self) -> List[Tuple[AtomInfo, List[AtomInfo]]]:
        """Get all hydrogen bond donors with their attached hydrogens (pre-computed)"""
        if self.atom_container.remain_atom_idxs_set is None:
            return self._hbd_list
        filtered = []
        for atom, hydrogens in self._hbd_list:
            if atom.idx in self.atom_container.remain_atom_idxs_set:
                filtered.append((atom, [h for h in hydrogens if h.idx in self.atom_container.remain_atom_idxs_set]))
        return filtered
    
    def get_pos_charged(self) -> List[AtomInfo]:
        """Get all positively charged atoms (pre-computed)"""
        return self.filter_remain_atoms(self._pos_charged_list)
    
    def get_neg_charged(self) -> List[AtomInfo]:
        """Get all negatively charged atoms (pre-computed)"""
        return self.filter_remain_atoms(self._neg_charged_list)
    
    def get_hydrophobic(self) -> List[AtomInfo]:
        """Get all hydrophobic atoms (pre-computed)"""
        return self.filter_remain_atoms(self._hydrophobic_list)
    
    def get_metals(self) -> List[AtomInfo]:
        """Get all metal ions (pre-computed)"""
        return self.filter_remain_atoms(self._metals_list)
    
    def get_metal_binding(self) -> List[AtomInfo]:
        """Get all metal-binding atoms (pre-computed)"""
        return self.filter_remain_atoms(self._metal_binding_list)
