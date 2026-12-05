__version__ = '3.0.0'
__maintainer__ = 'PharmAI GmbH (2020-2021) - www.pharm.ai - hello@pharm.ai'
__citation_information__ = "Schake,P. Bolz,SN. et al. PLIP 2025: introducing protein–protein interactions to the protein–ligand interaction profiler. " \
                           "Nucl. Acids Res. (10 May 2025), gkaf361. doi: 10.1093/nar/gkaf361"

import logging

DEFAULT_LOG_LEVEL = logging.INFO
VERBOSE = False  # Set verbose mode
QUIET = False  # Set verbose mode
SILENT = False  # Set verbose mode
MAXTHREADS = 1  # Maximum number of main threads for binding site visualization
XML = False
TXT = False
PICS = False
PYMOL = False
STDOUT = False
RAWSTRING = False  # use raw strings for input / output
OUTPATH = './'
BASEPATH = './'
BREAKCOMPOSITE = False  # Break up composite ligands with covalent bonds
ALTLOC = False  # Consider alternate locations
PLUGIN_MODE = False  # Special mode for PLIP in Plugins (e.g. PyMOL)
NOFIX = False  # Turn off fixing of errors in PDB files
NOFIXFILE = False  # Turn off writing to files for fixed PDB structures
PEPTIDES = []  # Definition which chains should be considered as peptide ligands
INTRA = None
RESIDUES = {}
KEEPMOD = False
DNARECEPTOR = False
OUTPUTFILENAME = None  # Naming for the TXT and XML report files
NOPDBCANMAP = False  # Skip calculation of mapping canonical atom order: PDB atom order
NOHYDRO = False  # Do not add hydrogen bonds (in case already present in the structure)
MODEL = 1  # The model to be selected for multi-model structures (default = 1).
CHAINS = None  # Define chains for protein-protein interaction detection
REGIONS = None
COMPRESS = False  # Compress XML and TXT report files


# Configuration file for Protein-Ligand Interaction Profiler (PLIP)
# Set thresholds for detection of interactions

# Thresholds for detection (global variables)
BS_DIST = 7.5  # Determines maximum distance to include binding site residues
AROMATIC_PLANARITY = 5.0  # Determines allowed deviation from planarity in aromatic rings (angle in degrees)
AROMATIC_PLANARITY_DISTANCE = 0.3  # Max. distance (in Angstrom) from best-fit plane for planarity check in All-Atom module
MIN_DIST = 0.5  # Minimum distance for all distance thresholds
# Some distance thresholds were extended (max. 1.0A) if too restrictive too account for low-quality structures
HYDROPH_DIST_MAX = 4.1  # Distance cutoff for detection of hydrophobic contacts (extended from 4.0 to reduce false negatives)
HYDROPH_DIST_STRONG = 3.5  # Distance below which hydrophobic contact is classified as strong
# Carbons bonded to these halogen elements are not classified as hydrophobic.
# Organic fluorine has a large localised dipole and a van der Waals radius
# (1.47 A) close to the C-F bond length (1.35 A), so the fluorine sphere almost
# completely shields the attached carbon: the carbon is not a reachable apolar
# surface, and the C-F group behaves as a weak, orientation-dependent
# "polar hydrophobe" (Biffinger, Kim & DiMaio, ChemBioChem 2004) rather than a
# plain apolar contact. C-F carbons are therefore excluded by default. Add
# 17/35/53 to also exclude C-Cl/C-Br/C-I (this matches PLIP, whose hydrophobic
# carbons may only have C/H neighbours).
HYDROPH_C_EXCLUDED_HALOGENS = (9,)
# Halogen atoms that are themselves apolar surface and therefore count as
# hydrophobic atoms. Br and I are large, highly polarisable and carry almost no
# localised dipole, so they expose a genuine apolar surface (ProLIF likewise
# lists Br and I as hydrophobic atoms). F is spacial: its
# polarisability is only 0.56 A^3 (Br 3.05, I 5.35) and its strong dipole makes
# it favour directional multipolar contacts instead of entropy-driven burial.
# Cl is also left out by default to stay consistent with the C-Cl carbon rule.
# Set to (9, 17, 35, 53) to treat every halogen atom as hydrophobic.
HYDROPH_HALOGEN_ATOMS = (35, 53)
# A fluorine atom is hydrophobic only when the carbon it is attached to carries
# at least this many fluorine substituents (default 2, i.e. -CF2- and -CF3).
# Rationale: a single C-F bond has a large localised dipole (pi = +0.14), the F
# is strongly polar, and the F sphere shields the carbon, so a mono-fluorinated
# group exposes no apolar surface and is effectively invisible to interaction
# detection. With two or three F atoms on one carbon the individual C-F dipoles
# largely cancel by symmetry (HCF3 vs CH4: mu 1.65 D vs 0 D) and the resulting
# perfluoro shell is apolar - the Hansch pi of -CF3 (+0.88) is far above three
# times that of -F (+0.42), which is the excess hydrophobicity of the CF3 group.
# Set to 1 to treat every C-F fluorine as hydrophobic, or to 4 to disable poly-
# fluorinated fluorine entirely.
HYDROPH_POLYFLUORO_MIN_F = 2
# A sulfur atom is only hydrophobic if it has no O/N/S neighbour and its total
# valence does not exceed this value. Thioether/thiol/aromatic S have valence 2;
# sulfoxide (4), sulfone/sulfonate/sulfate (6) and sulfonium are polar.
HYDROPH_SULFUR_MAX_VALENCE = 2
# Minimum bond-graph (topological) distance between two atoms of a hydrophobic
# contact. 1-2 (bonded), 1-3 and 1-4 pairs are not hydrophobic contacts.
HYDROPH_MIN_TOPOLOGICAL_DIST = 4
# Largest ring treated as a rigid ring system for hydrophobic filtering.
# Atoms of one rigid (fused/bridged/spiro) ring system cannot contact each other.
HYDROPH_MAX_RING_SIZE = 7
HBOND_DIST_MAX = 4.1  # Max. distance between hydrogen bond donor and acceptor (Hubbard & Haider, 2001) + 0.6 A
HBOND_DON_ANGLE_MIN = 100  # Min. angle at the hydrogen bond donor (Hubbard & Haider, 2001) + 10
HBOND_ACC_ANGLE_MIN = 90  # Default min. angle at the H-bond acceptor (H···A-Y)
HBOND_ACC_ANGLE_SP2_MIN = 90  # Min. angle for sp2 hybridized acceptors (e.g., C=O carbonyl)
HBOND_ACC_ANGLE_SP3_MIN = 100  # Min. angle for sp3 hybridized acceptors (e.g., -OH hydroxyl)
# Hard cap on the number of H-bonds a single acceptor atom may take. The real
# limit is the lone-pair count (O/S = 2, N = 1), but delocalisation and formal
# bond orders do not always capture it, so the computed count is clamped here.
HBOND_ACCEPTOR_MAX = 2

# H-bond strength classification thresholds (three-level system)
HBOND_STRONG_DIST = 2.8  # Max D-A distance for strong H-bonds
HBOND_STRONG_ANGLE = 150  # Min D-H···A angle for strong H-bonds
HBOND_MODERATE_DIST = 3.3  # Max D-A distance for moderate H-bonds
HBOND_MODERATE_ANGLE = 120  # Min D-H···A angle for moderate H-bonds
PISTACK_DIST_MAX = 5.5  # Max. distance for parallel or offset pistacking (McGaughey, 1998)
PISTACK_ANG_DEV = 30  # Max. Deviation from parallel or perpendicular orientation (in degrees)
PISTACK_OFFSET_MAX = 2.0  # Maximum offset of the two rings (corresponds to the radius of benzene + 0.5 A)
DETECT_FUSED_RINGS = True  # Enable detection of fused ring systems for pi-stacking interactions
PICATION_DIST_MAX = 6.0  # Max. distance between charged atom and aromatic ring center (Gallivan and Dougherty, 1999)
PICATION_OFFSET_MAX = 1.5  # Pi-cation offset threshold (stricter than pi-stacking, charge must be closer to ring center)
PICATION_OFFSET_STRONG = 1.0  # Offset below which pi-cation is classified as strong
SALTBRIDGE_DIST_MAX = 5.5  # Max. distance between centers of charge for salt bridges (Barlow and Thornton, 1983) + 1.5
HALOGEN_DIST_MAX = 4.0  # Max. distance between oxy. and halogen (Halogen bonds in biological molecules., Auffinger)+0.5
HALOGEN_DIST_MAX_I = 4.0  # Halogen-specific max distance for Iodine
HALOGEN_DIST_MAX_BR = 3.8  # Halogen-specific max distance for Bromine
HALOGEN_DIST_MAX_CL = 3.5  # Halogen-specific max distance for Chlorine
# Halogen-bond donors are limited to Cl/Br/I: C-F is too weak and produces too
# many false positives (the rule lives in chemical_groups/single_atom.py, where
# F is modelled as a polar hydrophobe instead). F is not a halogen-bond acceptor
# either -- acceptors are N/O/S only.
HALOGEN_ACC_ANGLE = 120  # Optimal acceptor angle (Halogen bonds in biological molecules., Auffinger)
HALOGEN_DON_ANGLE = 165  # Optimal donor angle (Halogen bonds in biological molecules., Auffinger)
HALOGEN_ANGLE_DEV = 30  # Max. deviation from optimal angle
WATER_BRIDGE_MINDIST = 2.5  # Min. distance between water oxygen and polar atom (Jiang et al., 2005) -0.1
WATER_BRIDGE_MAXDIST = 4.1  # Max. distance between water oxygen and polar atom (Jiang et al., 2005) +0.5
WATER_BRIDGE_OMEGA_MIN = 71  # Min. angle between acceptor, water oxygen and donor hydrogen (Jiang et al., 2005) - 9
WATER_BRIDGE_OMEGA_MAX = 140  # Max. angle between acceptor, water oxygen and donor hydrogen (Jiang et al., 2005)
WATER_BRIDGE_THETA_MIN = 100  # Min. angle between water oxygen, donor hydrogen and donor atom (Jiang et al., 2005)
METAL_DIST_MAX = 3.0  # Max. distance between metal ion and interacting atom (Harding, 2001)
METAL_DIST_MAX_ZN = 2.5  # Metal-specific max distance for Zn (tighter, avoids false positives with transition metals)
METAL_DIST_MAX_MG = 2.5  # Metal-specific max distance for Mg (tighter, avoids false positives with transition metals)
METAL_DIST_MAX_FE = 2.5  # Metal-specific max distance for Fe (tighter, avoids false positives with transition metals)
METAL_DIST_MAX_K = 3.2  # Metal-specific max distance for K (looser, avoids false negatives for larger K+ ion)
METAL_GEOM_RMS_MAX = 25.0  # Max RMS deviation for metal coordination geometry matching (degrees)
METAL_GEOM_ANGLE_TOL = 30.0  # Angle tolerance for geometry matching (degrees)

# Metal-specific coordination cutoffs used when deciding whether a ring nitrogen
# lone pair is donated to a metal (imidazole protonation handling).
METAL_DIST_THRESHOLDS = {
    'ZN': METAL_DIST_MAX_ZN,
    'MG': METAL_DIST_MAX_MG,
    'FE': METAL_DIST_MAX_FE,
    'FE2': METAL_DIST_MAX_FE,
    'FE3': METAL_DIST_MAX_FE,
    'FE4': METAL_DIST_MAX_FE,
    'K': METAL_DIST_MAX_K,
}

# Element-keyed cutoffs used by the migrated pipeline.  Keying by atomic number
# makes aliases such as ZN1, CAL or CA2 behave like their element.
METAL_DIST_THRESHOLDS_BY_Z = {
    12: METAL_DIST_MAX_MG,  # Mg
    19: METAL_DIST_MAX_K,   # K
    26: METAL_DIST_MAX_FE,  # Fe (all oxidation states)
    30: METAL_DIST_MAX_ZN,  # Zn
}

# Element-based metal-ion identification.  A residue is a metal ion when it
# contains exactly one atom and that atom is a metal element.  This makes
# residue-name aliases such as CA, CAL, CA2, ZN1 equivalent, while a protein
# C-alpha (element C) or a multi-atom metal complex stays non-ionic.
METAL_ELEMENT_NUMS = {
    3, 4, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52,
    55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71,
    72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 87, 88, 89, 90, 91, 92,
}

# Ionic metals: coordination is flexible/irregular, so ideal-polyhedron RMS
# matching is not chemically meaningful.  They are graded by coordination
# number, distance (already applied) and bond valence sum (BVS).
IONIC_METAL_ELEMENTS = {11, 12, 19, 20}  # Na, Mg, K, Ca
METAL_CN_RANGES = {
    11: (5, 7),   # Na
    12: (5, 6),   # Mg
    19: (6, 8),   # K
    20: (6, 8),   # Ca
}
METAL_OXIDATION_STATES = {
    11: 1, 12: 2, 19: 1, 20: 2,
}
# Bond-valence parameters: BVS = sum(exp((R0 - d) / B)).
METAL_BVS_B = 0.37
# Tolerant because ionic coordination numbers and BVS vary appreciably.
METAL_BVS_TOL = 1.0
# (metal atomic number, donor atomic number) -> R0.  Only O donors are listed;
# if any ligand lacks a parameter the BVS check is skipped for that metal.
METAL_BVS_R0 = {
    (11, 8): 1.803,  # Na-O
    (12, 8): 1.693,  # Mg-O
    (19, 8): 2.067,  # K-O
    (20, 8): 1.967,  # Ca-O
}

# Protonation handling for imidazole rings (His and ligand imidazoles).
# Residue-name hints are used only when no explicit ring hydrogen is present.
PROTONATION_HINTS = {
    'HID': 'HID', 'HSD': 'HID',
    'HIE': 'HIE', 'HSE': 'HIE',
    'HIP': 'HIP', 'HSP': 'HIP',
}
# Fallback when a 5-membered ring with two N atoms carries no explicit hydrogen
# and no residue-name hint. 'protonated' -> imidazolium (+1);
# 'neutral' -> both ring nitrogens are acceptors.
IMIDAZOLE_NO_H_DEFAULT = 'protonated'

# Non-standard residue names that must be treated as protein residues.
PROTEIN_RESIDUE_ALIASES = {'HID', 'HIE', 'HIP', 'HSD', 'HSE', 'HSP'}

# Other thresholds
MAX_COMPOSITE_LENGTH = 200  # Filter out ligands with more than 200 fragments

#########
# Names #
#########

# Names of RNA and DNA residues to be considered (detection by name)
RNA = ['U', 'A', 'C', 'G']
DNA = ['DT', 'DA', 'DC', 'DG']

#############
# Whitelist #
#############

# Metal cations which can be complexed

METAL_IONS = ['CA', 'CO', 'MG', 'MN', 'FE', 'CU', 'ZN', 'FE2', 'FE3', 'FE4', 'LI', 'NA', 'K', 'RB', 'SR', 'CS', 'BA',
              'CR', 'NI', 'FE1', 'NI', 'RU', 'RU1', 'RH', 'RH1', 'PD', 'AG', 'CD', 'LA', 'W', 'W1', 'OS', 'IR', 'PT',
              'PT1', 'AU', 'HG', 'CE', 'PR', 'SM', 'EU', 'GD', 'TB', 'YB', 'LU', 'AL', 'GA', 'IN', 'SB', 'TL', 'PB']

##############
# Blacklists #
##############

# Other Ions/Atoms (not yet supported)
anions = ['CL', 'IOD', 'BR']
other = ['MO', 'RE', 'HO']
UNSUPPORTED = anions + other

# BioLiP list of suspicious ligands from http://zhanglab.ccmb.med.umich.edu/BioLiP/ligand_list (2014-07-10)
# Add ligands here to get warnings for possible artifacts.
biolip_list = ['ACE', 'HEX', 'TMA', 'SOH', 'P25', 'CCN', 'PR', 'PTN', 'NO3', 'TCN', 'BU1', 'BCN', 'CB3', 'HCS', 'NBN',
               'SO2', 'MO6', 'MOH', 'CAC', 'MLT', 'KR', '6PH', 'MOS', 'UNL', 'MO3', 'SR', 'CD3', 'PB', 'ACM', 'LUT',
               'PMS', 'OF3', 'SCN', 'DHB', 'E4N', '13P', '3PG', 'CYC', 'NC', 'BEN', 'NAO', 'PHQ', 'EPE', 'BME', 'TB',
               'ETE', 'EU', 'OES', 'EAP', 'ETX', 'BEZ', '5AD', 'OC2', 'OLA', 'GD3', 'CIT', 'DVT', 'OC6', 'MW1', 'OC3',
               'SRT', 'LCO', 'BNZ', 'PPV', 'STE', 'PEG', 'RU', 'PGE', 'MPO', 'B3P', 'OGA', 'IPA', 'LU', 'EDO', 'MAC',
               '9PE', 'IPH', 'MBN', 'C1O', '1PE', 'YF3', 'PEF', 'GD', '8PE', 'DKA', 'RB', 'YB', 'GGD', 'SE4', 'LHG',
               'SMO', 'DGD', 'CMO', 'MLI', 'MW2', 'DTT', 'DOD', '7PH', 'PBM', 'AU', 'FOR', 'PSC', 'TG1', 'KAI', '1PG',
               'DGA', 'IR', 'PE4', 'VO4', 'ACN', 'AG', 'MO4', 'OCL', '6UL', 'CHT', 'RHD', 'CPS', 'IR3', 'OC4', 'MTE',
               'HGC', 'CR', 'PC1', 'HC4', 'TEA', 'BOG', 'PEO', 'PE5', '144', 'IUM', 'LMG', 'SQU', 'MMC', 'GOL', 'NVP',
               'AU3', '3PH', 'PT4', 'PGO', 'ICT', 'OCM', 'BCR', 'PG4', 'L4P', 'OPC', 'OXM', 'SQD', 'PQ9', 'BAM', 'PI',
               'PL9', 'P6G', 'IRI', '15P', 'MAE', 'MBO', 'FMT', 'L1P', 'DUD', 'PGV', 'CD1', 'P33', 'DTU', 'XAT', 'CD',
               'THE', 'U1', 'NA', 'MW3', 'BHG', 'Y1', 'OCT', 'BET', 'MPD', 'HTO', 'IBM', 'D01', 'HAI', 'HED', 'CAD',
               'CUZ', 'TLA', 'SO4', 'OC5', 'ETF', 'MRD', 'PT', 'PHB', 'URE', 'MLA', 'TGL', 'PLM', 'NET', 'LAC', 'AUC',
               'UNX', 'GA', 'DMS', 'MO2', 'LA', 'NI', 'TE', 'THJ', 'NHE', 'HAE', 'MO1', 'DAO', '3PE', 'LMU', 'DHJ',
               'FLC', 'SAL', 'GAI', 'ORO', 'HEZ', 'TAM', 'TRA', 'NEX', 'CXS', 'LCP', 'HOH', 'OCN', 'PER', 'ACY', 'MH2',
               'ARS', '12P', 'L3P', 'PUT', 'IN', 'CS', 'NAW', 'SB', 'GUN', 'SX', 'CON', 'C2O', 'EMC', 'BO4', 'BNG',
               'MN5', '__O', 'K', 'CYN', 'H2S', 'MH3', 'YT3', 'P22', 'KO4', '1AG', 'CE', 'IPL', 'PG6', 'MO5', 'F09',
               'HO', 'AL', 'TRS', 'EOH', 'GCP', 'MSE', 'AKR', 'NCO', 'PO4', 'L2P', 'LDA', 'SIN', 'DMI', 'SM', 'DTD',
               'SGM', 'DIO', 'PPI', 'DDQ', 'DPO', 'HCA', 'CO5', 'PD', 'OS', 'OH', 'NA6', 'NAG', 'W', 'ENC', 'NA5',
               'LI1', 'P4C', 'GLV', 'DMF', 'ACT', 'BTB', '6PL', 'BGL', 'OF1', 'N8E', 'LMT', 'THM', 'EU3', 'PGR', 'NA2',
               'FOL', '543', '_CP', 'PEK', 'NSP', 'PEE', 'OCO', 'CHD', 'CO2', 'TBU', 'UMQ', 'MES', 'NH4', 'CD5', 'HTG',
               'DEP', 'OC1', 'KDO', '2PE', 'PE3', 'IOD', 'NDG', 'CL', 'HG', 'F', 'XE', 'TL', 'BA', 'LI', 'BR', 'TAU',
               'TCA', 'SPD', 'SPM', 'SAR', 'SUC', 'PAM', 'SPH', 'BE7', 'P4G', 'OLC', 'OLB', 'LFA', 'D10', 'D12', 'DD9',
               'HP6', 'R16', 'PX4', 'TRD', 'UND', 'FTT', 'MYR', 'RG1', 'IMD', 'DMN', 'KEN', 'C14', 'UPL', 'CMJ', 'ULI',
               'MYS', 'TWT', 'M2M', 'P15', 'PG0', 'PEU', 'AE3', 'TOE', 'ME2', 'PE8', '6JZ', '7PE', 'P3G', '7PG', 'PG5',
               '16P', 'XPE', 'PGF', 'AE4', '7E8', '7E9', 'MVC', 'TAR', 'DMR', 'LMR', 'NER', '02U', 'NGZ', 'LXB', 'A2G',
               'BM3', 'NAA', 'NGA', 'LXZ', 'PX6', 'PA8', 'LPP', 'PX2', 'MYY', 'PX8', 'PD7', 'XP4', 'XPA', 'PEV', '6PE',
               'PEX', 'PEH', 'PTY', 'YB2', 'PGT', 'CN3', 'AGA', 'DGG', 'CD4', 'CN6', 'CDL', 'PG8', 'MGE', 'DTV', 'L44',
               'L2C', '4AG', 'B3H', '1EM', 'DDR', 'I42', 'CNS', 'PC7', 'HGP', 'PC8', 'HGX', 'LIO', 'PLD', 'PC2', 'PCF',
               'MC3', 'P1O', 'PLC', 'PC6', 'HSH', 'BXC', 'HSG', 'DPG', '2DP', 'POV', 'PCW', 'GVT', 'CE9', 'CXE', 'C10',
               'CE1', 'SPJ', 'SPZ', 'SPK', 'SPW', 'HT3', 'HTH', '2OP', '3NI', 'BO3', 'DET', 'D1D', 'SWE', 'SOG']

#############################
# SASA (Shrake-Rupley)      #
#############################
# Parameters for the solvent-accessible surface area module
# (fplip.all_atom.sasa). SASA is an application-level quantity built on top of
# the atom classification in this file, so its knobs live at the end.

SASA_PROBE_RADIUS = 1.4  # Solvent probe radius in Angstrom (standard value for water)
SASA_N_SPHERE_POINTS = 256  # Test points per atom sphere; 256 gives <0.5% error vs the analytic limit for protein-sized structures, 92 (original Shrake-Rupley) ~2%
SASA_ATOM_CHUNK = 32  # Atoms per batch in the vectorised SASA kernel. A genuine batch size: 32 stays in L3 cache and is ~1.9x faster than 512 on a 3841-atom complex
# Bondi (1964) van der Waals radii, plus the usual extensions. Do not replace
# with force-field sigma values, otherwise absolute areas are not comparable
# with other SASA implementations. Keys double as the element-symbol table.
SASA_VDW_RADII = {
    'H': 1.20, 'C': 1.70, 'N': 1.55, 'O': 1.52, 'F': 1.47,
    'P': 1.80, 'S': 1.80, 'Cl': 1.75, 'Br': 1.85, 'I': 1.98, 'Se': 1.90,
}
SASA_VDW_DEFAULT = 1.70  # Fallback radius for elements missing from SASA_VDW_RADII
