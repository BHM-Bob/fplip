"""Interaction record shared by the detector and its per-type modules."""

from collections import namedtuple

# Unified interaction record
Interaction = namedtuple('Interaction', [
    'type',              # Interaction type
    'res_a_name',        # Residue A name
    'res_a_chain',       # Residue A chain
    'res_a_num',         # Residue A number
    'res_b_name',        # Residue B name
    'res_b_chain',       # Residue B chain
    'res_b_num',         # Residue B number
    'atom_a_name',       # Atom A name
    'atom_a_idx',        # Atom A index
    'atom_b_name',       # Atom B name
    'atom_b_idx',        # Atom B index
    'distance',          # Distance
    'angle',             # Angle (if applicable)
    'details',           # Type-specific details
    'objs',              # Python object reference (for API call)
], defaults=(None,))
