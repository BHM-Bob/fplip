"""Chemical-group registry.

Each module exports ``detect(seed, topol)`` and ``emit(chemical_group, topol)``.
The molecule dispatches seeds in this order:

1. rings      -> ``RING_MODULES`` (special rings first, generic ring last)
2. atoms      -> ``ATOM_MODULES[atomic_num]`` (multi-atom groups)
3. metal ions -> ``METAL_MODULES``
4. remaining atoms -> ``SINGLE_ATOM_MODULES`` (one-atom groups)

Adding a group means adding one module and one registry entry.  Special
aromatic rings should be inserted *before* ``aromatic_ring`` in
``RING_MODULES`` so they win the first-declaration-wins race.  Atom modules
for one element are tried in list order, so a specific group must be listed
before the generic fallback (e.g. ``anilinium`` before ``ammonium``).

TODO (not implemented yet): sulfonium, amidine.
"""
from . import (ammonium, anilinium, aromatic_ring, carboxylate, guanidinium,
               imidazole, metal, phenolate, phosphate, pyridinium, single_atom,
               sulfate, thiolate, water)

RING_MODULES = [
    imidazole,
    aromatic_ring,  # generic fallback; keep last
]

ATOM_MODULES = {
    6: [carboxylate, guanidinium],
    7: [pyridinium, anilinium, ammonium],
    8: [water, phenolate],
    15: [phosphate],
    16: [sulfate, thiolate],
}

METAL_MODULES = [
    metal,
]

SINGLE_ATOM_MODULES = [
    single_atom,
]
