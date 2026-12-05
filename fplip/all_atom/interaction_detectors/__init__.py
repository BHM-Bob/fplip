"""Per-interaction-type implementations for ``UnifiedInteractionDetector``.

Each module exposes plain functions that take the detector instance as their
first argument.  The detector keeps thin same-named methods that delegate here,
so call sites, ``super()`` chains and the CUDA subclass overrides keep working
unchanged.
"""

from .halogen import detect_halogen, get_halogen_bond_angles
from .hbond import detect_hbonds, detect_hbonds_case1_vectorized
from .hydrophobic import detect_hydrophobic
from .metal import (analyze_metal_geometry, classify_ionic_metal,
                    copy_metal_interaction, detect_metal)
from .pication import detect_pication
from .pistacking import detect_pistacking
from .refine import (refine_hbonds, refine_hydrophobic, remove_duplicates,
                     remove_subring_duplicates)
from .saltbridge import detect_saltbridges
from .water_bridge import (create_water_bridge_interaction,
                           detect_water_bridges,
                           detect_water_bridges_plip_style)

__all__ = [
    'analyze_metal_geometry',
    'classify_ionic_metal',
    'copy_metal_interaction',
    'create_water_bridge_interaction',
    'detect_halogen',
    'detect_hbonds',
    'detect_hbonds_case1_vectorized',
    'detect_hydrophobic',
    'detect_metal',
    'detect_pication',
    'detect_pistacking',
    'detect_saltbridges',
    'detect_water_bridges',
    'detect_water_bridges_plip_style',
    'get_halogen_bond_angles',
    'refine_hbonds',
    'refine_hydrophobic',
    'remove_duplicates',
    'remove_subring_duplicates',
]
