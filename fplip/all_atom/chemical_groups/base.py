"""Chemical group record shared by all group modules.

A single dataclass is used for every group kind (ring or non-ring) instead of a
class hierarchy: the fields are few and every detector stores the same shape.
Ring geometry and charge geometry coexist because a group can be both (e.g. an
imidazolium has a ring centre and a distinct charge centre).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

ResKey = Tuple[str, str, int]


@dataclass
class ChemicalGroup:
    kind: str
    atoms: Tuple[int, ...]
    residue_key: ResKey
    gid: int = -1
    state: Dict[str, Any] = field(default_factory=dict)

    # Charge geometry (None when the group is uncharged)
    charge: int = 0
    charge_atoms: Tuple[int, ...] = ()
    charge_center: Optional[np.ndarray] = None

    # Ring geometry (None for non-ring groups)
    ring_atoms: Tuple[int, ...] = ()
    ring_center: Optional[np.ndarray] = None
    ring_normal: Optional[np.ndarray] = None
    ring_aromatic: bool = False

    def __repr__(self):
        return (f"ChemicalGroup({self.kind}, gid={self.gid}, "
                f"charge={self.charge}, atoms={self.atoms})")
