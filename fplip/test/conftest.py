"""Make the in-repo ``fplip`` package resolve before any installed copy.

The CLI tests spawn ``python ../plipcmd.py``.  For that subprocess the script
directory ``<repo>/fplip`` becomes ``sys.path[0]``, which is *not* the parent of
the package (``<repo>``), so ``import fplip`` would silently fall back to the
copy in site-packages.  Prepending the repo root here covers both the test
process and the spawned subprocesses, which inherit ``PYTHONPATH``.
"""

import os
import sys
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[2])

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Subprocesses inherit the environment, not this interpreter's sys.path.
_pythonpath = [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p]
if REPO_ROOT not in _pythonpath:
    os.environ['PYTHONPATH'] = os.pathsep.join([REPO_ROOT, *_pythonpath])
