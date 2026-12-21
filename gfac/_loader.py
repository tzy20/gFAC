"""Self-contained loader sharing a single vendored libfac instance between gfac._fac and gfac._bridge."""
from __future__ import annotations

import os
import sys

_LOADED = False
_FAC_MOD = None
_BRIDGE_MOD = None


def load_fac_and_bridge():
    """Import vendored gfac._fac and gfac._bridge sharing one in-process libfac state.

    `_bridge` links directly against `_fac` via `DT_NEEDED` + `$ORIGIN` RPATH and `_fac` is linked
    with `-Wl,-Bsymbolic`, so we keep default `RTLD_LOCAL` isolation and never pollute NumPy/PyTorch's
    global BLAS/LAPACK symbol namespace.
    """
    global _LOADED, _FAC_MOD, _BRIDGE_MOD
    if _LOADED:
        return _FAC_MOD, _BRIDGE_MOD

    import gfac._fac as fac_mod
    import gfac._bridge as bridge_mod

    _FAC_MOD = fac_mod
    _BRIDGE_MOD = bridge_mod
    _LOADED = True
    return _FAC_MOD, _BRIDGE_MOD
