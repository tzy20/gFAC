"""gFAC — GPU-native, zero-ASCII, thermodynamically closed relativistic atomic data engine."""
from __future__ import annotations

__version__ = "0.1.0"

from gfac.schema import (
    AITableData,
    CETableData,
    CITableData,
    G_BABUSHKIN,
    G_COULOMB,
    IonPackage,
    LevelTable,
    M_FR,
    M_NR,
    MultiIonPackage,
    RRTableData,
    TransitionTableData,
)
from gfac.continuum import (
    compute_ai_gpu,
    compute_rr_gpu,
)
from gfac.collisions import (
    compute_ce_gpu,
    compute_ci_gpu,
)
from gfac.maxwell import (
    fold_ce_maxwell_torch,
    fold_ci_maxwell_torch,
)
from gfac.radial_gpu import (
    GpuRadialContext,
    is_radial_cuda_available,
)
from gfac.session import Fac2Session, GFacSession

__all__ = [
    "__version__",
    "AITableData",
    "CETableData",
    "CITableData",
    "Fac2Session",
    "GFacSession",
    "G_BABUSHKIN",
    "G_COULOMB",
    "GpuRadialContext",
    "IonPackage",
    "LevelTable",
    "M_FR",
    "M_NR",
    "MultiIonPackage",
    "RRTableData",
    "TransitionTableData",
    "compute_ai_gpu",
    "compute_ce_gpu",
    "compute_ci_gpu",
    "compute_rr_gpu",
    "fold_ce_maxwell_torch",
    "fold_ci_maxwell_torch",
    "is_radial_cuda_available",
]
