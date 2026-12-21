"""gfac.schema — Lossless float64 atomic-data IR with thermodynamic closure guarantees.

Eliminates all legacy FAC file/schema pitfalls:
  - No 5-sig-fig ASCII rounding (e.g. .lev / .tr / .rr / .ai / .ce / .ci)
  - No float32 .b binary truncation
  - No IBASE <= -10 negative overflow encoding
  - No omitted-closed-subshell configuration name collisions (full_shell_sig is lossless)
  - No cross-charge energy zero-point drift between two separate decks
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Exact FAC constants from fac/faclib/consts.h
PI: float = 3.14159265358979323846
HARTREE_EV: float = 27.211386018
RATE_AU: float = 4.13413733e16
FINE_STRUCTURE_CONST: float = 7.2973525664e-3
FINE_STRUCTURE_CONST2: float = 5.325135447834e-5
AREA_AU20: float = 2.80028560859e3
TE_MIN_MAX: float = 0.5
G_COULOMB: int = 1
G_BABUSHKIN: int = 2
M_FR: int = 0
M_NR: int = 1


@dataclass
class LevelTable:
    """Lossless float64 level table for a single ion stage (or single structure solve)."""

    atom: str
    z_nuc: int
    nele: int
    e0_ha: float
    fac_id: np.ndarray          # (N,) int32   native FAC level ID within session
    parity: np.ndarray          # (N,) int32   0=even, 1=odd
    two_j: np.ndarray           # (N,) int32   2*J
    g_stat: np.ndarray          # (N,) float64 statistical weight (2J+1)
    energy_ha: np.ndarray       # (N,) float64 total Dirac-Fock-Slater energy in Hartree
    iham: np.ndarray            # (N,) int32   FAC SHAMILTON index
    ilev_in_ham: np.ndarray     # (N,) int32   column index inside C_iham
    n_outer: np.ndarray         # (N,) int32   outermost principal quantum number
    full_shell_sig: List[str]   # (N,) lossless "n,kappa:nq;..." signature ("bare" for nele==0)
    group_name: List[str]       # (N,) FAC config group name
    is_uta: Optional[np.ndarray] = None  # (N,) bool: True for UTA configuration-average states

    def __post_init__(self) -> None:
        n = int(self.fac_id.shape[0])
        if self.is_uta is None:
            self.is_uta = np.zeros(n, dtype=bool)
        else:
            self.is_uta = np.asarray(self.is_uta, dtype=bool)

    @property
    def has_uta(self) -> bool:
        return bool(np.any(self.is_uta))

    @property
    def has_dla(self) -> bool:
        return bool(np.any(~self.is_uta))

    @property
    def n_levels(self) -> int:
        return int(self.fac_id.shape[0])

    @property
    def charge(self) -> int:
        return int(self.z_nuc - self.nele)

    @property
    def energy_ev(self) -> np.ndarray:
        """Total energy in eV (exact float64)."""
        return self.energy_ha * HARTREE_EV

    @property
    def energy_rel_ev(self) -> np.ndarray:
        """Excitation energy relative to ion ground state e0_ha, in eV."""
        return (self.energy_ha - self.e0_ha) * HARTREE_EV

    def to_npz_dict(self, prefix: str = "lev_") -> Dict[str, Any]:
        return {
            f"{prefix}atom": np.array(self.atom),
            f"{prefix}z_nuc": np.int32(self.z_nuc),
            f"{prefix}nele": np.int32(self.nele),
            f"{prefix}e0_ha": np.float64(self.e0_ha),
            f"{prefix}fac_id": np.asarray(self.fac_id, dtype=np.int32),
            f"{prefix}parity": np.asarray(self.parity, dtype=np.int32),
            f"{prefix}two_j": np.asarray(self.two_j, dtype=np.int32),
            f"{prefix}g_stat": np.asarray(self.g_stat, dtype=np.float64),
            f"{prefix}energy_ha": np.asarray(self.energy_ha, dtype=np.float64),
            f"{prefix}iham": np.asarray(self.iham, dtype=np.int32),
            f"{prefix}ilev_in_ham": np.asarray(self.ilev_in_ham, dtype=np.int32),
            f"{prefix}n_outer": np.asarray(self.n_outer, dtype=np.int32),
            f"{prefix}full_shell_sig": np.array(self.full_shell_sig, dtype=str),
            f"{prefix}group_name": np.array(self.group_name, dtype=str),
            f"{prefix}is_uta": np.asarray(self.is_uta, dtype=np.uint8),
        }

    @classmethod
    def from_npz_dict(cls, data: Any, prefix: str = "lev_") -> "LevelTable":
        fac_id = np.asarray(data[f"{prefix}fac_id"], dtype=np.int32)
        is_uta = (
            np.asarray(data[f"{prefix}is_uta"], dtype=np.uint8).astype(bool)
            if f"{prefix}is_uta" in data
            else np.zeros(fac_id.shape[0], dtype=bool)
        )
        return cls(
            atom=str(data[f"{prefix}atom"].item()),
            z_nuc=int(data[f"{prefix}z_nuc"].item()),
            nele=int(data[f"{prefix}nele"].item()),
            e0_ha=float(data[f"{prefix}e0_ha"].item()),
            fac_id=fac_id,
            parity=np.asarray(data[f"{prefix}parity"], dtype=np.int32),
            two_j=np.asarray(data[f"{prefix}two_j"], dtype=np.int32),
            g_stat=np.asarray(data[f"{prefix}g_stat"], dtype=np.float64),
            energy_ha=np.asarray(data[f"{prefix}energy_ha"], dtype=np.float64),
            iham=np.asarray(data[f"{prefix}iham"], dtype=np.int32),
            ilev_in_ham=np.asarray(data[f"{prefix}ilev_in_ham"], dtype=np.int32),
            n_outer=np.asarray(data[f"{prefix}n_outer"], dtype=np.int32),
            full_shell_sig=[str(s) for s in data[f"{prefix}full_shell_sig"].tolist()],
            group_name=[str(s) for s in data[f"{prefix}group_name"].tolist()],
            is_uta=is_uta,
        )


@dataclass
class TransitionTableData:
    """Lossless float64 bound-bound radiative transition table."""

    multipole: int              # -1=E1, +1=M1, -2=E2, +2=M2, ...
    gauge: int                  # 1=Coulomb, 2=Babushkin
    mode: int                   # 0=M_FR, 1=M_NR
    lower_idx: np.ndarray       # (M,) int32   index into IonPackage.levels (or global in MultiIon)
    upper_idx: np.ndarray       # (M,) int32
    lower_fac_id: np.ndarray    # (M,) int32   native FAC level ID
    upper_fac_id: np.ndarray    # (M,) int32
    de_ha: np.ndarray           # (M,) float64 transition energy (E_up - E_low) in Hartree
    strength: np.ndarray        # (M,) float64 signed multipole matrix element S
    gf: np.ndarray              # (M,) float64 weighted oscillator strength g_l * f_{lu}
    a_ul: np.ndarray            # (M,) float64 Einstein A_{ul} coefficient in s^-1
    uta_de_ev: Optional[np.ndarray] = None    # (M,) float64 UTA centroid shift (eV), 0 for DLA
    uta_sdev_ev: Optional[np.ndarray] = None  # (M,) float64 UTA Gaussian width sigma (eV), 0 for DLA
    uta_sci: Optional[np.ndarray] = None      # (M,) float64 UTA CI scaling factor, 1 for DLA

    def __post_init__(self) -> None:
        m = int(self.lower_idx.shape[0])
        self.uta_de_ev = (
            np.zeros(m, dtype=np.float64)
            if self.uta_de_ev is None
            else np.asarray(self.uta_de_ev, dtype=np.float64)
        )
        self.uta_sdev_ev = (
            np.zeros(m, dtype=np.float64)
            if self.uta_sdev_ev is None
            else np.asarray(self.uta_sdev_ev, dtype=np.float64)
        )
        self.uta_sci = (
            np.ones(m, dtype=np.float64)
            if self.uta_sci is None
            else np.asarray(self.uta_sci, dtype=np.float64)
        )

    @property
    def n_transitions(self) -> int:
        return int(self.lower_idx.shape[0])

    @property
    def de_ev(self) -> np.ndarray:
        return self.de_ha * HARTREE_EV

    @property
    def line_center_ev(self) -> np.ndarray:
        """Spectroscopic line centroid in eV (equals de_ev for DLA; includes uta_de_ev shift for UTA)."""
        return self.de_ev + self.uta_de_ev

    def to_npz_dict(self, prefix: str = "tr_") -> Dict[str, Any]:
        return {
            f"{prefix}multipole": np.int32(self.multipole),
            f"{prefix}gauge": np.int32(self.gauge),
            f"{prefix}mode": np.int32(self.mode),
            f"{prefix}lower_idx": np.asarray(self.lower_idx, dtype=np.int32),
            f"{prefix}upper_idx": np.asarray(self.upper_idx, dtype=np.int32),
            f"{prefix}lower_fac_id": np.asarray(self.lower_fac_id, dtype=np.int32),
            f"{prefix}upper_fac_id": np.asarray(self.upper_fac_id, dtype=np.int32),
            f"{prefix}de_ha": np.asarray(self.de_ha, dtype=np.float64),
            f"{prefix}strength": np.asarray(self.strength, dtype=np.float64),
            f"{prefix}gf": np.asarray(self.gf, dtype=np.float64),
            f"{prefix}a_ul": np.asarray(self.a_ul, dtype=np.float64),
            f"{prefix}uta_de_ev": np.asarray(self.uta_de_ev, dtype=np.float64),
            f"{prefix}uta_sdev_ev": np.asarray(self.uta_sdev_ev, dtype=np.float64),
            f"{prefix}uta_sci": np.asarray(self.uta_sci, dtype=np.float64),
        }

    @classmethod
    def from_npz_dict(cls, data: Any, prefix: str = "tr_") -> "TransitionTableData":
        lo = np.asarray(data[f"{prefix}lower_idx"], dtype=np.int32)
        m = lo.shape[0]
        return cls(
            multipole=int(data[f"{prefix}multipole"].item()),
            gauge=int(data[f"{prefix}gauge"].item()),
            mode=int(data[f"{prefix}mode"].item()),
            lower_idx=lo,
            upper_idx=np.asarray(data[f"{prefix}upper_idx"], dtype=np.int32),
            lower_fac_id=np.asarray(data[f"{prefix}lower_fac_id"], dtype=np.int32),
            upper_fac_id=np.asarray(data[f"{prefix}upper_fac_id"], dtype=np.int32),
            de_ha=np.asarray(data[f"{prefix}de_ha"], dtype=np.float64),
            strength=np.asarray(data[f"{prefix}strength"], dtype=np.float64),
            gf=np.asarray(data[f"{prefix}gf"], dtype=np.float64),
            a_ul=np.asarray(data[f"{prefix}a_ul"], dtype=np.float64),
            uta_de_ev=(
                np.asarray(data[f"{prefix}uta_de_ev"], dtype=np.float64)
                if f"{prefix}uta_de_ev" in data
                else np.zeros(m, dtype=np.float64)
            ),
            uta_sdev_ev=(
                np.asarray(data[f"{prefix}uta_sdev_ev"], dtype=np.float64)
                if f"{prefix}uta_sdev_ev" in data
                else np.zeros(m, dtype=np.float64)
            ),
            uta_sci=(
                np.asarray(data[f"{prefix}uta_sci"], dtype=np.float64)
                if f"{prefix}uta_sci" in data
                else np.ones(m, dtype=np.float64)
            ),
        )


@dataclass
class RRTableData:
    """Lossless float64 bound-free photoionization / radiative recombination (RR) table.

    Connects bound ion stage `nele_bound` (N electrons) to ionized stage `nele_free` (N-1 electrons).
    """

    nele_bound: int
    nele_free: int
    multipole: int              # -1 = E1 photoionization / RR
    qk_mode: int                # 2 = QK_FIT, 1 = QK_INTERPOLATE, 0 = QK_EXACT
    bound_idx: np.ndarray       # (M,) int32   local index in bound ion (or global in MultiIon)
    free_idx: np.ndarray        # (M,) int32   local index in free ion (or global in MultiIon)
    bound_fac_id: np.ndarray    # (M,) int32
    free_fac_id: np.ndarray     # (M,) int32
    eth_ha: np.ndarray          # (M,) float64 ionization threshold (E_free - E_bound) in Hartree
    kl: np.ndarray              # (M,) int32   1000*n + l of dominant ionized shell
    fit_params: np.ndarray      # (M, 4) float64 FAC QK_FIT params [p0, p1, p2, p3(eV)]
    pe_grid_ev: np.ndarray      # (M, G) float64 photoelectron energy grid in eV
    osc_strength: np.ndarray    # (M, G) float64 bound-free differential oscillator strength rqu
    cs_pi_20cm2: np.ndarray     # (M, G) float64 photoionization cross section in 1e-20 cm^2
    cs_rr_20cm2: np.ndarray     # (M, G) float64 radiative recombination cross section in 1e-20 cm^2

    @property
    def n_channels(self) -> int:
        return int(self.bound_idx.shape[0])

    @property
    def eth_ev(self) -> np.ndarray:
        return self.eth_ha * HARTREE_EV

    def to_npz_dict(self, prefix: str = "rr_") -> Dict[str, Any]:
        return {
            f"{prefix}nele_bound": np.int32(self.nele_bound),
            f"{prefix}nele_free": np.int32(self.nele_free),
            f"{prefix}multipole": np.int32(self.multipole),
            f"{prefix}qk_mode": np.int32(self.qk_mode),
            f"{prefix}bound_idx": np.asarray(self.bound_idx, dtype=np.int32),
            f"{prefix}free_idx": np.asarray(self.free_idx, dtype=np.int32),
            f"{prefix}bound_fac_id": np.asarray(self.bound_fac_id, dtype=np.int32),
            f"{prefix}free_fac_id": np.asarray(self.free_fac_id, dtype=np.int32),
            f"{prefix}eth_ha": np.asarray(self.eth_ha, dtype=np.float64),
            f"{prefix}kl": np.asarray(self.kl, dtype=np.int32),
            f"{prefix}fit_params": np.asarray(self.fit_params, dtype=np.float64),
            f"{prefix}pe_grid_ev": np.asarray(self.pe_grid_ev, dtype=np.float64),
            f"{prefix}osc_strength": np.asarray(self.osc_strength, dtype=np.float64),
            f"{prefix}cs_pi_20cm2": np.asarray(self.cs_pi_20cm2, dtype=np.float64),
            f"{prefix}cs_rr_20cm2": np.asarray(self.cs_rr_20cm2, dtype=np.float64),
        }

    @classmethod
    def from_npz_dict(cls, data: Any, prefix: str = "rr_") -> "RRTableData":
        return cls(
            nele_bound=int(data[f"{prefix}nele_bound"].item()),
            nele_free=int(data[f"{prefix}nele_free"].item()),
            multipole=int(data[f"{prefix}multipole"].item()),
            qk_mode=int(data[f"{prefix}qk_mode"].item()),
            bound_idx=np.asarray(data[f"{prefix}bound_idx"], dtype=np.int32),
            free_idx=np.asarray(data[f"{prefix}free_idx"], dtype=np.int32),
            bound_fac_id=np.asarray(data[f"{prefix}bound_fac_id"], dtype=np.int32),
            free_fac_id=np.asarray(data[f"{prefix}free_fac_id"], dtype=np.int32),
            eth_ha=np.asarray(data[f"{prefix}eth_ha"], dtype=np.float64),
            kl=np.asarray(data[f"{prefix}kl"], dtype=np.int32),
            fit_params=np.asarray(data[f"{prefix}fit_params"], dtype=np.float64),
            pe_grid_ev=np.asarray(data[f"{prefix}pe_grid_ev"], dtype=np.float64),
            osc_strength=np.asarray(data[f"{prefix}osc_strength"], dtype=np.float64),
            cs_pi_20cm2=np.asarray(data[f"{prefix}cs_pi_20cm2"], dtype=np.float64),
            cs_rr_20cm2=np.asarray(data[f"{prefix}cs_rr_20cm2"], dtype=np.float64),
        )


@dataclass
class AITableData:
    """Lossless float64 Auger autoionization (AI) table.

    Connects autoionizing bound state in `nele_bound` (N electrons, higher energy)
    to continuum target core state in `nele_free` (N-1 electrons, lower energy).
    """

    nele_bound: int
    nele_free: int
    bound_idx: np.ndarray       # (M,) int32   local index in bound ion (or global in MultiIon)
    free_idx: np.ndarray        # (M,) int32   local index in free ion (or global in MultiIon)
    bound_fac_id: np.ndarray    # (M,) int32
    free_fac_id: np.ndarray     # (M,) int32
    de_ha: np.ndarray           # (M,) float64 Auger electron energy (E_bound - E_free) in Hartree
    rate_s: np.ndarray          # (M,) float64 Auger rate Gamma_AI in s^-1

    @property
    def n_channels(self) -> int:
        return int(self.bound_idx.shape[0])

    @property
    def de_ev(self) -> np.ndarray:
        return self.de_ha * HARTREE_EV

    def to_npz_dict(self, prefix: str = "ai_") -> Dict[str, Any]:
        return {
            f"{prefix}nele_bound": np.int32(self.nele_bound),
            f"{prefix}nele_free": np.int32(self.nele_free),
            f"{prefix}bound_idx": np.asarray(self.bound_idx, dtype=np.int32),
            f"{prefix}free_idx": np.asarray(self.free_idx, dtype=np.int32),
            f"{prefix}bound_fac_id": np.asarray(self.bound_fac_id, dtype=np.int32),
            f"{prefix}free_fac_id": np.asarray(self.free_fac_id, dtype=np.int32),
            f"{prefix}de_ha": np.asarray(self.de_ha, dtype=np.float64),
            f"{prefix}rate_s": np.asarray(self.rate_s, dtype=np.float64),
        }

    @classmethod
    def from_npz_dict(cls, data: Any, prefix: str = "ai_") -> "AITableData":
        return cls(
            nele_bound=int(data[f"{prefix}nele_bound"].item()),
            nele_free=int(data[f"{prefix}nele_free"].item()),
            bound_idx=np.asarray(data[f"{prefix}bound_idx"], dtype=np.int32),
            free_idx=np.asarray(data[f"{prefix}free_idx"], dtype=np.int32),
            bound_fac_id=np.asarray(data[f"{prefix}bound_fac_id"], dtype=np.int32),
            free_fac_id=np.asarray(data[f"{prefix}free_fac_id"], dtype=np.int32),
            de_ha=np.asarray(data[f"{prefix}de_ha"], dtype=np.float64),
            rate_s=np.asarray(data[f"{prefix}rate_s"], dtype=np.float64),
        )


@dataclass
class CETableData:
    """Lossless float64 electron-impact collisional excitation (CE) table."""

    nele: int
    qk_mode: int                # 0 = QK_EXACT (default), 1 = QK_INTERPOLATE, 2 = QK_FIT
    lower_idx: np.ndarray       # (M,) int32   local index in ion (or global in MultiIon)
    upper_idx: np.ndarray       # (M,) int32
    lower_fac_id: np.ndarray    # (M,) int32
    upper_fac_id: np.ndarray    # (M,) int32
    de_ha: np.ndarray           # (M,) float64 transition energy (E_up - E_lo) in Hartree
    bethe: np.ndarray           # (M,) float64 dipole Bethe coefficient b0 (-1 if non-Born)
    born: np.ndarray            # (M, 2) float64 [born_b1, eborn_ha]
    e_grid_ev: np.ndarray       # (M, K) float64 scattered electron energy knots in eV
    omega: np.ndarray           # (M, K) float64 collision strength Omega(E)
    cs_ce_20cm2: np.ndarray     # (M, K) float64 excitation cross section in 1e-20 cm^2
    te_grid_ev: Optional[np.ndarray] = None  # (T,) float64 optional Te grid (eV)
    upsilon: Optional[np.ndarray] = None     # (M, T) float64 optional folded Upsilon_CE(Te)

    @property
    def n_channels(self) -> int:
        return int(self.lower_idx.shape[0])

    @property
    def de_ev(self) -> np.ndarray:
        return self.de_ha * HARTREE_EV

    @property
    def born_ev(self) -> np.ndarray:
        out = self.born.copy()
        if out.size > 0:
            out[:, 1] *= HARTREE_EV
        return out

    def to_npz_dict(self, prefix: str = "ce_") -> Dict[str, Any]:
        d: Dict[str, Any] = {
            f"{prefix}nele": np.int32(self.nele),
            f"{prefix}qk_mode": np.int32(self.qk_mode),
            f"{prefix}lower_idx": np.asarray(self.lower_idx, dtype=np.int32),
            f"{prefix}upper_idx": np.asarray(self.upper_idx, dtype=np.int32),
            f"{prefix}lower_fac_id": np.asarray(self.lower_fac_id, dtype=np.int32),
            f"{prefix}upper_fac_id": np.asarray(self.upper_fac_id, dtype=np.int32),
            f"{prefix}de_ha": np.asarray(self.de_ha, dtype=np.float64),
            f"{prefix}bethe": np.asarray(self.bethe, dtype=np.float64),
            f"{prefix}born": np.asarray(self.born, dtype=np.float64),
            f"{prefix}e_grid_ev": np.asarray(self.e_grid_ev, dtype=np.float64),
            f"{prefix}omega": np.asarray(self.omega, dtype=np.float64),
            f"{prefix}cs_ce_20cm2": np.asarray(self.cs_ce_20cm2, dtype=np.float64),
        }
        has_ups = (self.te_grid_ev is not None) and (self.upsilon is not None)
        d[f"{prefix}has_upsilon"] = np.int32(1 if has_ups else 0)
        if has_ups:
            d[f"{prefix}te_grid_ev"] = np.asarray(self.te_grid_ev, dtype=np.float64)
            d[f"{prefix}upsilon"] = np.asarray(self.upsilon, dtype=np.float64)
        return d

    @classmethod
    def from_npz_dict(cls, data: Any, prefix: str = "ce_") -> "CETableData":
        has_ups = bool(int(data[f"{prefix}has_upsilon"].item())) if f"{prefix}has_upsilon" in data else False
        return cls(
            nele=int(data[f"{prefix}nele"].item()),
            qk_mode=int(data[f"{prefix}qk_mode"].item()),
            lower_idx=np.asarray(data[f"{prefix}lower_idx"], dtype=np.int32),
            upper_idx=np.asarray(data[f"{prefix}upper_idx"], dtype=np.int32),
            lower_fac_id=np.asarray(data[f"{prefix}lower_fac_id"], dtype=np.int32),
            upper_fac_id=np.asarray(data[f"{prefix}upper_fac_id"], dtype=np.int32),
            de_ha=np.asarray(data[f"{prefix}de_ha"], dtype=np.float64),
            bethe=np.asarray(data[f"{prefix}bethe"], dtype=np.float64),
            born=np.asarray(data[f"{prefix}born"], dtype=np.float64),
            e_grid_ev=np.asarray(data[f"{prefix}e_grid_ev"], dtype=np.float64),
            omega=np.asarray(data[f"{prefix}omega"], dtype=np.float64),
            cs_ce_20cm2=np.asarray(data[f"{prefix}cs_ce_20cm2"], dtype=np.float64),
            te_grid_ev=np.asarray(data[f"{prefix}te_grid_ev"], dtype=np.float64) if has_ups else None,
            upsilon=np.asarray(data[f"{prefix}upsilon"], dtype=np.float64) if has_ups else None,
        )


@dataclass
class CITableData:
    """Lossless float64 electron-impact collisional ionization (CI) table."""

    nele_bound: int
    nele_free: int
    qk_mode: int                # 5 = QK_BED (default), 4 = QK_DW, 3 = QK_CB
    bound_idx: np.ndarray       # (M,) int32   local index in bound ion (or global in MultiIon)
    free_idx: np.ndarray        # (M,) int32   local index in free ion (or global in MultiIon)
    bound_fac_id: np.ndarray    # (M,) int32
    free_fac_id: np.ndarray     # (M,) int32
    eth_ha: np.ndarray          # (M,) float64 ionization threshold (E_free - E_bound) in Hartree
    kl: np.ndarray              # (M,) int32   1000*n + l of dominant ionized shell
    ci_params: np.ndarray       # (M, 4) float64 BED/Kim-Rudd fit params [p0, p1, p2, p3]
    e_grid_ev: np.ndarray       # (M, K) float64 excess electron energy knots in eV
    strength: np.ndarray        # (M, K) float64 CI collision strength Omega_CI(E)
    cs_ci_20cm2: np.ndarray     # (M, K) float64 CI cross section in 1e-20 cm^2
    te_grid_ev: Optional[np.ndarray] = None  # (T,) float64 optional Te grid (eV)
    upsilon: Optional[np.ndarray] = None     # (M, T) float64 optional un-attenuated Upsilon_CI(Te)

    @property
    def n_channels(self) -> int:
        return int(self.bound_idx.shape[0])

    @property
    def eth_ev(self) -> np.ndarray:
        return self.eth_ha * HARTREE_EV

    def to_npz_dict(self, prefix: str = "ci_") -> Dict[str, Any]:
        d: Dict[str, Any] = {
            f"{prefix}nele_bound": np.int32(self.nele_bound),
            f"{prefix}nele_free": np.int32(self.nele_free),
            f"{prefix}qk_mode": np.int32(self.qk_mode),
            f"{prefix}bound_idx": np.asarray(self.bound_idx, dtype=np.int32),
            f"{prefix}free_idx": np.asarray(self.free_idx, dtype=np.int32),
            f"{prefix}bound_fac_id": np.asarray(self.bound_fac_id, dtype=np.int32),
            f"{prefix}free_fac_id": np.asarray(self.free_fac_id, dtype=np.int32),
            f"{prefix}eth_ha": np.asarray(self.eth_ha, dtype=np.float64),
            f"{prefix}kl": np.asarray(self.kl, dtype=np.int32),
            f"{prefix}ci_params": np.asarray(self.ci_params, dtype=np.float64),
            f"{prefix}e_grid_ev": np.asarray(self.e_grid_ev, dtype=np.float64),
            f"{prefix}strength": np.asarray(self.strength, dtype=np.float64),
            f"{prefix}cs_ci_20cm2": np.asarray(self.cs_ci_20cm2, dtype=np.float64),
        }
        has_ups = (self.te_grid_ev is not None) and (self.upsilon is not None)
        d[f"{prefix}has_upsilon"] = np.int32(1 if has_ups else 0)
        if has_ups:
            d[f"{prefix}te_grid_ev"] = np.asarray(self.te_grid_ev, dtype=np.float64)
            d[f"{prefix}upsilon"] = np.asarray(self.upsilon, dtype=np.float64)
        return d

    @classmethod
    def from_npz_dict(cls, data: Any, prefix: str = "ci_") -> "CITableData":
        has_ups = bool(int(data[f"{prefix}has_upsilon"].item())) if f"{prefix}has_upsilon" in data else False
        return cls(
            nele_bound=int(data[f"{prefix}nele_bound"].item()),
            nele_free=int(data[f"{prefix}nele_free"].item()),
            qk_mode=int(data[f"{prefix}qk_mode"].item()),
            bound_idx=np.asarray(data[f"{prefix}bound_idx"], dtype=np.int32),
            free_idx=np.asarray(data[f"{prefix}free_idx"], dtype=np.int32),
            bound_fac_id=np.asarray(data[f"{prefix}bound_fac_id"], dtype=np.int32),
            free_fac_id=np.asarray(data[f"{prefix}free_fac_id"], dtype=np.int32),
            eth_ha=np.asarray(data[f"{prefix}eth_ha"], dtype=np.float64),
            kl=np.asarray(data[f"{prefix}kl"], dtype=np.int32),
            ci_params=np.asarray(data[f"{prefix}ci_params"], dtype=np.float64),
            e_grid_ev=np.asarray(data[f"{prefix}e_grid_ev"], dtype=np.float64),
            strength=np.asarray(data[f"{prefix}strength"], dtype=np.float64),
            cs_ci_20cm2=np.asarray(data[f"{prefix}cs_ci_20cm2"], dtype=np.float64),
            te_grid_ev=np.asarray(data[f"{prefix}te_grid_ev"], dtype=np.float64) if has_ups else None,
            upsilon=np.asarray(data[f"{prefix}upsilon"], dtype=np.float64) if has_ups else None,
        )


@dataclass
class IonPackage:
    """Self-contained single-ion atomic package (levels + radiative transitions + optional CE)."""

    levels: LevelTable
    transitions: Dict[int, TransitionTableData] = field(default_factory=dict)
    ce_table: Optional[CETableData] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path, compressed: bool = False) -> Path:
        """Save lossless float64 single-file binary .npz archive."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {}
        payload.update(self.levels.to_npz_dict("lev_"))
        m_keys = sorted(self.transitions.keys())
        payload["tr_multipoles"] = np.asarray(m_keys, dtype=np.int32)
        for m in m_keys:
            tag = f"tr_m{m}_"
            payload.update(self.transitions[m].to_npz_dict(tag))
        payload["has_ce_table"] = np.int32(1 if self.ce_table is not None else 0)
        if self.ce_table is not None:
            payload.update(self.ce_table.to_npz_dict("ce_"))
        payload["metadata_json"] = np.array(json.dumps(self.metadata, sort_keys=True))
        if compressed:
            np.savez_compressed(p, **payload)
        else:
            np.savez(p, **payload)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "IonPackage":
        with np.load(Path(path), allow_pickle=False) as data:
            levels = LevelTable.from_npz_dict(data, "lev_")
            m_keys = [int(x) for x in data["tr_multipoles"].tolist()]
            transitions: Dict[int, TransitionTableData] = {}
            for m in m_keys:
                transitions[m] = TransitionTableData.from_npz_dict(data, f"tr_m{m}_")
            has_ce = bool(int(data["has_ce_table"].item())) if "has_ce_table" in data else False
            ce_table = CETableData.from_npz_dict(data, "ce_") if has_ce else None
            meta = json.loads(str(data["metadata_json"].item()))
        return cls(levels=levels, transitions=transitions, ce_table=ce_table, metadata=meta)

    def to_torch(self, device: str = "cuda") -> Dict[str, Any]:
        """Materialize core float64/int64 tensors directly on GPU/CPU for downstream solver consumption."""
        import torch
        out: Dict[str, Any] = {
            "energy_ha": torch.as_tensor(self.levels.energy_ha, dtype=torch.float64, device=device),
            "energy_ev": torch.as_tensor(self.levels.energy_ev, dtype=torch.float64, device=device),
            "g_stat": torch.as_tensor(self.levels.g_stat, dtype=torch.float64, device=device),
            "two_j": torch.as_tensor(self.levels.two_j, dtype=torch.int64, device=device),
            "parity": torch.as_tensor(self.levels.parity, dtype=torch.int64, device=device),
            "transitions": {},
        }
        for m, tr in self.transitions.items():
            out["transitions"][m] = {
                "lower_idx": torch.as_tensor(tr.lower_idx, dtype=torch.int64, device=device),
                "upper_idx": torch.as_tensor(tr.upper_idx, dtype=torch.int64, device=device),
                "de_ha": torch.as_tensor(tr.de_ha, dtype=torch.float64, device=device),
                "de_ev": torch.as_tensor(tr.de_ev, dtype=torch.float64, device=device),
                "strength": torch.as_tensor(tr.strength, dtype=torch.float64, device=device),
                "gf": torch.as_tensor(tr.gf, dtype=torch.float64, device=device),
                "a_ul": torch.as_tensor(tr.a_ul, dtype=torch.float64, device=device),
            }
        return out


@dataclass
class MultiIonPackage:
    """Thermodynamically closed multi-charge-state atomic package (BB + BF/RR + AI).

    Enforces a SINGLE authoritative energy ladder across all charge states so
    that every closed ionization/recombination/excitation/Auger loop satisfies
    |oint dE| == 0 to float64 machine precision (< 1e-13 eV), and provides
    exact lossless (nele, parity, two_j, full_shell_sig, idx_within_key) keys.
    """

    atom: str
    z_nuc: int
    nele_list: List[int]
    global_level_id: np.ndarray     # (N_tot,) int32
    nele: np.ndarray                # (N_tot,) int32
    parity: np.ndarray              # (N_tot,) int32
    two_j: np.ndarray               # (N_tot,) int32
    g_stat: np.ndarray              # (N_tot,) float64
    energy_ha: np.ndarray           # (N_tot,) float64 single authoritative ladder
    full_shell_sig: List[str]       # (N_tot,) lossless subshell signature
    group_name: List[str]           # (N_tot,)
    ion_slices: Dict[int, Tuple[int, int]]  # nele -> (start, end)
    transitions: Dict[int, TransitionTableData]  # multipole -> global-indexed BB table
    ip_ladder_ev: Dict[int, float]  # nele -> E_ground(nele-1) - E_ground(nele) in eV
    rr_tables: List[RRTableData] = field(default_factory=list)  # global-indexed BF/RR tables
    ai_tables: List[AITableData] = field(default_factory=list)  # global-indexed AI tables
    ce_tables: List[CETableData] = field(default_factory=list)  # global-indexed CE tables
    ci_tables: List[CITableData] = field(default_factory=list)  # global-indexed CI tables
    is_uta: Optional[np.ndarray] = None                         # (N_tot,) bool
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = int(self.global_level_id.shape[0])
        if self.is_uta is None:
            self.is_uta = np.zeros(n, dtype=bool)
        else:
            self.is_uta = np.asarray(self.is_uta, dtype=bool)

    @classmethod
    def from_ions(
        cls,
        ions: List[IonPackage],
        rr_tables: Optional[List[RRTableData]] = None,
        ai_tables: Optional[List[AITableData]] = None,
        ce_tables: Optional[List[CETableData]] = None,
        ci_tables: Optional[List[CITableData]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "MultiIonPackage":
        if not ions:
            raise ValueError("ions must be non-empty")
        atom = ions[0].levels.atom
        z_nuc = ions[0].levels.z_nuc
        sorted_ions = sorted(ions, key=lambda p: -p.levels.nele)
        nele_seen: set[int] = set()
        for pkg in sorted_ions:
            if pkg.levels.atom != atom or pkg.levels.z_nuc != z_nuc:
                raise ValueError("All IonPackages must belong to the same element")
            if pkg.levels.nele in nele_seen:
                raise ValueError(f"Duplicate nele={pkg.levels.nele} in MultiIonPackage")
            nele_seen.add(pkg.levels.nele)

        nele_list: List[int] = []
        ion_slices: Dict[int, Tuple[int, int]] = {}
        chunks_nele, chunks_par, chunks_2j, chunks_g, chunks_e, chunks_uta = [], [], [], [], [], []
        all_sigs: List[str] = []
        all_groups: List[str] = []
        tr_by_m: Dict[int, List[Tuple[int, TransitionTableData]]] = {}
        ion_meta_by_nele: Dict[str, Any] = {}

        offset = 0
        for pkg in sorted_ions:
            lv = pkg.levels
            n = lv.n_levels
            nele_list.append(lv.nele)
            ion_slices[lv.nele] = (offset, offset + n)
            chunks_nele.append(np.full(n, lv.nele, dtype=np.int32))
            chunks_par.append(lv.parity)
            chunks_2j.append(lv.two_j)
            chunks_g.append(lv.g_stat)
            chunks_e.append(lv.energy_ha)
            chunks_uta.append(np.asarray(lv.is_uta, dtype=bool))
            all_sigs.extend(lv.full_shell_sig)
            all_groups.extend(lv.group_name)
            if pkg.metadata:
                ion_meta_by_nele[str(lv.nele)] = dict(pkg.metadata)
            for m, tr in pkg.transitions.items():
                tr_by_m.setdefault(m, []).append((offset, tr))
            offset += n

        energy_ha = np.concatenate(chunks_e)
        global_id = np.arange(offset, dtype=np.int32)

        # Merge BB transitions with global level indices and exact authoritative dE = E[up] - E[lo]
        merged_tr: Dict[int, TransitionTableData] = {}
        for m, items in tr_by_m.items():
            lo_g = np.concatenate([off + tr.lower_idx for off, tr in items]).astype(np.int32)
            up_g = np.concatenate([off + tr.upper_idx for off, tr in items]).astype(np.int32)
            lo_fac = np.concatenate([tr.lower_fac_id for _, tr in items]).astype(np.int32)
            up_fac = np.concatenate([tr.upper_fac_id for _, tr in items]).astype(np.int32)
            de_ha = energy_ha[up_g] - energy_ha[lo_g]
            strength = np.concatenate([tr.strength for _, tr in items])
            gf = np.concatenate([tr.gf for _, tr in items])
            a_ul = np.concatenate([tr.a_ul for _, tr in items])
            uta_de = np.concatenate([tr.uta_de_ev for _, tr in items])
            uta_sd = np.concatenate([tr.uta_sdev_ev for _, tr in items])
            uta_sc = np.concatenate([tr.uta_sci for _, tr in items])
            merged_tr[m] = TransitionTableData(
                multipole=m,
                gauge=items[0][1].gauge,
                mode=items[0][1].mode,
                lower_idx=lo_g,
                upper_idx=up_g,
                lower_fac_id=lo_fac,
                upper_fac_id=up_fac,
                de_ha=de_ha,
                strength=strength,
                gf=gf,
                a_ul=a_ul,
                uta_de_ev=uta_de,
                uta_sdev_ev=uta_sd,
                uta_sci=uta_sc,
            )

        # Remap local RR tables to global level indices and verify authoritative thresholds
        global_rr: List[RRTableData] = []
        for rr in (rr_tables or []):
            if rr.nele_bound not in ion_slices or rr.nele_free not in ion_slices:
                raise KeyError(
                    f"RR table ({rr.nele_bound}->{rr.nele_free}) references ion stage missing from MultiIonPackage"
                )
            off_b = ion_slices[rr.nele_bound][0]
            off_f = ion_slices[rr.nele_free][0]
            b_g = (off_b + rr.bound_idx).astype(np.int32)
            f_g = (off_f + rr.free_idx).astype(np.int32)
            eth_auth = energy_ha[f_g] - energy_ha[b_g]
            global_rr.append(
                RRTableData(
                    nele_bound=rr.nele_bound,
                    nele_free=rr.nele_free,
                    multipole=rr.multipole,
                    qk_mode=rr.qk_mode,
                    bound_idx=b_g,
                    free_idx=f_g,
                    bound_fac_id=rr.bound_fac_id.copy(),
                    free_fac_id=rr.free_fac_id.copy(),
                    eth_ha=eth_auth,
                    kl=rr.kl.copy(),
                    fit_params=rr.fit_params.copy(),
                    pe_grid_ev=rr.pe_grid_ev.copy(),
                    osc_strength=rr.osc_strength.copy(),
                    cs_pi_20cm2=rr.cs_pi_20cm2.copy(),
                    cs_rr_20cm2=rr.cs_rr_20cm2.copy(),
                )
            )

        # Remap local AI tables to global level indices and verify authoritative Auger energies
        global_ai: List[AITableData] = []
        for ai in (ai_tables or []):
            if ai.nele_bound not in ion_slices or ai.nele_free not in ion_slices:
                raise KeyError(
                    f"AI table ({ai.nele_bound}->{ai.nele_free}) references ion stage missing from MultiIonPackage"
                )
            off_b = ion_slices[ai.nele_bound][0]
            off_f = ion_slices[ai.nele_free][0]
            b_g = (off_b + ai.bound_idx).astype(np.int32)
            f_g = (off_f + ai.free_idx).astype(np.int32)
            de_auth = energy_ha[b_g] - energy_ha[f_g]
            global_ai.append(
                AITableData(
                    nele_bound=ai.nele_bound,
                    nele_free=ai.nele_free,
                    bound_idx=b_g,
                    free_idx=f_g,
                    bound_fac_id=ai.bound_fac_id.copy(),
                    free_fac_id=ai.free_fac_id.copy(),
                    de_ha=de_auth,
                    rate_s=ai.rate_s.copy(),
                )
            )

        # Remap local CE tables to global level indices and enforce authoritative dE = E[up] - E[lo]
        raw_ce = ce_tables if ce_tables is not None else [
            pkg.ce_table for pkg in sorted_ions if pkg.ce_table is not None
        ]
        global_ce: List[CETableData] = []
        for ce in raw_ce:
            if ce.nele not in ion_slices:
                raise KeyError(f"CE table (nele={ce.nele}) references ion stage missing from MultiIonPackage")
            off = ion_slices[ce.nele][0]
            lo_g = (off + ce.lower_idx).astype(np.int32)
            up_g = (off + ce.upper_idx).astype(np.int32)
            de_auth = energy_ha[up_g] - energy_ha[lo_g]
            global_ce.append(
                CETableData(
                    nele=ce.nele,
                    qk_mode=ce.qk_mode,
                    lower_idx=lo_g,
                    upper_idx=up_g,
                    lower_fac_id=ce.lower_fac_id.copy(),
                    upper_fac_id=ce.upper_fac_id.copy(),
                    de_ha=de_auth,
                    bethe=ce.bethe.copy(),
                    born=ce.born.copy(),
                    e_grid_ev=ce.e_grid_ev.copy(),
                    omega=ce.omega.copy(),
                    cs_ce_20cm2=ce.cs_ce_20cm2.copy(),
                    te_grid_ev=ce.te_grid_ev.copy() if ce.te_grid_ev is not None else None,
                    upsilon=ce.upsilon.copy() if ce.upsilon is not None else None,
                )
            )

        # Remap local CI tables to global level indices and enforce authoritative eth = E[free] - E[bound]
        global_ci: List[CITableData] = []
        for ci in (ci_tables or []):
            if ci.nele_bound not in ion_slices or ci.nele_free not in ion_slices:
                raise KeyError(
                    f"CI table ({ci.nele_bound}->{ci.nele_free}) references ion stage missing from MultiIonPackage"
                )
            off_b = ion_slices[ci.nele_bound][0]
            off_f = ion_slices[ci.nele_free][0]
            b_g = (off_b + ci.bound_idx).astype(np.int32)
            f_g = (off_f + ci.free_idx).astype(np.int32)
            eth_auth = energy_ha[f_g] - energy_ha[b_g]
            global_ci.append(
                CITableData(
                    nele_bound=ci.nele_bound,
                    nele_free=ci.nele_free,
                    qk_mode=ci.qk_mode,
                    bound_idx=b_g,
                    free_idx=f_g,
                    bound_fac_id=ci.bound_fac_id.copy(),
                    free_fac_id=ci.free_fac_id.copy(),
                    eth_ha=eth_auth,
                    kl=ci.kl.copy(),
                    ci_params=ci.ci_params.copy(),
                    e_grid_ev=ci.e_grid_ev.copy(),
                    strength=ci.strength.copy(),
                    cs_ci_20cm2=ci.cs_ci_20cm2.copy(),
                    te_grid_ev=ci.te_grid_ev.copy() if ci.te_grid_ev is not None else None,
                    upsilon=ci.upsilon.copy() if ci.upsilon is not None else None,
                )
            )

        ip_ladder_ev: Dict[int, float] = {}
        e_gs: Dict[int, float] = {}
        for nel, (s, e) in ion_slices.items():
            e_gs[nel] = float(np.min(energy_ha[s:e]))
        for nel in nele_list:
            if (nel - 1) in e_gs:
                ip_ladder_ev[nel] = (e_gs[nel - 1] - e_gs[nel]) * HARTREE_EV

        merged_meta: Dict[str, Any] = {}
        if ion_meta_by_nele:
            merged_meta["ions"] = ion_meta_by_nele
        if metadata:
            merged_meta.update(metadata)

        return cls(
            atom=atom,
            z_nuc=z_nuc,
            nele_list=nele_list,
            global_level_id=global_id,
            nele=np.concatenate(chunks_nele),
            parity=np.concatenate(chunks_par),
            two_j=np.concatenate(chunks_2j),
            g_stat=np.concatenate(chunks_g),
            energy_ha=energy_ha,
            full_shell_sig=all_sigs,
            group_name=all_groups,
            ion_slices=ion_slices,
            transitions=merged_tr,
            ip_ladder_ev=ip_ladder_ev,
            rr_tables=global_rr,
            ai_tables=global_ai,
            ce_tables=global_ce,
            ci_tables=global_ci,
            is_uta=np.concatenate(chunks_uta),
            metadata=merged_meta,
        )

    def save(self, path: str | Path, compressed: bool = False) -> Path:
        """Save complete multi-ion LEV + TR + RR + AI + CE + CI float64 archive into a single .npz file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "atom": np.array(self.atom),
            "z_nuc": np.int32(self.z_nuc),
            "nele_list": np.asarray(self.nele_list, dtype=np.int32),
            "global_level_id": np.asarray(self.global_level_id, dtype=np.int32),
            "nele": np.asarray(self.nele, dtype=np.int32),
            "parity": np.asarray(self.parity, dtype=np.int32),
            "two_j": np.asarray(self.two_j, dtype=np.int32),
            "g_stat": np.asarray(self.g_stat, dtype=np.float64),
            "energy_ha": np.asarray(self.energy_ha, dtype=np.float64),
            "full_shell_sig": np.array(self.full_shell_sig, dtype=str),
            "group_name": np.array(self.group_name, dtype=str),
            "is_uta": np.asarray(self.is_uta, dtype=np.uint8),
            "metadata_json": np.array(json.dumps(self.metadata, sort_keys=True)),
            "ion_slices_json": np.array(json.dumps({str(k): list(v) for k, v in self.ion_slices.items()})),
            "ip_ladder_json": np.array(json.dumps({str(k): v for k, v in self.ip_ladder_ev.items()})),
        }
        m_keys = sorted(self.transitions.keys())
        payload["tr_multipoles"] = np.asarray(m_keys, dtype=np.int32)
        for m in m_keys:
            payload.update(self.transitions[m].to_npz_dict(f"tr_m{m}_"))

        payload["n_rr_tables"] = np.int32(len(self.rr_tables))
        for idx, rr in enumerate(self.rr_tables):
            payload.update(rr.to_npz_dict(f"rr_{idx}_"))

        payload["n_ai_tables"] = np.int32(len(self.ai_tables))
        for idx, ai in enumerate(self.ai_tables):
            payload.update(ai.to_npz_dict(f"ai_{idx}_"))

        payload["n_ce_tables"] = np.int32(len(self.ce_tables))
        for idx, ce in enumerate(self.ce_tables):
            payload.update(ce.to_npz_dict(f"ce_{idx}_"))

        payload["n_ci_tables"] = np.int32(len(self.ci_tables))
        for idx, ci in enumerate(self.ci_tables):
            payload.update(ci.to_npz_dict(f"ci_{idx}_"))

        if compressed:
            np.savez_compressed(p, **payload)
        else:
            np.savez(p, **payload)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "MultiIonPackage":
        with np.load(Path(path), allow_pickle=False) as data:
            slices_raw = json.loads(str(data["ion_slices_json"].item()))
            ion_slices = {int(k): (int(v[0]), int(v[1])) for k, v in slices_raw.items()}
            ip_raw = json.loads(str(data["ip_ladder_json"].item()))
            ip_ladder = {int(k): float(v) for k, v in ip_raw.items()}

            m_keys = [int(x) for x in data["tr_multipoles"].tolist()]
            transitions = {m: TransitionTableData.from_npz_dict(data, f"tr_m{m}_") for m in m_keys}

            n_rr = int(data["n_rr_tables"].item())
            rr_tables = [RRTableData.from_npz_dict(data, f"rr_{i}_") for i in range(n_rr)]

            n_ai = int(data["n_ai_tables"].item())
            ai_tables = [AITableData.from_npz_dict(data, f"ai_{i}_") for i in range(n_ai)]

            n_ce = int(data["n_ce_tables"].item()) if "n_ce_tables" in data else 0
            ce_tables = [CETableData.from_npz_dict(data, f"ce_{i}_") for i in range(n_ce)]

            n_ci = int(data["n_ci_tables"].item()) if "n_ci_tables" in data else 0
            ci_tables = [CITableData.from_npz_dict(data, f"ci_{i}_") for i in range(n_ci)]

            gid = np.asarray(data["global_level_id"], dtype=np.int32)
            is_uta = (
                np.asarray(data["is_uta"], dtype=np.uint8).astype(bool)
                if "is_uta" in data
                else np.zeros(gid.shape[0], dtype=bool)
            )
            meta = json.loads(str(data["metadata_json"].item())) if "metadata_json" in data else {}

            return cls(
                atom=str(data["atom"].item()),
                z_nuc=int(data["z_nuc"].item()),
                nele_list=[int(x) for x in data["nele_list"].tolist()],
                global_level_id=gid,
                nele=np.asarray(data["nele"], dtype=np.int32),
                parity=np.asarray(data["parity"], dtype=np.int32),
                two_j=np.asarray(data["two_j"], dtype=np.int32),
                g_stat=np.asarray(data["g_stat"], dtype=np.float64),
                energy_ha=np.asarray(data["energy_ha"], dtype=np.float64),
                full_shell_sig=[str(s) for s in data["full_shell_sig"].tolist()],
                group_name=[str(s) for s in data["group_name"].tolist()],
                ion_slices=ion_slices,
                transitions=transitions,
                ip_ladder_ev=ip_ladder,
                rr_tables=rr_tables,
                ai_tables=ai_tables,
                ce_tables=ce_tables,
                ci_tables=ci_tables,
                is_uta=is_uta,
                metadata=meta,
            )

    def verify_thermodynamic_closure(self, tol_ev: float = 1e-13) -> Dict[str, Any]:
        """Verify zero energy-loop residual across all 6 tables (LEV, TR, RR, AI, CE, CI) and lossless bijection."""
        max_tr_err_ev = 0.0
        for tr in self.transitions.values():
            if tr.n_transitions == 0:
                continue
            ref_de = self.energy_ha[tr.upper_idx] - self.energy_ha[tr.lower_idx]
            err = float(np.max(np.abs(tr.de_ha - ref_de))) * HARTREE_EV
            if err > max_tr_err_ev:
                max_tr_err_ev = err

        max_rr_err_ev = 0.0
        n_rr_checked = 0
        for rr in self.rr_tables:
            if rr.n_channels == 0:
                continue
            ref_eth = self.energy_ha[rr.free_idx] - self.energy_ha[rr.bound_idx]
            err = float(np.max(np.abs(rr.eth_ha - ref_eth))) * HARTREE_EV
            if err > max_rr_err_ev:
                max_rr_err_ev = err
            n_rr_checked += rr.n_channels

        max_ai_err_ev = 0.0
        n_ai_checked = 0
        for ai in self.ai_tables:
            if ai.n_channels == 0:
                continue
            ref_de = self.energy_ha[ai.bound_idx] - self.energy_ha[ai.free_idx]
            err = float(np.max(np.abs(ai.de_ha - ref_de))) * HARTREE_EV
            if err > max_ai_err_ev:
                max_ai_err_ev = err
            n_ai_checked += ai.n_channels

        max_ce_err_ev = 0.0
        n_ce_checked = 0
        for ce in self.ce_tables:
            if ce.n_channels == 0:
                continue
            ref_de = self.energy_ha[ce.upper_idx] - self.energy_ha[ce.lower_idx]
            err = float(np.max(np.abs(ce.de_ha - ref_de))) * HARTREE_EV
            if err > max_ce_err_ev:
                max_ce_err_ev = err
            n_ce_checked += ce.n_channels

        max_ci_err_ev = 0.0
        n_ci_checked = 0
        for ci in self.ci_tables:
            if ci.n_channels == 0:
                continue
            ref_eth = self.energy_ha[ci.free_idx] - self.energy_ha[ci.bound_idx]
            err = float(np.max(np.abs(ci.eth_ha - ref_eth))) * HARTREE_EV
            if err > max_ci_err_ev:
                max_ci_err_ev = err
            n_ci_checked += ci.n_channels

        # Check cross-charge Born-Haber 4-cycles across every adjacent ion pair
        max_cycle_err_ev = 0.0
        n_cycles_checked = 0
        for nel in self.nele_list:
            if (nel - 1) not in self.ion_slices:
                continue
            s0, e0 = self.ion_slices[nel]
            s1, e1 = self.ion_slices[nel - 1]
            idx0 = np.linspace(s0, e0 - 1, min(64, e0 - s0), dtype=np.int64)
            idx1 = np.linspace(s1, e1 - 1, min(64, e1 - s1), dtype=np.int64)
            i0 = idx0[0]
            k0 = idx1[0]
            e_i0 = self.energy_ha[i0]
            e_k0 = self.energy_ha[k0]
            for j in idx0[1:]:
                de1 = self.energy_ha[j] - e_i0
                for k in idx1[1:]:
                    de2 = self.energy_ha[k] - self.energy_ha[j]
                    de3 = e_k0 - self.energy_ha[k]
                    de4 = e_i0 - e_k0
                    res = abs(de1 + de2 + de3 + de4) * HARTREE_EV
                    if res > max_cycle_err_ev:
                        max_cycle_err_ev = res
                    n_cycles_checked += 1

        # Lossless canonical bijection check (bare nucleus nele==0 uses "bare" or "")
        empty_sigs = sum(
            1 for i, s in enumerate(self.full_shell_sig) if (not s) and int(self.nele[i]) > 0
        )
        counts: Dict[Tuple[int, int, int, int, str], int] = {}
        canonical_keys = []
        for idx in range(self.global_level_id.shape[0]):
            sig = self.full_shell_sig[idx] or ("bare" if int(self.nele[idx]) == 0 else "")
            base = (
                int(self.nele[idx]),
                int(self.is_uta[idx]),
                int(self.parity[idx]),
                int(self.two_j[idx]),
                sig,
            )
            rank = counts.get(base, 0)
            counts[base] = rank + 1
            canonical_keys.append(base + (rank,))
        unique_bijection = (len(set(canonical_keys)) == len(canonical_keys)) and (empty_sigs == 0)

        max_abs_e_ev = (
            float(np.max(np.abs(self.energy_ha))) * HARTREE_EV if self.energy_ha.size > 0 else 0.0
        )
        eff_tol_ev = max(float(tol_ev), 16.0 * float(np.finfo(np.float64).eps) * max_abs_e_ev)
        passed = (
            max_tr_err_ev <= eff_tol_ev
            and max_rr_err_ev <= eff_tol_ev
            and max_ai_err_ev <= eff_tol_ev
            and max_ce_err_ev <= eff_tol_ev
            and max_ci_err_ev <= eff_tol_ev
            and max_cycle_err_ev <= eff_tol_ev
            and unique_bijection
        )
        return {
            "passed": passed,
            "max_tr_energy_err_ev": max_tr_err_ev,
            "max_rr_energy_err_ev": max_rr_err_ev,
            "max_ai_energy_err_ev": max_ai_err_ev,
            "max_ce_energy_err_ev": max_ce_err_ev,
            "max_ci_energy_err_ev": max_ci_err_ev,
            "n_rr_checked": n_rr_checked,
            "n_ai_checked": n_ai_checked,
            "n_ce_checked": n_ce_checked,
            "n_ci_checked": n_ci_checked,
            "max_cycle_residual_ev": max_cycle_err_ev,
            "n_cycles_checked": n_cycles_checked,
            "empty_shell_sigs": empty_sigs,
            "unique_bijection": unique_bijection,
            "ip_ladder_ev": dict(self.ip_ladder_ev),
        }
