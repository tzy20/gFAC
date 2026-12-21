"""gfac.session — Clean, Pythonic, zero-ASCII session API wrapping vendored libfac + GPU kernels."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from gfac._loader import load_fac_and_bridge
from gfac.collisions import compute_ce_gpu, compute_ci_gpu
from gfac.continuum import compute_ai_gpu, compute_rr_gpu
from gfac.radial_gpu import GpuRadialContext, is_radial_cuda_available
from gfac.schema import (
    AITableData,
    CETableData,
    CITableData,
    G_BABUSHKIN,
    IonPackage,
    LevelTable,
    M_NR,
    RRTableData,
    TransitionTableData,
)
from gfac.structure import solve_structure_gpu
from gfac.transitions import compute_transitions_gpu

# Complete periodic table Z=1..92
_ELEMENT_Z: Dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18,
    "K": 19, "Ca": 20, "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26,
    "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30, "Ga": 31, "Ge": 32, "As": 33, "Se": 34,
    "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41, "Mo": 42,
    "Tc": 43, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50,
    "Sb": 51, "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56, "La": 57, "Ce": 58,
    "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65, "Dy": 66,
    "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71, "Hf": 72, "Ta": 73, "W": 74,
    "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80, "Tl": 81, "Pb": 82,
    "Bi": 83, "Po": 84, "At": 85, "Rn": 86, "Fr": 87, "Ra": 88, "Ac": 89, "Th": 90,
    "Pa": 91, "U": 92,
}


class GFacSession:
    """High-level zero-ASCII GPU-accelerated relativistic atomic data session.

    Supports:
      - Detailed Level Accounting (DLA, `uta=False`)
      - Unresolved Transition Arrays (UTA, `set_uta(True)` or per-group `config(..., uta=True)`)
      - Hybrid DLA + UTA within the same ion & `LevelTable` (low-n DLA + high-n UTA)
      - Plasma screening / Ionization Potential Depression (`plasma_screen(...)`, Stewart-Pyatt & Debye-Huckel)
    """

    def __init__(
        self,
        atom: str,
        z_nuc: Optional[int] = None,
        device: str = "cuda",
        omp_threads: int = 8,
        gpu_radial: bool = True,
        gpu_continua: bool = True,
        uta: bool = False,
    ) -> None:
        self.fac, self.bridge = load_fac_and_bridge()
        self.atom = atom
        self.z_nuc = int(z_nuc if z_nuc is not None else _ELEMENT_Z[atom])
        self.device = device
        self.omp_threads = int(omp_threads)
        self.gpu_radial = bool(gpu_radial)
        self.gpu_continua = bool(gpu_continua)
        self._mixing_cache: Dict[int, Dict[str, object]] = {}
        self._radial_ctx: Optional[GpuRadialContext] = None
        self._uta_default: bool = False
        self._uta_mci: int = -1
        self._group_uta: Dict[str, bool] = {}
        self._plasma_screen_cfg: Dict[str, Any] = {"enabled": False}

        if self.omp_threads > 0:
            self.fac.InitializeMPI(self.omp_threads)
        self.fac.Reinit(0)
        self.fac.SetAtom(self.atom)
        # Restore deterministic defaults so repeated sessions never leak global state
        self.fac.SetUTA(0)
        self.fac.SetAngZCut(-1.0)
        self.fac.SetTransitionGauge(G_BABUSHKIN)
        self.fac.SetTransitionMode(M_NR)
        self.fac.SetTransitionCut(-1.0, -1.0)
        self.fac.PlasmaScreen(0.0, 0.0, 0.0, -1)
        if uta:
            self.set_uta(True)

    @property
    def plasma_screen_config(self) -> Dict[str, Any]:
        return dict(self._plasma_screen_cfg)

    def _invalidate_radial_ctx(self) -> None:
        if self._radial_ctx is not None:
            self._radial_ctx.invalidate()

    # --- Configuration, UTA & Plasma Screening ---

    def set_uta(self, uta: bool, mci: int = -1) -> None:
        """Set session-wide default UTA mode (`True` = relativistic configuration average, `False` = DLA)."""
        self._uta_default = bool(uta)
        self._uta_mci = int(mci)
        if mci >= 0:
            self.fac.SetUTA(int(self._uta_default), int(mci))
        else:
            self.fac.SetUTA(int(self._uta_default))

    def plasma_screen(
        self,
        zps: float,
        nps: Optional[float] = None,
        tps_ev: float = 0.0,
        model: int = 0,
        ups: float = -1.0,
        vxf: int = 1,
        *,
        ne_cm3: Optional[float] = None,
    ) -> None:
        """Configure plasma screening / Ionization Potential Depression (IPD) potential.

        Parameters
        ----------
        zps : float
            Effective background screening charge (e.g. ion charge state).
        nps : float, optional
            Free electron density in FAC's native Å^-3 = 10^24 cm^-3 units
            (matching `PlasmaScreen(zps, nps, tps, m, ups, vxf)` in `.inp` decks).
            Prefer passing `ne_cm3=...` in CGS cm^-3 to avoid unit ambiguity.
        tps_ev : float
            Plasma electron temperature in eV.
        model : int
            0 = Ion-sphere / Stewart-Pyatt (default; finite-T Stewart-Pyatt when `tps_ev > 0` and `ups > 0`),
            1 = Debye-Huckel / Yukawa, >= 3 = finite-box average-atom models, < 0 = disable.
        ups : float
            Effective perturber charge ratio Z* for Stewart-Pyatt / Debye models (-1 = default).
        vxf : int
            Exchange-correlation screening flag (default 1).
        ne_cm3 : float, optional
            Unambiguous free electron number density in CGS cm^-3 (converted via `nps = ne_cm3 * 1e-24`).
        """
        if ne_cm3 is not None and nps is not None:
            raise ValueError("Specify either `ne_cm3=` (in cm^-3) or `nps=` (in 10^24 cm^-3 = Å^-3), not both.")
        if ne_cm3 is not None:
            nps_ang3 = float(ne_cm3) * 1.0e-24
        elif nps is not None:
            nps_ang3 = float(nps)
            if nps_ang3 > 1.0e6:
                raise ValueError(
                    f"Raw FAC `nps={nps_ang3:g}` is in Å^-3 (= 10^24 cm^-3) and exceeds 10^30 cm^-3! "
                    f"Pass `ne_cm3={nps_ang3:g}` if specifying density in cm^-3."
                )
        else:
            raise ValueError("Provide free electron density via `ne_cm3=` (cm^-3) or `nps=` (10^24 cm^-3).")

        self.fac.PlasmaScreen(
            float(zps),
            nps_ang3,
            float(tps_ev),
            int(model),
            float(ups),
            int(vxf),
        )
        enabled = bool(int(model) >= 0 and nps_ang3 > 0.0)
        self._plasma_screen_cfg = {
            "enabled": enabled,
            "zps": float(zps),
            "nps_ang3": nps_ang3,
            "ne_cm3": nps_ang3 * 1.0e24,
            "tps_ev": float(tps_ev),
            "model": int(model),
            "ups": float(ups),
            "vxf": int(vxf),
        }
        self._invalidate_radial_ctx()

    def disable_plasma_screen(self) -> None:
        """Disable plasma screening potential."""
        self.plasma_screen(0.0, 0.0, 0.0, model=-1)

    def closed(self, *shells: str) -> None:
        self.fac.Closed()
        if shells:
            self.fac.Closed(*shells)

    def config(
        self,
        group_name: str,
        *specs: str,
        uta: Optional[bool] = None,
        uta_mci: int = -1,
    ) -> None:
        """Define a configuration group.

        Pass `uta=True` or `uta=False` to override the session default for this specific group,
        enabling hybrid DLA (low-n) + UTA (high-n) calculations within a single ion.
        """
        use_uta = self._uta_default if uta is None else bool(uta)
        if use_uta != self._uta_default:
            if uta_mci >= 0:
                self.fac.SetUTA(int(use_uta), int(uta_mci))
            else:
                self.fac.SetUTA(int(use_uta))
        try:
            if not specs:
                self.fac.Config(group_name, "")
            else:
                self.fac.Config(group_name, *specs)
        finally:
            if use_uta != self._uta_default:
                if self._uta_mci >= 0:
                    self.fac.SetUTA(int(self._uta_default), int(self._uta_mci))
                else:
                    self.fac.SetUTA(int(self._uta_default))
        self._group_uta[group_name] = use_uta

    def config_energy(self, mode: int, *extra: Any) -> None:
        self.fac.ConfigEnergy(int(mode), *extra)

    def optimize_radial(
        self,
        groups: Optional[Sequence[str]] = None,
        weights: Optional[Sequence[float]] = None,
        *,
        config_energy: bool = False,
    ) -> None:
        if config_energy:
            self.fac.ConfigEnergy(0)
        if groups is None:
            self.fac.OptimizeRadial()
        elif weights is not None:
            self.fac.OptimizeRadial(list(groups), list(weights))
        else:
            self.fac.OptimizeRadial(list(groups))
        if config_energy:
            self.fac.ConfigEnergy(1)
        self._invalidate_radial_ctx()

    def set_option(self, key: str, value: Any) -> None:
        self.fac.SetOption(str(key), value)
        self._invalidate_radial_ctx()

    def set_orb_nmax(self, kmin: int, kmax: int = -1, nmax: int = 0) -> None:
        self.fac.SetOrbNMax(int(kmin), int(kmax), int(nmax))

    # --- Continuum & Collisional Grid / Approximation Helpers ---

    def set_pe_grid(self, *args: Any) -> None:
        self.fac.SetPEGrid(*args)

    def set_usr_pe_grid(self, *args: Any) -> None:
        self.fac.SetUsrPEGrid(*args)

    def set_rr_te_grid(self, *args: Any) -> None:
        self.fac.SetRRTEGrid(*args)

    def set_ce_grid(self, *args: Any) -> None:
        self.fac.SetCEGrid(*args)

    def set_usr_ce_grid(self, *args: Any) -> None:
        self.fac.SetUsrCEGrid(*args)

    def set_te_grid(self, *args: Any) -> None:
        self.fac.SetTEGrid(*args)

    def set_ce_pw_options(self, *args: Any) -> None:
        self.fac.SetCEPWOptions(*args)

    def set_ce_born(self, eb: float, x: float = -0.5) -> None:
        self.fac.SetCEBorn(float(eb), float(x))

    def set_ci_qk_mode(self, mode: int | str) -> None:
        self.fac.SetCIQkMode(mode)

    def set_ci_e_grid(self, *args: Any) -> None:
        self.fac.SetCIEGrid(*args)

    def set_cie_grid(self, *args: Any) -> None:
        self.fac.SetCIEGrid(*args)

    def set_usr_ci_e_grid(self, *args: Any) -> None:
        self.fac.SetUsrCIEGrid(*args)

    def set_usr_cie_grid(self, *args: Any) -> None:
        self.fac.SetUsrCIEGrid(*args)

    def set_transition_options(self, *args: Any) -> None:
        self.fac.SetTransitionOptions(*args)

    def _get_radial_ctx(self, use_gpu_radial: bool) -> Optional[GpuRadialContext]:
        if not use_gpu_radial or not is_radial_cuda_available(self.device):
            return None
        if self._radial_ctx is None:
            self._radial_ctx = GpuRadialContext(self.bridge, device=self.device)
        return self._radial_ctx

    def set_transition_gauge(self, gauge: int) -> None:
        self.fac.SetTransitionGauge(int(gauge))

    def set_transition_mode(self, mode: int) -> None:
        self.fac.SetTransitionMode(int(mode))

    def set_transition_cut(self, cut0: float, cut: float = -1.0) -> None:
        self.fac.SetTransitionCut(float(cut0), float(cut))

    def set_angz_cut(self, cut: float) -> None:
        self.fac.SetAngZCut(float(cut))

    def set_mix_cut(self, cut: float, cut2: float = -1.0) -> None:
        if cut2 >= 0.0:
            self.fac.SetMixCut(float(cut), float(cut2))
        else:
            self.fac.SetMixCut(float(cut))

    # --- GPU-native Structure & 6-Table Solvers ---

    def solve_structure(
        self, group_names: Sequence[str]
    ) -> Tuple[LevelTable, Dict[int, Dict[str, object]], Dict[str, float]]:
        levels, mixing_blocks, timings = solve_structure_gpu(
            atom=self.atom,
            z_nuc=self.z_nuc,
            group_names=group_names,
            device=self.device,
        )
        self._mixing_cache.update(mixing_blocks)
        return levels, mixing_blocks, timings

    def compute_transitions(
        self,
        levels: LevelTable,
        mixing_blocks: Optional[Dict[int, Dict[str, object]]] = None,
        low_groups: Optional[Sequence[str]] = None,
        up_groups: Optional[Sequence[str]] = None,
        multipole: int = -1,
        gauge: int = -1,
        branching_cut: Optional[float] = None,
    ) -> Tuple[TransitionTableData, Dict[str, float]]:
        if mixing_blocks is not None and not isinstance(mixing_blocks, dict):
            raise TypeError("`mixing_blocks` must be a dict or None; pass group filters as `low_groups=` / `up_groups=`.")
        mblocks = mixing_blocks if mixing_blocks is not None else self._mixing_cache
        return compute_transitions_gpu(
            levels=levels,
            mixing_blocks=mblocks,
            low_groups=low_groups,
            up_groups=up_groups,
            multipole=multipole,
            gauge=gauge,
            branching_cut=branching_cut,
            device=self.device,
        )

    def compute_rr(
        self,
        bound_levels: LevelTable,
        free_levels: LevelTable,
        mixing_blocks: Optional[Dict[int, Dict[str, object]]] = None,
        bound_groups: Optional[Sequence[str]] = None,
        free_groups: Optional[Sequence[str]] = None,
        multipole: int = -1,
        gpu_radial: Optional[bool] = None,
        gpu_continua: Optional[bool] = None,
        _referee_hook=None,
    ) -> Tuple[RRTableData, Dict[str, float]]:
        if mixing_blocks is not None and not isinstance(mixing_blocks, dict):
            raise TypeError("`mixing_blocks` must be a dict or None; pass group filters as `low_groups=` / `up_groups=`.")
        mblocks = mixing_blocks if mixing_blocks is not None else self._mixing_cache
        use_rad = self.gpu_radial if gpu_radial is None else bool(gpu_radial)
        use_cont = self.gpu_continua if gpu_continua is None else bool(gpu_continua)
        return compute_rr_gpu(
            bound_levels=bound_levels,
            free_levels=free_levels,
            mixing_blocks=mblocks,
            bound_groups=bound_groups,
            free_groups=free_groups,
            multipole=multipole,
            device=self.device,
            gpu_radial=use_rad,
            gpu_continua=use_cont,
            radial_ctx=self._get_radial_ctx(use_rad),
            _referee_hook=_referee_hook,
        )

    def compute_ai(
        self,
        bound_levels: LevelTable,
        free_levels: LevelTable,
        mixing_blocks: Optional[Dict[int, Dict[str, object]]] = None,
        bound_groups: Optional[Sequence[str]] = None,
        free_groups: Optional[Sequence[str]] = None,
        ai_cut: float = 0.0,
        gpu_radial: Optional[bool] = None,
        gpu_continua: Optional[bool] = None,
        _referee_hook=None,
    ) -> Tuple[AITableData, Dict[str, float]]:
        if mixing_blocks is not None and not isinstance(mixing_blocks, dict):
            raise TypeError("`mixing_blocks` must be a dict or None; pass group filters as `low_groups=` / `up_groups=`.")
        mblocks = mixing_blocks if mixing_blocks is not None else self._mixing_cache
        use_rad = self.gpu_radial if gpu_radial is None else bool(gpu_radial)
        use_cont = self.gpu_continua if gpu_continua is None else bool(gpu_continua)
        return compute_ai_gpu(
            bound_levels=bound_levels,
            free_levels=free_levels,
            mixing_blocks=mblocks,
            bound_groups=bound_groups,
            free_groups=free_groups,
            ai_cut=ai_cut,
            device=self.device,
            gpu_radial=use_rad,
            gpu_continua=use_cont,
            radial_ctx=self._get_radial_ctx(use_rad),
            _referee_hook=_referee_hook,
        )

    def compute_ce(
        self,
        levels: LevelTable,
        mixing_blocks: Optional[Dict[int, Dict[str, object]]] = None,
        low_groups: Optional[Sequence[str]] = None,
        up_groups: Optional[Sequence[str]] = None,
        te_grid_ev: Optional[Sequence[float]] = None,
        gpu_radial: Optional[bool] = None,
        gpu_continua: Optional[bool] = None,
        _referee_hook=None,
    ) -> Tuple[CETableData, Dict[str, float]]:
        if mixing_blocks is not None and not isinstance(mixing_blocks, dict):
            raise TypeError("`mixing_blocks` must be a dict or None; pass group filters as `low_groups=` / `up_groups=`.")
        mblocks = mixing_blocks if mixing_blocks is not None else self._mixing_cache
        use_rad = self.gpu_radial if gpu_radial is None else bool(gpu_radial)
        use_cont = self.gpu_continua if gpu_continua is None else bool(gpu_continua)
        return compute_ce_gpu(
            levels=levels,
            mixing_blocks=mblocks,
            low_groups=low_groups,
            up_groups=up_groups,
            te_grid_ev=te_grid_ev,
            device=self.device,
            gpu_radial=use_rad,
            gpu_continua=use_cont,
            radial_ctx=self._get_radial_ctx(use_rad),
            _referee_hook=_referee_hook,
        )

    def compute_ci(
        self,
        bound_levels: LevelTable,
        free_levels: LevelTable,
        mixing_blocks: Optional[Dict[int, Dict[str, object]]] = None,
        bound_groups: Optional[Sequence[str]] = None,
        free_groups: Optional[Sequence[str]] = None,
        te_grid_ev: Optional[Sequence[float]] = None,
        gpu_radial: Optional[bool] = None,
        gpu_continua: Optional[bool] = None,
        _referee_hook=None,
    ) -> Tuple[CITableData, Dict[str, float]]:
        if mixing_blocks is not None and not isinstance(mixing_blocks, dict):
            raise TypeError("`mixing_blocks` must be a dict or None; pass group filters as `low_groups=` / `up_groups=`.")
        mblocks = mixing_blocks if mixing_blocks is not None else self._mixing_cache
        use_rad = self.gpu_radial if gpu_radial is None else bool(gpu_radial)
        use_cont = self.gpu_continua if gpu_continua is None else bool(gpu_continua)
        return compute_ci_gpu(
            bound_levels=bound_levels,
            free_levels=free_levels,
            mixing_blocks=mblocks,
            bound_groups=bound_groups,
            free_groups=free_groups,
            te_grid_ev=te_grid_ev,
            device=self.device,
            gpu_radial=use_rad,
            gpu_continua=use_cont,
            radial_ctx=self._get_radial_ctx(use_rad),
            _referee_hook=_referee_hook,
        )

    def build_ion_package(
        self,
        levels: LevelTable,
        transitions: Optional[Dict[int, TransitionTableData]] = None,
        ce_table: Optional[CETableData] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> IonPackage:
        """Package a solved `LevelTable` (plus optional `transitions` / `ce_table`) with session metadata."""
        meta: Dict[str, Any] = {
            "engine": "gfac",
            "device": self.device,
            "omp_threads": self.omp_threads,
            "uta_default": bool(self._uta_default),
            "group_uta": dict(self._group_uta),
            "plasma_screen": self.plasma_screen_config,
        }
        if extra_metadata:
            meta.update(extra_metadata)
        return IonPackage(
            levels=levels,
            transitions=dict(transitions) if transitions is not None else {},
            ce_table=ce_table,
            metadata=meta,
        )

    def solve_ion(
        self,
        group_names: Sequence[str],
        tr_pairs: Optional[Sequence[Tuple[Sequence[str], Sequence[str], int]]] = None,
        branching_cut: Optional[float] = None,
    ) -> Tuple[IonPackage, Dict[str, object]]:
        """Run full structure + radiative transitions for one ion stage, returning IonPackage."""
        levels, mblocks, t_struct = self.solve_structure(group_names)
        transitions: Dict[int, TransitionTableData] = {}
        t_tr: Dict[str, Dict[str, float]] = {}

        if tr_pairs is None:
            tr_pairs = [(list(group_names), list(group_names), -1)]

        for low_g, up_g, m in tr_pairs:
            tr, tt = self.compute_transitions(
                levels=levels,
                mixing_blocks=mblocks,
                low_groups=low_g,
                up_groups=up_g,
                multipole=m,
                branching_cut=branching_cut,
            )
            transitions[int(m)] = tr
            t_tr[f"m{m}"] = tt

        pkg = IonPackage(
            levels=levels,
            transitions=transitions,
            metadata={
                "engine": "gfac",
                "device": self.device,
                "omp_threads": self.omp_threads,
                "groups": list(group_names),
                "group_uta": {g: bool(self._group_uta.get(g, self._uta_default)) for g in group_names},
                "plasma_screen": self.plasma_screen_config,
                "timings_structure": t_struct,
                "timings_transitions": t_tr,
            },
        )
        return pkg, {"structure": t_struct, "transitions": t_tr}


# Backwards-compatible alias
Fac2Session = GFacSession
