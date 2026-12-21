"""fac2.collisions — Algebraically exact O(N^3) GPU factored CE and CI tables.

Completes all 6 core FAC atomic tables (LEV, TR, RR, AI, CE, CI) in float64 memory:
  1. Collisional Excitation (CE / CollisionStrength):
     - Active symmetry-block & nonzero-basis-row compaction per TE_MIN_MAX sub-band
     - Lock-free OpenMP precomputation of GeneralizedMoments, CERadialPk, CERadialQkTable
     - O(N^3) GPU GEMM: B = C_1^T @ Z @ C_2, followed by GPU qkc contraction,
       exact piecewise-linear UVIP3P(np=1) interpolation (log_te / te), and Bethe/Born limits
     - Optional direct GPU Maxwellian folding into Upsilon_CE(Te)
  2. Collisional Ionization (CI / IonizeStrength):
     - Active symmetry-block & nonzero-basis-row compaction per TE_MIN_MAX sub-band
     - OpenMP precomputation of AngularZFreeBoundStates & RRRadialQkTable(..., -1)
     - O(N^3) GPU GEMM: A = C_f^T @ Z @ C_b -> GPU tq, cmax, dominant kb0/n/l
     - OpenMP-parallel stack-local C BED + SVDFit finalizer (bypassing upstream FAC's
       single-threaded `#pragma op parallel` typo at ionization.c:1894)
     - Optional direct GPU Maxwellian folding into un-attenuated Upsilon_CI(Te)
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from gfac._loader import load_fac_and_bridge
from gfac.continuum import (
    _build_subbands,
    _collect_uta_directed_pairs,
    _contract_3d_gpu,
    _minmax_positive_diff,
    _partition_levels_by_iham,
    _select_active_compact_pairs,
    _subband_stats,
)
from gfac.maxwell import fold_ce_maxwell_torch, fold_ci_maxwell_torch
from gfac.radial_gpu import GpuRadialContext, _bytes_to_gpu, is_radial_cuda_available
from gfac.schema import (
    AREA_AU20,
    FINE_STRUCTURE_CONST2,
    HARTREE_EV,
    CETableData,
    CITableData,
    LevelTable,
)

# Exact FAC constants (excitation.c:126, consts.h)
_CE_MINTE_HA: float = 3.6765e-8
_EPS30: float = 1e-30
_PI: float = 3.14159265359

# Exact Golden & Sampson / Moores Coulomb-Born CI parameters from faclib/ionization.c:40-73 (1s .. 6h)
_CBO_PARAMS_NP = np.array(
    [
        # 1s
        [1.130, 4.41, -2.00, 3.80],
        # 2s, 2p
        [0.823, 3.69, 0.62, 1.79],
        [0.530, 5.07, 1.20, 2.50],
        # 3s, 3p, 3d
        [0.652, 3.83, 0.64, 2.10],
        [0.551, 4.38, 1.83, 1.90],
        [0.280, 5.70, 2.21, 2.65],
        # 4s, 4p, 4d, 4f
        [0.549, 3.93, 0.75, 2.51],
        [0.512, 4.29, 1.86, 1.68],
        [0.373, 4.87, 2.85, 1.90],
        [0.151, 5.94, 3.12, 2.38],
        # 5s, 5p, 5d, 5f, 5g
        [0.495, 4.02, 1.20, 2.31],
        [0.475, 4.48, 0.96, 2.80],
        [0.390, 4.80, 2.69, 1.75],
        [0.240, 5.46, 2.87, 2.62],
        [0.084, 6.11, 3.57, 2.37],
        # 6s, 6p, 6d, 6f, 6g, 6h
        [0.475, 4.28, 1.05, 2.49],
        [0.450, 4.59, 0.75, 3.27],
        [0.390, 5.02, 1.66, 2.67],
        [0.285, 5.28, 3.02, 2.22],
        [0.145, 5.91, 2.84, 3.12],
        [0.047, 6.21, 3.90, 2.34],
    ],
    dtype=np.float64,
)


def _uvip3p_np1_1to4(
    x: torch.Tensor,           # (C,) float64 query coordinates
    xgrid: Sequence[float],    # length n_te in {1, 2, 3, 4}, strictly ascending
    Y_grid: torch.Tensor,      # (C, n_te, E) float64 values on xgrid
) -> torch.Tensor:
    """Exact PyTorch float64 implementation of FAC UVIP3P(np=1, n_te, xgrid, y, 1, &x, &out).

    Matches fac/toms/uvip3p.f lines 80, 158-172, 194-208, 267-279 for all n_te in {1, 2, 3, 4}:
      - n_te == 1: constant Y_grid[:, 0, :]
      - n_te >= 2: pure piecewise-linear interpolation on interior intervals [xgrid[k], xgrid[k+1]]
        and unclamped linear extrapolation from [xgrid[0], xgrid[1]] (x <= xgrid[0]) and
        [xgrid[-2], xgrid[-1]] (x >= xgrid[-1]).
    """
    n_te = len(xgrid)
    if n_te == 1:
        return Y_grid[:, 0, :]
    if n_te < 1:
        raise ValueError(f"Expected n_te >= 1, got {n_te}")

    xg = torch.as_tensor(xgrid, dtype=torch.float64, device=x.device)
    # Clamp interval index into [0, n_te - 2] so left/right out-of-range queries
    # automatically perform exact linear extrapolation on the boundary segment.
    idx = (torch.searchsorted(xg, x, right=True) - 1).clamp(min=0, max=n_te - 2)
    x0 = xg[idx]
    x1 = xg[idx + 1]
    t = (x - x0) / (x1 - x0)  # (C,)

    E = Y_grid.shape[2]
    idx_exp = idx.view(-1, 1, 1).expand(-1, 1, E)
    y0 = torch.gather(Y_grid, 1, idx_exp).squeeze(1)
    y1 = torch.gather(Y_grid, 1, idx_exp + 1).squeeze(1)
    return y0 + t.unsqueeze(1) * (y1 - y0)


def _ce_unordered_pair_stats(
    e_all: np.ndarray,
    low_mask: np.ndarray,
    up_mask: np.ndarray,
    e0: Optional[float] = None,
    e1: Optional[float] = None,
) -> Tuple[float, float, int]:
    """Exact O(N log N) (emin, emax, count) over unordered pairs matching FAC OverlapLowUp.

    Every unordered pair {a, b} with ((a in low & b in up) | (a in up & b in low)) and E(a) != E(b)
    has bucket energy e_b = max(|E(b) - E(a)|, _CE_MINTE_HA).
    When (e0, e1) are None, returns global (emin, emax, count) over all positive-dE pairs.
    When (e0, e1) are given, restricts to e0 <= e_b < e1.
    """
    c_mask = low_mask & up_mask
    l_only = low_mask & (~up_mask)
    u_only = up_mask & (~low_mask)

    e_c = np.sort(e_all[c_mask])
    e_l = np.sort(e_all[l_only])
    e_u = np.sort(e_all[u_only])

    def _pair_directed(a_s: np.ndarray, b_s: np.ndarray) -> Tuple[float, float, int]:
        """Ordered pairs (i in a_s, j in b_s) with b_s[j] > a_s[i]."""
        if a_s.size == 0 or b_s.size == 0:
            return float("inf"), 0.0, 0
        if e0 is None:
            cnts = np.searchsorted(a_s, b_s, side="left")
            total = int(np.sum(cnts))
            if total == 0:
                return float("inf"), 0.0, 0
            valid = cnts > 0
            d_min = float(np.min(np.maximum(b_s[valid] - a_s[cnts[valid] - 1], _CE_MINTE_HA)))
            d_max = float(max(b_s[-1] - a_s[0], _CE_MINTE_HA))
            return d_min, d_max, total
        assert e1 is not None
        # Need b - a > 0 and e0 <= max(b - a, _CE_MINTE_HA) < e1
        # Since e0 <= e1:
        #   - Upper bound on (b - a): strict (b - a) < e1  => a > b - e1
        #   - Lower bound on (b - a):
        #       if e0 <= _CE_MINTE_HA: any b - a > 0 satisfies max(b - a, _CE_MINTE_HA) >= e0
        #       else: need b - a >= e0 => a <= b - e0
        #   - Also if _CE_MINTE_HA >= e1, no pair can have max(b - a, _CE_MINTE_HA) < e1.
        if _CE_MINTE_HA >= e1:
            return float("inf"), 0.0, 0
        idx_left = np.searchsorted(a_s, b_s - e1, side="right")
        if e0 <= _CE_MINTE_HA:
            idx_right = np.searchsorted(a_s, b_s, side="left")
        else:
            idx_right = np.searchsorted(a_s, b_s - e0, side="right")
        cnt = idx_right - idx_left
        total = int(np.sum(np.maximum(cnt, 0)))
        if total == 0:
            return float("inf"), 0.0, 0
        valid = cnt > 0
        d_min = float(np.min(np.maximum(b_s[valid] - a_s[idx_right[valid] - 1], _CE_MINTE_HA)))
        d_max = float(np.max(np.maximum(b_s[valid] - a_s[idx_left[valid]], _CE_MINTE_HA)))
        return d_min, d_max, total

    # Disjoint partition of all unordered pairs oriented strictly E_hi > E_lo:
    # (L', U'), (U', L'), (L', C), (C, L'), (U', C), (C, U'), and (C, C).
    pieces = [
        _pair_directed(e_l, e_u),
        _pair_directed(e_u, e_l),
        _pair_directed(e_l, e_c),
        _pair_directed(e_c, e_l),
        _pair_directed(e_u, e_c),
        _pair_directed(e_c, e_u),
        _pair_directed(e_c, e_c),
    ]
    total = sum(p[2] for p in pieces)
    if total == 0:
        return 0.0, 0.0, 0
    emin = min(p[0] for p in pieces if p[2] > 0)
    emax = max(p[1] for p in pieces if p[2] > 0)
    return emin, emax, total


def _collect_ce_uta_unordered_pairs(
    levels: LevelTable,
    low_mask: np.ndarray,
    up_mask: np.ndarray,
    e0: float,
    e1: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Collect unordered {lo, up} pairs oriented E_up > E_lo where (is_uta[lo] | is_uta[up]) and e0 <= max(dE, _CE_MINTE_HA) < e1."""
    if _CE_MINTE_HA >= e1:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    e0_eff = 1e-300 if e0 <= _CE_MINTE_HA else e0
    c_mask = low_mask & up_mask
    l_only = low_mask & (~up_mask)
    u_only = up_mask & (~low_mask)

    pieces_lo: List[np.ndarray] = []
    pieces_up: List[np.ndarray] = []
    for a_m, b_m in (
        (l_only, u_only),
        (u_only, l_only),
        (l_only, c_mask),
        (c_mask, l_only),
        (u_only, c_mask),
        (c_mask, u_only),
        (c_mask, c_mask),
    ):
        lo_p, up_p = _collect_uta_directed_pairs(levels, a_m, levels, b_m, e0_eff, e1)
        if lo_p.size > 0:
            pieces_lo.append(lo_p)
            pieces_up.append(up_p)
    if not pieces_lo:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return np.concatenate(pieces_lo), np.concatenate(pieces_up)


def _build_ce_ih_pre_cache(
    active_by_ih: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    mixing_blocks: Dict[int, Dict[str, object]],
    fac_to_local: Optional[Dict[int, int]],
    dev: torch.device,
) -> Dict[
    int,
    Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
        float,
        np.ndarray,
        torch.Tensor,
        Optional[np.ndarray],
    ],
]:
    """Precompute static per-symmetry-block CPU metadata and column-sliced GPU mixing matrices once."""
    cache: Dict[
        int,
        Tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
            float,
            np.ndarray,
            torch.Tensor,
            Optional[np.ndarray],
        ],
    ] = {}
    for ih in sorted(active_by_ih.keys()):
        cols_np, is_l_np, is_u_np = active_by_ih[ih]
        blk = mixing_blocks[ih]
        e_full_np = blk["energy_ha"].detach().cpu().numpy()  # type: ignore[union-attr]
        e_np = np.asarray(e_full_np[cols_np], dtype=np.float64)
        cols_t = torch.as_tensor(cols_np, dtype=torch.long, device=dev)
        C_act_gpu = blk["C"][:, cols_t].contiguous()  # type: ignore[index]
        C_nz_np = (C_act_gpu.abs() > 0.0).detach().cpu().numpy()
        loc_np: Optional[np.ndarray] = None
        if fac_to_local is not None:
            fids = blk["fac_ids"]  # type: ignore[assignment]
            loc_np = np.array([fac_to_local[int(fids[c])] for c in cols_np], dtype=np.int32)  # type: ignore[index]
        cache[ih] = (
            cols_np,
            e_np,
            is_l_np,
            is_u_np,
            float(e_np.min()),
            float(e_np.max()),
            C_nz_np,
            C_act_gpu,
            loc_np,
        )
    return cache


def _select_active_ce_compact_pairs(
    active_by_ih: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    mixing_blocks: Dict[int, Dict[str, object]],
    e0: float,
    e1: float,
    dev: torch.device,
    _pre_cache: Optional[Dict[int, Tuple[object, ...]]] = None,
) -> Tuple[
    List[Tuple[int, int, bytes, bytes]],
    Dict[Tuple[int, int], Tuple[object, ...]],
]:
    """Select active (ih1, ih2) symmetry blocks and nonzero basis rows for a CE sub-band.

    Runs pair/row mask filtering purely in CPU NumPy using static per-ih precomputed arrays
    (zero GPU kernel launches and zero `.item()`/`.cpu()` synchronization stalls).
    """
    c_tasks: List[Tuple[int, int, bytes, bytes]] = []
    meta_map: Dict[Tuple[int, int], Tuple[object, ...]] = {}

    cache = (
        _pre_cache
        if _pre_cache is not None
        else _build_ce_ih_pre_cache(active_by_ih, mixing_blocks, None, dev)
    )
    ih_list = sorted(cache.keys())

    for ih1 in ih_list:
        cols1_np, e1_np, is_l1, is_u1, e1_min, e1_max, C1_nz_np, C1_act_gpu, loc1_np = cache[ih1]  # type: ignore[misc]

        for ih2 in ih_list:
            cols2_np, e2_np, is_l2, is_u2, e2_min, e2_max, C2_nz_np, C2_act_gpu, loc2_np = cache[ih2]  # type: ignore[misc]

            # Fast O(1) bounding-box rejection
            if e2_max <= e1_min:
                continue
            max_diff = max(e2_max - e1_min, _CE_MINTE_HA)
            if max_diff < e0:
                continue
            min_diff = max(e2_min - e1_max, _CE_MINTE_HA) if e2_min > e1_max else _CE_MINTE_HA
            if min_diff >= e1:
                continue

            de_full_np = e2_np[None, :] - e1_np[:, None]  # (nl1, nl2)
            valid_dir = (de_full_np > 0.0) & (
                (is_l1[:, None] & is_u2[None, :])
                | (is_u1[:, None] & is_l2[None, :])
            )
            if not np.any(valid_dir):
                continue

            e_bucket = np.maximum(de_full_np, _CE_MINTE_HA)
            in_band_full = valid_dir & (e_bucket >= e0) & (e_bucket < e1)
            if not np.any(in_band_full):
                continue

            l_act_idx = np.flatnonzero(in_band_full.any(axis=1))
            u_act_idx = np.flatnonzero(in_band_full.any(axis=0))
            r1_rows_np = np.flatnonzero(C1_nz_np[:, l_act_idx].any(axis=1)).astype(np.int32)
            r2_rows_np = np.flatnonzero(C2_nz_np[:, u_act_idx].any(axis=1)).astype(np.int32)
            if r1_rows_np.size == 0 or r2_rows_np.size == 0:
                continue

            in_band_act_np = in_band_full[np.ix_(l_act_idx, u_act_idx)]
            li_np, ui_np = np.nonzero(in_band_act_np)
            if li_np.size == 0:
                continue

            cols1_act_np = cols1_np[l_act_idx]
            cols2_act_np = cols2_np[u_act_idx]
            te_raw_np = np.asarray(de_full_np[l_act_idx[li_np], u_act_idx[ui_np]], dtype=np.float64)
            lo_chan_np = loc1_np[l_act_idx[li_np]] if loc1_np is not None else None
            up_chan_np = loc2_np[u_act_idx[ui_np]] if loc2_np is not None else None

            c_tasks.append((ih1, ih2, r1_rows_np.tobytes(), r2_rows_np.tobytes()))
            meta_map[(ih1, ih2)] = (
                cols1_act_np,
                cols2_act_np,
                C1_act_gpu,
                C2_act_gpu,
                r1_rows_np,
                l_act_idx,
                r2_rows_np,
                u_act_idx,
                li_np,
                ui_np,
                te_raw_np,
                lo_chan_np,
                up_chan_np,
            )

    return c_tasks, meta_map


def compute_ce_gpu(
    levels: LevelTable,
    mixing_blocks: Dict[int, Dict[str, object]],
    low_groups: Optional[Sequence[str]] = None,
    up_groups: Optional[Sequence[str]] = None,
    te_grid_ev: Optional[Sequence[float]] = None,
    device: str = "cuda",
    gpu_radial: bool = True,
    gpu_continua: bool = True,
    radial_ctx: Optional[GpuRadialContext] = None,
    _referee_hook=None,
) -> Tuple[CETableData, Dict[str, float]]:
    """Compute electron-impact collisional excitation (CE) collision strengths on GPU.

    Parameters
    ----------
    levels : LevelTable
        Ion level table from `solve_structure_gpu`.
    mixing_blocks : dict
        Mixing matrices C_iham on `device` from `solve_structure_gpu`.
    low_groups, up_groups : sequence of str or None
        Config group names for lower/upper levels. None selects all groups in `levels`.
    te_grid_ev : sequence of float or None
        Optional electron temperature grid (eV) for immediate GPU Maxwellian folding
        into `CETableData.upsilon`.
    device : str
        "cuda" or "cpu".
    gpu_radial : bool
        Use Stage-4 IEEE-754 float64 CUDA kernels for DW Slater / Pk / QkTable when on CUDA.
    gpu_continua : bool
        Solve continuum Dirac orbitals on GPU (True = Tier-2 100% GPU; False = Tier-1 LSODE upload).
    radial_ctx : GpuRadialContext or None
        Optional reusable GPU potential/scratch context cached across calls.
    """
    _, bridge = load_fac_and_bridge()
    dev = torch.device(device)
    use_cuda = dev.type == "cuda"
    use_gpu_rad = bool(use_cuda and gpu_radial and is_radial_cuda_available(dev))
    rctx: Optional[GpuRadialContext] = None
    if use_gpu_rad:
        rctx = radial_ctx if radial_ctx is not None else GpuRadialContext(bridge, device=dev)
    timings: Dict[str, float] = {
        "build_ce_radial_and_Z_s": 0.0,
        "prep_cpu_s": 0.0,
        "gpu_radial_s": 0.0,
        "gpu_gemm_and_qkc_s": 0.0,
        "gpu_maxwell_fold_s": 0.0,
    }
    t_total0 = time.perf_counter()

    nlev = levels.n_levels
    if low_groups is None:
        low_mask = np.ones(nlev, dtype=bool)
    else:
        lset = set(low_groups)
        low_mask = np.array([g in lset for g in levels.group_name], dtype=bool)
    if up_groups is None:
        up_mask = np.ones(nlev, dtype=bool)
    else:
        uset = set(up_groups)
        up_mask = np.array([g in uset for g in levels.group_name], dtype=bool)

    any_mask = low_mask | up_mask
    fac_to_local: Dict[int, int] = {int(fid): idx for idx, fid in enumerate(levels.fac_id)}

    active_by_ih: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ih, blk in mixing_blocks.items():
        fids = blk["fac_ids"]
        loc = np.array([fac_to_local.get(int(f), -1) for f in fids], dtype=np.int32)
        in_ion = loc >= 0
        loc_safe = np.maximum(loc, 0)
        sel = in_ion & any_mask[loc_safe]
        cols = np.where(sel)[0]
        if cols.size > 0:
            active_by_ih[ih] = (
                cols.astype(np.int64),
                low_mask[loc_safe[cols]],
                up_mask[loc_safe[cols]],
            )

    emin_glob, emax_glob, n_pos = _ce_unordered_pair_stats(levels.energy_ha, low_mask, up_mask)
    if n_pos == 0 or emax_glob <= 0.0:
        empty = CETableData(
            nele=levels.nele,
            qk_mode=0,
            lower_idx=np.empty(0, dtype=np.int32),
            upper_idx=np.empty(0, dtype=np.int32),
            lower_fac_id=np.empty(0, dtype=np.int32),
            upper_fac_id=np.empty(0, dtype=np.int32),
            de_ha=np.empty(0, dtype=np.float64),
            bethe=np.empty(0, dtype=np.float64),
            born=np.empty((0, 2), dtype=np.float64),
            e_grid_ev=np.empty((0, 0), dtype=np.float64),
            omega=np.empty((0, 0), dtype=np.float64),
            cs_ce_20cm2=np.empty((0, 0), dtype=np.float64),
        )
        return empty, {"total_ce_s": 0.0, "n_channels": 0.0}

    up_fac_ids_np = np.asarray(levels.fac_id[up_mask], dtype=np.int32)
    ei_ha, qk_mode_init, te_set_init, e_set_init, *_ = bridge.init_ce_session(up_fac_ids_np.tobytes())
    subbands = (
        [(0.999 * emin_glob, 1.001 * emax_glob)]
        if (te_set_init and e_set_init)
        else _build_subbands(emin_glob, emax_glob)
    )
    ih_pre_cache = _build_ce_ih_pre_cache(active_by_ih, mixing_blocks, fac_to_local, dev)

    out_lo_idx: List[np.ndarray] = []
    out_up_idx: List[np.ndarray] = []
    out_de: List[np.ndarray] = []
    out_bethe: List[np.ndarray] = []
    out_born: List[np.ndarray] = []
    out_eg: List[np.ndarray] = []
    out_omega: List[np.ndarray] = []
    out_cs: List[np.ndarray] = []
    qk_mode_final = int(qk_mode_init)
    n_usr_final = 0

    has_uta_ce = bool(np.any(levels.is_uta[low_mask]) or np.any(levels.is_uta[up_mask]))
    pure_uta_ce = bool(
        has_uta_ce
        and not np.any(~levels.is_uta[low_mask])
        and not np.any(~levels.is_uta[up_mask])
    )

    try:
        if pure_uta_ce:
            e0_u, e1_u = 0.999 * emin_glob, 1.001 * emax_glob
            ulo_cand, uup_cand = _collect_ce_uta_unordered_pairs(levels, low_mask, up_mask, e0_u, e1_u)
            if ulo_cand.size > 0:
                tu0 = time.perf_counter()
                (
                    qk_m_u,
                    _usr_t_u,
                    n_usr_u,
                    b_veg,
                    b_vidx,
                    b_vbethe,
                    b_vborn,
                    b_vom,
                    b_vxs,
                ) = bridge.compute_ce_uta_subband(
                    np.ascontiguousarray(levels.fac_id[ulo_cand], dtype=np.int32).tobytes(),
                    np.ascontiguousarray(levels.fac_id[uup_cand], dtype=np.int32).tobytes(),
                    float(emin_glob),
                    float(emax_glob),
                    float(ei_ha),
                    int(ulo_cand.size),
                    int(levels.nele),
                    1,
                )
                bridge.cleanup_ce_subband(0)
                timings["prep_cpu_s"] += time.perf_counter() - tu0
                timings["build_ce_radial_and_Z_s"] += time.perf_counter() - tu0
                qk_mode_final = int(qk_m_u)
                n_usr_final = int(n_usr_u)
                vidx = np.frombuffer(b_vidx, dtype=np.int32)
                if vidx.size > 0:
                    lo_k = ulo_cand[vidx]
                    up_k = uup_cand[vidx]
                    de_k = levels.energy_ha[up_k] - levels.energy_ha[lo_k]
                    nk = vidx.size
                    out_lo_idx.append(lo_k.astype(np.int32))
                    out_up_idx.append(up_k.astype(np.int32))
                    out_de.append(de_k.astype(np.float64))
                    out_bethe.append(np.frombuffer(b_vbethe, dtype=np.float64).copy())
                    out_born.append(np.frombuffer(b_vborn, dtype=np.float64).reshape(nk, 2).copy())
                    out_eg.append(np.frombuffer(b_veg, dtype=np.float64).reshape(nk, int(n_usr_u)).copy())
                    out_omega.append(np.frombuffer(b_vom, dtype=np.float64).reshape(nk, int(n_usr_u)).copy())
                    out_cs.append(np.frombuffer(b_vxs, dtype=np.float64).reshape(nk, int(n_usr_u)).copy())

        for sb_i, (e0, e1) in enumerate([] if pure_uta_ce else subbands):
            emin_sb, emax_sb, k_sb = _ce_unordered_pair_stats(
                levels.energy_ha, low_mask, up_mask, e0=e0, e1=e1
            )
            if k_sb == 0:
                continue

            if has_uta_ce:
                ulo_cand, uup_cand = _collect_ce_uta_unordered_pairs(levels, low_mask, up_mask, e0, e1)
                if ulo_cand.size > 0:
                    tu0 = time.perf_counter()
                    (
                        qk_m_u,
                        _usr_t_u,
                        n_usr_u,
                        b_veg,
                        b_vidx,
                        b_vbethe,
                        b_vborn,
                        b_vom,
                        b_vxs,
                    ) = bridge.compute_ce_uta_subband(
                        np.ascontiguousarray(levels.fac_id[ulo_cand], dtype=np.int32).tobytes(),
                        np.ascontiguousarray(levels.fac_id[uup_cand], dtype=np.int32).tobytes(),
                        float(emin_sb),
                        float(emax_sb),
                        float(ei_ha),
                        int(k_sb),
                        int(levels.nele),
                        0,
                    )
                    bridge.cleanup_ce_subband(0)
                    timings["prep_cpu_s"] += time.perf_counter() - tu0
                    timings["build_ce_radial_and_Z_s"] += time.perf_counter() - tu0
                    qk_mode_final = int(qk_m_u)
                    n_usr_final = int(n_usr_u)
                    vidx = np.frombuffer(b_vidx, dtype=np.int32)
                    if vidx.size > 0:
                        lo_k = ulo_cand[vidx]
                        up_k = uup_cand[vidx]
                        de_k = levels.energy_ha[up_k] - levels.energy_ha[lo_k]
                        nk = vidx.size
                        out_lo_idx.append(lo_k.astype(np.int32))
                        out_up_idx.append(up_k.astype(np.int32))
                        out_de.append(de_k.astype(np.float64))
                        out_bethe.append(np.frombuffer(b_vbethe, dtype=np.float64).copy())
                        out_born.append(np.frombuffer(b_vborn, dtype=np.float64).reshape(nk, 2).copy())
                        out_eg.append(np.frombuffer(b_veg, dtype=np.float64).reshape(nk, int(n_usr_u)).copy())
                        out_omega.append(np.frombuffer(b_vom, dtype=np.float64).reshape(nk, int(n_usr_u)).copy())
                        out_cs.append(np.frombuffer(b_vxs, dtype=np.float64).reshape(nk, int(n_usr_u)).copy())

            c_tasks, meta_map = _select_active_ce_compact_pairs(
                active_by_ih, mixing_blocks, e0, e1, dev=dev, _pre_cache=ih_pre_cache
            )
            if not c_tasks:
                continue

            t0 = time.perf_counter()
            rqe_uniq_gpu: Optional[torch.Tensor] = None
            ty_uniq_gpu: Optional[torch.Tensor] = None
            gpu_res = None
            if rctx is not None:
                gpu_res = rctx.run_ce_subband_gpu(
                    c_tasks, float(emin_sb), float(emax_sb), float(ei_ha),
                    int(k_sb), int(levels.nele), gpu_continua=bool(gpu_continua),
                )
            if gpu_res is not None:
                prep_d, rqe_uniq_gpu, ty_uniq_gpu, rt_sb = gpu_res
                qk_mode_sb = int(prep_d["qk_mode"])
                n_te = int(prep_d["n_te"])
                n_eg = int(prep_d["n_eg"])
                n_usr = int(prep_d["n_usr"])
                tegrid_list = prep_d["tegrid_list"]
                egrid1_list = prep_d["egrid1_list"]
                usr_egrid_list = prep_d["usr_egrid_list"]
                bte = float(prep_d["bte"])
                bms = float(prep_d["bms"])
                c_blocks = prep_d["blocks"]
                timings["prep_cpu_s"] += float(rt_sb["prep_cpu_s"])
                timings["gpu_radial_s"] += float(rt_sb["gpu_radial_s"])
                timings["build_ce_radial_and_Z_s"] += time.perf_counter() - t0
            else:
                (
                    qk_mode_sb,
                    n_te,
                    n_eg,
                    n_usr,
                    tegrid_list,
                    egrid1_list,
                    usr_egrid_list,
                    bte,
                    bms,
                    c_blocks,
                ) = bridge.prep_and_build_ce_subband(
                    c_tasks, float(emin_sb), float(emax_sb), float(ei_ha), int(k_sb), int(levels.nele)
                )
                dt_cpu = time.perf_counter() - t0
                timings["prep_cpu_s"] += dt_cpu
                timings["build_ce_radial_and_Z_s"] += dt_cpu
            qk_mode_final = int(qk_mode_sb)
            n_usr_final = int(n_usr)

            if qk_mode_final != 0:
                raise NotImplementedError(
                    f"fac2 Stage-3 CE GPU path currently implements default QK_EXACT (0), got qk_mode={qk_mode_final}"
                )

            log_tegrid_list = [math.log(v) for v in tegrid_list]
            eborn_ha = float(egrid1_list[n_eg])
            usr_eg_t = torch.as_tensor(usr_egrid_list, dtype=torch.float64, device=dev)  # (n_usr,)
            usr_eg_ev_np = np.asarray(usr_egrid_list, dtype=np.float64) * HARTREE_EV

            if use_cuda:
                torch.cuda.synchronize(dev)
            t1 = time.perf_counter()

            sb_lo_list: List[np.ndarray] = []
            sb_up_list: List[np.ndarray] = []
            sb_de_list: List[np.ndarray] = []
            sb_bethe_list: List[np.ndarray] = []
            sb_born_list: List[np.ndarray] = []
            sb_omega_list: List[np.ndarray] = []
            sb_cs_list: List[np.ndarray] = []

            if gpu_res is not None and rqe_uniq_gpu is not None and ty_uniq_gpu is not None and "all_Z_bytes" in prep_d:
                # Batched sub-band GPU path: 1 H2D upload, 0 per-block syncs, 2 spline calls, 1 D2H download
                ty_uniq_np = ty_uniq_gpu.detach().cpu().numpy()
                all_qk5_idx_np = np.frombuffer(prep_d["all_qk5_idx_bytes"], dtype=np.int32)

                active_blks = []
                idx_chunks: List[np.ndarray] = []
                lo_chunks: List[np.ndarray] = []
                up_chunks: List[np.ndarray] = []
                te_chunks: List[np.ndarray] = []
                twoj1_chunks: List[np.ndarray] = []
                idx_cursor = 0
                c_cursor = 0
                any_has_log = False
                any_has_lin = False

                for blk in c_blocks:
                    P = int(blk["n_tup"])
                    n_pairs = int(blk["n_pairs"])
                    if P == 0 or n_pairs == 0:
                        continue
                    ih1 = int(blk["ih1"])
                    ih2 = int(blk["ih2"])
                    nf1 = int(blk["nf1"])
                    nf2 = int(blk["nf2"])
                    (
                        cols1_act_np,
                        cols2_act_np,
                        C1_act_gpu,
                        C2_act_gpu,
                        r1_rows_np,
                        l_act_idx,
                        r2_rows_np,
                        u_act_idx,
                        li_np,
                        ui_np,
                        te_raw_np,
                        lo_chan_np,
                        up_chan_np,
                    ) = meta_map[(ih1, ih2)]
                    n_blk_chan = int(li_np.size)
                    if n_blk_chan == 0:
                        continue

                    pair_off = int(blk["pair_off"])
                    blk_ty = ty_uniq_np[all_qk5_idx_np[pair_off : pair_off + n_pairs]]
                    b_log_mask = (blk_ty == 0) | (blk_ty == 1)
                    has_log = bool(np.any(b_log_mask))
                    has_lin = bool(np.any(~b_log_mask))
                    if has_log:
                        any_has_log = True
                    if has_lin:
                        any_has_lin = True

                    # Pack 6 index slices [r1, l_act, r2, u_act, li, ui] into one int64 buffer
                    s0 = idx_cursor
                    idx_chunks.append(r1_rows_np.astype(np.int64, copy=False)); idx_cursor += r1_rows_np.size; s1 = idx_cursor
                    idx_chunks.append(l_act_idx.astype(np.int64, copy=False));  idx_cursor += l_act_idx.size;  s2 = idx_cursor
                    idx_chunks.append(r2_rows_np.astype(np.int64, copy=False)); idx_cursor += r2_rows_np.size; s3 = idx_cursor
                    idx_chunks.append(u_act_idx.astype(np.int64, copy=False));  idx_cursor += u_act_idx.size;  s4 = idx_cursor
                    idx_chunks.append(li_np.astype(np.int64, copy=False));      idx_cursor += n_blk_chan;      s5 = idx_cursor
                    idx_chunks.append(ui_np.astype(np.int64, copy=False));      idx_cursor += n_blk_chan;      s6 = idx_cursor

                    if lo_chan_np is None:
                        b1_fids = mixing_blocks[ih1]["fac_ids"]  # type: ignore[assignment]
                        lo_map = np.array([fac_to_local[int(b1_fids[c])] for c in cols1_act_np], dtype=np.int32)  # type: ignore[index]
                        lo_chan_np = lo_map[li_np]
                    if up_chan_np is None:
                        b2_fids = mixing_blocks[ih2]["fac_ids"]  # type: ignore[assignment]
                        up_map = np.array([fac_to_local[int(b2_fids[c])] for c in cols2_act_np], dtype=np.int32)  # type: ignore[index]
                        up_chan_np = up_map[ui_np]

                    lo_chunks.append(lo_chan_np)
                    up_chunks.append(up_chan_np)
                    te_chunks.append(te_raw_np)
                    two_j1 = float(int(mixing_blocks[ih1]["two_j"]) + 1)  # type: ignore[arg-type]
                    twoj1_chunks.append(np.full(n_blk_chan, two_j1, dtype=np.float64))

                    active_blks.append((
                        nf1, nf2, P, n_pairs,
                        int(blk["z_off"]), int(blk["tup_off"]), pair_off,
                        c_cursor, n_blk_chan,
                        has_log, has_lin,
                        C1_act_gpu, C2_act_gpu,
                        s0, s1, s2, s3, s4, s5, s6,
                    ))
                    c_cursor += n_blk_chan

                if active_blks and c_cursor > 0:
                    all_idx_t = torch.from_numpy(np.concatenate(idx_chunks)).to(device=dev, dtype=torch.long)
                    lo_all_np = np.concatenate(lo_chunks)
                    up_all_np = np.concatenate(up_chunks)
                    te_all_t = torch.from_numpy(np.concatenate(te_chunks)).to(device=dev, dtype=torch.float64)
                    g1_all_t = torch.from_numpy(np.concatenate(twoj1_chunks)).to(device=dev, dtype=torch.float64)

                    all_Z_t = _bytes_to_gpu(prep_d["all_Z_bytes"], np.float64, dev)
                    all_dip_t = _bytes_to_gpu(prep_d["all_dip_bytes"], np.float64, dev)
                    all_p_idx_t = _bytes_to_gpu(prep_d["all_p_idx_bytes"], np.int32, dev).to(torch.long)
                    all_q_idx_t = _bytes_to_gpu(prep_d["all_q_idx_bytes"], np.int32, dev).to(torch.long)
                    all_qk5_idx_t = _bytes_to_gpu(prep_d["all_qk5_idx_bytes"], np.int32, dev).to(torch.long)
                    all_scale_t = _bytes_to_gpu(prep_d["all_scale_bytes"], np.float64, dev)

                    log_mask_uniq = (ty_uniq_gpu == 0) | (ty_uniq_gpu == 1)
                    nonneg_mask_uniq = ty_uniq_gpu >= 0

                    Y_log_sb = (
                        torch.zeros((c_cursor, n_te, n_eg + 1), dtype=torch.float64, device=dev)
                        if any_has_log
                        else None
                    )
                    Y_lin_sb = (
                        torch.zeros((c_cursor, n_te, n_eg + 1), dtype=torch.float64, device=dev)
                        if any_has_lin
                        else None
                    )
                    has_nonneg_sb = torch.zeros((c_cursor,), dtype=torch.bool, device=dev)
                    r_dip_sb = torch.zeros((c_cursor,), dtype=torch.float64, device=dev)

                    for (
                        nf1, nf2, P, n_pairs,
                        z_off, tup_off, pair_off,
                        c_off, n_blk_chan,
                        has_log, has_lin,
                        C1_act_gpu, C2_act_gpu,
                        s0, s1, s2, s3, s4, s5, s6,
                    ) in active_blks:
                        C1_comp = C1_act_gpu[all_idx_t[s0:s1]][:, all_idx_t[s1:s2]].contiguous()
                        C2_comp = C2_act_gpu[all_idx_t[s2:s3]][:, all_idx_t[s3:s4]].contiguous()
                        Z_t = all_Z_t[z_off : z_off + P * nf1 * nf2].view(P, nf1, nf2)

                        B = _contract_3d_gpu(C1_comp, Z_t, C2_comp)
                        B_chan = B[:, all_idx_t[s4:s5], all_idx_t[s5:s6]]
                        dip_t = all_dip_t[tup_off : tup_off + P]
                        r_dip_sb[c_off : c_off + n_blk_chan] = torch.einsum("p,pc->c", dip_t, B_chan)

                        p_idx_t = all_p_idx_t[pair_off : pair_off + n_pairs]
                        q_idx_t = all_q_idx_t[pair_off : pair_off + n_pairs]
                        qk5_idx_t = all_qk5_idx_t[pair_off : pair_off + n_pairs]
                        scale_t = all_scale_t[pair_off : pair_off + n_pairs]

                        rqe_t = rqe_uniq_gpu[qk5_idx_t]
                        log_mask = log_mask_uniq[qk5_idx_t]
                        nonneg_ty_mask = nonneg_mask_uniq[qk5_idx_t]
                        rqe_log = rqe_t[log_mask] if has_log else None
                        rqe_lin = rqe_t[~log_mask] if has_lin else None

                        ch_step = max(1, 4_000_000 // max(1, n_pairs))
                        for cs in range(0, n_blk_chan, ch_step):
                            ce = min(cs + ch_step, n_blk_chan)
                            Bc = B_chan[:, cs:ce]
                            bp = Bc[p_idx_t]
                            bq = Bc[q_idx_t]
                            c_pq_raw = (scale_t.unsqueeze(1) * bp) * bq
                            alive_pq = (bp * bq).abs() >= _EPS30
                            c_pq = torch.where(alive_pq, c_pq_raw, torch.zeros_like(c_pq_raw))
                            has_nonneg_sb[c_off + cs : c_off + ce] = (
                                alive_pq & nonneg_ty_mask.unsqueeze(1)
                            ).any(dim=0)
                            if has_log and Y_log_sb is not None and rqe_log is not None:
                                Y_log_sb[c_off + cs : c_off + ce] = torch.einsum(
                                    "pc,pte->cte", c_pq[log_mask], rqe_log
                                )
                            if has_lin and Y_lin_sb is not None and rqe_lin is not None:
                                Y_lin_sb[c_off + cs : c_off + ce] = torch.einsum(
                                    "pc,pte->cte", c_pq[~log_mask], rqe_lin
                                )

                    qkc_sb = torch.zeros((c_cursor, n_eg + 1), dtype=torch.float64, device=dev)
                    if any_has_log and Y_log_sb is not None:
                        qkc_sb = qkc_sb + _uvip3p_np1_1to4(torch.log(te_all_t), log_tegrid_list, Y_log_sb)
                    if any_has_lin and Y_lin_sb is not None:
                        qkc_sb = qkc_sb + _uvip3p_np1_1to4(te_all_t, tegrid_list, Y_lin_sb)

                    gf_nr = (r_dip_sb * r_dip_sb) * (1.0 / 3.0) * te_all_t
                    bethe_0 = torch.where(
                        r_dip_sb.abs() > 0.0,
                        2.0 * gf_nr / te_all_t,
                        torch.zeros_like(te_all_t),
                    )
                    born_cross = 8.0 * qkc_sb[:, n_eg]
                    bte_chan = (te_all_t + bte) / bms
                    born_egrid = (eborn_ha + bte_chan) / te_all_t
                    born_0 = torch.where(
                        bethe_0 > 0.0,
                        born_cross - bethe_0 * torch.log(born_egrid),
                        born_cross,
                    )
                    born_1 = torch.full_like(te_all_t, eborn_ha)

                    valid_born = has_nonneg_sb & (born_cross > 0.0)
                    bethe_0 = torch.where(valid_born, bethe_0, torch.full_like(bethe_0, -1.0))
                    born_0 = torch.where(valid_born, born_0, torch.zeros_like(born_0))
                    born_1 = torch.where(valid_born, born_1, torch.zeros_like(born_1))

                    omega_t = 8.0 * qkc_sb[:, :n_usr]
                    non_empty = (omega_t.to(torch.float32) != 0.0).any(dim=1)
                    keep_idx = torch.nonzero(non_empty, as_tuple=True)[0]
                    if keep_idx.numel() > 0:
                        te_k = te_all_t[keep_idx]
                        bte_k = bte_chan[keep_idx]
                        bethe_k = bethe_0[keep_idx]
                        born_k = torch.stack([born_0[keep_idx], born_1[keep_idx]], dim=1)
                        omega_k = omega_t[keep_idx]
                        g1_k = g1_all_t[keep_idx]

                        a_e = usr_eg_t.unsqueeze(0) + bte_k.unsqueeze(1)
                        a_e = a_e * 2.0 * (1.0 + 0.5 * FINE_STRUCTURE_CONST2 * a_e)
                        cs_k = (_PI * AREA_AU20 / (a_e * g1_k.unsqueeze(1))) * omega_k

                        keep_np = keep_idx.detach().cpu().numpy()
                        sb_lo_list.append(lo_all_np[keep_np])
                        sb_up_list.append(up_all_np[keep_np])
                        sb_de_list.append(te_k.detach().cpu().numpy())
                        sb_bethe_list.append(bethe_k.detach().cpu().numpy())
                        sb_born_list.append(born_k.detach().cpu().numpy())
                        sb_omega_list.append(omega_k.detach().cpu().numpy())
                        sb_cs_list.append(cs_k.detach().cpu().numpy())
            else:
                for blk in c_blocks:
                    ih1 = int(blk["ih1"])
                    ih2 = int(blk["ih2"])
                    nf1 = int(blk["nf1"])
                    nf2 = int(blk["nf2"])
                    P = int(blk["n_tup"])
                    n_pairs = int(blk["n_pairs"])
                    if P == 0 or n_pairs == 0:
                        continue

                    (
                        cols1_act_np,
                        cols2_act_np,
                        C1_act_gpu,
                        C2_act_gpu,
                        r1_rows_np,
                        l_act_idx,
                        r2_rows_np,
                        u_act_idx,
                        li_np,
                        ui_np,
                        te_raw_np,
                        lo_chan_np,
                        up_chan_np,
                    ) = meta_map[(ih1, ih2)]
                    n_blk_chan = int(li_np.size)
                    if n_blk_chan == 0:
                        continue

                    r1_t = torch.as_tensor(r1_rows_np, dtype=torch.long, device=dev)
                    l1_t = torch.as_tensor(l_act_idx, dtype=torch.long, device=dev)
                    r2_t = torch.as_tensor(r2_rows_np, dtype=torch.long, device=dev)
                    u2_t = torch.as_tensor(u_act_idx, dtype=torch.long, device=dev)
                    li = torch.as_tensor(li_np, dtype=torch.long, device=dev)
                    ui = torch.as_tensor(ui_np, dtype=torch.long, device=dev)
                    C1_comp = C1_act_gpu[r1_t][:, l1_t].contiguous()
                    C2_comp = C2_act_gpu[r2_t][:, u2_t].contiguous()
                    te_raw = torch.as_tensor(te_raw_np, dtype=torch.float64, device=dev)

                    Z_np = np.frombuffer(blk["Z_bytes"], dtype=np.float64).reshape(P, nf1, nf2)
                    Z_t = torch.from_numpy(Z_np.copy()).to(device=dev, dtype=torch.float64)

                    B = _contract_3d_gpu(C1_comp, Z_t, C2_comp)
                    B_chan = B[:, li, ui]

                    p_idx_t = torch.from_numpy(
                        np.frombuffer(blk["p_idx_bytes"], dtype=np.int32).copy()
                    ).to(device=dev, dtype=torch.long)
                    q_idx_t = torch.from_numpy(
                        np.frombuffer(blk["q_idx_bytes"], dtype=np.int32).copy()
                    ).to(device=dev, dtype=torch.long)
                    scale_t = torch.from_numpy(
                        np.frombuffer(blk["scale_bytes"], dtype=np.float64).copy()
                    ).to(device=dev, dtype=torch.float64)
                    ty_t = torch.from_numpy(
                        np.frombuffer(blk["ty_bytes"], dtype=np.int32).copy()
                    ).to(device=dev, dtype=torch.int32)
                    rqe_t = torch.from_numpy(
                        np.frombuffer(blk["rqe_bytes"], dtype=np.float64).reshape(n_pairs, n_te, n_eg + 1).copy()
                    ).to(device=dev, dtype=torch.float64)
                    dip_t = torch.from_numpy(
                        np.frombuffer(blk["dip_bytes"], dtype=np.float64).copy()
                    ).to(device=dev, dtype=torch.float64)

                    log_mask = (ty_t == 0) | (ty_t == 1)
                    lin_mask = ~log_mask
                    has_log = bool(torch.any(log_mask).item())
                    has_lin = bool(torch.any(lin_mask).item())

                    rqe_log = rqe_t[log_mask] if has_log else None
                    rqe_lin = rqe_t[lin_mask] if has_lin else None
                    nonneg_ty_mask = ty_t >= 0

                    ch_step = max(1, 4_000_000 // max(1, n_pairs))
                    qkc_all = torch.zeros((n_blk_chan, n_eg + 1), dtype=torch.float64, device=dev)
                    has_nonneg_all = torch.zeros((n_blk_chan,), dtype=torch.bool, device=dev)

                    for cs in range(0, n_blk_chan, ch_step):
                        ce = min(cs + ch_step, n_blk_chan)
                        Bc = B_chan[:, cs:ce]
                        te_c = te_raw[cs:ce]
                        c_pq = scale_t.unsqueeze(1) * Bc[p_idx_t] * Bc[q_idx_t]
                        raw_prod = (Bc[p_idx_t] * Bc[q_idx_t]).abs()
                        alive_pq = raw_prod >= _EPS30
                        c_pq = torch.where(alive_pq, c_pq, torch.zeros_like(c_pq))
                        has_nonneg_all[cs:ce] = (alive_pq & nonneg_ty_mask.unsqueeze(1)).any(dim=0)

                        qkc_c = torch.zeros((ce - cs, n_eg + 1), dtype=torch.float64, device=dev)
                        if has_log:
                            Y_log = torch.einsum("pc,pte->cte", c_pq[log_mask], rqe_log)
                            qkc_c = qkc_c + _uvip3p_np1_1to4(torch.log(te_c), log_tegrid_list, Y_log)
                        if has_lin:
                            Y_lin = torch.einsum("pc,pte->cte", c_pq[lin_mask], rqe_lin)
                            qkc_c = qkc_c + _uvip3p_np1_1to4(te_c, tegrid_list, Y_lin)
                        qkc_all[cs:ce] = qkc_c

                    r_dip = torch.einsum("p,pc->c", dip_t, B_chan)
                    gf_nr = (r_dip * r_dip) * (1.0 / 3.0) * te_raw
                    bethe_0 = torch.where(
                        r_dip.abs() > 0.0,
                        2.0 * gf_nr / te_raw,
                        torch.zeros_like(te_raw),
                    )
                    born_cross = 8.0 * qkc_all[:, n_eg]
                    bte_chan = (te_raw + bte) / bms
                    born_egrid = (eborn_ha + bte_chan) / te_raw
                    born_0 = torch.where(
                        bethe_0 > 0.0,
                        born_cross - bethe_0 * torch.log(born_egrid),
                        born_cross,
                    )
                    born_1 = torch.full_like(te_raw, eborn_ha)

                    valid_born = has_nonneg_all & (born_cross > 0.0)
                    bethe_0 = torch.where(valid_born, bethe_0, torch.full_like(bethe_0, -1.0))
                    born_0 = torch.where(valid_born, born_0, torch.zeros_like(born_0))
                    born_1 = torch.where(valid_born, born_1, torch.zeros_like(born_1))

                    omega_t = 8.0 * qkc_all[:, :n_usr]
                    non_empty = (omega_t.to(torch.float32) != 0.0).any(dim=1)
                    if not torch.any(non_empty):
                        continue

                    keep_np = torch.nonzero(non_empty, as_tuple=True)[0].detach().cpu().numpy()
                    te_k = te_raw[non_empty]
                    bte_k = bte_chan[non_empty]
                    bethe_k = bethe_0[non_empty]
                    born_k = torch.stack([born_0[non_empty], born_1[non_empty]], dim=1)
                    omega_k = omega_t[non_empty]

                    two_j1 = int(mixing_blocks[ih1]["two_j"])  # type: ignore[arg-type]
                    a_e = usr_eg_t.unsqueeze(0) + bte_k.unsqueeze(1)
                    a_e = a_e * 2.0 * (1.0 + 0.5 * FINE_STRUCTURE_CONST2 * a_e)
                    cs_k = (_PI * AREA_AU20 / (a_e * float(two_j1 + 1))) * omega_k

                    if lo_chan_np is None:
                        b1_fids = mixing_blocks[ih1]["fac_ids"]  # type: ignore[assignment]
                        lo_loc_map = np.array([fac_to_local[int(b1_fids[c])] for c in cols1_act_np], dtype=np.int32)  # type: ignore[index]
                        lo_chan_np = lo_loc_map[li_np]
                    if up_chan_np is None:
                        b2_fids = mixing_blocks[ih2]["fac_ids"]  # type: ignore[assignment]
                        up_loc_map = np.array([fac_to_local[int(b2_fids[c])] for c in cols2_act_np], dtype=np.int32)  # type: ignore[index]
                        up_chan_np = up_loc_map[ui_np]

                    sb_lo_list.append(lo_chan_np[keep_np])
                    sb_up_list.append(up_chan_np[keep_np])
                    sb_de_list.append(te_k.detach().cpu().numpy())
                    sb_bethe_list.append(bethe_k.detach().cpu().numpy())
                    sb_born_list.append(born_k.detach().cpu().numpy())
                    sb_omega_list.append(omega_k.detach().cpu().numpy())
                    sb_cs_list.append(cs_k.detach().cpu().numpy())

            if use_cuda:
                torch.cuda.synchronize(dev)
            timings["gpu_gemm_and_qkc_s"] += time.perf_counter() - t1

            if sb_lo_list:
                lo_sb = np.concatenate(sb_lo_list)
                up_sb = np.concatenate(sb_up_list)
                de_sb = np.concatenate(sb_de_list)
                bethe_sb = np.concatenate(sb_bethe_list)
                born_sb = np.vstack(sb_born_list)
                omega_sb = np.vstack(sb_omega_list)
                cs_sb = np.vstack(sb_cs_list)
                eg_sb = np.broadcast_to(usr_eg_ev_np[None, :], (lo_sb.shape[0], n_usr)).copy()

                if _referee_hook is not None:
                    _referee_hook(
                        sb_i,
                        levels.fac_id[lo_sb],
                        levels.fac_id[up_sb],
                        de_sb,
                        bethe_sb,
                        born_sb,
                        omega_sb,
                        usr_egrid_list,
                    )

                out_lo_idx.append(lo_sb)
                out_up_idx.append(up_sb)
                out_de.append(de_sb)
                out_bethe.append(bethe_sb)
                out_born.append(born_sb)
                out_eg.append(eg_sb)
                out_omega.append(omega_sb)
                out_cs.append(cs_sb)

            bridge.cleanup_ce_subband(0)
    finally:
        bridge.cleanup_ce_subband(1)

    if out_lo_idx:
        lo_all = np.concatenate(out_lo_idx).astype(np.int32)
        up_all = np.concatenate(out_up_idx).astype(np.int32)
        de_all = np.concatenate(out_de).astype(np.float64)
        bethe_all = np.concatenate(out_bethe).astype(np.float64)
        born_all = np.vstack(out_born).astype(np.float64)
        eg_all = np.vstack(out_eg).astype(np.float64)
        omega_all = np.vstack(out_omega).astype(np.float64)
        cs_all = np.vstack(out_cs).astype(np.float64)
        if has_uta_ce and lo_all.size > 1:
            order = np.lexsort((up_all, lo_all))
            lo_all = lo_all[order]
            up_all = up_all[order]
            de_all = de_all[order]
            bethe_all = bethe_all[order]
            born_all = born_all[order]
            eg_all = eg_all[order]
            omega_all = omega_all[order]
            cs_all = cs_all[order]
    else:
        lo_all = up_all = np.empty(0, dtype=np.int32)
        de_all = bethe_all = np.empty(0, dtype=np.float64)
        born_all = np.empty((0, 2), dtype=np.float64)
        eg_all = omega_all = cs_all = np.empty((0, n_usr_final), dtype=np.float64)

    te_grid_np: Optional[np.ndarray] = None
    ups_np: Optional[np.ndarray] = None
    if te_grid_ev is not None:
        te_grid_np = np.asarray(te_grid_ev, dtype=np.float64)
        if use_cuda:
            torch.cuda.synchronize(dev)
        tm0 = time.perf_counter()
        if lo_all.size > 0:
            ups_t = fold_ce_maxwell_torch(
                e_knots_ev=torch.as_tensor(eg_all, dtype=torch.float64, device=dev),
                omega_knots=torch.as_tensor(omega_all, dtype=torch.float64, device=dev),
                dE_ev=torch.as_tensor(de_all * HARTREE_EV, dtype=torch.float64, device=dev),
                Te_ev=torch.as_tensor(te_grid_np, dtype=torch.float64, device=dev),
                bethe_b0=torch.as_tensor(bethe_all, dtype=torch.float64, device=dev),
                born=torch.as_tensor(born_all, dtype=torch.float64, device=dev),
                z_ion=float(levels.charge),
            )
            if use_cuda:
                torch.cuda.synchronize(dev)
            ups_np = ups_t.detach().cpu().numpy()
        else:
            ups_np = np.empty((0, te_grid_np.shape[0]), dtype=np.float64)
        timings["gpu_maxwell_fold_s"] = time.perf_counter() - tm0

    timings["total_ce_s"] = time.perf_counter() - t_total0
    timings["n_channels"] = float(lo_all.shape[0])

    return (
        CETableData(
            nele=levels.nele,
            qk_mode=qk_mode_final,
            lower_idx=lo_all,
            upper_idx=up_all,
            lower_fac_id=levels.fac_id[lo_all].astype(np.int32) if lo_all.size else np.empty(0, dtype=np.int32),
            upper_fac_id=levels.fac_id[up_all].astype(np.int32) if up_all.size else np.empty(0, dtype=np.int32),
            de_ha=de_all,
            bethe=bethe_all,
            born=born_all,
            e_grid_ev=eg_all,
            omega=omega_all,
            cs_ce_20cm2=cs_all,
            te_grid_ev=te_grid_np,
            upsilon=ups_np,
        ),
        timings,
    )


def compute_ci_gpu(
    bound_levels: LevelTable,
    free_levels: LevelTable,
    mixing_blocks: Dict[int, Dict[str, object]],
    bound_groups: Optional[Sequence[str]] = None,
    free_groups: Optional[Sequence[str]] = None,
    te_grid_ev: Optional[Sequence[float]] = None,
    device: str = "cuda",
    gpu_radial: bool = True,
    gpu_continua: bool = True,
    radial_ctx: Optional[GpuRadialContext] = None,
    _referee_hook=None,
) -> Tuple[CITableData, Dict[str, float]]:
    """Compute electron-impact collisional ionization (CI) channels on GPU + OpenMP BED finalizer."""
    _, bridge = load_fac_and_bridge()
    dev = torch.device(device)
    use_cuda = dev.type == "cuda"
    use_gpu_rad = bool(gpu_radial and use_cuda)
    rctx: Optional[GpuRadialContext] = None
    if use_gpu_rad:
        rctx = radial_ctx if radial_ctx is not None else GpuRadialContext(bridge, device=dev)
    timings: Dict[str, float] = {
        "build_ci_Z_and_qk_s": 0.0,
        "prep_cpu_s": 0.0,
        "gpu_radial_s": 0.0,
        "gpu_gemm_and_tq_s": 0.0,
        "finalize_bed_svd_s": 0.0,
        "gpu_maxwell_fold_s": 0.0,
    }
    t_total0 = time.perf_counter()

    b_mask, b_fac_to_loc, b_by_ih = _partition_levels_by_iham(bound_levels, mixing_blocks, bound_groups)
    f_mask, f_fac_to_loc, f_by_ih = _partition_levels_by_iham(free_levels, mixing_blocks, free_groups)

    e_b_all = bound_levels.energy_ha[b_mask]
    e_f_all = free_levels.energy_ha[f_mask]
    emin_glob, emax_glob, n_pos = _minmax_positive_diff(e_b_all, e_f_all)
    if n_pos == 0 or emax_glob <= 0.0:
        empty = CITableData(
            nele_bound=bound_levels.nele,
            nele_free=free_levels.nele,
            qk_mode=5,
            bound_idx=np.empty(0, dtype=np.int32),
            free_idx=np.empty(0, dtype=np.int32),
            bound_fac_id=np.empty(0, dtype=np.int32),
            free_fac_id=np.empty(0, dtype=np.int32),
            eth_ha=np.empty(0, dtype=np.float64),
            kl=np.empty(0, dtype=np.int32),
            ci_params=np.empty((0, 4), dtype=np.float64),
            e_grid_ev=np.empty((0, 0), dtype=np.float64),
            strength=np.empty((0, 0), dtype=np.float64),
            cs_ci_20cm2=np.empty((0, 0), dtype=np.float64),
        )
        return empty, {"total_ci_s": 0.0, "n_channels": 0.0}

    prev_gauge, prev_mode, qk_mode_init, ci_te_set, ci_e_set, _ci_usr_set = bridge.init_ci_session()
    qk_mode_final = int(qk_mode_init)
    emax0_ha = 0.5 * (emin_glob + emax_glob) * 8.0
    subbands = (
        [(0.999 * emin_glob, 1.001 * emax_glob)]
        if (ci_te_set and ci_e_set)
        else _build_subbands(emin_glob, emax_glob)
    )

    out_b_idx: List[np.ndarray] = []
    out_f_idx: List[np.ndarray] = []
    out_eth: List[np.ndarray] = []
    out_kl: List[np.ndarray] = []
    out_par: List[np.ndarray] = []
    out_eg: List[np.ndarray] = []
    out_str: List[np.ndarray] = []
    out_xs: List[np.ndarray] = []
    n_usr_final = 0

    try:
        active_sbs = []
        for sb_i, (e0, e1) in enumerate(subbands):
            emin_sb, emax_sb, k_sb = _subband_stats(e_b_all, e_f_all, e0, e1)
            if k_sb == 0:
                continue
            c_tasks, meta_map = _select_active_compact_pairs(
                f_by_ih, b_by_ih, mixing_blocks, e0, e1, diff_sign=+1, dev=dev
            )
            if not c_tasks:
                continue
            active_sbs.append((sb_i, emin_sb, emax_sb, k_sb, c_tasks, meta_map))

        batch_ci_items: Optional[List[Tuple[Dict[str, object], torch.Tensor]]] = None
        if rctx is not None and _referee_hook is None and len(active_sbs) > 1:
            t_b0 = time.perf_counter()
            batch_res = rctx.run_ci_subbands_batch_gpu(
                [(ct, float(emn), float(emx), int(ks)) for (_, emn, emx, ks, ct, _) in active_sbs],
                float(emax0_ha),
                int(bound_levels.nele),
                int(prev_gauge),
                int(prev_mode),
                gpu_continua=bool(gpu_continua),
            )
            if batch_res is not None:
                batch_ci_items, rt_batch = batch_res
                timings["prep_cpu_s"] += float(rt_batch["prep_cpu_s"])
                timings["gpu_radial_s"] += float(rt_batch["gpu_radial_s"])
                timings["build_ci_Z_and_qk_s"] += time.perf_counter() - t_b0

        for idx_sb, (sb_i, emin_sb, emax_sb, k_sb, c_tasks, meta_map) in enumerate(active_sbs):
            need_ci_cleanup = True
            rqe_uniq_gpu: Optional[torch.Tensor] = None
            if batch_ci_items is not None:
                prep_d, rqe_uniq_gpu = batch_ci_items[idx_sb]
                qk_mode_ci = int(prep_d["qk_mode_ci"])
                egrid_list = prep_d["egrid_list"]
                usr_egrid_list = prep_d["usr_egrid_list"]
                usr_egrid_type = int(prep_d["usr_egrid_type"])
                bte = float(prep_d["bte"])
                bms = float(prep_d["bms"])
                c_blocks = prep_d["blocks"]
                need_ci_cleanup = False
            else:
                t0 = time.perf_counter()
                gpu_ci_res = None
                if rctx is not None:
                    gpu_ci_res = rctx.run_ci_subband_gpu(
                        c_tasks, float(emin_sb), float(emax_sb),
                        float(emax0_ha), int(k_sb), int(bound_levels.nele),
                        gpu_continua=bool(gpu_continua),
                    )
                if gpu_ci_res is not None:
                    prep_d, rqe_uniq_gpu, rt_ci = gpu_ci_res
                    qk_mode_ci = int(prep_d["qk_mode_ci"])
                    egrid_list = prep_d["egrid_list"]
                    usr_egrid_list = prep_d["usr_egrid_list"]
                    usr_egrid_type = int(prep_d["usr_egrid_type"])
                    bte = float(prep_d["bte"])
                    bms = float(prep_d["bms"])
                    c_blocks = prep_d["blocks"]
                    timings["prep_cpu_s"] += float(rt_ci["prep_cpu_s"])
                    timings["gpu_radial_s"] += float(rt_ci["gpu_radial_s"])
                    timings["build_ci_Z_and_qk_s"] += time.perf_counter() - t0
                else:
                    (
                        qk_mode_ci,
                        egrid_list,
                        usr_egrid_list,
                        usr_egrid_type,
                        bte,
                        bms,
                        c_blocks,
                    ) = bridge.prep_and_build_ci_subband(
                        c_tasks, float(emin_sb), float(emax_sb), float(emax0_ha), int(k_sb), int(bound_levels.nele)
                    )
                    dt_cpu = time.perf_counter() - t0
                    timings["prep_cpu_s"] += dt_cpu
                    timings["build_ci_Z_and_qk_s"] += dt_cpu
            qk_mode_final = int(qk_mode_ci)
            n_eg = len(egrid_list)
            n_usr = len(usr_egrid_list)
            n_usr_final = n_usr
            if qk_mode_final not in (3, 5):
                raise NotImplementedError(
                    f"gfac CI GPU path implements QK_CB (3) and QK_BED (5), got qk_mode={qk_mode_final}"
                )

            if use_cuda:
                torch.cuda.synchronize(dev)
            t1 = time.perf_counter()

            sb_b_loc_list: List[np.ndarray] = []
            sb_f_loc_list: List[np.ndarray] = []
            sb_te_list: List[np.ndarray] = []
            sb_eb0_list: List[np.ndarray] = []
            sb_nq_list: List[np.ndarray] = []
            sb_nkl_list: List[np.ndarray] = []
            sb_kb0_list: List[np.ndarray] = []
            sb_2jb_list: List[np.ndarray] = []
            sb_cmax_list: List[np.ndarray] = []
            sb_tq_list: List[np.ndarray] = []
            sb_cb_par_list: List[np.ndarray] = []
            sb_cb_str_list: List[np.ndarray] = []
            sb_cb_xs_list: List[np.ndarray] = []

            usr_eg_t_ci = torch.as_tensor(usr_egrid_list, dtype=torch.float64, device=dev)
            cbo_gpu = (
                torch.as_tensor(_CBO_PARAMS_NP, dtype=torch.float64, device=dev)
                if qk_mode_final == 3
                else None
            )

            for blk in c_blocks:
                ih_f = int(blk["ih_f"])
                ih_b = int(blk["ih_b"])
                nf = int(blk["nf"])
                nb = int(blk["nb"])
                n_orb = int(blk["n_orb"])
                if rqe_uniq_gpu is not None:
                    n_pairs = int(blk["n_pairs"])
                    if n_orb == 0 or n_pairs == 0:
                        continue
                else:
                    rqe_pairs = blk["rqe_pairs"]
                    if n_orb == 0 or (qk_mode_final != 3 and not rqe_pairs):
                        continue
                    n_pairs = max(1, len(rqe_pairs))

                f_cols_act_np, b_cols_act_np, C_f_comp, C_b_comp, de_act, in_band_act, _ = meta_map[(ih_f, ih_b)]
                fi, bi = torch.nonzero(in_band_act, as_tuple=True)
                if fi.numel() == 0:
                    continue

                Z_np = np.frombuffer(blk["Z_bytes"], dtype=np.float64).reshape(n_orb, nf, nb)
                Z_t = torch.from_numpy(Z_np.copy()).to(device=dev, dtype=torch.float64)

                # O(N^3) GPU GEMM: A[k, f, b] = C_f^T @ Z[k] @ C_b
                A = _contract_3d_gpu(C_f_comp, Z_t, C_b_comp)  # (n_orb, nl_f_act, nl_b_act)
                A_chan = A[:, fi, bi]                          # (n_orb, C)
                max_abs = A_chan.abs().max(dim=0).values
                has_nz = max_abs > 0.0
                if not torch.any(has_nz):
                    continue

                A_chan = A_chan[:, has_nz]
                fi_nz = fi[has_nz]
                bi_nz = bi[has_nz]
                te_chan = de_act[fi_nz, bi_nz]
                n_blk_chan = int(te_chan.numel())

                kb_arr = np.frombuffer(blk["kb_arr"], dtype=np.int32)
                n_arr = np.frombuffer(blk["n_arr"], dtype=np.int32)
                kl_arr = np.frombuffer(blk["kl_arr"], dtype=np.int32)
                eb0_arr = np.frombuffer(blk["eb0_arr"], dtype=np.float64)

                # Dominant orbital matching BoundFreeOS & IonizeStrength (ionization.c:1453, 1495-1498)
                A_sq = A_chan * A_chan
                dom_idx = torch.argmax(A_sq, dim=0).detach().cpu().numpy()

                bf_fids = mixing_blocks[ih_f]["fac_ids"]
                bb_fids = mixing_blocks[ih_b]["fac_ids"]
                f_loc_map = np.array([f_fac_to_loc[int(bf_fids[c])] for c in f_cols_act_np], dtype=np.int32)
                b_loc_map = np.array([b_fac_to_loc[int(bb_fids[c])] for c in b_cols_act_np], dtype=np.int32)
                two_jb_val = int(mixing_blocks[ih_b]["two_j"])

                if qk_mode_final == 3 and cbo_gpu is not None:
                    # Exact QK_CB (3) Coulomb-Born GPU contraction (ionization.c:1425-1466 + PrintCITable:7115-7128)
                    cbo_orb = torch.zeros((n_orb, 4), dtype=torch.float64, device=dev)
                    for k_i in range(n_orb):
                        nk_i = int(n_arr[k_i])
                        kl_i = int(kl_arr[k_i])
                        if 1 <= nk_i <= 6 and 0 <= kl_i < nk_i:
                            cbo_orb[k_i] = cbo_gpu[((nk_i - 1) * nk_i) // 2 + kl_i]
                    par_t = ((_PI * 0.5) / te_chan.unsqueeze(1)) * torch.matmul(A_sq.T, cbo_orb)  # (C, 4)
                    x_u = usr_eg_t_ci.unsqueeze(0) / te_chan.unsqueeze(1)
                    if int(usr_egrid_type) == 1:
                        x_u = x_u + 1.0
                    inv_x = 1.0 / x_u
                    d_u = 1.0 - inv_x
                    c_u = d_u * inv_x
                    str_t = (
                        par_t[:, 0:1] * torch.log(x_u)
                        + par_t[:, 1:2] * (d_u * d_u)
                        + par_t[:, 2:3] * c_u
                        + par_t[:, 3:4] * (c_u * inv_x)
                    )
                    be_t = (te_chan + bte) / bms
                    a_t = (usr_eg_t_ci.unsqueeze(0) + be_t.unsqueeze(1)) if int(usr_egrid_type) == 1 else usr_eg_t_ci.unsqueeze(0)
                    a_t = a_t * (1.0 + 0.5 * FINE_STRUCTURE_CONST2 * a_t)
                    xs_t = (AREA_AU20 / (2.0 * a_t * float(two_jb_val + 1))) * str_t

                    fi_np = fi_nz.detach().cpu().numpy()
                    bi_np = bi_nz.detach().cpu().numpy()
                    sb_b_loc_list.append(b_loc_map[bi_np])
                    sb_f_loc_list.append(f_loc_map[fi_np])
                    sb_te_list.append(te_chan.detach().cpu().numpy())
                    sb_nkl_list.append(kl_arr[dom_idx].astype(np.int32))
                    sb_cb_par_list.append(par_t.detach().cpu().numpy())
                    sb_cb_str_list.append(str_t.detach().cpu().numpy())
                    sb_cb_xs_list.append(xs_t.detach().cpu().numpy())
                    continue

                if rqe_uniq_gpu is not None:
                    pq_p = np.frombuffer(blk["pair_p_bytes"], dtype=np.int32).astype(np.int64)
                    pq_q = np.frombuffer(blk["pair_q_bytes"], dtype=np.int32).astype(np.int64)
                    pq_qk = np.frombuffer(blk["pair_qk_idx_bytes"], dtype=np.int32).astype(np.int64)
                    p_t = torch.as_tensor(pq_p, dtype=torch.long, device=dev)
                    q_t = torch.as_tensor(pq_q, dtype=torch.long, device=dev)
                    sc_t = torch.as_tensor(np.where(pq_p == pq_q, 1.0, 2.0), dtype=torch.float64, device=dev)
                    qk_idx_t = torch.as_tensor(pq_qk, dtype=torch.long, device=dev)
                    rqe_t = rqe_uniq_gpu[:, 0, :].index_select(0, qk_idx_t).contiguous()
                else:
                    p_list = [int(t[0]) for t in rqe_pairs]
                    q_list = [int(t[1]) for t in rqe_pairs]
                    scale_list = [1.0 if p == q else 2.0 for p, q in zip(p_list, q_list)]
                    rqe_stack = np.stack(
                        [np.frombuffer(t[2], dtype=np.float64).copy() for t in rqe_pairs], axis=0
                    )  # (n_pairs, n_eg)

                    p_t = torch.as_tensor(p_list, dtype=torch.long, device=dev)
                    q_t = torch.as_tensor(q_list, dtype=torch.long, device=dev)
                    sc_t = torch.as_tensor(scale_list, dtype=torch.float64, device=dev)
                    rqe_t = torch.from_numpy(rqe_stack).to(device=dev, dtype=torch.float64)

                # Contract both tq (n_blk_chan, n_eg) and cmax (n_blk_chan,) on GPU
                ch_step = max(1, 4_000_000 // max(1, n_pairs))
                tq_all = torch.zeros((n_blk_chan, n_eg), dtype=torch.float64, device=dev)
                cmax_all = torch.zeros((n_blk_chan,), dtype=torch.float64, device=dev)
                for cs in range(0, n_blk_chan, ch_step):
                    ce = min(cs + ch_step, n_blk_chan)
                    Ac = A_chan[:, cs:ce]
                    w_pq = sc_t.unsqueeze(1) * Ac[p_t] * Ac[q_t]  # (n_pairs, nc)
                    cmax_all[cs:ce] = w_pq.sum(dim=0)
                    tq_all[cs:ce] = torch.einsum("pc,pe->ce", w_pq, rqe_t)

                # BoundFreeOS filters channels with tq[:, 0] <= 0.0 (matching continuum.py:443)
                tq_pos = tq_all[:, 0] > 0.0
                if not torch.any(tq_pos):
                    continue
                tq_pos_np = tq_pos.detach().cpu().numpy()

                fi_np = fi_nz.detach().cpu().numpy()[tq_pos_np]
                bi_np = bi_nz.detach().cpu().numpy()[tq_pos_np]
                dom_k = dom_idx[tq_pos_np]

                sb_b_loc_list.append(b_loc_map[bi_np])
                sb_f_loc_list.append(f_loc_map[fi_np])
                sb_te_list.append(te_chan[tq_pos].detach().cpu().numpy())
                sb_eb0_list.append(eb0_arr[dom_k].astype(np.float64))
                sb_nq_list.append(n_arr[dom_k].astype(np.int32))
                sb_nkl_list.append(kl_arr[dom_k].astype(np.int32))
                sb_kb0_list.append(kb_arr[dom_k].astype(np.int32))
                sb_2jb_list.append(np.full(fi_np.shape[0], two_jb_val, dtype=np.int32))
                sb_cmax_list.append(cmax_all[tq_pos].detach().cpu().numpy())
                sb_tq_list.append(tq_all[tq_pos].detach().cpu().numpy())

            if use_cuda:
                torch.cuda.synchronize(dev)
            timings["gpu_gemm_and_tq_s"] += time.perf_counter() - t1

            if sb_b_loc_list:
                b_sb = np.concatenate(sb_b_loc_list).astype(np.int32)
                f_sb = np.concatenate(sb_f_loc_list).astype(np.int32)
                te_sb = np.concatenate(sb_te_list).astype(np.float64)
                n_ch = b_sb.shape[0]
                usr_eg_ev_np = np.asarray(usr_egrid_list, dtype=np.float64) * HARTREE_EV
                eg_sb = np.broadcast_to(usr_eg_ev_np[None, :], (n_ch, n_usr)).copy()

                if qk_mode_final == 3:
                    kl_sb = np.concatenate(sb_nkl_list).astype(np.int32)
                    par_sb = np.vstack(sb_cb_par_list).astype(np.float64)
                    str_sb = np.vstack(sb_cb_str_list).astype(np.float64)
                    xs_sb = np.vstack(sb_cb_xs_list).astype(np.float64)
                else:
                    eb0_sb = np.concatenate(sb_eb0_list).astype(np.float64)
                    nq_sb = np.concatenate(sb_nq_list).astype(np.int32)
                    nkl_sb = np.concatenate(sb_nkl_list).astype(np.int32)
                    kb0_sb = np.concatenate(sb_kb0_list).astype(np.int32)
                    two_jb_sb = np.concatenate(sb_2jb_list).astype(np.int32)
                    cmax_sb = np.concatenate(sb_cmax_list).astype(np.float64)
                    tq_sb = np.ascontiguousarray(np.vstack(sb_tq_list), dtype=np.float64)
                    kl_sb = (nq_sb * 1000 + nkl_sb).astype(np.int32)

                    t2 = time.perf_counter()
                    str_b, par_b, xs_b = bridge.finalize_ci_channels(
                        int(qk_mode_ci),
                        egrid_list,
                        usr_egrid_list,
                        int(usr_egrid_type),
                        float(bte),
                        float(bms),
                        te_sb.tobytes(),
                        eb0_sb.tobytes(),
                        nq_sb.tobytes(),
                        nkl_sb.tobytes(),
                        kb0_sb.tobytes(),
                        two_jb_sb.tobytes(),
                        cmax_sb.tobytes(),
                        tq_sb.tobytes(),
                    )
                    timings["finalize_bed_svd_s"] += time.perf_counter() - t2

                    str_sb = np.frombuffer(str_b, dtype=np.float64).reshape(n_ch, n_usr).copy()
                    par_sb = np.frombuffer(par_b, dtype=np.float64).reshape(n_ch, 4).copy()
                    xs_sb = np.frombuffer(xs_b, dtype=np.float64).reshape(n_ch, n_usr).copy()

                if _referee_hook is not None:
                    _referee_hook(
                        sb_i,
                        bound_levels.fac_id[b_sb],
                        free_levels.fac_id[f_sb],
                        te_sb,
                        kl_sb,
                        par_sb,
                        str_sb,
                        usr_egrid_list,
                    )

                out_b_idx.append(b_sb)
                out_f_idx.append(f_sb)
                out_eth.append(te_sb)
                out_kl.append(kl_sb)
                out_par.append(par_sb)
                out_eg.append(eg_sb)
                out_str.append(str_sb)
                out_xs.append(xs_sb)

            if need_ci_cleanup:
                bridge.cleanup_ci_subband(0, prev_gauge, prev_mode)

        has_uta_ci = bool(np.any(bound_levels.is_uta[b_mask]) or np.any(free_levels.is_uta[f_mask]))
        pure_uta_ci = bool(
            has_uta_ci
            and not np.any(~bound_levels.is_uta[b_mask])
            and not np.any(~free_levels.is_uta[f_mask])
        )
        if has_uta_ci:
            uta_ci_sbs = (
                [(0.999 * emin_glob, 1.001 * emax_glob)]
                if pure_uta_ci
                else list(subbands)
            )
            for e0, e1 in uta_ci_sbs:
                if pure_uta_ci:
                    emin_sb, emax_sb, k_sb = e0, e1, n_pos
                else:
                    emin_sb, emax_sb, k_sb = _subband_stats(e_b_all, e_f_all, e0, e1)
                if k_sb == 0:
                    continue
                b_cand, f_cand = _collect_uta_directed_pairs(bound_levels, b_mask, free_levels, f_mask, e0, e1)
                if b_cand.size == 0:
                    continue
                tu0 = time.perf_counter()
                (
                    qk_m_u,
                    _usr_t_u,
                    n_usr_u,
                    b_veg,
                    b_vidx,
                    b_vkl,
                    b_vpar,
                    b_vstr,
                    b_vxs,
                ) = bridge.compute_ci_uta_subband(
                    np.ascontiguousarray(bound_levels.fac_id[b_cand], dtype=np.int32).tobytes(),
                    np.ascontiguousarray(free_levels.fac_id[f_cand], dtype=np.int32).tobytes(),
                    float(emin_sb),
                    float(emax_sb),
                    float(emax0_ha),
                    int(k_sb),
                    int(bound_levels.nele),
                    1 if pure_uta_ci else 0,
                )
                bridge.cleanup_ci_subband(0, prev_gauge, prev_mode)
                timings["prep_cpu_s"] += time.perf_counter() - tu0
                timings["build_ci_Z_and_qk_s"] += time.perf_counter() - tu0
                qk_mode_final = int(qk_m_u)
                n_usr_final = int(n_usr_u)
                vidx = np.frombuffer(b_vidx, dtype=np.int32)
                if vidx.size > 0:
                    b_k = b_cand[vidx]
                    f_k = f_cand[vidx]
                    eth_k = free_levels.energy_ha[f_k] - bound_levels.energy_ha[b_k]
                    nk = vidx.size
                    out_b_idx.append(b_k.astype(np.int32))
                    out_f_idx.append(f_k.astype(np.int32))
                    out_eth.append(eth_k.astype(np.float64))
                    out_kl.append(np.frombuffer(b_vkl, dtype=np.int32).copy())
                    out_par.append(np.frombuffer(b_vpar, dtype=np.float64).reshape(nk, 4).copy())
                    out_eg.append(np.frombuffer(b_veg, dtype=np.float64).reshape(nk, int(n_usr_u)).copy())
                    out_str.append(np.frombuffer(b_vstr, dtype=np.float64).reshape(nk, int(n_usr_u)).copy())
                    out_xs.append(np.frombuffer(b_vxs, dtype=np.float64).reshape(nk, int(n_usr_u)).copy())
    finally:
        bridge.cleanup_ci_subband(1, prev_gauge, prev_mode)

    if out_b_idx:
        b_all = np.concatenate(out_b_idx).astype(np.int32)
        f_all = np.concatenate(out_f_idx).astype(np.int32)
        eth_all = np.concatenate(out_eth).astype(np.float64)
        kl_all = np.concatenate(out_kl).astype(np.int32)
        par_all = np.vstack(out_par).astype(np.float64)
        eg_all = np.vstack(out_eg).astype(np.float64)
        str_all = np.vstack(out_str).astype(np.float64)
        xs_all = np.vstack(out_xs).astype(np.float64)
        if has_uta_ci and b_all.size > 1:
            order = np.lexsort((f_all, b_all))
            b_all = b_all[order]
            f_all = f_all[order]
            eth_all = eth_all[order]
            kl_all = kl_all[order]
            par_all = par_all[order]
            eg_all = eg_all[order]
            str_all = str_all[order]
            xs_all = xs_all[order]
    else:
        b_all = f_all = kl_all = np.empty(0, dtype=np.int32)
        eth_all = np.empty(0, dtype=np.float64)
        par_all = np.empty((0, 4), dtype=np.float64)
        eg_all = str_all = xs_all = np.empty((0, n_usr_final), dtype=np.float64)

    te_grid_np: Optional[np.ndarray] = None
    ups_np: Optional[np.ndarray] = None
    if te_grid_ev is not None:
        te_grid_np = np.asarray(te_grid_ev, dtype=np.float64)
        if use_cuda:
            torch.cuda.synchronize(dev)
        tm0 = time.perf_counter()
        if b_all.size > 0:
            ups_t = fold_ci_maxwell_torch(
                e_knots_ev=torch.as_tensor(eg_all, dtype=torch.float64, device=dev),
                omega_ci_knots=torch.as_tensor(str_all, dtype=torch.float64, device=dev),
                ip_ev=torch.as_tensor(eth_all * HARTREE_EV, dtype=torch.float64, device=dev),
                Te_ev=torch.as_tensor(te_grid_np, dtype=torch.float64, device=dev),
                ci_params=torch.as_tensor(par_all, dtype=torch.float64, device=dev),
                include_boltzmann=False,
            )
            if use_cuda:
                torch.cuda.synchronize(dev)
            ups_np = ups_t.detach().cpu().numpy()
        else:
            ups_np = np.empty((0, te_grid_np.shape[0]), dtype=np.float64)
        timings["gpu_maxwell_fold_s"] = time.perf_counter() - tm0

    timings["total_ci_s"] = time.perf_counter() - t_total0
    timings["n_channels"] = float(b_all.shape[0])

    return (
        CITableData(
            nele_bound=bound_levels.nele,
            nele_free=free_levels.nele,
            qk_mode=qk_mode_final,
            bound_idx=b_all,
            free_idx=f_all,
            bound_fac_id=bound_levels.fac_id[b_all].astype(np.int32) if b_all.size else np.empty(0, dtype=np.int32),
            free_fac_id=free_levels.fac_id[f_all].astype(np.int32) if f_all.size else np.empty(0, dtype=np.int32),
            eth_ha=eth_all,
            kl=kl_all,
            ci_params=par_all,
            e_grid_ev=eg_all,
            strength=str_all,
            cs_ci_20cm2=xs_all,
            te_grid_ev=te_grid_np,
            upsilon=ups_np,
        ),
        timings,
    )
