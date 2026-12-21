"""fac2.transitions — Algebraically exact O(N^3) GPU factored multipole transitions.

Replaces FAC's O(N^4) pair-by-pair TRMultipole -> AngularZMix loop with:
  1. Assemble unmixed CSF multipole operator tensors D_g (naw, nb1, nb2) in C
     for FAC's exact 1/2/3-point awgrid (naw in {1, 2, 3}).
  2. Contract on GPU via float64 GEMM:
         M_g = C_1^T @ (D_g @ C_2)    for g = 0 .. naw - 1
  3. Apply exact clamped 1/2/3-point Lagrange interpolation weights matching
     FAC's uvip3p.f Special Cases 1 & 2 (exact linearity in y, < 1e-13 rel diff).
  4. Apply exact FAC OscillatorStrength formula and per-upper-level branching cut.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from gfac._loader import load_fac_and_bridge
from gfac.schema import (
    FINE_STRUCTURE_CONST,
    G_COULOMB,
    HARTREE_EV,
    M_NR,
    RATE_AU,
    LevelTable,
    TransitionTableData,
)


def _triangle(j1: int, j2: int, m2: int) -> bool:
    return (abs(j1 - j2) <= m2) and (m2 <= (j1 + j2)) and (((j1 + j2 + m2) & 1) == 0)


def _parity_allowed(p1: int, p2: int, multipole: int) -> bool:
    if multipole > 0:
        # Magnetic multipole M_k: p1 + p2 + k must be ODD (FAC: IsEven -> reject)
        return ((p1 + p2 + multipole) & 1) == 1
    # Electric multipole E_k (multipole = -k): p1 + p2 - multipole = p1 + p2 + k must be EVEN
    return ((p1 + p2 - multipole) & 1) == 0


def _lagrange_eval_clamped(
    aw: torch.Tensor,
    awgrid: Sequence[float],
    M_grid: torch.Tensor,
) -> torch.Tensor:
    """Evaluate exact clamped 1/2/3-point uvip3p interpolation on M_grid (naw, nl1, nl2).

    Matches fac/faclib/radial.c:InterpolateMultipole + fac/toms/uvip3p.f Special Cases 1 & 2:
      - naw == 1: constant M_grid[0]
      - naw == 2: clamped linear interpolation on [x0, x1]
      - naw == 3: clamped quadratic Lagrange polynomial on [x0, x1, x2]
    """
    naw = len(awgrid)
    if naw == 1:
        return M_grid[0]
    if naw == 2:
        x0, x1 = float(awgrid[0]), float(awgrid[1])
        x = aw.clamp(min=x0, max=x1)
        t = (x - x0) / (x1 - x0)
        return (1.0 - t) * M_grid[0] + t * M_grid[1]
    if naw == 3:
        x0, x1, x2 = float(awgrid[0]), float(awgrid[1]), float(awgrid[2])
        x = aw.clamp(min=x0, max=x2)
        w0 = ((x - x1) * (x - x2)) / ((x0 - x1) * (x0 - x2))
        w1 = ((x - x0) * (x - x2)) / ((x1 - x0) * (x1 - x2))
        w2 = ((x - x0) * (x - x1)) / ((x2 - x0) * (x2 - x1))
        return w0 * M_grid[0] + w1 * M_grid[1] + w2 * M_grid[2]
    raise ValueError(f"Expected naw in {{1, 2, 3}} from FAC SetAWGrid, got {naw}")


def compute_transitions_gpu(
    levels: LevelTable,
    mixing_blocks: Dict[int, Dict[str, object]],
    low_groups: Optional[Sequence[str]] = None,
    up_groups: Optional[Sequence[str]] = None,
    multipole: int = -1,
    gauge: int = -1,
    branching_cut: Optional[float] = None,
    device: str = "cuda",
) -> Tuple[TransitionTableData, Dict[str, float]]:
    """Compute all bound-bound radiative transitions between low_groups and up_groups on GPU.

    Parameters
    ----------
    levels : LevelTable
        Level table returned by solve_structure_gpu.
    mixing_blocks : dict
        Mixing matrices C_iham on `device`, returned by solve_structure_gpu.
    low_groups, up_groups : sequence of str or None
        Config group names for lower and upper levels. None means all groups in `levels`.
    multipole : int
        FAC multipole convention (-1=E1, +1=M1, -2=E2, +2=M2).
    gauge : int
        -1 = use active libfac gauge (default Babushkin=2), 1=Coulomb, 2=Babushkin.
    branching_cut : float or None
        None = use FAC's active GetTransitionCut() per-upper-level branching ratio filter
        (A_ul >= eps * sum_l A_ul). Set 0.0 to keep all nonzero transitions.
    device : str
        "cuda" or "cpu".
    """
    _, bridge = load_fac_and_bridge()
    dev = torch.device(device)
    use_cuda = dev.type == "cuda"
    timings: Dict[str, float] = {}

    t_total0 = time.perf_counter()
    nlev = levels.n_levels
    if low_groups is None:
        low_mask_np = np.ones(nlev, dtype=bool)
    else:
        low_set = set(low_groups)
        low_mask_np = np.array([g in low_set for g in levels.group_name], dtype=bool)

    if up_groups is None:
        up_mask_np = np.ones(nlev, dtype=bool)
    else:
        up_set = set(up_groups)
        up_mask_np = np.array([g in up_set for g in levels.group_name], dtype=bool)

    # Map native fac_id -> local 0..nlev-1 index
    fac_to_local: Dict[int, int] = {int(fid): idx for idx, fid in enumerate(levels.fac_id)}

    # Partition active lower/upper levels by iham
    low_by_iham: Dict[int, np.ndarray] = {}
    up_by_iham: Dict[int, np.ndarray] = {}
    for ih, blk in mixing_blocks.items():
        fids = blk["fac_ids"]
        locals_arr = np.array([fac_to_local.get(int(f), -1) for f in fids], dtype=np.int32)
        l_cols = np.where((locals_arr >= 0) & low_mask_np[np.maximum(locals_arr, 0)])[0]
        u_cols = np.where((locals_arr >= 0) & up_mask_np[np.maximum(locals_arr, 0)])[0]
        if l_cols.size > 0:
            low_by_iham[ih] = l_cols.astype(np.int64)
        if u_cols.size > 0:
            up_by_iham[ih] = u_cols.astype(np.int64)

    # Compute exact emin_ha, emax_ha matching FAC SaveTransition (all positive dE pairs)
    e_low_all = levels.energy_ha[low_mask_np]
    e_up_all = levels.energy_ha[up_mask_np]
    if e_low_all.size == 0 or e_up_all.size == 0:
        empty = TransitionTableData(
            multipole=multipole, gauge=gauge, mode=0,
            lower_idx=np.empty(0, dtype=np.int32),
            upper_idx=np.empty(0, dtype=np.int32),
            lower_fac_id=np.empty(0, dtype=np.int32),
            upper_fac_id=np.empty(0, dtype=np.int32),
            de_ha=np.empty(0, dtype=np.float64),
            strength=np.empty(0, dtype=np.float64),
            gf=np.empty(0, dtype=np.float64),
            a_ul=np.empty(0, dtype=np.float64),
        )
        return empty, {"total_tr_s": 0.0}

    # Exact global min positive dE and max positive dE over low_mask x up_mask
    # Using sorted energies finds exact positive min dE in O(N log N) instead of O(N^2)
    e_lo_sorted = np.sort(e_low_all)
    e_up_sorted = np.sort(e_up_all)
    emax_ha = float(e_up_sorted[-1] - e_lo_sorted[0])
    if emax_ha <= 0.0:
        empty = TransitionTableData(
            multipole=multipole, gauge=gauge, mode=0,
            lower_idx=np.empty(0, dtype=np.int32),
            upper_idx=np.empty(0, dtype=np.int32),
            lower_fac_id=np.empty(0, dtype=np.int32),
            upper_fac_id=np.empty(0, dtype=np.int32),
            de_ha=np.empty(0, dtype=np.float64),
            strength=np.empty(0, dtype=np.float64),
            gf=np.empty(0, dtype=np.float64),
            a_ul=np.empty(0, dtype=np.float64),
        )
        return empty, {"total_tr_s": 0.0}

    # For each e_u in e_up_sorted, find largest e_l < e_u
    pos = np.searchsorted(e_lo_sorted, e_up_sorted, side="left") - 1
    valid_pos = pos >= 0
    if not np.any(valid_pos):
        emin_ha = emax_ha
    else:
        diffs = e_up_sorted[valid_pos] - e_lo_sorted[pos[valid_pos]]
        diffs = diffs[diffs > 0.0]
        emin_ha = float(np.min(diffs)) if diffs.size > 0 else emax_ha

    # Enumerate selection-rule-allowed (ih1, ih2) pairs that actually have positive dE
    m2 = 2 * abs(multipole)
    ih_pairs: List[Tuple[int, int]] = []
    for ih1, l_cols in sorted(low_by_iham.items()):
        b1 = mixing_blocks[ih1]
        p1, j1 = int(b1["parity"]), int(b1["two_j"])
        e1_min = float(b1["energy_ha"][l_cols].min().item())
        for ih2, u_cols in sorted(up_by_iham.items()):
            b2 = mixing_blocks[ih2]
            p2, j2 = int(b2["parity"]), int(b2["two_j"])
            if j1 == 0 and j2 == 0:
                continue
            if not _triangle(j1, j2, m2):
                continue
            if not _parity_allowed(p1, p2, multipole):
                continue
            e2_max = float(b2["energy_ha"][u_cols].max().item())
            if e2_max <= e1_min:
                continue
            ih_pairs.append((ih1, ih2))

    # 1. C bridge: build unmixed CSF multipole operator tensors D[naw, nb1, nb2]
    t_c0 = time.perf_counter()
    if ih_pairs:
        naw, awgrid, gauge_used, mode_used, fac_tr_cut, d_blocks = bridge.build_unmixed_tr_operators(
            ih_pairs, int(multipole), int(gauge), float(emin_ha), float(emax_ha)
        )
    else:
        naw, awgrid, d_blocks = 1, [0.5 * (emin_ha + emax_ha) * FINE_STRUCTURE_CONST], []
        gauge_used, mode_used, fac_tr_cut = 2, 1, 0.0
    timings["build_unmixed_D_s"] = time.perf_counter() - t_c0

    has_uta_tr = bool(np.any(levels.is_uta[low_mask_np]) or np.any(levels.is_uta[up_mask_np]))
    uta_payload = None
    if has_uta_tr:
        t_u0 = time.perf_counter()
        low_fids_np = np.ascontiguousarray(levels.fac_id[low_mask_np], dtype=np.int32)
        up_fids_np = np.ascontiguousarray(levels.fac_id[up_mask_np], dtype=np.int32)
        uta_payload = bridge.compute_tr_uta_pairs(
            low_fids_np.tobytes(),
            up_fids_np.tobytes(),
            int(multipole),
            int(gauge),
            float(emin_ha),
            float(emax_ha),
        )
        gauge_used, mode_used, fac_tr_cut = int(uta_payload[0]), int(uta_payload[1]), float(uta_payload[2])
        timings["uta_tr_c_s"] = time.perf_counter() - t_u0

    eps_cut = float(fac_tr_cut) if branching_cut is None else float(branching_cut)
    # Match radial.c:8449 — Coulomb velocity gauge divides FR multipole by aw = alpha * dE
    apply_coulomb_aw_div = (
        (gauge_used == G_COULOMB)
        and (multipole < 0)
        and not (mode_used == M_NR and multipole != 1)
    )

    if use_cuda:
        torch.cuda.synchronize(dev)
    t_g0 = time.perf_counter()

    # Track per-upper-level total radiative decay rate (in atomic units ga/(2J+1))
    # for exact FAC branching-ratio filtering (transition.c:1474)
    upper_trd_au = torch.zeros(nlev, dtype=torch.float64, device=dev)
    cand_lo: List[torch.Tensor] = []
    cand_up: List[torch.Tensor] = []
    cand_de: List[torch.Tensor] = []
    cand_s: List[torch.Tensor] = []
    cand_gf: List[torch.Tensor] = []
    cand_a_au: List[torch.Tensor] = []
    cand_uta_de: List[torch.Tensor] = []
    cand_uta_sd: List[torch.Tensor] = []
    cand_uta_sc: List[torch.Tensor] = []
    cand_is_uta: List[torch.Tensor] = []

    m2_minus_2 = m2 - 2
    inv_m2p1 = 1.0 / (m2 + 1.0)

    for ih1, ih2, nb1, nb2, d_bytes in d_blocks:
        b1 = mixing_blocks[ih1]
        b2 = mixing_blocks[ih2]
        l_cols_np = low_by_iham[ih1]
        u_cols_np = up_by_iham[ih2]

        l_cols_t = torch.as_tensor(l_cols_np, dtype=torch.long, device=dev)
        u_cols_t = torch.as_tensor(u_cols_np, dtype=torch.long, device=dev)

        C1 = b1["C"][:, l_cols_t]         # (nb1, nl1_sub)
        C2 = b2["C"][:, u_cols_t]         # (nb2, nl2_sub)
        e1 = b1["energy_ha"][l_cols_t]    # (nl1_sub,)
        e2 = b2["energy_ha"][u_cols_t]    # (nl2_sub,)
        two_j2 = int(b2["two_j"])

        D_np = np.frombuffer(d_bytes, dtype=np.float64).reshape(naw, nb1, nb2)
        D = torch.from_numpy(D_np.copy()).to(device=dev, dtype=torch.float64)

        # Exact O(N^3) GPU GEMM contraction: M[g] = C1^T @ (D[g] @ C2)
        # Choose optimal parenthesization based on dimensions
        nl1_sub = C1.shape[1]
        nl2_sub = C2.shape[1]
        if nb1 * nb2 * nl2_sub + nl1_sub * nb1 * nl2_sub <= nl1_sub * nb1 * nb2 + nl1_sub * nb2 * nl2_sub:
            tmp = torch.matmul(D, C2)                      # (naw, nb1, nl2_sub)
            M_grid = torch.matmul(C1.T.unsqueeze(0), tmp)  # (naw, nl1_sub, nl2_sub)
        else:
            tmp = torch.matmul(C1.T.unsqueeze(0), D)       # (naw, nl1_sub, nb2)
            M_grid = torch.matmul(tmp, C2)                 # (naw, nl1_sub, nl2_sub)

        de_mat = e2.unsqueeze(0) - e1.unsqueeze(1)  # (nl1_sub, nl2_sub)
        pos_mask = de_mat > 0.0
        if not torch.any(pos_mask):
            continue

        aw_mat = de_mat * FINE_STRUCTURE_CONST
        s_mat = _lagrange_eval_clamped(aw_mat, awgrid, M_grid)
        if apply_coulomb_aw_div:
            s_mat = torch.where(pos_mask, s_mat / aw_mat.clamp(min=1e-300), torch.zeros_like(s_mat))

        valid_mask = pos_mask & (s_mat != 0.0)
        if not torch.any(valid_mask):
            continue

        li_sub, ui_sub = torch.nonzero(valid_mask, as_tuple=True)
        de_v = de_mat[li_sub, ui_sub]
        s_v = s_mat[li_sub, ui_sub]
        aw_v = de_v * FINE_STRUCTURE_CONST

        # Exact FAC OscillatorStrength (dbase.c:5571-5592)
        gf_v = (s_v * s_v) * inv_m2p1 * de_v
        if m2_minus_2 != 0:
            gf_v = gf_v * torch.pow(aw_v, m2_minus_2)
        ga_v = gf_v * 2.0 * (aw_v * aw_v) * FINE_STRUCTURE_CONST
        a_au_v = ga_v / (two_j2 + 1.0)

        # Map sub-indices back to local 0..nlev-1 indices
        lo_local_map = torch.as_tensor(
            [fac_to_local[int(b1["fac_ids"][c])] for c in l_cols_np],
            dtype=torch.long,
            device=dev,
        )
        up_local_map = torch.as_tensor(
            [fac_to_local[int(b2["fac_ids"][c])] for c in u_cols_np],
            dtype=torch.long,
            device=dev,
        )
        lo_v = lo_local_map[li_sub]
        up_v = up_local_map[ui_sub]

        upper_trd_au.scatter_add_(0, up_v, a_au_v)
        cand_lo.append(lo_v)
        cand_up.append(up_v)
        cand_de.append(de_v)
        cand_s.append(s_v)
        cand_gf.append(gf_v)
        cand_a_au.append(a_au_v)
        z_v = torch.zeros_like(de_v)
        cand_uta_de.append(z_v)
        cand_uta_sd.append(z_v)
        cand_uta_sc.append(torch.ones_like(de_v))
        cand_is_uta.append(torch.zeros_like(de_v, dtype=torch.bool))

    if uta_payload is not None:
        _, _, _, b_ulo, b_uup, b_us, b_ue, b_usd, b_usc = uta_payload
        ulo_fids = np.frombuffer(b_ulo, dtype=np.int32)
        if ulo_fids.size > 0:
            uup_fids = np.frombuffer(b_uup, dtype=np.int32)
            ulo_idx = np.array([fac_to_local[int(f)] for f in ulo_fids], dtype=np.int64)
            uup_idx = np.array([fac_to_local[int(f)] for f in uup_fids], dtype=np.int64)
            us_np = np.frombuffer(b_us, dtype=np.float64).copy()
            ue_np = np.frombuffer(b_ue, dtype=np.float64).copy()
            usd_np = np.frombuffer(b_usd, dtype=np.float64).copy()
            usc_np = np.frombuffer(b_usc, dtype=np.float64).copy()

            ude_np = levels.energy_ha[uup_idx] - levels.energy_ha[ulo_idx]
            eline_np = np.where((ue_np > 0.0) & (usd_np > 0.0), ue_np, ude_np)
            uaw_np = eline_np * FINE_STRUCTURE_CONST
            ugf_np = (us_np * us_np) * inv_m2p1 * eline_np
            if m2_minus_2 != 0:
                ugf_np = ugf_np * np.power(uaw_np, m2_minus_2)
            uga_np = ugf_np * 2.0 * (uaw_np * uaw_np) * FINE_STRUCTURE_CONST
            ua_au_np = uga_np / levels.g_stat[uup_idx]

            lo_ut = torch.as_tensor(ulo_idx, dtype=torch.long, device=dev)
            up_ut = torch.as_tensor(uup_idx, dtype=torch.long, device=dev)
            a_au_ut = torch.as_tensor(ua_au_np, dtype=torch.float64, device=dev)
            upper_trd_au.scatter_add_(0, up_ut, a_au_ut)

            cand_lo.append(lo_ut)
            cand_up.append(up_ut)
            cand_de.append(torch.as_tensor(ude_np, dtype=torch.float64, device=dev))
            cand_s.append(torch.as_tensor(us_np, dtype=torch.float64, device=dev))
            cand_gf.append(torch.as_tensor(ugf_np, dtype=torch.float64, device=dev))
            cand_a_au.append(a_au_ut)
            cand_uta_de.append(torch.as_tensor((eline_np - ude_np) * HARTREE_EV, dtype=torch.float64, device=dev))
            cand_uta_sd.append(torch.as_tensor(usd_np * HARTREE_EV, dtype=torch.float64, device=dev))
            cand_uta_sc.append(torch.as_tensor(usc_np, dtype=torch.float64, device=dev))
            cand_is_uta.append(torch.ones_like(lo_ut, dtype=torch.bool))

    if cand_lo:
        lo_all = torch.cat(cand_lo)
        up_all = torch.cat(cand_up)
        de_all = torch.cat(cand_de)
        s_all = torch.cat(cand_s)
        gf_all = torch.cat(cand_gf)
        a_au_all = torch.cat(cand_a_au)
        ude_all = torch.cat(cand_uta_de)
        usd_all = torch.cat(cand_uta_sd)
        usc_all = torch.cat(cand_uta_sc)
        is_uta_all = torch.cat(cand_is_uta)

        # Exact FAC SaveTransition cut:
        #   - DLA (transition.c:1470, 1474): trd >= 1e-30 and (eps_cut <= 0 or a_au >= eps_cut * trd)
        #   - UTA (transition.c:1159-1370): SaveTransition0 writes all nonzero TRMultipoleUTA pairs
        #     without applying transition_option.eps unless caller explicitly passes branching_cut > 0.
        trd_of_up = upper_trd_au[up_all]
        keep = is_uta_all | (trd_of_up >= 1e-30)
        if eps_cut > 0.0:
            if branching_cut is None:
                keep = keep & (is_uta_all | (a_au_all >= (eps_cut * trd_of_up)))
            else:
                keep = keep & (a_au_all >= (eps_cut * trd_of_up))

        lo_keep = lo_all[keep]
        up_keep = up_all[keep]
        de_keep = de_all[keep]
        s_keep = s_all[keep]
        gf_keep = gf_all[keep]
        a_ul_keep = a_au_all[keep] * RATE_AU
        ude_keep = ude_all[keep]
        usd_keep = usd_all[keep]
        usc_keep = usc_all[keep]

        # Canonical deterministic sort by (upper_idx, lower_idx)
        sort_key = up_keep * nlev + lo_keep
        order = torch.argsort(sort_key)
        lo_np = lo_keep[order].detach().cpu().numpy().astype(np.int32)
        up_np = up_keep[order].detach().cpu().numpy().astype(np.int32)
        de_np = de_keep[order].detach().cpu().numpy().astype(np.float64)
        s_np = s_keep[order].detach().cpu().numpy().astype(np.float64)
        gf_np = gf_keep[order].detach().cpu().numpy().astype(np.float64)
        a_ul_np = a_ul_keep[order].detach().cpu().numpy().astype(np.float64)
        ude_np_out = ude_keep[order].detach().cpu().numpy().astype(np.float64)
        usd_np_out = usd_keep[order].detach().cpu().numpy().astype(np.float64)
        usc_np_out = usc_keep[order].detach().cpu().numpy().astype(np.float64)
    else:
        lo_np = np.empty(0, dtype=np.int32)
        up_np = np.empty(0, dtype=np.int32)
        de_np = np.empty(0, dtype=np.float64)
        s_np = np.empty(0, dtype=np.float64)
        gf_np = np.empty(0, dtype=np.float64)
        a_ul_np = np.empty(0, dtype=np.float64)
        ude_np_out = np.empty(0, dtype=np.float64)
        usd_np_out = np.empty(0, dtype=np.float64)
        usc_np_out = np.empty(0, dtype=np.float64)

    if use_cuda:
        torch.cuda.synchronize(dev)
    timings["gpu_gemm_and_filter_s"] = time.perf_counter() - t_g0
    timings["total_tr_s"] = time.perf_counter() - t_total0
    timings["n_iham_pairs"] = float(len(ih_pairs))
    timings["n_nonzero_D_blocks"] = float(len(d_blocks))
    timings["n_transitions"] = float(lo_np.shape[0])

    tr_data = TransitionTableData(
        multipole=int(multipole),
        gauge=int(gauge_used),
        mode=int(mode_used),
        lower_idx=lo_np,
        upper_idx=up_np,
        lower_fac_id=levels.fac_id[lo_np] if lo_np.size > 0 else np.empty(0, dtype=np.int32),
        upper_fac_id=levels.fac_id[up_np] if up_np.size > 0 else np.empty(0, dtype=np.int32),
        de_ha=de_np,
        strength=s_np,
        gf=gf_np,
        a_ul=a_ul_np,
        uta_de_ev=ude_np_out,
        uta_sdev_ev=usd_np_out,
        uta_sci=usc_np_out,
    )
    return tr_data, timings
