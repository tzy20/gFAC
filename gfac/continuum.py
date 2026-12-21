"""fac2.continuum — Stage-2 GPU O(N^3) factorized bound-free RR/PI and Auger AI kernels.

Replaces FAC's O(N^4) pair-by-pair BoundFreeOS (AngularZFreeBound) and AutoionizeRate
(AngularZxZFreeBound + AngularZFreeBound) loops with:
  1. Exact TE_MIN_MAX = 0.5 threshold/Auger sub-band partitioning matching FAC SaveRecRR0 & SaveAI0.
  2. Exact in-band level & nonzero-basis-row compaction (skipping dead symmetry blocks and
     basis rows with identically zero mixing weight in [e0, e1) — 0 precision loss).
  3. OpenMP multi-core pre-solving of continuum Dirac orbitals & Slater/Qk radial integrals.
  4. Exact 1/2/3/4-point uvip3p.f interpolation (Special Cases 1, 2, 3 — strictly linear in y,
     including exact endpoint linear tangent extrapolation).
  5. Batched GPU float64 GEMM contractions:
       - RR/PI: A = C_f_act^T @ Z_act @ C_b_act  over K distinct bound orbitals per (ih_f, ih_b)
       - AI:    P = C_f_act^T @ W_act @ C_b_act  over (n_egrid * nkappaf) partial-wave planes
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from gfac._loader import load_fac_and_bridge
from gfac.radial_gpu import GpuRadialContext, is_radial_cuda_available
from gfac.schema import (
    AITableData,
    HARTREE_EV,
    LevelTable,
    RATE_AU,
    RRTableData,
    TE_MIN_MAX,
)


def _uvip3p_exact_1to4(
    x: torch.Tensor,
    xgrid: Sequence[float],
    Y: torch.Tensor,
) -> torch.Tensor:
    """Exact PyTorch replica of fac/toms/uvip3p.f Special Cases 1, 2, 3 (ND in {1, 2, 3, 4}).

    Strictly linear in Y along dim=0 (shape `(ND, *spatial)`), where `x` broadcasts
    against `*spatial`. Matches both interior polynomial interpolation (linear / quadratic /
    cubic Lagrange) and endpoint linear tangent extrapolation from `uvip3p.f:435-500`.
    """
    nd = len(xgrid)
    if nd == 1:
        return Y[0].expand(torch.broadcast_shapes(x.shape, Y.shape[1:]))

    x0 = float(xgrid[0])
    xx = x - x0
    y0 = Y[0]

    if nd == 2:
        x1 = float(xgrid[1]) - x0
        y1 = Y[1] - y0
        a1 = y1 / x1
        return y0 + a1 * xx

    if nd == 3:
        x1 = float(xgrid[1]) - x0
        x2 = float(xgrid[2]) - x0
        y1 = Y[1] - y0
        y2 = Y[2] - y0
        xdlt = x1 * x2 * (x2 - x1)
        a1 = (x2 * x2 * y1 - x1 * x1 * y2) / xdlt
        a2 = (x1 * y2 - x2 * y1) / xdlt
        a12 = 2.0 * a2 * x2 + a1
        val_lo = y0 + a1 * xx
        val_mid = y0 + xx * (a1 + xx * a2)
        val_hi = y0 + y2 + a12 * (xx - x2)
        return torch.where(xx <= 0.0, val_lo, torch.where(xx < x2, val_mid, val_hi))

    if nd == 4:
        x1 = float(xgrid[1]) - x0
        x2 = float(xgrid[2]) - x0
        x3 = float(xgrid[3]) - x0
        y1 = Y[1] - y0
        y2 = Y[2] - y0
        y3 = Y[3] - y0
        xdlt = x1 * x2 * x3 * (x2 - x1) * (x3 - x2) * (x3 - x1)
        a1 = (
            ((x2 * x3) ** 2) * (x3 - x2) * y1
            + ((x3 * x1) ** 2) * (x1 - x3) * y2
            + ((x1 * x2) ** 2) * (x2 - x1) * y3
        ) / xdlt
        a2 = (
            x2 * x3 * (x2 * x2 - x3 * x3) * y1
            + x3 * x1 * (x3 * x3 - x1 * x1) * y2
            + x1 * x2 * (x1 * x1 - x2 * x2) * y3
        ) / xdlt
        a3 = (
            x2 * x3 * (x3 - x2) * y1
            + x3 * x1 * (x1 - x3) * y2
            + x1 * x2 * (x2 - x1) * y3
        ) / xdlt
        a13 = (3.0 * a3 * x3 + 2.0 * a2) * x3 + a1
        val_lo = y0 + a1 * xx
        val_mid = y0 + xx * (a1 + xx * (a2 + xx * a3))
        val_hi = y0 + y3 + a13 * (xx - x3)
        return torch.where(xx <= 0.0, val_lo, torch.where(xx < x3, val_mid, val_hi))

    raise ValueError(f"_uvip3p_exact_1to4 expects ND in {{1,2,3,4}}, got {nd}")


def _build_subbands(emin_global: float, emax_global: float) -> List[Tuple[float, float]]:
    """Mirror FAC SaveRecRR0 / SaveAI0 TE_MIN_MAX sub-band boundaries [e0, e1)."""
    c = 1.0 / TE_MIN_MAX  # 2.0
    pts = [emin_global]
    e = c * emin_global
    while e < emax_global:
        pts.append(e)
        e *= c
    pts.append(emax_global)

    bands: List[Tuple[float, float]] = []
    e0 = emin_global * 0.999
    for idx in range(1, len(pts)):
        e1 = pts[idx] * (1.001 if idx == len(pts) - 1 else 1.0)
        bands.append((e0, e1))
        e0 = e1
    return bands


def _minmax_positive_diff(e_low: np.ndarray, e_high: np.ndarray) -> Tuple[float, float, int]:
    """Exact global min/max positive difference (e_high - e_low > 0) and pair count in O(N log N)."""
    if e_low.size == 0 or e_high.size == 0:
        return 0.0, 0.0, 0
    lo_s = np.sort(e_low)
    hi_s = np.sort(e_high)
    emax = float(hi_s[-1] - lo_s[0])
    if emax <= 0.0:
        return 0.0, 0.0, 0
    counts = np.searchsorted(lo_s, hi_s, side="left")
    total_pos = int(np.sum(counts))
    if total_pos == 0:
        return 0.0, 0.0, 0
    valid = counts > 0
    diffs = hi_s[valid] - lo_s[counts[valid] - 1]
    diffs = diffs[diffs > 0.0]
    emin = float(np.min(diffs)) if diffs.size > 0 else emax
    return emin, emax, total_pos


def _subband_stats(
    e_low: np.ndarray, e_high: np.ndarray, e0: float, e1: float
) -> Tuple[float, float, int]:
    """Exact (emin, emax, count) of pairs (l, h) with e0 <= (e_high[h] - e_low[l]) < e1."""
    lo_s = np.sort(e_low)
    hi_s = np.sort(e_high)
    idx_left = np.searchsorted(lo_s, hi_s - e1, side="right")
    idx_right = np.searchsorted(lo_s, hi_s - e0, side="right")
    cnt = idx_right - idx_left
    k_pairs = int(np.sum(np.maximum(cnt, 0)))
    if k_pairs == 0:
        return 0.0, 0.0, 0
    valid = cnt > 0
    emin = float(np.min(hi_s[valid] - lo_s[idx_right[valid] - 1]))
    emax = float(np.max(hi_s[valid] - lo_s[idx_left[valid]]))
    return emin, emax, k_pairs


def _collect_uta_directed_pairs(
    lo_levels: LevelTable,
    lo_mask: np.ndarray,
    hi_levels: LevelTable,
    hi_mask: np.ndarray,
    e0: float,
    e1: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return local index arrays (lo_idx, hi_idx) where (is_uta[lo] | is_uta[hi]) and e0 <= E_hi - E_lo < e1."""
    lo_act = np.where(lo_mask)[0]
    hi_act = np.where(hi_mask)[0]
    if lo_act.size == 0 or hi_act.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    lo_uta = lo_levels.is_uta[lo_act]
    hi_uta = hi_levels.is_uta[hi_act]
    if not (np.any(lo_uta) or np.any(hi_uta)):
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    out_l: List[np.ndarray] = []
    out_h: List[np.ndarray] = []
    for sub_lo_mask, sub_hi_mask in ((lo_uta, np.ones(hi_act.size, dtype=bool)), (~lo_uta, hi_uta)):
        l_sub = lo_act[sub_lo_mask]
        h_sub = hi_act[sub_hi_mask]
        if l_sub.size == 0 or h_sub.size == 0:
            continue
        el = lo_levels.energy_ha[l_sub]
        eh = hi_levels.energy_ha[h_sub]
        ord_l = np.argsort(el)
        el_s = el[ord_l]
        l_s = l_sub[ord_l]
        left = np.searchsorted(el_s, eh - e1, side="right")
        right = np.searchsorted(el_s, eh - e0, side="right")
        for j_h in np.where(right > left)[0]:
            seg = l_s[left[j_h]:right[j_h]]
            out_l.append(seg.astype(np.int32))
            out_h.append(np.full(seg.size, h_sub[j_h], dtype=np.int32))
    if not out_l:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return np.concatenate(out_l), np.concatenate(out_h)


def _partition_levels_by_iham(
    levels: LevelTable,
    mixing_blocks: Dict[int, Dict[str, object]],
    groups: Optional[Sequence[str]],
) -> Tuple[np.ndarray, Dict[int, int], Dict[int, np.ndarray]]:
    nlev = levels.n_levels
    if groups is None:
        mask = np.ones(nlev, dtype=bool)
    else:
        gset = set(groups)
        mask = np.array([g in gset for g in levels.group_name], dtype=bool)
    fac_to_local = {int(fid): idx for idx, fid in enumerate(levels.fac_id)}
    by_iham: Dict[int, np.ndarray] = {}
    for ih, blk in mixing_blocks.items():
        fids = blk["fac_ids"]
        locals_arr = np.array([fac_to_local.get(int(f), -1) for f in fids], dtype=np.int32)
        cols = np.where((locals_arr >= 0) & mask[np.maximum(locals_arr, 0)])[0]
        if cols.size > 0:
            by_iham[ih] = cols.astype(np.int64)
    return mask, fac_to_local, by_iham


def _contract_3d_gpu(
    C_f: torch.Tensor,  # (nf, nl_f)
    op: torch.Tensor,   # (P, nf, nb)
    C_b: torch.Tensor,  # (nb, nl_b)
) -> torch.Tensor:
    """Compute M[p] = C_f^T @ op[p] @ C_b -> (P, nl_f, nl_b) with optimal parenthesization."""
    nf, nl_f = C_f.shape
    nb, nl_b = C_b.shape
    cost_right = nf * nb * nl_b + nl_f * nf * nl_b
    cost_left = nl_f * nf * nb + nl_f * nb * nl_b
    if cost_right <= cost_left:
        tmp = torch.matmul(op, C_b)                       # (P, nf, nl_b)
        return torch.matmul(C_f.T.unsqueeze(0), tmp)      # (P, nl_f, nl_b)
    tmp = torch.matmul(C_f.T.unsqueeze(0), op)            # (P, nl_f, nb)
    return torch.matmul(tmp, C_b)                         # (P, nl_f, nl_b)


def _select_active_compact_pairs(
    f_by_ih: Dict[int, np.ndarray],
    b_by_ih: Dict[int, np.ndarray],
    mixing_blocks: Dict[int, Dict[str, object]],
    e0: float,
    e1: float,
    diff_sign: int,  # +1 for RR (E_f - E_b), -1 for AI (E_b - E_f)
    dev: torch.device,
) -> Tuple[
    List[Tuple[int, int, bytes, bytes]],
    Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
]:
    """Exact in-band symmetry-block & nonzero-basis-row compaction (zero precision loss).

    For each (ih_f, ih_b) pair:
      1. Skip completely if ZERO level pairs satisfy e0 <= dE < e1.
      2. Restrict columns to only active in-band levels (f_cols_act, b_cols_act).
      3. Restrict basis rows to only rows with max(|C[:, active_cols]|) > 0.
    """
    c_tasks: List[Tuple[int, int, bytes, bytes]] = []
    meta_map: Dict[
        Tuple[int, int],
        Tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ] = {}

    for ih_f, f_cols_np in sorted(f_by_ih.items()):
        bf_blk = mixing_blocks[ih_f]
        f_cols_t = torch.as_tensor(f_cols_np, dtype=torch.long, device=dev)
        e_f_all = bf_blk["energy_ha"][f_cols_t]
        ef_min, ef_max = float(e_f_all.min().item()), float(e_f_all.max().item())

        for ih_b, b_cols_np in sorted(b_by_ih.items()):
            bb_blk = mixing_blocks[ih_b]
            b_cols_t = torch.as_tensor(b_cols_np, dtype=torch.long, device=dev)
            e_b_all = bb_blk["energy_ha"][b_cols_t]
            eb_min, eb_max = float(e_b_all.min().item()), float(e_b_all.max().item())

            # Fast O(1) bounding-box rejection
            if diff_sign > 0:
                if (ef_max - eb_min) < e0 or (ef_min - eb_max) >= e1:
                    continue
                de_full = e_f_all.unsqueeze(1) - e_b_all.unsqueeze(0)
            else:
                if (eb_max - ef_min) < e0 or (eb_min - ef_max) >= e1:
                    continue
                de_full = e_b_all.unsqueeze(0) - e_f_all.unsqueeze(1)

            in_band_full = (de_full >= e0) & (de_full < e1)
            if not torch.any(in_band_full):
                continue

            f_act_idx = torch.nonzero(in_band_full.any(dim=1), as_tuple=True)[0]
            b_act_idx = torch.nonzero(in_band_full.any(dim=0), as_tuple=True)[0]
            f_cols_act_t = f_cols_t[f_act_idx]
            b_cols_act_t = b_cols_t[b_act_idx]

            C_f_sub = bf_blk["C"][:, f_cols_act_t]  # (nb_f, nl_f_act)
            C_b_sub = bb_blk["C"][:, b_cols_act_t]  # (nb_b, nl_b_act)

            f_nz_rows_t = torch.nonzero(C_f_sub.abs().max(dim=1).values > 0.0, as_tuple=True)[0]
            b_nz_rows_t = torch.nonzero(C_b_sub.abs().max(dim=1).values > 0.0, as_tuple=True)[0]
            if f_nz_rows_t.numel() == 0 or b_nz_rows_t.numel() == 0:
                continue

            f_rows_np = f_nz_rows_t.detach().cpu().numpy().astype(np.int32)
            b_rows_np = b_nz_rows_t.detach().cpu().numpy().astype(np.int32)
            f_cols_act_np = f_cols_np[f_act_idx.detach().cpu().numpy()]
            b_cols_act_np = b_cols_np[b_act_idx.detach().cpu().numpy()]

            C_f_comp = C_f_sub[f_nz_rows_t].contiguous()
            C_b_comp = C_b_sub[b_nz_rows_t].contiguous()
            de_act = de_full[f_act_idx][:, b_act_idx]
            in_band_act = in_band_full[f_act_idx][:, b_act_idx]

            c_tasks.append((ih_f, ih_b, f_rows_np.tobytes(), b_rows_np.tobytes()))
            meta_map[(ih_f, ih_b)] = (
                f_cols_act_np, b_cols_act_np, C_f_comp, C_b_comp,
                de_act, in_band_act, f_nz_rows_t,
            )

    return c_tasks, meta_map


def compute_rr_gpu(
    bound_levels: LevelTable,
    free_levels: LevelTable,
    mixing_blocks: Dict[int, Dict[str, object]],
    bound_groups: Optional[Sequence[str]] = None,
    free_groups: Optional[Sequence[str]] = None,
    multipole: int = -1,
    device: str = "cuda",
    gpu_radial: bool = True,
    gpu_continua: bool = True,
    radial_ctx: Optional[GpuRadialContext] = None,
    _referee_hook=None,
) -> Tuple[RRTableData, Dict[str, float]]:
    """Compute bound-free photoionization / radiative recombination (RR) channels on GPU."""
    _, bridge = load_fac_and_bridge()
    dev = torch.device(device)
    use_cuda = dev.type == "cuda"
    use_gpu_rad = bool(gpu_radial and use_cuda)
    rctx: Optional[GpuRadialContext] = None
    if use_gpu_rad:
        rctx = radial_ctx if radial_ctx is not None else GpuRadialContext(bridge, device=dev)
    timings: Dict[str, float] = {
        "build_unmixed_Z_and_qk_s": 0.0,
        "prep_cpu_s": 0.0,
        "gpu_radial_s": 0.0,
        "gpu_gemm_and_tq_s": 0.0,
        "finalize_fit_and_xs_s": 0.0,
    }
    t_total0 = time.perf_counter()

    b_mask, b_fac_to_loc, b_by_ih = _partition_levels_by_iham(bound_levels, mixing_blocks, bound_groups)
    f_mask, f_fac_to_loc, f_by_ih = _partition_levels_by_iham(free_levels, mixing_blocks, free_groups)

    e_b_all = bound_levels.energy_ha[b_mask]
    e_f_all = free_levels.energy_ha[f_mask]
    emin_glob, emax_glob, n_pos = _minmax_positive_diff(e_b_all, e_f_all)
    if n_pos == 0 or emax_glob <= 0.0:
        empty = RRTableData(
            nele_bound=bound_levels.nele,
            nele_free=free_levels.nele,
            multipole=int(multipole),
            qk_mode=2,
            bound_idx=np.empty(0, dtype=np.int32),
            free_idx=np.empty(0, dtype=np.int32),
            bound_fac_id=np.empty(0, dtype=np.int32),
            free_fac_id=np.empty(0, dtype=np.int32),
            eth_ha=np.empty(0, dtype=np.float64),
            kl=np.empty(0, dtype=np.int32),
            fit_params=np.empty((0, 4), dtype=np.float64),
            pe_grid_ev=np.empty((0, 0), dtype=np.float64),
            osc_strength=np.empty((0, 0), dtype=np.float64),
            cs_pi_20cm2=np.empty((0, 0), dtype=np.float64),
            cs_rr_20cm2=np.empty((0, 0), dtype=np.float64),
        )
        return empty, {"total_rr_s": 0.0, "n_channels": 0.0}

    emax0_ha = 0.5 * (emin_glob + emax_glob) * 8.0
    subbands = _build_subbands(emin_glob, emax_glob)

    out_b_idx: List[np.ndarray] = []
    out_f_idx: List[np.ndarray] = []
    out_eth: List[np.ndarray] = []
    out_kl: List[np.ndarray] = []
    out_fit: List[np.ndarray] = []
    out_pe: List[np.ndarray] = []
    out_rqu: List[np.ndarray] = []
    out_pi: List[np.ndarray] = []
    out_rr: List[np.ndarray] = []
    qk_mode_final = 2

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

    batch_rr_items: Optional[List[Tuple[Dict[str, object], torch.Tensor]]] = None
    if rctx is not None and _referee_hook is None and len(active_sbs) > 1:
        t_b0 = time.perf_counter()
        batch_res = rctx.run_rr_subbands_batch_gpu(
            [(ct, float(emn), float(emx), int(ks)) for (_, emn, emx, ks, ct, _) in active_sbs],
            int(multipole),
            float(emax0_ha),
            int(bound_levels.nele),
            gpu_continua=bool(gpu_continua),
        )
        if batch_res is not None:
            batch_rr_items, rt_batch = batch_res
            timings["prep_cpu_s"] += float(rt_batch["prep_cpu_s"])
            timings["gpu_radial_s"] += float(rt_batch["gpu_radial_s"])
            timings["build_unmixed_Z_and_qk_s"] += time.perf_counter() - t_b0

    for idx_sb, (sb_i, emin_sb, emax_sb, k_sb, c_tasks, meta_map) in enumerate(active_sbs):
        need_subband_cleanup = True
        rqe_uniq_gpu: Optional[torch.Tensor] = None
        if batch_rr_items is not None:
            prep_d, rqe_uniq_gpu = batch_rr_items[idx_sb]
            qk_mode_eff = int(prep_d["qk_mode_eff"])
            te_set = int(prep_d["te_set"])
            e_set = int(prep_d["e_set"])
            usr_set = int(prep_d["usr_set"])
            tegrid_list = prep_d["tegrid_list"]
            egrid_list = prep_d["egrid_list"]
            usr_egrid_list = prep_d["usr_egrid_list"]
            usr_eg_type = int(prep_d["usr_egrid_type"])
            z_blocks = prep_d["blocks"]
            need_subband_cleanup = False
        else:
            t_c0 = time.perf_counter()
            gpu_rr_res = None
            if rctx is not None:
                gpu_rr_res = rctx.run_rr_subband_gpu(
                    c_tasks, int(multipole), float(emin_sb), float(emax_sb),
                    float(emax0_ha), int(k_sb), int(bound_levels.nele),
                    gpu_continua=bool(gpu_continua),
                )
            if gpu_rr_res is not None:
                prep_d, rqe_uniq_gpu, rt_rr = gpu_rr_res
                qk_mode_eff = int(prep_d["qk_mode_eff"])
                te_set = int(prep_d["te_set"])
                e_set = int(prep_d["e_set"])
                usr_set = int(prep_d["usr_set"])
                tegrid_list = prep_d["tegrid_list"]
                egrid_list = prep_d["egrid_list"]
                usr_egrid_list = prep_d["usr_egrid_list"]
                usr_eg_type = int(prep_d["usr_egrid_type"])
                z_blocks = prep_d["blocks"]
                timings["prep_cpu_s"] += float(rt_rr["prep_cpu_s"])
                timings["gpu_radial_s"] += float(rt_rr["gpu_radial_s"])
                timings["build_unmixed_Z_and_qk_s"] += time.perf_counter() - t_c0
            else:
                (
                    qk_mode_eff, te_set, e_set, usr_set,
                    tegrid_list, egrid_list, usr_egrid_list,
                    _eg_type, usr_eg_type, z_blocks,
                ) = bridge.prep_and_build_rr_subband(
                    c_tasks, int(multipole), float(emin_sb), float(emax_sb),
                    float(emax0_ha), int(k_sb), int(bound_levels.nele),
                )
                dt_cpu = time.perf_counter() - t_c0
                timings["prep_cpu_s"] += dt_cpu
                timings["build_unmixed_Z_and_qk_s"] += dt_cpu
        qk_mode_final = int(qk_mode_eff)
        n_te = len(tegrid_list)
        n_eg = len(egrid_list)
        n_usr = len(usr_egrid_list)

        try:
            if use_cuda:
                torch.cuda.synchronize(dev)
            t_g0 = time.perf_counter()

            sb_b_list: List[np.ndarray] = []
            sb_f_list: List[np.ndarray] = []
            sb_eb_list: List[np.ndarray] = []
            sb_eb0_list: List[np.ndarray] = []
            sb_nq_list: List[np.ndarray] = []
            sb_nkl_list: List[np.ndarray] = []
            sb_tq_list: List[np.ndarray] = []

            for blk in z_blocks:
                ih_f = int(blk["ih_f"])
                ih_b = int(blk["ih_b"])
                nf = int(blk["nf"])
                nb = int(blk["nb"])
                n_orb = int(blk["n_orb"])
                if rqe_uniq_gpu is not None:
                    n_pairs = int(blk["n_pairs"])
                    if n_orb == 0 or n_pairs == 0:
                        continue
                    pq_p = np.frombuffer(blk["pair_p_bytes"], dtype=np.int32).astype(np.int64)
                    pq_q = np.frombuffer(blk["pair_q_bytes"], dtype=np.int32).astype(np.int64)
                    pq_qk = np.frombuffer(blk["pair_qk_idx_bytes"], dtype=np.int32).astype(np.int64)
                    diag_orbs_np = np.unique(pq_p[pq_p == pq_q])
                    if diag_orbs_np.size == 0:
                        continue
                else:
                    rqe_pairs = blk["rqe_pairs"]
                    if not rqe_pairs:
                        continue
                    pq_p = np.array([p for p, _, _ in rqe_pairs], dtype=np.int64)
                    pq_q = np.array([q for _, q, _ in rqe_pairs], dtype=np.int64)
                    pq_qk = np.empty(0, dtype=np.int64)
                    diag_orbs_np = np.unique(pq_p[pq_p == pq_q])
                    if diag_orbs_np.size == 0:
                        continue

                f_cols_act_np, b_cols_act_np, C_f, C_b, eb_mat, in_band, _ = meta_map[(ih_f, ih_b)]
                bf_blk = mixing_blocks[ih_f]
                bb_blk = mixing_blocks[ih_b]

                Z_np = np.frombuffer(blk["Z_bytes"], dtype=np.float64).reshape(n_orb, nf, nb)
                Z_t = torch.from_numpy(Z_np.copy()).to(device=dev, dtype=torch.float64)

                # Exact O(N^3) compact GPU batched contraction
                A = _contract_3d_gpu(C_f, Z_t, C_b)  # (n_orb, nl_f_act, nl_b_act)

                diag_idx_t = torch.as_tensor(diag_orbs_np, dtype=torch.long, device=dev)
                A_diag_sq = A[diag_idx_t] * A[diag_idx_t]
                max_diag_sq, argmax_d = A_diag_sq.max(dim=0)

                active = in_band & (max_diag_sq > 0.0)
                if not torch.any(active):
                    continue

                fi_sub, bi_sub = torch.nonzero(active, as_tuple=True)
                eb_v = eb_mat[fi_sub, bi_sub]
                A_v = A[:, fi_sub, bi_sub]

                dom_orb = diag_idx_t[argmax_d[fi_sub, bi_sub]].detach().cpu().numpy()
                n_arr = np.frombuffer(blk["n_arr"], dtype=np.int32)
                kl_arr = np.frombuffer(blk["kl_arr"], dtype=np.int32)
                eb0_arr = np.frombuffer(blk["eb0_arr"], dtype=np.float64)

                pq_w = np.where(pq_p == pq_q, 1.0, 2.0)
                if rqe_uniq_gpu is not None:
                    qk_idx_t = torch.as_tensor(pq_qk, dtype=torch.long, device=dev)
                    rqe_t = rqe_uniq_gpu.index_select(0, qk_idx_t).permute(1, 0, 2).contiguous()
                else:
                    rqe_stack = np.stack(
                        [np.frombuffer(rb, dtype=np.float64).reshape(n_te, n_eg) for _, _, rb in rqe_pairs],
                        axis=0,
                    )
                    rqe_t = torch.from_numpy(np.ascontiguousarray(rqe_stack.transpose(1, 0, 2))).to(
                        device=dev, dtype=torch.float64
                    )
                p_t = torch.as_tensor(pq_p, dtype=torch.long, device=dev)
                q_t = torch.as_tensor(pq_q, dtype=torch.long, device=dev)
                w_t = torch.as_tensor(pq_w, dtype=torch.float64, device=dev)

                ang_pq = w_t.unsqueeze(1) * A_v[p_t] * A_v[q_t]
                tq_te = torch.einsum("pc,tpe->tce", ang_pq, rqe_t)
                tq_v = _uvip3p_exact_1to4(eb_v.unsqueeze(1), tegrid_list, tq_te)

                pos_tq = tq_v[:, 0] > 0.0
                if not torch.any(pos_tq):
                    continue
                pos_np = pos_tq.detach().cpu().numpy()

                f_loc_map = np.array([f_fac_to_loc[int(bf_blk["fac_ids"][c])] for c in f_cols_act_np], dtype=np.int32)
                b_loc_map = np.array([b_fac_to_loc[int(bb_blk["fac_ids"][c])] for c in b_cols_act_np], dtype=np.int32)
                fi_np = fi_sub.detach().cpu().numpy()[pos_np]
                bi_np = bi_sub.detach().cpu().numpy()[pos_np]
                dom_np = dom_orb[pos_np]

                sb_f_list.append(f_loc_map[fi_np])
                sb_b_list.append(b_loc_map[bi_np])
                sb_eb_list.append(eb_v[pos_tq].detach().cpu().numpy())
                sb_eb0_list.append(eb0_arr[dom_np].copy())
                sb_nq_list.append(n_arr[dom_np].copy())
                sb_nkl_list.append(kl_arr[dom_np].copy())
                sb_tq_list.append(tq_v[pos_tq].detach().cpu().numpy())

            if use_cuda:
                torch.cuda.synchronize(dev)
            timings["gpu_gemm_and_tq_s"] += time.perf_counter() - t_g0

            if sb_b_list:
                b_idx_sb = np.concatenate(sb_b_list).astype(np.int32)
                f_idx_sb = np.concatenate(sb_f_list).astype(np.int32)
                eb_sb = np.ascontiguousarray(np.concatenate(sb_eb_list), dtype=np.float64)
                eb0_sb = np.ascontiguousarray(np.concatenate(sb_eb0_list), dtype=np.float64)
                nq_sb = np.ascontiguousarray(np.concatenate(sb_nq_list), dtype=np.int32)
                nkl_sb = np.ascontiguousarray(np.concatenate(sb_nkl_list), dtype=np.int32)
                tq_sb = np.ascontiguousarray(np.concatenate(sb_tq_list, axis=0), dtype=np.float64)
                two_jb_sb = np.ascontiguousarray(bound_levels.two_j[b_idx_sb], dtype=np.int32)
                two_jf_sb = np.ascontiguousarray(free_levels.two_j[f_idx_sb], dtype=np.int32)

                t_fit0 = time.perf_counter()
                b_rqu, b_pi, b_rr, b_fit = bridge.finalize_rr_channels(
                    int(qk_mode_eff), egrid_list, usr_egrid_list, int(usr_eg_type),
                    eb_sb.tobytes(), eb0_sb.tobytes(), nq_sb.tobytes(), nkl_sb.tobytes(),
                    two_jb_sb.tobytes(), two_jf_sb.tobytes(), tq_sb.tobytes(),
                )
                timings["finalize_fit_and_xs_s"] += time.perf_counter() - t_fit0

                n_ch_sb = b_idx_sb.shape[0]
                rqu_sb = np.frombuffer(b_rqu, dtype=np.float64).reshape(n_ch_sb, n_usr).copy()
                pi_sb = np.frombuffer(b_pi, dtype=np.float64).reshape(n_ch_sb, n_usr).copy()
                rr_sb = np.frombuffer(b_rr, dtype=np.float64).reshape(n_ch_sb, n_usr).copy()
                fit_sb = np.frombuffer(b_fit, dtype=np.float64).reshape(n_ch_sb, 4).copy()
                kl_sb = (nq_sb * 1000 + nkl_sb).astype(np.int32)
                pe_row = np.asarray(usr_egrid_list, dtype=np.float64) * HARTREE_EV
                pe_sb = np.broadcast_to(pe_row[None, :], (n_ch_sb, n_usr)).copy()

                if _referee_hook is not None:
                    _referee_hook(
                        sb_i, b_idx_sb, f_idx_sb, eb_sb, kl_sb, rqu_sb, pi_sb, fit_sb, n_usr
                    )

                out_b_idx.append(b_idx_sb)
                out_f_idx.append(f_idx_sb)
                out_eth.append(eb_sb)
                out_kl.append(kl_sb)
                out_fit.append(fit_sb)
                out_pe.append(pe_sb)
                out_rqu.append(rqu_sb)
                out_pi.append(pi_sb)
                out_rr.append(rr_sb)
        finally:
            if need_subband_cleanup:
                reset_grids = 1 if (not te_set and not e_set and not usr_set) else 0
                bridge.cleanup_rec_subband(reset_grids)

    has_uta_rr = bool(np.any(bound_levels.is_uta[b_mask]) or np.any(free_levels.is_uta[f_mask]))
    pure_uta_rr = bool(
        has_uta_rr
        and not np.any(~bound_levels.is_uta[b_mask])
        and not np.any(~free_levels.is_uta[f_mask])
    )
    if has_uta_rr:
        uta_rr_sbs = (
            [(0.999 * emin_glob, 1.001 * emax_glob)]
            if pure_uta_rr
            else list(subbands)
        )
        for e0, e1 in uta_rr_sbs:
            if pure_uta_rr:
                emin_sb, emax_sb, k_sb = e0, e1, n_pos
            else:
                emin_sb, emax_sb, k_sb = _subband_stats(e_b_all, e_f_all, e0, e1)
            if k_sb == 0:
                continue
            b_cand, f_cand = _collect_uta_directed_pairs(bound_levels, b_mask, free_levels, f_mask, e0, e1)
            if b_cand.size == 0:
                continue
            t_u0 = time.perf_counter()
            (
                qk_m_u,
                _usr_t_u,
                n_usr_u,
                b_vpe,
                b_vidx,
                b_vkl,
                b_vfit,
                b_vrqu,
                b_vpi,
                b_vrr,
            ) = bridge.compute_rr_uta_subband(
                np.ascontiguousarray(bound_levels.fac_id[b_cand], dtype=np.int32).tobytes(),
                np.ascontiguousarray(free_levels.fac_id[f_cand], dtype=np.int32).tobytes(),
                int(multipole),
                float(emin_sb),
                float(emax_sb),
                float(emax0_ha),
                int(k_sb),
                int(bound_levels.nele),
                1 if pure_uta_rr else 0,
            )
            bridge.cleanup_rec_subband(0)
            timings["prep_cpu_s"] += time.perf_counter() - t_u0
            qk_mode_final = int(qk_m_u)
            vidx = np.frombuffer(b_vidx, dtype=np.int32)
            if vidx.size > 0:
                b_keep = b_cand[vidx]
                f_keep = f_cand[vidx]
                eb_keep = free_levels.energy_ha[f_keep] - bound_levels.energy_ha[b_keep]
                n_k = vidx.size
                out_b_idx.append(b_keep.astype(np.int32))
                out_f_idx.append(f_keep.astype(np.int32))
                out_eth.append(eb_keep.astype(np.float64))
                out_kl.append(np.frombuffer(b_vkl, dtype=np.int32).copy())
                out_fit.append(np.frombuffer(b_vfit, dtype=np.float64).reshape(n_k, 4).copy())
                out_pe.append(np.frombuffer(b_vpe, dtype=np.float64).reshape(n_k, int(n_usr_u)).copy())
                out_rqu.append(np.frombuffer(b_vrqu, dtype=np.float64).reshape(n_k, int(n_usr_u)).copy())
                out_pi.append(np.frombuffer(b_vpi, dtype=np.float64).reshape(n_k, int(n_usr_u)).copy())
                out_rr.append(np.frombuffer(b_vrr, dtype=np.float64).reshape(n_k, int(n_usr_u)).copy())

    bridge.cleanup_rec_subband(1)

    if out_b_idx:
        b_all = np.concatenate(out_b_idx)
        f_all = np.concatenate(out_f_idx)
        eth_all = np.concatenate(out_eth)
        kl_all = np.concatenate(out_kl)
        fit_all = np.concatenate(out_fit, axis=0)
        pe_all = np.concatenate(out_pe, axis=0)
        rqu_all = np.concatenate(out_rqu, axis=0)
        pi_all = np.concatenate(out_pi, axis=0)
        rr_all = np.concatenate(out_rr, axis=0)

        order = np.lexsort((b_all, f_all))
        b_all = b_all[order]
        f_all = f_all[order]
        eth_all = eth_all[order]
        kl_all = kl_all[order]
        fit_all = fit_all[order]
        pe_all = pe_all[order]
        rqu_all = rqu_all[order]
        pi_all = pi_all[order]
        rr_all = rr_all[order]
    else:
        b_all = np.empty(0, dtype=np.int32)
        f_all = np.empty(0, dtype=np.int32)
        eth_all = np.empty(0, dtype=np.float64)
        kl_all = np.empty(0, dtype=np.int32)
        fit_all = np.empty((0, 4), dtype=np.float64)
        pe_all = np.empty((0, 0), dtype=np.float64)
        rqu_all = np.empty((0, 0), dtype=np.float64)
        pi_all = np.empty((0, 0), dtype=np.float64)
        rr_all = np.empty((0, 0), dtype=np.float64)

    timings["total_rr_s"] = time.perf_counter() - t_total0
    timings["n_subbands"] = float(len(subbands))
    timings["n_channels"] = float(b_all.shape[0])

    rr_data = RRTableData(
        nele_bound=int(bound_levels.nele),
        nele_free=int(free_levels.nele),
        multipole=int(multipole),
        qk_mode=int(qk_mode_final),
        bound_idx=b_all,
        free_idx=f_all,
        bound_fac_id=bound_levels.fac_id[b_all] if b_all.size else np.empty(0, dtype=np.int32),
        free_fac_id=free_levels.fac_id[f_all] if f_all.size else np.empty(0, dtype=np.int32),
        eth_ha=eth_all,
        kl=kl_all,
        fit_params=fit_all,
        pe_grid_ev=pe_all,
        osc_strength=rqu_all,
        cs_pi_20cm2=pi_all,
        cs_rr_20cm2=rr_all,
    )
    return rr_data, timings


def compute_ai_gpu(
    bound_levels: LevelTable,
    free_levels: LevelTable,
    mixing_blocks: Dict[int, Dict[str, object]],
    bound_groups: Optional[Sequence[str]] = None,
    free_groups: Optional[Sequence[str]] = None,
    ai_cut: float = 0.0,
    device: str = "cuda",
    gpu_radial: bool = True,
    gpu_continua: bool = True,
    radial_ctx: Optional[GpuRadialContext] = None,
    _referee_hook=None,
) -> Tuple[AITableData, Dict[str, float]]:
    """Compute Auger autoionization (AI) rates on GPU via compact active O(N^3) batched GEMM."""
    _, bridge = load_fac_and_bridge()
    dev = torch.device(device)
    use_cuda = dev.type == "cuda"
    use_gpu_rad = bool(use_cuda and gpu_radial and is_radial_cuda_available(dev))
    rctx: Optional[GpuRadialContext] = None
    if use_gpu_rad:
        rctx = radial_ctx if radial_ctx is not None else GpuRadialContext(bridge, device=dev)
    timings: Dict[str, float] = {
        "build_unmixed_W_s": 0.0,
        "prep_cpu_s": 0.0,
        "gpu_radial_s": 0.0,
        "gpu_gemm_and_rate_s": 0.0,
    }
    t_total0 = time.perf_counter()

    b_mask, b_fac_to_loc, b_by_ih = _partition_levels_by_iham(bound_levels, mixing_blocks, bound_groups)
    f_mask, f_fac_to_loc, f_by_ih = _partition_levels_by_iham(free_levels, mixing_blocks, free_groups)

    e_b_all = bound_levels.energy_ha[b_mask]
    e_f_all = free_levels.energy_ha[f_mask]
    emin_glob, emax_glob, n_pos = _minmax_positive_diff(e_f_all, e_b_all)
    if n_pos == 0 or emax_glob <= 0.0:
        empty = AITableData(
            nele_bound=bound_levels.nele,
            nele_free=free_levels.nele,
            bound_idx=np.empty(0, dtype=np.int32),
            free_idx=np.empty(0, dtype=np.int32),
            bound_fac_id=np.empty(0, dtype=np.int32),
            free_fac_id=np.empty(0, dtype=np.int32),
            de_ha=np.empty(0, dtype=np.float64),
            rate_s=np.empty(0, dtype=np.float64),
        )
        return empty, {"total_ai_s": 0.0, "n_channels": 0.0}

    subbands = _build_subbands(emin_glob, emax_glob)
    out_b_idx: List[np.ndarray] = []
    out_f_idx: List[np.ndarray] = []
    out_de: List[np.ndarray] = []
    out_rate: List[np.ndarray] = []

    for sb_i, (e0, e1) in enumerate(subbands):
        emin_sb, emax_sb, k_sb = _subband_stats(e_f_all, e_b_all, e0, e1)
        if k_sb == 0:
            continue

        c_tasks, meta_map = _select_active_compact_pairs(
            f_by_ih, b_by_ih, mixing_blocks, e0, e1, diff_sign=-1, dev=dev
        )
        if not c_tasks:
            continue

        t_c0 = time.perf_counter()
        gpu_ai_res = None
        if rctx is not None:
            gpu_ai_res = rctx.run_ai_subband_gpu(
                c_tasks, float(emin_sb), float(emax_sb), int(k_sb), int(bound_levels.nele),
                gpu_continua=bool(gpu_continua),
            )
        if gpu_ai_res is not None:
            e_set, n_eg, egrid_list, w_blocks, rt_ai = gpu_ai_res
            timings["prep_cpu_s"] += float(rt_ai["prep_cpu_s"])
            timings["gpu_radial_s"] += float(rt_ai["gpu_radial_s"])
            timings["build_unmixed_W_s"] += time.perf_counter() - t_c0
        else:
            e_set, n_eg, egrid_list, w_blocks = bridge.prep_and_build_ai_subband(
                c_tasks, float(emin_sb), float(emax_sb), int(k_sb), int(bound_levels.nele)
            )
            dt_cpu = time.perf_counter() - t_c0
            timings["prep_cpu_s"] += dt_cpu
            timings["build_unmixed_W_s"] += dt_cpu
        log_egrid = [float(np.log(x)) for x in egrid_list]

        try:
            if use_cuda:
                torch.cuda.synchronize(dev)
            t_g0 = time.perf_counter()

            sb_b_list: List[np.ndarray] = []
            sb_f_list: List[np.ndarray] = []
            sb_de_list: List[np.ndarray] = []
            sb_rt_list: List[np.ndarray] = []

            for ih_f, ih_b, nf, nb, nkappaf, j1_b, _j2_f, w_bytes in w_blocks:
                f_cols_act_np, b_cols_act_np, C_f, C_b, de_mat, in_band, _ = meta_map[(ih_f, ih_b)]
                bf_blk = mixing_blocks[ih_f]
                bb_blk = mixing_blocks[ih_b]

                n_planes = n_eg * nkappaf
                W_np = np.frombuffer(w_bytes, dtype=np.float64).reshape(n_planes, nf, nb)
                W_t = torch.from_numpy(W_np.copy()).to(device=dev, dtype=torch.float64)

                # Compact O(N^3) batched GPU contraction across all (n_eg * nkappaf) planes
                P_flat = _contract_3d_gpu(C_f, W_t, C_b)
                fi_sub, bi_sub = torch.nonzero(in_band, as_tuple=True)
                de_v = de_mat[fi_sub, bi_sub]
                log_e_v = torch.log(de_v)

                P_act = P_flat[:, fi_sub, bi_sub].reshape(n_eg, nkappaf, -1)
                p_interp = _uvip3p_exact_1to4(log_e_v.unsqueeze(0), log_egrid, P_act)
                rate_s = (4.0 * RATE_AU / (float(j1_b) + 1.0)) * (p_interp * p_interp).sum(dim=0)

                keep = rate_s > 0.0
                if ai_cut > 0.0:
                    keep = keep & (rate_s >= ai_cut)
                if not torch.any(keep):
                    continue

                keep_np = keep.detach().cpu().numpy()
                f_loc_map = np.array([f_fac_to_loc[int(bf_blk["fac_ids"][c])] for c in f_cols_act_np], dtype=np.int32)
                b_loc_map = np.array([b_fac_to_loc[int(bb_blk["fac_ids"][c])] for c in b_cols_act_np], dtype=np.int32)
                fi_np = fi_sub.detach().cpu().numpy()[keep_np]
                bi_np = bi_sub.detach().cpu().numpy()[keep_np]

                sb_f_list.append(f_loc_map[fi_np])
                sb_b_list.append(b_loc_map[bi_np])
                sb_de_list.append(de_v[keep].detach().cpu().numpy())
                sb_rt_list.append(rate_s[keep].detach().cpu().numpy())

            if use_cuda:
                torch.cuda.synchronize(dev)
            timings["gpu_gemm_and_rate_s"] += time.perf_counter() - t_g0

            if sb_b_list:
                b_sb = np.concatenate(sb_b_list).astype(np.int32)
                f_sb = np.concatenate(sb_f_list).astype(np.int32)
                de_sb = np.concatenate(sb_de_list).astype(np.float64)
                rt_sb = np.concatenate(sb_rt_list).astype(np.float64)

                if _referee_hook is not None:
                    _referee_hook(sb_i, b_sb, f_sb, de_sb, rt_sb)

                out_b_idx.append(b_sb)
                out_f_idx.append(f_sb)
                out_de.append(de_sb)
                out_rate.append(rt_sb)
        finally:
            bridge.cleanup_rec_subband(0 if e_set else 1)

    has_uta_ai = bool(np.any(bound_levels.is_uta[b_mask]) or np.any(free_levels.is_uta[f_mask]))
    pure_uta_ai = bool(
        has_uta_ai
        and not np.any(~bound_levels.is_uta[b_mask])
        and not np.any(~free_levels.is_uta[f_mask])
    )
    if has_uta_ai:
        uta_ai_sbs = (
            [(0.999 * emin_glob, 1.001 * emax_glob)]
            if pure_uta_ai
            else list(subbands)
        )
        for e0, e1 in uta_ai_sbs:
            if pure_uta_ai:
                emin_sb, emax_sb, k_sb = e0, e1, n_pos
            else:
                emin_sb, emax_sb, k_sb = _subband_stats(e_f_all, e_b_all, e0, e1)
            if k_sb == 0:
                continue
            f_cand, b_cand = _collect_uta_directed_pairs(free_levels, f_mask, bound_levels, b_mask, e0, e1)
            if b_cand.size == 0:
                continue
            t_u0 = time.perf_counter()
            b_vidx, b_vrt = bridge.compute_ai_uta_subband(
                np.ascontiguousarray(bound_levels.fac_id[b_cand], dtype=np.int32).tobytes(),
                np.ascontiguousarray(free_levels.fac_id[f_cand], dtype=np.int32).tobytes(),
                float(emin_sb),
                float(emax_sb),
                int(k_sb),
                int(bound_levels.nele),
                float(ai_cut / RATE_AU),
                1 if pure_uta_ai else 0,
            )
            bridge.cleanup_rec_subband(0)
            timings["prep_cpu_s"] += time.perf_counter() - t_u0
            vidx = np.frombuffer(b_vidx, dtype=np.int32)
            if vidx.size > 0:
                b_keep = b_cand[vidx]
                f_keep = f_cand[vidx]
                de_keep = bound_levels.energy_ha[b_keep] - free_levels.energy_ha[f_keep]
                out_b_idx.append(b_keep.astype(np.int32))
                out_f_idx.append(f_keep.astype(np.int32))
                out_de.append(de_keep.astype(np.float64))
                out_rate.append(np.frombuffer(b_vrt, dtype=np.float64).copy())

    bridge.cleanup_rec_subband(1)

    if out_b_idx:
        b_all = np.concatenate(out_b_idx)
        f_all = np.concatenate(out_f_idx)
        de_all = np.concatenate(out_de)
        rt_all = np.concatenate(out_rate)
        order = np.lexsort((f_all, b_all))
        b_all = b_all[order]
        f_all = f_all[order]
        de_all = de_all[order]
        rt_all = rt_all[order]
    else:
        b_all = np.empty(0, dtype=np.int32)
        f_all = np.empty(0, dtype=np.int32)
        de_all = np.empty(0, dtype=np.float64)
        rt_all = np.empty(0, dtype=np.float64)

    timings["total_ai_s"] = time.perf_counter() - t_total0
    timings["n_subbands"] = float(len(subbands))
    timings["n_channels"] = float(b_all.shape[0])

    ai_data = AITableData(
        nele_bound=int(bound_levels.nele),
        nele_free=int(free_levels.nele),
        bound_idx=b_all,
        free_idx=f_all,
        bound_fac_id=bound_levels.fac_id[b_all] if b_all.size else np.empty(0, dtype=np.int32),
        free_fac_id=free_levels.fac_id[f_all] if f_all.size else np.empty(0, dtype=np.int32),
        de_ha=de_all,
        rate_s=rt_all,
    )
    return ai_data, timings
