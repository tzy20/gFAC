#!/usr/bin/env python3
"""Stage-3 Gold (Au) M-band GPU accuracy referee & speedup benchmark: CE + CI + GPU Maxwell.

Must be run on an HPC GPU node (e.g. V100). Never run FAC locally.

Verification suites:
  1. Case A (Exact Float64 Physics Referee, SetAngZCut(0.0), Au50+ <-> Au51+ M-band):
     - GPU factorized CE vs native FAC CollisionStrength in float64 across all TE_MIN_MAX sub-bands
       (checks omega, bethe, born, de_ha; hard gate < 1e-5, target < 1e-10).
     - GPU factorized CI vs native FAC IonizeStrength in float64 across all TE_MIN_MAX sub-bands
       (checks strength, ci_params, eth_ha, dominant kl; hard gate < 1e-5, target < 1e-10).
     - Full 6-table (LEV + TR + RR + AI + CE + CI) MultiIonPackage thermodynamic closure
       (|oint dE| < 1e-13 eV), bit-exact single-file .npz round-trip, and GPU Maxwellian autograd
       differentiability w.r.t. Te.
  2. Case B (Head-to-Head Production Speedup on V100 GPU vs Stock FAC 3T):
     - Open-M-shell Gold Au50+ (3d^9 4l4l' complex, hundreds of strongly mixed levels) <-> Au51+
       under default FAC settings: compares Stock FAC (Structure + CETable + CITable + PrintTable
       ASCII + MaxwellRate on 64 Te points + Python streaming parse) vs gFAC V100 GPU
       (solve_structure + compute_ce + compute_ci + GPU Maxwell fold on 64 Te + .npz save/load),
       reporting honest per-stage wall-clock times, channel counts, disk sizes, and speedups.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

GFAC_ROOT = Path(__file__).resolve().parents[1]
if str(GFAC_ROOT) not in sys.path:
    sys.path.insert(0, str(GFAC_ROOT))

from gfac import (
    GFacSession as Fac2Session,
    IonPackage,
    MultiIonPackage,
    fold_ce_maxwell_torch,
    fold_ci_maxwell_torch,
)
from gfac.schema import HARTREE_EV


# ---------------------------------------------------------------------------
# Gold (Au50+ Cu-like <-> Au51+ Ni-like) Open-M-Shell Decks
# ---------------------------------------------------------------------------

def _au_case_a_deck() -> Tuple[List[str], List[Tuple[str, List[str]]], List[Tuple[str, List[str]]]]:
    """Compact yet strongly mixed open-M-shell Gold deck for exhaustive float64 referee + 6-table closure."""
    closed = ["1s", "2s", "2p"]
    au51_groups: List[Tuple[str, List[str]]] = [
        ("ni_g", ["3s2 3p6 3d10"]),
        ("ni_34", [
            "3s2 3p6 3d9 4s1", "3s2 3p6 3d9 4p1", "3s2 3p6 3d9 4d1", "3s2 3p6 3d9 4f1",
        ]),
    ]
    au50_groups: List[Tuple[str, List[str]]] = [
        ("cu_4", [
            "3s2 3p6 3d10 4s1", "3s2 3p6 3d10 4p1", "3s2 3p6 3d10 4d1", "3s2 3p6 3d10 4f1",
        ]),
        ("cu_34", [
            "3s2 3p6 3d9 4s2",
            "3s2 3p6 3d9 4s1 4p1", "3s2 3p6 3d9 4s1 4d1",
            "3s2 3p6 3d9 4p2",
        ]),
        ("cu_ai", [
            "3s2 3p5 3d10 4s2",
            "3s2 3p5 3d10 4s1 4p1",
        ]),
    ]
    return closed, au50_groups, au51_groups


def _au_case_b_deck() -> Tuple[List[str], List[Tuple[str, List[str]]], List[Tuple[str, List[str]]]]:
    """Production open-M-shell Gold deck (hundreds of thousands of CE & CI channels)."""
    closed = ["1s", "2s", "2p"]
    au51_groups: List[Tuple[str, List[str]]] = [
        ("ni_g", ["3s2 3p6 3d10"]),
        ("ni_34", [
            "3s2 3p6 3d9 4s1", "3s2 3p6 3d9 4p1", "3s2 3p6 3d9 4d1", "3s2 3p6 3d9 4f1",
            "3s2 3p5 3d10 4s1", "3s2 3p5 3d10 4p1", "3s2 3p5 3d10 4d1", "3s2 3p5 3d10 4f1",
        ]),
    ]
    au50_groups: List[Tuple[str, List[str]]] = [
        ("cu_4", [
            "3s2 3p6 3d10 4s1", "3s2 3p6 3d10 4p1", "3s2 3p6 3d10 4d1", "3s2 3p6 3d10 4f1",
        ]),
        ("cu_34", [
            "3s2 3p6 3d9 4s2",
            "3s2 3p6 3d9 4s1 4p1", "3s2 3p6 3d9 4s1 4d1", "3s2 3p6 3d9 4s1 4f1",
            "3s2 3p6 3d9 4p2", "3s2 3p6 3d9 4p1 4d1", "3s2 3p6 3d9 4p1 4f1",
            "3s2 3p6 3d9 4d2", "3s2 3p6 3d9 4d1 4f1", "3s2 3p6 3d9 4f2",
        ]),
    ]
    return closed, au50_groups, au51_groups


def _make_te64() -> np.ndarray:
    """64 log-spaced electron temperatures from 10 eV to 10 keV."""
    return np.geomspace(10.0, 10000.0, 64, dtype=np.float64)


# ---------------------------------------------------------------------------
# Case A: Exact Float64 Referee (CE + CI) + Full 6-Table Closure
# ---------------------------------------------------------------------------

def run_case_a_referee(device: str, omp_threads: int) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("STAGE-3 CASE A: Exact Float64 Referee (CE & CI) + 6-Table Closure")
    print("=" * 78)

    closed, au50_groups, au51_groups = _au_case_a_deck()
    g50 = [g for g, _ in au50_groups]
    g51 = [g for g, _ in au51_groups]
    te64 = _make_te64()

    sess = Fac2Session("Au", device=device, omp_threads=omp_threads)
    sess.closed(*closed)
    for gname, cfgs in au50_groups + au51_groups:
        sess.config(gname, *cfgs)
    sess.config_energy(0)
    sess.optimize_radial(["cu_4"])
    sess.config_energy(1)
    # Zero angz_cut so GPU factorized contraction is algebraically identical to FAC pair loops
    sess.set_angz_cut(0.0)

    lev_50, mix_50, t_s50 = sess.solve_structure(g50)
    lev_51, mix_51, t_s51 = sess.solve_structure(g51)
    tr_50, _ = sess.compute_transitions(lev_50, multipole=-1, branching_cut=1e-4)
    tr_51, _ = sess.compute_transitions(lev_51, multipole=-1, branching_cut=1e-4)
    rr_50_51, _ = sess.compute_rr(lev_50, lev_51, multipole=-1)
    ai_50_51, _ = sess.compute_ai(lev_50, lev_51, ai_cut=0.0)

    print(
        f"  [Structure] Au50+: {lev_50.n_levels:,} levels ({t_s50['total_structure_s']:.2f}s) | "
        f"Au51+: {lev_51.n_levels:,} levels ({t_s51['total_structure_s']:.2f}s)",
        flush=True,
    )

    # --- A1: Exact float64 CE referee hook ---
    ce_stats: Dict[str, Any] = {
        "n_checked": 0,
        "subbands_checked": 0,
        "valid_mismatches": 0,
        "max_rel_omega": 0.0,
        "median_rel_omega": 0.0,
        "max_rel_bethe": 0.0,
        "max_rel_born": 0.0,
        "max_de_err_ev": 0.0,
        "worst_channel": None,
        "_all_rel_om": [],
    }

    def _ce_hook(sb_i, lo_fids, up_fids, de_sb, bethe_sb, born_sb, omega_sb, usr_egrid):
        n_sb = lo_fids.shape[0]
        n_usr = len(usr_egrid)
        # Pick top-50 strongest + stratified sample up to 350 channels per sub-band (dipole + forbidden)
        if n_sb <= 350:
            pick = np.arange(n_sb, dtype=np.int64)
        else:
            max_om = np.max(np.abs(omega_sb), axis=1)
            top50 = np.argsort(-max_om)[:50]
            forb = np.where(bethe_sb < 0.0)[0]
            dip = np.where(bethe_sb > 0.0)[0]
            zero_b = np.where(bethe_sb == 0.0)[0]
            picks = [top50]
            for arr, quota in ((dip, 120), (zero_b, 90), (forb, 90)):
                if arr.size > 0:
                    step = max(1, arr.size // quota)
                    picks.append(arr[::step][:quota])
            pick = np.unique(np.concatenate(picks))

        b_v, b_te, b_be, b_bo, b_om = sess.bridge.eval_fac_ce_pairs(
            lo_fids[pick].tolist(), up_fids[pick].tolist(), int(n_usr)
        )
        v_ref = np.frombuffer(b_v, dtype=np.int32)
        te_ref = np.frombuffer(b_te, dtype=np.float64)
        be_ref = np.frombuffer(b_be, dtype=np.float64)
        bo_ref = np.frombuffer(b_bo, dtype=np.float64).reshape(pick.size, 2)
        om_ref = np.frombuffer(b_om, dtype=np.float64).reshape(pick.size, n_usr)

        ce_stats["valid_mismatches"] += int(np.sum(v_ref != 1))
        ok = v_ref == 1
        if not np.any(ok):
            return

        om_g = omega_sb[pick][ok]
        om_r = om_ref[ok]
        # Measure relative error on physically meaningful points (|omega| >= 1e-12)
        om_sig = np.abs(om_r) >= 1e-12
        if np.any(om_sig):
            rel_mat = np.where(om_sig, np.abs(om_g - om_r) / np.maximum(np.abs(om_r), 1e-300), 0.0)
            rel_om = rel_mat[om_sig]
            sb_max = float(np.max(rel_om))
            if sb_max > ce_stats["max_rel_omega"]:
                ce_stats["max_rel_omega"] = sb_max
                flat_i = int(np.argmax(rel_mat))
                r_i, c_i = divmod(flat_i, n_usr)
                ok_idx = np.where(ok)[0][r_i]
                pk_i = int(pick[ok_idx])
                ce_stats["worst_channel"] = {
                    "sb_i": int(sb_i),
                    "lo_fac_id": int(lo_fids[pk_i]),
                    "up_fac_id": int(up_fids[pk_i]),
                    "de_ev": float(de_sb[pk_i] * HARTREE_EV),
                    "ie": int(c_i),
                    "om_fac2": float(om_g[r_i, c_i]),
                    "om_ref": float(om_r[r_i, c_i]),
                    "bethe_fac2": float(bethe_sb[pk_i]),
                    "bethe_ref": float(be_ref[ok_idx]),
                    "rel_err": sb_max,
                }
            ce_stats["_all_rel_om"].append(rel_om)

        be_g = bethe_sb[pick][ok]
        be_r = be_ref[ok]
        be_sig = np.abs(be_r) >= 1e-12
        if np.any(be_sig):
            rel_be = np.abs(be_g[be_sig] - be_r[be_sig]) / np.abs(be_r[be_sig])
            ce_stats["max_rel_bethe"] = max(ce_stats["max_rel_bethe"], float(np.max(rel_be)))

        bo_g = born_sb[pick][ok]
        bo_r = bo_ref[ok]
        bo_sig = np.abs(bo_r) >= 1e-12
        if np.any(bo_sig):
            rel_bo = np.abs(bo_g[bo_sig] - bo_r[bo_sig]) / np.abs(bo_r[bo_sig])
            ce_stats["max_rel_born"] = max(ce_stats["max_rel_born"], float(np.max(rel_bo)))

        de_err = float(np.max(np.abs(de_sb[pick][ok] - te_ref[ok]))) * HARTREE_EV
        ce_stats["max_de_err_ev"] = max(ce_stats["max_de_err_ev"], de_err)
        ce_stats["n_checked"] += int(np.sum(ok))
        ce_stats["subbands_checked"] += 1

    ce_50, t_ce_a = sess.compute_ce(lev_50, te_grid_ev=te64, _referee_hook=_ce_hook)
    if ce_stats["_all_rel_om"]:
        ce_stats["median_rel_omega"] = float(np.median(np.concatenate(ce_stats["_all_rel_om"])))
    del ce_stats["_all_rel_om"]
    print(
        f"  [CE Referee] n_chan={ce_50.n_channels:,}, checked={ce_stats['n_checked']:,} "
        f"({ce_stats['subbands_checked']} sub-bands), max_rel_Omega={ce_stats['max_rel_omega']:.3e}, "
        f"med_rel_Omega={ce_stats['median_rel_omega']:.3e}, max_rel_Bethe={ce_stats['max_rel_bethe']:.3e}, "
        f"max_rel_Born={ce_stats['max_rel_born']:.3e}, max_dE={ce_stats['max_de_err_ev']:.3e} eV, "
        f"valid_mis={ce_stats['valid_mismatches']}",
        flush=True,
    )
    if ce_stats["worst_channel"] is not None:
        print(f"    [CE Worst] {ce_stats['worst_channel']}", flush=True)

    # --- A2: Exact float64 CI referee hook ---
    ci_stats: Dict[str, Any] = {
        "n_checked": 0,
        "subbands_checked": 0,
        "kl_mismatches": 0,
        "max_rel_strength": 0.0,
        "median_rel_strength": 0.0,
        "max_rel_params": 0.0,
        "max_eth_err_ev": 0.0,
        "_all_rel_str": [],
    }

    def _ci_hook(sb_i, b_fids, f_fids, eth_sb, kl_sb, par_sb, str_sb, usr_egrid):
        n_sb = b_fids.shape[0]
        n_usr = len(usr_egrid)
        if n_sb <= 350:
            pick = np.arange(n_sb, dtype=np.int64)
        else:
            top50 = np.argsort(-np.max(str_sb, axis=1))[:50]
            step = max(1, n_sb // 300)
            pick = np.unique(np.concatenate([top50, np.arange(0, n_sb, step)[:300]]))

        b_kl, b_te, b_par, b_str = sess.bridge.eval_fac_ci_pairs(
            b_fids[pick].tolist(), f_fids[pick].tolist(), int(n_usr)
        )
        kl_ref = np.frombuffer(b_kl, dtype=np.int32)
        te_ref = np.frombuffer(b_te, dtype=np.float64)
        par_ref = np.frombuffer(b_par, dtype=np.float64).reshape(pick.size, 4)
        str_ref = np.frombuffer(b_str, dtype=np.float64).reshape(pick.size, n_usr)

        ci_stats["kl_mismatches"] += int(np.sum(kl_sb[pick] != kl_ref))
        ok = kl_ref >= 0
        if not np.any(ok):
            return

        s_g = str_sb[pick][ok]
        s_r = str_ref[ok]
        s_sig = np.abs(s_r) >= 1e-12
        if np.any(s_sig):
            rel_s = np.abs(s_g[s_sig] - s_r[s_sig]) / np.abs(s_r[s_sig])
            ci_stats["max_rel_strength"] = max(ci_stats["max_rel_strength"], float(np.max(rel_s)))
            ci_stats["_all_rel_str"].append(rel_s)

        p_g = par_sb[pick][ok]
        p_r = par_ref[ok]
        p_sig = np.abs(p_r) >= 1e-12
        if np.any(p_sig):
            rel_p = np.abs(p_g[p_sig] - p_r[p_sig]) / np.abs(p_r[p_sig])
            ci_stats["max_rel_params"] = max(ci_stats["max_rel_params"], float(np.max(rel_p)))

        eth_err = float(np.max(np.abs(eth_sb[pick][ok] - te_ref[ok]))) * HARTREE_EV
        ci_stats["max_eth_err_ev"] = max(ci_stats["max_eth_err_ev"], eth_err)
        ci_stats["n_checked"] += int(np.sum(ok))
        ci_stats["subbands_checked"] += 1

    ci_50_51, t_ci_a = sess.compute_ci(lev_50, lev_51, te_grid_ev=te64, _referee_hook=_ci_hook)
    if ci_stats["_all_rel_str"]:
        ci_stats["median_rel_strength"] = float(np.median(np.concatenate(ci_stats["_all_rel_str"])))
    del ci_stats["_all_rel_str"]
    print(
        f"  [CI Referee] n_chan={ci_50_51.n_channels:,}, checked={ci_stats['n_checked']:,} "
        f"({ci_stats['subbands_checked']} sub-bands), max_rel_str={ci_stats['max_rel_strength']:.3e}, "
        f"med_rel_str={ci_stats['median_rel_strength']:.3e}, max_rel_params={ci_stats['max_rel_params']:.3e}, "
        f"max_eth={ci_stats['max_eth_err_ev']:.3e} eV, kl_mis={ci_stats['kl_mismatches']}",
        flush=True,
    )

    # --- A3: GPU Autograd check on real Au50+ CE & CI Upsilon(Te) ---
    dev = torch.device(device)
    n_ag = min(256, ce_50.n_channels)
    te_ag = torch.tensor(te64, dtype=torch.float64, device=dev, requires_grad=True)
    ups_ce_ag = fold_ce_maxwell_torch(
        torch.as_tensor(ce_50.e_grid_ev[:n_ag], dtype=torch.float64, device=dev),
        torch.as_tensor(ce_50.omega[:n_ag], dtype=torch.float64, device=dev),
        torch.as_tensor(ce_50.de_ev[:n_ag], dtype=torch.float64, device=dev),
        te_ag,
        bethe_b0=torch.as_tensor(ce_50.bethe[:n_ag], dtype=torch.float64, device=dev),
        born_b1=torch.as_tensor(ce_50.born[:n_ag, 0], dtype=torch.float64, device=dev),
    )
    (g_ce_te,) = torch.autograd.grad(ups_ce_ag.sum(), (te_ag,))

    n_ag_ci = min(256, ci_50_51.n_channels)
    te_ag_ci = torch.tensor(te64, dtype=torch.float64, device=dev, requires_grad=True)
    ups_ci_ag = fold_ci_maxwell_torch(
        torch.as_tensor(ci_50_51.e_grid_ev[:n_ag_ci], dtype=torch.float64, device=dev),
        torch.as_tensor(ci_50_51.strength[:n_ag_ci], dtype=torch.float64, device=dev),
        torch.as_tensor(ci_50_51.eth_ev[:n_ag_ci], dtype=torch.float64, device=dev),
        te_ag_ci,
        ci_params=torch.as_tensor(ci_50_51.ci_params[:n_ag_ci], dtype=torch.float64, device=dev),
        include_boltzmann=False,
    )
    (g_ci_te,) = torch.autograd.grad(ups_ci_ag.sum(), (te_ag_ci,))
    autograd_ok = bool(
        torch.isfinite(ups_ce_ag).all().item()
        and torch.isfinite(g_ce_te).all().item()
        and torch.isfinite(ups_ci_ag).all().item()
        and torch.isfinite(g_ci_te).all().item()
        and float(g_ci_te.abs().max().item()) > 0.0
    )
    print(f"  [GPU Autograd] dUpsilon/dTe finite & nonzero: {autograd_ok}", flush=True)

    # --- A4: Full 6-table MultiIonPackage closure + bit-exact .npz round-trip ---
    pkg_50 = IonPackage(levels=lev_50, transitions={-1: tr_50}, ce_table=ce_50)
    pkg_51 = IonPackage(levels=lev_51, transitions={-1: tr_51})
    multi = MultiIonPackage.from_ions(
        [pkg_50, pkg_51],
        rr_tables=[rr_50_51],
        ai_tables=[ai_50_51],
        ci_tables=[ci_50_51],
    )
    closure = multi.verify_thermodynamic_closure(tol_ev=1e-13)
    with tempfile.TemporaryDirectory(prefix="fac2_st3_a_") as td:
        npz_path = multi.save(Path(td) / "au_6table.npz", compressed=False)
        npz_mb = npz_path.stat().st_size / (1024.0 * 1024.0)
        reloaded = MultiIonPackage.load(npz_path)
        rt_ok = (
            np.array_equal(reloaded.ce_tables[0].omega, multi.ce_tables[0].omega)
            and np.array_equal(reloaded.ce_tables[0].upsilon, multi.ce_tables[0].upsilon)
            and np.array_equal(reloaded.ci_tables[0].strength, multi.ci_tables[0].strength)
            and np.array_equal(reloaded.ci_tables[0].upsilon, multi.ci_tables[0].upsilon)
        )

    print(
        f"  [6-Table Closure] passed={closure['passed']}, n_lev={multi.global_level_id.size:,}, "
        f"n_TR={tr_50.n_transitions + tr_51.n_transitions:,}, n_RR={closure['n_rr_checked']:,}, "
        f"n_AI={closure['n_ai_checked']:,}, n_CE={closure['n_ce_checked']:,}, "
        f"n_CI={closure['n_ci_checked']:,}, npz={npz_mb:.2f} MB, bit_exact={rt_ok}"
    )

    # Hard gates
    assert ce_stats["valid_mismatches"] == 0, f"CE valid mismatches: {ce_stats}"
    assert ce_stats["max_rel_omega"] < 1e-5, f"CE omega referee failed: {ce_stats}"
    assert ce_stats["max_rel_bethe"] < 1e-5, f"CE bethe referee failed: {ce_stats}"
    assert ce_stats["max_rel_born"] < 1e-5, f"CE born referee failed: {ce_stats}"
    assert ci_stats["kl_mismatches"] == 0, f"CI kl mismatches: {ci_stats}"
    assert ci_stats["max_rel_strength"] < 1e-5, f"CI strength referee failed: {ci_stats}"
    assert ci_stats["max_rel_params"] < 1e-5, f"CI params referee failed: {ci_stats}"
    assert closure["passed"], f"6-table closure failed: {closure}"
    assert rt_ok, "6-table .npz round-trip not bit-exact"
    assert autograd_ok, "GPU Maxwell autograd check failed"

    return {
        "n_levels_au50": lev_50.n_levels,
        "n_levels_au51": lev_51.n_levels,
        "n_tr": int(tr_50.n_transitions + tr_51.n_transitions),
        "n_rr": int(rr_50_51.n_channels),
        "n_ai": int(ai_50_51.n_channels),
        "n_ce": int(ce_50.n_channels),
        "n_ci": int(ci_50_51.n_channels),
        "ce_referee": ce_stats,
        "ci_referee": ci_stats,
        "ce_timings_s": t_ce_a,
        "ci_timings_s": t_ci_a,
        "autograd_ok": autograd_ok,
        "closure": closure,
        "npz_mb": npz_mb,
        "npz_bit_exact": rt_ok,
    }


# ---------------------------------------------------------------------------
# Case B: Head-to-Head Speedup on V100 GPU vs Stock FAC (Subprocess Isolated)
# ---------------------------------------------------------------------------

def _parse_fac_ce_or_ci_streaming(path: Path, kind: str) -> int:
    """Streaming ASCII table counter (O(n) scan)."""
    nskip, nextra = (4, 2) if kind == "ce" else (3, 1)
    n_rec = 0
    with open(path, "r") as fin:
        for _ in range(6):
            fin.readline()
        nblocks_line = fin.readline()
        if not nblocks_line:
            return 0
        nblocks = int(nblocks_line.split()[2])
        for _ in range(nblocks):
            fin.readline()
            fin.readline()
            itr = int(fin.readline().split()[2])
            for _ in range(nskip):
                fin.readline()
            for _ in range(int(fin.readline().split()[2]) + nextra):
                fin.readline()
            for _ in range(int(fin.readline().split()[2]) + 1):
                fin.readline()
            nu = int(fin.readline().split()[2])
            for _ in range(nu):
                fin.readline()
            for _ in range(itr):
                _ = fin.readline().split()
                n_rec += 1
                for _ in range(nu + 1):
                    fin.readline()
    return n_rec


def _parse_fac_maxwell_streaming(path: Path) -> int:
    """Streaming scan of FAC MaxwellRate text output (matches load_fac_maxwell pass)."""
    n_rec = 0
    with open(path, "r") as fin:
        for line in fin:
            if line.startswith("#"):
                n_rec += 1
    return n_rec


def _worker_stock_fac_case_b(omp_threads: int, out_json: Path) -> None:
    from gfac import _fac as fac

    closed, au50_groups, au51_groups = _au_case_b_deck()
    g50 = [g for g, _ in au50_groups]
    g51 = [g for g, _ in au51_groups]
    te64 = _make_te64().tolist()

    with tempfile.TemporaryDirectory(prefix="fac2_st3_stock_") as td:
        td_p = Path(td)
        lev_b = str(td_p / "au.lev.b")
        ce_b = str(td_p / "au.ce.b")
        ci_b = str(td_p / "au.ci.b")
        ce_txt = str(td_p / "au.ce")
        ci_txt = str(td_p / "au.ci")
        ce_mw = str(td_p / "au.ce.mw")
        ci_mw = str(td_p / "au.ci.mw")

        t_all0 = time.perf_counter()
        fac.InitializeMPI(omp_threads)
        fac.Reinit(0)
        fac.SetAtom("Au")
        fac.Closed()
        fac.Closed(*closed)
        for gname, cfgs in au50_groups + au51_groups:
            fac.Config(gname, *cfgs)
        fac.ConfigEnergy(0)
        fac.OptimizeRadial(["cu_4"])
        fac.ConfigEnergy(1)

        t0 = time.perf_counter()
        fac.Structure(lev_b, g50)
        fac.Structure(lev_b, g51)
        fac.MemENTable(lev_b)
        t_struct = time.perf_counter() - t0

        t1 = time.perf_counter()
        fac.CETable(ce_b, g50, g50)
        t_ce = time.perf_counter() - t1

        t2 = time.perf_counter()
        fac.CITable(ci_b, g50, g51)
        t_ci = time.perf_counter() - t2

        t3 = time.perf_counter()
        fac.PrintTable(ce_b, ce_txt, 1)
        fac.PrintTable(ci_b, ci_txt, 1)
        t_print = time.perf_counter() - t3

        t4 = time.perf_counter()
        fac.MaxwellRate(ce_b, ce_mw, -1, -1, te64)
        t_mw_ce = time.perf_counter() - t4

        t5 = time.perf_counter()
        fac.MaxwellRate(ci_b, ci_mw, -1, -1, te64)
        t_mw_ci = time.perf_counter() - t5

        t6 = time.perf_counter()
        n_ce = _parse_fac_ce_or_ci_streaming(Path(ce_txt), "ce")
        n_ci = _parse_fac_ce_or_ci_streaming(Path(ci_txt), "ci")
        n_mw_ce = _parse_fac_maxwell_streaming(Path(ce_mw))
        n_mw_ci = _parse_fac_maxwell_streaming(Path(ci_mw))
        t_parse = time.perf_counter() - t6

        t_total = time.perf_counter() - t_all0

        mb_bin = (
            Path(lev_b).stat().st_size + Path(ce_b).stat().st_size + Path(ci_b).stat().st_size
        ) / (1024.0 * 1024.0)
        mb_ascii = (
            Path(ce_txt).stat().st_size + Path(ci_txt).stat().st_size
        ) / (1024.0 * 1024.0)
        mb_mw = (
            Path(ce_mw).stat().st_size + Path(ci_mw).stat().st_size
        ) / (1024.0 * 1024.0)

    res = {
        "omp_threads": omp_threads,
        "structure_s": t_struct,
        "ce_s": t_ce,
        "ci_s": t_ci,
        "print_ascii_s": t_print,
        "maxwell_ce_s": t_mw_ce,
        "maxwell_ci_s": t_mw_ci,
        "maxwell_total_s": t_mw_ce + t_mw_ci,
        "parse_ascii_s": t_parse,
        "total_s": t_total,
        "n_ce": n_ce,
        "n_ci": n_ci,
        "n_mw_ce": n_mw_ce,
        "n_mw_ci": n_mw_ci,
        "disk_bin_mb": mb_bin,
        "disk_ascii_mb": mb_ascii,
        "disk_mw_mb": mb_mw,
        "disk_total_mb": mb_bin + mb_ascii + mb_mw,
    }
    out_json.write_text(json.dumps(res, indent=2))


def _worker_fac2_gpu_case_b(device: str, omp_threads: int, out_json: Path) -> None:
    closed, au50_groups, au51_groups = _au_case_b_deck()
    g50 = [g for g, _ in au50_groups]
    g51 = [g for g, _ in au51_groups]
    te64 = _make_te64()

    # Warm up CUDA context so PyTorch init doesn't distort kernel timings
    if device.startswith("cuda"):
        _ = torch.zeros((4, 4), dtype=torch.float64, device=device)
        torch.cuda.synchronize()

    t_all0 = time.perf_counter()
    sess = Fac2Session("Au", device=device, omp_threads=omp_threads)
    sess.closed(*closed)
    for gname, cfgs in au50_groups + au51_groups:
        sess.config(gname, *cfgs)
    sess.config_energy(0)
    sess.optimize_radial(["cu_4"])
    sess.config_energy(1)

    t0 = time.perf_counter()
    lev_50, mix_50, t_s50 = sess.solve_structure(g50)
    lev_51, mix_51, t_s51 = sess.solve_structure(g51)
    t_struct = time.perf_counter() - t0

    ce_50, t_ce = sess.compute_ce(lev_50, te_grid_ev=te64)
    ci_50_51, t_ci = sess.compute_ci(lev_50, lev_51, te_grid_ev=te64)

    pkg_50 = IonPackage(levels=lev_50, ce_table=ce_50)
    pkg_51 = IonPackage(levels=lev_51)
    multi = MultiIonPackage.from_ions([pkg_50, pkg_51], ci_tables=[ci_50_51])
    closure = multi.verify_thermodynamic_closure(tol_ev=1e-13)

    with tempfile.TemporaryDirectory(prefix="fac2_st3_gpu_") as td:
        npz_path = Path(td) / "au_stage3.npz"
        ti0 = time.perf_counter()
        multi.save(npz_path, compressed=False)
        t_save = time.perf_counter() - ti0
        npz_mb = npz_path.stat().st_size / (1024.0 * 1024.0)

        ti1 = time.perf_counter()
        reloaded = MultiIonPackage.load(npz_path)
        t_load = time.perf_counter() - ti1
        _ = reloaded

    t_total = time.perf_counter() - t_all0

    res = {
        "device": device,
        "omp_threads": omp_threads,
        "n_levels_au50": lev_50.n_levels,
        "n_levels_au51": lev_51.n_levels,
        "n_ce": int(ce_50.n_channels),
        "n_ci": int(ci_50_51.n_channels),
        "structure_s": t_struct,
        "ce_total_s": float(t_ce["total_ce_s"]),
        "ce_compute_only_s": float(t_ce["total_ce_s"] - t_ce["gpu_maxwell_fold_s"]),
        "ce_breakdown_s": t_ce,
        "ci_total_s": float(t_ci["total_ci_s"]),
        "ci_compute_only_s": float(t_ci["total_ci_s"] - t_ci["gpu_maxwell_fold_s"]),
        "ci_breakdown_s": t_ci,
        "maxwell_total_s": float(t_ce["gpu_maxwell_fold_s"] + t_ci["gpu_maxwell_fold_s"]),
        "npz_save_s": t_save,
        "npz_load_s": t_load,
        "npz_io_total_s": t_save + t_load,
        "npz_mb": npz_mb,
        "closure_passed": bool(closure["passed"]),
        "total_s": t_total,
    }
    out_json.write_text(json.dumps(res, indent=2))


def run_case_b_speedup(device: str, omp_threads: int) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"STAGE-3 CASE B: Production Open-M-Shell Gold Speedup (Stock FAC {omp_threads}T vs fac2 {device})")
    print("=" * 78)

    script = str(Path(__file__).resolve())
    sub_env = os.environ.copy()
    sub_env["OMP_NUM_THREADS"] = str(omp_threads)
    with tempfile.TemporaryDirectory(prefix="fac2_st3_b_") as td:
        j_stock = Path(td) / "stock.json"
        j_fac2 = Path(td) / "fac2.json"

        print("  -> Running Stock FAC (3T) subprocess...", flush=True)
        subprocess.run(
            [sys.executable, script, "--worker", "stock", "--omp", str(omp_threads), "--out", str(j_stock)],
            env=sub_env,
            check=True,
        )
        stock = json.loads(j_stock.read_text())

        print(f"  -> Running fac2 ({device} + {omp_threads}T) subprocess...", flush=True)
        subprocess.run(
            [
                sys.executable, script, "--worker", "fac2",
                "--device", device, "--omp", str(omp_threads), "--out", str(j_fac2),
            ],
            env=sub_env,
            check=True,
        )
        f2 = json.loads(j_fac2.read_text())

    speedups = {
        "ce_only_x": stock["ce_s"] / max(f2["ce_compute_only_s"], 1e-9),
        "ci_only_x": stock["ci_s"] / max(f2["ci_compute_only_s"], 1e-9),
        "maxwell_64Te_x": stock["maxwell_total_s"] / max(f2["maxwell_total_s"], 1e-9),
        "io_vs_ascii_x": (stock["print_ascii_s"] + stock["parse_ascii_s"]) / max(f2["npz_io_total_s"], 1e-9),
        "end_to_end_x": stock["total_s"] / max(f2["total_s"], 1e-9),
        "disk_reduction_x": stock["disk_total_mb"] / max(f2["npz_mb"], 1e-9),
    }

    print(
        f"  [Channels] Stock CE={stock['n_ce']:,} vs fac2 CE={f2['n_ce']:,} | "
        f"Stock CI={stock['n_ci']:,} vs fac2 CI={f2['n_ci']:,}"
    )
    print(
        f"  [CE]       Stock={stock['ce_s']:.2f}s  vs  fac2={f2['ce_compute_only_s']:.2f}s  "
        f"({speedups['ce_only_x']:.2f}x)  "
        f"[C_rad={f2['ce_breakdown_s']['build_ce_radial_and_Z_s']:.2f}s, "
        f"GPU={f2['ce_breakdown_s']['gpu_gemm_and_qkc_s']:.2f}s]"
    )
    print(
        f"  [CI]       Stock={stock['ci_s']:.2f}s  vs  fac2={f2['ci_compute_only_s']:.2f}s  "
        f"({speedups['ci_only_x']:.2f}x)  "
        f"[C_rad={f2['ci_breakdown_s']['build_ci_Z_and_qk_s']:.2f}s, "
        f"GPU={f2['ci_breakdown_s']['gpu_gemm_and_tq_s']:.2f}s, "
        f"OMP_BED={f2['ci_breakdown_s']['finalize_bed_svd_s']:.2f}s]"
    )
    print(
        f"  [Maxwell]  Stock 64-Te={stock['maxwell_total_s']:.2f}s  vs  "
        f"fac2 GPU={f2['maxwell_total_s']:.2f}s  ({speedups['maxwell_64Te_x']:.2f}x)"
    )
    print(
        f"  [I/O]      Stock Print+Parse={stock['print_ascii_s'] + stock['parse_ascii_s']:.2f}s "
        f"({stock['disk_total_mb']:.1f} MB)  vs  fac2 .npz={f2['npz_io_total_s']:.2f}s "
        f"({f2['npz_mb']:.1f} MB)  ({speedups['io_vs_ascii_x']:.2f}x faster, {speedups['disk_reduction_x']:.2f}x smaller)"
    )
    print(
        f"  [Total]    Stock={stock['total_s']:.2f}s  vs  gFAC={f2['total_s']:.2f}s  "
        f"({speedups['end_to_end_x']:.2f}x end-to-end)"
    )

    assert f2["n_ce"] >= stock["n_ce"] and stock["n_ce"] > 0, (
        f"CE channel count check failed: fac2={f2['n_ce']} vs stock={stock['n_ce']}"
    )
    assert f2["n_ci"] >= stock["n_ci"] and stock["n_ci"] > 0, (
        f"CI channel count check failed: fac2={f2['n_ci']} vs stock={stock['n_ci']}"
    )
    assert f2["closure_passed"], "Case B closure check failed"

    return {
        "stock_fac": stock,
        "fac2_gpu": f2,
        "speedups": speedups,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-3 Au M-band CE + CI GPU referee & speedup benchmark.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--omp", type=int, default=3)
    ap.add_argument("--worker", choices=["stock", "fac2"], default=None)
    ap.add_argument("--out", default="au_stage3_summary.json")
    args = ap.parse_args()

    if args.worker == "stock":
        _worker_stock_fac_case_b(args.omp, Path(args.out))
        return
    if args.worker == "fac2":
        _worker_fac2_gpu_case_b(args.device, args.omp, Path(args.out))
        return

    gpu_name = torch.cuda.get_device_name(0) if args.device.startswith("cuda") and torch.cuda.is_available() else "CPU"
    print(f"[fac2 Stage-3 Benchmark] Device={args.device} ({gpu_name}), OMP={args.omp}", flush=True)

    case_a = run_case_a_referee(args.device, args.omp)
    case_b = run_case_b_speedup(args.device, args.omp)

    summary = {
        "gpu_name": gpu_name,
        "omp_threads": args.omp,
        "case_a_referee": case_a,
        "case_b_speedup": case_b,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n[DONE] Wrote Stage-3 summary to {out_p}", flush=True)


if __name__ == "__main__":
    main()
