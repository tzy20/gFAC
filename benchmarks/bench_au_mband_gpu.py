#!/usr/bin/env python3
"""Gold (Au) M-band GPU accuracy referee & wall-clock benchmark for fac2 vs stock FAC.

Must be run on an HPC GPU node (e.g. V100). Never run FAC locally.

Verification suites:
  1. Case A (Exact Physics Referee, Au50+ Cu-like + Au51+ Ni-like M-band DLA):
     - Float64 level energies vs native FAC Structure (target < 1e-8 eV; gate < 1e-6 eV)
     - Float64 E1 (Babushkin & Coulomb gauges) & M1 (FR mode) gf / A_ul vs native FAC
       TRMultipole with SetAngZCut(0.0) (target < 1e-10; gate < 1e-5)
     - Comparison vs stock FAC default ASCII PrintTable (quantifies FAC ASCII precision loss)
     - Issue #835 bit-identical determinism check across repeated OpenMP runs
     - MultiIonPackage thermodynamic closure check (|oint dE| < 1e-13 eV) & lossless bijection
  2. Maxwellian Folding GPU & Autograd Check:
     - Analytic integral checks + FAC #854 zero/negative knot NaN-safety
     - torch.autograd vs central finite-difference gradient check (< 1e-6)
     - GPU batch throughput (100k transitions x 64 Te points)
  3. Case B (Open-M-Shell Au DLA Stress Benchmark, Au49+ Zn-like 3d^10 4l^2 + 3d^9 4l^3):
     - Fair wall-clock comparison: stock FAC (sfac with InitializeMPI + Structure +
       TransitionTable + PrintTable + Python ASCII parse) vs fac2 (GPU cuSOLVER + GPU O(N^3)
       GEMM + single-file float64 .npz save/load), with per-stage timing breakdown.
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

# Ensure gfac package root is importable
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
from gfac.schema import FINE_STRUCTURE_CONST, G_BABUSHKIN, G_COULOMB, HARTREE_EV, M_FR, RATE_AU


# ---------------------------------------------------------------------------
# Authentic Gold (Au, Z=79) M-band configuration decks
# ---------------------------------------------------------------------------

def _define_au51_configs(sess: Fac2Session) -> List[str]:
    """Ni-like Au51+ (28e): closed 1s-2p, ground 3s2 3p6 3d10 + n=3->4,5 excitations."""
    sess.closed("1s", "2s", "2p")
    sess.config("ni_g", "3s2 3p6 3d10")
    sess.config(
        "ni_34",
        "3s2 3p6 3d9 4s1", "3s2 3p6 3d9 4p1", "3s2 3p6 3d9 4d1", "3s2 3p6 3d9 4f1",
        "3s2 3p5 3d10 4s1", "3s2 3p5 3d10 4p1", "3s2 3p5 3d10 4d1", "3s2 3p5 3d10 4f1",
        "3s1 3p6 3d10 4s1", "3s1 3p6 3d10 4p1", "3s1 3p6 3d10 4d1", "3s1 3p6 3d10 4f1",
    )
    sess.config(
        "ni_35",
        "3s2 3p6 3d9 5p1", "3s2 3p6 3d9 5f1",
        "3s2 3p5 3d10 5d1",
    )
    return ["ni_g", "ni_34", "ni_35"]


def _define_au50_configs(sess: Fac2Session) -> List[str]:
    """Cu-like Au50+ (29e): 3d10 4l + open-shell 3d9 4l4l' M-band satellite complex."""
    sess.closed("1s", "2s", "2p")
    sess.config("cu_4", "3s2 3p6 3d10 4s1", "3s2 3p6 3d10 4p1", "3s2 3p6 3d10 4d1", "3s2 3p6 3d10 4f1")
    sess.config(
        "cu_3d9_44",
        "3s2 3p6 3d9 4s2",
        "3s2 3p6 3d9 4s1 4p1", "3s2 3p6 3d9 4s1 4d1", "3s2 3p6 3d9 4s1 4f1",
        "3s2 3p6 3d9 4p2", "3s2 3p6 3d9 4p1 4d1", "3s2 3p6 3d9 4p1 4f1",
        "3s2 3p6 3d9 4d2", "3s2 3p6 3d9 4d1 4f1", "3s2 3p6 3d9 4f2",
    )
    return ["cu_4", "cu_3d9_44"]


def _stress_au49_config_lines() -> Tuple[List[str], List[Tuple[str, List[str]]]]:
    """Large open-M-shell Zn-like Au49+ (30e) DLA complex.

    Produces ~2,500-4,000 levels, max symmetry block dim ~400-600+, and ~300k-700k E1 lines,
    where FAC's CPU DSPEV and O(N^4) TransitionTable become major bottlenecks.
    """
    closed = ["1s", "2s", "2p"]
    groups: List[Tuple[str, List[str]]] = [
        ("zn_44", [
            "3s2 3p6 3d10 4s2",
            "3s2 3p6 3d10 4s1 4p1", "3s2 3p6 3d10 4s1 4d1", "3s2 3p6 3d10 4s1 4f1",
            "3s2 3p6 3d10 4p2", "3s2 3p6 3d10 4p1 4d1", "3s2 3p6 3d10 4p1 4f1",
            "3s2 3p6 3d10 4d2", "3s2 3p6 3d10 4d1 4f1", "3s2 3p6 3d10 4f2",
        ]),
        ("zn_3d9_a", [
            "3s2 3p6 3d9 4s2 4p1", "3s2 3p6 3d9 4s2 4d1", "3s2 3p6 3d9 4s2 4f1",
            "3s2 3p6 3d9 4s1 4p2", "3s2 3p6 3d9 4s1 4p1 4d1", "3s2 3p6 3d9 4s1 4p1 4f1",
            "3s2 3p6 3d9 4s1 4d2", "3s2 3p6 3d9 4s1 4d1 4f1", "3s2 3p6 3d9 4s1 4f2",
        ]),
        ("zn_3d9_b", [
            "3s2 3p6 3d9 4p3", "3s2 3p6 3d9 4p2 4d1", "3s2 3p6 3d9 4p2 4f1",
            "3s2 3p6 3d9 4p1 4d2", "3s2 3p6 3d9 4p1 4d1 4f1", "3s2 3p6 3d9 4p1 4f2",
        ]),
        ("zn_3p5", [
            "3s2 3p5 3d10 4s2 4p1", "3s2 3p5 3d10 4s2 4d1", "3s2 3p5 3d10 4s2 4f1",
            "3s2 3p5 3d10 4s1 4p2", "3s2 3p5 3d10 4s1 4p1 4d1", "3s2 3p5 3d10 4s1 4p1 4f1",
            "3s2 3p5 3d10 4s1 4d2", "3s2 3p5 3d10 4s1 4d1 4f1", "3s2 3p5 3d10 4s1 4f2",
        ]),
    ]
    return closed, groups


# ---------------------------------------------------------------------------
# Case A: Exact float64 Physics Referee + #835 Determinism + MultiIon Closure
# ---------------------------------------------------------------------------

def run_case_a_referee(device: str, omp_threads: int) -> Dict[str, Any]:
    print("\n" + "=" * 76)
    print("CASE A: Au50+ (Cu-like) & Au51+ (Ni-like) Exact Float64 Physics Referee")
    print("=" * 76)

    results: Dict[str, Any] = {}

    # --- A1: Exact float64 comparison on Au50+ (Babushkin E1, Coulomb E1, FR M1) ---
    # First run fac2 with SetAngZCut(0.0) so we test algebraic exactness against FAC TRMultipole
    sess = Fac2Session("Au", device=device, omp_threads=omp_threads)
    groups_50 = _define_au50_configs(sess)
    sess.config_energy(0)
    sess.optimize_radial(["cu_4"])
    sess.config_energy(1)
    sess.set_angz_cut(0.0)
    sess.set_transition_mode(M_FR)  # Full relativistic mode so awgrid 3-pt interpolation is exercised!
    sess.set_transition_gauge(G_BABUSHKIN)

    lev_f2, mix_f2, t_f2_struct = sess.solve_structure(groups_50)
    tr_e1_bab, t_e1_bab = sess.compute_transitions(
        lev_f2, mix_f2, low_groups=groups_50, up_groups=groups_50,
        multipole=-1, gauge=G_BABUSHKIN, branching_cut=1e-4,
    )
    tr_m1_fr, t_m1_fr = sess.compute_transitions(
        lev_f2, mix_f2, low_groups=groups_50, up_groups=groups_50,
        multipole=+1, gauge=G_BABUSHKIN, branching_cut=1e-4,
    )
    sess.set_transition_gauge(G_COULOMB)
    tr_e1_coul, t_e1_coul = sess.compute_transitions(
        lev_f2, mix_f2, low_groups=groups_50, up_groups=groups_50,
        multipole=-1, gauge=G_COULOMB, branching_cut=1e-4,
    )

    # Evaluate native FAC TRMultipole directly in float64 on the EXACT same live state!
    # Wait: because fac2 committed eigenvalues/eigenvectors to live libfac, calling
    # bridge.eval_fac_tr_pairs directly compares fac2's GPU O(N^3) contraction + Lagrange
    # weights against FAC's native TRMultipole on the exact same wavefunctions!
    def _referee_tr_vs_native(tr_data, multipole: int, gauge: int, tag: str) -> Dict[str, Any]:
        sess.set_transition_gauge(gauge)
        # Re-seed FAC's awgrid identically via build_unmixed? Actually compute_transitions_gpu
        # already called SetAWGrid with the exact same (emin, emax) for that multipole/gauge,
        # so re-run for the requested gauge right before eval_fac_tr_pairs!
        n_tr = tr_data.n_transitions
        strong_mask = tr_data.gf >= 1e-6
        strong_idx = np.where(strong_mask)[0]
        # Evaluate up to 4000 strong lines (deterministic stride) + top 500 strongest
        if strong_idx.size > 4000:
            top500 = np.argsort(-tr_data.gf)[:500]
            stride = strong_idx[:: max(1, strong_idx.size // 3500)]
            check_idx = np.unique(np.concatenate([top500, stride]))
        else:
            check_idx = strong_idx

        lo_fids = tr_data.lower_fac_id[check_idx].tolist()
        up_fids = tr_data.upper_fac_id[check_idx].tolist()
        s_bytes, e_bytes = sess.bridge.eval_fac_tr_pairs(lo_fids, up_fids, int(multipole))
        s_ref = np.frombuffer(s_bytes, dtype=np.float64)
        e_ref = np.frombuffer(e_bytes, dtype=np.float64)

        m2 = 2 * abs(multipole)
        aw_ref = FINE_STRUCTURE_CONST * e_ref
        gf_ref = (s_ref ** 2 / (m2 + 1.0)) * e_ref * (aw_ref ** (m2 - 2))
        two_j_up = lev_f2.two_j[tr_data.upper_idx[check_idx]].astype(np.float64)
        a_ref = gf_ref * 2.0 * (aw_ref ** 2) * FINE_STRUCTURE_CONST * RATE_AU / (two_j_up + 1.0)

        gf_f2 = tr_data.gf[check_idx]
        a_f2 = tr_data.a_ul[check_idx]
        de_f2 = tr_data.de_ha[check_idx]

        rel_gf = np.abs(gf_f2 - gf_ref) / np.maximum(np.abs(gf_ref), 1e-300)
        rel_a = np.abs(a_f2 - a_ref) / np.maximum(np.abs(a_ref), 1e-300)
        abs_de_ev = np.abs(de_f2 - e_ref) * HARTREE_EV

        info = {
            "tag": tag,
            "n_total_tr": int(n_tr),
            "n_strong_checked": int(check_idx.size),
            "max_rel_gf_err": float(np.max(rel_gf)) if check_idx.size else 0.0,
            "median_rel_gf_err": float(np.median(rel_gf)) if check_idx.size else 0.0,
            "max_rel_a_ul_err": float(np.max(rel_a)) if check_idx.size else 0.0,
            "max_de_err_ev": float(np.max(abs_de_ev)) if check_idx.size else 0.0,
        }
        print(
            f"  [TR {tag}] n_tr={n_tr:,}, checked={check_idx.size:,}, "
            f"max_rel_gf={info['max_rel_gf_err']:.3e}, max_rel_A={info['max_rel_a_ul_err']:.3e}, "
            f"max_dE={info['max_de_err_ev']:.3e} eV"
        )
        return info

    # Note: active awgrid in libfac right now corresponds to tr_e1_coul (last compute_transitions call)
    tr_check_coul = _referee_tr_vs_native(tr_e1_coul, -1, G_COULOMB, "E1-Coulomb-FR")
    # Re-trigger E1 Babushkin awgrid & check
    sess.set_transition_gauge(G_BABUSHKIN)
    tr_e1_bab, _ = sess.compute_transitions(
        lev_f2, mix_f2, low_groups=groups_50, up_groups=groups_50,
        multipole=-1, gauge=G_BABUSHKIN, branching_cut=1e-4,
    )
    tr_check_bab = _referee_tr_vs_native(tr_e1_bab, -1, G_BABUSHKIN, "E1-Babushkin-FR")
    # Re-trigger M1 FR awgrid & check
    tr_m1_fr, _ = sess.compute_transitions(
        lev_f2, mix_f2, low_groups=groups_50, up_groups=groups_50,
        multipole=+1, gauge=G_BABUSHKIN, branching_cut=1e-4,
    )
    tr_check_m1 = _referee_tr_vs_native(tr_m1_fr, +1, G_BABUSHKIN, "M1-FR")

    # --- A2: Native FAC Structure() (CPU DSPEV) vs fac2 GPU eigh level-by-level check + medium timing ---
    # Run native FAC Structure in a fresh Reinit session and read raw float64 LEVEL table!
    sess_native = Fac2Session("Au", device=device, omp_threads=omp_threads)
    groups_50_nat = _define_au50_configs(sess_native)
    sess_native.config_energy(0)
    sess_native.optimize_radial(["cu_4"])
    sess_native.config_energy(1)
    with tempfile.TemporaryDirectory(prefix="fac2_ref_") as tmpd:
        lev_b = os.path.join(tmpd, "au50.lev.b")
        tr_b = os.path.join(tmpd, "au50.tr.b")
        lev_txt = os.path.join(tmpd, "au50.lev")
        tr_txt = os.path.join(tmpd, "au50.tr")
        t_nat_s0 = time.perf_counter()
        sess_native.fac.Structure(lev_b, groups_50_nat)
        t_nat_struct_50 = time.perf_counter() - t_nat_s0

        ntot, b_ids, b_nel, b_par, b_2j, b_en = sess_native.bridge.read_all_levels_raw()
        nat_par = np.frombuffer(b_par, dtype=np.int32).copy()
        nat_2j = np.frombuffer(b_2j, dtype=np.int32).copy()
        nat_en = np.frombuffer(b_en, dtype=np.float64).copy()

        # Also run stock FAC default TransitionTable + PrintTable to quantify ASCII precision loss & medium timing
        sess_native.fac.SetTransitionMode(M_FR)
        sess_native.fac.SetTransitionGauge(G_BABUSHKIN)
        t_nat_tr0 = time.perf_counter()
        sess_native.fac.TransitionTable(tr_b, groups_50_nat, groups_50_nat, -1)
        t_nat_tr_50 = time.perf_counter() - t_nat_tr0

        t_nat_pr0 = time.perf_counter()
        sess_native.fac.PrintTable(lev_b, lev_txt, 1)
        sess_native.fac.PrintTable(tr_b, tr_txt, 1)
        t_nat_print_50 = time.perf_counter() - t_nat_pr0

        t_nat_pa0 = time.perf_counter()
        _n_l50, _n_t50 = _parse_fac_ascii_files(lev_txt, tr_txt)
        t_nat_parse_50 = time.perf_counter() - t_nat_pa0

        # Parse printed ASCII level energies to measure FAC's own ASCII truncation error
        ascii_e_rel = []
        with open(lev_txt, "r") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 6 and parts[0].isdigit() and parts[1].lstrip("-").isdigit():
                    ascii_e_rel.append(float(parts[2]))
        ascii_e_rel_np = np.sort(np.array(ascii_e_rel, dtype=np.float64))
        au50_stock_disk_bytes = sum(os.path.getsize(p) for p in (lev_b, tr_b, lev_txt, tr_txt))

    assert ntot == lev_f2.n_levels, f"Level count mismatch: FAC={ntot} vs fac2={lev_f2.n_levels}"
    # Compare sorted energies within every (parity, two_j) symmetry block
    max_lev_err_ev = 0.0
    for par in (0, 1):
        for two_j in np.unique(lev_f2.two_j):
            m1 = (lev_f2.parity == par) & (lev_f2.two_j == two_j)
            m2 = (nat_par == par) & (nat_2j == two_j)
            assert int(m1.sum()) == int(m2.sum()), f"Sym count mismatch at P={par}, 2J={two_j}"
            if m1.any():
                e1 = np.sort(lev_f2.energy_ha[m1])
                e2 = np.sort(nat_en[m2])
                err_ev = float(np.max(np.abs(e1 - e2))) * HARTREE_EV
                if err_ev > max_lev_err_ev:
                    max_lev_err_ev = err_ev

    f2_e_rel_sorted = np.sort(lev_f2.energy_rel_ev)
    ascii_trunc_err_ev = (
        float(np.max(np.abs(f2_e_rel_sorted - ascii_e_rel_np)))
        if ascii_e_rel_np.size == f2_e_rel_sorted.size
        else -1.0
    )
    print(
        f"  [Levels Au50+] n_levels={lev_f2.n_levels}, max |E_fac2 - E_FAC_float64| = "
        f"{max_lev_err_ev:.3e} eV (FAC ASCII truncation error = {ascii_trunc_err_ev:.3e} eV)"
    )

    # --- A3: Issue #835 bit-identical determinism check across two independent OMP runs ---
    sess_d1 = Fac2Session("Au", device=device, omp_threads=omp_threads)
    g50_d1 = _define_au50_configs(sess_d1)
    sess_d1.config_energy(0)
    sess_d1.optimize_radial(["cu_4"])
    sess_d1.config_energy(1)
    pkg_d1, _ = sess_d1.solve_ion(g50_d1, tr_pairs=[(g50_d1, g50_d1, -1)], branching_cut=1e-4)

    sess_d2 = Fac2Session("Au", device=device, omp_threads=omp_threads)
    g50_d2 = _define_au50_configs(sess_d2)
    sess_d2.config_energy(0)
    sess_d2.optimize_radial(["cu_4"])
    sess_d2.config_energy(1)
    pkg_d2, _ = sess_d2.solve_ion(g50_d2, tr_pairs=[(g50_d2, g50_d2, -1)], branching_cut=1e-4)

    det_ok = (
        np.array_equal(pkg_d1.levels.fac_id, pkg_d2.levels.fac_id)
        and np.array_equal(pkg_d1.levels.energy_ha, pkg_d2.levels.energy_ha)
        and np.array_equal(pkg_d1.levels.parity, pkg_d2.levels.parity)
        and np.array_equal(pkg_d1.levels.two_j, pkg_d2.levels.two_j)
        and (pkg_d1.levels.full_shell_sig == pkg_d2.levels.full_shell_sig)
        and np.array_equal(pkg_d1.transitions[-1].lower_idx, pkg_d2.transitions[-1].lower_idx)
        and np.array_equal(pkg_d1.transitions[-1].upper_idx, pkg_d2.transitions[-1].upper_idx)
        and np.array_equal(pkg_d1.transitions[-1].gf, pkg_d2.transitions[-1].gf)
        and np.array_equal(pkg_d1.transitions[-1].a_ul, pkg_d2.transitions[-1].a_ul)
    )
    print(f"  [Issue #835 Determinism] bit-identical across 2 OMP runs: {det_ok}")

    # --- A4: MultiIonPackage (Au50+ + Au51+) single-session thermodynamic closure ---
    sess_mi = Fac2Session("Au", device=device, omp_threads=omp_threads)
    g50_mi = _define_au50_configs(sess_mi)
    g51_mi = _define_au51_configs(sess_mi)
    sess_mi.config_energy(0)
    sess_mi.optimize_radial(["cu_4"])
    sess_mi.config_energy(1)
    pkg_50, _ = sess_mi.solve_ion(g50_mi, tr_pairs=[(g50_mi, g50_mi, -1)], branching_cut=1e-4)
    pkg_51, _ = sess_mi.solve_ion(g51_mi, tr_pairs=[(g51_mi, g51_mi, -1)], branching_cut=1e-4)
    multi = MultiIonPackage.from_ions([pkg_50, pkg_51])
    closure = multi.verify_thermodynamic_closure(tol_ev=1e-13)
    print(
        f"  [MultiIon Au50+/Au51+] n_tot={multi.global_level_id.size}, "
        f"IP(Au50+->Au51+)={closure['ip_ladder_ev'].get(29, 0.0):.4f} eV, "
        f"max_cycle_res={closure['max_cycle_residual_ev']:.3e} eV, "
        f"unique_bijection={closure['unique_bijection']}, passed={closure['passed']}"
    )

    # Also test IonPackage .npz lossless round-trip
    with tempfile.TemporaryDirectory(prefix="gfac_npz_") as tmpd:
        npz_path = Path(tmpd) / "au50.npz"
        pkg_50.save(npz_path)
        pkg_50_rt = IonPackage.load(npz_path)
        rt_ok = (
            np.array_equal(pkg_50.levels.energy_ha, pkg_50_rt.levels.energy_ha)
            and np.array_equal(pkg_50.transitions[-1].gf, pkg_50_rt.transitions[-1].gf)
            and (pkg_50.levels.full_shell_sig == pkg_50_rt.levels.full_shell_sig)
        )
        print(f"  [IonPackage .npz round-trip] bit-exact lossless: {rt_ok}")

    au50_stock_total_s = t_nat_struct_50 + t_nat_tr_50 + t_nat_print_50 + t_nat_parse_50
    au50_fac2_total_s = t_f2_struct["total_structure_s"] + t_e1_bab["total_tr_s"]
    print(
        f"  [Medium Timing Au50+ 692 lev] stock_FAC(struct+TR+print+parse)="
        f"{t_nat_struct_50:.2f}+{t_nat_tr_50:.2f}+{t_nat_print_50:.2f}+{t_nat_parse_50:.2f}="
        f"{au50_stock_total_s:.2f}s vs fac2(struct+TR)="
        f"{t_f2_struct['total_structure_s']:.2f}+{t_e1_bab['total_tr_s']:.2f}={au50_fac2_total_s:.2f}s "
        f"(TR speedup={t_nat_tr_50 / max(t_e1_bab['total_tr_s'], 1e-6):.1f}x, "
        f"compute+IO speedup={au50_stock_total_s / max(au50_fac2_total_s, 1e-6):.1f}x)"
    )

    results["au50_n_levels"] = int(lev_f2.n_levels)
    results["au51_n_levels"] = int(pkg_51.levels.n_levels)
    results["max_level_err_ev"] = max_lev_err_ev
    results["fac_ascii_trunc_err_ev"] = ascii_trunc_err_ev
    results["tr_e1_babushkin_fr"] = tr_check_bab
    results["tr_e1_coulomb_fr"] = tr_check_coul
    results["tr_m1_fr"] = tr_check_m1
    results["issue835_bit_identical"] = bool(det_ok)
    results["multi_ion_closure"] = closure
    results["npz_roundtrip_bit_exact"] = bool(rt_ok)
    results["au50_medium_timing"] = {
        "stock_structure_s": t_nat_struct_50,
        "stock_tr_s": t_nat_tr_50,
        "stock_print_s": t_nat_print_50,
        "stock_parse_s": t_nat_parse_50,
        "stock_disk_bytes": int(au50_stock_disk_bytes),
        "stock_total_s": au50_stock_total_s,
        "fac2_structure": t_f2_struct,
        "fac2_tr": t_e1_bab,
        "fac2_total_s": au50_fac2_total_s,
        "speedup_tr": t_nat_tr_50 / max(t_e1_bab["total_tr_s"], 1e-6),
        "speedup_compute_plus_io": au50_stock_total_s / max(au50_fac2_total_s, 1e-6),
    }

    # Enforce hard accuracy gates
    gates_ok = (
        max_lev_err_ev < 1e-6
        and tr_check_bab["max_rel_gf_err"] < 1e-5
        and tr_check_coul["max_rel_gf_err"] < 1e-5
        and tr_check_m1["max_rel_gf_err"] < 1e-5
        and det_ok
        and closure["passed"]
        and rt_ok
        and ir_ok
    )
    results["all_gates_passed"] = bool(gates_ok)
    return results


# ---------------------------------------------------------------------------
# Maxwellian Folding GPU + Autograd Verification
# ---------------------------------------------------------------------------

def run_maxwell_check(device: str) -> Dict[str, Any]:
    print("\n" + "=" * 76)
    print("MAXWELL: GPU Vectorized Autograd CE/CI Folding Check")
    print("=" * 76)

    dev = torch.device(device)
    # 1. Analytic check: constant Omega(eps) = c => Upsilon(Te) == c exactly
    e_knots = torch.logspace(-2, 3.5, 12, dtype=torch.float64, device=dev)  # 0.01 .. 3162 eV
    omega_const = torch.full((4, 12), 2.75, dtype=torch.float64, device=dev)
    # Include a zero/negative knot row to verify #854 NaN safeguard
    omega_with_zero = omega_const.clone()
    omega_with_zero[1, 3] = 0.0
    omega_with_zero[2, 5] = -1e-4
    de_ev = torch.tensor([50.0, 100.0, 200.0, 500.0], dtype=torch.float64, device=dev)
    te_ev = torch.tensor([10.0, 100.0, 1000.0], dtype=torch.float64, device=dev)

    ups_const = fold_ce_maxwell_torch(e_knots, omega_const, de_ev, te_ev)
    const_err = float((ups_const - 2.75).abs().max().item())

    ups_guard = fold_ce_maxwell_torch(e_knots, omega_with_zero, de_ev, te_ev)
    nan_free = bool(torch.isfinite(ups_guard).all().item() and (ups_guard >= 0.0).all().item())

    # 2. Autograd vs central finite difference on smooth dipole + forbidden transitions
    rng = np.random.default_rng(20261217)
    N_grad = 16
    om_base = torch.as_tensor(rng.uniform(0.1, 3.0, size=(N_grad, 12)), dtype=torch.float64, device=dev)
    de_g = torch.as_tensor(rng.uniform(20.0, 800.0, size=(N_grad,)), dtype=torch.float64, device=dev)
    b0_g = torch.as_tensor(np.where(np.arange(N_grad) % 2 == 0, 0.5, 0.0), dtype=torch.float64, device=dev)
    te_g = torch.tensor([25.0, 150.0, 900.0], dtype=torch.float64, device=dev, requires_grad=True)
    om_var = om_base.clone().requires_grad_(True)

    ups_ce = fold_ce_maxwell_torch(e_knots, om_var, de_g, te_g, bethe_b0=b0_g)
    loss_ce = ups_ce.sum()
    loss_ce.backward()
    grad_te_auto = te_g.grad.detach().clone()
    grad_om_auto = om_var.grad.detach().clone()

    # Central finite difference for Te
    eps_fd = 1e-6
    grad_te_fd = torch.zeros_like(grad_te_auto)
    with torch.no_grad():
        for i in range(te_g.numel()):
            dt = torch.zeros_like(te_g)
            dt[i] = eps_fd * te_g[i].item()
            fp = fold_ce_maxwell_torch(e_knots, om_base, de_g, te_g.detach() + dt, bethe_b0=b0_g).sum()
            fm = fold_ce_maxwell_torch(e_knots, om_base, de_g, te_g.detach() - dt, bethe_b0=b0_g).sum()
            grad_te_fd[i] = (fp - fm) / (2.0 * dt[i])

    # Central finite difference for a slice of omega knots
    grad_om_fd = torch.zeros_like(grad_om_auto)
    with torch.no_grad():
        for i in range(4):
            for j in range(12):
                dm = torch.zeros_like(om_base)
                dm[i, j] = eps_fd * om_base[i, j].item()
                fp = fold_ce_maxwell_torch(e_knots, om_base + dm, de_g, te_g.detach(), bethe_b0=b0_g).sum()
                fm = fold_ce_maxwell_torch(e_knots, om_base - dm, de_g, te_g.detach(), bethe_b0=b0_g).sum()
                grad_om_fd[i, j] = (fp - fm) / (2.0 * dm[i, j])

    rel_grad_te = float(
        ((grad_te_auto - grad_te_fd).abs() / grad_te_fd.abs().clamp(min=1e-12)).max().item()
    )
    rel_grad_om = float(
        ((grad_om_auto[:4] - grad_om_fd[:4]).abs() / grad_om_fd[:4].abs().clamp(min=1e-12)).max().item()
    )

    # Also check CI folding finiteness + autograd
    te_ci = torch.tensor([50.0, 300.0, 1500.0], dtype=torch.float64, device=dev, requires_grad=True)
    ups_ci = fold_ci_maxwell_torch(e_knots, om_base, de_g, te_ci, bethe_b0=b0_g)
    ups_ci.sum().backward()
    ci_ok = bool(torch.isfinite(ups_ci).all().item() and torch.isfinite(te_ci.grad).all().item())

    # 3. GPU Throughput benchmark: 100,000 transitions x 64 Te points
    N_bench = 100_000
    om_big = torch.rand((N_bench, 10), dtype=torch.float64, device=dev) + 0.05
    ek_big = torch.logspace(-2, 3.3, 10, dtype=torch.float64, device=dev)
    de_big = torch.rand((N_bench,), dtype=torch.float64, device=dev) * 1000.0 + 10.0
    b0_big = torch.rand((N_bench,), dtype=torch.float64, device=dev) * 0.5
    te_big = torch.logspace(0.5, 3.5, 64, dtype=torch.float64, device=dev)

    # Warmup + timed chunked call (chunks of 20k fit effortlessly in V100 32GB VRAM)
    with torch.no_grad():
        _ = fold_ce_maxwell_torch(ek_big, om_big[:1000], de_big[:1000], te_big, bethe_b0=b0_big[:1000])
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        chunks = []
        for s in range(0, N_bench, 20_000):
            chunks.append(
                fold_ce_maxwell_torch(
                    ek_big, om_big[s : s + 20_000], de_big[s : s + 20_000], te_big, bethe_b0=b0_big[s : s + 20_000]
                )
            )
        ups_big = torch.cat(chunks, dim=0)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_bench = time.perf_counter() - t0

    print(
        f"  const_err={const_err:.3e}, #854_nan_free={nan_free}, "
        f"grad_Te_rel_err={rel_grad_te:.3e}, grad_Om_rel_err={rel_grad_om:.3e}, ci_ok={ci_ok}"
    )
    print(f"  Throughput: {N_bench:,} trans x 64 Te = {ups_big.numel():,} Upsilon evals in {t_bench:.3f} s")

    passed = (const_err < 1e-12) and nan_free and (rel_grad_te < 1e-6) and (rel_grad_om < 1e-6) and ci_ok
    return {
        "passed": passed,
        "const_err": const_err,
        "nan_free_854_guard": nan_free,
        "rel_grad_te_err": rel_grad_te,
        "rel_grad_om_err": rel_grad_om,
        "ci_ok": ci_ok,
        "bench_100k_x_64_s": t_bench,
    }


# ---------------------------------------------------------------------------
# Case B: Large Open-M-Shell Gold DLA Stress Benchmark (fac2 GPU vs Stock FAC)
# ---------------------------------------------------------------------------

def _parse_fac_ascii_files(lev_txt: str, tr_txt: str) -> Tuple[int, int]:
    """Realistic Python parser reading FAC ASCII .lev and .tr tables into float64 arrays."""
    lev_ids: List[int] = []
    lev_e: List[float] = []
    with open(lev_txt, "r") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 6 and parts[0].isdigit() and parts[1].lstrip("-").isdigit():
                lev_ids.append(int(parts[0]))
                lev_e.append(float(parts[2]))

    tr_up: List[int] = []
    tr_lo: List[int] = []
    tr_de: List[float] = []
    tr_gf: List[float] = []
    tr_a: List[float] = []
    with open(tr_txt, "r") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 8 and parts[0].isdigit() and parts[2].isdigit():
                try:
                    up = int(parts[0])
                    lo = int(parts[2])
                    de = float(parts[4])
                    gf = float(parts[5])
                    a = float(parts[6])
                except ValueError:
                    continue
                tr_up.append(up)
                tr_lo.append(lo)
                tr_de.append(de)
                tr_gf.append(gf)
                tr_a.append(a)
    # Materialize numpy arrays as downstream atomic loaders do
    _ = np.asarray(lev_ids, dtype=np.int32), np.asarray(lev_e, dtype=np.float64)
    _ = (
        np.asarray(tr_up, dtype=np.int32),
        np.asarray(tr_lo, dtype=np.int32),
        np.asarray(tr_de, dtype=np.float64),
        np.asarray(tr_gf, dtype=np.float64),
        np.asarray(tr_a, dtype=np.float64),
    )
    return len(lev_ids), len(tr_up)


def run_case_b_stress(
    device: str, omp_threads: int, sfac_bin: str, skip_stock: bool = False
) -> Dict[str, Any]:
    print("\n" + "=" * 76)
    print("CASE B: Open-M-Shell Gold (Au49+ Zn-like) GPU vs Stock FAC Stress Benchmark")
    print("=" * 76)

    closed, groups = _stress_au49_config_lines()
    group_names = [g for g, _ in groups]

    # --- Warm up CUDA cuSOLVER + cuBLAS once so benchmark doesn't include 1st-call JIT init ---
    dev = torch.device(device)
    if dev.type == "cuda":
        _w = torch.randn((128, 128), dtype=torch.float64, device=dev)
        _w = _w + _w.T
        _ = torch.linalg.eigh(_w)
        _ = _w @ _w
        torch.cuda.synchronize(dev)

    # --- Arm 1: fac2 on GPU (default FAC accuracy cuts, zero ASCII) ---
    t_f2_0 = time.perf_counter()
    sess = Fac2Session("Au", device=device, omp_threads=omp_threads)
    sess.closed(*closed)
    for gname, cfgs in groups:
        sess.config(gname, *cfgs)
    sess.config_energy(0)
    sess.optimize_radial(["zn_44"])
    sess.config_energy(1)
    t_f2_setup = time.perf_counter() - t_f2_0

    pkg_f2, t_f2 = sess.solve_ion(
        group_names,
        tr_pairs=[(group_names, group_names, -1)],
        branching_cut=None,  # uses exact FAC default GetTransitionCut()
    )

    with tempfile.TemporaryDirectory(prefix="fac2_bench_b_") as tmpd:
        npz_path = Path(tmpd) / "au49_fac2.npz"
        t_io0 = time.perf_counter()
        pkg_f2.save(npz_path, compressed=False)
        t_save = time.perf_counter() - t_io0
        t_ld0 = time.perf_counter()
        _ = IonPackage.load(npz_path)
        t_load = time.perf_counter() - t_ld0
        npz_bytes = npz_path.stat().st_size

    t_f2_struct = t_f2["structure"]
    t_f2_tr = t_f2["transitions"]["m-1"]
    t_f2_total = t_f2_setup + t_f2_struct["total_structure_s"] + t_f2_tr["total_tr_s"] + t_save + t_load

    print(
        f"  [fac2 GPU] n_levels={pkg_f2.levels.n_levels:,}, max_sym_dim={int(t_f2_struct['max_sym_dim'])}, "
        f"n_E1={pkg_f2.transitions[-1].n_transitions:,}"
    )
    print(
        f"    setup={t_f2_setup:.2f}s | ConstructHam={t_f2_struct['construct_hamilton_s']:.2f}s | "
        f"GPU_eigh={t_f2_struct['eigh_gpu_s']:.2f}s | commit={t_f2_struct['commit_extract_s']:.2f}s"
    )
    print(
        f"    build_D={t_f2_tr['build_unmixed_D_s']:.2f}s | GPU_GEMM={t_f2_tr['gpu_gemm_and_filter_s']:.2f}s | "
        f"npz_io={t_save + t_load:.3f}s ({npz_bytes / 1e6:.2f} MB) | TOTAL={t_f2_total:.2f}s"
    )

    if skip_stock:
        print("  [Stock FAC skipped via --skip-stock-stress]")
        return {
            "n_levels_fac2": int(pkg_f2.levels.n_levels),
            "max_sym_dim": int(t_f2_struct["max_sym_dim"]),
            "n_sym_blocks": int(t_f2_struct["n_sym_blocks"]),
            "n_tr_fac2": int(pkg_f2.transitions[-1].n_transitions),
            "fac2": {
                "setup_s": t_f2_setup,
                "structure": t_f2_struct,
                "transitions": t_f2_tr,
                "npz_save_s": t_save,
                "npz_load_s": t_load,
                "npz_bytes": int(npz_bytes),
                "total_s": t_f2_total,
            },
            "stock_fac": None,
        }

    # --- Arm 2: Stock FAC (exact same configs & omp_threads, via clean pfac timing in subprocess) ---
    # Running stock FAC in an isolated subprocess gives exact per-stage timings (Setup, Structure,
    # TransitionTable, PrintTable) AND guarantees zero memory/cache interference with fac2!
    with tempfile.TemporaryDirectory(prefix="fac_stock_b_") as tmpd:
        driver_py = Path(tmpd) / "run_stock_fac.py"
        out_json = Path(tmpd) / "stock_timings.json"
        closed_repr = repr(closed)
        groups_repr = repr(groups)
        driver_code = f"""
import json, os, time
from gfac import _fac as fac

t0 = time.perf_counter()
fac.InitializeMPI({omp_threads})
fac.SetAtom("Au")
fac.Closed(*{closed_repr})
for gname, cfgs in {groups_repr}:
    fac.Config(gname, *cfgs)
fac.ConfigEnergy(0)
fac.OptimizeRadial(["zn_44"])
fac.ConfigEnergy(1)
t_setup = time.perf_counter() - t0

gnames = [g for g, _ in {groups_repr}]
lev_b = os.path.join({repr(tmpd)}, "au49.lev.b")
tr_b = os.path.join({repr(tmpd)}, "au49.tr.b")
lev_txt = os.path.join({repr(tmpd)}, "au49.lev")
tr_txt = os.path.join({repr(tmpd)}, "au49.tr")

t1 = time.perf_counter()
fac.Structure(lev_b, gnames)
t_struct = time.perf_counter() - t1

t2 = time.perf_counter()
fac.TransitionTable(tr_b, gnames, gnames, -1)
t_tr = time.perf_counter() - t2

t3 = time.perf_counter()
fac.PrintTable(lev_b, lev_txt, 1)
fac.PrintTable(tr_b, tr_txt, 1)
t_print = time.perf_counter() - t3

sizes = {{
    "lev_b": os.path.getsize(lev_b),
    "tr_b": os.path.getsize(tr_b),
    "lev_txt": os.path.getsize(lev_txt),
    "tr_txt": os.path.getsize(tr_txt),
}}
with open({repr(str(out_json))}, "w") as fh:
    json.dump({{
        "setup_s": t_setup,
        "structure_s": t_struct,
        "transition_s": t_tr,
        "print_ascii_s": t_print,
        "sizes": sizes,
    }}, fh)
"""
        driver_py.write_text(driver_code)
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(omp_threads)
        proc = subprocess.run(
            [sys.executable, str(driver_py)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        stock = json.loads(out_json.read_text())

        t_parse0 = time.perf_counter()
        n_lev_stock, n_tr_stock = _parse_fac_ascii_files(
            os.path.join(tmpd, "au49.lev"), os.path.join(tmpd, "au49.tr")
        )
        t_parse = time.perf_counter() - t_parse0

    stock["parse_ascii_s"] = t_parse
    stock_disk_bytes = sum(stock["sizes"].values())
    t_stock_total = (
        stock["setup_s"]
        + stock["structure_s"]
        + stock["transition_s"]
        + stock["print_ascii_s"]
        + t_parse
    )

    # Pure diagonalization estimate: stock Structure = ConstructHamilton + DSPEV + SaveLevels
    # Since ConstructHamilton is identical C code in both arms, subtracting fac2's ConstructHamilton
    # gives the exact CPU DSPEV + SaveLevels portion vs fac2's GPU eigh + commit!
    stock_diag_est = max(stock["structure_s"] - t_f2_struct["construct_hamilton_s"], 1e-6)
    f2_diag_only = t_f2_struct["eigh_gpu_s"]
    sp_diag_pure = stock_diag_est / max(f2_diag_only, 1e-6)
    sp_struct = stock["structure_s"] / max(t_f2_struct["total_structure_s"], 1e-6)
    sp_tr = stock["transition_s"] / max(t_f2_tr["total_tr_s"], 1e-6)
    sp_tr_kernel = stock["transition_s"] / max(t_f2_tr["gpu_gemm_and_filter_s"], 1e-6)
    sp_io = (stock["print_ascii_s"] + t_parse) / max(t_save + t_load, 1e-6)
    sp_e2e = t_stock_total / max(t_f2_total, 1e-6)

    print(
        f"  [Stock FAC {omp_threads}T] n_levels={n_lev_stock:,}, n_E1={n_tr_stock:,}"
    )
    print(
        f"    setup={stock['setup_s']:.2f}s | Structure={stock['structure_s']:.2f}s | "
        f"TransitionTable={stock['transition_s']:.2f}s | PrintTable={stock['print_ascii_s']:.2f}s | "
        f"ASCII_parse={t_parse:.2f}s ({stock_disk_bytes / 1e6:.2f} MB) | TOTAL={t_stock_total:.2f}s"
    )
    print(
        f"  [SPEEDUPS] diag_pure={sp_diag_pure:.1f}x | structure={sp_struct:.1f}x | "
        f"transitions_total={sp_tr:.1f}x (GPU_GEMM_only={sp_tr_kernel:.1f}x) | "
        f"IO={sp_io:.1f}x ({stock_disk_bytes / max(npz_bytes, 1):.1f}x smaller) | E2E={sp_e2e:.1f}x"
    )

    return {
        "n_levels_fac2": int(pkg_f2.levels.n_levels),
        "n_levels_stock": int(n_lev_stock),
        "max_sym_dim": int(t_f2_struct["max_sym_dim"]),
        "n_sym_blocks": int(t_f2_struct["n_sym_blocks"]),
        "n_tr_fac2": int(pkg_f2.transitions[-1].n_transitions),
        "n_tr_stock": int(n_tr_stock),
        "fac2": {
            "setup_s": t_f2_setup,
            "structure": t_f2_struct,
            "transitions": t_f2_tr,
            "npz_save_s": t_save,
            "npz_load_s": t_load,
            "npz_bytes": int(npz_bytes),
            "total_s": t_f2_total,
        },
        "stock_fac": {
            **stock,
            "disk_bytes_total": int(stock_disk_bytes),
            "total_s": t_stock_total,
        },
        "speedups": {
            "diag_pure_vs_dspev": sp_diag_pure,
            "structure_total": sp_struct,
            "transitions_total": sp_tr,
            "transitions_gpu_gemm_only": sp_tr_kernel,
            "io_and_parse": sp_io,
            "disk_size_reduction": stock_disk_bytes / max(npz_bytes, 1),
            "end_to_end": sp_e2e,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="fac2 Gold M-band GPU accuracy & speedup benchmark")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--omp", type=int, default=8)
    ap.add_argument("--sfac", default="sfac")
    ap.add_argument("--skip-stock-stress", action="store_true", help="Skip Stock FAC arm in Case B")
    ap.add_argument("--out-json", default="fac2_au_bench_summary.json")
    args = ap.parse_args()

    gpu_name = torch.cuda.get_device_name(0) if (args.device.startswith("cuda") and torch.cuda.is_available()) else "CPU"
    print(f"fac2 Benchmark | device={args.device} ({gpu_name}) | omp={args.omp} | torch={torch.__version__}")

    summary: Dict[str, Any] = {
        "device": args.device,
        "gpu_name": gpu_name,
        "omp_threads": args.omp,
        "torch_version": torch.__version__,
    }

    summary["case_a_referee"] = run_case_a_referee(args.device, args.omp)
    summary["maxwell_check"] = run_maxwell_check(args.device)
    summary["case_b_stress"] = run_case_b_stress(
        args.device, args.omp, args.sfac, skip_stock=args.skip_stock_stress
    )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved benchmark summary to {out_p}")

    ok = summary["case_a_referee"]["all_gates_passed"] and summary["maxwell_check"]["passed"]
    print(f"OVERALL VERIFICATION: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
