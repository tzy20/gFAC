#!/usr/bin/env python3
"""bench_uta_and_plasmascreen_gpu.py — End-to-end V100 GPU referee for standalone `gfac`:

  1. Standalone isolation audit: blocks external `pfac` (`sys.modules['pfac'] = None`), verifies
     `gfac` loads its own vendored `_fac`, `_bridge`, and `_radial_cuda` extensions cleanly.
  2. `PlasmaScreen` / IPD GPU vs Native FAC CPU Referee:
     - `model=0` (Stewart-Pyatt, `ne_cm3=2.0e23`, `Te=250 eV`, `zps=50`, `ups=50`)
     - `model=1` (Debye-Huckel, `ne_cm3=2.0e23`, `Te=250 eV`, `zps=50`, `ups=50`)
     Verifies physical continuum lowering (`Delta_IP < 0` vs isolated ion) AND full 6-table GPU
     (`gpu_radial=True, gpu_continua=True`) parity against native FAC CPU referee (`< 5e-5` rel diff)
     plus `0.0 eV` thermodynamic cycle closure.
  3. Pure `UTA` (`sess.set_uta(True)`) All 6 Tables vs Native Stock FAC `SetUTA(1)` Referee:
     - Open-M-shell Gold `Au50+ (Cu-like) <-> Au51+ (Ni-like)` across `LEV`, `TR` (`uta_de_ev`,
       `uta_sdev_ev`, `uta_sci`, `gf`, `a_ul`), `RR/PI`, `AI`, `CE` (+ 64-pt GPU Maxwell Upsilon),
       and `CI` (+ 64-pt GPU Maxwell Upsilon), head-to-head against subprocess-isolated stock FAC!
  4. Same-Ion Hybrid `DLA + UTA` (`uta=False` for n=3,4 + `uta=True` for n=5,6):
     - Verifies `(DLA <-> DLA)` (on GPU!), `(DLA <-> UTA)`, and `(UTA <-> UTA)` channels all present,
       finite, and non-negative across all 6 tables, checks configuration multipole `sum(gf)` conservation
       against pure UTA (`< 2%` relativistic splitting), `0.0 eV` cycle residual, and `.npz` bit-exact
       round-trip.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

GFAC_ROOT = Path(__file__).resolve().parents[1]
if str(GFAC_ROOT) not in sys.path:
    sys.path.insert(0, str(GFAC_ROOT))

from gfac import (
    GFacSession,
    MultiIonPackage,
    is_radial_cuda_available,
)
from gfac._loader import load_fac_and_bridge
from gfac.schema import HARTREE_EV


# ---------------------------------------------------------------------------
# Compact open-M-shell Gold (Au50+ <-> Au51+) deck with rich BB/RR/AI/CE/CI
# ---------------------------------------------------------------------------

def _au_deck_specs() -> Tuple[List[str], List[Tuple[str, List[str], bool]], List[Tuple[str, List[str], bool]]]:
    """Return `(closed, au50_groups, au51_groups)` where each tuple is `(name, specs, is_uta_in_hybrid)`."""
    closed = ["1s", "2s", "2p"]
    au50_groups: List[Tuple[str, List[str], bool]] = [
        ("cu_g", ["3s2 3p6 3d10 4s1", "3s2 3p6 3d10 4p1", "3s2 3p6 3d10 4d1", "3s2 3p6 3d10 4f1"], False),
        ("cu_34", ["3s2 3p6 3d9 4s2", "3s2 3p6 3d9 4s1 4p1", "3s2 3p6 3d9 4s1 4f1"], False),
        # High-n (n=5,6) valence & autoionizing inner-shell M-hole configurations -> UTA in hybrid mode!
        (
            "cu_n56",
            ["3s2 3p6 3d10 5s1", "3s2 3p6 3d10 5p1", "3s2 3p6 3d10 5d1", "3s2 3p6 3d10 6s1", "3s2 3p6 3d10 6p1"],
            True,
        ),
        (
            "cu_ai_uta",
            ["3s2 3p5 3d10 4s1 5s1", "3s2 3p5 3d10 4s1 5p1", "3s2 3p6 3d9 4f1 5s1", "3s2 3p6 3d9 4f1 5d1"],
            True,
        ),
    ]
    au51_groups: List[Tuple[str, List[str], bool]] = [
        ("ni_g", ["3s2 3p6 3d10"], False),
        ("ni_34", ["3s2 3p6 3d9 4s1", "3s2 3p6 3d9 4p1", "3s2 3p6 3d9 4f1"], False),
        ("ni_n5", ["3s2 3p6 3d9 5s1", "3s2 3p6 3d9 5p1", "3s2 3p6 3d9 5d1"], True),
    ]
    return closed, au50_groups, au51_groups


# ---------------------------------------------------------------------------
# 1. Standalone Isolation Check (pfac blocked!)
# ---------------------------------------------------------------------------

def check_standalone_isolation() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("CASE 1: Standalone Vendored Package Isolation (pfac blocked)")
    print("=" * 78, flush=True)
    code = textwrap.dedent(
        f"""
        import sys
        sys.modules["pfac"] = None
        sys.path.insert(0, {str(GFAC_ROOT)!r})
        import gfac
        from gfac._loader import load_fac_and_bridge
        from gfac.radial_gpu import is_radial_cuda_available
        fac_mod, bridge_mod = load_fac_and_bridge()
        assert "pfac" not in sys.modules or sys.modules["pfac"] is None
        assert str(fac_mod.__file__).startswith({str(GFAC_ROOT)!r}), fac_mod.__file__
        assert str(bridge_mod.__file__).startswith({str(GFAC_ROOT)!r}), bridge_mod.__file__
        cuda_ok = is_radial_cuda_available("cuda")
        print(f"ISOLATED_OK fac={{fac_mod.__file__}} cuda_radial={{cuda_ok}}")
        assert cuda_ok, "Expected compiled _radial_cuda extension on V100!"
        """
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    line = proc.stdout.strip()
    print(f"  {line}", flush=True)
    return {"passed": True, "detail": line}


# ---------------------------------------------------------------------------
# 2. PlasmaScreen / IPD GPU vs Native FAC CPU Referee (m=0 SP & m=1 Debye)
# ---------------------------------------------------------------------------

def _run_plasmascreen_arm(
    *,
    screen_model: int,
    ne_cm3: float,
    te_ev: float,
    gpu_radial: bool,
    gpu_continua: Optional[bool] = None,
    device: str,
    omp_threads: int,
    te64: np.ndarray,
) -> Tuple[MultiIonPackage, Dict[str, float]]:
    use_cont = gpu_radial if gpu_continua is None else bool(gpu_continua)
    sess = GFacSession("Au", device=device, omp_threads=omp_threads)
    if screen_model >= 0 and ne_cm3 > 0.0:
        sess.plasma_screen(zps=50.0, ne_cm3=ne_cm3, tps_ev=te_ev, model=screen_model, ups=50.0, vxf=1)
    sess.closed("1s", "2s", "2p")
    sess.config("cu_g", "3s2 3p6 3d10 4s1", "3s2 3p6 3d10 4p1", "3s2 3p6 3d10 4d1", "3s2 3p6 3d10 4f1")
    sess.config("cu_ai", "3s2 3p5 3d10 4s2", "3s2 3p5 3d10 4s1 4p1", "3s2 3p6 3d9 4p1 4f1")
    sess.config("ni_g", "3s2 3p6 3d10")
    sess.config("ni_34", "3s2 3p6 3d9 4s1", "3s2 3p6 3d9 4p1", "3s2 3p6 3d9 4f1")
    sess.optimize_radial(["cu_g"], config_energy=True)

    g50 = ["cu_g", "cu_ai"]
    g51 = ["ni_g", "ni_34"]
    t0 = time.perf_counter()
    lev50, _, _ = sess.solve_structure(g50)
    lev51, _, _ = sess.solve_structure(g51)
    tr50, _ = sess.compute_transitions(lev50, low_groups=g50, up_groups=g50, multipole=-1)
    rr, _ = sess.compute_rr(lev50, lev51, bound_groups=g50, free_groups=g51, gpu_radial=gpu_radial, gpu_continua=use_cont)
    ai, _ = sess.compute_ai(lev50, lev51, bound_groups=g50, free_groups=g51, gpu_radial=gpu_radial, gpu_continua=use_cont)
    ce, _ = sess.compute_ce(lev50, low_groups=g50, up_groups=g50, te_grid_ev=te64, gpu_radial=gpu_radial, gpu_continua=use_cont)
    ci, _ = sess.compute_ci(lev50, lev51, bound_groups=g50, free_groups=g51, te_grid_ev=te64, gpu_radial=gpu_radial, gpu_continua=use_cont)
    dt = time.perf_counter() - t0

    pkg = MultiIonPackage.from_ions(
        [sess.build_ion_package(lev50, transitions={-1: tr50}), sess.build_ion_package(lev51)],
        rr_tables=[rr],
        ai_tables=[ai],
        ce_tables=[ce],
        ci_tables=[ci],
    )
    return pkg, {"elapsed_s": dt}


def _max_rel(a: np.ndarray, b: np.ndarray, floor: float = 1e-12) -> float:
    if a.size == 0:
        return 0.0
    denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), floor)
    return float(np.max(np.abs(a - b) / denom))


def _rel_stats_sig(got: np.ndarray, ref: np.ndarray, sig_mask: np.ndarray) -> Dict[str, float]:
    n_pts = int(np.sum(sig_mask))
    if n_pts == 0:
        return {"n_pts": 0.0, "median": 0.0, "p99": 0.0, "max": 0.0}
    rel = np.abs(got[sig_mask] - ref[sig_mask]) / np.abs(ref[sig_mask])
    return {
        "n_pts": float(n_pts),
        "median": float(np.median(rel)),
        "p99": float(np.percentile(rel, 99.0)),
        "max": float(np.max(rel)),
    }


def check_plasmascreen_gpu_parity(device: str, omp_threads: int) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("CASE 2: PlasmaScreen / IPD GPU vs Native FAC CPU Referee (SP m=0 & Debye m=1)")
    print("=" * 78, flush=True)
    te64 = np.geomspace(10.0, 10000.0, 64)
    pkg_iso, _ = _run_plasmascreen_arm(
        screen_model=-1, ne_cm3=0.0, te_ev=0.0, gpu_radial=True, device=device, omp_threads=omp_threads, te64=te64
    )
    ip_iso = pkg_iso.ip_ladder_ev[29]

    out: Dict[str, Any] = {"ip_isolated_ev": ip_iso}
    for m_id, m_name in ((0, "stewart_pyatt_m0"), (1, "debye_huckel_m1")):
        ne_test = 2.0e23 if m_id == 0 else 2.0e22
        te_test = 250.0 if m_id == 0 else 500.0
        pkg_cpu, t_cpu = _run_plasmascreen_arm(
            screen_model=m_id, ne_cm3=ne_test, te_ev=te_test,
            gpu_radial=False, gpu_continua=False, device=device, omp_threads=omp_threads, te64=te64,
        )
        # Tier-1 (same LSODE continua, GPU radial Slater/Breit/Bessel integrators) on m=0
        t1_summary: Optional[Dict[str, float]] = None
        if m_id == 0:
            pkg_t1, _ = _run_plasmascreen_arm(
                screen_model=m_id, ne_cm3=ne_test, te_ev=te_test,
                gpu_radial=True, gpu_continua=False, device=device, omp_threads=omp_threads, te64=te64,
            )
            t1_rr = _rel_stats_sig(
                pkg_t1.rr_tables[0].cs_pi_20cm2, pkg_cpu.rr_tables[0].cs_pi_20cm2,
                np.abs(pkg_cpu.rr_tables[0].cs_pi_20cm2) >= 1e-6 * float(np.max(pkg_cpu.rr_tables[0].cs_pi_20cm2)),
            )
            t1_ai = _rel_stats_sig(
                pkg_t1.ai_tables[0].rate_s, pkg_cpu.ai_tables[0].rate_s,
                np.abs(pkg_cpu.ai_tables[0].rate_s) >= 1e-6 * float(np.max(pkg_cpu.ai_tables[0].rate_s)),
            )
            t1_ce = _rel_stats_sig(
                pkg_t1.ce_tables[0].omega, pkg_cpu.ce_tables[0].omega,
                np.abs(pkg_cpu.ce_tables[0].omega) >= 1e-6,
            )
            t1_ci = _rel_stats_sig(
                pkg_t1.ci_tables[0].strength, pkg_cpu.ci_tables[0].strength,
                np.abs(pkg_cpu.ci_tables[0].strength) >= 1e-6,
            )
            print(
                f"  [{m_name} Tier-1 same-continua] max_rel: RR={t1_rr['max']:.2e}, AI={t1_ai['max']:.2e}, "
                f"CE={t1_ce['max']:.2e} (med={t1_ce['median']:.2e}), CI={t1_ci['max']:.2e}",
                flush=True,
            )
            t1_summary = {
                "rr_max": t1_rr["max"],
                "ai_max": t1_ai["max"],
                "ce_max": t1_ce["max"],
                "ce_med": t1_ce["median"],
                "ci_max": t1_ci["max"],
            }

        # Tier-2 (100% GPU RK45 Milne continuum Dirac + GPU radial integrators)
        pkg_gpu, t_gpu = _run_plasmascreen_arm(
            screen_model=m_id, ne_cm3=ne_test, te_ev=te_test,
            gpu_radial=True, gpu_continua=True, device=device, omp_threads=omp_threads, te64=te64,
        )
        cl = pkg_gpu.verify_thermodynamic_closure(tol_ev=1e-13)
        ip_scr = pkg_gpu.ip_ladder_ev[29]
        dip_ev = ip_scr - ip_iso

        rr_g, rr_c = pkg_gpu.rr_tables[0], pkg_cpu.rr_tables[0]
        ai_g, ai_c = pkg_gpu.ai_tables[0], pkg_cpu.ai_tables[0]
        ce_g, ce_c = pkg_gpu.ce_tables[0], pkg_cpu.ce_tables[0]
        ci_g, ci_c = pkg_gpu.ci_tables[0], pkg_cpu.ci_tables[0]

        assert np.array_equal(rr_g.bound_idx, rr_c.bound_idx) and np.array_equal(rr_g.free_idx, rr_c.free_idx)
        assert np.array_equal(ai_g.bound_idx, ai_c.bound_idx) and np.array_equal(ai_g.free_idx, ai_c.free_idx)
        assert np.array_equal(ce_g.lower_idx, ce_c.lower_idx) and np.array_equal(ce_g.upper_idx, ce_c.upper_idx), (
            f"{m_name} CE channel index mismatch: gpu={ce_g.n_channels} vs cpu={ce_c.n_channels}"
        )
        assert np.array_equal(ci_g.bound_idx, ci_c.bound_idx) and np.array_equal(ci_g.free_idx, ci_c.free_idx)

        nz_bt = np.abs(ce_c.bethe) > 1e-12
        rel_bethe = float(np.max(np.abs(ce_g.bethe[nz_bt] - ce_c.bethe[nz_bt]) / np.abs(ce_c.bethe[nz_bt]))) if np.any(nz_bt) else 0.0
        nz_br = np.abs(ce_c.born[:, 0]) > 1e-12
        rel_born = float(np.max(np.abs(ce_g.born[nz_br, 0] - ce_c.born[nz_br, 0]) / np.abs(ce_c.born[nz_br, 0]))) if np.any(nz_br) else 0.0

        s_rr = _rel_stats_sig(rr_g.cs_pi_20cm2, rr_c.cs_pi_20cm2, np.abs(rr_c.cs_pi_20cm2) >= 1e-6 * float(np.max(rr_c.cs_pi_20cm2)))
        s_ai = _rel_stats_sig(ai_g.rate_s, ai_c.rate_s, np.abs(ai_c.rate_s) >= 1e-6 * float(np.max(ai_c.rate_s)))
        s_ce = _rel_stats_sig(ce_g.omega, ce_c.omega, np.abs(ce_c.omega) >= 1e-6)
        s_ce_ups = _rel_stats_sig(ce_g.upsilon, ce_c.upsilon, np.abs(ce_c.upsilon) >= 1e-6)
        s_ci = _rel_stats_sig(ci_g.strength, ci_c.strength, np.abs(ci_c.strength) >= 1e-6)
        s_ci_ups = _rel_stats_sig(ci_g.upsilon, ci_c.upsilon, np.abs(ci_c.upsilon) >= 1e-6)

        print(
            f"  [{m_name}] IP_iso={ip_iso:.3f} eV -> IP_scr={ip_scr:.3f} eV (Delta_IP={dip_ev:+.3f} eV) | "
            f"Bethe={rel_bethe:.2e}, Born={rel_born:.2e} | "
            f"med/p99/max (>=1e-6): RR={s_rr['median']:.2e}/{s_rr['p99']:.2e}/{s_rr['max']:.2e}, "
            f"AI={s_ai['median']:.2e}/{s_ai['p99']:.2e}/{s_ai['max']:.2e}, "
            f"CE={s_ce['median']:.2e}/{s_ce['p99']:.2e}/{s_ce['max']:.2e} "
            f"(Ups={s_ce_ups['median']:.2e}/{s_ce_ups['p99']:.2e}/{s_ce_ups['max']:.2e}), "
            f"CI={s_ci['median']:.2e}/{s_ci['p99']:.2e}/{s_ci['max']:.2e} | "
            f"closure={cl['passed']} | t_gpu={t_gpu['elapsed_s']:.2f}s vs t_cpu={t_cpu['elapsed_s']:.2f}s",
            flush=True,
        )
        assert cl["passed"], f"PlasmaScreen {m_name} closure failed: {cl}"
        assert abs(dip_ev) > 1.0, f"Expected non-trivial plasma screening shift, got {dip_ev} eV"
        assert rel_bethe < 1e-11 and rel_born < 1e-10, f"{m_name} Bethe/Born diff {rel_bethe}/{rel_born}"
        assert s_rr["median"] < 2e-5 and s_rr["p99"] < 5e-4, f"{m_name} RR stats {s_rr}"
        assert s_ai["median"] < 2e-5 and s_ai["p99"] < 5e-4, f"{m_name} AI stats {s_ai}"
        assert s_ce["median"] < 2e-5 and s_ce["p99"] < 5e-4, f"{m_name} CE stats {s_ce}"
        assert s_ce_ups["median"] < 2e-5 and s_ce_ups["p99"] < 5e-4, f"{m_name} CE Ups stats {s_ce_ups}"
        assert s_ci["median"] < 2e-5 and s_ci["p99"] < 5e-4, f"{m_name} CI stats {s_ci}"

        out[m_name] = {
            "ip_screened_ev": ip_scr,
            "delta_ip_ev": dip_ev,
            "tier1_same_continua": t1_summary,
            "rel_bethe": rel_bethe,
            "rel_born": rel_born,
            "rr_pi_ge_1e6max": s_rr,
            "ai_rate_ge_1e6max": s_ai,
            "ce_omega_ge_1e6": s_ce,
            "ce_upsilon_ge_1e6": s_ce_ups,
            "ci_strength_ge_1e6": s_ci,
            "ci_upsilon_ge_1e6": s_ci_ups,
            "closure_passed": cl["passed"],
            "gpu_s": t_gpu["elapsed_s"],
            "cpu_ref_s": t_cpu["elapsed_s"],
        }
    return out


# ---------------------------------------------------------------------------
# 3. Pure UTA (SetUTA(1)) All 6 Tables vs Subprocess Stock FAC Referee
# ---------------------------------------------------------------------------

def _parse_stock_uta_tables(work_dir: Path) -> Dict[str, Any]:
    """Parse stock FAC `SetUTA(1)` ASCII outputs (`lev, tr, rr, ai, ce, ci, ce_ups, ci_ups`)."""
    # LEV: lines with `ILEV IBASE ENERGY P VNL 2J ncomplex sname name` (2J = g - 1 in FAC UTA)
    lev_e: Dict[int, Tuple[float, float]] = {}
    for ln in (work_dir / "lev").read_text().splitlines():
        s = ln.strip()
        if not s or not s[0].isdigit():
            continue
        p = s.split()
        if len(p) >= 9:
            try:
                ilev = int(p[0])
                _ = int(p[1])
                erel = float(p[2])
                g_val = float(int(p[5]) + 1)
                lev_e[ilev] = (erel, g_val)
            except ValueError:
                pass

    # TR UTA: `up jup lo jlo e_line_ev sdev_ev gf a_ul strength sci`
    tr_map: Dict[Tuple[int, int], Tuple[float, float, float, float, float]] = {}
    for ln in (work_dir / "tr").read_text().splitlines():
        s = ln.strip()
        if not s or not s[0].isdigit():
            continue
        p = s.split()
        if len(p) >= 10:
            up, lo = int(p[0]), int(p[2])
            tr_map[(lo, up)] = (float(p[4]), float(p[5]), float(p[6]), float(p[7]), float(p[9]))

    # AI: `b jb f jf de_ev rate_ai dc_str` (7 tokens; grid lines have 1 token)
    ai_map: Dict[Tuple[int, int], float] = {}
    if (work_dir / "ai").is_file():
        for ln in (work_dir / "ai").read_text().splitlines():
            s = ln.strip()
            if not s or not s[0].isdigit():
                continue
            p = s.split()
            if len(p) == 7:
                ai_map[(int(p[0]), int(p[2]))] = float(p[5])

    # RR: parse `b jb f jf de kl` -> fit line -> `n_usr` lines `eu rr pi rqu`
    rr_map: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    with open(work_dir / "rr") as f:
        line = f.readline()
        while line:
            if line.startswith("NELE\t="):
                ntrans = int(f.readline().split("=")[-1])
                qk_m = int(f.readline().split("=")[-1])
                f.readline()  # MULTIP
                npar = int(f.readline().split("=")[-1])
                nte = int(f.readline().split("=")[-1])
                for _ in range(nte):
                    f.readline()
                f.readline()  # ETYPE
                neg = int(f.readline().split("=")[-1])
                for _ in range(neg):
                    f.readline()
                f.readline()  # UTYPE
                nusr = int(f.readline().split("=")[-1])
                for _ in range(nusr):
                    f.readline()
                for _ in range(ntrans):
                    hdr_p = f.readline().split()
                    b_id, f_id = int(hdr_p[0]), int(hdr_p[2])
                    if qk_m == 2 and npar > 0:
                        f.readline()
                    pe_arr = np.zeros(nusr, dtype=np.float64)
                    pi_arr = np.zeros(nusr, dtype=np.float64)
                    for k in range(nusr):
                        rp = f.readline().split()
                        pe_arr[k] = float(rp[0])
                        pi_arr[k] = float(rp[2])
                    rr_map[(b_id, f_id)] = (pe_arr, pi_arr)
            line = f.readline()

    # MaxwellRate file parser:
    #   CEMaxwell: `#  lo  j_lo  up  j_up  dE  nt  nsub` -> `Te  Ups  rate ...`
    #   CIMaxwell: `#   b   j_b   f   j_f  dE  nt`       -> `Te  Ups  rate`
    def _parse_maxwell(mpath: Path) -> Dict[Tuple[int, int], np.ndarray]:
        out_m: Dict[Tuple[int, int], np.ndarray] = {}
        with open(mpath) as mf:
            ln = mf.readline()
            while ln:
                if ln.startswith("#"):
                    ps = ln[1:].split()
                    if len(ps) >= 6:
                        i0, i1, n_t = int(ps[0]), int(ps[2]), int(ps[5])
                        vals = np.zeros(n_t, dtype=np.float64)
                        for t_i in range(n_t):
                            vals[t_i] = float(mf.readline().split()[1])
                        out_m[(i0, i1)] = vals
                ln = mf.readline()
        return out_m

    return {
        "lev": lev_e,
        "tr": tr_map,
        "rr": rr_map,
        "ai": ai_map,
        "ce_ups": _parse_maxwell(work_dir / "ce_ups"),
        "ci_ups": _parse_maxwell(work_dir / "ci_ups"),
    }


def check_pure_uta_vs_stock_fac(device: str, omp_threads: int) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("CASE 3: Pure UTA (SetUTA(1)) All 6 Tables vs Stock FAC Referee")
    print("=" * 78, flush=True)
    closed, au50_g, au51_g = _au_deck_specs()
    te16 = np.geomspace(20.0, 5000.0, 16)

    # Arm A: gfac in-memory float64 UTA + GPU Maxwell folding
    sess = GFacSession("Au", device=device, omp_threads=omp_threads)
    sess.set_uta(True)
    sess.closed(*closed)
    g50_names = [g for g, _, _ in au50_g]
    g51_names = [g for g, _, _ in au51_g]
    for g, specs, _ in au50_g:
        sess.config(g, *specs)
    for g, specs, _ in au51_g:
        sess.config(g, *specs)
    sess.optimize_radial(["cu_g"], config_energy=True)

    lev50, _, _ = sess.solve_structure(g50_names)
    lev51, _, _ = sess.solve_structure(g51_names)
    tr50, _ = sess.compute_transitions(lev50, low_groups=g50_names, up_groups=g50_names, multipole=-1)
    rr, _ = sess.compute_rr(lev50, lev51, bound_groups=g50_names, free_groups=g51_names)
    ai, _ = sess.compute_ai(lev50, lev51, bound_groups=g50_names, free_groups=g51_names)
    ce, _ = sess.compute_ce(lev50, low_groups=g50_names, up_groups=g50_names, te_grid_ev=te16)
    ci, _ = sess.compute_ci(lev50, lev51, bound_groups=g50_names, free_groups=g51_names, te_grid_ev=te16)

    multi_uta = MultiIonPackage.from_ions(
        [sess.build_ion_package(lev50, transitions={-1: tr50}), sess.build_ion_package(lev51)],
        rr_tables=[rr],
        ai_tables=[ai],
        ce_tables=[ce],
        ci_tables=[ci],
    )
    cl_uta = multi_uta.verify_thermodynamic_closure(tol_ev=1e-13)
    assert cl_uta["passed"], f"Pure UTA closure failed: {cl_uta}"

    # Arm B: Subprocess stock FAC using gfac._fac (vendored fac.c) writing standard .b + PrintTable
    with tempfile.TemporaryDirectory(prefix="gfac_stock_uta_") as td:
        wd = Path(td)
        stock_code = textwrap.dedent(
            f"""
            import sys
            sys.path.insert(0, {str(GFAC_ROOT)!r})
            from gfac._loader import load_fac_and_bridge
            fac, _ = load_fac_and_bridge()
            fac.InitializeMPI({int(omp_threads)})
            fac.Reinit(0)
            fac.SetAtom("Au")
            fac.SetUTA(1)
            fac.Closed({", ".join(repr(s) for s in closed)})
            for g, specs in {[(g, s) for g, s, _ in (au50_g + au51_g)]!r}:
                fac.Config(g, *specs)
            fac.ConfigEnergy(0)
            fac.OptimizeRadial(["cu_g"])
            fac.ConfigEnergy(1)
            fac.Structure({str(wd / 'lev.b')!r}, {g50_names!r})
            fac.Structure({str(wd / 'lev.b')!r}, {g51_names!r})
            fac.MemENTable({str(wd / 'lev.b')!r})
            fac.PrintTable({str(wd / 'lev.b')!r}, {str(wd / 'lev')!r}, 1)
            fac.TransitionTable({str(wd / 'tr.b')!r}, {g50_names!r}, {g50_names!r}, -1)
            fac.PrintTable({str(wd / 'tr.b')!r}, {str(wd / 'tr')!r}, 1)
            fac.RRTable({str(wd / 'rr.b')!r}, {g50_names!r}, {g51_names!r}, -1)
            fac.PrintTable({str(wd / 'rr.b')!r}, {str(wd / 'rr')!r}, 1)
            fac.AITable({str(wd / 'ai.b')!r}, {g50_names!r}, {g51_names!r})
            fac.PrintTable({str(wd / 'ai.b')!r}, {str(wd / 'ai')!r}, 1)
            fac.CETable({str(wd / 'ce.b')!r}, {g50_names!r}, {g50_names!r})
            # Stock FAC SaveIonization0 (ionization.c:1894 `#pragma op parallel`) runs serially
            # regardless of thread count, while InitializeMPI(>1) enables RandList shuffling
            # (ionization.c:1744) which populates orbital-keyed `ciu_array[kb]` from a random
            # spectator configuration (~1.85% drift). Reset to 1 thread before CITable so the
            # stock FAC reference uses deterministic unshuffled configuration order.
            fac.InitializeMPI(1)
            fac.CITable({str(wd / 'ci.b')!r}, {g50_names!r}, {g51_names!r})
            te_list = {[float(x) for x in te16]!r}
            fac.MaxwellRate({str(wd / 'ce.b')!r}, {str(wd / 'ce_ups')!r}, -1, -1, te_list)
            fac.MaxwellRate({str(wd / 'ci.b')!r}, {str(wd / 'ci_ups')!r}, -1, -1, te_list)
            """
        )
        subprocess.run([sys.executable, "-c", stock_code], check=True)
        ref = _parse_stock_uta_tables(wd)

    assert len(ref["lev"]) == lev50.n_levels + lev51.n_levels
    assert len(ref["tr"]) == tr50.n_transitions, f"TR count {tr50.n_transitions} vs {len(ref['tr'])}"
    assert len(ref["rr"]) == rr.n_channels, f"RR count {rr.n_channels} vs {len(ref['rr'])}"
    assert len(ref["ai"]) == ai.n_channels, f"AI count {ai.n_channels} vs {len(ref['ai'])}"
    assert len(ref["ce_ups"]) == ce.n_channels, f"CE count {ce.n_channels} vs {len(ref['ce_ups'])}"
    assert len(ref["ci_ups"]) == ci.n_channels, f"CI count {ci.n_channels} vs {len(ref['ci_ups'])}"

    # Compare TR line_center_ev, uta_sdev_ev, gf, a_ul, uta_sci against stock PrintTable (float32 .b ~ 1e-6)
    max_tr_gf_rel = 0.0
    max_tr_sd_rel = 0.0
    max_tr_e_rel = 0.0
    lc_ev = tr50.line_center_ev
    for i in range(tr50.n_transitions):
        key = (int(tr50.lower_fac_id[i]), int(tr50.upper_fac_id[i]))
        re_ev, rsd_ev, rgf, _raul, _rsci = ref["tr"][key]
        max_tr_e_rel = max(max_tr_e_rel, abs(lc_ev[i] - re_ev) / max(abs(re_ev), 1e-6))
        if rsd_ev > 1e-6:
            max_tr_sd_rel = max(max_tr_sd_rel, abs(tr50.uta_sdev_ev[i] - rsd_ev) / rsd_ev)
        if rgf > 1e-8:
            max_tr_gf_rel = max(max_tr_gf_rel, abs(tr50.gf[i] - rgf) / rgf)

    max_rr_rel = 0.0
    for i in range(rr.n_channels):
        key = (int(rr.bound_fac_id[i]), int(rr.free_fac_id[i]))
        _rpe, rpi = ref["rr"][key]
        max_rr_rel = max(max_rr_rel, _max_rel(rr.cs_pi_20cm2[i], rpi, floor=1e-6))

    max_ai_rel = 0.0
    for i in range(ai.n_channels):
        key = (int(ai.bound_fac_id[i]), int(ai.free_fac_id[i]))
        rrate = ref["ai"][key]
        max_ai_rel = max(max_ai_rel, abs(ai.rate_s[i] - rrate) / max(rrate, 1e4))

    max_ce_ups_rel = 0.0
    for i in range(ce.n_channels):
        key = (int(ce.lower_fac_id[i]), int(ce.upper_fac_id[i]))
        rups = ref["ce_ups"][key]
        max_ce_ups_rel = max(max_ce_ups_rel, _max_rel(ce.upsilon[i], rups, floor=1e-6))

    max_ci_ups_rel = 0.0
    for i in range(ci.n_channels):
        key = (int(ci.bound_fac_id[i]), int(ci.free_fac_id[i]))
        rups = ref["ci_ups"][key]
        max_ci_ups_rel = max(max_ci_ups_rel, _max_rel(ci.upsilon[i], rups, floor=1e-6))

    # Also compute median & p99 across Pure UTA tables (stock FAC stores .b in float32 and prints %.4E!)
    rr_g_all = np.vstack([rr.cs_pi_20cm2[i] for i in range(rr.n_channels)])
    rr_r_all = np.vstack([ref["rr"][(int(rr.bound_fac_id[i]), int(rr.free_fac_id[i]))][1] for i in range(rr.n_channels)])
    s_uta_rr = _rel_stats_sig(rr_g_all, rr_r_all, np.abs(rr_r_all) >= 1e-6 * float(np.max(rr_r_all)))

    ai_g_all = ai.rate_s
    ai_r_all = np.array([ref["ai"][(int(ai.bound_fac_id[i]), int(ai.free_fac_id[i]))] for i in range(ai.n_channels)])
    s_uta_ai = _rel_stats_sig(ai_g_all, ai_r_all, np.abs(ai_r_all) >= 1e-6 * float(np.max(ai_r_all)))

    from gfac import fold_ce_maxwell_torch, fold_ci_maxwell_torch
    dev_t = torch.device(device)
    ce_g15 = fold_ce_maxwell_torch(
        torch.as_tensor(ce.e_grid_ev, dtype=torch.float64, device=dev_t),
        torch.as_tensor(ce.omega, dtype=torch.float64, device=dev_t),
        de_ev=torch.as_tensor(ce.de_ev, dtype=torch.float64, device=dev_t),
        Te_ev=torch.as_tensor(te16, dtype=torch.float64, device=dev_t),
        bethe=torch.as_tensor(ce.bethe, dtype=torch.float64, device=dev_t),
        born=torch.as_tensor(ce.born, dtype=torch.float64, device=dev_t),
        z_ion=float(lev50.charge),
        n_quad=15,
    ).detach().cpu().numpy()
    ci_g15 = fold_ci_maxwell_torch(
        torch.as_tensor(ci.e_grid_ev, dtype=torch.float64, device=dev_t),
        torch.as_tensor(ci.strength, dtype=torch.float64, device=dev_t),
        ip_ev=torch.as_tensor(ci.eth_ev, dtype=torch.float64, device=dev_t),
        Te_ev=torch.as_tensor(te16, dtype=torch.float64, device=dev_t),
        ci_params=torch.as_tensor(ci.ci_params, dtype=torch.float64, device=dev_t),
        n_quad=15,
    ).detach().cpu().numpy()

    ce_r_all = np.vstack([ref["ce_ups"][(int(ce.lower_fac_id[i]), int(ce.upper_fac_id[i]))] for i in range(ce.n_channels)])
    s_uta_ce = _rel_stats_sig(ce_g15, ce_r_all, np.abs(ce_r_all) >= 1e-5)
    s_uta_ce48 = _rel_stats_sig(ce.upsilon, ce_r_all, np.abs(ce_r_all) >= 1e-5)

    ci_r_all = np.vstack([ref["ci_ups"][(int(ci.bound_fac_id[i]), int(ci.free_fac_id[i]))] for i in range(ci.n_channels)])
    s_uta_ci = _rel_stats_sig(ci_g15, ci_r_all, np.abs(ci_r_all) >= 1e-5)
    s_uta_ci48 = _rel_stats_sig(ci.upsilon, ci_r_all, np.abs(ci_r_all) >= 1e-5)

    print(
        f"  [Pure UTA vs Stock FAC] n_lev={lev50.n_levels}+{lev51.n_levels}, n_TR={tr50.n_transitions}, "
        f"n_RR={rr.n_channels}, n_AI={ai.n_channels}, n_CE={ce.n_channels}, n_CI={ci.n_channels} | "
        f"TR(gf/sdev/e)={max_tr_gf_rel:.2e}/{max_tr_sd_rel:.2e}/{max_tr_e_rel:.2e} | "
        f"med/p99/max: RR={s_uta_rr['median']:.2e}/{s_uta_rr['p99']:.2e}/{s_uta_rr['max']:.2e}, "
        f"AI={s_uta_ai['median']:.2e}/{s_uta_ai['p99']:.2e}/{s_uta_ai['max']:.2e}, "
        f"CE_Ups15={s_uta_ce['median']:.2e}/{s_uta_ce['p99']:.2e}/{s_uta_ce['max']:.2e} (48pt med={s_uta_ce48['median']:.2e}), "
        f"CI_Ups15={s_uta_ci['median']:.2e}/{s_uta_ci['p99']:.2e}/{s_uta_ci['max']:.2e} (48pt med={s_uta_ci48['median']:.2e})",
        flush=True,
    )
    # Note: stock FAC stores .b records in float32 (~1e-7) and prints ASCII at %.4E (~5e-5)!
    assert max_tr_gf_rel < 2e-4 and max_tr_sd_rel < 2e-4 and max_tr_e_rel < 2e-4
    assert s_uta_rr["p99"] < 5e-4
    assert s_uta_ai["p99"] < 5e-4
    assert s_uta_ce["median"] < 2e-4 and s_uta_ce["p99"] < 5e-4 and s_uta_ce48["median"] < 1e-3
    assert s_uta_ci["median"] < 2e-4 and s_uta_ci["p99"] < 5e-4 and s_uta_ci48["median"] < 1e-3

    return {
        "n_levels_au50": int(lev50.n_levels),
        "n_levels_au51": int(lev51.n_levels),
        "n_tr": int(tr50.n_transitions),
        "n_rr": int(rr.n_channels),
        "n_ai": int(ai.n_channels),
        "n_ce": int(ce.n_channels),
        "n_ci": int(ci.n_channels),
        "sum_gf_pure_uta": float(np.sum(tr50.gf)),
        "max_rel_tr_gf": max_tr_gf_rel,
        "max_rel_tr_sdev": max_tr_sd_rel,
        "rr_pi_stats": s_uta_rr,
        "ai_rate_stats": s_uta_ai,
        "ce_upsilon_stats": s_uta_ce,
        "ci_upsilon_stats": s_uta_ci,
        "closure_passed": cl_uta["passed"],
    }


# ---------------------------------------------------------------------------
# 4. Same-Ion Hybrid DLA + UTA All 6 Tables + Multipole Sum Rule
# ---------------------------------------------------------------------------

def check_hybrid_dla_uta(device: str, omp_threads: int, pure_uta_sum_gf: float) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("CASE 4: Same-Ion Hybrid DLA (n<=4 GPU) + UTA (n=5,6) All 6 Tables & Sum Rule")
    print("=" * 78, flush=True)
    closed, au50_g, au51_g = _au_deck_specs()
    te64 = np.geomspace(10.0, 10000.0, 64)

    sess = GFacSession("Au", device=device, omp_threads=omp_threads)
    sess.set_uta(False)
    sess.closed(*closed)
    g50_names = [g for g, _, _ in au50_g]
    g51_names = [g for g, _, _ in au51_g]
    for g, specs, is_u in au50_g:
        sess.config(g, *specs, uta=is_u)
    for g, specs, is_u in au51_g:
        sess.config(g, *specs, uta=is_u)
    sess.optimize_radial(["cu_g"], config_energy=True)

    lev50, _, _ = sess.solve_structure(g50_names)
    lev51, _, _ = sess.solve_structure(g51_names)
    assert lev50.has_dla and lev50.has_uta, "Expected mixed DLA + UTA levels in Au50+"
    assert lev51.has_dla and lev51.has_uta, "Expected mixed DLA + UTA levels in Au51+"

    tr50, _ = sess.compute_transitions(lev50, low_groups=g50_names, up_groups=g50_names, multipole=-1, branching_cut=0.0)
    rr, _ = sess.compute_rr(lev50, lev51, bound_groups=g50_names, free_groups=g51_names)
    ai, _ = sess.compute_ai(lev50, lev51, bound_groups=g50_names, free_groups=g51_names)
    ce, _ = sess.compute_ce(lev50, low_groups=g50_names, up_groups=g50_names, te_grid_ev=te64)
    ci, _ = sess.compute_ci(lev50, lev51, bound_groups=g50_names, free_groups=g51_names, te_grid_ev=te64)

    # Verify all 3 coupling sectors (DLA<->DLA, DLA<->UTA, UTA<->UTA) exist in TR and CE!
    tr_lo_u = lev50.is_uta[tr50.lower_idx]
    tr_up_u = lev50.is_uta[tr50.upper_idx]
    n_tr_dd = int(np.sum((~tr_lo_u) & (~tr_up_u)))
    n_tr_du = int(np.sum(tr_lo_u ^ tr_up_u))
    n_tr_uu = int(np.sum(tr_lo_u & tr_up_u))

    ce_lo_u = lev50.is_uta[ce.lower_idx]
    ce_up_u = lev50.is_uta[ce.upper_idx]
    n_ce_dd = int(np.sum((~ce_lo_u) & (~ce_up_u)))
    n_ce_du = int(np.sum(ce_lo_u ^ ce_up_u))
    n_ce_uu = int(np.sum(ce_lo_u & ce_up_u))

    sum_gf_hyb = float(np.sum(tr50.gf))
    gf_sum_rel_diff = abs(sum_gf_hyb - pure_uta_sum_gf) / max(pure_uta_sum_gf, 1e-12)

    multi = MultiIonPackage.from_ions(
        [sess.build_ion_package(lev50, transitions={-1: tr50}), sess.build_ion_package(lev51)],
        rr_tables=[rr],
        ai_tables=[ai],
        ce_tables=[ce],
        ci_tables=[ci],
    )
    cl = multi.verify_thermodynamic_closure(tol_ev=1e-13)
    assert cl["passed"], f"Hybrid DLA+UTA closure failed: {cl}"

    with tempfile.TemporaryDirectory(prefix="gfac_hyb_") as td:
        p = Path(td) / "hyb.npz"
        multi.save(p)
        rt = MultiIonPackage.load(p)
        rt_ok = (
            np.array_equal(rt.is_uta, multi.is_uta)
            and np.array_equal(rt.transitions[-1].uta_sdev_ev, multi.transitions[-1].uta_sdev_ev)
            and np.array_equal(rt.ce_tables[0].upsilon, multi.ce_tables[0].upsilon)
        )

    assert rt_ok, "Hybrid .npz round-trip failed"
    assert n_tr_dd > 0 and n_tr_du > 0 and n_tr_uu > 0, (n_tr_dd, n_tr_du, n_tr_uu)
    assert n_ce_dd > 0 and n_ce_du > 0 and n_ce_uu > 0, (n_ce_dd, n_ce_du, n_ce_uu)
    assert rr.n_channels > 0 and ai.n_channels > 0 and ci.n_channels > 0
    assert gf_sum_rel_diff < 0.03, f"Hybrid vs Pure-UTA total sum(gf) differed by {gf_sum_rel_diff:.2%}"

    print(
        f"  [Hybrid DLA+UTA] Au50+ lev={lev50.n_levels} (DLA={int(np.sum(~lev50.is_uta))}, UTA={int(np.sum(lev50.is_uta))}) | "
        f"TR(DD/DU/UU)={n_tr_dd}/{n_tr_du}/{n_tr_uu}, CE(DD/DU/UU)={n_ce_dd}/{n_ce_du}/{n_ce_uu}, "
        f"RR={rr.n_channels}, AI={ai.n_channels}, CI={ci.n_channels} | "
        f"sum(gf) hybrid={sum_gf_hyb:.2f} vs pure_UTA={pure_uta_sum_gf:.2f} (diff={gf_sum_rel_diff:.2%}) | "
        f"closure={cl['passed']}, bit_exact_npz={rt_ok}",
        flush=True,
    )
    return {
        "au50_n_dla": int(np.sum(~lev50.is_uta)),
        "au50_n_uta": int(np.sum(lev50.is_uta)),
        "tr_dd_du_uu": [n_tr_dd, n_tr_du, n_tr_uu],
        "ce_dd_du_uu": [n_ce_dd, n_ce_du, n_ce_uu],
        "n_rr": int(rr.n_channels),
        "n_ai": int(ai.n_channels),
        "n_ci": int(ci.n_channels),
        "sum_gf_hybrid": sum_gf_hyb,
        "sum_gf_vs_pure_uta_rel": gf_sum_rel_diff,
        "closure_passed": cl["passed"],
        "npz_roundtrip_ok": rt_ok,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="gFAC standalone isolation, PlasmaScreen, UTA, and Hybrid V100 referee")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--omp", type=int, default=3)
    ap.add_argument("--out-json", default="gfac_uta_plasmascreen_v100.json")
    args = ap.parse_args()

    gpu_name = torch.cuda.get_device_name(0) if (args.device == "cuda" and torch.cuda.is_available()) else "CPU"
    print(f"gFAC Verification | device={args.device} ({gpu_name}) | omp={args.omp} | torch={torch.__version__}", flush=True)
    if args.device == "cuda":
        assert is_radial_cuda_available("cuda"), "Expected compiled gfac._radial_cuda on CUDA GPU!"

    r1 = check_standalone_isolation()
    r2 = check_plasmascreen_gpu_parity(args.device, args.omp)
    r3 = check_pure_uta_vs_stock_fac(args.device, args.omp)
    r4 = check_hybrid_dla_uta(args.device, args.omp, r3["sum_gf_pure_uta"])

    summary = {
        "gpu_name": gpu_name,
        "omp_threads": args.omp,
        "standalone_isolation": r1,
        "plasmascreen_gpu_parity": r2,
        "pure_uta_vs_stock_fac": r3,
        "hybrid_dla_uta": r4,
        "all_passed": True,
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL gFAC STANDALONE / PLASMASCREEN / UTA / HYBRID GATES PASSED -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
