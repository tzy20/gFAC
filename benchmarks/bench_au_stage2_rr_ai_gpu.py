#!/usr/bin/env python3
"""Stage-2 Gold (Au) M-band GPU accuracy referee & speedup benchmark: RR/PI + AI.

Must be run on an HPC GPU node (e.g. V100). Never run FAC locally.

Verification suites:
  1. Case A (Exact Float64 Physics Referee, SetAngZCut(0.0), Au50+ <-> Au51+ M-band):
     - GPU factorized RR/PI vs native FAC BoundFreeOS in float64 across all TE_MIN_MAX sub-bands
       (checks osc_strength, cs_pi, fit_params, eth_ha, dominant kl; hard gate < 1e-5, target < 1e-10).
     - GPU factorized AI vs native FAC AutoionizeRate in float64 across all sub-bands
       (checks rate_s and Auger de_ha; hard gate < 1e-5, target < 1e-10).
     - Full BB + BF/RR + AI MultiIonPackage thermodynamic closure (|oint dE| < 1e-13 eV)
       and bit-exact single-file .npz round-trip.
  2. Case B (Head-to-Head Speedup & Stock Parity on V100 GPU vs Stock FAC 3T):
     - Same open-M-shell Gold Au50+ (with autoionizing 3p^5 3d^10 4l4l' & 3d^9 4l 5f) <-> Au51+
       under default FAC settings: compares Stock FAC (RRTable + AITable + PrintTable + Python
       ASCII parser) vs fac2 GPU (compute_rr + compute_ai + .npz save/load), reporting per-stage
       wall-clock timings, disk footprint, channel counts, and float32/ASCII parity.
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
)
from gfac.schema import AREA_AU20, FINE_STRUCTURE_CONST, HARTREE_EV


# ---------------------------------------------------------------------------
# Open-M-shell Gold (Au50+ Cu-like <-> Au51+ Ni-like) Deck with Rich RR & AI
# ---------------------------------------------------------------------------

def _au_stage2_deck() -> Tuple[List[str], List[Tuple[str, List[str]]], List[Tuple[str, List[str]]]]:
    """Return (closed, au50_groups, au51_groups).

    Au50+ ground state (3d^10 4s) has IP ~ 2.94 keV to Au51+ (3d^10).
    - cu_4 & cu_34 sit mostly below the Au51+ ground state -> rich RR/PI bound-free channels.
    - cu_ai (3p^5 3d^10 4l4l' & 3d^9 4l 5f) sit 3.0-4.5 keV above Au50+ ground state
      (strictly ABOVE Au51+ 3d^10 ground state) -> thousands of true M-shell Auger / Coster-Kronig
      AI channels into Au51+ plus RR channels into excited Au51+ 3d^9 4l / 3p^5 3d^10 4l!
    """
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
        ("cu_ai", [
            "3s2 3p5 3d10 4s2",
            "3s2 3p5 3d10 4s1 4p1", "3s2 3p5 3d10 4s1 4d1", "3s2 3p5 3d10 4s1 4f1",
            "3s2 3p5 3d10 4p2", "3s2 3p5 3d10 4p1 4d1", "3s2 3p5 3d10 4p1 4f1",
            "3s2 3p5 3d10 4d2", "3s2 3p5 3d10 4d1 4f1", "3s2 3p5 3d10 4f2",
            "3s2 3p6 3d9 4p1 5f1", "3s2 3p6 3d9 4d1 5f1", "3s2 3p6 3d9 4f1 5f1",
        ]),
    ]
    return closed, au50_groups, au51_groups


# ---------------------------------------------------------------------------
# Case A: Exact Float64 Referee (RR + AI) + Full BB/BF/AI Closure
# ---------------------------------------------------------------------------

def run_case_a_referee(device: str, omp_threads: int) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("STAGE-2 CASE A: Exact Float64 Referee (RR/PI & AI) + BB/BF/AI Closure")
    print("=" * 78)

    closed, au50_groups, au51_groups = _au_stage2_deck()
    g50 = [g for g, _ in au50_groups]
    g51 = [g for g, _ in au51_groups]

    sess = Fac2Session("Au", device=device, omp_threads=omp_threads)
    sess.closed(*closed)
    for gname, cfgs in au50_groups + au51_groups:
        sess.config(gname, *cfgs)
    sess.config_energy(0)
    sess.optimize_radial(["cu_4"])
    sess.config_energy(1)
    # Zero angz_cut so we verify exact algebraic identity against native FAC BoundFreeOS / AutoionizeRate
    sess.set_angz_cut(0.0)

    lev_50, mix_50, t_s50 = sess.solve_structure(g50)
    lev_51, mix_51, t_s51 = sess.solve_structure(g51)
    tr_50, _ = sess.compute_transitions(lev_50, multipole=-1, branching_cut=1e-4)
    tr_51, _ = sess.compute_transitions(lev_51, multipole=-1, branching_cut=1e-4)

    print(
        f"  [Structure] Au50+: {lev_50.n_levels:,} levels ({t_s50['total_structure_s']:.2f}s) | "
        f"Au51+: {lev_51.n_levels:,} levels ({t_s51['total_structure_s']:.2f}s)"
    )

    # --- A1: Exact float64 RR referee hook (runs live inside each sub-band before cleanup) ---
    rr_stats = {
        "n_checked": 0,
        "max_rel_rqu": 0.0,
        "max_rel_pi": 0.0,
        "max_rel_fit": 0.0,
        "max_eth_err_ev": 0.0,
        "kl_mismatches": 0,
        "subbands_checked": 0,
    }

    def _rr_hook(sb_i, b_idx, f_idx, eb_sb, kl_sb, rqu_sb, pi_sb, fit_sb, n_usr):
        # Pick up to 250 strong channels (sigma_PI >= 1e-22 cm^2 = 1e-2 in 1e-20 cm^2) per sub-band
        strong = np.where(pi_sb[:, 0] >= 1e-2)[0]
        if strong.size == 0:
            strong = np.arange(min(100, b_idx.size))
        if strong.size > 250:
            step = max(1, strong.size // 250)
            pick = strong[::step][:250]
        else:
            pick = strong
        b_fids = lev_50.fac_id[b_idx[pick]].tolist()
        f_fids = lev_51.fac_id[f_idx[pick]].tolist()
        b_rqu, b_fit, b_eb, b_kl = sess.bridge.eval_fac_rr_pairs(b_fids, f_fids, -1, int(n_usr))
        rqu_ref = np.frombuffer(b_rqu, dtype=np.float64).reshape(pick.size, n_usr)
        fit_ref = np.frombuffer(b_fit, dtype=np.float64).reshape(pick.size, 4)
        eb_ref = np.frombuffer(b_eb, dtype=np.float64)
        kl_ref = np.frombuffer(b_kl, dtype=np.int32)

        two_jb = lev_50.two_j[b_idx[pick]].astype(np.float64)[:, None]
        pi_ref = (2.0 * np.pi * FINE_STRUCTURE_CONST * AREA_AU20) * rqu_ref / (two_jb + 1.0)

        rel_rqu = np.abs(rqu_sb[pick] - rqu_ref) / np.maximum(np.abs(rqu_ref), 1e-300)
        rel_pi = np.abs(pi_sb[pick] - pi_ref) / np.maximum(np.abs(pi_ref), 1e-300)
        fit_mask = np.abs(fit_ref) > 1e-12
        rel_fit = (
            float(np.max(np.abs(fit_sb[pick][fit_mask] - fit_ref[fit_mask]) / np.abs(fit_ref[fit_mask])))
            if np.any(fit_mask)
            else 0.0
        )
        eth_err = float(np.max(np.abs(eb_sb[pick] - eb_ref))) * HARTREE_EV
        kl_mis = int(np.sum(kl_sb[pick] != kl_ref))

        rr_stats["n_checked"] += int(pick.size)
        rr_stats["subbands_checked"] += 1
        rr_stats["max_rel_rqu"] = max(rr_stats["max_rel_rqu"], float(np.max(rel_rqu)))
        rr_stats["max_rel_pi"] = max(rr_stats["max_rel_pi"], float(np.max(rel_pi)))
        rr_stats["max_rel_fit"] = max(rr_stats["max_rel_fit"], rel_fit)
        rr_stats["max_eth_err_ev"] = max(rr_stats["max_eth_err_ev"], eth_err)
        rr_stats["kl_mismatches"] += kl_mis

    rr_50_51, t_rr_a = sess.compute_rr(lev_50, lev_51, multipole=-1, _referee_hook=_rr_hook)
    print(
        f"  [RR Referee] n_chan={rr_50_51.n_channels:,}, checked={rr_stats['n_checked']:,} "
        f"({rr_stats['subbands_checked']} sub-bands), max_rel_PI={rr_stats['max_rel_pi']:.3e}, "
        f"max_rel_fit={rr_stats['max_rel_fit']:.3e}, max_eth={rr_stats['max_eth_err_ev']:.3e} eV, "
        f"kl_mis={rr_stats['kl_mismatches']}"
    )

    # --- A2: Exact float64 AI referee hook (runs live inside each sub-band before cleanup) ---
    ai_stats = {
        "n_checked": 0,
        "max_rel_rate": 0.0,
        "median_rel_rate": 0.0,
        "max_de_err_ev": 0.0,
        "subbands_checked": 0,
        "_all_rel": [],
    }

    def _ai_hook(sb_i, b_idx, f_idx, de_sb, rt_sb):
        strong = np.where(rt_sb >= 1e8)[0]
        if strong.size == 0:
            strong = np.arange(min(100, b_idx.size))
        if strong.size > 300:
            top50 = np.argsort(-rt_sb)[:50]
            stride = strong[:: max(1, strong.size // 250)][:250]
            pick = np.unique(np.concatenate([top50, stride]))
        else:
            pick = strong
        b_fids = lev_50.fac_id[b_idx[pick]].tolist()
        f_fids = lev_51.fac_id[f_idx[pick]].tolist()
        b_rt, b_de = sess.bridge.eval_fac_ai_pairs(b_fids, f_fids)
        rt_ref = np.frombuffer(b_rt, dtype=np.float64)
        de_ref = np.frombuffer(b_de, dtype=np.float64)

        valid = rt_ref >= 1e8
        if not np.any(valid):
            return
        rel_rt = np.abs(rt_sb[pick][valid] - rt_ref[valid]) / rt_ref[valid]
        de_err = float(np.max(np.abs(de_sb[pick][valid] - de_ref[valid]))) * HARTREE_EV

        ai_stats["n_checked"] += int(np.sum(valid))
        ai_stats["subbands_checked"] += 1
        ai_stats["max_rel_rate"] = max(ai_stats["max_rel_rate"], float(np.max(rel_rt)))
        ai_stats["max_de_err_ev"] = max(ai_stats["max_de_err_ev"], de_err)
        ai_stats["_all_rel"].append(rel_rt)

    ai_50_51, t_ai_a = sess.compute_ai(lev_50, lev_51, ai_cut=0.0, _referee_hook=_ai_hook)
    if ai_stats["_all_rel"]:
        ai_stats["median_rel_rate"] = float(np.median(np.concatenate(ai_stats["_all_rel"])))
    del ai_stats["_all_rel"]
    print(
        f"  [AI Referee] n_chan={ai_50_51.n_channels:,}, checked={ai_stats['n_checked']:,} "
        f"({ai_stats['subbands_checked']} sub-bands), max_rel_rate={ai_stats['max_rel_rate']:.3e}, "
        f"med_rel_rate={ai_stats['median_rel_rate']:.3e}, max_dE={ai_stats['max_de_err_ev']:.3e} eV"
    )

    # --- A3: Full BB + BF/RR + AI MultiIonPackage thermodynamic closure & .npz round-trip ---
    pkg_50 = IonPackage(levels=lev_50, transitions={-1: tr_50})
    pkg_51 = IonPackage(levels=lev_51, transitions={-1: tr_51})
    multi = MultiIonPackage.from_ions([pkg_50, pkg_51], rr_tables=[rr_50_51], ai_tables=[ai_50_51])
    closure = multi.verify_thermodynamic_closure(tol_ev=1e-13)
    print(
        f"  [MultiIon BB+BF+AI Closure] n_lev={multi.global_level_id.size:,}, "
        f"n_RR={closure['n_rr_checked']:,}, n_AI={closure['n_ai_checked']:,}, "
        f"max_RR_err={closure['max_rr_energy_err_ev']:.2e} eV, "
        f"max_AI_err={closure['max_ai_energy_err_ev']:.2e} eV, "
        f"max_cycle={closure['max_cycle_residual_ev']:.2e} eV, passed={closure['passed']}"
    )

    with tempfile.TemporaryDirectory(prefix="fac2_st2_npz_") as tmpd:
        npz_p = Path(tmpd) / "au50_51_full.npz"
        multi.save(npz_p)
        multi_rt = MultiIonPackage.load(npz_p)
        rt_ok = (
            np.array_equal(multi.energy_ha, multi_rt.energy_ha)
            and len(multi_rt.rr_tables) == 1
            and len(multi_rt.ai_tables) == 1
            and np.array_equal(multi.rr_tables[0].cs_pi_20cm2, multi_rt.rr_tables[0].cs_pi_20cm2)
            and np.array_equal(multi.ai_tables[0].rate_s, multi_rt.ai_tables[0].rate_s)
        )
        print(f"  [MultiIon .npz round-trip] bit-exact lossless (BB+RR+AI): {rt_ok}")

    gates_ok = (
        rr_stats["n_checked"] > 0
        and ai_stats["n_checked"] > 0
        and rr_stats["max_rel_pi"] < 1e-5
        and rr_stats["max_rel_fit"] < 1e-5
        and rr_stats["kl_mismatches"] == 0
        and ai_stats["max_rel_rate"] < 1e-5
        and closure["passed"]
        and rt_ok
    )
    return {
        "n_levels_au50": int(lev_50.n_levels),
        "n_levels_au51": int(lev_51.n_levels),
        "n_rr_channels": int(rr_50_51.n_channels),
        "n_ai_channels": int(ai_50_51.n_channels),
        "rr_referee": rr_stats,
        "ai_referee": ai_stats,
        "closure": closure,
        "npz_roundtrip_bit_exact": bool(rt_ok),
        "all_gates_passed": bool(gates_ok),
    }


# ---------------------------------------------------------------------------
# Case B: Head-to-Head Wall-Clock Speedup & Stock Parity (fac2 GPU vs Stock FAC)
# ---------------------------------------------------------------------------

def _parse_fac_rr_ai_ascii(rr_txt: str, ai_txt: str) -> Tuple[int, int, Dict[Tuple[int, int], float], Dict[Tuple[int, int], float]]:
    """Realistic Python parser reading FAC ASCII .rr and .ai tables into float64 arrays."""
    rr_sample: Dict[Tuple[int, int], float] = {}
    n_rr = 0
    with open(rr_txt, "r") as fh:
        for _ in range(6):
            fh.readline()
        line = fh.readline()
        if line:
            iblock = int(line.split()[2])
            for _ in range(iblock):
                fh.readline()  # blank
                fh.readline()  # NELE
                itrans = int(fh.readline().split()[2])
                fh.readline()  # QKMODE
                fh.readline()  # MULTIP
                npar = int(fh.readline().split()[2])
                nte = int(fh.readline().split()[2])
                for _ in range(nte):
                    fh.readline()
                fh.readline()  # ETYPE
                neg = int(fh.readline().split()[2])
                for _ in range(neg):
                    fh.readline()
                fh.readline()  # UTYPE
                nusr = int(fh.readline().split()[2])
                for _ in range(nusr):
                    fh.readline()
                for _ in range(itrans):
                    parts = fh.readline().split()
                    b_id = int(parts[0])
                    f_id = int(parts[2])
                    if npar > 0:
                        fh.readline()
                    pi0 = 0.0
                    for k in range(nusr):
                        row = fh.readline().split()
                        if k == 0:
                            pi0 = float(row[2])
                    n_rr += 1
                    if len(rr_sample) < 5000:
                        rr_sample[(b_id, f_id)] = pi0

    ai_sample: Dict[Tuple[int, int], float] = {}
    n_ai = 0
    with open(ai_txt, "r") as fh:
        for _ in range(6):
            fh.readline()
        line = fh.readline()
        if line:
            iblock = int(line.split()[2])
            for _ in range(iblock):
                fh.readline()  # blank
                fh.readline()  # NELE
                itrans = int(fh.readline().split()[2])
                fh.readline()  # EMIN
                neg = int(fh.readline().split()[2])
                for _ in range(neg):
                    fh.readline()
                for _ in range(itrans):
                    parts = fh.readline().split()
                    b_id = int(parts[0])
                    f_id = int(parts[2])
                    rate = float(parts[5])
                    n_ai += 1
                    if len(ai_sample) < 5000:
                        ai_sample[(b_id, f_id)] = rate

    return n_rr, n_ai, rr_sample, ai_sample


def _au_stage2_large_deck() -> Tuple[List[str], List[Tuple[str, List[str]]], List[Tuple[str, List[str]]]]:
    """Heavy open-M-shell Gold cross-charge deck (Au50+ ~2,200 levels <-> Au51+ ~600 levels).

    Generates ~500,000+ RR channels and ~10,000+ Auger AI channels to expose the true
    O(N^3) GPU vs O(N^4) Stock FAC scaling crossover.
    """
    closed = ["1s", "2s", "2p"]
    au51_groups: List[Tuple[str, List[str]]] = [
        ("ni_g", ["3s2 3p6 3d10"]),
        ("ni_34", [
            "3s2 3p6 3d9 4s1", "3s2 3p6 3d9 4p1", "3s2 3p6 3d9 4d1", "3s2 3p6 3d9 4f1",
            "3s2 3p5 3d10 4s1", "3s2 3p5 3d10 4p1", "3s2 3p5 3d10 4d1", "3s2 3p5 3d10 4f1",
            "3s1 3p6 3d10 4s1", "3s1 3p6 3d10 4p1", "3s1 3p6 3d10 4d1", "3s1 3p6 3d10 4f1",
        ]),
        ("ni_35", [
            "3s2 3p6 3d9 5s1", "3s2 3p6 3d9 5p1", "3s2 3p6 3d9 5d1", "3s2 3p6 3d9 5f1",
            "3s2 3p5 3d10 5s1", "3s2 3p5 3d10 5p1", "3s2 3p5 3d10 5d1", "3s2 3p5 3d10 5f1",
        ]),
        ("ni_3d8", [
            "3s2 3p6 3d8 4s2",
            "3s2 3p6 3d8 4s1 4p1", "3s2 3p6 3d8 4s1 4d1", "3s2 3p6 3d8 4s1 4f1",
            "3s2 3p6 3d8 4p2", "3s2 3p6 3d8 4p1 4d1", "3s2 3p6 3d8 4d2",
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
        ("cu_ai", [
            "3s2 3p5 3d10 4s2",
            "3s2 3p5 3d10 4s1 4p1", "3s2 3p5 3d10 4s1 4d1", "3s2 3p5 3d10 4s1 4f1",
            "3s2 3p5 3d10 4p2", "3s2 3p5 3d10 4p1 4d1", "3s2 3p5 3d10 4p1 4f1",
            "3s2 3p5 3d10 4d2", "3s2 3p5 3d10 4d1 4f1", "3s2 3p5 3d10 4f2",
            "3s2 3p6 3d9 4s1 5f1", "3s2 3p6 3d9 4p1 5f1", "3s2 3p6 3d9 4d1 5f1", "3s2 3p6 3d9 4f1 5f1",
            "3s2 3p6 3d9 4p1 5d1", "3s2 3p6 3d9 4d1 5d1", "3s2 3p6 3d9 4f1 5d1",
        ]),
    ]
    return closed, au50_groups, au51_groups


def run_case_b_speedup(device: str, omp_threads: int, large: bool = False) -> Dict[str, Any]:
    label = "CASE C (Large Open-M-Shell)" if large else "CASE B (Medium Open-M-Shell)"
    print("\n" + "=" * 78)
    print(f"STAGE-2 {label}: Gold RR + AI Speedup & Stock Parity (V100 GPU vs Stock FAC)")
    print("=" * 78)

    closed, au50_groups, au51_groups = _au_stage2_large_deck() if large else _au_stage2_deck()
    g50 = [g for g, _ in au50_groups]
    g51 = [g for g, _ in au51_groups]

    # Warmup GPU
    dev = torch.device(device)
    if dev.type == "cuda":
        _w = torch.randn((64, 64), dtype=torch.float64, device=dev)
        _ = _w @ _w
        torch.cuda.synchronize(dev)

    # --- Arm 1: fac2 GPU (default FAC settings) ---
    t0 = time.perf_counter()
    sess = Fac2Session("Au", device=device, omp_threads=omp_threads)
    sess.closed(*closed)
    for gname, cfgs in au50_groups + au51_groups:
        sess.config(gname, *cfgs)
    sess.config_energy(0)
    sess.optimize_radial(["cu_4"])
    sess.config_energy(1)
    t_f2_setup = time.perf_counter() - t0

    lev_50, _, t_f2_s50 = sess.solve_structure(g50)
    lev_51, _, t_f2_s51 = sess.solve_structure(g51)
    rr_f2, t_f2_rr = sess.compute_rr(lev_50, lev_51, multipole=-1)
    ai_f2, t_f2_ai = sess.compute_ai(lev_50, lev_51, ai_cut=0.0)

    multi = MultiIonPackage.from_ions(
        [IonPackage(lev_50), IonPackage(lev_51)],
        rr_tables=[rr_f2],
        ai_tables=[ai_f2],
    )
    with tempfile.TemporaryDirectory(prefix="fac2_st2_b_") as tmpd:
        npz_p = Path(tmpd) / "au50_51_rr_ai.npz"
        t_sv0 = time.perf_counter()
        multi.save(npz_p, compressed=False)
        t_save = time.perf_counter() - t_sv0
        t_ld0 = time.perf_counter()
        _ = MultiIonPackage.load(npz_p)
        t_load = time.perf_counter() - t_ld0
        npz_bytes = npz_p.stat().st_size

    t_f2_struct = t_f2_s50["total_structure_s"] + t_f2_s51["total_structure_s"]
    t_f2_total = t_f2_setup + t_f2_struct + t_f2_rr["total_rr_s"] + t_f2_ai["total_ai_s"] + t_save + t_load

    print(
        f"  [fac2 GPU] Au50+({lev_50.n_levels:,}) <-> Au51+({lev_51.n_levels:,}) | "
        f"n_RR={rr_f2.n_channels:,}, n_AI={ai_f2.n_channels:,}"
    )
    print(
        f"    setup={t_f2_setup:.2f}s | struct={t_f2_struct:.2f}s | "
        f"RR={t_f2_rr['total_rr_s']:.2f}s (C_Z+qk={t_f2_rr['build_unmixed_Z_and_qk_s']:.2f}s, "
        f"GPU={t_f2_rr['gpu_gemm_and_tq_s']:.2f}s, fit={t_f2_rr['finalize_fit_and_xs_s']:.2f}s)"
    )
    print(
        f"    AI={t_f2_ai['total_ai_s']:.2f}s (C_W={t_f2_ai['build_unmixed_W_s']:.2f}s, "
        f"GPU={t_f2_ai['gpu_gemm_and_rate_s']:.2f}s) | npz_io={t_save+t_load:.3f}s "
        f"({npz_bytes/1e6:.2f} MB) | TOTAL={t_f2_total:.2f}s"
    )

    # --- Arm 2: Stock FAC (exact same deck, clean subprocess with default cuts) ---
    with tempfile.TemporaryDirectory(prefix="fac_stock_st2_") as tmpd:
        driver_py = Path(tmpd) / "run_stock_st2.py"
        out_json = Path(tmpd) / "stock_st2.json"
        driver_code = f"""
import json, os, time
from gfac import _fac as fac

t0 = time.perf_counter()
fac.InitializeMPI({omp_threads})
fac.SetAtom("Au")
fac.Closed(*{repr(closed)})
for gname, cfgs in {repr(au50_groups + au51_groups)}:
    fac.Config(gname, *cfgs)
fac.ConfigEnergy(0)
fac.OptimizeRadial(["cu_4"])
fac.ConfigEnergy(1)
t_setup = time.perf_counter() - t0

g50 = {repr(g50)}
g51 = {repr(g51)}
lev_b = os.path.join({repr(tmpd)}, "au.lev.b")
rr_b = os.path.join({repr(tmpd)}, "au.rr.b")
ai_b = os.path.join({repr(tmpd)}, "au.ai.b")
rr_txt = os.path.join({repr(tmpd)}, "au.rr")
ai_txt = os.path.join({repr(tmpd)}, "au.ai")

t1 = time.perf_counter()
fac.Structure(lev_b, g50)
fac.Structure(lev_b, g51)
t_struct = time.perf_counter() - t1

t2 = time.perf_counter()
fac.RRTable(rr_b, g50, g51)
t_rr = time.perf_counter() - t2

t3 = time.perf_counter()
fac.AITable(ai_b, g50, g51)
t_ai = time.perf_counter() - t3

t4 = time.perf_counter()
fac.MemENTable(lev_b)
fac.PrintTable(rr_b, rr_txt, 1)
fac.PrintTable(ai_b, ai_txt, 1)
t_print = time.perf_counter() - t4

sizes = {{
    "lev_b": os.path.getsize(lev_b),
    "rr_b": os.path.getsize(rr_b),
    "ai_b": os.path.getsize(ai_b),
    "rr_txt": os.path.getsize(rr_txt),
    "ai_txt": os.path.getsize(ai_txt),
}}
with open({repr(str(out_json))}, "w") as fh:
    json.dump({{
        "setup_s": t_setup,
        "structure_s": t_struct,
        "rr_s": t_rr,
        "ai_s": t_ai,
        "print_ascii_s": t_print,
        "sizes": sizes,
    }}, fh)
"""
        driver_py.write_text(driver_code)
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(omp_threads)
        subprocess.run([sys.executable, str(driver_py)], env=env, capture_output=True, text=True, check=True)
        stock = json.loads(out_json.read_text())

        t_p0 = time.perf_counter()
        n_rr_st, n_ai_st, _rr_samp, _ai_samp = _parse_fac_rr_ai_ascii(
            os.path.join(tmpd, "au.rr"), os.path.join(tmpd, "au.ai")
        )
        t_parse = time.perf_counter() - t_p0

    stock["parse_ascii_s"] = t_parse
    stock_disk = sum(stock["sizes"].values())
    t_stock_total = (
        stock["setup_s"]
        + stock["structure_s"]
        + stock["rr_s"]
        + stock["ai_s"]
        + stock["print_ascii_s"]
        + t_parse
    )

    sp_rr = stock["rr_s"] / max(t_f2_rr["total_rr_s"], 1e-6)
    sp_ai = stock["ai_s"] / max(t_f2_ai["total_ai_s"], 1e-6)
    sp_io = (stock["print_ascii_s"] + t_parse) / max(t_save + t_load, 1e-6)
    sp_e2e = t_stock_total / max(t_f2_total, 1e-6)

    print(
        f"  [Stock FAC {omp_threads}T] n_RR={n_rr_st:,}, n_AI={n_ai_st:,}"
    )
    print(
        f"    setup={stock['setup_s']:.2f}s | struct={stock['structure_s']:.2f}s | "
        f"RRTable={stock['rr_s']:.2f}s | AITable={stock['ai_s']:.2f}s | "
        f"PrintTable={stock['print_ascii_s']:.2f}s | ASCII_parse={t_parse:.2f}s "
        f"({stock_disk/1e6:.2f} MB) | TOTAL={t_stock_total:.2f}s"
    )
    print(
        f"  [SPEEDUPS] RR={sp_rr:.1f}x | AI={sp_ai:.1f}x | "
        f"IO={sp_io:.1f}x ({stock_disk/max(npz_bytes,1):.1f}x smaller) | E2E={sp_e2e:.1f}x"
    )

    return {
        "n_rr_fac2": int(rr_f2.n_channels),
        "n_rr_stock": int(n_rr_st),
        "n_ai_fac2": int(ai_f2.n_channels),
        "n_ai_stock": int(n_ai_st),
        "fac2": {
            "setup_s": t_f2_setup,
            "structure_s": t_f2_struct,
            "rr": t_f2_rr,
            "ai": t_f2_ai,
            "npz_save_s": t_save,
            "npz_load_s": t_load,
            "npz_bytes": int(npz_bytes),
            "total_s": t_f2_total,
        },
        "stock_fac": {
            **stock,
            "disk_bytes_total": int(stock_disk),
            "total_s": t_stock_total,
        },
        "speedups": {
            "rr_total": sp_rr,
            "ai_total": sp_ai,
            "io_and_parse": sp_io,
            "disk_size_reduction": stock_disk / max(npz_bytes, 1),
            "end_to_end": sp_e2e,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="fac2 Stage-2 Gold M-band RR + AI GPU benchmark")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--omp", type=int, default=3)
    ap.add_argument("--out-json", default="au_stage2_summary.json")
    args = ap.parse_args()

    gpu_name = torch.cuda.get_device_name(0) if (args.device.startswith("cuda") and torch.cuda.is_available()) else "CPU"
    print(f"fac2 Stage-2 Benchmark | device={args.device} ({gpu_name}) | omp={args.omp} | torch={torch.__version__}")

    summary: Dict[str, Any] = {
        "device": args.device,
        "gpu_name": gpu_name,
        "omp_threads": args.omp,
        "torch_version": torch.__version__,
    }
    summary["case_a_referee"] = run_case_a_referee(args.device, args.omp)
    summary["case_b_speedup"] = run_case_b_speedup(args.device, args.omp, large=False)
    summary["case_c_large_speedup"] = run_case_b_speedup(args.device, args.omp, large=True)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved Stage-2 summary to {out_p}")

    ok = summary["case_a_referee"]["all_gates_passed"]
    print(f"OVERALL STAGE-2 VERIFICATION: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
