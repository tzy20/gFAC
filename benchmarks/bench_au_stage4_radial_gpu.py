#!/usr/bin/env python3
"""Stage-4 Gold (Au) M-band GPU radial accuracy referee & speedup benchmark.

Must be run on an HPC GPU node (e.g. V100) with _radial_cuda compiled. Never run FAC locally.

Verification & Benchmark Suites:
  1. Case A Reference + Case A1 (Tier-1 LSODE Continua + GPU DW) + Case A2 (Tier-2 100% GPU):
     - Runs one Stage-2/Stage-3 (gpu_radial=False) reference on the Gold M-band test deck (SetAngZCut(0.0))
       for 100% full-table cross-check (all AI channels, all 6,435 CE channels / 38,610 knots & 64-Te Upsilon),
       plus a compact direct native FAC AutoionizeRate & CollisionStrength hook (5 CE/sub-band, <=50 AI/sub-band).
     - Case A2 additionally verifies 6-table thermodynamic cycle closure (< 1e-13 eV) and bit-exact .npz round-trip.
  2. Case B (Production Au50+ <-> Au51+ 3d^9 4l4l': 238,238 CE + 54,600 CI + 64-Te Maxwell):
     - Same deck & settings as Stage-3 (job 4379375: Stock FAC 3T = 683.10s E2E / 569.04s CE).
     - Runs Stage-4 (gpu_radial=True, gpu_continua=True) + Stage-3 (gpu_radial=False) on the exact same
       V100 node, cross-checking ALL 238,238 CE channels & 64-Te Upsilon_CE.
  3. Case C (Heavy Open-M-Shell Gold Auger AI: Stage-4 vs Stage-2 vs Stock FAC 3T):
     - Same heavy open-M-shell Gold deck as Stage-2, comparing Stock FAC AITable (3T subprocess),
       Stage-2 (gpu_radial=False), and Stage-4 (gpu_radial=True, gpu_continua=True).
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
    is_radial_cuda_available,
)
from gfac.schema import HARTREE_EV

# Archived Stage-3 Stock FAC 3T baseline from same V100 partition (job 4379375)
STOCK_FAC_CASE_B_REF = {
    "job_id": 4379375,
    "omp_threads": 3,
    "structure_s": 7.51,
    "ce_table_s": 569.04,
    "ci_table_s": 7.56,
    "maxwell_64te_s": 98.95,
    "e2e_total_s": 683.10,
    "disk_mb": 1175.6,
    "n_ce": 238238,
    "n_ci": 54600,
}


def _au_case_a_deck() -> Tuple[List[str], List[Tuple[str, List[str]]], List[Tuple[str, List[str]]]]:
    closed = ["1s", "2s", "2p"]
    au51_groups = [
        ("ni_g", ["3s2 3p6 3d10"]),
        ("ni_34", [
            "3s2 3p6 3d9 4s1", "3s2 3p6 3d9 4p1", "3s2 3p6 3d9 4d1", "3s2 3p6 3d9 4f1",
        ]),
    ]
    au50_groups = [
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
    closed = ["1s", "2s", "2p"]
    au51_groups = [
        ("ni_g", ["3s2 3p6 3d10"]),
        ("ni_34", [
            "3s2 3p6 3d9 4s1", "3s2 3p6 3d9 4p1", "3s2 3p6 3d9 4d1", "3s2 3p6 3d9 4f1",
            "3s2 3p5 3d10 4s1", "3s2 3p5 3d10 4p1", "3s2 3p5 3d10 4d1", "3s2 3p5 3d10 4f1",
        ]),
    ]
    au50_groups = [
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


def _au_case_c_ai_deck() -> Tuple[List[str], List[Tuple[str, List[str]]], List[Tuple[str, List[str]]]]:
    """Same heavy open-M-shell Gold Auger AI deck as Stage-2."""
    closed = ["1s", "2s", "2p"]
    au51_groups = [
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
    au50_groups = [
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


def _make_te64() -> np.ndarray:
    return np.geomspace(10.0, 10000.0, 64, dtype=np.float64)


def _ce_full_table_parity(got_ce: Any, ref_ce: Any) -> Dict[str, Any]:
    assert got_ce.n_channels == ref_ce.n_channels, (
        f"CE channel count mismatch: got={got_ce.n_channels} vs ref={ref_ce.n_channels}"
    )
    assert np.array_equal(got_ce.lower_idx, ref_ce.lower_idx) and np.array_equal(got_ce.upper_idx, ref_ce.upper_idx), (
        "CE (lower_idx, upper_idx) ordering mismatch"
    )
    max_de_ev = float(np.max(np.abs(got_ce.de_ev - ref_ce.de_ev))) if got_ce.n_channels else 0.0

    nz_bt = np.abs(ref_ce.bethe) > 1e-12
    max_rel_bethe = (
        float(np.max(np.abs(got_ce.bethe[nz_bt] - ref_ce.bethe[nz_bt]) / np.abs(ref_ce.bethe[nz_bt])))
        if np.any(nz_bt) else 0.0
    )
    nz_br = np.abs(ref_ce.born[:, 0]) > 1e-12
    max_rel_born = (
        float(np.max(np.abs(got_ce.born[nz_br, 0] - ref_ce.born[nz_br, 0]) / np.abs(ref_ce.born[nz_br, 0])))
        if np.any(nz_br) else 0.0
    )

    def _rel_stats(got_arr: np.ndarray, ref_arr: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
        n_pts = int(np.sum(mask))
        if n_pts == 0:
            return {"n_pts": 0, "max_rel": 0.0, "p999_rel": 0.0, "p99_rel": 0.0, "median_rel": 0.0}
        rel = np.abs(got_arr[mask] - ref_arr[mask]) / np.abs(ref_arr[mask])
        return {
            "n_pts": n_pts,
            "max_rel": float(np.max(rel)),
            "p999_rel": float(np.percentile(rel, 99.9)),
            "p99_rel": float(np.percentile(rel, 99.0)),
            "median_rel": float(np.median(rel)),
        }

    ch_scale = np.max(np.abs(ref_ce.omega), axis=1, keepdims=True)
    sig_om_1e6 = np.abs(ref_ce.omega) >= 1e-6
    sig_om_all = np.abs(ref_ce.omega) >= np.maximum(1e-8 * ch_scale, 1e-14)

    ups_scale = np.max(np.abs(ref_ce.upsilon), axis=1, keepdims=True)
    sig_up_1e6 = np.abs(ref_ce.upsilon) >= 1e-6
    sig_up_all = np.abs(ref_ce.upsilon) >= np.maximum(1e-8 * ups_scale, 1e-14)
    te_le_300 = (ref_ce.te_grid_ev <= 300.0)[None, :]
    sig_up_300 = sig_up_1e6 & te_le_300

    om_1e6 = _rel_stats(got_ce.omega, ref_ce.omega, sig_om_1e6)
    om_all = _rel_stats(got_ce.omega, ref_ce.omega, sig_om_all)
    up_1e6 = _rel_stats(got_ce.upsilon, ref_ce.upsilon, sig_up_1e6)
    up_300 = _rel_stats(got_ce.upsilon, ref_ce.upsilon, sig_up_300)
    up_all = _rel_stats(got_ce.upsilon, ref_ce.upsilon, sig_up_all)

    return {
        "n_channels": int(got_ce.n_channels),
        "max_de_err_ev": max_de_ev,
        "max_rel_bethe": max_rel_bethe,
        "max_rel_born": max_rel_born,
        "omega_ge_1e6": om_1e6,
        "omega_all_sig": om_all,
        "upsilon_ge_1e6": up_1e6,
        "upsilon_te_le_300ev_ge_1e6": up_300,
        "upsilon_all_sig": up_all,
    }


def _ai_full_table_parity(got_ai: Any, ref_ai: Any) -> Dict[str, Any]:
    assert got_ai.n_channels == ref_ai.n_channels, (
        f"AI channel count mismatch: got={got_ai.n_channels} vs ref={ref_ai.n_channels}"
    )
    assert np.array_equal(got_ai.bound_idx, ref_ai.bound_idx) and np.array_equal(got_ai.free_idx, ref_ai.free_idx), (
        "AI (bound_idx, free_idx) ordering mismatch"
    )
    max_de_ev = float(np.max(np.abs(got_ai.de_ev - ref_ai.de_ev))) if got_ai.n_channels else 0.0
    sig_floor = max(1e-12 * float(np.max(ref_ai.rate_s)) if ref_ai.n_channels else 0.0, 1.0)
    sig = ref_ai.rate_s >= sig_floor
    if np.any(sig):
        rel = np.abs(got_ai.rate_s[sig] - ref_ai.rate_s[sig]) / ref_ai.rate_s[sig]
        return {
            "n_channels": int(got_ai.n_channels),
            "n_sig": int(np.sum(sig)),
            "max_de_err_ev": max_de_ev,
            "max_rel_rate": float(np.max(rel)),
            "p99_rel_rate": float(np.percentile(rel, 99.0)),
            "median_rel_rate": float(np.median(rel)),
        }
    return {
        "n_channels": int(got_ai.n_channels),
        "n_sig": 0,
        "max_de_err_ev": max_de_ev,
        "max_rel_rate": 0.0,
        "p99_rel_rate": 0.0,
        "median_rel_rate": 0.0,
    }


def _run_case_a_reference(
    device: str, omp_threads: int
) -> Tuple[Any, Any, Dict[str, float], Dict[str, float], Dict[str, Any]]:
    print("\n" + "=" * 78)
    print("STAGE-4 CASE A REFERENCE: Stage-2/Stage-3 CPU Radial (gpu_radial=False, SetAngZCut=0)")
    print("=" * 78, flush=True)
    closed, au50_groups, au51_groups = _au_case_a_deck()
    g50 = [g for g, _ in au50_groups]
    g51 = [g for g, _ in au51_groups]
    te64 = _make_te64()

    sess = Fac2Session(
        "Au", device=device, omp_threads=omp_threads,
        gpu_radial=False, gpu_continua=False,
    )
    sess.closed(*closed)
    for gname, cfgs in au50_groups + au51_groups:
        sess.config(gname, *cfgs)
    sess.config_energy(0)
    sess.optimize_radial(["cu_4"])
    sess.config_energy(1)
    sess.set_angz_cut(0.0)

    lev_50, _, _ = sess.solve_structure(g50)
    lev_51, _, _ = sess.solve_structure(g51)

    # Warm-cache native FAC AI hook (<= 100/sub-band)
    ai_native: Dict[str, Any] = {
        "n_checked": 0, "subbands_checked": 0, "max_rel_rate": 0.0, "max_de_err_ev": 0.0,
    }

    def _ai_ref_hook(sb_i, b_sb, f_sb, de_sb, rt_sb):
        n_sb = b_sb.shape[0]
        if n_sb == 0:
            return
        pick = np.arange(n_sb, dtype=np.int64) if n_sb <= 100 else np.unique(
            np.concatenate([np.argsort(-rt_sb)[:50], np.arange(0, n_sb, max(1, n_sb // 50), dtype=np.int64)[:50]])
        )
        rb, db = sess.bridge.eval_fac_ai_pairs(
            lev_50.fac_id[b_sb[pick]].tolist(), lev_51.fac_id[f_sb[pick]].tolist()
        )
        ref_rt = np.frombuffer(rb, dtype=np.float64)
        ref_de = np.frombuffer(db, dtype=np.float64)
        ai_native["subbands_checked"] += 1
        ai_native["n_checked"] += int(pick.size)
        ai_native["max_de_err_ev"] = max(
            ai_native["max_de_err_ev"], float(np.max(np.abs(de_sb[pick] - ref_de)) * HARTREE_EV)
        )
        sig_floor = max(1e-12 * float(np.max(ref_rt)) if ref_rt.size else 0.0, 1.0)
        sig = ref_rt >= sig_floor
        if np.any(sig):
            rel = np.abs(rt_sb[pick][sig] - ref_rt[sig]) / ref_rt[sig]
            ai_native["max_rel_rate"] = max(ai_native["max_rel_rate"], float(np.max(rel)))

    ai_ref, t_ai = sess.compute_ai(
        lev_50, lev_51, ai_cut=0.0, gpu_radial=False, gpu_continua=False, _referee_hook=_ai_ref_hook
    )

    # Warm-cache native FAC CE hook (<= 100/sub-band, runs before cleanup_ce_subband so qk_array is warm!)
    ce_native: Dict[str, Any] = {
        "n_checked": 0, "subbands_checked": 0, "valid_mismatches": 0,
        "max_rel_omega_ge_1e6": 0.0, "max_rel_bethe": 0.0, "max_rel_born": 0.0, "max_de_err_ev": 0.0,
    }

    def _ce_ref_hook(sb_i, lo_fids, up_fids, de_sb, bethe_sb, born_sb, omega_sb, usr_egrid):
        n_sb = lo_fids.shape[0]
        n_usr = len(usr_egrid)
        if n_sb == 0:
            return
        if n_sb <= 100:
            pick = np.arange(n_sb, dtype=np.int64)
        else:
            max_om = np.max(np.abs(omega_sb), axis=1)
            picks = [np.argsort(-max_om)[:40]]
            for cond, q in ((bethe_sb > 0.0, 20), (bethe_sb == 0.0, 20), (bethe_sb < 0.0, 20)):
                idx = np.where(cond)[0]
                if idx.size > 0:
                    picks.append(idx[::max(1, idx.size // q)][:q])
            pick = np.unique(np.concatenate(picks))[:100]

        vb, eb, btb, brnb, omb = sess.bridge.eval_fac_ce_pairs(
            lo_fids[pick].tolist(), up_fids[pick].tolist(), n_usr
        )
        ref_valid = np.frombuffer(vb, dtype=np.int32)
        ref_de = np.frombuffer(eb, dtype=np.float64)
        ref_bethe = np.frombuffer(btb, dtype=np.float64)
        ref_born = np.frombuffer(brnb, dtype=np.float64).reshape(-1, 2)
        ref_om = np.frombuffer(omb, dtype=np.float64).reshape(-1, n_usr)

        ce_native["subbands_checked"] += 1
        ce_native["n_checked"] += int(pick.size)
        ce_native["valid_mismatches"] += int(np.sum(ref_valid == 0))
        ok = ref_valid != 0
        if not np.any(ok):
            return
        ce_native["max_de_err_ev"] = max(
            ce_native["max_de_err_ev"], float(np.max(np.abs(de_sb[pick][ok] - ref_de[ok])) * HARTREE_EV)
        )
        for arr_g, arr_r, key in (
            (bethe_sb[pick][ok], ref_bethe[ok], "max_rel_bethe"),
            (born_sb[pick][ok, 0], ref_born[ok, 0], "max_rel_born"),
        ):
            nz = np.abs(arr_r) > 1e-12
            if np.any(nz):
                rel = np.abs(arr_g[nz] - arr_r[nz]) / np.abs(arr_r[nz])
                ce_native[key] = max(ce_native[key], float(np.max(rel)))
        sig_om = np.abs(ref_om[ok]) >= 1e-6
        if np.any(sig_om):
            rel_om = np.abs(omega_sb[pick][ok][sig_om] - ref_om[ok][sig_om]) / np.abs(ref_om[ok][sig_om])
            ce_native["max_rel_omega_ge_1e6"] = max(ce_native["max_rel_omega_ge_1e6"], float(np.max(rel_om)))

    ce_ref, t_ce = sess.compute_ce(
        lev_50, te_grid_ev=te64, gpu_radial=False, gpu_continua=False, _referee_hook=_ce_ref_hook
    )
    print(
        f"  [Case A Ref] n_AI={ai_ref.n_channels:,} ({t_ai['total_ai_s']:.2f}s, native_max={ai_native['max_rel_rate']:.2e}) | "
        f"n_CE={ce_ref.n_channels:,} ({t_ce['total_ce_s']:.2f}s, rad={t_ce['build_ce_radial_and_Z_s']:.2f}s)",
        flush=True,
    )
    print(
        f"  [Ref Warm Native FAC Hook] CE checked={ce_native['n_checked']:,} ({ce_native['subbands_checked']} sb), "
        f"valid_mis={ce_native['valid_mismatches']}, bethe={ce_native['max_rel_bethe']:.2e}, "
        f"born={ce_native['max_rel_born']:.2e}, omega_max={ce_native['max_rel_omega_ge_1e6']:.2e}",
        flush=True,
    )
    assert ai_native["max_rel_rate"] < 1e-12, f"Ref AI native mismatch: {ai_native}"
    assert ce_native["valid_mismatches"] == 0, f"Ref CE valid mismatches: {ce_native}"
    assert ce_native["max_rel_bethe"] < 1e-11, f"Ref CE bethe native mismatch: {ce_native}"
    assert ce_native["max_rel_born"] < 1e-10, f"Ref CE born native mismatch: {ce_native}"
    assert ce_native["max_rel_omega_ge_1e6"] < 1e-7, f"Ref CE omega native mismatch: {ce_native}"
    return ai_ref, ce_ref, t_ai, t_ce, {"ai_native_hook": ai_native, "ce_native_hook": ce_native}


def _run_case_a_tier(
    tier_name: str,
    device: str,
    omp_threads: int,
    gpu_continua: bool,
    run_full_closure: bool,
    ai_ref: Any,
    ce_ref: Any,
) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"STAGE-4 {tier_name}: gpu_radial=True, gpu_continua={gpu_continua}")
    print("=" * 78, flush=True)

    closed, au50_groups, au51_groups = _au_case_a_deck()
    g50 = [g for g, _ in au50_groups]
    g51 = [g for g, _ in au51_groups]
    te64 = _make_te64()

    sess = Fac2Session(
        "Au", device=device, omp_threads=omp_threads,
        gpu_radial=True, gpu_continua=gpu_continua,
    )
    sess.closed(*closed)
    for gname, cfgs in au50_groups + au51_groups:
        sess.config(gname, *cfgs)
    sess.config_energy(0)
    sess.optimize_radial(["cu_4"])
    sess.config_energy(1)
    sess.set_angz_cut(0.0)

    lev_50, _, _ = sess.solve_structure(g50)
    lev_51, _, _ = sess.solve_structure(g51)
    tr_50, _ = sess.compute_transitions(lev_50, multipole=-1, branching_cut=1e-4)
    tr_51, _ = sess.compute_transitions(lev_51, multipole=-1, branching_cut=1e-4)
    rr_50_51, _ = sess.compute_rr(lev_50, lev_51, multipole=-1)

    # --- Compact direct native FAC AI Hook (<= 50/sub-band) ---
    ai_native: Dict[str, Any] = {
        "n_checked": 0,
        "subbands_checked": 0,
        "max_rel_rate": 0.0,
        "p99_rel_rate": 0.0,
        "median_rel_rate": 0.0,
        "max_de_err_ev": 0.0,
        "_all_rel": [],
    }

    def _ai_hook(sb_i, b_sb, f_sb, de_sb, rt_sb):
        n_sb = b_sb.shape[0]
        if n_sb == 0:
            return
        if n_sb <= 50:
            pick = np.arange(n_sb, dtype=np.int64)
        else:
            top25 = np.argsort(-rt_sb)[:25]
            step = max(1, n_sb // 25)
            pick = np.unique(np.concatenate([top25, np.arange(0, n_sb, step, dtype=np.int64)[:25]]))
        b_fids = lev_50.fac_id[b_sb[pick]].tolist()
        f_fids = lev_51.fac_id[f_sb[pick]].tolist()
        rb, db = sess.bridge.eval_fac_ai_pairs(b_fids, f_fids)
        ref_rt = np.frombuffer(rb, dtype=np.float64)
        ref_de = np.frombuffer(db, dtype=np.float64)
        got_rt = rt_sb[pick]
        got_de = de_sb[pick]

        ai_native["subbands_checked"] += 1
        ai_native["n_checked"] += int(pick.size)
        ai_native["max_de_err_ev"] = max(
            ai_native["max_de_err_ev"], float(np.max(np.abs(got_de - ref_de)) * HARTREE_EV)
        )
        sig_floor = max(1e-12 * float(np.max(ref_rt)) if ref_rt.size else 0.0, 1.0)
        sig = ref_rt >= sig_floor
        if np.any(sig):
            rel = np.abs(got_rt[sig] - ref_rt[sig]) / ref_rt[sig]
            ai_native["max_rel_rate"] = max(ai_native["max_rel_rate"], float(np.max(rel)))
            ai_native["_all_rel"].extend(rel.tolist())

    ai_50_51, t_ai = sess.compute_ai(
        lev_50, lev_51, ai_cut=0.0,
        gpu_radial=True, gpu_continua=gpu_continua, _referee_hook=_ai_hook,
    )
    if ai_native["_all_rel"]:
        arr_ai = np.asarray(ai_native["_all_rel"], dtype=np.float64)
        ai_native["median_rel_rate"] = float(np.median(arr_ai))
        ai_native["p99_rel_rate"] = float(np.percentile(arr_ai, 99.0))
    del ai_native["_all_rel"]
    ai_full = _ai_full_table_parity(ai_50_51, ai_ref)

    print(
        f"  [AI Full ({ai_full['n_channels']:,} ch)] max_rel={ai_full['max_rel_rate']:.3e}, "
        f"p99={ai_full['p99_rel_rate']:.3e}, med={ai_full['median_rel_rate']:.3e} | "
        f"native ({ai_native['n_checked']} ch) max_rel={ai_native['max_rel_rate']:.3e} | "
        f"time={t_ai['total_ai_s']:.2f}s (gpu_rad={t_ai['gpu_radial_s']:.2f}s)",
        flush=True,
    )

    # --- Full-table CE run (unpolluted timing, 100% full-table cross-check vs ce_ref) ---
    ce_50, t_ce = sess.compute_ce(
        lev_50, te_grid_ev=te64,
        gpu_radial=True, gpu_continua=gpu_continua, _referee_hook=None,
    )
    ce_full = _ce_full_table_parity(ce_50, ce_ref)

    print(
        f"  [CE Full ({ce_full['n_channels']:,} ch)] bethe={ce_full['max_rel_bethe']:.3e}, born={ce_full['max_rel_born']:.3e} | "
        f"omega(>=1e-6) med={ce_full['omega_ge_1e6']['median_rel']:.3e}, p99={ce_full['omega_ge_1e6']['p99_rel']:.3e}, "
        f"p99.9={ce_full['omega_ge_1e6']['p999_rel']:.3e}, max={ce_full['omega_ge_1e6']['max_rel']:.3e}",
        flush=True,
    )
    print(
        f"  [CE Upsilon (64 Te)] (>=1e-6) med={ce_full['upsilon_ge_1e6']['median_rel']:.3e}, "
        f"p99={ce_full['upsilon_ge_1e6']['p99_rel']:.3e}, p99.9={ce_full['upsilon_ge_1e6']['p999_rel']:.3e}, "
        f"max={ce_full['upsilon_ge_1e6']['max_rel']:.3e} | Te<=300eV max={ce_full['upsilon_te_le_300ev_ge_1e6']['max_rel']:.3e} | "
        f"time={t_ce['total_ce_s']:.2f}s (prep={t_ce['prep_cpu_s']:.2f}s, gpu_rad={t_ce['gpu_radial_s']:.2f}s)",
        flush=True,
    )

    out: Dict[str, Any] = {
        "tier": tier_name,
        "gpu_continua": bool(gpu_continua),
        "n_levels_au50": int(lev_50.n_levels),
        "n_levels_au51": int(lev_51.n_levels),
        "n_ai": int(ai_50_51.n_channels),
        "n_ce": int(ce_50.n_channels),
        "ai_full_parity": ai_full,
        "ai_native_hook": ai_native,
        "ce_full_parity": ce_full,
        "ai_timings_s": t_ai,
        "ce_timings_s": t_ce,
    }

    if run_full_closure:
        ci_50_51, t_ci = sess.compute_ci(lev_50, lev_51, te_grid_ev=te64)
        pkg_50 = IonPackage(levels=lev_50, transitions={-1: tr_50}, ce_table=ce_50)
        pkg_51 = IonPackage(levels=lev_51, transitions={-1: tr_51})
        multi = MultiIonPackage.from_ions(
            [pkg_50, pkg_51],
            rr_tables=[rr_50_51],
            ai_tables=[ai_50_51],
            ci_tables=[ci_50_51],
        )
        closure = multi.verify_thermodynamic_closure(tol_ev=1e-13)
        with tempfile.TemporaryDirectory(prefix="fac2_st4_a2_") as td:
            npz_path = multi.save(Path(td) / "au_6table_st4.npz", compressed=False)
            npz_mb = npz_path.stat().st_size / (1024.0 * 1024.0)
            reloaded = MultiIonPackage.load(npz_path)
            rt_ok = (
                np.array_equal(reloaded.ce_tables[0].omega, multi.ce_tables[0].omega)
                and np.array_equal(reloaded.ce_tables[0].upsilon, multi.ce_tables[0].upsilon)
                and np.array_equal(reloaded.ai_tables[0].rate_s, multi.ai_tables[0].rate_s)
            )
        print(
            f"  [6-Table Closure] passed={closure['passed']} | npz={npz_mb:.2f} MB bit_exact={rt_ok}",
            flush=True,
        )
        out["closure"] = closure
        out["npz_mb"] = float(npz_mb)
        out["npz_bit_exact"] = bool(rt_ok)
        assert closure["passed"], f"Closure failed: {closure}"
        assert rt_ok, "npz roundtrip not bit-exact"

    # Hard gates (measured error-budget gates)
    assert ai_full["max_rel_rate"] < 1e-5, f"{tier_name} AI full parity failed: {ai_full}"
    assert ai_native["max_rel_rate"] < 1e-5, f"{tier_name} AI native hook failed: {ai_native}"
    assert ce_full["max_rel_bethe"] < 1e-11, f"{tier_name} CE bethe failed: {ce_full['max_rel_bethe']}"
    assert ce_full["max_rel_born"] < 1e-10, f"{tier_name} CE born failed: {ce_full['max_rel_born']}"
    assert ce_full["omega_ge_1e6"]["median_rel"] < 1e-5, f"{tier_name} CE omega median failed: {ce_full['omega_ge_1e6']}"
    assert ce_full["omega_ge_1e6"]["p99_rel"] < 5e-4, f"{tier_name} CE omega p99 failed: {ce_full['omega_ge_1e6']}"
    assert ce_full["omega_ge_1e6"]["max_rel"] < 5e-3, f"{tier_name} CE omega max failed: {ce_full['omega_ge_1e6']}"
    assert ce_full["upsilon_ge_1e6"]["median_rel"] < 5e-6, f"{tier_name} CE upsilon median failed: {ce_full['upsilon_ge_1e6']}"
    assert ce_full["upsilon_ge_1e6"]["p99_rel"] < 2e-4, f"{tier_name} CE upsilon p99 failed: {ce_full['upsilon_ge_1e6']}"
    assert ce_full["upsilon_ge_1e6"]["p999_rel"] < 5e-3, f"{tier_name} CE upsilon p99.9 failed: {ce_full['upsilon_ge_1e6']}"
    assert ce_full["upsilon_ge_1e6"]["max_rel"] < 3.5e-2, f"{tier_name} CE upsilon max failed: {ce_full['upsilon_ge_1e6']}"
    return out


def run_case_b_production(device: str, omp_threads: int, compare_stage3: bool = True) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("STAGE-4 CASE B: Production Au50+ <-> Au51+ (238,238 CE + 54,600 CI + 64-Te Maxwell)")
    print("=" * 78, flush=True)

    closed, au50_groups, au51_groups = _au_case_b_deck()
    g50 = [g for g, _ in au50_groups]
    g51 = [g for g, _ in au51_groups]
    te64 = _make_te64()

    sess = Fac2Session(
        "Au", device=device, omp_threads=omp_threads,
        gpu_radial=True, gpu_continua=True,
    )
    t_e2e0 = time.perf_counter()
    sess.closed(*closed)
    for gname, cfgs in au50_groups + au51_groups:
        sess.config(gname, *cfgs)
    sess.config_energy(0)
    sess.optimize_radial(["cu_4"])
    sess.config_energy(1)

    t_st0 = time.perf_counter()
    lev_50, _, _ = sess.solve_structure(g50)
    lev_51, _, _ = sess.solve_structure(g51)
    t_struct = time.perf_counter() - t_st0

    # Stage-4 100% GPU CE + 64-Te Maxwell
    ce_st4, t_ce_st4 = sess.compute_ce(
        lev_50, te_grid_ev=te64, gpu_radial=True, gpu_continua=True,
    )
    # CI + 64-Te Maxwell
    ci_st4, t_ci_st4 = sess.compute_ci(lev_50, lev_51, te_grid_ev=te64)

    t_io0 = time.perf_counter()
    pkg_50 = IonPackage(levels=lev_50, transitions={}, ce_table=ce_st4)
    pkg_51 = IonPackage(levels=lev_51, transitions={})
    multi = MultiIonPackage.from_ions([pkg_50, pkg_51], ci_tables=[ci_st4])
    with tempfile.TemporaryDirectory(prefix="fac2_st4_b_") as td:
        npz_path = multi.save(Path(td) / "au_case_b_st4.npz", compressed=False)
        npz_mb = npz_path.stat().st_size / (1024.0 * 1024.0)
        _ = MultiIonPackage.load(npz_path)
    t_io = time.perf_counter() - t_io0
    t_e2e_st4 = time.perf_counter() - t_e2e0

    print(
        f"  [Stage-4 GPU] Struct={t_struct:.2f}s | CE={t_ce_st4['total_ce_s']:.2f}s "
        f"(prep={t_ce_st4['prep_cpu_s']:.2f}s, gpu_rad={t_ce_st4['gpu_radial_s']:.2f}s, "
        f"gemm+qkc={t_ce_st4['gpu_gemm_and_qkc_s']:.2f}s, maxw={t_ce_st4['gpu_maxwell_fold_s']:.2f}s) | "
        f"CI={t_ci_st4['total_ci_s']:.2f}s | IO={t_io:.2f}s ({npz_mb:.1f} MB) | "
        f"E2E={t_e2e_st4:.2f}s | n_CE={ce_st4.n_channels:,}, n_CI={ci_st4.n_channels:,}",
        flush=True,
    )

    out: Dict[str, Any] = {
        "n_levels_au50": int(lev_50.n_levels),
        "n_levels_au51": int(lev_51.n_levels),
        "n_ce": int(ce_st4.n_channels),
        "n_ci": int(ci_st4.n_channels),
        "stage4": {
            "structure_s": float(t_struct),
            "ce_timings_s": t_ce_st4,
            "ci_timings_s": t_ci_st4,
            "io_s": float(t_io),
            "npz_mb": float(npz_mb),
            "e2e_total_s": float(t_e2e_st4),
        },
        "stock_fac_3t_ref": STOCK_FAC_CASE_B_REF,
        "speedup_vs_stock_3t": {
            "ce_total_x": float(STOCK_FAC_CASE_B_REF["ce_table_s"] / max(t_ce_st4["total_ce_s"] - t_ce_st4["gpu_maxwell_fold_s"], 1e-6)),
            "ce_plus_maxwell_x": float((STOCK_FAC_CASE_B_REF["ce_table_s"] + STOCK_FAC_CASE_B_REF["maxwell_64te_s"]) / max(t_ce_st4["total_ce_s"], 1e-6)),
            "e2e_total_x": float(STOCK_FAC_CASE_B_REF["e2e_total_s"] / max(t_e2e_st4, 1e-6)),
        },
    }
    print(
        f"  [vs Stock FAC 3T (job 4379375)] CE={out['speedup_vs_stock_3t']['ce_total_x']:.1f}x, "
        f"CE+Maxwell={out['speedup_vs_stock_3t']['ce_plus_maxwell_x']:.1f}x, "
        f"E2E={out['speedup_vs_stock_3t']['e2e_total_x']:.1f}x",
        flush=True,
    )

    if compare_stage3:
        print("  [Same-Node Stage-3 Baseline] Running Stage-3 CE (gpu_radial=False, 3T OMP)...", flush=True)
        ce_st3, t_ce_st3 = sess.compute_ce(
            lev_50, te_grid_ev=te64, gpu_radial=False, gpu_continua=False,
        )
        fp = _ce_full_table_parity(ce_st4, ce_st3)
        st3_rad = float(t_ce_st3["build_ce_radial_and_Z_s"])
        st4_rad = float(t_ce_st4["build_ce_radial_and_Z_s"])
        out["stage3_same_node"] = {
            "ce_timings_s": t_ce_st3,
            "radial_speedup_x": float(st3_rad / max(st4_rad, 1e-6)),
            "ce_total_speedup_x": float(t_ce_st3["total_ce_s"] / max(t_ce_st4["total_ce_s"], 1e-6)),
            "full_table_parity": fp,
        }
        print(
            f"  [vs Stage-3 Same-Node] Radial: {st3_rad:.2f}s -> {st4_rad:.2f}s "
            f"({out['stage3_same_node']['radial_speedup_x']:.1f}x) | "
            f"CE total: {t_ce_st3['total_ce_s']:.2f}s -> {t_ce_st4['total_ce_s']:.2f}s "
            f"({out['stage3_same_node']['ce_total_speedup_x']:.1f}x)",
            flush=True,
        )
        print(
            f"  [Full 238k CE Parity] bethe={fp['max_rel_bethe']:.3e}, born={fp['max_rel_born']:.3e} | "
            f"omega(>=1e-6) med={fp['omega_ge_1e6']['median_rel']:.3e}, p99={fp['omega_ge_1e6']['p99_rel']:.3e}, "
            f"p99.9={fp['omega_ge_1e6']['p999_rel']:.3e}, max={fp['omega_ge_1e6']['max_rel']:.3e} | "
            f"upsilon(>=1e-6) med={fp['upsilon_ge_1e6']['median_rel']:.3e}, p99={fp['upsilon_ge_1e6']['p99_rel']:.3e}, "
            f"p99.9={fp['upsilon_ge_1e6']['p999_rel']:.3e}, max={fp['upsilon_ge_1e6']['max_rel']:.3e} "
            f"(Te<=300eV max={fp['upsilon_te_le_300ev_ge_1e6']['max_rel']:.3e})",
            flush=True,
        )
        assert fp["max_rel_bethe"] < 1e-11, f"Case B bethe failed: {fp}"
        assert fp["max_rel_born"] < 1e-10, f"Case B born failed: {fp}"
        assert fp["omega_ge_1e6"]["median_rel"] < 1e-5, f"Case B omega median failed: {fp['omega_ge_1e6']}"
        assert fp["omega_ge_1e6"]["p99_rel"] < 5e-4, f"Case B omega p99 failed: {fp['omega_ge_1e6']}"
        assert fp["omega_ge_1e6"]["max_rel"] < 5e-3, f"Case B omega max failed: {fp['omega_ge_1e6']}"
        assert fp["upsilon_ge_1e6"]["median_rel"] < 5e-6, f"Case B upsilon median failed: {fp['upsilon_ge_1e6']}"
        assert fp["upsilon_ge_1e6"]["p99_rel"] < 2e-4, f"Case B upsilon p99 failed: {fp['upsilon_ge_1e6']}"
        assert fp["upsilon_ge_1e6"]["p999_rel"] < 5e-3, f"Case B upsilon p99.9 failed: {fp['upsilon_ge_1e6']}"
        assert fp["upsilon_ge_1e6"]["max_rel"] < 3.5e-2, f"Case B upsilon max failed: {fp['upsilon_ge_1e6']}"
    return out


def _run_stock_fac_ai_subprocess(omp_threads: int) -> Dict[str, Any]:
    """Run Stock FAC AITable + PrintTable in an isolated subprocess for clean wall-clock timing."""
    closed, au50_groups, au51_groups = _au_case_c_ai_deck()
    script = f"""
import json, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, {str(GFAC_ROOT)!r})
from gfac import _fac as fac

closed = {closed!r}
au50_groups = {au50_groups!r}
au51_groups = {au51_groups!r}
g50 = [g for g, _ in au50_groups]
g51 = [g for g, _ in au51_groups]

with tempfile.TemporaryDirectory(prefix="fac_stock_ai_") as td:
    td = Path(td)
    t0 = time.perf_counter()
    fac.InitializeMPI({omp_threads})
    fac.Reinit(0)
    fac.SetAtom("Au")
    fac.Closed(*closed)
    for gname, cfgs in au50_groups + au51_groups:
        fac.Config(gname, *cfgs)
    fac.ConfigEnergy(0)
    fac.OptimizeRadial(["cu_4"])
    fac.ConfigEnergy(1)
    fac.Structure(str(td / "au.lev.b"), g50)
    fac.Structure(str(td / "au.lev.b"), g51)
    t_struct = time.perf_counter() - t0
    t1 = time.perf_counter()
    fac.AITable(str(td / "au.ai.b"), g50, g51)
    t_ai = time.perf_counter() - t1
    t2 = time.perf_counter()
    fac.MemENTable(str(td / "au.lev.b"))
    fac.PrintTable(str(td / "au.ai.b"), str(td / "au.ai"), 1)
    t_print = time.perf_counter() - t2
    # Count AI records robustly via NTRANS block headers
    n_ai = 0
    with open(td / "au.ai", "r") as fh:
        for line in fh:
            if line.startswith("NTRANS"):
                n_ai += int(line.split("=")[1].strip())
    disk_mb = ((td / "au.ai.b").stat().st_size + (td / "au.ai").stat().st_size) / (1024.0 * 1024.0)
    print(json.dumps({{
        "structure_s": t_struct,
        "ai_table_s": t_ai,
        "print_table_s": t_print,
        "total_ai_e2e_s": t_ai + t_print,
        "n_ai": n_ai,
        "disk_mb": disk_mb,
    }}))
"""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_threads)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Stock FAC AI subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_case_c_ai_benchmark(device: str, omp_threads: int) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("STAGE-4 CASE C: Heavy Open-M-Shell Gold Auger AI (Stage-4 vs Stage-2 vs Stock FAC 3T)")
    print("=" * 78, flush=True)

    stock = _run_stock_fac_ai_subprocess(omp_threads)
    print(
        f"  [Stock FAC 3T] Struct={stock['structure_s']:.2f}s | AITable={stock['ai_table_s']:.2f}s | "
        f"PrintTable={stock['print_table_s']:.2f}s | n_AI={stock['n_ai']:,} ({stock['disk_mb']:.1f} MB)",
        flush=True,
    )

    closed, au50_groups, au51_groups = _au_case_c_ai_deck()
    g50 = [g for g, _ in au50_groups]
    g51 = [g for g, _ in au51_groups]

    sess = Fac2Session(
        "Au", device=device, omp_threads=omp_threads,
        gpu_radial=True, gpu_continua=True,
    )
    sess.closed(*closed)
    for gname, cfgs in au50_groups + au51_groups:
        sess.config(gname, *cfgs)
    sess.config_energy(0)
    sess.optimize_radial(["cu_4"])
    sess.config_energy(1)

    lev_50, _, t_s50 = sess.solve_structure(g50)
    lev_51, _, t_s51 = sess.solve_structure(g51)

    ai_st4, t_ai_st4 = sess.compute_ai(
        lev_50, lev_51, ai_cut=0.0, gpu_radial=True, gpu_continua=True,
    )
    ai_st2, t_ai_st2 = sess.compute_ai(
        lev_50, lev_51, ai_cut=0.0, gpu_radial=False, gpu_continua=False,
    )

    assert ai_st4.n_channels == ai_st2.n_channels, (
        f"AI channel mismatch: Stage-4={ai_st4.n_channels} vs Stage-2={ai_st2.n_channels}"
    )
    assert np.array_equal(ai_st4.bound_idx, ai_st2.bound_idx) and np.array_equal(ai_st4.free_idx, ai_st2.free_idx)
    rmax_ai = float(np.max(ai_st2.rate_s)) if ai_st2.n_channels else 0.0
    dom_mask = ai_st2.rate_s >= max(1e-6 * rmax_ai, 1.0)
    all_mask = ai_st2.rate_s >= max(1e-12 * rmax_ai, 1.0)
    rel_dom = np.abs(ai_st4.rate_s[dom_mask] - ai_st2.rate_s[dom_mask]) / ai_st2.rate_s[dom_mask]
    rel_all = np.abs(ai_st4.rate_s[all_mask] - ai_st2.rate_s[all_mask]) / ai_st2.rate_s[all_mask]

    dom_stats = {
        "n_sig": int(np.sum(dom_mask)),
        "median_rel": float(np.median(rel_dom)),
        "p99_rel": float(np.percentile(rel_dom, 99.0)),
        "max_rel": float(np.max(rel_dom)),
    }
    all_stats = {
        "n_sig": int(np.sum(all_mask)),
        "median_rel": float(np.median(rel_all)),
        "p99_rel": float(np.percentile(rel_all, 99.0)),
        "max_rel": float(np.max(rel_all)),
    }

    print(
        f"  [Stage-2 GPU+3T] AI={t_ai_st2['total_ai_s']:.2f}s (W_cpu={t_ai_st2['build_unmixed_W_s']:.2f}s, "
        f"gemm={t_ai_st2['gpu_gemm_and_rate_s']:.2f}s) | n_AI={ai_st2.n_channels:,}",
        flush=True,
    )
    print(
        f"  [Stage-4 100%GPU] AI={t_ai_st4['total_ai_s']:.2f}s (prep+asm={t_ai_st4['prep_cpu_s']:.2f}s, "
        f"gpu_rad={t_ai_st4['gpu_radial_s']:.2f}s, gemm={t_ai_st4['gpu_gemm_and_rate_s']:.2f}s) | "
        f"vs Stock={stock['ai_table_s'] / max(t_ai_st4['total_ai_s'], 1e-6):.1f}x, "
        f"vs Stage-2={t_ai_st2['total_ai_s'] / max(t_ai_st4['total_ai_s'], 1e-6):.1f}x",
        flush=True,
    )
    print(
        f"  [Case C AI Parity] dominant(>=1e-6*max, n={dom_stats['n_sig']:,}/{ai_st4.n_channels:,}): "
        f"med={dom_stats['median_rel']:.3e}, p99={dom_stats['p99_rel']:.3e}, max={dom_stats['max_rel']:.3e} | "
        f"all(>=1e-12*max, n={all_stats['n_sig']:,}/{ai_st4.n_channels:,}): "
        f"med={all_stats['median_rel']:.3e}, p99={all_stats['p99_rel']:.3e}, max={all_stats['max_rel']:.3e}",
        flush=True,
    )
    assert dom_stats["median_rel"] < 1e-5, f"Case C AI dominant median failed: {dom_stats}"
    assert dom_stats["p99_rel"] < 1e-4, f"Case C AI dominant p99 failed: {dom_stats}"
    assert dom_stats["max_rel"] < 5e-4, f"Case C AI dominant max failed: {dom_stats}"
    assert all_stats["median_rel"] < 1e-5, f"Case C AI all median failed: {all_stats}"
    assert all_stats["p99_rel"] < 2e-4, f"Case C AI all p99 failed: {all_stats}"
    assert all_stats["max_rel"] < 3e-3, f"Case C AI all max failed: {all_stats}"

    return {
        "n_levels_au50": int(lev_50.n_levels),
        "n_levels_au51": int(lev_51.n_levels),
        "n_ai": int(ai_st4.n_channels),
        "stock_fac_3t": stock,
        "stage2": t_ai_st2,
        "stage4": t_ai_st4,
        "speedup_vs_stock_ai_x": float(stock["ai_table_s"] / max(t_ai_st4["total_ai_s"], 1e-6)),
        "speedup_vs_stock_e2e_x": float(stock["total_ai_e2e_s"] / max(t_ai_st4["total_ai_s"], 1e-6)),
        "speedup_vs_stage2_ai_x": float(t_ai_st2["total_ai_s"] / max(t_ai_st4["total_ai_s"], 1e-6)),
        "speedup_vs_stage2_W_x": float(t_ai_st2["build_unmixed_W_s"] / max(t_ai_st4["build_unmixed_W_s"], 1e-6)),
        "parity": {
            "max_rel": all_stats["max_rel"],
            "p99_rel": all_stats["p99_rel"],
            "median_rel": all_stats["median_rel"],
            "dominant_ge_1e6_max": dom_stats,
            "all_ge_1e12_max": all_stats,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-4 GPU radial referee & speedup benchmark.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--omp", type=int, default=3)
    ap.add_argument("--skip-stage3-baseline", action="store_true")
    ap.add_argument("--cases", default="all", help="Comma-separated subset of {a,b,c} or 'all'")
    ap.add_argument("--out", default=None, help="Output JSON summary path")
    args = ap.parse_args()

    wanted = {"a", "b", "c"} if args.cases.strip().lower() == "all" else {
        c.strip().lower() for c in args.cases.split(",") if c.strip()
    }

    print(f"[ENV] device={args.device}, omp={args.omp}, cuda_avail={torch.cuda.is_available()}, "
          f"radial_cuda={is_radial_cuda_available(args.device)}", flush=True)
    if args.device == "cuda":
        assert is_radial_cuda_available("cuda"), "Stage-4 requires compiled fac2._radial_cuda on CUDA GPU!"
        print(f"[ENV] GPU: {torch.cuda.get_device_name(0)}", flush=True)

    summary: Dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
        "omp_threads": int(args.omp),
    }

    if "a" in wanted:
        ai_ref_a, ce_ref_a, t_ai_ref_a, t_ce_ref_a, ref_native_a = _run_case_a_reference(
            device=args.device, omp_threads=args.omp,
        )
        summary["case_a_ref_cpu"] = {
            "n_ai": int(ai_ref_a.n_channels),
            "n_ce": int(ce_ref_a.n_channels),
            "ai_timings_s": t_ai_ref_a,
            "ce_timings_s": t_ce_ref_a,
            "native_hooks": ref_native_a,
        }
        summary["case_a1_tier1"] = _run_case_a_tier(
            "CASE A1 (Tier-1 LSODE Continua + GPU DW)",
            device=args.device, omp_threads=args.omp,
            gpu_continua=False, run_full_closure=False,
            ai_ref=ai_ref_a, ce_ref=ce_ref_a,
        )
        summary["case_a2_tier2"] = _run_case_a_tier(
            "CASE A2 (Tier-2 100% GPU Continuum + GPU DW)",
            device=args.device, omp_threads=args.omp,
            gpu_continua=True, run_full_closure=True,
            ai_ref=ai_ref_a, ce_ref=ce_ref_a,
        )
    if "b" in wanted:
        summary["case_b_production"] = run_case_b_production(
            device=args.device, omp_threads=args.omp,
            compare_stage3=not args.skip_stage3_baseline,
        )
    if "c" in wanted:
        summary["case_c_ai"] = run_case_c_ai_benchmark(
            device=args.device, omp_threads=args.omp,
        )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n[SAVED] {out_p}", flush=True)

    print("\nALL STAGE-4 VERIFICATION GATES & BENCHMARKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
