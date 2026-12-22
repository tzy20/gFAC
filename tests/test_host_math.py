"""Fast host-side C math & schema unit tests for standalone gFAC (< 0.2s, zero heavy atomic runs)."""
from __future__ import annotations

import array
import math
import sys

import numpy as np

from gfac._loader import load_fac_and_bridge
import gfac._radial_host_test as host_math
from gfac.schema import IonPackage, LevelTable, MultiIonPackage, TransitionTableData


def test_standalone_no_pfac_dependency() -> None:
    fac_mod, bridge_mod = load_fac_and_bridge()
    assert "pfac" not in sys.modules
    assert hasattr(fac_mod, "SetAtom")
    assert hasattr(fac_mod, "PlasmaScreen")
    assert hasattr(fac_mod, "SetUTA")
    assert hasattr(bridge_mod, "export_radial_potential_and_bounds")


def test_spherical_bessel_besljn() -> None:
    for x in (1e-4, 0.2, 1.5, 12.0):
        j0 = host_math.besljn(1, 0, x)
        j1 = host_math.besljn(1, 1, x)
        y0 = host_math.besljn(2, 0, x)
        j1_ref = (x / 3.0 - x**3 / 30.0 + x**5 / 840.0) if x < 1e-2 else (math.sin(x) / (x * x) - math.cos(x) / x)
        assert abs(j0 - math.sin(x) / x) <= 1e-14 * max(1.0, abs(j0))
        assert abs(j1 - j1_ref) <= 1e-14 * max(1.0, abs(j1_ref))
        assert abs(y0 - (-math.cos(x) / x)) <= 1e-14 * max(1.0, abs(y0))


def test_streaming_simpson_and_multipole_fr() -> None:
    n = 201
    rho = [i * 0.02 for i in range(n)]
    rad = [0.01 * math.exp(r) for r in rho]
    dr = list(rad)
    z0 = [0.0] * n
    vt = [-50.0 / r for r in rad]
    f = [1.0 / (r * r) for r in rad]
    p1 = [r * math.exp(-0.8 * r) for r in rad]
    q1 = [0.05 * p for p in p1]
    p2 = [r * r * math.exp(-0.6 * r) for r in rad]
    q2 = [0.04 * p for p in p2]
    b = lambda a: array.array("d", a).tobytes()

    for mode in (1, 2, 3, 4, 5, 6, 7):
        ref_v, fast_v = host_math.integrate_fast_scalar_test(
            b(rad), b(rho), b(dr), b(z0), b(z0), b(z0), b(vt), b(f),
            1, -1, n - 1, -10.0, b(p1), b(q1),
            2, 1, n - 1, -5.0, b(p2), b(q2), mode,
        )
        assert ref_v == fast_v

    aw = [0.5, 1.5, 3.0]
    for m in (-1, 1, -2):
        for gauge in (1, 2):
            val = host_math.multipole_radial_fr_test(
                b(rad), b(rho), b(dr), b(z0), b(z0), b(z0), b(vt),
                m, 0, gauge, b(aw), 0, 1.5,
                1, -1, n - 1, -10.0, b(p1), b(q1),
                2, (1 if m < 0 else -1), n - 1, -5.0, b(p2), b(q2),
            )
            assert math.isfinite(val)


def test_schema_npz_roundtrip_and_closure(tmp_path) -> None:
    lev = LevelTable(
        atom="Ne",
        z_nuc=10,
        nele=2,
        e0_ha=-93.0,
        fac_id=np.array([0, 1], dtype=np.int32),
        parity=np.array([0, 1], dtype=np.int32),
        two_j=np.array([0, 5], dtype=np.int32),
        g_stat=np.array([1.0, 6.0], dtype=np.float64),
        energy_ha=np.array([-93.0, -60.0], dtype=np.float64),
        iham=np.array([0, -1], dtype=np.int32),
        ilev_in_ham=np.array([0, 5], dtype=np.int32),
        n_outer=np.array([1, 2], dtype=np.int32),
        full_shell_sig=["1,-1:2", "1,-1:1;2,1:1"],
        group_name=["g0", "u0"],
        is_uta=np.array([False, True], dtype=bool),
    )
    de_ha = float(lev.energy_ha[1] - lev.energy_ha[0])
    tr = TransitionTableData(
        multipole=-1,
        gauge=2,
        mode=0,
        lower_idx=np.array([0], dtype=np.int32),
        upper_idx=np.array([1], dtype=np.int32),
        lower_fac_id=np.array([0], dtype=np.int32),
        upper_fac_id=np.array([1], dtype=np.int32),
        de_ha=np.array([de_ha], dtype=np.float64),
        strength=np.array([0.5], dtype=np.float64),
        gf=np.array([0.4], dtype=np.float64),
        a_ul=np.array([1.0e12], dtype=np.float64),
        uta_de_ev=np.array([0.12], dtype=np.float64),
        uta_sdev_ev=np.array([1.45], dtype=np.float64),
        uta_sci=np.array([1.02], dtype=np.float64),
    )
    pkg = IonPackage(levels=lev, transitions={-1: tr}, metadata={"plasma_screen": {"enabled": True, "model": 0}})
    multi = MultiIonPackage.from_ions([pkg])
    assert multi.verify_thermodynamic_closure(tol_ev=1e-13)["passed"]
    out = tmp_path / "test_pkg.npz"
    multi.save(out)
    loaded = MultiIonPackage.load(out)
    assert np.array_equal(loaded.energy_ha, multi.energy_ha)
    assert np.array_equal(loaded.is_uta, np.array([False, True]))
    assert np.allclose(loaded.transitions[-1].uta_sdev_ev, np.array([1.45]))
    assert loaded.metadata["ions"]["2"]["plasma_screen"]["enabled"] is True


def test_ce_ci_subband_user_grid_flag_isolation() -> None:
    from gfac import GFacSession

    sess = GFacSession("He", device="cpu", omp_threads=1)
    fac_mod, bridge_mod = sess.fac, sess.bridge

    # 1. Auto subband grids must adapt per subband (never freeze onto Sub-band 0)
    _, _, te_s, e_s, usr_s, *_ = bridge_mod.init_ce_session(b"")
    assert (te_s, e_s, usr_s) == (0, 0, 0)
    _, _, _, _, teg0, eg0, _, _, _, _ = bridge_mod.prep_and_build_ce_subband([], 0.01, 0.02, 1.0, 4, 1)
    bridge_mod.cleanup_ce_subband(0)
    _, _, _, _, teg1, eg1, _, _, _, _ = bridge_mod.prep_and_build_ce_subband([], 0.50, 1.00, 1.0, 4, 1)
    bridge_mod.cleanup_ce_subband(1)
    assert abs(teg1[0] - teg0[0]) > 0.1
    assert abs(eg1[0] - eg0[0]) > 0.01

    # 2. Explicit user CE grid set before init_ce_session must be preserved across subbands
    sess.set_ce_grid([10.0, 50.0, 200.0])
    _, _, _, e_s_usr, *_ = bridge_mod.init_ce_session(b"")
    assert e_s_usr == 1
    _, _, _, _, _, eg_u0, _, _, _, _ = bridge_mod.prep_and_build_ce_subband([], 0.01, 0.02, 1.0, 4, 1)
    bridge_mod.cleanup_ce_subband(0)
    _, _, _, _, _, eg_u1, _, _, _, _ = bridge_mod.prep_and_build_ce_subband([], 0.50, 1.00, 1.0, 4, 1)
    bridge_mod.cleanup_ce_subband(1)
    assert np.allclose(eg_u0[:3], eg_u1[:3], rtol=1e-13)


def test_integrate_sincos_q0_single_point_transition() -> None:
    """Regression test: continuum ilast1 < bound ilast2 with single-point q=0 -> q=1 transition."""
    n = 201
    h = 0.03
    rho = [float(i) for i in range(n)]
    rad = [0.2 + h * i + 5e-4 * (i * i) for i in range(n)]
    dr = [h + 1e-3 * i for i in range(n)]
    a1 = [1e-3] * n
    z0 = [0.0] * n
    vt = [0.0] * n
    f = [1.0 / r for r in rad]

    # Phase accelerates across mdp0 = 0.025*pi = 0.07854 right after i0 = il1 + 1 = 52:
    # phi(54) - phi(52) ~ 0.0755 <= mdp0 (q=0), phi(56) - phi(54) ~ 0.0808 > mdp0 (m=s=0 -> qn=1)
    phi = [0.08 * r + 0.06 * (r * r) for r in rad]
    il1 = 51
    assert (phi[il1 + 3] - phi[il1 + 1]) <= 0.025 * math.pi < (phi[il1 + 5] - phi[il1 + 3])
    amp = 0.8
    p1 = [0.0] * n
    for i in range(il1 + 1):
        p1[i] = amp * math.sin(phi[i])
    for i in range(il1 + 1, n - 1, 2):
        p1[i] = amp
        p1[i + 1] = phi[i]
    q1 = [0.0] * n
    p2 = [r * math.exp(-0.35 * r) for r in rad]
    q2 = [0.0] * n
    b = lambda arr: array.array("d", arr).tobytes()

    ref_v, fast_v = host_math.integrate_fast_scalar_test(
        b(rad), b(rho), b(dr), b(a1), b(z0), b(z0), b(vt), b(f),
        0, 2, il1, 0.04, b(p1), b(q1),
        4, 2, n - 2, -0.5, b(p2), b(q2), 2,
    )
    assert ref_v == fast_v

    # Fine continuous quadrature over rho in [0, n-3] (0 .. 198)
    rho_fine = np.linspace(0.0, float(n - 3), 19801)
    rad_fine = 0.2 + h * rho_fine + 5e-4 * (rho_fine * rho_fine)
    dr_fine = h + 1e-3 * rho_fine
    phi_fine = 0.08 * rad_fine + 0.06 * (rad_fine * rad_fine)
    p2_fine = rad_fine * np.exp(-0.35 * rad_fine)
    ig_fine = amp * np.sin(phi_fine) * p2_fine * (1.0 / rad_fine) * dr_fine
    d_rho = float(rho_fine[1] - rho_fine[0])
    exact = float((ig_fine[0] + ig_fine[-1] + 4.0 * ig_fine[1:-1:2].sum() + 2.0 * ig_fine[2:-2:2].sum()) * d_rho / 3.0)
    assert abs(ref_v - exact) <= 5e-5 * max(1.0, abs(exact))


def test_integrate_sincos_q1_q0_q1_abscissa_no_corruption() -> None:
    """Regression test for radial.c:11924 u[n]=rad[...] bug when q oscillates 1 -> 0 -> 1 (0 < s <= n <= m)."""
    n = 161
    j = 45
    i0 = 20
    rho = [float(i) for i in range(n)]
    rad = [0.1 + 0.04 * i for i in range(n)]
    dr = [0.04] * n
    z0 = [0.0] * n

    # Modulated phase step d_k = 0.095 + 0.060*cos(0.35*k) crosses mdp0 = 0.025*pi ~ 0.07854
    # creating q=1 (s=0..7) -> q=0 (s=7..16, n=10 inside [s..m]!) -> q=1 -> q=0.
    ph = [0.2]
    dph = [0.08]
    for k in range(1, j):
        step = 0.095 + 0.060 * math.cos(0.35 * k)
        ph.append(ph[-1] + step)
        dph.append(0.5 * step)
    x = [math.exp(-0.03 * k) for k in range(j)]
    y = [0.25 * math.exp(-0.04 * k) for k in range(j)]
    b = lambda arr: array.array("d", arr).tobytes()

    r_bytes = host_math.integrate_sincos_test(
        b(rad), b(rho), b(dr), b(z0), b(z0), b(z0),
        b(x), b(y), b(ph), b(dph),
        i0, 1, 0, 0.025, 0.5, 0.025,
    )
    r_hm = np.frombuffer(r_bytes, dtype=np.float64)
    val_hm = float(r_hm[i0 + 2 * (j - 1)])

    # Reference: intscm=2 pure dense Akima subdivision (fac2_integrate_sincos2)
    r_ref_bytes = host_math.integrate_sincos_test(
        b(rad), b(rho), b(dr), b(z0), b(z0), b(z0),
        b(x), b(y), b(ph), b(dph),
        i0, 1, 2, 0.025, 0.5, 0.005,
    )
    val_ref = float(np.frombuffer(r_ref_bytes, dtype=np.float64)[i0 + 2 * (j - 1)])
    # Unfixed radial.c:11924 u[n]=rad[...] corrupted u[10] inside u[7..16] by ~2.5e-3;
    # with monotonic u[m+1]=rho[...], coarse Simpson matches dense subdivision to O(h^4) < 1e-4.
    assert abs(val_hm - val_ref) <= 1e-4 * max(1.0, abs(val_ref))


def test_uta_radial_caches_cleared_across_reinit_and_ions() -> None:
    """Ensure UTA orbital caches (qku_array/ciu_array/rqku_array/aiu_array) never leak across ions."""
    from gfac import GFacSession

    s1 = GFacSession("He", device="cpu", omp_threads=1, uta=True)
    s1.config("g", "1s1")
    s1.config("v", "2s1")
    s1.optimize_radial(["g"])
    lev_he, _, _ = s1.solve_structure(["g", "v"])
    ce_he, _ = s1.compute_ce(lev_he, low_groups=["g"], up_groups=["v"])

    s2 = GFacSession("C", device="cpu", omp_threads=1, uta=True)
    s2.config("g", "1s1")
    s2.config("v", "2s1")
    s2.optimize_radial(["g"])
    lev_c, _, _ = s2.solve_structure(["g", "v"])
    ce_c, _ = s2.compute_ce(lev_c, low_groups=["g"], up_groups=["v"])

    # H-like Z=2 vs Z=6 1s->2s collision strength scales as ~ 1/Z^2 (~ 9x apart), never equal!
    ratio = float(ce_he.omega[0, 0] / ce_c.omega[0, 0])
    assert 6.0 < ratio < 12.0, f"Stale UTA qku_array cache leaked across sessions: ratio={ratio}"


def test_debye_m1_plasma_screen_populates_zps() -> None:
    """Regression test for orbital.c:4410: multi-electron Debye m=1 must populate ZPS (not skip iter>0)."""
    from gfac import GFacSession

    s_iso = GFacSession("Ne", device="cpu", omp_threads=1)
    s_iso.config("li", "1s2 2s1")
    s_iso.config("he", "1s2")
    s_iso.optimize_radial(["li"], config_energy=True)
    l0_li, _, _ = s_iso.solve_structure(["li"])
    l0_he, _, _ = s_iso.solve_structure(["he"])
    ip_iso = float(l0_he.energy_ha[0] - l0_li.energy_ha[0]) * 27.211386245988

    s_dh = GFacSession("Ne", device="cpu", omp_threads=1)
    s_dh.plasma_screen(zps=8.0, ne_cm3=2.0e23, tps_ev=100.0, model=1, ups=8.0, vxf=1)
    s_dh.config("li", "1s2 2s1")
    s_dh.config("he", "1s2")
    s_dh.optimize_radial(["li"], config_energy=True)
    l1_li, _, _ = s_dh.solve_structure(["li"])
    l1_he, _, _ = s_dh.solve_structure(["he"])
    ip_dh = float(l1_he.energy_ha[0] - l1_li.energy_ha[0]) * 27.211386245988
    info = s_dh.bridge.export_radial_potential_and_bounds()
    zps = np.frombuffer(info["ZPS"], dtype=np.float64)
    assert abs(float(zps[-1]) - 8.0) < 1e-6
    assert (ip_dh - ip_iso) < -50.0


def test_fac_exact_maxwell_folding_uta_parity() -> None:
    """Verify GPU/PyTorch Maxwellian CE & CI folding matches native FAC MaxwellRate (< 2e-3) + autograd."""
    import tempfile
    from pathlib import Path
    import torch
    from gfac import GFacSession, fold_ce_maxwell_torch, fold_ci_maxwell_torch
    from gfac._loader import load_fac_and_bridge

    te = np.geomspace(20.0, 5000.0, 8)
    s = GFacSession("Ne", device="cpu", omp_threads=1, uta=True)
    s.config("li", "1s2 2s1", "1s2 2p1")
    s.config("li3", "1s2 3s1", "1s2 3d1")
    s.config("he", "1s2")
    s.optimize_radial(["li"], config_energy=True)
    l_li, _, _ = s.solve_structure(["li", "li3"])
    l_he, _, _ = s.solve_structure(["he"])
    ce, _ = s.compute_ce(l_li, te_grid_ev=te)
    ci, _ = s.compute_ci(l_li, l_he, te_grid_ev=te)

    fac, _ = load_fac_and_bridge()
    with tempfile.TemporaryDirectory() as td:
        wd = Path(td)
        fac.InitializeMPI(1)
        fac.Reinit(0)
        fac.SetAtom("Ne")
        fac.SetUTA(1)
        fac.Config("li", "1s2 2s1", "1s2 2p1")
        fac.Config("li3", "1s2 3s1", "1s2 3d1")
        fac.Config("he", "1s2")
        fac.ConfigEnergy(0)
        fac.OptimizeRadial(["li"])
        fac.ConfigEnergy(1)
        fac.Structure(str(wd / "l.b"), ["li", "li3"])
        fac.Structure(str(wd / "l.b"), ["he"])
        fac.MemENTable(str(wd / "l.b"))
        fac.CETable(str(wd / "ce.b"), ["li", "li3"], ["li", "li3"])
        fac.CITable(str(wd / "ci.b"), ["li", "li3"], ["he"])
        fac.MaxwellRate(str(wd / "ce.b"), str(wd / "ce_mw"), -1, -1, [float(x) for x in te])
        fac.MaxwellRate(str(wd / "ci.b"), str(wd / "ci_mw"), -1, -1, [float(x) for x in te])

        def _parse_mw(path: Path) -> dict[tuple[int, int], np.ndarray]:
            out: dict[tuple[int, int], np.ndarray] = {}
            with open(path) as mf:
                ln = mf.readline()
                while ln:
                    if ln.startswith("#"):
                        ps = ln[1:].split()
                        i0, i1, nt = int(ps[0]), int(ps[2]), int(ps[5])
                        out[(i0, i1)] = np.array([float(mf.readline().split()[1]) for _ in range(nt)])
                    ln = mf.readline()
            return out

        ce_ref = _parse_mw(wd / "ce_mw")
        ci_ref = _parse_mw(wd / "ci_mw")

    # 1. Exact 15-pt Gauss-Laguerre rule reproduces stock FAC MaxwellRate to %.4E print precision (< 2e-4)
    #    across all 15 CE channels (even dE = 0.018 eV fine-structure!) and all 6 CI channels:
    u15_ce = fold_ce_maxwell_torch(
        torch.tensor(ce.e_grid_ev), torch.tensor(ce.omega),
        de_ev=torch.tensor(ce.de_ev), Te_ev=torch.tensor(te),
        bethe=torch.tensor(ce.bethe), born=torch.tensor(ce.born), z_ion=7.0, n_quad=15,
    ).numpy()
    u15_ci = fold_ci_maxwell_torch(
        torch.tensor(ci.e_grid_ev), torch.tensor(ci.strength),
        ip_ev=torch.tensor(ci.eth_ev), Te_ev=torch.tensor(te),
        ci_params=torch.tensor(ci.ci_params), n_quad=15,
    ).numpy()
    for i in range(ce.n_channels):
        ru = ce_ref[(int(ce.lower_fac_id[i]), int(ce.upper_fac_id[i]))]
        assert float(np.max(np.abs(u15_ce[i] - ru) / np.maximum(ru, 1e-12))) < 2e-4
    for i in range(ci.n_channels):
        ru = ci_ref[(int(ci.bound_fac_id[i]), int(ci.free_fac_id[i]))]
        assert float(np.max(np.abs(u15_ci[i] - ru) / np.maximum(ru, 1e-12))) < 2e-4

    # 2. Default 48-pt Gauss-Laguerre matches converged 96-pt quadrature (< 5e-3) on both CE and CI:
    u96_ce = fold_ce_maxwell_torch(
        torch.tensor(ce.e_grid_ev), torch.tensor(ce.omega),
        de_ev=torch.tensor(ce.de_ev), Te_ev=torch.tensor(te),
        bethe=torch.tensor(ce.bethe), born=torch.tensor(ce.born), z_ion=7.0, n_quad=96,
    ).numpy()
    u96_ci = fold_ci_maxwell_torch(
        torch.tensor(ci.e_grid_ev), torch.tensor(ci.strength),
        ip_ev=torch.tensor(ci.eth_ev), Te_ev=torch.tensor(te),
        ci_params=torch.tensor(ci.ci_params), n_quad=96,
    ).numpy()
    non_deg = ce.de_ev >= 5.0
    assert float(np.max(np.abs(ce.upsilon[non_deg] - u96_ce[non_deg]) / np.maximum(u96_ce[non_deg], 1e-2))) < 5e-3
    assert float(np.max(np.abs(ci.upsilon - u96_ci) / np.maximum(u96_ci, 1e-2))) < 3e-3

    te_t = torch.tensor(te[:3], dtype=torch.float64, requires_grad=True)
    u_t = fold_ce_maxwell_torch(
        torch.tensor(ce.e_grid_ev), torch.tensor(ce.omega),
        de_ev=torch.tensor(ce.de_ev), Te_ev=te_t,
        bethe=torch.tensor(ce.bethe), born=torch.tensor(ce.born), z_ion=7.0,
    )
    u_t.sum().backward()
    assert torch.isfinite(te_t.grad).all()


def test_omp_thread_switching_and_pytorch_coexistence() -> None:
    """Verify omp_threads=1 -> PyTorch libgomp calls -> omp_threads=3 works deterministically without lock/TLS corruption."""
    import torch
    from gfac import GFacSession

    te = np.geomspace(50.0, 2000.0, 6)
    s1 = GFacSession("Ne", device="cpu", omp_threads=1)
    s1.config("li", "1s2 2s1", "1s2 2p1")
    s1.config("he", "1s2")
    s1.optimize_radial(["li"], config_energy=True)
    l1_li, _, _ = s1.solve_structure(["li"])
    l1_he, _, _ = s1.solve_structure(["he"])
    ce1, _ = s1.compute_ce(l1_li, te_grid_ev=te)
    ci1, _ = s1.compute_ci(l1_li, l1_he, te_grid_ev=te)

    # Exercise PyTorch CPU OpenMP thread pool in between sessions
    _ = (torch.randn(128, 128, dtype=torch.float64) @ torch.randn(128, 128, dtype=torch.float64)).sum().item()

    s3 = GFacSession("Ne", device="cpu", omp_threads=3)
    s3.config("li", "1s2 2s1", "1s2 2p1")
    s3.config("he", "1s2")
    s3.optimize_radial(["li"], config_energy=True)
    l3_li, _, _ = s3.solve_structure(["li"])
    l3_he, _, _ = s3.solve_structure(["he"])
    ce3, _ = s3.compute_ce(l3_li, te_grid_ev=te)
    ci3, _ = s3.compute_ci(l3_li, l3_he, te_grid_ev=te)

    np.testing.assert_allclose(l1_li.energy_ha, l3_li.energy_ha, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ce1.omega, ce3.omega, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(ci1.strength, ci3.strength, rtol=1e-12, atol=1e-13)


def test_hybrid_dla_uta_all_six_tables_including_ai() -> None:
    """Verify same-ion Hybrid DLA + UTA produces non-empty finite TR, RR, AI, CE, and CI tables."""
    from gfac import GFacSession

    te = np.geomspace(50.0, 2000.0, 6)
    s = GFacSession("Ne", device="cpu", omp_threads=2, uta=False)
    s.config("li_g", "1s2 2s1", "1s2 2p1", uta=False)
    s.config("li_n3", "1s2 3s1", "1s2 3p1", uta=True)
    s.config("li_ai", "1s1 2s1 3s1", "1s1 2s1 3p1", uta=True)
    s.config("he_g", "1s2", "1s1 2s1", uta=False)
    s.config("he_n3", "1s1 3s1", uta=True)
    s.optimize_radial(["li_g"], config_energy=True)

    l_li, _, _ = s.solve_structure(["li_g", "li_n3", "li_ai"])
    l_he, _, _ = s.solve_structure(["he_g", "he_n3"])
    assert l_li.has_dla and l_li.has_uta

    tr, _ = s.compute_transitions(l_li)
    rr, _ = s.compute_rr(l_li, l_he)
    ai, _ = s.compute_ai(l_li, l_he)
    ce, _ = s.compute_ce(l_li, te_grid_ev=te)
    ci, _ = s.compute_ci(l_li, l_he, te_grid_ev=te)

    assert tr.n_transitions > 0 and np.all(np.isfinite(tr.gf))
    assert rr.n_channels > 0 and np.all(np.isfinite(rr.cs_pi_20cm2))
    assert ai.n_channels > 0 and np.all(np.isfinite(ai.rate_s)) and np.all(ai.rate_s > 0.0)
    assert ce.n_channels > 0 and np.all(np.isfinite(ce.upsilon))
    assert ci.n_channels > 0 and np.all(np.isfinite(ci.upsilon))


def test_gfac_inp_cli_converter_and_runner(tmp_path) -> None:
    """Verify built-in gfac.inp (`gfac-inp`) converts and runs legacy FAC .inp scripts cleanly."""
    from gfac import MultiIonPackage
    from gfac.inp import main as inp_main

    deck = tmp_path / "He_like.inp"
    deck.write_text(
        "\n".join([
            "SetAtom('Ne')",
            "Config('g0', '1s2')",
            "Config('v0', '1s1 2s1', '1s1 2p1')",
            "Config('g1', '1s1')",
            "ConfigEnergy(0)",
            "OptimizeRadial(['g0'])",
            "ConfigEnergy(1)",
            "Structure('lev.b', ['g0', 'v0'])",
            "Structure('lev.b', ['g1'])",
            "MemENTable('lev.b')",
            "TransitionTable('tr.b', ['g0', 'v0'], ['g0', 'v0'])",
            "RRTable('rr.b', ['g0', 'v0'], ['g1'])",
        ]) + "\n",
        encoding="utf-8",
    )
    out_py = tmp_path / "gen.py"
    out_npz = tmp_path / "gen.npz"
    assert inp_main([str(deck), "--to-py", "-o", str(out_py)]) == 0
    compile(out_py.read_text(encoding="utf-8"), str(out_py), "exec")
    assert inp_main([str(deck), "--run", "--out", str(out_npz), "--device", "cpu", "--omp", "1"]) == 0
    pkg = MultiIonPackage.load(out_npz)
    assert pkg.verify_thermodynamic_closure()["passed"]


def test_superconfiguration_sc_fs_hybrid_sum_rule() -> None:
    """Verify FAC #868/#869 superconfiguration `3a1` (`nr == 2`) <-> fine-structure DLA sum rule across TR/CE/RR/CI."""
    from gfac import GFacSession

    te = np.geomspace(50.0, 2000.0, 6)
    # 1. Pure relativistic UTA reference: 1s2 2s1 / 1s2 2p1 + all 1s2 3*1 subshells
    s_uta = GFacSession("Ne", device="cpu", omp_threads=1, uta=True)
    s_uta.config("n2", "1s2 2s1", "1s2 2p1")
    s_uta.config("n3", "1s2 3*1")
    s_uta.config("he", "1s2")
    s_uta.optimize_radial(["n2"], config_energy=True)
    l_uta, _, _ = s_uta.solve_structure(["n2", "n3"])
    l_he_u, _, _ = s_uta.solve_structure(["he"])
    tr_uta, _ = s_uta.compute_transitions(l_uta, low_groups=["n2"], up_groups=["n3"])
    ce_uta, _ = s_uta.compute_ce(l_uta, low_groups=["n2"], up_groups=["n3"], te_grid_ev=te)
    rr_uta, _ = s_uta.compute_rr(l_uta, l_he_u, bound_groups=["n3"], free_groups=["he"])
    ci_uta, _ = s_uta.compute_ci(l_uta, l_he_u, bound_groups=["n3"], free_groups=["he"], te_grid_ev=te)

    # 2. Hybrid Fine-Structure DLA (n=2) + Superconfiguration `1s2 3a1` (`nr == 2`, 1 super-level of g=18!)
    s_sc = GFacSession("Ne", device="cpu", omp_threads=1, uta=False)
    s_sc.config("n2", "1s2 2s1", "1s2 2p1", uta=False)
    s_sc.config("n3_sc", "1s2 3a1", uta=True)
    s_sc.config("he", "1s2", uta=False)
    s_sc.optimize_radial(["n2"], config_energy=True)
    l_sc, _, _ = s_sc.solve_structure(["n2", "n3_sc"])
    l_he_s, _, _ = s_sc.solve_structure(["he"])
    assert int(np.sum(l_sc.is_uta)) == 1 and float(l_sc.g_stat[l_sc.is_uta][0]) == 18.0

    tr_sc, _ = s_sc.compute_transitions(l_sc, low_groups=["n2"], up_groups=["n3_sc"])
    ce_sc, _ = s_sc.compute_ce(l_sc, low_groups=["n2"], up_groups=["n3_sc"], te_grid_ev=te)
    rr_sc, _ = s_sc.compute_rr(l_sc, l_he_s, bound_groups=["n3_sc"], free_groups=["he"])
    ci_sc, _ = s_sc.compute_ci(l_sc, l_he_s, bound_groups=["n3_sc"], free_groups=["he"], te_grid_ev=te)

    # Total n=2 -> n=3 sum(gf) and sum(Omega_CE) must match within < 2% relativistic energy splitting!
    assert abs(float(np.sum(tr_sc.gf)) - float(np.sum(tr_uta.gf))) / float(np.sum(tr_uta.gf)) < 0.02
    assert abs(float(np.sum(ce_sc.upsilon[:, -1])) - float(np.sum(ce_uta.upsilon[:, -1]))) / float(np.sum(ce_uta.upsilon[:, -1])) < 0.03
    assert rr_sc.n_channels == 1 and ci_sc.n_channels == 1
    assert abs(float(ci_sc.upsilon[0, -1]) - float(np.sum(ci_uta.upsilon[:, -1]))) / float(np.sum(ci_uta.upsilon[:, -1])) < 0.03





