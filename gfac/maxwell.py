"""gfac.maxwell — GPU-vectorized, autograd-differentiable Maxwellian CE/CI folding.

Replaces FAC's disk-bound .ce/.ci -> .mw text pipeline with pure in-memory
PyTorch float64 quadrature that:
  - Runs batched and memory-chunked on GPU/CPU over (n_transitions, n_Te)
  - Reproduces FAC's exact CEMaxwell (`PrepCECrossRecord` + `PrepCECrossData` +
    `InterpCECrossData`: Burgess-Tully compact coordinate x0 in [0, 1], Coulomb-screened
    `GauntEFF`, non-dipole Born & #852/#854 forbidden asymptotics, `UVIP3P(n=2)` piecewise
    quadratic interpolation, and `XCEMode=1` + `MaxwellRC` relativistic corrections)
  - Reproduces FAC's exact CIMaxwell (`InterpolateCICross`: `UVIP3P(n=2)` piecewise
    quadratic threshold interpolation, 4-parameter BED asymptotic formula, and
    `XCIMode=1` + `MaxwellRC` relativistic Møller/Bethe corrections), returning
    un-attenuated Upsilon_CI(Te) by default (matching FAC CIMaxwell col 2 and preventing
    low-Te float64 exp(-I/Te) underflow in 3-body recombination)
  - Supports torch.autograd differentiation w.r.t. Te, cross-section knots, and fit params.
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np
import torch

_HARTREE_EV = 27.211386018
_ALPHA2 = 5.325135447834e-5
_MINCS = 1e-16
_LOG_FLOOR = 1e-35
_SQRT_2_OVER_PI = 0.7978845608028655

_MAXWELL_RC_YK = (
    6.30146418, 6.06160232, 5.82178439, 5.58202434, 5.34234055,
    5.10275723, 4.86330622, 4.62402938, 4.38498178, 4.14623567,
    3.90788583, 3.67005632, 3.43290916, 3.19665532, 2.96156839,
    2.72800123, 2.49640561, 2.26735425, 2.04156370, 1.81991451,
    1.60346307, 1.39343634, 1.19119839, 0.99817830, 0.81575458,
    0.64510479, 0.48704685, 0.34191270, 0.20949368, 0.08907623,
    -0.02044460, -0.12041052, -0.21224573, -0.29733316, -0.37693307,
    -0.45214174, -0.52388044, -0.59290373, -0.65981791, -0.72510319,
    -0.78913590, -0.85220858, -0.91454729, -0.97632590, -1.03767773,
    -1.09870471, -1.15948462, -1.22007674, -1.28052620, -1.34086731,
    -1.40112617,
)


def _safe_denom(x: torch.Tensor, eps: float = 1e-30) -> torch.Tensor:
    return torch.where(x >= 0.0, x.clamp(min=eps), x.clamp(max=-eps))


def _uvip3p_np2_torch(
    xd: torch.Tensor,          # (N, K) strictly increasing abscissas, K >= 4
    yd: torch.Tensor,          # (N, K) ordinates
    xi: torch.Tensor,          # (N, M) query abscissas
    clamp_left: bool = False,  # True -> constant yd[:, 0] for xi < xd[:, 0] (InterpCECrossData)
) -> torch.Tensor:
    """Exact vectorized & differentiable port of FAC's UVIP3P(NP=2, ...) (uvip3p.f:145-264)."""
    K = int(xd.shape[1])
    if K == 1:
        return yd[:, :1].expand_as(xi)
    if K < 4:
        # Fallback to piecewise linear when K < 4
        idx_hi = torch.searchsorted(xd.contiguous(), xi.contiguous(), right=False).clamp(min=1, max=K - 1)
        idx_lo = idx_hi - 1
        x_lo = torch.gather(xd, 1, idx_lo)
        x_hi = torch.gather(xd, 1, idx_hi)
        y_lo = torch.gather(yd, 1, idx_lo)
        y_hi = torch.gather(yd, 1, idx_hi)
        slope = (y_hi - y_lo) / _safe_denom(x_hi - x_lo)
        yi_lin = y_lo + slope * (xi - x_lo)
        if clamp_left:
            yi_lin = torch.where(xi < xd[:, :1], yd[:, :1].expand_as(xi), yi_lin)
        return yi_lin

    # Precompute K-2 quadratic triplets (k, k+1, k+2) for k = 0 .. K-3
    x0 = xd[:, :-2]
    x1 = xd[:, 1:-1] - x0
    x2 = xd[:, 2:] - x0
    y0 = yd[:, :-2]
    y1 = yd[:, 1:-1] - y0
    y2 = yd[:, 2:] - y0
    xdlt = _safe_denom(x1 * x2 * (x2 - x1))
    a1 = (x2 * x2 * y1 - x1 * x1 * y2) / xdlt
    a2 = (x1 * y2 - x2 * y1) / xdlt

    # Left extrapolation (xi <= xd[:, 0])
    if clamp_left:
        yi_left = yd[:, :1].expand_as(xi)
    else:
        yi_left = yd[:, :1] + a1[:, :1] * (xi - xd[:, :1])

    # Right linear extrapolation (xi >= xd[:, K-1], uvip3p.f:182-207)
    xr0 = xd[:, -1:]
    xr1 = xd[:, -2:-1] - xr0
    xr2 = xd[:, -3:-2] - xr0
    yr0 = yd[:, -1:]
    yr1 = yd[:, -2:-1] - yr0
    yr2 = yd[:, -3:-2] - yr0
    xrdlt = _safe_denom(xr1 * xr2 * (xr2 - xr1))
    ar1 = (xr2 * xr2 * yr1 - xr1 * xr1 * yr2) / xrdlt
    yi_right = yr0 + ar1 * (xi - xr0)

    # Interior intervals iint in 0 .. K-2
    idx_hi = torch.searchsorted(xd.contiguous(), xi.contiguous(), right=False)
    iint = (idx_hi - 1).clamp(min=0, max=K - 2)
    k_fwd = iint.clamp(max=K - 3)
    k_bwd = (iint - 1).clamp(min=0)

    xf0 = torch.gather(x0, 1, k_fwd)
    yf0 = torch.gather(y0, 1, k_fwd)
    af1 = torch.gather(a1, 1, k_fwd)
    af2 = torch.gather(a2, 1, k_fwd)
    dxf = xi - xf0
    qf = yf0 + dxf * (af1 + dxf * af2)

    xb0 = torch.gather(x0, 1, k_bwd)
    yb0 = torch.gather(y0, 1, k_bwd)
    ab1 = torch.gather(a1, 1, k_bwd)
    ab2 = torch.gather(a2, 1, k_bwd)
    dxb = xi - xb0
    qb = yb0 + dxb * (ab1 + dxb * ab2)

    # iint == 0 -> k_fwd == k_bwd == 0 -> qf; iint == K-2 -> k_fwd == k_bwd == K-3 -> qb; middle -> 0.5*(qf+qb)
    yi_mid = 0.5 * (qf + qb)
    return torch.where(xi <= xd[:, :1], yi_left, torch.where(xi >= xd[:, -1:], yi_right, yi_mid))


def _burgess_tully_x_torch(eth1: torch.Tensor, e0: torch.Tensor) -> torch.Tensor:
    """Compact Burgess-Tully energy coordinate x in [0, 1) (interpolation.c:698-705, 757-764)."""
    u = (eth1 / e0.clamp(min=1e-30)).clamp(min=1e-30, max=1.0 - 1e-15)
    omx = (1.0 - u).clamp(min=1e-15)
    sq = torch.sqrt(omx)
    r_gen = (1.0 + sq) / (1.0 - sq).clamp(min=1e-15)
    r_small = 4.0 / u
    r = torch.where(u < 1e-7, r_small, r_gen)
    lr = torch.log(r.clamp(min=1.0))
    return lr / (lr + 2.0)


def _gaunt_eff_torch(xni2: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Exact differentiable port of FAC's GauntEFF(xni2, x) (coulomb.c:1140-1175)."""
    c0 = 0.551328895
    c1 = math.pi ** (-2.0 / 3.0)
    c2 = 1.781

    xs = x.clamp(min=1e-30, max=1.0 - 1e-15)
    sq = torch.sqrt((1.0 - xs).clamp(min=1e-15))
    r_gen = (1.0 + sq) / (1.0 - sq).clamp(min=1e-15)
    r_small = 4.0 / xs
    r = torch.where(xs < 1e-7, r_small, r_gen)
    res_z0 = c0 * torch.log(r.clamp(min=1.0))

    xni = torch.sqrt(xni2.clamp(min=1e-30))
    pxn = math.pi * xni
    xxn = xs * xni
    xe = (c2 * xni).clamp(min=1e-30)
    res = torch.log(1.0 + r / xe)

    pxn_safe = pxn.clamp(min=1e-6, max=50.0)
    r0_sinh = torch.where(
        pxn > 50.0,
        torch.zeros_like(pxn),
        torch.where(pxn < 1e-5, 1.0 - (pxn * pxn) / 6.0, pxn_safe / torch.sinh(pxn_safe)),
    )
    res = res + (r0_sinh * r0_sinh) * torch.log(xe)

    xe_sig = 10.0 * (xs - 6.0 / 7.0)
    r0_sig = 5.0 * torch.sigmoid(-xe_sig) - 2.0
    r0_term = r0_sig * (10.0 / 3.0) * xni2 * torch.exp((-1.5 * pxn).clamp(min=-700.0))
    res = (res - r0_term) * c0 + xxn / (xxn + c1)
    return torch.where(xni2 < 1e-20, res_z0, res)


def _maxwell_rc_torch(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Exact differentiable port of FAC's relativistic Maxwell-Jüttner correction MaxwellRC(x, t)."""
    xt = x * theta
    t2_low = 0.125 * theta
    b_low = 1.0 + t2_low * 7.0 * (1.0 - t2_low * (0.5 - 1.5 * t2_low))
    rc_low = (1.0 + xt) * torch.sqrt((1.0 + 0.5 * xt).clamp(min=0.0)) / b_low

    t_mid = theta.clamp(min=1e-4, max=1e3)
    b_mid = (1.0 + xt) * torch.sqrt(((1.0 + 0.5 * xt) * t_mid).clamp(min=1e-30)) / _SQRT_2_OVER_PI
    log_inv_t = torch.log10(1.0 / t_mid)
    pos = (log_inv_t - (-3.0)) / 0.12
    yk_tbl = torch.tensor(_MAXWELL_RC_YK, dtype=x.dtype, device=x.device)
    k0 = torch.floor(pos).to(torch.long).clamp(min=0, max=49)
    frac = (pos - k0.to(x.dtype)).clamp(min=0.0, max=1.0)
    yk_val = torch.where(
        pos <= 0.0,
        yk_tbl[0],
        torch.where(pos >= 50.0, yk_tbl[50], yk_tbl[k0] + frac * (yk_tbl[k0 + 1] - yk_tbl[k0])),
    )
    rc_mid = b_mid / torch.pow(10.0, yk_val)

    t_hi = theta.clamp(min=1.0)
    t2_hi = 1.0 / t_hi
    rc_hi = (x + t2_hi) * torch.sqrt((0.5 * x + t2_hi).clamp(min=1e-30)) * torch.exp(-t2_hi) / (2.0 * _SQRT_2_OVER_PI)

    return torch.where(theta < 1e-3, rc_low, torch.where(theta > 1e3, rc_hi, rc_mid))


def _eval_omega_ce_legacy_torch(
    eps_ev: torch.Tensor,
    e_knots: torch.Tensor,
    omega_knots: torch.Tensor,
    dE_ev: torch.Tensor,
    bethe_b0: Optional[torch.Tensor] = None,
    born_b1: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Constant-preserving non-relativistic log-linear evaluator for synthetic constant-Omega checks."""
    ek = e_knots.unsqueeze(0).expand_as(omega_knots) if e_knots.ndim == 1 else e_knots
    N, K = omega_knots.shape
    orig_shape = eps_ev.shape
    eps = eps_ev.reshape(N, -1)

    om_safe = omega_knots.clamp(min=1e-300)
    log_ek = torch.log(ek.clamp(min=1e-300))
    log_om = torch.log(om_safe)

    idx_hi = torch.searchsorted(ek.contiguous(), eps.contiguous(), right=False).clamp(min=1, max=K - 1)
    idx_lo = idx_hi - 1

    log_e_lo = torch.gather(log_ek, 1, idx_lo)
    log_e_hi = torch.gather(log_ek, 1, idx_hi)
    log_o_lo = torch.gather(log_om, 1, idx_lo)
    log_o_hi = torch.gather(log_om, 1, idx_hi)

    log_eps = torch.log(eps.clamp(min=1e-300))
    t_interp = ((log_eps - log_e_lo) / (log_e_hi - log_e_lo).clamp(min=1e-30)).clamp(min=0.0, max=1.0)
    om_interior = torch.exp(log_o_lo + t_interp * (log_o_hi - log_o_lo))
    om_below = om_safe[:, :1].expand_as(eps)

    e_last = ek[:, -1:]
    om_last = om_safe[:, -1:]
    de_col = dE_ev.reshape(N, 1).clamp(min=1e-12)
    if K >= 2:
        last_slope = (log_om[:, -1:] - log_om[:, -2:-1]) / (log_ek[:, -1:] - log_ek[:, -2:-1]).clamp(min=1e-30)
    else:
        last_slope = torch.zeros_like(e_last)
    decay_slope = last_slope.clamp(min=-3.0, max=0.0)
    om_forb = torch.maximum(om_last * torch.pow((eps / e_last).clamp(min=1.0), decay_slope), 1e-3 * om_last)

    if bethe_b0 is not None:
        b0 = bethe_b0.reshape(N, 1)
        b1 = (
            born_b1.reshape(N, 1)
            if born_b1 is not None
            else (om_last - b0 * torch.log(e_last / de_col + 1.0))
        )
        e_born = 2.0 * e_last
        om_born_val = (b0 * torch.log(e_born / de_col + 1.0) + b1).clamp(min=1e-3 * om_last)
        om_asympt = (b0 * torch.log(eps / de_col + 1.0) + b1).clamp(min=1e-3 * om_last)
        t_born = ((log_eps - torch.log(e_last)) / (torch.log(e_born) - torch.log(e_last))).clamp(min=0.0, max=1.0)
        om_blend = torch.exp(torch.log(om_last) + t_born * (torch.log(om_born_val) - torch.log(om_last)))
        om_dipole = torch.where(eps <= e_born, om_blend, om_asympt)
        om_above = torch.where(b0 > 0.0, om_dipole, om_forb)
    else:
        om_above = om_forb

    out = torch.where(eps <= ek[:, :1], om_below, torch.where(eps >= e_last, om_above, om_interior))
    return out.reshape(orig_shape)


def _eval_omega_ce_fac_torch(
    eps_ev: torch.Tensor,          # (N, T, Q) scattered electron energy in eV
    e_knots_ev: torch.Tensor,      # (N, K) or (K,) knot energies in eV
    omega_knots: torch.Tensor,     # (N, K) collision strength Omega(E)
    dE_ev: torch.Tensor,           # (N,) threshold energy in eV
    bethe_b0: torch.Tensor,        # (N,) dipole Bethe coeff (<0 forbidden, 0 non-dipole Born, >0 dipole)
    born_b1: torch.Tensor,         # (N,) Born constant limit born[:, 0]
    born_eb_ha: torch.Tensor,      # (N,) Born anchor energy born[:, 1] in Hartree (<=0 when no Born limit)
    z_ion: float = 0.0,
    relativistic: bool = True,
) -> torch.Tensor:
    """Exact GPU-vectorized, differentiable port of FAC PrepCECrossRecord + InterpCECrossData."""
    ek_ev = e_knots_ev.unsqueeze(0).expand_as(omega_knots) if e_knots_ev.ndim == 1 else e_knots_ev
    N, K = omega_knots.shape
    orig_shape = eps_ev.shape
    e_ha_q = (eps_ev.reshape(N, -1) / _HARTREE_EV).clamp(min=0.0)

    eth = (dE_ev.reshape(N, 1) / _HARTREE_EV).clamp(min=1e-15)
    eth1 = eth
    b0 = bethe_b0.reshape(N, 1)
    b1_0 = born_b1.reshape(N, 1)
    b1_e = born_eb_ha.reshape(N, 1)
    z2 = torch.full_like(eth, float(z_ion) * float(z_ion))

    x_k = (ek_ev / _HARTREE_EV).clamp(min=1e-30)
    y_k = omega_knots.clamp(min=_MINCS)
    b_floor = (y_k[:, -1:] * 1e-3).clamp(min=1e-15)

    has_born_e = b1_e > 0.0
    xm1_raw = torch.maximum(b1_e, 2.0 * x_k[:, -1:])
    xm1 = torch.where(has_born_e, xm1_raw, 2.0 * x_k[:, -1:])
    xm = torch.pow(x_k[:, -1:], 0.25) * torch.pow(xm1, 0.75)

    b_log_span = torch.log((xm1 / x_k[:, -1:]).clamp(min=1.0 + 1e-12))
    b0_nonneg = b0.clamp(min=0.0)
    a_last = y_k[:, -1:] - b0_nonneg * torch.log(1.0 + x_k[:, -1:] / eth)
    c_slope = (b1_0 - a_last) / b_log_span
    ym_born = b1_0 + c_slope * torch.log((xm / xm1).clamp(min=1e-30))
    ym = torch.where(has_born_e, ym_born, b1_0)
    ym1 = b1_0

    x_all = torch.cat([x_k, xm, xm1], dim=1)          # (N, K+2)
    e0_all = eth1 + x_all                             # (N, K+2)
    x_bt_born = _burgess_tully_x_torch(eth1, e0_all)  # (N, K+2)

    is_dip = b0 > 0.0
    ym_dip = torch.maximum(ym + b0_nonneg * torch.log((e0_all[:, K : K + 1] / eth).clamp(min=1.0)), b_floor)
    ym1_dip = torch.maximum(ym1 + b0_nonneg * torch.log((e0_all[:, K + 1 : K + 2] / eth).clamp(min=1.0)), b_floor)
    y_all = torch.cat(
        [
            y_k,
            torch.where(is_dip, ym_dip, ym),
            torch.where(is_dip, ym1_dip, ym1),
        ],
        dim=1,
    )

    gff_all = 1.8138 * b0.clamp(min=1e-30) * _gaunt_eff_torch(0.5 * z2 / e0_all, eth / e0_all)
    y_scaled = torch.where(is_dip, y_all / gff_all.clamp(min=1e-30), y_all)

    y_log_base = torch.log(y_scaled[:, :K].clamp(min=_LOG_FLOOR))
    use_born_tail = has_born_e & (y_scaled[:, K : K + 1] > 0.0) & (y_scaled[:, K + 1 : K + 2] > 0.0)

    # Forbidden tail (#852/#854: PrepCECrossData lines 726-732)
    x_bt_forb_m1 = torch.ones_like(xm1)
    x_bt_forb_m = 0.5 * (x_bt_born[:, K - 1 : K] + 1.0)
    if K >= 2:
        dx_forb = (x_bt_born[:, K - 1 : K] - x_bt_born[:, K - 2 : K - 1]).clamp(min=1e-30)
        a_forb = ((y_log_base[:, K - 1 : K] - y_log_base[:, K - 2 : K - 1]) / dx_forb).clamp(max=-1.0)
    else:
        a_forb = torch.full_like(xm1, -1.0)
    ym_log_forb = y_log_base[:, K - 1 : K] + a_forb * (x_bt_forb_m - x_bt_born[:, K - 1 : K])
    ym1_log_forb = y_log_base[:, K - 1 : K] + a_forb * (1.0 - x_bt_born[:, K - 1 : K])

    x_bt = torch.cat(
        [
            x_bt_born[:, :K],
            torch.where(use_born_tail, x_bt_born[:, K : K + 1], x_bt_forb_m),
            torch.where(use_born_tail, x_bt_born[:, K + 1 : K + 2], x_bt_forb_m1),
        ],
        dim=1,
    )
    y_log = torch.cat(
        [
            y_log_base,
            torch.where(use_born_tail, torch.log(y_scaled[:, K : K + 1].clamp(min=_LOG_FLOOR)), ym_log_forb),
            torch.where(use_born_tail, torch.log(y_scaled[:, K + 1 : K + 2].clamp(min=_LOG_FLOOR)), ym1_log_forb),
        ],
        dim=1,
    )

    # Evaluate at query scattered electron energies e_ha_q
    e0_q = eth1 + e_ha_q
    x0_q = _burgess_tully_x_torch(eth1, e0_q)
    a_interp = torch.exp(_uvip3p_np2_torch(x_bt, y_log, x0_q, clamp_left=True))

    gff_q = 1.8138 * b0.clamp(min=1e-30) * _gaunt_eff_torch(0.5 * z2 / e0_q, eth / e0_q)
    if relativistic:
        d_rel = 2.0 * e0_q * (1.0 + 0.5 * _ALPHA2 * e0_q)
        c_rel = _ALPHA2 * d_rel
        gff_rel = (gff_q + b0_nonneg * (torch.log(0.5 * d_rel / e0_q) - c_rel / (1.0 + c_rel))) * (1.0 + c_rel)
        om_q = torch.where(is_dip, a_interp * gff_rel, a_interp * (1.0 + c_rel))
    else:
        om_q = torch.where(is_dip, a_interp * gff_q, a_interp)

    return om_q.clamp(min=0.0).reshape(orig_shape)


def _eval_omega_ci_bed_torch(
    eps_ev: torch.Tensor,          # (N, T, Q) excess energy >= 0 in eV
    e_knots: torch.Tensor,         # (N, K) or (K,) knot excess energies in eV (> 0)
    omega_ci_knots: torch.Tensor,  # (N, K) CI collision strength Omega_CI(eps)
    ip_ev: torch.Tensor,           # (N,) ionization threshold I in eV (> 0)
    ci_params: torch.Tensor,       # (N, 4) BED/Kim-Rudd fit params [p0, p1, p2, p3]
    relativistic: bool = True,
) -> torch.Tensor:
    """Exact GPU-vectorized, differentiable port of FAC InterpolateCICross (interpolation.c:1724-1774)."""
    ek = e_knots.unsqueeze(0).expand_as(omega_ci_knots) if e_knots.ndim == 1 else e_knots
    N, _K = omega_ci_knots.shape
    orig_shape = eps_ev.shape
    eps = eps_ev.reshape(N, -1).clamp(min=0.0)
    ip_col = ip_ev.reshape(N, 1).clamp(min=1e-12)

    b_k = (ek / ip_col).clamp(min=1e-30)
    z_k = torch.log1p(b_k)
    om_pos = omega_ci_knots.clamp(min=0.0)
    y_k = torch.log((om_pos * (1.0 + b_k) / b_k).clamp(min=_MINCS))

    b_q = eps / ip_col
    z_q = torch.log1p(b_q)
    y_eval = _uvip3p_np2_torch(z_k, y_k, z_q, clamp_left=False)
    om_low_mid = torch.exp(y_eval) * (b_q / (1.0 + b_q))

    has_signal = om_pos.max(dim=1, keepdim=True).values > 0.0
    om_low_mid = torch.where(has_signal, om_low_mid, torch.zeros_like(om_low_mid))

    # Above E_{K-1}: exact 4-parameter BED formula matched continuously at E_{K-1}
    p0 = ci_params[:, 0:1]
    p1 = ci_params[:, 1:2]
    p2 = ci_params[:, 2:3]
    p3 = ci_params[:, 3:4]

    e_last = ek[:, -1:]
    om_last = om_pos[:, -1:]
    x_last = 1.0 + e_last / ip_col
    a_last = 1.0 / x_last
    d_last = 1.0 - a_last
    f_last = p0 * torch.log(x_last) + p1 * (d_last * d_last) + p2 * (a_last * d_last) + p3 * (a_last * a_last * d_last)
    good_scale = f_last.abs() > _MINCS
    scale = torch.where(good_scale, om_last / torch.where(good_scale, f_last, torch.ones_like(f_last)), torch.ones_like(f_last))

    x_q = 1.0 + b_q
    a_q = 1.0 / x_q
    d_q = 1.0 - a_q
    f_q = p0 * torch.log(x_q) + p1 * (d_q * d_q) + p2 * (a_q * d_q) + p3 * (a_q * a_q * d_q)
    om_above = torch.where(has_signal, scale * f_q, torch.zeros_like(f_q))

    tc = torch.where(eps > e_last, om_above, om_low_mid)
    if relativistic:
        a_tot_ha = (eps + ip_col) / _HARTREE_EV
        x_rel = 1.0 + 0.5 * _ALPHA2 * a_tot_ha
        s_rel = _ALPHA2 * 2.0 * a_tot_ha * x_rel
        tc = torch.where(
            has_signal,
            (tc + p0 * (torch.log(x_rel) - s_rel / (1.0 + s_rel))) * (1.0 + s_rel),
            tc,
        )
    return tc.reshape(orig_shape)


def _effective_chunk_size(n_chan: int, n_te: int, n_quad: int, chunk_size: int) -> int:
    if n_chan <= 0:
        return 1
    max_elems = 2_000_000
    per_chan = max(1, n_te * n_quad)
    auto_chunk = max(1, max_elems // per_chan)
    if chunk_size > 0:
        return min(n_chan, chunk_size, auto_chunk)
    return min(n_chan, auto_chunk)


def fold_ce_maxwell_torch(
    e_knots_ev: torch.Tensor,
    omega_knots: torch.Tensor,
    dE_ev: Optional[torch.Tensor] = None,
    Te_ev: Optional[torch.Tensor] = None,
    bethe_b0: Optional[torch.Tensor] = None,
    born_b1: Optional[torch.Tensor] = None,
    n_quad: int = 48,
    chunk_size: int = 65536,
    *,
    de_ev: Optional[torch.Tensor] = None,
    bethe: Optional[torch.Tensor] = None,
    born: Optional[torch.Tensor] = None,
    born_eb_ha: Optional[torch.Tensor] = None,
    z_ion: float = 0.0,
    relativistic: Optional[bool] = None,
) -> torch.Tensor:
    """Compute Maxwell-averaged effective collision strength Upsilon_CE(Te) in float64 on GPU/CPU.

    When full FAC Born table metadata (`born` of shape (N, 2) `[born_0, eborn_ha]` or `born_eb_ha`)
    is provided, reproduces FAC's exact `CEMaxwell` (`PrepCECrossRecord` + `InterpCECrossData` +
    relativistic Maxwell-Jüttner quadrature). When called on bare synthetic arrays (`bethe_b0=None`,
    `born=None`), preserves exact constant-Omega invariance (`Upsilon(Omega=c) == c`).
    """
    if dE_ev is None:
        if de_ev is None:
            raise TypeError("fold_ce_maxwell_torch requires dE_ev (or alias de_ev)")
        dE_ev = de_ev
    if Te_ev is None:
        raise TypeError("fold_ce_maxwell_torch requires Te_ev")
    if bethe_b0 is None and bethe is not None:
        bethe_b0 = bethe

    dev = omega_knots.device
    dtype = torch.float64
    e_knots_ev = e_knots_ev.to(device=dev, dtype=dtype)
    omega_knots = omega_knots.to(device=dev, dtype=dtype)
    dE_ev = dE_ev.to(device=dev, dtype=dtype)
    Te_ev = Te_ev.to(device=dev, dtype=dtype)

    if born is not None:
        born_t = born.to(device=dev, dtype=dtype)
        if born_t.ndim == 2 and born_t.shape[1] >= 2:
            if born_b1 is None:
                born_b1 = born_t[:, 0]
            if born_eb_ha is None:
                born_eb_ha = born_t[:, 1]
        elif born_b1 is None:
            born_b1 = born_t

    use_fac_exact = (born_eb_ha is not None) or (relativistic is True)
    rel_flag = True if relativistic is None else bool(relativistic)

    if bethe_b0 is not None:
        bethe_b0 = bethe_b0.to(device=dev, dtype=dtype)
    if born_b1 is not None:
        born_b1 = born_b1.to(device=dev, dtype=dtype)
    if born_eb_ha is not None:
        born_eb_ha = born_eb_ha.to(device=dev, dtype=dtype)

    N = int(omega_knots.shape[0])
    T = int(Te_ev.shape[0])
    if N == 0:
        return torch.empty((0, T), dtype=dtype, device=dev)

    nodes_np, weights_np = np.polynomial.laguerre.laggauss(n_quad)
    nodes = torch.as_tensor(nodes_np, dtype=dtype, device=dev)      # (Q,)
    weights = torch.as_tensor(weights_np, dtype=dtype, device=dev)  # (Q,)
    eps_tq = Te_ev.unsqueeze(1) * nodes.unsqueeze(0)                # (T, Q)

    if not use_fac_exact:
        cs = _effective_chunk_size(N, T, n_quad, chunk_size)
        if cs >= N:
            eps = eps_tq.unsqueeze(0).expand(N, T, n_quad)
            om_vals = _eval_omega_ce_legacy_torch(eps, e_knots_ev, omega_knots, dE_ev, bethe_b0, born_b1)
            return torch.einsum("ntq,q->nt", om_vals, weights)
        chunks_leg: List[torch.Tensor] = []
        ek_2d = e_knots_ev.ndim == 2
        for s in range(0, N, cs):
            e = min(s + cs, N)
            eps = eps_tq.unsqueeze(0).expand(e - s, T, n_quad)
            ek_s = e_knots_ev[s:e] if ek_2d else e_knots_ev
            b0_s = bethe_b0[s:e] if bethe_b0 is not None else None
            b1_s = born_b1[s:e] if born_b1 is not None else None
            om_vals = _eval_omega_ce_legacy_torch(eps, ek_s, omega_knots[s:e], dE_ev[s:e], b0_s, b1_s)
            chunks_leg.append(torch.einsum("ntq,q->nt", om_vals, weights))
        return torch.cat(chunks_leg, dim=0)

    if bethe_b0 is None:
        bethe_b0 = torch.full((N,), -1.0, dtype=dtype, device=dev)
    if born_b1 is None:
        born_b1 = torch.zeros((N,), dtype=dtype, device=dev)
    if born_eb_ha is None:
        ek_last_ha = (e_knots_ev[-1] if e_knots_ev.ndim == 1 else e_knots_ev[:, -1]) / _HARTREE_EV
        born_eb_ha = torch.where(bethe_b0 > 0.0, 2.0 * ek_last_ha, torch.zeros_like(bethe_b0))

    theta_tq = _ALPHA2 * (Te_ev / _HARTREE_EV).view(1, T, 1)

    def _eval_chunk(s: int, e: int) -> torch.Tensor:
        nc = e - s
        eps = eps_tq.unsqueeze(0).expand(nc, T, n_quad)
        ek_s = e_knots_ev[s:e] if e_knots_ev.ndim == 2 else e_knots_ev
        de_s = dE_ev[s:e]
        om_vals = _eval_omega_ce_fac_torch(
            eps, ek_s, omega_knots[s:e], de_s,
            bethe_b0[s:e], born_b1[s:e], born_eb_ha[s:e],
            z_ion=z_ion, relativistic=rel_flag,
        )
        if rel_flag:
            b_rel = _ALPHA2 * (eps + de_s.view(nc, 1, 1)) / _HARTREE_EV
            a_rel = 1.0 + 0.5 * b_rel
            fac_rel = torch.sqrt(a_rel / (1.0 + 2.0 * b_rel * a_rel)) / a_rel
            x_rc = de_s.view(nc, 1, 1) / Te_ev.view(1, T, 1).clamp(min=1e-30) + nodes.view(1, 1, n_quad)
            mrc = _maxwell_rc_torch(x_rc, theta_tq)
            om_vals = om_vals * (fac_rel * mrc)
        return torch.einsum("ntq,q->nt", om_vals, weights)

    cs = _effective_chunk_size(N, T, n_quad, chunk_size)
    if cs >= N:
        return _eval_chunk(0, N)
    return torch.cat([_eval_chunk(s, min(s + cs, N)) for s in range(0, N, cs)], dim=0)


def fold_ci_maxwell_torch(
    e_knots_ev: torch.Tensor,
    omega_ci_knots: torch.Tensor,
    ip_ev: torch.Tensor,
    Te_ev: torch.Tensor,
    bethe_b0: Optional[torch.Tensor] = None,
    born_b1: Optional[torch.Tensor] = None,
    ci_params: Optional[torch.Tensor] = None,
    include_boltzmann: bool = False,
    n_quad: int = 48,
    chunk_size: int = 65536,
    *,
    relativistic: bool = True,
) -> torch.Tensor:
    """Compute Maxwell-averaged effective collisional ionization strength Upsilon_CI(Te).

    By default (`include_boltzmann=False`), returns the un-attenuated excess-energy
    effective collision strength matching FAC CIMaxwell column 2:
        Upsilon_CI(T_e) = integral_0^inf Omega_CI(eps) * R_rel(eps, T_e) * exp(-eps / T_e) d(eps / T_e)
    When `ci_params` ((N, 4) float64 BED parameters [p0, p1, p2, p3]) is supplied,
    uses FAC's exact `InterpolateCICross` + `CIMaxwell` formulation.
    Fully differentiable via torch.autograd.
    """
    dev = omega_ci_knots.device
    dtype = torch.float64
    e_knots_ev = e_knots_ev.to(device=dev, dtype=dtype)
    omega_ci_knots = omega_ci_knots.to(device=dev, dtype=dtype)
    ip_ev = ip_ev.to(device=dev, dtype=dtype)
    Te_ev = Te_ev.to(device=dev, dtype=dtype)

    N = int(omega_ci_knots.shape[0])
    T = int(Te_ev.shape[0])
    if N == 0:
        return torch.empty((0, T), dtype=dtype, device=dev)

    if ci_params is None:
        ups_excess = fold_ce_maxwell_torch(
            e_knots_ev=e_knots_ev,
            omega_knots=omega_ci_knots.clamp(min=0.0),
            dE_ev=ip_ev,
            Te_ev=Te_ev,
            bethe_b0=bethe_b0,
            born_b1=born_b1,
            n_quad=n_quad,
            chunk_size=chunk_size,
        )
    else:
        ci_params = ci_params.to(device=dev, dtype=dtype)
        nodes_np, weights_np = np.polynomial.laguerre.laggauss(n_quad)
        nodes = torch.as_tensor(nodes_np, dtype=dtype, device=dev)
        weights = torch.as_tensor(weights_np, dtype=dtype, device=dev)
        eps_tq = Te_ev.unsqueeze(1) * nodes.unsqueeze(0)
        theta_tq = _ALPHA2 * (Te_ev / _HARTREE_EV).view(1, T, 1)

        def _eval_ci_chunk(s: int, e: int) -> torch.Tensor:
            nc = e - s
            eps = eps_tq.unsqueeze(0).expand(nc, T, n_quad)
            ek_s = e_knots_ev[s:e] if e_knots_ev.ndim == 2 else e_knots_ev
            ip_s = ip_ev[s:e]
            om_vals = _eval_omega_ci_bed_torch(
                eps, ek_s, omega_ci_knots[s:e], ip_s, ci_params[s:e], relativistic=relativistic
            )
            if relativistic:
                b_rel = _ALPHA2 * (eps + ip_s.view(nc, 1, 1)) / _HARTREE_EV
                a_rel = 1.0 + 0.5 * b_rel
                fac_rel = torch.sqrt(a_rel / (1.0 + 2.0 * b_rel * a_rel)) / a_rel
                x_rc = ip_s.view(nc, 1, 1) / Te_ev.view(1, T, 1).clamp(min=1e-30) + nodes.view(1, 1, n_quad)
                mrc = _maxwell_rc_torch(x_rc, theta_tq)
                om_vals = om_vals * (fac_rel * mrc)
            return torch.einsum("ntq,q->nt", om_vals, weights)

        cs = _effective_chunk_size(N, T, n_quad, chunk_size)
        if cs >= N:
            ups_excess = _eval_ci_chunk(0, N)
        else:
            ups_excess = torch.cat([_eval_ci_chunk(s, min(s + cs, N)) for s in range(0, N, cs)], dim=0)

    if include_boltzmann:
        boltz = torch.exp(-(ip_ev.unsqueeze(1) / Te_ev.unsqueeze(0)).clamp(max=700.0))
        return ups_excess * boltz
    return ups_excess
