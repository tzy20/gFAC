/*
 * fac2/_radial_host_test.c — Lightweight pure-C host test wrapper for _radial_math.h.
 *
 * Compiles with gcc locally (zero pfac/sfac dependency) to verify W6j/ReducedCL,
 * Akima UVIP3C/UVIP3P (with SCALEXY), NewtonCotes/IntegrateSinCos, and the
 * continuum Dirac solver (Numerov + Milne Dormand-Prince RK45 + DiracSmall).
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "_radial_math.h"

static double g_ln_fact[1000];
static int g_ln_init = 0;

static void ensure_ln_fact(void) {
    if (g_ln_init) return;
    g_ln_fact[0] = 0.0;
    g_ln_fact[1] = 0.0;
    for (int i = 2; i < 1000; i++) {
        g_ln_fact[i] = g_ln_fact[i - 1] + log((double)i);
    }
    g_ln_init = 1;
}

static PyObject *py_w6j(PyObject *self, PyObject *args) {
    int j1, j2, j3, i1, i2, i3;
    if (!PyArg_ParseTuple(args, "iiiiii", &j1, &j2, &j3, &i1, &i2, &i3)) return NULL;
    ensure_ln_fact();
    return PyFloat_FromDouble(fac2_w6j(j1, j2, j3, i1, i2, i3, g_ln_fact));
}

static PyObject *py_reduced_cl(PyObject *self, PyObject *args) {
    int ja, k, jb;
    if (!PyArg_ParseTuple(args, "iii", &ja, &k, &jb)) return NULL;
    ensure_ln_fact();
    return PyFloat_FromDouble(fac2_reduced_cl(ja, k, jb, g_ln_fact));
}

static PyObject *py_uvip3p(PyObject *self, PyObject *args) {
    Py_buffer b_xd, b_yd, b_xi;
    if (!PyArg_ParseTuple(args, "y*y*y*", &b_xd, &b_yd, &b_xi)) return NULL;
    int nd = (int)(b_xd.len / (Py_ssize_t)sizeof(double));
    int ni = (int)(b_xi.len / (Py_ssize_t)sizeof(double));
    if (b_yd.len != b_xd.len || nd <= 1 || ni <= 0) {
        PyBuffer_Release(&b_xd); PyBuffer_Release(&b_yd); PyBuffer_Release(&b_xi);
        PyErr_SetString(PyExc_ValueError, "Invalid uvip3p input sizes");
        return NULL;
    }
    double *yi = (double *)calloc((size_t)ni, sizeof(double));
    if (!yi) {
        PyBuffer_Release(&b_xd); PyBuffer_Release(&b_yd); PyBuffer_Release(&b_xi);
        return PyErr_NoMemory();
    }
    fac2_uvip3p_np3_strided(
        nd, (const double *)b_xd.buf, (const double *)b_yd.buf, 1,
        ni, (const double *)b_xi.buf, 1, yi, 1
    );
    PyObject *out = PyBytes_FromStringAndSize((const char *)yi, (Py_ssize_t)((size_t)ni * sizeof(double)));
    free(yi);
    PyBuffer_Release(&b_xd); PyBuffer_Release(&b_yd); PyBuffer_Release(&b_xi);
    return out;
}

static PyObject *py_uvip3c(PyObject *self, PyObject *args) {
    Py_buffer b_xd, b_yd;
    if (!PyArg_ParseTuple(args, "y*y*", &b_xd, &b_yd)) return NULL;
    int nd = (int)(b_xd.len / (Py_ssize_t)sizeof(double));
    if (b_yd.len != b_xd.len || nd <= 1) {
        PyBuffer_Release(&b_xd); PyBuffer_Release(&b_yd);
        PyErr_SetString(PyExc_ValueError, "Invalid uvip3c input sizes");
        return NULL;
    }
    double *c1 = (double *)calloc((size_t)nd, sizeof(double));
    double *c2 = (double *)calloc((size_t)nd, sizeof(double));
    double *c3 = (double *)calloc((size_t)nd, sizeof(double));
    if (!c1 || !c2 || !c3) {
        free(c1); free(c2); free(c3);
        PyBuffer_Release(&b_xd); PyBuffer_Release(&b_yd);
        return PyErr_NoMemory();
    }
    fac2_uvip3c_np3_strided(nd, (const double *)b_xd.buf, (const double *)b_yd.buf, c1, c2, c3, 1);
    PyObject *o1 = PyBytes_FromStringAndSize((const char *)c1, (Py_ssize_t)((size_t)nd * sizeof(double)));
    PyObject *o2 = PyBytes_FromStringAndSize((const char *)c2, (Py_ssize_t)((size_t)nd * sizeof(double)));
    PyObject *o3 = PyBytes_FromStringAndSize((const char *)c3, (Py_ssize_t)((size_t)nd * sizeof(double)));
    free(c1); free(c2); free(c3);
    PyBuffer_Release(&b_xd); PyBuffer_Release(&b_yd);
    if (!o1 || !o2 || !o3) {
        Py_XDECREF(o1); Py_XDECREF(o2); Py_XDECREF(o3);
        return NULL;
    }
    PyObject *ret = Py_BuildValue("(OOO)", o1, o2, o3);
    Py_DECREF(o1); Py_DECREF(o2); Py_DECREF(o3);
    return ret;
}

static PyObject *py_integrate_sincos_test(PyObject *self, PyObject *args) {
    Py_buffer b_rad, b_rho, b_dr, b_a1, b_a2, b_a3, b_x, b_y, b_ph, b_dph;
    int i0 = 0, t = 1, intscm = 0;
    double p1 = 0.025, p2 = 0.5, p3 = 0.025;
    if (!PyArg_ParseTuple(
            args, "y*y*y*y*y*y*y*y*y*y*iiiddd",
            &b_rad, &b_rho, &b_dr, &b_a1, &b_a2, &b_a3,
            &b_x, &b_y, &b_ph, &b_dph,
            &i0, &t, &intscm, &p1, &p2, &p3
        )) {
        return NULL;
    }
    int maxrp = (int)(b_rad.len / (Py_ssize_t)sizeof(double));
    int j = (int)(b_ph.len / (Py_ssize_t)sizeof(double));
    int slot_len = maxrp + 8;

    double *d_pool = (double *)calloc((size_t)FAC2_INT_NSLOTS_D * (size_t)slot_len, sizeof(double));
    int32_t *i_pool = (int32_t *)calloc((size_t)FAC2_INT_NSLOTS_I * (size_t)slot_len, sizeof(int32_t));
    double *r_out = (double *)calloc((size_t)slot_len, sizeof(double));
    if (!d_pool || !i_pool || !r_out) {
        free(d_pool); free(i_pool); free(r_out);
        PyBuffer_Release(&b_rad); PyBuffer_Release(&b_rho); PyBuffer_Release(&b_dr);
        PyBuffer_Release(&b_a1); PyBuffer_Release(&b_a2); PyBuffer_Release(&b_a3);
        PyBuffer_Release(&b_x); PyBuffer_Release(&b_y); PyBuffer_Release(&b_ph); PyBuffer_Release(&b_dph);
        return PyErr_NoMemory();
    }

    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, 1, 0);
    double *x_ptr = NULL, *y_ptr = NULL;
    if (b_x.len > 0) {
        memcpy(sc.x, b_x.buf, (size_t)j * sizeof(double));
        x_ptr = sc.x;
    }
    if (b_y.len > 0) {
        memcpy(sc.y, b_y.buf, (size_t)j * sizeof(double));
        y_ptr = sc.y;
    }
    memcpy(sc.phase, b_ph.buf, (size_t)j * sizeof(double));
    memcpy(sc.dphase, b_dph.buf, (size_t)j * sizeof(double));

    Fac2PotView pot;
    memset(&pot, 0, sizeof(pot));
    pot.maxrp = maxrp;
    pot.intscm = intscm;
    pot.intscp1 = p1;
    pot.intscp2 = p2;
    pot.intscp3 = p3;
    pot.rad = (const double *)b_rad.buf;
    pot.rho = (const double *)b_rho.buf;
    pot.dr_drho = (const double *)b_dr.buf;
    pot.a1dr = (const double *)b_a1.buf;
    pot.a2dr = (const double *)b_a2.buf;
    pot.a3dr = (const double *)b_a3.buf;

    fac2_integrate_sincos(&pot, &sc, j, x_ptr, y_ptr, sc.phase, sc.dphase, i0, r_out, t);

    PyObject *out = PyBytes_FromStringAndSize((const char *)r_out, (Py_ssize_t)((size_t)maxrp * sizeof(double)));
    free(d_pool); free(i_pool); free(r_out);
    PyBuffer_Release(&b_rad); PyBuffer_Release(&b_rho); PyBuffer_Release(&b_dr);
    PyBuffer_Release(&b_a1); PyBuffer_Release(&b_a2); PyBuffer_Release(&b_a3);
    PyBuffer_Release(&b_x); PyBuffer_Release(&b_y); PyBuffer_Release(&b_ph); PyBuffer_Release(&b_dph);
    return out;
}

static PyObject *py_solve_coulomb_dirac_test(PyObject *self, PyObject *args) {
    double z_nuc = 1.0, e_au = 1.0, qr = 0.0, ar = 0.0, br = 0.0;
    int kappa = -1, flag = -1;
    Py_buffer b_rad, b_rho, b_dr, b_dr2, b_vtr, b_vt, b_dvt, b_dvt2;
    if (!PyArg_ParseTuple(
            args, "didy*y*y*y*y*y*y*y*dddi",
            &z_nuc, &kappa, &e_au,
            &b_rad, &b_rho, &b_dr, &b_dr2, &b_vtr, &b_vt, &b_dvt, &b_dvt2,
            &qr, &ar, &br, &flag
        )) {
        return NULL;
    }
    int maxrp = (int)(b_rad.len / (Py_ssize_t)sizeof(double));
    int slot_len = maxrp + 8;

    double *d_pool = (double *)calloc((size_t)FAC2_DIRAC_NSLOTS_D * (size_t)slot_len, sizeof(double));
    double *z_arr = (double *)malloc((size_t)maxrp * sizeof(double));
    double *zps_arr = (double *)calloc((size_t)maxrp, sizeof(double));
    double *p_out = (double *)calloc((size_t)maxrp, sizeof(double));
    double *q_out = (double *)calloc((size_t)maxrp, sizeof(double));
    if (!d_pool || !z_arr || !zps_arr || !p_out || !q_out) {
        free(d_pool); free(z_arr); free(zps_arr); free(p_out); free(q_out);
        PyBuffer_Release(&b_rad); PyBuffer_Release(&b_rho); PyBuffer_Release(&b_dr);
        PyBuffer_Release(&b_dr2); PyBuffer_Release(&b_vtr); PyBuffer_Release(&b_vt);
        PyBuffer_Release(&b_dvt); PyBuffer_Release(&b_dvt2);
        return PyErr_NoMemory();
    }
    for (int i = 0; i < maxrp; i++) z_arr[i] = z_nuc;

    Fac2PotView pot;
    memset(&pot, 0, sizeof(pot));
    pot.maxrp = maxrp;
    pot.flag = flag;
    pot.pse = 0;
    pot.mps = 0;
    pot.ips = 0;
    pot.veff_corr = 1;
    pot.qr = qr;
    pot.ar = ar;
    pot.br = br;
    pot.tps = 0.0;
    pot.bps = 0.0;
    pot.mbps = -1.0e31;
    pot.residual_z = z_nuc;
    pot.atom_z1 = 0.0;
    pot.atom_atomic_number = z_nuc;
    pot.atom_rms0 = 1.0e-5;
    pot.emin_amp = 0.05;
    pot.wave_zero = 1.0e-10;
    pot.rad = (const double *)b_rad.buf;
    pot.rho = (const double *)b_rho.buf;
    pot.dr_drho = (const double *)b_dr.buf;
    pot.dr_drho2 = (const double *)b_dr2.buf;
    pot.vtr = (const double *)b_vtr.buf;
    pot.Z = z_arr;
    pot.ZPS = zps_arr;
    pot.VT = (const double *)b_vt.buf;
    pot.dVT = (const double *)b_dvt.buf;
    pot.dVT2 = (const double *)b_dvt2.buf;

    Fac2DiracScratch sc = fac2_make_dirac_scratch(d_pool, slot_len, 1, 0);
    int ilast = 0, kv = 0;
    double qr_norm = 1.0;
    fac2_solve_continuum_dirac(&pot, &sc, kappa, e_au, p_out, q_out, &ilast, &kv, &qr_norm);

    PyObject *bp = PyBytes_FromStringAndSize((const char *)p_out, (Py_ssize_t)((size_t)maxrp * sizeof(double)));
    PyObject *bq = PyBytes_FromStringAndSize((const char *)q_out, (Py_ssize_t)((size_t)maxrp * sizeof(double)));
    free(d_pool); free(z_arr); free(zps_arr); free(p_out); free(q_out);
    PyBuffer_Release(&b_rad); PyBuffer_Release(&b_rho); PyBuffer_Release(&b_dr);
    PyBuffer_Release(&b_dr2); PyBuffer_Release(&b_vtr); PyBuffer_Release(&b_vt);
    PyBuffer_Release(&b_dvt); PyBuffer_Release(&b_dvt2);
    if (!bp || !bq) {
        Py_XDECREF(bp); Py_XDECREF(bq);
        return NULL;
    }
    PyObject *ret = Py_BuildValue("(OOiid)", bp, bq, ilast, kv, qr_norm);
    Py_DECREF(bp); Py_DECREF(bq);
    return ret;
}

static PyObject *py_breit_c(PyObject *self, PyObject *args) {
    int n, m, k, ka0, ka1, ka2, ka3;
    if (!PyArg_ParseTuple(args, "iiiiiii", &n, &m, &k, &ka0, &ka1, &ka2, &ka3)) return NULL;
    return PyFloat_FromDouble(fac2_breit_c(n, m, k, ka0, ka1, ka2, ka3));
}

static PyObject *py_breit_nw_test(PyObject *self, PyObject *args) {
    Py_buffer b_rad, b_rho, b_dr, b_a1, b_a2, b_a3, b_vt;
    Py_buffer b_p0, b_q0, b_p1, b_q1, b_p2, b_q2, b_p3, b_q3;
    int ka0, ka1, ka2, ka3, il0, il1, il2, il3, n0, n1, n2, n3, k;
    double e0, e1, e2, e3;
    if (!PyArg_ParseTuple(
            args, "y*y*y*y*y*y*y*y*y*y*y*y*y*y*y*iiiiiiiiiiiiidddd",
            &b_rad, &b_rho, &b_dr, &b_a1, &b_a2, &b_a3, &b_vt,
            &b_p0, &b_q0, &b_p1, &b_q1, &b_p2, &b_q2, &b_p3, &b_q3,
            &ka0, &ka1, &ka2, &ka3, &il0, &il1, &il2, &il3, &n0, &n1, &n2, &n3, &k,
            &e0, &e1, &e2, &e3
        )) {
        return NULL;
    }
    int maxrp = (int)(b_rad.len / (Py_ssize_t)sizeof(double));
    int slot_len = maxrp + 8;

    double *d_pool = (double *)calloc((size_t)FAC2_INT_NSLOTS_D * (size_t)slot_len, sizeof(double));
    int32_t *i_pool = (int32_t *)calloc((size_t)FAC2_INT_NSLOTS_I * (size_t)slot_len, sizeof(int32_t));
    if (!d_pool || !i_pool) {
        free(d_pool); free(i_pool);
        PyBuffer_Release(&b_rad); PyBuffer_Release(&b_rho); PyBuffer_Release(&b_dr);
        PyBuffer_Release(&b_a1); PyBuffer_Release(&b_a2); PyBuffer_Release(&b_a3); PyBuffer_Release(&b_vt);
        PyBuffer_Release(&b_p0); PyBuffer_Release(&b_q0); PyBuffer_Release(&b_p1); PyBuffer_Release(&b_q1);
        PyBuffer_Release(&b_p2); PyBuffer_Release(&b_q2); PyBuffer_Release(&b_p3); PyBuffer_Release(&b_q3);
        return PyErr_NoMemory();
    }

    Fac2PotView pot;
    memset(&pot, 0, sizeof(pot));
    pot.maxrp = maxrp;
    pot.intscm = 0;
    pot.intscp1 = 0.025;
    pot.intscp2 = 0.5;
    pot.intscp3 = 0.025;
    pot.rad = (const double *)b_rad.buf;
    pot.rho = (const double *)b_rho.buf;
    pot.dr_drho = (const double *)b_dr.buf;
    pot.a1dr = (const double *)b_a1.buf;
    pot.a2dr = (const double *)b_a2.buf;
    pot.a3dr = (const double *)b_a3.buf;
    pot.VT = (const double *)b_vt.buf;

    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, 1, 0);
    Fac2OrbView o0 = { n0, ka0, 0, il0, e0, 1.0, (const double *)b_p0.buf, (const double *)b_q0.buf };
    Fac2OrbView o1 = { n1, ka1, 0, il1, e1, 1.0, (const double *)b_p1.buf, (const double *)b_q1.buf };
    Fac2OrbView o2 = { n2, ka2, 0, il2, e2, 1.0, (const double *)b_p2.buf, (const double *)b_q2.buf };
    Fac2OrbView o3 = { n3, ka3, 0, il3, e3, 1.0, (const double *)b_p3.buf, (const double *)b_q3.buf };
    int kl0 = fac2_get_l_from_kappa(ka0);
    int kl1 = fac2_get_l_from_kappa(ka1);
    int kl2 = fac2_get_l_from_kappa(ka2);
    int kl3 = fac2_get_l_from_kappa(ka3);

    double val = fac2_breit_nw(&pot, &sc, &o0, &o1, &o2, &o3, k, kl0, kl1, kl2, kl3, maxrp);

    free(d_pool); free(i_pool);
    PyBuffer_Release(&b_rad); PyBuffer_Release(&b_rho); PyBuffer_Release(&b_dr);
    PyBuffer_Release(&b_a1); PyBuffer_Release(&b_a2); PyBuffer_Release(&b_a3); PyBuffer_Release(&b_vt);
    PyBuffer_Release(&b_p0); PyBuffer_Release(&b_q0); PyBuffer_Release(&b_p1); PyBuffer_Release(&b_q1);
    PyBuffer_Release(&b_p2); PyBuffer_Release(&b_q2); PyBuffer_Release(&b_p3); PyBuffer_Release(&b_q3);
    return PyFloat_FromDouble(val);
}

static PyObject *py_breit_nw_cached_test(PyObject *self, PyObject *args) {
    Py_buffer b_rad, b_rho, b_dr, b_a1, b_a2, b_a3, b_vt;
    Py_buffer b_p0, b_q0, b_p1, b_q1, b_p2, b_q2, b_p3, b_q3;
    int ka0, ka1, ka2, ka3, il0, il1, il2, il3, n0, n1, n2, n3, k;
    double e0, e1, e2, e3;
    if (!PyArg_ParseTuple(
            args, "y*y*y*y*y*y*y*y*y*y*y*y*y*y*y*iiiiiiiiiiiiidddd",
            &b_rad, &b_rho, &b_dr, &b_a1, &b_a2, &b_a3, &b_vt,
            &b_p0, &b_q0, &b_p1, &b_q1, &b_p2, &b_q2, &b_p3, &b_q3,
            &ka0, &ka1, &ka2, &ka3, &il0, &il1, &il2, &il3, &n0, &n1, &n2, &n3, &k,
            &e0, &e1, &e2, &e3
        )) {
        return NULL;
    }
    int maxrp = (int)(b_rad.len / (Py_ssize_t)sizeof(double));
    int slot_len = maxrp + 8;

    double *d_pool = (double *)calloc((size_t)FAC2_INT_NSLOTS_D * (size_t)slot_len, sizeof(double));
    int32_t *i_pool = (int32_t *)calloc((size_t)FAC2_INT_NSLOTS_I * (size_t)slot_len, sizeof(int32_t));
    int n_m = k + 2;
    double *syk_buf = (double *)calloc(4 * (size_t)n_m * (size_t)maxrp, sizeof(double));
    if (!d_pool || !i_pool || !syk_buf) {
        free(d_pool); free(i_pool); free(syk_buf);
        PyBuffer_Release(&b_rad); PyBuffer_Release(&b_rho); PyBuffer_Release(&b_dr);
        PyBuffer_Release(&b_a1); PyBuffer_Release(&b_a2); PyBuffer_Release(&b_a3); PyBuffer_Release(&b_vt);
        PyBuffer_Release(&b_p0); PyBuffer_Release(&b_q0); PyBuffer_Release(&b_p1); PyBuffer_Release(&b_q1);
        PyBuffer_Release(&b_p2); PyBuffer_Release(&b_q2); PyBuffer_Release(&b_p3); PyBuffer_Release(&b_q3);
        return PyErr_NoMemory();
    }

    Fac2PotView pot;
    memset(&pot, 0, sizeof(pot));
    pot.maxrp = maxrp;
    pot.intscm = 0;
    pot.intscp1 = 0.025;
    pot.intscp2 = 0.5;
    pot.intscp3 = 0.025;
    pot.rad = (const double *)b_rad.buf;
    pot.rho = (const double *)b_rho.buf;
    pot.dr_drho = (const double *)b_dr.buf;
    pot.a1dr = (const double *)b_a1.buf;
    pot.a2dr = (const double *)b_a2.buf;
    pot.a3dr = (const double *)b_a3.buf;
    pot.VT = (const double *)b_vt.buf;

    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, 1, 0);
    Fac2OrbView o0 = { n0, ka0, 0, il0, e0, 1.0, (const double *)b_p0.buf, (const double *)b_q0.buf };
    Fac2OrbView o1 = { n1, ka1, 0, il1, e1, 1.0, (const double *)b_p1.buf, (const double *)b_q1.buf };
    Fac2OrbView o2 = { n2, ka2, 0, il2, e2, 1.0, (const double *)b_p2.buf, (const double *)b_q2.buf };
    Fac2OrbView o3 = { n3, ka3, 0, il3, e3, 1.0, (const double *)b_p3.buf, (const double *)b_q3.buf };
    int kl0 = fac2_get_l_from_kappa(ka0);
    int kl1 = fac2_get_l_from_kappa(ka1);
    int kl2 = fac2_get_l_from_kappa(ka2);
    int kl3 = fac2_get_l_from_kappa(ka3);

    const double *p02[16] = {NULL}, *p20[16] = {NULL}, *p13[16] = {NULL}, *p31[16] = {NULL};
    for (int m = 0; m < n_m && m < 16; m++) {
        if (FAC2_ISODD((kl0 + kl2) / 2 + m)) {
            double *b0 = syk_buf + (size_t)(0 * n_m + m) * (size_t)maxrp;
            double *b1 = syk_buf + (size_t)(1 * n_m + m) * (size_t)maxrp;
            fac2_breit_syk_to_buf(&pot, &sc, &o0, &o2, m, maxrp, b0);
            fac2_breit_syk_to_buf(&pot, &sc, &o2, &o0, m, maxrp, b1);
            p02[m] = b0;
            p20[m] = b1;
        }
        if (FAC2_ISODD((kl1 + kl3) / 2 + m)) {
            double *b2 = syk_buf + (size_t)(2 * n_m + m) * (size_t)maxrp;
            double *b3 = syk_buf + (size_t)(3 * n_m + m) * (size_t)maxrp;
            fac2_breit_syk_to_buf(&pot, &sc, &o1, &o3, m, maxrp, b2);
            fac2_breit_syk_to_buf(&pot, &sc, &o3, &o1, m, maxrp, b3);
            p13[m] = b2;
            p31[m] = b3;
        }
    }

    double val = fac2_breit_nw_cached(
        &pot, &sc, &o0, &o1, &o2, &o3, k, kl0, kl1, kl2, kl3, maxrp,
        p02, p20, p13, p31, n_m
    );

    free(d_pool); free(i_pool); free(syk_buf);
    PyBuffer_Release(&b_rad); PyBuffer_Release(&b_rho); PyBuffer_Release(&b_dr);
    PyBuffer_Release(&b_a1); PyBuffer_Release(&b_a2); PyBuffer_Release(&b_a3); PyBuffer_Release(&b_vt);
    PyBuffer_Release(&b_p0); PyBuffer_Release(&b_q0); PyBuffer_Release(&b_p1); PyBuffer_Release(&b_q1);
    PyBuffer_Release(&b_p2); PyBuffer_Release(&b_q2); PyBuffer_Release(&b_p3); PyBuffer_Release(&b_q3);
    return PyFloat_FromDouble(val);
}

static PyObject *py_integrate_cc_split_test(PyObject *self, PyObject *args) {
    Py_buffer b_rad, b_rho, b_dr, b_a1, b_a2, b_a3, b_vt;
    Py_buffer b_f, b_ukk, b_p1, b_q1, b_p2, b_q2;
    int ka1, ka2, il1, il2, type, icut;
    double e1, e2, c_tail;
    if (!PyArg_ParseTuple(
            args, "y*y*y*y*y*y*y*y*y*y*y*y*y*iiiidddii",
            &b_rad, &b_rho, &b_dr, &b_a1, &b_a2, &b_a3, &b_vt,
            &b_f, &b_ukk, &b_p1, &b_q1, &b_p2, &b_q2,
            &ka1, &ka2, &il1, &il2, &e1, &e2, &c_tail, &type, &icut
        )) {
        return NULL;
    }
    int maxrp = (int)(b_rad.len / (Py_ssize_t)sizeof(double));
    int slot_len = maxrp + 8;

    double *d_pool = (double *)calloc((size_t)FAC2_INT_NSLOTS_D * (size_t)slot_len, sizeof(double));
    int32_t *i_pool = (int32_t *)calloc((size_t)FAC2_INT_NSLOTS_I * (size_t)slot_len, sizeof(int32_t));
    if (!d_pool || !i_pool) {
        free(d_pool); free(i_pool);
        PyBuffer_Release(&b_rad); PyBuffer_Release(&b_rho); PyBuffer_Release(&b_dr);
        PyBuffer_Release(&b_a1); PyBuffer_Release(&b_a2); PyBuffer_Release(&b_a3); PyBuffer_Release(&b_vt);
        PyBuffer_Release(&b_f); PyBuffer_Release(&b_ukk);
        PyBuffer_Release(&b_p1); PyBuffer_Release(&b_q1); PyBuffer_Release(&b_p2); PyBuffer_Release(&b_q2);
        return PyErr_NoMemory();
    }

    Fac2PotView pot;
    memset(&pot, 0, sizeof(pot));
    pot.maxrp = maxrp;
    pot.intscm = 0;
    pot.intscp1 = 0.025;
    pot.intscp2 = 0.5;
    pot.intscp3 = 0.025;
    pot.rad = (const double *)b_rad.buf;
    pot.rho = (const double *)b_rho.buf;
    pot.dr_drho = (const double *)b_dr.buf;
    pot.a1dr = (const double *)b_a1.buf;
    pot.a2dr = (const double *)b_a2.buf;
    pot.a3dr = (const double *)b_a3.buf;
    pot.VT = (const double *)b_vt.buf;

    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, 1, 0);
    Fac2OrbView o1 = { 0, ka1, 0, il1, e1, 1.0, (const double *)b_p1.buf, (const double *)b_q1.buf };
    Fac2OrbView o2 = { 0, ka2, 0, il2, e2, 1.0, (const double *)b_p2.buf, (const double *)b_q2.buf };

    double ref_val = 0.0;
    fac2_integrate(&pot, &sc, (const double *)b_f.buf, 1, &o1, &o2, type, NULL, &ref_val, 0, maxrp);
    double v_in = fac2_integrate_cc_inner(&pot, &sc, (const double *)b_f.buf, 1, &o1, &o2, type, icut);
    double v_out = fac2_integrate_cc_outer(&pot, &sc, (const double *)b_ukk.buf, &o1, &o2, type, icut);
    double split_val = v_in + c_tail * v_out;

    free(d_pool); free(i_pool);
    PyBuffer_Release(&b_rad); PyBuffer_Release(&b_rho); PyBuffer_Release(&b_dr);
    PyBuffer_Release(&b_a1); PyBuffer_Release(&b_a2); PyBuffer_Release(&b_a3); PyBuffer_Release(&b_vt);
    PyBuffer_Release(&b_f); PyBuffer_Release(&b_ukk);
    PyBuffer_Release(&b_p1); PyBuffer_Release(&b_q1); PyBuffer_Release(&b_p2); PyBuffer_Release(&b_q2);
    return Py_BuildValue("(dddd)", ref_val, split_val, v_in, v_out);
}

static PyObject *py_ce_qk_born_fast_test(PyObject *self, PyObject *args) {
    int j0, m0, j1, m1, j2, m2, j3, m3, k, mb, bnk;
    double bte, bms, te, e1;
    Py_buffer b_g1, b_x1, b_g2, b_x2, b_bk, b_blogk, b_bfk;
    if (!PyArg_ParseTuple(
            args, "iiiiiiiiiy*y*y*y*iddiy*y*y*dd",
            &j0, &m0, &j1, &m1, &j2, &m2, &j3, &m3, &k,
            &b_g1, &b_x1, &b_g2, &b_x2,
            &bnk, &bte, &bms, &mb,
            &b_bk, &b_blogk, &b_bfk,
            &te, &e1
        )) {
        return NULL;
    }
    ensure_ln_fact();
    Fac2BornFormView bf;
    memset(&bf, 0, sizeof(bf));
    bf.bnk = bnk;
    bf.bte = bte;
    bf.bms = bms;
    bf.nk = (int)(b_bk.len / (Py_ssize_t)sizeof(double));
    bf.k = (bf.nk > 0) ? (const double *)b_bk.buf : NULL;
    bf.logk = (bf.nk > 0) ? (const double *)b_blogk.buf : NULL;
    bf.fk = (bf.nk > 0) ? (const double *)b_bfk.buf : NULL;

    double sp1[FAC2_GOS_SPLINE_STRIDE];
    double sp2[FAC2_GOS_SPLINE_STRIDE];
    fac2_precompute_gos_spline((const double *)b_x1.buf, (const double *)b_g1.buf, sp1);
    fac2_precompute_gos_spline((const double *)b_x2.buf, (const double *)b_g2.buf, sp2);

    double qk_ref = 0.0, qk_fast = 0.0;
    int ty_ref = fac2_ce_radial_qk_born(
        j0, m0, j1, m1, j2, m2, j3, m3, k,
        (const double *)b_g1.buf, (const double *)b_x1.buf,
        (const double *)b_g2.buf, (const double *)b_x2.buf,
        &bf, g_ln_fact, te, e1, mb, &qk_ref
    );
    int ty_fast = fac2_ce_radial_qk_born_fast(
        j0, m0, j1, m1, j2, m2, j3, m3, k,
        (const double *)b_x1.buf, sp1,
        (const double *)b_x2.buf, sp2,
        &bf, g_ln_fact, te, e1, mb, &qk_fast
    );

    PyBuffer_Release(&b_g1); PyBuffer_Release(&b_x1);
    PyBuffer_Release(&b_g2); PyBuffer_Release(&b_x2);
    PyBuffer_Release(&b_bk); PyBuffer_Release(&b_blogk); PyBuffer_Release(&b_bfk);
    return Py_BuildValue("(iidd)", ty_ref, ty_fast, qk_ref, qk_fast);
}

static PyObject *py_besljn(PyObject *self, PyObject *args) {
    int jy = 1, n = 0;
    double x = 0.0;
    if (!PyArg_ParseTuple(args, "iid", &jy, &n, &x)) return NULL;
    return PyFloat_FromDouble(fac2_besljn(jy, n, x));
}

static PyObject *py_integrate_fast_scalar_test(PyObject *self, PyObject *args) {
    Py_buffer b_rad, b_rho, b_dr, b_a1, b_a2, b_a3, b_vt, b_f;
    Py_buffer b_p1, b_q1, b_p2, b_q2;
    int n1, kap1, il1, n2, kap2, il2, t;
    double e1, e2;
    if (!PyArg_ParseTuple(
            args, "y*y*y*y*y*y*y*y*iiidy*y*iiidy*y*i",
            &b_rad, &b_rho, &b_dr, &b_a1, &b_a2, &b_a3, &b_vt, &b_f,
            &n1, &kap1, &il1, &e1, &b_p1, &b_q1,
            &n2, &kap2, &il2, &e2, &b_p2, &b_q2,
            &t
        )) {
        return NULL;
    }
    int maxrp = (int)(b_rad.len / (Py_ssize_t)sizeof(double));
    int slot_len = maxrp + 8;
    double *d_pool = (double *)calloc((size_t)FAC2_INT_NSLOTS_D * (size_t)slot_len, sizeof(double));
    int32_t *i_pool = (int32_t *)calloc((size_t)FAC2_INT_NSLOTS_I * (size_t)slot_len, sizeof(int32_t));
    if (!d_pool || !i_pool) {
        free(d_pool); free(i_pool);
        PyBuffer_Release(&b_rad); PyBuffer_Release(&b_rho); PyBuffer_Release(&b_dr);
        PyBuffer_Release(&b_a1); PyBuffer_Release(&b_a2); PyBuffer_Release(&b_a3);
        PyBuffer_Release(&b_vt); PyBuffer_Release(&b_f);
        PyBuffer_Release(&b_p1); PyBuffer_Release(&b_q1);
        PyBuffer_Release(&b_p2); PyBuffer_Release(&b_q2);
        return PyErr_NoMemory();
    }

    Fac2PotView pot;
    memset(&pot, 0, sizeof(pot));
    pot.maxrp = maxrp;
    pot.intscp1 = 0.025; pot.intscp2 = 0.5; pot.intscp3 = 0.025;
    pot.rad = (const double *)b_rad.buf;
    pot.rho = (const double *)b_rho.buf;
    pot.dr_drho = (const double *)b_dr.buf;
    pot.a1dr = (const double *)b_a1.buf;
    pot.a2dr = (const double *)b_a2.buf;
    pot.a3dr = (const double *)b_a3.buf;
    pot.VT = (const double *)b_vt.buf;

    Fac2OrbView o1, o2;
    memset(&o1, 0, sizeof(o1));
    memset(&o2, 0, sizeof(o2));
    o1.n = n1; o1.kappa = kap1; o1.kv = 0; o1.ilast = il1; o1.energy = e1; o1.qr_norm = 1.0;
    o1.large = (const double *)b_p1.buf; o1.small = (const double *)b_q1.buf;
    o2.n = n2; o2.kappa = kap2; o2.kv = 0; o2.ilast = il2; o2.energy = e2; o2.qr_norm = 1.0;
    o2.large = (const double *)b_p2.buf; o2.small = (const double *)b_q2.buf;

    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, 1, 0);
    double ref_val = 0.0, fast_val = 0.0;
    fac2_integrate(&pot, &sc, (const double *)b_f.buf, 1, &o1, &o2, t, NULL, &ref_val, 0, maxrp);
    fac2_integrate_fast_scalar(&pot, &sc, (const double *)b_f.buf, 1, &o1, &o2, t, &fast_val, maxrp);

    free(d_pool); free(i_pool);
    PyBuffer_Release(&b_rad); PyBuffer_Release(&b_rho); PyBuffer_Release(&b_dr);
    PyBuffer_Release(&b_a1); PyBuffer_Release(&b_a2); PyBuffer_Release(&b_a3);
    PyBuffer_Release(&b_vt); PyBuffer_Release(&b_f);
    PyBuffer_Release(&b_p1); PyBuffer_Release(&b_q1);
    PyBuffer_Release(&b_p2); PyBuffer_Release(&b_q2);
    return Py_BuildValue("(dd)", ref_val, fast_val);
}

static PyObject *py_multipole_radial_fr_test(PyObject *self, PyObject *args) {
    Py_buffer b_rad, b_rho, b_dr, b_a1, b_a2, b_a3, b_vt, b_aw;
    Py_buffer b_p1, b_q1, b_p2, b_q2;
    int m, same_orb, gauge, is_uta_aw;
    int n1, kap1, il1, n2, kap2, il2;
    double e1, e2, aw_eval;
    if (!PyArg_ParseTuple(
            args, "y*y*y*y*y*y*y*iiiy*idiiidy*y*iiidy*y*",
            &b_rad, &b_rho, &b_dr, &b_a1, &b_a2, &b_a3, &b_vt,
            &m, &same_orb, &gauge, &b_aw, &is_uta_aw, &aw_eval,
            &n1, &kap1, &il1, &e1, &b_p1, &b_q1,
            &n2, &kap2, &il2, &e2, &b_p2, &b_q2
        )) {
        return NULL;
    }
    ensure_ln_fact();
    int maxrp = (int)(b_rad.len / (Py_ssize_t)sizeof(double));
    int n_aw = (int)(b_aw.len / (Py_ssize_t)sizeof(double));
    if (n_aw <= 0 || n_aw > 16) {
        PyBuffer_Release(&b_rad); PyBuffer_Release(&b_rho); PyBuffer_Release(&b_dr);
        PyBuffer_Release(&b_a1); PyBuffer_Release(&b_a2); PyBuffer_Release(&b_a3);
        PyBuffer_Release(&b_vt); PyBuffer_Release(&b_aw);
        PyBuffer_Release(&b_p1); PyBuffer_Release(&b_q1);
        PyBuffer_Release(&b_p2); PyBuffer_Release(&b_q2);
        PyErr_SetString(PyExc_ValueError, "n_aw must be in 1..16");
        return NULL;
    }
    int slot_len = maxrp + 8;
    double *d_pool = (double *)calloc((size_t)FAC2_INT_NSLOTS_D * (size_t)slot_len, sizeof(double));
    int32_t *i_pool = (int32_t *)calloc((size_t)FAC2_INT_NSLOTS_I * (size_t)slot_len, sizeof(int32_t));
    if (!d_pool || !i_pool) {
        free(d_pool); free(i_pool);
        PyBuffer_Release(&b_rad); PyBuffer_Release(&b_rho); PyBuffer_Release(&b_dr);
        PyBuffer_Release(&b_a1); PyBuffer_Release(&b_a2); PyBuffer_Release(&b_a3);
        PyBuffer_Release(&b_vt); PyBuffer_Release(&b_aw);
        PyBuffer_Release(&b_p1); PyBuffer_Release(&b_q1);
        PyBuffer_Release(&b_p2); PyBuffer_Release(&b_q2);
        return PyErr_NoMemory();
    }

    Fac2PotView pot;
    memset(&pot, 0, sizeof(pot));
    pot.maxrp = maxrp;
    pot.intscp1 = 0.025; pot.intscp2 = 0.5; pot.intscp3 = 0.025;
    pot.rad = (const double *)b_rad.buf;
    pot.rho = (const double *)b_rho.buf;
    pot.dr_drho = (const double *)b_dr.buf;
    pot.a1dr = (const double *)b_a1.buf;
    pot.a2dr = (const double *)b_a2.buf;
    pot.a3dr = (const double *)b_a3.buf;
    pot.VT = (const double *)b_vt.buf;

    Fac2OrbView o1, o2;
    memset(&o1, 0, sizeof(o1));
    memset(&o2, 0, sizeof(o2));
    o1.n = n1; o1.kappa = kap1; o1.kv = 0; o1.ilast = il1; o1.energy = e1; o1.qr_norm = 1.0;
    o1.large = (const double *)b_p1.buf; o1.small = (const double *)b_q1.buf;
    o2.n = n2; o2.kappa = kap2; o2.kv = 0; o2.ilast = il2; o2.energy = e2; o2.qr_norm = 1.0;
    o2.large = (const double *)b_p2.buf; o2.small = (const double *)b_q2.buf;

    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, 1, 0);
    double pt[16] = {0.0};
    fac2_multipole_radial_fr_grid(
        &pot, &sc, m, same_orb, &o1, &o2, gauge,
        n_aw, (const double *)b_aw.buf, is_uta_aw, g_ln_fact, pt
    );
    double val = fac2_multipole_radial_fr_eval(
        aw_eval, m, &o1, &o2, gauge, n_aw, (const double *)b_aw.buf, pt
    );

    free(d_pool); free(i_pool);
    PyBuffer_Release(&b_rad); PyBuffer_Release(&b_rho); PyBuffer_Release(&b_dr);
    PyBuffer_Release(&b_a1); PyBuffer_Release(&b_a2); PyBuffer_Release(&b_a3);
    PyBuffer_Release(&b_vt); PyBuffer_Release(&b_aw);
    PyBuffer_Release(&b_p1); PyBuffer_Release(&b_q1);
    PyBuffer_Release(&b_p2); PyBuffer_Release(&b_q2);
    return PyFloat_FromDouble(val);
}

static PyMethodDef HostTestMethods[] = {
    {"w6j", py_w6j, METH_VARARGS, "Wigner 6j symbol."},
    {"reduced_cl", py_reduced_cl, METH_VARARGS, "Reduced spherical harmonic C^k matrix element."},
    {"uvip3p", py_uvip3p, METH_VARARGS, "Akima UVIP3P(np=3) with SCALEXY."},
    {"uvip3c", py_uvip3c, METH_VARARGS, "Akima UVIP3C(np=3) cubic coefficients."},
    {"integrate_sincos_test", py_integrate_sincos_test, METH_VARARGS, "Test IntegrateSinCos on synthetic grid."},
    {"solve_coulomb_dirac_test", py_solve_coulomb_dirac_test, METH_VARARGS, "Test continuum Dirac solver on pure Coulomb potential."},
    {"breit_c", py_breit_c, METH_VARARGS, "BreitC angular coupling coefficient."},
    {"breit_nw_test", py_breit_nw_test, METH_VARARGS, "Test zero-frequency BreitNW integral on synthetic grid."},
    {"breit_nw_cached_test", py_breit_nw_cached_test, METH_VARARGS, "Test cached BreitNW integral."},
    {"integrate_cc_split_test", py_integrate_cc_split_test, METH_VARARGS, "Test inner+outer split continuum-continuum direct integral."},
    {"ce_qk_born_fast_test", py_ce_qk_born_fast_test, METH_VARARGS, "Test zero-stack precomputed-spline CERadialQkBorn."},
    {"besljn", py_besljn, METH_VARARGS, "Spherical Bessel/Neumann BESLJN(jy, n, x)."},
    {"integrate_fast_scalar_test", py_integrate_fast_scalar_test, METH_VARARGS, "Test zero-scratch streaming Simpson vs fac2_integrate."},
    {"multipole_radial_fr_test", py_multipole_radial_fr_test, METH_VARARGS, "Test relativistic Bessel MultipoleRadialFR."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef hosttestmodule = {
    PyModuleDef_HEAD_INIT,
    "_radial_host_test",
    "Host-side unit tests for fac2/_radial_math.h.",
    -1,
    HostTestMethods
};

PyMODINIT_FUNC PyInit__radial_host_test(void) {
    return PyModule_Create(&hosttestmodule);
}
