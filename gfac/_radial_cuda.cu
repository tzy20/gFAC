/*
 * fac2/_radial_cuda.cu — Standalone IEEE-754 float64 CUDA kernels for FAC radial
 * continuum Dirac solving, distorted-wave Slater integrals, CERadialPk, CERadialQkTable,
 * and AIRadialPk.
 *
 * Compiled with:
 *   nvcc -O3 -arch=sm_70 -Xcompiler -fPIC -shared -I<py_inc> -I<fac2_dir> \
 *        _radial_cuda.cu -o _radial_cuda<ext_suffix>
 * (NEVER pass --use_fast_math: strict IEEE-754 float64 precision is required.)
 *
 * All GPU arrays are passed as uint64_t device pointers from PyTorch CUDA tensors
 * (zero torch C++ ABI dependency, 100% compatible with any PyTorch + CUDA 12.x build).
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include "_radial_math.h"

/* Helper to unpack Fac2PotView from (pot_ints[11], pot_doubles[15], pot_ptrs[13]) */
static int parse_pot_view(
    PyObject *ints_obj, PyObject *dbls_obj, PyObject *ptrs_obj, Fac2PotView *pot
) {
    if (!PyTuple_Check(ints_obj) || PyTuple_GET_SIZE(ints_obj) != 11) {
        PyErr_SetString(PyExc_ValueError, "pot_ints must be a 11-tuple of ints");
        return -1;
    }
    if (!PyTuple_Check(dbls_obj) || PyTuple_GET_SIZE(dbls_obj) != 15) {
        PyErr_SetString(PyExc_ValueError, "pot_doubles must be a 15-tuple of floats");
        return -1;
    }
    if (!PyTuple_Check(ptrs_obj) || PyTuple_GET_SIZE(ptrs_obj) != 13) {
        PyErr_SetString(PyExc_ValueError, "pot_ptrs must be a 13-tuple of uint64 device pointers");
        return -1;
    }
    memset(pot, 0, sizeof(*pot));
    pot->maxrp     = (int)PyLong_AsLong(PyTuple_GET_ITEM(ints_obj, 0));
    pot->flag      = (int)PyLong_AsLong(PyTuple_GET_ITEM(ints_obj, 1));
    pot->pse       = (int)PyLong_AsLong(PyTuple_GET_ITEM(ints_obj, 2));
    pot->mps       = (int)PyLong_AsLong(PyTuple_GET_ITEM(ints_obj, 3));
    pot->ips       = (int)PyLong_AsLong(PyTuple_GET_ITEM(ints_obj, 4));
    pot->ib        = (int)PyLong_AsLong(PyTuple_GET_ITEM(ints_obj, 5));
    pot->nb_pot    = (int)PyLong_AsLong(PyTuple_GET_ITEM(ints_obj, 6));
    pot->r_core    = (int)PyLong_AsLong(PyTuple_GET_ITEM(ints_obj, 7));
    pot->veff_corr = (int)PyLong_AsLong(PyTuple_GET_ITEM(ints_obj, 8));
    pot->zorb      = (int)PyLong_AsLong(PyTuple_GET_ITEM(ints_obj, 9));
    pot->intscm    = (int)PyLong_AsLong(PyTuple_GET_ITEM(ints_obj, 10));

    pot->qr                 = PyFloat_AsDouble(PyTuple_GET_ITEM(dbls_obj, 0));
    pot->ar                 = PyFloat_AsDouble(PyTuple_GET_ITEM(dbls_obj, 1));
    pot->br                 = PyFloat_AsDouble(PyTuple_GET_ITEM(dbls_obj, 2));
    pot->tps                = PyFloat_AsDouble(PyTuple_GET_ITEM(dbls_obj, 3));
    pot->bps                = PyFloat_AsDouble(PyTuple_GET_ITEM(dbls_obj, 4));
    pot->mbps               = PyFloat_AsDouble(PyTuple_GET_ITEM(dbls_obj, 5));
    pot->residual_z         = PyFloat_AsDouble(PyTuple_GET_ITEM(dbls_obj, 6));
    pot->atom_z1            = PyFloat_AsDouble(PyTuple_GET_ITEM(dbls_obj, 7));
    pot->atom_atomic_number = PyFloat_AsDouble(PyTuple_GET_ITEM(dbls_obj, 8));
    pot->atom_rms0          = PyFloat_AsDouble(PyTuple_GET_ITEM(dbls_obj, 9));
    pot->emin_amp           = PyFloat_AsDouble(PyTuple_GET_ITEM(dbls_obj, 10));
    pot->wave_zero          = PyFloat_AsDouble(PyTuple_GET_ITEM(dbls_obj, 11));
    pot->intscp1            = PyFloat_AsDouble(PyTuple_GET_ITEM(dbls_obj, 12));
    pot->intscp2            = PyFloat_AsDouble(PyTuple_GET_ITEM(dbls_obj, 13));
    pot->intscp3            = PyFloat_AsDouble(PyTuple_GET_ITEM(dbls_obj, 14));

    pot->rad      = (const double *)(uintptr_t)PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(ptrs_obj, 0));
    pot->rho      = (const double *)(uintptr_t)PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(ptrs_obj, 1));
    pot->dr_drho  = (const double *)(uintptr_t)PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(ptrs_obj, 2));
    pot->dr_drho2 = (const double *)(uintptr_t)PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(ptrs_obj, 3));
    pot->vtr      = (const double *)(uintptr_t)PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(ptrs_obj, 4));
    pot->Z        = (const double *)(uintptr_t)PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(ptrs_obj, 5));
    pot->ZPS      = (const double *)(uintptr_t)PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(ptrs_obj, 6));
    pot->a1dr     = (const double *)(uintptr_t)PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(ptrs_obj, 7));
    pot->a2dr     = (const double *)(uintptr_t)PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(ptrs_obj, 8));
    pot->a3dr     = (const double *)(uintptr_t)PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(ptrs_obj, 9));
    pot->VT       = (const double *)(uintptr_t)PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(ptrs_obj, 10));
    pot->dVT      = (const double *)(uintptr_t)PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(ptrs_obj, 11));
    pot->dVT2     = (const double *)(uintptr_t)PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(ptrs_obj, 12));

    if (PyErr_Occurred()) return -1;
    return 0;
}

static int check_cuda_launch(const char *tag) {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        PyErr_Format(PyExc_RuntimeError, "CUDA launch error in %s: %s", tag, cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

/* ============================================================================
 * Kernel 1: solve_continua_cuda
 * ============================================================================ */
__global__ void kernel_solve_continua(
    Fac2PotView pot,
    int n_c,
    const int32_t * __restrict__ c_kappa,
    const double * __restrict__ c_energy,
    double * __restrict__ c_large,
    double * __restrict__ c_small,
    int32_t * __restrict__ c_ilast,
    int32_t * __restrict__ c_kv,
    double * __restrict__ c_qr_norm,
    double * __restrict__ dirac_pool,
    int slot_len,
    int n_workers
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n_workers) return;
    Fac2DiracScratch sc = fac2_make_dirac_scratch(dirac_pool, slot_len, (size_t)n_workers, (size_t)tid);
    int maxrp = pot.maxrp;
    for (int idx = tid; idx < n_c; idx += n_workers) {
        int ilast = 0, kv = 0;
        double qr_norm = 1.0;
        fac2_solve_continuum_dirac(
            &pot, &sc,
            (int)c_kappa[idx], c_energy[idx],
            c_large + (size_t)idx * (size_t)maxrp,
            c_small + (size_t)idx * (size_t)maxrp,
            &ilast, &kv, &qr_norm
        );
        c_ilast[idx] = (int32_t)ilast;
        c_kv[idx] = (int32_t)kv;
        c_qr_norm[idx] = qr_norm;
    }
}

static PyObject *py_solve_continua_cuda(PyObject *self, PyObject *args) {
    PyObject *o_ints = NULL, *o_dbls = NULL, *o_ptrs = NULL;
    int n_c = 0, slot_len = 0, n_workers = 0;
    unsigned long long p_kap, p_ene, p_lrg, p_sml, p_il, p_kv, p_qr, p_pool;
    if (!PyArg_ParseTuple(
            args, "OOOiKKKKKKKKii",
            &o_ints, &o_dbls, &o_ptrs, &n_c,
            &p_kap, &p_ene, &p_lrg, &p_sml, &p_il, &p_kv, &p_qr, &p_pool,
            &slot_len, &n_workers
        )) {
        return NULL;
    }
    if (n_c <= 0) Py_RETURN_NONE;
    Fac2PotView pot;
    if (parse_pot_view(o_ints, o_dbls, o_ptrs, &pot) < 0) return NULL;
    if (n_workers <= 0) n_workers = (n_c < 2048) ? n_c : 2048;
    int block = (n_workers <= 2560) ? 32 : 64;
    int grid = (n_workers + block - 1) / block;
    kernel_solve_continua<<<grid, block>>>(
        pot, n_c,
        (const int32_t *)(uintptr_t)p_kap,
        (const double *)(uintptr_t)p_ene,
        (double *)(uintptr_t)p_lrg,
        (double *)(uintptr_t)p_sml,
        (int32_t *)(uintptr_t)p_il,
        (int32_t *)(uintptr_t)p_kv,
        (double *)(uintptr_t)p_qr,
        (double *)(uintptr_t)p_pool,
        slot_len, n_workers
    );
    if (check_cuda_launch("kernel_solve_continua") < 0) return NULL;
    Py_RETURN_NONE;
}

/* ============================================================================
 * Kernel 2: compute_direct_slater_cuda
 * ============================================================================ */
__global__ void kernel_direct_slater(
    Fac2PotView pot,
    int n_dir,
    const double * __restrict__ bb_vk,
    const double * __restrict__ bb_qr_prod,
    const int32_t * __restrict__ c_kappa,
    const double * __restrict__ c_energy,
    const int32_t * __restrict__ c_ilast,
    const int32_t * __restrict__ c_kv,
    const double * __restrict__ c_qr_norm,
    const double * __restrict__ c_large,
    const double * __restrict__ c_small,
    const int32_t * __restrict__ d_bb_slot,
    const int32_t * __restrict__ d_kf0_id,
    const int32_t * __restrict__ d_kf1_id,
    const int32_t * __restrict__ d_mode,
    double * __restrict__ D_tab,
    double * __restrict__ d_pool,
    int32_t * __restrict__ i_pool,
    int slot_len,
    int n_workers
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n_workers) return;
    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, (size_t)n_workers, (size_t)tid);
    int maxrp = pot.maxrp;

    for (int idx = tid; idx < n_dir; idx += n_workers) {
        int bbs = (int)d_bb_slot[idx];
        int f0  = (int)d_kf0_id[idx];
        int f1  = (int)d_kf1_id[idx];
        int mode = (int)d_mode[idx];
        int type = (mode == -1) ? 2 : 1;

        Fac2OrbView o0;
        o0.n = 0; o0.kappa = (int)c_kappa[f0]; o0.kv = (int)c_kv[f0];
        o0.ilast = (int)c_ilast[f0]; o0.energy = c_energy[f0]; o0.qr_norm = c_qr_norm[f0];
        o0.large = c_large + (size_t)f0 * (size_t)maxrp;
        o0.small = c_small + (size_t)f0 * (size_t)maxrp;

        Fac2OrbView o1;
        o1.n = 0; o1.kappa = (int)c_kappa[f1]; o1.kv = (int)c_kv[f1];
        o1.ilast = (int)c_ilast[f1]; o1.energy = c_energy[f1]; o1.qr_norm = c_qr_norm[f1];
        o1.large = c_large + (size_t)f1 * (size_t)maxrp;
        o1.small = c_small + (size_t)f1 * (size_t)maxrp;

        double val = 0.0;
        fac2_integrate(
            &pot, &sc,
            bb_vk + (size_t)bbs * (size_t)maxrp, 1,
            &o0, &o1, type, NULL, &val, 0, maxrp
        );
        if (mode == -1) {
            val *= bb_qr_prod[bbs] * o0.qr_norm * o1.qr_norm;
        }
        D_tab[idx] = val;
    }
}

__global__ void kernel_direct_slater_tail(
    Fac2PotView pot,
    int n_dtail,
    int icut,
    const double * __restrict__ u_tail,
    const int32_t * __restrict__ c_kappa,
    const double * __restrict__ c_energy,
    const int32_t * __restrict__ c_ilast,
    const int32_t * __restrict__ c_kv,
    const double * __restrict__ c_qr_norm,
    const double * __restrict__ c_large,
    const double * __restrict__ c_small,
    const int32_t * __restrict__ dt_kk,
    const int32_t * __restrict__ dt_kf0_id,
    const int32_t * __restrict__ dt_kf1_id,
    const int32_t * __restrict__ dt_mode,
    double * __restrict__ D_tail,
    double * __restrict__ d_pool,
    int32_t * __restrict__ i_pool,
    int slot_len,
    int n_workers
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n_workers) return;
    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, (size_t)n_workers, (size_t)tid);
    int maxrp = pot.maxrp;

    for (int tidx = tid; tidx < n_dtail; tidx += n_workers) {
        int kk = (int)dt_kk[tidx];
        int f0 = (int)dt_kf0_id[tidx];
        int f1 = (int)dt_kf1_id[tidx];
        int mode = (int)dt_mode[tidx];
        int type = (mode == -1) ? 2 : 1;

        Fac2OrbView o0;
        o0.n = 0; o0.kappa = (int)c_kappa[f0]; o0.kv = (int)c_kv[f0];
        o0.ilast = (int)c_ilast[f0]; o0.energy = c_energy[f0]; o0.qr_norm = c_qr_norm[f0];
        o0.large = c_large + (size_t)f0 * (size_t)maxrp;
        o0.small = c_small + (size_t)f0 * (size_t)maxrp;

        Fac2OrbView o1;
        o1.n = 0; o1.kappa = (int)c_kappa[f1]; o1.kv = (int)c_kv[f1];
        o1.ilast = (int)c_ilast[f1]; o1.energy = c_energy[f1]; o1.qr_norm = c_qr_norm[f1];
        o1.large = c_large + (size_t)f1 * (size_t)maxrp;
        o1.small = c_small + (size_t)f1 * (size_t)maxrp;

        D_tail[tidx] = fac2_integrate_cc_outer(
            &pot, &sc,
            u_tail + (size_t)kk * (size_t)maxrp,
            &o0, &o1, type, icut
        );
    }
}

__global__ void kernel_direct_slater_inner(
    Fac2PotView pot,
    int n_dir,
    int icut,
    const double * __restrict__ bb_vk,
    const double * __restrict__ bb_qr_prod,
    const double * __restrict__ bb_c_tail,
    const double * __restrict__ D_tail,
    const int32_t * __restrict__ c_kappa,
    const double * __restrict__ c_energy,
    const int32_t * __restrict__ c_ilast,
    const int32_t * __restrict__ c_kv,
    const double * __restrict__ c_qr_norm,
    const double * __restrict__ c_large,
    const double * __restrict__ c_small,
    const int32_t * __restrict__ d_bb_slot,
    const int32_t * __restrict__ d_kf0_id,
    const int32_t * __restrict__ d_kf1_id,
    const int32_t * __restrict__ d_mode,
    const int32_t * __restrict__ d_tail_id,
    double * __restrict__ D_tab,
    double * __restrict__ d_pool,
    int32_t * __restrict__ i_pool,
    int slot_len,
    int n_workers
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n_workers) return;
    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, (size_t)n_workers, (size_t)tid);
    int maxrp = pot.maxrp;

    for (int idx = tid; idx < n_dir; idx += n_workers) {
        int bbs = (int)d_bb_slot[idx];
        int f0  = (int)d_kf0_id[idx];
        int f1  = (int)d_kf1_id[idx];
        int mode = (int)d_mode[idx];
        int type = (mode == -1) ? 2 : 1;

        Fac2OrbView o0;
        o0.n = 0; o0.kappa = (int)c_kappa[f0]; o0.kv = (int)c_kv[f0];
        o0.ilast = (int)c_ilast[f0]; o0.energy = c_energy[f0]; o0.qr_norm = c_qr_norm[f0];
        o0.large = c_large + (size_t)f0 * (size_t)maxrp;
        o0.small = c_small + (size_t)f0 * (size_t)maxrp;

        Fac2OrbView o1;
        o1.n = 0; o1.kappa = (int)c_kappa[f1]; o1.kv = (int)c_kv[f1];
        o1.ilast = (int)c_ilast[f1]; o1.energy = c_energy[f1]; o1.qr_norm = c_qr_norm[f1];
        o1.large = c_large + (size_t)f1 * (size_t)maxrp;
        o1.small = c_small + (size_t)f1 * (size_t)maxrp;

        double v_in = fac2_integrate_cc_inner(
            &pot, &sc,
            bb_vk + (size_t)bbs * (size_t)maxrp, 1,
            &o0, &o1, type, icut
        );
        int tid_out = (int)d_tail_id[idx];
        double val = v_in + bb_c_tail[bbs] * D_tail[tid_out];
        if (mode == -1) {
            val *= bb_qr_prod[bbs] * o0.qr_norm * o1.qr_norm;
        }
        D_tab[idx] = val;
    }
}

static PyObject *py_compute_direct_slater_cuda(PyObject *self, PyObject *args) {
    PyObject *o_ints = NULL, *o_dbls = NULL, *o_ptrs = NULL;
    int n_dir = 0, slot_len = 0, n_workers = 0;
    int icut = 0, n_dtail = 0;
    unsigned long long p_bbvk, p_bbqr;
    unsigned long long p_ckap, p_cene, p_cil, p_ckv, p_cqr, p_clrg, p_csml;
    unsigned long long p_dbbs, p_df0, p_df1, p_dmod, p_dtab, p_dpool, p_ipool;
    unsigned long long p_bbct = 0, p_utail = 0, p_dtkk = 0, p_dtf0 = 0, p_dtf1 = 0, p_dtmod = 0, p_dtail_id = 0, p_dtail_tab = 0;
    if (!PyArg_ParseTuple(
            args, "OOOiKKKKKKKKKKKKKKKKii|iiKKKKKKKK",
            &o_ints, &o_dbls, &o_ptrs, &n_dir,
            &p_bbvk, &p_bbqr,
            &p_ckap, &p_cene, &p_cil, &p_ckv, &p_cqr, &p_clrg, &p_csml,
            &p_dbbs, &p_df0, &p_df1, &p_dmod, &p_dtab,
            &p_dpool, &p_ipool, &slot_len, &n_workers,
            &icut, &n_dtail,
            &p_bbct, &p_utail, &p_dtkk, &p_dtf0, &p_dtf1, &p_dtmod, &p_dtail_id, &p_dtail_tab
        )) {
        return NULL;
    }
    if (n_dir <= 0) Py_RETURN_NONE;
    Fac2PotView pot;
    if (parse_pot_view(o_ints, o_dbls, o_ptrs, &pot) < 0) return NULL;
    if (n_workers <= 0) n_workers = (n_dir < 16384) ? n_dir : 16384;
    int block = 64;

    if (icut >= 24 && icut + 24 < pot.maxrp && n_dtail > 0 && p_utail != 0 && p_dtail_tab != 0) {
        int n_wt = (n_dtail < n_workers) ? n_dtail : n_workers;
        int grid_t = (n_wt + block - 1) / block;
        kernel_direct_slater_tail<<<grid_t, block>>>(
            pot, n_dtail, icut,
            (const double *)(uintptr_t)p_utail,
            (const int32_t *)(uintptr_t)p_ckap,
            (const double *)(uintptr_t)p_cene,
            (const int32_t *)(uintptr_t)p_cil,
            (const int32_t *)(uintptr_t)p_ckv,
            (const double *)(uintptr_t)p_cqr,
            (const double *)(uintptr_t)p_clrg,
            (const double *)(uintptr_t)p_csml,
            (const int32_t *)(uintptr_t)p_dtkk,
            (const int32_t *)(uintptr_t)p_dtf0,
            (const int32_t *)(uintptr_t)p_dtf1,
            (const int32_t *)(uintptr_t)p_dtmod,
            (double *)(uintptr_t)p_dtail_tab,
            (double *)(uintptr_t)p_dpool,
            (int32_t *)(uintptr_t)p_ipool,
            slot_len, n_wt
        );
        if (check_cuda_launch("kernel_direct_slater_tail") < 0) return NULL;

        int n_wd = (n_dir < n_workers) ? n_dir : n_workers;
        int grid_d = (n_wd + block - 1) / block;
        kernel_direct_slater_inner<<<grid_d, block>>>(
            pot, n_dir, icut,
            (const double *)(uintptr_t)p_bbvk,
            (const double *)(uintptr_t)p_bbqr,
            (const double *)(uintptr_t)p_bbct,
            (const double *)(uintptr_t)p_dtail_tab,
            (const int32_t *)(uintptr_t)p_ckap,
            (const double *)(uintptr_t)p_cene,
            (const int32_t *)(uintptr_t)p_cil,
            (const int32_t *)(uintptr_t)p_ckv,
            (const double *)(uintptr_t)p_cqr,
            (const double *)(uintptr_t)p_clrg,
            (const double *)(uintptr_t)p_csml,
            (const int32_t *)(uintptr_t)p_dbbs,
            (const int32_t *)(uintptr_t)p_df0,
            (const int32_t *)(uintptr_t)p_df1,
            (const int32_t *)(uintptr_t)p_dmod,
            (const int32_t *)(uintptr_t)p_dtail_id,
            (double *)(uintptr_t)p_dtab,
            (double *)(uintptr_t)p_dpool,
            (int32_t *)(uintptr_t)p_ipool,
            slot_len, n_wd
        );
        if (check_cuda_launch("kernel_direct_slater_inner") < 0) return NULL;
        Py_RETURN_NONE;
    }

    int grid = (n_workers + block - 1) / block;
    kernel_direct_slater<<<grid, block>>>(
        pot, n_dir,
        (const double *)(uintptr_t)p_bbvk,
        (const double *)(uintptr_t)p_bbqr,
        (const int32_t *)(uintptr_t)p_ckap,
        (const double *)(uintptr_t)p_cene,
        (const int32_t *)(uintptr_t)p_cil,
        (const int32_t *)(uintptr_t)p_ckv,
        (const double *)(uintptr_t)p_cqr,
        (const double *)(uintptr_t)p_clrg,
        (const double *)(uintptr_t)p_csml,
        (const int32_t *)(uintptr_t)p_dbbs,
        (const int32_t *)(uintptr_t)p_df0,
        (const int32_t *)(uintptr_t)p_df1,
        (const int32_t *)(uintptr_t)p_dmod,
        (double *)(uintptr_t)p_dtab,
        (double *)(uintptr_t)p_dpool,
        (int32_t *)(uintptr_t)p_ipool,
        slot_len, n_workers
    );
    if (check_cuda_launch("kernel_direct_slater") < 0) return NULL;
    Py_RETURN_NONE;
}

/* ============================================================================
 * Kernel 3A: compute_exchange_yk_cuda
 * ============================================================================ */
__global__ void kernel_exchange_yk(
    Fac2PotView pot,
    int n_ex_yk,
    int n_grid_yk,
    const int32_t * __restrict__ b_n,
    const int32_t * __restrict__ b_kappa,
    const double * __restrict__ b_energy,
    const int32_t * __restrict__ b_ilast,
    const int32_t * __restrict__ b_kv,
    const double * __restrict__ b_qr_norm,
    const double * __restrict__ b_large,
    const double * __restrict__ b_small,
    const int32_t * __restrict__ c_kappa,
    const double * __restrict__ c_energy,
    const int32_t * __restrict__ c_ilast,
    const int32_t * __restrict__ c_kv,
    const double * __restrict__ c_qr_norm,
    const double * __restrict__ c_large,
    const double * __restrict__ c_small,
    const int32_t * __restrict__ yk_b_id,
    const int32_t * __restrict__ yk_c_id,
    const int32_t * __restrict__ yk_k_half,
    const int32_t * __restrict__ yk_mode,
    double * __restrict__ ex_vk,
    double * __restrict__ d_pool,
    int32_t * __restrict__ i_pool,
    int slot_len,
    int n_workers
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n_workers) return;
    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, (size_t)n_workers, (size_t)tid);
    int maxrp = pot.maxrp;

    for (int idx = tid; idx < n_ex_yk; idx += n_workers) {
        int bi = (int)yk_b_id[idx];
        int ci = (int)yk_c_id[idx];
        int kk = (int)yk_k_half[idx];
        int mode = (int)yk_mode[idx];
        int neg_type = (mode == -1) ? -2 : -1;

        Fac2OrbView ob;
        ob.n = (int)b_n[bi]; ob.kappa = (int)b_kappa[bi]; ob.kv = (int)b_kv[bi];
        ob.ilast = (int)b_ilast[bi]; ob.energy = b_energy[bi]; ob.qr_norm = b_qr_norm[bi];
        ob.large = b_large + (size_t)bi * (size_t)maxrp;
        ob.small = b_small + (size_t)bi * (size_t)maxrp;

        Fac2OrbView oc;
        oc.n = 0; oc.kappa = (int)c_kappa[ci]; oc.kv = (int)c_kv[ci];
        oc.ilast = (int)c_ilast[ci]; oc.energy = c_energy[ci]; oc.qr_norm = c_qr_norm[ci];
        oc.large = c_large + (size_t)ci * (size_t)maxrp;
        oc.small = c_small + (size_t)ci * (size_t)maxrp;

        fac2_get_yk_bc_over_r(
            &pot, &sc, kk, &ob, &oc, neg_type, n_grid_yk,
            ex_vk + (size_t)idx * (size_t)n_grid_yk
        );
    }
}

static PyObject *py_compute_exchange_yk_cuda(PyObject *self, PyObject *args) {
    PyObject *o_ints = NULL, *o_dbls = NULL, *o_ptrs = NULL;
    int n_ex_yk = 0, n_grid_yk = 0, slot_len = 0, n_workers = 0;
    unsigned long long p_bn, p_bkap, p_bene, p_bil, p_bkv, p_bqr, p_blrg, p_bsml;
    unsigned long long p_ckap, p_cene, p_cil, p_ckv, p_cqr, p_clrg, p_csml;
    unsigned long long p_ykb, p_ykc, p_ykk, p_ykm, p_exvk, p_dpool, p_ipool;
    if (!PyArg_ParseTuple(
            args, "OOOiiKKKKKKKKKKKKKKKKKKKKKKii",
            &o_ints, &o_dbls, &o_ptrs, &n_ex_yk, &n_grid_yk,
            &p_bn, &p_bkap, &p_bene, &p_bil, &p_bkv, &p_bqr, &p_blrg, &p_bsml,
            &p_ckap, &p_cene, &p_cil, &p_ckv, &p_cqr, &p_clrg, &p_csml,
            &p_ykb, &p_ykc, &p_ykk, &p_ykm, &p_exvk,
            &p_dpool, &p_ipool, &slot_len, &n_workers
        )) {
        return NULL;
    }
    if (n_ex_yk <= 0) Py_RETURN_NONE;
    Fac2PotView pot;
    if (parse_pot_view(o_ints, o_dbls, o_ptrs, &pot) < 0) return NULL;
    if (n_workers <= 0) n_workers = (n_ex_yk < 4096) ? n_ex_yk : 4096;
    int block = 64;
    int grid = (n_workers + block - 1) / block;
    kernel_exchange_yk<<<grid, block>>>(
        pot, n_ex_yk, n_grid_yk,
        (const int32_t *)(uintptr_t)p_bn,
        (const int32_t *)(uintptr_t)p_bkap,
        (const double *)(uintptr_t)p_bene,
        (const int32_t *)(uintptr_t)p_bil,
        (const int32_t *)(uintptr_t)p_bkv,
        (const double *)(uintptr_t)p_bqr,
        (const double *)(uintptr_t)p_blrg,
        (const double *)(uintptr_t)p_bsml,
        (const int32_t *)(uintptr_t)p_ckap,
        (const double *)(uintptr_t)p_cene,
        (const int32_t *)(uintptr_t)p_cil,
        (const int32_t *)(uintptr_t)p_ckv,
        (const double *)(uintptr_t)p_cqr,
        (const double *)(uintptr_t)p_clrg,
        (const double *)(uintptr_t)p_csml,
        (const int32_t *)(uintptr_t)p_ykb,
        (const int32_t *)(uintptr_t)p_ykc,
        (const int32_t *)(uintptr_t)p_ykk,
        (const int32_t *)(uintptr_t)p_ykm,
        (double *)(uintptr_t)p_exvk,
        (double *)(uintptr_t)p_dpool,
        (int32_t *)(uintptr_t)p_ipool,
        slot_len, n_workers
    );
    if (check_cuda_launch("kernel_exchange_yk") < 0) return NULL;
    Py_RETURN_NONE;
}

/* ============================================================================
 * Kernel 3B: compute_exchange_slater_cuda
 * ============================================================================ */
__global__ void kernel_exchange_slater(
    Fac2PotView pot,
    int n_ex,
    int n_grid_yk,
    const int32_t * __restrict__ b_n,
    const int32_t * __restrict__ b_kappa,
    const double * __restrict__ b_energy,
    const int32_t * __restrict__ b_ilast,
    const int32_t * __restrict__ b_kv,
    const double * __restrict__ b_qr_norm,
    const double * __restrict__ b_large,
    const double * __restrict__ b_small,
    const int32_t * __restrict__ c_kappa,
    const double * __restrict__ c_energy,
    const int32_t * __restrict__ c_ilast,
    const int32_t * __restrict__ c_kv,
    const double * __restrict__ c_qr_norm,
    const double * __restrict__ c_large,
    const double * __restrict__ c_small,
    const double * __restrict__ ex_vk,
    const int32_t * __restrict__ e_yk_id,
    const int32_t * __restrict__ e_b0_id,
    const int32_t * __restrict__ e_b1_id,
    const int32_t * __restrict__ e_kf0_id,
    const int32_t * __restrict__ e_kf1_id,
    const int32_t * __restrict__ e_mode,
    double * __restrict__ E_tab,
    double * __restrict__ d_pool,
    int32_t * __restrict__ i_pool,
    int slot_len,
    int n_workers
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n_workers) return;
    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, (size_t)n_workers, (size_t)tid);
    int maxrp = pot.maxrp;

    for (int idx = tid; idx < n_ex; idx += n_workers) {
        int yid  = (int)e_yk_id[idx];
        int b0   = (int)e_b0_id[idx];
        int b1   = (int)e_b1_id[idx];
        int f0   = (int)e_kf0_id[idx];
        int f1   = (int)e_kf1_id[idx];
        int mode = (int)e_mode[idx];
        int type = (mode == -1) ? 2 : 1;

        Fac2OrbView of0;
        of0.n = 0; of0.kappa = (int)c_kappa[f0]; of0.kv = (int)c_kv[f0];
        of0.ilast = (int)c_ilast[f0]; of0.energy = c_energy[f0]; of0.qr_norm = c_qr_norm[f0];
        of0.large = c_large + (size_t)f0 * (size_t)maxrp;
        of0.small = c_small + (size_t)f0 * (size_t)maxrp;

        Fac2OrbView ob1;
        ob1.n = (int)b_n[b1]; ob1.kappa = (int)b_kappa[b1]; ob1.kv = (int)b_kv[b1];
        ob1.ilast = (int)b_ilast[b1]; ob1.energy = b_energy[b1]; ob1.qr_norm = b_qr_norm[b1];
        ob1.large = b_large + (size_t)b1 * (size_t)maxrp;
        ob1.small = b_small + (size_t)b1 * (size_t)maxrp;

        double val = 0.0;
        fac2_integrate(
            &pot, &sc,
            ex_vk + (size_t)yid * (size_t)n_grid_yk, 1,
            &of0, &ob1, type, NULL, &val, 0, n_grid_yk
        );
        if (mode == -1) {
            val *= b_qr_norm[b0] * ob1.qr_norm * of0.qr_norm * c_qr_norm[f1];
        }
        E_tab[idx] = val;
    }
}

static PyObject *py_compute_exchange_slater_cuda(PyObject *self, PyObject *args) {
    PyObject *o_ints = NULL, *o_dbls = NULL, *o_ptrs = NULL;
    int n_ex = 0, n_grid_yk = 0, slot_len = 0, n_workers = 0;
    unsigned long long p_bn, p_bkap, p_bene, p_bil, p_bkv, p_bqr, p_blrg, p_bsml;
    unsigned long long p_ckap, p_cene, p_cil, p_ckv, p_cqr, p_clrg, p_csml;
    unsigned long long p_exvk, p_eyk, p_eb0, p_eb1, p_ef0, p_ef1, p_emod, p_etab, p_dpool, p_ipool;
    if (!PyArg_ParseTuple(
            args, "OOOiiKKKKKKKKKKKKKKKKKKKKKKKKKii",
            &o_ints, &o_dbls, &o_ptrs, &n_ex, &n_grid_yk,
            &p_bn, &p_bkap, &p_bene, &p_bil, &p_bkv, &p_bqr, &p_blrg, &p_bsml,
            &p_ckap, &p_cene, &p_cil, &p_ckv, &p_cqr, &p_clrg, &p_csml,
            &p_exvk, &p_eyk, &p_eb0, &p_eb1, &p_ef0, &p_ef1, &p_emod, &p_etab,
            &p_dpool, &p_ipool, &slot_len, &n_workers
        )) {
        return NULL;
    }
    if (n_ex <= 0) Py_RETURN_NONE;
    Fac2PotView pot;
    if (parse_pot_view(o_ints, o_dbls, o_ptrs, &pot) < 0) return NULL;
    if (n_workers <= 0) n_workers = (n_ex < 4096) ? n_ex : 4096;
    int block = 64;
    int grid = (n_workers + block - 1) / block;
    kernel_exchange_slater<<<grid, block>>>(
        pot, n_ex, n_grid_yk,
        (const int32_t *)(uintptr_t)p_bn,
        (const int32_t *)(uintptr_t)p_bkap,
        (const double *)(uintptr_t)p_bene,
        (const int32_t *)(uintptr_t)p_bil,
        (const int32_t *)(uintptr_t)p_bkv,
        (const double *)(uintptr_t)p_bqr,
        (const double *)(uintptr_t)p_blrg,
        (const double *)(uintptr_t)p_bsml,
        (const int32_t *)(uintptr_t)p_ckap,
        (const double *)(uintptr_t)p_cene,
        (const int32_t *)(uintptr_t)p_cil,
        (const int32_t *)(uintptr_t)p_ckv,
        (const double *)(uintptr_t)p_cqr,
        (const double *)(uintptr_t)p_clrg,
        (const double *)(uintptr_t)p_csml,
        (const double *)(uintptr_t)p_exvk,
        (const int32_t *)(uintptr_t)p_eyk,
        (const int32_t *)(uintptr_t)p_eb0,
        (const int32_t *)(uintptr_t)p_eb1,
        (const int32_t *)(uintptr_t)p_ef0,
        (const int32_t *)(uintptr_t)p_ef1,
        (const int32_t *)(uintptr_t)p_emod,
        (double *)(uintptr_t)p_etab,
        (double *)(uintptr_t)p_dpool,
        (int32_t *)(uintptr_t)p_ipool,
        slot_len, n_workers
    );
    if (check_cuda_launch("kernel_exchange_slater") < 0) return NULL;
    Py_RETURN_NONE;
}

/* ============================================================================
 * Kernel 4A: compute_ce_radial_pk_cuda
 * ============================================================================ */
__global__ void kernel_ce_radial_pk(
    int n_tup3,
    int n_eg,
    int n_te,
    int pw_type,
    int egrid_type,
    int pws_nkl,
    int pws_qr,
    int pws_max_kl,
    int pws_kl_cb,
    int max_rank,
    int orb_pwa,
    int allow_exchange,
    int slater_cut_kl0,
    int slater_cut_kl1,
    int km_stride,
    int max_nkappa_stride,
    const int32_t * __restrict__ pws_kl,
    const double * __restrict__ ln_fact,
    const int32_t * __restrict__ b_kappa,
    const int32_t * __restrict__ c_kappa,
    const int32_t * __restrict__ c_id_map,
    const int32_t * __restrict__ tup3_k,
    const int32_t * __restrict__ tup3_k0,
    const int32_t * __restrict__ tup3_k1,
    const int32_t * __restrict__ tup3_bbs_m1,
    const int32_t * __restrict__ tup3_bbs_mm1,
    int64_t n_dir,
    const uint64_t * __restrict__ D_keys,
    const double * __restrict__ D_tab,
    int64_t n_ex,
    const uint64_t * __restrict__ E_keys,
    const double * __restrict__ E_tab,
    int32_t * __restrict__ pk_type,
    int32_t * __restrict__ pk_nkl,
    int32_t * __restrict__ pk_nkappa,
    int16_t * __restrict__ pk_kappa0,
    int16_t * __restrict__ pk_kappa1,
    double * __restrict__ pk_pkd,
    double * __restrict__ pk_pke,
    int32_t * __restrict__ overflow_flag
) {
    int job = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int n_jobs = n_tup3 * n_eg;
    if (job >= n_jobs) return;

    int u = job / n_eg;
    int ie = job % n_eg;
    int k  = (int)tup3_k[u];
    int k0 = (int)tup3_k0[u];
    int k1 = (int)tup3_k1[u];
    int ko2 = k / 2;

    int j0_b = 0, kl0_b2 = 0, j1_b = 0, kl1_b2 = 0;
    fac2_get_jl_from_kappa((int)b_kappa[k0], &j0_b, &kl0_b2);
    fac2_get_jl_from_kappa((int)b_kappa[k1], &j1_b, &kl1_b2);
    int type = -1;
    if (FAC2_ISEVEN((kl0_b2 / 2) + (kl1_b2 / 2) + ko2) && fac2_triangle(j0_b, j1_b, k)) {
        type = ko2;
    }
    if (ie == 0) pk_type[u] = (int32_t)type;

    int kl_max = (type > 0 && type <= FAC2_CBMULT) ? pws_kl_cb : pws_max_kl;
    int bbs_m1 = (int)tup3_bbs_m1[u];
    int bbs_mm1 = (int)tup3_bbs_mm1[u];
    double rcl_b_dir = fac2_reduced_cl(j0_b, k, j1_b, ln_fact);
    int dir_b_ok = (fac2_triangle(j0_b, j1_b, k) && FAC2_ISEVEN((kl0_b2 + kl1_b2) / 2 + ko2)) ? 1 : 0;

    int noex[FAC2_MAXNTE];
    double tdi[FAC2_MAXNTE], tex[FAC2_MAXNTE];
    for (int i = 0; i < n_te; i++) {
        noex[i] = (orb_pwa > 1) ? 1 : 0;
        tdi[i] = 0.0;
        tex[i] = 0.0;
    }

    int16_t *out_k0 = pk_kappa0 + (size_t)job * (size_t)max_nkappa_stride;
    int16_t *out_k1 = pk_kappa1 + (size_t)job * (size_t)max_nkappa_stride;
    double *out_pkd = pk_pkd + (size_t)job * (size_t)max_nkappa_stride * (size_t)n_te;
    double *out_pke = pk_pke + (size_t)job * (size_t)max_nkappa_stride * (size_t)n_te;

    int m = 0;
    int q = 0;
    int t = 0;
    for (t = 0; t < pws_nkl; t++) {
        int kl0 = (int)pws_kl[t];
        if (kl0 > kl_max) break;
        int kl0p = 2 * kl0;

        for (int i = 0; i < n_te; i++) {
            if (noex[i] == 0) {
                if (1.0 + tex[i] != 1.0) {
                    if (fabs(1.0 - tdi[i] / tex[i]) < FAC2_EPS10) noex[i] = 1;
                }
            }
            if (noex[i] == 0) {
                tdi[i] = 0.0;
                tex[i] = 0.0;
            }
        }

        int j0_min = fac2_iabs(kl0p - 1);
        for (int j0 = j0_min; j0 <= kl0p + 1; j0 += 2) {
            int kpp0 = fac2_get_kappa_from_jl(j0, kl0p);
            int km0 = kpp0;
            int js_pw0 = 0;
            if (kl0 >= pws_qr) {
                js_pw0 = j0;
                if (kpp0 > 0) km0 = -kpp0 - 1;
            }
            int km0_idx = fac2_km_to_idx(km0);
            int j1min = fac2_iabs(j0 - k);
            int j1max = j0 + k;

            for (int j1 = j1min; j1 <= j1max; j1 += 2) {
                for (int kl1p = j1 - 1; kl1p <= j1 + 1; kl1p += 2) {
                    int kl1 = kl1p / 2;
                    int kpp1 = fac2_get_kappa_from_jl(j1, kl1p);
                    int km1 = kpp1;
                    int js_pw1 = 0;
                    if (kl1 >= pws_qr) {
                        js_pw1 = j1;
                        if (kpp1 > 0) km1 = -kpp1 - 1;
                    }
                    int km1_idx = fac2_km_to_idx(km1);

                    int js1_in = (pw_type == 0) ? js_pw0 : js_pw1;
                    int js3_in = (pw_type == 0) ? js_pw1 : js_pw0;

                    int mode = (kl1 >= pws_qr && kl0 >= pws_qr) ? -1 : 1;
                    int mode_bit = (mode == -1) ? 1 : 0;
                    int bbs = (mode == -1) ? bbs_mm1 : bbs_m1;

                    int i;
                    int q_save = q;
                    for (i = 0; i < n_te; i++) {
                        int e0_slot = n_eg + ie * n_te + i;
                        int e1_slot = ie;
                        int kf0_id, kf1_id;
                        if (pw_type == 0) {
                            if (egrid_type == 1) {
                                kf0_id = (int)c_id_map[e0_slot * km_stride + km0_idx];
                                kf1_id = (int)c_id_map[e1_slot * km_stride + km1_idx];
                            } else {
                                kf0_id = (int)c_id_map[e0_slot * km_stride + km0_idx];
                                kf1_id = (int)c_id_map[e1_slot * km_stride + km1_idx];
                            }
                        } else {
                            if (egrid_type == 1) {
                                kf0_id = (int)c_id_map[e0_slot * km_stride + km1_idx];
                                kf1_id = (int)c_id_map[e1_slot * km_stride + km0_idx];
                            } else {
                                kf0_id = (int)c_id_map[e0_slot * km_stride + km1_idx];
                                kf1_id = (int)c_id_map[e1_slot * km_stride + km0_idx];
                            }
                        }

                        int kap_c0 = (int)c_kappa[kf0_id];
                        int kap_c1 = (int)c_kappa[kf1_id];
                        int jc0 = 0, klc0 = 0, jc1 = 0, klc1 = 0;
                        fac2_get_jl_from_kappa(kap_c0, &jc0, &klc0);
                        fac2_get_jl_from_kappa(kap_c1, &jc1, &klc1);
                        int js1_v = (js1_in > 0) ? js1_in : jc0;
                        int js3_v = (js3_in > 0) ? js3_in : jc1;

                        double sd = 0.0, se = 0.0;
                        int parity_ok = FAC2_ISEVEN((kl0_b2 + klc0 + kl1_b2 + klc1) / 2) ? 1 : 0;
                        if (parity_ok) {
                            /* Direct term */
                            if (dir_b_ok && bbs >= 0 &&
                                fac2_triangle(js1_v, js3_v, k) &&
                                FAC2_ISEVEN((klc0 + klc1) / 2 + ko2)) {
                                uint64_t dk = fac2_pack_ce_dkey(bbs, kf0_id, kf1_id, mode_bit);
                                int64_t pos = fac2_bsearch_u64(D_keys, n_dir, dk);
                                if (pos >= 0) {
                                    double d = D_tab[pos];
                                    if (d != 0.0) {
                                        sd = d * rcl_b_dir * fac2_reduced_cl(js1_v, k, js3_v, ln_fact);
                                    }
                                }
                            }
                            /* Exchange term */
                            int do_ex = (noex[i] == 0 && allow_exchange &&
                                         !(klc0 > slater_cut_kl0 && klc1 > slater_cut_kl0) &&
                                         !(kl0_b2 > slater_cut_kl0 && kl1_b2 > slater_cut_kl0) &&
                                         !(klc0 > slater_cut_kl1 && klc1 > slater_cut_kl1) &&
                                         !(kl0_b2 > slater_cut_kl1 && kl1_b2 > slater_cut_kl1)) ? 1 : 0;
                            if (do_ex) {
                                int tmin = fac2_imax(fac2_iabs(j0_b - js3_v), fac2_iabs(js1_v - j1_b));
                                int tmax = fac2_imin(fac2_imin(j0_b + js3_v, js1_v + j1_b), max_rank);
                                if (FAC2_ISODD(tmin)) tmin++;
                                for (int tv = tmin; tv <= tmax; tv += 2) {
                                    double w6 = fac2_w6j(j0_b, j1_b, k, js1_v, js3_v, tv, ln_fact);
                                    if (fabs(w6) > FAC2_EPS30) {
                                        if (FAC2_ISEVEN((kl0_b2 + klc1 + tv) / 2) &&
                                            FAC2_ISEVEN((klc0 + kl1_b2 + tv) / 2)) {
                                            uint64_t ek = fac2_pack_ce_ekey(k0, k1, kf0_id, kf1_id, tv / 2, mode_bit);
                                            int64_t pos = fac2_bsearch_u64(E_keys, n_ex, ek);
                                            if (pos >= 0) {
                                                double ev = E_tab[pos];
                                                if (ev != 0.0) {
                                                    ev *= w6 * (k + 1.0)
                                                        * fac2_reduced_cl(j0_b, tv, js3_v, ln_fact)
                                                        * fac2_reduced_cl(js1_v, tv, j1_b, ln_fact);
                                                    if (FAC2_ISODD(tv / 2 + ko2)) ev = -ev;
                                                    se += ev;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if (noex[i] == 0) {
                            if (i == 0 && (1.0 + sd == 1.0) && (1.0 + se == 1.0)) {
                                break;
                            }
                            tdi[i] += sd * sd;
                            tex[i] += (sd + se) * (sd + se);
                        } else {
                            se = 0.0;
                            if (i == 0 && (1.0 + sd == 1.0)) {
                                break;
                            }
                        }
                        if (m < max_nkappa_stride) {
                            out_pkd[q] = sd;
                            out_pke[q] = se;
                        }
                        q++;
                    }
                    if (i > 0) {
                        if (m < max_nkappa_stride) {
                            if (pw_type == 0) {
                                out_k0[m] = (int16_t)kpp0;
                                out_k1[m] = (int16_t)kpp1;
                            } else {
                                out_k0[m] = (int16_t)kpp1;
                                out_k1[m] = (int16_t)kpp0;
                            }
                        } else {
                            atomicExch(overflow_flag, 1);
                        }
                        m++;
                    } else {
                        q = q_save;
                    }
                }
            }
        }
    }

    pk_nkl[job] = (int32_t)t;
    pk_nkappa[job] = (int32_t)m;
}

static PyObject *py_compute_ce_radial_pk_cuda(PyObject *self, PyObject *args) {
    int n_tup3, n_eg, n_te, pw_type, egrid_type;
    int pws_nkl, pws_qr, pws_max_kl, pws_kl_cb, max_rank, orb_pwa, allow_ex;
    int scut0, scut1, km_stride, max_nk_stride;
    long long n_dir, n_ex;
    unsigned long long p_pwskl, p_lnf, p_bkap, p_ckap, p_cmap;
    unsigned long long p_tk, p_tk0, p_tk1, p_tbm1, p_tbmm1;
    unsigned long long p_dk, p_dt, p_ek, p_et;
    unsigned long long p_pkty, p_pknkl, p_pknk, p_pkk0, p_pkk1, p_pkd, p_pke, p_ovf;
    if (!PyArg_ParseTuple(
            args, "iiiiiiiiiiiiiiiiKKKKKKKKKKLKKLKKKKKKKKKK",
            &n_tup3, &n_eg, &n_te, &pw_type, &egrid_type,
            &pws_nkl, &pws_qr, &pws_max_kl, &pws_kl_cb, &max_rank, &orb_pwa, &allow_ex,
            &scut0, &scut1, &km_stride, &max_nk_stride,
            &p_pwskl, &p_lnf, &p_bkap, &p_ckap, &p_cmap,
            &p_tk, &p_tk0, &p_tk1, &p_tbm1, &p_tbmm1,
            &n_dir, &p_dk, &p_dt,
            &n_ex, &p_ek, &p_et,
            &p_pkty, &p_pknkl, &p_pknk, &p_pkk0, &p_pkk1, &p_pkd, &p_pke, &p_ovf
        )) {
        return NULL;
    }
    int n_jobs = n_tup3 * n_eg;
    if (n_jobs <= 0) Py_RETURN_NONE;
    int block = 64;
    int grid = (n_jobs + block - 1) / block;
    kernel_ce_radial_pk<<<grid, block>>>(
        n_tup3, n_eg, n_te, pw_type, egrid_type,
        pws_nkl, pws_qr, pws_max_kl, pws_kl_cb, max_rank, orb_pwa, allow_ex,
        scut0, scut1, km_stride, max_nk_stride,
        (const int32_t *)(uintptr_t)p_pwskl,
        (const double *)(uintptr_t)p_lnf,
        (const int32_t *)(uintptr_t)p_bkap,
        (const int32_t *)(uintptr_t)p_ckap,
        (const int32_t *)(uintptr_t)p_cmap,
        (const int32_t *)(uintptr_t)p_tk,
        (const int32_t *)(uintptr_t)p_tk0,
        (const int32_t *)(uintptr_t)p_tk1,
        (const int32_t *)(uintptr_t)p_tbm1,
        (const int32_t *)(uintptr_t)p_tbmm1,
        (int64_t)n_dir,
        (const uint64_t *)(uintptr_t)p_dk,
        (const double *)(uintptr_t)p_dt,
        (int64_t)n_ex,
        (const uint64_t *)(uintptr_t)p_ek,
        (const double *)(uintptr_t)p_et,
        (int32_t *)(uintptr_t)p_pkty,
        (int32_t *)(uintptr_t)p_pknkl,
        (int32_t *)(uintptr_t)p_pknk,
        (int16_t *)(uintptr_t)p_pkk0,
        (int16_t *)(uintptr_t)p_pkk1,
        (double *)(uintptr_t)p_pkd,
        (double *)(uintptr_t)p_pke,
        (int32_t *)(uintptr_t)p_ovf
    );
    if (check_cuda_launch("kernel_ce_radial_pk") < 0) return NULL;
    Py_RETURN_NONE;
}

/* ============================================================================
 * Kernel 4B: compute_ce_radial_qktable_cuda (precomputed GOS splines + 0-stack Born)
 * ============================================================================ */
__global__ void kernel_precompute_gos_splines(
    int n_gos,
    const double * __restrict__ gos_g,
    const double * __restrict__ gos_x,
    double * __restrict__ gos_splines
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n_gos) return;
    fac2_precompute_gos_spline(
        gos_x + (size_t)idx * FAC2_NGOSK,
        gos_g + (size_t)idx * FAC2_NGOSK,
        gos_splines + (size_t)idx * FAC2_GOS_SPLINE_STRIDE
    );
}

__global__ void kernel_ce_radial_qktable(
    int n_qk5,
    int n_eg,
    int n_te,
    int pw_type,
    int pws_nkl,
    int max_nkappa_stride,
    int topup,
    double pborn,
    double xborn,
    Fac2BornFormView bf,
    const int32_t * __restrict__ pws_kl,
    const double * __restrict__ pws_log_kl,
    const double * __restrict__ tegrid,
    const double * __restrict__ egrid1,
    const double * __restrict__ cb_table,
    const double * __restrict__ ln_fact,
    const double * __restrict__ ln_int,
    const int32_t * __restrict__ b_kappa,
    const int32_t * __restrict__ tup3_k,
    const int32_t * __restrict__ tup3_k0,
    const int32_t * __restrict__ tup3_k1,
    const int32_t * __restrict__ tup3_gos_slot,
    const double * __restrict__ gos_splines,
    const double * __restrict__ gos_x,
    const int32_t * __restrict__ pk_type,
    const int32_t * __restrict__ pk_nkl,
    const int32_t * __restrict__ pk_nkappa,
    const int16_t * __restrict__ pk_kappa0,
    const int16_t * __restrict__ pk_kappa1,
    const double * __restrict__ pk_pkd,
    const double * __restrict__ pk_pke,
    const int32_t * __restrict__ qk5_up,
    const int32_t * __restrict__ qk5_uq,
    double * __restrict__ rqe_uniq,
    int32_t * __restrict__ ty_uniq,
    int n_workers
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n_workers) return;

    int n_eg1 = n_eg + 1;
    size_t rqe_stride = (size_t)n_te * (size_t)n_eg1;

    for (int idx = tid; idx < n_qk5; idx += n_workers) {
        int u_p = (int)qk5_up[idx];
        int u_q = (int)qk5_uq[idx];
        int k   = (int)tup3_k[u_p];
        int ko2 = k / 2;

        int k0 = (int)tup3_k0[u_p], k1 = (int)tup3_k1[u_p];
        int k2 = (int)tup3_k0[u_q], k3 = (int)tup3_k1[u_q];
        int j0 = 0, m0 = 0, j1 = 0, m1 = 0, j2 = 0, m2 = 0, j3 = 0, m3 = 0;
        fac2_get_jl_from_kappa((int)b_kappa[k0], &j0, &m0);
        fac2_get_jl_from_kappa((int)b_kappa[k1], &j1, &m1);
        fac2_get_jl_from_kappa((int)b_kappa[k2], &j2, &m2);
        fac2_get_jl_from_kappa((int)b_kappa[k3], &j3, &m3);

        int gs_p = (int)tup3_gos_slot[u_p];
        int gs_q = (int)tup3_gos_slot[u_q];

        double rq[FAC2_MAXNTE][FAC2_MAXNE + 1];
        double drq[FAC2_MAXNTE][FAC2_MAXNE + 1];
        double brq[FAC2_MAXNTE][FAC2_MAXNE + 1];

        for (int ie = 0; ie < n_eg1; ie++) {
            int mb = (ie == n_eg) ? 1 : ((xborn == 0.0) ? 0 : -1);
            double e1 = egrid1[ie];
            for (int ite = 0; ite < n_te; ite++) {
                double val = 0.0;
                if (gs_p >= 0 && gs_q >= 0) {
                    const double *x1  = gos_x + (size_t)gs_p * FAC2_NGOSK;
                    const double *sp1 = gos_splines + (size_t)gs_p * FAC2_GOS_SPLINE_STRIDE;
                    const double *x2  = gos_x + (size_t)gs_q * FAC2_NGOSK;
                    const double *sp2 = gos_splines + (size_t)gs_q * FAC2_GOS_SPLINE_STRIDE;
                    fac2_ce_radial_qk_born_fast(
                        j0, m0, j1, m1, j2, m2, j3, m3, k,
                        x1, sp1, x2, sp2, &bf, ln_fact,
                        tegrid[ite], e1, mb, &val
                    );
                }
                rq[ite][ie] = val;
                drq[ite][ie] = val;
                brq[ite][ie] = val;
            }
        }

        int type = (int)pk_type[u_q];
        if (!(xborn == 0.0 || xborn < -1.0e30)) {
            double xp[FAC2_MAXNTE];
            for (int ite = 0; ite < n_te; ite++) xp[ite] = 0.0;
            double qk[FAC2_MAXNKL], dqk[FAC2_MAXNKL];
            int same_u = (u_p == u_q) ? 1 : 0;

            for (int ie = n_eg - 1; ie >= 0; ie--) {
                int slot_a = u_p * n_eg + ie;
                int slot_b = u_q * n_eg + ie;
                if (!same_u && pk_nkl[slot_a] > pk_nkl[slot_b]) {
                    int tmp = slot_a; slot_a = slot_b; slot_b = tmp;
                }
                int nkl = (int)pk_nkl[slot_a];
                int nklp = nkl - 1;
                int nkappa = (int)pk_nkappa[slot_a];
                int nkappap = (int)pk_nkappa[slot_b];
                const int16_t *kap0 = pk_kappa0 + (size_t)slot_a * (size_t)max_nkappa_stride;
                const int16_t *kap1 = pk_kappa1 + (size_t)slot_a * (size_t)max_nkappa_stride;
                const double *pkd = pk_pkd + (size_t)slot_a * (size_t)max_nkappa_stride * (size_t)n_te;
                const double *pke = pk_pke + (size_t)slot_a * (size_t)max_nkappa_stride * (size_t)n_te;
                const int16_t *kap0p = pk_kappa0 + (size_t)slot_b * (size_t)max_nkappa_stride;
                const int16_t *kap1p = pk_kappa1 + (size_t)slot_b * (size_t)max_nkappa_stride;
                const double *pkdp = pk_pkd + (size_t)slot_b * (size_t)max_nkappa_stride * (size_t)n_te;
                const double *pkep = pk_pke + (size_t)slot_b * (size_t)max_nkappa_stride * (size_t)n_te;

                for (int ite = 0; ite < n_te; ite++) {
                    for (int i = 0; i < nkl; i++) {
                        qk[i] = 0.0;
                        dqk[i] = 0.0;
                    }
                    int t = -1;
                    int kl0 = -1;
                    int ipk = ite;
                    int j_kl_start = 0;
                    for (int i = 0; i < nkappa; i++) {
                        int k0_i = (int)kap0[i];
                        int k1_i = (int)kap1[i];
                        int kl = (pw_type == 0) ? fac2_get_l_from_kappa(k0_i) : fac2_get_l_from_kappa(k1_i);
                        if (kl != kl0) {
                            t++;
                            kl0 = kl;
                            if (!same_u) {
                                while (j_kl_start < nkappap) {
                                    int kl_p = (pw_type == 0) ? fac2_get_l_from_kappa((int)kap0p[j_kl_start])
                                                              : fac2_get_l_from_kappa((int)kap1p[j_kl_start]);
                                    if (kl_p >= kl) break;
                                    j_kl_start++;
                                }
                            }
                        }
                        if (same_u) {
                            double tot = pkd[ipk] + pke[ipk];
                            qk[t] += tot * tot;
                            dqk[t] += pkd[ipk] * pkd[ipk];
                        } else {
                            for (int j = j_kl_start; j < nkappap; j++) {
                                int k0_j = (int)kap0p[j];
                                int k1_j = (int)kap1p[j];
                                int kl_p = (pw_type == 0) ? fac2_get_l_from_kappa(k0_j)
                                                          : fac2_get_l_from_kappa(k1_j);
                                if (kl_p > kl) break;
                                if (k0_j == k0_i && k1_j == k1_i) {
                                    int ipkp = j * n_te + ite;
                                    qk[t] += (pkd[ipk] + pke[ipk]) * (pkdp[ipkp] + pkep[ipkp]);
                                    dqk[t] += pkd[ipk] * pkdp[ipkp];
                                    break;
                                }
                            }
                        }
                        ipk += n_te;
                    }

                    double r = (nkl > 0) ? qk[0] : 0.0;
                    double rd = (nkl > 0) ? dqk[0] : 0.0;
                    for (int i = 1; i < nkl; i++) {
                        r += qk[i];
                        rd += dqk[i];
                        int kl_prev = (int)pws_kl[i - 1];
                        int kl_curr = (int)pws_kl[i];
                        for (int j = kl_prev + 1; j < kl_curr; j++) {
                            double logj = ln_int[j];
                            double sv = 0.0;
                            fac2_uvip3p_np3_strided(nkl, pws_log_kl, qk, 1, 1, &logj, 1, &sv, 1);
                            r += sv;
                            fac2_uvip3p_np3_strided(nkl, pws_log_kl, dqk, 1, 1, &logj, 1, &sv, 1);
                            rd += sv;
                        }
                    }

                    double s = 0.0, b = 0.0;
                    if (topup > 0 && nklp > 0) {
                        if (dqk[nklp] != 0.0 && dqk[nklp - 1] != 0.0 && !isnan(dqk[nklp - 1])) {
                            if (type > 0) {
                                int tc = (ko2 > FAC2_CBMULT) ? FAC2_CBMULT : ko2;
                                double cb_val = cb_table[
                                    (((size_t)ite * (size_t)n_eg + (size_t)ie) * FAC2_CBMULT + (size_t)(tc - 1))
                                    * (size_t)pws_nkl + (size_t)nklp
                                ];
                                b = (cb_val > 0.0) ? cb_val : 0.0;
                            }
                        }
                        s = dqk[nklp] * b;
                        rq[ite][ie] = r + s;
                        drq[ite][ie] = rd + s;
                        if (topup > 1 && s != 0.0) {
                            s = pow(fabs(s / drq[ite][ie]), pborn);
                            if (ie < n_eg - 1 && s > xp[ite]) s = xp[ite];
                            else xp[ite] = s;
                            double d = drq[ite][ie] * (1.0 - s) + brq[ite][ie] * s;
                            rq[ite][ie] = rq[ite][ie] - drq[ite][ie] + d;
                            drq[ite][ie] = d;
                        }
                    } else {
                        rq[ite][ie] = r;
                        drq[ite][ie] = rd;
                    }
                }
            }
        }

        double *dst = rqe_uniq + (size_t)idx * rqe_stride;
        for (int ite = 0; ite < n_te; ite++) {
            for (int ie = 0; ie < n_eg1; ie++) {
                dst[ite * n_eg1 + ie] = rq[ite][ie];
            }
        }
        ty_uniq[idx] = (int32_t)type;
    }
}

static PyObject *py_compute_ce_radial_qktable_cuda(PyObject *self, PyObject *args) {
    int n_qk5, n_eg, n_te, pw_type, pws_nkl, max_nk_stride, topup, n_workers;
    int n_gos = 0;
    double pborn, xborn;
    int bf_bnk, bf_nk;
    double bf_bte, bf_bms, bf_te;
    unsigned long long p_bfk, p_bflk, p_bffk;
    unsigned long long p_pwskl, p_pwslogkl, p_tegrid, p_eg1, p_cb, p_lnf, p_lni;
    unsigned long long p_bkap, p_tk, p_tk0, p_tk1, p_tgos, p_gosg, p_gosx, p_gosspl;
    unsigned long long p_pkty, p_pknkl, p_pknk, p_pkk0, p_pkk1, p_pkd, p_pke;
    unsigned long long p_qkup, p_qkuq, p_rqe, p_ty;
    if (!PyArg_ParseTuple(
            args, "iiiiiiiddiidddKKKKKKKKKKKKKKKKKKKKKKKKKKKKi|iK",
            &n_qk5, &n_eg, &n_te, &pw_type, &pws_nkl, &max_nk_stride, &topup,
            &pborn, &xborn,
            &bf_bnk, &bf_nk, &bf_bte, &bf_bms, &bf_te, &p_bfk, &p_bflk, &p_bffk,
            &p_pwskl, &p_pwslogkl, &p_tegrid, &p_eg1, &p_cb, &p_lnf, &p_lni,
            &p_bkap, &p_tk, &p_tk0, &p_tk1, &p_tgos, &p_gosg, &p_gosx,
            &p_pkty, &p_pknkl, &p_pknk, &p_pkk0, &p_pkk1, &p_pkd, &p_pke,
            &p_qkup, &p_qkuq, &p_rqe, &p_ty, &n_workers,
            &n_gos, &p_gosspl
        )) {
        return NULL;
    }
    if (n_qk5 <= 0) Py_RETURN_NONE;
    Fac2BornFormView bf;
    bf.bnk = bf_bnk;
    bf.nk = bf_nk;
    bf.bte = bf_bte;
    bf.bms = bf_bms;
    bf.te = bf_te;
    bf.k = (const double *)(uintptr_t)p_bfk;
    bf.logk = (const double *)(uintptr_t)p_bflk;
    bf.fk = (const double *)(uintptr_t)p_bffk;

    int block = 64;
    if (n_gos > 0 && p_gosspl != 0) {
        int grid_g = (n_gos + block - 1) / block;
        kernel_precompute_gos_splines<<<grid_g, block>>>(
            n_gos,
            (const double *)(uintptr_t)p_gosg,
            (const double *)(uintptr_t)p_gosx,
            (double *)(uintptr_t)p_gosspl
        );
        if (check_cuda_launch("kernel_precompute_gos_splines") < 0) return NULL;
    }

    if (n_workers <= 0) n_workers = (n_qk5 < 16384) ? n_qk5 : 16384;
    int grid = (n_workers + block - 1) / block;
    kernel_ce_radial_qktable<<<grid, block>>>(
        n_qk5, n_eg, n_te, pw_type, pws_nkl, max_nk_stride,
        topup, pborn, xborn, bf,
        (const int32_t *)(uintptr_t)p_pwskl,
        (const double *)(uintptr_t)p_pwslogkl,
        (const double *)(uintptr_t)p_tegrid,
        (const double *)(uintptr_t)p_eg1,
        (const double *)(uintptr_t)p_cb,
        (const double *)(uintptr_t)p_lnf,
        (const double *)(uintptr_t)p_lni,
        (const int32_t *)(uintptr_t)p_bkap,
        (const int32_t *)(uintptr_t)p_tk,
        (const int32_t *)(uintptr_t)p_tk0,
        (const int32_t *)(uintptr_t)p_tk1,
        (const int32_t *)(uintptr_t)p_tgos,
        (const double *)(uintptr_t)p_gosspl,
        (const double *)(uintptr_t)p_gosx,
        (const int32_t *)(uintptr_t)p_pkty,
        (const int32_t *)(uintptr_t)p_pknkl,
        (const int32_t *)(uintptr_t)p_pknk,
        (const int16_t *)(uintptr_t)p_pkk0,
        (const int16_t *)(uintptr_t)p_pkk1,
        (const double *)(uintptr_t)p_pkd,
        (const double *)(uintptr_t)p_pke,
        (const int32_t *)(uintptr_t)p_qkup,
        (const int32_t *)(uintptr_t)p_qkuq,
        (double *)(uintptr_t)p_rqe,
        (int32_t *)(uintptr_t)p_ty,
        n_workers
    );
    if (check_cuda_launch("kernel_ce_radial_qktable") < 0) return NULL;
    Py_RETURN_NONE;
}

/* ============================================================================
 * Kernel 5: compute_bb_breit_syk_cuda & compute_ai_radial_pk_cuda
 * ============================================================================ */
__global__ void kernel_compute_bb_breit_syk(
    Fac2PotView pot,
    int n_bb_bsyk,
    int n_grid_yk,
    const int32_t * __restrict__ b_n,
    const int32_t * __restrict__ b_kappa,
    const double * __restrict__ b_energy,
    const int32_t * __restrict__ b_ilast,
    const int32_t * __restrict__ b_kv,
    const double * __restrict__ b_qr_norm,
    const double * __restrict__ b_large,
    const double * __restrict__ b_small,
    const int32_t * __restrict__ bsyk_a,
    const int32_t * __restrict__ bsyk_b,
    const int32_t * __restrict__ bsyk_m,
    double * __restrict__ bb_syk_tab,
    double * __restrict__ d_pool,
    int32_t * __restrict__ i_pool,
    int slot_len,
    int n_workers
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n_workers) return;
    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, (size_t)n_workers, (size_t)tid);
    int maxrp = pot.maxrp;

    for (int idx = tid; idx < n_bb_bsyk; idx += n_workers) {
        int ai = (int)bsyk_a[idx];
        int bi = (int)bsyk_b[idx];
        int m  = (int)bsyk_m[idx];

        Fac2OrbView oa;
        oa.n = (int)b_n[ai]; oa.kappa = (int)b_kappa[ai]; oa.kv = (int)b_kv[ai];
        oa.ilast = (int)b_ilast[ai]; oa.energy = b_energy[ai]; oa.qr_norm = b_qr_norm[ai];
        oa.large = b_large + (size_t)ai * (size_t)maxrp;
        oa.small = b_small + (size_t)ai * (size_t)maxrp;

        Fac2OrbView ob;
        ob.n = (int)b_n[bi]; ob.kappa = (int)b_kappa[bi]; ob.kv = (int)b_kv[bi];
        ob.ilast = (int)b_ilast[bi]; ob.energy = b_energy[bi]; ob.qr_norm = b_qr_norm[bi];
        ob.large = b_large + (size_t)bi * (size_t)maxrp;
        ob.small = b_small + (size_t)bi * (size_t)maxrp;

        fac2_breit_syk_to_buf(
            &pot, &sc, &oa, &ob, m, n_grid_yk,
            bb_syk_tab + (size_t)idx * (size_t)n_grid_yk
        );
    }
}

static PyObject *py_compute_bb_breit_syk_cuda(PyObject *self, PyObject *args) {
    PyObject *o_ints = NULL, *o_dbls = NULL, *o_ptrs = NULL;
    int n_bb_bsyk = 0, n_grid_yk = 0, slot_len = 0, n_workers = 0;
    unsigned long long p_bn, p_bkap, p_bene, p_bil, p_bkv, p_bqr, p_blrg, p_bsml;
    unsigned long long p_bsa, p_bsb, p_bsm, p_out, p_dpool, p_ipool;
    if (!PyArg_ParseTuple(
            args, "OOOiiKKKKKKKKKKKKKKii",
            &o_ints, &o_dbls, &o_ptrs, &n_bb_bsyk, &n_grid_yk,
            &p_bn, &p_bkap, &p_bene, &p_bil, &p_bkv, &p_bqr, &p_blrg, &p_bsml,
            &p_bsa, &p_bsb, &p_bsm, &p_out,
            &p_dpool, &p_ipool, &slot_len, &n_workers
        )) {
        return NULL;
    }
    if (n_bb_bsyk <= 0) Py_RETURN_NONE;
    Fac2PotView pot;
    if (parse_pot_view(o_ints, o_dbls, o_ptrs, &pot) < 0) return NULL;
    if (n_workers <= 0) n_workers = (n_bb_bsyk < 16384) ? n_bb_bsyk : 16384;
    int block = 64;
    int grid = (n_workers + block - 1) / block;
    kernel_compute_bb_breit_syk<<<grid, block>>>(
        pot, n_bb_bsyk, n_grid_yk,
        (const int32_t *)(uintptr_t)p_bn,
        (const int32_t *)(uintptr_t)p_bkap,
        (const double *)(uintptr_t)p_bene,
        (const int32_t *)(uintptr_t)p_bil,
        (const int32_t *)(uintptr_t)p_bkv,
        (const double *)(uintptr_t)p_bqr,
        (const double *)(uintptr_t)p_blrg,
        (const double *)(uintptr_t)p_bsml,
        (const int32_t *)(uintptr_t)p_bsa,
        (const int32_t *)(uintptr_t)p_bsb,
        (const int32_t *)(uintptr_t)p_bsm,
        (double *)(uintptr_t)p_out,
        (double *)(uintptr_t)p_dpool,
        (int32_t *)(uintptr_t)p_ipool,
        slot_len, n_workers
    );
    if (check_cuda_launch("kernel_compute_bb_breit_syk") < 0) return NULL;
    Py_RETURN_NONE;
}

__global__ void kernel_compute_bc_breit_syk(
    Fac2PotView pot,
    int n_bc_bsyk,
    int n_grid_yk,
    const int32_t * __restrict__ b_n,
    const int32_t * __restrict__ b_kappa,
    const double * __restrict__ b_energy,
    const int32_t * __restrict__ b_ilast,
    const int32_t * __restrict__ b_kv,
    const double * __restrict__ b_qr_norm,
    const double * __restrict__ b_large,
    const double * __restrict__ b_small,
    const int32_t * __restrict__ c_kappa,
    const double * __restrict__ c_energy,
    const int32_t * __restrict__ c_ilast,
    const int32_t * __restrict__ c_kv,
    const double * __restrict__ c_qr_norm,
    const double * __restrict__ c_large,
    const double * __restrict__ c_small,
    const int32_t * __restrict__ bc_b,
    const int32_t * __restrict__ bc_c,
    const int32_t * __restrict__ bc_m,
    double * __restrict__ cb_syk_tab,
    double * __restrict__ bc_syk_tab,
    double * __restrict__ d_pool,
    int32_t * __restrict__ i_pool,
    int slot_len,
    int n_workers
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n_workers) return;
    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, (size_t)n_workers, (size_t)tid);
    int maxrp = pot.maxrp;

    for (int idx = tid; idx < n_bc_bsyk; idx += n_workers) {
        int bi = (int)bc_b[idx];
        int ci = (int)bc_c[idx];
        int m  = (int)bc_m[idx];

        Fac2OrbView ob;
        ob.n = (int)b_n[bi]; ob.kappa = (int)b_kappa[bi]; ob.kv = (int)b_kv[bi];
        ob.ilast = (int)b_ilast[bi]; ob.energy = b_energy[bi]; ob.qr_norm = b_qr_norm[bi];
        ob.large = b_large + (size_t)bi * (size_t)maxrp;
        ob.small = b_small + (size_t)bi * (size_t)maxrp;

        Fac2OrbView oc;
        oc.n = 0; oc.kappa = (int)c_kappa[ci]; oc.kv = (int)c_kv[ci];
        oc.ilast = (int)c_ilast[ci]; oc.energy = c_energy[ci]; oc.qr_norm = c_qr_norm[ci];
        oc.large = c_large + (size_t)ci * (size_t)maxrp;
        oc.small = c_small + (size_t)ci * (size_t)maxrp;

        fac2_breit_syk_to_buf(
            &pot, &sc, &oc, &ob, m, n_grid_yk,
            cb_syk_tab + (size_t)idx * (size_t)n_grid_yk
        );
        fac2_breit_syk_to_buf(
            &pot, &sc, &ob, &oc, m, n_grid_yk,
            bc_syk_tab + (size_t)idx * (size_t)n_grid_yk
        );
    }
}

__global__ void kernel_ai_radial_pk(
    Fac2PotView pot,
    int n_pk,
    int n_eg,
    int n_bounds,
    int n_c,
    int max_kk,
    int max_rank,
    int n_grid_yk,
    int km_stride,
    int qed_br,
    int n_m_breit,
    const double * __restrict__ ln_fact,
    const double * __restrict__ bb_vk,
    const int32_t * __restrict__ bb_lookup_m1,
    const int32_t * __restrict__ bb_bsyk_luk,
    const double * __restrict__ bb_syk_tab,
    const int32_t * __restrict__ bc_bsyk_luk,
    const double * __restrict__ cb_syk_tab,
    const double * __restrict__ bc_syk_tab,
    const int32_t * __restrict__ b_n,
    const int32_t * __restrict__ b_kappa,
    const double * __restrict__ b_energy,
    const int32_t * __restrict__ b_ilast,
    const int32_t * __restrict__ b_kv,
    const double * __restrict__ b_qr_norm,
    const double * __restrict__ b_large,
    const double * __restrict__ b_small,
    const int32_t * __restrict__ c_kappa,
    const double * __restrict__ c_energy,
    const int32_t * __restrict__ c_ilast,
    const int32_t * __restrict__ c_kv,
    const double * __restrict__ c_qr_norm,
    const double * __restrict__ c_large,
    const double * __restrict__ c_small,
    const int32_t * __restrict__ ai_c_id_map,
    const int32_t * __restrict__ pk_k0,
    const int32_t * __restrict__ pk_k1,
    const int32_t * __restrict__ pk_kb,
    const int32_t * __restrict__ pk_kappaf,
    const int32_t * __restrict__ pk_k,
    double * __restrict__ ai_pk_out,
    double * __restrict__ d_pool,
    int32_t * __restrict__ i_pool,
    int slot_len,
    int n_workers
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n_workers) return;
    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, (size_t)n_workers, (size_t)tid);
    int maxrp = pot.maxrp;
    int n_jobs = n_pk * n_eg;

    for (int job = tid; job < n_jobs; job += n_workers) {
        int ip = job / n_eg;
        int ie = job % n_eg;
        int k0 = (int)pk_k0[ip];
        int k1 = (int)pk_k1[ip];
        int kb = (int)pk_kb[ip];
        int kappaf = (int)pk_kappaf[ip];
        int k = (int)pk_k[ip];
        int kk = k / 2;

        int kf_id = (int)ai_c_id_map[ie * km_stride + fac2_km_to_idx(kappaf)];
        if (kf_id < 0) {
            ai_pk_out[job] = 0.0;
            continue;
        }

        int j0 = 0, kl0 = 0, jf = 0, klf = 0, j1 = 0, kl1 = 0, jb = 0, klb = 0;
        fac2_get_jl_from_kappa((int)b_kappa[k0], &j0, &kl0);
        fac2_get_jl_from_kappa((int)c_kappa[kf_id], &jf, &klf);
        fac2_get_jl_from_kappa((int)b_kappa[k1], &j1, &kl1);
        fac2_get_jl_from_kappa((int)b_kappa[kb], &jb, &klb);

        if (qed_br == 0 && FAC2_ISODD((kl0 + klf + kl1 + klb) / 2)) {
            ai_pk_out[job] = 0.0;
            continue;
        }

        /* Exact match to SlaterTotal (radial.c:8860-8889): orb1=kf sets maxn=-1, then orb2=k1 and orb3=kb overwrite it */
        int maxn = fac2_imax((int)b_n[k1], (int)b_n[kb]);
        int do_breit = (qed_br < 0 || (maxn > 0 && maxn <= qed_br)) ? 1 : 0;

        Fac2OrbView of;
        of.n = 0; of.kappa = (int)c_kappa[kf_id]; of.kv = (int)c_kv[kf_id];
        of.ilast = (int)c_ilast[kf_id]; of.energy = c_energy[kf_id]; of.qr_norm = c_qr_norm[kf_id];
        of.large = c_large + (size_t)kf_id * (size_t)maxrp;
        of.small = c_small + (size_t)kf_id * (size_t)maxrp;

        Fac2OrbView o0;
        o0.n = (int)b_n[k0]; o0.kappa = (int)b_kappa[k0]; o0.kv = (int)b_kv[k0];
        o0.ilast = (int)b_ilast[k0]; o0.energy = b_energy[k0]; o0.qr_norm = b_qr_norm[k0];
        o0.large = b_large + (size_t)k0 * (size_t)maxrp;
        o0.small = b_small + (size_t)k0 * (size_t)maxrp;

        Fac2OrbView o1;
        o1.n = (int)b_n[k1]; o1.kappa = (int)b_kappa[k1]; o1.kv = (int)b_kv[k1];
        o1.ilast = (int)b_ilast[k1]; o1.energy = b_energy[k1]; o1.qr_norm = b_qr_norm[k1];
        o1.large = b_large + (size_t)k1 * (size_t)maxrp;
        o1.small = b_small + (size_t)k1 * (size_t)maxrp;

        Fac2OrbView ob;
        ob.n = (int)b_n[kb]; ob.kappa = (int)b_kappa[kb]; ob.kv = (int)b_kv[kb];
        ob.ilast = (int)b_ilast[kb]; ob.energy = b_energy[kb]; ob.qr_norm = b_qr_norm[kb];
        ob.large = b_large + (size_t)kb * (size_t)maxrp;
        ob.small = b_small + (size_t)kb * (size_t)maxrp;

        double sd = 0.0, se = 0.0;

        /* Direct term: Slater(&d, k0, kf, k1, kb, k/2, mode=0) + BreitNW */
        if (fac2_triangle(j0, j1, k) && fac2_triangle(jf, jb, k)) {
            double d = 0.0;
            if (FAC2_ISEVEN((kl0 + kl1) / 2 + kk) && FAC2_ISEVEN((klf + klb) / 2 + kk) &&
                kk < max_kk) {
                int a = (k0 <= k1) ? k0 : k1;
                int b = (k0 <= k1) ? k1 : k0;
                int bbs = (int)bb_lookup_m1[((a * n_bounds) + b) * max_kk + kk];
                if (bbs >= 0) {
                    fac2_integrate_fast_scalar(&pot, &sc, bb_vk + (size_t)bbs * (size_t)maxrp, 1, &of, &ob, 1, &d, n_grid_yk);
                }
            }
            if (do_breit && kk > 0) {
                d += fac2_ai_breit_nw_tables(
                    &pot, &sc, &o0, &of, &o1, &ob,
                    k0, kf_id, k1, kb,
                    kk, kl0, klf, kl1, klb, n_grid_yk,
                    n_bounds, n_c, n_m_breit, n_grid_yk,
                    bb_bsyk_luk, bb_syk_tab,
                    bc_bsyk_luk, cb_syk_tab, bc_syk_tab
                );
            }
            if (d != 0.0) {
                sd = d * fac2_reduced_cl(j0, k, j1, ln_fact) * fac2_reduced_cl(jf, k, jb, ln_fact);
            }
        }

        /* Exchange term: exact match to SlaterTotal (radial.c:9033 skips when k1 == kb!) */
        if (k1 != kb) {
            int tmin = fac2_imax(fac2_iabs(j0 - jb), fac2_iabs(jf - j1));
            int tmax = fac2_imin(fac2_imin(j0 + jb, jf + j1), max_rank);
            if (FAC2_ISODD(tmin)) tmin++;

            for (int tv = tmin; tv <= tmax; tv += 2) {
                int tk = tv / 2;
                double w6 = fac2_w6j(j0, j1, k, jf, jb, tv, ln_fact);
                if (fabs(w6) > FAC2_EPS30) {
                    double ev = 0.0;
                    if (FAC2_ISEVEN((kl0 + klb + tv) / 2) &&
                        FAC2_ISEVEN((klf + kl1 + tv) / 2) &&
                        tk < max_kk) {
                        int a = (k0 <= kb) ? k0 : kb;
                        int b = (k0 <= kb) ? kb : k0;
                        int bbs = (int)bb_lookup_m1[((a * n_bounds) + b) * max_kk + tk];
                        if (bbs >= 0) {
                            fac2_integrate_fast_scalar(&pot, &sc, bb_vk + (size_t)bbs * (size_t)maxrp, 1, &of, &o1, 1, &ev, n_grid_yk);
                        }
                    }
                    if (do_breit && tk > 0) {
                        ev += fac2_ai_breit_nw_tables(
                            &pot, &sc, &o0, &of, &ob, &o1,
                            k0, kf_id, kb, k1,
                            tk, kl0, klf, klb, kl1, n_grid_yk,
                            n_bounds, n_c, n_m_breit, n_grid_yk,
                            bb_bsyk_luk, bb_syk_tab,
                            bc_bsyk_luk, cb_syk_tab, bc_syk_tab
                        );
                    }
                    if (ev != 0.0) {
                        ev *= w6 * (k + 1.0)
                            * fac2_reduced_cl(j0, tv, jb, ln_fact)
                            * fac2_reduced_cl(jf, tv, j1, ln_fact);
                        if (FAC2_ISODD(tk + kk)) ev = -ev;
                        se += ev;
                    }
                }
            }
        }

        ai_pk_out[job] = sd + se;
    }
}

/* Deduplicated 5-tuple (a, b, d, kf_id, m_rank) AI radial evaluator (Slater + BreitNW) */
__global__ void kernel_ai_vrad(
    Fac2PotView pot,
    int n_vrad,
    int n_bounds,
    int n_c,
    int max_kk,
    int n_grid_yk,
    int qed_br,
    int n_m_breit,
    const double * __restrict__ bb_vk,
    const int32_t * __restrict__ bb_lookup_m1,
    const int32_t * __restrict__ bb_bsyk_luk,
    const double * __restrict__ bb_syk_tab,
    const int32_t * __restrict__ bc_bsyk_luk,
    const double * __restrict__ cb_syk_tab,
    const double * __restrict__ bc_syk_tab,
    const int32_t * __restrict__ b_n,
    const int32_t * __restrict__ b_kappa,
    const double * __restrict__ b_energy,
    const int32_t * __restrict__ b_ilast,
    const int32_t * __restrict__ b_kv,
    const double * __restrict__ b_qr_norm,
    const double * __restrict__ b_large,
    const double * __restrict__ b_small,
    const int32_t * __restrict__ c_kappa,
    const double * __restrict__ c_energy,
    const int32_t * __restrict__ c_ilast,
    const int32_t * __restrict__ c_kv,
    const double * __restrict__ c_qr_norm,
    const double * __restrict__ c_large,
    const double * __restrict__ c_small,
    const int32_t * __restrict__ vr_a,
    const int32_t * __restrict__ vr_b,
    const int32_t * __restrict__ vr_d,
    const int32_t * __restrict__ vr_kf,
    const int32_t * __restrict__ vr_m,
    double * __restrict__ vrad_tab,
    double * __restrict__ d_pool,
    int32_t * __restrict__ i_pool,
    int slot_len,
    int n_workers
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n_workers) return;
    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, (size_t)n_workers, (size_t)tid);
    int maxrp = pot.maxrp;

    for (int idx = tid; idx < n_vrad; idx += n_workers) {
        int a      = (int)vr_a[idx];
        int b      = (int)vr_b[idx];
        int d      = (int)vr_d[idx];
        int kf_id  = (int)vr_kf[idx];
        int m_rank = (int)vr_m[idx];

        int kl_a = fac2_get_l_from_kappa((int)b_kappa[a]);
        int kl_b = fac2_get_l_from_kappa((int)b_kappa[b]);
        int kl_d = fac2_get_l_from_kappa((int)b_kappa[d]);
        int kl_f = fac2_get_l_from_kappa((int)c_kappa[kf_id]);

        int maxn = fac2_imax((int)b_n[b], (int)b_n[d]);
        int do_breit = (qed_br < 0 || (maxn > 0 && maxn <= qed_br)) ? 1 : 0;

        Fac2OrbView of;
        of.n = 0; of.kappa = (int)c_kappa[kf_id]; of.kv = (int)c_kv[kf_id];
        of.ilast = (int)c_ilast[kf_id]; of.energy = c_energy[kf_id]; of.qr_norm = c_qr_norm[kf_id];
        of.large = c_large + (size_t)kf_id * (size_t)maxrp;
        of.small = c_small + (size_t)kf_id * (size_t)maxrp;

        Fac2OrbView od;
        od.n = (int)b_n[d]; od.kappa = (int)b_kappa[d]; od.kv = (int)b_kv[d];
        od.ilast = (int)b_ilast[d]; od.energy = b_energy[d]; od.qr_norm = b_qr_norm[d];
        od.large = b_large + (size_t)d * (size_t)maxrp;
        od.small = b_small + (size_t)d * (size_t)maxrp;

        double val = 0.0;
        if (FAC2_ISEVEN((kl_a + kl_b) / 2 + m_rank) &&
            FAC2_ISEVEN((kl_f + kl_d) / 2 + m_rank) &&
            m_rank < max_kk) {
            int ab_lo = (a <= b) ? a : b;
            int ab_hi = (a <= b) ? b : a;
            int bbs = (int)bb_lookup_m1[((ab_lo * n_bounds) + ab_hi) * max_kk + m_rank];
            if (bbs >= 0) {
                fac2_integrate_fast_scalar(
                    &pot, &sc, bb_vk + (size_t)bbs * (size_t)maxrp, 1,
                    &of, &od, 1, &val, n_grid_yk
                );
            }
        }
        if (do_breit && m_rank > 0) {
            Fac2OrbView oa;
            oa.n = (int)b_n[a]; oa.kappa = (int)b_kappa[a]; oa.kv = (int)b_kv[a];
            oa.ilast = (int)b_ilast[a]; oa.energy = b_energy[a]; oa.qr_norm = b_qr_norm[a];
            oa.large = b_large + (size_t)a * (size_t)maxrp;
            oa.small = b_small + (size_t)a * (size_t)maxrp;

            Fac2OrbView ob;
            ob.n = (int)b_n[b]; ob.kappa = (int)b_kappa[b]; ob.kv = (int)b_kv[b];
            ob.ilast = (int)b_ilast[b]; ob.energy = b_energy[b]; ob.qr_norm = b_qr_norm[b];
            ob.large = b_large + (size_t)b * (size_t)maxrp;
            ob.small = b_small + (size_t)b * (size_t)maxrp;

            val += fac2_ai_breit_nw_tables(
                &pot, &sc, &oa, &of, &ob, &od,
                a, kf_id, b, d,
                m_rank, kl_a, kl_f, kl_b, kl_d, n_grid_yk,
                n_bounds, n_c, n_m_breit, n_grid_yk,
                bb_bsyk_luk, bb_syk_tab,
                bc_bsyk_luk, cb_syk_tab, bc_syk_tab
            );
        }
        vrad_tab[idx] = val;
    }
}

/* Lightweight zero-scratch angular recoupling AI Pk kernel using deduplicated vrad_tab */
__global__ void kernel_ai_radial_pk_from_vrad(
    int n_pk,
    int n_eg,
    int max_rank,
    int km_stride,
    int qed_br,
    int64_t n_vrad,
    const double * __restrict__ ln_fact,
    const int32_t * __restrict__ b_kappa,
    const int32_t * __restrict__ c_kappa,
    const int32_t * __restrict__ ai_c_id_map,
    const int32_t * __restrict__ pk_k0,
    const int32_t * __restrict__ pk_k1,
    const int32_t * __restrict__ pk_kb,
    const int32_t * __restrict__ pk_kappaf,
    const int32_t * __restrict__ pk_k,
    const uint64_t * __restrict__ vrad_keys,
    const double * __restrict__ vrad_tab,
    double * __restrict__ ai_pk_out
) {
    int job = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int n_jobs = n_pk * n_eg;
    if (job >= n_jobs) return;

    int ip = job / n_eg;
    int ie = job % n_eg;
    int k0 = (int)pk_k0[ip];
    int k1 = (int)pk_k1[ip];
    int kb = (int)pk_kb[ip];
    int kappaf = (int)pk_kappaf[ip];
    int k = (int)pk_k[ip];
    int kk = k / 2;

    int kf_id = (int)ai_c_id_map[ie * km_stride + fac2_km_to_idx(kappaf)];
    if (kf_id < 0) {
        ai_pk_out[job] = 0.0;
        return;
    }

    int j0 = 0, kl0 = 0, jf = 0, klf = 0, j1 = 0, kl1 = 0, jb = 0, klb = 0;
    fac2_get_jl_from_kappa((int)b_kappa[k0], &j0, &kl0);
    fac2_get_jl_from_kappa((int)c_kappa[kf_id], &jf, &klf);
    fac2_get_jl_from_kappa((int)b_kappa[k1], &j1, &kl1);
    fac2_get_jl_from_kappa((int)b_kappa[kb], &jb, &klb);

    if (qed_br == 0 && FAC2_ISODD((kl0 + klf + kl1 + klb) / 2)) {
        ai_pk_out[job] = 0.0;
        return;
    }

    double sd = 0.0, se = 0.0;
    if (fac2_triangle(j0, j1, k) && fac2_triangle(jf, jb, k)) {
        uint64_t dk = fac2_pack_ai_vrad_key(k0, k1, kb, kf_id, kk);
        int64_t pos = fac2_bsearch_u64(vrad_keys, n_vrad, dk);
        double d = (pos >= 0) ? vrad_tab[pos] : 0.0;
        if (d != 0.0) {
            sd = d * fac2_reduced_cl(j0, k, j1, ln_fact) * fac2_reduced_cl(jf, k, jb, ln_fact);
        }
    }

    if (k1 != kb) {
        int tmin = fac2_imax(fac2_iabs(j0 - jb), fac2_iabs(jf - j1));
        int tmax = fac2_imin(fac2_imin(j0 + jb, jf + j1), max_rank);
        if (FAC2_ISODD(tmin)) tmin++;
        for (int tv = tmin; tv <= tmax; tv += 2) {
            int tk = tv / 2;
            double w6 = fac2_w6j(j0, j1, k, jf, jb, tv, ln_fact);
            if (fabs(w6) > FAC2_EPS30) {
                uint64_t ek = fac2_pack_ai_vrad_key(k0, kb, k1, kf_id, tk);
                int64_t pos = fac2_bsearch_u64(vrad_keys, n_vrad, ek);
                double ev = (pos >= 0) ? vrad_tab[pos] : 0.0;
                if (ev != 0.0) {
                    ev *= w6 * (k + 1.0)
                        * fac2_reduced_cl(j0, tv, jb, ln_fact)
                        * fac2_reduced_cl(jf, tv, j1, ln_fact);
                    if (FAC2_ISODD(tk + kk)) ev = -ev;
                    se += ev;
                }
            }
        }
    }

    ai_pk_out[job] = sd + se;
}

static PyObject *py_compute_ai_radial_pk_cuda(PyObject *self, PyObject *args) {
    PyObject *o_ints = NULL, *o_dbls = NULL, *o_ptrs = NULL;
    int n_pk, n_eg, n_bounds, max_kk, max_rank, n_grid_yk, km_stride, qed_br, slot_len, n_workers;
    int n_c = 0, n_m_breit = 0, n_bc_bsyk = 0, n_vrad = 0;
    unsigned long long p_lnf, p_bbvk, p_bbluk;
    unsigned long long p_bn, p_bkap, p_bene, p_bil, p_bkv, p_bqr, p_blrg, p_bsml;
    unsigned long long p_ckap, p_cene, p_cil, p_ckv, p_cqr, p_clrg, p_csml;
    unsigned long long p_cmap, p_pk0, p_pk1, p_pkb, p_pkf, p_pkk, p_out, p_dpool, p_ipool;
    unsigned long long p_bbbsluk = 0, p_bbsyktab = 0;
    unsigned long long p_bcbsluk = 0, p_bcb = 0, p_bcc = 0, p_bcm = 0, p_cbsyktab = 0, p_bcsyktab = 0;
    unsigned long long p_vrkeys = 0, p_vra = 0, p_vrb = 0, p_vrd = 0, p_vrkf = 0, p_vrm = 0, p_vrtab = 0;
    if (!PyArg_ParseTuple(
            args, "OOOiiiiiiiiKKKKKKKKKKKKKKKKKKKKKKKKKKKii|iiiKKKKKKKKiKKKKKKK",
            &o_ints, &o_dbls, &o_ptrs,
            &n_pk, &n_eg, &n_bounds, &max_kk, &max_rank, &n_grid_yk, &km_stride, &qed_br,
            &p_lnf, &p_bbvk, &p_bbluk,
            &p_bn, &p_bkap, &p_bene, &p_bil, &p_bkv, &p_bqr, &p_blrg, &p_bsml,
            &p_ckap, &p_cene, &p_cil, &p_ckv, &p_cqr, &p_clrg, &p_csml,
            &p_cmap, &p_pk0, &p_pk1, &p_pkb, &p_pkf, &p_pkk, &p_out,
            &p_dpool, &p_ipool, &slot_len, &n_workers,
            &n_c, &n_m_breit, &n_bc_bsyk,
            &p_bbbsluk, &p_bbsyktab,
            &p_bcbsluk, &p_bcb, &p_bcc, &p_bcm, &p_cbsyktab, &p_bcsyktab,
            &n_vrad, &p_vrkeys, &p_vra, &p_vrb, &p_vrd, &p_vrkf, &p_vrm, &p_vrtab
        )) {
        return NULL;
    }
    int n_jobs = n_pk * n_eg;
    if (n_jobs <= 0) Py_RETURN_NONE;
    Fac2PotView pot;
    if (parse_pot_view(o_ints, o_dbls, o_ptrs, &pot) < 0) return NULL;
    if (n_workers <= 0) n_workers = (n_jobs < 16384) ? n_jobs : 16384;
    int block = 64;

    if (qed_br != 0 && n_bc_bsyk > 0 && p_cbsyktab != 0 && p_bcsyktab != 0) {
        int n_wbc = (n_bc_bsyk < n_workers) ? n_bc_bsyk : n_workers;
        int grid_bc = (n_wbc + block - 1) / block;
        kernel_compute_bc_breit_syk<<<grid_bc, block>>>(
            pot, n_bc_bsyk, n_grid_yk,
            (const int32_t *)(uintptr_t)p_bn,
            (const int32_t *)(uintptr_t)p_bkap,
            (const double *)(uintptr_t)p_bene,
            (const int32_t *)(uintptr_t)p_bil,
            (const int32_t *)(uintptr_t)p_bkv,
            (const double *)(uintptr_t)p_bqr,
            (const double *)(uintptr_t)p_blrg,
            (const double *)(uintptr_t)p_bsml,
            (const int32_t *)(uintptr_t)p_ckap,
            (const double *)(uintptr_t)p_cene,
            (const int32_t *)(uintptr_t)p_cil,
            (const int32_t *)(uintptr_t)p_ckv,
            (const double *)(uintptr_t)p_cqr,
            (const double *)(uintptr_t)p_clrg,
            (const double *)(uintptr_t)p_csml,
            (const int32_t *)(uintptr_t)p_bcb,
            (const int32_t *)(uintptr_t)p_bcc,
            (const int32_t *)(uintptr_t)p_bcm,
            (double *)(uintptr_t)p_cbsyktab,
            (double *)(uintptr_t)p_bcsyktab,
            (double *)(uintptr_t)p_dpool,
            (int32_t *)(uintptr_t)p_ipool,
            slot_len, n_wbc
        );
        if (check_cuda_launch("kernel_compute_bc_breit_syk") < 0) return NULL;
    }

    if (n_vrad > 0 && p_vrkeys != 0 && p_vrtab != 0) {
        int n_wvr = (n_vrad < n_workers) ? n_vrad : n_workers;
        int grid_vr = (n_wvr + block - 1) / block;
        kernel_ai_vrad<<<grid_vr, block>>>(
            pot, n_vrad, n_bounds, n_c, max_kk, n_grid_yk, qed_br, n_m_breit,
            (const double *)(uintptr_t)p_bbvk,
            (const int32_t *)(uintptr_t)p_bbluk,
            (const int32_t *)(uintptr_t)p_bbbsluk,
            (const double *)(uintptr_t)p_bbsyktab,
            (const int32_t *)(uintptr_t)p_bcbsluk,
            (const double *)(uintptr_t)p_cbsyktab,
            (const double *)(uintptr_t)p_bcsyktab,
            (const int32_t *)(uintptr_t)p_bn,
            (const int32_t *)(uintptr_t)p_bkap,
            (const double *)(uintptr_t)p_bene,
            (const int32_t *)(uintptr_t)p_bil,
            (const int32_t *)(uintptr_t)p_bkv,
            (const double *)(uintptr_t)p_bqr,
            (const double *)(uintptr_t)p_blrg,
            (const double *)(uintptr_t)p_bsml,
            (const int32_t *)(uintptr_t)p_ckap,
            (const double *)(uintptr_t)p_cene,
            (const int32_t *)(uintptr_t)p_cil,
            (const int32_t *)(uintptr_t)p_ckv,
            (const double *)(uintptr_t)p_cqr,
            (const double *)(uintptr_t)p_clrg,
            (const double *)(uintptr_t)p_csml,
            (const int32_t *)(uintptr_t)p_vra,
            (const int32_t *)(uintptr_t)p_vrb,
            (const int32_t *)(uintptr_t)p_vrd,
            (const int32_t *)(uintptr_t)p_vrkf,
            (const int32_t *)(uintptr_t)p_vrm,
            (double *)(uintptr_t)p_vrtab,
            (double *)(uintptr_t)p_dpool,
            (int32_t *)(uintptr_t)p_ipool,
            slot_len, n_wvr
        );
        if (check_cuda_launch("kernel_ai_vrad") < 0) return NULL;

        int block_pk = 128;
        int grid_pk = (n_jobs + block_pk - 1) / block_pk;
        kernel_ai_radial_pk_from_vrad<<<grid_pk, block_pk>>>(
            n_pk, n_eg, max_rank, km_stride, qed_br, (int64_t)n_vrad,
            (const double *)(uintptr_t)p_lnf,
            (const int32_t *)(uintptr_t)p_bkap,
            (const int32_t *)(uintptr_t)p_ckap,
            (const int32_t *)(uintptr_t)p_cmap,
            (const int32_t *)(uintptr_t)p_pk0,
            (const int32_t *)(uintptr_t)p_pk1,
            (const int32_t *)(uintptr_t)p_pkb,
            (const int32_t *)(uintptr_t)p_pkf,
            (const int32_t *)(uintptr_t)p_pkk,
            (const uint64_t *)(uintptr_t)p_vrkeys,
            (const double *)(uintptr_t)p_vrtab,
            (double *)(uintptr_t)p_out
        );
        if (check_cuda_launch("kernel_ai_radial_pk_from_vrad") < 0) return NULL;
        Py_RETURN_NONE;
    }

    int grid = (n_workers + block - 1) / block;
    kernel_ai_radial_pk<<<grid, block>>>(
        pot, n_pk, n_eg, n_bounds, n_c, max_kk, max_rank, n_grid_yk, km_stride, qed_br, n_m_breit,
        (const double *)(uintptr_t)p_lnf,
        (const double *)(uintptr_t)p_bbvk,
        (const int32_t *)(uintptr_t)p_bbluk,
        (const int32_t *)(uintptr_t)p_bbbsluk,
        (const double *)(uintptr_t)p_bbsyktab,
        (const int32_t *)(uintptr_t)p_bcbsluk,
        (const double *)(uintptr_t)p_cbsyktab,
        (const double *)(uintptr_t)p_bcsyktab,
        (const int32_t *)(uintptr_t)p_bn,
        (const int32_t *)(uintptr_t)p_bkap,
        (const double *)(uintptr_t)p_bene,
        (const int32_t *)(uintptr_t)p_bil,
        (const int32_t *)(uintptr_t)p_bkv,
        (const double *)(uintptr_t)p_bqr,
        (const double *)(uintptr_t)p_blrg,
        (const double *)(uintptr_t)p_bsml,
        (const int32_t *)(uintptr_t)p_ckap,
        (const double *)(uintptr_t)p_cene,
        (const int32_t *)(uintptr_t)p_cil,
        (const int32_t *)(uintptr_t)p_ckv,
        (const double *)(uintptr_t)p_cqr,
        (const double *)(uintptr_t)p_clrg,
        (const double *)(uintptr_t)p_csml,
        (const int32_t *)(uintptr_t)p_cmap,
        (const int32_t *)(uintptr_t)p_pk0,
        (const int32_t *)(uintptr_t)p_pk1,
        (const int32_t *)(uintptr_t)p_pkb,
        (const int32_t *)(uintptr_t)p_pkf,
        (const int32_t *)(uintptr_t)p_pkk,
        (double *)(uintptr_t)p_out,
        (double *)(uintptr_t)p_dpool,
        (int32_t *)(uintptr_t)p_ipool,
        slot_len, n_workers
    );
    if (check_cuda_launch("kernel_ai_radial_pk") < 0) return NULL;
    Py_RETURN_NONE;
}

/* ============================================================================
 * Kernel 6: compute_rr_qktable_cuda (Stage-4.2 RR + CI E1 MultipoleRadialFR)
 * ============================================================================ */
__global__ void kernel_rr_multipole_fr(
    Fac2PotView pot,
    int n_mp,
    int gauge,
    int n_aw,
    int is_uta_aw,
    int n_te,
    const double * __restrict__ awgrid,
    const double * __restrict__ tegrid,
    const double * __restrict__ ln_fact,
    const int32_t * __restrict__ b_n,
    const int32_t * __restrict__ b_kappa,
    const double * __restrict__ b_energy,
    const int32_t * __restrict__ b_ilast,
    const int32_t * __restrict__ b_kv,
    const double * __restrict__ b_qr_norm,
    const double * __restrict__ b_large,
    const double * __restrict__ b_small,
    const int32_t * __restrict__ c_kappa,
    const double * __restrict__ c_energy,
    const int32_t * __restrict__ c_ilast,
    const int32_t * __restrict__ c_kv,
    const double * __restrict__ c_qr_norm,
    const double * __restrict__ c_large,
    const double * __restrict__ c_small,
    const int32_t * __restrict__ mp_kb,
    const int32_t * __restrict__ mp_cid,
    double * __restrict__ mp_val,
    double * __restrict__ d_pool,
    int32_t * __restrict__ i_pool,
    int slot_len,
    int n_workers
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n_workers) return;
    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, (size_t)n_workers, (size_t)tid);
    int maxrp = pot.maxrp;

    for (int idx = tid; idx < n_mp; idx += n_workers) {
        int kb  = (int)mp_kb[idx];
        int cid = (int)mp_cid[idx];

        Fac2OrbView ob;
        ob.n = (int)b_n[kb]; ob.kappa = (int)b_kappa[kb]; ob.kv = (int)b_kv[kb];
        ob.ilast = (int)b_ilast[kb]; ob.energy = b_energy[kb]; ob.qr_norm = b_qr_norm[kb];
        ob.large = b_large + (size_t)kb * (size_t)maxrp;
        ob.small = b_small + (size_t)kb * (size_t)maxrp;

        Fac2OrbView oc;
        oc.n = 0; oc.kappa = (int)c_kappa[cid]; oc.kv = (int)c_kv[cid];
        oc.ilast = (int)c_ilast[cid]; oc.energy = c_energy[cid]; oc.qr_norm = c_qr_norm[cid];
        oc.large = c_large + (size_t)cid * (size_t)maxrp;
        oc.small = c_small + (size_t)cid * (size_t)maxrp;

        double pt[16];
        for (int i = 0; i < n_aw; i++) pt[i] = 0.0;
        fac2_multipole_radial_fr_grid(
            &pot, &sc, -1, 0, &ob, &oc, gauge, n_aw, awgrid, is_uta_aw, ln_fact, pt
        );
        for (int ite = 0; ite < n_te; ite++) {
            double aw = FAC2_ALPHA * tegrid[ite];
            mp_val[(size_t)idx * (size_t)n_te + (size_t)ite] = fac2_multipole_radial_fr_eval(
                aw, -1, &ob, &oc, gauge, n_aw, awgrid, pt
            );
        }
    }
}

__global__ void kernel_rr_multipole_fr_batch(
    Fac2PotView pot,
    int n_mp_total,
    int gauge,
    int mp_te_stride,
    const double * __restrict__ ln_fact,
    const int32_t * __restrict__ b_n,
    const int32_t * __restrict__ b_kappa,
    const double * __restrict__ b_energy,
    const int32_t * __restrict__ b_ilast,
    const int32_t * __restrict__ b_kv,
    const double * __restrict__ b_qr_norm,
    const double * __restrict__ b_large,
    const double * __restrict__ b_small,
    const int32_t * __restrict__ c_kappa,
    const double * __restrict__ c_energy,
    const int32_t * __restrict__ c_ilast,
    const int32_t * __restrict__ c_kv,
    const double * __restrict__ c_qr_norm,
    const double * __restrict__ c_large,
    const double * __restrict__ c_small,
    const int32_t * __restrict__ mp_kb,
    const int32_t * __restrict__ mp_cid,
    const int32_t * __restrict__ mp_sb,
    const int32_t * __restrict__ sb_n_aw,
    const int32_t * __restrict__ sb_is_uta,
    const int32_t * __restrict__ sb_n_te,
    const double * __restrict__ sb_awgrid,
    const double * __restrict__ sb_tegrid,
    double * __restrict__ mp_val,
    double * __restrict__ d_pool,
    int32_t * __restrict__ i_pool,
    int slot_len,
    int n_workers
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n_workers) return;
    Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, (size_t)n_workers, (size_t)tid);
    int maxrp = pot.maxrp;

    for (int idx = tid; idx < n_mp_total; idx += n_workers) {
        int kb  = (int)mp_kb[idx];
        int cid = (int)mp_cid[idx];
        int sb  = (int)mp_sb[idx];
        int n_aw = (int)sb_n_aw[sb];
        int is_uta_aw = (int)sb_is_uta[sb];
        int n_te = (int)sb_n_te[sb];
        const double *awgrid = sb_awgrid + (size_t)sb * 16;
        const double *tegrid = sb_tegrid + (size_t)sb * (size_t)mp_te_stride;

        Fac2OrbView ob;
        ob.n = (int)b_n[kb]; ob.kappa = (int)b_kappa[kb]; ob.kv = (int)b_kv[kb];
        ob.ilast = (int)b_ilast[kb]; ob.energy = b_energy[kb]; ob.qr_norm = b_qr_norm[kb];
        ob.large = b_large + (size_t)kb * (size_t)maxrp;
        ob.small = b_small + (size_t)kb * (size_t)maxrp;

        Fac2OrbView oc;
        oc.n = 0; oc.kappa = (int)c_kappa[cid]; oc.kv = (int)c_kv[cid];
        oc.ilast = (int)c_ilast[cid]; oc.energy = c_energy[cid]; oc.qr_norm = c_qr_norm[cid];
        oc.large = c_large + (size_t)cid * (size_t)maxrp;
        oc.small = c_small + (size_t)cid * (size_t)maxrp;

        double pt[16];
        for (int i = 0; i < n_aw; i++) pt[i] = 0.0;
        fac2_multipole_radial_fr_grid(
            &pot, &sc, -1, 0, &ob, &oc, gauge, n_aw, awgrid, is_uta_aw, ln_fact, pt
        );
        for (int ite = 0; ite < n_te; ite++) {
            double aw = FAC2_ALPHA * tegrid[ite];
            mp_val[(size_t)idx * (size_t)mp_te_stride + (size_t)ite] = fac2_multipole_radial_fr_eval(
                aw, -1, &ob, &oc, gauge, n_aw, awgrid, pt
            );
        }
    }
}

__global__ void kernel_rr_qktable(
    int n_qk_uniq,
    int n_te,
    int n_eg,
    int mp_te_stride,
    const double * __restrict__ qk_pref,
    const int32_t * __restrict__ qk_nch,
    const int32_t * __restrict__ qk_mp_p,
    const int32_t * __restrict__ qk_mp_q,
    const double * __restrict__ mp_val,
    double * __restrict__ rqe_uniq
) {
    int job = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int n_jobs = n_qk_uniq * n_te * n_eg;
    if (job >= n_jobs) return;

    int ie  = job % n_eg;
    int tmp = job / n_eg;
    int ite = tmp % n_te;
    int iq  = tmp / n_te;

    int nch = (int)qk_nch[iq];
    double sum = 0.0;
    for (int ch = 0; ch < nch; ch++) {
        size_t off = ((size_t)iq * 3 + (size_t)ch) * (size_t)n_eg + (size_t)ie;
        int sl0 = (int)qk_mp_p[off];
        int sl1 = (int)qk_mp_q[off];
        if (sl0 >= 0 && sl1 >= 0) {
            double r0 = mp_val[(size_t)sl0 * (size_t)mp_te_stride + (size_t)ite];
            double r1 = mp_val[(size_t)sl1 * (size_t)mp_te_stride + (size_t)ite];
            sum += r0 * r1;
        }
    }
    rqe_uniq[job] = sum * qk_pref[iq];
}

static PyObject *py_compute_rr_qktable_cuda(PyObject *self, PyObject *args) {
    PyObject *o_ints = NULL, *o_dbls = NULL, *o_ptrs = NULL;
    int n_mp, n_qk_uniq, gauge, n_aw, is_uta_aw, n_te, n_eg, slot_len, n_workers;
    unsigned long long p_aw, p_te, p_lnf;
    unsigned long long p_bn, p_bkap, p_bene, p_bil, p_bkv, p_bqr, p_blrg, p_bsml;
    unsigned long long p_ckap, p_cene, p_cil, p_ckv, p_cqr, p_clrg, p_csml;
    unsigned long long p_mpkb, p_mpcid, p_mpval;
    unsigned long long p_qkpref, p_qknch, p_qkmpp, p_qkmpq, p_rqe;
    unsigned long long p_dpool, p_ipool;
    if (!PyArg_ParseTuple(
            args, "OOOiiiiiiiKKKKKKKKKKKKKKKKKKKKKKKKKKKKii",
            &o_ints, &o_dbls, &o_ptrs,
            &n_mp, &n_qk_uniq, &gauge, &n_aw, &is_uta_aw, &n_te, &n_eg,
            &p_aw, &p_te, &p_lnf,
            &p_bn, &p_bkap, &p_bene, &p_bil, &p_bkv, &p_bqr, &p_blrg, &p_bsml,
            &p_ckap, &p_cene, &p_cil, &p_ckv, &p_cqr, &p_clrg, &p_csml,
            &p_mpkb, &p_mpcid, &p_mpval,
            &p_qkpref, &p_qknch, &p_qkmpp, &p_qkmpq, &p_rqe,
            &p_dpool, &p_ipool, &slot_len, &n_workers
        )) {
        return NULL;
    }
    if (n_qk_uniq <= 0 || n_te <= 0 || n_eg <= 0) Py_RETURN_NONE;
    Fac2PotView pot;
    if (parse_pot_view(o_ints, o_dbls, o_ptrs, &pot) < 0) return NULL;
    int block = 64;
    if (n_mp > 0) {
        if (n_workers <= 0) n_workers = (n_mp < 16384) ? n_mp : 16384;
        int n_wmp = (n_mp < n_workers) ? n_mp : n_workers;
        int block_mp = (n_wmp <= 2560) ? 32 : block;
        int grid_mp = (n_wmp + block_mp - 1) / block_mp;
        kernel_rr_multipole_fr<<<grid_mp, block_mp>>>(
            pot, n_mp, gauge, n_aw, is_uta_aw, n_te,
            (const double *)(uintptr_t)p_aw,
            (const double *)(uintptr_t)p_te,
            (const double *)(uintptr_t)p_lnf,
            (const int32_t *)(uintptr_t)p_bn,
            (const int32_t *)(uintptr_t)p_bkap,
            (const double *)(uintptr_t)p_bene,
            (const int32_t *)(uintptr_t)p_bil,
            (const int32_t *)(uintptr_t)p_bkv,
            (const double *)(uintptr_t)p_bqr,
            (const double *)(uintptr_t)p_blrg,
            (const double *)(uintptr_t)p_bsml,
            (const int32_t *)(uintptr_t)p_ckap,
            (const double *)(uintptr_t)p_cene,
            (const int32_t *)(uintptr_t)p_cil,
            (const int32_t *)(uintptr_t)p_ckv,
            (const double *)(uintptr_t)p_cqr,
            (const double *)(uintptr_t)p_clrg,
            (const double *)(uintptr_t)p_csml,
            (const int32_t *)(uintptr_t)p_mpkb,
            (const int32_t *)(uintptr_t)p_mpcid,
            (double *)(uintptr_t)p_mpval,
            (double *)(uintptr_t)p_dpool,
            (int32_t *)(uintptr_t)p_ipool,
            slot_len, n_wmp
        );
        if (check_cuda_launch("kernel_rr_multipole_fr") < 0) return NULL;
    }

    int n_jobs = n_qk_uniq * n_te * n_eg;
    int block_qk = 128;
    int grid_qk = (n_jobs + block_qk - 1) / block_qk;
    kernel_rr_qktable<<<grid_qk, block_qk>>>(
        n_qk_uniq, n_te, n_eg, n_te,
        (const double *)(uintptr_t)p_qkpref,
        (const int32_t *)(uintptr_t)p_qknch,
        (const int32_t *)(uintptr_t)p_qkmpp,
        (const int32_t *)(uintptr_t)p_qkmpq,
        (const double *)(uintptr_t)p_mpval,
        (double *)(uintptr_t)p_rqe
    );
    if (check_cuda_launch("kernel_rr_qktable") < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *py_compute_rr_qktable_batch_cuda(PyObject *self, PyObject *args) {
    PyObject *o_ints = NULL, *o_dbls = NULL, *o_ptrs = NULL;
    PyObject *o_bptrs = NULL, *o_cptrs = NULL, *o_mptrs = NULL, *o_sbqks = NULL;
    int n_mp_total = 0, gauge = 0, mp_te_stride = 0, slot_len = 0, n_workers = 0;
    unsigned long long p_mpval = 0, p_dpool = 0, p_ipool = 0;
    if (!PyArg_ParseTuple(
            args, "OOOOOOKKKiiiiiO",
            &o_ints, &o_dbls, &o_ptrs,
            &o_bptrs, &o_cptrs, &o_mptrs,
            &p_mpval, &p_dpool, &p_ipool,
            &n_mp_total, &gauge, &mp_te_stride, &slot_len, &n_workers,
            &o_sbqks
        )) {
        return NULL;
    }
    unsigned long long p_bn, p_bkap, p_bene, p_bil, p_bkv, p_bqr, p_blrg, p_bsml;
    unsigned long long p_ckap, p_cene, p_cil, p_ckv, p_cqr, p_clrg, p_csml;
    unsigned long long p_lnf, p_mpkb, p_mpcid, p_mpsb, p_sbnaw, p_sbisuta, p_sbnte, p_sbaw, p_sbte;
    if (!PyArg_ParseTuple(o_bptrs, "KKKKKKKK", &p_bn, &p_bkap, &p_bene, &p_bil, &p_bkv, &p_bqr, &p_blrg, &p_bsml)) {
        return NULL;
    }
    if (!PyArg_ParseTuple(o_cptrs, "KKKKKKK", &p_ckap, &p_cene, &p_cil, &p_ckv, &p_cqr, &p_clrg, &p_csml)) {
        return NULL;
    }
    if (!PyArg_ParseTuple(
            o_mptrs, "KKKKKKKKK",
            &p_lnf, &p_mpkb, &p_mpcid, &p_mpsb, &p_sbnaw, &p_sbisuta, &p_sbnte, &p_sbaw, &p_sbte
        )) {
        return NULL;
    }
    Fac2PotView pot;
    if (parse_pot_view(o_ints, o_dbls, o_ptrs, &pot) < 0) return NULL;

    if (n_mp_total > 0) {
        if (n_workers <= 0) n_workers = (n_mp_total < 16384) ? n_mp_total : 16384;
        int n_wmp = (n_mp_total < n_workers) ? n_mp_total : n_workers;
        int block_mp = (n_wmp <= 2560) ? 32 : 64;
        int grid_mp = (n_wmp + block_mp - 1) / block_mp;
        kernel_rr_multipole_fr_batch<<<grid_mp, block_mp>>>(
            pot, n_mp_total, gauge, mp_te_stride,
            (const double *)(uintptr_t)p_lnf,
            (const int32_t *)(uintptr_t)p_bn,
            (const int32_t *)(uintptr_t)p_bkap,
            (const double *)(uintptr_t)p_bene,
            (const int32_t *)(uintptr_t)p_bil,
            (const int32_t *)(uintptr_t)p_bkv,
            (const double *)(uintptr_t)p_bqr,
            (const double *)(uintptr_t)p_blrg,
            (const double *)(uintptr_t)p_bsml,
            (const int32_t *)(uintptr_t)p_ckap,
            (const double *)(uintptr_t)p_cene,
            (const int32_t *)(uintptr_t)p_cil,
            (const int32_t *)(uintptr_t)p_ckv,
            (const double *)(uintptr_t)p_cqr,
            (const double *)(uintptr_t)p_clrg,
            (const double *)(uintptr_t)p_csml,
            (const int32_t *)(uintptr_t)p_mpkb,
            (const int32_t *)(uintptr_t)p_mpcid,
            (const int32_t *)(uintptr_t)p_mpsb,
            (const int32_t *)(uintptr_t)p_sbnaw,
            (const int32_t *)(uintptr_t)p_sbisuta,
            (const int32_t *)(uintptr_t)p_sbnte,
            (const double *)(uintptr_t)p_sbaw,
            (const double *)(uintptr_t)p_sbte,
            (double *)(uintptr_t)p_mpval,
            (double *)(uintptr_t)p_dpool,
            (int32_t *)(uintptr_t)p_ipool,
            slot_len, n_wmp
        );
        if (check_cuda_launch("kernel_rr_multipole_fr_batch") < 0) return NULL;
    }

    Py_ssize_t n_sb = PySequence_Size(o_sbqks);
    if (n_sb < 0) return NULL;
    const double *mp_val_base = (const double *)(uintptr_t)p_mpval;
    for (Py_ssize_t s = 0; s < n_sb; s++) {
        PyObject *item = PySequence_GetItem(o_sbqks, s);
        if (!item) return NULL;
        int n_qk_s = 0, n_te_s = 0, n_eg_s = 0, mp_off_s = 0;
        unsigned long long p_qkpref = 0, p_qknch = 0, p_qkmpp = 0, p_qkmpq = 0, p_rqe = 0;
        int ok = PyArg_ParseTuple(
            item, "iiiiKKKKK",
            &n_qk_s, &n_te_s, &n_eg_s, &mp_off_s,
            &p_qkpref, &p_qknch, &p_qkmpp, &p_qkmpq, &p_rqe
        );
        Py_DECREF(item);
        if (!ok) return NULL;
        int n_jobs = n_qk_s * n_te_s * n_eg_s;
        if (n_jobs <= 0) continue;
        int block_qk = 128;
        int grid_qk = (n_jobs + block_qk - 1) / block_qk;
        kernel_rr_qktable<<<grid_qk, block_qk>>>(
            n_qk_s, n_te_s, n_eg_s, mp_te_stride,
            (const double *)(uintptr_t)p_qkpref,
            (const int32_t *)(uintptr_t)p_qknch,
            (const int32_t *)(uintptr_t)p_qkmpp,
            (const int32_t *)(uintptr_t)p_qkmpq,
            mp_val_base + (size_t)mp_off_s * (size_t)mp_te_stride,
            (double *)(uintptr_t)p_rqe
        );
        if (check_cuda_launch("kernel_rr_qktable") < 0) return NULL;
    }
    Py_RETURN_NONE;
}

static PyMethodDef RadialCudaMethods[] = {
    {"solve_continua_cuda", py_solve_continua_cuda, METH_VARARGS, "Solve continuum Dirac orbitals on GPU."},
    {"compute_direct_slater_cuda", py_compute_direct_slater_cuda, METH_VARARGS, "Compute direct distorted-wave Slater integrals on GPU."},
    {"compute_exchange_yk_cuda", py_compute_exchange_yk_cuda, METH_VARARGS, "Compute bound-continuum exchange Yk/r tables on GPU."},
    {"compute_exchange_slater_cuda", py_compute_exchange_slater_cuda, METH_VARARGS, "Compute exchange distorted-wave Slater integrals on GPU."},
    {"compute_ce_radial_pk_cuda", py_compute_ce_radial_pk_cuda, METH_VARARGS, "Assemble CE partial-wave Pk tables on GPU."},
    {"compute_ce_radial_qktable_cuda", py_compute_ce_radial_qktable_cuda, METH_VARARGS, "Assemble CE QkTable with top-up and Born blend on GPU."},
    {"compute_bb_breit_syk_cuda", py_compute_bb_breit_syk_cuda, METH_VARARGS, "Precompute bound-bound BreitSYK table on GPU."},
    {"compute_ai_radial_pk_cuda", py_compute_ai_radial_pk_cuda, METH_VARARGS, "Compute AI radial Pk tables on GPU."},
    {"compute_rr_qktable_cuda", py_compute_rr_qktable_cuda, METH_VARARGS, "Compute RR/CI E1 MultipoleRadialFR and QkTable on GPU."},
    {"compute_rr_qktable_batch_cuda", py_compute_rr_qktable_batch_cuda, METH_VARARGS, "Compute multi-subband batched RR/CI E1 MultipoleRadialFR and QkTable on GPU."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef radialcudamodule = {
    PyModuleDef_HEAD_INIT,
    "_radial_cuda",
    "IEEE-754 float64 CUDA kernels for FAC distorted-wave & continuum radial physics.",
    -1,
    RadialCudaMethods
};

PyMODINIT_FUNC PyInit__radial_cuda(void) {
    return PyModule_Create(&radialcudamodule);
}
