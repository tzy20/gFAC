/*
 * fac2/_bridge.c — Zero-ASCII, zero-disk in-memory C bridge into live libfac.
 *
 * Compiled as a lightweight shared module (-shared -fPIC) without linking libfac.a;
 * symbols resolve directly against pfac.fac (loaded with RTLD_GLOBAL by fac2._loader),
 * guaranteeing a single shared global state with zero symbol duplication.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "consts.h"
#include "config.h"
#include "orbital.h"
#include "radial.h"
#include "coulomb.h"
#include "structure.h"
#include "transition.h"
#include "dbase.h"
#include "angular.h"
#include "recombination.h"
#include "excitation.h"
#include "ionization.h"
#include "interpolation.h"
#include "_radial_math.h"

/* External libfac symbols exported by pfac.fac */
extern int GroupExists(char *name);
extern double EGroundIon(int nele);
extern int OutOfERange(double e1, double e2, double de);
extern int GetTransitionGauge(void);
extern int GetTransitionMode(void);
extern double GetTransitionCut(void);
extern int FreeMultipoleArray(void);
extern int FreeBreitArray(void);
extern int FreeYkArray(void);
extern void LimitArrayRadial(int m, double n);
extern int GetMaxRank(void);
extern int SetAWGrid(int n, double awmin, double awmax);
extern int GetAWGrid(double **a);
extern int MultipoleRadialFRGrid(double **p, int m, int k1, int k2, int gauge);
extern double MultipoleRadialNR(int m, int k1, int k2, int gauge);
extern int AllocHamMem(HAMILTON *h, int dim, int nbasis);
extern void uvip3p_(int *np, int *nd, double *xd, double *yd, int *ni, double *xi, double *yi);
extern int OrbitalIndex(int n, int kappa, double e);
extern void CIRadialQkBasis0(int npar, double *yb, double x, double log_x);
extern double PartialOmega(int k0, double *r, int k);
extern int NProcMPI(void);
extern double d1mach_(int *i);
extern void cmultip_(
    double *drm1, double *drm2, double *dz, double *dwni, double *dwnf,
    int *lamb, int *lmin, int *lmax, double *drst, int *mode, int *ierr
);
extern int TRMultipoleUTA0(
    double *strength, TR_EXTRA *rx, int m, int kg0, int kg1, int kc0, int kc1,
    double te, int p1, int p2, int *ks, int *pk0, int *pk1
);
extern int IonizeStrengthUTA(double *qku, double *qkc, double *te, int b, int f);
static void ce_stencil_cache_clear(void);

static int parse_group_names(PyObject *seq, int **out_kg, int *out_ng) {
    if (!PySequence_Check(seq) || PyUnicode_Check(seq)) {
        PyErr_SetString(PyExc_TypeError, "group_names must be a sequence of strings");
        return -1;
    }
    Py_ssize_t n = PySequence_Size(seq);
    if (n <= 0) {
        PyErr_SetString(PyExc_ValueError, "group_names must be non-empty");
        return -1;
    }
    int *kg = (int *)malloc(sizeof(int) * (size_t)n);
    if (!kg) {
        PyErr_NoMemory();
        return -1;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *item = PySequence_GetItem(seq, i);
        if (!item || !PyUnicode_Check(item)) {
            Py_XDECREF(item);
            free(kg);
            PyErr_SetString(PyExc_TypeError, "each group name must be a string");
            return -1;
        }
        const char *name = PyUnicode_AsUTF8(item);
        if (!name) {
            Py_DECREF(item);
            free(kg);
            return -1;
        }
        int idx = GroupExists((char *)name);
        Py_DECREF(item);
        if (idx < 0) {
            free(kg);
            PyErr_Format(PyExc_ValueError, "FAC config group '%s' does not exist", name);
            return -1;
        }
        kg[i] = idx;
    }
    *out_kg = kg;
    *out_ng = (int)n;
    return 0;
}

static void format_full_shell_sig(const CONFIG *cfg, char *buf, size_t bufsz) {
    /*
     * Exact lossless relativistic subshell occupation signature (innermost -> outermost).
     * Never omits closed subshells, eliminating FAC's sname/rname closed-shell collisions.
     * Format: "n,kappa:nq;..." (e.g. "1,-1:2;2,-1:2;2,1:2;2,-2:4"), or "bare" for 0 electrons.
     */
    size_t pos = 0;
    buf[0] = '\0';
    if (!cfg) return;
    if (cfg->n_electrons == 0 || cfg->n_shells <= 0 || !cfg->shells) {
        if (cfg->n_electrons == 0) {
            snprintf(buf, bufsz, "bare");
        }
        return;
    }
    for (int s = cfg->n_shells - 1; s >= 0; s--) {
        int written = snprintf(
            buf + pos,
            (pos < bufsz) ? (bufsz - pos) : 0,
            "%s%d,%d:%d",
            (pos > 0) ? ";" : "",
            cfg->shells[s].n,
            cfg->shells[s].kappa,
            cfg->shells[s].nq
        );
        if (written < 0) break;
        pos += (size_t)written;
        if (pos >= bufsz) {
            buf[bufsz - 1] = '\0';
            break;
        }
    }
}

static void disable_radial_flt_caches(void) {
    /* Upstream libfac's GetYk (radial.c:10782-10900) and BreitSYK (radial.c:9787-9834)
     * return float64 on cache miss and float32 FLTARY on cache hit, causing a ~3.3e-10 Ha
     * OpenMP thread-scheduling race in ConstructHamilton. Disabling yk_array (0) and
     * xbreit_array[0..4] (20..24) while keeping 64-bit slater_array & breit_array active
     * makes H[i,j] 100% pure float64 and bit-reproducible across all OMP_NUM_THREADS. */
    FreeYkArray();
    FreeBreitArray();
    LimitArrayRadial(0, 0.0);
    for (int xb = 20; xb <= 24; xb++) {
        LimitArrayRadial(xb, 0.0);
    }
}

static void restore_radial_flt_caches(void) {
    LimitArrayRadial(0, -1.0);
    for (int xb = 20; xb <= 24; xb++) {
        LimitArrayRadial(xb, -1.0);
    }
}

static inline void sync_fac_omp_threads(void) {
    if (MPIReady()) {
        ResetWidMPI();
    }
}

/*
 * construct_hamiltons(group_names) -> (nlevels_before, blocks)
 *   blocks: list of dicts {isym, iham, pj, parity, two_j, dim, n_basis, packed_upper_bytes}
 */
static PyObject *py_construct_hamiltons(PyObject *self, PyObject *args) {
    sync_fac_omp_threads();
    PyObject *seq = NULL;
    if (!PyArg_ParseTuple(args, "O", &seq)) return NULL;

    int *kg = NULL;
    int ng = 0;
    if (parse_group_names(seq, &kg, &ng) < 0) return NULL;

    /* Partition groups into DLA (n_csfs > 0) vs UTA / bare-UTA (n_csfs == 0) */
    int *kg_dla = (int *)malloc(sizeof(int) * (size_t)ng);
    if (!kg_dla) {
        free(kg);
        return PyErr_NoMemory();
    }
    int ngs = 0;
    for (int i = 0; i < ng; i++) {
        CONFIG_GROUP *g = GetGroup(kg[i]);
        if (g && g->n_csfs > 0) {
            kg_dla[ngs++] = kg[i];
        }
    }
    free(kg);

    int nlev0 = GetNumLevels();
    if (ngs > 0) {
        AddToULevels(ngs, kg_dla);
    }

    PyObject *blocks = PyList_New(0);
    if (!blocks) {
        free(kg_dla);
        return NULL;
    }

    if (ngs == 0) {
        free(kg_dla);
        PyObject *ret = Py_BuildValue("(iO)", nlev0, blocks);
        Py_DECREF(blocks);
        return ret;
    }

    disable_radial_flt_caches();
    for (int isym = 0; isym < MAX_SYMMETRIES; isym++) {
        HAMILTON *h = GetHamilton(isym);
        int k = ConstructHamilton(isym, ngs, ngs, kg_dla, 0, NULL, 111);
        h = GetHamilton(isym);
        h->orig_dim = h->dim;
        h->exp_dim = 0;
        if (k < 0 || h->dim <= 0) {
            AllocHamMem(h, -1, -1);
            AllocHamMem(h, 0, 0);
            continue;
        }
        if (h->dim != h->n_basis) {
            restore_radial_flt_caches();
            free(kg_dla);
            Py_DECREF(blocks);
            PyErr_Format(
                PyExc_RuntimeError,
                "gfac expects full CI blocks (dim == n_basis), got dim=%d n_basis=%d at isym=%d",
                h->dim, h->n_basis, isym
            );
            return NULL;
        }
        if (h->hsp != NULL) {
            restore_radial_flt_caches();
            free(kg_dla);
            Py_DECREF(blocks);
            PyErr_Format(
                PyExc_RuntimeError,
                "gfac expects dense packed h->hamilton (h->hsp == NULL) at isym=%d",
                isym
            );
            return NULL;
        }

        int par = 0, two_j = 0;
        DecodePJ(h->pj, &par, &two_j);
        size_t n_pack = ((size_t)h->dim * ((size_t)h->dim + 1)) / 2;
        PyObject *hbytes = PyBytes_FromStringAndSize(
            (const char *)h->hamilton, (Py_ssize_t)(n_pack * sizeof(double))
        );
        if (!hbytes) {
            restore_radial_flt_caches();
            free(kg_dla);
            Py_DECREF(blocks);
            return NULL;
        }
        PyObject *item = Py_BuildValue(
            "{s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:O}",
            "isym", isym,
            "iham", h->iham,
            "pj", h->pj,
            "parity", par,
            "two_j", two_j,
            "dim", h->dim,
            "n_basis", h->n_basis,
            "packed_upper", hbytes
        );
        Py_DECREF(hbytes);
        if (!item) {
            restore_radial_flt_caches();
            free(kg_dla);
            Py_DECREF(blocks);
            return NULL;
        }
        if (PyList_Append(blocks, item) < 0) {
            Py_DECREF(item);
            restore_radial_flt_caches();
            free(kg_dla);
            Py_DECREF(blocks);
            return NULL;
        }
        Py_DECREF(item);
    }
    restore_radial_flt_caches();

    free(kg_dla);
    PyObject *ret = Py_BuildValue("(iO)", nlev0, blocks);
    Py_DECREF(blocks);
    return ret;
}

/*
 * commit_eigen_and_extract_levels(nlev0, group_names, eigen_blocks) -> (levels_dict, mixing_blocks)
 *   eigen_blocks: sequence of (isym, evals_bytes, evecs_rowmajor_bytes) sorted by ascending isym
 *     evals_bytes: dim float64 in Hartree
 *     evecs_rowmajor_bytes: (dim, n_basis) float64 where row i is eigenvector i over 0..n_basis-1
 */
static PyObject *py_commit_eigen_and_extract_levels(PyObject *self, PyObject *args) {
    int nlev0 = 0;
    PyObject *seq_groups = NULL;
    PyObject *seq_eigs = NULL;
    if (!PyArg_ParseTuple(args, "iOO", &nlev0, &seq_groups, &seq_eigs)) return NULL;

    int *kg = NULL;
    int ng = 0;
    if (parse_group_names(seq_groups, &kg, &ng) < 0) return NULL;

    int *kg_dla = (int *)malloc(sizeof(int) * (size_t)ng);
    int *kg_uta = (int *)malloc(sizeof(int) * (size_t)ng);
    if (!kg_dla || !kg_uta) {
        free(kg_dla); free(kg_uta); free(kg);
        return PyErr_NoMemory();
    }
    int ngs = 0, ngu = 0;
    for (int i = 0; i < ng; i++) {
        CONFIG_GROUP *g = GetGroup(kg[i]);
        if (g && g->n_csfs == 0) {
            kg_uta[ngu++] = kg[i];
        } else {
            kg_dla[ngs++] = kg[i];
        }
    }
    free(kg);

    Py_ssize_t nblk = PySequence_Size(seq_eigs);
    if (nblk < 0) {
        free(kg_dla); free(kg_uta);
        return NULL;
    }

    /* Sequential commit in deterministic ascending symmetry order — eliminates #835 OMP race */
    for (Py_ssize_t b = 0; b < nblk; b++) {
        PyObject *tup = PySequence_GetItem(seq_eigs, b);
        if (!tup) {
            free(kg_dla); free(kg_uta);
            return NULL;
        }
        int isym = 0;
        Py_buffer evals_buf, evecs_buf;
        if (!PyArg_ParseTuple(tup, "iy*y*", &isym, &evals_buf, &evecs_buf)) {
            Py_DECREF(tup);
            free(kg_dla); free(kg_uta);
            return NULL;
        }
        HAMILTON *h = GetHamilton(isym);
        int dim = h->dim;
        int nbasis = h->n_basis;
        size_t want_w = (size_t)dim * sizeof(double);
        size_t want_v = (size_t)dim * (size_t)nbasis * sizeof(double);
        if (dim <= 0 || !h->mixing || (size_t)evals_buf.len != want_w || (size_t)evecs_buf.len != want_v) {
            PyBuffer_Release(&evals_buf);
            PyBuffer_Release(&evecs_buf);
            Py_DECREF(tup);
            free(kg_dla); free(kg_uta);
            PyErr_Format(
                PyExc_ValueError,
                "Invalid eigen buffer size for isym=%d (dim=%d, nbasis=%d, got w=%zd v=%zd)",
                isym, dim, nbasis, evals_buf.len, evecs_buf.len
            );
            return NULL;
        }
        memcpy(h->mixing, evals_buf.buf, want_w);
        memcpy(h->mixing + dim, evecs_buf.buf, want_v);
        PyBuffer_Release(&evals_buf);
        PyBuffer_Release(&evecs_buf);
        Py_DECREF(tup);

        if (AddToLevels(h, 0, kg_dla) < 0) {
            free(kg_dla); free(kg_uta);
            PyErr_Format(PyExc_RuntimeError, "AddToLevels failed for isym=%d", isym);
            return NULL;
        }
    }

    if (ngu > 0) {
        if (AddToLevels(NULL, ngu, kg_uta) < 0) {
            free(kg_dla); free(kg_uta);
            PyErr_SetString(PyExc_RuntimeError, "AddToLevels(NULL) failed for UTA groups");
            return NULL;
        }
    }

    SortLevels(nlev0, -1, 0);

    for (int isym = 0; isym < MAX_SYMMETRIES; isym++) {
        HAMILTON *h = GetHamilton(isym);
        AllocHamMem(h, -1, -1);
        AllocHamMem(h, 0, 0);
        h->perturb_iter = 0;
    }
    free(kg_dla);
    free(kg_uta);

    int ntot = GetNumLevels();
    int nnew = ntot - nlev0;
    if (nnew < 0) nnew = 0;

    int nhams = 0;
    SHAMILTON *hams = GetSHamilton(&nhams);
    for (int gid = nlev0; gid < ntot; gid++) {
        LEVEL *lv = GetLevel(gid);
        if (!lv) continue;
        lv->slev = gid;
        if (lv->n_basis > 0 && lv->iham >= 0 && lv->iham < nhams && hams[lv->iham].levs) {
            hams[lv->iham].levs[lv->ilev] = lv;
        }
    }

    /* Allocate level metadata buffers */
    int32_t *a_fac_id = (int32_t *)malloc(sizeof(int32_t) * (size_t)(nnew > 0 ? nnew : 1));
    int32_t *a_nele = (int32_t *)malloc(sizeof(int32_t) * (size_t)(nnew > 0 ? nnew : 1));
    int32_t *a_par = (int32_t *)malloc(sizeof(int32_t) * (size_t)(nnew > 0 ? nnew : 1));
    int32_t *a_twoj = (int32_t *)malloc(sizeof(int32_t) * (size_t)(nnew > 0 ? nnew : 1));
    int32_t *a_iham = (int32_t *)malloc(sizeof(int32_t) * (size_t)(nnew > 0 ? nnew : 1));
    int32_t *a_ilev_ham = (int32_t *)malloc(sizeof(int32_t) * (size_t)(nnew > 0 ? nnew : 1));
    int32_t *a_nout = (int32_t *)malloc(sizeof(int32_t) * (size_t)(nnew > 0 ? nnew : 1));
    uint8_t *a_is_uta = (uint8_t *)calloc((size_t)(nnew > 0 ? nnew : 1), sizeof(uint8_t));
    double *a_energy = (double *)malloc(sizeof(double) * (size_t)(nnew > 0 ? nnew : 1));
    double *a_gstat = (double *)malloc(sizeof(double) * (size_t)(nnew > 0 ? nnew : 1));
    PyObject *l_sigs = PyList_New(nnew);
    PyObject *l_gnames = PyList_New(nnew);

    if (!a_fac_id || !a_nele || !a_par || !a_twoj || !a_iham || !a_ilev_ham ||
        !a_nout || !a_is_uta || !a_energy || !a_gstat || !l_sigs || !l_gnames) {
        free(a_fac_id); free(a_nele); free(a_par); free(a_twoj);
        free(a_iham); free(a_ilev_ham); free(a_nout); free(a_is_uta); free(a_energy); free(a_gstat);
        Py_XDECREF(l_sigs); Py_XDECREF(l_gnames);
        return PyErr_NoMemory();
    }

    /* Track which DLA ihams appear in this structure call */
    int *iham_seen = (int *)calloc((size_t)(nhams > 0 ? nhams : 1), sizeof(int));
    if (!iham_seen) {
        free(a_fac_id); free(a_nele); free(a_par); free(a_twoj);
        free(a_iham); free(a_ilev_ham); free(a_nout); free(a_is_uta); free(a_energy); free(a_gstat);
        Py_DECREF(l_sigs); Py_DECREF(l_gnames);
        return PyErr_NoMemory();
    }

    double e0_ha = 0.0;
    int have_e0 = 0;
    char sigbuf[512];

    for (int idx = 0; idx < nnew; idx++) {
        int gid = nlev0 + idx;
        LEVEL *lev = GetLevel(gid);
        if (!have_e0 || lev->energy < e0_ha) {
            e0_ha = lev->energy;
            have_e0 = 1;
        }
        a_fac_id[idx] = gid;
        a_nele[idx] = lev->nele;
        a_energy[idx] = lev->energy;

        int par = 0, two_j = 0;
        double g_val = 1.0;
        int n_out = 0;
        const char *gname = "";
        sigbuf[0] = '\0';

        if (lev->n_basis > 0) {
            DecodePJ(lev->pj, &par, &two_j);
            g_val = (double)(two_j + 1);
            a_iham[idx] = lev->iham;
            a_ilev_ham[idx] = lev->ilev;
            a_is_uta[idx] = 0;
            if (lev->iham >= 0 && lev->iham < nhams) {
                iham_seen[lev->iham] = 1;
            }
            SYMMETRY *sym = GetSymmetry(lev->pj);
            if (sym && lev->pb >= 0) {
                STATE *st = (STATE *)ArrayGet(&(sym->states), lev->pb);
                if (st && st->kgroup >= 0) {
                    CONFIG_GROUP *grp = GetGroup(st->kgroup);
                    if (grp) {
                        gname = grp->name;
                        CONFIG *cfg = (CONFIG *)ArrayGet(&(grp->cfg_list), st->kcfg);
                        if (cfg) {
                            format_full_shell_sig(cfg, sigbuf, sizeof(sigbuf));
                            if (cfg->n_shells > 0 && cfg->shells) {
                                n_out = cfg->shells[0].n;
                            }
                        }
                    }
                }
            }
            if (lev->nele == 0 && sigbuf[0] == '\0') {
                snprintf(sigbuf, sizeof(sigbuf), "bare");
            }
        } else {
            /* Relativistic configuration-average UTA state (or bare UTA state) */
            par = (lev->pj < 0) ? 0 : (lev->pj & 1);
            two_j = (lev->ilev >= 0) ? lev->ilev : 0;
            g_val = (double)(two_j + 1);
            a_iham[idx] = -1;
            a_ilev_ham[idx] = lev->pb;
            a_is_uta[idx] = (lev->nele > 0) ? 1 : 0;
            CONFIG_GROUP *grp = GetGroup(lev->iham);
            if (grp) {
                gname = grp->name;
                CONFIG *cfg = GetConfigFromGroup(lev->iham, lev->pb);
                if (cfg) {
                    format_full_shell_sig(cfg, sigbuf, sizeof(sigbuf));
                    if (cfg->n_shells > 0 && cfg->shells) {
                        n_out = cfg->shells[0].n;
                    }
                    if (fabs(cfg->sweight) > 0.0) {
                        g_val = fabs(cfg->sweight);
                    }
                }
            }
            if (lev->nele == 0) {
                par = 0;
                two_j = 0;
                g_val = 1.0;
                if (sigbuf[0] == '\0') snprintf(sigbuf, sizeof(sigbuf), "bare");
            }
        }

        a_par[idx] = par;
        a_twoj[idx] = two_j;
        a_gstat[idx] = g_val;
        a_nout[idx] = n_out;
        PyList_SET_ITEM(l_sigs, idx, PyUnicode_FromString(sigbuf));
        PyList_SET_ITEM(l_gnames, idx, PyUnicode_FromString(gname));
    }

    /*
     * Reconstruct post-AddToLevels/SortLevels mixing matrix C_iham (nbasis x nlevs)
     * directly from LEVEL.ibasis & LEVEL.mixing so downstream GPU GEMM matches FAC's
     * exact column permutation (lev->ilev) and mix_cut normalization.
     */
    PyObject *mix_dict = PyDict_New();
    if (!mix_dict) {
        free(iham_seen);
        free(a_fac_id); free(a_nele); free(a_par); free(a_twoj);
        free(a_iham); free(a_ilev_ham); free(a_nout); free(a_is_uta); free(a_energy); free(a_gstat);
        Py_DECREF(l_sigs); Py_DECREF(l_gnames);
        return NULL;
    }

    for (int ih = 0; ih < nhams; ih++) {
        if (!iham_seen[ih]) continue;
        SHAMILTON *hs = &hams[ih];
        int nb = hs->nbasis;
        int nl = hs->nlevs;
        if (nb <= 0 || nl <= 0) continue;

        double *cmat = (double *)calloc((size_t)nb * (size_t)nl, sizeof(double));
        int32_t *gids = (int32_t *)malloc(sizeof(int32_t) * (size_t)nl);
        double *ens = (double *)malloc(sizeof(double) * (size_t)nl);
        if (!cmat || !gids || !ens) {
            free(cmat); free(gids); free(ens);
            Py_DECREF(mix_dict);
            free(iham_seen);
            free(a_fac_id); free(a_nele); free(a_par); free(a_twoj);
            free(a_iham); free(a_ilev_ham); free(a_nout); free(a_is_uta); free(a_energy); free(a_gstat);
            Py_DECREF(l_sigs); Py_DECREF(l_gnames);
            return PyErr_NoMemory();
        }
        for (int j = 0; j < nl; j++) {
            gids[j] = -1;
            ens[j] = 0.0;
        }
        for (int idx = 0; idx < nnew; idx++) {
            if (a_iham[idx] != ih) continue;
            int col = a_ilev_ham[idx];
            if (col < 0 || col >= nl) continue;
            int gid = a_fac_id[idx];
            LEVEL *lev = GetLevel(gid);
            gids[col] = gid;
            ens[col] = lev->energy;
            for (int t = 0; t < lev->n_basis; t++) {
                int row = lev->ibasis[t];
                if (row >= 0 && row < nb) {
                    cmat[(size_t)row * (size_t)nl + (size_t)col] = lev->mixing[t];
                }
            }
        }
        int par = 0, two_j = 0;
        DecodePJ(hs->pj, &par, &two_j);
        PyObject *cbytes = PyBytes_FromStringAndSize((const char *)cmat, (Py_ssize_t)((size_t)nb * (size_t)nl * sizeof(double)));
        PyObject *gbytes = PyBytes_FromStringAndSize((const char *)gids, (Py_ssize_t)((size_t)nl * sizeof(int32_t)));
        PyObject *ebytes = PyBytes_FromStringAndSize((const char *)ens, (Py_ssize_t)((size_t)nl * sizeof(double)));
        free(cmat); free(gids); free(ens);
        if (!cbytes || !gbytes || !ebytes) {
            Py_XDECREF(cbytes); Py_XDECREF(gbytes); Py_XDECREF(ebytes);
            Py_DECREF(mix_dict);
            free(iham_seen);
            free(a_fac_id); free(a_nele); free(a_par); free(a_twoj);
            free(a_iham); free(a_ilev_ham); free(a_nout); free(a_is_uta); free(a_energy); free(a_gstat);
            Py_DECREF(l_sigs); Py_DECREF(l_gnames);
            return NULL;
        }
        PyObject *entry = Py_BuildValue(
            "{s:i,s:i,s:i,s:i,s:i,s:O,s:O,s:O}",
            "iham", ih,
            "parity", par,
            "two_j", two_j,
            "nbasis", nb,
            "nlevs", nl,
            "C_bytes", cbytes,
            "fac_ids_bytes", gbytes,
            "energy_ha_bytes", ebytes
        );
        Py_DECREF(cbytes); Py_DECREF(gbytes); Py_DECREF(ebytes);
        if (!entry) {
            Py_DECREF(mix_dict);
            free(iham_seen);
            free(a_fac_id); free(a_nele); free(a_par); free(a_twoj);
            free(a_iham); free(a_ilev_ham); free(a_nout); free(a_is_uta); free(a_energy); free(a_gstat);
            Py_DECREF(l_sigs); Py_DECREF(l_gnames);
            return NULL;
        }
        PyObject *key = PyLong_FromLong(ih);
        PyDict_SetItem(mix_dict, key, entry);
        Py_DECREF(key);
        Py_DECREF(entry);
    }

    free(iham_seen);

    PyObject *b_fac_id = PyBytes_FromStringAndSize((const char *)a_fac_id, (Py_ssize_t)((size_t)nnew * sizeof(int32_t)));
    PyObject *b_nele = PyBytes_FromStringAndSize((const char *)a_nele, (Py_ssize_t)((size_t)nnew * sizeof(int32_t)));
    PyObject *b_par = PyBytes_FromStringAndSize((const char *)a_par, (Py_ssize_t)((size_t)nnew * sizeof(int32_t)));
    PyObject *b_twoj = PyBytes_FromStringAndSize((const char *)a_twoj, (Py_ssize_t)((size_t)nnew * sizeof(int32_t)));
    PyObject *b_iham = PyBytes_FromStringAndSize((const char *)a_iham, (Py_ssize_t)((size_t)nnew * sizeof(int32_t)));
    PyObject *b_ilev_ham = PyBytes_FromStringAndSize((const char *)a_ilev_ham, (Py_ssize_t)((size_t)nnew * sizeof(int32_t)));
    PyObject *b_nout = PyBytes_FromStringAndSize((const char *)a_nout, (Py_ssize_t)((size_t)nnew * sizeof(int32_t)));
    PyObject *b_is_uta = PyBytes_FromStringAndSize((const char *)a_is_uta, (Py_ssize_t)((size_t)nnew * sizeof(uint8_t)));
    PyObject *b_energy = PyBytes_FromStringAndSize((const char *)a_energy, (Py_ssize_t)((size_t)nnew * sizeof(double)));
    PyObject *b_gstat = PyBytes_FromStringAndSize((const char *)a_gstat, (Py_ssize_t)((size_t)nnew * sizeof(double)));

    free(a_fac_id); free(a_nele); free(a_par); free(a_twoj);
    free(a_iham); free(a_ilev_ham); free(a_nout); free(a_is_uta); free(a_energy); free(a_gstat);

    if (!b_fac_id || !b_nele || !b_par || !b_twoj || !b_iham || !b_ilev_ham ||
        !b_nout || !b_is_uta || !b_energy || !b_gstat) {
        Py_XDECREF(b_fac_id); Py_XDECREF(b_nele); Py_XDECREF(b_par); Py_XDECREF(b_twoj);
        Py_XDECREF(b_iham); Py_XDECREF(b_ilev_ham); Py_XDECREF(b_nout); Py_XDECREF(b_is_uta);
        Py_XDECREF(b_energy); Py_XDECREF(b_gstat);
        Py_DECREF(l_sigs); Py_DECREF(l_gnames); Py_DECREF(mix_dict);
        return NULL;
    }

    PyObject *meta = Py_BuildValue(
        "{s:i,s:d,s:O,s:O,s:O,s:O,s:O,s:O,s:O,s:O,s:O,s:O,s:O,s:O}",
        "nlevels", nnew,
        "e0_ha", e0_ha,
        "fac_id", b_fac_id,
        "nele", b_nele,
        "parity", b_par,
        "two_j", b_twoj,
        "iham", b_iham,
        "ilev_in_ham", b_ilev_ham,
        "n_outer", b_nout,
        "is_uta", b_is_uta,
        "energy_ha", b_energy,
        "g_stat", b_gstat,
        "full_shell_sig", l_sigs,
        "group_name", l_gnames
    );
    Py_DECREF(b_fac_id); Py_DECREF(b_nele); Py_DECREF(b_par); Py_DECREF(b_twoj);
    Py_DECREF(b_iham); Py_DECREF(b_ilev_ham); Py_DECREF(b_nout); Py_DECREF(b_is_uta);
    Py_DECREF(b_energy); Py_DECREF(b_gstat);
    Py_DECREF(l_sigs); Py_DECREF(l_gnames);

    if (!meta) {
        Py_DECREF(mix_dict);
        return NULL;
    }

    PyObject *ret = Py_BuildValue("(OO)", meta, mix_dict);
    Py_DECREF(meta);
    Py_DECREF(mix_dict);
    return ret;
}

/*
 * build_unmixed_tr_operators(iham_pairs, multipole, gauge, emin_ha, emax_ha)
 *   -> (naw, awgrid_list, gauge_used, mode_used, tr_cut, blocks)
 *   blocks: list of (ih1, ih2, nb1, nb2, D_bytes) where D has shape (naw, nb1, nb2) float64.
 */
static PyObject *py_build_unmixed_tr_operators(PyObject *self, PyObject *args) {
    PyObject *pairs_seq = NULL;
    int multipole = -1;
    int gauge = -1;
    double emin_ha = 0.0, emax_ha = 0.0;
    if (!PyArg_ParseTuple(args, "Oiidd", &pairs_seq, &multipole, &gauge, &emin_ha, &emax_ha)) {
        return NULL;
    }
    if (multipole == 0) {
        PyErr_SetString(PyExc_ValueError, "multipole must be nonzero (e.g. -1 for E1, +1 for M1)");
        return NULL;
    }
    if (gauge < 0) {
        gauge = GetTransitionGauge();
    }
    int mode = GetTransitionMode();
    double tr_cut = GetTransitionCut();

    double awmin = emin_ha * FINE_STRUCTURE_CONST;
    double awmax = emax_ha * FINE_STRUCTURE_CONST;
    if (awmin <= 0.0) awmin = 1e-6;
    if (awmax < awmin) awmax = awmin;
    double e0 = 2.0 * (awmax - awmin) / (awmin + awmax);

    FreeMultipoleArray();
    if (e0 < EPS3) {
        SetAWGrid(1, 0.5 * (awmin + awmax), awmax);
    } else if (e0 < 1.0) {
        SetAWGrid(2, awmin, awmax);
    } else {
        SetAWGrid(3, awmin, awmax);
    }

    double *awgrid = NULL;
    int naw = GetAWGrid(&awgrid);
    if (naw <= 0 || !awgrid) {
        PyErr_SetString(PyExc_RuntimeError, "GetAWGrid returned empty grid");
        return NULL;
    }

    int nhams = 0;
    SHAMILTON *hams = GetSHamilton(&nhams);
    int m2 = 2 * abs(multipole);

    Py_ssize_t npairs = PySequence_Size(pairs_seq);
    if (npairs < 0) return NULL;

    PyObject *blocks = PyList_New(0);
    if (!blocks) return NULL;

    for (Py_ssize_t p = 0; p < npairs; p++) {
        PyObject *ptup = PySequence_GetItem(pairs_seq, p);
        if (!ptup) {
            Py_DECREF(blocks);
            return NULL;
        }
        int ih1 = 0, ih2 = 0;
        if (!PyArg_ParseTuple(ptup, "ii", &ih1, &ih2)) {
            Py_DECREF(ptup);
            Py_DECREF(blocks);
            return NULL;
        }
        Py_DECREF(ptup);

        if (ih1 < 0 || ih1 >= nhams || ih2 < 0 || ih2 >= nhams) continue;
        int nb1 = hams[ih1].nbasis;
        int nb2 = hams[ih2].nbasis;
        if (nb1 <= 0 || nb2 <= 0) continue;

        int p1 = 0, j1 = 0, p2 = 0, j2 = 0;
        DecodePJ(hams[ih1].pj, &p1, &j1);
        DecodePJ(hams[ih2].pj, &p2, &j2);
        if (j1 == 0 && j2 == 0) continue;
        if (!Triangle(j1, j2, m2)) continue;
        if (multipole > 0 && IsEven(p1 + p2 + multipole)) continue;
        if (multipole < 0 && IsOdd(p1 + p2 - multipole)) continue;

        int swapped = (ih1 > ih2) ? 1 : 0;
        int ih_lo = swapped ? ih2 : ih1;
        int ih_hi = swapped ? ih1 : ih2;
        int nb_lo = hams[ih_lo].nbasis;
        int nb_hi = hams[ih_hi].nbasis;

        ANGZ_DATUM *ad = NULL;
        int ns = AngularZMixStates(&ad, ih_lo, ih_hi);
        if (ns <= 0 || !ad || !ad->angz) continue;

        size_t plane = (size_t)nb1 * (size_t)nb2;
        double *D = (double *)calloc((size_t)naw * plane, sizeof(double));
        if (!D) {
            Py_DECREF(blocks);
            return PyErr_NoMemory();
        }

        int any_nz = 0;
        for (int b_lo = 0; b_lo < nb_lo; b_lo++) {
            size_t isz0 = (size_t)b_lo * (size_t)nb_hi;
            for (int b_hi = 0; b_hi < nb_hi; b_hi++) {
                ANGZ_ARY *ary = ad->angz[isz0 + (size_t)b_hi];
                if (!ary || ary->nz <= 0 || !ary->az) continue;
                ANGULAR_ZMIX *ang_sub = (ANGULAR_ZMIX *)ary->az;
                int b1 = swapped ? b_hi : b_lo;
                int b2 = swapped ? b_lo : b_hi;
                size_t cell = (size_t)b1 * (size_t)nb2 + (size_t)b2;

                for (int t = 0; t < ary->nz; t++) {
                    if (ang_sub[t].k != m2) continue;
                    int orig_k0 = ang_sub[t].k0;
                    int orig_k1 = ang_sub[t].k1;
                    double coeff = ang_sub[t].coeff;
                    int k0 = orig_k0;
                    int k1 = orig_k1;
                    if (swapped) {
                        k0 = orig_k1;
                        k1 = orig_k0;
                        int jk0 = GetJFromKappa(GetOrbital(orig_k0)->kappa);
                        int jk1 = GetJFromKappa(GetOrbital(orig_k1)->kappa);
                        if (IsOdd(abs(jk1 - jk0 + (j1 - j2)) / 2)) {
                            coeff = -coeff;
                        }
                    }
                    if (mode == M_NR && multipole != 1) {
                        double r = MultipoleRadialNR(multipole, k0, k1, gauge);
                        if (r != 0.0) {
                            double val = coeff * r;
                            for (int g = 0; g < naw; g++) {
                                D[(size_t)g * plane + cell] += val;
                            }
                            any_nz = 1;
                        }
                    } else {
                        ORBITAL *orb1 = GetOrbitalSolved(k0);
                        ORBITAL *orb2 = GetOrbitalSolved(k1);
                        if (!orb1 || !orb2 || orb1->wfun == NULL || orb2->wfun == NULL) {
                            if (multipole == -1) {
                                double r = MultipoleRadialNR(multipole, k0, k1, gauge);
                                if (r != 0.0) {
                                    double val = coeff * r;
                                    for (int g = 0; g < naw; g++) {
                                        D[(size_t)g * plane + cell] += val;
                                    }
                                    any_nz = 1;
                                }
                            }
                        } else {
                            double *y = NULL;
                            int ny = MultipoleRadialFRGrid(&y, multipole, k0, k1, gauge);
                            if (ny > 0 && y) {
                                int ng_use = (ny < naw) ? ny : naw;
                                for (int g = 0; g < ng_use; g++) {
                                    D[(size_t)g * plane + cell] += coeff * y[g];
                                }
                                any_nz = 1;
                            }
                        }
                    }
                }
            }
        }

        if (!any_nz) {
            free(D);
            continue;
        }

        PyObject *dbytes = PyBytes_FromStringAndSize(
            (const char *)D, (Py_ssize_t)((size_t)naw * plane * sizeof(double))
        );
        free(D);
        if (!dbytes) {
            Py_DECREF(blocks);
            return NULL;
        }
        PyObject *item = Py_BuildValue("(iiiiO)", ih1, ih2, nb1, nb2, dbytes);
        Py_DECREF(dbytes);
        if (!item) {
            Py_DECREF(blocks);
            return NULL;
        }
        if (PyList_Append(blocks, item) < 0) {
            Py_DECREF(item);
            Py_DECREF(blocks);
            return NULL;
        }
        Py_DECREF(item);
    }

    PyObject *aw_list = PyList_New(naw);
    if (!aw_list) {
        Py_DECREF(blocks);
        return NULL;
    }
    for (int g = 0; g < naw; g++) {
        PyList_SET_ITEM(aw_list, g, PyFloat_FromDouble(awgrid[g]));
    }

    PyObject *ret = Py_BuildValue("(iOiidO)", naw, aw_list, gauge, mode, tr_cut, blocks);
    Py_DECREF(aw_list);
    Py_DECREF(blocks);
    return ret;
}

/*
 * eval_fac_tr_pairs(low_ids, up_ids, multipole) -> list of (s, de_ha)
 *   Calls FAC's native TRMultipole directly in float64 for exact physics referee validation.
 */
static PyObject *py_eval_fac_tr_pairs(PyObject *self, PyObject *args) {
    PyObject *lo_seq = NULL, *up_seq = NULL;
    int multipole = -1;
    if (!PyArg_ParseTuple(args, "OOi", &lo_seq, &up_seq, &multipole)) return NULL;

    Py_ssize_t n = PySequence_Size(lo_seq);
    if (n != PySequence_Size(up_seq)) {
        PyErr_SetString(PyExc_ValueError, "low_ids and up_ids must have the same length");
        return NULL;
    }
    double *s_arr = (double *)calloc((size_t)(n > 0 ? n : 1), sizeof(double));
    double *e_arr = (double *)calloc((size_t)(n > 0 ? n : 1), sizeof(double));
    if (!s_arr || !e_arr) {
        free(s_arr); free(e_arr);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *o1 = PySequence_GetItem(lo_seq, i);
        PyObject *o2 = PySequence_GetItem(up_seq, i);
        int lo = (int)PyLong_AsLong(o1);
        int up = (int)PyLong_AsLong(o2);
        Py_DECREF(o1);
        Py_DECREF(o2);
        double s = 0.0, en = 0.0;
        int pk0 = -1, pk1 = -1;
        int rc = TRMultipole(&s, &en, multipole, lo, up, &pk0, &pk1);
        if (rc >= 0) {
            s_arr[i] = s;
            e_arr[i] = en;
        }
    }
    PyObject *sb = PyBytes_FromStringAndSize((const char *)s_arr, (Py_ssize_t)((size_t)n * sizeof(double)));
    PyObject *eb = PyBytes_FromStringAndSize((const char *)e_arr, (Py_ssize_t)((size_t)n * sizeof(double)));
    free(s_arr); free(e_arr);
    if (!sb || !eb) {
        Py_XDECREF(sb); Py_XDECREF(eb);
        return NULL;
    }
    PyObject *ret = Py_BuildValue("(OO)", sb, eb);
    Py_DECREF(sb); Py_DECREF(eb);
    return ret;
}

/*
 * read_all_levels_raw() -> (fac_ids_bytes, nele_bytes, par_bytes, twoj_bytes, energy_ha_bytes)
 *   Fast in-memory dump of FAC's native LEVEL table for exact float64 accuracy checks.
 */
static PyObject *py_read_all_levels_raw(PyObject *self, PyObject *args) {
    int ntot = GetNumLevels();
    int32_t *ids = (int32_t *)malloc(sizeof(int32_t) * (size_t)(ntot > 0 ? ntot : 1));
    int32_t *nele = (int32_t *)malloc(sizeof(int32_t) * (size_t)(ntot > 0 ? ntot : 1));
    int32_t *par = (int32_t *)malloc(sizeof(int32_t) * (size_t)(ntot > 0 ? ntot : 1));
    int32_t *twoj = (int32_t *)malloc(sizeof(int32_t) * (size_t)(ntot > 0 ? ntot : 1));
    double *en = (double *)malloc(sizeof(double) * (size_t)(ntot > 0 ? ntot : 1));
    if (!ids || !nele || !par || !twoj || !en) {
        free(ids); free(nele); free(par); free(twoj); free(en);
        return PyErr_NoMemory();
    }
    for (int i = 0; i < ntot; i++) {
        LEVEL *lev = GetLevel(i);
        int p = 0, j = 0;
        DecodePJ(lev->pj, &p, &j);
        ids[i] = i;
        nele[i] = lev->nele;
        par[i] = p;
        twoj[i] = j;
        en[i] = lev->energy;
    }
    PyObject *b0 = PyBytes_FromStringAndSize((const char *)ids, (Py_ssize_t)((size_t)ntot * sizeof(int32_t)));
    PyObject *b1 = PyBytes_FromStringAndSize((const char *)nele, (Py_ssize_t)((size_t)ntot * sizeof(int32_t)));
    PyObject *b2 = PyBytes_FromStringAndSize((const char *)par, (Py_ssize_t)((size_t)ntot * sizeof(int32_t)));
    PyObject *b3 = PyBytes_FromStringAndSize((const char *)twoj, (Py_ssize_t)((size_t)ntot * sizeof(int32_t)));
    PyObject *b4 = PyBytes_FromStringAndSize((const char *)en, (Py_ssize_t)((size_t)ntot * sizeof(double)));
    free(ids); free(nele); free(par); free(twoj); free(en);
    if (!b0 || !b1 || !b2 || !b3 || !b4) {
        Py_XDECREF(b0); Py_XDECREF(b1); Py_XDECREF(b2); Py_XDECREF(b3); Py_XDECREF(b4);
        return NULL;
    }
    PyObject *ret = Py_BuildValue("(iOOOOO)", ntot, b0, b1, b2, b3, b4);
    Py_DECREF(b0); Py_DECREF(b1); Py_DECREF(b2); Py_DECREF(b3); Py_DECREF(b4);
    return ret;
}

/* ============================================================================
 * Stage-2: Zero-ASCII In-Memory Continuum Kernels (RR/Photoionization & AI)
 *   With exact active-basis-row compaction + OpenMP multi-core precomputation
 * ============================================================================ */

typedef struct {
    int ih_f;
    int ih_b;
    int nf;
    int nb;
    int full_nb_b;
    int32_t *f_rows;
    int32_t *b_rows;
} FB_COMPACT_TASK;

typedef struct {
    int kb_p;
    int kb_q;
} RR_QK_KEY;

static int cmp_rr_qk_key(const void *a, const void *b) {
    const RR_QK_KEY *x = (const RR_QK_KEY *)a;
    const RR_QK_KEY *y = (const RR_QK_KEY *)b;
    if (x->kb_p != y->kb_p) return (x->kb_p < y->kb_p) ? -1 : 1;
    if (x->kb_q != y->kb_q) return (x->kb_q < y->kb_q) ? -1 : 1;
    return 0;
}

typedef struct {
    int k;
    int k0;
    int k1;
    int kb;
    int kappaf;
} AI_PK_KEY;

static int cmp_ai_pk_key(const void *a, const void *b) {
    const AI_PK_KEY *x = (const AI_PK_KEY *)a;
    const AI_PK_KEY *y = (const AI_PK_KEY *)b;
    if (x->kappaf != y->kappaf) return (x->kappaf < y->kappaf) ? -1 : 1;
    if (x->k != y->k) return (x->k < y->k) ? -1 : 1;
    if (x->kb != y->kb) return (x->kb < y->kb) ? -1 : 1;
    if (x->k0 != y->k0) return (x->k0 < y->k0) ? -1 : 1;
    if (x->k1 != y->k1) return (x->k1 < y->k1) ? -1 : 1;
    return 0;
}

static int cmp_int_asc(const void *a, const void *b) {
    int x = *(const int *)a;
    int y = *(const int *)b;
    return (x > y) - (x < y);
}

static int parse_fb_compact_tasks(
    PyObject *pairs_seq, int nhams, SHAMILTON *hams,
    FB_COMPACT_TASK **out_tasks, int *out_ntasks
) {
    Py_ssize_t npairs = PySequence_Size(pairs_seq);
    if (npairs < 0) return -1;
    FB_COMPACT_TASK *tasks = (FB_COMPACT_TASK *)calloc((size_t)(npairs > 0 ? npairs : 1), sizeof(FB_COMPACT_TASK));
    if (!tasks) {
        PyErr_NoMemory();
        return -1;
    }
    int n_valid = 0;
    for (Py_ssize_t i = 0; i < npairs; i++) {
        PyObject *ptup = PySequence_GetItem(pairs_seq, i);
        if (!ptup) goto FAIL;
        int ih_f = 0, ih_b = 0;
        Py_buffer fbuf, bbuf;
        if (!PyArg_ParseTuple(ptup, "iiy*y*", &ih_f, &ih_b, &fbuf, &bbuf)) {
            Py_DECREF(ptup);
            goto FAIL;
        }
        Py_DECREF(ptup);
        int nf = (int)(fbuf.len / (Py_ssize_t)sizeof(int32_t));
        int nb = (int)(bbuf.len / (Py_ssize_t)sizeof(int32_t));
        if (ih_f < 0 || ih_f >= nhams || ih_b < 0 || ih_b >= nhams || nf <= 0 || nb <= 0) {
            PyBuffer_Release(&fbuf);
            PyBuffer_Release(&bbuf);
            continue;
        }
        int32_t *fr = (int32_t *)malloc((size_t)nf * sizeof(int32_t));
        int32_t *br = (int32_t *)malloc((size_t)nb * sizeof(int32_t));
        if (!fr || !br) {
            free(fr); free(br);
            PyBuffer_Release(&fbuf);
            PyBuffer_Release(&bbuf);
            PyErr_NoMemory();
            goto FAIL;
        }
        memcpy(fr, fbuf.buf, (size_t)nf * sizeof(int32_t));
        memcpy(br, bbuf.buf, (size_t)nb * sizeof(int32_t));
        PyBuffer_Release(&fbuf);
        PyBuffer_Release(&bbuf);

        tasks[n_valid].ih_f = ih_f;
        tasks[n_valid].ih_b = ih_b;
        tasks[n_valid].nf = nf;
        tasks[n_valid].nb = nb;
        tasks[n_valid].full_nb_b = hams[ih_b].nbasis;
        tasks[n_valid].f_rows = fr;
        tasks[n_valid].b_rows = br;
        n_valid++;
    }
    *out_tasks = tasks;
    *out_ntasks = n_valid;
    return 0;

FAIL:
    for (int i = 0; i < n_valid; i++) {
        free(tasks[i].f_rows);
        free(tasks[i].b_rows);
    }
    free(tasks);
    return -1;
}

static void free_fb_compact_tasks(FB_COMPACT_TASK *tasks, int ntasks) {
    if (!tasks) return;
    for (int i = 0; i < ntasks; i++) {
        free(tasks[i].f_rows);
        free(tasks[i].b_rows);
    }
    free(tasks);
}

/*
 * prep_and_build_rr_subband(compact_tasks, multipole, emin_ha, emax_ha, emax0_ha, k_pairs, nele)
 *   compact_tasks: sequence of (ih_f, ih_b, f_rows_int32_bytes, b_rows_int32_bytes)
 *   -> (qk_mode_eff, te_set, e_set, usr_set, tegrid_list, egrid_list, usr_egrid_list,
 *       egrid_type, usr_egrid_type, blocks)
 */
static PyObject *py_prep_and_build_rr_subband(PyObject *self, PyObject *args) {
    sync_fac_omp_threads();
    PyObject *pairs_seq = NULL;
    int multipole = -1, k_pairs = 0, nele = 0;
    double emin_ha = 0.0, emax_ha = 0.0, emax0_ha = 0.0;
    if (!PyArg_ParseTuple(
            args, "Oidddii",
            &pairs_seq, &multipole, &emin_ha, &emax_ha, &emax0_ha, &k_pairs, &nele
        )) {
        return NULL;
    }

    RR_HEADER hdr0;
    memset(&hdr0, 0, sizeof(hdr0));
    PrepRRHeader(&hdr0, nele, multipole);
    int te_set = (hdr0.n_tegrid > 0 && hdr0.tegrid && hdr0.tegrid[0] >= 0.0) ? 1 : 0;
    int e_set = (hdr0.n_egrid > 0 && hdr0.egrid && hdr0.egrid[0] >= 0.0) ? 1 : 0;
    int usr_set = (hdr0.n_usr > 0 && hdr0.usr_egrid && hdr0.usr_egrid[0] >= 0.0) ? 1 : 0;

    double e_rel = (emax_ha - emin_ha) / (0.5 * (emin_ha + emax_ha));
    if (!te_set) {
        if (e_rel < 0.1) {
            SetRRTEGrid(1, 0.5 * (emin_ha + emax_ha), emax_ha);
        } else if (e_rel < 0.5) {
            SetRRTEGrid(2, emin_ha, emax_ha);
        } else {
            int n_te = (k_pairs == 2) ? 2 : ((hdr0.n_tegrid > 0) ? hdr0.n_tegrid : 3);
            SetRRTEGrid(n_te, emin_ha, emax_ha);
        }
    }

    FreeMultipoleArray();
    double awmin = emin_ha * FINE_STRUCTURE_CONST;
    double awmax = emax_ha * FINE_STRUCTURE_CONST;
    if (e_rel < 0.1) {
        SetAWGrid(1, 0.5 * (awmin + awmax), awmax);
    } else if (e_rel < 0.5) {
        SetAWGrid(2, awmin, awmax);
    } else {
        SetAWGrid(3, awmin, awmax);
    }

    PrepRREGrids(0.5 * (emin_ha + emax_ha), emax0_ha);

    RR_HEADER hdr;
    memset(&hdr, 0, sizeof(hdr));
    PrepRRHeader(&hdr, nele, multipole);
    int qk_mode_eff = (hdr.qk_mode == QK_FIT && hdr.n_egrid <= 3) ? QK_EXACT : hdr.qk_mode;
    int n_te = hdr.n_tegrid;
    int n_eg = hdr.n_egrid;
    int n_usr = hdr.n_usr;

    int nhams = 0;
    SHAMILTON *hams = GetSHamilton(&nhams);
    FB_COMPACT_TASK *tasks = NULL;
    int ntasks = 0;
    if (parse_fb_compact_tasks(pairs_seq, nhams, hams, &tasks, &ntasks) < 0) return NULL;

    /* OMP Stage 1: build angular free-bound state tables across all CPU cores */
    ANGZ_DATUM **ads = (ANGZ_DATUM **)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(ANGZ_DATUM *));
    int *ns_arr = (int *)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(int));
    if (!ads || !ns_arr) {
        free(ads); free(ns_arr);
        free_fb_compact_tasks(tasks, ntasks);
        return PyErr_NoMemory();
    }

#pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < ntasks; t++) {
        ANGZ_DATUM *ad = NULL;
        int ns = AngularZFreeBoundStates(&ad, tasks[t].ih_f, tasks[t].ih_b);
        ads[t] = ad;
        ns_arr[t] = ns;
    }

    /* Stage 2: discover active kb orbitals per task & collect unique (kb_p, kb_q) pairs */
    int **task_kbs = (int **)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(int *));
    int *task_norb = (int *)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(int));
    size_t qk_cap = 256, n_qk = 0;
    RR_QK_KEY *qk_keys = (RR_QK_KEY *)malloc(qk_cap * sizeof(RR_QK_KEY));
    if (!task_kbs || !task_norb || !qk_keys) {
        free(task_kbs); free(task_norb); free(qk_keys);
        free(ads); free(ns_arr);
        free_fb_compact_tasks(tasks, ntasks);
        return PyErr_NoMemory();
    }

    for (int t = 0; t < ntasks; t++) {
        if (ns_arr[t] <= 0 || !ads[t] || !ads[t]->angz) continue;
        ANGZ_DATUM *ad = ads[t];
        int nf = tasks[t].nf, nb = tasks[t].nb, full_nb_b = tasks[t].full_nb_b;
        const int32_t *fr = tasks[t].f_rows;
        const int32_t *br = tasks[t].b_rows;
        int kb_cap = 32, n_orb = 0;
        int *kb_list = (int *)malloc((size_t)kb_cap * sizeof(int));
        if (!kb_list) {
            for (int u = 0; u < t; u++) free(task_kbs[u]);
            free(task_kbs); free(task_norb); free(qk_keys);
            free(ads); free(ns_arr);
            free_fb_compact_tasks(tasks, ntasks);
            return PyErr_NoMemory();
        }
        for (int ir = 0; ir < nf; ir++) {
            size_t row_off = (size_t)fr[ir] * (size_t)full_nb_b;
            for (int jr = 0; jr < nb; jr++) {
                ANGZ_ARY *ary = ad->angz[row_off + (size_t)br[jr]];
                if (!ary || ary->nz != 1 || !ary->az) continue;
                int kb = ((ANGULAR_ZFB *)ary->az)->kb;
                int found = 0;
                for (int u = 0; u < n_orb; u++) {
                    if (kb_list[u] == kb) { found = 1; break; }
                }
                if (!found) {
                    if (n_orb >= kb_cap) {
                        kb_cap *= 2;
                        kb_list = (int *)realloc(kb_list, (size_t)kb_cap * sizeof(int));
                    }
                    kb_list[n_orb++] = kb;
                }
            }
        }
        if (n_orb == 0) {
            free(kb_list);
            continue;
        }
        task_kbs[t] = kb_list;
        task_norb[t] = n_orb;
        for (int p = 0; p < n_orb; p++) {
            int jp = GetJFromKappa(GetOrbital(kb_list[p])->kappa);
            for (int q = 0; q <= p; q++) {
                int jq = GetJFromKappa(GetOrbital(kb_list[q])->kappa);
                if (jp != jq) continue;
                if (n_qk >= qk_cap) {
                    qk_cap *= 2;
                    qk_keys = (RR_QK_KEY *)realloc(qk_keys, qk_cap * sizeof(RR_QK_KEY));
                }
                qk_keys[n_qk].kb_p = kb_list[p];
                qk_keys[n_qk].kb_q = kb_list[q];
                n_qk++;
            }
        }
    }

    /* Deduplicate (kb_p, kb_q) and precompute RRRadialQkTable in parallel across CPU cores */
    size_t n_qk_uniq = 0;
    if (n_qk > 0) {
        qsort(qk_keys, n_qk, sizeof(RR_QK_KEY), cmp_rr_qk_key);
        n_qk_uniq = 1;
        for (size_t i = 1; i < n_qk; i++) {
            if (cmp_rr_qk_key(&qk_keys[i], &qk_keys[n_qk_uniq - 1]) != 0) {
                qk_keys[n_qk_uniq++] = qk_keys[i];
            }
        }
    }
#pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < n_qk_uniq; i++) {
        double rqe_tmp[MAXNTE * MAXRRNE];
        RRRadialQkTable(rqe_tmp, qk_keys[i].kb_p, qk_keys[i].kb_q, multipole);
    }
    free(qk_keys);

    /* Stage 3: assemble compact Z[n_orb, nf, nb] and pack cached rqe tables */
    PyObject *blocks = PyList_New(0);
    if (!blocks) {
        for (int t = 0; t < ntasks; t++) free(task_kbs[t]);
        free(task_kbs); free(task_norb); free(ads); free(ns_arr);
        free_fb_compact_tasks(tasks, ntasks);
        return NULL;
    }

    double rqe_buf[MAXNTE * MAXRRNE];
    for (int t = 0; t < ntasks; t++) {
        int n_orb = task_norb[t];
        if (n_orb <= 0) continue;
        int *kb_list = task_kbs[t];
        ANGZ_DATUM *ad = ads[t];
        int nf = tasks[t].nf, nb = tasks[t].nb, full_nb_b = tasks[t].full_nb_b;
        const int32_t *fr = tasks[t].f_rows;
        const int32_t *br = tasks[t].b_rows;
        size_t plane = (size_t)nf * (size_t)nb;

        double *Z = (double *)calloc((size_t)n_orb * plane, sizeof(double));
        int32_t *n_arr = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_orb);
        int32_t *kl_arr = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_orb);
        int32_t *j2_arr = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_orb);
        double *eb0_arr = (double *)malloc(sizeof(double) * (size_t)n_orb);
        if (!Z || !n_arr || !kl_arr || !j2_arr || !eb0_arr) {
            free(Z); free(n_arr); free(kl_arr); free(j2_arr); free(eb0_arr);
            Py_DECREF(blocks);
            for (int u = 0; u < ntasks; u++) free(task_kbs[u]);
            free(task_kbs); free(task_norb); free(ads); free(ns_arr);
            free_fb_compact_tasks(tasks, ntasks);
            return PyErr_NoMemory();
        }

        for (int ir = 0; ir < nf; ir++) {
            size_t row_off = (size_t)fr[ir] * (size_t)full_nb_b;
            size_t dst_row = (size_t)ir * (size_t)nb;
            for (int jr = 0; jr < nb; jr++) {
                ANGZ_ARY *ary = ad->angz[row_off + (size_t)br[jr]];
                if (!ary || ary->nz != 1 || !ary->az) continue;
                ANGULAR_ZFB *ang_sub = (ANGULAR_ZFB *)ary->az;
                int kb = ang_sub->kb;
                for (int u = 0; u < n_orb; u++) {
                    if (kb_list[u] == kb) {
                        Z[(size_t)u * plane + dst_row + (size_t)jr] = ang_sub->coeff;
                        break;
                    }
                }
            }
        }

        for (int p = 0; p < n_orb; p++) {
            ORBITAL *orb = GetOrbital(kb_list[p]);
            int jb = 0, klb = 0;
            GetJLFromKappa(orb->kappa, &jb, &klb);
            n_arr[p] = orb->n;
            kl_arr[p] = klb / 2;
            j2_arr[p] = jb;
            eb0_arr[p] = -(orb->energy);
        }

        PyObject *rqe_pairs = PyList_New(0);
        if (!rqe_pairs) {
            free(Z); free(n_arr); free(kl_arr); free(j2_arr); free(eb0_arr);
            Py_DECREF(blocks);
            for (int u = 0; u < ntasks; u++) free(task_kbs[u]);
            free(task_kbs); free(task_norb); free(ads); free(ns_arr);
            free_fb_compact_tasks(tasks, ntasks);
            return NULL;
        }
        for (int p = 0; p < n_orb; p++) {
            for (int q = 0; q <= p; q++) {
                if (j2_arr[p] != j2_arr[q]) continue;
                int rc = RRRadialQkTable(rqe_buf, kb_list[p], kb_list[q], multipole);
                if (rc < 0) continue;
                PyObject *rb = PyBytes_FromStringAndSize(
                    (const char *)rqe_buf,
                    (Py_ssize_t)((size_t)n_te * (size_t)n_eg * sizeof(double))
                );
                PyObject *tup = rb ? Py_BuildValue("(iiO)", p, q, rb) : NULL;
                Py_XDECREF(rb);
                if (!tup || PyList_Append(rqe_pairs, tup) < 0) {
                    Py_XDECREF(tup);
                    Py_DECREF(rqe_pairs);
                    free(Z); free(n_arr); free(kl_arr); free(j2_arr); free(eb0_arr);
                    Py_DECREF(blocks);
                    for (int u = 0; u < ntasks; u++) free(task_kbs[u]);
                    free(task_kbs); free(task_norb); free(ads); free(ns_arr);
                    free_fb_compact_tasks(tasks, ntasks);
                    return NULL;
                }
                Py_DECREF(tup);
            }
        }

        PyObject *b_n = PyBytes_FromStringAndSize((const char *)n_arr, (Py_ssize_t)((size_t)n_orb * sizeof(int32_t)));
        PyObject *b_kl = PyBytes_FromStringAndSize((const char *)kl_arr, (Py_ssize_t)((size_t)n_orb * sizeof(int32_t)));
        PyObject *b_j2 = PyBytes_FromStringAndSize((const char *)j2_arr, (Py_ssize_t)((size_t)n_orb * sizeof(int32_t)));
        PyObject *b_eb0 = PyBytes_FromStringAndSize((const char *)eb0_arr, (Py_ssize_t)((size_t)n_orb * sizeof(double)));
        PyObject *b_Z = PyBytes_FromStringAndSize((const char *)Z, (Py_ssize_t)((size_t)n_orb * plane * sizeof(double)));
        free(Z); free(n_arr); free(kl_arr); free(j2_arr); free(eb0_arr);

        PyObject *blk = (b_n && b_kl && b_j2 && b_eb0 && b_Z) ? Py_BuildValue(
            "{s:i,s:i,s:i,s:i,s:i,s:O,s:O,s:O,s:O,s:O,s:O}",
            "ih_f", tasks[t].ih_f,
            "ih_b", tasks[t].ih_b,
            "nf", nf,
            "nb", nb,
            "n_orb", n_orb,
            "n_arr", b_n,
            "kl_arr", b_kl,
            "j2_arr", b_j2,
            "eb0_arr", b_eb0,
            "Z_bytes", b_Z,
            "rqe_pairs", rqe_pairs
        ) : NULL;
        Py_XDECREF(b_n); Py_XDECREF(b_kl); Py_XDECREF(b_j2); Py_XDECREF(b_eb0); Py_XDECREF(b_Z);
        Py_DECREF(rqe_pairs);
        if (!blk || PyList_Append(blocks, blk) < 0) {
            Py_XDECREF(blk);
            Py_DECREF(blocks);
            for (int u = 0; u < ntasks; u++) free(task_kbs[u]);
            free(task_kbs); free(task_norb); free(ads); free(ns_arr);
            free_fb_compact_tasks(tasks, ntasks);
            return NULL;
        }
        Py_DECREF(blk);
    }

    for (int t = 0; t < ntasks; t++) free(task_kbs[t]);
    free(task_kbs); free(task_norb); free(ads); free(ns_arr);
    free_fb_compact_tasks(tasks, ntasks);

    PyObject *te_list = PyList_New(n_te);
    PyObject *eg_list = PyList_New(n_eg);
    PyObject *usr_list = PyList_New(n_usr);
    if (!te_list || !eg_list || !usr_list) {
        Py_XDECREF(te_list); Py_XDECREF(eg_list); Py_XDECREF(usr_list);
        Py_DECREF(blocks);
        return NULL;
    }
    for (int i = 0; i < n_te; i++) PyList_SET_ITEM(te_list, i, PyFloat_FromDouble(hdr.tegrid[i]));
    for (int i = 0; i < n_eg; i++) PyList_SET_ITEM(eg_list, i, PyFloat_FromDouble(hdr.egrid[i]));
    for (int i = 0; i < n_usr; i++) PyList_SET_ITEM(usr_list, i, PyFloat_FromDouble(hdr.usr_egrid[i]));

    PyObject *ret = Py_BuildValue(
        "(iiiiOOOiiO)",
        qk_mode_eff, te_set, e_set, usr_set,
        te_list, eg_list, usr_list,
        hdr.egrid_type, hdr.usr_egrid_type,
        blocks
    );
    Py_DECREF(te_list); Py_DECREF(eg_list); Py_DECREF(usr_list); Py_DECREF(blocks);
    return ret;
}

static void fac2_prewarm_hyd_params(
    const int32_t *nq_arr,
    const int32_t *nkl_arr,
    size_t n_chan,
    double hyd_p[64][64][3],
    uint8_t hyd_ok[64][64]
) {
    memset(hyd_ok, 0, 64 * 64 * sizeof(uint8_t));
    double z = GetResidualZ();
    for (size_t c = 0; c < n_chan; c++) {
        int n = (int)nq_arr[c];
        int kl = (int)nkl_arr[c];
        if (n > 0 && n < 64 && kl >= 0 && kl < n && !hyd_ok[n][kl]) {
            RRRadialQkHydrogenicParams(3, hyd_p[n][kl], z, n, kl);
            hyd_ok[n][kl] = 1;
        }
    }
}

static void fac2_bound_free_os_fit_local(
    double *rqu, double *rqc, double *tq,
    int nq, int nkl, double eb, double eb0,
    int n_eg, const double *eg_loc,
    const double *hyd_cached
) {
    int ie;
    double a, b, d, z;
    double rq0[MAXRRNE];
    double xegrid[MAXRRNE], log_xegrid[MAXRRNE];

    if (hyd_cached) {
        rqc[0] = hyd_cached[0];
        rqc[1] = hyd_cached[1];
        rqc[2] = hyd_cached[2];
    } else {
        z = GetResidualZ();
        RRRadialQkHydrogenicParams(3, rqc, z, nq, nkl);
    }
    for (ie = 0; ie < n_eg; ie++) {
        xegrid[ie] = 1.0 + eg_loc[ie] / eb0;
        log_xegrid[ie] = log(xegrid[ie]);
    }
    for (ie = n_eg - 2; ie > 2; ie--) {
        a = log(tq[ie + 1] / tq[ie]);
        b = xegrid[ie + 1] / xegrid[ie];
        d = (sqrt(xegrid[ie]) + rqc[2]) / (sqrt(xegrid[ie + 1]) + rqc[2]);
        b = log(b);
        d = log(d) + 0.5 * b;
        if (d > 0.05) {
            z = (a + (4.5 + nkl) * b) / d;
            if (a < 0.0 && z > 0.0) {
                rqc[1] = z;
                break;
            }
        }
    }
    RRRadialQkFromFit(3, rqc, n_eg, xegrid, log_xegrid, rq0, NULL, 0, &nkl);
    ie++;
    a = eb0 * tq[ie] / rq0[ie];
    rqc[0] *= a;
    rqc[3] = eb0;
    for (ie++; ie < n_eg; ie++) {
        tq[ie] = a * (rq0[ie] / eb0);
    }
    for (ie = 0; ie < n_eg; ie++) {
        rqu[ie] = tq[ie] * (eb + eg_loc[ie]);
    }
}

/*
 * finalize_rr_channels(qk_mode_eff, egrid_seq, usr_egrid_seq, usr_egrid_type,
 *                      eb_bytes, eb0_bytes, nq_bytes, nkl_bytes, two_jb_bytes, two_jf_bytes, tq_bytes)
 *   -> (rqu_bytes, cs_pi_bytes, cs_rr_bytes, fit_bytes)
 *
 *   Applies exact FAC BoundFreeOSFit / QK_INTERPOLATE / QK_EXACT and converts rqu to
 *   float64 cs_pi (1e-20 cm^2), cs_rr (1e-20 cm^2), and fit params [p0, p1, p2, p3_eV].
 */
static PyObject *py_finalize_rr_channels(PyObject *self, PyObject *args) {
    int qk_mode_eff = QK_FIT, usr_egrid_type = 1;
    PyObject *eg_seq = NULL, *usr_seq = NULL;
    Py_buffer b_eb, b_eb0, b_nq, b_nkl, b_2jb, b_2jf, b_tq;
    if (!PyArg_ParseTuple(
            args, "iOOiy*y*y*y*y*y*y*",
            &qk_mode_eff, &eg_seq, &usr_seq, &usr_egrid_type,
            &b_eb, &b_eb0, &b_nq, &b_nkl, &b_2jb, &b_2jf, &b_tq
        )) {
        return NULL;
    }

    int n_eg = (int)PySequence_Size(eg_seq);
    int n_usr = (int)PySequence_Size(usr_seq);
    if (n_eg <= 0 || n_eg > MAXRRNE || n_usr <= 0 || n_usr > MAXRRNUSR) {
        PyBuffer_Release(&b_eb); PyBuffer_Release(&b_eb0); PyBuffer_Release(&b_nq);
        PyBuffer_Release(&b_nkl); PyBuffer_Release(&b_2jb); PyBuffer_Release(&b_2jf);
        PyBuffer_Release(&b_tq);
        PyErr_SetString(PyExc_ValueError, "Invalid RR egrid/usr_egrid size");
        return NULL;
    }

    double egrid_loc[MAXRRNE], usr_loc[MAXRRNUSR];
    for (int i = 0; i < n_eg; i++) {
        PyObject *o = PySequence_GetItem(eg_seq, i);
        egrid_loc[i] = PyFloat_AsDouble(o);
        Py_DECREF(o);
    }
    for (int i = 0; i < n_usr; i++) {
        PyObject *o = PySequence_GetItem(usr_seq, i);
        usr_loc[i] = PyFloat_AsDouble(o);
        Py_DECREF(o);
    }

    size_t n_chan = (size_t)b_eb.len / sizeof(double);
    if (b_tq.len != (Py_ssize_t)(n_chan * (size_t)n_eg * sizeof(double))) {
        PyBuffer_Release(&b_eb); PyBuffer_Release(&b_eb0); PyBuffer_Release(&b_nq);
        PyBuffer_Release(&b_nkl); PyBuffer_Release(&b_2jb); PyBuffer_Release(&b_2jf);
        PyBuffer_Release(&b_tq);
        PyErr_SetString(PyExc_ValueError, "tq_bytes length mismatch with n_chan * n_egrid");
        return NULL;
    }

    const double *eb = (const double *)b_eb.buf;
    const double *eb0 = (const double *)b_eb0.buf;
    const int32_t *nq = (const int32_t *)b_nq.buf;
    const int32_t *nkl = (const int32_t *)b_nkl.buf;
    const int32_t *two_jb = (const int32_t *)b_2jb.buf;
    const int32_t *two_jf = (const int32_t *)b_2jf.buf;
    const double *tq_in = (const double *)b_tq.buf;

    size_t out_n = (n_chan > 0 ? n_chan : 1);
    double *out_rqu = (double *)calloc(out_n * (size_t)n_usr, sizeof(double));
    double *out_pi = (double *)calloc(out_n * (size_t)n_usr, sizeof(double));
    double *out_rr = (double *)calloc(out_n * (size_t)n_usr, sizeof(double));
    double *out_fit = (double *)calloc(out_n * 4, sizeof(double));
    if (!out_rqu || !out_pi || !out_rr || !out_fit) {
        free(out_rqu); free(out_pi); free(out_rr); free(out_fit);
        PyBuffer_Release(&b_eb); PyBuffer_Release(&b_eb0); PyBuffer_Release(&b_nq);
        PyBuffer_Release(&b_nkl); PyBuffer_Release(&b_2jb); PyBuffer_Release(&b_2jf);
        PyBuffer_Release(&b_tq);
        return PyErr_NoMemory();
    }

    double c_phi = 2.0 * PI * FINE_STRUCTURE_CONST * AREA_AU20;
    int is_uta_mode = 0;
    double hyd_p[64][64][3];
    uint8_t hyd_ok[64][64];
    if (qk_mode_eff == QK_FIT && !is_uta_mode) {
        fac2_prewarm_hyd_params(nq, nkl, n_chan, hyd_p, hyd_ok);
    }

#pragma omp parallel for schedule(static)
    for (size_t c = 0; c < n_chan; c++) {
        double tq_c[MAXRRNE], rqu_c[MAXRRNUSR], rqc_c[4];
        double log_eg[MAXRRNE], log_us[MAXRRNUSR];
        memcpy(tq_c, tq_in + c * (size_t)n_eg, (size_t)n_eg * sizeof(double));
        rqc_c[0] = rqc_c[1] = rqc_c[2] = rqc_c[3] = 0.0;

        if (qk_mode_eff == QK_FIT) {
            if (!is_uta_mode) {
                int n_i = (int)nq[c], kl_i = (int)nkl[c];
                const double *hp = (n_i > 0 && n_i < 64 && kl_i >= 0 && kl_i < n_i && hyd_ok[n_i][kl_i]) ? hyd_p[n_i][kl_i] : NULL;
                fac2_bound_free_os_fit_local(rqu_c, rqc_c, tq_c, n_i, kl_i, eb[c], eb0[c], n_eg, egrid_loc, hp);
            } else {
                BoundFreeOSFit(rqu_c, rqc_c, tq_c, (int)nq[c], (int)nkl[c], eb[c], eb0[c]);
            }
            out_fit[c * 4 + 0] = rqc_c[0];
            out_fit[c * 4 + 1] = rqc_c[1];
            out_fit[c * 4 + 2] = rqc_c[2];
            out_fit[c * 4 + 3] = rqc_c[3] * HARTREE_EV;
        } else {
            for (int ie = 0; ie < n_eg; ie++) {
                tq_c[ie] *= (eb[c] + egrid_loc[ie]);
            }
            if (qk_mode_eff == QK_INTERPOLATE) {
                for (int ie = 0; ie < n_eg; ie++) {
                    log_eg[ie] = log(eb[c] + egrid_loc[ie]);
                    tq_c[ie] = log(tq_c[ie] > 1e-300 ? tq_c[ie] : 1e-300);
                }
                for (int ie = 0; ie < n_usr; ie++) {
                    log_us[ie] = log(eb[c] + usr_loc[ie]);
                }
                int np = 3, nd = n_eg, ni = n_usr;
                uvip3p_(&np, &nd, log_eg, tq_c, &ni, log_us, rqu_c);
                for (int ie = 0; ie < n_usr; ie++) {
                    rqu_c[ie] = exp(rqu_c[ie]);
                }
            } else {
                for (int ie = 0; ie < n_usr; ie++) {
                    rqu_c[ie] = tq_c[ie];
                }
            }
        }

        double gb = (double)(two_jb[c] + 1);
        double gf = (double)(two_jf[c] + 1);
        for (int t = 0; t < n_usr; t++) {
            double ee = (usr_egrid_type == 0) ? (usr_loc[t] - eb[c]) : usr_loc[t];
            double eph = ee + eb[c];
            double strength = rqu_c[t];
            double phi0 = c_phi * strength;
            double pi_val = phi0 / gb;
            double rr_val = 0.0;
            if (ee > 0.0) {
                double aw_ph = FINE_STRUCTURE_CONST * eph;
                rr_val = phi0 * (aw_ph * aw_ph) / (2.0 * ee * (1.0 + 0.5 * FINE_STRUCTURE_CONST2 * ee) * gf);
            }
            out_rqu[c * (size_t)n_usr + (size_t)t] = strength;
            out_pi[c * (size_t)n_usr + (size_t)t] = pi_val;
            out_rr[c * (size_t)n_usr + (size_t)t] = rr_val;
        }
    }

    PyBuffer_Release(&b_eb); PyBuffer_Release(&b_eb0); PyBuffer_Release(&b_nq);
    PyBuffer_Release(&b_nkl); PyBuffer_Release(&b_2jb); PyBuffer_Release(&b_2jf);
    PyBuffer_Release(&b_tq);

    PyObject *o0 = PyBytes_FromStringAndSize((const char *)out_rqu, (Py_ssize_t)(n_chan * (size_t)n_usr * sizeof(double)));
    PyObject *o1 = PyBytes_FromStringAndSize((const char *)out_pi, (Py_ssize_t)(n_chan * (size_t)n_usr * sizeof(double)));
    PyObject *o2 = PyBytes_FromStringAndSize((const char *)out_rr, (Py_ssize_t)(n_chan * (size_t)n_usr * sizeof(double)));
    PyObject *o3 = PyBytes_FromStringAndSize((const char *)out_fit, (Py_ssize_t)(n_chan * 4 * sizeof(double)));
    free(out_rqu); free(out_pi); free(out_rr); free(out_fit);
    if (!o0 || !o1 || !o2 || !o3) {
        Py_XDECREF(o0); Py_XDECREF(o1); Py_XDECREF(o2); Py_XDECREF(o3);
        return NULL;
    }
    PyObject *ret = Py_BuildValue("(OOOO)", o0, o1, o2, o3);
    Py_DECREF(o0); Py_DECREF(o1); Py_DECREF(o2); Py_DECREF(o3);
    return ret;
}

/*
 * cleanup_rec_subband(reset_all_grids)
 *   Frees continuum radial/pk/qk caches between sub-bands (matching recombination.c:3669-3677, 4141-4153).
 */
static PyObject *py_cleanup_rec_subband(PyObject *self, PyObject *args) {
    int reset_all = 0;
    if (!PyArg_ParseTuple(args, "i", &reset_all)) return NULL;
    ReinitRadial(2);
    FreeRecQk();
    FreeRecPk();
    if (reset_all) {
        ReinitRecombination(1);
    }
    Py_RETURN_NONE;
}

/*
 * prep_and_build_ai_subband(compact_tasks, emin_ha, emax_ha, k_pairs, nele)
 *   compact_tasks: sequence of (ih_f, ih_b, f_rows_int32_bytes, b_rows_int32_bytes)
 *   -> (e_set, n_egrid, egrid_list, blocks)
 *
 *   Each entry in `blocks` is (ih_f, ih_b, nf, nb, nkappaf, j1_bound, j2_free, W_bytes),
 *   where W has compact active shape (n_egrid * nkappaf, nf, nb) float64.
 */
static PyObject *py_prep_and_build_ai_subband(PyObject *self, PyObject *args) {
    sync_fac_omp_threads();
    PyObject *pairs_seq = NULL;
    double emin_ha = 0.0, emax_ha = 0.0;
    int k_pairs = 0, nele = 0;
    if (!PyArg_ParseTuple(args, "Oddii", &pairs_seq, &emin_ha, &emax_ha, &k_pairs, &nele)) {
        return NULL;
    }

    AI_HEADER hdr0;
    memset(&hdr0, 0, sizeof(hdr0));
    PrepAIHeader(&hdr0, nele, 0.0);
    int e_set = (hdr0.n_egrid > 0 && hdr0.egrid && hdr0.egrid[0] >= 0.0) ? 1 : 0;

    if (!e_set) {
        double a = (emax_ha - emin_ha) / (0.5 * (emax_ha + emin_ha));
        if (a < EPS3) {
            double mid = 0.5 * (emin_ha + emax_ha);
            SetPEGrid(1, mid, mid, 0.0);
        } else if (a < 0.4) {
            SetPEGrid(2, emin_ha, emax_ha, 0.0);
        } else if (a < 1.0) {
            int ng = (k_pairs == 2) ? 2 : 3;
            SetPEGrid(ng, emin_ha, emax_ha, 0.0);
        } else {
            int ng = (k_pairs == 2) ? 2 : 4;
            SetPEGrid(ng, emin_ha, emax_ha, 0.0);
        }
    }

    AI_HEADER hdr;
    memset(&hdr, 0, sizeof(hdr));
    PrepAIHeader(&hdr, nele, 0.0);
    int n_eg = hdr.n_egrid;
    if (n_eg <= 0 || !hdr.egrid) {
        PyErr_SetString(PyExc_RuntimeError, "PrepAIHeader returned empty egrid");
        return NULL;
    }

    int nhams = 0;
    SHAMILTON *hams = GetSHamilton(&nhams);
    FB_COMPACT_TASK *tasks = NULL;
    int ntasks = 0;
    if (parse_fb_compact_tasks(pairs_seq, nhams, hams, &tasks, &ntasks) < 0) return NULL;

    size_t nt_alloc = (size_t)(ntasks > 0 ? ntasks : 1);
    ANGZ_DATUM **ads2 = (ANGZ_DATUM **)calloc(nt_alloc, sizeof(ANGZ_DATUM *));
    ANGZ_DATUM **ads1 = (ANGZ_DATUM **)calloc(nt_alloc, sizeof(ANGZ_DATUM *));
    int *ns2_arr = (int *)calloc(nt_alloc, sizeof(int));
    int *ns1_arr = (int *)calloc(nt_alloc, sizeof(int));
    int *j1_arr = (int *)calloc(nt_alloc, sizeof(int));
    int *j2_arr = (int *)calloc(nt_alloc, sizeof(int));
    int *jmin_arr = (int *)calloc(nt_alloc, sizeof(int));
    int *nkap_arr = (int *)calloc(nt_alloc, sizeof(int));
    if (!ads2 || !ads1 || !ns2_arr || !ns1_arr || !j1_arr || !j2_arr || !jmin_arr || !nkap_arr) {
        free(ads2); free(ads1); free(ns2_arr); free(ns1_arr);
        free(j1_arr); free(j2_arr); free(jmin_arr); free(nkap_arr);
        free_fb_compact_tasks(tasks, ntasks);
        return PyErr_NoMemory();
    }

    for (int t = 0; t < ntasks; t++) {
        int p1 = 0, j1 = 0, p2 = 0, j2 = 0;
        DecodePJ(hams[tasks[t].ih_b].pj, &p1, &j1);
        DecodePJ(hams[tasks[t].ih_f].pj, &p2, &j2);
        j1_arr[t] = j1;
        j2_arr[t] = j2;
        jmin_arr[t] = abs(j1 - j2);
        nkap_arr[t] = 2 * (((j1 + j2) - jmin_arr[t]) / 2 + 1);
    }

    /* OMP Stage 1: build AngularZxZFreeBoundStates & AngularZFreeBoundStates across all cores */
#pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < ntasks; t++) {
        ANGZ_DATUM *ad2 = NULL;
        ANGZ_DATUM *ad1 = NULL;
        ns2_arr[t] = AngularZxZFreeBoundStates(&ad2, tasks[t].ih_f, tasks[t].ih_b);
        ns1_arr[t] = AngularZFreeBoundStates(&ad1, tasks[t].ih_f, tasks[t].ih_b);
        ads2[t] = ad2;
        ads1[t] = ad1;
    }

    /* Stage 2: scan ONLY active (f_rows[ir], b_rows[jr]) cells to gather unique kappaf & AIRadialPk keys */
    size_t kap_cap = 256, n_kap = 0;
    int *kap_keys = (int *)malloc(kap_cap * sizeof(int));
    size_t pk_cap = 4096, n_pk = 0;
    AI_PK_KEY *pk_keys = (AI_PK_KEY *)malloc(pk_cap * sizeof(AI_PK_KEY));
    if (!kap_keys || !pk_keys) {
        free(kap_keys); free(pk_keys);
        free(ads2); free(ads1); free(ns2_arr); free(ns1_arr);
        free(j1_arr); free(j2_arr); free(jmin_arr); free(nkap_arr);
        free_fb_compact_tasks(tasks, ntasks);
        return PyErr_NoMemory();
    }

    for (int t = 0; t < ntasks; t++) {
        int nf = tasks[t].nf, nb = tasks[t].nb, full_nb_b = tasks[t].full_nb_b;
        const int32_t *fr = tasks[t].f_rows;
        const int32_t *br = tasks[t].b_rows;
        int jmin = jmin_arr[t], nkappaf = nkap_arr[t];

        if (ns2_arr[t] > 0 && ads2[t] && ads2[t]->angz) {
            ANGZ_DATUM *ad2 = ads2[t];
            for (int ir = 0; ir < nf; ir++) {
                size_t row_off = (size_t)fr[ir] * (size_t)full_nb_b;
                for (int jr = 0; jr < nb; jr++) {
                    ANGZ_ARY *ary = ad2->angz[row_off + (size_t)br[jr]];
                    if (!ary || ary->nz <= 0 || !ary->az) continue;
                    ANGULAR_ZxZMIX *ang_sub = (ANGULAR_ZxZMIX *)ary->az;
                    for (int m = 0; m < ary->nz; m++) {
                        int jf = ang_sub[m].k0;
                        int kb = ang_sub[m].k1;
                        int k0 = ang_sub[m].k2;
                        int k1 = ang_sub[m].k3;
                        int klfp = GetLFromKappa(GetOrbital(kb)->kappa)
                                 + GetLFromKappa(GetOrbital(k0)->kappa)
                                 + GetLFromKappa(GetOrbital(k1)->kappa);
                        int ij = jf - jmin;
                        if (ij < 0 || ij >= nkappaf) continue;
                        for (int ik = -1; ik <= 1; ik += 2) {
                            int klf = jf + ik;
                            if (klf < 0 || IsOdd((klfp + klf) / 2)) continue;
                            int kappaf = GetKappaFromJL(jf, klf);
                            if (n_kap >= kap_cap) {
                                kap_cap *= 2;
                                kap_keys = (int *)realloc(kap_keys, kap_cap * sizeof(int));
                            }
                            kap_keys[n_kap++] = kappaf;
                            if (n_pk >= pk_cap) {
                                pk_cap *= 2;
                                pk_keys = (AI_PK_KEY *)realloc(pk_keys, pk_cap * sizeof(AI_PK_KEY));
                            }
                            pk_keys[n_pk].k = ang_sub[m].k;
                            pk_keys[n_pk].k0 = k0;
                            pk_keys[n_pk].k1 = k1;
                            pk_keys[n_pk].kb = kb;
                            pk_keys[n_pk].kappaf = kappaf;
                            n_pk++;
                        }
                    }
                }
            }
        }
        if (ns1_arr[t] > 0 && ads1[t] && ads1[t]->angz) {
            ANGZ_DATUM *ad1 = ads1[t];
            for (int ir = 0; ir < nf; ir++) {
                size_t row_off = (size_t)fr[ir] * (size_t)full_nb_b;
                for (int jr = 0; jr < nb; jr++) {
                    ANGZ_ARY *ary = ad1->angz[row_off + (size_t)br[jr]];
                    if (!ary || ary->nz != 1 || !ary->az) continue;
                    int kb = ((ANGULAR_ZFB *)ary->az)->kb;
                    int kappaf = GetOrbital(kb)->kappa;
                    if (n_kap >= kap_cap) {
                        kap_cap *= 2;
                        kap_keys = (int *)realloc(kap_keys, kap_cap * sizeof(int));
                    }
                    kap_keys[n_kap++] = kappaf;
                }
            }
        }
    }

    /* Deduplicate kappaf and pre-solve continuum Dirac orbitals in parallel across all cores */
    size_t n_kap_uniq = 0;
    if (n_kap > 0) {
        qsort(kap_keys, n_kap, sizeof(int), cmp_int_asc);
        n_kap_uniq = 1;
        for (size_t i = 1; i < n_kap; i++) {
            if (kap_keys[i] != kap_keys[n_kap_uniq - 1]) {
                kap_keys[n_kap_uniq++] = kap_keys[i];
            }
        }
    }
    size_t n_orb_jobs = n_kap_uniq * (size_t)n_eg;
#pragma omp parallel for schedule(dynamic)
    for (size_t j = 0; j < n_orb_jobs; j++) {
        int kappaf = kap_keys[j / (size_t)n_eg];
        double e = hdr.egrid[j % (size_t)n_eg];
        OrbitalIndex(0, kappaf, e);
    }
    free(kap_keys);

    /* Deduplicate 5-tuples and precompute all 2e Slater AIRadialPk in parallel across all cores */
    size_t n_pk_uniq = 0;
    if (n_pk > 0) {
        qsort(pk_keys, n_pk, sizeof(AI_PK_KEY), cmp_ai_pk_key);
        n_pk_uniq = 1;
        for (size_t i = 1; i < n_pk; i++) {
            if (cmp_ai_pk_key(&pk_keys[i], &pk_keys[n_pk_uniq - 1]) != 0) {
                pk_keys[n_pk_uniq++] = pk_keys[i];
            }
        }
    }
#pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < n_pk_uniq; i++) {
        double *ai_pk = NULL;
        AIRadialPk(&ai_pk, 0.0, pk_keys[i].k0, pk_keys[i].k1, pk_keys[i].kb, pk_keys[i].kappaf, pk_keys[i].k, 0);
    }
    free(pk_keys);

    /* OMP Stage 3: assemble compact W[n_eg * nkappaf, nf, nb] per task from cached tables */
    double **W_arr = (double **)calloc(nt_alloc, sizeof(double *));
    int *nz_arr = (int *)calloc(nt_alloc, sizeof(int));
    if (!W_arr || !nz_arr) {
        free(W_arr); free(nz_arr);
        free(ads2); free(ads1); free(ns2_arr); free(ns1_arr);
        free(j1_arr); free(j2_arr); free(jmin_arr); free(nkap_arr);
        free_fb_compact_tasks(tasks, ntasks);
        return PyErr_NoMemory();
    }

#pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < ntasks; t++) {
        int nf = tasks[t].nf, nb = tasks[t].nb, full_nb_b = tasks[t].full_nb_b;
        const int32_t *fr = tasks[t].f_rows;
        const int32_t *br = tasks[t].b_rows;
        int j1 = j1_arr[t], j2 = j2_arr[t], jmin = jmin_arr[t], nkappaf = nkap_arr[t];
        size_t plane = (size_t)nf * (size_t)nb;
        size_t n_planes = (size_t)n_eg * (size_t)nkappaf;

        double *W = (double *)calloc(n_planes * plane, sizeof(double));
        if (!W) continue;
        int any_nz = 0;

        if (ns2_arr[t] > 0 && ads2[t] && ads2[t]->angz) {
            ANGZ_DATUM *ad2 = ads2[t];
            for (int ir = 0; ir < nf; ir++) {
                size_t row_off = (size_t)fr[ir] * (size_t)full_nb_b;
                size_t dst_row = (size_t)ir * (size_t)nb;
                for (int jr = 0; jr < nb; jr++) {
                    ANGZ_ARY *ary = ad2->angz[row_off + (size_t)br[jr]];
                    if (!ary || ary->nz <= 0 || !ary->az) continue;
                    ANGULAR_ZxZMIX *ang_sub = (ANGULAR_ZxZMIX *)ary->az;
                    size_t cell = dst_row + (size_t)jr;
                    for (int m = 0; m < ary->nz; m++) {
                        int jf = ang_sub[m].k0;
                        int kb = ang_sub[m].k1;
                        int k0 = ang_sub[m].k2;
                        int k1 = ang_sub[m].k3;
                        double coeff = ang_sub[m].coeff;
                        int klfp = GetLFromKappa(GetOrbital(kb)->kappa)
                                 + GetLFromKappa(GetOrbital(k0)->kappa)
                                 + GetLFromKappa(GetOrbital(k1)->kappa);
                        int ij = jf - jmin;
                        if (ij < 0 || ij >= nkappaf) continue;
                        for (int ik = -1; ik <= 1; ik += 2) {
                            int klf = jf + ik;
                            if (klf < 0 || IsOdd((klfp + klf) / 2)) continue;
                            int kappaf = GetKappaFromJL(jf, klf);
                            double *ai_pk = NULL;
                            int rc = AIRadialPk(&ai_pk, 0.0, k0, k1, kb, kappaf, ang_sub[m].k, 0);
                            if (rc < 0 || !ai_pk) continue;
                            int ip_idx = (ik == -1) ? ij : (ij + 1);
                            if (ip_idx < 0 || ip_idx >= nkappaf) continue;
                            for (int g = 0; g < n_eg; g++) {
                                W[((size_t)g * (size_t)nkappaf + (size_t)ip_idx) * plane + cell] += ai_pk[g] * coeff;
                            }
                            any_nz = 1;
                        }
                    }
                }
            }
        }

        if (ns1_arr[t] > 0 && ads1[t] && ads1[t]->angz) {
            ANGZ_DATUM *ad1 = ads1[t];
            double ai_pk0[MAXRRNE];
            for (int ir = 0; ir < nf; ir++) {
                size_t row_off = (size_t)fr[ir] * (size_t)full_nb_b;
                size_t dst_row = (size_t)ir * (size_t)nb;
                for (int jr = 0; jr < nb; jr++) {
                    ANGZ_ARY *ary = ad1->angz[row_off + (size_t)br[jr]];
                    if (!ary || ary->nz != 1 || !ary->az) continue;
                    ANGULAR_ZFB *zfb = (ANGULAR_ZFB *)ary->az;
                    int kb = zfb->kb;
                    double coeff = zfb->coeff;
                    int kappaf = GetOrbital(kb)->kappa;
                    int jf = 0, klf = 0;
                    GetJLFromKappa(kappaf, &jf, &klf);
                    int ij = jf - jmin;
                    int ik = klf - jf;
                    int ip_idx = (ik == -1) ? ij : (ij + 1);
                    if (ij < 0 || ip_idx < 0 || ip_idx >= nkappaf) continue;
                    AIRadial1E(ai_pk0, kb, kappaf, 0.0);
                    double sgn = 1.0;
                    if (j2 > j1) {
                        if (IsEven(ij / 2)) sgn = -1.0;
                    } else {
                        if (IsOdd(ij / 2)) sgn = -1.0;
                    }
                    double sc = sgn * coeff;
                    size_t cell = dst_row + (size_t)jr;
                    for (int g = 0; g < n_eg; g++) {
                        W[((size_t)g * (size_t)nkappaf + (size_t)ip_idx) * plane + cell] += ai_pk0[g] * sc;
                    }
                    any_nz = 1;
                }
            }
        }

        if (any_nz) {
            W_arr[t] = W;
            nz_arr[t] = 1;
        } else {
            free(W);
        }
    }

    PyObject *blocks = PyList_New(0);
    if (!blocks) {
        for (int t = 0; t < ntasks; t++) free(W_arr[t]);
        free(W_arr); free(nz_arr);
        free(ads2); free(ads1); free(ns2_arr); free(ns1_arr);
        free(j1_arr); free(j2_arr); free(jmin_arr); free(nkap_arr);
        free_fb_compact_tasks(tasks, ntasks);
        return NULL;
    }

    for (int t = 0; t < ntasks; t++) {
        if (!nz_arr[t] || !W_arr[t]) continue;
        size_t n_planes = (size_t)n_eg * (size_t)nkap_arr[t];
        size_t plane = (size_t)tasks[t].nf * (size_t)tasks[t].nb;
        PyObject *wbytes = PyBytes_FromStringAndSize(
            (const char *)W_arr[t], (Py_ssize_t)(n_planes * plane * sizeof(double))
        );
        free(W_arr[t]);
        W_arr[t] = NULL;
        PyObject *item = wbytes ? Py_BuildValue(
            "(iiiiiiiO)",
            tasks[t].ih_f, tasks[t].ih_b, tasks[t].nf, tasks[t].nb,
            nkap_arr[t], j1_arr[t], j2_arr[t], wbytes
        ) : NULL;
        Py_XDECREF(wbytes);
        if (!item || PyList_Append(blocks, item) < 0) {
            Py_XDECREF(item);
            Py_DECREF(blocks);
            for (int u = t + 1; u < ntasks; u++) free(W_arr[u]);
            free(W_arr); free(nz_arr);
            free(ads2); free(ads1); free(ns2_arr); free(ns1_arr);
            free(j1_arr); free(j2_arr); free(jmin_arr); free(nkap_arr);
            free_fb_compact_tasks(tasks, ntasks);
            return NULL;
        }
        Py_DECREF(item);
    }

    free(W_arr); free(nz_arr);
    free(ads2); free(ads1); free(ns2_arr); free(ns1_arr);
    free(j1_arr); free(j2_arr); free(jmin_arr); free(nkap_arr);
    free_fb_compact_tasks(tasks, ntasks);

    PyObject *eg_list = PyList_New(n_eg);
    if (!eg_list) {
        Py_DECREF(blocks);
        return NULL;
    }
    for (int g = 0; g < n_eg; g++) {
        PyList_SET_ITEM(eg_list, g, PyFloat_FromDouble(hdr.egrid[g]));
    }

    PyObject *ret = Py_BuildValue("(iiOO)", e_set, n_eg, eg_list, blocks);
    Py_DECREF(eg_list);
    Py_DECREF(blocks);
    return ret;
}

/*
 * eval_fac_rr_pairs(bound_ids, free_ids, multipole, n_usr) -> (rqu_bytes, fit_bytes, eb_bytes, kl_bytes)
 *   Calls native FAC BoundFreeOS directly in float64 on the live RR sub-band grid.
 */
static PyObject *py_eval_fac_rr_pairs(PyObject *self, PyObject *args) {
    PyObject *b_seq = NULL, *f_seq = NULL;
    int multipole = -1, n_usr = 6;
    if (!PyArg_ParseTuple(args, "OOii", &b_seq, &f_seq, &multipole, &n_usr)) return NULL;

    Py_ssize_t n = PySequence_Size(b_seq);
    if (n != PySequence_Size(f_seq) || n_usr <= 0 || n_usr > MAXRRNUSR) {
        PyErr_SetString(PyExc_ValueError, "Invalid sequence lengths or n_usr");
        return NULL;
    }
    size_t nn = (size_t)(n > 0 ? n : 1);
    double *rqu_all = (double *)calloc(nn * (size_t)n_usr, sizeof(double));
    double *fit_all = (double *)calloc(nn * 4, sizeof(double));
    double *eb_all = (double *)calloc(nn, sizeof(double));
    int32_t *kl_all = (int32_t *)calloc(nn, sizeof(int32_t));
    if (!rqu_all || !fit_all || !eb_all || !kl_all) {
        free(rqu_all); free(fit_all); free(eb_all); free(kl_all);
        return PyErr_NoMemory();
    }
    double rqu[MAXRRNUSR], qc[4];
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *ob = PySequence_GetItem(b_seq, i);
        PyObject *of = PySequence_GetItem(f_seq, i);
        int bid = (int)PyLong_AsLong(ob);
        int fid = (int)PyLong_AsLong(of);
        Py_DECREF(ob); Py_DECREF(of);
        double eb = 0.0;
        memset(rqu, 0, sizeof(rqu));
        memset(qc, 0, sizeof(qc));
        int kl = BoundFreeOS(rqu, qc, &eb, bid, fid, multipole);
        kl_all[i] = kl;
        eb_all[i] = eb;
        if (kl >= 0) {
            memcpy(rqu_all + (size_t)i * (size_t)n_usr, rqu, (size_t)n_usr * sizeof(double));
            fit_all[(size_t)i * 4 + 0] = qc[0];
            fit_all[(size_t)i * 4 + 1] = qc[1];
            fit_all[(size_t)i * 4 + 2] = qc[2];
            fit_all[(size_t)i * 4 + 3] = qc[3] * HARTREE_EV;
        }
    }
    PyObject *b0 = PyBytes_FromStringAndSize((const char *)rqu_all, (Py_ssize_t)((size_t)n * (size_t)n_usr * sizeof(double)));
    PyObject *b1 = PyBytes_FromStringAndSize((const char *)fit_all, (Py_ssize_t)((size_t)n * 4 * sizeof(double)));
    PyObject *b2 = PyBytes_FromStringAndSize((const char *)eb_all, (Py_ssize_t)((size_t)n * sizeof(double)));
    PyObject *b3 = PyBytes_FromStringAndSize((const char *)kl_all, (Py_ssize_t)((size_t)n * sizeof(int32_t)));
    free(rqu_all); free(fit_all); free(eb_all); free(kl_all);
    if (!b0 || !b1 || !b2 || !b3) {
        Py_XDECREF(b0); Py_XDECREF(b1); Py_XDECREF(b2); Py_XDECREF(b3);
        return NULL;
    }
    PyObject *ret = Py_BuildValue("(OOOO)", b0, b1, b2, b3);
    Py_DECREF(b0); Py_DECREF(b1); Py_DECREF(b2); Py_DECREF(b3);
    return ret;
}

/*
 * eval_fac_ai_pairs(bound_ids, free_ids) -> (rate_s_bytes, de_ha_bytes)
 *   Calls native FAC AutoionizeRate directly in float64 on the live AI sub-band grid.
 */
static PyObject *py_eval_fac_ai_pairs(PyObject *self, PyObject *args) {
    PyObject *b_seq = NULL, *f_seq = NULL;
    if (!PyArg_ParseTuple(args, "OO", &b_seq, &f_seq)) return NULL;

    Py_ssize_t n = PySequence_Size(b_seq);
    if (n != PySequence_Size(f_seq)) {
        PyErr_SetString(PyExc_ValueError, "bound_ids and free_ids must have the same length");
        return NULL;
    }
    size_t nn = (size_t)(n > 0 ? n : 1);
    double *rate_all = (double *)calloc(nn, sizeof(double));
    double *de_all = (double *)calloc(nn, sizeof(double));
    if (!rate_all || !de_all) {
        free(rate_all); free(de_all);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *ob = PySequence_GetItem(b_seq, i);
        PyObject *of = PySequence_GetItem(f_seq, i);
        int bid = (int)PyLong_AsLong(ob);
        int fid = (int)PyLong_AsLong(of);
        Py_DECREF(ob); Py_DECREF(of);
        LEVEL *lb = GetLevel(bid);
        LEVEL *lf = GetLevel(fid);
        if (!lb || !lf) continue;
        double e = lb->energy - lf->energy;
        if (e <= 0.0) continue;
        double r_au = 0.0;
        int rc = AutoionizeRate(&r_au, &e, bid, fid, 0);
        if (rc >= 0) {
            rate_all[i] = r_au * RATE_AU;
            de_all[i] = e;
        }
    }
    PyObject *b0 = PyBytes_FromStringAndSize((const char *)rate_all, (Py_ssize_t)((size_t)n * sizeof(double)));
    PyObject *b1 = PyBytes_FromStringAndSize((const char *)de_all, (Py_ssize_t)((size_t)n * sizeof(double)));
    free(rate_all); free(de_all);
    if (!b0 || !b1) {
        Py_XDECREF(b0); Py_XDECREF(b1);
        return NULL;
    }
    PyObject *ret = Py_BuildValue("(OO)", b0, b1);
    Py_DECREF(b0); Py_DECREF(b1);
    return ret;
}

/* ============================================================================
 * Stage-3: GPU-Factored Collisional Excitation (CE) and Collisional Ionization (CI)
 * ============================================================================ */

typedef struct {
    int ih_lo;
    int ih_hi;
} CE_IH_PAIR;

static int cmp_ce_ih_pair(const void *a, const void *b) {
    const CE_IH_PAIR *pa = (const CE_IH_PAIR *)a;
    const CE_IH_PAIR *pb = (const CE_IH_PAIR *)b;
    if (pa->ih_lo != pb->ih_lo) return (pa->ih_lo < pb->ih_lo) ? -1 : 1;
    if (pa->ih_hi != pb->ih_hi) return (pa->ih_hi < pb->ih_hi) ? -1 : 1;
    return 0;
}

typedef struct {
    int k;
    int k0;
    int k1;
} CE_TUP3;

static int cmp_ce_tup3(const void *a, const void *b) {
    const CE_TUP3 *pa = (const CE_TUP3 *)a;
    const CE_TUP3 *pb = (const CE_TUP3 *)b;
    if (pa->k != pb->k) return (pa->k < pb->k) ? -1 : 1;
    if (pa->k0 != pb->k0) return (pa->k0 < pb->k0) ? -1 : 1;
    if (pa->k1 != pb->k1) return (pa->k1 < pb->k1) ? -1 : 1;
    return 0;
}

typedef struct {
    int k;
    int orig_k0;
    int orig_k1;
    int k0;
    int k1;
} CE_TASK_TUP;

/* Matches FAC structure.c:6401-6405: PackAngularZMix sorts by (k, orig_k0, orig_k1)
 * BEFORE AngZSwapBraKet swaps k0 <-> k1 when ih1 > ih2. */
static int cmp_ce_task_tup_orig(const void *a, const void *b) {
    const CE_TASK_TUP *pa = (const CE_TASK_TUP *)a;
    const CE_TASK_TUP *pb = (const CE_TASK_TUP *)b;
    if (pa->k != pb->k) return (pa->k < pb->k) ? -1 : 1;
    if (pa->orig_k0 != pb->orig_k0) return (pa->orig_k0 < pb->orig_k0) ? -1 : 1;
    if (pa->orig_k1 != pb->orig_k1) return (pa->orig_k1 < pb->orig_k1) ? -1 : 1;
    return 0;
}

typedef struct {
    int k;
    int k0_p;
    int k1_p;
    int k0_q;
    int k1_q;
} CE_QK_KEY;

static int cmp_ce_qk_key(const void *a, const void *b) {
    const CE_QK_KEY *pa = (const CE_QK_KEY *)a;
    const CE_QK_KEY *pb = (const CE_QK_KEY *)b;
    if (pa->k != pb->k) return (pa->k < pb->k) ? -1 : 1;
    if (pa->k0_p != pb->k0_p) return (pa->k0_p < pb->k0_p) ? -1 : 1;
    if (pa->k1_p != pb->k1_p) return (pa->k1_p < pb->k1_p) ? -1 : 1;
    if (pa->k0_q != pb->k0_q) return (pa->k0_q < pb->k0_q) ? -1 : 1;
    if (pa->k1_q != pb->k1_q) return (pa->k1_q < pb->k1_q) ? -1 : 1;
    return 0;
}

/*
 * init_ce_session(up_fac_ids_bytes) -> (ei_ha, qk_mode, te_set, e_set, usr_set, n_te0, n_eg0, n_usr0)
 *   Replicates SaveExcitation0 outer-shell binding energy scan (excitation.c:3959-3997)
 *   and asserts GetMaxKMBPT() == 0.
 */
static int g_ce_session_active = 0;
static int g_ce_user_te_set = 0;
static int g_ce_user_e_set = 0;
static int g_ce_user_usr_set = 0;
static int g_ce_n_te0 = 0;
static int g_ce_n_eg0 = 0;
static int g_ce_n_usr0 = 0;
static double g_ce_saved_te[MAXNTE];
static double g_ce_saved_eg[MAXNE + 2];
static double g_ce_saved_usr[MAXNUSR];

static void load_ce_user_grids(
    int nele,
    int *te_set0, int *e_set0, int *usr_set0,
    int *n_te0, int *n_eg0, int *n_usr0,
    double *saved_te, double *saved_eg, double *saved_usr
) {
    if (g_ce_session_active) {
        *te_set0 = g_ce_user_te_set;
        *e_set0 = g_ce_user_e_set;
        *usr_set0 = g_ce_user_usr_set;
        *n_te0 = g_ce_n_te0;
        *n_eg0 = g_ce_n_eg0;
        *n_usr0 = g_ce_n_usr0;
        if (*te_set0 && *n_te0 > 0 && *n_te0 <= MAXNTE) {
            memcpy(saved_te, g_ce_saved_te, (size_t)(*n_te0) * sizeof(double));
        }
        if (*e_set0 && *n_eg0 > 0 && *n_eg0 <= MAXNE) {
            memcpy(saved_eg, g_ce_saved_eg, (size_t)(*n_eg0) * sizeof(double));
        }
        if (*usr_set0 && *n_usr0 > 0 && *n_usr0 <= MAXNUSR) {
            memcpy(saved_usr, g_ce_saved_usr, (size_t)(*n_usr0) * sizeof(double));
        }
        return;
    }
    CE_HEADER hdr0;
    memset(&hdr0, 0, sizeof(hdr0));
    PrepCEHeader(&hdr0, nele, 0);
    *te_set0 = (hdr0.n_tegrid > 0 && hdr0.tegrid && hdr0.tegrid[0] >= 0.0) ? 1 : 0;
    *e_set0 = (hdr0.n_egrid > 0 && hdr0.egrid && hdr0.egrid[0] >= 0.0) ? 1 : 0;
    *usr_set0 = (hdr0.n_usr > 0 && hdr0.usr_egrid && hdr0.usr_egrid[0] >= 0.0) ? 1 : 0;
    *n_te0 = hdr0.n_tegrid;
    *n_eg0 = hdr0.n_egrid;
    *n_usr0 = hdr0.n_usr;
    if (*te_set0 && *n_te0 <= MAXNTE) memcpy(saved_te, hdr0.tegrid, (size_t)(*n_te0) * sizeof(double));
    if (*e_set0 && *n_eg0 <= MAXNE) memcpy(saved_eg, hdr0.egrid, (size_t)(*n_eg0) * sizeof(double));
    if (*usr_set0 && *n_usr0 <= MAXNUSR) memcpy(saved_usr, hdr0.usr_egrid, (size_t)(*n_usr0) * sizeof(double));
}

static PyObject *py_init_ce_session(PyObject *self, PyObject *args) {
    Py_buffer b_up;
    if (!PyArg_ParseTuple(args, "y*", &b_up)) return NULL;

    if (GetMaxKMBPT() != 0) {
        PyBuffer_Release(&b_up);
        PyErr_Format(
            PyExc_RuntimeError,
            "fac2 Stage-3 CE currently requires GetMaxKMBPT() == 0 (got %d)",
            GetMaxKMBPT()
        );
        return NULL;
    }

    ce_stencil_cache_clear();

    size_t nup = (size_t)b_up.len / sizeof(int32_t);
    const int32_t *up_ids = (const int32_t *)b_up.buf;
    double ei = 1E31;
    for (size_t j = 0; j < nup; j++) {
        LEVEL *lev2 = GetLevel((int)up_ids[j]);
        if (!lev2) continue;
        int k = -1;
        if (lev2->n_basis == 0) {
            CONFIG *cfg = GetConfigFromGroup(lev2->iham, lev2->pb);
            k = OrbitalIndex(cfg->shells[0].n, GetKappa(&cfg->shells[0]), 0.0);
        } else {
            SYMMETRY *sym = GetSymmetry(lev2->pj);
            STATE *st = (STATE *)ArrayGet(&(sym->states), lev2->pb);
            if (st->kgroup < 0) {
                k = st->kcfg;
            } else {
                CONFIG *cfg = GetConfig(st);
                k = OrbitalIndex(cfg->shells[0].n, GetKappa(&cfg->shells[0]), 0.0);
            }
        }
        if (k >= 0) {
            double e = -(GetOrbital(k)->energy);
            if (e < ei) ei = e;
        }
    }
    PyBuffer_Release(&b_up);

    CE_HEADER hdr0;
    memset(&hdr0, 0, sizeof(hdr0));
    PrepCEHeader(&hdr0, 0, 0);
    int te_set = (hdr0.n_tegrid > 0 && hdr0.tegrid && hdr0.tegrid[0] >= 0.0) ? 1 : 0;
    int e_set = (hdr0.n_egrid > 0 && hdr0.egrid && hdr0.egrid[0] >= 0.0) ? 1 : 0;
    int usr_set = (hdr0.n_usr > 0 && hdr0.usr_egrid && hdr0.usr_egrid[0] >= 0.0) ? 1 : 0;
    g_ce_session_active = 1;
    g_ce_user_te_set = te_set;
    g_ce_user_e_set = e_set;
    g_ce_user_usr_set = usr_set;
    g_ce_n_te0 = hdr0.n_tegrid;
    g_ce_n_eg0 = hdr0.n_egrid;
    g_ce_n_usr0 = hdr0.n_usr;
    if (te_set && g_ce_n_te0 <= MAXNTE) memcpy(g_ce_saved_te, hdr0.tegrid, (size_t)g_ce_n_te0 * sizeof(double));
    if (e_set && g_ce_n_eg0 <= MAXNE) memcpy(g_ce_saved_eg, hdr0.egrid, (size_t)g_ce_n_eg0 * sizeof(double));
    if (usr_set && g_ce_n_usr0 <= MAXNUSR) memcpy(g_ce_saved_usr, hdr0.usr_egrid, (size_t)g_ce_n_usr0 * sizeof(double));

    return Py_BuildValue(
        "(diiiiiii)",
        ei, hdr0.qk_mode, te_set, e_set, usr_set,
        hdr0.n_tegrid, hdr0.n_egrid, hdr0.n_usr
    );
}

/*
 * prep_and_build_ce_subband(compact_tasks, emin_ha, emax_ha, ei_ha, k_pairs, nele)
 *   compact_tasks: sequence of (ih1, ih2, r1_rows_int32_bytes, r2_rows_int32_bytes)
 *   -> (qk_mode, n_te, n_eg, n_usr, tegrid_list, egrid1_list, usr_egrid_list,
 *       bte, bms, blocks)
 */
static PyObject *py_prep_and_build_ce_subband(PyObject *self, PyObject *args) {
    sync_fac_omp_threads();
    PyObject *pairs_seq = NULL;
    double emin_ha = 0.0, emax_ha = 0.0, ei_ha = 0.0;
    int k_pairs = 0, nele = 0;
    if (!PyArg_ParseTuple(
            args, "Odddii",
            &pairs_seq, &emin_ha, &emax_ha, &ei_ha, &k_pairs, &nele
        )) {
        return NULL;
    }

    if (GetMaxKMBPT() != 0) {
        PyErr_SetString(PyExc_RuntimeError, "GetMaxKMBPT() != 0 not supported in Stage-3 CE");
        return NULL;
    }

    /* Clear any stale bound-bound type=-1 yk_array left over from Structure */
    FreeYkArray();

    /* Capture user-configured CE grids from session init before PrepCEUTA resets static arrays */
    int te_set0 = 0, e_set0 = 0, usr_set0 = 0;
    int n_te0 = 0, n_eg0 = 0, n_usr0 = 0;
    double saved_te[MAXNTE], saved_eg[MAXNE + 2], saved_usr[MAXNUSR];
    load_ce_user_grids(
        nele, &te_set0, &e_set0, &usr_set0,
        &n_te0, &n_eg0, &n_usr0,
        saved_te, saved_eg, saved_usr
    );

    /* Zero-cost static initializer: sets n_egrid1 = 7, egrid_type = 1, pw_type = 0,
     * usr_egrid_type = 1, and pw_scratch without evaluating any orbital loops (1 > 0). */
    PrepCEUTA(1, 0, 1, 0, 0, 0);

    if (te_set0) {
        SetCETEGridDetail(n_te0, saved_te);
    } else {
        double ratio = emax_ha / emin_ha;
        if (ratio < 1.001) {
            SetCETEGrid(1, 0.5 * (emax_ha + emin_ha), emax_ha);
        } else if (ratio < 1.5) {
            SetCETEGrid(2, emin_ha, emax_ha);
        } else if (ratio < 5.0) {
            SetCETEGrid((k_pairs == 2) ? 2 : 3, emin_ha, emax_ha);
        } else {
            SetCETEGrid((k_pairs == 2) ? 2 : 4, emin_ha, emax_ha);
        }
    }

    double e_mid = 0.5 * (emin_ha + emax_ha);
    double te0 = emax_ha;
    double rmin = 0.05;
    double rmax = 8.0;
    double emin_eg = rmin * e_mid;
    double emax_eg = (te0 > ei_ha) ? (rmax * te0) : (rmax * te0 * 3.0);
    if (e_set0) {
        SetCEEGridDetail(n_eg0, saved_eg);
    } else {
        SetCEEGrid(n_eg0 > 0 ? n_eg0 : 6, emin_eg, emax_eg, e_mid);
    }

    CE_HEADER hdr;
    memset(&hdr, 0, sizeof(hdr));
    PrepCEHeader(&hdr, nele, 0);
    if (usr_set0) {
        SetUsrCEEGridDetail(n_usr0, saved_usr);
    } else {
        SetUsrCEEGridDetail(hdr.n_egrid, hdr.egrid);
    }
    PrepCEHeader(&hdr, nele, 0);

    int n_te = hdr.n_tegrid;
    int n_eg = hdr.n_egrid;
    int n_eg1 = n_eg + 1;
    int n_usr = hdr.n_usr;

    /* Set high-energy Born anchor directly into excitation.c's static egrid[n_egrid] */
    double eborn_val = ((te0 > ei_ha) ? te0 : ei_ha) * EBORN;
    if (eborn_val < 2.0 * hdr.egrid[n_eg - 1]) {
        eborn_val = 2.0 * hdr.egrid[n_eg - 1];
    }
    hdr.egrid[n_eg] = eborn_val;

    CEPW_SCRATCH *pws = GetCEPWScratch();
    if (pws->nkl == 0) {
        SetCEPWGrid(0, NULL, NULL);
    }
    double e_zero = 0.0;
    double z_res = GetResidualZ();
    PrepCoulombBethe(1, n_te, n_eg, z_res, &e_zero, hdr.tegrid, hdr.egrid,
                     pws->nkl, pws->kl, 0);

    double bte = 0.0;
    BornFormFactorTE(&bte);
    double bms = BornMass();

    int nhams = 0;
    SHAMILTON *hams = GetSHamilton(&nhams);
    FB_COMPACT_TASK *tasks = NULL;
    int ntasks = 0;
    if (parse_fb_compact_tasks(pairs_seq, nhams, hams, &tasks, &ntasks) < 0) return NULL;

    /* OMP Phase A: unique (ih_lo, ih_hi) AngularZMixStates across CPU cores */
    CE_IH_PAIR *ih_keys = (CE_IH_PAIR *)malloc((size_t)(ntasks > 0 ? ntasks : 1) * sizeof(CE_IH_PAIR));
    if (!ih_keys) {
        free_fb_compact_tasks(tasks, ntasks);
        return PyErr_NoMemory();
    }
    for (int t = 0; t < ntasks; t++) {
        int a = tasks[t].ih_f;
        int b = tasks[t].ih_b;
        ih_keys[t].ih_lo = (a <= b) ? a : b;
        ih_keys[t].ih_hi = (a <= b) ? b : a;
    }
    size_t n_ih_uniq = 0;
    if (ntasks > 0) {
        qsort(ih_keys, (size_t)ntasks, sizeof(CE_IH_PAIR), cmp_ce_ih_pair);
        n_ih_uniq = 1;
        for (int i = 1; i < ntasks; i++) {
            if (cmp_ce_ih_pair(&ih_keys[i], &ih_keys[n_ih_uniq - 1]) != 0) {
                ih_keys[n_ih_uniq++] = ih_keys[i];
            }
        }
    }
    ANGZ_DATUM **uniq_ads = (ANGZ_DATUM **)calloc(n_ih_uniq > 0 ? n_ih_uniq : 1, sizeof(ANGZ_DATUM *));
    int *uniq_ns = (int *)calloc(n_ih_uniq > 0 ? n_ih_uniq : 1, sizeof(int));
    if (!uniq_ads || !uniq_ns) {
        free(ih_keys); free(uniq_ads); free(uniq_ns);
        free_fb_compact_tasks(tasks, ntasks);
        return PyErr_NoMemory();
    }

#pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < n_ih_uniq; i++) {
        ANGZ_DATUM *ad = NULL;
        int ns = AngularZMixStates(&ad, ih_keys[i].ih_lo, ih_keys[i].ih_hi);
        uniq_ads[i] = ad;
        uniq_ns[i] = ns;
    }

    /* Map each task to its unique (ih_lo, ih_hi) AngularZMixStates slot */
    ANGZ_DATUM **task_ads = (ANGZ_DATUM **)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(ANGZ_DATUM *));
    int *task_ns = (int *)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(int));
    CE_TASK_TUP **task_tups = (CE_TASK_TUP **)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(CE_TASK_TUP *));
    int *task_ntup = (int *)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(int));

    size_t tup3_cap = 256, n_tup3_all = 0;
    CE_TUP3 *tup3_all = (CE_TUP3 *)malloc(tup3_cap * sizeof(CE_TUP3));
    size_t qk_cap = 512, n_qk_all = 0;
    CE_QK_KEY *qk_all = (CE_QK_KEY *)malloc(qk_cap * sizeof(CE_QK_KEY));

    if (!task_ads || !task_ns || !task_tups || !task_ntup || !tup3_all || !qk_all) {
        free(ih_keys); free(uniq_ads); free(uniq_ns);
        free(task_ads); free(task_ns); free(task_tups); free(task_ntup);
        free(tup3_all); free(qk_all);
        free_fb_compact_tasks(tasks, ntasks);
        return PyErr_NoMemory();
    }

    /* Stage 2: discover distinct (k, orig_k0, orig_k1) tuples in FAC AngularZMix order */
    for (int t = 0; t < ntasks; t++) {
        int ih1 = tasks[t].ih_f;
        int ih2 = tasks[t].ih_b;
        int swapped = (ih1 > ih2) ? 1 : 0;
        CE_IH_PAIR key = { swapped ? ih2 : ih1, swapped ? ih1 : ih2 };
        CE_IH_PAIR *found_ih = (CE_IH_PAIR *)bsearch(
            &key, ih_keys, n_ih_uniq, sizeof(CE_IH_PAIR), cmp_ce_ih_pair
        );
        if (!found_ih) continue;
        size_t slot = (size_t)(found_ih - ih_keys);
        ANGZ_DATUM *ad = uniq_ads[slot];
        int ns = uniq_ns[slot];
        task_ads[t] = ad;
        task_ns[t] = ns;
        if (ns <= 0 || !ad || !ad->angz) continue;

        int nf1 = tasks[t].nf;
        int nf2 = tasks[t].nb;
        const int32_t *r1 = tasks[t].f_rows;
        const int32_t *r2 = tasks[t].b_rows;
        int stride_hi = hams[key.ih_hi].nbasis;

        int t_cap = 32, n_tup = 0;
        size_t raw_hits = 0;
        CE_TASK_TUP *tups = (CE_TASK_TUP *)malloc((size_t)t_cap * sizeof(CE_TASK_TUP));
        if (!tups) {
            for (int u = 0; u < t; u++) free(task_tups[u]);
            free(ih_keys); free(uniq_ads); free(uniq_ns);
            free(task_ads); free(task_ns); free(task_tups); free(task_ntup);
            free(tup3_all); free(qk_all);
            free_fb_compact_tasks(tasks, ntasks);
            return PyErr_NoMemory();
        }

        /* Scan in exact (b_lo, b_hi, m) order matching AngularZMix (structure.c:6354-6386) */
        int n_outer = swapped ? nf2 : nf1;
        int n_inner = swapped ? nf1 : nf2;
        const int32_t *r_outer = swapped ? r2 : r1;
        const int32_t *r_inner = swapped ? r1 : r2;
        for (int io = 0; io < n_outer; io++) {
            int b_lo = r_outer[io];
            size_t row_off = (size_t)b_lo * (size_t)stride_hi;
            for (int ii = 0; ii < n_inner; ii++) {
                int b_hi = r_inner[ii];
                ANGZ_ARY *ary = ad->angz[row_off + (size_t)b_hi];
                if (!ary || ary->nz <= 0 || !ary->az) continue;
                ANGULAR_ZMIX *ang_sub = (ANGULAR_ZMIX *)ary->az;
                for (int m = 0; m < ary->nz; m++) {
                    raw_hits++;
                    int k = ang_sub[m].k;
                    int orig_k0 = ang_sub[m].k0;
                    int orig_k1 = ang_sub[m].k1;
                    int k0 = swapped ? orig_k1 : orig_k0;
                    int k1 = swapped ? orig_k0 : orig_k1;
                    int seen = 0;
                    for (int u = 0; u < n_tup; u++) {
                        if (tups[u].k == k && tups[u].k0 == k0 && tups[u].k1 == k1) {
                            seen = 1;
                            break;
                        }
                    }
                    if (!seen) {
                        if (n_tup >= t_cap) {
                            t_cap *= 2;
                            tups = (CE_TASK_TUP *)realloc(tups, (size_t)t_cap * sizeof(CE_TASK_TUP));
                        }
                        tups[n_tup].k = k;
                        tups[n_tup].orig_k0 = orig_k0;
                        tups[n_tup].orig_k1 = orig_k1;
                        tups[n_tup].k0 = k0;
                        tups[n_tup].k1 = k1;
                        n_tup++;
                    }
                }
            }
        }
        if (n_tup == 0) {
            free(tups);
            continue;
        }
        /* Match FAC PackAngularZMix (structure.c:6642) + AngZSwapBraKet (structure.c:6404) */
        if (raw_hits > 2) {
            qsort(tups, (size_t)n_tup, sizeof(CE_TASK_TUP), cmp_ce_task_tup_orig);
        }
        task_tups[t] = tups;
        task_ntup[t] = n_tup;

        for (int p = 0; p < n_tup; p++) {
            if (n_tup3_all >= tup3_cap) {
                tup3_cap *= 2;
                tup3_all = (CE_TUP3 *)realloc(tup3_all, tup3_cap * sizeof(CE_TUP3));
            }
            tup3_all[n_tup3_all].k = tups[p].k;
            tup3_all[n_tup3_all].k0 = tups[p].k0;
            tup3_all[n_tup3_all].k1 = tups[p].k1;
            n_tup3_all++;
            for (int q = p; q < n_tup; q++) {
                if (tups[p].k != tups[q].k) continue;
                if (n_qk_all >= qk_cap) {
                    qk_cap *= 2;
                    qk_all = (CE_QK_KEY *)realloc(qk_all, qk_cap * sizeof(CE_QK_KEY));
                }
                qk_all[n_qk_all].k = tups[p].k;
                qk_all[n_qk_all].k0_p = tups[p].k0;
                qk_all[n_qk_all].k1_p = tups[p].k1;
                qk_all[n_qk_all].k0_q = tups[q].k0;
                qk_all[n_qk_all].k1_q = tups[q].k1;
                n_qk_all++;
            }
        }
    }

    free(ih_keys); free(uniq_ads); free(uniq_ns);

    /* Deduplicate global 3-tuples and 5-tuples */
    size_t n_tup3_uniq = 0;
    if (n_tup3_all > 0) {
        qsort(tup3_all, n_tup3_all, sizeof(CE_TUP3), cmp_ce_tup3);
        n_tup3_uniq = 1;
        for (size_t i = 1; i < n_tup3_all; i++) {
            if (cmp_ce_tup3(&tup3_all[i], &tup3_all[n_tup3_uniq - 1]) != 0) {
                tup3_all[n_tup3_uniq++] = tup3_all[i];
            }
        }
    }
    size_t n_qk_uniq = 0;
    if (n_qk_all > 0) {
        qsort(qk_all, n_qk_all, sizeof(CE_QK_KEY), cmp_ce_qk_key);
        n_qk_uniq = 1;
        for (size_t i = 1; i < n_qk_all; i++) {
            if (cmp_ce_qk_key(&qk_all[i], &qk_all[n_qk_uniq - 1]) != 0) {
                qk_all[n_qk_uniq++] = qk_all[i];
            }
        }
    }

    /* OMP Phase B1: precompute GeneralizedMoments for unique (k, k0, k1) */
#pragma omp parallel for schedule(dynamic)
    for (size_t u = 0; u < n_tup3_uniq; u++) {
        int k = tup3_all[u].k;
        int k0 = tup3_all[u].k0;
        int k1 = tup3_all[u].k1;
        int j0 = 0, m0 = 0, j1 = 0, m1 = 0;
        GetJLFromKappa(GetOrbital(k0)->kappa, &j0, &m0);
        GetJLFromKappa(GetOrbital(k1)->kappa, &j1, &m1);
        if (Triangle(j0, k, j1) && !IsOdd((m0 + m1 + k) / 2)) {
            GeneralizedMoments(k0, k1, k / 2);
        }
    }

    /* OMP Phase B2: lock-free CERadialPk precompute over distinct (u, ie) keys */
    size_t n_pk_jobs = n_tup3_uniq * (size_t)n_eg;
#pragma omp parallel for schedule(dynamic)
    for (size_t idx = 0; idx < n_pk_jobs; idx++) {
        size_t u = idx / (size_t)n_eg;
        int ie = (int)(idx % (size_t)n_eg);
        CEPK *pk_dummy = NULL;
        CERadialPk(&pk_dummy, ie, tup3_all[u].k0, tup3_all[u].k1, tup3_all[u].k, 0);
    }

    /* OMP Phase B3: lock-free CERadialQkTable precompute over distinct 5-tuples */
#pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < n_qk_uniq; i++) {
        CERadialQkTable(
            qk_all[i].k0_p, qk_all[i].k1_p,
            qk_all[i].k0_q, qk_all[i].k1_q,
            qk_all[i].k, 0
        );
    }

    free(tup3_all);
    free(qk_all);

    /* Stage 3: pack compact Z[P, nf1, nf2], dipole radials, and cached rqe tables per block */
    PyObject *blocks = PyList_New(0);
    if (!blocks) {
        for (int t = 0; t < ntasks; t++) free(task_tups[t]);
        free(task_ads); free(task_ns); free(task_tups); free(task_ntup);
        free_fb_compact_tasks(tasks, ntasks);
        return NULL;
    }

    size_t rqe_stride = (size_t)n_te * (size_t)n_eg1;
    for (int t = 0; t < ntasks; t++) {
        int P = task_ntup[t];
        if (P <= 0) continue;
        CE_TASK_TUP *tups = task_tups[t];
        ANGZ_DATUM *ad = task_ads[t];
        int ih1 = tasks[t].ih_f;
        int ih2 = tasks[t].ih_b;
        int swapped = (ih1 > ih2) ? 1 : 0;
        int stride_hi = hams[swapped ? ih1 : ih2].nbasis;
        int nf1 = tasks[t].nf;
        int nf2 = tasks[t].nb;
        const int32_t *r1 = tasks[t].f_rows;
        const int32_t *r2 = tasks[t].b_rows;

        int p1 = 0, j1 = 0, p2 = 0, j2 = 0;
        DecodePJ(hams[ih1].pj, &p1, &j1);
        DecodePJ(hams[ih2].pj, &p2, &j2);
        int e1_allowed = (Triangle(j1, j2, 2) && IsOdd(p1 + p2)) ? 1 : 0;

        size_t plane = (size_t)nf1 * (size_t)nf2;
        double *Z = (double *)calloc((size_t)P * plane, sizeof(double));
        double *dip_arr = (double *)calloc((size_t)P, sizeof(double));
        int32_t *k_arr = (int32_t *)malloc((size_t)P * sizeof(int32_t));
        if (!Z || !dip_arr || !k_arr) {
            free(Z); free(dip_arr); free(k_arr);
            Py_DECREF(blocks);
            for (int u = 0; u < ntasks; u++) free(task_tups[u]);
            free(task_ads); free(task_ns); free(task_tups); free(task_ntup);
            free_fb_compact_tasks(tasks, ntasks);
            return PyErr_NoMemory();
        }

        for (int ir = 0; ir < nf1; ir++) {
            int b1 = r1[ir];
            size_t dst_row = (size_t)ir * (size_t)nf2;
            for (int jr = 0; jr < nf2; jr++) {
                int b2 = r2[jr];
                int b_lo = swapped ? b2 : b1;
                int b_hi = swapped ? b1 : b2;
                ANGZ_ARY *ary = ad->angz[(size_t)b_lo * (size_t)stride_hi + (size_t)b_hi];
                if (!ary || ary->nz <= 0 || !ary->az) continue;
                ANGULAR_ZMIX *ang_sub = (ANGULAR_ZMIX *)ary->az;
                for (int m = 0; m < ary->nz; m++) {
                    int orig_k0 = ang_sub[m].k0;
                    int orig_k1 = ang_sub[m].k1;
                    double coeff = ang_sub[m].coeff;
                    int k0 = orig_k0;
                    int k1 = orig_k1;
                    if (swapped) {
                        k0 = orig_k1;
                        k1 = orig_k0;
                        int jk0 = GetJFromKappa(GetOrbital(orig_k0)->kappa);
                        int jk1 = GetJFromKappa(GetOrbital(orig_k1)->kappa);
                        if (IsOdd(abs(jk1 - jk0 + (j1 - j2)) / 2)) {
                            coeff = -coeff;
                        }
                    }
                    for (int u = 0; u < P; u++) {
                        if (tups[u].k == ang_sub[m].k && tups[u].k0 == k0 && tups[u].k1 == k1) {
                            Z[(size_t)u * plane + dst_row + (size_t)jr] += coeff;
                            break;
                        }
                    }
                }
            }
        }

        for (int p = 0; p < P; p++) {
            k_arr[p] = (int32_t)tups[p].k;
            if (e1_allowed && tups[p].k == 2) {
                dip_arr[p] = MultipoleRadialNR(-1, tups[p].k0, tups[p].k1, G_BABUSHKIN);
            }
        }

        /* Count same-k (p <= q) pairs */
        size_t n_pairs = 0;
        for (int p = 0; p < P; p++) {
            for (int q = p; q < P; q++) {
                if (tups[p].k == tups[q].k) n_pairs++;
            }
        }

        size_t np_alloc = (n_pairs > 0 ? n_pairs : 1);
        int32_t *p_idx = (int32_t *)malloc(np_alloc * sizeof(int32_t));
        int32_t *q_idx = (int32_t *)malloc(np_alloc * sizeof(int32_t));
        int32_t *ty_arr = (int32_t *)malloc(np_alloc * sizeof(int32_t));
        double *scale_arr = (double *)malloc(np_alloc * sizeof(double));
        double *rqe_flat = (double *)malloc(np_alloc * rqe_stride * sizeof(double));
        if (!p_idx || !q_idx || !ty_arr || !scale_arr || !rqe_flat) {
            free(p_idx); free(q_idx); free(ty_arr); free(scale_arr); free(rqe_flat);
            free(Z); free(dip_arr); free(k_arr);
            Py_DECREF(blocks);
            for (int u = 0; u < ntasks; u++) free(task_tups[u]);
            free(task_ads); free(task_ns); free(task_tups); free(task_ntup);
            free_fb_compact_tasks(tasks, ntasks);
            return PyErr_NoMemory();
        }

        size_t ip = 0;
        for (int p = 0; p < P; p++) {
            for (int q = p; q < P; q++) {
                if (tups[p].k != tups[q].k) continue;
                double *rqe = CERadialQkTable(
                    tups[p].k0, tups[p].k1,
                    tups[q].k0, tups[q].k1,
                    tups[p].k, 0
                );
                if (!rqe) continue;
                p_idx[ip] = (int32_t)p;
                q_idx[ip] = (int32_t)q;
                scale_arr[ip] = ((p == q) ? 1.0 : 2.0) / ((double)tups[p].k + 1.0);
                ty_arr[ip] = (int32_t)(rqe[rqe_stride]);
                memcpy(rqe_flat + ip * rqe_stride, rqe, rqe_stride * sizeof(double));
                ip++;
            }
        }
        n_pairs = ip;

        PyObject *b_Z = PyBytes_FromStringAndSize((const char *)Z, (Py_ssize_t)((size_t)P * plane * sizeof(double)));
        PyObject *b_dip = PyBytes_FromStringAndSize((const char *)dip_arr, (Py_ssize_t)((size_t)P * sizeof(double)));
        PyObject *b_k = PyBytes_FromStringAndSize((const char *)k_arr, (Py_ssize_t)((size_t)P * sizeof(int32_t)));
        PyObject *b_p = PyBytes_FromStringAndSize((const char *)p_idx, (Py_ssize_t)(n_pairs * sizeof(int32_t)));
        PyObject *b_q = PyBytes_FromStringAndSize((const char *)q_idx, (Py_ssize_t)(n_pairs * sizeof(int32_t)));
        PyObject *b_ty = PyBytes_FromStringAndSize((const char *)ty_arr, (Py_ssize_t)(n_pairs * sizeof(int32_t)));
        PyObject *b_sc = PyBytes_FromStringAndSize((const char *)scale_arr, (Py_ssize_t)(n_pairs * sizeof(double)));
        PyObject *b_rqe = PyBytes_FromStringAndSize((const char *)rqe_flat, (Py_ssize_t)(n_pairs * rqe_stride * sizeof(double)));
        free(Z); free(dip_arr); free(k_arr);
        free(p_idx); free(q_idx); free(ty_arr); free(scale_arr); free(rqe_flat);

        PyObject *blk = (b_Z && b_dip && b_k && b_p && b_q && b_ty && b_sc && b_rqe) ? Py_BuildValue(
            "{s:i,s:i,s:i,s:i,s:i,s:i,s:O,s:O,s:O,s:O,s:O,s:O,s:O,s:O}",
            "ih1", ih1,
            "ih2", ih2,
            "nf1", nf1,
            "nf2", nf2,
            "n_tup", P,
            "n_pairs", (int)n_pairs,
            "Z_bytes", b_Z,
            "dip_bytes", b_dip,
            "k_bytes", b_k,
            "p_idx_bytes", b_p,
            "q_idx_bytes", b_q,
            "ty_bytes", b_ty,
            "scale_bytes", b_sc,
            "rqe_bytes", b_rqe
        ) : NULL;
        Py_XDECREF(b_Z); Py_XDECREF(b_dip); Py_XDECREF(b_k);
        Py_XDECREF(b_p); Py_XDECREF(b_q); Py_XDECREF(b_ty); Py_XDECREF(b_sc); Py_XDECREF(b_rqe);

        if (!blk || PyList_Append(blocks, blk) < 0) {
            Py_XDECREF(blk);
            Py_DECREF(blocks);
            for (int u = 0; u < ntasks; u++) free(task_tups[u]);
            free(task_ads); free(task_ns); free(task_tups); free(task_ntup);
            free_fb_compact_tasks(tasks, ntasks);
            return NULL;
        }
        Py_DECREF(blk);
    }

    for (int t = 0; t < ntasks; t++) free(task_tups[t]);
    free(task_ads); free(task_ns); free(task_tups); free(task_ntup);
    free_fb_compact_tasks(tasks, ntasks);

    PyObject *te_list = PyList_New(n_te);
    PyObject *eg1_list = PyList_New(n_eg1);
    PyObject *usr_list = PyList_New(n_usr);
    if (!te_list || !eg1_list || !usr_list) {
        Py_XDECREF(te_list); Py_XDECREF(eg1_list); Py_XDECREF(usr_list);
        Py_DECREF(blocks);
        return NULL;
    }
    for (int i = 0; i < n_te; i++) PyList_SET_ITEM(te_list, i, PyFloat_FromDouble(hdr.tegrid[i]));
    for (int i = 0; i < n_eg1; i++) PyList_SET_ITEM(eg1_list, i, PyFloat_FromDouble(hdr.egrid[i]));
    for (int i = 0; i < n_usr; i++) PyList_SET_ITEM(usr_list, i, PyFloat_FromDouble(hdr.usr_egrid[i]));

    PyObject *ret = Py_BuildValue(
        "(iiiiOOOddO)",
        hdr.qk_mode, n_te, n_eg, n_usr,
        te_list, eg1_list, usr_list,
        bte, bms, blocks
    );
    Py_DECREF(te_list); Py_DECREF(eg1_list); Py_DECREF(usr_list); Py_DECREF(blocks);
    return ret;
}

static PyObject *py_cleanup_ce_subband(PyObject *self, PyObject *args) {
    int final_cleanup = 0;
    if (!PyArg_ParseTuple(args, "|i", &final_cleanup)) return NULL;
    FreeExcitationQk();
    ReinitRadial(2);
    if (final_cleanup) {
        g_ce_session_active = 0;
        g_ce_user_te_set = 0;
        g_ce_user_e_set = 0;
        g_ce_user_usr_set = 0;
        g_ce_n_te0 = 0;
        g_ce_n_eg0 = 0;
        g_ce_n_usr0 = 0;
        ce_stencil_cache_clear();
        ReinitExcitation(1);
    }
    Py_RETURN_NONE;
}

/*
 * eval_fac_ce_pairs(low_ids_seq, up_ids_seq, n_usr)
 *   -> (valid_int32_bytes, te_ha_bytes, bethe_bytes, born_bytes, omega_bytes)
 *   Calls native FAC CollisionStrength in float64 on the live CE sub-band grid.
 */
static PyObject *py_eval_fac_ce_pairs(PyObject *self, PyObject *args) {
    PyObject *lo_seq = NULL, *up_seq = NULL;
    int n_usr = 6;
    if (!PyArg_ParseTuple(args, "OOi", &lo_seq, &up_seq, &n_usr)) return NULL;

    Py_ssize_t n = PySequence_Size(lo_seq);
    if (n != PySequence_Size(up_seq)) {
        PyErr_SetString(PyExc_ValueError, "low_ids and up_ids must have the same length");
        return NULL;
    }
    size_t nn = (size_t)(n > 0 ? n : 1);
    int32_t *valid_all = (int32_t *)calloc(nn, sizeof(int32_t));
    double *te_all = (double *)calloc(nn, sizeof(double));
    double *bethe_all = (double *)calloc(nn, sizeof(double));
    double *born_all = (double *)calloc(nn * 2, sizeof(double));
    double *omega_all = (double *)calloc(nn * (size_t)n_usr, sizeof(double));
    if (!valid_all || !te_all || !bethe_all || !born_all || !omega_all) {
        free(valid_all); free(te_all); free(bethe_all); free(born_all); free(omega_all);
        return PyErr_NoMemory();
    }

    double qkt[MAXNUSR + 4], params[16], bethe[3];
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *ol = PySequence_GetItem(lo_seq, i);
        PyObject *ou = PySequence_GetItem(up_seq, i);
        int lid = (int)PyLong_AsLong(ol);
        int uid = (int)PyLong_AsLong(ou);
        Py_DECREF(ol); Py_DECREF(ou);
        double e = 0.0;
        bethe[0] = bethe[1] = bethe[2] = 0.0;
        memset(qkt, 0, sizeof(qkt));
        int rc = CollisionStrength(qkt, params, &e, bethe, lid, uid, 0);
        if (rc >= 0) {
            valid_all[i] = 1;
            te_all[i] = e;
            bethe_all[i] = bethe[0];
            born_all[(size_t)i * 2 + 0] = bethe[1];
            born_all[(size_t)i * 2 + 1] = bethe[2];
            for (int t = 0; t < n_usr; t++) {
                omega_all[(size_t)i * (size_t)n_usr + (size_t)t] = qkt[t];
            }
        }
    }

    PyObject *b0 = PyBytes_FromStringAndSize((const char *)valid_all, (Py_ssize_t)((size_t)n * sizeof(int32_t)));
    PyObject *b1 = PyBytes_FromStringAndSize((const char *)te_all, (Py_ssize_t)((size_t)n * sizeof(double)));
    PyObject *b2 = PyBytes_FromStringAndSize((const char *)bethe_all, (Py_ssize_t)((size_t)n * sizeof(double)));
    PyObject *b3 = PyBytes_FromStringAndSize((const char *)born_all, (Py_ssize_t)((size_t)n * 2 * sizeof(double)));
    PyObject *b4 = PyBytes_FromStringAndSize((const char *)omega_all, (Py_ssize_t)((size_t)n * (size_t)n_usr * sizeof(double)));
    free(valid_all); free(te_all); free(bethe_all); free(born_all); free(omega_all);
    if (!b0 || !b1 || !b2 || !b3 || !b4) {
        Py_XDECREF(b0); Py_XDECREF(b1); Py_XDECREF(b2); Py_XDECREF(b3); Py_XDECREF(b4);
        return NULL;
    }
    PyObject *ret = Py_BuildValue("(OOOOO)", b0, b1, b2, b3, b4);
    Py_DECREF(b0); Py_DECREF(b1); Py_DECREF(b2); Py_DECREF(b3); Py_DECREF(b4);
    return ret;
}

/*
 * init_ci_session() -> (prev_gauge, prev_mode, qk_mode)
 *   Calls PrepCIUTA(1, 0, 0, 0) (0 orbital iterations) so ionization.c's static yegrid0
 *   and pw_scratch are initialized, and records active transition gauge/mode for restore.
 */
static int g_ci_session_active = 0;
static int g_ci_user_te_set = 0;
static int g_ci_user_e_set = 0;
static int g_ci_user_usr_set = 0;
static int g_ci_n_te0 = 0;
static int g_ci_n_eg0 = 0;
static int g_ci_n_usr0 = 0;
static int g_ci_utype0 = -1;
static double g_ci_saved_te[MAXNTE];
static double g_ci_saved_eg[MAXNE];
static double g_ci_saved_usr[MAXNUSR];

static void load_ci_user_grids(
    int nele, int *qk_mode_out,
    int *te_set0, int *e_set0, int *usr_set0,
    int *n_te0, int *n_eg0, int *n_usr0, int *utype0,
    double *saved_te, double *saved_eg, double *saved_usr
) {
    CI_HEADER hdr0;
    memset(&hdr0, 0, sizeof(hdr0));
    PrepCIHeader(&hdr0, nele);
    *qk_mode_out = hdr0.qk_mode;
    if (g_ci_session_active) {
        *te_set0 = g_ci_user_te_set;
        *e_set0 = g_ci_user_e_set;
        *usr_set0 = g_ci_user_usr_set;
        *n_te0 = g_ci_n_te0;
        *n_eg0 = g_ci_n_eg0;
        *n_usr0 = g_ci_n_usr0;
        *utype0 = g_ci_utype0;
        if (*te_set0 && *n_te0 > 0 && *n_te0 <= MAXNTE) {
            memcpy(saved_te, g_ci_saved_te, (size_t)(*n_te0) * sizeof(double));
        }
        if (*e_set0 && *n_eg0 > 0 && *n_eg0 <= MAXNE) {
            memcpy(saved_eg, g_ci_saved_eg, (size_t)(*n_eg0) * sizeof(double));
        }
        if (*usr_set0 && *n_usr0 > 0 && *n_usr0 <= MAXNUSR) {
            memcpy(saved_usr, g_ci_saved_usr, (size_t)(*n_usr0) * sizeof(double));
        }
        return;
    }
    *te_set0 = (hdr0.n_tegrid > 0 && hdr0.tegrid && hdr0.tegrid[0] >= 0.0) ? 1 : 0;
    *e_set0 = (hdr0.n_egrid > 0 && hdr0.egrid && hdr0.egrid[0] >= 0.0) ? 1 : 0;
    *usr_set0 = (hdr0.n_usr > 0 && hdr0.usr_egrid && hdr0.usr_egrid[0] >= 0.0) ? 1 : 0;
    *n_te0 = hdr0.n_tegrid;
    *n_eg0 = hdr0.n_egrid;
    *n_usr0 = hdr0.n_usr;
    *utype0 = hdr0.usr_egrid_type;
    if (*te_set0 && *n_te0 <= MAXNTE) memcpy(saved_te, hdr0.tegrid, (size_t)(*n_te0) * sizeof(double));
    if (*e_set0 && *n_eg0 <= MAXNE) memcpy(saved_eg, hdr0.egrid, (size_t)(*n_eg0) * sizeof(double));
    if (*usr_set0 && *n_usr0 <= MAXNUSR) memcpy(saved_usr, hdr0.usr_egrid, (size_t)(*n_usr0) * sizeof(double));
}

static PyObject *py_init_ci_session(PyObject *self, PyObject *args) {
    int prev_gauge = GetTransitionGauge();
    int prev_mode = GetTransitionMode();

    CI_HEADER hpre;
    memset(&hpre, 0, sizeof(hpre));
    PrepCIHeader(&hpre, 0);
    int te_set0 = (hpre.n_tegrid > 0 && hpre.tegrid && hpre.tegrid[0] >= 0.0) ? 1 : 0;
    int e_set0 = (hpre.n_egrid > 0 && hpre.egrid && hpre.egrid[0] >= 0.0) ? 1 : 0;
    int usr_set0 = (hpre.n_usr > 0 && hpre.usr_egrid && hpre.usr_egrid[0] >= 0.0) ? 1 : 0;
    int n_te0 = hpre.n_tegrid, n_eg0 = hpre.n_egrid, n_usr0 = hpre.n_usr;
    int utype0 = hpre.usr_egrid_type;
    double saved_te[MAXNTE], saved_eg[MAXNE], saved_usr[MAXNUSR];
    if (te_set0 && n_te0 <= MAXNTE) memcpy(saved_te, hpre.tegrid, (size_t)n_te0 * sizeof(double));
    if (e_set0 && n_eg0 <= MAXNE) memcpy(saved_eg, hpre.egrid, (size_t)n_eg0 * sizeof(double));
    if (usr_set0 && n_usr0 <= MAXNUSR) memcpy(saved_usr, hpre.usr_egrid, (size_t)n_usr0 * sizeof(double));

    g_ci_session_active = 1;
    g_ci_user_te_set = te_set0;
    g_ci_user_e_set = e_set0;
    g_ci_user_usr_set = usr_set0;
    g_ci_n_te0 = n_te0;
    g_ci_n_eg0 = n_eg0;
    g_ci_n_usr0 = n_usr0;
    g_ci_utype0 = utype0;
    if (te_set0 && n_te0 <= MAXNTE) memcpy(g_ci_saved_te, saved_te, (size_t)n_te0 * sizeof(double));
    if (e_set0 && n_eg0 <= MAXNE) memcpy(g_ci_saved_eg, saved_eg, (size_t)n_eg0 * sizeof(double));
    if (usr_set0 && n_usr0 <= MAXNUSR) memcpy(g_ci_saved_usr, saved_usr, (size_t)n_usr0 * sizeof(double));

    PrepCIUTA(1, 0, 0, 0);
    if (te_set0) SetIEGridDetail(n_te0, saved_te);
    if (e_set0) SetCIEGridDetail(n_eg0, saved_eg);
    else if (n_eg0 <= 0) SetCIEGrid(6, -1.0, -1.0, 0.0);
    if (usr_set0) {
        SetUsrCIEGridDetail(n_usr0, saved_usr);
        if (utype0 >= 0) SetUsrCIEGridType(utype0);
    }

    CI_HEADER hdr0;
    memset(&hdr0, 0, sizeof(hdr0));
    PrepCIHeader(&hdr0, 0);
    return Py_BuildValue("(iiiiii)", prev_gauge, prev_mode, hdr0.qk_mode, te_set0, e_set0, usr_set0);
}

/*
 * prep_and_build_ci_subband(compact_tasks, emin_ha, emax_ha, emax0_ha, k_pairs, nele)
 *   Replicates SaveIonization0 sub-band setup (ionization.c:1790-1889) and precomputes
 *   AngularZFreeBoundStates + RRRadialQkTable(..., -1) in OpenMP parallel.
 */
static PyObject *py_prep_and_build_ci_subband(PyObject *self, PyObject *args) {
    sync_fac_omp_threads();
    PyObject *pairs_seq = NULL;
    double emin_ha = 0.0, emax_ha = 0.0, emax0_ha = 0.0;
    int k_pairs = 0, nele = 0;
    if (!PyArg_ParseTuple(
            args, "Odddii",
            &pairs_seq, &emin_ha, &emax_ha, &emax0_ha, &k_pairs, &nele
        )) {
        return NULL;
    }

    int qk_mode_ci = 0;
    int te_set0 = 0, e_set0 = 0, usr_set0 = 0;
    int n_te0 = 0, n_eg0 = 0, n_usr0 = 0, utype0 = -1;
    double saved_te[MAXNTE], saved_eg[MAXNE], saved_usr[MAXNUSR];
    load_ci_user_grids(
        nele, &qk_mode_ci, &te_set0, &e_set0, &usr_set0,
        &n_te0, &n_eg0, &n_usr0, &utype0,
        saved_te, saved_eg, saved_usr
    );
    int n_eg_req = (n_eg0 > 0) ? n_eg0 : 6;

    double e_rel = 2.0 * (emax_ha - emin_ha) / (emax_ha + emin_ha);
    if (qk_mode_ci == QK_CB) {
        SetIEGrid(1, 0.5 * (emin_ha + emax_ha), emax_ha);
    } else if (te_set0) {
        SetIEGridDetail(n_te0, saved_te);
    } else {
        if (e_rel < EPS3) {
            SetIEGrid(1, 0.5 * (emin_ha + emax_ha), emax_ha);
        } else if (e_rel < 0.5) {
            SetIEGrid(2, emin_ha, emax_ha);
        } else {
            SetIEGrid((k_pairs == 2) ? 2 : 3, emin_ha, emax_ha);
        }
    }

    double e_mid = 0.5 * (emin_ha + emax_ha);
    double emin_eg = 0.05 * e_mid;
    double emax_eg = 8.0 * e_mid;
    if (emax_eg < emax0_ha) {
        emax_eg = 50.0 * e_mid;
        if (emax_eg > emax0_ha) emax_eg = emax0_ha;
    }
    if (e_set0) {
        SetCIEGridDetail(n_eg0, saved_eg);
    } else {
        SetCIEGrid(n_eg_req, emin_eg, emax_eg, e_mid);
    }

    CI_HEADER hdr;
    memset(&hdr, 0, sizeof(hdr));
    PrepCIHeader(&hdr, nele);
    if (usr_set0) {
        SetUsrCIEGridDetail(n_usr0, saved_usr);
        SetUsrCIEGridType((utype0 >= 0) ? utype0 : 1);
        PrepCIHeader(&hdr, nele);
    } else {
        SetUsrCIEGridDetail(hdr.n_egrid, hdr.egrid);
        SetUsrCIEGridType(1);
        PrepCIHeader(&hdr, nele);
    }

    int n_eg = hdr.n_egrid;
    int n_usr = hdr.n_usr;

    if (qk_mode_ci != QK_CB) {
        SetTransitionOptions(2, 1, 4, 4);
        SetRRTEGrid(1, e_mid, e_mid);
        SetPEGridLimits(0.05, 8.0, 0);
        SetPEGridDetail(n_eg, hdr.egrid);
        PrepRREGrids(e_mid, emax0_ha);
    }

    double bte = 0.0;
    BornFormFactorTE(&bte);
    double bms = BornMass();

    int nhams = 0;
    SHAMILTON *hams = GetSHamilton(&nhams);
    FB_COMPACT_TASK *tasks = NULL;
    int ntasks = 0;
    if (parse_fb_compact_tasks(pairs_seq, nhams, hams, &tasks, &ntasks) < 0) return NULL;

    /* OMP Stage 1: build AngularZFreeBoundStates across CPU cores */
    ANGZ_DATUM **ads = (ANGZ_DATUM **)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(ANGZ_DATUM *));
    int *ns_arr = (int *)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(int));
    if (!ads || !ns_arr) {
        free(ads); free(ns_arr);
        free_fb_compact_tasks(tasks, ntasks);
        return PyErr_NoMemory();
    }

#pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < ntasks; t++) {
        ANGZ_DATUM *ad = NULL;
        int ns = AngularZFreeBoundStates(&ad, tasks[t].ih_f, tasks[t].ih_b);
        ads[t] = ad;
        ns_arr[t] = ns;
    }

    /* Stage 2: discover active kb orbitals per task & collect unique (kb_p, kb_q) pairs */
    int **task_kbs = (int **)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(int *));
    int *task_norb = (int *)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(int));
    size_t qk_cap = 256, n_qk = 0;
    RR_QK_KEY *qk_keys = (RR_QK_KEY *)malloc(qk_cap * sizeof(RR_QK_KEY));
    if (!task_kbs || !task_norb || !qk_keys) {
        free(task_kbs); free(task_norb); free(qk_keys);
        free(ads); free(ns_arr);
        free_fb_compact_tasks(tasks, ntasks);
        return PyErr_NoMemory();
    }

    for (int t = 0; t < ntasks; t++) {
        if (ns_arr[t] <= 0 || !ads[t] || !ads[t]->angz) continue;
        ANGZ_DATUM *ad = ads[t];
        int nf = tasks[t].nf, nb = tasks[t].nb, full_nb_b = tasks[t].full_nb_b;
        const int32_t *fr = tasks[t].f_rows;
        const int32_t *br = tasks[t].b_rows;
        int kb_cap = 32, n_orb = 0;
        int *kb_list = (int *)malloc((size_t)kb_cap * sizeof(int));
        if (!kb_list) {
            for (int u = 0; u < t; u++) free(task_kbs[u]);
            free(task_kbs); free(task_norb); free(qk_keys);
            free(ads); free(ns_arr);
            free_fb_compact_tasks(tasks, ntasks);
            return PyErr_NoMemory();
        }
        for (int ir = 0; ir < nf; ir++) {
            size_t row_off = (size_t)fr[ir] * (size_t)full_nb_b;
            for (int jr = 0; jr < nb; jr++) {
                ANGZ_ARY *ary = ad->angz[row_off + (size_t)br[jr]];
                if (!ary || ary->nz != 1 || !ary->az) continue;
                int kb = ((ANGULAR_ZFB *)ary->az)->kb;
                int found = 0;
                for (int u = 0; u < n_orb; u++) {
                    if (kb_list[u] == kb) { found = 1; break; }
                }
                if (!found) {
                    if (n_orb >= kb_cap) {
                        kb_cap *= 2;
                        kb_list = (int *)realloc(kb_list, (size_t)kb_cap * sizeof(int));
                    }
                    kb_list[n_orb++] = kb;
                }
            }
        }
        if (n_orb == 0) {
            free(kb_list);
            continue;
        }
        task_kbs[t] = kb_list;
        task_norb[t] = n_orb;
        for (int p = 0; p < n_orb; p++) {
            int jp = GetJFromKappa(GetOrbital(kb_list[p])->kappa);
            for (int q = 0; q <= p; q++) {
                int jq = GetJFromKappa(GetOrbital(kb_list[q])->kappa);
                if (jp != jq) continue;
                if (n_qk >= qk_cap) {
                    qk_cap *= 2;
                    qk_keys = (RR_QK_KEY *)realloc(qk_keys, qk_cap * sizeof(RR_QK_KEY));
                }
                qk_keys[n_qk].kb_p = kb_list[p];
                qk_keys[n_qk].kb_q = kb_list[q];
                n_qk++;
            }
        }
    }

    size_t n_qk_uniq = 0;
    if (n_qk > 0) {
        qsort(qk_keys, n_qk, sizeof(RR_QK_KEY), cmp_rr_qk_key);
        n_qk_uniq = 1;
        for (size_t i = 1; i < n_qk; i++) {
            if (cmp_rr_qk_key(&qk_keys[i], &qk_keys[n_qk_uniq - 1]) != 0) {
                qk_keys[n_qk_uniq++] = qk_keys[i];
            }
        }
    }

    if (qk_mode_ci != QK_CB) {
#pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < n_qk_uniq; i++) {
            double rqe_tmp[MAXNTE * MAXRRNE];
            RRRadialQkTable(rqe_tmp, qk_keys[i].kb_p, qk_keys[i].kb_q, -1);
        }
    }
    free(qk_keys);

    /* Stage 3: pack compact Z[n_orb, nf, nb] and cached n_te_rr=1 rqe_pairs */
    PyObject *blocks = PyList_New(0);
    if (!blocks) {
        for (int t = 0; t < ntasks; t++) free(task_kbs[t]);
        free(task_kbs); free(task_norb); free(ads); free(ns_arr);
        free_fb_compact_tasks(tasks, ntasks);
        return NULL;
    }

    double rqe_buf[MAXNTE * MAXRRNE];
    for (int t = 0; t < ntasks; t++) {
        int n_orb = task_norb[t];
        if (n_orb <= 0) continue;
        int *kb_list = task_kbs[t];
        ANGZ_DATUM *ad = ads[t];
        int nf = tasks[t].nf, nb = tasks[t].nb, full_nb_b = tasks[t].full_nb_b;
        const int32_t *fr = tasks[t].f_rows;
        const int32_t *br = tasks[t].b_rows;
        size_t plane = (size_t)nf * (size_t)nb;

        double *Z = (double *)calloc((size_t)n_orb * plane, sizeof(double));
        int32_t *kb_arr = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_orb);
        int32_t *n_arr = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_orb);
        int32_t *kl_arr = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_orb);
        int32_t *j2_arr = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_orb);
        double *eb0_arr = (double *)malloc(sizeof(double) * (size_t)n_orb);
        if (!Z || !kb_arr || !n_arr || !kl_arr || !j2_arr || !eb0_arr) {
            free(Z); free(kb_arr); free(n_arr); free(kl_arr); free(j2_arr); free(eb0_arr);
            Py_DECREF(blocks);
            for (int u = 0; u < ntasks; u++) free(task_kbs[u]);
            free(task_kbs); free(task_norb); free(ads); free(ns_arr);
            free_fb_compact_tasks(tasks, ntasks);
            return PyErr_NoMemory();
        }

        for (int ir = 0; ir < nf; ir++) {
            size_t row_off = (size_t)fr[ir] * (size_t)full_nb_b;
            size_t dst_row = (size_t)ir * (size_t)nb;
            for (int jr = 0; jr < nb; jr++) {
                ANGZ_ARY *ary = ad->angz[row_off + (size_t)br[jr]];
                if (!ary || ary->nz != 1 || !ary->az) continue;
                ANGULAR_ZFB *ang_sub = (ANGULAR_ZFB *)ary->az;
                int kb = ang_sub->kb;
                for (int u = 0; u < n_orb; u++) {
                    if (kb_list[u] == kb) {
                        Z[(size_t)u * plane + dst_row + (size_t)jr] = ang_sub->coeff;
                        break;
                    }
                }
            }
        }

        for (int p = 0; p < n_orb; p++) {
            ORBITAL *orb = GetOrbital(kb_list[p]);
            int jb = 0, klb = 0;
            GetJLFromKappa(orb->kappa, &jb, &klb);
            kb_arr[p] = (int32_t)kb_list[p];
            n_arr[p] = (int32_t)orb->n;
            kl_arr[p] = (int32_t)(klb / 2);
            j2_arr[p] = (int32_t)jb;
            eb0_arr[p] = -(orb->energy);
        }

        PyObject *rqe_pairs = PyList_New(0);
        if (!rqe_pairs) {
            free(Z); free(kb_arr); free(n_arr); free(kl_arr); free(j2_arr); free(eb0_arr);
            Py_DECREF(blocks);
            for (int u = 0; u < ntasks; u++) free(task_kbs[u]);
            free(task_kbs); free(task_norb); free(ads); free(ns_arr);
            free_fb_compact_tasks(tasks, ntasks);
            return NULL;
        }
        if (qk_mode_ci == QK_CB) {
            memset(rqe_buf, 0, (size_t)n_eg * sizeof(double));
            PyObject *rb = PyBytes_FromStringAndSize(
                (const char *)rqe_buf,
                (Py_ssize_t)((size_t)n_eg * sizeof(double))
            );
            PyObject *tup = rb ? Py_BuildValue("(iiO)", 0, 0, rb) : NULL;
            Py_XDECREF(rb);
            if (!tup || PyList_Append(rqe_pairs, tup) < 0) {
                Py_XDECREF(tup);
                Py_DECREF(rqe_pairs);
                free(Z); free(kb_arr); free(n_arr); free(kl_arr); free(j2_arr); free(eb0_arr);
                Py_DECREF(blocks);
                for (int u = 0; u < ntasks; u++) free(task_kbs[u]);
                free(task_kbs); free(task_norb); free(ads); free(ns_arr);
                free_fb_compact_tasks(tasks, ntasks);
                return NULL;
            }
            Py_DECREF(tup);
        } else {
            for (int p = 0; p < n_orb; p++) {
                for (int q = 0; q <= p; q++) {
                    if (j2_arr[p] != j2_arr[q]) continue;
                    int rc = RRRadialQkTable(rqe_buf, kb_list[p], kb_list[q], -1);
                    if (rc < 0) continue;
                    PyObject *rb = PyBytes_FromStringAndSize(
                        (const char *)rqe_buf,
                        (Py_ssize_t)((size_t)n_eg * sizeof(double))
                    );
                    PyObject *tup = rb ? Py_BuildValue("(iiO)", p, q, rb) : NULL;
                    Py_XDECREF(rb);
                    if (!tup || PyList_Append(rqe_pairs, tup) < 0) {
                        Py_XDECREF(tup);
                        Py_DECREF(rqe_pairs);
                        free(Z); free(kb_arr); free(n_arr); free(kl_arr); free(j2_arr); free(eb0_arr);
                        Py_DECREF(blocks);
                        for (int u = 0; u < ntasks; u++) free(task_kbs[u]);
                        free(task_kbs); free(task_norb); free(ads); free(ns_arr);
                        free_fb_compact_tasks(tasks, ntasks);
                        return NULL;
                    }
                    Py_DECREF(tup);
                }
            }
        }

        PyObject *b_kb = PyBytes_FromStringAndSize((const char *)kb_arr, (Py_ssize_t)((size_t)n_orb * sizeof(int32_t)));
        PyObject *b_n = PyBytes_FromStringAndSize((const char *)n_arr, (Py_ssize_t)((size_t)n_orb * sizeof(int32_t)));
        PyObject *b_kl = PyBytes_FromStringAndSize((const char *)kl_arr, (Py_ssize_t)((size_t)n_orb * sizeof(int32_t)));
        PyObject *b_j2 = PyBytes_FromStringAndSize((const char *)j2_arr, (Py_ssize_t)((size_t)n_orb * sizeof(int32_t)));
        PyObject *b_eb0 = PyBytes_FromStringAndSize((const char *)eb0_arr, (Py_ssize_t)((size_t)n_orb * sizeof(double)));
        PyObject *b_Z = PyBytes_FromStringAndSize((const char *)Z, (Py_ssize_t)((size_t)n_orb * plane * sizeof(double)));
        free(Z); free(kb_arr); free(n_arr); free(kl_arr); free(j2_arr); free(eb0_arr);

        PyObject *blk = (b_kb && b_n && b_kl && b_j2 && b_eb0 && b_Z) ? Py_BuildValue(
            "{s:i,s:i,s:i,s:i,s:i,s:O,s:O,s:O,s:O,s:O,s:O,s:O}",
            "ih_f", tasks[t].ih_f,
            "ih_b", tasks[t].ih_b,
            "nf", nf,
            "nb", nb,
            "n_orb", n_orb,
            "kb_arr", b_kb,
            "n_arr", b_n,
            "kl_arr", b_kl,
            "j2_arr", b_j2,
            "eb0_arr", b_eb0,
            "Z_bytes", b_Z,
            "rqe_pairs", rqe_pairs
        ) : NULL;
        Py_XDECREF(b_kb); Py_XDECREF(b_n); Py_XDECREF(b_kl);
        Py_XDECREF(b_j2); Py_XDECREF(b_eb0); Py_XDECREF(b_Z);
        Py_DECREF(rqe_pairs);
        if (!blk || PyList_Append(blocks, blk) < 0) {
            Py_XDECREF(blk);
            Py_DECREF(blocks);
            for (int u = 0; u < ntasks; u++) free(task_kbs[u]);
            free(task_kbs); free(task_norb); free(ads); free(ns_arr);
            free_fb_compact_tasks(tasks, ntasks);
            return NULL;
        }
        Py_DECREF(blk);
    }

    for (int t = 0; t < ntasks; t++) free(task_kbs[t]);
    free(task_kbs); free(task_norb); free(ads); free(ns_arr);
    free_fb_compact_tasks(tasks, ntasks);

    PyObject *eg_list = PyList_New(n_eg);
    PyObject *usr_list = PyList_New(n_usr);
    if (!eg_list || !usr_list) {
        Py_XDECREF(eg_list); Py_XDECREF(usr_list);
        Py_DECREF(blocks);
        return NULL;
    }
    for (int i = 0; i < n_eg; i++) PyList_SET_ITEM(eg_list, i, PyFloat_FromDouble(hdr.egrid[i]));
    for (int i = 0; i < n_usr; i++) PyList_SET_ITEM(usr_list, i, PyFloat_FromDouble(hdr.usr_egrid[i]));

    PyObject *ret = Py_BuildValue(
        "(iOOiddO)",
        qk_mode_ci, eg_list, usr_list, hdr.usr_egrid_type,
        bte, bms, blocks
    );
    Py_DECREF(eg_list); Py_DECREF(usr_list); Py_DECREF(blocks);
    return ret;
}

#define FAC2_CI_NINT 128

/* Stack-local, 100% OpenMP-thread-safe replica of ionization.c:CIRadialQkBED (lines 547-618) */
static int fac2_ci_radial_qk_bed(
    double *dp, double *bethe, double *b, int kl,
    int n_eg, const double *x_in, const double *logxe,
    const double *q_in, double *p, double te, int qk_mode_ci
) {
    double yegrid0[FAC2_CI_NINT];
    double integrand[FAC2_CI_NINT];
    double x[FAC2_CI_NINT], y[FAC2_CI_NINT], t[FAC2_CI_NINT], s[FAC2_CI_NINT];
    double q[MAXNE], x0[MAXNUSR];

    yegrid0[0] = log(1E-5);
    double delta = (log(0.5) - yegrid0[0]) / (FAC2_CI_NINT - 1.0);
    for (int i = 1; i < FAC2_CI_NINT; i++) {
        yegrid0[i] = yegrid0[i - 1] + delta;
    }
    for (int i = 0; i < FAC2_CI_NINT; i++) {
        yegrid0[i] = exp(yegrid0[i]);
    }
    for (int i = 0; i < FAC2_CI_NINT; i++) {
        x[i] = 1.0 / (2.0 * yegrid0[i]);
        t[i] = log(x[i]);
        if (t[i] < 0.0) t[i] = 0.0;
    }
    for (int i = 0; i < n_eg; i++) {
        q[i] = log(q_in[i]);
    }

    int i = 0;
    for (i = 0; i < FAC2_CI_NINT; i++) {
        if (t[i] < logxe[n_eg - 1]) break;
    }
    if (i > 1) {
        double d = te / p[3];
        for (int j = 0; j < i; j++) {
            y[j] = (x[j] - 1.0) * d + 1.0;
            s[j] = log(y[j]);
        }
        RRRadialQkFromFit(3, p, i, y, s, integrand, NULL, 0, &kl);
        for (int j = 0; j < i; j++) {
            integrand[j] *= x[j] * d;
        }
    }
    int np = 3;
    if (i < FAC2_CI_NINT) {
        int n = FAC2_CI_NINT - i;
        int n1 = n_eg;
        uvip3p_(&np, &n1, (double *)logxe, q, &n, &(t[i]), &(integrand[i]));
        for (; i < FAC2_CI_NINT; i++) {
            integrand[i] = exp(integrand[i]);
        }
    }
    for (int j = 0; j < FAC2_CI_NINT; j++) {
        integrand[j] *= x[j] * yegrid0[j];
    }
    double d = 4.0 * log(yegrid0[1] / yegrid0[0]);
    if (qk_mode_ci == QK_DW) {
        *bethe = Simpson(integrand, 0, FAC2_CI_NINT - 1) * d;
    } else {
        int n = (FAC2_CI_NINT + 1) / 2;
        int j = n - 1;
        t[j] = 1.0;
        y[j--] = 0.0;
        for (int k = FAC2_CI_NINT - 1; k > 1; k -= 2, j--) {
            y[j] = Simpson(integrand, k - 2, k) * d + y[j + 1];
            t[j] = 2.0 * yegrid0[k - 2];
        }
        *bethe = y[0];
        for (int k = 0; k < FAC2_CI_NINT; k++) {
            integrand[k] *= x[k];
        }
        *b = Simpson(integrand, 0, FAC2_CI_NINT - 1) * d;
        for (int k = 0; k < n_eg; k++) {
            x0[k] = 1.0 / x_in[k];
        }
        int ni = n_eg;
        uvip3p_(&np, &n, t, y, &ni, x0, dp);
    }
    return 0;
}

/*
 * finalize_ci_channels(qk_mode_ci, egrid_seq, usr_egrid_seq, usr_egrid_type,
 *                      bte, bms, te_bytes, eb0_bytes, nq_bytes, nkl_bytes,
 *                      kb0_bytes, two_jb_bytes, cmax_bytes, tq_bytes)
 *   -> (strength_bytes, params_bytes, xs_20cm2_bytes)
 *
 *   OpenMP-parallel exact BED finalizer bypassing upstream FAC's single-threaded
 *   `#pragma op parallel` typo at ionization.c:1894.
 */
static PyObject *py_finalize_ci_channels(PyObject *self, PyObject *args) {
    int qk_mode_ci = QK_BED, usr_egrid_type = 1;
    double bte = 0.0, bms = 1.0;
    PyObject *eg_seq = NULL, *usr_seq = NULL;
    Py_buffer b_te, b_eb0, b_nq, b_nkl, b_kb0, b_2jb, b_cmax, b_tq;
    if (!PyArg_ParseTuple(
            args, "iOOiddy*y*y*y*y*y*y*y*",
            &qk_mode_ci, &eg_seq, &usr_seq, &usr_egrid_type, &bte, &bms,
            &b_te, &b_eb0, &b_nq, &b_nkl, &b_kb0, &b_2jb, &b_cmax, &b_tq
        )) {
        return NULL;
    }

    int n_eg = (int)PySequence_Size(eg_seq);
    int n_usr = (int)PySequence_Size(usr_seq);
    if (n_eg <= 0 || n_eg > MAXNE || n_usr <= 0 || n_usr > MAXNUSR) {
        PyBuffer_Release(&b_te); PyBuffer_Release(&b_eb0); PyBuffer_Release(&b_nq);
        PyBuffer_Release(&b_nkl); PyBuffer_Release(&b_kb0); PyBuffer_Release(&b_2jb);
        PyBuffer_Release(&b_cmax); PyBuffer_Release(&b_tq);
        PyErr_SetString(PyExc_ValueError, "Invalid CI egrid/usr_egrid size");
        return NULL;
    }

    double egrid_loc[MAXNE], usr_loc[MAXNUSR];
    for (int i = 0; i < n_eg; i++) {
        PyObject *o = PySequence_GetItem(eg_seq, i);
        egrid_loc[i] = PyFloat_AsDouble(o);
        Py_DECREF(o);
    }
    for (int i = 0; i < n_usr; i++) {
        PyObject *o = PySequence_GetItem(usr_seq, i);
        usr_loc[i] = PyFloat_AsDouble(o);
        Py_DECREF(o);
    }

    size_t n_chan = (size_t)b_te.len / sizeof(double);
    if (b_tq.len != (Py_ssize_t)(n_chan * (size_t)n_eg * sizeof(double))) {
        PyBuffer_Release(&b_te); PyBuffer_Release(&b_eb0); PyBuffer_Release(&b_nq);
        PyBuffer_Release(&b_nkl); PyBuffer_Release(&b_kb0); PyBuffer_Release(&b_2jb);
        PyBuffer_Release(&b_cmax); PyBuffer_Release(&b_tq);
        PyErr_SetString(PyExc_ValueError, "CI tq_bytes length mismatch with n_chan * n_egrid");
        return NULL;
    }

    const double *te_arr = (const double *)b_te.buf;
    const double *eb0_arr = (const double *)b_eb0.buf;
    const int32_t *nq_arr = (const int32_t *)b_nq.buf;
    const int32_t *nkl_arr = (const int32_t *)b_nkl.buf;
    const int32_t *kb0_arr = (const int32_t *)b_kb0.buf;
    const int32_t *two_jb = (const int32_t *)b_2jb.buf;
    const double *cmax_arr = (const double *)b_cmax.buf;
    const double *tq_in = (const double *)b_tq.buf;

    /* Pre-warm BEScale (MeanPotential + RadialMoments) sequentially on distinct bound orbitals */
    int seen_kbs[256];
    int n_seen_kb = 0;
    for (size_t c = 0; c < n_chan; c++) {
        int kb = (int)kb0_arr[c];
        int found = 0;
        for (int u = 0; u < n_seen_kb; u++) {
            if (seen_kbs[u] == kb) { found = 1; break; }
        }
        if (!found) {
            BEScale(kb, 1.0);
            if (n_seen_kb < 256) seen_kbs[n_seen_kb++] = kb;
        }
    }

    size_t out_n = (n_chan > 0 ? n_chan : 1);
    double *out_str = (double *)calloc(out_n * (size_t)n_usr, sizeof(double));
    double *out_par = (double *)calloc(out_n * 4, sizeof(double));
    double *out_xs = (double *)calloc(out_n * (size_t)n_usr, sizeof(double));
    if (!out_str || !out_par || !out_xs) {
        free(out_str); free(out_par); free(out_xs);
        PyBuffer_Release(&b_te); PyBuffer_Release(&b_eb0); PyBuffer_Release(&b_nq);
        PyBuffer_Release(&b_nkl); PyBuffer_Release(&b_kb0); PyBuffer_Release(&b_2jb);
        PyBuffer_Release(&b_cmax); PyBuffer_Release(&b_tq);
        return PyErr_NoMemory();
    }

    int usr_different = 0;
    if (n_usr != n_eg) {
        usr_different = 1;
    } else {
        for (int i = 0; i < n_eg; i++) {
            if (fabs(usr_loc[i] - egrid_loc[i]) > 1e-15 * (1.0 + fabs(egrid_loc[i]))) {
                usr_different = 1;
                break;
            }
        }
    }

    int is_uta_ci = 0;
    double hyd_p_ci[64][64][3];
    uint8_t hyd_ok_ci[64][64];
    if (!is_uta_ci) {
        fac2_prewarm_hyd_params(nq_arr, nkl_arr, n_chan, hyd_p_ci, hyd_ok_ci);
    }

#pragma omp parallel for schedule(static)
    for (size_t c = 0; c < n_chan; c++) {
        double tq_c[MAXNE], qke[MAXNUSR], qkf[4], qku[MAXNUSR], sigma[MAXNUSR];
        double x[MAXNE], logx[MAXNE], xusr[MAXNUSR], log_xusr[MAXNUSR];
        double params[4];

        double te = te_arr[c];
        double eb0 = eb0_arr[c];
        int nq = (int)nq_arr[c];
        int nkl = (int)nkl_arr[c];
        int kl_ret = nq * 1000 + nkl;
        int kb0 = (int)kb0_arr[c];
        double cmax = cmax_arr[c];

        memcpy(tq_c, tq_in + c * (size_t)n_eg, (size_t)n_eg * sizeof(double));
        qkf[0] = qkf[1] = qkf[2] = qkf[3] = 0.0;
        if (!is_uta_ci) {
            const double *hp = (nq > 0 && nq < 64 && nkl >= 0 && nkl < nq && hyd_ok_ci[nq][nkl]) ? hyd_p_ci[nq][nkl] : NULL;
            fac2_bound_free_os_fit_local(qke, qkf, tq_c, nq, nkl, te, eb0, n_eg, egrid_loc, hp);
        } else {
            BoundFreeOSFit(qke, qkf, tq_c, nq, nkl, te, eb0);
        }

        for (int i = 0; i < n_eg; i++) {
            x[i] = (te + egrid_loc[i]) / te;
            logx[i] = log(x[i]);
        }

        double bethe = 0.0, b0 = 0.0;
        /* Pass kl_ret = nq*1000 + nkl matching native IonizeStrength (ionization.c:1468,1480) */
        fac2_ci_radial_qk_bed(qku, &bethe, &b0, kl_ret, n_eg, x, logx, qke, qkf, te, qk_mode_ci);

        double es = BEScale(kb0, te);
        b0 = ((4.0 * PI) / te) * cmax - b0;
        int j0 = 0;
        for (int j = 0; j < n_eg; j++) {
            double cc = b0 * (1.0 - 1.0 / x[j] - logx[j] / (1.0 + x[j]));
            double c0 = qku[j] * logx[j] + cc;
            c0 *= x[j] / (es + x[j]);
            qku[j] = c0;
            if (qku[j] <= 0.0) j0 = j + 1;
        }
        if (j0 > 0 && j0 < n_eg) {
            double cc = qku[j0] / (x[j0] - 1.0);
            for (int j = 0; j < j0; j++) {
                qku[j] = cc * (x[j] - 1.0);
            }
        }
        for (int i = 0; i < n_eg; i++) {
            qke[i] = qku[i] - bethe * logx[i];
            sigma[i] = qke[i];
        }
        params[0] = bethe;
        params[1] = 0.0;
        params[2] = 0.0;
        params[3] = 0.0;
        SVDFit(3, params + 1, NULL, 1E-3, n_eg, x, logx, qke, sigma, CIRadialQkBasis);

        if (usr_different) {
            for (int i = 0; i < n_usr; i++) {
                xusr[i] = usr_loc[i] / te;
                if (usr_egrid_type == 1) xusr[i] += 1.0;
                log_xusr[i] = log(xusr[i]);
            }
            CIRadialQkFromFit(4, params, n_usr, xusr, log_xusr, qku);
        }
        for (int i = 0; i < n_eg; i++) {
            if (qku[i] < 0.0) {
                double x1 = 1.0 + egrid_loc[i] / te;
                double lx1 = log(x1);
                double c0 = 0.0;
                CIRadialQkFromFit(4, params, 1, &x1, &lx1, &c0);
                qku[i] = c0;
            }
        }

        double be = (te + bte) / bms;
        double gb = (double)(two_jb[c] + 1);
        for (int t = 0; t < n_usr; t++) {
            double e1 = usr_loc[t];
            double a = e1;
            if (usr_egrid_type == 1) a += be;
            a *= (1.0 + 0.5 * FINE_STRUCTURE_CONST2 * a);
            double xs = (AREA_AU20 / (2.0 * a * gb)) * qku[t];
            out_str[c * (size_t)n_usr + (size_t)t] = qku[t];
            out_xs[c * (size_t)n_usr + (size_t)t] = xs;
        }
        for (int p = 0; p < 4; p++) {
            out_par[c * 4 + (size_t)p] = params[p];
        }
    }

    PyBuffer_Release(&b_te); PyBuffer_Release(&b_eb0); PyBuffer_Release(&b_nq);
    PyBuffer_Release(&b_nkl); PyBuffer_Release(&b_kb0); PyBuffer_Release(&b_2jb);
    PyBuffer_Release(&b_cmax); PyBuffer_Release(&b_tq);

    PyObject *o_str = PyBytes_FromStringAndSize((const char *)out_str, (Py_ssize_t)(n_chan * (size_t)n_usr * sizeof(double)));
    PyObject *o_par = PyBytes_FromStringAndSize((const char *)out_par, (Py_ssize_t)(n_chan * 4 * sizeof(double)));
    PyObject *o_xs = PyBytes_FromStringAndSize((const char *)out_xs, (Py_ssize_t)(n_chan * (size_t)n_usr * sizeof(double)));
    free(out_str); free(out_par); free(out_xs);
    if (!o_str || !o_par || !o_xs) {
        Py_XDECREF(o_str); Py_XDECREF(o_par); Py_XDECREF(o_xs);
        return NULL;
    }
    PyObject *ret = Py_BuildValue("(OOO)", o_str, o_par, o_xs);
    Py_DECREF(o_str); Py_DECREF(o_par); Py_DECREF(o_xs);
    return ret;
}

static PyObject *py_cleanup_ci_subband(PyObject *self, PyObject *args) {
    int final_cleanup = 0, prev_gauge = -1, prev_mode = -1;
    if (!PyArg_ParseTuple(args, "|iii", &final_cleanup, &prev_gauge, &prev_mode)) return NULL;
    ReinitRadial(2);
    FreeRecQk();
    FreeRecPk();
    FreeIonizationQk();
    if (final_cleanup) {
        g_ci_session_active = 0;
        g_ci_user_te_set = 0;
        g_ci_user_e_set = 0;
        g_ci_user_usr_set = 0;
        g_ci_n_te0 = 0;
        g_ci_n_eg0 = 0;
        g_ci_n_usr0 = 0;
        g_ci_utype0 = -1;
        ReinitRecombination(1);
        ReinitIonization(1);
        if (prev_gauge > 0) SetTransitionGauge(prev_gauge);
        if (prev_mode >= 0) SetTransitionMode(prev_mode);
    }
    Py_RETURN_NONE;
}

/*
 * eval_fac_ci_pairs(bound_ids_seq, free_ids_seq, n_usr)
 *   -> (kl_int32_bytes, te_ha_bytes, params_bytes, strength_bytes)
 *   Calls native FAC IonizeStrength directly in float64 on the live CI sub-band grid.
 */
static PyObject *py_eval_fac_ci_pairs(PyObject *self, PyObject *args) {
    PyObject *b_seq = NULL, *f_seq = NULL;
    int n_usr = 6;
    if (!PyArg_ParseTuple(args, "OOi", &b_seq, &f_seq, &n_usr)) return NULL;

    Py_ssize_t n = PySequence_Size(b_seq);
    if (n != PySequence_Size(f_seq)) {
        PyErr_SetString(PyExc_ValueError, "bound_ids and free_ids must have the same length");
        return NULL;
    }
    size_t nn = (size_t)(n > 0 ? n : 1);
    int32_t *kl_all = (int32_t *)calloc(nn, sizeof(int32_t));
    double *te_all = (double *)calloc(nn, sizeof(double));
    double *par_all = (double *)calloc(nn * 4, sizeof(double));
    double *str_all = (double *)calloc(nn * (size_t)n_usr, sizeof(double));
    if (!kl_all || !te_all || !par_all || !str_all) {
        free(kl_all); free(te_all); free(par_all); free(str_all);
        return PyErr_NoMemory();
    }

    double qku[MAXNUSR], qkc[MAXNE];
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *ob = PySequence_GetItem(b_seq, i);
        PyObject *of = PySequence_GetItem(f_seq, i);
        int bid = (int)PyLong_AsLong(ob);
        int fid = (int)PyLong_AsLong(of);
        Py_DECREF(ob); Py_DECREF(of);
        double e = 0.0;
        memset(qku, 0, sizeof(qku));
        memset(qkc, 0, sizeof(qkc));
        int kl = IonizeStrength(qku, qkc, &e, bid, fid);
        kl_all[i] = (int32_t)kl;
        if (kl >= 0) {
            te_all[i] = e;
            for (int p = 0; p < 4; p++) par_all[(size_t)i * 4 + (size_t)p] = qkc[p];
            for (int t = 0; t < n_usr; t++) str_all[(size_t)i * (size_t)n_usr + (size_t)t] = qku[t];
        }
    }

    PyObject *b0 = PyBytes_FromStringAndSize((const char *)kl_all, (Py_ssize_t)((size_t)n * sizeof(int32_t)));
    PyObject *b1 = PyBytes_FromStringAndSize((const char *)te_all, (Py_ssize_t)((size_t)n * sizeof(double)));
    PyObject *b2 = PyBytes_FromStringAndSize((const char *)par_all, (Py_ssize_t)((size_t)n * 4 * sizeof(double)));
    PyObject *b3 = PyBytes_FromStringAndSize((const char *)str_all, (Py_ssize_t)((size_t)n * (size_t)n_usr * sizeof(double)));
    free(kl_all); free(te_all); free(par_all); free(str_all);
    if (!b0 || !b1 || !b2 || !b3) {
        Py_XDECREF(b0); Py_XDECREF(b1); Py_XDECREF(b2); Py_XDECREF(b3);
        return NULL;
    }
    PyObject *ret = Py_BuildValue("(OOOO)", b0, b1, b2, b3);
    Py_DECREF(b0); Py_DECREF(b1); Py_DECREF(b2); Py_DECREF(b3);
    return ret;
}

/* ============================================================================
 * Stage-4: GPU Continuum Dirac & Distorted-Wave Radial Bridge
 * ============================================================================ */

static int cmp_u64_asc(const void *a, const void *b) {
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    if (va < vb) return -1;
    if (va > vb) return 1;
    return 0;
}

static size_t dedup_u64_inplace(uint64_t *arr, size_t n) {
    if (n <= 1) return n;
    if (n < 256) {
        qsort(arr, n, sizeof(uint64_t), cmp_u64_asc);
    } else {
        uint64_t *tmp = (uint64_t *)malloc(n * sizeof(uint64_t));
        if (!tmp) {
            qsort(arr, n, sizeof(uint64_t), cmp_u64_asc);
        } else {
            uint64_t *src = arr;
            uint64_t *dst = tmp;
            for (int shift = 0; shift < 64; shift += 8) {
                size_t cnt[256];
                memset(cnt, 0, sizeof(cnt));
                for (size_t i = 0; i < n; i++) {
                    cnt[(src[i] >> shift) & 0xFFULL]++;
                }
                int trivial = 0;
                for (int b = 0; b < 256; b++) {
                    if (cnt[b] == n) { trivial = 1; break; }
                }
                if (trivial) continue;
                size_t sum = 0;
                for (int b = 0; b < 256; b++) {
                    size_t c = cnt[b];
                    cnt[b] = sum;
                    sum += c;
                }
                for (size_t i = 0; i < n; i++) {
                    uint64_t v = src[i];
                    dst[cnt[(v >> shift) & 0xFFULL]++] = v;
                }
                uint64_t *sw = src;
                src = dst;
                dst = sw;
            }
            if (src != arr) {
                memcpy(arr, src, n * sizeof(uint64_t));
            }
            free(tmp);
        }
    }
    size_t u = 1;
    for (size_t i = 1; i < n; i++) {
        if (arr[i] != arr[u - 1]) arr[u++] = arr[i];
    }
    return u;
}

/* Open-addressing power-of-2 uint64 hash set (UINT64_MAX sentinel; keys are <= 61 bits). */
typedef struct {
    uint64_t *tab;
    size_t cap;
    size_t count;
} U64HashSet;

static inline uint64_t u64_mix(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static void u64set_init(U64HashSet *s, size_t init_cap) {
    size_t cap = 1024;
    while (cap < init_cap) cap <<= 1;
    s->tab = (uint64_t *)malloc(cap * sizeof(uint64_t));
    s->cap = s->tab ? cap : 0;
    s->count = 0;
    if (s->tab) {
        memset(s->tab, 0xFF, cap * sizeof(uint64_t));
    }
}

static void u64set_free(U64HashSet *s) {
    free(s->tab);
    s->tab = NULL;
    s->cap = 0;
    s->count = 0;
}

static void u64set_grow(U64HashSet *s) {
    size_t old_cap = s->cap;
    uint64_t *old_tab = s->tab;
    size_t new_cap = (old_cap > 0) ? (old_cap << 1) : 1024;
    uint64_t *new_tab = (uint64_t *)malloc(new_cap * sizeof(uint64_t));
    if (!new_tab) return;
    memset(new_tab, 0xFF, new_cap * sizeof(uint64_t));
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < old_cap; i++) {
        uint64_t k = old_tab[i];
        if (k == UINT64_MAX) continue;
        size_t idx = (size_t)u64_mix(k) & mask;
        while (new_tab[idx] != UINT64_MAX) {
            idx = (idx + 1) & mask;
        }
        new_tab[idx] = k;
    }
    free(old_tab);
    s->tab = new_tab;
    s->cap = new_cap;
}

static inline void u64set_insert(U64HashSet *s, uint64_t key) {
    if ((s->count + 1) * 2 >= s->cap) {
        u64set_grow(s);
    }
    size_t mask = s->cap - 1;
    size_t idx = (size_t)u64_mix(key) & mask;
    while (1) {
        uint64_t cur = s->tab[idx];
        if (cur == key) return;
        if (cur == UINT64_MAX) {
            s->tab[idx] = key;
            s->count++;
            return;
        }
        idx = (idx + 1) & mask;
    }
}

static void u64set_merge_from(U64HashSet *dst, const U64HashSet *src) {
    for (size_t i = 0; i < src->cap; i++) {
        uint64_t k = src->tab[i];
        if (k != UINT64_MAX) u64set_insert(dst, k);
    }
}

static uint64_t *u64set_to_sorted(const U64HashSet *s, size_t *out_n) {
    size_t n = s->count;
    *out_n = n;
    uint64_t *arr = (uint64_t *)malloc((n > 0 ? n : 1) * sizeof(uint64_t));
    if (!arr) return NULL;
    size_t j = 0;
    for (size_t i = 0; i < s->cap; i++) {
        if (s->tab[i] != UINT64_MAX) arr[j++] = s->tab[i];
    }
    if (n > 1) {
        qsort(arr, n, sizeof(uint64_t), cmp_u64_asc);
    }
    return arr;
}

/* Helper: copy double array or zeros if src is NULL */
static PyObject *bytes_from_dbl_or_zero(const double *src, size_t count) {
    if (src != NULL) {
        return PyBytes_FromStringAndSize((const char *)src, (Py_ssize_t)(count * sizeof(double)));
    }
    double *zeros = (double *)calloc(count > 0 ? count : 1, sizeof(double));
    if (!zeros) return PyErr_NoMemory();
    PyObject *b = PyBytes_FromStringAndSize((const char *)zeros, (Py_ssize_t)(count * sizeof(double)));
    free(zeros);
    return b;
}

/*
 * export_radial_potential_and_bounds() -> dict
 *   Exports live POTENTIAL arrays, ln_factorial/ln_integer, all bound orbitals (0..n_bounds-1),
 *   and pure stateless float64 bound-bound Yk(r)/r tables (both type=-1 and type=-2).
 */
static PyObject *py_export_radial_potential_and_bounds(PyObject *self, PyObject *args) {
    sync_fac_omp_threads();
    ce_stencil_cache_clear();
    POTENTIAL *pot = RadialPotential();
    int n_bounds = GetNumBounds();
    int max_rank = GetMaxRank();
    double mc = MColl();
    double zc = ZColl();
    int orb_pwa = OrbPWA();

    int gpu_supported = 1;
    const char *reason = "";
    if (!pot || pot->maxrp <= 0 || !pot->rad || !pot->rho || !pot->dr_drho ||
        !pot->dr_drho2 || !pot->vtr || !pot->Z || !pot->VT[0] || !pot->dVT[0] || !pot->dVT2[0] ||
        !pot->atom) {
        gpu_supported = 0; reason = "radial potential not initialized";
    } else if (pot->flag != -1 && pot->flag != 0) {
        gpu_supported = 0; reason = "unsupported potential flag";
    } else if (pot->ib > 0) {
        gpu_supported = 0; reason = "finite plasma boundary ib > 0";
    } else if (pot->atom->nep > 0) {
        gpu_supported = 0; reason = "extra nuclear potential nep > 0";
    } else if (n_bounds <= 0 || n_bounds >= 1024) {
        gpu_supported = 0; reason = "n_bounds out of GPU key range (1..1023)";
    } else if ((fabs(mc) > 1e-12 && fabs(mc - 1.0) >= 1e-3) || (zc != 0.0 && zc != 1.0)) {
        gpu_supported = 0; reason = "non-electron projectile (MColl/ZColl != 1)";
    } else if (GetBreit() < 0) {
        gpu_supported = 0; reason = "continuum Breit interaction enabled (GetBreit() < 0)";
    }

    if (!gpu_supported) {
        return Py_BuildValue(
            "{s:O,s:s,s:i}",
            "gpu_supported", Py_False,
            "reason", reason,
            "n_bounds", n_bounds
        );
    }

    int maxrp = pot->maxrp;
    double *vt_flat   = (double *)calloc((size_t)FAC2_NKSEP1 * (size_t)maxrp, sizeof(double));
    double *dvt_flat  = (double *)calloc((size_t)FAC2_NKSEP1 * (size_t)maxrp, sizeof(double));
    double *dvt2_flat = (double *)calloc((size_t)FAC2_NKSEP1 * (size_t)maxrp, sizeof(double));
    double *zps_buf   = (double *)calloc((size_t)maxrp, sizeof(double));
    double *a1dr_buf  = (double *)calloc((size_t)maxrp, sizeof(double));
    double *a2dr_buf  = (double *)calloc((size_t)maxrp, sizeof(double));
    double *a3dr_buf  = (double *)calloc((size_t)maxrp, sizeof(double));
    if (!vt_flat || !dvt_flat || !dvt2_flat || !zps_buf || !a1dr_buf || !a2dr_buf || !a3dr_buf) {
        free(vt_flat); free(dvt_flat); free(dvt2_flat);
        free(zps_buf); free(a1dr_buf); free(a2dr_buf); free(a3dr_buf);
        return PyErr_NoMemory();
    }
    for (int kv = 0; kv < FAC2_NKSEP1; kv++) {
        if (pot->VT[kv])   memcpy(vt_flat   + (size_t)kv * (size_t)maxrp, pot->VT[kv],   (size_t)maxrp * sizeof(double));
        if (pot->dVT[kv])  memcpy(dvt_flat  + (size_t)kv * (size_t)maxrp, pot->dVT[kv],  (size_t)maxrp * sizeof(double));
        if (pot->dVT2[kv]) memcpy(dvt2_flat + (size_t)kv * (size_t)maxrp, pot->dVT2[kv], (size_t)maxrp * sizeof(double));
    }
    if (pot->ZPS)  memcpy(zps_buf,  pot->ZPS,  (size_t)maxrp * sizeof(double));
    if (pot->a1dr) memcpy(a1dr_buf, pot->a1dr, (size_t)maxrp * sizeof(double));
    if (pot->a2dr) memcpy(a2dr_buf, pot->a2dr, (size_t)maxrp * sizeof(double));
    if (pot->a3dr) memcpy(a3dr_buf, pot->a3dr, (size_t)maxrp * sizeof(double));

    int32_t *b_n     = (int32_t *)calloc((size_t)n_bounds, sizeof(int32_t));
    int32_t *b_kappa = (int32_t *)calloc((size_t)n_bounds, sizeof(int32_t));
    int32_t *b_ilast = (int32_t *)calloc((size_t)n_bounds, sizeof(int32_t));
    int32_t *b_kv    = (int32_t *)calloc((size_t)n_bounds, sizeof(int32_t));
    double  *b_ene   = (double *)calloc((size_t)n_bounds, sizeof(double));
    double  *b_qr    = (double *)calloc((size_t)n_bounds, sizeof(double));
    double  *b_large = (double *)calloc((size_t)n_bounds * (size_t)maxrp, sizeof(double));
    double  *b_small = (double *)calloc((size_t)n_bounds * (size_t)maxrp, sizeof(double));
    if (!b_n || !b_kappa || !b_ilast || !b_kv || !b_ene || !b_qr || !b_large || !b_small) {
        free(vt_flat); free(dvt_flat); free(dvt2_flat);
        free(zps_buf); free(a1dr_buf); free(a2dr_buf); free(a3dr_buf);
        free(b_n); free(b_kappa); free(b_ilast); free(b_kv);
        free(b_ene); free(b_qr); free(b_large); free(b_small);
        return PyErr_NoMemory();
    }

    int max_ilast_b = 0;
    int max_2j_b = 1;
    for (int b = 0; b < n_bounds; b++) {
        ORBITAL *orb = GetOrbitalSolved(b);
        if (!orb) continue;
        b_n[b] = (int32_t)orb->n;
        b_kappa[b] = (int32_t)orb->kappa;
        b_ilast[b] = (int32_t)orb->ilast;
        b_kv[b] = (int32_t)orb->kv;
        b_ene[b] = orb->energy;
        b_qr[b] = orb->qr_norm;
        int jb = GetJFromKappa(orb->kappa);
        if (jb > max_2j_b) max_2j_b = jb;
        if (orb->wfun) {
            memcpy(b_large + (size_t)b * (size_t)maxrp, orb->wfun, (size_t)maxrp * sizeof(double));
            memcpy(b_small + (size_t)b * (size_t)maxrp, orb->wfun + maxrp, (size_t)maxrp * sizeof(double));
            if (orb->ilast > max_ilast_b) max_ilast_b = orb->ilast;
        }
    }

    /* Build stateless Fac2PotView on host to compute exact float64 bound-bound Yk(r)/r
     * for BOTH type=-1 (full relativistic) and type=-2 (quasi-relativistic) without
     * touching or polluting libfac's single-type yk_array cache! */
    Fac2PotView hpot;
    memset(&hpot, 0, sizeof(hpot));
    hpot.maxrp = maxrp;
    hpot.flag = pot->flag;
    hpot.pse = pot->pse;
    hpot.mps = pot->mps;
    hpot.ips = pot->ips;
    hpot.ib = pot->ib;
    hpot.nb_pot = pot->nb;
    hpot.r_core = pot->r_core;
    hpot.veff_corr = 1;
    hpot.zorb = pot->zorb;
    hpot.intscm = 0;
    hpot.qr = pot->qr; hpot.ar = pot->ar; hpot.br = pot->br;
    hpot.tps = pot->tps; hpot.bps = pot->bps; hpot.mbps = -1.0e31;
    hpot.residual_z = GetResidualZ();
    hpot.atom_z1 = pot->atom->z1;
    hpot.atom_atomic_number = pot->atom->atomic_number;
    hpot.atom_rms0 = pot->atom->rms0;
    hpot.emin_amp = 0.05;
    hpot.wave_zero = 1.0e-10;
    hpot.intscp1 = 0.025; hpot.intscp2 = 0.5; hpot.intscp3 = 0.025;
    hpot.rad = pot->rad; hpot.rho = pot->rho;
    hpot.dr_drho = pot->dr_drho; hpot.dr_drho2 = pot->dr_drho2;
    hpot.vtr = pot->vtr; hpot.Z = pot->Z; hpot.ZPS = zps_buf;
    hpot.a1dr = a1dr_buf; hpot.a2dr = a2dr_buf; hpot.a3dr = a3dr_buf;
    hpot.VT = vt_flat; hpot.dVT = dvt_flat; hpot.dVT2 = dvt2_flat;

    int max_kk = max_2j_b + 1;
    if (max_kk > max_rank / 2 + 1) max_kk = max_rank / 2 + 1;
    if (max_kk < 1) max_kk = 1;

    size_t luk_len = (size_t)n_bounds * (size_t)n_bounds * (size_t)max_kk;
    int32_t *bb_luk_m1  = (int32_t *)malloc(luk_len * sizeof(int32_t));
    int32_t *bb_luk_mm1 = (int32_t *)malloc(luk_len * sizeof(int32_t));
    if (!bb_luk_m1 || !bb_luk_mm1) {
        free(bb_luk_m1); free(bb_luk_mm1);
        free(vt_flat); free(dvt_flat); free(dvt2_flat);
        free(zps_buf); free(a1dr_buf); free(a2dr_buf); free(a3dr_buf);
        free(b_n); free(b_kappa); free(b_ilast); free(b_kv);
        free(b_ene); free(b_qr); free(b_large); free(b_small);
        return PyErr_NoMemory();
    }
    for (size_t i = 0; i < luk_len; i++) {
        bb_luk_m1[i] = -1;
        bb_luk_mm1[i] = -1;
    }

    typedef struct { int a, b, kk, neg_type; } BB_JOB;
    size_t bb_cap = 256, n_bb = 0;
    BB_JOB *bb_jobs = (BB_JOB *)malloc(bb_cap * sizeof(BB_JOB));
    if (!bb_jobs) {
        free(bb_luk_m1); free(bb_luk_mm1);
        free(vt_flat); free(dvt_flat); free(dvt2_flat);
        free(zps_buf); free(a1dr_buf); free(a2dr_buf); free(a3dr_buf);
        free(b_n); free(b_kappa); free(b_ilast); free(b_kv);
        free(b_ene); free(b_qr); free(b_large); free(b_small);
        return PyErr_NoMemory();
    }

    for (int a = 0; a < n_bounds; a++) {
        if (b_n[a] <= 0 || b_ilast[a] <= 0) continue;
        int ja = 0, kla = 0;
        fac2_get_jl_from_kappa((int)b_kappa[a], &ja, &kla);
        for (int b = a; b < n_bounds; b++) {
            if (b_n[b] <= 0 || b_ilast[b] <= 0) continue;
            int jb = 0, klb = 0;
            fac2_get_jl_from_kappa((int)b_kappa[b], &jb, &klb);
            for (int kk = 0; kk < max_kk; kk++) {
                int k2 = 2 * kk;
                if (!fac2_triangle(ja, k2, jb)) continue;
                if (FAC2_ISODD((kla + klb) / 2 + kk)) continue;
                if (n_bb + 2 > bb_cap) {
                    bb_cap = (bb_cap * 2 > n_bb + 2) ? (bb_cap * 2) : (n_bb + 2);
                    bb_jobs = (BB_JOB *)realloc(bb_jobs, bb_cap * sizeof(BB_JOB));
                }
                int slot1 = (int)n_bb++;
                bb_jobs[slot1].a = a; bb_jobs[slot1].b = b;
                bb_jobs[slot1].kk = kk; bb_jobs[slot1].neg_type = -1;
                bb_luk_m1[((size_t)a * (size_t)n_bounds + (size_t)b) * (size_t)max_kk + (size_t)kk] = slot1;
                bb_luk_m1[((size_t)b * (size_t)n_bounds + (size_t)a) * (size_t)max_kk + (size_t)kk] = slot1;

                int slot2 = (int)n_bb++;
                bb_jobs[slot2].a = a; bb_jobs[slot2].b = b;
                bb_jobs[slot2].kk = kk; bb_jobs[slot2].neg_type = -2;
                bb_luk_mm1[((size_t)a * (size_t)n_bounds + (size_t)b) * (size_t)max_kk + (size_t)kk] = slot2;
                bb_luk_mm1[((size_t)b * (size_t)n_bounds + (size_t)a) * (size_t)max_kk + (size_t)kk] = slot2;
            }
        }
    }

    size_t bb_alloc = (n_bb > 0 ? n_bb : 1);
    double *bb_vk = (double *)calloc(bb_alloc * (size_t)maxrp, sizeof(double));
    double *bb_qr_prod = (double *)calloc(bb_alloc, sizeof(double));
    int32_t *bb_kk = (int32_t *)calloc(bb_alloc, sizeof(int32_t));
    double *bb_c_tail = (double *)calloc(bb_alloc, sizeof(double));
    double *u_tail = (double *)calloc((size_t)max_kk * (size_t)maxrp, sizeof(double));
    if (!bb_vk || !bb_qr_prod || !bb_kk || !bb_c_tail || !u_tail) {
        free(bb_vk); free(bb_qr_prod); free(bb_kk); free(bb_c_tail); free(u_tail); free(bb_jobs);
        free(bb_luk_m1); free(bb_luk_mm1);
        free(vt_flat); free(dvt_flat); free(dvt2_flat);
        free(zps_buf); free(a1dr_buf); free(a2dr_buf); free(a3dr_buf);
        free(b_n); free(b_kappa); free(b_ilast); free(b_kv);
        free(b_ene); free(b_qr); free(b_large); free(b_small);
        return PyErr_NoMemory();
    }

    int icut = max_ilast_b + 16;
    if (FAC2_ISODD(icut)) icut++;
    if (icut < 24 || icut + 24 >= maxrp) icut = 0;
    if (icut > 0) {
        double r_cut = pot->rad[icut];
        for (int kk = 0; kk < max_kk; kk++) {
            double pexp = (double)(kk + 1);
            double *uk_row = u_tail + (size_t)kk * (size_t)maxrp;
            for (int i = 0; i < maxrp; i++) {
                uk_row[i] = pow(r_cut / pot->rad[i], pexp);
            }
        }
    }

    int slot_len = maxrp + 8;
#pragma omp parallel
    {
        double *d_pool = (double *)calloc((size_t)FAC2_INT_NSLOTS_D * (size_t)slot_len, sizeof(double));
        int32_t *i_pool = (int32_t *)calloc((size_t)FAC2_INT_NSLOTS_I * (size_t)slot_len, sizeof(int32_t));
        Fac2IntScratch sc = fac2_make_int_scratch(d_pool, i_pool, slot_len, 1, 0);
#pragma omp for schedule(dynamic)
        for (size_t j = 0; j < n_bb; j++) {
            int a = bb_jobs[j].a;
            int b = bb_jobs[j].b;
            int kk = bb_jobs[j].kk;
            int nt = bb_jobs[j].neg_type;
            Fac2OrbView oa, ob;
            oa.n = (int)b_n[a]; oa.kappa = (int)b_kappa[a]; oa.kv = (int)b_kv[a];
            oa.ilast = (int)b_ilast[a]; oa.energy = b_ene[a]; oa.qr_norm = b_qr[a];
            oa.large = b_large + (size_t)a * (size_t)maxrp;
            oa.small = b_small + (size_t)a * (size_t)maxrp;
            ob.n = (int)b_n[b]; ob.kappa = (int)b_kappa[b]; ob.kv = (int)b_kv[b];
            ob.ilast = (int)b_ilast[b]; ob.energy = b_ene[b]; ob.qr_norm = b_qr[b];
            ob.large = b_large + (size_t)b * (size_t)maxrp;
            ob.small = b_small + (size_t)b * (size_t)maxrp;
            fac2_get_yk_bc_over_r(&hpot, &sc, kk, &oa, &ob, nt, maxrp, bb_vk + j * (size_t)maxrp);
            bb_qr_prod[j] = (nt == -2) ? (oa.qr_norm * ob.qr_norm) : 1.0;
            bb_kk[j] = (int32_t)kk;
            bb_c_tail[j] = (icut > 0) ? bb_vk[j * (size_t)maxrp + (size_t)icut] : 0.0;
        }
        free(d_pool);
        free(i_pool);
    }
    free(bb_jobs);

    /* Build parity-allowed bound-bound BreitSYK lookup metadata for GPU AI cache */
    int n_m_breit = max_kk + 2;
    size_t bb_bsyk_luk_len = (size_t)n_bounds * (size_t)n_bounds * (size_t)n_m_breit;
    int32_t *bb_bsyk_luk = (int32_t *)malloc((bb_bsyk_luk_len > 0 ? bb_bsyk_luk_len : 1) * sizeof(int32_t));
    for (size_t i = 0; i < bb_bsyk_luk_len; i++) bb_bsyk_luk[i] = -1;
    size_t bsyk_cap = 256, n_bb_bsyk = 0;
    int32_t *bb_bsyk_a = (int32_t *)malloc(bsyk_cap * sizeof(int32_t));
    int32_t *bb_bsyk_b = (int32_t *)malloc(bsyk_cap * sizeof(int32_t));
    int32_t *bb_bsyk_m = (int32_t *)malloc(bsyk_cap * sizeof(int32_t));
    for (int a = 0; a < n_bounds; a++) {
        if (b_n[a] <= 0 || b_ilast[a] <= 0) continue;
        int kla = fac2_get_l_from_kappa((int)b_kappa[a]);
        for (int b = 0; b < n_bounds; b++) {
            if (b_n[b] <= 0 || b_ilast[b] <= 0) continue;
            int klb = fac2_get_l_from_kappa((int)b_kappa[b]);
            for (int m = 0; m < n_m_breit; m++) {
                if (FAC2_ISEVEN((kla + klb) / 2 + m)) continue;
                if (n_bb_bsyk >= bsyk_cap) {
                    bsyk_cap *= 2;
                    bb_bsyk_a = (int32_t *)realloc(bb_bsyk_a, bsyk_cap * sizeof(int32_t));
                    bb_bsyk_b = (int32_t *)realloc(bb_bsyk_b, bsyk_cap * sizeof(int32_t));
                    bb_bsyk_m = (int32_t *)realloc(bb_bsyk_m, bsyk_cap * sizeof(int32_t));
                }
                int sl = (int)n_bb_bsyk++;
                bb_bsyk_luk[((size_t)a * (size_t)n_bounds + (size_t)b) * (size_t)n_m_breit + (size_t)m] = sl;
                bb_bsyk_a[sl] = (int32_t)a;
                bb_bsyk_b[sl] = (int32_t)b;
                bb_bsyk_m[sl] = (int32_t)m;
            }
        }
    }

    PyObject *pot_ints = Py_BuildValue(
        "(iiiiiiiiiii)",
        maxrp, pot->flag, pot->pse, pot->mps, pot->ips,
        pot->ib, pot->nb, pot->r_core, 1, pot->zorb, 0
    );
    PyObject *pot_dbls = Py_BuildValue(
        "(ddddddddddddddd)",
        pot->qr, pot->ar, pot->br, pot->tps, pot->bps, -1.0e31,
        GetResidualZ(), pot->atom->z1, pot->atom->atomic_number, pot->atom->rms0,
        0.05, 1.0e-10, 0.025, 0.5, 0.025
    );

    PyObject *o_rad   = PyBytes_FromStringAndSize((const char *)pot->rad,      (Py_ssize_t)((size_t)maxrp * sizeof(double)));
    PyObject *o_rho   = PyBytes_FromStringAndSize((const char *)pot->rho,      (Py_ssize_t)((size_t)maxrp * sizeof(double)));
    PyObject *o_dr    = PyBytes_FromStringAndSize((const char *)pot->dr_drho,  (Py_ssize_t)((size_t)maxrp * sizeof(double)));
    PyObject *o_dr2   = PyBytes_FromStringAndSize((const char *)pot->dr_drho2, (Py_ssize_t)((size_t)maxrp * sizeof(double)));
    PyObject *o_vtr   = PyBytes_FromStringAndSize((const char *)pot->vtr,      (Py_ssize_t)((size_t)maxrp * sizeof(double)));
    PyObject *o_Z     = PyBytes_FromStringAndSize((const char *)pot->Z,        (Py_ssize_t)((size_t)maxrp * sizeof(double)));
    PyObject *o_ZPS   = PyBytes_FromStringAndSize((const char *)zps_buf,       (Py_ssize_t)((size_t)maxrp * sizeof(double)));
    PyObject *o_a1dr  = PyBytes_FromStringAndSize((const char *)a1dr_buf,      (Py_ssize_t)((size_t)maxrp * sizeof(double)));
    PyObject *o_a2dr  = PyBytes_FromStringAndSize((const char *)a2dr_buf,      (Py_ssize_t)((size_t)maxrp * sizeof(double)));
    PyObject *o_a3dr  = PyBytes_FromStringAndSize((const char *)a3dr_buf,      (Py_ssize_t)((size_t)maxrp * sizeof(double)));
    PyObject *o_VT    = PyBytes_FromStringAndSize((const char *)vt_flat,       (Py_ssize_t)((size_t)FAC2_NKSEP1 * (size_t)maxrp * sizeof(double)));
    PyObject *o_dVT   = PyBytes_FromStringAndSize((const char *)dvt_flat,      (Py_ssize_t)((size_t)FAC2_NKSEP1 * (size_t)maxrp * sizeof(double)));
    PyObject *o_dVT2  = PyBytes_FromStringAndSize((const char *)dvt2_flat,     (Py_ssize_t)((size_t)FAC2_NKSEP1 * (size_t)maxrp * sizeof(double)));
    PyObject *o_lnf   = PyBytes_FromStringAndSize((const char *)ln_factorial,  (Py_ssize_t)((size_t)MAX_FACTORIAL * sizeof(double)));
    PyObject *o_lni   = PyBytes_FromStringAndSize((const char *)ln_integer,    (Py_ssize_t)((size_t)MAX_FACTORIAL * sizeof(double)));

    PyObject *o_bn    = PyBytes_FromStringAndSize((const char *)b_n,     (Py_ssize_t)((size_t)n_bounds * sizeof(int32_t)));
    PyObject *o_bkap  = PyBytes_FromStringAndSize((const char *)b_kappa, (Py_ssize_t)((size_t)n_bounds * sizeof(int32_t)));
    PyObject *o_bil   = PyBytes_FromStringAndSize((const char *)b_ilast, (Py_ssize_t)((size_t)n_bounds * sizeof(int32_t)));
    PyObject *o_bkv   = PyBytes_FromStringAndSize((const char *)b_kv,    (Py_ssize_t)((size_t)n_bounds * sizeof(int32_t)));
    PyObject *o_bene  = PyBytes_FromStringAndSize((const char *)b_ene,   (Py_ssize_t)((size_t)n_bounds * sizeof(double)));
    PyObject *o_bqr   = PyBytes_FromStringAndSize((const char *)b_qr,    (Py_ssize_t)((size_t)n_bounds * sizeof(double)));
    PyObject *o_blrg  = PyBytes_FromStringAndSize((const char *)b_large, (Py_ssize_t)((size_t)n_bounds * (size_t)maxrp * sizeof(double)));
    PyObject *o_bsml  = PyBytes_FromStringAndSize((const char *)b_small, (Py_ssize_t)((size_t)n_bounds * (size_t)maxrp * sizeof(double)));

    PyObject *o_bbvk  = PyBytes_FromStringAndSize((const char *)bb_vk,      (Py_ssize_t)(n_bb * (size_t)maxrp * sizeof(double)));
    PyObject *o_bbqr  = PyBytes_FromStringAndSize((const char *)bb_qr_prod, (Py_ssize_t)(n_bb * sizeof(double)));
    PyObject *o_bbkk  = PyBytes_FromStringAndSize((const char *)bb_kk,      (Py_ssize_t)(n_bb * sizeof(int32_t)));
    PyObject *o_bbct  = PyBytes_FromStringAndSize((const char *)bb_c_tail,  (Py_ssize_t)(n_bb * sizeof(double)));
    PyObject *o_utail = PyBytes_FromStringAndSize((const char *)u_tail,     (Py_ssize_t)((size_t)max_kk * (size_t)maxrp * sizeof(double)));
    PyObject *o_bbm1  = PyBytes_FromStringAndSize((const char *)bb_luk_m1,  (Py_ssize_t)(luk_len * sizeof(int32_t)));
    PyObject *o_bbmm1 = PyBytes_FromStringAndSize((const char *)bb_luk_mm1, (Py_ssize_t)(luk_len * sizeof(int32_t)));

    PyObject *o_bsluk = PyBytes_FromStringAndSize((const char *)bb_bsyk_luk, (Py_ssize_t)(bb_bsyk_luk_len * sizeof(int32_t)));
    PyObject *o_bsa   = PyBytes_FromStringAndSize((const char *)bb_bsyk_a,   (Py_ssize_t)(n_bb_bsyk * sizeof(int32_t)));
    PyObject *o_bsb   = PyBytes_FromStringAndSize((const char *)bb_bsyk_b,   (Py_ssize_t)(n_bb_bsyk * sizeof(int32_t)));
    PyObject *o_bsm   = PyBytes_FromStringAndSize((const char *)bb_bsyk_m,   (Py_ssize_t)(n_bb_bsyk * sizeof(int32_t)));

    free(bb_vk); free(bb_qr_prod); free(bb_kk); free(bb_c_tail); free(u_tail);
    free(bb_luk_m1); free(bb_luk_mm1);
    free(bb_bsyk_luk); free(bb_bsyk_a); free(bb_bsyk_b); free(bb_bsyk_m);
    free(vt_flat); free(dvt_flat); free(dvt2_flat);
    free(zps_buf); free(a1dr_buf); free(a2dr_buf); free(a3dr_buf);
    free(b_n); free(b_kappa); free(b_ilast); free(b_kv);
    free(b_ene); free(b_qr); free(b_large); free(b_small);

    PyObject *d = PyDict_New();
    if (!d || !pot_ints || !pot_dbls || !o_rad || !o_rho || !o_dr || !o_dr2 || !o_vtr ||
        !o_Z || !o_ZPS || !o_a1dr || !o_a2dr || !o_a3dr || !o_VT || !o_dVT || !o_dVT2 ||
        !o_lnf || !o_lni || !o_bn || !o_bkap || !o_bil || !o_bkv || !o_bene || !o_bqr ||
        !o_blrg || !o_bsml || !o_bbvk || !o_bbqr || !o_bbkk || !o_bbct || !o_utail ||
        !o_bbm1 || !o_bbmm1 || !o_bsluk || !o_bsa || !o_bsb || !o_bsm) {
        Py_XDECREF(d); Py_XDECREF(pot_ints); Py_XDECREF(pot_dbls);
        Py_XDECREF(o_rad); Py_XDECREF(o_rho); Py_XDECREF(o_dr); Py_XDECREF(o_dr2); Py_XDECREF(o_vtr);
        Py_XDECREF(o_Z); Py_XDECREF(o_ZPS); Py_XDECREF(o_a1dr); Py_XDECREF(o_a2dr); Py_XDECREF(o_a3dr);
        Py_XDECREF(o_VT); Py_XDECREF(o_dVT); Py_XDECREF(o_dVT2); Py_XDECREF(o_lnf); Py_XDECREF(o_lni);
        Py_XDECREF(o_bn); Py_XDECREF(o_bkap); Py_XDECREF(o_bil); Py_XDECREF(o_bkv);
        Py_XDECREF(o_bene); Py_XDECREF(o_bqr); Py_XDECREF(o_blrg); Py_XDECREF(o_bsml);
        Py_XDECREF(o_bbvk); Py_XDECREF(o_bbqr); Py_XDECREF(o_bbkk); Py_XDECREF(o_bbct); Py_XDECREF(o_utail);
        Py_XDECREF(o_bbm1); Py_XDECREF(o_bbmm1);
        Py_XDECREF(o_bsluk); Py_XDECREF(o_bsa); Py_XDECREF(o_bsb); Py_XDECREF(o_bsm);
        return NULL;
    }

    PyDict_SetItemString(d, "gpu_supported", Py_True);
    PyObject *v_maxrp = PyLong_FromLong(maxrp);
    PyObject *v_nb    = PyLong_FromLong(n_bounds);
    PyObject *v_mrank = PyLong_FromLong(max_rank);
    PyObject *v_milb  = PyLong_FromLong(max_ilast_b);
    PyObject *v_icut  = PyLong_FromLong(icut);
    PyObject *v_mkk   = PyLong_FromLong(max_kk);
    PyObject *v_nbb   = PyLong_FromSize_t(n_bb);
    PyObject *v_pwa   = PyLong_FromLong(orb_pwa);
    PyObject *v_qbr   = PyLong_FromLong(GetBreit());
    PyObject *v_nmbr  = PyLong_FromLong(n_m_breit);
    PyObject *v_nbsyk = PyLong_FromSize_t(n_bb_bsyk);
    PyDict_SetItemString(d, "maxrp", v_maxrp); Py_DECREF(v_maxrp);
    PyDict_SetItemString(d, "n_bounds", v_nb); Py_DECREF(v_nb);
    PyDict_SetItemString(d, "max_rank", v_mrank); Py_DECREF(v_mrank);
    PyDict_SetItemString(d, "max_ilast_b", v_milb); Py_DECREF(v_milb);
    PyDict_SetItemString(d, "icut", v_icut); Py_DECREF(v_icut);
    PyDict_SetItemString(d, "max_kk", v_mkk); Py_DECREF(v_mkk);
    PyDict_SetItemString(d, "n_bb", v_nbb); Py_DECREF(v_nbb);
    PyDict_SetItemString(d, "orb_pwa", v_pwa); Py_DECREF(v_pwa);
    PyDict_SetItemString(d, "qed_br", v_qbr); Py_DECREF(v_qbr);
    PyDict_SetItemString(d, "n_m_breit", v_nmbr); Py_DECREF(v_nmbr);
    PyDict_SetItemString(d, "n_bb_bsyk", v_nbsyk); Py_DECREF(v_nbsyk);
    PyDict_SetItemString(d, "pot_ints", pot_ints); Py_DECREF(pot_ints);
    PyDict_SetItemString(d, "pot_doubles", pot_dbls); Py_DECREF(pot_dbls);
    PyDict_SetItemString(d, "rad", o_rad); Py_DECREF(o_rad);
    PyDict_SetItemString(d, "rho", o_rho); Py_DECREF(o_rho);
    PyDict_SetItemString(d, "dr_drho", o_dr); Py_DECREF(o_dr);
    PyDict_SetItemString(d, "dr_drho2", o_dr2); Py_DECREF(o_dr2);
    PyDict_SetItemString(d, "vtr", o_vtr); Py_DECREF(o_vtr);
    PyDict_SetItemString(d, "Z", o_Z); Py_DECREF(o_Z);
    PyDict_SetItemString(d, "ZPS", o_ZPS); Py_DECREF(o_ZPS);
    PyDict_SetItemString(d, "a1dr", o_a1dr); Py_DECREF(o_a1dr);
    PyDict_SetItemString(d, "a2dr", o_a2dr); Py_DECREF(o_a2dr);
    PyDict_SetItemString(d, "a3dr", o_a3dr); Py_DECREF(o_a3dr);
    PyDict_SetItemString(d, "VT", o_VT); Py_DECREF(o_VT);
    PyDict_SetItemString(d, "dVT", o_dVT); Py_DECREF(o_dVT);
    PyDict_SetItemString(d, "dVT2", o_dVT2); Py_DECREF(o_dVT2);
    PyDict_SetItemString(d, "ln_factorial", o_lnf); Py_DECREF(o_lnf);
    PyDict_SetItemString(d, "ln_integer", o_lni); Py_DECREF(o_lni);
    PyDict_SetItemString(d, "b_n", o_bn); Py_DECREF(o_bn);
    PyDict_SetItemString(d, "b_kappa", o_bkap); Py_DECREF(o_bkap);
    PyDict_SetItemString(d, "b_ilast", o_bil); Py_DECREF(o_bil);
    PyDict_SetItemString(d, "b_kv", o_bkv); Py_DECREF(o_bkv);
    PyDict_SetItemString(d, "b_energy", o_bene); Py_DECREF(o_bene);
    PyDict_SetItemString(d, "b_qr_norm", o_bqr); Py_DECREF(o_bqr);
    PyDict_SetItemString(d, "b_large", o_blrg); Py_DECREF(o_blrg);
    PyDict_SetItemString(d, "b_small", o_bsml); Py_DECREF(o_bsml);
    PyDict_SetItemString(d, "bb_vk", o_bbvk); Py_DECREF(o_bbvk);
    PyDict_SetItemString(d, "bb_qr_prod", o_bbqr); Py_DECREF(o_bbqr);
    PyDict_SetItemString(d, "bb_kk", o_bbkk); Py_DECREF(o_bbkk);
    PyDict_SetItemString(d, "bb_c_tail", o_bbct); Py_DECREF(o_bbct);
    PyDict_SetItemString(d, "u_tail", o_utail); Py_DECREF(o_utail);
    PyDict_SetItemString(d, "bb_lookup_m1", o_bbm1); Py_DECREF(o_bbm1);
    PyDict_SetItemString(d, "bb_lookup_mm1", o_bbmm1); Py_DECREF(o_bbmm1);
    PyDict_SetItemString(d, "bb_bsyk_lookup", o_bsluk); Py_DECREF(o_bsluk);
    PyDict_SetItemString(d, "bb_bsyk_a", o_bsa); Py_DECREF(o_bsa);
    PyDict_SetItemString(d, "bb_bsyk_b", o_bsb); Py_DECREF(o_bsb);
    PyDict_SetItemString(d, "bb_bsyk_m", o_bsm); Py_DECREF(o_bsm);
    return d;
}

/* ============================================================================
 * Stage-4.2: Session-Level CE Angular Stencil Cache & OpenMP Coulomb-Bethe
 * ============================================================================ */

static inline uint32_t u32_mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

typedef struct {
    uint16_t km0_i;
    uint16_t km1_i;
    uint8_t mode_bit;
} CE_DIR_PW;

typedef struct {
    uint16_t km0_i;
    uint16_t km1_i;
    uint8_t tk;
    uint8_t mode_bit;
} CE_EX_PW;

typedef struct {
    int k;
    int kappa0;
    int kappa1;
    int nk_u;
    uint32_t n_km0;
    uint32_t n_km1;
    uint32_t n_dir_pw;
    uint32_t n_ex_pw;
    uint16_t *km0_list;
    uint16_t *km1_list;
    CE_DIR_PW *dir_pw;
    CE_EX_PW *ex_pw;
} CE_ANG_STENCIL;

typedef struct {
    int valid;
    int max_rank;
    int allow_ex;
    int pws_nkl;
    int pws_qr;
    int pws_max_kl;
    int pws_kl_cb;
    int32_t *pws_kl;
    size_t count;
    size_t cap;
    CE_ANG_STENCIL **items;
} CE_STENCIL_CACHE;

static CE_STENCIL_CACHE g_ce_stencil_cache = {0};

static void free_one_ce_stencil(CE_ANG_STENCIL *st) {
    if (!st) return;
    free(st->km0_list);
    free(st->km1_list);
    free(st->dir_pw);
    free(st->ex_pw);
    free(st);
}

static void ce_stencil_cache_clear(void) {
    if (g_ce_stencil_cache.items) {
        for (size_t i = 0; i < g_ce_stencil_cache.count; i++) {
            free_one_ce_stencil(g_ce_stencil_cache.items[i]);
        }
        free(g_ce_stencil_cache.items);
    }
    free(g_ce_stencil_cache.pws_kl);
    memset(&g_ce_stencil_cache, 0, sizeof(g_ce_stencil_cache));
}

static int cmp_ce_stencil_ptr(const void *a, const void *b) {
    const CE_ANG_STENCIL *sa = *(const CE_ANG_STENCIL * const *)a;
    const CE_ANG_STENCIL *sb = *(const CE_ANG_STENCIL * const *)b;
    if (sa->k != sb->k) return (sa->k < sb->k) ? -1 : 1;
    if (sa->kappa0 != sb->kappa0) return (sa->kappa0 < sb->kappa0) ? -1 : 1;
    if (sa->kappa1 != sb->kappa1) return (sa->kappa1 < sb->kappa1) ? -1 : 1;
    return 0;
}

typedef struct {
    int k;
    int kappa0;
    int kappa1;
} CE_KKAP_KEY;

static int cmp_ce_kkap_key(const void *a, const void *b) {
    const CE_KKAP_KEY *pa = (const CE_KKAP_KEY *)a;
    const CE_KKAP_KEY *pb = (const CE_KKAP_KEY *)b;
    if (pa->k != pb->k) return (pa->k < pb->k) ? -1 : 1;
    if (pa->kappa0 != pb->kappa0) return (pa->kappa0 < pb->kappa0) ? -1 : 1;
    if (pa->kappa1 != pb->kappa1) return (pa->kappa1 < pb->kappa1) ? -1 : 1;
    return 0;
}

static const CE_ANG_STENCIL *ce_stencil_cache_find(int k, int kappa0, int kappa1) {
    if (g_ce_stencil_cache.count == 0 || !g_ce_stencil_cache.items) return NULL;
    CE_ANG_STENCIL key_st;
    key_st.k = k;
    key_st.kappa0 = kappa0;
    key_st.kappa1 = kappa1;
    const CE_ANG_STENCIL *key_ptr = &key_st;
    CE_ANG_STENCIL **found = (CE_ANG_STENCIL **)bsearch(
        &key_ptr, g_ce_stencil_cache.items, g_ce_stencil_cache.count,
        sizeof(CE_ANG_STENCIL *), cmp_ce_stencil_ptr
    );
    return found ? *found : NULL;
}

static CE_ANG_STENCIL *build_one_ce_ang_stencil(
    int k, int kappa0, int kappa1,
    int max_rank, int allow_ex,
    int pws_nkl, int pws_qr, int pws_max_kl, int pws_kl_cb,
    const int32_t *pws_kl_i32
) {
    CE_ANG_STENCIL *st = (CE_ANG_STENCIL *)calloc(1, sizeof(CE_ANG_STENCIL));
    if (!st) return NULL;
    st->k = k;
    st->kappa0 = kappa0;
    st->kappa1 = kappa1;

    int ko2 = k / 2;
    int j0_b = 0, kl0_b2 = 0, j1_b = 0, kl1_b2 = 0;
    fac2_get_jl_from_kappa(kappa0, &j0_b, &kl0_b2);
    fac2_get_jl_from_kappa(kappa1, &j1_b, &kl1_b2);
    int type = (FAC2_ISEVEN((kl0_b2 / 2) + (kl1_b2 / 2) + ko2) && fac2_triangle(j0_b, j1_b, k)) ? ko2 : -1;
    int kl_max = (type > 0 && type <= FAC2_CBMULT) ? pws_kl_cb : pws_max_kl;
    int dir_b_ok = (fac2_triangle(j0_b, j1_b, k) && FAC2_ISEVEN((kl0_b2 + kl1_b2) / 2 + ko2)) ? 1 : 0;

    size_t km0_cap = 128, n_km0_raw = 0;
    size_t km1_cap = 256, n_km1_raw = 0;
    size_t dir_cap = 256, n_dir_raw = 0;
    size_t ex_cap  = 512, n_ex_raw  = 0;
    uint64_t *km0_raw = (uint64_t *)malloc(km0_cap * sizeof(uint64_t));
    uint64_t *km1_raw = (uint64_t *)malloc(km1_cap * sizeof(uint64_t));
    uint64_t *dir_raw = (uint64_t *)malloc(dir_cap * sizeof(uint64_t));
    uint64_t *ex_raw  = (uint64_t *)malloc(ex_cap  * sizeof(uint64_t));

    int nk_u = 0;
    for (int t = 0; t < pws_nkl; t++) {
        int kl0 = (int)pws_kl_i32[t];
        if (kl0 > kl_max) break;
        int kl0p = 2 * kl0;
        for (int j0 = fac2_iabs(kl0p - 1); j0 <= kl0p + 1; j0 += 2) {
            int kpp0 = fac2_get_kappa_from_jl(j0, kl0p);
            int km0 = kpp0;
            int js_pw0 = 0;
            if (kl0 >= pws_qr) { js_pw0 = j0; if (kpp0 > 0) km0 = -kpp0 - 1; }
            int km0_i = fac2_km_to_idx(km0);
            if (n_km0_raw >= km0_cap) {
                km0_cap *= 2;
                km0_raw = (uint64_t *)realloc(km0_raw, km0_cap * sizeof(uint64_t));
            }
            km0_raw[n_km0_raw++] = (uint64_t)(uint32_t)km0_i;

            int jc0 = 0, klc0 = 0;
            fac2_get_jl_from_kappa(km0, &jc0, &klc0);
            int js1_v = (js_pw0 > 0) ? js_pw0 : jc0;

            int j1min = fac2_iabs(j0 - k), j1max = j0 + k;
            for (int j1 = j1min; j1 <= j1max; j1 += 2) {
                for (int kl1p = j1 - 1; kl1p <= j1 + 1; kl1p += 2) {
                    int kl1 = kl1p / 2;
                    int kpp1 = fac2_get_kappa_from_jl(j1, kl1p);
                    int km1 = kpp1;
                    int js_pw1 = 0;
                    if (kl1 >= pws_qr) { js_pw1 = j1; if (kpp1 > 0) km1 = -kpp1 - 1; }
                    int km1_i = fac2_km_to_idx(km1);
                    if (n_km1_raw >= km1_cap) {
                        km1_cap *= 2;
                        km1_raw = (uint64_t *)realloc(km1_raw, km1_cap * sizeof(uint64_t));
                    }
                    km1_raw[n_km1_raw++] = (uint64_t)(uint32_t)km1_i;
                    nk_u++;

                    int jc1 = 0, klc1 = 0;
                    fac2_get_jl_from_kappa(km1, &jc1, &klc1);
                    int js3_v = (js_pw1 > 0) ? js_pw1 : jc1;

                    if (FAC2_ISODD((kl0_b2 + klc0 + kl1_b2 + klc1) / 2)) continue;
                    int mode_bit = (kl1 >= pws_qr && kl0 >= pws_qr) ? 1 : 0;

                    if (dir_b_ok && fac2_triangle(js1_v, js3_v, k) &&
                        FAC2_ISEVEN((klc0 + klc1) / 2 + ko2)) {
                        if (n_dir_raw >= dir_cap) {
                            dir_cap *= 2;
                            dir_raw = (uint64_t *)realloc(dir_raw, dir_cap * sizeof(uint64_t));
                        }
                        dir_raw[n_dir_raw++] = (((uint64_t)(uint32_t)km0_i) << 17)
                                             | (((uint64_t)(uint32_t)km1_i) << 1)
                                             | (uint64_t)(uint32_t)mode_bit;
                    }

                    if (allow_ex) {
                        int tmin = fac2_imax(fac2_iabs(j0_b - js3_v), fac2_iabs(js1_v - j1_b));
                        int tmax = fac2_imin(fac2_imin(j0_b + js3_v, js1_v + j1_b), max_rank);
                        if (FAC2_ISODD(tmin)) tmin++;
                        for (int tv = tmin; tv <= tmax; tv += 2) {
                            if (!FAC2_ISEVEN((kl0_b2 + klc1 + tv) / 2) ||
                                !FAC2_ISEVEN((klc0 + kl1_b2 + tv) / 2)) continue;
                            double w6 = fac2_w6j(j0_b, j1_b, k, js1_v, js3_v, tv, ln_factorial);
                            if (fabs(w6) <= FAC2_EPS30) continue;
                            int tk = tv / 2;
                            if (n_ex_raw >= ex_cap) {
                                ex_cap *= 2;
                                ex_raw = (uint64_t *)realloc(ex_raw, ex_cap * sizeof(uint64_t));
                            }
                            ex_raw[n_ex_raw++] = (((uint64_t)(uint32_t)km0_i) << 23)
                                               | (((uint64_t)(uint32_t)km1_i) << 7)
                                               | (((uint64_t)(uint32_t)tk) << 1)
                                               | (uint64_t)(uint32_t)mode_bit;
                        }
                    }
                }
            }
        }
    }

    st->nk_u = nk_u;
    size_t n_km0 = dedup_u64_inplace(km0_raw, n_km0_raw);
    size_t n_km1 = dedup_u64_inplace(km1_raw, n_km1_raw);
    size_t n_dir = dedup_u64_inplace(dir_raw, n_dir_raw);
    size_t n_ex  = dedup_u64_inplace(ex_raw,  n_ex_raw);

    st->n_km0 = (uint32_t)n_km0;
    st->n_km1 = (uint32_t)n_km1;
    st->n_dir_pw = (uint32_t)n_dir;
    st->n_ex_pw  = (uint32_t)n_ex;

    st->km0_list = (uint16_t *)malloc((n_km0 > 0 ? n_km0 : 1) * sizeof(uint16_t));
    st->km1_list = (uint16_t *)malloc((n_km1 > 0 ? n_km1 : 1) * sizeof(uint16_t));
    st->dir_pw   = (CE_DIR_PW *)malloc((n_dir > 0 ? n_dir : 1) * sizeof(CE_DIR_PW));
    st->ex_pw    = (CE_EX_PW *)malloc((n_ex  > 0 ? n_ex  : 1) * sizeof(CE_EX_PW));

    for (size_t i = 0; i < n_km0; i++) st->km0_list[i] = (uint16_t)km0_raw[i];
    for (size_t i = 0; i < n_km1; i++) st->km1_list[i] = (uint16_t)km1_raw[i];
    for (size_t i = 0; i < n_dir; i++) {
        uint64_t v = dir_raw[i];
        st->dir_pw[i].km0_i    = (uint16_t)(v >> 17);
        st->dir_pw[i].km1_i    = (uint16_t)((v >> 1) & 0xFFFFULL);
        st->dir_pw[i].mode_bit = (uint8_t)(v & 1ULL);
    }
    for (size_t i = 0; i < n_ex; i++) {
        uint64_t v = ex_raw[i];
        st->ex_pw[i].km0_i    = (uint16_t)(v >> 23);
        st->ex_pw[i].km1_i    = (uint16_t)((v >> 7) & 0xFFFFULL);
        st->ex_pw[i].tk       = (uint8_t)((v >> 1) & 0x3FULL);
        st->ex_pw[i].mode_bit = (uint8_t)(v & 1ULL);
    }

    free(km0_raw);
    free(km1_raw);
    free(dir_raw);
    free(ex_raw);
    return st;
}

static void ce_stencil_cache_ensure_params(
    int max_rank, int allow_ex,
    int pws_nkl, int pws_qr, int pws_max_kl, int pws_kl_cb,
    const int32_t *pws_kl_i32
) {
    if (g_ce_stencil_cache.valid &&
        g_ce_stencil_cache.max_rank == max_rank &&
        g_ce_stencil_cache.allow_ex == allow_ex &&
        g_ce_stencil_cache.pws_nkl == pws_nkl &&
        g_ce_stencil_cache.pws_qr == pws_qr &&
        g_ce_stencil_cache.pws_max_kl == pws_max_kl &&
        g_ce_stencil_cache.pws_kl_cb == pws_kl_cb &&
        g_ce_stencil_cache.pws_kl != NULL &&
        memcmp(g_ce_stencil_cache.pws_kl, pws_kl_i32, (size_t)pws_nkl * sizeof(int32_t)) == 0) {
        return;
    }
    ce_stencil_cache_clear();
    g_ce_stencil_cache.pws_kl = (int32_t *)malloc((size_t)(pws_nkl > 0 ? pws_nkl : 1) * sizeof(int32_t));
    if (g_ce_stencil_cache.pws_kl && pws_nkl > 0) {
        memcpy(g_ce_stencil_cache.pws_kl, pws_kl_i32, (size_t)pws_nkl * sizeof(int32_t));
    }
    g_ce_stencil_cache.max_rank   = max_rank;
    g_ce_stencil_cache.allow_ex   = allow_ex;
    g_ce_stencil_cache.pws_nkl    = pws_nkl;
    g_ce_stencil_cache.pws_qr     = pws_qr;
    g_ce_stencil_cache.pws_max_kl = pws_max_kl;
    g_ce_stencil_cache.pws_kl_cb  = pws_kl_cb;
    g_ce_stencil_cache.valid      = 1;
}

/*
 * OpenMP-parallel exact replica of coulomb.c:PrepCoulombBethe(1, n_te, n_eg, z_res, &0, te, eg, nkl, kl, 0).
 * Uses thread-local stack buffers and libfac's TLS-threadprivate cmultip_ across (ie1, ite) points,
 * and skips E2 (i1=2) or the entire table when no active transition tuple on the subband uses it.
 */
static void fac2_prep_coulomb_bethe(
    int n_te, int n_eg, double z_res,
    const double *tegrid, const double *egrid,
    int nkl, const double *kl,
    int need_cb1, int need_cb2,
    double *cb_table
) {
    if (!need_cb1 && !need_cb2) return;
    int one = 1;
    d1mach_(&one);
    double bms = MColl();
    if (bms <= 0.0) bms = 1.0;
    int max_i1 = need_cb2 ? FAC2_CBMULT : 1;
    int n_jobs = n_eg * n_te;
    int use_omp = (NProcMPI() > 1) ? 1 : 0;

#pragma omp parallel for schedule(dynamic, 1) if(use_omp)
    for (int job = 0; job < n_jobs; job++) {
        int ie1 = job / n_te;
        int ite = job % n_te;
        double ee1 = egrid[ie1] * bms;
        double ee0 = ee1 + tegrid[ite];
        if (ee0 <= 0.0) continue;
        double a = ee1 / ee0;
        if (a < 0.6 || a >= 1.0) continue;
        double b = -log(10.0) / log(a);
        int q0 = (int)(3.0 * b);
        int q1 = (int)(7.0 * b);
        if (q0 > CBLMIN) q0 = CBLMIN;
        if (q1 > CBLMAX) q1 = CBLMAX;
        if (q1 <= q0) continue;

        double k1s = 2.0 * ee1;
        double k1  = sqrt(k1s);
        double k0s = 2.0 * ee0;
        double k0  = sqrt(k0s);
        double r0  = (q0 > 1)
            ? (0.5 * (sqrt(z_res * z_res + 2.0 * q0 * (q0 + 1.0) * ee0) - z_res) / (2.0 * ee0))
            : (0.1 / z_res);

        double r1_buf[2 * (CBLMAX + 4)];
        double r2_buf[3 * (CBLMAX + 4)];
        double w[CBLMAX + 4], wt[CBLMAX + 4], ws[CBLMAX + 4];
        memset(r1_buf, 0, sizeof(r1_buf));
        memset(r2_buf, 0, sizeof(r2_buf));
        memset(w, 0, sizeof(w));
        memset(wt, 0, sizeof(wt));
        memset(ws, 0, sizeof(ws));

        for (int i = 0; i < max_i1; i++) {
            int i1 = i + 1;
            double *ri = (i == 0) ? r1_buf : r2_buf;
            double r0_arg = r0, r1_arg = -1.0, z_arg = z_res, k0_arg = k0, k1_arg = k1;
            int i1_arg = i1, q0_arg = q0, q1_arg = q1, cm_mode = 1, ierr = 0;
            cmultip_(
                &r0_arg, &r1_arg, &z_arg, &k0_arg, &k1_arg,
                &i1_arg, &q0_arg, &q1_arg, ri, &cm_mode, &ierr
            );
            int k;
            for (k = q0; k <= q1; k++) {
                int ik = k - q0;
                int ik2 = ik * (i + 2);
                wt[k] = PartialOmega(k, ri + ik2, i1);
                if (k > q0) {
                    w[k - 1] = wt[k] / wt[k - 1];
                    if (wt[k] / wt[q0] < EPS6) {
                        k++;
                        break;
                    }
                }
                if (i1 == 1) {
                    if (ri[ik2] < 0.0 || ri[ik2 + 1] < 0.0) break;
                }
            }
            if (i1 == 1) {
                q1 = k - 1;
                if (q1 <= q0) break;
                for (k = q0; k < q1; k++) {
                    int ik = k - q0;
                    int ik2 = ik * 2;
                    double w3 = ri[ik2 + 2] / ri[ik2];
                    double w2 = ri[ik2 + 1] / ri[ik2];
                    w3 *= w3;
                    w2 *= w2;
                    double aa = (z_res * z_res + (k + 1.0) * (k + 1.0) * k0s) * (w3 - w2);
                    double bb = (k + (k + 1.0) * w2) * ((k + 1.0) * 2.0 * tegrid[ite]);
                    ws[k] = aa / bb;
                    if (ws[k] <= 0.0) break;
                }
                if (k < q1) break;
                if (need_cb1) {
                    double *tcb = cb_table
                        + (((size_t)ite * (size_t)n_eg + (size_t)ie1) * FAC2_CBMULT + 0) * (size_t)nkl;
                    for (int m = 0; m < nkl; m++) {
                        int km_l = (int)kl[m];
                        if (km_l >= q1) tcb[m] = ws[q1 - 1];
                        else if (km_l < q0) tcb[m] = ws[q0];
                        else tcb[m] = ws[km_l];
                    }
                }
                k = q1;
            }
            for (; k <= CBLMAX; k++) {
                if (k >= 2) w[k - 1] = w[k - 2];
            }
            if (k >= 2) w[k - 1] = w[k - 2];
            for (k = 0; k < q0; k++) {
                w[k] = w[q0];
            }
            if (i1 > 1) {
                double *tcb = cb_table
                    + (((size_t)ite * (size_t)n_eg + (size_t)ie1) * FAC2_CBMULT + (size_t)(i1 - 1)) * (size_t)nkl;
                CoulombBetheTail(CBLMAX + 1, w, nkl, (double *)kl, tcb);
            }
        }
    }
}

/*
 * prep_ce_subband_gpu_inputs(compact_tasks, emin_ha, emax_ha, ei_ha, k_pairs, nele,
 *                            solve_lsode_continua, bb_luk_m1_bytes, bb_luk_mm1_bytes,
 *                            n_bounds, max_kk)
 *   -> dict with all compact CPU-prepared tables for GPU CE radial execution, OR {"fallback": True}.
 */
static PyObject *py_prep_ce_subband_gpu_inputs(PyObject *self, PyObject *args) {
    sync_fac_omp_threads();
    PyObject *pairs_seq = NULL;
    double emin_ha = 0.0, emax_ha = 0.0, ei_ha = 0.0;
    int k_pairs = 0, nele = 0, solve_lsode = 0, n_bounds = 0, max_kk = 0;
    Py_buffer b_luk_m1, b_luk_mm1, b_bb_kk;
    memset(&b_bb_kk, 0, sizeof(b_bb_kk));
    int has_bb_kk = 0;
    if (!PyArg_ParseTuple(
            args, "Odddiiiy*y*ii|y*",
            &pairs_seq, &emin_ha, &emax_ha, &ei_ha, &k_pairs, &nele,
            &solve_lsode, &b_luk_m1, &b_luk_mm1, &n_bounds, &max_kk, &b_bb_kk
        )) {
        return NULL;
    }
    if (b_bb_kk.buf != NULL) has_bb_kk = 1;

    int max_rank = GetMaxRank();
    double mc = MColl();
    double zc = ZColl();
    if (GetMaxKMBPT() != 0 || GetNumBounds() != n_bounds || n_bounds <= 0 || n_bounds >= 1024 ||
        max_rank / 2 >= 64 || (fabs(mc) > 1e-12 && fabs(mc - 1.0) >= 1e-3) ||
        (zc != 0.0 && zc != 1.0)) {
        PyBuffer_Release(&b_luk_m1);
        PyBuffer_Release(&b_luk_mm1);
        if (has_bb_kk) PyBuffer_Release(&b_bb_kk);
        return Py_BuildValue("{s:O}", "fallback", Py_True);
    }

    const int32_t *bb_luk_m1  = (const int32_t *)b_luk_m1.buf;
    const int32_t *bb_luk_mm1 = (const int32_t *)b_luk_mm1.buf;
    const int32_t *bb_kk_arr  = has_bb_kk ? (const int32_t *)b_bb_kk.buf : NULL;
    size_t n_bb_slots         = has_bb_kk ? ((size_t)b_bb_kk.len / sizeof(int32_t)) : 0;

    /* Clear any stale bound-bound type=-1 yk_array left over from Structure so native referee is clean */
    FreeYkArray();

    /* Capture user-configured CE grids from session init before PrepCEUTA resets static arrays */
    int te_set0 = 0, e_set0 = 0, usr_set0 = 0;
    int n_te0 = 0, n_eg0 = 0, n_usr0 = 0;
    double saved_te[MAXNTE], saved_eg[MAXNE + 2], saved_usr[MAXNUSR];
    load_ce_user_grids(
        nele, &te_set0, &e_set0, &usr_set0,
        &n_te0, &n_eg0, &n_usr0,
        saved_te, saved_eg, saved_usr
    );
    if (usr_set0 && !e_set0) {
        /* User explicitly requested distinct usr_egrid from default egrid: route to C fallback */
        PyBuffer_Release(&b_luk_m1);
        PyBuffer_Release(&b_luk_mm1);
        if (has_bb_kk) PyBuffer_Release(&b_bb_kk);
        return Py_BuildValue("{s:O}", "fallback", Py_True);
    }

    /* Exact SaveExcitation0 sub-band grid setup */
    PrepCEUTA(1, 0, 1, 0, 0, 0);
    if (te_set0) {
        SetCETEGridDetail(n_te0, saved_te);
    } else {
        double ratio = emax_ha / emin_ha;
        if (ratio < 1.001) {
            SetCETEGrid(1, 0.5 * (emax_ha + emin_ha), emax_ha);
        } else if (ratio < 1.5) {
            SetCETEGrid(2, emin_ha, emax_ha);
        } else if (ratio < 5.0) {
            SetCETEGrid((k_pairs == 2) ? 2 : 3, emin_ha, emax_ha);
        } else {
            SetCETEGrid((k_pairs == 2) ? 2 : 4, emin_ha, emax_ha);
        }
    }

    double e_mid = 0.5 * (emin_ha + emax_ha);
    double te0 = emax_ha;
    double emin_eg = 0.05 * e_mid;
    double emax_eg = (te0 > ei_ha) ? (8.0 * te0) : (8.0 * te0 * 3.0);
    if (e_set0) {
        SetCEEGridDetail(n_eg0, saved_eg);
    } else {
        SetCEEGrid(n_eg0 > 0 ? n_eg0 : 6, emin_eg, emax_eg, e_mid);
    }

    CE_HEADER hdr;
    memset(&hdr, 0, sizeof(hdr));
    PrepCEHeader(&hdr, nele, 0);
    if (usr_set0) {
        SetUsrCEEGridDetail(n_usr0, saved_usr);
    } else {
        SetUsrCEEGridDetail(hdr.n_egrid, hdr.egrid);
    }
    PrepCEHeader(&hdr, nele, 0);

    if (hdr.qk_mode != 0 || hdr.n_tegrid <= 0 || hdr.n_tegrid > FAC2_MAXNTE ||
        hdr.n_egrid <= 0 || hdr.n_egrid > FAC2_MAXNE) {
        PyBuffer_Release(&b_luk_m1);
        PyBuffer_Release(&b_luk_mm1);
        if (has_bb_kk) PyBuffer_Release(&b_bb_kk);
        return Py_BuildValue("{s:O}", "fallback", Py_True);
    }

    int n_te = hdr.n_tegrid;
    int n_eg = hdr.n_egrid;
    int n_eg1 = n_eg + 1;
    int n_usr = hdr.n_usr;

    double eborn_val = ((te0 > ei_ha) ? te0 : ei_ha) * EBORN;
    if (eborn_val < 2.0 * hdr.egrid[n_eg - 1]) {
        eborn_val = 2.0 * hdr.egrid[n_eg - 1];
    }
    hdr.egrid[n_eg] = eborn_val;

    CEPW_SCRATCH *pws = GetCEPWScratch();
    if (pws->nkl == 0) SetCEPWGrid(0, NULL, NULL);
    if (pws->nkl <= 0 || pws->nkl > FAC2_MAXNKL) {
        PyBuffer_Release(&b_luk_m1);
        PyBuffer_Release(&b_luk_mm1);
        if (has_bb_kk) PyBuffer_Release(&b_bb_kk);
        return Py_BuildValue("{s:O}", "fallback", Py_True);
    }

    double z_res = GetResidualZ();
    double bte = 0.0;
    int bf_bnk = BornFormFactorTE(&bte);
    double bms = BornMass();
    int bf_nk = 0;
    double bf_te = 0.0;
    const double *bf_k_ptr = NULL, *bf_lk_ptr = NULL, *bf_fk_ptr = NULL;
    if (bf_bnk >= 0) {
        FORM_FACTOR *bf = BornFormFactor();
        if (bf) {
            bf_nk = bf->nk;
            bf_te = bf->te;
            bf_k_ptr = bf->k;
            bf_lk_ptr = bf->logk;
            bf_fk_ptr = bf->fk;
        }
    }

    size_t cb_len = (size_t)n_te * (size_t)n_eg * (size_t)FAC2_CBMULT * (size_t)pws->nkl;
    double *cb_table = (double *)calloc(cb_len > 0 ? cb_len : 1, sizeof(double));
    int32_t *pws_kl_i32 = (int32_t *)malloc((size_t)pws->nkl * sizeof(int32_t));
    if (!cb_table || !pws_kl_i32) {
        free(cb_table); free(pws_kl_i32);
        PyBuffer_Release(&b_luk_m1); PyBuffer_Release(&b_luk_mm1);
        if (has_bb_kk) PyBuffer_Release(&b_bb_kk);
        return PyErr_NoMemory();
    }
    for (int t = 0; t < pws->nkl; t++) pws_kl_i32[t] = (int32_t)(int)pws->kl[t];

    int nhams = 0;
    SHAMILTON *hams = GetSHamilton(&nhams);
    FB_COMPACT_TASK *tasks = NULL;
    int ntasks = 0;
    if (parse_fb_compact_tasks(pairs_seq, nhams, hams, &tasks, &ntasks) < 0) {
        free(cb_table); free(pws_kl_i32);
        PyBuffer_Release(&b_luk_m1); PyBuffer_Release(&b_luk_mm1);
        if (has_bb_kk) PyBuffer_Release(&b_bb_kk);
        return NULL;
    }

    /* OMP Phase A: unique (ih_lo, ih_hi) AngularZMixStates across CPU cores */
    CE_IH_PAIR *ih_keys = (CE_IH_PAIR *)malloc((size_t)(ntasks > 0 ? ntasks : 1) * sizeof(CE_IH_PAIR));
    if (!ih_keys) {
        free(cb_table); free(pws_kl_i32); free_fb_compact_tasks(tasks, ntasks);
        PyBuffer_Release(&b_luk_m1); PyBuffer_Release(&b_luk_mm1);
        if (has_bb_kk) PyBuffer_Release(&b_bb_kk);
        return PyErr_NoMemory();
    }
    for (int t = 0; t < ntasks; t++) {
        int a = tasks[t].ih_f, b = tasks[t].ih_b;
        ih_keys[t].ih_lo = (a <= b) ? a : b;
        ih_keys[t].ih_hi = (a <= b) ? b : a;
    }
    size_t n_ih_uniq = 0;
    if (ntasks > 0) {
        qsort(ih_keys, (size_t)ntasks, sizeof(CE_IH_PAIR), cmp_ce_ih_pair);
        n_ih_uniq = 1;
        for (int i = 1; i < ntasks; i++) {
            if (cmp_ce_ih_pair(&ih_keys[i], &ih_keys[n_ih_uniq - 1]) != 0) ih_keys[n_ih_uniq++] = ih_keys[i];
        }
    }
    ANGZ_DATUM **uniq_ads = (ANGZ_DATUM **)calloc(n_ih_uniq > 0 ? n_ih_uniq : 1, sizeof(ANGZ_DATUM *));
    int *uniq_ns = (int *)calloc(n_ih_uniq > 0 ? n_ih_uniq : 1, sizeof(int));
#pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < n_ih_uniq; i++) {
        ANGZ_DATUM *ad = NULL;
        uniq_ns[i] = AngularZMixStates(&ad, ih_keys[i].ih_lo, ih_keys[i].ih_hi);
        uniq_ads[i] = ad;
    }

    ANGZ_DATUM **task_ads = (ANGZ_DATUM **)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(ANGZ_DATUM *));
    int *task_ns = (int *)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(int));
    CE_TASK_TUP **task_tups = (CE_TASK_TUP **)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(CE_TASK_TUP *));
    int *task_ntup = (int *)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(int));
    size_t tup3_cap = 256, n_tup3_all = 0;
    CE_TUP3 *tup3_all = (CE_TUP3 *)malloc(tup3_cap * sizeof(CE_TUP3));
    size_t qk_cap = 512, n_qk_all = 0;
    CE_QK_KEY *qk_all = (CE_QK_KEY *)malloc(qk_cap * sizeof(CE_QK_KEY));

#pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < ntasks; t++) {
        int ih1 = tasks[t].ih_f, ih2 = tasks[t].ih_b;
        int swapped = (ih1 > ih2) ? 1 : 0;
        CE_IH_PAIR key = { swapped ? ih2 : ih1, swapped ? ih1 : ih2 };
        CE_IH_PAIR *found_ih = (CE_IH_PAIR *)bsearch(&key, ih_keys, n_ih_uniq, sizeof(CE_IH_PAIR), cmp_ce_ih_pair);
        if (!found_ih) continue;
        size_t slot = (size_t)(found_ih - ih_keys);
        ANGZ_DATUM *ad = uniq_ads[slot];
        int ns = uniq_ns[slot];
        task_ads[t] = ad;
        task_ns[t] = ns;
        if (ns <= 0 || !ad || !ad->angz) continue;

        int nf1 = tasks[t].nf, nf2 = tasks[t].nb;
        const int32_t *r1 = tasks[t].f_rows, *r2 = tasks[t].b_rows;
        int stride_hi = hams[key.ih_hi].nbasis;
        int t_cap = 32, n_tup = 0;
        size_t raw_hits = 0;
        CE_TASK_TUP *tups = (CE_TASK_TUP *)malloc((size_t)t_cap * sizeof(CE_TASK_TUP));

        /* O(1) open-addressing hash set for (k, k0, k1), stack-allocated up to 128 tuples */
        uint32_t h_stack[256];
        memset(h_stack, 0xFF, sizeof(h_stack));
        uint32_t *h_tab = h_stack;
        uint32_t h_cap = 256;

        int n_outer = swapped ? nf2 : nf1, n_inner = swapped ? nf1 : nf2;
        const int32_t *r_outer = swapped ? r2 : r1, *r_inner = swapped ? r1 : r2;
        for (int io = 0; io < n_outer; io++) {
            int b_lo = r_outer[io];
            size_t row_off = (size_t)b_lo * (size_t)stride_hi;
            for (int ii = 0; ii < n_inner; ii++) {
                int b_hi = r_inner[ii];
                ANGZ_ARY *ary = ad->angz[row_off + (size_t)b_hi];
                if (!ary || ary->nz <= 0 || !ary->az) continue;
                ANGULAR_ZMIX *ang_sub = (ANGULAR_ZMIX *)ary->az;
                for (int m = 0; m < ary->nz; m++) {
                    raw_hits++;
                    int k = ang_sub[m].k, ok0 = ang_sub[m].k0, ok1 = ang_sub[m].k1;
                    int k0 = swapped ? ok1 : ok0, k1 = swapped ? ok0 : ok1;
                    uint32_t tkey = (((uint32_t)k) << 20) | (((uint32_t)k0) << 10) | (uint32_t)k1;
                    uint32_t mask = h_cap - 1U;
                    uint32_t hi = u32_mix(tkey) & mask;
                    int seen = 0;
                    while (1) {
                        uint32_t cur = h_tab[hi];
                        if (cur == tkey) { seen = 1; break; }
                        if (cur == UINT32_MAX) { h_tab[hi] = tkey; break; }
                        hi = (hi + 1U) & mask;
                    }
                    if (!seen) {
                        if (n_tup >= t_cap) {
                            t_cap *= 2;
                            tups = (CE_TASK_TUP *)realloc(tups, (size_t)t_cap * sizeof(CE_TASK_TUP));
                        }
                        tups[n_tup].k = k; tups[n_tup].orig_k0 = ok0; tups[n_tup].orig_k1 = ok1;
                        tups[n_tup].k0 = k0; tups[n_tup].k1 = k1;
                        n_tup++;
                        if ((uint32_t)(n_tup + 1) * 2U >= h_cap) {
                            uint32_t new_cap = h_cap << 1;
                            uint32_t *new_tab = (uint32_t *)malloc((size_t)new_cap * sizeof(uint32_t));
                            memset(new_tab, 0xFF, (size_t)new_cap * sizeof(uint32_t));
                            uint32_t nmask = new_cap - 1U;
                            for (uint32_t oi = 0; oi < h_cap; oi++) {
                                uint32_t ok = h_tab[oi];
                                if (ok == UINT32_MAX) continue;
                                uint32_t ni = u32_mix(ok) & nmask;
                                while (new_tab[ni] != UINT32_MAX) ni = (ni + 1U) & nmask;
                                new_tab[ni] = ok;
                            }
                            if (h_tab != h_stack) free(h_tab);
                            h_tab = new_tab;
                            h_cap = new_cap;
                        }
                    }
                }
            }
        }
        if (h_tab != h_stack) free(h_tab);
        if (n_tup == 0) { free(tups); continue; }
        if (raw_hits > 2) qsort(tups, (size_t)n_tup, sizeof(CE_TASK_TUP), cmp_ce_task_tup_orig);
        task_tups[t] = tups;
        task_ntup[t] = n_tup;
    }

    for (int t = 0; t < ntasks; t++) {
        int n_tup = task_ntup[t];
        CE_TASK_TUP *tups = task_tups[t];
        if (n_tup <= 0 || !tups) continue;
        for (int p = 0; p < n_tup; p++) {
            if (n_tup3_all >= tup3_cap) { tup3_cap *= 2; tup3_all = (CE_TUP3 *)realloc(tup3_all, tup3_cap * sizeof(CE_TUP3)); }
            tup3_all[n_tup3_all].k = tups[p].k; tup3_all[n_tup3_all].k0 = tups[p].k0; tup3_all[n_tup3_all].k1 = tups[p].k1;
            n_tup3_all++;
            for (int q = p; q < n_tup; q++) {
                if (tups[p].k != tups[q].k) continue;
                if (n_qk_all >= qk_cap) { qk_cap *= 2; qk_all = (CE_QK_KEY *)realloc(qk_all, qk_cap * sizeof(CE_QK_KEY)); }
                qk_all[n_qk_all].k = tups[p].k;
                qk_all[n_qk_all].k0_p = tups[p].k0; qk_all[n_qk_all].k1_p = tups[p].k1;
                qk_all[n_qk_all].k0_q = tups[q].k0; qk_all[n_qk_all].k1_q = tups[q].k1;
                n_qk_all++;
            }
        }
    }
    free(ih_keys); free(uniq_ads); free(uniq_ns);

    size_t n_tup3 = 0;
    if (n_tup3_all > 0) {
        qsort(tup3_all, n_tup3_all, sizeof(CE_TUP3), cmp_ce_tup3);
        n_tup3 = 1;
        for (size_t i = 1; i < n_tup3_all; i++) {
            if (cmp_ce_tup3(&tup3_all[i], &tup3_all[n_tup3 - 1]) != 0) tup3_all[n_tup3++] = tup3_all[i];
        }
    }
    size_t n_qk5 = 0;
    if (n_qk_all > 0) {
        qsort(qk_all, n_qk_all, sizeof(CE_QK_KEY), cmp_ce_qk_key);
        n_qk5 = 1;
        for (size_t i = 1; i < n_qk_all; i++) {
            if (cmp_ce_qk_key(&qk_all[i], &qk_all[n_qk5 - 1]) != 0) qk_all[n_qk5++] = qk_all[i];
        }
    }

    /* Compute & pack GeneralizedMoments for valid tup3 */
    size_t t3_alloc = (n_tup3 > 0 ? n_tup3 : 1);
    int32_t *tup3_k       = (int32_t *)malloc(t3_alloc * sizeof(int32_t));
    int32_t *tup3_k0      = (int32_t *)malloc(t3_alloc * sizeof(int32_t));
    int32_t *tup3_k1      = (int32_t *)malloc(t3_alloc * sizeof(int32_t));
    int32_t *tup3_bbs_m1  = (int32_t *)malloc(t3_alloc * sizeof(int32_t));
    int32_t *tup3_bbs_mm1 = (int32_t *)malloc(t3_alloc * sizeof(int32_t));
    int32_t *tup3_gos_sl  = (int32_t *)malloc(t3_alloc * sizeof(int32_t));
    double **gos_ptrs     = (double **)calloc(t3_alloc, sizeof(double *));

#pragma omp parallel for schedule(dynamic)
    for (size_t u = 0; u < n_tup3; u++) {
        int k = tup3_all[u].k, k0 = tup3_all[u].k0, k1 = tup3_all[u].k1;
        int j0 = 0, m0 = 0, j1 = 0, m1 = 0;
        GetJLFromKappa(GetOrbital(k0)->kappa, &j0, &m0);
        GetJLFromKappa(GetOrbital(k1)->kappa, &j1, &m1);
        if (Triangle(j0, k, j1) && !IsOdd((m0 + m1 + k) / 2)) {
            gos_ptrs[u] = GeneralizedMoments(k0, k1, k / 2);
        }
    }

    size_t n_gos = 0;
    int max_k_tup = 0;
    int need_cb1 = 0, need_cb2 = 0;
    for (size_t u = 0; u < n_tup3; u++) {
        int k = tup3_all[u].k, k0 = tup3_all[u].k0, k1 = tup3_all[u].k1, kk = k / 2;
        if (k > max_k_tup) max_k_tup = k;
        tup3_k[u] = (int32_t)k;
        tup3_k0[u] = (int32_t)k0;
        tup3_k1[u] = (int32_t)k1;
        if (kk < max_kk && k0 >= 0 && k0 < n_bounds && k1 >= 0 && k1 < n_bounds) {
            size_t idx_bb = ((size_t)k0 * (size_t)n_bounds + (size_t)k1) * (size_t)max_kk + (size_t)kk;
            tup3_bbs_m1[u] = bb_luk_m1[idx_bb];
            tup3_bbs_mm1[u] = bb_luk_mm1[idx_bb];
        } else {
            tup3_bbs_m1[u] = -1;
            tup3_bbs_mm1[u] = -1;
        }
        if (gos_ptrs[u]) {
            tup3_gos_sl[u] = (int32_t)n_gos++;
            if (kk == 1) need_cb1 = 1;
            else if (kk >= 2) need_cb2 = 1;
        } else {
            tup3_gos_sl[u] = -1;
        }
    }

    /* OpenMP Coulomb-Bethe table computation across (ie1, ite) points */
    fac2_prep_coulomb_bethe(
        n_te, n_eg, z_res, hdr.tegrid, hdr.egrid,
        pws->nkl, pws->kl, need_cb1, need_cb2, cb_table
    );
    if (solve_lsode) {
        /* Populate libfac's internal _cb global as well so Tier-1 native eval_fac_ce_pairs referee hooks work */
        double e_zero = 0.0;
        PrepCoulombBethe(1, n_te, n_eg, z_res, &e_zero, hdr.tegrid, hdr.egrid, pws->nkl, pws->kl, 0);
    }

    double *gos_g = (double *)calloc((n_gos > 0 ? n_gos : 1) * FAC2_NGOSK, sizeof(double));
    double *gos_x = (double *)calloc((n_gos > 0 ? n_gos : 1) * FAC2_NGOSK, sizeof(double));
    for (size_t u = 0; u < n_tup3; u++) {
        int gs = (int)tup3_gos_sl[u];
        if (gs >= 0 && gos_ptrs[u]) {
            memcpy(gos_g + (size_t)gs * FAC2_NGOSK, gos_ptrs[u], FAC2_NGOSK * sizeof(double));
            memcpy(gos_x + (size_t)gs * FAC2_NGOSK, gos_ptrs[u] + FAC2_NGOSK, FAC2_NGOSK * sizeof(double));
        }
    }
    free(gos_ptrs);

    int kl_max_all = (pws->kl_cb > pws->max_kl) ? pws->kl_cb : pws->max_kl;
    int max_abs_km = kl_max_all + max_k_tup / 2 + 4;
    int km_stride = 2 * max_abs_km + 2;
    if (km_stride >= 65536) {
        free(gos_g); free(gos_x);
        free(tup3_k); free(tup3_k0); free(tup3_k1); free(tup3_bbs_m1); free(tup3_bbs_mm1); free(tup3_gos_sl);
        free(tup3_all); free(qk_all);
        for (int t = 0; t < ntasks; t++) free(task_tups[t]);
        free(task_ads); free(task_ns); free(task_tups); free(task_ntup);
        free(cb_table); free(pws_kl_i32); free_fb_compact_tasks(tasks, ntasks);
        PyBuffer_Release(&b_luk_m1); PyBuffer_Release(&b_luk_mm1);
        if (has_bb_kk) PyBuffer_Release(&b_bb_kk);
        return Py_BuildValue("{s:O}", "fallback", Py_True);
    }

    /* Populate & query session-level CE angular stencil cache keyed by (k, kappa0, kappa1) */
    int orb_pwa = OrbPWA();
    int allow_ex = (orb_pwa > 1) ? 0 : 1;
    ce_stencil_cache_ensure_params(
        max_rank, allow_ex, pws->nkl, pws->qr, pws->max_kl, pws->kl_cb, pws_kl_i32
    );

    CE_KKAP_KEY *miss_keys = (CE_KKAP_KEY *)malloc(t3_alloc * sizeof(CE_KKAP_KEY));
    size_t n_miss = 0;
    for (size_t u = 0; u < n_tup3; u++) {
        int k = (int)tup3_k[u];
        int kap0 = GetOrbital((int)tup3_k0[u])->kappa;
        int kap1 = GetOrbital((int)tup3_k1[u])->kappa;
        if (!ce_stencil_cache_find(k, kap0, kap1)) {
            miss_keys[n_miss].k = k;
            miss_keys[n_miss].kappa0 = kap0;
            miss_keys[n_miss].kappa1 = kap1;
            n_miss++;
        }
    }
    if (n_miss > 0) {
        qsort(miss_keys, n_miss, sizeof(CE_KKAP_KEY), cmp_ce_kkap_key);
        size_t u_miss = 1;
        for (size_t i = 1; i < n_miss; i++) {
            if (cmp_ce_kkap_key(&miss_keys[i], &miss_keys[u_miss - 1]) != 0) {
                miss_keys[u_miss++] = miss_keys[i];
            }
        }
        CE_ANG_STENCIL **new_sts = (CE_ANG_STENCIL **)calloc(u_miss, sizeof(CE_ANG_STENCIL *));
#pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < u_miss; i++) {
            new_sts[i] = build_one_ce_ang_stencil(
                miss_keys[i].k, miss_keys[i].kappa0, miss_keys[i].kappa1,
                max_rank, allow_ex, pws->nkl, pws->qr, pws->max_kl, pws->kl_cb, pws_kl_i32
            );
        }
        size_t need_cap = g_ce_stencil_cache.count + u_miss;
        if (need_cap > g_ce_stencil_cache.cap) {
            size_t ncap = (g_ce_stencil_cache.cap > 0) ? g_ce_stencil_cache.cap : 64;
            while (ncap < need_cap) ncap *= 2;
            g_ce_stencil_cache.items = (CE_ANG_STENCIL **)realloc(
                g_ce_stencil_cache.items, ncap * sizeof(CE_ANG_STENCIL *)
            );
            g_ce_stencil_cache.cap = ncap;
        }
        for (size_t i = 0; i < u_miss; i++) {
            if (new_sts[i]) g_ce_stencil_cache.items[g_ce_stencil_cache.count++] = new_sts[i];
        }
        qsort(
            g_ce_stencil_cache.items, g_ce_stencil_cache.count,
            sizeof(CE_ANG_STENCIL *), cmp_ce_stencil_ptr
        );
        free(new_sts);
    }
    free(miss_keys);

    const CE_ANG_STENCIL **tup3_stencils = (const CE_ANG_STENCIL **)malloc(t3_alloc * sizeof(CE_ANG_STENCIL *));
    for (size_t u = 0; u < n_tup3; u++) {
        tup3_stencils[u] = ce_stencil_cache_find(
            (int)tup3_k[u],
            GetOrbital((int)tup3_k0[u])->kappa,
            GetOrbital((int)tup3_k1[u])->kappa
        );
    }

    /* Enumerate unique continuum orbitals (km, energy) & build c_id_map[n_eslots, km_stride] */
    int n_eslots = n_eg * (1 + n_te);
    double e_slot_val[FAC2_MAXNE * (1 + FAC2_MAXNTE)];
    for (int ie = 0; ie < n_eg; ie++) {
        e_slot_val[ie] = hdr.egrid[ie];
        for (int ite = 0; ite < n_te; ite++) {
            e_slot_val[n_eg + ie * n_te + ite] = hdr.egrid[ie] + hdr.tegrid[ite];
        }
    }
    /* Deduplicate energies within FAC's EneTol */
    int e_slot_canon[FAC2_MAXNE * (1 + FAC2_MAXNTE)];
    for (int s = 0; s < n_eslots; s++) {
        e_slot_canon[s] = s;
        for (int s0 = 0; s0 < s; s0++) {
            if (fabs(e_slot_val[s] - e_slot_val[s0]) <= EneTol(e_slot_val[s0])) {
                e_slot_canon[s] = e_slot_canon[s0];
                break;
            }
        }
    }

    int32_t *c_id_map = (int32_t *)malloc((size_t)n_eslots * (size_t)km_stride * sizeof(int32_t));
    for (size_t i = 0; i < (size_t)n_eslots * (size_t)km_stride; i++) c_id_map[i] = -1;

    /* Pass 1: union touched km0_i / km1_i from cached stencils, then mark c_id_map once */
    int max_nkappa_stride = 1;
    uint8_t *touch_km0 = (uint8_t *)calloc((size_t)km_stride, sizeof(uint8_t));
    uint8_t *touch_km1 = (uint8_t *)calloc((size_t)km_stride, sizeof(uint8_t));
    for (size_t u = 0; u < n_tup3; u++) {
        const CE_ANG_STENCIL *st = tup3_stencils[u];
        if (!st) continue;
        if (st->nk_u + 1 > max_nkappa_stride) max_nkappa_stride = st->nk_u + 1;
        for (uint32_t i = 0; i < st->n_km0; i++) touch_km0[st->km0_list[i]] = 1;
        for (uint32_t i = 0; i < st->n_km1; i++) touch_km1[st->km1_list[i]] = 1;
    }
    for (int ki = 0; ki < km_stride; ki++) {
        if (touch_km0[ki]) {
            for (int ie = 0; ie < n_eg; ie++) {
                for (int ite = 0; ite < n_te; ite++) {
                    int es0 = e_slot_canon[n_eg + ie * n_te + ite];
                    c_id_map[es0 * km_stride + ki] = 1;
                }
            }
        }
        if (touch_km1[ki]) {
            for (int ie = 0; ie < n_eg; ie++) {
                int es1 = e_slot_canon[ie];
                c_id_map[es1 * km_stride + ki] = 1;
            }
        }
    }
    free(touch_km0);
    free(touch_km1);

    /* Assign dense kf_id 0..n_c-1 */
    size_t c_cap = 256, n_c = 0;
    int32_t *c_kappa = (int32_t *)malloc(c_cap * sizeof(int32_t));
    double  *c_ene   = (double *)malloc(c_cap * sizeof(double));
    for (int s = 0; s < n_eslots; s++) {
        if (e_slot_canon[s] != s) continue;
        for (int ki = 0; ki < km_stride; ki++) {
            if (c_id_map[s * km_stride + ki] < 0) continue;
            int km = ((ki & 1) == 0) ? (-(ki / 2) - 1) : ((ki + 1) / 2);
            if (n_c >= c_cap) {
                c_cap *= 2;
                c_kappa = (int32_t *)realloc(c_kappa, c_cap * sizeof(int32_t));
                c_ene   = (double *)realloc(c_ene, c_cap * sizeof(double));
            }
            c_id_map[s * km_stride + ki] = (int32_t)n_c;
            c_kappa[n_c] = (int32_t)km;
            c_ene[n_c] = e_slot_val[s];
            n_c++;
        }
    }
    /* Mirror canonical e_slot rows into duplicate e_slot rows */
    for (int s = 0; s < n_eslots; s++) {
        if (e_slot_canon[s] == s) continue;
        memcpy(c_id_map + (size_t)s * (size_t)km_stride,
               c_id_map + (size_t)e_slot_canon[s] * (size_t)km_stride,
               (size_t)km_stride * sizeof(int32_t));
    }

    /* Check key-packing limits */
    if (n_c >= 131072) {
        free(tup3_stencils);
        free(c_id_map); free(c_kappa); free(c_ene);
        free(gos_g); free(gos_x);
        free(tup3_k); free(tup3_k0); free(tup3_k1); free(tup3_bbs_m1); free(tup3_bbs_mm1); free(tup3_gos_sl);
        free(tup3_all); free(qk_all);
        for (int t = 0; t < ntasks; t++) free(task_tups[t]);
        free(task_ads); free(task_ns); free(task_tups); free(task_ntup);
        free(cb_table); free(pws_kl_i32); free_fb_compact_tasks(tasks, ntasks);
        PyBuffer_Release(&b_luk_m1); PyBuffer_Release(&b_luk_mm1);
        if (has_bb_kk) PyBuffer_Release(&b_bb_kk);
        return Py_BuildValue("{s:O}", "fallback", Py_True);
    }

    /* Optional Tier-1 referee: export FAC's exact LSODE continuum orbitals */
    int maxrp = RadialPotential()->maxrp;
    double  *ls_large = NULL, *ls_small = NULL, *ls_qr = NULL;
    int32_t *ls_ilast = NULL, *ls_kv = NULL;
    if (solve_lsode && n_c > 0) {
        ls_large = (double *)calloc(n_c * (size_t)maxrp, sizeof(double));
        ls_small = (double *)calloc(n_c * (size_t)maxrp, sizeof(double));
        ls_qr    = (double *)calloc(n_c, sizeof(double));
        ls_ilast = (int32_t *)calloc(n_c, sizeof(int32_t));
        ls_kv    = (int32_t *)calloc(n_c, sizeof(int32_t));
#pragma omp parallel for schedule(dynamic)
        for (size_t c = 0; c < n_c; c++) {
            OrbitalIndex(0, (int)c_kappa[c], c_ene[c]);
        }
        for (size_t c = 0; c < n_c; c++) {
            int oi = OrbitalIndex(0, (int)c_kappa[c], c_ene[c]);
            ORBITAL *orb = GetOrbitalSolved(oi);
            if (orb && orb->wfun) {
                memcpy(ls_large + c * (size_t)maxrp, orb->wfun, (size_t)maxrp * sizeof(double));
                memcpy(ls_small + c * (size_t)maxrp, orb->wfun + maxrp, (size_t)maxrp * sizeof(double));
                ls_ilast[c] = (int32_t)orb->ilast;
                ls_kv[c] = (int32_t)orb->kv;
                ls_qr[c] = orb->qr_norm;
            }
        }
    }

    /* Pass 2: Angular-first deduplication from cached stencils, followed by (ie, ite) expansion */
    U64HashSet ang_d_set, ang_dt_set, ang_e_set;
    u64set_init(&ang_d_set, 8192);
    u64set_init(&ang_dt_set, bb_kk_arr ? 2048 : 16);
    u64set_init(&ang_e_set, allow_ex ? 16384 : 16);

    for (size_t u = 0; u < n_tup3; u++) {
        const CE_ANG_STENCIL *st = tup3_stencils[u];
        if (!st) continue;
        int bbs_m1 = (int)tup3_bbs_m1[u], bbs_mm1 = (int)tup3_bbs_mm1[u];
        for (uint32_t i = 0; i < st->n_dir_pw; i++) {
            int mbit = (int)st->dir_pw[i].mode_bit;
            int bbs = mbit ? bbs_mm1 : bbs_m1;
            if (bbs < 0) continue;
            uint64_t low33 = (((uint64_t)st->dir_pw[i].km0_i) << 17)
                           | (((uint64_t)st->dir_pw[i].km1_i) << 1)
                           | (uint64_t)(uint32_t)mbit;
            u64set_insert(&ang_d_set, (((uint64_t)(uint32_t)bbs) << 33) | low33);
            if (bb_kk_arr && (size_t)bbs < n_bb_slots) {
                uint64_t kk = (uint64_t)(uint32_t)bb_kk_arr[bbs];
                u64set_insert(&ang_dt_set, (kk << 33) | low33);
            }
        }
        if (allow_ex && st->n_ex_pw > 0) {
            uint64_t b0 = (uint64_t)(uint32_t)tup3_k0[u];
            uint64_t b1 = (uint64_t)(uint32_t)tup3_k1[u];
            uint64_t b01_hi = (b0 << 49) | (b1 << 39);
            for (uint32_t i = 0; i < st->n_ex_pw; i++) {
                uint64_t low23 = (((uint64_t)st->ex_pw[i].km1_i) << 7)
                               | (((uint64_t)st->ex_pw[i].tk) << 1)
                               | (uint64_t)st->ex_pw[i].mode_bit;
                uint64_t aek = b01_hi | (((uint64_t)st->ex_pw[i].km0_i) << 23) | low23;
                u64set_insert(&ang_e_set, aek);
            }
        }
    }
    free(tup3_stencils);

    size_t n_eg_te = (size_t)n_eg * (size_t)n_te;

    /* Extract & expand Direct D_keys */
    size_t n_ang_d = ang_d_set.count;
    uint64_t *ang_d_arr = (uint64_t *)malloc((n_ang_d > 0 ? n_ang_d : 1) * sizeof(uint64_t));
    {
        size_t j = 0;
        for (size_t i = 0; i < ang_d_set.cap; i++) {
            if (ang_d_set.tab[i] != UINT64_MAX) ang_d_arr[j++] = ang_d_set.tab[i];
        }
    }
    u64set_free(&ang_d_set);

    size_t raw_n_dir = n_ang_d * n_eg_te;
    uint64_t *d_keys_all = (uint64_t *)malloc((raw_n_dir > 0 ? raw_n_dir : 1) * sizeof(uint64_t));
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_ang_d; i++) {
        uint64_t adk = ang_d_arr[i];
        int bbs   = (int)(adk >> 33);
        int km0_i = (int)((adk >> 17) & 0xFFFFULL);
        int km1_i = (int)((adk >> 1) & 0xFFFFULL);
        int mbit  = (int)(adk & 1ULL);
        uint64_t *dst = d_keys_all + i * n_eg_te;
        for (int ie = 0; ie < n_eg; ie++) {
            int kf1_id = (int)c_id_map[ie * km_stride + km1_i];
            for (int ite = 0; ite < n_te; ite++) {
                int kf0_id = (int)c_id_map[(n_eg + ie * n_te + ite) * km_stride + km0_i];
                *dst++ = fac2_pack_ce_dkey(bbs, kf0_id, kf1_id, mbit);
            }
        }
    }
    free(ang_d_arr);

    /* Extract & expand Direct outer-tail dt_keys */
    size_t n_ang_dt = ang_dt_set.count;
    uint64_t *ang_dt_arr = (uint64_t *)malloc((n_ang_dt > 0 ? n_ang_dt : 1) * sizeof(uint64_t));
    {
        size_t j = 0;
        for (size_t i = 0; i < ang_dt_set.cap; i++) {
            if (ang_dt_set.tab[i] != UINT64_MAX) ang_dt_arr[j++] = ang_dt_set.tab[i];
        }
    }
    u64set_free(&ang_dt_set);

    size_t raw_n_dt = n_ang_dt * n_eg_te;
    uint64_t *dt_keys = (uint64_t *)malloc((raw_n_dt > 0 ? raw_n_dt : 1) * sizeof(uint64_t));
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_ang_dt; i++) {
        uint64_t adtk = ang_dt_arr[i];
        int kk      = (int)(adtk >> 33);
        int km0_i   = (int)((adtk >> 17) & 0xFFFFULL);
        int km1_i   = (int)((adtk >> 1) & 0xFFFFULL);
        int mb      = (int)(adtk & 1ULL);
        uint64_t *dst = dt_keys + i * n_eg_te;
        for (int ie = 0; ie < n_eg; ie++) {
            int kf1 = (int)c_id_map[ie * km_stride + km1_i];
            for (int ite = 0; ite < n_te; ite++) {
                int kf0 = (int)c_id_map[(n_eg + ie * n_te + ite) * km_stride + km0_i];
                *dst++ = fac2_pack_ce_dkey(kk, kf0, kf1, mb);
            }
        }
    }
    free(ang_dt_arr);

    /* Extract & expand Exchange E_keys */
    size_t n_ang_e = ang_e_set.count;
    uint64_t *ang_e_arr = (uint64_t *)malloc((n_ang_e > 0 ? n_ang_e : 1) * sizeof(uint64_t));
    {
        size_t j = 0;
        for (size_t i = 0; i < ang_e_set.cap; i++) {
            if (ang_e_set.tab[i] != UINT64_MAX) ang_e_arr[j++] = ang_e_set.tab[i];
        }
    }
    u64set_free(&ang_e_set);

    size_t raw_n_ex = n_ang_e * n_eg_te;
    uint64_t *e_keys_all = (uint64_t *)malloc((raw_n_ex > 0 ? raw_n_ex : 1) * sizeof(uint64_t));
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_ang_e; i++) {
        uint64_t aek = ang_e_arr[i];
        int k0    = (int)((aek >> 49) & 0x3FFULL);
        int k1    = (int)((aek >> 39) & 0x3FFULL);
        int km0_i = (int)((aek >> 23) & 0xFFFFULL);
        int km1_i = (int)((aek >> 7) & 0xFFFFULL);
        int tk    = (int)((aek >> 1) & 0x3FULL);
        int mbit  = (int)(aek & 1ULL);
        uint64_t *dst = e_keys_all + i * n_eg_te;
        for (int ie = 0; ie < n_eg; ie++) {
            int kf1_id = (int)c_id_map[ie * km_stride + km1_i];
            for (int ite = 0; ite < n_te; ite++) {
                int kf0_id = (int)c_id_map[(n_eg + ie * n_te + ite) * km_stride + km0_i];
                *dst++ = fac2_pack_ce_ekey(k0, k1, kf0_id, kf1_id, tk, mbit);
            }
        }
    }
    free(ang_e_arr);

    size_t n_dir = 0, n_dtail = 0, n_ex = 0;
#pragma omp parallel sections
    {
#pragma omp section
        { n_dir = dedup_u64_inplace(d_keys_all, raw_n_dir); }
#pragma omp section
        { n_dtail = dedup_u64_inplace(dt_keys, raw_n_dt); }
#pragma omp section
        { n_ex = dedup_u64_inplace(e_keys_all, raw_n_ex); }
    }

    /* Extract canonical Exchange Yk keys (b0, kf1, tk, mode_bit) directly from canonicalized e_keys_all */
    size_t e_alloc = (n_ex > 0 ? n_ex : 1);
    uint64_t *yk_keys = (uint64_t *)malloc(e_alloc * sizeof(uint64_t));
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_ex; i++) {
        uint64_t key = e_keys_all[i];
        uint64_t b0 = (key >> 51) & 0x3FFULL;
        yk_keys[i] = (b0 << 24) | (key & 0xFFFFFFULL);
    }
    size_t n_ex_yk = dedup_u64_inplace(yk_keys, n_ex);

    /* Unpack unique direct jobs + map outer 1/r^(kk+1) tail ids */
    size_t d_alloc = (n_dir > 0 ? n_dir : 1);
    int32_t *d_bb_slot = (int32_t *)malloc(d_alloc * sizeof(int32_t));
    int32_t *d_kf0_id  = (int32_t *)malloc(d_alloc * sizeof(int32_t));
    int32_t *d_kf1_id  = (int32_t *)malloc(d_alloc * sizeof(int32_t));
    int32_t *d_mode    = (int32_t *)malloc(d_alloc * sizeof(int32_t));
    int32_t *d_tail_id = (int32_t *)calloc(d_alloc, sizeof(int32_t));

    size_t dt_alloc = (n_dtail > 0 ? n_dtail : 1);
    int32_t *dt_kk     = (int32_t *)malloc(dt_alloc * sizeof(int32_t));
    int32_t *dt_kf0_id = (int32_t *)malloc(dt_alloc * sizeof(int32_t));
    int32_t *dt_kf1_id = (int32_t *)malloc(dt_alloc * sizeof(int32_t));
    int32_t *dt_mode   = (int32_t *)malloc(dt_alloc * sizeof(int32_t));
    for (size_t j = 0; j < n_dtail; j++) {
        uint64_t tk = dt_keys[j];
        dt_kk[j]     = (int32_t)(tk >> 41);
        dt_kf0_id[j] = (int32_t)((tk >> 21) & 0xFFFFFULL);
        dt_kf1_id[j] = (int32_t)((tk >> 1) & 0xFFFFFULL);
        dt_mode[j]   = (tk & 1ULL) ? -1 : 1;
    }
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_dir; i++) {
        uint64_t key = d_keys_all[i];
        int bbs  = (int)(key >> 41);
        int kf0  = (int)((key >> 21) & 0xFFFFFULL);
        int kf1  = (int)((key >> 1) & 0xFFFFFULL);
        int mbit = (int)(key & 1ULL);
        d_bb_slot[i] = (int32_t)bbs;
        d_kf0_id[i]  = (int32_t)kf0;
        d_kf1_id[i]  = (int32_t)kf1;
        d_mode[i]    = mbit ? -1 : 1;
        if (n_dtail > 0 && bb_kk_arr && (size_t)bbs < n_bb_slots) {
            int kk = (int)bb_kk_arr[bbs];
            uint64_t tkey = fac2_pack_ce_dkey(kk, kf0, kf1, mbit);
            d_tail_id[i] = (int32_t)fac2_bsearch_u64(dt_keys, (int64_t)n_dtail, tkey);
        }
    }
    free(dt_keys);

    /* Unpack unique exchange Yk jobs & E_jobs */
    size_t yk_alloc = (n_ex_yk > 0 ? n_ex_yk : 1);
    int32_t *yk_b_id   = (int32_t *)malloc(yk_alloc * sizeof(int32_t));
    int32_t *yk_c_id   = (int32_t *)malloc(yk_alloc * sizeof(int32_t));
    int32_t *yk_k_half = (int32_t *)malloc(yk_alloc * sizeof(int32_t));
    int32_t *yk_mode   = (int32_t *)malloc(yk_alloc * sizeof(int32_t));
    for (size_t i = 0; i < n_ex_yk; i++) {
        uint64_t yk = yk_keys[i];
        yk_b_id[i]   = (int32_t)(yk >> 24);
        yk_c_id[i]   = (int32_t)((yk >> 7) & 0x1FFFFULL);
        yk_k_half[i] = (int32_t)((yk >> 1) & 0x3FULL);
        yk_mode[i]   = (yk & 1ULL) ? -1 : 1;
    }

    int32_t *e_yk_id  = (int32_t *)malloc(e_alloc * sizeof(int32_t));
    int32_t *e_b0_id  = (int32_t *)malloc(e_alloc * sizeof(int32_t));
    int32_t *e_b1_id  = (int32_t *)malloc(e_alloc * sizeof(int32_t));
    int32_t *e_kf0_id = (int32_t *)malloc(e_alloc * sizeof(int32_t));
    int32_t *e_kf1_id = (int32_t *)malloc(e_alloc * sizeof(int32_t));
    int32_t *e_mode   = (int32_t *)malloc(e_alloc * sizeof(int32_t));
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_ex; i++) {
        uint64_t key = e_keys_all[i];
        uint64_t b0 = (key >> 51) & 0x3FFULL;
        uint64_t yk = (b0 << 24) | (key & 0xFFFFFFULL);
        int64_t yid = fac2_bsearch_u64(yk_keys, (int64_t)n_ex_yk, yk);
        e_yk_id[i]  = (int32_t)yid;
        e_b0_id[i]  = (int32_t)b0;
        e_b1_id[i]  = (int32_t)((key >> 41) & 0x3FFULL);
        e_kf0_id[i] = (int32_t)((key >> 24) & 0x1FFFFULL);
        e_kf1_id[i] = (int32_t)((key >> 7) & 0x1FFFFULL);
        e_mode[i]   = (key & 1ULL) ? -1 : 1;
    }
    free(yk_keys);

    /* Map each qk5 entry -> (u_p, u_q) in tup3_all */
    size_t qk5_alloc = (n_qk5 > 0 ? n_qk5 : 1);
    int32_t *qk5_up = (int32_t *)malloc(qk5_alloc * sizeof(int32_t));
    int32_t *qk5_uq = (int32_t *)malloc(qk5_alloc * sizeof(int32_t));
    for (size_t i = 0; i < n_qk5; i++) {
        CE_TUP3 tp = { qk_all[i].k, qk_all[i].k0_p, qk_all[i].k1_p };
        CE_TUP3 tq = { qk_all[i].k, qk_all[i].k0_q, qk_all[i].k1_q };
        CE_TUP3 *fp = (CE_TUP3 *)bsearch(&tp, tup3_all, n_tup3, sizeof(CE_TUP3), cmp_ce_tup3);
        CE_TUP3 *fq = (CE_TUP3 *)bsearch(&tq, tup3_all, n_tup3, sizeof(CE_TUP3), cmp_ce_tup3);
        qk5_up[i] = fp ? (int32_t)(fp - tup3_all) : 0;
        qk5_uq[i] = fq ? (int32_t)(fq - tup3_all) : 0;
    }

    /* Precompute E1 MultipoleRadialNR sequentially on unique k==2 tuples (100% thread-safe) */
    double *tup3_dip = (double *)calloc(t3_alloc, sizeof(double));
    for (size_t u = 0; u < n_tup3; u++) {
        if (tup3_k[u] == 2) {
            tup3_dip[u] = MultipoleRadialNR(-1, (int)tup3_k0[u], (int)tup3_k1[u], G_BABUSHKIN);
        }
    }

    /* Prefix offsets across active tasks for single-buffer sub-band packing */
    size_t nt_alloc = (size_t)(ntasks > 0 ? ntasks : 1);
    size_t *task_npairs = (size_t *)calloc(nt_alloc, sizeof(size_t));
    size_t *task_z_off  = (size_t *)calloc(nt_alloc, sizeof(size_t));
    size_t *task_t_off  = (size_t *)calloc(nt_alloc, sizeof(size_t));
    size_t *task_p_off  = (size_t *)calloc(nt_alloc, sizeof(size_t));
    size_t tot_z = 0, tot_tup = 0, tot_pairs = 0;
    for (int t = 0; t < ntasks; t++) {
        int P = task_ntup[t];
        if (P <= 0) continue;
        CE_TASK_TUP *tups = task_tups[t];
        size_t np = 0;
        for (int p = 0; p < P; p++) {
            for (int q = p; q < P; q++) {
                if (tups[p].k == tups[q].k) np++;
            }
        }
        task_npairs[t] = np;
        task_z_off[t]  = tot_z;
        task_t_off[t]  = tot_tup;
        task_p_off[t]  = tot_pairs;
        tot_z     += (size_t)P * (size_t)tasks[t].nf * (size_t)tasks[t].nb;
        tot_tup   += (size_t)P;
        tot_pairs += np;
    }

    double  *all_Z       = (double *)calloc(tot_z > 0 ? tot_z : 1, sizeof(double));
    double  *all_dip     = (double *)calloc(tot_tup > 0 ? tot_tup : 1, sizeof(double));
    int32_t *all_p_idx   = (int32_t *)malloc((tot_pairs > 0 ? tot_pairs : 1) * sizeof(int32_t));
    int32_t *all_q_idx   = (int32_t *)malloc((tot_pairs > 0 ? tot_pairs : 1) * sizeof(int32_t));
    int32_t *all_qk5_idx = (int32_t *)malloc((tot_pairs > 0 ? tot_pairs : 1) * sizeof(int32_t));
    double  *all_scale   = (double *)malloc((tot_pairs > 0 ? tot_pairs : 1) * sizeof(double));

#pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < ntasks; t++) {
        int P = task_ntup[t];
        if (P <= 0) continue;
        CE_TASK_TUP *tups = task_tups[t];
        ANGZ_DATUM *ad = task_ads[t];
        int ih1 = tasks[t].ih_f, ih2 = tasks[t].ih_b;
        int swapped = (ih1 > ih2) ? 1 : 0;
        int stride_hi = hams[swapped ? ih1 : ih2].nbasis;
        int nf1 = tasks[t].nf, nf2 = tasks[t].nb;
        const int32_t *r1 = tasks[t].f_rows, *r2 = tasks[t].b_rows;

        int p1 = 0, j1 = 0, p2 = 0, j2 = 0;
        DecodePJ(hams[ih1].pj, &p1, &j1);
        DecodePJ(hams[ih2].pj, &p2, &j2);
        int e1_allowed = (fac2_triangle(j1, j2, 2) && FAC2_ISODD(p1 + p2)) ? 1 : 0;

        size_t plane = (size_t)nf1 * (size_t)nf2;
        double *Z = all_Z + task_z_off[t];
        double *dip_arr = all_dip + task_t_off[t];
        int32_t *p_idx = all_p_idx + task_p_off[t];
        int32_t *q_idx = all_q_idx + task_p_off[t];
        int32_t *qk_idx = all_qk5_idx + task_p_off[t];
        double  *sc_arr = all_scale + task_p_off[t];

        uint32_t hk_stack[512];
        int32_t  hv_stack[512];
        uint32_t *h_keys = NULL;
        int32_t  *h_vals = NULL;
        uint32_t h_mask = 0;
        if (P > 8) {
            uint32_t h_cap = 32U;
            while (h_cap < (uint32_t)P * 2U) h_cap <<= 1;
            if (h_cap <= 512U) {
                h_keys = hk_stack;
                h_vals = hv_stack;
            } else {
                h_keys = (uint32_t *)malloc((size_t)h_cap * sizeof(uint32_t));
                h_vals = (int32_t *)malloc((size_t)h_cap * sizeof(int32_t));
            }
            memset(h_keys, 0xFF, (size_t)h_cap * sizeof(uint32_t));
            h_mask = h_cap - 1U;
            for (int u = 0; u < P; u++) {
                uint32_t tk = (((uint32_t)tups[u].k) << 20)
                            | (((uint32_t)tups[u].k0) << 10)
                            | (uint32_t)tups[u].k1;
                uint32_t hi = u32_mix(tk) & h_mask;
                while (h_keys[hi] != UINT32_MAX) hi = (hi + 1U) & h_mask;
                h_keys[hi] = tk;
                h_vals[hi] = (int32_t)u;
            }
        }

        if (!swapped) {
            for (int ir = 0; ir < nf1; ir++) {
                size_t row_off = (size_t)r1[ir] * (size_t)stride_hi;
                size_t dst_row = (size_t)ir * (size_t)nf2;
                for (int jr = 0; jr < nf2; jr++) {
                    ANGZ_ARY *ary = ad->angz[row_off + (size_t)r2[jr]];
                    if (!ary || ary->nz <= 0 || !ary->az) continue;
                    ANGULAR_ZMIX *ang_sub = (ANGULAR_ZMIX *)ary->az;
                    size_t dst_ij = dst_row + (size_t)jr;
                    for (int m = 0; m < ary->nz; m++) {
                        int k0 = ang_sub[m].k0, k1 = ang_sub[m].k1;
                        double coeff = ang_sub[m].coeff;
                        if (h_keys) {
                            uint32_t tk = (((uint32_t)ang_sub[m].k) << 20)
                                        | (((uint32_t)k0) << 10)
                                        | (uint32_t)k1;
                            uint32_t hi = u32_mix(tk) & h_mask;
                            while (h_keys[hi] != UINT32_MAX) {
                                if (h_keys[hi] == tk) {
                                    Z[(size_t)h_vals[hi] * plane + dst_ij] += coeff;
                                    break;
                                }
                                hi = (hi + 1U) & h_mask;
                            }
                        } else {
                            for (int u = 0; u < P; u++) {
                                if (tups[u].k == ang_sub[m].k && tups[u].k0 == k0 && tups[u].k1 == k1) {
                                    Z[(size_t)u * plane + dst_ij] += coeff;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            /* Stream ad->angz in row-major (b_lo=r2[jr], b_hi=r1[ir]) order & apply phase once per tuple */
            for (int jr = 0; jr < nf2; jr++) {
                size_t row_off = (size_t)r2[jr] * (size_t)stride_hi;
                for (int ir = 0; ir < nf1; ir++) {
                    ANGZ_ARY *ary = ad->angz[row_off + (size_t)r1[ir]];
                    if (!ary || ary->nz <= 0 || !ary->az) continue;
                    ANGULAR_ZMIX *ang_sub = (ANGULAR_ZMIX *)ary->az;
                    size_t dst_ij = (size_t)ir * (size_t)nf2 + (size_t)jr;
                    for (int m = 0; m < ary->nz; m++) {
                        int k0 = ang_sub[m].k1, k1 = ang_sub[m].k0;
                        double coeff = ang_sub[m].coeff;
                        if (h_keys) {
                            uint32_t tk = (((uint32_t)ang_sub[m].k) << 20)
                                        | (((uint32_t)k0) << 10)
                                        | (uint32_t)k1;
                            uint32_t hi = u32_mix(tk) & h_mask;
                            while (h_keys[hi] != UINT32_MAX) {
                                if (h_keys[hi] == tk) {
                                    Z[(size_t)h_vals[hi] * plane + dst_ij] += coeff;
                                    break;
                                }
                                hi = (hi + 1U) & h_mask;
                            }
                        } else {
                            for (int u = 0; u < P; u++) {
                                if (tups[u].k == ang_sub[m].k && tups[u].k0 == k0 && tups[u].k1 == k1) {
                                    Z[(size_t)u * plane + dst_ij] += coeff;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            for (int u = 0; u < P; u++) {
                int jk0 = 0, kl_tmp = 0, jk1 = 0;
                fac2_get_jl_from_kappa(GetOrbital(tups[u].orig_k0)->kappa, &jk0, &kl_tmp);
                fac2_get_jl_from_kappa(GetOrbital(tups[u].orig_k1)->kappa, &jk1, &kl_tmp);
                if (FAC2_ISODD(abs(jk1 - jk0 + (j1 - j2)) / 2)) {
                    double *zu = Z + (size_t)u * plane;
                    for (size_t idx = 0; idx < plane; idx++) {
                        if (zu[idx] != 0.0) zu[idx] = -zu[idx];
                    }
                }
            }
        }
        if (h_keys && h_keys != hk_stack) {
            free(h_keys);
            free(h_vals);
        }
        for (int p = 0; p < P; p++) {
            if (e1_allowed && tups[p].k == 2) {
                CE_TUP3 tk2 = { 2, tups[p].k0, tups[p].k1 };
                CE_TUP3 *f2 = (CE_TUP3 *)bsearch(&tk2, tup3_all, n_tup3, sizeof(CE_TUP3), cmp_ce_tup3);
                if (f2) dip_arr[p] = tup3_dip[(size_t)(f2 - tup3_all)];
            }
        }

        size_t ip = 0;
        for (int p = 0; p < P; p++) {
            for (int q = p; q < P; q++) {
                if (tups[p].k != tups[q].k) continue;
                CE_QK_KEY kq = { tups[p].k, tups[p].k0, tups[p].k1, tups[q].k0, tups[q].k1 };
                CE_QK_KEY *fq = (CE_QK_KEY *)bsearch(&kq, qk_all, n_qk5, sizeof(CE_QK_KEY), cmp_ce_qk_key);
                p_idx[ip] = (int32_t)p;
                q_idx[ip] = (int32_t)q;
                sc_arr[ip] = ((p == q) ? 1.0 : 2.0) / ((double)tups[p].k + 1.0);
                qk_idx[ip] = fq ? (int32_t)(fq - qk_all) : 0;
                ip++;
            }
        }
    }

    PyObject *blocks = PyList_New(0);
    for (int t = 0; t < ntasks; t++) {
        int P = task_ntup[t];
        if (P <= 0) continue;
        PyObject *blk = Py_BuildValue(
            "{s:i,s:i,s:i,s:i,s:i,s:i,s:K,s:K,s:K}",
            "ih1", tasks[t].ih_f, "ih2", tasks[t].ih_b,
            "nf1", tasks[t].nf, "nf2", tasks[t].nb,
            "n_tup", P, "n_pairs", (int)task_npairs[t],
            "z_off", (unsigned long long)task_z_off[t],
            "tup_off", (unsigned long long)task_t_off[t],
            "pair_off", (unsigned long long)task_p_off[t]
        );
        PyList_Append(blocks, blk);
        Py_DECREF(blk);
    }

    free(tup3_dip);
    free(tup3_all);
    free(task_npairs); free(task_z_off); free(task_t_off); free(task_p_off);
    free(qk_all);
    for (int t = 0; t < ntasks; t++) free(task_tups[t]);
    free(task_ads); free(task_ns); free(task_tups); free(task_ntup);
    free_fb_compact_tasks(tasks, ntasks);
    PyBuffer_Release(&b_luk_m1);
    PyBuffer_Release(&b_luk_mm1);
    if (has_bb_kk) PyBuffer_Release(&b_bb_kk);

    PyObject *te_list  = PyList_New(n_te);
    PyObject *eg1_list = PyList_New(n_eg1);
    PyObject *usr_list = PyList_New(n_usr);
    for (int i = 0; i < n_te; i++)  PyList_SET_ITEM(te_list, i, PyFloat_FromDouble(hdr.tegrid[i]));
    for (int i = 0; i < n_eg1; i++) PyList_SET_ITEM(eg1_list, i, PyFloat_FromDouble(hdr.egrid[i]));
    for (int i = 0; i < n_usr; i++) PyList_SET_ITEM(usr_list, i, PyFloat_FromDouble(hdr.usr_egrid[i]));

    PyObject *res = PyDict_New();
    PyDict_SetItemString(res, "fallback", Py_False);
    PyObject *tmp;
    #define SET_I(kname, val) do { tmp = PyLong_FromLong((long)(val)); PyDict_SetItemString(res, kname, tmp); Py_DECREF(tmp); } while (0)
    #define SET_SZ(kname, val) do { tmp = PyLong_FromSize_t((size_t)(val)); PyDict_SetItemString(res, kname, tmp); Py_DECREF(tmp); } while (0)
    #define SET_D(kname, val) do { tmp = PyFloat_FromDouble((double)(val)); PyDict_SetItemString(res, kname, tmp); Py_DECREF(tmp); } while (0)
    #define SET_B(kname, ptr, nbytes) do { tmp = PyBytes_FromStringAndSize((const char *)(ptr), (Py_ssize_t)(nbytes)); PyDict_SetItemString(res, kname, tmp); Py_DECREF(tmp); } while (0)

    SET_I("qk_mode", hdr.qk_mode);
    SET_I("n_te", n_te);
    SET_I("n_eg", n_eg);
    SET_I("n_usr", n_usr);
    SET_D("bte", bte);
    SET_D("bms", bms);
    SET_I("bf_bnk", bf_bnk);
    SET_I("bf_nk", bf_nk);
    SET_D("bf_te", bf_te);
    SET_B("bf_k",    bf_k_ptr  ? (const void *)bf_k_ptr  : (const void *)"", (size_t)bf_nk * sizeof(double));
    SET_B("bf_logk", bf_lk_ptr ? (const void *)bf_lk_ptr : (const void *)"", (size_t)bf_nk * sizeof(double));
    SET_B("bf_fk",   bf_fk_ptr ? (const void *)bf_fk_ptr : (const void *)"", (size_t)bf_nk * sizeof(double));

    PyDict_SetItemString(res, "tegrid_list", te_list); Py_DECREF(te_list);
    PyDict_SetItemString(res, "egrid1_list", eg1_list); Py_DECREF(eg1_list);
    PyDict_SetItemString(res, "usr_egrid_list", usr_list); Py_DECREF(usr_list);
    PyDict_SetItemString(res, "blocks", blocks); Py_DECREF(blocks);

    SET_I("pws_nkl", pws->nkl);
    SET_I("pws_qr", pws->qr);
    SET_I("pws_max_kl", pws->max_kl);
    SET_I("pws_kl_cb", pws->kl_cb);
    SET_I("km_stride", km_stride);
    SET_I("max_nkappa_stride", max_nkappa_stride);
    SET_I("allow_exchange", allow_ex);
    SET_B("pws_kl", pws_kl_i32, (size_t)pws->nkl * sizeof(int32_t));
    SET_B("pws_log_kl", pws->log_kl, (size_t)pws->nkl * sizeof(double));
    SET_B("cb_table", cb_table, cb_len * sizeof(double));

    SET_SZ("n_tup3", n_tup3);
    SET_SZ("n_gos", n_gos);
    SET_SZ("n_qk5", n_qk5);
    SET_SZ("n_c", n_c);
    SET_SZ("n_dir", n_dir);
    SET_SZ("n_dtail", n_dtail);
    SET_SZ("n_ex_yk", n_ex_yk);
    SET_SZ("n_ex", n_ex);

    SET_B("all_Z_bytes", all_Z, tot_z * sizeof(double));
    SET_B("all_dip_bytes", all_dip, tot_tup * sizeof(double));
    SET_B("all_p_idx_bytes", all_p_idx, tot_pairs * sizeof(int32_t));
    SET_B("all_q_idx_bytes", all_q_idx, tot_pairs * sizeof(int32_t));
    SET_B("all_qk5_idx_bytes", all_qk5_idx, tot_pairs * sizeof(int32_t));
    SET_B("all_scale_bytes", all_scale, tot_pairs * sizeof(double));

    SET_B("tup3_k", tup3_k, n_tup3 * sizeof(int32_t));
    SET_B("tup3_k0", tup3_k0, n_tup3 * sizeof(int32_t));
    SET_B("tup3_k1", tup3_k1, n_tup3 * sizeof(int32_t));
    SET_B("tup3_bbs_m1", tup3_bbs_m1, n_tup3 * sizeof(int32_t));
    SET_B("tup3_bbs_mm1", tup3_bbs_mm1, n_tup3 * sizeof(int32_t));
    SET_B("tup3_gos_slot", tup3_gos_sl, n_tup3 * sizeof(int32_t));
    SET_B("gos_g", gos_g, n_gos * FAC2_NGOSK * sizeof(double));
    SET_B("gos_x", gos_x, n_gos * FAC2_NGOSK * sizeof(double));

    SET_B("c_id_map", c_id_map, (size_t)n_eslots * (size_t)km_stride * sizeof(int32_t));
    SET_B("c_kappa", c_kappa, n_c * sizeof(int32_t));
    SET_B("c_energy", c_ene, n_c * sizeof(double));

    if (solve_lsode && n_c > 0) {
        SET_B("lsode_large", ls_large, n_c * (size_t)maxrp * sizeof(double));
        SET_B("lsode_small", ls_small, n_c * (size_t)maxrp * sizeof(double));
        SET_B("lsode_ilast", ls_ilast, n_c * sizeof(int32_t));
        SET_B("lsode_kv",    ls_kv,    n_c * sizeof(int32_t));
        SET_B("lsode_qr",    ls_qr,    n_c * sizeof(double));
    }

    SET_B("D_keys", d_keys_all, n_dir * sizeof(uint64_t));
    SET_B("d_bb_slot", d_bb_slot, n_dir * sizeof(int32_t));
    SET_B("d_kf0_id", d_kf0_id, n_dir * sizeof(int32_t));
    SET_B("d_kf1_id", d_kf1_id, n_dir * sizeof(int32_t));
    SET_B("d_mode", d_mode, n_dir * sizeof(int32_t));
    SET_B("d_tail_id", d_tail_id, n_dir * sizeof(int32_t));
    SET_B("dt_kk", dt_kk, n_dtail * sizeof(int32_t));
    SET_B("dt_kf0_id", dt_kf0_id, n_dtail * sizeof(int32_t));
    SET_B("dt_kf1_id", dt_kf1_id, n_dtail * sizeof(int32_t));
    SET_B("dt_mode", dt_mode, n_dtail * sizeof(int32_t));

    SET_B("yk_b_id", yk_b_id, n_ex_yk * sizeof(int32_t));
    SET_B("yk_c_id", yk_c_id, n_ex_yk * sizeof(int32_t));
    SET_B("yk_k_half", yk_k_half, n_ex_yk * sizeof(int32_t));
    SET_B("yk_mode", yk_mode, n_ex_yk * sizeof(int32_t));

    SET_B("E_keys", e_keys_all, n_ex * sizeof(uint64_t));
    SET_B("e_yk_id", e_yk_id, n_ex * sizeof(int32_t));
    SET_B("e_b0_id", e_b0_id, n_ex * sizeof(int32_t));
    SET_B("e_b1_id", e_b1_id, n_ex * sizeof(int32_t));
    SET_B("e_kf0_id", e_kf0_id, n_ex * sizeof(int32_t));
    SET_B("e_kf1_id", e_kf1_id, n_ex * sizeof(int32_t));
    SET_B("e_mode", e_mode, n_ex * sizeof(int32_t));

    SET_B("qk5_up", qk5_up, n_qk5 * sizeof(int32_t));
    SET_B("qk5_uq", qk5_uq, n_qk5 * sizeof(int32_t));

    #undef SET_I
    #undef SET_SZ
    #undef SET_D
    #undef SET_B

    free(cb_table); free(pws_kl_i32);
    free(tup3_k); free(tup3_k0); free(tup3_k1); free(tup3_bbs_m1); free(tup3_bbs_mm1); free(tup3_gos_sl);
    free(gos_g); free(gos_x);
    free(c_id_map); free(c_kappa); free(c_ene);
    free(ls_large); free(ls_small); free(ls_ilast); free(ls_kv); free(ls_qr);
    free(d_keys_all); free(d_bb_slot); free(d_kf0_id); free(d_kf1_id); free(d_mode); free(d_tail_id);
    free(dt_kk); free(dt_kf0_id); free(dt_kf1_id); free(dt_mode);
    free(all_Z); free(all_dip); free(all_p_idx); free(all_q_idx); free(all_qk5_idx); free(all_scale);
    free(yk_b_id); free(yk_c_id); free(yk_k_half); free(yk_mode);
    free(e_keys_all); free(e_yk_id); free(e_b0_id); free(e_b1_id); free(e_kf0_id); free(e_kf1_id); free(e_mode);
    free(qk5_up); free(qk5_uq);
    return res;
}

/*
 * prep_ai_subband_gpu_inputs(compact_tasks, emin_ha, emax_ha, k_pairs, nele, solve_lsode_continua)
 *   Sets up AI sub-band grid, builds AngularZxZFreeBoundStates + AngularZFreeBoundStates in OMP,
 *   and returns unique continuum orbitals + unique sorted AI_PK_KEY arrays for GPU AI radial kernel.
 */
static PyObject *py_prep_ai_subband_gpu_inputs(PyObject *self, PyObject *args) {
    sync_fac_omp_threads();
    PyObject *pairs_seq = NULL;
    double emin_ha = 0.0, emax_ha = 0.0;
    int k_pairs = 0, nele = 0, solve_lsode = 0;
    if (!PyArg_ParseTuple(
            args, "Oddiii",
            &pairs_seq, &emin_ha, &emax_ha, &k_pairs, &nele, &solve_lsode
        )) {
        return NULL;
    }

    AI_HEADER hdr0;
    memset(&hdr0, 0, sizeof(hdr0));
    PrepAIHeader(&hdr0, nele, 0.0);
    int e_set = (hdr0.n_egrid > 0 && hdr0.egrid && hdr0.egrid[0] >= 0.0) ? 1 : 0;

    if (!e_set) {
        double a = (emax_ha - emin_ha) / (0.5 * (emax_ha + emin_ha));
        if (a < EPS3) {
            double mid = 0.5 * (emin_ha + emax_ha);
            SetPEGrid(1, mid, mid, 0.0);
        } else if (a < 0.4) {
            SetPEGrid(2, emin_ha, emax_ha, 0.0);
        } else if (a < 1.0) {
            SetPEGrid((k_pairs == 2) ? 2 : 3, emin_ha, emax_ha, 0.0);
        } else {
            SetPEGrid((k_pairs == 2) ? 2 : 4, emin_ha, emax_ha, 0.0);
        }
    }

    AI_HEADER hdr;
    memset(&hdr, 0, sizeof(hdr));
    PrepAIHeader(&hdr, nele, 0.0);
    int n_eg = hdr.n_egrid;
    if (n_eg <= 0 || !hdr.egrid) {
        PyErr_SetString(PyExc_RuntimeError, "PrepAIHeader returned empty egrid");
        return NULL;
    }

    int nhams = 0;
    SHAMILTON *hams = GetSHamilton(&nhams);
    FB_COMPACT_TASK *tasks = NULL;
    int ntasks = 0;
    if (parse_fb_compact_tasks(pairs_seq, nhams, hams, &tasks, &ntasks) < 0) return NULL;

    size_t nt_alloc = (size_t)(ntasks > 0 ? ntasks : 1);
    ANGZ_DATUM **ads2 = (ANGZ_DATUM **)calloc(nt_alloc, sizeof(ANGZ_DATUM *));
    ANGZ_DATUM **ads1 = (ANGZ_DATUM **)calloc(nt_alloc, sizeof(ANGZ_DATUM *));
    int *ns2_arr  = (int *)calloc(nt_alloc, sizeof(int));
    int *ns1_arr  = (int *)calloc(nt_alloc, sizeof(int));
    int *jmin_arr = (int *)calloc(nt_alloc, sizeof(int));
    int *nkap_arr = (int *)calloc(nt_alloc, sizeof(int));

    for (int t = 0; t < ntasks; t++) {
        int p1 = 0, j1 = 0, p2 = 0, j2 = 0;
        DecodePJ(hams[tasks[t].ih_b].pj, &p1, &j1);
        DecodePJ(hams[tasks[t].ih_f].pj, &p2, &j2);
        jmin_arr[t] = abs(j1 - j2);
        nkap_arr[t] = 2 * (((j1 + j2) - jmin_arr[t]) / 2 + 1);
    }

#pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < ntasks; t++) {
        ANGZ_DATUM *ad2 = NULL, *ad1 = NULL;
        ns2_arr[t] = AngularZxZFreeBoundStates(&ad2, tasks[t].ih_f, tasks[t].ih_b);
        ns1_arr[t] = AngularZFreeBoundStates(&ad1, tasks[t].ih_f, tasks[t].ih_b);
        ads2[t] = ad2;
        ads1[t] = ad1;
    }

    size_t kap_cap = 256, n_kap = 0;
    int *kap_keys = (int *)malloc(kap_cap * sizeof(int));
    size_t pk_cap = 4096, n_pk = 0;
    AI_PK_KEY *pk_keys = (AI_PK_KEY *)malloc(pk_cap * sizeof(AI_PK_KEY));

    for (int t = 0; t < ntasks; t++) {
        int nf = tasks[t].nf, nb = tasks[t].nb, full_nb_b = tasks[t].full_nb_b;
        const int32_t *fr = tasks[t].f_rows, *br = tasks[t].b_rows;
        int jmin = jmin_arr[t], nkappaf = nkap_arr[t];
        if (ns2_arr[t] > 0 && ads2[t] && ads2[t]->angz) {
            ANGZ_DATUM *ad2 = ads2[t];
            for (int ir = 0; ir < nf; ir++) {
                size_t row_off = (size_t)fr[ir] * (size_t)full_nb_b;
                for (int jr = 0; jr < nb; jr++) {
                    ANGZ_ARY *ary = ad2->angz[row_off + (size_t)br[jr]];
                    if (!ary || ary->nz <= 0 || !ary->az) continue;
                    ANGULAR_ZxZMIX *ang_sub = (ANGULAR_ZxZMIX *)ary->az;
                    for (int m = 0; m < ary->nz; m++) {
                        int jf = ang_sub[m].k0, kb = ang_sub[m].k1;
                        int k0 = ang_sub[m].k2, k1 = ang_sub[m].k3;
                        int klfp = GetLFromKappa(GetOrbital(kb)->kappa)
                                 + GetLFromKappa(GetOrbital(k0)->kappa)
                                 + GetLFromKappa(GetOrbital(k1)->kappa);
                        int ij = jf - jmin;
                        if (ij < 0 || ij >= nkappaf) continue;
                        for (int ik = -1; ik <= 1; ik += 2) {
                            int klf = jf + ik;
                            if (klf < 0 || IsOdd((klfp + klf) / 2)) continue;
                            int kappaf = GetKappaFromJL(jf, klf);
                            if (n_kap >= kap_cap) { kap_cap *= 2; kap_keys = (int *)realloc(kap_keys, kap_cap * sizeof(int)); }
                            kap_keys[n_kap++] = kappaf;
                            if (n_pk >= pk_cap) { pk_cap *= 2; pk_keys = (AI_PK_KEY *)realloc(pk_keys, pk_cap * sizeof(AI_PK_KEY)); }
                            pk_keys[n_pk].k = ang_sub[m].k;
                            pk_keys[n_pk].k0 = k0; pk_keys[n_pk].k1 = k1;
                            pk_keys[n_pk].kb = kb; pk_keys[n_pk].kappaf = kappaf;
                            n_pk++;
                        }
                    }
                }
            }
        }
    }

    free(ads2); free(ads1); free(ns2_arr); free(ns1_arr); free(jmin_arr); free(nkap_arr);
    free_fb_compact_tasks(tasks, ntasks);

    size_t n_kap_uniq = 0;
    if (n_kap > 0) {
        qsort(kap_keys, n_kap, sizeof(int), cmp_int_asc);
        n_kap_uniq = 1;
        for (size_t i = 1; i < n_kap; i++) {
            if (kap_keys[i] != kap_keys[n_kap_uniq - 1]) kap_keys[n_kap_uniq++] = kap_keys[i];
        }
    }
    size_t n_pk_uniq = 0;
    if (n_pk > 0) {
        qsort(pk_keys, n_pk, sizeof(AI_PK_KEY), cmp_ai_pk_key);
        n_pk_uniq = 1;
        for (size_t i = 1; i < n_pk; i++) {
            if (cmp_ai_pk_key(&pk_keys[i], &pk_keys[n_pk_uniq - 1]) != 0) pk_keys[n_pk_uniq++] = pk_keys[i];
        }
    }

    int max_km_idx = 0;
    for (size_t i = 0; i < n_kap_uniq; i++) {
        int ki = fac2_km_to_idx(kap_keys[i]);
        if (ki > max_km_idx) max_km_idx = ki;
    }
    int km_stride = max_km_idx + 2;
    size_t n_c = n_kap_uniq * (size_t)n_eg;
    size_t c_alloc = (n_c > 0 ? n_c : 1);
    int32_t *c_kappa  = (int32_t *)malloc(c_alloc * sizeof(int32_t));
    double  *c_energy = (double *)malloc(c_alloc * sizeof(double));
    int32_t *ai_c_map = (int32_t *)malloc((size_t)n_eg * (size_t)km_stride * sizeof(int32_t));
    for (size_t i = 0; i < (size_t)n_eg * (size_t)km_stride; i++) ai_c_map[i] = -1;

    size_t cid = 0;
    for (int ie = 0; ie < n_eg; ie++) {
        for (size_t ik = 0; ik < n_kap_uniq; ik++) {
            int kf = kap_keys[ik];
            c_kappa[cid] = (int32_t)kf;
            c_energy[cid] = hdr.egrid[ie];
            ai_c_map[ie * km_stride + fac2_km_to_idx(kf)] = (int32_t)cid;
            cid++;
        }
    }
    free(kap_keys);

    int maxrp = RadialPotential()->maxrp;
    double  *ls_large = NULL, *ls_small = NULL, *ls_qr = NULL;
    int32_t *ls_ilast = NULL, *ls_kv = NULL;
    if (solve_lsode && n_c > 0) {
        ls_large = (double *)calloc(n_c * (size_t)maxrp, sizeof(double));
        ls_small = (double *)calloc(n_c * (size_t)maxrp, sizeof(double));
        ls_qr    = (double *)calloc(n_c, sizeof(double));
        ls_ilast = (int32_t *)calloc(n_c, sizeof(int32_t));
        ls_kv    = (int32_t *)calloc(n_c, sizeof(int32_t));
#pragma omp parallel for schedule(dynamic)
        for (size_t c = 0; c < n_c; c++) {
            OrbitalIndex(0, (int)c_kappa[c], c_energy[c]);
        }
        for (size_t c = 0; c < n_c; c++) {
            int oi = OrbitalIndex(0, (int)c_kappa[c], c_energy[c]);
            ORBITAL *orb = GetOrbitalSolved(oi);
            if (orb && orb->wfun) {
                memcpy(ls_large + c * (size_t)maxrp, orb->wfun, (size_t)maxrp * sizeof(double));
                memcpy(ls_small + c * (size_t)maxrp, orb->wfun + maxrp, (size_t)maxrp * sizeof(double));
                ls_ilast[c] = (int32_t)orb->ilast;
                ls_kv[c] = (int32_t)orb->kv;
                ls_qr[c] = orb->qr_norm;
            }
        }
    }

    size_t pk_alloc = (n_pk_uniq > 0 ? n_pk_uniq : 1);
    int32_t *pk_k0  = (int32_t *)malloc(pk_alloc * sizeof(int32_t));
    int32_t *pk_k1  = (int32_t *)malloc(pk_alloc * sizeof(int32_t));
    int32_t *pk_kb  = (int32_t *)malloc(pk_alloc * sizeof(int32_t));
    int32_t *pk_kf  = (int32_t *)malloc(pk_alloc * sizeof(int32_t));
    int32_t *pk_k   = (int32_t *)malloc(pk_alloc * sizeof(int32_t));
    for (size_t i = 0; i < n_pk_uniq; i++) {
        pk_k0[i] = (int32_t)pk_keys[i].k0;
        pk_k1[i] = (int32_t)pk_keys[i].k1;
        pk_kb[i] = (int32_t)pk_keys[i].kb;
        pk_kf[i] = (int32_t)pk_keys[i].kappaf;
        pk_k[i]  = (int32_t)pk_keys[i].k;
    }

    /* Build active bound-continuum BreitSYK lookup metadata when Breit is enabled */
    int n_bounds_ai = GetNumBounds();
    int max_rank_ai = GetMaxRank();
    int max_2j_ai = 0;
    for (int b = 0; b < n_bounds_ai; b++) {
        ORBITAL *ob = GetOrbital(b);
        if (ob && ob->n > 0) {
            int jb = GetJFromKappa(ob->kappa);
            if (jb > max_2j_ai) max_2j_ai = jb;
        }
    }
    int max_kk_ai = max_2j_ai + 1;
    if (max_kk_ai > max_rank_ai / 2 + 1) max_kk_ai = max_rank_ai / 2 + 1;
    if (max_kk_ai < 1) max_kk_ai = 1;
    int n_m_breit_ai = max_kk_ai + 2;

    size_t bc_luk_len = 0, n_bc_bsyk = 0;
    int32_t *bc_bsyk_luk = NULL, *bc_bsyk_b = NULL, *bc_bsyk_c = NULL, *bc_bsyk_m = NULL;
    if (GetBreit() != 0 && n_c > 0 && n_pk_uniq > 0 && n_bounds_ai > 0) {
        size_t pair_len = (size_t)n_bounds_ai * n_c;
        uint8_t *bc_used = (uint8_t *)calloc(pair_len, sizeof(uint8_t));
        for (size_t i = 0; i < n_pk_uniq; i++) {
            int b1 = (int)pk_k1[i];
            int bb = (int)pk_kb[i];
            int ki = fac2_km_to_idx((int)pk_kf[i]);
            for (int ie = 0; ie < n_eg; ie++) {
                int cid_v = (int)ai_c_map[ie * km_stride + ki];
                if (cid_v < 0) continue;
                if (b1 >= 0 && b1 < n_bounds_ai) bc_used[(size_t)b1 * n_c + (size_t)cid_v] = 1;
                if (bb >= 0 && bb < n_bounds_ai) bc_used[(size_t)bb * n_c + (size_t)cid_v] = 1;
            }
        }
        bc_luk_len = pair_len * (size_t)n_m_breit_ai;
        bc_bsyk_luk = (int32_t *)malloc((bc_luk_len > 0 ? bc_luk_len : 1) * sizeof(int32_t));
        for (size_t i = 0; i < bc_luk_len; i++) bc_bsyk_luk[i] = -1;
        size_t bc_cap = 256;
        bc_bsyk_b = (int32_t *)malloc(bc_cap * sizeof(int32_t));
        bc_bsyk_c = (int32_t *)malloc(bc_cap * sizeof(int32_t));
        bc_bsyk_m = (int32_t *)malloc(bc_cap * sizeof(int32_t));
        for (int b = 0; b < n_bounds_ai; b++) {
            ORBITAL *ob = GetOrbital(b);
            if (!ob || ob->n <= 0 || ob->ilast <= 0) continue;
            int klb = fac2_get_l_from_kappa(ob->kappa);
            for (size_t c = 0; c < n_c; c++) {
                if (!bc_used[(size_t)b * n_c + c]) continue;
                int klf = fac2_get_l_from_kappa((int)c_kappa[c]);
                for (int m = 0; m < n_m_breit_ai; m++) {
                    if (FAC2_ISEVEN((klb + klf) / 2 + m)) continue;
                    if (n_bc_bsyk >= bc_cap) {
                        bc_cap *= 2;
                        bc_bsyk_b = (int32_t *)realloc(bc_bsyk_b, bc_cap * sizeof(int32_t));
                        bc_bsyk_c = (int32_t *)realloc(bc_bsyk_c, bc_cap * sizeof(int32_t));
                        bc_bsyk_m = (int32_t *)realloc(bc_bsyk_m, bc_cap * sizeof(int32_t));
                    }
                    int sl = (int)n_bc_bsyk++;
                    bc_bsyk_luk[((size_t)b * n_c + c) * (size_t)n_m_breit_ai + (size_t)m] = sl;
                    bc_bsyk_b[sl] = (int32_t)b;
                    bc_bsyk_c[sl] = (int32_t)c;
                    bc_bsyk_m[sl] = (int32_t)m;
                }
            }
        }
        free(bc_used);
    }

    /* Deduplicate 5-tuple (a, b, d, kf_id, m_rank) AI radial integrals across all (ip, ie) */
    size_t n_vrad = 0;
    uint64_t *vrad_keys = NULL;
    int32_t *vr_a = NULL, *vr_b = NULL, *vr_d = NULL, *vr_kf = NULL, *vr_m = NULL;
    if (n_c > 0 && n_pk_uniq > 0 && n_bounds_ai > 0 &&
        n_bounds_ai < 16384 && n_c < 32768 && (max_rank_ai / 2) < 64) {
        int qed_br_ai = GetBreit();
        size_t vr_cap = n_pk_uniq * (size_t)n_eg * 4;
        if (vr_cap < 256) vr_cap = 256;
        vrad_keys = (uint64_t *)malloc(vr_cap * sizeof(uint64_t));
        size_t n_vrad_raw = 0;
        for (size_t i = 0; i < n_pk_uniq; i++) {
            int k0 = (int)pk_k0[i];
            int k1 = (int)pk_k1[i];
            int kb = (int)pk_kb[i];
            int kappaf = (int)pk_kf[i];
            int k = (int)pk_k[i];
            int kk = k / 2;
            int ki = fac2_km_to_idx(kappaf);

            int j0 = 0, kl0 = 0, jf = 0, klf = 0, j1 = 0, kl1 = 0, jb = 0, klb = 0;
            fac2_get_jl_from_kappa(GetOrbital(k0)->kappa, &j0, &kl0);
            fac2_get_jl_from_kappa(kappaf, &jf, &klf);
            fac2_get_jl_from_kappa(GetOrbital(k1)->kappa, &j1, &kl1);
            fac2_get_jl_from_kappa(GetOrbital(kb)->kappa, &jb, &klb);
            if (qed_br_ai == 0 && FAC2_ISODD((kl0 + klf + kl1 + klb) / 2)) continue;

            int loc_a[36], loc_b[36], loc_d[36], loc_m[36];
            int n_loc = 0;
            if (fac2_triangle(j0, j1, k) && fac2_triangle(jf, jb, k) && kk < 64) {
                loc_a[n_loc] = k0; loc_b[n_loc] = k1; loc_d[n_loc] = kb; loc_m[n_loc] = kk;
                n_loc++;
            }
            if (k1 != kb) {
                int tmin = fac2_imax(fac2_iabs(j0 - jb), fac2_iabs(jf - j1));
                int tmax = fac2_imin(fac2_imin(j0 + jb, jf + j1), max_rank_ai);
                if (FAC2_ISODD(tmin)) tmin++;
                for (int tv = tmin; tv <= tmax; tv += 2) {
                    int tk = tv / 2;
                    if (tk >= 64 || n_loc >= 36) break;
                    double w6 = fac2_w6j(j0, j1, k, jf, jb, tv, ln_factorial);
                    if (fabs(w6) > FAC2_EPS30) {
                        loc_a[n_loc] = k0; loc_b[n_loc] = kb; loc_d[n_loc] = k1; loc_m[n_loc] = tk;
                        n_loc++;
                    }
                }
            }
            if (n_loc == 0) continue;

            for (int ie = 0; ie < n_eg; ie++) {
                int kf_id = (int)ai_c_map[ie * km_stride + ki];
                if (kf_id < 0) continue;
                if (n_vrad_raw + (size_t)n_loc > vr_cap) {
                    while (n_vrad_raw + (size_t)n_loc > vr_cap) vr_cap *= 2;
                    vrad_keys = (uint64_t *)realloc(vrad_keys, vr_cap * sizeof(uint64_t));
                }
                for (int u = 0; u < n_loc; u++) {
                    vrad_keys[n_vrad_raw++] = fac2_pack_ai_vrad_key(
                        loc_a[u], loc_b[u], loc_d[u], kf_id, loc_m[u]
                    );
                }
            }
        }
        n_vrad = dedup_u64_inplace(vrad_keys, n_vrad_raw);
        size_t vr_alloc = (n_vrad > 0 ? n_vrad : 1);
        vr_a  = (int32_t *)malloc(vr_alloc * sizeof(int32_t));
        vr_b  = (int32_t *)malloc(vr_alloc * sizeof(int32_t));
        vr_d  = (int32_t *)malloc(vr_alloc * sizeof(int32_t));
        vr_kf = (int32_t *)malloc(vr_alloc * sizeof(int32_t));
        vr_m  = (int32_t *)malloc(vr_alloc * sizeof(int32_t));
        for (size_t i = 0; i < n_vrad; i++) {
            fac2_unpack_ai_vrad_key(vrad_keys[i], &vr_a[i], &vr_b[i], &vr_d[i], &vr_kf[i], &vr_m[i]);
        }
    }

    PyObject *eg_list = PyList_New(n_eg);
    for (int g = 0; g < n_eg; g++) PyList_SET_ITEM(eg_list, g, PyFloat_FromDouble(hdr.egrid[g]));

    PyObject *res = PyDict_New();
    PyObject *tmp;
    #define SET_I(kname, val) do { tmp = PyLong_FromLong((long)(val)); PyDict_SetItemString(res, kname, tmp); Py_DECREF(tmp); } while (0)
    #define SET_SZ(kname, val) do { tmp = PyLong_FromSize_t((size_t)(val)); PyDict_SetItemString(res, kname, tmp); Py_DECREF(tmp); } while (0)
    #define SET_B(kname, ptr, nbytes) do { tmp = PyBytes_FromStringAndSize((const char *)(ptr), (Py_ssize_t)(nbytes)); PyDict_SetItemString(res, kname, tmp); Py_DECREF(tmp); } while (0)

    SET_I("e_set", e_set);
    SET_I("n_eg", n_eg);
    SET_I("km_stride", km_stride);
    SET_I("n_m_breit", n_m_breit_ai);
    SET_SZ("n_c", n_c);
    SET_SZ("n_pk", n_pk_uniq);
    SET_SZ("n_bc_bsyk", n_bc_bsyk);
    SET_SZ("n_vrad", n_vrad);
    PyDict_SetItemString(res, "egrid_list", eg_list); Py_DECREF(eg_list);

    SET_B("c_kappa", c_kappa, n_c * sizeof(int32_t));
    SET_B("c_energy", c_energy, n_c * sizeof(double));
    SET_B("ai_c_id_map", ai_c_map, (size_t)n_eg * (size_t)km_stride * sizeof(int32_t));
    SET_B("pk_keys_raw", pk_keys, n_pk_uniq * sizeof(AI_PK_KEY));
    SET_B("pk_k0", pk_k0, n_pk_uniq * sizeof(int32_t));
    SET_B("pk_k1", pk_k1, n_pk_uniq * sizeof(int32_t));
    SET_B("pk_kb", pk_kb, n_pk_uniq * sizeof(int32_t));
    SET_B("pk_kappaf", pk_kf, n_pk_uniq * sizeof(int32_t));
    SET_B("pk_k", pk_k, n_pk_uniq * sizeof(int32_t));
    SET_B("bc_bsyk_lookup", bc_bsyk_luk ? (const void *)bc_bsyk_luk : (const void *)"", bc_luk_len * sizeof(int32_t));
    SET_B("bc_bsyk_b", bc_bsyk_b ? (const void *)bc_bsyk_b : (const void *)"", n_bc_bsyk * sizeof(int32_t));
    SET_B("bc_bsyk_c", bc_bsyk_c ? (const void *)bc_bsyk_c : (const void *)"", n_bc_bsyk * sizeof(int32_t));
    SET_B("bc_bsyk_m", bc_bsyk_m ? (const void *)bc_bsyk_m : (const void *)"", n_bc_bsyk * sizeof(int32_t));
    SET_B("vrad_keys", vrad_keys ? (const void *)vrad_keys : (const void *)"", n_vrad * sizeof(uint64_t));
    SET_B("vr_a", vr_a ? (const void *)vr_a : (const void *)"", n_vrad * sizeof(int32_t));
    SET_B("vr_b", vr_b ? (const void *)vr_b : (const void *)"", n_vrad * sizeof(int32_t));
    SET_B("vr_d", vr_d ? (const void *)vr_d : (const void *)"", n_vrad * sizeof(int32_t));
    SET_B("vr_kf", vr_kf ? (const void *)vr_kf : (const void *)"", n_vrad * sizeof(int32_t));
    SET_B("vr_m", vr_m ? (const void *)vr_m : (const void *)"", n_vrad * sizeof(int32_t));

    if (solve_lsode && n_c > 0) {
        SET_B("lsode_large", ls_large, n_c * (size_t)maxrp * sizeof(double));
        SET_B("lsode_small", ls_small, n_c * (size_t)maxrp * sizeof(double));
        SET_B("lsode_ilast", ls_ilast, n_c * sizeof(int32_t));
        SET_B("lsode_kv",    ls_kv,    n_c * sizeof(int32_t));
        SET_B("lsode_qr",    ls_qr,    n_c * sizeof(double));
    }

    #undef SET_I
    #undef SET_SZ
    #undef SET_B

    free(c_kappa); free(c_energy); free(ai_c_map); free(pk_keys);
    free(pk_k0); free(pk_k1); free(pk_kb); free(pk_kf); free(pk_k);
    free(bc_bsyk_luk); free(bc_bsyk_b); free(bc_bsyk_c); free(bc_bsyk_m);
    free(vrad_keys); free(vr_a); free(vr_b); free(vr_d); free(vr_kf); free(vr_m);
    free(ls_large); free(ls_small); free(ls_ilast); free(ls_kv); free(ls_qr);
    return res;
}

/*
 * build_ai_subband_from_gpu_pk(compact_tasks, n_eg, pk_keys_raw_bytes, ai_pk_bytes) -> w_blocks
 *   Assembles compact W[n_eg * nkappaf, nf, nb] per task in OpenMP using GPU-computed ai_pk table.
 */
static PyObject *py_build_ai_subband_from_gpu_pk(PyObject *self, PyObject *args) {
    sync_fac_omp_threads();
    PyObject *pairs_seq = NULL;
    int n_eg = 0;
    Py_buffer b_pkkeys, b_aipk;
    if (!PyArg_ParseTuple(args, "Oiy*y*", &pairs_seq, &n_eg, &b_pkkeys, &b_aipk)) return NULL;

    size_t n_pk_uniq = (size_t)b_pkkeys.len / sizeof(AI_PK_KEY);
    const AI_PK_KEY *pk_keys = (const AI_PK_KEY *)b_pkkeys.buf;
    const double *ai_pk_all = (const double *)b_aipk.buf;

    int nhams = 0;
    SHAMILTON *hams = GetSHamilton(&nhams);
    FB_COMPACT_TASK *tasks = NULL;
    int ntasks = 0;
    if (parse_fb_compact_tasks(pairs_seq, nhams, hams, &tasks, &ntasks) < 0) {
        PyBuffer_Release(&b_pkkeys); PyBuffer_Release(&b_aipk);
        return NULL;
    }

    size_t nt_alloc = (size_t)(ntasks > 0 ? ntasks : 1);
    ANGZ_DATUM **ads2 = (ANGZ_DATUM **)calloc(nt_alloc, sizeof(ANGZ_DATUM *));
    ANGZ_DATUM **ads1 = (ANGZ_DATUM **)calloc(nt_alloc, sizeof(ANGZ_DATUM *));
    int *ns2_arr  = (int *)calloc(nt_alloc, sizeof(int));
    int *ns1_arr  = (int *)calloc(nt_alloc, sizeof(int));
    int *j1_arr   = (int *)calloc(nt_alloc, sizeof(int));
    int *j2_arr   = (int *)calloc(nt_alloc, sizeof(int));
    int *jmin_arr = (int *)calloc(nt_alloc, sizeof(int));
    int *nkap_arr = (int *)calloc(nt_alloc, sizeof(int));

    for (int t = 0; t < ntasks; t++) {
        int p1 = 0, j1 = 0, p2 = 0, j2 = 0;
        DecodePJ(hams[tasks[t].ih_b].pj, &p1, &j1);
        DecodePJ(hams[tasks[t].ih_f].pj, &p2, &j2);
        j1_arr[t] = j1; j2_arr[t] = j2;
        jmin_arr[t] = abs(j1 - j2);
        nkap_arr[t] = 2 * (((j1 + j2) - jmin_arr[t]) / 2 + 1);
        /* Cached from prep_ai_subband_gpu_inputs -> fast lookup */
        ANGZ_DATUM *ad2 = NULL, *ad1 = NULL;
        ns2_arr[t] = AngularZxZFreeBoundStates(&ad2, tasks[t].ih_f, tasks[t].ih_b);
        ns1_arr[t] = AngularZFreeBoundStates(&ad1, tasks[t].ih_f, tasks[t].ih_b);
        ads2[t] = ad2; ads1[t] = ad1;
    }

    double **W_arr = (double **)calloc(nt_alloc, sizeof(double *));
    int *nz_arr = (int *)calloc(nt_alloc, sizeof(int));

    /* Pre-populate 1-electron AIRadial1E (OrbitalIndex + residual_array) sequentially before OMP */
    {
        double ai_pk0[MAXRRNE];
        for (int t = 0; t < ntasks; t++) {
            if (ns1_arr[t] <= 0 || !ads1[t] || !ads1[t]->angz) continue;
            int nf = tasks[t].nf, nb = tasks[t].nb, full_nb_b = tasks[t].full_nb_b;
            const int32_t *fr = tasks[t].f_rows, *br = tasks[t].b_rows;
            int jmin = jmin_arr[t], nkappaf = nkap_arr[t];
            ANGZ_DATUM *ad1 = ads1[t];
            for (int ir = 0; ir < nf; ir++) {
                size_t row_off = (size_t)fr[ir] * (size_t)full_nb_b;
                for (int jr = 0; jr < nb; jr++) {
                    ANGZ_ARY *ary = ad1->angz[row_off + (size_t)br[jr]];
                    if (!ary || ary->nz != 1 || !ary->az) continue;
                    ANGULAR_ZFB *zfb = (ANGULAR_ZFB *)ary->az;
                    int kb = zfb->kb;
                    int kappaf = GetOrbital(kb)->kappa;
                    int jf = 0, klf = 0;
                    GetJLFromKappa(kappaf, &jf, &klf);
                    int ij = jf - jmin;
                    int ik = klf - jf;
                    int ip_idx = (ik == -1) ? ij : (ij + 1);
                    if (ij < 0 || ip_idx < 0 || ip_idx >= nkappaf) continue;
                    AIRadial1E(ai_pk0, kb, kappaf, 0.0);
                }
            }
        }
    }

#pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < ntasks; t++) {
        int nf = tasks[t].nf, nb = tasks[t].nb, full_nb_b = tasks[t].full_nb_b;
        const int32_t *fr = tasks[t].f_rows, *br = tasks[t].b_rows;
        int j1 = j1_arr[t], j2 = j2_arr[t], jmin = jmin_arr[t], nkappaf = nkap_arr[t];
        size_t plane = (size_t)nf * (size_t)nb;
        size_t n_planes = (size_t)n_eg * (size_t)nkappaf;

        double *W = (double *)calloc(n_planes * plane, sizeof(double));
        if (!W) continue;
        int any_nz = 0;

        if (ns2_arr[t] > 0 && ads2[t] && ads2[t]->angz && n_pk_uniq > 0) {
            ANGZ_DATUM *ad2 = ads2[t];
            for (int ir = 0; ir < nf; ir++) {
                size_t row_off = (size_t)fr[ir] * (size_t)full_nb_b;
                size_t dst_row = (size_t)ir * (size_t)nb;
                for (int jr = 0; jr < nb; jr++) {
                    ANGZ_ARY *ary = ad2->angz[row_off + (size_t)br[jr]];
                    if (!ary || ary->nz <= 0 || !ary->az) continue;
                    ANGULAR_ZxZMIX *ang_sub = (ANGULAR_ZxZMIX *)ary->az;
                    size_t cell = dst_row + (size_t)jr;
                    for (int m = 0; m < ary->nz; m++) {
                        int jf = ang_sub[m].k0, kb = ang_sub[m].k1;
                        int k0 = ang_sub[m].k2, k1 = ang_sub[m].k3;
                        double coeff = ang_sub[m].coeff;
                        int klfp = GetLFromKappa(GetOrbital(kb)->kappa)
                                 + GetLFromKappa(GetOrbital(k0)->kappa)
                                 + GetLFromKappa(GetOrbital(k1)->kappa);
                        int ij = jf - jmin;
                        if (ij < 0 || ij >= nkappaf) continue;
                        for (int ik = -1; ik <= 1; ik += 2) {
                            int klf = jf + ik;
                            if (klf < 0 || IsOdd((klfp + klf) / 2)) continue;
                            int kappaf = GetKappaFromJL(jf, klf);
                            AI_PK_KEY key = { ang_sub[m].k, k0, k1, kb, kappaf };
                            AI_PK_KEY *found = (AI_PK_KEY *)bsearch(&key, pk_keys, n_pk_uniq, sizeof(AI_PK_KEY), cmp_ai_pk_key);
                            if (!found) continue;
                            const double *ai_pk = ai_pk_all + (size_t)(found - pk_keys) * (size_t)n_eg;
                            int ip_idx = (ik == -1) ? ij : (ij + 1);
                            if (ip_idx < 0 || ip_idx >= nkappaf) continue;
                            for (int g = 0; g < n_eg; g++) {
                                W[((size_t)g * (size_t)nkappaf + (size_t)ip_idx) * plane + cell] += ai_pk[g] * coeff;
                            }
                            any_nz = 1;
                        }
                    }
                }
            }
        }

        if (ns1_arr[t] > 0 && ads1[t] && ads1[t]->angz) {
            ANGZ_DATUM *ad1 = ads1[t];
            double ai_pk0[MAXRRNE];
            for (int ir = 0; ir < nf; ir++) {
                size_t row_off = (size_t)fr[ir] * (size_t)full_nb_b;
                size_t dst_row = (size_t)ir * (size_t)nb;
                for (int jr = 0; jr < nb; jr++) {
                    ANGZ_ARY *ary = ad1->angz[row_off + (size_t)br[jr]];
                    if (!ary || ary->nz != 1 || !ary->az) continue;
                    ANGULAR_ZFB *zfb = (ANGULAR_ZFB *)ary->az;
                    int kb = zfb->kb;
                    double coeff = zfb->coeff;
                    int kappaf = GetOrbital(kb)->kappa;
                    int jf = 0, klf = 0;
                    GetJLFromKappa(kappaf, &jf, &klf);
                    int ij = jf - jmin;
                    int ik = klf - jf;
                    int ip_idx = (ik == -1) ? ij : (ij + 1);
                    if (ij < 0 || ip_idx < 0 || ip_idx >= nkappaf) continue;
                    AIRadial1E(ai_pk0, kb, kappaf, 0.0);
                    double sgn = 1.0;
                    if (j2 > j1) { if (IsEven(ij / 2)) sgn = -1.0; }
                    else { if (IsOdd(ij / 2)) sgn = -1.0; }
                    double sc = sgn * coeff;
                    size_t cell = dst_row + (size_t)jr;
                    for (int g = 0; g < n_eg; g++) {
                        W[((size_t)g * (size_t)nkappaf + (size_t)ip_idx) * plane + cell] += ai_pk0[g] * sc;
                    }
                    any_nz = 1;
                }
            }
        }

        if (any_nz) { W_arr[t] = W; nz_arr[t] = 1; }
        else { free(W); }
    }

    PyBuffer_Release(&b_pkkeys);
    PyBuffer_Release(&b_aipk);

    PyObject *blocks = PyList_New(0);
    for (int t = 0; t < ntasks; t++) {
        if (!nz_arr[t] || !W_arr[t]) continue;
        size_t n_planes = (size_t)n_eg * (size_t)nkap_arr[t];
        size_t plane = (size_t)tasks[t].nf * (size_t)tasks[t].nb;
        PyObject *wbytes = PyBytes_FromStringAndSize(
            (const char *)W_arr[t], (Py_ssize_t)(n_planes * plane * sizeof(double))
        );
        free(W_arr[t]); W_arr[t] = NULL;
        PyObject *item = Py_BuildValue(
            "(iiiiiiiO)",
            tasks[t].ih_f, tasks[t].ih_b, tasks[t].nf, tasks[t].nb,
            nkap_arr[t], j1_arr[t], j2_arr[t], wbytes
        );
        Py_DECREF(wbytes);
        PyList_Append(blocks, item);
        Py_DECREF(item);
    }

    free(W_arr); free(nz_arr);
    free(ads2); free(ads1); free(ns2_arr); free(ns1_arr);
    free(j1_arr); free(j2_arr); free(jmin_arr); free(nkap_arr);
    free_fb_compact_tasks(tasks, ntasks);
    return blocks;
}

static PyObject *make_fallback_dict(void) {
    PyObject *d = PyDict_New();
    if (!d) return NULL;
    PyDict_SetItemString(d, "fallback", Py_True);
    return d;
}

/*
 * Shared GPU preparation helper for RR and CI subbands using relativistic Bessel E1
 * MultipoleRadialFR (RRRadialQkTable(..., -1)). Returns {"fallback": True} when any
 * non-default FAC option (hydrogenic cutoff, UTA, non-E1 top-up) requires CPU fallback.
 */
static PyObject *build_rr_qktable_gpu_dict(
    PyObject *pairs_seq, int nele, int solve_lsode, int include_kb_arr, int *out_fallback
) {
    *out_fallback = 0;
    RR_HEADER rr_hdr;
    memset(&rr_hdr, 0, sizeof(rr_hdr));
    PrepRRHeader(&rr_hdr, nele, -1);
    int n_te = rr_hdr.n_tegrid;
    int n_eg = rr_hdr.n_egrid;
    int n_usr = rr_hdr.n_usr;
    double *aw_ptr = NULL;
    int n_aw = GetAWGrid(&aw_ptr);
    int gauge = GetTransitionGauge();

    if (n_te <= 0 || n_te > FAC2_MAXNTE || !rr_hdr.tegrid || rr_hdr.tegrid[0] < 0.0 ||
        n_eg <= 0 || n_eg > 32 || !rr_hdr.egrid ||
        n_aw <= 0 || n_aw > 16 || !aw_ptr ||
        (gauge != FAC2_G_COULOMB && gauge != FAC2_G_BABUSHKIN)) {
        *out_fallback = 1;
        return make_fallback_dict();
    }
    int is_uta_aw = (n_aw == 1 && aw_ptr[0] < 1.0e-4) ? 1 : 0;

    int nh = 0, klh = 0;
    GetHydrogenicNL(&nh, &klh, NULL, NULL);
    int n_bounds = GetNumBounds();
    if (n_bounds <= 0) {
        *out_fallback = 1;
        return make_fallback_dict();
    }

    int nhams = 0;
    SHAMILTON *hams = GetSHamilton(&nhams);
    FB_COMPACT_TASK *tasks = NULL;
    int ntasks = 0;
    if (parse_fb_compact_tasks(pairs_seq, nhams, hams, &tasks, &ntasks) < 0) return NULL;

    ANGZ_DATUM **ads = (ANGZ_DATUM **)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(ANGZ_DATUM *));
    int *ns_arr = (int *)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(int));
    if (!ads || !ns_arr) {
        free(ads); free(ns_arr);
        free_fb_compact_tasks(tasks, ntasks);
        return PyErr_NoMemory();
    }

#pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < ntasks; t++) {
        ANGZ_DATUM *ad = NULL;
        int ns = AngularZFreeBoundStates(&ad, tasks[t].ih_f, tasks[t].ih_b);
        ads[t] = ad;
        ns_arr[t] = ns;
    }

    int **task_kbs = (int **)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(int *));
    int *task_norb = (int *)calloc((size_t)(ntasks > 0 ? ntasks : 1), sizeof(int));
    size_t qk_cap = 256, n_qk = 0;
    RR_QK_KEY *qk_keys = (RR_QK_KEY *)malloc(qk_cap * sizeof(RR_QK_KEY));
    if (!task_kbs || !task_norb || !qk_keys) {
        free(task_kbs); free(task_norb); free(qk_keys);
        free(ads); free(ns_arr);
        free_fb_compact_tasks(tasks, ntasks);
        return PyErr_NoMemory();
    }

    int hyd_fallback = 0;
    for (int t = 0; t < ntasks && !hyd_fallback; t++) {
        if (ns_arr[t] <= 0 || !ads[t] || !ads[t]->angz) continue;
        ANGZ_DATUM *ad = ads[t];
        int nf = tasks[t].nf, nb = tasks[t].nb, full_nb_b = tasks[t].full_nb_b;
        const int32_t *fr = tasks[t].f_rows;
        const int32_t *br = tasks[t].b_rows;
        int kb_cap = 32, n_orb = 0;
        int *kb_list = (int *)malloc((size_t)kb_cap * sizeof(int));
        if (!kb_list) {
            for (int u = 0; u < t; u++) free(task_kbs[u]);
            free(task_kbs); free(task_norb); free(qk_keys);
            free(ads); free(ns_arr);
            free_fb_compact_tasks(tasks, ntasks);
            return PyErr_NoMemory();
        }
        for (int ir = 0; ir < nf && !hyd_fallback; ir++) {
            size_t row_off = (size_t)fr[ir] * (size_t)full_nb_b;
            for (int jr = 0; jr < nb; jr++) {
                ANGZ_ARY *ary = ad->angz[row_off + (size_t)br[jr]];
                if (!ary || ary->nz != 1 || !ary->az) continue;
                int kb = ((ANGULAR_ZFB *)ary->az)->kb;
                int found = 0;
                for (int u = 0; u < n_orb; u++) {
                    if (kb_list[u] == kb) { found = 1; break; }
                }
                if (!found) {
                    ORBITAL *orb = (kb >= 0 && kb < n_bounds) ? GetOrbital(kb) : NULL;
                    if (!orb || orb->n <= 0 || orb->n > nh || (GetLFromKappa(orb->kappa) / 2) > klh) {
                        hyd_fallback = 1;
                        break;
                    }
                    if (n_orb >= kb_cap) {
                        kb_cap *= 2;
                        kb_list = (int *)realloc(kb_list, (size_t)kb_cap * sizeof(int));
                    }
                    kb_list[n_orb++] = kb;
                }
            }
        }
        if (hyd_fallback || n_orb == 0) {
            free(kb_list);
            continue;
        }
        task_kbs[t] = kb_list;
        task_norb[t] = n_orb;
        for (int p = 0; p < n_orb; p++) {
            int jp = GetJFromKappa(GetOrbital(kb_list[p])->kappa);
            for (int q = 0; q <= p; q++) {
                int jq = GetJFromKappa(GetOrbital(kb_list[q])->kappa);
                if (jp != jq) continue;
                if (n_qk >= qk_cap) {
                    qk_cap *= 2;
                    qk_keys = (RR_QK_KEY *)realloc(qk_keys, qk_cap * sizeof(RR_QK_KEY));
                }
                qk_keys[n_qk].kb_p = kb_list[p];
                qk_keys[n_qk].kb_q = kb_list[q];
                n_qk++;
            }
        }
    }

    if (hyd_fallback) {
        for (int t = 0; t < ntasks; t++) free(task_kbs[t]);
        free(task_kbs); free(task_norb); free(qk_keys);
        free(ads); free(ns_arr);
        free_fb_compact_tasks(tasks, ntasks);
        *out_fallback = 1;
        return make_fallback_dict();
    }

    size_t n_qk_uniq = 0;
    if (n_qk > 0) {
        qsort(qk_keys, n_qk, sizeof(RR_QK_KEY), cmp_rr_qk_key);
        n_qk_uniq = 1;
        for (size_t i = 1; i < n_qk; i++) {
            if (cmp_rr_qk_key(&qk_keys[i], &qk_keys[n_qk_uniq - 1]) != 0) {
                qk_keys[n_qk_uniq++] = qk_keys[i];
            }
        }
    }

    /* Enumerate unique E1 continuum kappaf values across active bound orbitals */
    size_t kap_cap = 64, n_kap_raw = 0;
    int *kap_keys = (int *)malloc(kap_cap * sizeof(int));
    for (size_t i = 0; i < n_qk_uniq; i++) {
        int jb0 = 0, klb02 = 0;
        GetJLFromKappa(GetOrbital(qk_keys[i].kb_p)->kappa, &jb0, &klb02);
        for (int jf = jb0 - 2; jf <= jb0 + 2; jf += 2) {
            for (int klf = jf - 1; klf <= jf + 1; klf += 2) {
                if (jf <= 0 || klf < 0 || IsOdd((klb02 + klf + 2) / 2)) continue;
                int kappaf = GetKappaFromJL(jf, klf);
                if (n_kap_raw >= kap_cap) {
                    kap_cap *= 2;
                    kap_keys = (int *)realloc(kap_keys, kap_cap * sizeof(int));
                }
                kap_keys[n_kap_raw++] = kappaf;
            }
        }
    }
    size_t n_kap_uniq = 0;
    if (n_kap_raw > 0) {
        qsort(kap_keys, n_kap_raw, sizeof(int), cmp_int_asc);
        n_kap_uniq = 1;
        for (size_t i = 1; i < n_kap_raw; i++) {
            if (kap_keys[i] != kap_keys[n_kap_uniq - 1]) {
                kap_keys[n_kap_uniq++] = kap_keys[i];
            }
        }
    }

    size_t n_c = n_kap_uniq * (size_t)n_eg;
    size_t c_alloc = (n_c > 0 ? n_c : 1);
    int32_t *c_kappa = (int32_t *)malloc(c_alloc * sizeof(int32_t));
    double *c_energy = (double *)malloc(c_alloc * sizeof(double));
    for (int ie = 0; ie < n_eg; ie++) {
        for (size_t ik = 0; ik < n_kap_uniq; ik++) {
            size_t cid = (size_t)ie * n_kap_uniq + ik;
            c_kappa[cid] = (int32_t)kap_keys[ik];
            c_energy[cid] = rr_hdr.egrid[ie];
        }
    }

    int maxrp = RadialPotential()->maxrp;
    double *ls_large = NULL, *ls_small = NULL, *ls_qr = NULL;
    int32_t *ls_ilast = NULL, *ls_kv = NULL;
    if (solve_lsode && n_c > 0) {
        ls_large = (double *)calloc(n_c * (size_t)maxrp, sizeof(double));
        ls_small = (double *)calloc(n_c * (size_t)maxrp, sizeof(double));
        ls_qr    = (double *)calloc(n_c, sizeof(double));
        ls_ilast = (int32_t *)calloc(n_c, sizeof(int32_t));
        ls_kv    = (int32_t *)calloc(n_c, sizeof(int32_t));
#pragma omp parallel for schedule(dynamic)
        for (size_t c = 0; c < n_c; c++) {
            OrbitalIndex(0, (int)c_kappa[c], c_energy[c]);
        }
        for (size_t c = 0; c < n_c; c++) {
            int oi = OrbitalIndex(0, (int)c_kappa[c], c_energy[c]);
            ORBITAL *orb = GetOrbitalSolved(oi);
            if (orb && orb->wfun) {
                memcpy(ls_large + c * (size_t)maxrp, orb->wfun, (size_t)maxrp * sizeof(double));
                memcpy(ls_small + c * (size_t)maxrp, orb->wfun + maxrp, (size_t)maxrp * sizeof(double));
                ls_ilast[c] = (int32_t)orb->ilast;
                ls_kv[c] = (int32_t)orb->kv;
                ls_qr[c] = orb->qr_norm;
            }
        }
    }

    /* Deduplicate (kb, cid) bound-free E1 multipole radial integrals */
    size_t mp_luk_len = (size_t)n_bounds * c_alloc;
    int32_t *mp_lookup = (int32_t *)malloc(mp_luk_len * sizeof(int32_t));
    for (size_t i = 0; i < mp_luk_len; i++) mp_lookup[i] = -1;

    size_t mp_cap = 256, n_mp = 0;
    int32_t *mp_kb  = (int32_t *)malloc(mp_cap * sizeof(int32_t));
    int32_t *mp_cid = (int32_t *)malloc(mp_cap * sizeof(int32_t));

    size_t qk_alloc = (n_qk_uniq > 0 ? n_qk_uniq : 1);
    double  *qk_pref = (double *)calloc(qk_alloc, sizeof(double));
    int32_t *qk_nch  = (int32_t *)calloc(qk_alloc, sizeof(int32_t));
    size_t mp_idx_len = qk_alloc * 3 * (size_t)n_eg;
    int32_t *qk_mp_p = (int32_t *)malloc(mp_idx_len * sizeof(int32_t));
    int32_t *qk_mp_q = (int32_t *)malloc(mp_idx_len * sizeof(int32_t));
    for (size_t i = 0; i < mp_idx_len; i++) {
        qk_mp_p[i] = -1;
        qk_mp_q[i] = -1;
    }

    for (size_t i = 0; i < n_qk_uniq; i++) {
        int k0 = qk_keys[i].kb_p;
        int k1 = qk_keys[i].kb_q;
        int jb0 = 0, klb02 = 0;
        GetJLFromKappa(GetOrbital(k0)->kappa, &jb0, &klb02);
        qk_pref[i] = 2.0 / (3.0 * (jb0 + 1.0));
        int nch = 0;
        for (int jf = jb0 - 2; jf <= jb0 + 2; jf += 2) {
            for (int klf = jf - 1; klf <= jf + 1; klf += 2) {
                if (jf <= 0 || klf < 0 || IsOdd((klb02 + klf + 2) / 2)) continue;
                if (nch >= 3) break;
                int kappaf = GetKappaFromJL(jf, klf);
                int *found_k = (int *)bsearch(&kappaf, kap_keys, n_kap_uniq, sizeof(int), cmp_int_asc);
                if (!found_k) continue;
                size_t ik = (size_t)(found_k - kap_keys);
                for (int ie = 0; ie < n_eg; ie++) {
                    size_t cid = (size_t)ie * n_kap_uniq + ik;
                    int sl0 = mp_lookup[(size_t)k0 * n_c + cid];
                    if (sl0 < 0) {
                        if (n_mp >= mp_cap) {
                            mp_cap *= 2;
                            mp_kb  = (int32_t *)realloc(mp_kb,  mp_cap * sizeof(int32_t));
                            mp_cid = (int32_t *)realloc(mp_cid, mp_cap * sizeof(int32_t));
                        }
                        sl0 = (int)n_mp++;
                        mp_kb[sl0] = (int32_t)k0;
                        mp_cid[sl0] = (int32_t)cid;
                        mp_lookup[(size_t)k0 * n_c + cid] = sl0;
                    }
                    int sl1 = sl0;
                    if (k1 != k0) {
                        sl1 = mp_lookup[(size_t)k1 * n_c + cid];
                        if (sl1 < 0) {
                            if (n_mp >= mp_cap) {
                                mp_cap *= 2;
                                mp_kb  = (int32_t *)realloc(mp_kb,  mp_cap * sizeof(int32_t));
                                mp_cid = (int32_t *)realloc(mp_cid, mp_cap * sizeof(int32_t));
                            }
                            sl1 = (int)n_mp++;
                            mp_kb[sl1] = (int32_t)k1;
                            mp_cid[sl1] = (int32_t)cid;
                            mp_lookup[(size_t)k1 * n_c + cid] = sl1;
                        }
                    }
                    size_t off = (i * 3 + (size_t)nch) * (size_t)n_eg + (size_t)ie;
                    qk_mp_p[off] = sl0;
                    qk_mp_q[off] = sl1;
                }
                nch++;
            }
        }
        qk_nch[i] = nch;
    }
    free(mp_lookup);
    free(kap_keys);

    /* Pack compact Z blocks with flat int32 indices into rqe_uniq[0..n_qk_uniq-1] */
    PyObject *blocks = PyList_New(0);
    for (int t = 0; t < ntasks; t++) {
        int n_orb = task_norb[t];
        if (n_orb <= 0) continue;
        int *kb_list = task_kbs[t];
        ANGZ_DATUM *ad = ads[t];
        int nf = tasks[t].nf, nb = tasks[t].nb, full_nb_b = tasks[t].full_nb_b;
        const int32_t *fr = tasks[t].f_rows;
        const int32_t *br = tasks[t].b_rows;
        size_t plane = (size_t)nf * (size_t)nb;

        double  *Z       = (double *)calloc((size_t)n_orb * plane, sizeof(double));
        int32_t *kb_arr  = include_kb_arr ? (int32_t *)malloc((size_t)n_orb * sizeof(int32_t)) : NULL;
        int32_t *n_arr   = (int32_t *)malloc((size_t)n_orb * sizeof(int32_t));
        int32_t *kl_arr  = (int32_t *)malloc((size_t)n_orb * sizeof(int32_t));
        int32_t *j2_arr  = (int32_t *)malloc((size_t)n_orb * sizeof(int32_t));
        double  *eb0_arr = (double *)malloc((size_t)n_orb * sizeof(double));

        for (int ir = 0; ir < nf; ir++) {
            size_t row_off = (size_t)fr[ir] * (size_t)full_nb_b;
            size_t dst_row = (size_t)ir * (size_t)nb;
            for (int jr = 0; jr < nb; jr++) {
                ANGZ_ARY *ary = ad->angz[row_off + (size_t)br[jr]];
                if (!ary || ary->nz != 1 || !ary->az) continue;
                ANGULAR_ZFB *ang_sub = (ANGULAR_ZFB *)ary->az;
                int kb = ang_sub->kb;
                for (int u = 0; u < n_orb; u++) {
                    if (kb_list[u] == kb) {
                        Z[(size_t)u * plane + dst_row + (size_t)jr] = ang_sub->coeff;
                        break;
                    }
                }
            }
        }

        for (int p = 0; p < n_orb; p++) {
            ORBITAL *orb = GetOrbital(kb_list[p]);
            int jb = 0, klb = 0;
            GetJLFromKappa(orb->kappa, &jb, &klb);
            if (kb_arr) kb_arr[p] = (int32_t)kb_list[p];
            n_arr[p]   = (int32_t)orb->n;
            kl_arr[p]  = (int32_t)(klb / 2);
            j2_arr[p]  = (int32_t)jb;
            eb0_arr[p] = -(orb->energy);
        }

        size_t max_pairs = (size_t)n_orb * (size_t)(n_orb + 1) / 2;
        int32_t *pair_p  = (int32_t *)malloc((max_pairs > 0 ? max_pairs : 1) * sizeof(int32_t));
        int32_t *pair_q  = (int32_t *)malloc((max_pairs > 0 ? max_pairs : 1) * sizeof(int32_t));
        int32_t *pair_qk = (int32_t *)malloc((max_pairs > 0 ? max_pairs : 1) * sizeof(int32_t));
        int n_pairs = 0;
        for (int p = 0; p < n_orb; p++) {
            for (int q = 0; q <= p; q++) {
                if (j2_arr[p] != j2_arr[q]) continue;
                RR_QK_KEY key = { kb_list[p], kb_list[q] };
                RR_QK_KEY *found = (RR_QK_KEY *)bsearch(&key, qk_keys, n_qk_uniq, sizeof(RR_QK_KEY), cmp_rr_qk_key);
                if (!found) continue;
                pair_p[n_pairs]  = (int32_t)p;
                pair_q[n_pairs]  = (int32_t)q;
                pair_qk[n_pairs] = (int32_t)(found - qk_keys);
                n_pairs++;
            }
        }

        PyObject *b_n   = PyBytes_FromStringAndSize((const char *)n_arr,   (Py_ssize_t)((size_t)n_orb * sizeof(int32_t)));
        PyObject *b_kl  = PyBytes_FromStringAndSize((const char *)kl_arr,  (Py_ssize_t)((size_t)n_orb * sizeof(int32_t)));
        PyObject *b_j2  = PyBytes_FromStringAndSize((const char *)j2_arr,  (Py_ssize_t)((size_t)n_orb * sizeof(int32_t)));
        PyObject *b_eb0 = PyBytes_FromStringAndSize((const char *)eb0_arr, (Py_ssize_t)((size_t)n_orb * sizeof(double)));
        PyObject *b_Z   = PyBytes_FromStringAndSize((const char *)Z,       (Py_ssize_t)((size_t)n_orb * plane * sizeof(double)));
        PyObject *b_pp  = PyBytes_FromStringAndSize((const char *)pair_p,  (Py_ssize_t)((size_t)n_pairs * sizeof(int32_t)));
        PyObject *b_pq  = PyBytes_FromStringAndSize((const char *)pair_q,  (Py_ssize_t)((size_t)n_pairs * sizeof(int32_t)));
        PyObject *b_pqk = PyBytes_FromStringAndSize((const char *)pair_qk, (Py_ssize_t)((size_t)n_pairs * sizeof(int32_t)));

        PyObject *blk = PyDict_New();
        PyObject *tv;
        #define BSET_I(kname, val) do { tv = PyLong_FromLong((long)(val)); PyDict_SetItemString(blk, kname, tv); Py_DECREF(tv); } while (0)
        BSET_I("ih_f", tasks[t].ih_f);
        BSET_I("ih_b", tasks[t].ih_b);
        BSET_I("nf", nf);
        BSET_I("nb", nb);
        BSET_I("n_orb", n_orb);
        BSET_I("n_pairs", n_pairs);
        #undef BSET_I
        PyDict_SetItemString(blk, "n_arr", b_n);               Py_DECREF(b_n);
        PyDict_SetItemString(blk, "kl_arr", b_kl);             Py_DECREF(b_kl);
        PyDict_SetItemString(blk, "j2_arr", b_j2);             Py_DECREF(b_j2);
        PyDict_SetItemString(blk, "eb0_arr", b_eb0);           Py_DECREF(b_eb0);
        PyDict_SetItemString(blk, "Z_bytes", b_Z);             Py_DECREF(b_Z);
        PyDict_SetItemString(blk, "pair_p_bytes", b_pp);       Py_DECREF(b_pp);
        PyDict_SetItemString(blk, "pair_q_bytes", b_pq);       Py_DECREF(b_pq);
        PyDict_SetItemString(blk, "pair_qk_idx_bytes", b_pqk); Py_DECREF(b_pqk);
        if (include_kb_arr && kb_arr) {
            PyObject *b_kb = PyBytes_FromStringAndSize((const char *)kb_arr, (Py_ssize_t)((size_t)n_orb * sizeof(int32_t)));
            PyDict_SetItemString(blk, "kb_arr", b_kb);
            Py_DECREF(b_kb);
        }
        PyList_Append(blocks, blk);
        Py_DECREF(blk);

        free(Z); free(kb_arr); free(n_arr); free(kl_arr); free(j2_arr); free(eb0_arr);
        free(pair_p); free(pair_q); free(pair_qk);
    }

    for (int t = 0; t < ntasks; t++) free(task_kbs[t]);
    free(task_kbs); free(task_norb); free(qk_keys);
    free(ads); free(ns_arr);
    free_fb_compact_tasks(tasks, ntasks);

    PyObject *te_list  = PyList_New(n_te);
    PyObject *eg_list  = PyList_New(n_eg);
    PyObject *usr_list = PyList_New(n_usr);
    for (int i = 0; i < n_te; i++)  PyList_SET_ITEM(te_list,  i, PyFloat_FromDouble(rr_hdr.tegrid[i]));
    for (int i = 0; i < n_eg; i++)  PyList_SET_ITEM(eg_list,  i, PyFloat_FromDouble(rr_hdr.egrid[i]));
    for (int i = 0; i < n_usr; i++) PyList_SET_ITEM(usr_list, i, PyFloat_FromDouble(rr_hdr.usr_egrid[i]));

    PyObject *res = PyDict_New();
    PyObject *tmp;
    #define SET_I(kname, val) do { tmp = PyLong_FromLong((long)(val)); PyDict_SetItemString(res, kname, tmp); Py_DECREF(tmp); } while (0)
    #define SET_SZ(kname, val) do { tmp = PyLong_FromSize_t((size_t)(val)); PyDict_SetItemString(res, kname, tmp); Py_DECREF(tmp); } while (0)
    #define SET_B(kname, ptr, nbytes) do { tmp = PyBytes_FromStringAndSize((const char *)(ptr), (Py_ssize_t)(nbytes)); PyDict_SetItemString(res, kname, tmp); Py_DECREF(tmp); } while (0)

    PyDict_SetItemString(res, "fallback", Py_False);
    SET_I("gauge", gauge);
    SET_I("n_aw", n_aw);
    SET_I("is_uta_aw", is_uta_aw);
    SET_I("n_te", n_te);
    SET_I("n_eg", n_eg);
    SET_I("n_usr", n_usr);
    SET_I("egrid_type", rr_hdr.egrid_type);
    SET_I("usr_egrid_type", rr_hdr.usr_egrid_type);
    SET_SZ("n_c", n_c);
    SET_SZ("n_mp", n_mp);
    SET_SZ("n_qk_uniq", n_qk_uniq);

    PyDict_SetItemString(res, "tegrid_list", te_list);     Py_DECREF(te_list);
    PyDict_SetItemString(res, "egrid_list", eg_list);       Py_DECREF(eg_list);
    PyDict_SetItemString(res, "usr_egrid_list", usr_list); Py_DECREF(usr_list);
    PyDict_SetItemString(res, "blocks", blocks);           Py_DECREF(blocks);

    SET_B("awgrid_bytes", aw_ptr, (size_t)n_aw * sizeof(double));
    SET_B("c_kappa", c_kappa, n_c * sizeof(int32_t));
    SET_B("c_energy", c_energy, n_c * sizeof(double));
    SET_B("mp_kb", mp_kb, n_mp * sizeof(int32_t));
    SET_B("mp_cid", mp_cid, n_mp * sizeof(int32_t));
    SET_B("qk_pref", qk_pref, n_qk_uniq * sizeof(double));
    SET_B("qk_nch", qk_nch, n_qk_uniq * sizeof(int32_t));
    SET_B("qk_mp_p", qk_mp_p, n_qk_uniq * 3 * (size_t)n_eg * sizeof(int32_t));
    SET_B("qk_mp_q", qk_mp_q, n_qk_uniq * 3 * (size_t)n_eg * sizeof(int32_t));

    if (solve_lsode && n_c > 0) {
        SET_B("lsode_large", ls_large, n_c * (size_t)maxrp * sizeof(double));
        SET_B("lsode_small", ls_small, n_c * (size_t)maxrp * sizeof(double));
        SET_B("lsode_ilast", ls_ilast, n_c * sizeof(int32_t));
        SET_B("lsode_kv",    ls_kv,    n_c * sizeof(int32_t));
        SET_B("lsode_qr",    ls_qr,    n_c * sizeof(double));
    }

    #undef SET_I
    #undef SET_SZ
    #undef SET_B

    free(c_kappa); free(c_energy);
    free(mp_kb); free(mp_cid);
    free(qk_pref); free(qk_nch); free(qk_mp_p); free(qk_mp_q);
    free(ls_large); free(ls_small); free(ls_ilast); free(ls_kv); free(ls_qr);
    return res;
}

/*
 * prep_rr_subband_gpu_inputs(compact_tasks, multipole, emin_ha, emax_ha, emax0_ha, k_pairs, nele, solve_lsode)
 *   Sets up RR subband grids and prepares unique E1 bound-free continuum/multipole tasks for GPU.
 */
static PyObject *py_prep_rr_subband_gpu_inputs(PyObject *self, PyObject *args) {
    PyObject *pairs_seq = NULL;
    int multipole = -1, k_pairs = 0, nele = 0, solve_lsode = 0;
    double emin_ha = 0.0, emax_ha = 0.0, emax0_ha = 0.0;
    if (!PyArg_ParseTuple(
            args, "Oidddiii",
            &pairs_seq, &multipole, &emin_ha, &emax_ha, &emax0_ha, &k_pairs, &nele, &solve_lsode
        )) {
        return NULL;
    }
    if (multipole != -1) {
        return make_fallback_dict();
    }

    RR_HEADER hdr0;
    memset(&hdr0, 0, sizeof(hdr0));
    PrepRRHeader(&hdr0, nele, multipole);
    int te_set = (hdr0.n_tegrid > 0 && hdr0.tegrid && hdr0.tegrid[0] >= 0.0) ? 1 : 0;
    int e_set = (hdr0.n_egrid > 0 && hdr0.egrid && hdr0.egrid[0] >= 0.0) ? 1 : 0;
    int usr_set = (hdr0.n_usr > 0 && hdr0.usr_egrid && hdr0.usr_egrid[0] >= 0.0) ? 1 : 0;

    double e_rel = (emax_ha - emin_ha) / (0.5 * (emin_ha + emax_ha));
    if (!te_set) {
        if (e_rel < 0.1) {
            SetRRTEGrid(1, 0.5 * (emin_ha + emax_ha), emax_ha);
        } else if (e_rel < 0.5) {
            SetRRTEGrid(2, emin_ha, emax_ha);
        } else {
            int n_te = (k_pairs == 2) ? 2 : ((hdr0.n_tegrid > 0) ? hdr0.n_tegrid : 3);
            SetRRTEGrid(n_te, emin_ha, emax_ha);
        }
    }

    FreeMultipoleArray();
    double awmin = emin_ha * FINE_STRUCTURE_CONST;
    double awmax = emax_ha * FINE_STRUCTURE_CONST;
    if (e_rel < 0.1) {
        SetAWGrid(1, 0.5 * (awmin + awmax), awmax);
    } else if (e_rel < 0.5) {
        SetAWGrid(2, awmin, awmax);
    } else {
        SetAWGrid(3, awmin, awmax);
    }

    PrepRREGrids(0.5 * (emin_ha + emax_ha), emax0_ha);

    RR_HEADER hdr;
    memset(&hdr, 0, sizeof(hdr));
    PrepRRHeader(&hdr, nele, multipole);
    int qk_mode_eff = (hdr.qk_mode == QK_FIT && hdr.n_egrid <= 3) ? QK_EXACT : hdr.qk_mode;

    int was_fallback = 0;
    PyObject *res = build_rr_qktable_gpu_dict(pairs_seq, nele, solve_lsode, 0, &was_fallback);
    if (!res) return NULL;
    if (was_fallback) {
        if (!te_set && !e_set && !usr_set) {
            ReinitRecombination(1);
        }
        return res;
    }

    PyObject *tv;
    #define RSET_I(kname, val) do { tv = PyLong_FromLong((long)(val)); PyDict_SetItemString(res, kname, tv); Py_DECREF(tv); } while (0)
    RSET_I("qk_mode_eff", qk_mode_eff);
    RSET_I("te_set", te_set);
    RSET_I("e_set", e_set);
    RSET_I("usr_set", usr_set);
    #undef RSET_I
    return res;
}

/*
 * prep_ci_subband_gpu_inputs(compact_tasks, emin_ha, emax_ha, emax0_ha, k_pairs, nele, solve_lsode)
 *   Sets up CI + RR subband grids and prepares unique E1 bound-free continuum/multipole tasks for GPU.
 */
static PyObject *py_prep_ci_subband_gpu_inputs(PyObject *self, PyObject *args) {
    PyObject *pairs_seq = NULL;
    double emin_ha = 0.0, emax_ha = 0.0, emax0_ha = 0.0;
    int k_pairs = 0, nele = 0, solve_lsode = 0;
    if (!PyArg_ParseTuple(
            args, "Odddiii",
            &pairs_seq, &emin_ha, &emax_ha, &emax0_ha, &k_pairs, &nele, &solve_lsode
        )) {
        return NULL;
    }

    int qk_mode_ci = 0;
    int te_set0 = 0, e_set0 = 0, usr_set0 = 0;
    int n_te0 = 0, n_eg0 = 0, n_usr0 = 0, utype0 = -1;
    double saved_te[MAXNTE], saved_eg[MAXNE], saved_usr[MAXNUSR];
    load_ci_user_grids(
        nele, &qk_mode_ci, &te_set0, &e_set0, &usr_set0,
        &n_te0, &n_eg0, &n_usr0, &utype0,
        saved_te, saved_eg, saved_usr
    );
    if (qk_mode_ci != QK_BED) {
        return make_fallback_dict();
    }
    int n_eg_req = (n_eg0 > 0) ? n_eg0 : 6;

    double e_rel = 2.0 * (emax_ha - emin_ha) / (emax_ha + emin_ha);
    if (te_set0) {
        SetIEGridDetail(n_te0, saved_te);
    } else {
        if (e_rel < EPS3) {
            SetIEGrid(1, 0.5 * (emin_ha + emax_ha), emax_ha);
        } else if (e_rel < 0.5) {
            SetIEGrid(2, emin_ha, emax_ha);
        } else {
            SetIEGrid((k_pairs == 2) ? 2 : 3, emin_ha, emax_ha);
        }
    }

    double e_mid = 0.5 * (emin_ha + emax_ha);
    double emin_eg = 0.05 * e_mid;
    double emax_eg = 8.0 * e_mid;
    if (emax_eg < emax0_ha) {
        emax_eg = 50.0 * e_mid;
        if (emax_eg > emax0_ha) emax_eg = emax0_ha;
    }
    if (e_set0) {
        SetCIEGridDetail(n_eg0, saved_eg);
    } else {
        SetCIEGrid(n_eg_req, emin_eg, emax_eg, e_mid);
    }

    CI_HEADER hdr;
    memset(&hdr, 0, sizeof(hdr));
    PrepCIHeader(&hdr, nele);
    if (usr_set0) {
        SetUsrCIEGridDetail(n_usr0, saved_usr);
        SetUsrCIEGridType((utype0 >= 0) ? utype0 : 1);
        PrepCIHeader(&hdr, nele);
    } else {
        SetUsrCIEGridDetail(hdr.n_egrid, hdr.egrid);
        SetUsrCIEGridType(1);
        PrepCIHeader(&hdr, nele);
    }

    int n_eg = hdr.n_egrid;
    int n_usr = hdr.n_usr;

    SetTransitionOptions(2, 1, 4, 4);
    SetRRTEGrid(1, e_mid, e_mid);
    SetPEGridLimits(0.05, 8.0, 0);
    SetPEGridDetail(n_eg, hdr.egrid);
    PrepRREGrids(e_mid, emax0_ha);

    double bte = 0.0;
    BornFormFactorTE(&bte);
    double bms = BornMass();

    int was_fallback = 0;
    PyObject *res = build_rr_qktable_gpu_dict(pairs_seq, nele, solve_lsode, 1, &was_fallback);
    if (!res || was_fallback) return res;

    PyObject *eg_list  = PyList_New(n_eg);
    PyObject *usr_list = PyList_New(n_usr);
    for (int i = 0; i < n_eg; i++)  PyList_SET_ITEM(eg_list,  i, PyFloat_FromDouble(hdr.egrid[i]));
    for (int i = 0; i < n_usr; i++) PyList_SET_ITEM(usr_list, i, PyFloat_FromDouble(hdr.usr_egrid[i]));
    PyDict_SetItemString(res, "egrid_list", eg_list);       Py_DECREF(eg_list);
    PyDict_SetItemString(res, "usr_egrid_list", usr_list); Py_DECREF(usr_list);

    PyObject *tv;
    tv = PyLong_FromLong((long)qk_mode_ci); PyDict_SetItemString(res, "qk_mode_ci", tv); Py_DECREF(tv);
    tv = PyLong_FromLong((long)hdr.usr_egrid_type); PyDict_SetItemString(res, "usr_egrid_type", tv); Py_DECREF(tv);
    tv = PyFloat_FromDouble(bte); PyDict_SetItemString(res, "bte", tv); Py_DECREF(tv);
    tv = PyFloat_FromDouble(bms); PyDict_SetItemString(res, "bms", tv); Py_DECREF(tv);
    return res;
}

/* =========================================================================
 * Stage 5: Pure float64 in-memory UTA & Hybrid (DLA <-> UTA) C Evaluators
 * ========================================================================= */

static double gfac_level_gstat(const LEVEL *lev) {
    if (!lev) return 1.0;
    if (lev->n_basis > 0) {
        int p = 0, j = 0;
        DecodePJ(lev->pj, &p, &j);
        return (double)(j + 1);
    }
    if (lev->nele == 0) return 1.0;
    CONFIG *cfg = GetConfigFromGroup(lev->iham, lev->pb);
    if (cfg && fabs(cfg->sweight) > 0.0) return fabs(cfg->sweight);
    return (double)((lev->ilev >= 0 ? lev->ilev : 0) + 1);
}

static CONFIG *gfac_level_primary_cfg(LEVEL *lev) {
    if (!lev) return NULL;
    if (lev->n_basis > 0) {
        SYMMETRY *sym = GetSymmetry(lev->pj);
        if (!sym || lev->pb < 0) return NULL;
        STATE *st = (STATE *)ArrayGet(&(sym->states), lev->pb);
        return st ? GetConfig(st) : NULL;
    }
    return GetConfigFromGroup(lev->iham, lev->pb);
}

static int gfac_cmp_nr_cfg(const CONFIG *c1, const CONFIG *c2) {
    if (!c1 || !c2) return (c1 != NULL) - (c2 != NULL);
    if (c1->nnrs > c2->nnrs) return 1;
    if (c1->nnrs < c2->nnrs) return -1;
    return memcmp(c1->nrs, c2->nrs, sizeof(int) * (size_t)c1->nnrs);
}

static int gfac_cmp_nr_level(const void *p1, const void *p2) {
    int i1 = *(const int *)p1;
    int i2 = *(const int *)p2;
    CONFIG *c1 = gfac_level_primary_cfg(GetLevel(i1));
    CONFIG *c2 = gfac_level_primary_cfg(GetLevel(i2));
    int c = gfac_cmp_nr_cfg(c1, c2);
    if (c != 0) return c;
    return (i1 > i2) - (i1 < i2);
}

/*
 * Thread-safe pure float64 UTA / Hybrid (DLA <-> UTA) multipole evaluator.
 * Uses TRMultipoleUTA0 directly so no global float32 _ufuu_tr buffer is needed.
 */
static int gfac_tr_multipole_uta_pair(
    double *strength, TR_EXTRA *rx, int m, int lower, int upper,
    int *ks_out, int *pk0, int *pk1
) {
    *strength = 0.0;
    *pk0 = -1;
    *pk1 = -1;
    rx->energy = 0.0;
    rx->sdev = 0.0;
    rx->sci = 1.0;

    LEVEL *lev1 = GetLevel(lower);
    LEVEL *lev2 = GetLevel(upper);
    if (!lev1 || !lev2 || lev1->nele != lev2->nele) return 0;
    if (lev1->n_basis > 0 && lev2->n_basis > 0) return 0;

    double te = lev2->energy - lev1->energy;
    if (te <= 0.0) return 0;

    int p1 = 0, j1 = 0, p2 = 0, j2 = 0;
    if (lev1->n_basis > 0) DecodePJ(lev1->pj, &p1, &j1);
    else p1 = lev1->pj;
    if (lev2->n_basis > 0) DecodePJ(lev2->pj, &p2, &j2);
    else p2 = lev2->pj;

    if (p1 >= 0 && p2 >= 0) {
        if (m > 0 && (((p1 + p2 + m) & 1) == 0)) return 0;
        if (m < 0 && (((p1 + p2 - m) & 1) != 0)) return 0;
    }

    if (lev1->n_basis == 0 && lev2->n_basis == 0) {
        int ks_loc[2] = {0, 0};
        int *ks_ptr = ks_out ? ks_out : ks_loc;
        int k = TRMultipoleUTA0(
            strength, rx, m, lev1->iham, lev2->iham,
            lev1->pb, lev2->pb, te, p1, p2, ks_ptr, pk0, pk1
        );
        if (k == 0) return 0;
        double wb = gfac_level_gstat(lev1);
        if (m != 0) wb = sqrt(wb);
        *strength *= wb;
        rx->sci = 1.0;
        return k;
    }

    if (lev1->n_basis > 0) {
        /* DLA -> UTA */
        SYMMETRY *sym = GetSymmetry(lev1->pj);
        double sum_w = 0.0, wm = 0.0, xe = 0.0, xe2 = 0.0, xs = 0.0;
        int kg0 = -1, kc0 = -1, k_last = 0, mk = 0, k0 = -1, k1 = -1;
        double si = 0.0;
        TR_EXTRA rx0 = {0.0f, 0.0f, 1.0f};
        for (int t = 0; t < lev1->n_basis; t++) {
            STATE *s = (STATE *)ArrayGet(&(sym->states), lev1->basis[t]);
            if (!s || s->kgroup < 0) continue;
            if (s->kgroup != kg0 || s->kcfg != kc0) {
                k_last = TRMultipoleUTA0(
                    &si, &rx0, m, s->kgroup, lev2->iham,
                    s->kcfg, lev2->pb, te, p1, p2, NULL, &k0, &k1
                );
                kg0 = s->kgroup;
                kc0 = s->kcfg;
            }
            if (k_last == 0) continue;
            double c2 = lev1->mixing[t] * lev1->mixing[t];
            double wb0 = (j1 + 1.0) * c2;
            if (wb0 > wm) {
                wm = wb0;
                mk = k_last;
                *pk0 = k0;
                *pk1 = k1;
            }
            double sval = (m != 0) ? (si * si) : si;
            double wb = wb0 * sval;
            if (wb <= 0.0) continue;
            double e_eff = (rx0.energy > 0.0) ? (double)rx0.energy : te;
            double sd_eff = (double)rx0.sdev;
            sum_w += wb;
            xe += wb * e_eff;
            xe2 += wb * e_eff * e_eff;
            xs += wb * sd_eff * sd_eff;
        }
        if (sum_w <= 0.0) return 0;
        *strength = (m != 0) ? sqrt(sum_w) : sum_w;
        xe /= sum_w;
        xe2 /= sum_w;
        xs /= sum_w;
        double var_e = xe2 - xe * xe;
        if (var_e < 0.0) var_e = 0.0;
        rx->energy = (float)xe;
        rx->sdev = (float)sqrt(xs + var_e);
        rx->sci = 1.0f;
        return mk;
    }

    /* UTA -> DLA */
    SYMMETRY *sym = GetSymmetry(lev2->pj);
    double g1 = gfac_level_gstat(lev1);
    double sum_w = 0.0, wm = 0.0, xe = 0.0, xe2 = 0.0, xs = 0.0;
    int kg1 = -1, kc1 = -1, k_last = 0, mk = 0, k0 = -1, k1 = -1;
    double si = 0.0;
    TR_EXTRA rx0 = {0.0f, 0.0f, 1.0f};
    for (int t = 0; t < lev2->n_basis; t++) {
        STATE *s = (STATE *)ArrayGet(&(sym->states), lev2->basis[t]);
        if (!s || s->kgroup < 0) continue;
        CONFIG *cfg = GetConfig(s);
        if (!cfg || fabs(cfg->sweight) <= 0.0) continue;
        if (s->kgroup != kg1 || s->kcfg != kc1) {
            k_last = TRMultipoleUTA0(
                &si, &rx0, m, lev1->iham, s->kgroup,
                lev1->pb, s->kcfg, te, p1, p2, NULL, &k0, &k1
            );
            kg1 = s->kgroup;
            kc1 = s->kcfg;
        }
        if (k_last == 0) continue;
        double c2 = lev2->mixing[t] * lev2->mixing[t];
        double wb0 = g1 * c2 * ((j2 + 1.0) / fabs(cfg->sweight));
        if (wb0 > wm) {
            wm = wb0;
            mk = k_last;
            *pk0 = k0;
            *pk1 = k1;
        }
        double sval = (m != 0) ? (si * si) : si;
        double wb = wb0 * sval;
        if (wb <= 0.0) continue;
        double e_eff = (rx0.energy > 0.0) ? (double)rx0.energy : te;
        double sd_eff = (double)rx0.sdev;
        sum_w += wb;
        xe += wb * e_eff;
        xe2 += wb * e_eff * e_eff;
        xs += wb * sd_eff * sd_eff;
    }
    if (sum_w <= 0.0) return 0;
    *strength = (m != 0) ? sqrt(sum_w) : sum_w;
    xe /= sum_w;
    xe2 /= sum_w;
    xs /= sum_w;
    double var_e = xe2 - xe * xe;
    if (var_e < 0.0) var_e = 0.0;
    rx->energy = (float)xe;
    rx->sdev = (float)sqrt(xs + var_e);
    rx->sci = 1.0f;
    return mk;
}

typedef struct {
    int32_t lo;
    int32_t up;
    double strength;
    double rx_energy;
    double rx_sdev;
    double rx_sci;
    int ks0;
    int ks1;
    int k_ret;
} GFAC_UTA_TR_ITEM;

static PyObject *py_compute_tr_uta_pairs(PyObject *self, PyObject *args) {
    sync_fac_omp_threads();
    Py_buffer b_lo, b_up;
    int multipole = -1, gauge_req = -1;
    double emin_ha = 0.0, emax_ha = 0.0;
    if (!PyArg_ParseTuple(args, "y*y*iidd", &b_lo, &b_up, &multipole, &gauge_req, &emin_ha, &emax_ha)) {
        return NULL;
    }
    int nlow = (int)(b_lo.len / (Py_ssize_t)sizeof(int32_t));
    int nup = (int)(b_up.len / (Py_ssize_t)sizeof(int32_t));
    int *low = (int *)malloc(sizeof(int) * (size_t)(nlow > 0 ? nlow : 1));
    int *up = (int *)malloc(sizeof(int) * (size_t)(nup > 0 ? nup : 1));
    if (!low || !up) {
        free(low); free(up);
        PyBuffer_Release(&b_lo); PyBuffer_Release(&b_up);
        return PyErr_NoMemory();
    }
    memcpy(low, b_lo.buf, (size_t)nlow * sizeof(int));
    memcpy(up, b_up.buf, (size_t)nup * sizeof(int));
    PyBuffer_Release(&b_lo); PyBuffer_Release(&b_up);

    int prev_gauge = GetTransitionGauge();
    if (gauge_req > 0) SetTransitionGauge(gauge_req);
    int gauge_used = GetTransitionGauge();
    int mode_used = (multipole == 1) ? M_FR : GetTransitionMode();
    double fac_tr_cut = GetTransitionCut();

    int prev_iu = 0, prev_ici = 0;
    CurrentUTA(&prev_iu, &prev_ici);
    SetUTA(1, prev_ici);

    int auta = UTAGrid();
    for (int i = 0; i < nlow && auta; i++) {
        if (GetLevel(low[i])->n_basis > 0) auta = 0;
    }
    for (int j = 0; j < nup && auta; j++) {
        if (GetLevel(up[j])->n_basis > 0) auta = 0;
    }

    double awmin = emin_ha * FINE_STRUCTURE_CONST;
    double awmax = emax_ha * FINE_STRUCTURE_CONST;
    double e0_rel = (awmin + awmax > 0.0) ? (2.0 * (awmax - awmin) / (awmin + awmax)) : 0.0;
    FreeMultipoleArray();
    if (auta) {
        SetAWGrid(-1, awmin, awmax);
    } else if (e0_rel < EPS3) {
        SetAWGrid(1, 0.5 * (awmin + awmax), awmax);
    } else if (e0_rel < 1.0) {
        SetAWGrid(2, awmin, awmax);
    } else {
        SetAWGrid(3, awmin, awmax);
    }

    qsort(low, (size_t)nlow, sizeof(int), gfac_cmp_nr_level);
    qsort(up, (size_t)nup, sizeof(int), gfac_cmp_nr_level);

    int *nc0 = (int *)malloc(sizeof(int) * (size_t)(nlow + 1));
    int *nc1 = (int *)malloc(sizeof(int) * (size_t)(nup + 1));
    if (!nc0 || !nc1) {
        free(nc0); free(nc1); free(low); free(up);
        SetUTA(prev_iu, prev_ici);
        if (gauge_req > 0) SetTransitionGauge(prev_gauge);
        return PyErr_NoMemory();
    }
    int nic0 = 0, nic1 = 0;
    if (nlow > 0) {
        CONFIG *c_prev = gfac_level_primary_cfg(GetLevel(low[0]));
        for (int i = 1; i < nlow; i++) {
            CONFIG *c_cur = gfac_level_primary_cfg(GetLevel(low[i]));
            if (gfac_cmp_nr_cfg(c_cur, c_prev) != 0) nc0[nic0++] = i;
            c_prev = c_cur;
        }
        nc0[nic0++] = nlow;
    }
    if (nup > 0) {
        CONFIG *c_prev = gfac_level_primary_cfg(GetLevel(up[0]));
        for (int i = 1; i < nup; i++) {
            CONFIG *c_cur = gfac_level_primary_cfg(GetLevel(up[i]));
            if (gfac_cmp_nr_cfg(c_cur, c_prev) != 0) nc1[nic1++] = i;
            c_prev = c_cur;
        }
        nc1[nic1++] = nup;
    }

    size_t n_blocks = (size_t)nic0 * (size_t)nic1;
    GFAC_UTA_TR_ITEM **blk_items = (GFAC_UTA_TR_ITEM **)calloc(n_blocks > 0 ? n_blocks : 1, sizeof(GFAC_UTA_TR_ITEM *));
    size_t *blk_counts = (size_t *)calloc(n_blocks > 0 ? n_blocks : 1, sizeof(size_t));
    if (!blk_items || !blk_counts) {
        free(blk_items); free(blk_counts); free(nc0); free(nc1); free(low); free(up);
        SetUTA(prev_iu, prev_ici);
        if (gauge_req > 0) SetTransitionGauge(prev_gauge);
        return PyErr_NoMemory();
    }

    int n_omp = NProcMPI();
    if (n_omp < 1) n_omp = 1;
    const int mj_mask = (int)0xFF000000;
    const int mn_mask = 0xFFFFFF;

#pragma omp parallel for schedule(dynamic) num_threads(n_omp)
    for (size_t b = 0; b < n_blocks; b++) {
        int ic0 = (int)(b / (size_t)nic1);
        int ic1 = (int)(b % (size_t)nic1);
        int imin = (ic0 == 0) ? 0 : nc0[ic0 - 1];
        int imax = nc0[ic0];
        int jmin = (ic1 == 0) ? 0 : nc1[ic1 - 1];
        int jmax = nc1[ic1];

        size_t max_ntr = (size_t)(imax - imin) * (size_t)(jmax - jmin);
        GFAC_UTA_TR_ITEM *arr = (GFAC_UTA_TR_ITEM *)malloc(sizeof(GFAC_UTA_TR_ITEM) * (max_ntr > 0 ? max_ntr : 1));
        if (!arr) continue;

        CONFIG *c0 = gfac_level_primary_cfg(GetLevel(low[imin]));
        CONFIG *c1 = gfac_level_primary_cfg(GetLevel(up[jmin]));
        size_t cnt = 0;
        double ep = 0.0, em = 0.0, e0 = 0.0, wp = 0.0, wm = 0.0, w0 = 0.0;
        int last_uta_idx = -1;

        for (int i = imin; i < imax; i++) {
            LEVEL *lv1 = GetLevel(low[i]);
            for (int j = jmin; j < jmax; j++) {
                LEVEL *lv2 = GetLevel(up[j]);
                if (lv1->n_basis > 0 && lv2->n_basis > 0) continue;
                double s_val = 0.0;
                TR_EXTRA rx = {0.0f, 0.0f, 1.0f};
                int ks[2] = {0, 0}, k0 = -1, k1 = -1;
                int k = gfac_tr_multipole_uta_pair(&s_val, &rx, multipole, low[i], up[j], ks, &k0, &k1);
                if (k == 0 || s_val == 0.0) continue;

                double de_ha = lv2->energy - lv1->energy;
                double rx_e = (rx.energy > 0.0 && rx.sdev > 0.0) ? (double)rx.energy : de_ha;
                arr[cnt].lo = (int32_t)low[i];
                arr[cnt].up = (int32_t)up[j];
                arr[cnt].strength = s_val;
                arr[cnt].rx_energy = rx_e;
                arr[cnt].rx_sdev = (double)rx.sdev;
                arr[cnt].rx_sci = 1.0;
                arr[cnt].ks0 = ks[0];
                arr[cnt].ks1 = ks[1];
                arr[cnt].k_ret = k;

                if (k == -1 && lv1->n_basis == 0 && lv2->n_basis == 0) {
                    double gf_tmp = OscillatorStrength(multipole, rx_e, s_val, NULL);
                    int j0 = ks[0] & mj_mask;
                    int j1 = ks[1] & mj_mask;
                    if (j0 == 0 && j1 == 0) {
                        wp += gf_tmp;
                        ep += gf_tmp * rx_e;
                    } else if (j0 && j1) {
                        wm += gf_tmp;
                        em += gf_tmp * rx_e;
                    }
                    e0 += gf_tmp * rx_e;
                    w0 += gf_tmp;
                    last_uta_idx = (int)cnt;
                }
                cnt++;
            }
        }

        if (wp > 0.0 && wm > 0.0 && last_uta_idx >= 0 && c0 && c1 && c0->nr < 1 && c1->nr < 1) {
            int nrs0 = 0, nrs1 = 0;
            int ks0_ref = arr[last_uta_idx].ks0;
            int ks1_ref = arr[last_uta_idx].ks1;
            for (int s = 0; s < c0->nnrs; s++) {
                if ((c0->nrs[s] >> 8) == ((ks0_ref & mn_mask) >> 8)) nrs0 = c0->nrs[s];
                else if ((c0->nrs[s] >> 8) == ((ks1_ref & mn_mask) >> 8) && s < c1->nnrs) nrs1 = c1->nrs[s];
            }
            if (nrs0 == 0) nrs0 = ks0_ref & mn_mask;
            if (nrs1 == 0) nrs1 = ks1_ref & mn_mask;
            ep /= wp; em /= wm; e0 /= w0;
            double de_ci = ConfigEnergyShiftCI(nrs0, nrs1);
            double cm = (e0 != ep) ? (1.0 + de_ci / (e0 - ep)) : 1.0;
            double cp = (e0 != em) ? (1.0 + de_ci / (e0 - em)) : 1.0;
            if (cm < EPS3) { cp = (wp + wm) / wp; cm = 0.0; }
            else if (cp < EPS3) { cm = (wp + wm) / wm; cp = 0.0; }
            for (size_t u = 0; u < cnt; u++) {
                if (arr[u].k_ret != -1) continue;
                int j0 = arr[u].ks0 & mj_mask;
                int j1 = arr[u].ks1 & mj_mask;
                if (j0 == 0 && j1 == 0) arr[u].rx_sci = cp;
                else if (j0 && j1) arr[u].rx_sci = cm;
            }
        }
        if (cnt == 0) {
            free(arr);
        } else {
            blk_items[b] = arr;
            blk_counts[b] = cnt;
        }
    }

    SetUTA(prev_iu, prev_ici);
    if (gauge_req > 0) SetTransitionGauge(prev_gauge);
    free(nc0); free(nc1); free(low); free(up);

    size_t total = 0;
    for (size_t b = 0; b < n_blocks; b++) total += blk_counts[b];
    size_t alloc_n = total > 0 ? total : 1;
    int32_t *o_lo = (int32_t *)malloc(alloc_n * sizeof(int32_t));
    int32_t *o_up = (int32_t *)malloc(alloc_n * sizeof(int32_t));
    double *o_s = (double *)malloc(alloc_n * sizeof(double));
    double *o_e = (double *)malloc(alloc_n * sizeof(double));
    double *o_sd = (double *)malloc(alloc_n * sizeof(double));
    double *o_sc = (double *)malloc(alloc_n * sizeof(double));
    if (!o_lo || !o_up || !o_s || !o_e || !o_sd || !o_sc) {
        for (size_t b = 0; b < n_blocks; b++) free(blk_items[b]);
        free(blk_items); free(blk_counts);
        free(o_lo); free(o_up); free(o_s); free(o_e); free(o_sd); free(o_sc);
        return PyErr_NoMemory();
    }
    size_t pos = 0;
    for (size_t b = 0; b < n_blocks; b++) {
        GFAC_UTA_TR_ITEM *arr = blk_items[b];
        for (size_t u = 0; u < blk_counts[b]; u++) {
            o_lo[pos] = arr[u].lo;
            o_up[pos] = arr[u].up;
            o_s[pos] = arr[u].strength;
            o_e[pos] = arr[u].rx_energy;
            o_sd[pos] = arr[u].rx_sdev;
            o_sc[pos] = arr[u].rx_sci;
            pos++;
        }
        free(arr);
    }
    free(blk_items); free(blk_counts);

    PyObject *blo = PyBytes_FromStringAndSize((const char *)o_lo, (Py_ssize_t)(total * sizeof(int32_t)));
    PyObject *bup = PyBytes_FromStringAndSize((const char *)o_up, (Py_ssize_t)(total * sizeof(int32_t)));
    PyObject *bs  = PyBytes_FromStringAndSize((const char *)o_s,  (Py_ssize_t)(total * sizeof(double)));
    PyObject *be  = PyBytes_FromStringAndSize((const char *)o_e,  (Py_ssize_t)(total * sizeof(double)));
    PyObject *bsd = PyBytes_FromStringAndSize((const char *)o_sd, (Py_ssize_t)(total * sizeof(double)));
    PyObject *bsc = PyBytes_FromStringAndSize((const char *)o_sc, (Py_ssize_t)(total * sizeof(double)));
    free(o_lo); free(o_up); free(o_s); free(o_e); free(o_sd); free(o_sc);
    if (!blo || !bup || !bs || !be || !bsd || !bsc) {
        Py_XDECREF(blo); Py_XDECREF(bup); Py_XDECREF(bs); Py_XDECREF(be); Py_XDECREF(bsd); Py_XDECREF(bsc);
        return NULL;
    }
    PyObject *ret = Py_BuildValue("(iidOOOOOO)", gauge_used, mode_used, fac_tr_cut, blo, bup, bs, be, bsd, bsc);
    Py_DECREF(blo); Py_DECREF(bup); Py_DECREF(bs); Py_DECREF(be); Py_DECREF(bsd); Py_DECREF(bsc);
    return ret;
}

/*
 * compute_rr_uta_subband(b_fids_bytes, f_fids_bytes, multipole, emin_ha, emax_ha, emax0_ha, k_pairs, nele, pure_uta)
 *   Evaluates BoundFreeOSUTA in float64 OpenMP across candidate (bound, free) pairs.
 *   When pure_uta != 0 && UTAGrid() != 0, matches FAC's exact auta=1 threshold-scaled grid.
 */
static PyObject *py_compute_rr_uta_subband(PyObject *self, PyObject *args) {
    sync_fac_omp_threads();
    Py_buffer b_bf, b_ff;
    int multipole = -1, k_pairs = 0, nele = 0, pure_uta = 0;
    double emin_ha = 0.0, emax_ha = 0.0, emax0_ha = 0.0;
    if (!PyArg_ParseTuple(
            args, "y*y*idddii|i",
            &b_bf, &b_ff, &multipole, &emin_ha, &emax_ha, &emax0_ha, &k_pairs, &nele, &pure_uta
        )) {
        return NULL;
    }
    size_t n_cand = (size_t)b_bf.len / sizeof(int32_t);
    if ((size_t)b_ff.len / sizeof(int32_t) != n_cand) {
        PyBuffer_Release(&b_bf); PyBuffer_Release(&b_ff);
        PyErr_SetString(PyExc_ValueError, "b_fids and f_fids length mismatch");
        return NULL;
    }
    const int32_t *b_ids = (const int32_t *)b_bf.buf;
    const int32_t *f_ids = (const int32_t *)b_ff.buf;

    int prev_iu = 0, prev_ici = 0;
    CurrentUTA(&prev_iu, &prev_ici);
    SetUTA(1, prev_ici);
    SetOptionRecombination("recombination:rr_uff", NULL, -1, 0.0);

    int auta = (pure_uta != 0 && UTAGrid() != 0) ? 1 : 0;

    RR_HEADER hdr0;
    memset(&hdr0, 0, sizeof(hdr0));
    PrepRRHeader(&hdr0, nele, multipole);
    int te_set = (hdr0.n_tegrid > 0 && hdr0.tegrid && hdr0.tegrid[0] >= 0.0) ? 1 : 0;

    double e_rel = (emax_ha - emin_ha) / (0.5 * (emin_ha + emax_ha));
    if (auta) {
        SetRRTEGrid(-1, emin_ha, emax_ha);
    } else if (!te_set) {
        if (e_rel < 0.1) SetRRTEGrid(1, 0.5 * (emin_ha + emax_ha), emax_ha);
        else if (e_rel < 0.5) SetRRTEGrid(2, emin_ha, emax_ha);
        else SetRRTEGrid((k_pairs == 2) ? 2 : ((hdr0.n_tegrid > 0) ? hdr0.n_tegrid : 3), emin_ha, emax_ha);
    }
    FreeMultipoleArray();
    double awmin = emin_ha * FINE_STRUCTURE_CONST;
    double awmax = emax_ha * FINE_STRUCTURE_CONST;
    if (auta) SetAWGrid(-1, awmin, awmax);
    else if (e_rel < 0.1) SetAWGrid(1, 0.5 * (awmin + awmax), awmax);
    else if (e_rel < 0.5) SetAWGrid(2, awmin, awmax);
    else SetAWGrid(3, awmin, awmax);

    PrepRREGrids(0.5 * (emin_ha + emax_ha), emax0_ha);
    RR_HEADER hdr;
    memset(&hdr, 0, sizeof(hdr));
    PrepRRHeader(&hdr, nele, multipole);
    int qk_mode_eff = (hdr.qk_mode == QK_FIT && hdr.n_egrid <= 3) ? QK_EXACT : hdr.qk_mode;
    int n_usr = hdr.n_usr;
    int usr_type = hdr.usr_egrid_type;
    int scaled_te = (hdr.tegrid && hdr.tegrid[0] < 0.0) ? 1 : 0;

    size_t alloc_n = n_cand > 0 ? n_cand : 1;
    int32_t *kl_tmp = (int32_t *)malloc(alloc_n * sizeof(int32_t));
    double *fit_tmp = (double *)calloc(alloc_n * 4, sizeof(double));
    double *pe_tmp  = (double *)calloc(alloc_n * (size_t)n_usr, sizeof(double));
    double *rqu_tmp = (double *)calloc(alloc_n * (size_t)n_usr, sizeof(double));
    double *pi_tmp  = (double *)calloc(alloc_n * (size_t)n_usr, sizeof(double));
    double *rr_tmp  = (double *)calloc(alloc_n * (size_t)n_usr, sizeof(double));
    if (!kl_tmp || !fit_tmp || !pe_tmp || !rqu_tmp || !pi_tmp || !rr_tmp) {
        free(kl_tmp); free(fit_tmp); free(pe_tmp); free(rqu_tmp); free(pi_tmp); free(rr_tmp);
        SetOptionRecombination("recombination:rr_uff", NULL, 0, 0.0);
        SetUTA(prev_iu, prev_ici);
        PyBuffer_Release(&b_bf); PyBuffer_Release(&b_ff);
        return PyErr_NoMemory();
    }

    int n_omp = NProcMPI();
    if (n_omp < 1) n_omp = 1;
    double c_phi = 2.0 * PI * FINE_STRUCTURE_CONST * AREA_AU20;

#pragma omp parallel for schedule(dynamic) num_threads(n_omp)
    for (size_t c = 0; c < n_cand; c++) {
        double rqu_c[MAXRRNUSR], rqc_c[4] = {0.0, 0.0, 0.0, 0.0};
        double eb = 0.0;
        int kb = -1, qb = 0;
        int nq = BoundFreeOSUTA(rqu_c, rqc_c, &eb, (int)b_ids[c], (int)f_ids[c], multipole, &kb, &qb);
        kl_tmp[c] = (int32_t)nq;
        if (nq < 0) continue;

        if (qk_mode_eff == QK_FIT) {
            fit_tmp[c * 4 + 0] = rqc_c[0];
            fit_tmp[c * 4 + 1] = rqc_c[1];
            fit_tmp[c * 4 + 2] = rqc_c[2];
            fit_tmp[c * 4 + 3] = rqc_c[3] * HARTREE_EV;
        }
        double gb = gfac_level_gstat(GetLevel((int)b_ids[c]));
        double gf = gfac_level_gstat(GetLevel((int)f_ids[c]));
        for (int t = 0; t < n_usr; t++) {
            double ee, eph;
            if (usr_type == 0) {
                eph = hdr.usr_egrid[t];
                if (scaled_te) eph *= eb;
                ee = eph - eb;
            } else {
                ee = hdr.usr_egrid[t];
                if (scaled_te) ee *= eb;
                eph = ee + eb;
            }
            double strength = rqu_c[t];
            double phi0 = c_phi * strength;
            double pi_val = phi0 / gb;
            double rr_val = 0.0;
            if (ee > 0.0) {
                double aw_ph = FINE_STRUCTURE_CONST * eph;
                rr_val = phi0 * (aw_ph * aw_ph) / (2.0 * ee * (1.0 + 0.5 * FINE_STRUCTURE_CONST2 * ee) * gf);
            }
            pe_tmp[c * (size_t)n_usr + (size_t)t]  = (ee > 0.0 ? ee : 0.0) * HARTREE_EV;
            rqu_tmp[c * (size_t)n_usr + (size_t)t] = strength;
            pi_tmp[c * (size_t)n_usr + (size_t)t]  = pi_val;
            rr_tmp[c * (size_t)n_usr + (size_t)t]  = rr_val;
        }
    }

    PyBuffer_Release(&b_bf); PyBuffer_Release(&b_ff);
    SetOptionRecombination("recombination:rr_uff", NULL, 0, 0.0);
    SetUTA(prev_iu, prev_ici);

    size_t n_keep = 0;
    for (size_t c = 0; c < n_cand; c++) if (kl_tmp[c] >= 0) n_keep++;
    size_t kn = n_keep > 0 ? n_keep : 1;
    int32_t *v_idx = (int32_t *)malloc(kn * sizeof(int32_t));
    int32_t *v_kl  = (int32_t *)malloc(kn * sizeof(int32_t));
    double  *v_fit = (double *)malloc(kn * 4 * sizeof(double));
    double  *v_pe  = (double *)malloc(kn * (size_t)n_usr * sizeof(double));
    double  *v_rqu = (double *)malloc(kn * (size_t)n_usr * sizeof(double));
    double  *v_pi  = (double *)malloc(kn * (size_t)n_usr * sizeof(double));
    double  *v_rr  = (double *)malloc(kn * (size_t)n_usr * sizeof(double));
    size_t p = 0;
    for (size_t c = 0; c < n_cand; c++) {
        if (kl_tmp[c] < 0) continue;
        v_idx[p] = (int32_t)c;
        v_kl[p]  = kl_tmp[c];
        memcpy(v_fit + p * 4, fit_tmp + c * 4, 4 * sizeof(double));
        memcpy(v_pe  + p * (size_t)n_usr, pe_tmp  + c * (size_t)n_usr, (size_t)n_usr * sizeof(double));
        memcpy(v_rqu + p * (size_t)n_usr, rqu_tmp + c * (size_t)n_usr, (size_t)n_usr * sizeof(double));
        memcpy(v_pi  + p * (size_t)n_usr, pi_tmp  + c * (size_t)n_usr, (size_t)n_usr * sizeof(double));
        memcpy(v_rr  + p * (size_t)n_usr, rr_tmp  + c * (size_t)n_usr, (size_t)n_usr * sizeof(double));
        p++;
    }
    free(kl_tmp); free(fit_tmp); free(pe_tmp); free(rqu_tmp); free(pi_tmp); free(rr_tmp);

    PyObject *b0  = PyBytes_FromStringAndSize((const char *)v_idx, (Py_ssize_t)(n_keep * sizeof(int32_t)));
    PyObject *b1  = PyBytes_FromStringAndSize((const char *)v_kl,  (Py_ssize_t)(n_keep * sizeof(int32_t)));
    PyObject *b2  = PyBytes_FromStringAndSize((const char *)v_fit, (Py_ssize_t)(n_keep * 4 * sizeof(double)));
    PyObject *bpe = PyBytes_FromStringAndSize((const char *)v_pe,  (Py_ssize_t)(n_keep * (size_t)n_usr * sizeof(double)));
    PyObject *b3  = PyBytes_FromStringAndSize((const char *)v_rqu, (Py_ssize_t)(n_keep * (size_t)n_usr * sizeof(double)));
    PyObject *b4  = PyBytes_FromStringAndSize((const char *)v_pi,  (Py_ssize_t)(n_keep * (size_t)n_usr * sizeof(double)));
    PyObject *b5  = PyBytes_FromStringAndSize((const char *)v_rr,  (Py_ssize_t)(n_keep * (size_t)n_usr * sizeof(double)));
    free(v_idx); free(v_kl); free(v_fit); free(v_pe); free(v_rqu); free(v_pi); free(v_rr);

    PyObject *ret = Py_BuildValue("(iiiOOOOOOO)", qk_mode_eff, usr_type, n_usr, bpe, b0, b1, b2, b3, b4, b5);
    Py_DECREF(bpe);
    Py_DECREF(b0); Py_DECREF(b1); Py_DECREF(b2); Py_DECREF(b3); Py_DECREF(b4); Py_DECREF(b5);
    return ret;
}

/*
 * compute_ai_uta_subband(b_fids_bytes, f_fids_bytes, emin_ha, emax_ha, k_pairs, nele, ai_cut_au, pure_uta)
 */
static PyObject *py_compute_ai_uta_subband(PyObject *self, PyObject *args) {
    sync_fac_omp_threads();
    Py_buffer b_bf, b_ff;
    double emin_ha = 0.0, emax_ha = 0.0, ai_cut = 0.0;
    int k_pairs = 0, nele = 0, pure_uta = 0;
    if (!PyArg_ParseTuple(args, "y*y*ddiid|i", &b_bf, &b_ff, &emin_ha, &emax_ha, &k_pairs, &nele, &ai_cut, &pure_uta)) {
        return NULL;
    }
    size_t n_cand = (size_t)b_bf.len / sizeof(int32_t);
    const int32_t *b_ids = (const int32_t *)b_bf.buf;
    const int32_t *f_ids = (const int32_t *)b_ff.buf;

    int prev_iu = 0, prev_ici = 0;
    CurrentUTA(&prev_iu, &prev_ici);
    SetUTA(1, prev_ici);
    SetOptionRecombination("recombination:ai_uff", NULL, -1, 0.0);

    int auta = (pure_uta != 0 && UTAGrid() != 0) ? 1 : 0;

    AI_HEADER hdr0;
    memset(&hdr0, 0, sizeof(hdr0));
    PrepAIHeader(&hdr0, nele, 0.0);
    int e_set = (hdr0.n_egrid > 0 && hdr0.egrid && hdr0.egrid[0] >= 0.0) ? 1 : 0;
    if (auta) {
        double mid = 0.5 * (emin_ha + emax_ha);
        SetPEGrid(-1, mid, mid, 0.0);
    } else if (!e_set) {
        double a = (emax_ha - emin_ha) / (0.5 * (emax_ha + emin_ha));
        if (a < EPS3) {
            double mid = 0.5 * (emin_ha + emax_ha);
            SetPEGrid(1, mid, mid, 0.0);
        } else if (a < 0.4) {
            SetPEGrid(2, emin_ha, emax_ha, 0.0);
        } else if (a < 1.0) {
            SetPEGrid((k_pairs == 2) ? 2 : 3, emin_ha, emax_ha, 0.0);
        } else {
            SetPEGrid((k_pairs == 2) ? 2 : 4, emin_ha, emax_ha, 0.0);
        }
    }
    AI_HEADER hdr;
    memset(&hdr, 0, sizeof(hdr));
    PrepAIHeader(&hdr, nele, 0.0);

    size_t alloc_n = n_cand > 0 ? n_cand : 1;
    int8_t *ok_tmp = (int8_t *)calloc(alloc_n, sizeof(int8_t));
    double *rate_tmp = (double *)calloc(alloc_n, sizeof(double));
    if (!ok_tmp || !rate_tmp) {
        free(ok_tmp); free(rate_tmp);
        SetOptionRecombination("recombination:ai_uff", NULL, 0, 0.0);
        SetUTA(prev_iu, prev_ici);
        PyBuffer_Release(&b_bf); PyBuffer_Release(&b_ff);
        return PyErr_NoMemory();
    }

    int n_omp = NProcMPI();
    if (n_omp < 1) n_omp = 1;
#pragma omp parallel for schedule(dynamic) num_threads(n_omp)
    for (size_t c = 0; c < n_cand; c++) {
        LEVEL *lb = GetLevel((int)b_ids[c]);
        LEVEL *lf = GetLevel((int)f_ids[c]);
        if (!lb || !lf) continue;
        double e = lb->energy - lf->energy;
        if (e <= 0.0) continue;
        double s = 0.0;
        int k = AutoionizeRateUTA(&s, &e, (int)b_ids[c], (int)f_ids[c]);
        if (k >= 0 && s >= ai_cut && s > 0.0) {
            ok_tmp[c] = 1;
            rate_tmp[c] = s * RATE_AU;
        }
    }

    PyBuffer_Release(&b_bf); PyBuffer_Release(&b_ff);
    SetOptionRecombination("recombination:ai_uff", NULL, 0, 0.0);
    SetUTA(prev_iu, prev_ici);

    size_t n_keep = 0;
    for (size_t c = 0; c < n_cand; c++) if (ok_tmp[c]) n_keep++;
    size_t kn = n_keep > 0 ? n_keep : 1;
    int32_t *v_idx = (int32_t *)malloc(kn * sizeof(int32_t));
    double  *v_rt  = (double *)malloc(kn * sizeof(double));
    size_t p = 0;
    for (size_t c = 0; c < n_cand; c++) {
        if (!ok_tmp[c]) continue;
        v_idx[p] = (int32_t)c;
        v_rt[p]  = rate_tmp[c];
        p++;
    }
    free(ok_tmp); free(rate_tmp);

    PyObject *b0 = PyBytes_FromStringAndSize((const char *)v_idx, (Py_ssize_t)(n_keep * sizeof(int32_t)));
    PyObject *b1 = PyBytes_FromStringAndSize((const char *)v_rt,  (Py_ssize_t)(n_keep * sizeof(double)));
    free(v_idx); free(v_rt);
    PyObject *ret = Py_BuildValue("(OO)", b0, b1);
    Py_DECREF(b0); Py_DECREF(b1);
    return ret;
}

/*
 * compute_ce_uta_subband(lo_fids_bytes, up_fids_bytes, emin_ha, emax_ha, ei_ha, k_pairs, nele, pure_uta)
 */
static PyObject *py_compute_ce_uta_subband(PyObject *self, PyObject *args) {
    sync_fac_omp_threads();
    Py_buffer b_lo, b_up;
    double emin_ha = 0.0, emax_ha = 0.0, ei_ha = 0.0;
    int k_pairs = 0, nele = 0, pure_uta = 0;
    if (!PyArg_ParseTuple(args, "y*y*dddii|i", &b_lo, &b_up, &emin_ha, &emax_ha, &ei_ha, &k_pairs, &nele, &pure_uta)) {
        return NULL;
    }
    size_t n_cand = (size_t)b_lo.len / sizeof(int32_t);
    const int32_t *lo_ids = (const int32_t *)b_lo.buf;
    const int32_t *up_ids = (const int32_t *)b_up.buf;

    int prev_iu = 0, prev_ici = 0;
    CurrentUTA(&prev_iu, &prev_ici);
    SetUTA(1, prev_ici);
    SetOptionExcitation("excitation:ce_uff", NULL, -1, 0.0);

    int auta = (pure_uta != 0 && UTAGrid() != 0) ? 1 : 0;

    int te_set = 0, e_set = 0, usr_set = 0;
    int n_te0 = 0, n_eg0 = 0, n_usr0 = 0;
    double saved_te[MAXNTE], saved_eg[MAXNE + 2], saved_usr[MAXNUSR];
    load_ce_user_grids(
        nele, &te_set, &e_set, &usr_set,
        &n_te0, &n_eg0, &n_usr0,
        saved_te, saved_eg, saved_usr
    );
    int n_eg_req = (n_eg0 > 0) ? n_eg0 : 6;

    FreeYkArray();
    PrepCEUTA(1, 0, 1, 0, 0, 0);

    double e_mid = 0.5 * (emin_ha + emax_ha);
    double te0 = emax_ha;
    double emin_eg = 0.05 * e_mid;
    double emax_eg = auta ? (8.0 * e_mid) : ((te0 > ei_ha) ? (8.0 * te0) : (24.0 * te0));
    if (te_set) {
        SetCETEGridDetail(n_te0, saved_te);
    } else {
        if (auta) {
            SetCETEGrid(-1, e_mid, emax_ha);
        } else {
            double ratio = emax_ha / emin_ha;
            if (ratio < 1.001) SetCETEGrid(1, e_mid, emax_ha);
            else if (ratio < 1.5) SetCETEGrid(2, emin_ha, emax_ha);
            else if (ratio < 5.0) SetCETEGrid((k_pairs == 2) ? 2 : 3, emin_ha, emax_ha);
            else SetCETEGrid((k_pairs == 2) ? 2 : 4, emin_ha, emax_ha);
        }
    }
    if (e_set) {
        SetCEEGridDetail(n_eg0, saved_eg);
    } else {
        SetCEEGrid(n_eg_req, emin_eg, emax_eg, auta ? (-e_mid) : e_mid);
    }

    CE_HEADER hdr;
    memset(&hdr, 0, sizeof(hdr));
    PrepCEHeader(&hdr, nele, 0);
    if (usr_set) {
        SetUsrCEEGridDetail(n_usr0, saved_usr);
        PrepCEHeader(&hdr, nele, 0);
    } else {
        SetUsrCEEGridDetail(hdr.n_egrid, hdr.egrid);
        PrepCEHeader(&hdr, nele, 0);
    }

    int n_te = hdr.n_tegrid;
    int n_eg = hdr.n_egrid;
    int n_usr = hdr.n_usr;
    int usr_type = hdr.usr_egrid_type;
    int scaled_te = (hdr.tegrid && hdr.tegrid[0] < 0.0) ? 1 : 0;

    if (auta) {
        double eb_sc = EBORN;
        if (eb_sc < 2.0 * hdr.egrid[n_eg - 1]) eb_sc = 2.0 * hdr.egrid[n_eg - 1];
        hdr.egrid[n_eg] = eb_sc;
    } else {
        double eborn_val = ((te0 > ei_ha) ? te0 : ei_ha) * EBORN;
        if (eborn_val < 2.0 * hdr.egrid[n_eg - 1]) eborn_val = 2.0 * hdr.egrid[n_eg - 1];
        hdr.egrid[n_eg] = eborn_val;
    }

    CEPW_SCRATCH *pws = GetCEPWScratch();
    if (pws->nkl == 0) SetCEPWGrid(0, NULL, NULL);
    double e_zero = 0.0;
    if (auta) {
        double te_tmp = sqrt(emin_eg * emax_eg);
        double eg_tmp[MAXNE + 2];
        for (int i = 0; i < n_eg; i++) eg_tmp[i] = hdr.egrid[i] * te_tmp;
        eg_tmp[n_eg] = hdr.egrid[n_eg];
        PrepCoulombBethe(1, n_te, n_eg, GetResidualZ(), &e_zero, &te_tmp, eg_tmp, pws->nkl, pws->kl, 0);
    } else {
        PrepCoulombBethe(1, n_te, n_eg, GetResidualZ(), &e_zero, hdr.tegrid, hdr.egrid, pws->nkl, pws->kl, 0);
    }

    double bte = 0.0;
    BornFormFactorTE(&bte);
    double bms = BornMass();

    size_t alloc_n = n_cand > 0 ? n_cand : 1;
    int8_t *ok_tmp = (int8_t *)calloc(alloc_n, sizeof(int8_t));
    double *bethe_tmp = (double *)calloc(alloc_n, sizeof(double));
    double *born_tmp  = (double *)calloc(alloc_n * 2, sizeof(double));
    double *eg_tmp_ev = (double *)calloc(alloc_n * (size_t)n_usr, sizeof(double));
    double *om_tmp    = (double *)calloc(alloc_n * (size_t)n_usr, sizeof(double));
    double *xs_tmp    = (double *)calloc(alloc_n * (size_t)n_usr, sizeof(double));
    if (!ok_tmp || !bethe_tmp || !born_tmp || !eg_tmp_ev || !om_tmp || !xs_tmp) {
        free(ok_tmp); free(bethe_tmp); free(born_tmp); free(eg_tmp_ev); free(om_tmp); free(xs_tmp);
        SetOptionExcitation("excitation:ce_uff", NULL, 0, 0.0);
        SetUTA(prev_iu, prev_ici);
        PyBuffer_Release(&b_lo); PyBuffer_Release(&b_up);
        return PyErr_NoMemory();
    }

    int n_omp = (hdr.qk_mode == QK_FIT) ? 1 : NProcMPI();
    if (n_omp < 1) n_omp = 1;
#pragma omp parallel for schedule(dynamic) num_threads(n_omp)
    for (size_t c = 0; c < n_cand; c++) {
        double qkc[MAXNUSR + 4], params[16], bethe[3] = {0.0, 0.0, 0.0};
        memset(qkc, 0, sizeof(qkc));
        double e = 0.0;
        int type = 0;
        int k = CollisionStrengthUTA(qkc, params, &e, bethe, (int)lo_ids[c], (int)up_ids[c], (int)lo_ids[c], &type);
        if (k < 0) continue;
        int nonzero = 0;
        for (int t = 0; t < n_usr; t++) {
            if (qkc[t] != 0.0) { nonzero = 1; break; }
        }
        if (!nonzero) continue;

        ok_tmp[c] = 1;
        bethe_tmp[c] = bethe[0];
        born_tmp[c * 2 + 0] = bethe[1];
        born_tmp[c * 2 + 1] = bethe[2];

        double glo = gfac_level_gstat(GetLevel((int)lo_ids[c]));
        double be = (e + bte) / bms;
        for (int t = 0; t < n_usr; t++) {
            double eu = hdr.usr_egrid[t];
            if (scaled_te) eu *= be;
            double a = (usr_type == 1) ? (eu + be) : eu;
            a *= (1.0 + 0.5 * FINE_STRUCTURE_CONST2 * a);
            double om = qkc[t];
            eg_tmp_ev[c * (size_t)n_usr + (size_t)t] = eu * HARTREE_EV;
            om_tmp[c * (size_t)n_usr + (size_t)t]    = om;
            xs_tmp[c * (size_t)n_usr + (size_t)t]    = (PI * AREA_AU20 / (2.0 * a * glo)) * om;
        }
    }

    PyBuffer_Release(&b_lo); PyBuffer_Release(&b_up);
    SetOptionExcitation("excitation:ce_uff", NULL, 0, 0.0);
    SetUTA(prev_iu, prev_ici);

    size_t n_keep = 0;
    for (size_t c = 0; c < n_cand; c++) if (ok_tmp[c]) n_keep++;
    size_t kn = n_keep > 0 ? n_keep : 1;
    int32_t *v_idx   = (int32_t *)malloc(kn * sizeof(int32_t));
    double  *v_bethe = (double *)malloc(kn * sizeof(double));
    double  *v_born  = (double *)malloc(kn * 2 * sizeof(double));
    double  *v_eg    = (double *)malloc(kn * (size_t)n_usr * sizeof(double));
    double  *v_om    = (double *)malloc(kn * (size_t)n_usr * sizeof(double));
    double  *v_xs    = (double *)malloc(kn * (size_t)n_usr * sizeof(double));
    size_t p = 0;
    for (size_t c = 0; c < n_cand; c++) {
        if (!ok_tmp[c]) continue;
        v_idx[p] = (int32_t)c;
        v_bethe[p] = bethe_tmp[c];
        memcpy(v_born + p * 2, born_tmp + c * 2, 2 * sizeof(double));
        memcpy(v_eg + p * (size_t)n_usr, eg_tmp_ev + c * (size_t)n_usr, (size_t)n_usr * sizeof(double));
        memcpy(v_om + p * (size_t)n_usr, om_tmp    + c * (size_t)n_usr, (size_t)n_usr * sizeof(double));
        memcpy(v_xs + p * (size_t)n_usr, xs_tmp    + c * (size_t)n_usr, (size_t)n_usr * sizeof(double));
        p++;
    }
    free(ok_tmp); free(bethe_tmp); free(born_tmp); free(eg_tmp_ev); free(om_tmp); free(xs_tmp);

    PyObject *b0  = PyBytes_FromStringAndSize((const char *)v_idx,   (Py_ssize_t)(n_keep * sizeof(int32_t)));
    PyObject *b1  = PyBytes_FromStringAndSize((const char *)v_bethe, (Py_ssize_t)(n_keep * sizeof(double)));
    PyObject *b2  = PyBytes_FromStringAndSize((const char *)v_born,  (Py_ssize_t)(n_keep * 2 * sizeof(double)));
    PyObject *beg = PyBytes_FromStringAndSize((const char *)v_eg,    (Py_ssize_t)(n_keep * (size_t)n_usr * sizeof(double)));
    PyObject *b3  = PyBytes_FromStringAndSize((const char *)v_om,    (Py_ssize_t)(n_keep * (size_t)n_usr * sizeof(double)));
    PyObject *b4  = PyBytes_FromStringAndSize((const char *)v_xs,    (Py_ssize_t)(n_keep * (size_t)n_usr * sizeof(double)));
    free(v_idx); free(v_bethe); free(v_born); free(v_eg); free(v_om); free(v_xs);

    PyObject *ret = Py_BuildValue("(iiiOOOOOO)", hdr.qk_mode, usr_type, n_usr, beg, b0, b1, b2, b3, b4);
    Py_DECREF(beg);
    Py_DECREF(b0); Py_DECREF(b1); Py_DECREF(b2); Py_DECREF(b3); Py_DECREF(b4);
    return ret;
}

/*
 * compute_ci_uta_subband(b_fids_bytes, f_fids_bytes, emin_ha, emax_ha, emax0_ha, k_pairs, nele, pure_uta)
 */
static PyObject *py_compute_ci_uta_subband(PyObject *self, PyObject *args) {
    sync_fac_omp_threads();
    Py_buffer b_bf, b_ff;
    double emin_ha = 0.0, emax_ha = 0.0, emax0_ha = 0.0;
    int k_pairs = 0, nele = 0, pure_uta = 0;
    if (!PyArg_ParseTuple(args, "y*y*dddii|i", &b_bf, &b_ff, &emin_ha, &emax_ha, &emax0_ha, &k_pairs, &nele, &pure_uta)) {
        return NULL;
    }
    size_t n_cand = (size_t)b_bf.len / sizeof(int32_t);
    const int32_t *b_ids = (const int32_t *)b_bf.buf;
    const int32_t *f_ids = (const int32_t *)b_ff.buf;

    int prev_iu = 0, prev_ici = 0;
    CurrentUTA(&prev_iu, &prev_ici);
    SetUTA(1, prev_ici);
    SetOptionIonization("ionization:ci_uff", NULL, -1, 0.0);

    int auta = (pure_uta != 0 && UTAGrid() != 0) ? 1 : 0;

    int qk_mode_uta = 0;
    int te_set = 0, e_set = 0, usr_set = 0;
    int n_te0 = 0, n_eg0 = 0, n_usr0 = 0, utype0 = -1;
    double saved_te[MAXNTE], saved_eg[MAXNE], saved_usr[MAXNUSR];
    load_ci_user_grids(
        nele, &qk_mode_uta, &te_set, &e_set, &usr_set,
        &n_te0, &n_eg0, &n_usr0, &utype0,
        saved_te, saved_eg, saved_usr
    );
    (void)qk_mode_uta;
    int n_eg_req = (n_eg0 > 0) ? n_eg0 : 6;

    double e_mid = 0.5 * (emin_ha + emax_ha);
    double emin_eg = 0.05 * e_mid;
    double emax_eg = 8.0 * e_mid;
    if (auta) {
        if (te_set) SetIEGridDetail(n_te0, saved_te);
        else SetIEGrid(-1, emin_ha, emax_ha);
        if (e_set) SetCIEGridDetail(n_eg0, saved_eg);
        else SetCIEGrid(n_eg_req, emin_eg, emax_eg, -e_mid);
    } else {
        if (te_set) {
            SetIEGridDetail(n_te0, saved_te);
        } else {
            double ratio = (emax_ha - emin_ha) / e_mid;
            if (ratio < 0.1) SetIEGrid(1, e_mid, emax_ha);
            else if (ratio < 0.5) SetIEGrid(2, emin_ha, emax_ha);
            else SetIEGrid((k_pairs == 2) ? 2 : 3, emin_ha, emax_ha);
        }
        if (emax_eg < emax0_ha) {
            emax_eg = 50.0 * e_mid;
            if (emax_eg > emax0_ha) emax_eg = emax0_ha;
        }
        if (e_set) SetCIEGridDetail(n_eg0, saved_eg);
        else SetCIEGrid(n_eg_req, emin_eg, emax_eg, e_mid);
    }

    CI_HEADER hdr;
    memset(&hdr, 0, sizeof(hdr));
    PrepCIHeader(&hdr, nele);
    if (usr_set) {
        SetUsrCIEGridDetail(n_usr0, saved_usr);
        SetUsrCIEGridType((utype0 >= 0) ? utype0 : 1);
        PrepCIHeader(&hdr, nele);
    } else {
        SetUsrCIEGridDetail(hdr.n_egrid, hdr.egrid);
        SetUsrCIEGridType(1);
        PrepCIHeader(&hdr, nele);
    }

    int n_eg = hdr.n_egrid;
    int n_usr = hdr.n_usr;
    int usr_type = hdr.usr_egrid_type;
    int scaled_te = (hdr.tegrid && hdr.tegrid[0] < 0.0) ? 1 : 0;

    SetTransitionOptions(2, 1, 4, 4);
    if (auta) SetRRTEGrid(-1, e_mid, e_mid);
    else SetRRTEGrid(1, e_mid, e_mid);
    SetPEGridLimits(0.05, 8.0, 0);
    SetPEGridDetail(n_eg, hdr.egrid);
    PrepRREGrids(e_mid, emax0_ha);

    /* Pre-warm BEScale sequentially on bound orbitals before OpenMP loop */
    int n_bounds_all = GetNumBounds();
    for (int kb = 0; kb < n_bounds_all; kb++) {
        BEScale(kb, 1.0);
    }

    double bte = 0.0;
    BornFormFactorTE(&bte);
    double bms = BornMass();

    size_t alloc_n = n_cand > 0 ? n_cand : 1;
    int32_t *kl_tmp = (int32_t *)malloc(alloc_n * sizeof(int32_t));
    double *par_tmp = (double *)calloc(alloc_n * 4, sizeof(double));
    double *eg_tmp  = (double *)calloc(alloc_n * (size_t)n_usr, sizeof(double));
    double *str_tmp = (double *)calloc(alloc_n * (size_t)n_usr, sizeof(double));
    double *xs_tmp  = (double *)calloc(alloc_n * (size_t)n_usr, sizeof(double));
    if (!kl_tmp || !par_tmp || !eg_tmp || !str_tmp || !xs_tmp) {
        free(kl_tmp); free(par_tmp); free(eg_tmp); free(str_tmp); free(xs_tmp);
        SetOptionIonization("ionization:ci_uff", NULL, 0, 0.0);
        SetUTA(prev_iu, prev_ici);
        PyBuffer_Release(&b_bf); PyBuffer_Release(&b_ff);
        return PyErr_NoMemory();
    }

    /* Stock FAC runs IonizeStrengthUTA serially (ionization.c:1894) because
     * IonizeStrengthUTA0 mutates file-scope static xusr/log_xusr/xeg/sigma arrays. */
    for (size_t c = 0; c < n_cand; c++) {
        double qku[MAXNUSR], qkc[16];
        memset(qku, 0, sizeof(qku));
        memset(qkc, 0, sizeof(qkc));
        double te = 0.0;
        int nq = IonizeStrengthUTA(qku, qkc, &te, (int)b_ids[c], (int)f_ids[c]);
        kl_tmp[c] = (int32_t)nq;
        if (nq < 0) continue;

        for (int p = 0; p < 4; p++) par_tmp[c * 4 + (size_t)p] = qkc[p];
        double gb = gfac_level_gstat(GetLevel((int)b_ids[c]));
        double be = (te + bte) / bms;
        for (int t = 0; t < n_usr; t++) {
            double e1 = hdr.usr_egrid[t];
            if (scaled_te) e1 *= be;
            double a = (usr_type == 1) ? (e1 + be) : e1;
            a *= (1.0 + 0.5 * FINE_STRUCTURE_CONST2 * a);
            eg_tmp[c * (size_t)n_usr + (size_t)t]  = e1 * HARTREE_EV;
            str_tmp[c * (size_t)n_usr + (size_t)t] = qku[t];
            xs_tmp[c * (size_t)n_usr + (size_t)t]  = (AREA_AU20 / (2.0 * a * gb)) * qku[t];
        }
    }

    PyBuffer_Release(&b_bf); PyBuffer_Release(&b_ff);
    SetOptionIonization("ionization:ci_uff", NULL, 0, 0.0);
    SetUTA(prev_iu, prev_ici);

    size_t n_keep = 0;
    for (size_t c = 0; c < n_cand; c++) if (kl_tmp[c] >= 0) n_keep++;
    size_t kn = n_keep > 0 ? n_keep : 1;
    int32_t *v_idx = (int32_t *)malloc(kn * sizeof(int32_t));
    int32_t *v_kl  = (int32_t *)malloc(kn * sizeof(int32_t));
    double  *v_par = (double *)malloc(kn * 4 * sizeof(double));
    double  *v_eg  = (double *)malloc(kn * (size_t)n_usr * sizeof(double));
    double  *v_str = (double *)malloc(kn * (size_t)n_usr * sizeof(double));
    double  *v_xs  = (double *)malloc(kn * (size_t)n_usr * sizeof(double));
    size_t p = 0;
    for (size_t c = 0; c < n_cand; c++) {
        if (kl_tmp[c] < 0) continue;
        v_idx[p] = (int32_t)c;
        v_kl[p]  = kl_tmp[c];
        memcpy(v_par + p * 4, par_tmp + c * 4, 4 * sizeof(double));
        memcpy(v_eg  + p * (size_t)n_usr, eg_tmp  + c * (size_t)n_usr, (size_t)n_usr * sizeof(double));
        memcpy(v_str + p * (size_t)n_usr, str_tmp + c * (size_t)n_usr, (size_t)n_usr * sizeof(double));
        memcpy(v_xs  + p * (size_t)n_usr, xs_tmp  + c * (size_t)n_usr, (size_t)n_usr * sizeof(double));
        p++;
    }
    free(kl_tmp); free(par_tmp); free(eg_tmp); free(str_tmp); free(xs_tmp);

    PyObject *b0  = PyBytes_FromStringAndSize((const char *)v_idx, (Py_ssize_t)(n_keep * sizeof(int32_t)));
    PyObject *b1  = PyBytes_FromStringAndSize((const char *)v_kl,  (Py_ssize_t)(n_keep * sizeof(int32_t)));
    PyObject *b2  = PyBytes_FromStringAndSize((const char *)v_par, (Py_ssize_t)(n_keep * 4 * sizeof(double)));
    PyObject *beg = PyBytes_FromStringAndSize((const char *)v_eg,  (Py_ssize_t)(n_keep * (size_t)n_usr * sizeof(double)));
    PyObject *b3  = PyBytes_FromStringAndSize((const char *)v_str, (Py_ssize_t)(n_keep * (size_t)n_usr * sizeof(double)));
    PyObject *b4  = PyBytes_FromStringAndSize((const char *)v_xs,  (Py_ssize_t)(n_keep * (size_t)n_usr * sizeof(double)));
    free(v_idx); free(v_kl); free(v_par); free(v_eg); free(v_str); free(v_xs);

    PyObject *ret = Py_BuildValue("(iiiOOOOOO)", hdr.qk_mode, usr_type, n_usr, beg, b0, b1, b2, b3, b4);
    Py_DECREF(beg);
    Py_DECREF(b0); Py_DECREF(b1); Py_DECREF(b2); Py_DECREF(b3); Py_DECREF(b4);
    return ret;
}

static PyMethodDef BridgeMethods[] = {
    {"construct_hamiltons", py_construct_hamiltons, METH_VARARGS,
     "Build packed upper-triangular Hamiltonians across all symmetries in memory."},
    {"commit_eigen_and_extract_levels", py_commit_eigen_and_extract_levels, METH_VARARGS,
     "Inject GPU eigenvalues/eigenvectors deterministically and extract full float64 level & mixing tables."},
    {"build_unmixed_tr_operators", py_build_unmixed_tr_operators, METH_VARARGS,
     "Assemble unmixed CSF multipole operator tensors D[naw, nb1, nb2] in memory."},
    {"eval_fac_tr_pairs", py_eval_fac_tr_pairs, METH_VARARGS,
     "Evaluate native FAC TRMultipole on given (lower, upper) pairs for float64 reference validation."},
    {"read_all_levels_raw", py_read_all_levels_raw, METH_VARARGS,
     "Read FAC live LEVEL array directly in float64."},
    {"prep_and_build_rr_subband", py_prep_and_build_rr_subband, METH_VARARGS,
     "Stage-2: Assemble unmixed free-bound Z[K, nb_f, nb_b] and radial Qk tables for one RR sub-band."},
    {"finalize_rr_channels", py_finalize_rr_channels, METH_VARARGS,
     "Stage-2: Run exact FAC BoundFreeOSFit and convert GPU-contracted tq to float64 PI/RR cross sections."},
    {"cleanup_rec_subband", py_cleanup_rec_subband, METH_VARARGS,
     "Stage-2: Free continuum radial/pk/qk caches between sub-bands."},
    {"prep_and_build_ai_subband", py_prep_and_build_ai_subband, METH_VARARGS,
     "Stage-2: Assemble unmixed 2e+1e Auger operator tensors W[n_eg*nkappaf, nb_f, nb_b] for one AI sub-band."},
    {"eval_fac_rr_pairs", py_eval_fac_rr_pairs, METH_VARARGS,
     "Evaluate native FAC BoundFreeOS on (bound, free) pairs in float64 for reference validation."},
    {"eval_fac_ai_pairs", py_eval_fac_ai_pairs, METH_VARARGS,
     "Evaluate native FAC AutoionizeRate on (bound, free) pairs in float64 for reference validation."},
    {"init_ce_session", py_init_ce_session, METH_VARARGS,
     "Stage-3: Compute outer-shell binding energy ei and inspect CE options."},
    {"prep_and_build_ce_subband", py_prep_and_build_ce_subband, METH_VARARGS,
     "Stage-3: OpenMP precompute CE radial Pk/Qk tables and pack compact unmixed Z tensors for one sub-band."},
    {"cleanup_ce_subband", py_cleanup_ce_subband, METH_VARARGS,
     "Stage-3: Free CE radial Qk/Pk caches between sub-bands."},
    {"eval_fac_ce_pairs", py_eval_fac_ce_pairs, METH_VARARGS,
     "Stage-3: Evaluate native FAC CollisionStrength on (lower, upper) pairs in float64 for reference validation."},
    {"init_ci_session", py_init_ci_session, METH_VARARGS,
     "Stage-3: Initialize ionization.c static grids (0 orbital loops) and capture active gauge/mode."},
    {"prep_and_build_ci_subband", py_prep_and_build_ci_subband, METH_VARARGS,
     "Stage-3: OpenMP precompute CI free-bound radial tables and pack compact Z tensors for one sub-band."},
    {"finalize_ci_channels", py_finalize_ci_channels, METH_VARARGS,
     "Stage-3: OpenMP-parallel exact BED + SVDFit finalizer converting GPU-contracted tq/cmax to float64 CI tables."},
    {"cleanup_ci_subband", py_cleanup_ci_subband, METH_VARARGS,
     "Stage-3: Free CI radial caches and restore transition gauge/mode on final cleanup."},
    {"eval_fac_ci_pairs", py_eval_fac_ci_pairs, METH_VARARGS,
     "Stage-3: Evaluate native FAC IonizeStrength on (bound, free) pairs in float64 for reference validation."},
    {"export_radial_potential_and_bounds", py_export_radial_potential_and_bounds, METH_VARARGS,
     "Stage-4: Export live POTENTIAL, bound orbitals, and stateless float64 bound-bound Yk(r)/r for GPU."},
    {"prep_ce_subband_gpu_inputs", py_prep_ce_subband_gpu_inputs, METH_VARARGS,
     "Stage-4: Prepare compact CE partial-wave/Slater/Qk job lists and angular Z tensors for GPU radial kernels."},
    {"prep_ai_subband_gpu_inputs", py_prep_ai_subband_gpu_inputs, METH_VARARGS,
     "Stage-4: Prepare unique AI continuum orbitals and AIRadialPk keys for GPU radial kernels."},
    {"build_ai_subband_from_gpu_pk", py_build_ai_subband_from_gpu_pk, METH_VARARGS,
     "Stage-4: Assemble compact AI W tensors in OpenMP from GPU-computed AIRadialPk values."},
    {"prep_rr_subband_gpu_inputs", py_prep_rr_subband_gpu_inputs, METH_VARARGS,
     "Stage-4.2: Prepare unique RR continuum/E1 multipole tasks and compact Z blocks for GPU."},
    {"prep_ci_subband_gpu_inputs", py_prep_ci_subband_gpu_inputs, METH_VARARGS,
     "Stage-4.2: Prepare unique CI continuum/E1 multipole tasks and compact Z blocks for GPU."},
    {"compute_tr_uta_pairs", py_compute_tr_uta_pairs, METH_VARARGS,
     "Stage-5: Pure float64 OpenMP UTA and hybrid DLA<->UTA radiative transitions."},
    {"compute_rr_uta_subband", py_compute_rr_uta_subband, METH_VARARGS,
     "Stage-5: Pure float64 OpenMP UTA and hybrid DLA<->UTA RR/PI subband."},
    {"compute_ai_uta_subband", py_compute_ai_uta_subband, METH_VARARGS,
     "Stage-5: Pure float64 OpenMP UTA and hybrid DLA<->UTA Auger AI subband."},
    {"compute_ce_uta_subband", py_compute_ce_uta_subband, METH_VARARGS,
     "Stage-5: Pure float64 OpenMP UTA and hybrid DLA<->UTA CE subband."},
    {"compute_ci_uta_subband", py_compute_ci_uta_subband, METH_VARARGS,
     "Stage-5: Pure float64 OpenMP UTA and hybrid DLA<->UTA CI subband."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef bridgemodule = {
    PyModuleDef_HEAD_INIT,
    "_bridge",
    "fac2 zero-ASCII in-memory bridge into libfac",
    -1,
    BridgeMethods
};

PyMODINIT_FUNC PyInit__bridge(void) {
    return PyModule_Create(&bridgemodule);
}
