/*
 * fac2/_radial_math.h — Device-agnostic IEEE-754 float64 radial & angular math
 * for GPU/CPU continuum Dirac solving and distorted-wave Slater integrals.
 *
 * Exact, stateless translation of FAC's faclib angular.c, interpolation.c,
 * uvip3p.f, uvip3c.f, uvip3i.f, orbital.c (RadialFree / DiracSmall),
 * radial.c (Integrate / IntegrateSinCos / GetYk), and excitation.c (Born).
 *
 * Compiles cleanly under both gcc (-O3 -fPIC) and nvcc (-O3 -arch=sm_70).
 */
#ifndef FAC2_RADIAL_MATH_H
#define FAC2_RADIAL_MATH_H

#include <math.h>
#include <stdint.h>
#include <stddef.h>

#ifdef __CUDACC__
#define FAC2_HD __host__ __device__
#else
#define FAC2_HD
#endif

/* Exact FAC constants from fac/faclib/consts.h */
#define FAC2_PI       3.14159265359
#define FAC2_TWO_PI   6.28318530718
#define FAC2_ONETHIRD 0.33333333333
#define FAC2_ALPHA    7.2973525664E-3
#define FAC2_ALPHA2   5.325135447834E-5
#define FAC2_EPS30    1.0E-30
#define FAC2_EPS10    1.0E-10
#define FAC2_EPS6     1.0E-06
#define FAC2_EPS5     1.0E-05
#define FAC2_EPS4     1.0E-04
#define FAC2_EPS3     1.0E-03
#define FAC2_NKSEP    5
#define FAC2_NKSEP1   6
#define FAC2_CBMULT   2
#define FAC2_NGOSK    256
#define FAC2_NKINT    256
#define FAC2_XBORN    (-0.5)
#define FAC2_MAXNKL   50
#define FAC2_MAXNE    32
#define FAC2_MAXNTE   6
#define FAC2_G_COULOMB   1
#define FAC2_G_BABUSHKIN 2
#define FAC2_MMFR        25

#define FAC2_ISODD(x)  (((x) & 1) != 0)
#define FAC2_ISEVEN(x) (((x) & 1) == 0)

/* Strided scratch indexing: stride=1 on host, stride=n_workers on CUDA for coalescing */
#define FAC2_AT(ptr, idx) ((ptr)[(size_t)(idx) * stride])

typedef struct {
    int maxrp;
    int flag;
    int pse;
    int mps;
    int ips;
    int ib;
    int nb_pot;
    int r_core;
    int veff_corr;
    int zorb;
    int intscm;
    double qr;
    double ar;
    double br;
    double tps;
    double bps;
    double mbps;
    double residual_z;
    double atom_z1;
    double atom_atomic_number;
    double atom_rms0;
    double emin_amp;
    double wave_zero;
    double intscp1;
    double intscp2;
    double intscp3;
    const double *rad;
    const double *rho;
    const double *dr_drho;
    const double *dr_drho2;
    const double *vtr;
    const double *Z;
    const double *ZPS;
    const double *a1dr;
    const double *a2dr;
    const double *a3dr;
    /* Flattened [FAC2_NKSEP1 * maxrp] */
    const double *VT;
    const double *dVT;
    const double *dVT2;
} Fac2PotView;

typedef struct {
    int n;
    int kappa;
    int kv;
    int ilast;
    double energy;
    double qr_norm;
    const double *large;
    const double *small;
} Fac2OrbView;

typedef struct {
    int bnk;
    int nk;
    double bte;
    double bms;
    double te;
    const double *k;
    const double *logk;
    const double *fk;
} Fac2BornFormView;

/* 22 double slots + 2 int32 slots, each of logical length slot_len with stride */
typedef struct {
    size_t stride;
    int slot_len;
    double *r_tmp;    /* 0 */
    double *r1;       /* 1 */
    double *x;        /* 2 */
    double *y;        /* 3 */
    double *x1;       /* 4 */
    double *x2;       /* 5 */
    double *y1;       /* 6 */
    double *y2;       /* 7 */
    double *phase;    /* 8 */
    double *dphase;   /* 9 */
    double *dphasep;  /* 10 */
    double *z;        /* 11 (also ri) */
    double *u;        /* 12 (also wi in sc2) */
    double *w;        /* 13 */
    double *xi;       /* 14 */
    double *yi;       /* 15 */
    double *wi;       /* 16 (also zi in sc2) */
    double *vi;       /* 17 (private pot->W in sc2) */
    double *ui;       /* 18 (private pot->dW in sc2) */
    double *yk_f;     /* 19 */
    double *yk_zk;    /* 20 */
    double *yk_xk;    /* 21 */
    int32_t *ix;      /* int slot 0 */
    int32_t *iy;      /* int slot 1 */
} Fac2IntScratch;

#define FAC2_INT_NSLOTS_D 22
#define FAC2_INT_NSLOTS_I 2

static inline FAC2_HD Fac2IntScratch fac2_make_int_scratch(
    double *d_pool, int32_t *i_pool, int slot_len, size_t stride, size_t tid
) {
    Fac2IntScratch s;
    size_t step = (size_t)slot_len * stride;
    s.stride = stride;
    s.slot_len = slot_len;
    s.r_tmp   = d_pool +  0 * step + tid;
    s.r1      = d_pool +  1 * step + tid;
    s.x       = d_pool +  2 * step + tid;
    s.y       = d_pool +  3 * step + tid;
    s.x1      = d_pool +  4 * step + tid;
    s.x2      = d_pool +  5 * step + tid;
    s.y1      = d_pool +  6 * step + tid;
    s.y2      = d_pool +  7 * step + tid;
    s.phase   = d_pool +  8 * step + tid;
    s.dphase  = d_pool +  9 * step + tid;
    s.dphasep = d_pool + 10 * step + tid;
    s.z       = d_pool + 11 * step + tid;
    s.u       = d_pool + 12 * step + tid;
    s.w       = d_pool + 13 * step + tid;
    s.xi      = d_pool + 14 * step + tid;
    s.yi      = d_pool + 15 * step + tid;
    s.wi      = d_pool + 16 * step + tid;
    s.vi      = d_pool + 17 * step + tid;
    s.ui      = d_pool + 18 * step + tid;
    s.yk_f    = d_pool + 19 * step + tid;
    s.yk_zk   = d_pool + 20 * step + tid;
    s.yk_xk   = d_pool + 21 * step + tid;
    s.ix      = i_pool +  0 * step + tid;
    s.iy      = i_pool +  1 * step + tid;
    return s;
}

/* 12 double slots for continuum Dirac solver */
typedef struct {
    size_t stride;
    int slot_len;
    double *W;       /* 0 */
    double *veff0;   /* 1 */
    double *veff;    /* 2 */
    double *dwork;   /* 3 */
    double *dwork1;  /* 4 */
    double *dwork2;  /* 5 */
    double *dwork3;  /* 6 */
    double *tri_dl;  /* 7 */
    double *tri_d;   /* 8 */
    double *tri_du;  /* 9 */
    double *tri_du2; /* 10 */
    double *tri_rhs; /* 11 */
} Fac2DiracScratch;

#define FAC2_DIRAC_NSLOTS_D 12

static inline FAC2_HD Fac2DiracScratch fac2_make_dirac_scratch(
    double *d_pool, int slot_len, size_t stride, size_t tid
) {
    Fac2DiracScratch s;
    size_t step = (size_t)slot_len * stride;
    s.stride  = stride;
    s.slot_len = slot_len;
    s.W       = d_pool +  0 * step + tid;
    s.veff0   = d_pool +  1 * step + tid;
    s.veff    = d_pool +  2 * step + tid;
    s.dwork   = d_pool +  3 * step + tid;
    s.dwork1  = d_pool +  4 * step + tid;
    s.dwork2  = d_pool +  5 * step + tid;
    s.dwork3  = d_pool +  6 * step + tid;
    s.tri_dl  = d_pool +  7 * step + tid;
    s.tri_d   = d_pool +  8 * step + tid;
    s.tri_du  = d_pool +  9 * step + tid;
    s.tri_du2 = d_pool + 10 * step + tid;
    s.tri_rhs = d_pool + 11 * step + tid;
    return s;
}

/* ============================================================================
 * 1. Angular & Racah Helpers (angular.c, config.c, orbital.c)
 * ============================================================================ */

static inline FAC2_HD int fac2_iabs(int x) { return (x < 0) ? -x : x; }
static inline FAC2_HD int fac2_imin(int a, int b) { return (a < b) ? a : b; }
static inline FAC2_HD int fac2_imax(int a, int b) { return (a > b) ? a : b; }
static inline FAC2_HD double fac2_dmin(double a, double b) { return (a < b) ? a : b; }
static inline FAC2_HD double fac2_dmax(double a, double b) { return (a > b) ? a : b; }

static inline FAC2_HD int fac2_get_j_from_kappa(int kappa) {
    return 2 * fac2_iabs(kappa) - 1;
}

static inline FAC2_HD int fac2_get_l_from_kappa(int kappa) {
    int j = 2 * fac2_iabs(kappa) - 1;
    return (kappa < 0) ? (j - 1) : (j + 1);
}

static inline FAC2_HD void fac2_get_jl_from_kappa(int kappa, int *j, int *kl) {
    int jj = 2 * fac2_iabs(kappa) - 1;
    *j = jj;
    *kl = (kappa < 0) ? (jj - 1) : (jj + 1);
}

static inline FAC2_HD int fac2_get_kappa_from_jl(int j, int kl) {
    if (j <= 0 || kl < 0) return 0;
    return (kl - j) * (j + 1) / 2;
}

static inline FAC2_HD int fac2_idx_vt(int kappa) {
    int k = 2 * (fac2_iabs(kappa) - 1) + ((kappa > 0) ? 1 : 0);
    if (k >= FAC2_NKSEP) k = -1;
    return k + 1;
}

/* Exact match to fac/faclib/angular.c:101-113 */
static inline FAC2_HD int fac2_triangle(int j1, int j2, int j3) {
    int i = j2 - j3;
    j1++;
    j2++;
    j3++;
    return (j1 >= fac2_iabs(i) + 1 && j1 <= j2 + j3 - 1) ? 1 : 0;
}

/* Exact match to fac/faclib/angular.c:149-224 for (j1, j2, j3, 1, 0, -1) */
static inline FAC2_HD double fac2_w3j_10m1(int j1, int j2, int j3, const double *ln_fact) {
    if (!fac2_triangle(j1, j2, j3)) return 0.0;
    if (1 > j1 || 1 > j3) return 0.0;
    int ik[14];
    ik[0]  = (j1 + j2 - j3) / 2;
    ik[1]  = (j1 - j2 + j3) / 2;
    ik[2]  = (-j1 + j2 + j3) / 2;
    ik[3]  = (j1 + j2 + j3 + 2) / 2;
    ik[4]  = (j1 - 1) / 2;
    ik[5]  = (j1 + 1) / 2;
    ik[6]  = j2 / 2;
    ik[7]  = j2 / 2;
    ik[8]  = (j3 + 1) / 2;
    ik[9]  = (j3 - 1) / 2;
    ik[10] = (j2 - j3 - 1) / 2;
    ik[11] = (j1 - j3) / 2;
    ik[12] = (j3 - j2 + 1) / 2;
    ik[13] = (j1 - j2 + 1) / 2;

    double delta = -ln_fact[ik[3]];
    for (int i = 0; i < 3; i++) delta += ln_fact[ik[i]];
    for (int i = 4; i < 10; i++) delta += ln_fact[ik[i]];

    int kmin = fac2_imax(0, fac2_imax(ik[10], ik[11]));
    int kmax = fac2_imin(ik[0], fac2_imin(ik[4], ik[7]));
    double sumk[64];
    double a = 1.0e30;
    int nt = 0;
    for (int k = kmin; k <= kmax && nt < 64; k++, nt++) {
        double v = ln_fact[k]
                 + ln_fact[ik[0] - k]
                 + ln_fact[ik[4] - k]
                 + ln_fact[ik[7] - k]
                 + ln_fact[ik[12] + k]
                 + ln_fact[k - ik[11]];
        sumk[nt] = v;
        if (v < a) a = v;
    }
    double qsum = 0.0;
    for (int k = kmin, i = 0; k <= kmax && i < 64; k++, i++) {
        double b = exp(-(sumk[i] - a));
        if (FAC2_ISODD(k)) b = -b;
        qsum += b;
    }
    if (FAC2_ISODD(ik[13])) qsum = -qsum;
    return exp(0.5 * delta - a) * qsum;
}

static inline FAC2_HD double fac2_reduced_cl(int ja, int k, int jb, const double *ln_fact) {
    double r = sqrt((ja + 1.0) * (jb + 1.0)) * fac2_w3j_10m1(ja, k, jb, ln_fact);
    if (FAC2_ISODD((ja + 1) / 2)) r = -r;
    return r;
}

/* Exact match to fac/faclib/angular.c:246-312 */
static inline FAC2_HD double fac2_w6j(
    int j1, int j2, int j3, int i1, int i2, int i3, const double *ln_fact
) {
    if (!(fac2_triangle(j1, j2, j3) &&
          fac2_triangle(j1, i2, i3) &&
          fac2_triangle(i1, j2, i3) &&
          fac2_triangle(i1, i2, j3))) {
        return 0.0;
    }
    int n1 = (j1 + j2 + j3) / 2;
    int n2 = (i2 + i1 + j3) / 2;
    int n3 = (j1 + i2 + i3) / 2;
    int n4 = (j2 + i1 + i3) / 2;
    int n5 = (j1 + j2 + i2 + i1) / 2;
    int n6 = (j1 + i1 + j3 + i3) / 2;
    int n7 = (j2 + i2 + j3 + i3) / 2;

    int kmin = fac2_imax(fac2_imax(n1, n2), fac2_imax(n3, n4)) + 1;
    int kmax = fac2_imin(n5, fac2_imin(n6, n7)) + 1;

    double r = 1.0;
    int ic = 0;
    for (int k = kmin + 1; k <= kmax; k++) {
        int ki = kmax - ic;
        r = 1.0 - (r * (double)ki * (n5 - ki + 2.0) * (n6 - ki + 2.0) * (n7 - ki + 2.0)) /
                  (((double)ki - 1.0 - n1) * ((double)ki - 1.0 - n2) *
                   ((double)ki - 1.0 - n3) * ((double)ki - 1.0 - n4));
        ic++;
    }

    double a = (ln_fact[kmin]
              - ln_fact[kmin - n1 - 1]
              - ln_fact[kmin - n2 - 1]
              - ln_fact[kmin - n3 - 1]
              - ln_fact[kmin - n4 - 1]
              - ln_fact[n5 + 1 - kmin]
              - ln_fact[n6 + 1 - kmin]
              - ln_fact[n7 + 1 - kmin])
             + 0.5 * (ln_fact[n1 - j1] + ln_fact[n1 - j2] + ln_fact[n1 - j3] - ln_fact[n1 + 1]
                    + ln_fact[n2 - i2] + ln_fact[n2 - i1] + ln_fact[n2 - j3] - ln_fact[n2 + 1]
                    + ln_fact[n3 - j1] + ln_fact[n3 - i2] + ln_fact[n3 - i3] - ln_fact[n3 + 1]
                    + ln_fact[n4 - j2] + ln_fact[n4 - i1] + ln_fact[n4 - i3] - ln_fact[n4 + 1]);

    r *= exp(a);
    if (FAC2_ISEVEN(n5 + kmin)) r = -r;
    if (FAC2_ISODD((j1 + j2 + i1 + i2) / 2)) r = -r;
    return r;
}

/* ============================================================================
 * 2. Akima Splines (UVIP3I, UVIP3C, UVIP3P with SCALEXY) & NewtonCotes / Simpson
 * ============================================================================ */

static inline FAC2_HD double fac2_simpson_strided(const double *x, size_t stride, int i0, int i1) {
    double b = FAC2_AT(x, i0);
    double a = 0.0;
    int i;
    for (i = i0 + 1; i < i1; i += 2) a += FAC2_AT(x, i);
    b += 4.0 * a;
    a = 0.0;
    int k = i1 - 1;
    for (i = i0 + 2; i < k; i += 2) a += FAC2_AT(x, i);
    b += 2.0 * a;
    if (i == i1) {
        b += FAC2_AT(x, i1);
        b /= 3.0;
    } else {
        b += FAC2_AT(x, k);
        b /= 3.0;
        b += 0.5 * (FAC2_AT(x, k) + FAC2_AT(x, i1));
    }
    return b;
}

static inline FAC2_HD double fac2_simpson_contig(const double *x, int i0, int i1) {
    return fac2_simpson_strided(x, 1, i0, i1);
}

/* Exact translation of fac/toms/uvip3i.f for NP=3 (II is 1-based in 1..ND-1) */
static inline FAC2_HD void fac2_uvip3i_np3_contig(
    int nd, const double *xd, const double *yd, int ii_1b,
    double *c1, double *c2, double *c3
) {
    #define XD1(k) xd[(k) - 1]
    #define YD1(k) yd[(k) - 1]
    if (nd <= 4) {
        double x0 = XD1(1), y0 = YD1(1);
        double x1 = XD1(2) - x0, y1 = YD1(2) - y0;
        if (nd == 2) {
            *c1 = y1 / x1; *c2 = 0.0; *c3 = 0.0; return;
        }
        double x2 = XD1(3) - x0, y2 = YD1(3) - y0;
        if (nd == 3) {
            double dlt = x1 * x2 * (x2 - x1);
            *c1 = (x2 * x2 * y1 - x1 * x1 * y2) / dlt;
            *c2 = (x1 * y2 - x2 * y1) / dlt;
            *c3 = 0.0;
            return;
        }
        double x3 = XD1(4) - x0, y3 = YD1(4) - y0;
        double dlt = x1 * x2 * x3 * (x2 - x1) * (x3 - x2) * (x3 - x1);
        *c1 = ((x2 * x3) * (x2 * x3) * (x3 - x2) * y1
             + (x3 * x1) * (x3 * x1) * (x1 - x3) * y2
             + (x1 * x2) * (x1 * x2) * (x2 - x1) * y3) / dlt;
        *c2 = (x2 * x3 * (x2 * x2 - x3 * x3) * y1
             + x3 * x1 * (x3 * x3 - x1 * x1) * y2
             + x1 * x2 * (x1 * x1 - x2 * x2) * y3) / dlt;
        *c3 = (x2 * x3 * (x3 - x2) * y1
             + x3 * x1 * (x1 - x3) * y2
             + x1 * x2 * (x2 - x1) * y3) / dlt;
        return;
    }

    int iint = ii_1b;
    double yp0 = 0.0, yp1 = 0.0;
    for (int iept = 1; iept <= 2; iept++) {
        int id0 = iint + iept - 1;
        double x0 = XD1(id0), y0 = YD1(id0);
        double smpef = 0.0, smwtf = 0.0, smpei = 0.0, smwti = 0.0;
        int id1 = id0 - 3, id2 = id0 - 2, id3 = id0 - 1;
        for (int ipe = 1; ipe <= 4; ipe++) {
            if (ipe == 1) { id1 = id0 - 3; id2 = id0 - 2; id3 = id0 - 1; }
            else if (ipe == 2) { id1 = id0 + 1; }
            else if (ipe == 3) { id2 = id0 + 2; }
            else { id3 = id0 + 3; }
            if (id1 < 1 || id2 < 1 || id3 < 1 || id1 > nd || id2 > nd || id3 > nd) continue;
            double x1 = XD1(id1) - x0, x2 = XD1(id2) - x0, x3 = XD1(id3) - x0;
            double y1 = YD1(id1) - y0, y2 = YD1(id2) - y0, y3 = YD1(id3) - y0;
            double dlt = x1 * x2 * x3 * (x2 - x1) * (x3 - x2) * (x3 - x1);
            double pe = ((x2 * x3) * (x2 * x3) * (x3 - x2) * y1
                       + (x3 * x1) * (x3 * x1) * (x1 - x3) * y2
                       + (x1 * x2) * (x1 * x2) * (x2 - x1) * y3) / dlt;
            double sx = x1 + x2 + x3;
            double sy = y1 + y2 + y3;
            double sxx = x1 * x1 + x2 * x2 + x3 * x3;
            double sxy = x1 * y1 + x2 * y2 + x3 * y3;
            double dnm = 4.0 * sxx - sx * sx;
            double b0 = (sxx * sy - sx * sxy) / dnm;
            double b1 = (4.0 * sxy - sx * sy) / dnm;
            double dy0 = -b0;
            double dy1 = y1 - (b0 + b1 * x1);
            double dy2 = y2 - (b0 + b1 * x2);
            double dy3 = y3 - (b0 + b1 * x3);
            double vol = dy0 * dy0 + dy1 * dy1 + dy2 * dy2 + dy3 * dy3;
            double epsln = (YD1(id0) * YD1(id0) + YD1(id1) * YD1(id1)
                          + YD1(id2) * YD1(id2) + YD1(id3) * YD1(id3)) * 1.0e-12;
            if (vol > epsln && vol * sxx > 1.0e-300) {
                double wt = 1.0 / (vol * sxx);
                smpef += pe * wt;
                smwtf += wt;
            } else {
                smpei += pe;
                smwti += 1.0;
            }
        }
        double yp = (smwti < 0.5) ? (smpef / smwtf) : (smpei / smwti);
        if (iept == 1) yp0 = yp;
        else yp1 = yp;
    }
    double dx = XD1(iint + 1) - XD1(iint);
    double dy = YD1(iint + 1) - YD1(iint);
    double a1 = yp0;
    yp1 = yp1 - yp0;
    yp0 = yp0 - dy / dx;
    *c1 = a1;
    *c2 = -(3.0 * yp0 + yp1) / dx;
    *c3 = (2.0 * yp0 + yp1) / (dx * dx);
    #undef XD1
    #undef YD1
}

static inline FAC2_HD double fac2_uvip3s_strided(int n, const double *x, size_t stride, int i_1b) {
    double a0 = FAC2_AT(x, 0), a1 = a0;
    for (int k = 1; k < n; k++) {
        double v = FAC2_AT(x, k);
        if (a0 > v) a0 = v;
        if (a1 < v) a1 = v;
    }
    double da = a1 - a0;
    if (da < 1.0e-100) {
        return 0.5 * (FAC2_AT(x, i_1b - 1) + FAC2_AT(x, i_1b));
    }
    double ncxi[7] = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    double ncyi[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < n; k++) ncyi[k] = FAC2_AT(x, k) / da;
    double c1 = 0.0, c2 = 0.0, c3 = 0.0;
    fac2_uvip3i_np3_contig(n, ncxi, ncyi, i_1b, &c1, &c2, &c3);
    return (ncyi[i_1b - 1] + 0.5 * c1 + FAC2_ONETHIRD * c2 + 0.25 * c3) * da;
}

/* Exact translation of fac/faclib/interpolation.c:513-583 */
static inline FAC2_HD void fac2_newton_cotes_strided(
    double *r, const double *x, size_t stride, int i0, int i1, int m, int id
) {
    if (i1 <= i0) return;
    const double cnc20 = 1.0 / 3.0;
    const double cnc21 = 4.0 / 3.0;
    if (id >= 0) {
        if (m >= 0) {
            double val = FAC2_AT(x, i0);
            double a = 0.0;
            int i;
            for (i = i0 + 1; i < i1; i += 2) a += FAC2_AT(x, i);
            val += 4.0 * a;
            a = 0.0;
            int k = i1 - 1;
            for (i = i0 + 2; i < k; i += 2) a += FAC2_AT(x, i);
            val += 2.0 * a;
            if (i == i1) {
                val += FAC2_AT(x, i1);
                val /= 3.0;
            } else {
                val += FAC2_AT(x, k);
                val /= 3.0;
                val += 0.5 * (FAC2_AT(x, k) + FAC2_AT(x, i1));
            }
            FAC2_AT(r, i1) = val + FAC2_AT(r, i0);
        } else {
            int k = i1 - i0 + 1;
            if (k > 7) k = 7;
            FAC2_AT(r, i0 + 1) = FAC2_AT(r, i0) + fac2_uvip3s_strided(k, x + (size_t)i0 * stride, stride, 1);
            for (int i = i0 + 2; i <= i1; i++) {
                FAC2_AT(r, i) = FAC2_AT(r, i - 2)
                              + cnc20 * (FAC2_AT(x, i - 2) + FAC2_AT(x, i))
                              + cnc21 * FAC2_AT(x, i - 1);
            }
        }
    } else {
        if (m >= 0) {
            double val = FAC2_AT(x, i1);
            double a = 0.0;
            int i;
            for (i = i1 - 1; i > i0; i -= 2) a += FAC2_AT(x, i);
            val += 4.0 * a;
            a = 0.0;
            int k = i0 + 1;
            for (i = i1 - 2; i > k; i -= 2) a += FAC2_AT(x, i);
            val += 2.0 * a;
            if (i == i0) {
                val += FAC2_AT(x, i0);
                val /= 3.0;
            } else {
                val += FAC2_AT(x, k);
                val /= 3.0;
                val += 0.5 * (FAC2_AT(x, k) + FAC2_AT(x, i0));
            }
            FAC2_AT(r, i1) = val + FAC2_AT(r, i0);
        } else {
            int k = i1 - i0 + 1;
            if (k > 7) k = 7;
            int i_off = i1 - (k - 1);
            FAC2_AT(r, i1 - 1) = FAC2_AT(r, i1) + fac2_uvip3s_strided(k, x + (size_t)i_off * stride, stride, i1 - i_off);
            for (int i = i1 - 2; i >= i0; i--) {
                FAC2_AT(r, i) = FAC2_AT(r, i + 2)
                              + cnc20 * (FAC2_AT(x, i + 2) + FAC2_AT(x, i))
                              + cnc21 * FAC2_AT(x, i + 1);
            }
        }
    }
}

/* Exact translation of fac/toms/uvip3c.f for NP=3 on strided arrays */
static inline FAC2_HD void fac2_uvip3c_np3_strided(
    int nd, const double *xd, const double *yd,
    double *c1, double *c2, double *c3, size_t stride
) {
    #define XD1(k) FAC2_AT(xd, (k) - 1)
    #define YD1(k) FAC2_AT(yd, (k) - 1)
    #define C1_1(k) FAC2_AT(c1, (k) - 1)
    #define C2_1(k) FAC2_AT(c2, (k) - 1)
    #define C3_1(k) FAC2_AT(c3, (k) - 1)

    if (nd <= 4) {
        double x0 = XD1(1), y0 = YD1(1);
        double x1 = XD1(2) - x0, y1 = YD1(2) - y0;
        if (nd == 2) {
            double a1 = y1 / x1;
            C1_1(1) = a1; C1_1(2) = a1; C2_1(2) = a1;
            C2_1(1) = 0.0; C3_1(1) = 0.0; C3_1(2) = 0.0;
            return;
        }
        double x2 = XD1(3) - x0, y2 = YD1(3) - y0;
        if (nd == 3) {
            double dlt = x1 * x2 * (x2 - x1);
            double a1 = (x2 * x2 * y1 - x1 * x1 * y2) / dlt;
            double a2 = (x1 * y2 - x2 * y1) / dlt;
            double a12 = 2.0 * a2 * x2 + a1;
            C1_1(1) = a1; C1_1(2) = a1; C1_1(3) = a1;
            C2_1(1) = a2; C2_1(2) = a2; C2_1(3) = a12;
            C3_1(1) = 0.0; C3_1(2) = 0.0; C3_1(3) = 0.0;
            return;
        }
        double x3 = XD1(4) - x0, y3 = YD1(4) - y0;
        double dlt = x1 * x2 * x3 * (x2 - x1) * (x3 - x2) * (x3 - x1);
        double a1 = ((x2 * x3) * (x2 * x3) * (x3 - x2) * y1
                   + (x3 * x1) * (x3 * x1) * (x1 - x3) * y2
                   + (x1 * x2) * (x1 * x2) * (x2 - x1) * y3) / dlt;
        double a2 = (x2 * x3 * (x2 * x2 - x3 * x3) * y1
                   + x3 * x1 * (x3 * x3 - x1 * x1) * y2
                   + x1 * x2 * (x1 * x1 - x2 * x2) * y3) / dlt;
        double a3 = (x2 * x3 * (x3 - x2) * y1
                   + x3 * x1 * (x1 - x3) * y2
                   + x1 * x2 * (x2 - x1) * y3) / dlt;
        double a13 = (3.0 * a3 * x3 + 2.0 * a2) * x3 + a1;
        for (int iint = 1; iint <= nd; iint++) C1_1(iint) = a1;
        for (int iint = 1; iint <= nd - 1; iint++) C2_1(iint) = a2;
        C2_1(nd) = a13;
        for (int iint = 1; iint <= nd; iint++) C3_1(iint) = a3;
        return;
    }

    /* Subcase 1: left endpoint derivative -> C1(ND) */
    {
        double x0 = XD1(1), y0 = YD1(1);
        double x1 = XD1(2) - x0, y1 = YD1(2) - y0;
        double x2 = XD1(3) - x0, y2 = YD1(3) - y0;
        double x3 = XD1(4) - x0, y3 = YD1(4) - y0;
        double dlt = x1 * x2 * x3 * (x2 - x1) * (x3 - x2) * (x3 - x1);
        C1_1(nd) = ((x2 * x3) * (x2 * x3) * (x3 - x2) * y1
                  + (x3 * x1) * (x3 * x1) * (x1 - x3) * y2
                  + (x1 * x2) * (x1 * x2) * (x2 - x1) * y3) / dlt;
    }
    /* Subcase 2: right endpoint derivative -> C2(ND) */
    {
        double x0 = XD1(nd), y0 = YD1(nd);
        double x1 = XD1(nd - 1) - x0, y1 = YD1(nd - 1) - y0;
        double x2 = XD1(nd - 2) - x0, y2 = YD1(nd - 2) - y0;
        double x3 = XD1(nd - 3) - x0, y3 = YD1(nd - 3) - y0;
        double dlt = x1 * x2 * x3 * (x2 - x1) * (x3 - x2) * (x3 - x1);
        C2_1(nd) = ((x2 * x3) * (x2 * x3) * (x3 - x2) * y1
                  + (x3 * x1) * (x3 * x1) * (x1 - x3) * y2
                  + (x1 * x2) * (x1 * x2) * (x2 - x1) * y3) / dlt;
    }
    /* Main intervals 1..ND-1 */
    for (int iint = 1; iint <= nd - 1; iint++) {
        double yp0 = 0.0, yp1 = 0.0;
        for (int iept = 1; iept <= 2; iept++) {
            int id0 = iint + iept - 1;
            double x0 = XD1(id0), y0 = YD1(id0);
            double smpef = 0.0, smwtf = 0.0, smpei = 0.0, smwti = 0.0;
            int id1 = id0 - 3, id2 = id0 - 2, id3 = id0 - 1;
            for (int ipe = 1; ipe <= 4; ipe++) {
                if (ipe == 1) { id1 = id0 - 3; id2 = id0 - 2; id3 = id0 - 1; }
                else if (ipe == 2) { id1 = id0 + 1; }
                else if (ipe == 3) { id2 = id0 + 2; }
                else { id3 = id0 + 3; }
                if (id1 < 1 || id2 < 1 || id3 < 1 || id1 > nd || id2 > nd || id3 > nd) continue;
                double x1 = XD1(id1) - x0, x2 = XD1(id2) - x0, x3 = XD1(id3) - x0;
                double y1 = YD1(id1) - y0, y2 = YD1(id2) - y0, y3 = YD1(id3) - y0;
                double dlt = x1 * x2 * x3 * (x2 - x1) * (x3 - x2) * (x3 - x1);
                double pe = ((x2 * x3) * (x2 * x3) * (x3 - x2) * y1
                           + (x3 * x1) * (x3 * x1) * (x1 - x3) * y2
                           + (x1 * x2) * (x1 * x2) * (x2 - x1) * y3) / dlt;
                double sx = x1 + x2 + x3;
                double sy = y1 + y2 + y3;
                double sxx = x1 * x1 + x2 * x2 + x3 * x3;
                double sxy = x1 * y1 + x2 * y2 + x3 * y3;
                double dnm = 4.0 * sxx - sx * sx;
                double b0 = (sxx * sy - sx * sxy) / dnm;
                double b1 = (4.0 * sxy - sx * sy) / dnm;
                double dy0 = -b0;
                double dy1 = y1 - (b0 + b1 * x1);
                double dy2 = y2 - (b0 + b1 * x2);
                double dy3 = y3 - (b0 + b1 * x3);
                double vol = dy0 * dy0 + dy1 * dy1 + dy2 * dy2 + dy3 * dy3;
                double epsln = (YD1(id0) * YD1(id0) + YD1(id1) * YD1(id1)
                              + YD1(id2) * YD1(id2) + YD1(id3) * YD1(id3)) * 1.0e-12;
                if (vol > epsln && vol * sxx > 1.0e-300) {
                    double wt = 1.0 / (vol * sxx);
                    smpef += pe * wt;
                    smwtf += wt;
                } else {
                    smpei += pe;
                    smwti += 1.0;
                }
            }
            double yp = (smwti < 0.5) ? (smpef / smwtf) : (smpei / smwti);
            if (iept == 1) yp0 = yp;
            else yp1 = yp;
        }
        double dx = XD1(iint + 1) - XD1(iint);
        double dy = YD1(iint + 1) - YD1(iint);
        double a1 = yp0;
        yp1 = yp1 - yp0;
        yp0 = yp0 - dy / dx;
        C1_1(iint) = a1;
        C2_1(iint) = -(3.0 * yp0 + yp1) / dx;
        C3_1(iint) = (2.0 * yp0 + yp1) / (dx * dx);
    }

    #undef XD1
    #undef YD1
    #undef C1_1
    #undef C2_1
    #undef C3_1
}

/* Exact translation of SCALEXY (uvip3p.f:522-548) on strided source arrays */
static inline FAC2_HD void fac2_scalexy_strided(
    double an[2], double xt[8], double yt[8],
    int ii0_1b, int ii1_1b, const double *xd, const double *yd, size_t stride
) {
    double yn = 0.0, xn = 0.0;
    for (int ii = ii0_1b; ii <= ii1_1b; ii++) {
        double v = fabs(FAC2_AT(yd, ii - 1));
        if (v > yn) yn = v;
        if (ii > ii0_1b) {
            xn += fabs(FAC2_AT(xd, ii - 1) - FAC2_AT(xd, ii - 2));
        }
    }
    if (yn <= 0.0) yn = 1.0;
    xn /= (double)(ii1_1b - ii0_1b);
    double xbase = FAC2_AT(xd, ii0_1b - 1);
    for (int ii = ii0_1b; ii <= ii1_1b; ii++) {
        int k = ii - ii0_1b;
        if (ii > ii0_1b) {
            xt[k] = xbase + (FAC2_AT(xd, ii - 1) - xbase) / xn;
        } else {
            xt[k] = xbase;
        }
        yt[k] = FAC2_AT(yd, ii - 1) / yn;
    }
    an[0] = 1.0 / xn;
    an[1] = yn;
}

/* Exact translation of fac/toms/uvip3p.f for NP=3 (including SCALEXY!) on strided arrays */
static inline FAC2_HD void fac2_uvip3p_np3_strided(
    int nd, const double *xd, const double *yd, size_t s_xy,
    int ni, const double *xi, size_t s_xi, double *yi, size_t s_yi
) {
    if (nd <= 1 || ni <= 0) return;
    double xt[8] = {0.0}, yt[8] = {0.0}, an[2] = {1.0, 1.0};
    int ndt = nd;
    if (nd <= 8) {
        fac2_scalexy_strided(an, xt, yt, 1, nd, xd, yd, s_xy);
        ndt = nd;
    }
    #define XT1(k) xt[(k) - 1]
    #define YT1(k) yt[(k) - 1]

    if (nd <= 4) {
        double x0 = XT1(1), y0 = YT1(1);
        double x1 = XT1(2) - x0, y1 = YT1(2) - y0;
        if (nd == 2) {
            double a1 = y1 / x1;
            for (int ii = 0; ii < ni; ii++) {
                double xii = XT1(1) + (xi[(size_t)ii * s_xi] - XT1(1)) * an[0];
                yi[(size_t)ii * s_yi] = (y0 + a1 * (xii - x0)) * an[1];
            }
            return;
        }
        double x2 = XT1(3) - x0, y2 = YT1(3) - y0;
        if (nd == 3) {
            double xdlt = x1 * x2 * (x2 - x1);
            double a1 = (x2 * x2 * y1 - x1 * x1 * y2) / xdlt;
            double a2 = (x1 * y2 - x2 * y1) / xdlt;
            double a12 = 2.0 * a2 * x2 + a1;
            for (int ii = 0; ii < ni; ii++) {
                double xii = XT1(1) + (xi[(size_t)ii * s_xi] - XT1(1)) * an[0];
                double xx = xii - x0;
                double val;
                if (xx <= 0.0) val = y0 + a1 * xx;
                else if (xx < x2) val = y0 + xx * (a1 + xx * a2);
                else val = y0 + y2 + a12 * (xx - x2);
                yi[(size_t)ii * s_yi] = val * an[1];
            }
            return;
        }
        double x3 = XT1(4) - x0, y3 = YT1(4) - y0;
        double xdlt = x1 * x2 * x3 * (x2 - x1) * (x3 - x2) * (x3 - x1);
        double a1 = ((x2 * x3) * (x2 * x3) * (x3 - x2) * y1
                   + (x3 * x1) * (x3 * x1) * (x1 - x3) * y2
                   + (x1 * x2) * (x1 * x2) * (x2 - x1) * y3) / xdlt;
        double a2 = (x2 * x3 * (x2 * x2 - x3 * x3) * y1
                   + x3 * x1 * (x3 * x3 - x1 * x1) * y2
                   + x1 * x2 * (x1 * x1 - x2 * x2) * y3) / xdlt;
        double a3 = (x2 * x3 * (x3 - x2) * y1
                   + x3 * x1 * (x1 - x3) * y2
                   + x1 * x2 * (x2 - x1) * y3) / xdlt;
        double a13 = (3.0 * a3 * x3 + 2.0 * a2) * x3 + a1;
        for (int ii = 0; ii < ni; ii++) {
            double xii = XT1(1) + (xi[(size_t)ii * s_xi] - XT1(1)) * an[0];
            double xx = xii - x0;
            double val;
            if (xx <= 0.0) val = y0 + a1 * xx;
            else if (xx < x3) val = y0 + xx * (a1 + xx * (a2 + xx * a3));
            else val = y0 + y3 + a13 * (xx - x3);
            yi[(size_t)ii * s_yi] = val * an[1];
        }
        return;
    }

    int iintpv = -1;
    double x0 = 0.0, y0 = 0.0, a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    double xd_first = xd[0];
    double xd_last  = xd[(size_t)(nd - 1) * s_xy];

    for (int ii = 0; ii < ni; ii++) {
        double xii_raw = xi[(size_t)ii * s_xi];
        int iint;
        if (xii_raw <= xd_first) {
            iint = 0;
        } else if (xii_raw < xd_last) {
            int idmn = 1, idmx = nd;
            int idmd = (idmn + idmx) / 2;
            while (idmd > idmn) {
                if (xii_raw >= xd[(size_t)(idmd - 1) * s_xy]) idmn = idmd;
                else idmx = idmd;
                idmd = (idmn + idmx) / 2;
            }
            iint = idmd;
        } else {
            iint = nd;
        }

        int jint = iint;
        if (nd > 8) {
            int ii0;
            if (iint > 3) { ii0 = iint - 3; jint = 4; }
            else { ii0 = 1; jint = iint; }
            int ii1 = ii0 + 7;
            if (ii1 > nd) {
                jint = jint + (ii1 - nd);
                ii1 = nd;
                ii0 = nd - 7;
            }
            if (iint != iintpv) {
                fac2_scalexy_strided(an, xt, yt, ii0, ii1, xd, yd, s_xy);
            }
            ndt = 8;
        }
        double xii = XT1(1) + (xii_raw - XT1(1)) * an[0];

        if (iint <= 0) {
            if (iint != iintpv) {
                iintpv = iint;
                x0 = XT1(1); y0 = YT1(1);
                double x1 = XT1(2) - x0, y1 = YT1(2) - y0;
                double x2 = XT1(3) - x0, y2 = YT1(3) - y0;
                double x3 = XT1(4) - x0, y3 = YT1(4) - y0;
                double xdlt = x1 * x2 * x3 * (x2 - x1) * (x3 - x2) * (x3 - x1);
                a1 = ((x2 * x3) * (x2 * x3) * (x3 - x2) * y1
                    + (x3 * x1) * (x3 * x1) * (x1 - x3) * y2
                    + (x1 * x2) * (x1 * x2) * (x2 - x1) * y3) / xdlt;
            }
            yi[(size_t)ii * s_yi] = (y0 + a1 * (xii - x0)) * an[1];
        } else if (iint >= nd) {
            if (iint != iintpv) {
                iintpv = iint;
                x0 = XT1(ndt); y0 = YT1(ndt);
                double x1 = XT1(ndt - 1) - x0, y1 = YT1(ndt - 1) - y0;
                double x2 = XT1(ndt - 2) - x0, y2 = YT1(ndt - 2) - y0;
                double x3 = XT1(ndt - 3) - x0, y3 = YT1(ndt - 3) - y0;
                double xdlt = x1 * x2 * x3 * (x2 - x1) * (x3 - x2) * (x3 - x1);
                a1 = ((x2 * x3) * (x2 * x3) * (x3 - x2) * y1
                    + (x3 * x1) * (x3 * x1) * (x1 - x3) * y2
                    + (x1 * x2) * (x1 * x2) * (x2 - x1) * y3) / xdlt;
            }
            yi[(size_t)ii * s_yi] = (y0 + a1 * (xii - x0)) * an[1];
        } else {
            if (iint != iintpv) {
                iintpv = iint;
                double yp0 = 0.0, yp1 = 0.0;
                for (int iept = 1; iept <= 2; iept++) {
                    int id0 = jint + iept - 1;
                    double lx0 = XT1(id0), ly0 = YT1(id0);
                    double smpef = 0.0, smwtf = 0.0, smpei = 0.0, smwti = 0.0;
                    int id1 = id0 - 3, id2 = id0 - 2, id3 = id0 - 1;
                    for (int ipe = 1; ipe <= 4; ipe++) {
                        if (ipe == 1) { id1 = id0 - 3; id2 = id0 - 2; id3 = id0 - 1; }
                        else if (ipe == 2) { id1 = id0 + 1; }
                        else if (ipe == 3) { id2 = id0 + 2; }
                        else { id3 = id0 + 3; }
                        if (id1 < 1 || id2 < 1 || id3 < 1 || id1 > ndt || id2 > ndt || id3 > ndt) continue;
                        double x1 = XT1(id1) - lx0, x2 = XT1(id2) - lx0, x3 = XT1(id3) - lx0;
                        double y1 = YT1(id1) - ly0, y2 = YT1(id2) - ly0, y3 = YT1(id3) - ly0;
                        double xdlt = x1 * x2 * x3 * (x2 - x1) * (x3 - x2) * (x3 - x1);
                        double pe = ((x2 * x3) * (x2 * x3) * (x3 - x2) * y1
                                   + (x3 * x1) * (x3 * x1) * (x1 - x3) * y2
                                   + (x1 * x2) * (x1 * x2) * (x2 - x1) * y3) / xdlt;
                        double sx = x1 + x2 + x3;
                        double sy = y1 + y2 + y3;
                        double sxx = x1 * x1 + x2 * x2 + x3 * x3;
                        double sxy = x1 * y1 + x2 * y2 + x3 * y3;
                        double dnm = 4.0 * sxx - sx * sx;
                        double b0 = (sxx * sy - sx * sxy) / dnm;
                        double b1 = (4.0 * sxy - sx * sy) / dnm;
                        double dy0 = -b0;
                        double dy1 = y1 - (b0 + b1 * x1);
                        double dy2 = y2 - (b0 + b1 * x2);
                        double dy3 = y3 - (b0 + b1 * x3);
                        double vol = dy0 * dy0 + dy1 * dy1 + dy2 * dy2 + dy3 * dy3;
                        double epsln = (YT1(id0) * YT1(id0) + YT1(id1) * YT1(id1)
                                      + YT1(id2) * YT1(id2) + YT1(id3) * YT1(id3)) * 1.0e-12;
                        if (vol > epsln && vol * sxx > 1.0e-300) {
                            double wt = 1.0 / (vol * sxx);
                            smpef += pe * wt;
                            smwtf += wt;
                        } else {
                            smpei += pe;
                            smwti += 1.0;
                        }
                    }
                    double yp = (smwti < 0.5) ? (smpef / smwtf) : (smpei / smwti);
                    if (iept == 1) yp0 = yp;
                    else yp1 = yp;
                }
                double dx = XT1(jint + 1) - XT1(jint);
                double dy = YT1(jint + 1) - YT1(jint);
                a0 = YT1(jint);
                a1 = yp0;
                yp1 = yp1 - yp0;
                yp0 = yp0 - dy / dx;
                a2 = -(3.0 * yp0 + yp1) / dx;
                a3 = (2.0 * yp0 + yp1) / (dx * dx);
            }
            double xx = xii - XT1(jint);
            yi[(size_t)ii * s_yi] = (a0 + xx * (a1 + xx * (a2 + xx * a3))) * an[1];
        }
    }
    #undef XT1
    #undef YT1
}

static inline FAC2_HD double fac2_dr_rho(const Fac2PotView *pot, int i, double x) {
    double r = x - pot->rho[i];
    return pot->dr_drho[i] + r * (pot->a1dr[i] + r * (pot->a2dr[i] + r * pot->a3dr[i]));
}

/* ============================================================================
 * 3. Phase-Amplitude Oscillatory & Radial Integrator (radial.c:10744-12382)
 * ============================================================================ */

static inline FAC2_HD void fac2_add_even_points(
    double *r, const double *r1, size_t stride, int i0, int i1, int t
) {
    if (t < 0) {
        for (int i = i0; i < i1; i++) FAC2_AT(r, i) += FAC2_AT(r1, i);
    } else {
        FAC2_AT(r, i1 - 1) += FAC2_AT(r1, i1 - 1);
    }
}

/* Exact translation of fac/faclib/radial.c:12080-12209 with private scratch (race-free!) */
static inline FAC2_HD void fac2_integrate_sincos2(
    const Fac2PotView *pot, const Fac2IntScratch *sc,
    int j, double *x, double scx, double *y, double scy,
    double *phase, double *dphase, int i0, double *r, int t
) {
    (void)dphase;
    size_t stride = sc->stride;
    if (t > 0) t = -t;
    double *w  = sc->w;
    double *ri = sc->z;
    double *wi = sc->u;
    double *xi = sc->xi;
    double *yi = sc->yi;
    double *zi = sc->wi;
    double *vi = sc->vi;
    double *ui = sc->ui;
    int32_t *ix = sc->ix;
    int32_t *iy = sc->iy;

    for (int i = 0; i < j; i++) FAC2_AT(w, i) = pot->rho[i0 + i * 2];

    int mm = pot->maxrp - 1;
    if (FAC2_ISODD(mm)) mm--;
    double dp = FAC2_PI * pot->intscp3;
    int ip = 0;
    FAC2_AT(iy, 0) = 0;

    while (ip < j - 1) {
        int n = 1;
        int i;
        for (i = ip + 1; i < j; i++) {
            double d = fabs(FAC2_AT(phase, i) - FAC2_AT(phase, i - 1));
            int m = (int)(1.0 + d / dp);
            if (FAC2_ISODD(m)) m++;
            n += m;
            if (n > pot->maxrp) break;
        }
        int iq = i - 1;
        if (iq == ip) iq = ip + 1;

        FAC2_AT(ri, 0) = pot->rho[i0 + 2 * ip];
        FAC2_AT(ix, 0) = ip;
        int k = 1;
        for (i = ip + 1; i <= iq; i++) {
            double d = fabs(FAC2_AT(phase, i) - FAC2_AT(phase, i - 1));
            int m = (int)(1.0 + d / dp);
            if (FAC2_ISODD(m)) m++;
            if (m > mm) m = mm;
            int p = i0 + 2 * i;
            double dr = (pot->rho[p] - pot->rho[p - 2]) / (double)m;
            for (int s = 0; s < m; s++, k++) {
                FAC2_AT(ri, k) = FAC2_AT(ri, k - 1) + dr;
                FAC2_AT(ix, k) = i - 1;
            }
            FAC2_AT(iy, i) = FAC2_AT(iy, i - 1) + m;
        }
        n = k;
        int ip1 = ip - 3; if (ip1 < 0) ip1 = 0;
        int iq1 = iq + 3; if (iq1 >= j) iq1 = j - 1;
        int nj = iq1 - ip1 + 1;
        size_t o_ip1 = (size_t)ip1 * stride;
        size_t o_jip1 = (size_t)(j + ip1) * stride;
        fac2_uvip3c_np3_strided(nj, w + o_ip1, phase + o_ip1, wi + o_ip1, wi + o_jip1, w + o_jip1, stride);
        if (x) {
            fac2_uvip3c_np3_strided(nj, w + o_ip1, x + o_ip1, xi + o_ip1, xi + o_jip1, vi + o_ip1, stride);
        }
        if (y) {
            fac2_uvip3c_np3_strided(nj, w + o_ip1, y + o_ip1, yi + o_ip1, yi + o_jip1, vi + o_jip1, stride);
        }

        for (i = 0; i < n; i++) {
            double zv = 0.0;
            int kk = FAC2_AT(ix, i);
            double d = FAC2_AT(ri, i) - FAC2_AT(w, kk);
            double a = FAC2_AT(phase, kk) + d * (FAC2_AT(wi, kk) + d * (FAC2_AT(wi, j + kk) + d * FAC2_AT(w, j + kk)));
            if (x) {
                double xa = FAC2_AT(x, kk) + d * (FAC2_AT(xi, kk) + d * (FAC2_AT(xi, j + kk) + d * FAC2_AT(vi, kk)));
                zv += xa * sin(a) * scx;
            }
            if (y) {
                double ya = FAC2_AT(y, kk) + d * (FAC2_AT(yi, kk) + d * (FAC2_AT(yi, j + kk) + d * FAC2_AT(vi, j + kk)));
                zv += ya * cos(a) * scy;
            }
            int p = i0 + 2 * kk;
            double dr = (d < 1.0) ? fac2_dr_rho(pot, p, FAC2_AT(ri, i))
                                  : fac2_dr_rho(pot, p + 1, FAC2_AT(ri, i));
            FAC2_AT(zi, i) = zv * dr;
        }

        k = i0 + 2 * ip;
        for (i = ip + 1; i <= iq; i++, k += 2) {
            int j0 = FAC2_AT(iy, i - 1) - FAC2_AT(iy, ip);
            int j1 = FAC2_AT(iy, i) - FAC2_AT(iy, ip);
            FAC2_AT(ui, j0) = 0.0;
            fac2_newton_cotes_strided(ui, zi, stride, j0, j1, t, 0);
            int m = FAC2_AT(iy, i) - FAC2_AT(iy, i - 1);
            double d = (FAC2_AT(w, i) - FAC2_AT(w, i - 1)) / (double)m;
            FAC2_AT(r, k + 1) = FAC2_AT(r, k) + FAC2_AT(ui, j0 + m / 2) * d;
            FAC2_AT(r, k + 2) = FAC2_AT(r, k) + FAC2_AT(ui, j0 + m) * d;
        }
        ip = iq;
    }
}

/* Exact translation of fac/faclib/radial.c:12211-12382 */
static inline FAC2_HD void fac2_integrate_sincos1(
    const Fac2PotView *pot, const Fac2IntScratch *sc,
    int j, double *x, double scx, double *y, double scy,
    double *phase, double *dphase, int i0, double *r, int t
) {
    size_t stride = sc->stride;
    double *w = sc->w;
    double *z = sc->z;
    double *u = sc->u;

    if (FAC2_AT(phase, j - 1) < 0.0) {
        for (int i = 0; i < j; i++) {
            FAC2_AT(phase, i) = -FAC2_AT(phase, i);
            FAC2_AT(dphase, i) = -FAC2_AT(dphase, i);
            if (x) FAC2_AT(x, i) = -FAC2_AT(x, i);
        }
    }

    int nh = 0, i, k;
    for (i = 1, k = i0 + 2; i < j; i++, k += 2) {
        double h = FAC2_AT(phase, i) - FAC2_AT(phase, i - 1);
        double zv = 0.0;
        if (x) zv += FAC2_AT(x, i) * sin(FAC2_AT(phase, i)) * scx;
        if (y) zv += FAC2_AT(y, i) * cos(FAC2_AT(phase, i)) * scy;
        FAC2_AT(z, k) = zv * pot->dr_drho[k];
        if (i < 5) { if (h > 0.2) nh++; else nh = 0; }
        else { if (h > 0.1) nh++; else nh = 0; }
        if (nh > 2) break;
    }
    if (i > 1) {
        double zv = 0.0;
        if (x) zv += FAC2_AT(x, 0) * sin(FAC2_AT(phase, 0)) * scx;
        if (y) zv += FAC2_AT(y, 0) * cos(FAC2_AT(phase, 0)) * scy;
        FAC2_AT(z, i0) = zv * pot->dr_drho[i0];
        int i1 = (i == j) ? i : (i + 1);
        double *u1 = u + (size_t)i1 * stride;
        double *w1 = w + (size_t)i1 * stride;
        int m, n;
        for (m = 0, n = i0; m < i; m++, n += 2) {
            FAC2_AT(u, m) = pot->rad[n];
            FAC2_AT(w, m) = pot->rad[n + 1];
            FAC2_AT(z, n + 1) = 0.0;
        }
        if (i1 > i) FAC2_AT(u, i) = pot->rad[n];
        fac2_uvip3p_np3_strided(i1, u, phase, stride, i, w, stride, w1, stride);
        if (x) {
            fac2_uvip3p_np3_strided(i1, u, x, stride, i, w, stride, u1, stride);
            for (m = 0, n = i0 + 1; m < i; m++, n += 2) {
                FAC2_AT(z, n) += FAC2_AT(u1, m) * sin(FAC2_AT(w1, m)) * scx;
            }
        }
        if (y) {
            fac2_uvip3p_np3_strided(i1, u, y, stride, i, w, stride, u1, stride);
            for (m = 0, n = i0 + 1; m < i; m++, n += 2) {
                FAC2_AT(z, n) += FAC2_AT(u1, m) * cos(FAC2_AT(w1, m)) * scy;
            }
        }
        for (m = 0, n = i0 + 1; m < i; m++, n += 2) {
            FAC2_AT(z, n) *= pot->dr_drho[n];
        }
        fac2_newton_cotes_strided(r, z, stride, i0, k - 2, t, 0);
    }

    int q = i - 1;
    int m = j - q;
    if (m < 2) return;

    int i1 = q;
    for (int n = 1; n <= 5; n++) {
        i1 = q - n;
        if (i1 < 0 || FAC2_AT(phase, i1) >= FAC2_AT(phase, i1 + 1)) {
            i1++;
            break;
        }
    }
    if (t < 0) {
        for (int n = i1, s = i0; n < j; n++, s += 2) {
            FAC2_AT(u, n) = pot->rad[s];
            FAC2_AT(z, n) = pot->rad[s + 1];
        }
        fac2_uvip3p_np3_strided(
            j - i1, u + (size_t)i1 * stride, phase + (size_t)i1 * stride, stride,
            m, z + (size_t)q * stride, stride, w + (size_t)q * stride, stride
        );
    }
    size_t o_i1 = (size_t)i1 * stride;
    size_t o_ji1 = (size_t)(j + i1) * stride;
    if (x) {
        for (int n = i1; n < j; n++) FAC2_AT(x, n) /= FAC2_AT(dphase, n);
        fac2_uvip3c_np3_strided(j - i1, phase + o_i1, x + o_i1, z + o_i1, z + o_ji1, x + o_ji1, stride);
    }
    if (y) {
        for (int n = i1; n < j; n++) FAC2_AT(y, n) /= FAC2_AT(dphase, n);
        fac2_uvip3c_np3_strided(j - i1, phase + o_i1, y + o_i1, u + o_i1, u + o_ji1, y + o_ji1, stride);
    }
    double si0 = sin(FAC2_AT(phase, i - 1));
    double cs0 = cos(FAC2_AT(phase, i - 1));
    double his0 = 0.0, his1 = 0.0, his2 = 0.0, his3 = 0.0;
    double hic0 = 0.0, hic1 = 0.0, hic2 = 0.0, hic3 = 0.0;
    for (; i < j; i++, k += 2) {
        if (t < 0) {
            double dr = FAC2_AT(w, i - 1) - FAC2_AT(phase, i - 1);
            double si1 = sin(FAC2_AT(w, i - 1));
            double cs1 = cos(FAC2_AT(w, i - 1));
            his0 = -(cs1 - cs0);
            hic0 = si1 - si0;
            double p = dr;
            his1 = -p * cs1 + hic0;
            hic1 = p * si1 - his0;
            p *= dr;
            his2 = -p * cs1 + 2.0 * hic1;
            hic2 = p * si1 - 2.0 * his1;
            p *= dr;
            his3 = -p * cs1 + 3.0 * hic2;
            hic3 = p * si1 - 3.0 * his2;
            FAC2_AT(r, k - 1) = FAC2_AT(r, k - 2);
        }
        double d = FAC2_AT(phase, i) - FAC2_AT(phase, i - 1);
        double si1 = sin(FAC2_AT(phase, i));
        double cs1 = cos(FAC2_AT(phase, i));
        double is0 = -(cs1 - cs0);
        double ic0 = si1 - si0;
        double p = d;
        double is1 = -p * cs1 + ic0;
        double ic1 = p * si1 - is0;
        p *= d;
        double is2 = -p * cs1 + 2.0 * ic1;
        double ic2 = p * si1 - 2.0 * is1;
        p *= d;
        double is3 = -p * cs1 + 3.0 * ic2;
        double ic3 = p * si1 - 3.0 * is2;
        FAC2_AT(r, k) = FAC2_AT(r, k - 2);
        if (x) {
            double a0 = FAC2_AT(x, i - 1), a1 = FAC2_AT(z, i - 1);
            double a2 = FAC2_AT(z, j + i - 1), a3 = FAC2_AT(x, j + i - 1);
            FAC2_AT(r, k) += (a0 * is0 + a1 * is1 + a2 * is2 + a3 * is3) * scx;
            if (t < 0) FAC2_AT(r, k - 1) += (a0 * his0 + a1 * his1 + a2 * his2 + a3 * his3) * scx;
        }
        if (y) {
            double a0 = FAC2_AT(y, i - 1), a1 = FAC2_AT(u, i - 1);
            double a2 = FAC2_AT(u, j + i - 1), a3 = FAC2_AT(y, j + i - 1);
            FAC2_AT(r, k) += (a0 * ic0 + a1 * ic1 + a2 * ic2 + a3 * ic3) * scy;
            if (t < 0) FAC2_AT(r, k - 1) += (a0 * hic0 + a1 * hic1 + a2 * hic2 + a3 * hic3) * scy;
        }
        si0 = si1;
        cs0 = cs1;
    }
}

/* Exact translation of fac/faclib/radial.c:11820-12078 */
static inline FAC2_HD void fac2_integrate_sincos(
    const Fac2PotView *pot, const Fac2IntScratch *sc,
    int j, double *x, double *y, double *phase, double *dphase,
    int i0, double *r, int t
) {
    if (j <= 1) return;
    size_t stride = sc->stride;
    double scx = 0.0, scy = 0.0;
    if (x) {
        for (int i = 0; i < j; i++) {
            double v = fabs(FAC2_AT(x, i));
            if (v > scx) scx = v;
        }
        if (scx != 0.0) {
            for (int i = 0; i < j; i++) FAC2_AT(x, i) /= scx;
        }
    }
    if (y) {
        for (int i = 0; i < j; i++) {
            double v = fabs(FAC2_AT(y, i));
            if (v > scy) scy = v;
        }
        if (scy != 0.0) {
            for (int i = 0; i < j; i++) FAC2_AT(y, i) /= scy;
        }
    }

    if (pot->intscm == 1) {
        fac2_integrate_sincos1(pot, sc, j, x, scx, y, scy, phase, dphase, i0, r, t);
        return;
    }
    if (pot->intscm > 1) {
        fac2_integrate_sincos2(pot, sc, j, x, scx, y, scy, phase, dphase, i0, r, t);
        return;
    }

    double *w  = sc->w;
    double *z  = sc->z;
    double *u  = sc->u;
    double *xi = sc->xi;
    double *yi = sc->yi;
    double *wi = sc->wi;

    double mdp0 = FAC2_PI * pot->intscp1;
    double mdp1 = FAC2_PI * pot->intscp2;
    double d0 = fabs(FAC2_AT(phase, 1) - FAC2_AT(phase, 0));
    int q = (d0 <= mdp0) ? 0 : ((d0 <= mdp1) ? 1 : 2);
    int qn = q;
    int m = 0;

    while (m < j - 1) {
        int s = m;
        int i;
        if (q == 0) {
            for (i = m + 1; i < j; i++) {
                double d = fabs(FAC2_AT(phase, i) - FAC2_AT(phase, i - 1));
                if (d > mdp0) { qn = (d > mdp1) ? 2 : 1; break; }
            }
        } else if (q == 1) {
            for (i = m + 1; i < j; i++) {
                double d = fabs(FAC2_AT(phase, i) - FAC2_AT(phase, i - 1));
                if (d <= mdp0) { qn = 0; break; }
                else if (d > mdp1) { qn = 2; break; }
            }
        } else {
            for (i = m + 1; i < j; i++) {
                double d = fabs(FAC2_AT(phase, i) - FAC2_AT(phase, i - 1));
                if (d <= mdp1) { qn = (d <= mdp0) ? 0 : 1; break; }
            }
        }
        m = i - 1;
        if (m >= j - 3) m = j - 1;

        if (q == 0) {
            if (m > s) {
                for (i = s; i <= m; i++) {
                    int k = i0 + 2 * i;
                    double zv = 0.0;
                    if (x) zv += FAC2_AT(x, i) * sin(FAC2_AT(phase, i)) * scx;
                    if (y) zv += FAC2_AT(y, i) * cos(FAC2_AT(phase, i)) * scy;
                    FAC2_AT(z, k) = zv * pot->dr_drho[k];
                    FAC2_AT(u, i) = pot->rho[k];
                }
                int n = m - s + 1;
                int i1 = n;
                if (m < j - 1) {
                    i1 = n + 1;
                    /* Fix upstream radial.c:11924 typo (u[n]=rad[...] corrupted u[s..m] when s<=n<=m) */
                    FAC2_AT(u, m + 1) = pot->rho[i0 + 2 * (m + 1)];
                }
                size_t o_s = (size_t)s * stride;
                size_t o_js = (size_t)(j + s) * stride;
                fac2_uvip3c_np3_strided(i1, u + o_s, phase + o_s, wi + o_s, wi + o_js, u + o_js, stride);
                if (x) fac2_uvip3c_np3_strided(i1, u + o_s, x + o_s, xi + o_s, xi + o_js, w + o_s, stride);
                if (y) fac2_uvip3c_np3_strided(i1, u + o_s, y + o_s, yi + o_s, yi + o_js, w + o_js, stride);
                for (i = s; i < m; i++) {
                    int k = i0 + 2 * i + 1;
                    double a0 = FAC2_AT(phase, i) + FAC2_AT(wi, i) + FAC2_AT(wi, i + j) + FAC2_AT(u, i + j);
                    double zv = 0.0;
                    if (x) zv += (FAC2_AT(x, i) + FAC2_AT(xi, i) + FAC2_AT(xi, i + j) + FAC2_AT(w, i)) * sin(a0) * scx;
                    if (y) zv += (FAC2_AT(y, i) + FAC2_AT(yi, i) + FAC2_AT(yi, i + j) + FAC2_AT(w, i + j)) * cos(a0) * scy;
                    FAC2_AT(z, k) = zv * pot->dr_drho[k];
                }
                fac2_newton_cotes_strided(r, z, stride, i0 + 2 * s, i0 + 2 * m, t, 0);
            }
        } else if (q == 1) {
            int m1 = m + 1; if (m1 >= j) m1 = j - 1;
            int s1 = s - 1; if (s1 < 0) s1 = 0;
            double *x1 = x ? (x + (size_t)s1 * stride) : NULL;
            double *y1 = y ? (y + (size_t)s1 * stride) : NULL;
            int k = i0 + 2 * s1;
            double a0 = 0.0, a1 = 0.0, a2 = 0.0;
            if (s1 < s) {
                a0 = FAC2_AT(r, k);
                a1 = FAC2_AT(r, k + 1);
                a2 = FAC2_AT(r, k + 2);
                FAC2_AT(r, k) = 0.0;
            }
            int i1 = m1 - s1 + 1;
            fac2_integrate_sincos2(
                pot, sc, i1, x1, scx, y1, scy,
                phase + (size_t)s1 * stride, dphase + (size_t)s1 * stride, k, r, t
            );
            if (s1 < s) {
                FAC2_AT(r, k) = a0;
                FAC2_AT(r, k + 1) = a1;
                a2 -= FAC2_AT(r, k + 2);
                for (i = s; i <= m; i++) {
                    FAC2_AT(r, i0 + 2 * i) += a2;
                    FAC2_AT(r, i0 + 2 * i + 1) += a2;
                }
            }
        } else if (m > s) {
            int i1 = s;
            for (int n = 1; n <= 5; n++) {
                i1 = s - n;
                if (i1 < 0 || FAC2_AT(dphase, i1) * FAC2_AT(dphase, s) <= 0.0) {
                    i1++;
                    break;
                }
            }
            if (t < 0) {
                for (i = i1; i <= m; i++) {
                    int k = i0 + 2 * i;
                    FAC2_AT(u, i) = pot->rad[k];
                    FAC2_AT(z, i) = pot->rad[k + 1];
                }
                fac2_uvip3p_np3_strided(
                    m + 1 - i1, u + (size_t)i1 * stride, phase + (size_t)i1 * stride, stride,
                    m + 1 - s, z + (size_t)s * stride, stride, w + (size_t)s * stride, stride
                );
            }
            size_t o_i1 = (size_t)i1 * stride;
            size_t o_ji1 = (size_t)(j + i1) * stride;
            if (x) {
                for (i = i1; i <= m; i++) FAC2_AT(x, i) /= FAC2_AT(dphase, i);
                fac2_uvip3c_np3_strided(m + 1 - i1, phase + o_i1, x + o_i1, z + o_i1, z + o_ji1, x + o_ji1, stride);
            }
            if (y) {
                for (i = i1; i <= m; i++) FAC2_AT(y, i) /= FAC2_AT(dphase, i);
                fac2_uvip3c_np3_strided(m + 1 - i1, phase + o_i1, y + o_i1, u + o_i1, u + o_ji1, y + o_ji1, stride);
            }
            double si0 = sin(FAC2_AT(phase, s));
            double cs0 = cos(FAC2_AT(phase, s));
            double his0 = 0.0, his1 = 0.0, his2 = 0.0, his3 = 0.0;
            double hic0 = 0.0, hic1 = 0.0, hic2 = 0.0, hic3 = 0.0;
            for (i = s + 1; i <= m; i++) {
                int k = i0 + 2 * i;
                if (t < 0) {
                    double dr = FAC2_AT(w, i - 1) - FAC2_AT(phase, i - 1);
                    double si1 = sin(FAC2_AT(w, i - 1));
                    double cs1 = cos(FAC2_AT(w, i - 1));
                    his0 = -(cs1 - cs0);
                    hic0 = si1 - si0;
                    double p = dr;
                    his1 = -p * cs1 + hic0;
                    hic1 = p * si1 - his0;
                    p *= dr;
                    his2 = -p * cs1 + 2.0 * hic1;
                    hic2 = p * si1 - 2.0 * his1;
                    p *= dr;
                    his3 = -p * cs1 + 3.0 * hic2;
                    hic3 = p * si1 - 3.0 * his2;
                    FAC2_AT(r, k - 1) = FAC2_AT(r, k - 2);
                }
                double d = FAC2_AT(phase, i) - FAC2_AT(phase, i - 1);
                double si1 = sin(FAC2_AT(phase, i));
                double cs1 = cos(FAC2_AT(phase, i));
                double is0 = -(cs1 - cs0);
                double ic0 = si1 - si0;
                double p = d;
                double is1 = -p * cs1 + ic0;
                double ic1 = p * si1 - is0;
                p *= d;
                double is2 = -p * cs1 + 2.0 * ic1;
                double ic2 = p * si1 - 2.0 * is1;
                p *= d;
                double is3 = -p * cs1 + 3.0 * ic2;
                double ic3 = p * si1 - 3.0 * is2;
                FAC2_AT(r, k) = FAC2_AT(r, k - 2);
                if (x) {
                    double a0 = FAC2_AT(x, i - 1), a1 = FAC2_AT(z, i - 1);
                    double a2 = FAC2_AT(z, j + i - 1), a3 = FAC2_AT(x, j + i - 1);
                    FAC2_AT(r, k) += (a0 * is0 + a1 * is1 + a2 * is2 + a3 * is3) * scx;
                    if (t < 0) FAC2_AT(r, k - 1) += (a0 * his0 + a1 * his1 + a2 * his2 + a3 * his3) * scx;
                }
                if (y) {
                    double a0 = FAC2_AT(y, i - 1), a1 = FAC2_AT(u, i - 1);
                    double a2 = FAC2_AT(u, j + i - 1), a3 = FAC2_AT(y, j + i - 1);
                    FAC2_AT(r, k) += (a0 * ic0 + a1 * ic1 + a2 * ic2 + a3 * ic3) * scy;
                    if (t < 0) FAC2_AT(r, k - 1) += (a0 * hic0 + a1 * hic1 + a2 * hic2 + a3 * hic3) * scy;
                }
                si0 = si1;
                cs0 = cs1;
            }
        }
        q = qn;
    }
}

/* Exact translation of fac/faclib/radial.c:11045-11818 for type in {1, 2} */
static inline FAC2_HD void fac2_integrate_subregion(
    const Fac2PotView *pot, const Fac2IntScratch *sc,
    int i0, int i1, const double *f, size_t f_stride,
    const Fac2OrbView *orb1, const Fac2OrbView *orb2,
    int t, double *r, int m
) {
    if (i1 <= i0) return;
    size_t stride = sc->stride;
    int type = fac2_iabs(t);
    double *x = sc->x, *y = sc->y;
    double *x1 = sc->x1, *x2 = sc->x2, *y1 = sc->y1, *y2 = sc->y2;
    double *r1 = sc->r1;
    double *phase = sc->phase, *dphase = sc->dphase, *dphasep = sc->dphasep;
    int i2 = i1;
    double a2 = 0.5 * FAC2_ALPHA2;

    if (m == -1 || m == 0) {
        const double *large1 = orb1->large, *large2 = orb2->large;
        const double *small1 = orb1->small, *small2 = orb2->small;
        int i;
        if (type == 1) {
            for (i = i0; i <= i1; i++) {
                double v = large1[i] * large2[i] + small1[i] * small2[i];
                FAC2_AT(x, i) = v * f[(size_t)i * f_stride] * pot->dr_drho[i];
            }
            if (i1 == orb1->ilast && orb1->n == 0 && i < pot->maxrp) {
                if (i <= orb2->ilast) {
                    int ip = i + 1;
                    double a = sin(large1[ip]), b = cos(large1[ip]);
                    double v = large1[i] * a * large2[i] + (small1[i] * b + small1[ip] * a) * small2[i];
                    FAC2_AT(x, i) = v * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                } else if (orb2->n == 0) {
                    int ip = i + 1;
                    double a = sin(large1[ip]), b = cos(large1[ip]);
                    double e1 = sin(large2[ip]), e2 = cos(large2[ip]);
                    double v = large1[i] * a * large2[i] * e1
                             + (small1[i] * b + small1[ip] * a) * (small2[i] * e2 + small2[ip] * e1);
                    FAC2_AT(x, i) = v * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                }
            } else if (i1 == orb2->ilast && orb2->n == 0 && i < pot->maxrp) {
                if (i <= orb1->ilast) {
                    int ip = i + 1;
                    double a = sin(large2[ip]), b = cos(large2[ip]);
                    double v = large2[i] * a * large1[i] + (small2[i] * b + small2[ip] * a) * small1[i];
                    FAC2_AT(x, i) = v * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                } else if (orb1->n == 0) {
                    int ip = i + 1;
                    double a = sin(large2[ip]), b = cos(large2[ip]);
                    double e1 = sin(large1[ip]), e2 = cos(large1[ip]);
                    double v = large2[i] * a * large1[i] * e1
                             + (small2[i] * b + small2[ip] * a) * (small1[i] * e2 + small1[ip] * e1);
                    FAC2_AT(x, i) = v * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                }
            }
        } else if (type == 2) {
            for (i = i0; i <= i1; i++) {
                FAC2_AT(x, i) = large1[i] * large2[i] * f[(size_t)i * f_stride] * pot->dr_drho[i];
            }
            if (i1 == orb1->ilast && orb1->n == 0 && i < pot->maxrp) {
                if (i <= orb2->ilast) {
                    int ip = i + 1;
                    double a = sin(large1[ip]);
                    FAC2_AT(x, i) = large1[i] * a * large2[i] * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                } else if (orb2->n == 0) {
                    int ip = i + 1;
                    double a = sin(large1[ip]), e1 = sin(large2[ip]);
                    FAC2_AT(x, i) = large1[i] * a * large2[i] * e1 * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                }
            } else if (i1 == orb2->ilast && orb2->n == 0 && i < pot->maxrp) {
                if (i <= orb1->ilast) {
                    int ip = i + 1;
                    double a = sin(large2[ip]);
                    FAC2_AT(x, i) = large2[i] * a * large1[i] * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                } else if (orb1->n == 0) {
                    int ip = i + 1;
                    double a = sin(large2[ip]), e1 = sin(large1[ip]);
                    FAC2_AT(x, i) = large2[i] * a * large1[i] * e1 * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                }
            }
        } else if (type == 4) {
            for (i = i0; i <= i1; i++) {
                double v = large1[i] * small2[i] + small1[i] * large2[i];
                FAC2_AT(x, i) = v * f[(size_t)i * f_stride] * pot->dr_drho[i];
            }
            if (i1 == orb1->ilast && orb1->n == 0 && i < pot->maxrp) {
                if (i <= orb2->ilast) {
                    int ip = i + 1;
                    double a = sin(large1[ip]), b = cos(large1[ip]);
                    double v = large1[i] * a * small2[i] + (small1[i] * b + small1[ip] * a) * large2[i];
                    FAC2_AT(x, i) = v * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                } else if (orb2->n == 0) {
                    int ip = i + 1;
                    double a = sin(large1[ip]), b = cos(large1[ip]);
                    double e1 = sin(large2[ip]), e2 = cos(large2[ip]);
                    double v = large1[i] * a * (small2[i] * e2 + small2[ip] * e1)
                             + (small1[i] * b + small1[ip] * a) * large2[i] * e1;
                    FAC2_AT(x, i) = v * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                }
            } else if (i1 == orb2->ilast && orb2->n == 0 && i < pot->maxrp) {
                if (i <= orb1->ilast) {
                    int ip = i + 1;
                    double a = sin(large2[ip]), b = cos(large2[ip]);
                    double v = (small2[i] * b + small2[ip] * a) * large1[i] + large2[i] * a * small1[i];
                    FAC2_AT(x, i) = v * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                } else if (orb1->n == 0) {
                    int ip = i + 1;
                    double a = sin(large2[ip]), b = cos(large2[ip]);
                    double e1 = sin(large1[ip]), e2 = cos(large1[ip]);
                    double v = (small2[i] * b + small2[ip] * a) * large1[i] * e1
                             + large2[i] * a * (small1[i] * e2 + small1[ip] * e1);
                    FAC2_AT(x, i) = v * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                }
            }
        } else if (type == 5) {
            for (i = i0; i <= i1; i++) {
                double v = large1[i] * small2[i] - small1[i] * large2[i];
                FAC2_AT(x, i) = v * f[(size_t)i * f_stride] * pot->dr_drho[i];
            }
            if (i1 == orb1->ilast && orb1->n == 0 && i < pot->maxrp) {
                if (i <= orb2->ilast) {
                    int ip = i + 1;
                    double a = sin(large1[ip]), b = cos(large1[ip]);
                    double v = large1[i] * a * small2[i] - (small1[i] * b + small1[ip] * a) * large2[i];
                    FAC2_AT(x, i) = v * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                } else if (orb2->n == 0) {
                    int ip = i + 1;
                    double a = sin(large1[ip]), b = cos(large1[ip]);
                    double e1 = sin(large2[ip]), e2 = cos(large2[ip]);
                    double v = large1[i] * a * (small2[i] * e2 + small2[ip] * e1)
                             - (small1[i] * b + small1[ip] * a) * large2[i] * e1;
                    FAC2_AT(x, i) = v * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                }
            } else if (i1 == orb2->ilast && orb2->n == 0 && i < pot->maxrp) {
                if (i <= orb1->ilast) {
                    int ip = i + 1;
                    double a = sin(large2[ip]), b = cos(large2[ip]);
                    double v = (small2[i] * b + small2[ip] * a) * large1[i] - large2[i] * a * small1[i];
                    FAC2_AT(x, i) = v * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                } else if (orb1->n == 0) {
                    int ip = i + 1;
                    double a = sin(large2[ip]), b = cos(large2[ip]);
                    double e1 = sin(large1[ip]), e2 = cos(large1[ip]);
                    double v = (small2[i] * b + small2[ip] * a) * large1[i] * e1
                             - large2[i] * a * (small1[i] * e2 + small1[ip] * e1);
                    FAC2_AT(x, i) = v * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                }
            }
        } else if (type == 6) {
            for (i = i0; i <= i1; i++) {
                FAC2_AT(x, i) = large1[i] * small2[i] * f[(size_t)i * f_stride] * pot->dr_drho[i];
            }
            if (i1 == orb1->ilast && orb1->n == 0 && i < pot->maxrp) {
                if (i <= orb2->ilast) {
                    int ip = i + 1;
                    double a = sin(large1[ip]);
                    FAC2_AT(x, i) = large1[i] * a * small2[i] * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                } else if (orb2->n == 0) {
                    int ip = i + 1;
                    double a = sin(large1[ip]);
                    double e1 = sin(large2[ip]), e2 = cos(large2[ip]);
                    FAC2_AT(x, i) = large1[i] * a * (small2[i] * e2 + small2[ip] * e1) * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                }
            } else if (i1 == orb2->ilast && orb2->n == 0 && i < pot->maxrp) {
                if (i <= orb1->ilast) {
                    int ip = i + 1;
                    double a = sin(large2[ip]), b = cos(large2[ip]);
                    FAC2_AT(x, i) = (small2[i] * b + small2[ip] * a) * large1[i] * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                } else if (orb1->n == 0) {
                    int ip = i + 1;
                    double a = sin(large2[ip]), b = cos(large2[ip]);
                    double e1 = sin(large1[ip]);
                    FAC2_AT(x, i) = (small2[i] * b + small2[ip] * a) * large1[i] * e1 * f[(size_t)i * f_stride] * pot->dr_drho[i];
                    i2 = i;
                }
            }
        }
        fac2_newton_cotes_strided(r, x, stride, i0, i2, t, m);
    } else if (m == 1 || m == 2) {
        const Fac2OrbView *o1 = (m == 2) ? orb2 : orb1;
        const Fac2OrbView *o2 = (m == 2) ? orb1 : orb2;
        const double *large1 = o1->large, *large2 = o2->large;
        const double *small1 = o1->small, *small2 = o2->small;
        const double *vt2 = (o2->kv >= 0) ? (pot->VT + (size_t)o2->kv * pot->maxrp) : NULL;
        double e2 = o2->energy;
        int j = 0, i;
        if (type == 1) {
            for (i = i0; i <= i1; i += 2) {
                int ip = i + 1;
                double fi = f[(size_t)i * f_stride];
                FAC2_AT(x, j) = (large1[i] * large2[i] + small1[i] * small2[ip]) * fi;
                FAC2_AT(y, j) = (small1[i] * small2[i]) * fi;
                FAC2_AT(phase, j) = large2[ip];
                FAC2_AT(dphase, j) = (1.0 + a2 * (e2 - (vt2 ? vt2[i] : 0.0))) / (large2[i] * large2[i]);
                j++;
            }
            if (i < pot->maxrp && i > o1->ilast && o1->n == 0) {
                int ip = i + 1;
                double fi = f[(size_t)i * f_stride];
                double sa = sin(large1[ip]), cb = cos(large1[ip]);
                double b = small1[i] * cb + small1[ip] * sa;
                double a = large1[i] * sa;
                FAC2_AT(x, j) = (a * large2[i] + b * small2[ip]) * fi;
                FAC2_AT(y, j) = (b * small2[i]) * fi;
                FAC2_AT(phase, j) = large2[ip];
                FAC2_AT(dphase, j) = (1.0 + a2 * (e2 - (vt2 ? vt2[i] : 0.0))) / (large2[i] * large2[i]);
                j++;
                i2 = i;
            }
            fac2_integrate_sincos(pot, sc, j, x, y, phase, dphase, i0, r, t);
            if (FAC2_ISODD(i2)) FAC2_AT(r, i2) = FAC2_AT(r, i2 - 1);
        } else if (type == 2) {
            for (i = i0; i <= i1; i += 2) {
                int ip = i + 1;
                double fi = f[(size_t)i * f_stride];
                FAC2_AT(x, j) = large1[i] * large2[i] * fi;
                FAC2_AT(phase, j) = large2[ip];
                FAC2_AT(dphase, j) = (1.0 + a2 * (e2 - (vt2 ? vt2[i] : 0.0))) / (large2[i] * large2[i]);
                j++;
            }
            if (i < pot->maxrp && i > o1->ilast && o1->n == 0) {
                int ip = i + 1;
                double fi = f[(size_t)i * f_stride];
                double a = large1[i] * sin(large1[ip]);
                FAC2_AT(x, j) = a * large2[i] * fi;
                FAC2_AT(phase, j) = large2[ip];
                FAC2_AT(dphase, j) = (1.0 + a2 * (e2 - (vt2 ? vt2[i] : 0.0))) / (large2[i] * large2[i]);
                j++;
                i2 = i;
            }
            fac2_integrate_sincos(pot, sc, j, x, NULL, phase, dphase, i0, r, t);
            if (FAC2_ISODD(i2)) FAC2_AT(r, i2) = FAC2_AT(r, i2 - 1);
        } else if (type == 4) {
            /* m == 1 or 2, type == 4 (radial.c:11532-11563) */
            for (i = i0; i <= i1; i += 2) {
                int ip = i + 1;
                double fi = f[(size_t)i * f_stride];
                FAC2_AT(x, j) = (large1[i] * small2[ip] + small1[i] * large2[i]) * fi;
                FAC2_AT(y, j) = large1[i] * small2[i] * fi;
                FAC2_AT(phase, j) = large2[ip];
                FAC2_AT(dphase, j) = (1.0 + a2 * (e2 - (vt2 ? vt2[i] : 0.0))) / (large2[i] * large2[i]);
                j++;
            }
            if (i < pot->maxrp && i > o1->ilast && o1->n == 0) {
                int ip = i + 1;
                double fi = f[(size_t)i * f_stride];
                double sa = sin(large1[ip]), cb = cos(large1[ip]);
                double b = small1[i] * cb + small1[ip] * sa;
                double a = large1[i] * sa;
                FAC2_AT(x, j) = (a * small2[ip] + b * large2[i]) * fi;
                FAC2_AT(y, j) = a * small2[i] * fi;
                FAC2_AT(phase, j) = large2[ip];
                FAC2_AT(dphase, j) = (1.0 + a2 * (e2 - (vt2 ? vt2[i] : 0.0))) / (large2[i] * large2[i]);
                j++;
                i2 = i;
            }
            fac2_integrate_sincos(pot, sc, j, x, y, phase, dphase, i0, r, t);
            if (FAC2_ISODD(i2)) FAC2_AT(r, i2) = FAC2_AT(r, i2 - 1);
        } else if (type == 5) {
            /* m == 1 or 2, type == 5 (radial.c:11564-11609) */
            double r0 = 0.0;
            if (m == 2) {
                r0 = FAC2_AT(r, i0);
                FAC2_AT(r, i0) = 0.0;
            }
            for (i = i0; i <= i1; i += 2) {
                int ip = i + 1;
                double fi = f[(size_t)i * f_stride];
                FAC2_AT(x, j) = (large1[i] * small2[ip] - small1[i] * large2[i]) * fi;
                FAC2_AT(y, j) = large1[i] * small2[i] * fi;
                FAC2_AT(phase, j) = large2[ip];
                FAC2_AT(dphase, j) = (1.0 + a2 * (e2 - (vt2 ? vt2[i] : 0.0))) / (large2[i] * large2[i]);
                j++;
            }
            if (i < pot->maxrp && i > o1->ilast && o1->n == 0) {
                int ip = i + 1;
                double fi = f[(size_t)i * f_stride];
                double sa = sin(large1[ip]), cb = cos(large1[ip]);
                double b = small1[i] * cb + small1[ip] * sa;
                double a = large1[i] * sa;
                FAC2_AT(x, j) = (a * small2[ip] - b * large2[i]) * fi;
                FAC2_AT(y, j) = a * small2[i] * fi;
                FAC2_AT(phase, j) = large2[ip];
                FAC2_AT(dphase, j) = (1.0 + a2 * (e2 - (vt2 ? vt2[i] : 0.0))) / (large2[i] * large2[i]);
                j++;
                i2 = i;
            }
            fac2_integrate_sincos(pot, sc, j, x, y, phase, dphase, i0, r, t);
            if (m == 2) {
                if (t < 0) {
                    for (i = i0; i <= i2; i++) {
                        FAC2_AT(r, i) = r0 - FAC2_AT(r, i);
                    }
                } else {
                    if (FAC2_ISODD(i2)) FAC2_AT(r, i2 - 1) = r0 - FAC2_AT(r, i2 - 1);
                    else FAC2_AT(r, i2) = r0 - FAC2_AT(r, i2);
                }
            }
            if (FAC2_ISODD(i2)) FAC2_AT(r, i2) = FAC2_AT(r, i2 - 1);
        } else if (type == 6) {
            /* m == 1, type == 6 (radial.c:11358-11394) */
            for (i = i0; i <= i1; i += 2) {
                int ip = i + 1;
                double fi = f[(size_t)i * f_stride];
                FAC2_AT(x, j) = large1[i] * small2[ip] * fi;
                FAC2_AT(y, j) = large1[i] * small2[i] * fi;
                FAC2_AT(phase, j) = large2[ip];
                FAC2_AT(dphase, j) = (1.0 + a2 * (e2 - (vt2 ? vt2[i] : 0.0))) / (large2[i] * large2[i]);
                j++;
            }
            if (i < pot->maxrp && i > o1->ilast && o1->n == 0) {
                int ip = i + 1;
                double fi = f[(size_t)i * f_stride];
                double a = large1[i] * sin(large1[ip]);
                FAC2_AT(x, j) = a * small2[ip] * fi;
                FAC2_AT(y, j) = a * small2[i] * fi;
                FAC2_AT(phase, j) = large2[ip];
                FAC2_AT(dphase, j) = (1.0 + a2 * (e2 - (vt2 ? vt2[i] : 0.0))) / (large2[i] * large2[i]);
                j++;
                i2 = i;
            }
            fac2_integrate_sincos(pot, sc, j, x, y, phase, dphase, i0, r, t);
            if (FAC2_ISODD(i2)) FAC2_AT(r, i2) = FAC2_AT(r, i2 - 1);
        } else if (type == 7) {
            /* m == 1, type == 7 (radial.c:11395-11428) */
            for (i = i0; i <= i1; i += 2) {
                int ip = i + 1;
                double fi = f[(size_t)i * f_stride];
                FAC2_AT(x, j) = small1[i] * large2[i] * fi;
                FAC2_AT(phase, j) = large2[ip];
                FAC2_AT(dphase, j) = (1.0 + a2 * (e2 - (vt2 ? vt2[i] : 0.0))) / (large2[i] * large2[i]);
                j++;
            }
            if (i < pot->maxrp && i > o1->ilast && o1->n == 0) {
                int ip = i + 1;
                double fi = f[(size_t)i * f_stride];
                double sa = sin(large1[ip]), cb = cos(large1[ip]);
                double b = small1[i] * cb + small1[ip] * sa;
                FAC2_AT(x, j) = b * large2[i] * fi;
                FAC2_AT(phase, j) = large2[ip];
                FAC2_AT(dphase, j) = (1.0 + a2 * (e2 - (vt2 ? vt2[i] : 0.0))) / (large2[i] * large2[i]);
                j++;
                i2 = i;
            }
            fac2_integrate_sincos(pot, sc, j, x, NULL, phase, dphase, i0, r, t);
            if (FAC2_ISODD(i2)) FAC2_AT(r, i2) = FAC2_AT(r, i2 - 1);
        }
    } else if (m == 3) {
        const double *large1 = orb1->large, *large2 = orb2->large;
        const double *small1 = orb1->small, *small2 = orb2->small;
        const double *vt1 = (orb1->kv >= 0) ? (pot->VT + (size_t)orb1->kv * pot->maxrp) : NULL;
        const double *vt2 = (orb2->kv >= 0) ? (pot->VT + (size_t)orb2->kv * pot->maxrp) : NULL;
        double e1 = orb1->energy, e2 = orb2->energy;
        for (int ii = i0; ii <= i1; ii++) FAC2_AT(r1, ii) = 0.0;
        if (type == 1) {
            int j = 0;
            for (int i = i0; i <= i1; i += 2) {
                int ip = i + 1;
                double fi = f[(size_t)i * f_stride];
                double v_x1 = small1[i] * small2[ip];
                double v_x2 = small1[ip] * small2[i];
                double v_y1 = small1[i] * small2[i];
                double v_y2 = small1[ip] * small2[ip] + large1[i] * large2[i];
                FAC2_AT(x1, j) = v_x1;
                FAC2_AT(x2, j) = v_x2;
                FAC2_AT(y1, j) = v_y1;
                FAC2_AT(y2, j) = v_y2;
                FAC2_AT(x, j) = 0.5 * fi * (v_x1 + v_x2);
                FAC2_AT(y, j) = 0.5 * fi * (v_y1 - v_y2);
                FAC2_AT(phase, j) = large1[ip] + large2[ip];
                double a = (1.0 + a2 * (e1 - (vt1 ? vt1[i] : 0.0))) / (large1[i] * large1[i]);
                double b = (1.0 + a2 * (e2 - (vt2 ? vt2[i] : 0.0))) / (large2[i] * large2[i]);
                FAC2_AT(dphase, j) = a + b;
                FAC2_AT(dphasep, j) = a - b;
                j++;
            }
            fac2_integrate_sincos(pot, sc, j, x, y, phase, dphase, i0, r, t);
            j = 0;
            for (int i = i0; i <= i1; i += 2) {
                int ip = i + 1;
                double fi = f[(size_t)i * f_stride];
                FAC2_AT(x, j) = 0.5 * fi * (-FAC2_AT(x1, j) + FAC2_AT(x2, j));
                FAC2_AT(y, j) = 0.5 * fi * (FAC2_AT(y1, j) + FAC2_AT(y2, j));
                FAC2_AT(phase, j) = large1[ip] - large2[ip];
                j++;
            }
            /* Note exact match to radial.c:11656 passing NULL for x! */
            fac2_integrate_sincos(pot, sc, j, NULL, y, phase, dphasep, i0, r1, t);
            fac2_add_even_points(r, r1, stride, i0, i1, t);
        } else { /* type == 2 */
            int j = 0;
            for (int i = i0; i <= i1; i += 2) {
                int ip = i + 1;
                double fi = f[(size_t)i * f_stride];
                double vy = -0.5 * fi * large1[i] * large2[i];
                FAC2_AT(y2, j) = vy;
                FAC2_AT(y, j) = vy;
                FAC2_AT(phase, j) = large1[ip] + large2[ip];
                double a = (1.0 + a2 * (e1 - (vt1 ? vt1[i] : 0.0))) / (large1[i] * large1[i]);
                double b = (1.0 + a2 * (e2 - (vt2 ? vt2[i] : 0.0))) / (large2[i] * large2[i]);
                FAC2_AT(dphase, j) = a + b;
                FAC2_AT(dphasep, j) = a - b;
                j++;
            }
            fac2_integrate_sincos(pot, sc, j, NULL, y, phase, dphase, i0, r, t);
            j = 0;
            for (int i = i0; i <= i1; i += 2) {
                int ip = i + 1;
                FAC2_AT(y, j) = -FAC2_AT(y2, j);
                FAC2_AT(phase, j) = large1[ip] - large2[ip];
                j++;
            }
            fac2_integrate_sincos(pot, sc, j, NULL, y, phase, dphasep, i0, r1, t);
            fac2_add_even_points(r, r1, stride, i0, i1, t);
        }
    }
}

/* Exact translation of fac/faclib/radial.c:10922-11031.
 * When t > 0: writes scalar endpoint into *out_scalar (out_arr unused).
 * When t < 0: writes cumulative array into out_arr (strided by sc->stride) up to r_limit. */
static inline FAC2_HD void fac2_integrate(
    const Fac2PotView *pot, const Fac2IntScratch *sc,
    const double *f, size_t f_stride,
    const Fac2OrbView *orb1, const Fac2OrbView *orb2,
    int t, double *out_arr, double *out_scalar, int id, int r_limit
) {
    size_t stride = sc->stride;
    if (t == 0) t = 1;
    double *r = (t < 0) ? out_arr : sc->r_tmp;
    int tm = (t < 0) ? t : -t;

    int lim = fac2_imin(r_limit, pot->maxrp);
    for (int i = 0; i < lim; i++) FAC2_AT(r, i) = 0.0;

    int ilast = fac2_imin(orb1->ilast, orb2->ilast);
    fac2_integrate_subregion(pot, sc, 0, ilast, f, f_stride, orb1, orb2, t, r, (id >= 0) ? 0 : -1);

    int i2 = ilast;
    if (orb1->ilast == ilast && orb1->n == 0) {
        int i1 = ilast + 1;
        i2 = orb2->ilast;
        if (i2 > i1) {
            if (fac2_iabs(t) == 6) {
                int t7 = (t < 0) ? -7 : 7;
                fac2_integrate_subregion(pot, sc, i1, i2, f, f_stride, orb2, orb1, t7, r, 1);
            } else {
                fac2_integrate_subregion(pot, sc, i1, i2, f, f_stride, orb1, orb2, t, r, 2);
            }
            i2--;
        }
        if (orb2->n == 0) {
            i1 = orb2->ilast + 1;
            i2 = pot->maxrp - 1;
            fac2_integrate_subregion(pot, sc, i1, i2, f, f_stride, orb1, orb2, tm, r, 3);
            i2--;
        }
    } else if (orb2->ilast == ilast && orb2->n == 0) {
        int i1 = ilast + 1;
        i2 = orb1->ilast;
        if (i2 > i1) {
            fac2_integrate_subregion(pot, sc, i1, i2, f, f_stride, orb1, orb2, t, r, 1);
            i2--;
        }
        if (orb1->n == 0) {
            i1 = orb1->ilast + 1;
            i2 = pot->maxrp - 1;
            fac2_integrate_subregion(pot, sc, i1, i2, f, f_stride, orb1, orb2, tm, r, 3);
            i2--;
        }
    }

    if (orb1->n == 0 && orb2->n == 0) {
        double dr;
        if (orb1->energy != orb2->energy) {
            double a = sqrt(2.0 * orb1->energy * (1.0 + 0.5 * FAC2_ALPHA2 * orb1->energy));
            dr = sqrt(2.0 * orb2->energy * (1.0 + 0.5 * FAC2_ALPHA2 * orb2->energy));
            dr = fabs(dr - a);
        } else {
            dr = sqrt(2.0 * orb2->energy * (1.0 + 0.5 * FAC2_ALPHA2 * orb2->energy));
        }
        dr = FAC2_TWO_PI / dr;
        double a = floor((0.1 * pot->rad[i2]) / dr);
        if (a < 1.0) a = 1.0;
        if (a > 3.0) a = 3.0;
        dr = pot->rad[i2] - dr * a;
        a = 0.0;
        int k = fac2_imax(orb1->ilast, orb2->ilast);
        int j = 0;
        for (int i = i2; i > k; i--) {
            if (pot->rad[i] <= dr) break;
            a += FAC2_AT(r, i);
            j++;
        }
        if (j > 2) {
            FAC2_AT(r, i2) = a / (double)j;
        }
    }

    if (t >= 0) {
        *out_scalar = FAC2_AT(r, i2);
    } else {
        if (id >= 0) {
            double rv = FAC2_AT(r, i2);
            for (int i = i2 + 1; i < lim; i++) FAC2_AT(r, i) = rv;
        } else {
            if (i2 > ilast) {
                double rv = FAC2_AT(r, i2);
                for (int i = ilast + 1; i <= i2; i++) FAC2_AT(r, i) = rv - FAC2_AT(r, i);
                for (int i = i2 + 1; i < lim; i++) FAC2_AT(r, i) = 0.0;
                double add = FAC2_AT(r, ilast + 1);
                for (int i = 0; i <= ilast; i++) FAC2_AT(r, i) += add;
            }
        }
    }
}

/* Zero-scratch register-streaming Simpson evaluator for t in {1, 2, 4, 5, 6} when
 * no continuum phase-amplitude tail subregion is entered (0-ULP identical to fac2_integrate). */
static inline FAC2_HD double fac2_eval_m0_point(
    int t, const double *l1, const double *s1, const double *l2, const double *s2,
    const double *f, size_t f_stride, const double *dr_drho, int i
) {
    double v;
    if (t == 1) v = l1[i] * l2[i] + s1[i] * s2[i];
    else if (t == 6) v = l1[i] * s2[i];
    else if (t == 4) v = l1[i] * s2[i] + s1[i] * l2[i];
    else if (t == 5) v = l1[i] * s2[i] - s1[i] * l2[i];
    else v = l1[i] * l2[i];
    return v * f[(size_t)i * f_stride] * dr_drho[i];
}

static inline FAC2_HD void fac2_integrate_fast_scalar(
    const Fac2PotView *pot, const Fac2IntScratch *sc,
    const double *f, size_t f_stride,
    const Fac2OrbView *orb1, const Fac2OrbView *orb2,
    int t, double *out_scalar, int r_limit
) {
    int pure_simpson =
        (orb1->n > 0 && orb2->n > 0) ||
        (orb1->n == 0 && orb2->n > 0 && orb1->ilast > orb2->ilast) ||
        (orb1->n > 0 && orb2->n == 0 && orb2->ilast > orb1->ilast);
    if (pure_simpson && (t == 1 || t == 2 || t == 4 || t == 5 || t == 6)) {
        int i1 = fac2_imin(orb1->ilast, orb2->ilast);
        if (i1 <= 0) {
            *out_scalar = 0.0;
            return;
        }
        const double *l1 = orb1->large, *s1 = orb1->small;
        const double *l2 = orb2->large, *s2 = orb2->small;
        const double *dr = pot->dr_drho;
        double val = fac2_eval_m0_point(t, l1, s1, l2, s2, f, f_stride, dr, 0);
        double a = 0.0;
        int i;
        for (i = 1; i < i1; i += 2) {
            a += fac2_eval_m0_point(t, l1, s1, l2, s2, f, f_stride, dr, i);
        }
        val += 4.0 * a;
        a = 0.0;
        int k = i1 - 1;
        for (i = 2; i < k; i += 2) {
            a += fac2_eval_m0_point(t, l1, s1, l2, s2, f, f_stride, dr, i);
        }
        val += 2.0 * a;
        if (i == i1) {
            val += fac2_eval_m0_point(t, l1, s1, l2, s2, f, f_stride, dr, i1);
            val /= 3.0;
        } else {
            double xk  = fac2_eval_m0_point(t, l1, s1, l2, s2, f, f_stride, dr, k);
            double xi1 = fac2_eval_m0_point(t, l1, s1, l2, s2, f, f_stride, dr, i1);
            val += xk;
            val /= 3.0;
            val += 0.5 * (xk + xi1);
        }
        *out_scalar = val;
        return;
    }
    fac2_integrate(pot, sc, f, f_stride, orb1, orb2, t, NULL, out_scalar, 0, r_limit);
}

/* Exact beat-wavelength averaging window (radial.c:10984-11011) for two continuum orbitals. */
static inline FAC2_HD void fac2_cc_avg_window(
    const Fac2PotView *pot, const Fac2OrbView *oa, const Fac2OrbView *ob,
    int *i_avg_start_out, int *j_avg_out
) {
    int i2_end = pot->maxrp - 2;
    int k_max = fac2_imax(oa->ilast, ob->ilast);
    double dr;
    if (oa->energy != ob->energy) {
        double a = sqrt(2.0 * oa->energy * (1.0 + 0.5 * FAC2_ALPHA2 * oa->energy));
        dr = sqrt(2.0 * ob->energy * (1.0 + 0.5 * FAC2_ALPHA2 * ob->energy));
        dr = fabs(dr - a);
    } else {
        dr = sqrt(2.0 * ob->energy * (1.0 + 0.5 * FAC2_ALPHA2 * ob->energy));
    }
    dr = FAC2_TWO_PI / dr;
    double a = floor((0.1 * pot->rad[i2_end]) / dr);
    if (a < 1.0) a = 1.0;
    if (a > 3.0) a = 3.0;
    dr = pot->rad[i2_end] - dr * a;
    int j = 0;
    int i_start = i2_end + 1;
    for (int i = i2_end; i > k_max; i--) {
        if (pot->rad[i] <= dr) break;
        i_start = i;
        j++;
    }
    *i_avg_start_out = i_start;
    *j_avg_out = j;
}

/* Inner [0 .. icut] half of continuum-continuum direct Slater integral (type in {1, 2}).
 * Paired with fac2_integrate_cc_outer using homogeneous tail bb_vk[i] = C_bbs * u_kk[i]
 * for i >= max_ilast_b + 1, with a 6-even-step (12 grid points) Akima stencil halo. */
static inline FAC2_HD double fac2_integrate_cc_inner(
    const Fac2PotView *pot, const Fac2IntScratch *sc,
    const double *f, size_t f_stride,
    const Fac2OrbView *orb1, const Fac2OrbView *orb2,
    int type, int icut
) {
    int t = (type == 0) ? 1 : fac2_iabs(type);
    int tm = -t;
    const Fac2OrbView *oa = (orb1->ilast <= orb2->ilast) ? orb1 : orb2;
    const Fac2OrbView *ob = (orb1->ilast <= orb2->ilast) ? orb2 : orb1;
    int il0 = oa->ilast;
    int il1 = ob->ilast;
    if (oa->n != 0 || ob->n != 0 || icut < 24 || icut + 24 >= pot->maxrp
        || FAC2_ISODD(icut) || il1 + 1 >= pot->maxrp - 2) {
        double full_val = 0.0;
        fac2_integrate(pot, sc, f, f_stride, oa, ob, t, NULL, &full_val, 0, pot->maxrp);
        return full_val;
    }

    size_t stride = sc->stride;
    double *r = sc->r_tmp;

    /* Case 1: icut <= il0 + 1 (pure Simpson direct region) */
    if (icut <= il0 + 1) {
        FAC2_AT(r, 0) = 0.0;
        FAC2_AT(r, icut) = 0.0;
        int i1_arg = (icut == il0 + 1) ? il0 : icut;
        fac2_integrate_subregion(pot, sc, 0, i1_arg, f, f_stride, oa, ob, t, r, 0);
        return FAC2_AT(r, icut);
    }

    /* Case 2: il0 + 1 < icut <= il1 + 1 (one direct, one phase-amplitude) */
    if (icut <= il1 + 1) {
        int lim_zero = fac2_imin(pot->maxrp, icut + 16);
        for (int i = 0; i < lim_zero; i++) FAC2_AT(r, i) = 0.0;
        fac2_integrate_subregion(pot, sc, 0, il0, f, f_stride, oa, ob, t, r, 0);
        if (icut == il1 + 1) {
            fac2_integrate_subregion(pot, sc, il0 + 1, il1, f, f_stride, oa, ob, t, r, 2);
        } else {
            int i_hi_even = icut + 12;
            int i1_arg = (i_hi_even >= il1 + 1) ? il1 : i_hi_even;
            fac2_integrate_subregion(pot, sc, il0 + 1, i1_arg, f, f_stride, oa, ob, tm, r, 2);
        }
        return FAC2_AT(r, icut);
    }

    /* Case 3: icut > il1 + 1 (both phase-amplitude in Region 3) */
    int i_hi_odd = fac2_imin(pot->maxrp - 1, icut + 13);
    for (int i = 0; i <= i_hi_odd; i++) FAC2_AT(r, i) = 0.0;
    fac2_integrate_subregion(pot, sc, 0, il0, f, f_stride, oa, ob, t, r, 0);
    if (il1 > il0 + 1) {
        fac2_integrate_subregion(pot, sc, il0 + 1, il1, f, f_stride, oa, ob, t, r, 2);
    }
    fac2_integrate_subregion(pot, sc, il1 + 1, i_hi_odd, f, f_stride, oa, ob, tm, r, 3);

    int i_avg_start = 0, j_avg = 0;
    fac2_cc_avg_window(pot, oa, ob, &i_avg_start, &j_avg);
    if (j_avg > 2 && i_avg_start <= icut) {
        int i2_end = pot->maxrp - 2;
        double s = 0.0;
        for (int i = i_avg_start; i <= icut; i++) s += FAC2_AT(r, i);
        s += (double)(i2_end - icut) * FAC2_AT(r, icut);
        return s / (double)j_avg;
    }
    return FAC2_AT(r, icut);
}

/* Outer [icut .. maxrp - 2] half of continuum-continuum direct Slater integral
 * against unit tail u_kk[i] = (rad[icut] / rad[i])^(kk + 1). Independent of bound orbitals! */
static inline FAC2_HD double fac2_integrate_cc_outer(
    const Fac2PotView *pot, const Fac2IntScratch *sc,
    const double *u_kk_contig,
    const Fac2OrbView *orb1, const Fac2OrbView *orb2,
    int type, int icut
) {
    int t = (type == 0) ? 1 : fac2_iabs(type);
    int tm = -t;
    const Fac2OrbView *oa = (orb1->ilast <= orb2->ilast) ? orb1 : orb2;
    const Fac2OrbView *ob = (orb1->ilast <= orb2->ilast) ? orb2 : orb1;
    int il0 = oa->ilast;
    int il1 = ob->ilast;
    if (oa->n != 0 || ob->n != 0 || icut < 24 || icut + 24 >= pot->maxrp
        || FAC2_ISODD(icut) || il1 + 1 >= pot->maxrp - 2) {
        return 0.0;
    }

    size_t stride = sc->stride;
    double *r = sc->r_tmp;
    int i2_end = pot->maxrp - 2;
    int i_avg_start = 0, j_avg = 0;
    fac2_cc_avg_window(pot, oa, ob, &i_avg_start, &j_avg);

    /* Case 1: icut <= il0 + 1 */
    if (icut <= il0 + 1) {
        for (int i = icut; i < pot->maxrp; i++) FAC2_AT(r, i) = 0.0;
        if (icut < il0 + 1) {
            fac2_integrate_subregion(pot, sc, icut, il0, u_kk_contig, 1, oa, ob, t, r, 0);
        }
        if (il1 > il0 + 1) {
            fac2_integrate_subregion(pot, sc, il0 + 1, il1, u_kk_contig, 1, oa, ob, t, r, 2);
        }
        fac2_integrate_subregion(pot, sc, il1 + 1, pot->maxrp - 1, u_kk_contig, 1, oa, ob, tm, r, 3);
        if (j_avg > 2) {
            double s = 0.0;
            for (int i = i2_end; i >= i_avg_start; i--) s += FAC2_AT(r, i);
            return s / (double)j_avg;
        }
        return FAC2_AT(r, i2_end);
    }

    /* Case 2: il0 + 1 < icut <= il1 + 1 */
    if (icut <= il1 + 1) {
        if (icut == il1 + 1) {
            for (int i = il1 + 1; i < pot->maxrp; i++) FAC2_AT(r, i) = 0.0;
        } else {
            int i_lo_even = fac2_imax(il0 + 1, icut - 12);
            for (int i = i_lo_even; i < pot->maxrp; i++) FAC2_AT(r, i) = 0.0;
            fac2_integrate_subregion(pot, sc, i_lo_even, il1, u_kk_contig, 1, oa, ob, tm, r, 2);
            FAC2_AT(r, il1 + 1) -= FAC2_AT(r, icut);
        }
        fac2_integrate_subregion(pot, sc, il1 + 1, pot->maxrp - 1, u_kk_contig, 1, oa, ob, tm, r, 3);
        if (j_avg > 2) {
            double s = 0.0;
            for (int i = i2_end; i >= i_avg_start; i--) s += FAC2_AT(r, i);
            return s / (double)j_avg;
        }
        return FAC2_AT(r, i2_end);
    }

    /* Case 3: icut > il1 + 1 */
    int i_lo_even = fac2_imax(il1 + 1, icut - 12);
    for (int i = i_lo_even; i < pot->maxrp; i++) FAC2_AT(r, i) = 0.0;
    fac2_integrate_subregion(pot, sc, i_lo_even, pot->maxrp - 1, u_kk_contig, 1, oa, ob, tm, r, 3);
    double r_base = FAC2_AT(r, icut);
    if (j_avg <= 2) {
        return FAC2_AT(r, i2_end) - r_base;
    }
    int i_lo_avg = (i_avg_start > icut) ? i_avg_start : (icut + 1);
    double s = 0.0;
    for (int i = i2_end; i >= i_lo_avg; i--) {
        s += (FAC2_AT(r, i) - r_base);
    }
    return s / (double)j_avg;
}

/* Bound-continuum Y_k(r) / r on [0 .. n_grid_yk - 1] matching GetYk1 (radial.c:10744-10769).
 * orb_b MUST be bound (n > 0) so all integrals vanish beyond orb_b->ilast <= n_grid_yk - 2. */
static inline FAC2_HD void fac2_get_yk_bc_over_r(
    const Fac2PotView *pot, const Fac2IntScratch *sc,
    int k, const Fac2OrbView *orb_b, const Fac2OrbView *orb_c,
    int type, int n_grid_yk, double *out_vk_contig
) {
    size_t stride = sc->stride;
    int lim = fac2_imin(n_grid_yk, pot->maxrp);
    int ilast = fac2_imin(orb_b->ilast, orb_c->ilast);
    double r0 = sqrt(pot->rad[0] * pot->rad[ilast]);

    for (int i = 0; i < lim; i++) {
        FAC2_AT(sc->yk_f, i) = pow(pot->rad[i] / r0, (double)k);
    }
    fac2_integrate(pot, sc, sc->yk_f, stride, orb_b, orb_c, type, sc->yk_zk, NULL, 0, lim);
    for (int i = 0; i < lim; i++) {
        double pwk = FAC2_AT(sc->yk_f, i);
        out_vk_contig[i] = FAC2_AT(sc->yk_zk, i) / pwk;
        FAC2_AT(sc->yk_f, i) = (r0 / pot->rad[i]) / pwk;
    }
    fac2_integrate(pot, sc, sc->yk_f, stride, orb_b, orb_c, type, sc->yk_xk, NULL, -1, lim);
    for (int i = 0; i < lim; i++) {
        double xk_v = FAC2_AT(sc->yk_xk, i);
        double yv = out_vk_contig[i] + ((xk_v != 0.0) ? (xk_v / FAC2_AT(sc->yk_f, i)) : 0.0);
        out_vk_contig[i] = yv / pot->rad[i];
    }
}

/* ============================================================================
 * 3B. Zero-Frequency Relativistic Breit Interaction (BreitNW, radial.c:9695-10418)
 * ============================================================================ */

static inline FAC2_HD double fac2_breit_c(
    int n, int m, int k, int ka0, int ka1, int ka2, int ka3
) {
    if (k == m) {
        double r = -(double)(ka0 + ka2) * (double)(ka1 + ka3);
        if (r != 0.0) r /= ((double)m * (m + 1.0));
        return r;
    } else if (k == m + 1) {
        int kb = ka2 - ka0;
        int kp = ka3 - ka1;
        double b = (m + 2.0) / (2.0 * (2.0 * m + 1.0));
        double c = -(m - 1.0) / ((2.0 * m + 1.0) * (2.0 * m + 2.0));
        switch (n) {
        case 0: return (k + kb) * (b + c * kp);
        case 1: return (k + kp) * (b + c * kb);
        case 2: return (k - kb) * (b - c * kp);
        case 3: return (k - kp) * (b - c * kb);
        case 4: return -(k + kb) * (b - c * kp);
        case 5: return -(k - kp) * (b + c * kb);
        case 6: return -(k - kb) * (b + c * kp);
        case 7: return -(k + kp) * (b - c * kb);
        default: return 0.0;
        }
    } else {
        int kb = ka2 - ka0;
        int kp = ka3 - ka1;
        double b = (m - 1.0) / (2.0 * (2.0 * m + 1.0));
        double c = (m + 2.0) / (2.0 * m * (2.0 * m + 1.0));
        switch (n) {
        case 0: return (b + c * kb) * (kp - k - 1.0);
        case 1: return (b + c * kp) * (kb - k - 1.0);
        case 2: return (b - c * kb) * (-kp - k - 1.0);
        case 3: return (b - c * kp) * (-kb - k - 1.0);
        case 4: return -(b + c * kb) * (-kp - k - 1.0);
        case 5: return -(b - c * kp) * (kb - k - 1.0);
        case 6: return -(b - c * kb) * (kp - k - 1.0);
        case 7: return -(b + c * kp) * (-kb - k - 1.0);
        default: return 0.0;
        }
    }
}

/* Computes z[i] = r^{-(m+1)} \int_0^r s^m P_a(s) Q_b(s) ds in sc->yk_zk (radial.c:9809-9820) */
static inline FAC2_HD void fac2_breit_syk(
    const Fac2PotView *pot, const Fac2IntScratch *sc,
    const Fac2OrbView *oa, const Fac2OrbView *ob,
    int m, int r_limit
) {
    size_t stride = sc->stride;
    int lim = fac2_imin(r_limit, pot->maxrp);
    for (int i = 0; i < lim; i++) {
        FAC2_AT(sc->yk_f, i) = pow(pot->rad[i], (double)m);
    }
    fac2_integrate(pot, sc, sc->yk_f, stride, oa, ob, -6, sc->yk_zk, NULL, 0, lim);
    for (int i = 0; i < lim; i++) {
        double zv = FAC2_AT(sc->yk_zk, i);
        FAC2_AT(sc->yk_zk, i) = (zv != 0.0) ? (zv / (FAC2_AT(sc->yk_f, i) * pot->rad[i])) : 0.0;
    }
}

/* Writes BreitSYK(oa, ob, m)[0..lim-1] contiguously into out_contig (stride 1). */
static inline FAC2_HD void fac2_breit_syk_to_buf(
    const Fac2PotView *pot, const Fac2IntScratch *sc,
    const Fac2OrbView *oa, const Fac2OrbView *ob,
    int m, int r_limit, double *out_contig
) {
    size_t stride = sc->stride;
    int lim = fac2_imin(r_limit, pot->maxrp);
    for (int i = 0; i < lim; i++) {
        FAC2_AT(sc->yk_f, i) = pow(pot->rad[i], (double)m);
    }
    fac2_integrate(pot, sc, sc->yk_f, stride, oa, ob, -6, sc->yk_zk, NULL, 0, lim);
    for (int i = 0; i < lim; i++) {
        double zv = FAC2_AT(sc->yk_zk, i);
        out_contig[i] = (zv != 0.0) ? (zv / (FAC2_AT(sc->yk_f, i) * pot->rad[i])) : 0.0;
    }
}

/* BreitNW using precomputed contiguous (stride=1) SYK tables indexed by m in [0..n_m-1].
 * Any NULL entry falls back seamlessly to on-the-fly fac2_breit_syk. */
static inline FAC2_HD double fac2_breit_nw_cached(
    const Fac2PotView *pot, const Fac2IntScratch *sc,
    const Fac2OrbView *o0, const Fac2OrbView *o1,
    const Fac2OrbView *o2, const Fac2OrbView *o3,
    int k, int kl0, int kl1, int kl2, int kl3, int r_limit,
    const double *const *syk_02_by_m,
    const double *const *syk_20_by_m,
    const double *const *syk_13_by_m,
    const double *const *syk_31_by_m,
    int n_m
) {
    if (k <= 0) return 0.0;
    size_t stride = sc->stride;
    int lim = fac2_imin(r_limit, pot->maxrp);
    int ka0 = o0->kappa, ka1 = o1->kappa, ka2 = o2->kappa, ka3 = o3->kappa;
    int m0 = (k > 0) ? (k - 1) : 0;
    int m1 = k + 1;
    int same_02 = (o0->large == o2->large && o0->small == o2->small) ? 1 : 0;
    double r = 0.0;

    for (int m = m0; m <= m1; m++) {
        if (FAC2_ISEVEN((kl0 + kl2) / 2 + m) || FAC2_ISEVEN((kl1 + kl3) / 2 + m)) continue;
        double c0 = fac2_breit_c(0, m, k, ka0, ka1, ka2, ka3);
        double c1 = fac2_breit_c(1, m, k, ka0, ka1, ka2, ka3);
        double c2 = fac2_breit_c(2, m, k, ka0, ka1, ka2, ka3);
        double c3 = fac2_breit_c(3, m, k, ka0, ka1, ka2, ka3);
        double c4 = fac2_breit_c(4, m, k, ka0, ka1, ka2, ka3);
        double c5 = fac2_breit_c(5, m, k, ka0, ka1, ka2, ka3);
        double c6 = fac2_breit_c(6, m, k, ka0, ka1, ka2, ka3);
        double c7 = fac2_breit_c(7, m, k, ka0, ka1, ka2, ka3);

        const double *p02 = (syk_02_by_m && m < n_m) ? syk_02_by_m[m] : NULL;
        const double *p20 = (syk_20_by_m && m < n_m) ? syk_20_by_m[m] : NULL;
        const double *p13 = (syk_13_by_m && m < n_m) ? syk_13_by_m[m] : NULL;
        const double *p31 = (syk_31_by_m && m < n_m) ? syk_31_by_m[m] : NULL;

        if (same_02) {
            double c06 = c0 + c6;
            double c42 = c4 + c2;
            if (c06 != 0.0 || c42 != 0.0) {
                const double *f_ptr = p02;
                size_t f_st = 1;
                if (!f_ptr) {
                    fac2_breit_syk(pot, sc, o0, o2, m, lim);
                    f_ptr = sc->yk_zk;
                    f_st = stride;
                }
                if (c06 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, f_ptr, f_st, o1, o3, 6, NULL, &a, 0, lim);
                    r += a * c06;
                }
                if (c42 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, f_ptr, f_st, o3, o1, 6, NULL, &a, 0, lim);
                    r += a * c42;
                }
            }
        } else {
            if (c0 != 0.0 || c4 != 0.0) {
                const double *f_ptr = p02;
                size_t f_st = 1;
                if (!f_ptr) {
                    fac2_breit_syk(pot, sc, o0, o2, m, lim);
                    f_ptr = sc->yk_zk;
                    f_st = stride;
                }
                if (c0 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, f_ptr, f_st, o1, o3, 6, NULL, &a, 0, lim);
                    r += a * c0;
                }
                if (c4 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, f_ptr, f_st, o3, o1, 6, NULL, &a, 0, lim);
                    r += a * c4;
                }
            }
            if (c2 != 0.0 || c6 != 0.0) {
                const double *f_ptr = p20;
                size_t f_st = 1;
                if (!f_ptr) {
                    fac2_breit_syk(pot, sc, o2, o0, m, lim);
                    f_ptr = sc->yk_zk;
                    f_st = stride;
                }
                if (c2 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, f_ptr, f_st, o3, o1, 6, NULL, &a, 0, lim);
                    r += a * c2;
                }
                if (c6 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, f_ptr, f_st, o1, o3, 6, NULL, &a, 0, lim);
                    r += a * c6;
                }
            }
        }

        if (c1 != 0.0 || c7 != 0.0) {
            const double *f_ptr = p13;
            size_t f_st = 1;
            if (!f_ptr) {
                fac2_breit_syk(pot, sc, o1, o3, m, lim);
                f_ptr = sc->yk_zk;
                f_st = stride;
            }
            if (same_02) {
                double c17 = c1 + c7;
                if (c17 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, f_ptr, f_st, o0, o2, 6, NULL, &a, 0, lim);
                    r += a * c17;
                }
            } else {
                if (c1 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, f_ptr, f_st, o0, o2, 6, NULL, &a, 0, lim);
                    r += a * c1;
                }
                if (c7 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, f_ptr, f_st, o2, o0, 6, NULL, &a, 0, lim);
                    r += a * c7;
                }
            }
        }

        if (c3 != 0.0 || c5 != 0.0) {
            const double *f_ptr = p31;
            size_t f_st = 1;
            if (!f_ptr) {
                fac2_breit_syk(pot, sc, o3, o1, m, lim);
                f_ptr = sc->yk_zk;
                f_st = stride;
            }
            if (same_02) {
                double c35 = c3 + c5;
                if (c35 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, f_ptr, f_st, o0, o2, 6, NULL, &a, 0, lim);
                    r += a * c35;
                }
            } else {
                if (c3 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, f_ptr, f_st, o2, o0, 6, NULL, &a, 0, lim);
                    r += a * c3;
                }
                if (c5 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, f_ptr, f_st, o0, o2, 6, NULL, &a, 0, lim);
                    r += a * c5;
                }
            }
        }
    }
    return r;
}

/* Zero-stack AI BreitNW using flat device lookup tables for bound-bound and bound-continuum SYK. */
static inline FAC2_HD double fac2_ai_breit_nw_tables(
    const Fac2PotView *pot, const Fac2IntScratch *sc,
    const Fac2OrbView *o0, const Fac2OrbView *of,
    const Fac2OrbView *o2, const Fac2OrbView *o3,
    int id0, int kf_id, int id2, int id3,
    int k, int kl0, int klf, int kl2, int kl3, int r_limit,
    int n_bounds, int n_c, int n_m_breit, int n_grid_yk,
    const int32_t *bb_bsyk_luk, const double *bb_syk_tab,
    const int32_t *bc_bsyk_luk, const double *cb_syk_tab, const double *bc_syk_tab
) {
    if (k <= 0) return 0.0;
    size_t stride = sc->stride;
    int lim = fac2_imin(r_limit, pot->maxrp);
    int ka0 = o0->kappa, ka1 = of->kappa, ka2 = o2->kappa, ka3 = o3->kappa;
    int m0 = k - 1;
    int m1 = k + 1;
    int same_02 = (id0 == id2) ? 1 : 0;
    double r = 0.0;

    for (int m = m0; m <= m1; m++) {
        if (FAC2_ISEVEN((kl0 + kl2) / 2 + m) || FAC2_ISEVEN((klf + kl3) / 2 + m)) continue;
        double c0 = fac2_breit_c(0, m, k, ka0, ka1, ka2, ka3);
        double c1 = fac2_breit_c(1, m, k, ka0, ka1, ka2, ka3);
        double c2 = fac2_breit_c(2, m, k, ka0, ka1, ka2, ka3);
        double c3 = fac2_breit_c(3, m, k, ka0, ka1, ka2, ka3);
        double c4 = fac2_breit_c(4, m, k, ka0, ka1, ka2, ka3);
        double c5 = fac2_breit_c(5, m, k, ka0, ka1, ka2, ka3);
        double c6 = fac2_breit_c(6, m, k, ka0, ka1, ka2, ka3);
        double c7 = fac2_breit_c(7, m, k, ka0, ka1, ka2, ka3);

        const double *p02 = NULL, *p20 = NULL, *p13 = NULL, *p31 = NULL;
        if (bb_bsyk_luk && bb_syk_tab && m < n_m_breit) {
            int sl02 = (int)bb_bsyk_luk[((id0 * n_bounds + id2) * n_m_breit) + m];
            if (sl02 >= 0) p02 = bb_syk_tab + (size_t)sl02 * (size_t)n_grid_yk;
            if (!same_02) {
                int sl20 = (int)bb_bsyk_luk[((id2 * n_bounds + id0) * n_m_breit) + m];
                if (sl20 >= 0) p20 = bb_syk_tab + (size_t)sl20 * (size_t)n_grid_yk;
            }
        }
        if (bc_bsyk_luk && cb_syk_tab && bc_syk_tab && m < n_m_breit) {
            int sl_bc = (int)bc_bsyk_luk[((id3 * n_c + kf_id) * n_m_breit) + m];
            if (sl_bc >= 0) {
                p13 = cb_syk_tab + (size_t)sl_bc * (size_t)n_grid_yk;
                p31 = bc_syk_tab + (size_t)sl_bc * (size_t)n_grid_yk;
            }
        }

        if (same_02) {
            double c06 = c0 + c6;
            double c42 = c4 + c2;
            if (c06 != 0.0 || c42 != 0.0) {
                const double *f_ptr = p02;
                size_t f_st = 1;
                if (!f_ptr) {
                    fac2_breit_syk(pot, sc, o0, o2, m, lim);
                    f_ptr = sc->yk_zk;
                    f_st = stride;
                }
                if (c06 != 0.0) {
                    double a = 0.0;
                    fac2_integrate_fast_scalar(pot, sc, f_ptr, f_st, of, o3, 6, &a, lim);
                    r += a * c06;
                }
                if (c42 != 0.0) {
                    double a = 0.0;
                    fac2_integrate_fast_scalar(pot, sc, f_ptr, f_st, o3, of, 6, &a, lim);
                    r += a * c42;
                }
            }
        } else {
            if (c0 != 0.0 || c4 != 0.0) {
                const double *f_ptr = p02;
                size_t f_st = 1;
                if (!f_ptr) {
                    fac2_breit_syk(pot, sc, o0, o2, m, lim);
                    f_ptr = sc->yk_zk;
                    f_st = stride;
                }
                if (c0 != 0.0) {
                    double a = 0.0;
                    fac2_integrate_fast_scalar(pot, sc, f_ptr, f_st, of, o3, 6, &a, lim);
                    r += a * c0;
                }
                if (c4 != 0.0) {
                    double a = 0.0;
                    fac2_integrate_fast_scalar(pot, sc, f_ptr, f_st, o3, of, 6, &a, lim);
                    r += a * c4;
                }
            }
            if (c2 != 0.0 || c6 != 0.0) {
                const double *f_ptr = p20;
                size_t f_st = 1;
                if (!f_ptr) {
                    fac2_breit_syk(pot, sc, o2, o0, m, lim);
                    f_ptr = sc->yk_zk;
                    f_st = stride;
                }
                if (c2 != 0.0) {
                    double a = 0.0;
                    fac2_integrate_fast_scalar(pot, sc, f_ptr, f_st, o3, of, 6, &a, lim);
                    r += a * c2;
                }
                if (c6 != 0.0) {
                    double a = 0.0;
                    fac2_integrate_fast_scalar(pot, sc, f_ptr, f_st, of, o3, 6, &a, lim);
                    r += a * c6;
                }
            }
        }

        if (c1 != 0.0 || c7 != 0.0) {
            const double *f_ptr = p13;
            size_t f_st = 1;
            if (!f_ptr) {
                fac2_breit_syk(pot, sc, of, o3, m, lim);
                f_ptr = sc->yk_zk;
                f_st = stride;
            }
            if (same_02) {
                double c17 = c1 + c7;
                if (c17 != 0.0) {
                    double a = 0.0;
                    fac2_integrate_fast_scalar(pot, sc, f_ptr, f_st, o0, o2, 6, &a, lim);
                    r += a * c17;
                }
            } else {
                if (c1 != 0.0) {
                    double a = 0.0;
                    fac2_integrate_fast_scalar(pot, sc, f_ptr, f_st, o0, o2, 6, &a, lim);
                    r += a * c1;
                }
                if (c7 != 0.0) {
                    double a = 0.0;
                    fac2_integrate_fast_scalar(pot, sc, f_ptr, f_st, o2, o0, 6, &a, lim);
                    r += a * c7;
                }
            }
        }

        if (c3 != 0.0 || c5 != 0.0) {
            const double *f_ptr = p31;
            size_t f_st = 1;
            if (!f_ptr) {
                fac2_breit_syk(pot, sc, o3, of, m, lim);
                f_ptr = sc->yk_zk;
                f_st = stride;
            }
            if (same_02) {
                double c35 = c3 + c5;
                if (c35 != 0.0) {
                    double a = 0.0;
                    fac2_integrate_fast_scalar(pot, sc, f_ptr, f_st, o0, o2, 6, &a, lim);
                    r += a * c35;
                }
            } else {
                if (c3 != 0.0) {
                    double a = 0.0;
                    fac2_integrate_fast_scalar(pot, sc, f_ptr, f_st, o2, o0, 6, &a, lim);
                    r += a * c3;
                }
                if (c5 != 0.0) {
                    double a = 0.0;
                    fac2_integrate_fast_scalar(pot, sc, f_ptr, f_st, o0, o2, 6, &a, lim);
                    r += a * c5;
                }
            }
        }
    }
    return r;
}

/* Exact translation of BreitNW (radial.c:10383-10418) using 4 shared-SYK pairs */
static inline FAC2_HD double fac2_breit_nw(
    const Fac2PotView *pot, const Fac2IntScratch *sc,
    const Fac2OrbView *o0, const Fac2OrbView *o1,
    const Fac2OrbView *o2, const Fac2OrbView *o3,
    int k, int kl0, int kl1, int kl2, int kl3, int r_limit
) {
    if (k <= 0) return 0.0;
    size_t stride = sc->stride;
    int lim = fac2_imin(r_limit, pot->maxrp);
    int ka0 = o0->kappa, ka1 = o1->kappa, ka2 = o2->kappa, ka3 = o3->kappa;
    int m0 = (k > 0) ? (k - 1) : 0;
    int m1 = k + 1;
    int same_02 = (o0->large == o2->large && o0->small == o2->small) ? 1 : 0;
    double r = 0.0;

    for (int m = m0; m <= m1; m++) {
        if (FAC2_ISEVEN((kl0 + kl2) / 2 + m) || FAC2_ISEVEN((kl1 + kl3) / 2 + m)) continue;
        double c0 = fac2_breit_c(0, m, k, ka0, ka1, ka2, ka3);
        double c1 = fac2_breit_c(1, m, k, ka0, ka1, ka2, ka3);
        double c2 = fac2_breit_c(2, m, k, ka0, ka1, ka2, ka3);
        double c3 = fac2_breit_c(3, m, k, ka0, ka1, ka2, ka3);
        double c4 = fac2_breit_c(4, m, k, ka0, ka1, ka2, ka3);
        double c5 = fac2_breit_c(5, m, k, ka0, ka1, ka2, ka3);
        double c6 = fac2_breit_c(6, m, k, ka0, ka1, ka2, ka3);
        double c7 = fac2_breit_c(7, m, k, ka0, ka1, ka2, ka3);

        /* Pair (0, 4): syk(o0, o2, m), outer (o1, o3) and (o3, o1).
         * When o0 == o2, pair (2, 6) has the exact same syk(o0, o2, m)! */
        if (same_02) {
            double c06 = c0 + c6;
            double c42 = c4 + c2;
            if (c06 != 0.0 || c42 != 0.0) {
                fac2_breit_syk(pot, sc, o0, o2, m, lim);
                if (c06 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, sc->yk_zk, stride, o1, o3, 6, NULL, &a, 0, lim);
                    r += a * c06;
                }
                if (c42 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, sc->yk_zk, stride, o3, o1, 6, NULL, &a, 0, lim);
                    r += a * c42;
                }
            }
        } else {
            if (c0 != 0.0 || c4 != 0.0) {
                fac2_breit_syk(pot, sc, o0, o2, m, lim);
                if (c0 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, sc->yk_zk, stride, o1, o3, 6, NULL, &a, 0, lim);
                    r += a * c0;
                }
                if (c4 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, sc->yk_zk, stride, o3, o1, 6, NULL, &a, 0, lim);
                    r += a * c4;
                }
            }
            if (c2 != 0.0 || c6 != 0.0) {
                fac2_breit_syk(pot, sc, o2, o0, m, lim);
                if (c2 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, sc->yk_zk, stride, o3, o1, 6, NULL, &a, 0, lim);
                    r += a * c2;
                }
                if (c6 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, sc->yk_zk, stride, o1, o3, 6, NULL, &a, 0, lim);
                    r += a * c6;
                }
            }
        }

        /* Pair (1, 7): syk(o1, o3, m), outer (o0, o2) and (o2, o0) */
        if (c1 != 0.0 || c7 != 0.0) {
            fac2_breit_syk(pot, sc, o1, o3, m, lim);
            if (same_02) {
                double c17 = c1 + c7;
                if (c17 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, sc->yk_zk, stride, o0, o2, 6, NULL, &a, 0, lim);
                    r += a * c17;
                }
            } else {
                if (c1 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, sc->yk_zk, stride, o0, o2, 6, NULL, &a, 0, lim);
                    r += a * c1;
                }
                if (c7 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, sc->yk_zk, stride, o2, o0, 6, NULL, &a, 0, lim);
                    r += a * c7;
                }
            }
        }

        /* Pair (3, 5): syk(o3, o1, m), outer (o2, o0) and (o0, o2) */
        if (c3 != 0.0 || c5 != 0.0) {
            fac2_breit_syk(pot, sc, o3, o1, m, lim);
            if (same_02) {
                double c35 = c3 + c5;
                if (c35 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, sc->yk_zk, stride, o0, o2, 6, NULL, &a, 0, lim);
                    r += a * c35;
                }
            } else {
                if (c3 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, sc->yk_zk, stride, o2, o0, 6, NULL, &a, 0, lim);
                    r += a * c3;
                }
                if (c5 != 0.0) {
                    double a = 0.0;
                    fac2_integrate(pot, sc, sc->yk_zk, stride, o0, o2, 6, NULL, &a, 0, lim);
                    r += a * c5;
                }
            }
        }
    }
    return r;
}

/* ============================================================================
 * 4. Continuum Dirac Radial Solver (orbital.c:2084-2191, 2375-3295)
 * ============================================================================ */

static inline FAC2_HD double fac2_dpdr_inner(
    const Fac2PotView *pot, int kappa, int kv, int i, double e, double *bqp_out
) {
    double x2 = 1.0 + 0.5 * FAC2_ALPHA2 * (e - pot->VT[(size_t)kv * pot->maxrp + i]);
    double b;
    if (pot->atom_z1 > 0.0) {
        double z0 = pot->atom_z1;
        int kl = fac2_get_l_from_kappa(kappa);
        if (kappa < 0) {
            b = -(e + z0) * FAC2_ALPHA * pot->rad[i] / (kl + 3.0);
        } else {
            double denom = (e + z0 + 2.0 / FAC2_ALPHA2) * FAC2_ALPHA * pot->rad[i] / (kl + 1.0);
            b = 1.0 / denom;
        }
        *bqp_out = b;
        b = (1.0 + (double)(kl / 2)) / pot->rad[i];
    } else {
        double z0 = pot->Z[0];
        double g = sqrt((double)(kappa * kappa) - z0 * z0 * FAC2_ALPHA2);
        *bqp_out = z0 * FAC2_ALPHA / ((double)kappa - g);
        b = g / pot->rad[i];
    }
    b *= pot->dr_drho[i];
    double dx = -0.25 * FAC2_ALPHA2 * pot->dVT[(size_t)kv * pot->maxrp + i] / x2 * pot->dr_drho[i];
    double dr = 0.5 * pot->dr_drho[i] / pot->rad[i]
              * (1.0 - pot->qr * pot->qr * pot->dr_drho[i] * pot->ar * pow(pot->rad[i], pot->qr - 1.0));
    return b - dx - dr;
}

/* Tridiagonal Gaussian elimination with partial pivoting (exact LAPACK DGTSV) */
static inline FAC2_HD void fac2_dgtsv_strided(
    int m, double *dl, double *d, double *du, double *du2, double *b, size_t stride
) {
    for (int r = 0; r < m - 1; r++) {
        double dr = FAC2_AT(d, r);
        double dlr = FAC2_AT(dl, r);
        if (fabs(dr) >= fabs(dlr)) {
            if (dr != 0.0) {
                double mult = dlr / dr;
                FAC2_AT(d, r + 1) -= mult * FAC2_AT(du, r);
                FAC2_AT(b, r + 1) -= mult * FAC2_AT(b, r);
            }
            FAC2_AT(du2, r) = 0.0;
        } else {
            double fact = dr / dlr;
            FAC2_AT(d, r) = dlr;
            double temp = FAC2_AT(d, r + 1);
            FAC2_AT(d, r + 1) = FAC2_AT(du, r) - fact * temp;
            FAC2_AT(du, r) = temp;
            if (r < m - 2) {
                double dur1 = FAC2_AT(du, r + 1);
                FAC2_AT(du2, r) = dur1;
                FAC2_AT(du, r + 1) = -fact * dur1;
            } else {
                FAC2_AT(du2, r) = 0.0;
            }
            double tb = FAC2_AT(b, r);
            FAC2_AT(b, r) = FAC2_AT(b, r + 1);
            FAC2_AT(b, r + 1) = tb - fact * FAC2_AT(b, r + 1);
        }
    }
    FAC2_AT(b, m - 1) /= FAC2_AT(d, m - 1);
    if (m >= 2) {
        FAC2_AT(b, m - 2) = (FAC2_AT(b, m - 2) - FAC2_AT(du, m - 2) * FAC2_AT(b, m - 1)) / FAC2_AT(d, m - 2);
    }
    for (int r = m - 3; r >= 0; r--) {
        FAC2_AT(b, r) = (FAC2_AT(b, r) - FAC2_AT(du, r) * FAC2_AT(b, r + 1)
                       - FAC2_AT(du2, r) * FAC2_AT(b, r + 2)) / FAC2_AT(d, r);
    }
}

/* Adaptive Dormand-Prince RK45 for Milne amplitude ODE: y0' = y1, y1' = y0^-3 - 2*(e - (w0 + (t-t0)*s)/t)*y0 */
static inline FAC2_HD void fac2_milne_rhs(
    double t, double y0, double y1, double t0, double w0, double s, double e,
    double *dy0, double *dy1
) {
    double w = w0 + (t - t0) * s;
    double w2 = 2.0 * (e - w / t);
    *dy0 = y1;
    *dy1 = 1.0 / (y0 * y0 * y0) - y0 * w2;
}

static inline FAC2_HD void fac2_milne_integrate_segment(
    double *y0_io, double *y1_io, double t_start, double t_end,
    double w0, double s, double e
) {
    double t = t_start;
    double y0 = *y0_io, y1 = *y1_io;
    double k_est = sqrt(fac2_dmax(2.0 * e, 1.0e-12));
    double h_max = 0.5 / k_est;
    double span = t_end - t_start; /* negative (inward integration) */
    double h = (fabs(span) > h_max) ? ((span < 0.0) ? -h_max : h_max) : span;
    const double rtol = 1.0e-11;
    const double atol0 = 0.0;
    const double atol1 = 1.0e-12;

    /* Dormand-Prince 5(4) Butcher coefficients */
    const double c2 = 1.0 / 5.0, c3 = 3.0 / 10.0, c4 = 4.0 / 5.0, c5 = 8.0 / 9.0;
    const double a21 = 1.0 / 5.0;
    const double a31 = 3.0 / 40.0, a32 = 9.0 / 40.0;
    const double a41 = 44.0 / 45.0, a42 = -56.0 / 15.0, a43 = 32.0 / 9.0;
    const double a51 = 19372.0 / 6561.0, a52 = -25360.0 / 2187.0, a53 = 64448.0 / 6561.0, a54 = -212.0 / 729.0;
    const double a61 = 9017.0 / 3168.0, a62 = -355.0 / 33.0, a63 = 46732.0 / 5247.0, a64 = 49.0 / 176.0, a65 = -5103.0 / 18656.0;
    const double b1 = 35.0 / 384.0, b3 = 500.0 / 1113.0, b4 = 125.0 / 192.0, b5 = -2187.0 / 6784.0, b6 = 11.0 / 84.0;
    const double e1 = 71.0 / 57600.0, e3 = -71.0 / 16695.0, e4 = 71.0 / 1920.0, e5 = -17253.0 / 339200.0, e6 = 22.0 / 525.0, e7 = -1.0 / 40.0;

    int steps = 0;
    while (fabs(t - t_end) > 1.0e-15 * (fabs(t_end) + 1.0) && steps < 65536) {
        if ((h < 0.0 && t + h < t_end) || (h > 0.0 && t + h > t_end)) {
            h = t_end - t;
        }
        double k10, k11, k20, k21, k30, k31, k40, k41, k50, k51, k60, k61, k70, k71;
        fac2_milne_rhs(t, y0, y1, t_start, w0, s, e, &k10, &k11);
        fac2_milne_rhs(t + c2 * h, y0 + h * a21 * k10, y1 + h * a21 * k11, t_start, w0, s, e, &k20, &k21);
        fac2_milne_rhs(t + c3 * h, y0 + h * (a31 * k10 + a32 * k20), y1 + h * (a31 * k11 + a32 * k21), t_start, w0, s, e, &k30, &k31);
        fac2_milne_rhs(t + c4 * h, y0 + h * (a41 * k10 + a42 * k20 + a43 * k30), y1 + h * (a41 * k11 + a42 * k21 + a43 * k31), t_start, w0, s, e, &k40, &k41);
        fac2_milne_rhs(t + c5 * h, y0 + h * (a51 * k10 + a52 * k20 + a53 * k30 + a54 * k40), y1 + h * (a51 * k11 + a52 * k21 + a53 * k31 + a54 * k41), t_start, w0, s, e, &k50, &k51);
        fac2_milne_rhs(t + h, y0 + h * (a61 * k10 + a62 * k20 + a63 * k30 + a64 * k40 + a65 * k50), y1 + h * (a61 * k11 + a62 * k21 + a63 * k31 + a64 * k41 + a65 * k51), t_start, w0, s, e, &k60, &k61);

        double yn0 = y0 + h * (b1 * k10 + b3 * k30 + b4 * k40 + b5 * k50 + b6 * k60);
        double yn1 = y1 + h * (b1 * k11 + b3 * k31 + b4 * k41 + b5 * k51 + b6 * k61);
        fac2_milne_rhs(t + h, yn0, yn1, t_start, w0, s, e, &k70, &k71);

        double err0 = h * (e1 * k10 + e3 * k30 + e4 * k40 + e5 * k50 + e6 * k60 + e7 * k70);
        double err1 = h * (e1 * k11 + e3 * k31 + e4 * k41 + e5 * k51 + e6 * k61 + e7 * k71);
        double sc0 = fac2_dmax(atol0 + rtol * fac2_dmax(fabs(y0), fabs(yn0)), 1.0e-30);
        double sc1 = atol1 + rtol * fac2_dmax(fabs(y1), fabs(yn1));
        double err = sqrt(0.5 * ((err0 / sc0) * (err0 / sc0) + (err1 / sc1) * (err1 / sc1)));

        if ((err <= 1.0 && yn0 > 0.0) || fabs(h) <= 1.0e-13 * fabs(t)) {
            t += h;
            y0 = yn0;
            y1 = yn1;
            steps++;
            double fac = (err > 1.0e-16) ? (0.9 * pow(err, -0.2)) : 5.0;
            if (fac > 5.0) fac = 5.0;
            if (fac < 0.2) fac = 0.2;
            h *= fac;
        } else {
            double fac = (yn0 <= 0.0) ? 0.25 : (0.9 * pow(err, -0.25));
            if (fac < 0.1) fac = 0.1;
            if (fac > 0.5) fac = 0.5;
            h *= fac;
        }
    }
    *y0_io = y0;
    *y1_io = y1;
}

/* Exact translation of RadialFree + DiracSmall (orbital.c:2084-2191, 2375-2739) */
static inline FAC2_HD void fac2_solve_continuum_dirac(
    const Fac2PotView *pot, const Fac2DiracScratch *sc,
    int kappa, double e,
    double *p_out, double *q_out,
    int *ilast_out, int *kv_out, double *qr_norm_out
) {
    size_t stride = sc->stride;
    int maxrp = pot->maxrp;
    int kv = pot->pse ? fac2_idx_vt(kappa) : 0;
    int kl = (kappa < 0) ? (-kappa - 1) : kappa;
    const double *VT_k   = pot->VT   + (size_t)kv * maxrp;
    const double *dVT_k  = pot->dVT  + (size_t)kv * maxrp;
    const double *dVT2_k = pot->dVT2 + (size_t)kv * maxrp;

    /* 1. SetPotentialW (orbital.c:3908-3933) */
    double w_fac = 1.0;
    if (pot->tps > 0.0 && pot->mbps > -1.0e30 && (pot->zorb > 1 || pot->zorb < 0)) {
        double ww = e / pot->tps - fac2_dmax(pot->mbps, pot->bps);
        if (ww > 0.0) { ww = exp(-ww); w_fac = ww / (1.0 + ww); }
        else { ww = exp(ww); w_fac = ww / (1.0 + ww); }
    }
    for (int i = 0; i < maxrp; i++) {
        double xi = e - w_fac * VT_k[i];
        double r = xi * FAC2_ALPHA2 * 0.5 + 1.0;
        double x = w_fac * dVT_k[i];
        double y = -2.0 * (double)kappa * x / pot->rad[i];
        x = x * x * 0.75 * FAC2_ALPHA2 / r;
        double z = w_fac * dVT2_k[i];
        double wv = (x + y + z) / (4.0 * r);
        wv = (xi * xi - wv) * 0.5 * FAC2_ALPHA2;
        FAC2_AT(sc->W, i) = -wv;
    }

    /* 2. SetVEffective (orbital.c:3038-3090) */
    double kl1 = 0.5 * (double)kl * (double)(kl + 1);
    int m5 = (pot->mps >= 3 || pot->veff_corr == 0) ? maxrp : (maxrp - 5);
    for (int i = 0; i < maxrp; i++) {
        double r2 = pot->rad[i] * pot->rad[i];
        double v0 = w_fac * VT_k[i];
        if (i < m5) v0 += kl1 / r2;
        FAC2_AT(sc->veff0, i) = v0;
    }
    if (kl1 > 0.0 && pot->veff_corr > 1) {
        for (int i = m5 - 1; i > 0; i--) {
            if (pot->rad[i] <= pot->atom_rms0) break;
            if (FAC2_AT(sc->veff0, i - 1) < FAC2_AT(sc->veff0, i)) {
                int ii = fac2_imax(i, pot->ips);
                if (ii < m5 - 1) {
                    ii++;
                    double rv = FAC2_AT(sc->veff0, ii);
                    for (; ii < m5; ii++) FAC2_AT(sc->veff0, ii) = rv;
                }
                break;
            }
        }
    }
    for (int i = 0; i < maxrp; i++) {
        double v0 = FAC2_AT(sc->veff0, i) + FAC2_AT(sc->W, i);
        FAC2_AT(sc->veff0, i) = v0;
        FAC2_AT(sc->veff, i) = v0 + pot->vtr[i];
    }

    /* 3. TurningPoints(n=0) (orbital.c:3103-3126) */
    int i_tp;
    for (i_tp = maxrp - 6; i_tp >= 20; i_tp--) {
        if (e - FAC2_AT(sc->veff, i_tp) <= 0.0) break;
    }
    int ip_tp = i_tp + 1;
    for (i_tp = ip_tp + 1; i_tp < maxrp - 5; i_tp++) {
        double x = e - FAC2_AT(sc->veff, i_tp);
        double b = 1.0 / pot->rad[i_tp];
        double a = 20.0 / (pot->qr * pot->ar * pow(b, 1.0 - pot->qr) + pot->br * b);
        double lam = FAC2_TWO_PI / sqrt(2.0 * x);
        if (lam < a) break;
        if (pot->rad[i_tp] - pot->rad[ip_tp] > lam) break;
    }
    int i2 = i_tp - 2;
    if (FAC2_ISODD(i2)) i2--;
    int i2m = i2 - 1, i2p = i2 + 1, i2m2 = i2 - 2, i2p2 = i2 + 2;

    /* 4. DpDr + Numerov tridiagonal IntegrateRadial (orbital.c:2138-2150, 3174-3265) */
    double orb_bqp0 = 0.0;
    double bqp0 = fac2_dpdr_inner(pot, kappa, kv, 0, e, &orb_bqp0);

    int m_tri = i2p2 - 1;
    for (int col = 0; col < m_tri; col++) {
        int gi = col + 1;
        double y2 = pot->dr_drho[gi] * pot->dr_drho[gi];
        double x = 2.0 * (FAC2_AT(sc->veff, gi) - e) * y2 / 12.0;
        double a = 1.0 - x;
        double b = -2.0 * (1.0 + 5.0 * x);
        FAC2_AT(sc->tri_d, col) = b;
        if (col > 0) FAC2_AT(sc->tri_du, col - 1) = a;
        if (col < m_tri - 1) FAC2_AT(sc->tri_dl, col) = a;
        FAC2_AT(sc->tri_rhs, col) = 0.0;
    }
    /* Boundary at i2p2 (q==2, p2=1.0) */
    {
        double y2 = pot->dr_drho[i2p2] * pot->dr_drho[i2p2];
        double a2 = 1.0 - 2.0 * (FAC2_AT(sc->veff, i2p2) - e) * y2 / 12.0;
        p_out[i2p2] = 1.0;
        FAC2_AT(sc->tri_rhs, m_tri - 1) = -a2;
    }
    /* Boundary at i1=0 (q==2, p1=bqp0) */
    {
        double y2 = pot->dr_drho[0] * pot->dr_drho[0];
        double a1 = 1.0 - 2.0 * (FAC2_AT(sc->veff, 0) - e) * y2 / 12.0;
        FAC2_AT(sc->tri_d, 0) -= 2.0 * bqp0 * a1;
        FAC2_AT(sc->tri_du, 0) += a1;
    }
    fac2_dgtsv_strided(m_tri, sc->tri_dl, sc->tri_d, sc->tri_du, sc->tri_du2, sc->tri_rhs, stride);
    for (int col = 0; col < m_tri; col++) p_out[col + 1] = FAC2_AT(sc->tri_rhs, col);
    p_out[0] = -2.0 * bqp0 * p_out[1] + p_out[2];

    /* CountNodes(p_out, 0, i2p2) (orbital.c:3268-3304) */
    for (int k = 0; k <= i2p2; k++) FAC2_AT(sc->dwork, k) = p_out[k] * p_out[k] * pot->dr_drho[k];
    double iprod = fac2_simpson_strided(sc->dwork, stride, 0, i2p2);
    double ma = 1.0 / sqrt(iprod);
    int nodes = 0;
    int ic = i2p2;
    for (; ic >= 0; ic--) {
        if (pot->rad[ic] < pot->atom_rms0) break;
        if (fabs(p_out[ic]) * ma > pot->wave_zero) break;
    }
    if (ic >= 0 && pot->rad[ic] >= pot->atom_rms0) {
        double p0_n = p_out[ic] * ma;
        for (; ic >= 0; ic--) {
            if (pot->rad[ic] < pot->atom_rms0) break;
            double bv = p_out[ic] * ma;
            if (fabs(bv) > pot->wave_zero) {
                if ((p0_n > 0.0 && bv < 0.0) || (p0_n < 0.0 && bv > 0.0)) {
                    nodes++;
                    p0_n = bv;
                }
            }
        }
    }

    for (int i = i2p2; i >= 0; i--) p_out[i] *= pot->dr_drho2[i];
    double qo = (-4.0 * p_out[i2m2 - 1] + 30.0 * p_out[i2m2] - 120.0 * p_out[i2m]
                + 40.0 * p_out[i2] + 60.0 * p_out[i2p] - 6.0 * p_out[i2p2]) / (120.0 * pot->dr_drho[i2]);
    double po = p_out[i2];
    double po1 = p_out[i2p];

    /* 5. Amplitude (orbital.c:2806-2952) */
    int n_end = maxrp - 1;
    double z_asym = pot->residual_z - pot->ZPS[n_end];
    double az = fabs(z_asym);
    double mkl1 = (double)kappa * ((double)kappa + 1.0);
    double emin = pot->emin_amp * e;
    double dk = FAC2_EPS5 * e * sqrt(2.0 * e * (1.0 + 0.5 * FAC2_ALPHA2 * e));

    FAC2_AT(sc->dwork, 0) = pot->rad[n_end];
    FAC2_AT(sc->dwork1, 0) = FAC2_AT(sc->veff0, n_end);
    int i_ext;
    double r_ext = pot->rad[n_end];
    for (i_ext = 1; i_ext < maxrp; i_ext++) {
        r_ext = FAC2_AT(sc->dwork, i_ext - 1) * 1.05;
        FAC2_AT(sc->dwork, i_ext) = r_ext;
        double r2 = r_ext * r_ext, r3 = r2 * r_ext;
        double a = -z_asym / r_ext;
        double b = e - a;
        double xi = 1.0 + 0.5 * FAC2_ALPHA2 * b;
        double v1 = z_asym / r2;
        double wv = (-2.0 * v1 / r_ext + 0.75 * FAC2_ALPHA2 * v1 * v1 / xi - 2.0 * (double)kappa * v1 / r_ext) / (4.0 * xi);
        double ve = a + 0.5 * mkl1 / r2 - 0.5 * FAC2_ALPHA2 * (b * b - wv);
        if (e - ve < emin) ve = e - emin;
        FAC2_AT(sc->dwork1, i_ext) = ve;
        if (az / r2 < dk && mkl1 / r3 < dk) break;
    }
    if (i_ext >= maxrp) i_ext = maxrp - 1;
    double r0_ode = FAC2_AT(sc->dwork, i_ext);
    double w_init = 2.0 * (e - FAC2_AT(sc->dwork1, i_ext));
    double y0 = pow(w_init, -0.25);
    double y1 = 0.5 * (y0 / w_init) * (z_asym * (1.0 + FAC2_ALPHA2 * e) / (r0_ode * r0_ode)
                - (mkl1 - FAC2_ALPHA2 * z_asym * z_asym) / (r0_ode * r0_ode * r0_ode));

    for (int i = i_ext - 1; i >= 0; i--) {
        double r_tgt = FAC2_AT(sc->dwork, i);
        double w0_seg = FAC2_AT(sc->dwork1, i + 1) * r0_ode;
        double s_seg = (FAC2_AT(sc->dwork1, i) * r_tgt - w0_seg) / (r_tgt - r0_ode);
        fac2_milne_integrate_segment(&y0, &y1, r0_ode, r_tgt, w0_seg, s_seg, e);
        r0_ode = r_tgt;
    }
    p_out[n_end] = y0;
    for (int i = n_end - 1; i >= i2; i--) {
        double r_tgt = pot->rad[i];
        double v_prev = FAC2_AT(sc->veff0, i + 1);
        double v_curr = FAC2_AT(sc->veff0, i);
        double w0_seg = ((e - v_prev < emin) ? (e - emin) : v_prev) * r0_ode;
        double v_tgt  = ((e - v_curr < emin) ? (e - emin) : v_curr) * r_tgt;
        double s_seg = (v_tgt - w0_seg) / (r_tgt - r0_ode);
        fac2_milne_integrate_segment(&y0, &y1, r0_ode, r_tgt, w0_seg, s_seg, e);
        r0_ode = r_tgt;
        p_out[i] = y0;
    }
    double da = y1;

    /* 6. Phase matching & Phase() integration (orbital.c:2156-2180, 2954-2986) */
    double cs = p_out[i2] * qo - da * po;
    double si = po / p_out[i2];
    double dfact = 1.0 / sqrt(si * si + cs * cs);
    double phase0 = atan2(si, cs);
    if (phase0 < 0.0) phase0 += FAC2_TWO_PI;
    if (FAC2_ISODD(nodes)) {
        phase0 = (phase0 < FAC2_PI) ? (phase0 + FAC2_PI) : (phase0 - FAC2_PI);
        dfact = -dfact;
    }

    for (int i = i2; i < maxrp; i++) {
        double inv = 1.0 / p_out[i];
        FAC2_AT(sc->dwork, i) = inv * inv * pot->dr_drho[i];
    }
    p_out[i2 + 1] = phase0;
    for (int i = i2 + 3; i < maxrp; i += 2) {
        p_out[i] = p_out[i - 2] + (FAC2_AT(sc->dwork, i - 3) + 4.0 * FAC2_AT(sc->dwork, i - 2)
                                 + FAC2_AT(sc->dwork, i - 1)) * FAC2_ONETHIRD;
    }
    p_out[i2] = po;
    p_out[i2p] = po1;
    for (int i = 0; i < i2p2; i++) p_out[i] *= dfact;

    int ilast = i2p;
    int i1 = ilast + 1;

    /* 7. DiracSmall (orbital.c:2375-2739) for n == 0, i0 = 0, i2_ds = ilast */
    if (pot->flag == -1) {
        double amax = 0.0;
        for (int i = 0; i < i1; i++) {
            double b = fabs(p_out[i]);
            if (b > amax) amax = b;
        }
        int is = 0;
        for (is = 0; is < i1; is++) {
            if (fabs(p_out[is]) > 1.0e-30 * amax &&
                ((p_out[is] > 0.0 && p_out[is + 1] > 0.0) ||
                 (p_out[is] < 0.0 && p_out[is + 1] < 0.0))) {
                break;
            }
        }
        if (kappa < 0) {
            int imax = -1, irn = -1;
            for (int i = 0; i <= ilast; i++) {
                double xi = e - VT_k[i];
                FAC2_AT(sc->dwork3, i) = xi;
                double dw = 1.0 + xi * FAC2_ALPHA2 * 0.5;
                FAC2_AT(sc->dwork, i) = dw;
                p_out[i] = sqrt(dw) * p_out[i];
                if (irn < 0 && pot->rad[i] > pot->atom_rms0) irn = i - 1;
                if (irn > 0 && i >= irn && i >= is && imax < 0 &&
                    ((p_out[i - 1] > pot->wave_zero && p_out[i] < p_out[i - 1]) ||
                     (p_out[i - 1] < -pot->wave_zero && p_out[i] > p_out[i - 1]))) {
                    imax = i - 1;
                }
            }
            if (imax < 0) imax = ilast - 2;
            else {
                imax = fac2_imax(imax, irn);
                imax = fac2_imax(imax, is + 10);
                imax = fac2_imin(imax, ilast - 2);
            }
            double pdx = (double)(-kappa);
            if (pot->atom_z1 <= 0.0) {
                pdx = sqrt(pdx * pdx - FAC2_ALPHA2 * pot->atom_atomic_number);
            }
            double a_pow = pdx;
            int ii;
            for (ii = is; ii <= imax; ii++) {
                double av = log(p_out[ii + 1] / p_out[ii]) / log(pot->rad[ii + 1] / pot->rad[ii]);
                if (isnan(av)) continue;
                a_pow = av;
                if (fabs(p_out[ii]) > pot->wave_zero || fabs(av - pdx) < 1.0e-4 * pdx || av < pdx) break;
            }
            is = ii;
            double b_log = (p_out[is] > 0.0) ? (log(p_out[is]) - a_pow * log(pot->rad[is]))
                                             : (log(-p_out[is]) - a_pow * log(pot->rad[is]));
            for (int i = 0; i < is; i++) p_out[i] = b_log + a_pow * log(pot->rad[i]);
            double a1 = (pot->atom_z1 > 0.0) ? (1.0 + a_pow) : a_pow;
            for (int i = 0; i <= imax; i++) FAC2_AT(sc->dwork1, i) = a1 * log(pot->rad[i]);
            for (int i = 0; i <= imax; i++) {
                double xi = FAC2_AT(sc->dwork3, i);
                double dw2;
                if (i < is) {
                    dw2 = exp(p_out[i] - FAC2_AT(sc->dwork1, i)) * FAC2_ALPHA;
                    if (p_out[is] > 0.0) dw2 = -dw2;
                } else {
                    if (p_out[i] > 0.0) dw2 = -exp(log(p_out[i] * FAC2_ALPHA) - FAC2_AT(sc->dwork1, i));
                    else if (p_out[i] < 0.0) dw2 = exp(log(-p_out[i] * FAC2_ALPHA) - FAC2_AT(sc->dwork1, i));
                    else dw2 = 0.0;
                }
                FAC2_AT(sc->dwork2, i) = dw2 * xi * pot->dr_drho[i];
                FAC2_AT(sc->dwork3, i) = ((a1 - (double)kappa) / pot->rad[i]) * pot->dr_drho[i];
            }
            if (is > 0) {
                q_out[0] = exp(p_out[0] - FAC2_AT(sc->dwork1, 0)) * orb_bqp0;
                if (p_out[is] < 0.0) q_out[0] = -q_out[0];
            } else {
                q_out[0] = (p_out[0] / exp(FAC2_AT(sc->dwork1, 0))) * orb_bqp0;
            }
            for (int i = 1; i <= imax; i++) {
                double qv = 0.5 * (FAC2_AT(sc->dwork2, i - 1) + FAC2_AT(sc->dwork2, i))
                          + (1.0 - 0.5 * FAC2_AT(sc->dwork3, i - 1)) * q_out[i - 1];
                q_out[i] = qv / (1.0 + 0.5 * FAC2_AT(sc->dwork3, i));
            }
            for (int i = 0; i <= imax; i++) q_out[i] *= exp(FAC2_AT(sc->dwork1, i));
            for (int i = 0; i < is; i++) {
                double pv = exp(p_out[i]);
                p_out[i] = (p_out[is] < 0.0) ? -pv : pv;
            }
            if (imax < ilast) {
                double qa = q_out[imax];
                int ia = fac2_imax(0, imax - 2);
                for (int i = ia; i <= ilast; i++) {
                    FAC2_AT(sc->dwork2, i) = 1.0 / (24.0 * pot->dr_drho[i]);
                    FAC2_AT(sc->dwork1, i) = p_out[i];
                }
                for (int i = imax; i < i1; i++) {
                    double bv;
                    if (i == ia) {
                        bv = -50.0 * FAC2_AT(sc->dwork1, imax) + 96.0 * FAC2_AT(sc->dwork1, imax + 1)
                           - 72.0 * FAC2_AT(sc->dwork1, imax + 2) + 32.0 * FAC2_AT(sc->dwork1, imax + 3)
                           - 6.0 * FAC2_AT(sc->dwork1, imax + 4);
                    } else if (i == ia + 1) {
                        bv = -6.0 * FAC2_AT(sc->dwork1, imax) - 20.0 * FAC2_AT(sc->dwork1, imax + 1)
                           + 36.0 * FAC2_AT(sc->dwork1, imax + 2) - 12.0 * FAC2_AT(sc->dwork1, imax + 3)
                           + 2.0 * FAC2_AT(sc->dwork1, imax + 4);
                    } else if (i == ilast) {
                        bv = -(-50.0 * FAC2_AT(sc->dwork1, i) + 96.0 * FAC2_AT(sc->dwork1, i - 1)
                             - 72.0 * FAC2_AT(sc->dwork1, i - 2) + 32.0 * FAC2_AT(sc->dwork1, i - 3)
                             - 6.0 * FAC2_AT(sc->dwork1, i - 4));
                    } else if (i == ilast - 1) {
                        bv = -(-6.0 * FAC2_AT(sc->dwork1, i + 1) - 20.0 * FAC2_AT(sc->dwork1, i)
                             + 36.0 * FAC2_AT(sc->dwork1, i - 1) - 12.0 * FAC2_AT(sc->dwork1, i - 2)
                             + 2.0 * FAC2_AT(sc->dwork1, i - 3));
                    } else {
                        bv = 2.0 * (FAC2_AT(sc->dwork1, i - 2) - FAC2_AT(sc->dwork1, i + 2))
                           + 16.0 * (FAC2_AT(sc->dwork1, i + 1) - FAC2_AT(sc->dwork1, i - 1));
                    }
                    bv = bv * FAC2_AT(sc->dwork2, i) + FAC2_AT(sc->dwork1, i) * (double)kappa / pot->rad[i];
                    q_out[i] = (bv / (2.0 * FAC2_AT(sc->dwork, i))) * FAC2_ALPHA;
                }
                double scale_q = q_out[imax] / qa;
                for (int i = 0; i < imax; i++) q_out[i] *= scale_q;
            }
        } else { /* kappa > 0 */
            int imax = -1, irn = -1;
            for (int i = 0; i <= ilast; i++) {
                double dw = 1.0 + (e - VT_k[i]) * FAC2_ALPHA2 * 0.5;
                FAC2_AT(sc->dwork, i) = dw;
                p_out[i] = sqrt(dw) * p_out[i];
                FAC2_AT(sc->dwork2, i) = 1.0 / (24.0 * pot->dr_drho[i]);
                if (irn < 0 && pot->rad[i] > pot->atom_rms0) irn = i - 1;
                if (irn > 0 && i >= irn && i >= is && imax < 0 &&
                    ((p_out[i - 1] > pot->wave_zero && p_out[i] < p_out[i - 1]) ||
                     (p_out[i - 1] < -pot->wave_zero && p_out[i] > p_out[i - 1]))) {
                    imax = i - 1;
                }
            }
            if (imax < 0) imax = ilast - 2;
            else {
                imax = fac2_imax(imax, irn);
                imax = fac2_imax(imax, is + 10);
                imax = fac2_imin(imax, ilast - 2);
            }
            double pdx = (pot->atom_z1 > 0.0)
                ? (double)(kappa + 1)
                : sqrt((double)(kappa * kappa) - FAC2_ALPHA2 * pot->atom_atomic_number);
            double a_pow = pdx;
            int ii;
            for (ii = is; ii <= imax; ii++) {
                double av = log(p_out[ii + 1] / p_out[ii]) / log(pot->rad[ii + 1] / pot->rad[ii]);
                a_pow = av;
                if (fabs(p_out[ii]) > pot->wave_zero || fabs(av - pdx) < 1.0e-4 * pdx || av < pdx) break;
            }
            is = ii;
            double b_log = (p_out[is] > 0.0) ? (log(p_out[is]) - a_pow * log(pot->rad[is]))
                                             : (log(-p_out[is]) - a_pow * log(pot->rad[is]));
            for (int i = 0; i < is; i++) p_out[i] = b_log + a_pow * log(pot->rad[i]);
            for (int i = 0; i <= ilast; i++) {
                double d3 = a_pow * log(pot->rad[i] / (pot->rad[i] + pot->rad[imax]));
                FAC2_AT(sc->dwork3, i) = d3;
                if (i < is) {
                    double v = exp(p_out[i] - d3);
                    FAC2_AT(sc->dwork1, i) = (p_out[is] > 0.0) ? v : -v;
                } else {
                    if (p_out[i] > 0.0) FAC2_AT(sc->dwork1, i) = exp(log(p_out[i]) - d3);
                    else if (p_out[i] < 0.0) FAC2_AT(sc->dwork1, i) = -exp(log(-p_out[i]) - d3);
                    else FAC2_AT(sc->dwork1, i) = 0.0;
                }
            }
            for (int i = 0; i < is; i++) {
                double pv = exp(p_out[i]);
                p_out[i] = (p_out[is] < 0.0) ? -pv : pv;
            }
            double afs = log(FAC2_ALPHA);
            for (int i = 0; i < i1; i++) {
                double bv;
                if (i == 0) {
                    bv = -50.0 * FAC2_AT(sc->dwork1, 0) + 96.0 * FAC2_AT(sc->dwork1, 1)
                       - 72.0 * FAC2_AT(sc->dwork1, 2) + 32.0 * FAC2_AT(sc->dwork1, 3)
                       - 6.0 * FAC2_AT(sc->dwork1, 4);
                } else if (i == 1) {
                    bv = -6.0 * FAC2_AT(sc->dwork1, 0) - 20.0 * FAC2_AT(sc->dwork1, 1)
                       + 36.0 * FAC2_AT(sc->dwork1, 2) - 12.0 * FAC2_AT(sc->dwork1, 3)
                       + 2.0 * FAC2_AT(sc->dwork1, 4);
                } else if (i == ilast) {
                    bv = -(-50.0 * FAC2_AT(sc->dwork1, i) + 96.0 * FAC2_AT(sc->dwork1, i - 1)
                         - 72.0 * FAC2_AT(sc->dwork1, i - 2) + 32.0 * FAC2_AT(sc->dwork1, i - 3)
                         - 6.0 * FAC2_AT(sc->dwork1, i - 4));
                } else if (i == ilast - 1) {
                    bv = -(-6.0 * FAC2_AT(sc->dwork1, i + 1) - 20.0 * FAC2_AT(sc->dwork1, i)
                         + 36.0 * FAC2_AT(sc->dwork1, i - 1) - 12.0 * FAC2_AT(sc->dwork1, i - 2)
                         + 2.0 * FAC2_AT(sc->dwork1, i - 3));
                } else {
                    bv = 2.0 * (FAC2_AT(sc->dwork1, i - 2) - FAC2_AT(sc->dwork1, i + 2))
                       + 16.0 * (FAC2_AT(sc->dwork1, i + 1) - FAC2_AT(sc->dwork1, i - 1));
                }
                bv *= FAC2_AT(sc->dwork2, i);
                double c_term = a_pow * pot->rad[imax] / (pot->rad[imax] + pot->rad[i]) + (double)kappa;
                bv = (bv + FAC2_AT(sc->dwork1, i) * c_term / pot->rad[i]) / (2.0 * FAC2_AT(sc->dwork, i));
                if (bv > 0.0) q_out[i] = exp(log(bv) + afs + FAC2_AT(sc->dwork3, i));
                else if (bv < 0.0) q_out[i] = -exp(log(-bv) + afs + FAC2_AT(sc->dwork3, i));
                else q_out[i] = 0.0;
            }
        }

        /* Outer phase-amplitude region: i = i1, i1+2, ... */
        for (int i = i1; i < maxrp; i += 2) {
            double dw = 1.0 + (e - VT_k[i]) * FAC2_ALPHA2 * 0.5;
            FAC2_AT(sc->dwork, i) = dw;
            FAC2_AT(sc->dwork1, i) = sqrt(dw) * p_out[i];
            FAC2_AT(sc->dwork2, i) = 0.25 / pot->dr_drho[i];
        }
        for (int i = i1; i < maxrp; i += 2) {
            double bv;
            if (i == i1) {
                bv = -3.0 * FAC2_AT(sc->dwork1, i) + 4.0 * FAC2_AT(sc->dwork1, i + 2) - FAC2_AT(sc->dwork1, i + 4);
            } else if (i == maxrp - 2) {
                bv = -(-3.0 * FAC2_AT(sc->dwork1, i) + 4.0 * FAC2_AT(sc->dwork1, i - 2) - FAC2_AT(sc->dwork1, i - 4));
            } else {
                bv = FAC2_AT(sc->dwork1, i + 2) - FAC2_AT(sc->dwork1, i - 2);
            }
            bv = bv * FAC2_AT(sc->dwork2, i) + FAC2_AT(sc->dwork1, i) * (double)kappa / pot->rad[i];
            double av = FAC2_AT(sc->dwork1, i) / (p_out[i] * p_out[i]);
            p_out[i] = FAC2_AT(sc->dwork1, i);
            q_out[i] = FAC2_ALPHA * av / (2.0 * FAC2_AT(sc->dwork, i));
            q_out[i + 1] = FAC2_ALPHA * bv / (2.0 * FAC2_AT(sc->dwork, i));
        }
        double be = FAC2_ALPHA2 * e;
        *qr_norm_out = sqrt((1.0 + be) / (1.0 + 0.5 * be));
    } else {
        *qr_norm_out = 1.0;
    }
    *ilast_out = ilast;
    *kv_out = kv;
}

/* ============================================================================
 * 5. Born GOS Cross-Section Integrator (excitation.c:782-937)
 * ============================================================================ */

static inline FAC2_HD double fac2_born_form_factor_k(double q, const Fac2BornFormView *bf) {
    if (bf->bnk < 0) return 1.0;
    if (bf->nk == 0) {
        double a = 1.0 / (1.0 + 0.25 * q * q);
        a *= a;
        return (bf->te > 0.0) ? (1.0 - a * a) : ((1.0 - a) * (1.0 - a));
    }
    if (q <= bf->k[0]) return bf->fk[0];
    if (q >= bf->k[bf->nk - 1]) return bf->fk[bf->nk - 1];
    double lq = log(q), r = 1.0;
    fac2_uvip3p_np3_strided(bf->nk, bf->logk, bf->fk, 1, 1, &lq, 1, &r, 1);
    return r;
}

static inline FAC2_HD void fac2_interpolate_gos(
    const double *x, const double *g, int ni, const double *xi, double *gi
) {
    fac2_uvip3p_np3_strided(FAC2_NGOSK, x, g, 1, ni, xi, 1, gi, 1);
    for (int t = 0; t < ni; t++) {
        if (xi[t] < x[0]) gi[t] = g[0];
        else break;
    }
    for (int t = ni - 1; t >= 0; t--) {
        if (xi[t] > x[FAC2_NGOSK - 1]) gi[t] = 0.0;
        else break;
    }
}

/* Exact match to CERadialQkBorn (excitation.c:827-937) */
static inline FAC2_HD int fac2_ce_radial_qk_born(
    int j0, int m0, int j1, int m1,
    int j2, int m2, int j3, int m3,
    int k,
    const double *g1, const double *x1,
    const double *g2, const double *x2,
    const Fac2BornFormView *bf,
    const double *ln_fact,
    double te, double e1, int mb,
    double *qk_out
) {
    int ko2 = k / 2;
    int ty = ko2;
    *qk_out = 0.0;
    if (!fac2_triangle(j0, k, j1)) return -1;
    if (FAC2_ISODD((m0 + m1 + k) / 2)) ty = -1;
    if (!fac2_triangle(j2, k, j3)) return -1;
    if (FAC2_ISODD((m2 + m3 + k) / 2)) ty = -1;
    if (ty < 0) return -1;

    double r = fac2_reduced_cl(j0, k, j1, ln_fact) * fac2_reduced_cl(j2, k, j3, ln_fact);
    r *= (k + 1.0) * (k + 1.0);

    double bte = bf->bte, bms = bf->bms;
    double c0 = e1 + (te + bte) / bms;
    double c1 = e1;
    double a0 = 1.0, a1 = 1.0;
    if (mb <= 0) {
        a0 = 1.0 + 0.5 * FAC2_ALPHA2 * c0;
        a1 = 1.0 + 0.5 * FAC2_ALPHA2 * e1;
        c0 = 2.0 * c0 * a0;
        c1 = 2.0 * e1 * a1;
    } else {
        c0 = 2.0 * c0;
        c1 = 2.0 * e1;
    }
    c0 = bms * sqrt(c0);
    c1 = bms * sqrt(c1);

    double kint[FAC2_NKINT], log_kint[FAC2_NKINT];
    double gos1[FAC2_NKINT], gos2[FAC2_NKINT], gosint[FAC2_NKINT];
    int nk1 = FAC2_NKINT - 1;
    kint[0] = c0 - c1;
    kint[nk1] = c0 + c1;
    log_kint[0] = log(kint[0]);
    log_kint[nk1] = log(kint[nk1]);
    double xmax = fac2_dmin(x1[FAC2_NGOSK - 1], x2[FAC2_NGOSK - 1]);
    if (xmax < log_kint[nk1] && xmax > log_kint[0]) {
        log_kint[nk1] = xmax;
        kint[nk1] = exp(xmax);
    }
    double dk = (log_kint[nk1] - log_kint[0]) / (double)nk1;
    for (int t = 1; t < nk1; t++) {
        log_kint[t] = log_kint[t - 1] + dk;
        kint[t] = exp(log_kint[t]);
    }

    fac2_interpolate_gos(x1, g1, FAC2_NKINT, log_kint, gos1);
    fac2_interpolate_gos(x2, g2, FAC2_NKINT, log_kint, gos2);

    for (int t = 0; t < FAC2_NKINT; t++) {
        gosint[t] = r * gos1[t] * gos2[t];
    }
    if (mb <= 0) {
        double a = a0 * a1;
        double d = 0.25 * FAC2_ALPHA2 / a;
        double x = (c0 / bms) * (c1 / bms);
        double x2d2 = (x * x) * (d * d);
        for (int t = 0; t < FAC2_NKINT; t++) {
            double c = 0.5 * (c0 * c0 + c1 * c1 - kint[t] * kint[t]);
            double h = 1.0 - c / (c0 * c1);
            c /= (bms * bms);
            c = 1.0 + d * c;
            c *= c;
            gosint[t] *= a * (c + h * x2d2);
        }
    }
    if (bf->bnk >= 0) {
        for (int t = 0; t < FAC2_NKINT; t++) {
            gosint[t] *= fac2_born_form_factor_k(kint[t], bf);
        }
    }
    *qk_out = dk * fac2_simpson_contig(gosint, 0, FAC2_NKINT - 1);
    return ty;
}

/* Precomputes SCALEXY + Akima cubic spline coefficients for one FAC2_NGOSK=256 GOS table.
 * Layout: sp_out has FAC2_NGOSK * 8 doubles:
 *   For idx in 0..254 (interval [x[idx], x[idx+1]), iint = idx + 1):
 *     sp_out[idx*8 + 0..7] = { xt1, an0, xtj, an1, a0, a1, a2, a3 }
 *   Slot 255 (sp_out[255*8 + 0..7]):
 *     { g[0], val_at_x_last, x[0], x[255], 0, 0, 0, 0 }
 * Exact 0-ULP match to fac2_interpolate_gos! */
#define FAC2_GOS_SPLINE_STRIDE (FAC2_NGOSK * 8)

static inline FAC2_HD void fac2_precompute_gos_spline(
    const double *x, const double *g, double *sp_out
) {
    const int nd = FAC2_NGOSK;
    const int ndt = 8;
    double xt[8] = {0.0}, yt[8] = {0.0}, an[2] = {1.0, 1.0};
    #define XT1_G(k) xt[(k) - 1]
    #define YT1_G(k) yt[(k) - 1]

    for (int iint = 1; iint < nd; iint++) {
        int ii0, jint;
        if (iint > 3) { ii0 = iint - 3; jint = 4; }
        else { ii0 = 1; jint = iint; }
        int ii1 = ii0 + 7;
        if (ii1 > nd) {
            jint = jint + (ii1 - nd);
            ii1 = nd;
            ii0 = nd - 7;
        }
        fac2_scalexy_strided(an, xt, yt, ii0, ii1, x, g, 1);

        double yp0 = 0.0, yp1 = 0.0;
        for (int iept = 1; iept <= 2; iept++) {
            int id0 = jint + iept - 1;
            double lx0 = XT1_G(id0), ly0 = YT1_G(id0);
            double smpef = 0.0, smwtf = 0.0, smpei = 0.0, smwti = 0.0;
            int id1 = id0 - 3, id2 = id0 - 2, id3 = id0 - 1;
            for (int ipe = 1; ipe <= 4; ipe++) {
                if (ipe == 1) { id1 = id0 - 3; id2 = id0 - 2; id3 = id0 - 1; }
                else if (ipe == 2) { id1 = id0 + 1; }
                else if (ipe == 3) { id2 = id0 + 2; }
                else { id3 = id0 + 3; }
                if (id1 < 1 || id2 < 1 || id3 < 1 || id1 > ndt || id2 > ndt || id3 > ndt) continue;
                double x1 = XT1_G(id1) - lx0, x2 = XT1_G(id2) - lx0, x3 = XT1_G(id3) - lx0;
                double y1 = YT1_G(id1) - ly0, y2 = YT1_G(id2) - ly0, y3 = YT1_G(id3) - ly0;
                double xdlt = x1 * x2 * x3 * (x2 - x1) * (x3 - x2) * (x3 - x1);
                double pe = ((x2 * x3) * (x2 * x3) * (x3 - x2) * y1
                           + (x3 * x1) * (x3 * x1) * (x1 - x3) * y2
                           + (x1 * x2) * (x1 * x2) * (x2 - x1) * y3) / xdlt;
                double sx = x1 + x2 + x3;
                double sy = y1 + y2 + y3;
                double sxx = x1 * x1 + x2 * x2 + x3 * x3;
                double sxy = x1 * y1 + x2 * y2 + x3 * y3;
                double dnm = 4.0 * sxx - sx * sx;
                double b0 = (sxx * sy - sx * sxy) / dnm;
                double b1 = (4.0 * sxy - sx * sy) / dnm;
                double dy0 = -b0;
                double dy1 = y1 - (b0 + b1 * x1);
                double dy2 = y2 - (b0 + b1 * x2);
                double dy3 = y3 - (b0 + b1 * x3);
                double vol = dy0 * dy0 + dy1 * dy1 + dy2 * dy2 + dy3 * dy3;
                double epsln = (YT1_G(id0) * YT1_G(id0) + YT1_G(id1) * YT1_G(id1)
                              + YT1_G(id2) * YT1_G(id2) + YT1_G(id3) * YT1_G(id3)) * 1.0e-12;
                if (vol > epsln && vol * sxx > 1.0e-300) {
                    double wt = 1.0 / (vol * sxx);
                    smpef += pe * wt;
                    smwtf += wt;
                } else {
                    smpei += pe;
                    smwti += 1.0;
                }
            }
            double yp = (smwti < 0.5) ? (smpef / smwtf) : (smpei / smwti);
            if (iept == 1) yp0 = yp;
            else yp1 = yp;
        }
        double dx = XT1_G(jint + 1) - XT1_G(jint);
        double dy = YT1_G(jint + 1) - YT1_G(jint);
        double a0 = YT1_G(jint);
        double a1 = yp0;
        yp1 = yp1 - yp0;
        yp0 = yp0 - dy / dx;
        double a2 = -(3.0 * yp0 + yp1) / dx;
        double a3 = (2.0 * yp0 + yp1) / (dx * dx);

        double *dst = sp_out + (size_t)(iint - 1) * 8;
        dst[0] = XT1_G(1);
        dst[1] = an[0];
        dst[2] = XT1_G(jint);
        dst[3] = an[1];
        dst[4] = a0;
        dst[5] = a1;
        dst[6] = a2;
        dst[7] = a3;
    }

    /* Exact endpoint value at xii_raw == x[nd - 1] (iint == nd in uvip3p) */
    fac2_scalexy_strided(an, xt, yt, nd - 7, nd, x, g, 1);
    double x0_e = XT1_G(ndt), y0_e = YT1_G(ndt);
    double x1_e = XT1_G(ndt - 1) - x0_e, y1_e = YT1_G(ndt - 1) - y0_e;
    double x2_e = XT1_G(ndt - 2) - x0_e, y2_e = YT1_G(ndt - 2) - y0_e;
    double x3_e = XT1_G(ndt - 3) - x0_e, y3_e = YT1_G(ndt - 3) - y0_e;
    double xdlt_e = x1_e * x2_e * x3_e * (x2_e - x1_e) * (x3_e - x2_e) * (x3_e - x1_e);
    double a1_e = ((x2_e * x3_e) * (x2_e * x3_e) * (x3_e - x2_e) * y1_e
                 + (x3_e * x1_e) * (x3_e * x1_e) * (x1_e - x3_e) * y2_e
                 + (x1_e * x2_e) * (x1_e * x2_e) * (x2_e - x1_e) * y3_e) / xdlt_e;
    double xii_last = XT1_G(1) + (x[nd - 1] - XT1_G(1)) * an[0];
    double val_at_last = (y0_e + a1_e * (xii_last - x0_e)) * an[1];

    double *meta = sp_out + (size_t)(nd - 1) * 8;
    meta[0] = g[0];
    meta[1] = val_at_last;
    meta[2] = x[0];
    meta[3] = x[nd - 1];
    meta[4] = 0.0; meta[5] = 0.0; meta[6] = 0.0; meta[7] = 0.0;

    #undef XT1_G
    #undef YT1_G
}

static inline FAC2_HD double fac2_eval_gos_spline(
    const double *x, const double *sp, double xii_raw, int *idx_hint
) {
    const double *meta = sp + (size_t)(FAC2_NGOSK - 1) * 8;
    if (xii_raw <= meta[2]) return meta[0];
    if (xii_raw > meta[3]) return 0.0;
    if (xii_raw >= meta[3]) return meta[1];

    int idx = *idx_hint;
    if (idx < 0 || idx >= FAC2_NGOSK - 1 || xii_raw < x[idx]) {
        int idmn = 1, idmx = FAC2_NGOSK;
        int idmd = (idmn + idmx) / 2;
        while (idmd > idmn) {
            if (xii_raw >= x[idmd - 1]) idmn = idmd;
            else idmx = idmd;
            idmd = (idmn + idmx) / 2;
        }
        idx = idmd - 1;
    } else {
        while (idx < FAC2_NGOSK - 2 && xii_raw >= x[idx + 1]) {
            idx++;
        }
    }
    *idx_hint = idx;
    const double *c = sp + (size_t)idx * 8;
    double xii = c[0] + (xii_raw - c[0]) * c[1];
    double xx = xii - c[2];
    return (c[4] + xx * (c[5] + xx * (c[6] + xx * c[7]))) * c[3];
}

/* Zero-stack streaming CERadialQkBorn using precomputed Akima GOS splines (0 double[256] arrays!). */
static inline FAC2_HD int fac2_ce_radial_qk_born_fast(
    int j0, int m0, int j1, int m1,
    int j2, int m2, int j3, int m3,
    int k,
    const double *x1, const double *sp1,
    const double *x2, const double *sp2,
    const Fac2BornFormView *bf,
    const double *ln_fact,
    double te, double e1, int mb,
    double *qk_out
) {
    int ko2 = k / 2;
    int ty = ko2;
    *qk_out = 0.0;
    if (!fac2_triangle(j0, k, j1)) return -1;
    if (FAC2_ISODD((m0 + m1 + k) / 2)) ty = -1;
    if (!fac2_triangle(j2, k, j3)) return -1;
    if (FAC2_ISODD((m2 + m3 + k) / 2)) ty = -1;
    if (ty < 0) return -1;

    double r = fac2_reduced_cl(j0, k, j1, ln_fact) * fac2_reduced_cl(j2, k, j3, ln_fact);
    r *= (k + 1.0) * (k + 1.0);

    double bte = bf->bte, bms = bf->bms;
    double c0 = e1 + (te + bte) / bms;
    double c1 = e1;
    double a0 = 1.0, a1 = 1.0;
    if (mb <= 0) {
        a0 = 1.0 + 0.5 * FAC2_ALPHA2 * c0;
        a1 = 1.0 + 0.5 * FAC2_ALPHA2 * e1;
        c0 = 2.0 * c0 * a0;
        c1 = 2.0 * e1 * a1;
    } else {
        c0 = 2.0 * c0;
        c1 = 2.0 * e1;
    }
    c0 = bms * sqrt(c0);
    c1 = bms * sqrt(c1);

    int nk1 = FAC2_NKINT - 1;
    double kint_0 = c0 - c1;
    double kint_last = c0 + c1;
    double lk_0 = log(kint_0);
    double lk_last = log(kint_last);
    double xmax = fac2_dmin(x1[FAC2_NGOSK - 1], x2[FAC2_NGOSK - 1]);
    if (xmax < lk_last && xmax > lk_0) {
        lk_last = xmax;
        kint_last = exp(xmax);
    }
    double dk = (lk_last - lk_0) / (double)nk1;

    double rel_a = a0 * a1;
    double rel_d = (mb <= 0) ? (0.25 * FAC2_ALPHA2 / rel_a) : 0.0;
    double rel_x = (mb <= 0) ? ((c0 / bms) * (c1 / bms)) : 0.0;
    double rel_x2d2 = (rel_x * rel_x) * (rel_d * rel_d);
    double c0_sq_p_c1_sq = c0 * c0 + c1 * c1;
    double c0_c1 = c0 * c1;
    double bms_sq = bms * bms;

    int idx1 = 0, idx2 = 0;
    double lk = lk_0;
    double sum_odd = 0.0, sum_even = 0.0;
    double f_0 = 0.0, f_254 = 0.0, f_255 = 0.0;

    for (int t = 0; t < FAC2_NKINT; t++) {
        double kv;
        if (t == 0) {
            lk = lk_0;
            kv = kint_0;
        } else if (t == nk1) {
            lk = lk_last;
            kv = kint_last;
        } else {
            lk += dk;
            kv = exp(lk);
        }

        double g1v = fac2_eval_gos_spline(x1, sp1, lk, &idx1);
        double g2v = fac2_eval_gos_spline(x2, sp2, lk, &idx2);
        double fv = r * g1v * g2v;

        if (mb <= 0) {
            double c = 0.5 * (c0_sq_p_c1_sq - kv * kv);
            double h = 1.0 - c / c0_c1;
            c /= bms_sq;
            c = 1.0 + rel_d * c;
            c *= c;
            fv *= rel_a * (c + h * rel_x2d2);
        }
        if (bf->bnk >= 0) {
            fv *= fac2_born_form_factor_k(kv, bf);
        }

        if (t == 0) {
            f_0 = fv;
        } else if (t == nk1 - 1) {
            f_254 = fv;
        } else if (t == nk1) {
            f_255 = fv;
        } else if (FAC2_ISODD(t)) {
            sum_odd += fv;
        } else {
            sum_even += fv;
        }
    }

    double b = f_0 + 4.0 * sum_odd + 2.0 * sum_even + f_254;
    b /= 3.0;
    b += 0.5 * (f_254 + f_255);
    *qk_out = dk * b;
    return ty;
}

/* ============================================================================
 * 6. Shared Key Packing & Lookup Helpers (used by _bridge.c & _radial_cuda.cu)
 * ============================================================================ */

static inline FAC2_HD int fac2_km_to_idx(int km) {
    return (km < 0) ? (-2 * km - 2) : (2 * km - 1);
}

/* Direct Slater key: bb_slot (16b) | kf_lo (20b) | kf_hi (20b) | mode_bit (1b) = 57 bits */
static inline FAC2_HD uint64_t fac2_pack_ce_dkey(
    int bb_slot, int kf0, int kf1, int mode_bit
) {
    int a = (kf0 <= kf1) ? kf0 : kf1;
    int b = (kf0 <= kf1) ? kf1 : kf0;
    return (((uint64_t)(uint32_t)bb_slot) << 41)
         | (((uint64_t)(uint32_t)a) << 21)
         | (((uint64_t)(uint32_t)b) << 1)
         | ((uint64_t)(uint32_t)(mode_bit & 1));
}

/* Canonicalize exchange Slater (b0, b1, kf0, kf1) under particle swap (b0, kf1) <-> (b1, kf0) */
static inline FAC2_HD void fac2_canon_ce_ex(int *b0, int *b1, int *kf0, int *kf1) {
    if (*b0 > *b1 || (*b0 == *b1 && *kf1 > *kf0)) {
        int tb = *b0; *b0 = *b1; *b1 = tb;
        int tf = *kf0; *kf0 = *kf1; *kf1 = tf;
    }
}

/* Exchange Slater key: b0 (10b) | b1 (10b) | kf0 (17b) | kf1 (17b) | t_half (6b) | mode_bit (1b) = 61 bits */
static inline FAC2_HD uint64_t fac2_pack_ce_ekey(
    int b0, int b1, int kf0, int kf1, int t_half, int mode_bit
) {
    fac2_canon_ce_ex(&b0, &b1, &kf0, &kf1);
    return (((uint64_t)(uint32_t)b0) << 51)
         | (((uint64_t)(uint32_t)b1) << 41)
         | (((uint64_t)(uint32_t)kf0) << 24)
         | (((uint64_t)(uint32_t)kf1) << 7)
         | (((uint64_t)(uint32_t)t_half) << 1)
         | ((uint64_t)(uint32_t)(mode_bit & 1));
}

static inline FAC2_HD int64_t fac2_bsearch_u64(const uint64_t *arr, int64_t n, uint64_t key) {
    int64_t lo = 0, hi = n - 1;
    while (lo <= hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        uint64_t v = arr[mid];
        if (v == key) return mid;
        if (v < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

/* ============================================================================
 * 8. Spherical Bessel BESLJN & Relativistic MultipoleRadialFR (besljn.f, radial.c)
 * ============================================================================ */

/* Exact translation of fac/coul/besljn.f:1-228 */
static inline FAC2_HD double fac2_besljn(int jy, int n, double x) {
    if (x < 0.0) return 0.0;
    int im = 0;
    if (jy > 2) {
        jy -= 2;
        im = 1;
    }
    int nl, iph;
    if (jy == 2) {
        nl = -n - 1;
        iph = 2 * (fac2_iabs(n) % 2) - 1;
    } else {
        nl = n;
        iph = 1;
    }
    double x2 = x * x;

    if (nl >= 0) {
        if (x > 1.0 * (double)nl) {
            /* Forward recurrence (besljn.f:125-148) */
            double xi = 1.0 / x;
            double f3 = xi * sin(x);
            if (nl != 0) {
                double f2 = f3;
                f3 = xi * (f2 - cos(x));
                if (nl != 1) {
                    int ip = 1;
                    for (int i = 2; i <= nl; i++) {
                        double f1 = f2;
                        f2 = f3;
                        ip += 2;
                        f3 = (double)ip * xi * f2 - f1;
                    }
                }
            }
            double res = (double)iph * f3;
            if (im == 1) {
                double f1 = 1.0;
                int ip = 1;
                if (nl != 0) {
                    for (int i = 1; i <= nl; i++) {
                        ip += 2;
                        f1 = f1 * x / (double)ip;
                    }
                }
                res = (1.0 - res / f1) / x2;
            }
            return res;
        }
        if (x2 > (double)(nl + nl) + 3.0) {
            /* Miller backward recurrence (besljn.f:83-122) */
            double xi = 1.0 / x;
            double f1, f2 = 0.0, f3 = 1.0e-35;
            int ip = 2 * (nl + 31) + 3;
            for (int i = 1; i <= 31; i++) {
                f1 = f2;
                f2 = f3;
                ip -= 2;
                f3 = (double)ip * xi * f2 - f1;
                if (fabs(f3) > 1.0e30) {
                    f2 = f2 / f3;
                    f3 = 1.0;
                }
            }
            double res = 1.0;
            f2 = f2 / f3;
            f3 = 1.0;
            for (int i = 1; i <= nl; i++) {
                f1 = f2;
                f2 = f3;
                ip -= 2;
                f3 = (double)ip * xi * f2 - f1;
                if (fabs(f3) > 1.0e30) {
                    res = res / f3;
                    f2 = f2 / f3;
                    f3 = 1.0;
                }
            }
            res = (double)iph * xi * sin(x) * res / f3;
            if (im == 1) {
                f1 = 1.0;
                ip = 1;
                if (nl != 0) {
                    for (int i = 1; i <= nl; i++) {
                        ip += 2;
                        f1 = f1 * x / (double)ip;
                    }
                }
                res = (1.0 - res / f1) / x2;
            }
            return res;
        }
        /* Power series for small arguments and positive orders (besljn.f:50-80) */
        double f1 = 1.0;
        int ip = 1;
        if (nl != 0) {
            for (int i = 1; i <= nl; i++) {
                ip += 2;
                f1 = f1 * x / (double)ip;
            }
        }
        double xi = 0.5 * x2;
        double res;
        if (im == 0) {
            res = 1.0;
        } else {
            if (xi < (double)1.0e-20f) {
                return 1.0 / (double)(ip + 2);
            }
            res = 0.0;
        }
        double ps = 1.0;
        for (int i = 1; i <= 500; i++) {
            ip += 2;
            ps = -ps * xi / (double)(i * ip);
            res += ps;
            if (fabs(ps) < 1.0e-18 * fabs(res)) break;
        }
        if (im == 0) {
            res = (double)iph * f1 * res;
        } else {
            res = -res / x2;
        }
        return res;
    }

    /* Negative orders (besljn.f:151-227) */
    nl = fac2_iabs(nl);
    double xi = x2;
    double f1_thr = (n > 0) ? ((double)0.1f * (double)(2 * n - 1)) : (double)0.1f;
    if (n != 0 && xi <= f1_thr) {
        double f1 = 0.0;
        if (im == 0) {
            f1 = 1.0 / xi;
            int ip = 1;
            for (int i = 1; i <= n - 1; i++) {
                ip += 2;
                f1 = f1 * (double)ip / x;
            }
            f1 = -f1;
        }
        xi = 0.5 * xi;
        double res;
        if (im == 0) {
            res = 1.0;
        } else {
            if (xi < (double)1.0e-20f) {
                return 1.0 / (double)(1 - 2 * n);
            }
            res = 0.0;
        }
        double ps = 1.0;
        int ip = -1 - 2 * n;
        for (int i = 1; i <= 100; i++) {
            ip += 2;
            ps = -ps * xi / (double)(i * ip);
            res += ps;
            if (fabs(ps) < 1.0e-18 * fabs(res)) break;
        }
        if (im == 0) {
            res = f1 * res;
        } else {
            res = -res / x2;
        }
        return res;
    }

    xi = 1.0 / x;
    double f3 = xi * sin(x);
    double f2 = xi * (f3 - cos(x));
    int ip = 3;
    for (int i = 1; i <= nl; i++) {
        double f1 = f2;
        f2 = f3;
        ip -= 2;
        f3 = (double)ip * xi * f2 - f1;
        if (fabs(f3) > 1.0e35) {
            return -1.0e35;
        }
    }
    double res = (double)iph * f3;
    if (im == 1) {
        double f1 = 1.0 / x2;
        int ip2 = 1;
        for (int i = 1; i <= n - 1; i++) {
            ip2 += 2;
            f1 = f1 * (double)ip2 / x;
        }
        f1 = -f1;
        res = (1.0 - res / f1) / x2;
    }
    return res;
}

/* Exact translation of InterpolateMultipole (radial.c:8796-8815) */
static inline FAC2_HD double fac2_interpolate_multipole(
    double aw, int n, const double *x, const double *y
) {
    if (n <= 1) return y[0];
    if (aw <= x[0]) return y[0];
    if (aw >= x[n - 1]) return y[n - 1];
    double r = 0.0;
    fac2_uvip3p_np3_strided(n, x, y, 1, 1, &aw, 1, &r, 1);
    return r;
}

/* Exact translation of MultipoleRadialFRGrid (radial.c:8165-8347) */
static inline FAC2_HD void fac2_multipole_radial_fr_grid(
    const Fac2PotView *pot, const Fac2IntScratch *sc,
    int m, int same_orb,
    const Fac2OrbView *orb1, const Fac2OrbView *orb2,
    int gauge, int n_aw, const double *awgrid, int is_uta_aw,
    const double *ln_fact,
    double *pt
) {
    if (m == 0 || n_aw <= 0) return;
    int am = (m >= 0) ? m : (-m);
    int kappa1 = orb1->kappa;
    int kappa2 = orb2->kappa;
    double rcl = fac2_reduced_cl(
        fac2_get_j_from_kappa(kappa1), 2 * am, fac2_get_j_from_kappa(kappa2), ln_fact
    );
    if (fabs(rcl) < FAC2_EPS10) {
        for (int i = 0; i < n_aw; i++) pt[i] = 0.0;
        return;
    }

    double ef = 0.0;
    if (orb1->n == 0 || orb2->n == 0) {
        ef = (orb1->energy > orb2->energy) ? orb1->energy : orb2->energy;
        if (ef > 0.0) ef *= FAC2_ALPHA;
        else ef = 0.0;
    }

    int npts = pot->maxrp - 1;
    if (orb1->n > 0 && orb1->ilast < npts) npts = orb1->ilast;
    if (orb2->n > 0 && orb2->ilast < npts) npts = orb2->ilast;
    int r_lim = fac2_imin(npts + 4, pot->maxrp);

    size_t stride = sc->stride;
    double *yk_b = sc->yk_f;
    double *zk_b = sc->yk_zk;

    for (int i = 0; i < n_aw; i++) {
        double r = 0.0;
        pt[i] = 0.0;
        double a;
        if (is_uta_aw) {
            a = fabs(orb1->energy - orb2->energy) * FAC2_ALPHA;
        } else {
            a = awgrid[i];
            if (ef > 0.0) a += ef;
        }
        if (m > 0) {
            int t = kappa1 + kappa2;
            if (t) {
                for (int j = 0; j <= npts; j++) {
                    FAC2_AT(yk_b, j) = fac2_besljn(1, m, a * pot->rad[j]);
                }
                if (npts + 1 < sc->slot_len) FAC2_AT(yk_b, npts + 1) = 0.0;
                fac2_integrate_fast_scalar(pot, sc, yk_b, stride, orb1, orb2, 4, &r, r_lim);
                r *= (double)t;
                r *= (2.0 * m + 1.0) / sqrt((double)m * (m + 1.0));
                if (m < FAC2_MMFR) r /= pow(a, (double)m);
                pt[i] = r * rcl;
            }
        } else {
            if (gauge == FAC2_G_COULOMB) {
                int t = kappa1 - kappa2;
                double q = sqrt((double)am / (am + 1.0));
                for (int j = 0; j <= npts; j++) {
                    double x = a * pot->rad[j];
                    FAC2_AT(yk_b, j) = fac2_besljn(1, am + 1, x);
                    FAC2_AT(zk_b, j) = fac2_besljn(1, am - 1, x);
                }
                if (npts + 1 < sc->slot_len) {
                    FAC2_AT(yk_b, npts + 1) = 0.0;
                    FAC2_AT(zk_b, npts + 1) = 0.0;
                }
                double rp = 0.0;
                if (t) {
                    double ip = 0.0, ipm = 0.0;
                    fac2_integrate_fast_scalar(pot, sc, yk_b, stride, orb1, orb2, 4, &ip, r_lim);
                    fac2_integrate_fast_scalar(pot, sc, zk_b, stride, orb1, orb2, 4, &ipm, r_lim);
                    r = (double)t * ip * q - (double)t * ipm / q;
                }
                if (!same_orb) {
                    double im = 0.0, imm = 0.0;
                    fac2_integrate_fast_scalar(pot, sc, yk_b, stride, orb1, orb2, 5, &im, r_lim);
                    fac2_integrate_fast_scalar(pot, sc, zk_b, stride, orb1, orb2, 5, &imm, r_lim);
                    rp = (am + 1.0) * im * q + (double)am * imm / q;
                }
                r += rp;
                if (am > 1) {
                    if (am < FAC2_MMFR) r /= pow(a, (double)(am - 1));
                    else r *= a;
                }
                pt[i] = r * rcl;
            } else if (gauge == FAC2_G_BABUSHKIN) {
                int t = kappa1 - kappa2;
                for (int j = 0; j <= npts; j++) {
                    double x = a * pot->rad[j];
                    FAC2_AT(yk_b, j) = fac2_besljn(1, am + 1, x);
                    FAC2_AT(zk_b, j) = fac2_besljn(1, am, x);
                }
                if (npts + 1 < sc->slot_len) {
                    FAC2_AT(yk_b, npts + 1) = 0.0;
                    FAC2_AT(zk_b, npts + 1) = 0.0;
                }
                if (t) {
                    double ip = 0.0;
                    fac2_integrate_fast_scalar(pot, sc, yk_b, stride, orb1, orb2, 4, &ip, r_lim);
                    r = (double)t * ip;
                }
                double im = 0.0, imm = 0.0;
                if (!same_orb) {
                    fac2_integrate_fast_scalar(pot, sc, yk_b, stride, orb1, orb2, 5, &im, r_lim);
                }
                fac2_integrate_fast_scalar(pot, sc, zk_b, stride, orb1, orb2, 1, &imm, r_lim);
                double rp = (am + 1.0) * (imm + im);
                double q = (2.0 * am + 1.0) / sqrt((double)am * (am + 1.0));
                if (am < FAC2_MMFR) q /= pow(a, (double)am);
                r *= q;
                rp *= q;
                pt[i] = (r + rp) * rcl;
            }
        }
    }
}

/* Exact translation of MultipoleRadialFR (radial.c:8419-8452) from precomputed FRGrid pt */
static inline FAC2_HD double fac2_multipole_radial_fr_eval(
    double aw, int m,
    const Fac2OrbView *orb1, const Fac2OrbView *orb2,
    int gauge, int n_aw, const double *awgrid, const double *pt
) {
    if (m == 0 || n_aw <= 0) return 0.0;
    double ef = 0.0;
    if (orb1->n == 0 || orb2->n == 0) {
        ef = (orb1->energy > orb2->energy) ? orb1->energy : orb2->energy;
        if (ef > 0.0) ef *= FAC2_ALPHA;
        else ef = 0.0;
    }
    double aw0 = aw;
    if (ef > 0.0) aw0 += ef;
    double r = fac2_interpolate_multipole(aw, n_aw, awgrid, pt);
    if (gauge == FAC2_G_COULOMB && m < 0) r /= aw0;
    return r;
}

/* 63-bit ordered AI radial 5-tuple key sorted by (kf_id, d, a, b, m_rank) for L1/L2 locality */
static inline FAC2_HD uint64_t fac2_pack_ai_vrad_key(
    int a, int b, int d, int kf_id, int m_rank
) {
    return (((uint64_t)(kf_id & 0x7FFF)) << 48)
         | (((uint64_t)(d     & 0x3FFF)) << 34)
         | (((uint64_t)(a     & 0x3FFF)) << 20)
         | (((uint64_t)(b     & 0x3FFF)) << 6)
         |  ((uint64_t)(m_rank & 0x3F));
}

static inline FAC2_HD void fac2_unpack_ai_vrad_key(
    uint64_t key, int32_t *a, int32_t *b, int32_t *d, int32_t *kf_id, int32_t *m_rank
) {
    *kf_id  = (int32_t)((key >> 48) & 0x7FFFULL);
    *d      = (int32_t)((key >> 34) & 0x3FFFULL);
    *a      = (int32_t)((key >> 20) & 0x3FFFULL);
    *b      = (int32_t)((key >> 6)  & 0x3FFFULL);
    *m_rank = (int32_t)(key & 0x3FULL);
}

#endif /* FAC2_RADIAL_MATH_H */
