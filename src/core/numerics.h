/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Every tolerance decision of PreFOS goes through this header (design §11).
 *
 * The functions are inline and free of host-only constructs, so the device compiles
 * the same code and reaches the same decisions. Shared code is built with
 * floating-point contraction disabled (-ffp-contract=off on the host, --fmad=false
 * on the device). */

#ifndef PF_NUMERICS_H
#define PF_NUMERICS_H

#include <float.h>
#include <math.h>
#include <stdbool.h>

#if defined(__CUDACC__)
#define PF_HD __host__ __device__
#else
#define PF_HD
#endif

#define PF_INF INFINITY

typedef struct
{
    double
        feasibility; /* bound and side comparisons, relative to max(1, |values|) */
    double zero;     /* absolute zero for input-scale coefficients */
    double cancellation; /* relative zero: |v| <= cancellation * magnitude */
    double huge;     /* finite bounds at or beyond this are not used in activities */
    double pivot;    /* elimination: |pivot| >= pivot * largest entry of its row */
    double growth;   /* elimination: sum of |substitution coefficients| <= growth */
    double tiny;     /* elimination: no rewritten entry below tiny times the largest
                        entry of its row */
    double gain_abs; /* a finite bound must improve by more than both gains */
    double gain_rel;
    double dependency; /* dependent rows: residual of a combination of rows, relative
                          to its largest term */
    double weight;     /* dependent rows: largest |weight| of the combination */
    bool strict;       /* tests: no tolerance-based model changes */
    /* substitution into Q or R: entries of the Hessian grow by at most this factor
     * of those they combine (design §7) */
    double hessian_growth;
    /* envelope combinations: weights inflated by this share so that their slices are
     * certified interior (design §8, §11) */
    double cone_slack;
} PfNumerics;

static inline PfNumerics pf_numerics_default(void)
{
    PfNumerics nm;
    nm.feasibility = 1e-7;
    nm.zero = 1e-12;
    nm.cancellation = 64.0 * DBL_EPSILON;
    nm.huge = 1e8;
    nm.pivot = 1e-2;
    nm.growth = 64.0;
    nm.hessian_growth = 64.0;
    nm.tiny = 1e-6;
    nm.gain_abs = 1e-3;
    nm.gain_rel = 1e-2;
    nm.dependency = 1e-9;
    nm.weight = 1e3;
    nm.cone_slack = 1e-9;
    nm.strict = false;
    return nm;
}

/* ---- Values ------------------------------------------------------------- */

PF_HD static inline bool pf_finite(double x)
{
    return isfinite(x);
}

/* The one sanctioned exact comparison with zero (design §11): the sides, bounds
 * and h_r that faces and splits read. A value that rounding made zero was within
 * rounding of zero, which a face may take; a tolerance could not be taken. */
PF_HD static inline bool pf_exact_zero(double x)
{
    return x == 0.0;
}

PF_HD static inline bool pf_huge(double x, const PfNumerics *nm)
{
    return !(fabs(x) < nm->huge);
}

/* The larger and the smaller of two values that are not NaN. fmax and fmin also
 * order NaN, which costs a library call; verification keeps them for points that
 * come from outside. */
PF_HD static inline double pf_max(double a, double b)
{
    return a > b ? a : b;
}

PF_HD static inline double pf_min(double a, double b)
{
    return a < b ? a : b;
}

/* ---- Comparisons -------------------------------------------------------- */

/* The feasibility tolerance at the scale of a and b. */
PF_HD static inline double pf_tolerance(double a, double b, const PfNumerics *nm)
{
    return nm->feasibility * pf_max(1.0, pf_max(fabs(a), fabs(b)));
}

/* a <= b up to tolerance. Infinite values compare exactly. */
PF_HD static inline bool pf_le(double a, double b, const PfNumerics *nm)
{
    if (!isfinite(a) || !isfinite(b)) return a <= b;
    return a - b <= pf_tolerance(a, b, nm);
}

PF_HD static inline bool pf_ge(double a, double b, const PfNumerics *nm)
{
    return pf_le(b, a, nm);
}

/* a < b by more than the tolerance. */
PF_HD static inline bool pf_lt(double a, double b, const PfNumerics *nm)
{
    return !pf_ge(a, b, nm);
}

PF_HD static inline bool pf_gt(double a, double b, const PfNumerics *nm)
{
    return !pf_le(a, b, nm);
}

PF_HD static inline bool pf_eq(double a, double b, const PfNumerics *nm)
{
    return pf_le(a, b, nm) && pf_le(b, a, nm);
}

/* ---- Residues ------------------------------------------------------------ */

/* The rounding residue of a value computed from terms whose magnitudes sum to
 * `magnitude`: what pf_acc_value takes for zero. A restriction of the problem is
 * exact only up to it (design §11): the tolerance relaxes, it never closes. */
PF_HD static inline double pf_residue(double magnitude, const PfNumerics *nm)
{
    return nm->cancellation * magnitude;
}

/* a and b are one value up to the residue of a computation of that magnitude. */
PF_HD static inline bool pf_coincide(double a, double b, double magnitude,
                                     const PfNumerics *nm)
{
    return fabs(a - b) <= pf_residue(magnitude, nm);
}

/* Whether the interval [lo, hi] is a point: its ends are finite and coincide up to
 * rounding, or cross, which the input check and the primitives admit only within
 * tolerance. An interval the tolerance alone closes stays open. */
PF_HD static inline bool pf_closed(double lo, double hi, const PfNumerics *nm)
{
    return isfinite(lo) && isfinite(hi) &&
           hi - lo <= pf_residue(pf_max(fabs(lo), fabs(hi)), nm);
}

/* Whether a new lower bound improves on the current one enough to be worth
 * recording. */
PF_HD static inline bool pf_improves_lower(double proposed, double current,
                                           const PfNumerics *nm)
{
    if (!isfinite(current)) return isfinite(proposed) || proposed > current;
    if (nm->strict) return proposed > current;
    const double gain = proposed - current;
    return gain > nm->gain_abs && gain > nm->gain_rel * pf_max(1.0, fabs(current));
}

PF_HD static inline bool pf_improves_upper(double proposed, double current,
                                           const PfNumerics *nm)
{
    return pf_improves_lower(-proposed, -current, nm);
}

/* a == ratio * b up to rounding: coefficients of rows or columns that are multiples.
 */
PF_HD static inline bool pf_proportional(double a, double ratio, double b,
                                         const PfNumerics *nm)
{
    const double rb = ratio * b;
    return fabs(a - rb) <= nm->cancellation * pf_max(fabs(a), fabs(rb));
}

/* ---- Accumulation with magnitude ---------------------------------------- */

/* A sum that remembers the magnitude of its terms (Neumaier summation for the
 * value). A result within cancellation * magnitude of zero is rounding residue, not
 * a value. */
typedef struct
{
    double sum, compensation, magnitude;
} PfAcc;

PF_HD static inline PfAcc pf_acc(double initial)
{
    PfAcc acc = {initial, 0.0, fabs(initial)};
    return acc;
}

PF_HD static inline void pf_acc_add(PfAcc *acc, double term)
{
    const double t = acc->sum + term;
    if (fabs(acc->sum) >= fabs(term))
        acc->compensation += (acc->sum - t) + term;
    else
        acc->compensation += (term - t) + acc->sum;
    acc->sum = t;
    acc->magnitude += fabs(term);
}

/* acc += a * x */
PF_HD static inline void pf_acc_axpy(PfAcc *acc, double a, double x)
{
    pf_acc_add(acc, a * x);
}

PF_HD static inline double pf_acc_value(const PfAcc *acc, const PfNumerics *nm)
{
    const double value = acc->sum + acc->compensation;
    return fabs(value) <= nm->cancellation * acc->magnitude ? 0.0 : value;
}

/* a + s * b with cancellation to zero: the update of one coefficient by a
 * combination. */
PF_HD static inline double pf_combine(double a, double s, double b,
                                      const PfNumerics *nm)
{
    const double term = s * b, value = a + term;
    return fabs(value) <= nm->cancellation * (fabs(a) + fabs(term)) ? 0.0 : value;
}

/* ---- Outward rounding --------------------------------------------------- */

/* Interval endpoints are widened by a few units in the last place so that host and
 * device, which may round differently, accept the same intervals. */
#define PF_WIDEN (4.0 * DBL_EPSILON)

PF_HD static inline double pf_down(double x)
{
    return isfinite(x) ? x - fabs(x) * PF_WIDEN - DBL_MIN : x;
}

PF_HD static inline double pf_up(double x)
{
    return isfinite(x) ? x + fabs(x) * PF_WIDEN + DBL_MIN : x;
}

#endif
