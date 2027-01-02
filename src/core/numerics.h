/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Every tolerance decision of Spruce goes through this header; the values come from
 * the options (options.def, sp_options_numerics). The functions are inline and free
 * of host-only constructs: SP_HD marks them __host__ __device__ under a CUDA
 * compiler, which reaches the same decisions when it, too, compiles without
 * floating-point contraction (--fmad=false; the library builds with
 * -ffp-contract=off). */

#ifndef SP_NUMERICS_H
#define SP_NUMERICS_H

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>

#if defined(__CUDACC__)
#define SP_HD __host__ __device__
#else
#define SP_HD
#endif

#define SP_INF INFINITY

/* The numerical parameters of the presolve and of recovery, each the value of an
 * option (options.def) or derived from one. */
typedef struct
{
    /* bound and side comparisons, relative to max(1, |values|) */
    double feasibility;
    double zero;         /* absolute zero for input-scale costs */
    double cancellation; /* relative zero: |v| <= cancellation * magnitude */
    double huge; /* finite bounds at or beyond this are not used in activities */
    /* substitutions: |pivot| >= pivot * the largest entry of its row, the sum of
     * the other |coefficients| <= growth * |pivot|, the entries of the Hessian
     * grown by at most hessian_growth times those they combine, and no rewritten
     * entry below tiny times the largest of its row */
    double pivot, growth, hessian_growth, tiny;
    double gain_abs, gain_rel; /* a finite bound must improve by more than both */
    /* dependent rows: the residual of a combination of rows, relative to its
     * largest term, and the largest |weight| of the combination */
    double dependency, weight;
    /* incremental updates of an activity, at least, before it is recomputed; the
     * drift from the recomputation that the workspace check accepts */
    int64_t activity_refresh;
    double activity_check;
    /* the correction of free stationarity: the residual its solve accepts, relative
     * to the scale of the residual, and its iterations beyond 2 min(|F|, |E|), at
     * most free_iterations */
    double free_residual;
    int64_t free_extra, free_iterations;
} SpNumerics;

/* The numerics of the interior-point preset (options.c), for code without options:
 * the tests. */
SpNumerics sp_numerics_default(void);

/* ---- Values ------------------------------------------------------------- */

SP_HD static inline bool sp_finite(double x)
{
    return isfinite(x);
}

/* The one sanctioned exact comparison with zero: the sides, bounds and h_r that
 * faces and splits read. A value that rounding made zero was within rounding of
 * zero, which a face may take; a tolerance could not be taken. */
SP_HD static inline bool sp_exact_zero(double x)
{
    return x == 0.0;
}

SP_HD static inline bool sp_huge(double x, const SpNumerics *nm)
{
    return !(fabs(x) < nm->huge);
}

/* The larger and the smaller of two values that are not NaN. fmax and fmin also
 * order NaN, which costs a library call; verification keeps them for points that
 * come from outside. */
SP_HD static inline double sp_max(double a, double b)
{
    return a > b ? a : b;
}

SP_HD static inline double sp_min(double a, double b)
{
    return a < b ? a : b;
}

/* ---- Comparisons -------------------------------------------------------- */

/* The feasibility tolerance at the scale of a and b. */
SP_HD static inline double sp_tolerance(double a, double b, const SpNumerics *nm)
{
    return nm->feasibility * sp_max(1.0, sp_max(fabs(a), fabs(b)));
}

/* a <= b up to tolerance. Infinite values compare exactly. */
SP_HD static inline bool sp_le(double a, double b, const SpNumerics *nm)
{
    if (!isfinite(a) || !isfinite(b)) return a <= b;
    return a - b <= sp_tolerance(a, b, nm);
}

SP_HD static inline bool sp_ge(double a, double b, const SpNumerics *nm)
{
    return sp_le(b, a, nm);
}

/* a < b by more than the tolerance. */
SP_HD static inline bool sp_lt(double a, double b, const SpNumerics *nm)
{
    return !sp_ge(a, b, nm);
}

SP_HD static inline bool sp_gt(double a, double b, const SpNumerics *nm)
{
    return !sp_le(a, b, nm);
}

SP_HD static inline bool sp_eq(double a, double b, const SpNumerics *nm)
{
    return sp_le(a, b, nm) && sp_le(b, a, nm);
}

/* ---- Residues ----------------------------------------------------------- */

/* The rounding residue of a value computed from terms whose magnitudes sum to
 * `magnitude`: what sp_acc_value takes for zero. A restriction of the problem is
 * exact only up to it: the tolerance relaxes, it never closes. */
SP_HD static inline double sp_residue(double magnitude, const SpNumerics *nm)
{
    return nm->cancellation * magnitude;
}

/* a and b are one value up to the residue of a computation of that magnitude. */
SP_HD static inline bool sp_coincide(double a, double b, double magnitude,
                                     const SpNumerics *nm)
{
    return fabs(a - b) <= sp_residue(magnitude, nm);
}

/* Whether the interval [lo, hi] is a point: its ends are finite and coincide up to
 * rounding, or cross, which the input check and the primitives admit only within
 * tolerance. An interval the tolerance alone closes stays open. */
SP_HD static inline bool sp_closed(double lo, double hi, const SpNumerics *nm)
{
    return isfinite(lo) && isfinite(hi) &&
           hi - lo <= sp_residue(sp_max(fabs(lo), fabs(hi)), nm);
}

/* Whether a new lower bound improves on the current one enough to be worth
 * recording. */
SP_HD static inline bool sp_improves_lower(double proposed, double current,
                                           const SpNumerics *nm)
{
    if (!isfinite(current)) return isfinite(proposed) || proposed > current;
    const double gain = proposed - current;
    return gain > nm->gain_abs && gain > nm->gain_rel * sp_max(1.0, fabs(current));
}

SP_HD static inline bool sp_improves_upper(double proposed, double current,
                                           const SpNumerics *nm)
{
    return sp_improves_lower(-proposed, -current, nm);
}

/* a == ratio * b up to rounding: coefficients of rows or columns that are
 * multiples. */
SP_HD static inline bool sp_proportional(double a, double ratio, double b,
                                         const SpNumerics *nm)
{
    const double rb = ratio * b;
    return fabs(a - rb) <= nm->cancellation * sp_max(fabs(a), fabs(rb));
}

/* ---- Accumulation with magnitude ---------------------------------------- */

/* A sum that remembers the magnitude of its terms (Neumaier summation for the
 * value). A result within cancellation * magnitude of zero is rounding residue, not
 * a value. */
typedef struct
{
    double sum, compensation, magnitude;
} SpAcc;

SP_HD static inline SpAcc sp_acc(double initial)
{
    SpAcc acc = {initial, 0.0, fabs(initial)};
    return acc;
}

SP_HD static inline void sp_acc_add(SpAcc *acc, double term)
{
    const double t = acc->sum + term;
    if (fabs(acc->sum) >= fabs(term))
        acc->compensation += (acc->sum - t) + term;
    else
        acc->compensation += (term - t) + acc->sum;
    acc->sum = t;
    acc->magnitude += fabs(term);
}

/* Adds the sum of the terms in `other`, which come after those in acc. */
SP_HD static inline void sp_acc_join(SpAcc *acc, const SpAcc *other)
{
    const double magnitude = acc->magnitude + other->magnitude;
    sp_acc_add(acc, other->sum);
    acc->compensation += other->compensation;
    acc->magnitude = magnitude;
}

/* acc += a * x */
SP_HD static inline void sp_acc_axpy(SpAcc *acc, double a, double x)
{
    sp_acc_add(acc, a * x);
}

SP_HD static inline double sp_acc_value(const SpAcc *acc, const SpNumerics *nm)
{
    const double value = acc->sum + acc->compensation;
    return fabs(value) <= nm->cancellation * acc->magnitude ? 0.0 : value;
}

/* a + s * b with cancellation to zero: the update of one coefficient by a
 * combination. */
SP_HD static inline double sp_combine(double a, double s, double b,
                                      const SpNumerics *nm)
{
    const double term = s * b, value = a + term;
    return fabs(value) <= nm->cancellation * (fabs(a) + fabs(term)) ? 0.0 : value;
}

/* ---- Outward rounding --------------------------------------------------- */

/* A computed bound moved outward by a few units in the last place and the least
 * normal, so that it holds whatever the rounding of the operations that produced
 * it. */
#define SP_WIDEN (4.0 * DBL_EPSILON)

SP_HD static inline double sp_down(double x)
{
    return isfinite(x) ? x - fabs(x) * SP_WIDEN - DBL_MIN : x;
}

SP_HD static inline double sp_up(double x)
{
    return isfinite(x) ? x + fabs(x) * SP_WIDEN + DBL_MIN : x;
}

/* A magnitude in single precision, no less than it. */
SP_HD static inline float sp_float_up(double x)
{
    return (float) (x * (1.0 + FLT_EPSILON) + FLT_MIN);
}

#endif
