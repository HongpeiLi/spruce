/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Certificate conditions for tests, written independently of the library: the
 * support value and residual of a Farkas certificate, and the recession conditions
 * and slope of a ray, on a problem without cones. */

#ifndef PF_TEST_CERTIFICATES_H
#define PF_TEST_CERTIFICATES_H

#include "support.h"

/* Multipliers below this magnitude count as zero, so that rounding residue never
 * meets an infinite side. */
#define T_ZERO 1e-12

/* The support value of a Farkas certificate (y, z): each multiplier times the side
 * or bound its sign selects. Given A'y + z = 0, a finite negative value proves that
 * the rows and bounds have no common point. */
static inline double test_support(const PreFOSProblem *p, const double *y,
                                  const double *z)
{
    double value = 0.0;
    for (int32_t i = 0; i < p->A.rows; ++i)
        if (fabs(y[i]) > T_ZERO)
            value += y[i] * (y[i] > 0.0 ? p->row_upper[i] : p->row_lower[i]);
    for (int32_t j = 0; j < p->n; ++j)
        if (fabs(z[j]) > T_ZERO)
            value += z[j] * (z[j] > 0.0 ? p->col_upper[j] : p->col_lower[j]);
    return value;
}

/* max_j |(A'y + z)_j| */
static inline double test_farkas_residual(const PreFOSProblem *p, const double *y,
                                          const double *z)
{
    double r[T_MAX], worst = 0.0;
    for (int32_t j = 0; j < p->n; ++j) r[j] = z[j];
    for (int32_t i = 0; i < p->A.rows; ++i)
        for (int64_t k = p->A.row_start[i]; k < p->A.row_start[i + 1]; ++k)
            r[p->A.col[k]] += p->A.val[k] * y[i];
    for (int32_t j = 0; j < p->n; ++j) worst = fmax(worst, fabs(r[j]));
    return worst;
}

/* The largest violation of the recession conditions of a direction d (A d in the
 * recession cone of the row intervals, d in that of the bounds); the objective
 * slope c'd goes to *slope. */
static inline double test_ray(const PreFOSProblem *p, const double *d, double *slope)
{
    double worst = 0.0;
    for (int32_t i = 0; i < p->A.rows; ++i)
    {
        double ad = 0.0;
        for (int64_t k = p->A.row_start[i]; k < p->A.row_start[i + 1]; ++k)
            ad += p->A.val[k] * d[p->A.col[k]];
        if (isfinite(p->row_lower[i])) worst = fmax(worst, -ad);
        if (isfinite(p->row_upper[i])) worst = fmax(worst, ad);
    }
    *slope = 0.0;
    for (int32_t j = 0; j < p->n; ++j)
    {
        if (isfinite(p->col_lower[j])) worst = fmax(worst, -d[j]);
        if (isfinite(p->col_upper[j])) worst = fmax(worst, d[j]);
        *slope += p->c[j] * d[j];
    }
    return worst;
}

#endif
