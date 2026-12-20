/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Certificate conditions for tests, written independently of the library: the
 * support value and residual of a Farkas certificate, and the recession conditions
 * and slope of a ray, on a problem without cones; and, for problems with cones, the
 * same through G and h and the membership of a cone block in its cone or dual cone,
 * from the definitions in spruce.h in long double. */

#ifndef PF_TEST_CERTIFICATES_H
#define PF_TEST_CERTIFICATES_H

#include "support.h"

/* Multipliers below this magnitude count as zero, so that rounding residue never
 * meets an infinite side. */
#define T_ZERO 1e-12

/* The support value of a Farkas certificate (y, z): each multiplier times the side
 * or bound its sign selects. Given A'y + z = 0, a finite negative value proves that
 * the rows and bounds have no common point. */
static inline double test_support(const SpruceProblem *p, const double *y,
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
static inline double test_farkas_residual(const SpruceProblem *p, const double *y,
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
static inline double test_ray(const SpruceProblem *p, const double *d, double *slope)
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

/* ---- Problems with cones --------------------------------------------------------
 */

typedef long double TWide;

/* Membership of v in the cone, or its dual, up to `slack` times the largest |v_k|:
 * from the definitions of spruce.h, the PSD cone of order up to 3 by its principal
 * minors. */
static inline bool test_in_cone(const SpruceCone *k, const double *v, bool dual,
                                double slack)
{
    TWide size = 0.0L;
    for (int32_t t = 0; t < k->dim; ++t) size = fmaxl(size, fabsl((TWide) v[t]));
    const TWide e = slack * size;
    TWide sum = 0.0L;
    switch (k->type)
    {
        case SPRUCE_NONNEGATIVE:
            for (int32_t t = 0; t < k->dim; ++t)
                if (v[t] < -e) return false;
            return true;
        case SPRUCE_SOC:
            for (int32_t t = 1; t < k->dim; ++t) sum += (TWide) v[t] * v[t];
            return sqrtl(sum) <= v[0] + e;
        case SPRUCE_RSOC:
            for (int32_t t = 2; t < k->dim; ++t) sum += (TWide) v[t] * v[t];
            return v[0] >= -e && v[1] >= -e &&
                   sum <= 2.0L * fmaxl(v[0], 0) * fmaxl(v[1], 0) + 2.0L * e * size;
        case SPRUCE_PSD:
        {
            /* smat, off-diagonals divided by sqrt 2; minors of order 1, 2, 3 */
            TWide X[3][3] = {{0}};
            for (int32_t i = 0, t = 0; i < k->order; ++i)
                for (int32_t j = 0; j <= i; ++j, ++t)
                    X[i][j] = X[j][i] = v[t] / (i == j ? 1.0L : sqrtl(2.0L));
            for (int32_t i = 0; i < k->order; ++i)
                if (X[i][i] < -e) return false;
            for (int32_t i = 0; i < k->order; ++i)
                for (int32_t j = 0; j < i; ++j)
                    if (X[i][i] * X[j][j] - X[i][j] * X[i][j] < -2.0L * e * size)
                        return false;
            if (k->order < 3) return true;
            const TWide det = X[0][0] * (X[1][1] * X[2][2] - X[1][2] * X[2][1]) -
                              X[0][1] * (X[1][0] * X[2][2] - X[1][2] * X[2][0]) +
                              X[0][2] * (X[1][0] * X[2][1] - X[1][1] * X[2][0]);
            return det >= -6.0L * e * size * size;
        }
        case SPRUCE_EXP:
        {
            /* the dual cone is (u, v, w) with (u - v, -u, w) in the cone */
            const TWide x = dual ? (TWide) v[0] - v[1] : v[0];
            const TWide y = dual ? -(TWide) v[0] : v[1], z = v[2];
            if (y <= e) return y >= -e && x <= e && z >= -e;
            return z > 0.0L && x <= y * logl(z / y) + e;
        }
        case SPRUCE_POW:
        {
            const TWide a = k->alpha;
            const TWide x = dual ? v[0] / a : v[0];
            const TWide y = dual ? v[1] / (1.0L - a) : v[1];
            if (x < -e || y < -e) return false;
            return powl(fmaxl(x, 0), a) * powl(fmaxl(y, 0), 1.0L - a) >=
                   fabsl((TWide) v[2]) - e;
        }
    }
    return false;
}

/* Whether -z on each direct cone and -affine_z on each affine cone lie in the dual
 * cones, up to `slack`. Nonnegative direct cones are taken as cones, not bounds. */
static inline bool test_dual_cones(const SpruceProblem *p, const double *z,
                                   const double *affine_z, double slack)
{
    double block[T_MAX];
    for (int32_t k = 0; k < p->n_cones; ++k)
    {
        const SpruceCone *cone = &p->cones[k];
        for (int32_t t = 0; t < cone->dim; ++t) block[t] = -z[cone->index[t]];
        if (!test_in_cone(cone, block, true, slack)) return false;
    }
    for (int32_t k = 0, r = 0; k < p->n_affine; r += p->affine[k++].dim)
    {
        for (int32_t t = 0; t < p->affine[k].dim; ++t) block[t] = -affine_z[r + t];
        if (!test_in_cone(&p->affine[k], block, true, slack)) return false;
    }
    return true;
}

/* max_j |(A'y + z + G'affine_z)_j| */
static inline double test_conic_farkas_residual(const SpruceProblem *p,
                                                const double *y, const double *z,
                                                const double *affine_z)
{
    double r[T_MAX], worst = 0.0;
    for (int32_t j = 0; j < p->n; ++j) r[j] = z[j];
    for (int32_t i = 0; i < p->A.rows; ++i)
        for (int64_t k = p->A.row_start[i]; k < p->A.row_start[i + 1]; ++k)
            r[p->A.col[k]] += p->A.val[k] * y[i];
    for (int32_t i = 0; i < p->G.rows; ++i)
        for (int64_t k = p->G.row_start[i]; k < p->G.row_start[i + 1]; ++k)
            r[p->G.col[k]] += p->G.val[k] * affine_z[i];
    for (int32_t j = 0; j < p->n; ++j) worst = fmax(worst, fabs(r[j]));
    return worst;
}

/* The support value of a conic Farkas certificate: that of the rows and of the
 * bounds of the columns outside the direct cones, less affine_z'h. */
static inline double test_conic_support(const SpruceProblem *p, const double *y,
                                        const double *z, const double *affine_z)
{
    bool in_cone[T_MAX] = {false};
    for (int32_t k = 0; k < p->n_cones; ++k)
        if (p->cones[k].type != SPRUCE_NONNEGATIVE)
            for (int32_t t = 0; t < p->cones[k].dim; ++t)
                in_cone[p->cones[k].index[t]] = true;
    double value = 0.0;
    for (int32_t i = 0; i < p->A.rows; ++i)
        if (fabs(y[i]) > T_ZERO)
            value += y[i] * (y[i] > 0.0 ? p->row_upper[i] : p->row_lower[i]);
    for (int32_t j = 0; j < p->n; ++j)
        if (!in_cone[j] && fabs(z[j]) > T_ZERO)
            value += z[j] * (z[j] > 0.0 ? p->col_upper[j] : p->col_lower[j]);
    for (int32_t i = 0; i < p->G.rows; ++i) value -= affine_z[i] * p->h[i];
    return value;
}

/* The recession conditions of a ray on a problem with cones (test_ray, and d on each
 * direct cone and G d on each affine cone in the cone, up to `slack`); the slope
 * c'd goes to *slope. */
static inline double test_conic_ray(const SpruceProblem *p, const double *d,
                                    double slack, double *slope)
{
    double worst = test_ray(p, d, slope), block[T_MAX];
    for (int32_t k = 0; k < p->n_cones; ++k)
    {
        const SpruceCone *cone = &p->cones[k];
        for (int32_t t = 0; t < cone->dim; ++t) block[t] = d[cone->index[t]];
        if (!test_in_cone(cone, block, false, slack)) worst = INFINITY;
    }
    for (int32_t k = 0, r = 0; k < p->n_affine; r += p->affine[k++].dim)
    {
        for (int32_t t = 0; t < p->affine[k].dim; ++t)
        {
            block[t] = 0.0;
            for (int64_t q = p->G.row_start[r + t]; q < p->G.row_start[r + t + 1];
                 ++q)
                block[t] += p->G.val[q] * d[p->G.col[q]];
        }
        if (!test_in_cone(&p->affine[k], block, false, slack)) worst = INFINITY;
    }
    return worst;
}

#endif
