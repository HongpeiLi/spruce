/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Linear programs of a few columns solved by looking at every vertex, for tests that
 * need a solution of whatever a presolve left, written independently of the
 * library. */

#ifndef SP_TEST_TINY_LP_H
#define SP_TEST_TINY_LP_H

#include "support.h"

#include <stdbool.h>

#define TINY_COLS 5
#define TINY_TOLERANCE 1e-9

/* A side of a row, or a bound of a column as the row of its own: a'x at b. */
typedef struct
{
    double a[TINY_COLS], b;
    int sign;     /* of its multiplier: 1 at an upper side, -1 at a lower one, 0 at
                     an equation, whose multiplier is free */
    int32_t line; /* the row, or -1 - j for a bound of column j */
} TinyPlane;

static inline int tiny_planes(const SpruceProblem *p, TinyPlane *plane)
{
    int count = 0;
    for (int32_t line = -p->n; line < p->A.rows; ++line)
    {
        TinyPlane q = {{0}, 0.0, 0, line};
        const double lo = line < 0 ? p->col_lower[-1 - line] : p->row_lower[line];
        const double hi = line < 0 ? p->col_upper[-1 - line] : p->row_upper[line];
        if (line < 0) q.a[-1 - line] = 1.0;
        for (int64_t k = line < 0 ? 0 : p->A.row_start[line];
             line >= 0 && k < p->A.row_start[line + 1]; ++k)
            q.a[p->A.col[k]] = p->A.val[k];
        for (int upper = 0; upper <= (lo != hi); ++upper)
        {
            q.b = upper ? hi : lo;
            q.sign = lo == hi ? 0 : upper ? 1 : -1;
            if (isfinite(q.b)) plane[count++] = q;
        }
    }
    return count;
}

/* Solves M v = r, n x n, M(i, j) at M[i][j]; false when M is singular. */
static inline bool tiny_system(int n, double M[TINY_COLS][TINY_COLS], double *r)
{
    for (int k = 0; k < n; ++k)
    {
        int best = k;
        for (int i = k + 1; i < n; ++i)
            if (fabs(M[i][k]) > fabs(M[best][k])) best = i;
        if (fabs(M[best][k]) < TINY_TOLERANCE) return false;
        for (int j = 0; j < n; ++j)
        {
            const double t = M[k][j];
            M[k][j] = M[best][j], M[best][j] = t;
        }
        const double t = r[k];
        r[k] = r[best], r[best] = t;
        for (int i = 0; i < n; ++i)
        {
            const double f = i == k ? 0.0 : M[i][k] / M[k][k];
            for (int j = k; j < n && f != 0.0; ++j) M[i][j] -= f * M[k][j];
            r[i] -= f * r[k];
        }
    }
    for (int k = 0; k < n; ++k) r[k] /= M[k][k];
    return true;
}

static inline bool tiny_feasible(const SpruceProblem *p, const double *x)
{
    for (int32_t j = 0; j < p->n; ++j)
        if (test_distance(x[j], p->col_lower[j], p->col_upper[j]) > TINY_TOLERANCE)
            return false;
    for (int32_t i = 0; i < p->A.rows; ++i)
    {
        double v = 0.0;
        for (int64_t k = p->A.row_start[i]; k < p->A.row_start[i + 1]; ++k)
            v += p->A.val[k] * x[p->A.col[k]];
        if (test_distance(v, p->row_lower[i], p->row_upper[i]) > TINY_TOLERANCE)
            return false;
    }
    return true;
}

/* An optimal vertex of p, of at most TINY_COLS columns and T_MAX rows, with its
 * multipliers in the convention of spruce.h; false when none is found: no vertex, no
 * solution, or too many columns. */
static inline bool tiny_solve(const SpruceProblem *p, double *x, double *y,
                              double *z)
{
    const int n = p->n;
    if (n > TINY_COLS || p->A.rows > T_MAX) return false;
    TinyPlane plane[2 * (TINY_COLS + T_MAX)];
    const int planes = tiny_planes(p, plane);
    int at[TINY_COLS + 1];
    for (int k = 0; k < n; ++k) at[k] = k;
    for (bool more = planes >= n; more;)
    {
        double M[TINY_COLS][TINY_COLS], v[TINY_COLS + 1] = {0};
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < n; ++j) M[i][j] = plane[at[i]].a[j];
            v[i] = plane[at[i]].b;
        }
        if (tiny_system(n, M, v) && tiny_feasible(p, v))
        {
            double u[TINY_COLS + 1] = {0}; /* c + sum_k u_k a_k = 0 */
            for (int j = 0; j < n; ++j)
            {
                for (int i = 0; i < n; ++i) M[j][i] = plane[at[i]].a[j];
                u[j] = -p->c[j];
            }
            bool optimal = tiny_system(n, M, u);
            for (int i = 0; i < n; ++i)
                optimal = optimal && (plane[at[i]].sign == 0 ||
                                      plane[at[i]].sign * u[i] >= -TINY_TOLERANCE);
            if (optimal)
            {
                for (int32_t i = 0; i < p->A.rows; ++i) y[i] = 0.0;
                for (int j = 0; j < n; ++j) x[j] = v[j], z[j] = 0.0;
                for (int i = 0; i < n; ++i)
                {
                    const int32_t line = plane[at[i]].line;
                    *(line < 0 ? &z[-1 - line] : &y[line]) += u[i];
                }
                return true;
            }
        }
        int k = n - 1; /* the next choice of n planes, in order */
        while (k >= 0 && at[k] == planes - n + k) --k;
        more = k >= 0;
        for (int i = k; more && i < n; ++i)
            at[i] = i == k ? at[k] + 1 : at[i - 1] + 1;
    }
    return false;
}

#endif
