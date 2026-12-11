/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Small problems for tests: built from dense data, with a KKT check written
 * independently of the library. */

#ifndef PF_TEST_SUPPORT_H
#define PF_TEST_SUPPORT_H

#include <PreFOS/PreFOS.h>

#include <math.h>
#include <string.h>

#define T_MAX 12

typedef struct
{
    int64_t start[T_MAX + 1], q_start[T_MAX + 1], r_start[T_MAX + 1];
    int32_t col[T_MAX * T_MAX], q_col[T_MAX * T_MAX], r_col[T_MAX * T_MAX];
    double val[T_MAX * T_MAX], q_val[T_MAX * T_MAX], r_val[T_MAX * T_MAX];
    double row_lo[T_MAX], row_hi[T_MAX], col_lo[T_MAX], col_hi[T_MAX], c[T_MAX];
    double D[T_MAX];
    PreFOSProblem p;
} TestProblem;

/* A dense m x n (row-major) matrix in CSR, zeros skipped. */
static inline void test_csr(int32_t m, int32_t n, const double *dense,
                            int64_t *start, int32_t *col, double *val)
{
    start[0] = 0;
    for (int32_t i = 0; i < m; ++i)
    {
        start[i + 1] = start[i];
        for (int32_t j = 0; j < n; ++j)
            if (dense[i * n + j] != 0.0)
            {
                col[start[i + 1]] = j;
                val[start[i + 1]++] = dense[i * n + j];
            }
    }
}

static inline void test_problem(TestProblem *t, int32_t m, int32_t n,
                                const double *A, const double *row_lo,
                                const double *row_hi, const double *col_lo,
                                const double *col_hi, const double *c)
{
    memset(t, 0, sizeof(*t));
    test_csr(m, n, A, t->start, t->col, t->val);
    memcpy(t->row_lo, row_lo, (size_t) m * sizeof(double));
    memcpy(t->row_hi, row_hi, (size_t) m * sizeof(double));
    memcpy(t->col_lo, col_lo, (size_t) n * sizeof(double));
    memcpy(t->col_hi, col_hi, (size_t) n * sizeof(double));
    memcpy(t->c, c, (size_t) n * sizeof(double));
    t->p.n = n;
    t->p.A = (PreFOSSparse) {m, n, t->start[m], t->start, t->col, t->val};
    t->p.row_lower = t->row_lo;
    t->p.row_upper = t->row_hi;
    t->p.col_lower = t->col_lo;
    t->p.col_upper = t->col_hi;
    t->p.c = t->c;
}

/* Adds ½ x'Qx with Q given densely (only its upper triangle is read). */
static inline void test_quadratic(TestProblem *t, const double *Q)
{
    const int32_t n = t->p.n;
    double upper[T_MAX * T_MAX] = {0};
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = i; j < n; ++j) upper[i * n + j] = Q[i * n + j];
    test_csr(n, n, upper, t->q_start, t->q_col, t->q_val);
    t->p.Q = (PreFOSSparse) {n, n, t->q_start[n], t->q_start, t->q_col, t->q_val};
}

/* Adds (Rx)'D(Rx) / 2 with R given densely, `rows` x n. */
static inline void test_factor(TestProblem *t, int32_t rows, const double *R,
                               const double *D)
{
    const int32_t n = t->p.n;
    test_csr(rows, n, R, t->r_start, t->r_col, t->r_val);
    memcpy(t->D, D, (size_t) rows * sizeof(double));
    t->p.R =
        (PreFOSSparse) {rows, n, t->r_start[rows], t->r_start, t->r_col, t->r_val};
    t->p.D = t->D;
}

static inline double test_distance(double v, double lo, double hi)
{
    return v < lo ? lo - v : v > hi ? v - hi : 0.0;
}

/* The largest violation of primal feasibility, stationarity, sign and
 * complementarity of (x, y, z) for an LP or QP (Q, R and D) without cones, in the
 * convention of PreFOS.h. */
static inline double test_kkt(const PreFOSProblem *p, const double *x,
                              const double *y, const double *z)
{
    const int32_t n = p->n, m = p->A.rows;
    double worst = 0.0, gradient[T_MAX];
    for (int32_t j = 0; j < n; ++j) gradient[j] = p->c[j];
    for (int32_t i = 0; i < p->Q.rows; ++i)
        for (int64_t k = p->Q.row_start[i]; k < p->Q.row_start[i + 1]; ++k)
        {
            const int32_t j = p->Q.col[k];
            gradient[i] += p->Q.val[k] * x[j];
            if (j != i) gradient[j] += p->Q.val[k] * x[i];
        }
    for (int32_t r = 0; r < p->R.rows; ++r)
    {
        double rx = 0.0;
        for (int64_t k = p->R.row_start[r]; k < p->R.row_start[r + 1]; ++k)
            rx += p->R.val[k] * x[p->R.col[k]];
        for (int64_t k = p->R.row_start[r]; k < p->R.row_start[r + 1]; ++k)
            gradient[p->R.col[k]] += p->R.val[k] * p->D[r] * rx;
    }
    for (int32_t i = 0; i < m; ++i)
    {
        double ax = 0.0;
        for (int64_t k = p->A.row_start[i]; k < p->A.row_start[i + 1]; ++k)
        {
            ax += p->A.val[k] * x[p->A.col[k]];
            gradient[p->A.col[k]] += p->A.val[k] * y[i];
        }
        const double lo = p->row_lower[i], hi = p->row_upper[i];
        worst = fmax(worst, test_distance(ax, lo, hi));
        worst = fmax(worst,
                     y[i] > 0.0 ? (isinf(hi) ? y[i] : y[i] * fabs(hi - ax)) : 0.0);
        worst = fmax(worst,
                     y[i] < 0.0 ? (isinf(lo) ? -y[i] : -y[i] * fabs(ax - lo)) : 0.0);
    }
    for (int32_t j = 0; j < n; ++j)
    {
        const double lo = p->col_lower[j], hi = p->col_upper[j];
        worst = fmax(worst, test_distance(x[j], lo, hi));
        worst = fmax(worst, fabs(gradient[j] + z[j]));
        worst = fmax(worst,
                     z[j] > 0.0 ? (isinf(hi) ? z[j] : z[j] * fabs(hi - x[j])) : 0.0);
        worst = fmax(
            worst, z[j] < 0.0 ? (isinf(lo) ? -z[j] : -z[j] * fabs(x[j] - lo)) : 0.0);
    }
    return worst;
}

#endif
