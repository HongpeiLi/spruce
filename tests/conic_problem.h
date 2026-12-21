/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Problems with cones for tests, built from dense data (kept beside the sparse
 * form, for planted points). */

#ifndef SP_TEST_CONIC_PROBLEM_H
#define SP_TEST_CONIC_PROBLEM_H

#include "support.h"

#define C_MAX 24

typedef struct
{
    int64_t a_start[C_MAX + 1], g_start[C_MAX + 1], q_start[C_MAX + 1];
    int32_t a_col[C_MAX * C_MAX], g_col[C_MAX * C_MAX], q_col[C_MAX * C_MAX];
    int32_t index[C_MAX];
    double a_val[C_MAX * C_MAX], g_val[C_MAX * C_MAX], q_val[C_MAX * C_MAX];
    double row_lo[C_MAX], row_hi[C_MAX], col_lo[C_MAX], col_hi[C_MAX], c[C_MAX];
    double h[C_MAX];
    SpruceCone cones[8], affine[8];
    SpruceProblem p;
    /* dense copies, for the planted point */
    double A[C_MAX * C_MAX], G[C_MAX * C_MAX], Q[C_MAX * C_MAX];
} Conic;

static inline SpruceCone conic_cone(SpruceConeType type, int32_t dim, int32_t order,
                                    double alpha)
{
    SpruceCone k;
    memset(&k, 0, sizeof(k));
    k.type = type;
    k.dim = dim;
    k.order = order;
    k.alpha = alpha;
    return k;
}

/* m rows and n columns, A dense row-major, every column free; costs zero. */
static inline void conic_init(Conic *t, int32_t m, int32_t n, const double *A,
                              const double *rl, const double *ru)
{
    memset(t, 0, sizeof(*t));
    if (m > 0) memcpy(t->A, A, (size_t) (m * n) * sizeof(double));
    test_csr(m, n, t->A, t->a_start, t->a_col, t->a_val);
    if (m > 0)
    {
        memcpy(t->row_lo, rl, (size_t) m * sizeof(double));
        memcpy(t->row_hi, ru, (size_t) m * sizeof(double));
    }
    for (int32_t j = 0; j < n; ++j)
        t->col_lo[j] = -INFINITY, t->col_hi[j] = INFINITY;
    t->p.n = n;
    t->p.A = (SpruceSparse) {m, n, t->a_start[m], t->a_start, t->a_col, t->a_val};
    t->p.row_lower = t->row_lo;
    t->p.row_upper = t->row_hi;
    t->p.col_lower = t->col_lo;
    t->p.col_upper = t->col_hi;
    t->p.c = t->c;
}

/* m rows and n columns, A dense row-major, with sides, bounds and costs. */
static inline void conic_linear(Conic *t, int32_t m, int32_t n, const double *A,
                                const double *rl, const double *ru, const double *cl,
                                const double *cu, const double *c)
{
    conic_init(t, m, n, A, rl, ru);
    memcpy(t->col_lo, cl, (size_t) n * sizeof(double));
    memcpy(t->col_hi, cu, (size_t) n * sizeof(double));
    memcpy(t->c, c, (size_t) n * sizeof(double));
}

/* Direct cones over the columns of `index`, cone after cone. */
static inline void conic_direct(Conic *t, int32_t count, const SpruceCone *cones,
                                const int32_t *index)
{
    int32_t at = 0;
    for (int32_t k = 0; k < count; ++k)
    {
        t->cones[k] = cones[k];
        t->cones[k].index = t->index + at;
        memcpy(t->index + at, index + at, (size_t) cones[k].dim * sizeof(int32_t));
        at += cones[k].dim;
    }
    t->p.n_cones = count;
    t->p.cones = t->cones;
}

/* Affine cones over the `rows` rows of G (dense, rows x n) and h. */
static inline void conic_affine(Conic *t, int32_t rows, const double *G,
                                const double *h, int32_t count,
                                const SpruceCone *affine)
{
    const int32_t n = t->p.n;
    memcpy(t->G, G, (size_t) (rows * n) * sizeof(double));
    test_csr(rows, n, t->G, t->g_start, t->g_col, t->g_val);
    memcpy(t->h, h, (size_t) rows * sizeof(double));
    memcpy(t->affine, affine, (size_t) count * sizeof(SpruceCone));
    t->p.G =
        (SpruceSparse) {rows, n, t->g_start[rows], t->g_start, t->g_col, t->g_val};
    t->p.h = t->h;
    t->p.n_affine = count;
    t->p.affine = t->affine;
}

/* Adds x'Qx / 2, Q dense and symmetric (its upper triangle is stored). */
static inline void conic_quadratic(Conic *t, const double *Q)
{
    const int32_t n = t->p.n;
    double upper[C_MAX * C_MAX] = {0};
    memcpy(t->Q, Q, (size_t) (n * n) * sizeof(double));
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = i; j < n; ++j) upper[i * n + j] = Q[i * n + j];
    test_csr(n, n, upper, t->q_start, t->q_col, t->q_val);
    t->p.Q = (SpruceSparse) {n, n, t->q_start[n], t->q_start, t->q_col, t->q_val};
}

#endif
