/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Problems with planted classes of lines that nothing tells apart, and a planted
 * optimal point, for the tests of folding.
 *
 * Every block of A between a class of r rows and one of c columns depends on (a -
 * b) mod gcd(r, c) alone, a and b the places of row and column in their classes, so
 * that its rows have one sum and its columns another, though their entries lie
 * differently; blocks of Q likewise, each diagonal entry above the sum of its row.
 * The entries are small dyadic numbers, so that every sum below is exact. */

#ifndef SP_TEST_PLANTED_FOLD_H
#define SP_TEST_PLANTED_FOLD_H

#include "pool_fixture.h"
#include "test.h"
#include <spruce/spruce.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define F_MAX 72
#define F_CONES 9
#define F_FACTOR 3
#define F_AFFINE 3

typedef struct
{
    int64_t start[F_MAX + 1];
    int32_t col[F_MAX * F_MAX];
    double val[F_MAX * F_MAX];
} Sparse;

typedef struct
{
    int32_t n, m, factor, affine, n_cones;
    double A[F_MAX][F_MAX], Q[F_MAX][F_MAX], R[F_MAX][F_MAX], G[F_MAX][F_MAX];
    double row_lo[F_MAX], row_hi[F_MAX], col_lo[F_MAX], col_hi[F_MAX], c[F_MAX];
    double D[F_FACTOR], h[F_AFFINE];
    SpruceCone cones[F_CONES], affine_cone;
    int32_t index[F_CONES][8];
    /* the planted point, whose multipliers follow the convention of spruce.h */
    double x[F_MAX], y[F_MAX], z[F_MAX], affine_z[F_AFFINE];
    Sparse a, q, r, g;
    SpruceProblem p;
} Planted;

/* What a planted problem has besides rows, bounds and costs. */
enum
{
    WITH_Q = 1,
    WITH_R = 2,
    WITH_G = 4,
    WITH_CONES = 8
};

static inline SpruceSparse sparse_of(Sparse *s, int32_t rows, int32_t cols,
                                     double M[F_MAX][F_MAX], bool upper)
{
    s->start[0] = 0;
    for (int32_t i = 0; i < rows; ++i)
    {
        s->start[i + 1] = s->start[i];
        for (int32_t j = upper ? i : 0; j < cols; ++j)
            if (M[i][j] != 0.0)
            {
                s->col[s->start[i + 1]] = j;
                s->val[s->start[i + 1]++] = M[i][j];
            }
    }
    return (SpruceSparse) {rows, cols, s->start[rows], s->start, s->col, s->val};
}

/* The public form of the dense data. */
static inline void planted_view(Planted *t)
{
    SpruceProblem *p = &t->p;
    memset(p, 0, sizeof(*p));
    p->n = t->n;
    p->A = sparse_of(&t->a, t->m, t->n, t->A, false);
    p->row_lower = t->row_lo;
    p->row_upper = t->row_hi;
    p->col_lower = t->col_lo;
    p->col_upper = t->col_hi;
    p->c = t->c;
    p->Q = sparse_of(&t->q, t->n, t->n, t->Q, true);
    if (p->Q.nnz == 0) p->Q.rows = 0;
    if (t->factor > 0)
    {
        p->R = sparse_of(&t->r, t->factor, t->n, t->R, false);
        p->D = t->D;
    }
    if (t->affine > 0)
    {
        p->G = sparse_of(&t->g, t->affine, t->n, t->G, false);
        p->h = t->h;
        p->n_affine = 1;
        p->affine = &t->affine_cone;
    }
    for (int32_t k = 0; k < t->n_cones; ++k) t->cones[k].index = t->index[k];
    p->n_cones = t->n_cones;
    p->cones = t->cones;
}

static inline int32_t gcd(int32_t a, int32_t b)
{
    return b == 0 ? a : gcd(b, a % b);
}

/* Fills the block of M between lines first_a .. + r and first_b .. + c. */
static inline void plant_block(double M[F_MAX][F_MAX], int32_t first_a, int32_t r,
                               int32_t first_b, int32_t c, bool symmetric,
                               uint64_t *state)
{
    static const double values[] = {0.0, 0.0, 1.0, 1.0, -1.0, 2.0, 0.5, -0.25};
    const int32_t g = gcd(r, c);
    double f[F_MAX];
    for (int32_t d = 0; d < g; ++d) f[d] = values[below(state, 8)];
    for (int32_t d = 0; symmetric && d < g; ++d) f[d] = f[(g - d) % g];
    for (int32_t a = 0; a < r; ++a)
        for (int32_t b = 0; b < c; ++b)
            M[first_a + a][first_b + b] = f[((a - b) % g + g) % g];
}

typedef struct
{
    int32_t count, first[F_MAX + 1];
} Blocks;

static inline int32_t block_size(const Blocks *b, int32_t k)
{
    return b->first[k + 1] - b->first[k];
}

static inline void add_block(Blocks *b, int32_t size)
{
    b->first[b->count + 1] = b->first[b->count] + size;
    ++b->count;
}

/* Cones of one class: `copies` of them, slot s of copy k at place k of block s. */
static inline void plant_cones(Planted *t, Blocks *cols, uint64_t *state)
{
    static const SpruceCone shapes[] = {{SPRUCE_SOC, 3, 0, 0.0, NULL},
                                        {SPRUCE_PSD, 3, 2, 0.0, NULL},
                                        {SPRUCE_RSOC, 4, 0, 0.0, NULL},
                                        {SPRUCE_EXP, 3, 0, 0.0, NULL},
                                        {SPRUCE_POW, 3, 0, 0.5, NULL}};
    /* a point inside each, and one inside its dual */
    static const double inside[][4] = {
        {2, 1, -1}, {2, 1, 2}, {2, 1, 1, -1}, {-1, 1, 2}, {2, 2, 1}};
    static const double dual[][4] = {
        {3, 1, 1}, {1, 0.5, 2}, {1, 2, -1, 1}, {-1, 0, 2}, {1, 1, 0.5}};
    const int64_t shape = below(state, 5);
    const int32_t copies = 2 + (int32_t) below(state, 2), dim = shapes[shape].dim;
    const bool at_zero = below(state, 2) != 0;
    for (int32_t s = 0; s < dim; ++s)
    {
        for (int32_t k = 0; k < copies; ++k)
        {
            const int32_t j = cols->first[cols->count] + k;
            t->index[t->n_cones + k][s] = j;
            t->x[j] = at_zero ? 0.0 : inside[shape][s];
            t->z[j] = at_zero ? -dual[shape][s] : 0.0;
            t->col_lo[j] = -INFINITY;
            t->col_hi[j] = INFINITY;
        }
        add_block(cols, copies);
    }
    for (int32_t k = 0; k < copies; ++k) t->cones[t->n_cones++] = shapes[shape];
}

/* The bounds of the columns of block k, and their value and normal. */
static inline void plant_bounds(Planted *t, const Blocks *cols, int32_t k,
                                uint64_t *state)
{
    const double x = (double) below(state, 9) / 4.0 - 1.0;
    const double z = (double) (1 + below(state, 8)) / 4.0;
    const int64_t kind = below(state, 4);
    for (int32_t j = cols->first[k]; j < cols->first[k + 1]; ++j)
    {
        t->x[j] = x;
        t->z[j] = kind == 0 ? 0.0 : kind == 1 ? -z : kind == 2 ? z : 0.0;
        t->col_lo[j] = kind == 0 ? -INFINITY : kind == 1 ? x : x - 1.0;
        t->col_hi[j] = kind == 0 ? INFINITY : kind == 2 ? x : x + 2.0;
    }
}

/* Q between the blocks of columns, dominated by its diagonal; R and G, whose rows
 * hold one value per block. */
static inline void plant_terms(Planted *t, const Blocks *cols, int with,
                               uint64_t *state)
{
    for (int32_t a = 0; (with & WITH_Q) && a < cols->count; ++a)
        for (int32_t b = a; b < cols->count; ++b)
            if (below(state, 4) == 0)
                plant_block(t->Q, cols->first[a], block_size(cols, a),
                            cols->first[b], block_size(cols, b), a == b, state);
    for (int32_t i = 0; i < t->n; ++i)
    {
        double others = 0.0;
        for (int32_t j = 0; j < t->n; ++j)
        {
            if (j > i) t->Q[j][i] = t->Q[i][j];
            others += j == i ? 0.0 : fabs(t->Q[i][j]);
        }
        t->Q[i][i] = others;
    }
    t->factor = with & WITH_R ? F_FACTOR : 0;
    t->affine = with & WITH_G ? F_AFFINE : 0;
    for (int32_t k = 0; k < cols->count; ++k)
        for (int32_t r = 0; r < F_FACTOR; ++r)
        {
            const double in_r =
                below(state, 3) ? 0.0 : (double) below(state, 5) - 2.0;
            const double in_g =
                below(state, 3) ? 0.0 : (double) below(state, 5) - 2.0;
            for (int32_t j = cols->first[k]; j < cols->first[k + 1]; ++j)
            {
                if (r < t->factor) t->R[r][j] = in_r;
                if (r < t->affine) t->G[r][j] = in_g;
            }
        }
}

/* The sides of the rows of block k, and their multiplier. */
static inline void plant_sides(Planted *t, const Blocks *rows, int32_t k,
                               uint64_t *state)
{
    const double y = (double) (1 + below(state, 8)) / 4.0;
    const int64_t kind = below(state, 5);
    for (int32_t i = rows->first[k]; i < rows->first[k + 1]; ++i)
    {
        double ax = 0.0;
        for (int32_t j = 0; j < t->n; ++j) ax += t->A[i][j] * t->x[j];
        t->y[i] = kind == 0 ? 0.0 : kind == 1 ? -y : kind == 2 ? y : y - 1.0;
        t->row_lo[i] = kind == 0 ? ax - 1.0 : kind == 2 ? -INFINITY : ax;
        t->row_hi[i] = kind == 0 ? ax + 0.5 : kind == 1 ? INFINITY : ax;
    }
}

/* The affine cone's offset and multiplier at the planted point, and the costs that
 * make it stationary. */
static inline void plant_costs(Planted *t)
{
    static const double inside[F_AFFINE] = {3, 1, -1};
    for (int32_t r = 0; r < t->affine; ++r)
    {
        double gx = 0.0;
        for (int32_t j = 0; j < t->n; ++j) gx += t->G[r][j] * t->x[j];
        t->h[r] = inside[r] - gx;
    }
    t->affine_cone = (SpruceCone) {SPRUCE_SOC, F_AFFINE, 0, 0.0, NULL};
    for (int32_t j = 0; j < t->n; ++j)
    {
        double g = t->z[j];
        for (int32_t k = 0; k < t->n; ++k) g += t->Q[j][k] * t->x[k];
        for (int32_t i = 0; i < t->m; ++i) g += t->A[i][j] * t->y[i];
        for (int32_t r = 0; r < t->factor; ++r)
        {
            double rx = 0.0;
            for (int32_t k = 0; k < t->n; ++k) rx += t->R[r][k] * t->x[k];
            g += t->R[r][j] * t->D[r] * rx;
        }
        t->c[j] = -g;
    }
}

static inline void swap_doubles(double *a, double *b)
{
    const double t = *a;
    *a = *b;
    *b = t;
}

/* Rows and columns in a random order. */
static inline void shuffle(Planted *t, uint64_t *state)
{
    for (int32_t i = t->m - 1; i > 0; --i)
    {
        const int32_t k = (int32_t) below(state, i + 1);
        for (int32_t j = 0; j < t->n; ++j) swap_doubles(&t->A[i][j], &t->A[k][j]);
        swap_doubles(&t->row_lo[i], &t->row_lo[k]);
        swap_doubles(&t->row_hi[i], &t->row_hi[k]);
        swap_doubles(&t->y[i], &t->y[k]);
    }
    for (int32_t j = t->n - 1; j > 0; --j)
    {
        const int32_t k = (int32_t) below(state, j + 1);
        for (int32_t i = 0; i < t->m; ++i) swap_doubles(&t->A[i][j], &t->A[i][k]);
        for (int32_t i = 0; i < t->n; ++i) swap_doubles(&t->Q[i][j], &t->Q[i][k]);
        for (int32_t i = 0; i < t->n; ++i) swap_doubles(&t->Q[j][i], &t->Q[k][i]);
        for (int32_t i = 0; i < t->factor; ++i)
            swap_doubles(&t->R[i][j], &t->R[i][k]);
        for (int32_t i = 0; i < t->affine; ++i)
            swap_doubles(&t->G[i][j], &t->G[i][k]);
        swap_doubles(&t->col_lo[j], &t->col_lo[k]);
        swap_doubles(&t->col_hi[j], &t->col_hi[k]);
        swap_doubles(&t->c[j], &t->c[k]);
        swap_doubles(&t->x[j], &t->x[k]);
        swap_doubles(&t->z[j], &t->z[k]);
        for (int32_t q = 0; q < t->n_cones; ++q)
            for (int32_t s = 0; s < t->cones[q].dim; ++s)
            {
                const int32_t v = t->index[q][s];
                t->index[q][s] = v == j ? k : v == k ? j : v;
            }
    }
}

/* A problem with planted classes and an optimal point, whose classes of rows and of
 * columns number *rows and *cols, if none of them happen to agree. */
static inline void plant(Planted *t, uint64_t seed, int with, int32_t *rows,
                         int32_t *cols)
{
    static const int32_t sizes[] = {1, 2, 2, 3, 4, 6};
    static const double weights[F_FACTOR] = {1.0, -0.5, 2.0};
    uint64_t state = seed * 0x9e3779b97f4a7c15ull + 0x2545f4914f6cdd1dull;
    Blocks c = {0}, r = {0};
    memset(t, 0, sizeof(*t));
    memcpy(t->D, weights, sizeof(weights));
    const int64_t col_blocks = 3 + below(&state, 5),
                  row_blocks = 2 + below(&state, 5);
    for (int64_t k = 0; k < col_blocks; ++k)
    {
        add_block(&c, sizes[below(&state, 6)]);
        plant_bounds(t, &c, (int32_t) k, &state);
    }
    for (int k = 0; (with & WITH_CONES) && k < 2; ++k) plant_cones(t, &c, &state);
    t->n = c.first[c.count];
    for (int64_t k = 0; k < row_blocks; ++k) add_block(&r, sizes[below(&state, 6)]);
    t->m = r.first[r.count];
    for (int32_t a = 0; a < r.count; ++a)
        for (int32_t b = 0; b < c.count; ++b)
            if (below(&state, 3) > 0)
                plant_block(t->A, r.first[a], block_size(&r, a), c.first[b],
                            block_size(&c, b), false, &state);
    plant_terms(t, &c, with, &state);
    for (int32_t k = 0; k < r.count; ++k) plant_sides(t, &r, k, &state);
    plant_costs(t);
    shuffle(t, &state);
    planted_view(t);
    *rows = r.count;
    *cols = c.count;
}

#endif
