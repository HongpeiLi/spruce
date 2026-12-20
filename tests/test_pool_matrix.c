/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The copy, the build and the emission on a pool (design §6.6, §12.7) write what
 * they write without one, bit for bit, at every thread count from 1 to 8 and with
 * the loops cut as finely as the workers allow: random matrices with empty and long
 * rows and columns, explicit zeros, unsorted rows and invalid input; the full
 * pattern of Q; rows that edits leave out of column order, sorted and swept, plain,
 * keyed and upper, with columns dropped; the model's copy, the workspace's creation
 * and, after edits, its emission; and presolves through the public API, whose
 * reduced problems and recovered points are compared. */

#include "core/maintain.h"
#include "core/model.h"
#include "core/workspace.h"
#include "primitives/tape.h"
#include "test.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---- Randomness and comparison ------------------------------------------ */

static uint64_t next_random(uint64_t *state)
{
    *state = *state * 6364136223846793005ull + 1442695040888963407ull;
    return *state >> 33;
}

static int64_t below(uint64_t *state, int64_t n)
{
    return (int64_t) (next_random(state) % (uint64_t) n);
}

static double nonzero(uint64_t *state)
{
    const double v = (double) (1 + below(state, 1000)) / 64.0;
    return below(state, 2) ? v : -v;
}

static void shuffle(uint64_t *state, int32_t *a, int32_t n)
{
    for (int32_t k = n - 1; k > 0; --k)
    {
        const int32_t j = (int32_t) below(state, k + 1), t = a[k];
        a[k] = a[j];
        a[j] = t;
    }
}

static bool same_bytes(const void *a, const void *b, int64_t count, size_t size)
{
    return count <= 0 || memcmp(a, b, (size_t) count * size) == 0;
}

static bool same_csr(const PfCsr *a, const PfCsr *b)
{
    if (a->rows != b->rows || a->cols != b->cols || a->nnz != b->nnz) return false;
    if (!a->row_start || !b->row_start) return a->row_start == b->row_start;
    return same_bytes(a->row_start, b->row_start, a->rows + 1, sizeof(int64_t)) &&
           same_bytes(a->col, b->col, a->nnz, sizeof(int32_t)) &&
           same_bytes(a->val, b->val, a->nnz, sizeof(double));
}

/* The same storage: sizes, spans and room, and every live entry with its twin. */
static bool same_matrix(const PfMatrix *a, const PfMatrix *b)
{
    if (a->rows != b->rows || a->cols != b->cols || a->nnz != b->nnz ||
        a->used != b->used || a->capacity != b->capacity)
        return false;
    for (int32_t i = 0; i < a->rows; ++i)
    {
        const PfSpan s = a->span[i], t = b->span[i];
        if (s.start != t.start || s.end != t.end || s.limit != t.limit) return false;
        const int64_t n = s.end - s.start;
        if (!same_bytes(a->col + s.start, b->col + t.start, n, sizeof(int32_t)) ||
            !same_bytes(a->val + s.start, b->val + t.start, n, sizeof(double)) ||
            !same_bytes(a->twin + s.start, b->twin + t.start, n, sizeof(int32_t)))
            return false;
    }
    return true;
}

/* Pools of 1 to 8 threads (1: none), each with its loops cut finely (grain 1),
 * coarsely (64) and by default: the configurations every test runs. */
#define CONFIGS 24

static PfStatus open_config(PfPool **pool, int config)
{
    const PfStatus status = pf_pool_create(pool, 1 + config / 3);
    const int64_t grains[] = {1, 64, 32768};
    pf_pool_set_grain(*pool, grains[config % 3]);
    return status;
}

/* ---- Random rows -------------------------------------------------------- */

typedef struct
{
    int32_t rows, cols;
    int64_t *start;
    int32_t *col;
    double *val;
} Rows;

static void rows_free(Rows *r)
{
    free(r->start);
    free(r->col);
    free(r->val);
}

/* About `density` percent of each row's columns; every fifth row empty, every
 * thirteenth long (half the columns), column 1 in most rows (a long column);
 * `zeros` percent of the entries explicit zeros; each row's columns in increasing
 * order, or in random order with `shuffled`. */
static Rows random_rows(uint64_t *state, int32_t rows, int32_t cols, int density,
                        int zeros, bool shuffled)
{
    Rows r = {rows, cols, malloc(((size_t) rows + 1) * sizeof(int64_t)),
              malloc(((size_t) rows * cols + 1) * sizeof(int32_t)),
              malloc(((size_t) rows * cols + 1) * sizeof(double))};
    int32_t *order = malloc(((size_t) cols + 1) * sizeof(int32_t));
    int64_t at = 0;
    r.start[0] = 0;
    for (int32_t i = 0; i < rows; ++i)
    {
        for (int32_t j = 0; j < cols; ++j) order[j] = j;
        if (shuffled) shuffle(state, order, cols);
        for (int32_t k = 0; k < cols && i % 5 != 4; ++k)
        {
            const int32_t j = order[k];
            const bool take = i % 13 == 0 ? below(state, 2) == 0
                              : j == 1    ? below(state, 10) < 8
                                          : below(state, 100) < density;
            if (!take) continue;
            r.col[at] = j;
            r.val[at++] = below(state, 100) < zeros ? 0.0 : nonzero(state);
        }
        r.start[i + 1] = at;
    }
    free(order);
    return r;
}

/* The upper triangle of an n x n matrix, rows in increasing column order: the
 * diagonal in `diagonal` percent of the rows, about `density` percent of the rest;
 * every seventh row empty, row 2 long, column n - 1 in most rows. */
static Rows random_upper(uint64_t *state, int32_t n, int diagonal, int density)
{
    Rows r = {n, n, malloc(((size_t) n + 1) * sizeof(int64_t)),
              malloc(((size_t) n * n + 1) * sizeof(int32_t)),
              malloc(((size_t) n * n + 1) * sizeof(double))};
    int64_t at = 0;
    r.start[0] = 0;
    for (int32_t i = 0; i < n; ++i)
    {
        for (int32_t j = i; j < n && i % 7 != 6; ++j)
        {
            const bool take = j == i       ? below(state, 100) < diagonal
                              : i == 2     ? below(state, 3) > 0
                              : j == n - 1 ? below(state, 10) < 7
                                           : below(state, 100) < density;
            if (!take) continue;
            r.col[at] = j;
            r.val[at++] = nonzero(state);
        }
        r.start[i + 1] = at;
    }
    return r;
}

/* ---- The copy ----------------------------------------------------------- */

/* Copies of rows of every shape, and of invalid rows, the same on every pool. */
static int copies(void)
{
    uint64_t state = 0x4d595df4d0f33173ull;
    const struct
    {
        int32_t rows, cols;
        int density, zeros;
        bool shuffled;
    } shapes[] = {{300, 200, 5, 0, false}, {300, 200, 5, 10, true},
                  {40, 2000, 2, 5, true},  {2000, 10, 30, 0, false},
                  {0, 10, 5, 0, false},    {200, 150, 60, 3, true}};
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s)
    {
        Rows r = random_rows(&state, shapes[s].rows, shapes[s].cols,
                             shapes[s].density, shapes[s].zeros, shapes[s].shuffled);
        /* variants: as drawn, then a duplicate column, a column out of range, a NaN
         * and a row start out of order, each invalid */
        for (int variant = 0; variant < (r.rows > 20 ? 5 : 1); ++variant)
        {
            Rows v = r;
            int64_t *start = malloc(((size_t) r.rows + 1) * sizeof(int64_t));
            int32_t *col = malloc(((size_t) r.start[r.rows] + 1) * sizeof(int32_t));
            double *val = malloc(((size_t) r.start[r.rows] + 1) * sizeof(double));
            memcpy(start, r.start, ((size_t) r.rows + 1) * sizeof(int64_t));
            memcpy(col, r.col, (size_t) r.start[r.rows] * sizeof(int32_t));
            memcpy(val, r.val, (size_t) r.start[r.rows] * sizeof(double));
            v.start = start;
            v.col = col;
            v.val = val;
            const int64_t k = variant > 0 ? r.start[13] : 0; /* row 13: long */
            if (variant == 1)
            {
                col[k + 1] = col[k];
                val[k] = val[k + 1] = 1.0; /* not explicit zeros, which go first */
            }
            if (variant == 2) col[k] = r.cols;
            if (variant == 3) val[k] = NAN;
            if (variant == 4) start[7] = start[8] + 1;
            PfCsr serial, pooled;
            const PfStatus expected =
                pf_csr_copy(&serial, v.rows, v.cols, v.start, v.col, v.val, NULL);
            CHECK((expected == PF_OK) == (variant == 0));
            for (int config = 0; config < CONFIGS; ++config)
            {
                PfPool *pool;
                CHECK(open_config(&pool, config) == PF_OK);
                CHECK(pf_csr_copy(&pooled, v.rows, v.cols, v.start, v.col, v.val,
                                  pool) == expected);
                CHECK(same_csr(&serial, &pooled));
                pf_csr_destroy(&pooled);
                pf_pool_destroy(pool);
            }
            pf_csr_destroy(&serial);
            free(start);
            free(col);
            free(val);
        }
        rows_free(&r);
    }
    return 0;
}

/* Keyed copies: rows kept for an entry or an offset other than +0 (-0 kept), rows
 * of explicit zeros dropped unless their offset keeps them, and invalid offsets. */
static int keyed_copies(void)
{
    uint64_t state = 0x6c62272e07bb0142ull;
    for (int round = 0; round < 6; ++round)
    {
        const int32_t rows = round == 5 ? 0 : 400, cols = 60;
        Rows r = random_rows(&state, rows, cols, round < 3 ? 1 : 8,
                             round % 2 ? 40 : 0, round % 3 == 1);
        double *offset = malloc(((size_t) rows + 1) * sizeof(double));
        for (int32_t i = 0; i < rows; ++i)
        {
            const int64_t x = below(&state, 10);
            offset[i] = x < 5 ? 0.0 : x < 6 ? -0.0 : nonzero(&state);
        }
        if (round == 4) offset[rows / 2] = INFINITY;
        if (round == 3) offset[rows / 3] = NAN;
        PfCsr serial, pooled;
        int32_t *key_s, *key_p;
        double *off_s, *off_p;
        const PfStatus expected =
            pf_csr_copy_keyed(&serial, &key_s, &off_s, rows, cols, r.start, r.col,
                              r.val, offset, NULL);
        CHECK((expected == PF_OK) == (round != 3 && round != 4));
        for (int config = 0; config < CONFIGS; ++config)
        {
            PfPool *pool;
            CHECK(open_config(&pool, config) == PF_OK);
            CHECK(pf_csr_copy_keyed(&pooled, &key_p, &off_p, rows, cols, r.start,
                                    r.col, r.val, offset, pool) == expected);
            CHECK(same_csr(&serial, &pooled));
            CHECK(same_bytes(key_s, key_p, serial.rows, sizeof(int32_t)) &&
                  same_bytes(off_s, off_p, serial.rows, sizeof(double)));
            CHECK(expected == PF_OK || (!key_p && !off_p));
            pf_csr_destroy(&pooled);
            free(key_p);
            free(off_p);
            pf_pool_destroy(pool);
        }
        pf_csr_destroy(&serial);
        free(key_s);
        free(off_s);
        free(offset);
        rows_free(&r);
    }
    return 0;
}

/* ---- The build ---------------------------------------------------------- */

/* A and A' built from validated rows of every shape, tall, wide (more columns than
 * entries) and dense, the same storage on every pool. */
static int builds(void)
{
    uint64_t state = 0x2f2c9d8b1a5e3c07ull;
    const struct
    {
        int32_t rows, cols;
        int density;
    } shapes[] = {{300, 200, 5},  {40, 3000, 1}, {3000, 12, 40},
                  {200, 150, 70}, {1, 500, 50},  {50, 1, 50}};
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s)
    {
        Rows r = random_rows(&state, shapes[s].rows, shapes[s].cols,
                             shapes[s].density, 0, true);
        PfCsr csr;
        CHECK(pf_csr_copy(&csr, r.rows, r.cols, r.start, r.col, r.val, NULL) ==
              PF_OK);
        PfMatrix A, T, B, U;
        CHECK(pf_matrix_build(&A, &T, &csr, NULL) == PF_OK);
        for (int config = 0; config < CONFIGS; ++config)
        {
            PfPool *pool;
            CHECK(open_config(&pool, config) == PF_OK);
            CHECK(pf_matrix_build(&B, &U, &csr, pool) == PF_OK);
            CHECK(same_matrix(&A, &B) && same_matrix(&T, &U));
            CHECK(pf_matrix_check(&B) && pf_matrix_check(&U) &&
                  pf_matrix_twins(&B, &U) && pf_matrix_twins(&U, &B));
            pf_matrix_destroy(&B);
            pf_matrix_destroy(&U);
            pf_pool_destroy(pool);
        }
        pf_matrix_destroy(&A);
        pf_matrix_destroy(&T);
        pf_csr_destroy(&csr);
        rows_free(&r);
    }
    return 0;
}

/* The full pattern of Q from upper triangles: the diagonal alone, entries off it,
 * none on it, long rows and columns. */
static int uppers(void)
{
    uint64_t state = 0x7a3f1e5d9c2b4a61ull;
    const int shapes[][2] = {{100, 0}, {60, 3}, {0, 4}, {90, 25}, {0, 0}};
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s)
    {
        const int32_t n = s == 4 ? 1 : 150;
        Rows r = random_upper(&state, n, shapes[s][0], shapes[s][1]);
        PfMatrix Q, P;
        CHECK(pf_matrix_from_upper(&Q, n, r.start, r.col, r.val, NULL) == PF_OK);
        for (int config = 0; config < CONFIGS; ++config)
        {
            PfPool *pool;
            CHECK(open_config(&pool, config) == PF_OK);
            CHECK(pf_matrix_from_upper(&P, n, r.start, r.col, r.val, pool) == PF_OK);
            CHECK(same_matrix(&Q, &P) && pf_matrix_check(&P) &&
                  pf_matrix_twins(&P, &P));
            pf_matrix_destroy(&P);
            pf_pool_destroy(pool);
        }
        pf_matrix_destroy(&Q);
        rows_free(&r);
    }
    return 0;
}

/* ---- The output --------------------------------------------------------- */

#define OUT_ROWS 120
#define OUT_COLS 90

/* A pair and a symmetric matrix filled by insertions in random order, some entries
 * then removed (the rows' last entries move into their places): rows out of column
 * order, few and short at density 2 (sorted), many and long at 70 (swept). */
static int fill(uint64_t *state, int density, PfMatrix *A, PfMatrix *T, PfMatrix *Q)
{
    static int64_t none[OUT_ROWS + 1];
    const PfCsr empty = {OUT_ROWS, OUT_COLS, 0, none, NULL, NULL};
    CHECK(pf_matrix_build(A, T, &empty, NULL) == PF_OK);
    CHECK(pf_matrix_from_upper(Q, OUT_COLS, none, NULL, NULL, NULL) == PF_OK);
    static int32_t cell[OUT_ROWS * OUT_COLS];
    for (int32_t k = 0; k < OUT_ROWS * OUT_COLS; ++k) cell[k] = k;
    shuffle(state, cell, OUT_ROWS * OUT_COLS);
    for (int32_t k = 0; k < OUT_ROWS * OUT_COLS; ++k)
    {
        const int32_t i = cell[k] / OUT_COLS, j = cell[k] % OUT_COLS;
        if (below(state, 100) >= (i == 3 ? 95 : density)) continue;
        const double v = nonzero(state);
        CHECK(pf_matrix_insert(A, T, i, j, v) == PF_OK);
        if (i < OUT_COLS && pf_matrix_find(Q, Q, i, j) < 0)
            CHECK(pf_matrix_insert(Q, Q, i, j, v) == PF_OK);
    }
    for (int32_t i = 0; i < OUT_ROWS; ++i)
        for (int64_t p = A->span[i].start; p < A->span[i].end; ++p)
            if (below(state, 10) == 0) pf_matrix_remove(A, T, i, p);
    return 0;
}

/* Rows in random order, a tenth of them left out; columns renumbered at random,
 * some dropped although rows hold them, or kept all. */
static int32_t output_maps(uint64_t *state, int32_t *row_of, int32_t *col_map,
                           bool drop)
{
    for (int32_t i = 0; i < OUT_ROWS; ++i) row_of[i] = i;
    shuffle(state, row_of, OUT_ROWS);
    for (int32_t j = 0; j < OUT_COLS; ++j) col_map[j] = drop && j % 9 == 4 ? -1 : j;
    int32_t kept = 0;
    for (int32_t j = 0; j < OUT_COLS; ++j)
        if (col_map[j] >= 0) col_map[j] = kept++;
    int32_t *perm = malloc((size_t) OUT_COLS * sizeof(int32_t));
    for (int32_t j = 0; j < kept; ++j) perm[j] = j;
    shuffle(state, perm, kept);
    for (int32_t j = 0; j < OUT_COLS; ++j)
        if (col_map[j] >= 0) col_map[j] = perm[col_map[j]];
    free(perm);
    return kept;
}

static int outputs(void)
{
    uint64_t state = 0x1d8e4e27c47d124full;
    const int densities[] = {2, 70};
    for (int d = 0; d < 2; ++d)
        for (int drop = 0; drop < 2; ++drop)
        {
            PfMatrix A, T, Q;
            CHECK(fill(&state, densities[d], &A, &T, &Q) == 0);
            int32_t row_of[OUT_ROWS], col_map[OUT_COLS], key[OUT_ROWS];
            const int32_t cols = output_maps(&state, row_of, col_map, drop);
            const int32_t rows = OUT_ROWS - OUT_ROWS / 10;
            for (int32_t t = 0, at = 0; t < rows; ++t)
                key[t] = at += 1 + (int32_t) below(&state, 3);
            const int32_t keyed_rows = key[rows - 1] + 2;
            /* Q's rows renumbered as its columns */
            int32_t perm[OUT_COLS], map[OUT_COLS];
            for (int32_t j = 0; j < OUT_COLS; ++j) perm[j] = j;
            shuffle(&state, perm, OUT_COLS);
            for (int32_t r = 0; r < OUT_COLS; ++r) map[perm[r]] = r;
            PfCsr plain, keyed, upper, out;
            CHECK(pf_matrix_to_csr(&A, &T, row_of, rows, col_map, cols, false,
                                   &plain, NULL) == PF_OK);
            CHECK(pf_matrix_to_csr_keyed(&A, &T, row_of, key, rows, keyed_rows,
                                         col_map, cols, &keyed, NULL) == PF_OK);
            CHECK(pf_matrix_to_csr(&Q, &Q, perm, OUT_COLS, map, OUT_COLS, true,
                                   &upper, NULL) == PF_OK);
            for (int config = 0; config < CONFIGS; ++config)
            {
                PfPool *pool;
                CHECK(open_config(&pool, config) == PF_OK);
                CHECK(pf_matrix_to_csr(&A, &T, row_of, rows, col_map, cols, false,
                                       &out, pool) == PF_OK);
                CHECK(same_csr(&plain, &out));
                pf_csr_destroy(&out);
                CHECK(pf_matrix_to_csr_keyed(&A, &T, row_of, key, rows, keyed_rows,
                                             col_map, cols, &out, pool) == PF_OK);
                CHECK(same_csr(&keyed, &out));
                pf_csr_destroy(&out);
                CHECK(pf_matrix_to_csr(&Q, &Q, perm, OUT_COLS, map, OUT_COLS, true,
                                       &out, pool) == PF_OK);
                CHECK(same_csr(&upper, &out));
                pf_csr_destroy(&out);
                pf_pool_destroy(pool);
            }
            pf_csr_destroy(&plain);
            pf_csr_destroy(&keyed);
            pf_csr_destroy(&upper);
            pf_matrix_destroy(&A);
            pf_matrix_destroy(&T);
            pf_matrix_destroy(&Q);
        }
    return 0;
}

/* ---- Models and workspaces ---------------------------------------------- */

#define P_ROWS 90
#define P_COLS 120
#define P_FACTOR 6
#define P_AFFINE 14 /* SOC 5, PSD 3 (6), EXP 3 */

/* A problem with every part: A with empty and long rows and columns, explicit zeros
 * and unsorted rows; bounds and sides of every kind; Q; R and D; direct cones (SOC,
 * PSD, an orthant); affine cones with rows of G that are identically zero, one with
 * offset -0. */
typedef struct
{
    Rows A, Q, R, G;
    double row_lo[P_ROWS], row_hi[P_ROWS], col_lo[P_COLS], col_hi[P_COLS];
    double c[P_COLS], D[P_FACTOR], h[P_AFFINE];
    int32_t soc[4], psd[6], orthant[3];
    PreFOSCone cones[3], affine[3];
    PreFOSProblem p;
} Problem;

static PreFOSSparse sparse_of(const Rows *r)
{
    return (PreFOSSparse){r->rows,  r->cols, r->start[r->rows],
                          r->start, r->col,  r->val};
}

static void random_problem(uint64_t *state, Problem *t)
{
    memset(t, 0, sizeof(*t));
    t->A = random_rows(state, P_ROWS, P_COLS, 4, 5, true);
    t->Q = random_upper(state, P_COLS, 50, 2);
    t->R = random_rows(state, P_FACTOR, P_COLS, 5, 0, false);
    t->G = random_rows(state, P_AFFINE, P_COLS, 10, 0, true);
    for (int32_t j = 0; j < P_COLS; ++j)
    {
        const int64_t kind = below(state, 6);
        const double v = nonzero(state);
        t->col_lo[j] = kind == 0 ? -INFINITY : kind == 1 ? -1e40 : v - 2.0;
        t->col_hi[j] = kind == 2 ? INFINITY : kind == 3 ? t->col_lo[j] : v + 3.0;
        t->c[j] = below(state, 3) ? nonzero(state) : 0.0;
    }
    for (int32_t i = 0; i < P_ROWS; ++i)
    {
        const int64_t kind = below(state, 4);
        const double v = nonzero(state);
        t->row_lo[i] = kind == 0 ? -INFINITY : v;
        t->row_hi[i] = kind == 1 ? INFINITY : kind == 2 ? v : v + 5.0;
    }
    for (int32_t r = 0; r < P_FACTOR; ++r) t->D[r] = nonzero(state);
    for (int32_t r = 0; r < P_AFFINE; ++r)
        t->h[r] = r % 4 == 0 ? 0.0 : r == 7 ? -0.0 : nonzero(state);
    /* direct cones on free columns 100 to 109, an orthant on 110 to 112 */
    for (int32_t k = 0; k < 4; ++k) t->soc[k] = 100 + k;
    for (int32_t k = 0; k < 6; ++k) t->psd[k] = 104 + k;
    for (int32_t k = 0; k < 3; ++k) t->orthant[k] = 110 + k;
    for (int32_t j = 100; j < 110; ++j)
    {
        t->col_lo[j] = -INFINITY;
        t->col_hi[j] = INFINITY;
    }
    t->cones[0] = (PreFOSCone){PREFOS_SOC, 4, 0, 0.0, t->soc};
    t->cones[1] = (PreFOSCone){PREFOS_PSD, 6, 3, 0.0, t->psd};
    t->cones[2] = (PreFOSCone){PREFOS_NONNEGATIVE, 3, 0, 0.0, t->orthant};
    t->affine[0] = (PreFOSCone){PREFOS_SOC, 5, 0, 0.0, NULL};
    t->affine[1] = (PreFOSCone){PREFOS_PSD, 6, 3, 0.0, NULL};
    t->affine[2] = (PreFOSCone){PREFOS_EXP, 3, 0, 0.0, NULL};
    PreFOSProblem *p = &t->p;
    p->n = P_COLS;
    p->A = sparse_of(&t->A);
    p->row_lower = t->row_lo;
    p->row_upper = t->row_hi;
    p->col_lower = t->col_lo;
    p->col_upper = t->col_hi;
    p->c = t->c;
    p->c0 = 1.5;
    p->Q = sparse_of(&t->Q);
    p->R = sparse_of(&t->R);
    p->D = t->D;
    p->n_cones = 3;
    p->cones = t->cones;
    p->G = sparse_of(&t->G);
    p->h = t->h;
    p->n_affine = 3;
    p->affine = t->affine;
}

static void problem_free(Problem *t)
{
    rows_free(&t->A);
    rows_free(&t->Q);
    rows_free(&t->R);
    rows_free(&t->G);
}

static bool same_cones(const PfCone *a, const PfCone *b, int32_t count)
{
    for (int32_t k = 0; k < count; ++k)
        if (a[k].type != b[k].type || a[k].dim != b[k].dim ||
            a[k].order != b[k].order ||
            !same_bytes(&a[k].alpha, &b[k].alpha, 1, 8) ||
            (a[k].index || b[k].index
                 ? !a[k].index || !b[k].index ||
                       !same_bytes(a[k].index, b[k].index, a[k].dim, sizeof(int32_t))
                 : false))
            return false;
    return true;
}

/* Two models hold the same, bit for bit. */
static bool same_model(const PfModel *a, const PfModel *b, bool keyed)
{
    return a->n == b->n && a->m == b->m && same_csr(&a->A, &b->A) &&
           same_bytes(a->row_lo, b->row_lo, a->m, 8) &&
           same_bytes(a->row_hi, b->row_hi, a->m, 8) &&
           same_bytes(a->col_lo, b->col_lo, a->n, 8) &&
           same_bytes(a->col_hi, b->col_hi, a->n, 8) &&
           same_bytes(a->c, b->c, a->n, 8) && same_bytes(&a->c0, &b->c0, 1, 8) &&
           same_bytes(&a->cost_scale, &b->cost_scale, 1, 8) &&
           same_csr(&a->Q, &b->Q) && same_csr(&a->R, &b->R) &&
           same_bytes(a->D, b->D, a->R.rows, 8) && a->n_cones == b->n_cones &&
           same_cones(a->cones, b->cones, a->n_cones) && same_csr(&a->G, &b->G) &&
           (!keyed || same_bytes(a->g_coord, b->g_coord, a->G.rows, 4)) &&
           same_bytes(a->h, b->h, keyed ? a->G.rows : a->g_coords, 8) &&
           a->g_coords == b->g_coords && a->n_affine == b->n_affine &&
           same_cones(a->affine, b->affine, a->n_affine);
}

static bool same_activities(const PfActivity *a, const PfActivity *b, int32_t count)
{
    for (int32_t k = 0; k < count; ++k)
        if (!same_bytes(&a[k].min, &b[k].min, 1, 8) ||
            !same_bytes(&a[k].max, &b[k].max, 1, 8) ||
            a[k].inf_min != b[k].inf_min || a[k].inf_max != b[k].inf_max ||
            a[k].updates != b[k].updates)
            return false;
    return true;
}

static bool same_entries(const PfConeEntries *a, const PfConeEntries *b,
                         int32_t count)
{
    if (!a || !b) return a == b;
    for (int32_t k = 0; k < count; ++k)
        if (a[k].entries != b[k].entries || a[k].weighed != b[k].weighed)
            return false;
    return true;
}

/* Two workspaces hold the same state, bit for bit: matrices, vectors, tags,
 * activities, locks, cone entries and the scratch map. */
static bool same_workspace(const PfWorkspace *a, const PfWorkspace *b)
{
    if (a->n != b->n || a->m != b->m || a->live_rows != b->live_rows ||
        a->live_cols != b->live_cols || a->live_g_rows != b->live_g_rows)
        return false;
    for (int32_t i = 0; i < a->m; ++i)
        if (a->row_tag[i] != b->row_tag[i]) return false;
    for (int32_t j = 0; j < a->n; ++j)
        if (a->col_tag[j] != b->col_tag[j] || a->locks[j].up != b->locks[j].up ||
            a->locks[j].down != b->locks[j].down)
            return false;
    return same_matrix(&a->A, &b->A) && same_matrix(&a->AT, &b->AT) &&
           same_matrix(&a->Q, &b->Q) && same_matrix(&a->R, &b->R) &&
           same_matrix(&a->RT, &b->RT) && same_matrix(&a->G, &b->G) &&
           same_matrix(&a->GT, &b->GT) &&
           same_bytes(a->row_lo, b->row_lo, a->m, 8) &&
           same_bytes(a->row_hi, b->row_hi, a->m, 8) &&
           same_bytes(a->col_lo, b->col_lo, a->n, 8) &&
           same_bytes(a->col_hi, b->col_hi, a->n, 8) &&
           same_bytes(a->c, b->c, a->n, 8) && same_bytes(a->h, b->h, a->G.rows, 8) &&
           same_activities(a->act, b->act, a->m) &&
           same_activities(a->g_act, b->g_act, a->G.rows) &&
           same_entries(a->cone_entries, b->cone_entries, a->m) &&
           same_entries(a->g_cone_entries, b->g_cone_entries, a->G.rows) &&
           a->scatter_lines == b->scatter_lines &&
           same_bytes(a->scatter, b->scatter, a->scatter_lines, 4);
}

/* The same edits to a workspace: entries set, changed and removed (rows out of
 * column order), rows and columns removed, rows generated. */
static void edit(PfWorkspace *ws, uint64_t seed)
{
    uint64_t state = seed;
    for (int step = 0; step < 400; ++step)
    {
        const int32_t i = (int32_t) below(&state, ws->m);
        const int32_t j = (int32_t) below(&state, 100); /* no cone columns */
        if (!pf_ws_row_live(ws, i) || !pf_ws_col_live(ws, j)) continue;
        pf_ws_set_coef(ws, i, j, below(&state, 4) == 0 ? 0.0 : nonzero(&state));
    }
    for (int32_t i = 0; i < ws->m; i += 7) pf_ws_remove_row(ws, i);
    for (int32_t j = 3; j < 100; j += 11) pf_ws_remove_col(ws, j, PF_COL_FIXED);
    int32_t cols[3] = {0, 1, 2};
    double vals[3] = {1.0, -2.0, 0.5};
    for (int32_t k = 0; k < 5; ++k) pf_ws_add_row(ws, -1.0, 1.0 + k, 3, cols, vals);
}

/* The model's copy, the workspace's creation and its emission after edits. */
static int workspaces(void)
{
    uint64_t state = 0x3c6ef372fe94f82bull;
    const PfNumerics nm = pf_numerics_default();
    for (int round = 0; round < 3; ++round)
    {
        static Problem t;
        random_problem(&state, &t);
        PfModel model, copy;
        CHECK(pf_model_copy(&model, &t.p) == PF_OK);
        PfTape tape;
        memset(&tape, 0, sizeof(tape));
        PfWorkspace *serial;
        CHECK(pf_ws_create(&serial, &model, &nm, &tape) == PF_OK);
        CHECK(pf_ws_check(serial));
        edit(serial, (uint64_t) round + 1);
        PfModel reduced;
        int32_t *col_of, *row_of;
        CHECK(pf_ws_emit(serial, &reduced, &col_of, &row_of) == PF_OK);
        for (int config = 0; config < CONFIGS; ++config)
        {
            PfPool *pool;
            CHECK(open_config(&pool, config) == PF_OK);
            CHECK(pf_model_copy_on(&copy, &t.p, pool) == PF_OK);
            CHECK(same_model(&model, &copy, true));
            PfWorkspace *ws;
            CHECK(pf_ws_create_on(&ws, &model, &nm, &tape, pool) == PF_OK);
            CHECK(ws->pool == pool && pf_ws_check(ws));
            PfWorkspace *fresh;
            CHECK(pf_ws_create(&fresh, &model, &nm, &tape) == PF_OK);
            CHECK(same_workspace(fresh, ws));
            pf_ws_destroy(fresh);
            edit(ws, (uint64_t) round + 1);
            CHECK(same_workspace(serial, ws));
            PfModel out;
            int32_t *cols, *rows;
            CHECK(pf_ws_emit(ws, &out, &cols, &rows) == PF_OK);
            CHECK(same_model(&reduced, &out, false));
            CHECK(same_bytes(col_of, cols, reduced.n, 4) &&
                  same_bytes(row_of, rows, reduced.m, 4));
            pf_model_free(&out);
            free(cols);
            free(rows);
            /* the presolve's emission, the workspace's vectors compacted in place
             * in parts: the same */
            CHECK(pf_ws_emit_taking(ws, &out, &cols, &rows) == PF_OK);
            CHECK(same_model(&reduced, &out, false));
            CHECK(same_bytes(col_of, cols, reduced.n, 4) &&
                  same_bytes(row_of, rows, reduced.m, 4));
            pf_model_free(&out);
            free(cols);
            free(rows);
            pf_ws_destroy(ws);
            pf_model_free(&copy);
            pf_pool_destroy(pool);
        }
        PfModel taken;
        int32_t *taken_cols, *taken_rows;
        CHECK(pf_ws_emit_taking(serial, &taken, &taken_cols, &taken_rows) == PF_OK);
        CHECK(same_model(&reduced, &taken, false));
        CHECK(same_bytes(col_of, taken_cols, reduced.n, 4) &&
              same_bytes(row_of, taken_rows, reduced.m, 4));
        pf_model_free(&taken);
        free(taken_cols);
        free(taken_rows);
        pf_model_free(&reduced);
        free(col_of);
        free(row_of);
        pf_ws_destroy(serial);
        pf_tape_free(&tape);
        pf_model_free(&model);
        problem_free(&t);
    }
    return 0;
}

/* ---- Presolves ---------------------------------------------------------- */

static bool same_sparse(const PreFOSSparse *a, const PreFOSSparse *b)
{
    if (a->rows != b->rows || a->cols != b->cols || a->nnz != b->nnz) return false;
    if (a->rows == 0) return true;
    return same_bytes(a->row_start, b->row_start, a->rows + 1, 8) &&
           same_bytes(a->col, b->col, a->nnz, 4) &&
           same_bytes(a->val, b->val, a->nnz, 8);
}

static bool same_problem(const PreFOSProblem *a, const PreFOSProblem *b)
{
    if (a->n != b->n || a->n_cones != b->n_cones || a->n_affine != b->n_affine)
        return false;
    for (int32_t k = 0; k < a->n_cones + a->n_affine; ++k)
    {
        const PreFOSCone *x =
            k < a->n_cones ? &a->cones[k] : &a->affine[k - a->n_cones];
        const PreFOSCone *y =
            k < b->n_cones ? &b->cones[k] : &b->affine[k - b->n_cones];
        if (x->type != y->type || x->dim != y->dim || x->order != y->order ||
            (x->index && !same_bytes(x->index, y->index, x->dim, 4)))
            return false;
    }
    const int32_t m = a->A.rows;
    return same_sparse(&a->A, &b->A) &&
           same_bytes(a->row_lower, b->row_lower, m, 8) &&
           same_bytes(a->row_upper, b->row_upper, m, 8) &&
           same_bytes(a->col_lower, b->col_lower, a->n, 8) &&
           same_bytes(a->col_upper, b->col_upper, a->n, 8) &&
           same_bytes(a->c, b->c, a->n, 8) && same_bytes(&a->c0, &b->c0, 1, 8) &&
           same_sparse(&a->Q, &b->Q) && same_sparse(&a->R, &b->R) &&
           same_bytes(a->D, b->D, a->R.rows, 8) && same_sparse(&a->G, &b->G) &&
           same_bytes(a->h, b->h, a->G.rows, 8);
}

/* A presolve with the given threads and no size gate: its status, and, when it
 * succeeds, its reduced problem and the point PRIMAL_DUAL recovers from a fixed
 * reduced point, compared with the serial presolve's. */
typedef struct
{
    PreFOSPresolver *pre;
    PreFOSStatus status;
    double x[P_COLS], y[2 * P_ROWS], z[P_COLS], affine_z[64];
    PreFOSStatus recovered;
} Run;

static int presolve_with(const Problem *t, PreFOSPreset preset, int threads,
                         Run *run)
{
    PreFOSOptions *options = prefos_options_create(preset);
    CHECK(options);
    CHECK(prefos_options_set(options, "threads", threads) == PREFOS_OK);
    CHECK(prefos_options_set(options, "parallel_min_nonzeros", 0) == PREFOS_OK);
    double value;
    CHECK(prefos_options_get(options, "threads", &value) == PREFOS_OK &&
          value == threads);
    CHECK(prefos_create(&t->p, options, &run->pre) == PREFOS_OK);
    prefos_options_free(options);
    run->status = prefos_presolve(run->pre);
    run->recovered = PREFOS_INVALID;
    const PreFOSProblem *r = prefos_reduced(run->pre);
    if (run->status != PREFOS_OK || !r) return 0;
    static double rx[P_COLS], ry[2 * P_ROWS + 64], rz[P_COLS], raz[64];
    for (int32_t k = 0; k < P_COLS; ++k)
    {
        rx[k] = sin(1.7 * k + 0.3);
        rz[k] = sin(1.7 * k + 2.3);
    }
    for (int32_t k = 0; k < 2 * P_ROWS + 64; ++k) ry[k] = sin(1.7 * k + 1.1);
    for (int32_t k = 0; k < 64; ++k) raz[k] = sin(1.7 * k + 3.7);
    const PreFOSRequest request = {PREFOS_PRIMAL_DUAL, 0, 1e-9, 0, NULL};
    const PreFOSPointView in = {rx, ry, rz, raz};
    PreFOSPoint out = {run->x, run->y, run->z, run->affine_z};
    run->recovered = prefos_recover(run->pre, &request, &in, &out);
    return 0;
}

static int presolves(void)
{
    uint64_t state = 0x510e527fade682d1ull;
    for (int round = 0; round < 4; ++round)
    {
        static Problem t;
        random_problem(&state, &t);
        if (round % 2)
        {
            t.p.n_cones = t.p.n_affine = 0;
            t.p.G = (PreFOSSparse){0, P_COLS, 0, NULL, NULL, NULL};
        }
        for (int preset = 0; preset < 2; ++preset)
        {
            static Run serial, run;
            CHECK(presolve_with(&t, (PreFOSPreset) preset, 1, &serial) == 0);
            for (int threads = 2; threads <= 8; ++threads)
            {
                CHECK(presolve_with(&t, (PreFOSPreset) preset, threads, &run) == 0);
                CHECK(run.status == serial.status &&
                      run.recovered == serial.recovered);
                if (serial.status == PREFOS_OK)
                    CHECK(same_problem(prefos_reduced(serial.pre),
                                       prefos_reduced(run.pre)));
                if (serial.recovered == PREFOS_OK)
                    CHECK(same_bytes(serial.x, run.x, P_COLS, 8) &&
                          same_bytes(serial.y, run.y, P_ROWS, 8) &&
                          same_bytes(serial.z, run.z, P_COLS, 8) &&
                          same_bytes(serial.affine_z, run.affine_z,
                                     t.p.n_affine ? P_AFFINE : 0, 8));
                prefos_free(run.pre);
            }
            prefos_free(serial.pre);
        }
        problem_free(&t);
    }
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(copies, failures);
    RUN(keyed_copies, failures);
    RUN(builds, failures);
    RUN(uppers, failures);
    RUN(outputs, failures);
    RUN(workspaces, failures);
    RUN(presolves, failures);
    return failures != 0;
}
