/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "core/matrix.h"
#include "test.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* 3 x 4, rows given unsorted and with an explicit zero:
 *   [ 1 0 2 0 ]
 *   [ 0 0 0 0 ]
 *   [ 0 3 0 4 ] */
static SpStatus small(SpMatrix *A)
{
    const int64_t start[] = {0, 3, 3, 5};
    const int32_t col[] = {2, 0, 1, 3, 1};
    const double val[] = {2.0, 1.0, 0.0, 4.0, 3.0};
    return sp_matrix_from_csr(A, 3, 4, start, col, val);
}

/* small(A) and its transpose, each the twin matrix of the other. */
static SpStatus small_pair(SpMatrix *A, SpMatrix *T)
{
    const SpStatus status = small(A);
    return status == SP_OK ? sp_matrix_transpose(A, T) : status;
}

/* Empty matrices of the given shape, each the twin matrix of the other. */
static SpStatus empty_pair(SpMatrix *A, SpMatrix *T, int32_t rows, int32_t cols)
{
    int64_t *start = calloc((size_t) rows + 1, sizeof(int64_t));
    SpStatus status =
        start ? sp_matrix_from_csr(A, rows, cols, start, NULL, NULL) : SP_NO_MEMORY;
    if (status == SP_OK) status = sp_matrix_transpose(A, T);
    free(start);
    return status;
}

/* M(row, col), zero when absent. */
static double get(const SpMatrix *M, const SpMatrix *T, int32_t row, int32_t col)
{
    const int64_t p = sp_matrix_find(M, T, row, col);
    return p < 0 ? 0.0 : M->val[p];
}

/* Both matrices are valid storage, and their entries pair one to one. */
static bool pair_valid(const SpMatrix *A, const SpMatrix *T)
{
    return sp_matrix_check(A) && sp_matrix_check(T) && sp_matrix_twins(A, T) &&
           sp_matrix_twins(T, A);
}

static int construction(void)
{
    SpMatrix A, T;
    CHECK(small_pair(&A, &T) == SP_OK);
    CHECK(pair_valid(&A, &T) && A.nnz == 4 && T.rows == 4 && T.cols == 3);
    CHECK(sp_matrix_len(&A, 0) == 2 && sp_matrix_cols(&A, 0)[0] == 0);
    /* Found through column 2 of A, shorter than row 0, and through row 1. */
    CHECK(get(&A, &T, 0, 2) == 2.0 && get(&A, &T, 1, 1) == 0.0);
    CHECK(get(&A, &T, 2, 1) == 3.0 && sp_matrix_find(&A, &T, 2, 2) == -1);
    /* In T, row 3 is shorter than its crossing line, row 2 of A. */
    CHECK(get(&T, &A, 3, 2) == 4.0 && get(&T, &A, 0, 0) == 1.0);
    sp_matrix_destroy(&A);
    sp_matrix_destroy(&T);

    const int64_t start[] = {0, 2};
    const int32_t duplicate[] = {1, 1}, outside[] = {0, 7};
    const double val[] = {1.0, 2.0}, nan[] = {1.0, NAN};
    CHECK(sp_matrix_from_csr(&A, 1, 4, start, duplicate, val) == SP_INVALID);
    CHECK(sp_matrix_from_csr(&A, 1, 4, start, outside, val) == SP_INVALID);
    CHECK(sp_matrix_from_csr(&A, 1, 4, start, outside, nan) == SP_INVALID);
    /* A duplicate that only sorting brings together, and bad row starts. */
    const int64_t three[] = {0, 3}, decreasing[] = {0, 2, 1}, offset[] = {1, 2};
    const int32_t apart[] = {3, 1, 3};
    const double vals[] = {1.0, 2.0, 3.0};
    CHECK(sp_matrix_from_csr(&A, 1, 4, three, apart, vals) == SP_INVALID);
    CHECK(sp_matrix_from_csr(&A, 2, 4, decreasing, outside, val) == SP_INVALID);
    CHECK(sp_matrix_from_csr(&A, 1, 4, offset, outside, val) == SP_INVALID);
    return 0;
}

/* Whether a matrix and a CSR matrix hold the same rows, in the same order. */
static bool same_rows(const SpMatrix *A, const SpCsr *csr)
{
    if (A->rows != csr->rows || A->cols != csr->cols || A->nnz != csr->nnz)
        return false;
    for (int32_t i = 0; i < A->rows; ++i)
    {
        const int64_t length = csr->row_start[i + 1] - csr->row_start[i];
        if (sp_matrix_len(A, i) != length) return false;
        const int64_t at = csr->row_start[i];
        for (int64_t k = 0; k < length; ++k)
            if (sp_matrix_cols(A, i)[k] != csr->col[at + k] ||
                sp_matrix_vals(A, i)[k] != csr->val[at + k])
                return false;
    }
    return true;
}

/* The CSR copy keeps sorted rows as they are, sorts the others (a long one through
 * the merge sort), drops zeros and rejects what sp_matrix_from_csr rejects. */
static int copies(void)
{
    enum
    {
        LONG = 40
    };
    int64_t start[] = {0, 3, 3, 5, 5 + LONG};
    int32_t col[5 + LONG] = {2, 0, 1, 1, 3};
    double val[5 + LONG] = {2.0, 1.0, 0.0, 3.0, 4.0};
    for (int k = 0; k < LONG; ++k)
    {
        col[5 + k] = LONG - 1 - k;
        val[5 + k] = (double) (k + 1);
    }
    SpMatrix A;
    SpCsr csr;
    CHECK(sp_matrix_from_csr(&A, 4, LONG, start, col, val) == SP_OK);
    CHECK(sp_csr_copy(&csr, 4, LONG, start, col, val, NULL) == SP_OK);
    CHECK(sp_matrix_check(&A) && same_rows(&A, &csr) && csr.nnz == 4 + LONG);
    CHECK(csr.row_start[1] == 2 && csr.col[0] == 0 && csr.col[1] == 2);
    CHECK(csr.col[2] == 1 && csr.val[2] == 3.0); /* sorted row: as it was */
    for (int k = 0; k < LONG; ++k)
        CHECK(csr.col[4 + k] == k && csr.val[4 + k] == (double) (LONG - k));
    sp_matrix_destroy(&A);
    sp_csr_destroy(&csr);
    col[5 + LONG / 2] = col[5];
    CHECK(sp_csr_copy(&csr, 4, LONG, start, col, val, NULL) == SP_INVALID);
    CHECK(sp_matrix_from_csr(&A, 4, LONG, start, col, val) == SP_INVALID);
    col[5 + LONG / 2] = LONG;
    CHECK(sp_csr_copy(&csr, 4, LONG, start, col, val, NULL) == SP_INVALID);
    CHECK(csr.row_start == NULL && csr.nnz == 0);
    return 0;
}

static int transpose(void)
{
    SpMatrix A, T;
    CHECK(small_pair(&A, &T) == SP_OK);
    CHECK(pair_valid(&A, &T) && T.nnz == 4);
    for (int32_t i = 0; i < A.rows; ++i)
        for (int32_t j = 0; j < A.cols; ++j)
            CHECK(get(&A, &T, i, j) == get(&T, &A, j, i));
    sp_matrix_destroy(&A);
    sp_matrix_destroy(&T);
    return 0;
}

/* The full pattern of a symmetric matrix from its upper triangle:
 *   [ 2 1 0 ]
 *   [ 1 0 3 ]
 *   [ 0 3 5 ] */
static SpStatus small_symmetric(SpMatrix *Q)
{
    const int64_t start[] = {0, 2, 3, 4};
    const int32_t col[] = {0, 1, 2, 2};
    const double val[] = {2.0, 1.0, 3.0, 5.0};
    return sp_matrix_from_upper(Q, 3, start, col, val, NULL);
}

static int symmetric(void)
{
    SpMatrix Q;
    CHECK(small_symmetric(&Q) == SP_OK);
    CHECK(sp_matrix_check(&Q) && sp_matrix_twins(&Q, &Q) && Q.nnz == 6);
    CHECK(get(&Q, &Q, 1, 0) == 1.0 && get(&Q, &Q, 0, 1) == 1.0);
    CHECK(get(&Q, &Q, 1, 1) == 0.0 && get(&Q, &Q, 2, 2) == 5.0);
    /* Every row in increasing column order; a diagonal entry is its own twin. */
    CHECK(sp_matrix_cols(&Q, 2)[0] == 1 && sp_matrix_cols(&Q, 2)[1] == 2);
    const int64_t diagonal = sp_matrix_find(&Q, &Q, 0, 0);
    CHECK(Q.twin[diagonal] == diagonal);
    /* Removing (0, 1) removes (1, 0); removing the diagonal (2, 2) one entry. */
    sp_matrix_remove(&Q, &Q, 0, sp_matrix_find(&Q, &Q, 0, 1));
    sp_matrix_remove(&Q, &Q, 2, sp_matrix_find(&Q, &Q, 2, 2));
    CHECK(sp_matrix_check(&Q) && sp_matrix_twins(&Q, &Q) && Q.nnz == 3);
    CHECK(get(&Q, &Q, 1, 0) == 0.0 && get(&Q, &Q, 0, 0) == 2.0);
    CHECK(sp_matrix_insert(&Q, &Q, 1, 1, 4.0) == SP_OK && Q.nnz == 4);
    CHECK(sp_matrix_insert(&Q, &Q, 2, 0, -1.0) == SP_OK && Q.nnz == 6);
    CHECK(sp_matrix_check(&Q) && sp_matrix_twins(&Q, &Q));
    CHECK(get(&Q, &Q, 0, 2) == -1.0 && get(&Q, &Q, 1, 1) == 4.0);
    sp_matrix_destroy(&Q);
    return 0;
}

static int editing(void)
{
    SpMatrix A, T;
    CHECK(small_pair(&A, &T) == SP_OK);
    CHECK(sp_matrix_insert(&A, &T, 1, 3, 5.0) == SP_OK && get(&A, &T, 1, 3) == 5.0);
    /* An entry joins the end of its row and of its column: row 0 is (0, 2, 1). */
    CHECK(sp_matrix_insert(&A, &T, 0, 1, -1.0) == SP_OK);
    CHECK(sp_matrix_len(&A, 0) == 3 && sp_matrix_cols(&A, 0)[2] == 1 &&
          sp_matrix_vals(&A, 0)[2] == -1.0 && sp_matrix_cols(&T, 1)[1] == 0);
    sp_matrix_update(&A, &T, sp_matrix_find(&A, &T, 0, 1), 7.0);
    CHECK(get(&T, &A, 1, 0) == 7.0 && A.nnz == 6 && T.nnz == 6);
    CHECK(sp_matrix_insert(&A, &T, 1, 0, 0.0) == SP_INVALID);
    CHECK(sp_matrix_insert(&A, &T, 1, 4, 1.0) == SP_INVALID);
    CHECK(sp_matrix_insert(&A, &T, 1, 0, INFINITY) == SP_INVALID);
    /* Removing (0, 0): the last entry of row 0, (0, 1), takes its place. */
    sp_matrix_remove(&A, &T, 0, sp_matrix_find(&A, &T, 0, 0));
    CHECK(A.nnz == 5 && sp_matrix_cols(&A, 0)[0] == 1 &&
          sp_matrix_cols(&A, 0)[1] == 2 && sp_matrix_len(&T, 0) == 0);
    CHECK(pair_valid(&A, &T));
    /* Row 2 goes as a whole: the twins of its entries, then the row. */
    for (int64_t p = A.span[2].start; p < A.span[2].end; ++p)
        sp_matrix_remove_twin(&A, &T, p);
    sp_matrix_clear_row(&A, 2);
    CHECK(A.nnz == 3 && sp_matrix_len(&A, 2) == 0 && pair_valid(&A, &T));
    int32_t first = -1;
    CHECK(sp_matrix_add_rows(&A, &T, 2, &first) == SP_OK && first == 3 &&
          A.rows == 5 && T.cols == 5);
    CHECK(sp_matrix_insert(&A, &T, 4, 2, 9.0) == SP_OK && get(&T, &A, 2, 4) == 9.0);
    CHECK(pair_valid(&A, &T));
    sp_matrix_destroy(&A);
    sp_matrix_destroy(&T);
    return 0;
}

/* Output rows come sorted by their new columns, whatever the order of their
 * entries in storage. */
static int output(void)
{
    enum
    {
        LONG = 40
    };
    SpMatrix A, T;
    SpCsr csr;
    CHECK(small_pair(&A, &T) == SP_OK);
    CHECK(sp_matrix_insert(&A, &T, 0, 1, -1.0) == SP_OK); /* row 0: 0, 2, 1 */
    /* Drop row 1 and column 2; keep the order of the rest. */
    const int32_t row_of[] = {0, 2}, col_map[] = {0, 1, -1, 2};
    CHECK(sp_matrix_to_csr(&A, &T, row_of, 2, col_map, 3, false, &csr, NULL) ==
          SP_OK);
    CHECK(csr.nnz == 4 && csr.row_start[1] == 2 && csr.row_start[2] == 4);
    CHECK(csr.col[0] == 0 && csr.val[0] == 1.0 && csr.col[1] == 1 &&
          csr.val[1] == -1.0);
    CHECK(csr.col[2] == 1 && csr.val[2] == 3.0 && csr.col[3] == 2 &&
          csr.val[3] == 4.0);
    sp_csr_destroy(&csr);
    sp_matrix_destroy(&A);
    sp_matrix_destroy(&T);
    /* A long row filled in decreasing order comes out sorted. */
    CHECK(empty_pair(&A, &T, 1, LONG) == SP_OK);
    int32_t all[LONG];
    for (int32_t k = 0; k < LONG; ++k)
    {
        all[k] = k;
        CHECK(sp_matrix_insert(&A, &T, 0, LONG - 1 - k, 1.0 + k) == SP_OK);
    }
    const int32_t only[] = {0};
    CHECK(sp_matrix_to_csr(&A, &T, only, 1, all, LONG, false, &csr, NULL) == SP_OK);
    for (int32_t k = 0; k < LONG; ++k)
        CHECK(csr.col[k] == k && csr.val[k] == (double) (LONG - k));
    sp_csr_destroy(&csr);
    sp_matrix_destroy(&A);
    sp_matrix_destroy(&T);
    /* The upper triangle of a symmetric matrix, its rows and columns renumbered in
     * reverse: row 0 (old 2) holds 5 and 3, row 1 (old 1) the 1 now in column 2,
     * row 2 (old 0) the 2. */
    SpMatrix Q;
    CHECK(small_symmetric(&Q) == SP_OK);
    const int32_t reverse[] = {2, 1, 0};
    CHECK(sp_matrix_to_csr(&Q, &Q, reverse, 3, reverse, 3, true, &csr, NULL) ==
          SP_OK);
    CHECK(csr.nnz == 4 && csr.row_start[1] == 2 && csr.row_start[2] == 3);
    CHECK(csr.col[0] == 0 && csr.val[0] == 5.0 && csr.col[1] == 1 &&
          csr.val[1] == 3.0);
    CHECK(csr.col[2] == 2 && csr.val[2] == 1.0 && csr.col[3] == 2 &&
          csr.val[3] == 2.0);
    sp_csr_destroy(&csr);
    sp_matrix_destroy(&Q);
    return 0;
}

static uint64_t next_random(uint64_t *state)
{
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return *state * 2685821657736338717ull;
}

static int32_t random_below(uint64_t *state, int32_t bound)
{
    return (int32_t) (next_random(state) % (uint64_t) bound);
}

/* A nonzero small integer. */
static double random_value(uint64_t *state)
{
    const double v = (double) (random_below(state, 18) - 9);
    return v >= 0.0 ? v + 1.0 : v;
}

enum
{
    RE_ROWS = 40,
    RE_COLS = 30,
    RE_STEPS = 20000
};

/* Random edits of a pair against a dense copy: insertions and value changes,
 * removals of entries, removals of whole rows (through A) and whole columns
 * (through A'), and rows filled with every column, which make rows and columns
 * move and both storages repack. After every step both matrices are valid and every
 * entry has its twin. */
static int random_pair(void)
{
    static double dense[RE_ROWS][RE_COLS];
    memset(dense, 0, sizeof(dense));
    SpMatrix A, T;
    CHECK(empty_pair(&A, &T, RE_ROWS, RE_COLS) == SP_OK);
    uint64_t state = 0x853c49e6748fea9bull;
    int64_t moves = 0, repacks = 0, lines = 0;
    for (int step = 0; step < RE_STEPS; ++step)
    {
        const int32_t i = random_below(&state, RE_ROWS),
                      j = random_below(&state, RE_COLS),
                      action = random_below(&state, 40);
        const int64_t row_start = A.span[i].start, col_start = T.span[j].start;
        const int64_t capacity = A.capacity + T.capacity;
        const int64_t p = sp_matrix_find(&A, &T, i, j);
        CHECK((p >= 0) == (dense[i][j] != 0.0) &&
              (p < 0 || A.val[p] == dense[i][j]));
        if (action < 20)
        {
            const double v = random_value(&state);
            if (p < 0)
                CHECK(sp_matrix_insert(&A, &T, i, j, v) == SP_OK);
            else
                sp_matrix_update(&A, &T, p, v);
            dense[i][j] = v;
        }
        else if (action < 36 && p >= 0)
        {
            sp_matrix_remove(&A, &T, i, p);
            dense[i][j] = 0.0;
        }
        else if (action == 36)
        {
            for (int64_t q = A.span[i].start; q < A.span[i].end; ++q)
                sp_matrix_remove_twin(&A, &T, q);
            sp_matrix_clear_row(&A, i);
            for (int32_t k = 0; k < RE_COLS; ++k) dense[i][k] = 0.0;
            ++lines;
        }
        else if (action == 37)
        {
            for (int64_t q = T.span[j].start; q < T.span[j].end; ++q)
                sp_matrix_remove_twin(&T, &A, q);
            sp_matrix_clear_row(&T, j);
            for (int32_t k = 0; k < RE_ROWS; ++k) dense[k][j] = 0.0;
            ++lines;
        }
        else if (action == 38)
            for (int32_t k = 0; k < RE_COLS; ++k)
                if (dense[i][k] == 0.0)
                {
                    dense[i][k] = random_value(&state);
                    CHECK(sp_matrix_insert(&A, &T, i, k, dense[i][k]) == SP_OK);
                }
        repacks += A.capacity + T.capacity != capacity;
        moves += A.capacity + T.capacity == capacity &&
                 (A.span[i].start != row_start || T.span[j].start != col_start);
        CHECK(pair_valid(&A, &T));
    }
    int64_t nnz = 0;
    for (int32_t i = 0; i < RE_ROWS; ++i)
        for (int32_t j = 0; j < RE_COLS; ++j)
        {
            CHECK(get(&A, &T, i, j) == dense[i][j] &&
                  get(&T, &A, j, i) == dense[i][j]);
            nnz += dense[i][j] != 0.0;
        }
    CHECK(nnz == A.nnz && moves > 0 && repacks > 0 && lines > 0);
    sp_matrix_destroy(&A);
    sp_matrix_destroy(&T);
    return 0;
}

/* The same for a symmetric matrix, its own twin matrix: an entry off the diagonal
 * comes and goes with its mirror image, a diagonal entry is its own twin, and a
 * line leaves as a column of Q does. */
static int random_symmetric(void)
{
    static double dense[RE_COLS][RE_COLS];
    memset(dense, 0, sizeof(dense));
    const int64_t start[RE_COLS + 1] = {0};
    SpMatrix Q;
    CHECK(sp_matrix_from_upper(&Q, RE_COLS, start, NULL, NULL, NULL) == SP_OK);
    uint64_t state = 0xda3e39cb94b95bdbull;
    int64_t moves = 0, repacks = 0, diagonal = 0;
    for (int step = 0; step < RE_STEPS; ++step)
    {
        const int32_t i = random_below(&state, RE_COLS),
                      j = random_below(&state, RE_COLS),
                      action = random_below(&state, 40);
        const int64_t row_start = Q.span[i].start, capacity = Q.capacity;
        const int64_t p = sp_matrix_find(&Q, &Q, i, j);
        CHECK((p >= 0) == (dense[i][j] != 0.0) &&
              (p < 0 || Q.val[p] == dense[i][j]));
        if (action < 20)
        {
            const double v = random_value(&state);
            if (p < 0)
                CHECK(sp_matrix_insert(&Q, &Q, i, j, v) == SP_OK);
            else
                sp_matrix_update(&Q, &Q, p, v);
            dense[i][j] = dense[j][i] = v;
            diagonal += i == j;
        }
        else if (action < 37 && p >= 0)
        {
            sp_matrix_remove(&Q, &Q, i, p);
            dense[i][j] = dense[j][i] = 0.0;
        }
        else if (action == 37)
        {
            for (int64_t q = Q.span[j].start; q < Q.span[j].end; ++q)
                if (Q.col[q] != j) sp_matrix_remove_twin(&Q, &Q, q);
            sp_matrix_clear_row(&Q, j);
            for (int32_t k = 0; k < RE_COLS; ++k) dense[j][k] = dense[k][j] = 0.0;
        }
        else if (action == 38)
            for (int32_t k = 0; k < RE_COLS; ++k)
                if (dense[i][k] == 0.0)
                {
                    dense[i][k] = dense[k][i] = random_value(&state);
                    CHECK(sp_matrix_insert(&Q, &Q, i, k, dense[i][k]) == SP_OK);
                }
        repacks += Q.capacity != capacity;
        moves += Q.capacity == capacity && Q.span[i].start != row_start;
        CHECK(sp_matrix_check(&Q) && sp_matrix_twins(&Q, &Q));
    }
    int64_t nnz = 0;
    for (int32_t i = 0; i < RE_COLS; ++i)
        for (int32_t j = 0; j < RE_COLS; ++j)
        {
            CHECK(get(&Q, &Q, i, j) == dense[i][j]);
            nnz += dense[i][j] != 0.0;
        }
    CHECK(nnz == Q.nnz && moves > 0 && repacks > 0 && diagonal > 0);
    sp_matrix_destroy(&Q);
    return 0;
}

/* Rows compared through a position map: the order of their entries does not
 * matter; their columns and the ratio do; the map comes back clean. */
static int multiples(void)
{
    enum
    {
        ROWS = 6,
        COLS = 6
    };
    /* Inserted in this order: row 1 is 2 x row 0 with its entries permuted; row 2
     * is shorter; row 3 has another column; row 4 is off by 1e-9 in one entry,
     * row 5 by 1e-15, within the tolerance of sp_proportional. */
    static const int32_t cols[ROWS][3] = {{0, 3, 5}, {5, 0, 3}, {0, 3, -1},
                                          {0, 3, 4}, {5, 0, 3}, {3, 5, 0}};
    static const double vals[ROWS][3] = {{1, 2, -4},
                                         {-8, 2, 4},
                                         {2, 4, 0},
                                         {2, 4, -8},
                                         {-8, 2, 4 * (1 + 1e-9)},
                                         {4, -8 * (1 + 1e-15), 2}};
    SpMatrix A, T;
    CHECK(empty_pair(&A, &T, ROWS, COLS) == SP_OK);
    for (int32_t i = 0; i < ROWS; ++i)
        for (int k = 0; k < 3 && cols[i][k] >= 0; ++k)
            CHECK(sp_matrix_insert(&A, &T, i, cols[i][k], vals[i][k]) == SP_OK);
    const SpNumerics nm = sp_numerics_default();
    int32_t map[COLS];
    for (int32_t c = 0; c < COLS; ++c) map[c] = -1;
    CHECK(sp_matrix_multiple(&A, 1, 0, 2.0, map, &nm));
    CHECK(sp_matrix_multiple(&A, 0, 1, 0.5, map, &nm));
    CHECK(sp_matrix_multiple(&A, 5, 0, 2.0, map, &nm));
    CHECK(!sp_matrix_multiple(&A, 1, 0, -2.0, map, &nm));
    CHECK(!sp_matrix_multiple(&A, 2, 0, 2.0, map, &nm));
    CHECK(!sp_matrix_multiple(&A, 0, 2, 0.5, map, &nm));
    CHECK(!sp_matrix_multiple(&A, 3, 0, 2.0, map, &nm));
    CHECK(!sp_matrix_multiple(&A, 4, 0, 2.0, map, &nm));
    CHECK(!sp_matrix_multiple(&A, 0, 0, 0.0, map, &nm));
    CHECK(!sp_matrix_multiple(&A, 0, 0, INFINITY, map, &nm));
    for (int32_t c = 0; c < COLS; ++c) CHECK(map[c] == -1);
    /* Several rows against one scattered row. */
    sp_matrix_scatter(&A, 0, map);
    CHECK(map[0] == 0 && map[3] == 1 && map[5] == 2 && map[4] == -1);
    CHECK(sp_matrix_multiple_of_scattered(&A, 1, 0, 2.0, map, &nm));
    CHECK(sp_matrix_multiple_of_scattered(&A, 5, 0, 2.0, map, &nm));
    CHECK(!sp_matrix_multiple_of_scattered(&A, 3, 0, 2.0, map, &nm));
    sp_matrix_gather(&A, 0, map);
    for (int32_t c = 0; c < COLS; ++c) CHECK(map[c] == -1);
    /* Columns are rows of T. Without row 4, column 3 is 2 x column 0; column 5
     * holds fewer rows. */
    int32_t rows[ROWS];
    for (int32_t r = 0; r < ROWS; ++r) rows[r] = -1;
    CHECK(!sp_matrix_multiple(&T, 3, 0, 2.0, rows, &nm));
    for (int64_t p = A.span[4].start; p < A.span[4].end; ++p)
        sp_matrix_remove_twin(&A, &T, p);
    sp_matrix_clear_row(&A, 4);
    CHECK(sp_matrix_multiple(&T, 3, 0, 2.0, rows, &nm));
    CHECK(!sp_matrix_multiple(&T, 5, 0, -4.0, rows, &nm));
    for (int32_t r = 0; r < ROWS; ++r) CHECK(rows[r] == -1);
    sp_matrix_destroy(&A);
    sp_matrix_destroy(&T);
    return 0;
}

enum
{
    RT_ROWS = 60,
    RT_COLS = 50
};

/* The same storage, bit for bit: spans, entries and twins. */
static bool same_storage(const SpMatrix *A, const SpMatrix *B)
{
    if (A->rows != B->rows || A->cols != B->cols || A->nnz != B->nnz ||
        A->used != B->used || A->capacity != B->capacity)
        return false;
    for (int32_t i = 0; i < A->rows; ++i)
    {
        const SpSpan a = A->span[i], b = B->span[i];
        if (a.start != b.start || a.end != b.end || a.limit != b.limit) return false;
        for (int64_t p = a.start; p < a.end; ++p)
            if (A->col[p] != B->col[p] || A->val[p] != B->val[p] ||
                A->twin[p] != B->twin[p])
                return false;
    }
    return true;
}

static void shuffle(uint64_t *state, int32_t *x, int32_t count)
{
    for (int32_t k = count - 1; k > 0; --k)
    {
        const int32_t r = random_below(state, k + 1), t = x[k];
        x[k] = x[r];
        x[r] = t;
    }
}

/* A random CSR matrix given unsorted, with explicit zeros, without duplicates;
 * every fifth row and every seventh column empty. */
static void random_csr(uint64_t *state, int density, int64_t *start, int32_t *col,
                       double *val)
{
    int64_t at = start[0] = 0;
    for (int32_t i = 0; i < RT_ROWS; ++i)
    {
        int32_t order[RT_COLS];
        for (int32_t c = 0; c < RT_COLS; ++c) order[c] = c;
        shuffle(state, order, RT_COLS);
        for (int32_t k = 0; k < RT_COLS && i % 5 != 4; ++k)
        {
            if (order[k] % 7 == 6 || random_below(state, 100) >= density) continue;
            col[at] = order[k];
            val[at++] = random_below(state, 10) == 0 ? 0.0 : random_value(state);
        }
        start[i + 1] = at;
    }
}

/* sp_matrix_build from a validated copy makes the storage, twins included, that
 * sp_matrix_from_csr and sp_matrix_transpose make from it, and emitting every row
 * and column gives the copy back; also with no rows, with no entries, and with
 * fewer entries than columns (1%), whose twins are linked by entries. */
static int build_round_trip(void)
{
    static int64_t start[RT_ROWS + 1];
    static int32_t col[RT_ROWS * RT_COLS];
    static double val[RT_ROWS * RT_COLS];
    int32_t rows[RT_ROWS], cols[RT_COLS];
    for (int32_t i = 0; i < RT_ROWS; ++i) rows[i] = i;
    for (int32_t c = 0; c < RT_COLS; ++c) cols[c] = c;
    uint64_t state = 0x9e3779b97f4a7c15ull;
    const int densities[] = {0, 1, 5, 50, 95};
    for (int d = 0; d < 5; ++d)
        for (int32_t m = 0; m <= RT_ROWS; m += RT_ROWS)
        {
            random_csr(&state, densities[d], start, col, val);
            if (densities[d] == 1 && m > 0)
                CHECK(start[m] > 0 && start[m] < RT_COLS);
            SpCsr csr, out;
            SpMatrix A, T, B, U;
            CHECK(sp_csr_copy(&csr, m, RT_COLS, start, col, val, NULL) == SP_OK);
            CHECK(sp_matrix_build(&A, &T, &csr, NULL) == SP_OK);
            CHECK(sp_matrix_from_csr(&B, m, RT_COLS, csr.row_start, csr.col,
                                     csr.val) == SP_OK);
            CHECK(sp_matrix_transpose(&B, &U) == SP_OK);
            CHECK(pair_valid(&A, &T) && same_storage(&A, &B) &&
                  same_storage(&T, &U) && same_rows(&A, &csr));
            CHECK(sp_matrix_to_csr(&A, &T, rows, m, cols, RT_COLS, false, &out,
                                   NULL) == SP_OK);
            CHECK(same_rows(&A, &out));
            sp_csr_destroy(&out);
            sp_csr_destroy(&csr);
            sp_matrix_destroy(&A);
            sp_matrix_destroy(&T);
            sp_matrix_destroy(&B);
            sp_matrix_destroy(&U);
        }
    return 0;
}

/* A' with more lines than entries is laid out from its entries: its empty lines
 * keep zero spans and hold no room, the others lie in line order; on a pool the
 * same storage. Empty lines then gain entries, and lose them, as any line does. */
static int wide_lines(void)
{
    enum
    {
        ROWS = 3,
        COLS = 1000
    };
    const int64_t start[ROWS + 1] = {0, 2, 3, 5};
    const int32_t col[5] = {7, 900, 64, 7, 999};
    const double val[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    const SpCsr csr = {.rows = ROWS,
                       .cols = COLS,
                       .nnz = 5,
                       .row_start = (int64_t *) start,
                       .col = (int32_t *) col,
                       .val = (double *) val};
    SpMatrix A, T, B, U;
    CHECK(sp_matrix_build(&A, &T, &csr, NULL) == SP_OK);
    CHECK(pair_valid(&A, &T) && T.held == T.used);
    int64_t last = -1;
    for (int32_t c = 0; c < COLS; ++c)
    {
        const SpSpan s = T.span[c];
        if (sp_matrix_len(&T, c) == 0)
            CHECK(s.start == 0 && s.end == 0 && s.limit == 0);
        else
        {
            CHECK(s.start > last);
            last = s.start;
        }
    }
    SpPool *pool = NULL;
    if (sp_pool_create(&pool, 4) == SP_OK && pool)
    {
        CHECK(sp_matrix_build(&B, &U, &csr, pool) == SP_OK);
        CHECK(same_storage(&A, &B) && same_storage(&T, &U) && U.held == T.held);
        sp_matrix_destroy(&B);
        sp_matrix_destroy(&U);
        sp_pool_destroy(pool);
    }
    for (int32_t c = 0; c < COLS; c += 37)
        CHECK(sp_matrix_insert(&A, &T, c % ROWS, c, 1.0 + c) == SP_OK ||
              sp_matrix_find(&A, &T, c % ROWS, c) >= 0);
    CHECK(pair_valid(&A, &T));
    for (int32_t c = 0; c < COLS; c += 74)
    {
        const int64_t p = sp_matrix_find(&A, &T, c % ROWS, c);
        if (p >= 0) sp_matrix_remove(&A, &T, c % ROWS, p);
    }
    CHECK(pair_valid(&A, &T));
    sp_matrix_destroy(&A);
    sp_matrix_destroy(&T);
    return 0;
}

/* Output row r of `out` holds exactly the entries (col_map[j], dense[i][j]) of
 * row i = row_of[r] with col_map[j] >= least(r), in increasing column order. */
static bool emitted(const SpCsr *out, int32_t r, int32_t i, const double *dense,
                    int32_t cols, const int32_t *col_map, int32_t least)
{
    int64_t expected = 0;
    for (int32_t j = 0; j < cols; ++j)
        expected += dense[(int64_t) i * cols + j] != 0.0 && col_map[j] >= least;
    const int64_t first = out->row_start[r], last = out->row_start[r + 1];
    if (last - first != expected) return false;
    for (int64_t k = first; k < last; ++k)
    {
        int32_t j = 0;
        while (j < cols && col_map[j] != out->col[k]) ++j;
        if (j == cols || out->col[k] < least ||
            (k > first && out->col[k - 1] >= out->col[k]) ||
            out->val[k] != dense[(int64_t) i * cols + j])
            return false;
    }
    return true;
}

/* Rows that insertions leave out of column order come out sorted: few short ones
 * (sorted one by one), and many long ones (written again in a sweep over the twin
 * matrix), for some rows in any order, the columns renumbered in any order or
 * dropped; keyed, with empty rows between; and the upper triangle of a symmetric
 * matrix. */
static int emit_orders(void)
{
    static double dense[RT_ROWS * RT_COLS], sym[RT_COLS * RT_COLS];
    uint64_t state = 0x2545f4914f6cdd1dull;
    const int densities[] = {2, 70};
    for (int d = 0; d < 2; ++d)
    {
        SpMatrix A, T, Q;
        CHECK(empty_pair(&A, &T, RT_ROWS, RT_COLS) == SP_OK);
        const int64_t none[RT_COLS + 1] = {0};
        CHECK(sp_matrix_from_upper(&Q, RT_COLS, none, NULL, NULL, NULL) == SP_OK);
        memset(dense, 0, sizeof(dense));
        memset(sym, 0, sizeof(sym));
        int32_t cell[RT_ROWS * RT_COLS];
        for (int32_t k = 0; k < RT_ROWS * RT_COLS; ++k) cell[k] = k;
        shuffle(&state, cell, RT_ROWS * RT_COLS);
        for (int32_t k = 0; k < RT_ROWS * RT_COLS; ++k)
        {
            if (random_below(&state, 100) >= densities[d]) continue;
            const int32_t i = cell[k] / RT_COLS, j = cell[k] % RT_COLS;
            dense[cell[k]] = random_value(&state);
            CHECK(sp_matrix_insert(&A, &T, i, j, dense[cell[k]]) == SP_OK);
            if (i >= RT_COLS || sym[i * RT_COLS + j] != 0.0) continue;
            sym[i * RT_COLS + j] = sym[j * RT_COLS + i] = dense[cell[k]];
            CHECK(sp_matrix_insert(&Q, &Q, i, j, dense[cell[k]]) == SP_OK);
        }
        CHECK(pair_valid(&A, &T) && sp_matrix_twins(&Q, &Q));
        /* Ten rows and eight columns dropped, the rest in random orders. */
        int32_t row_of[RT_ROWS], col_map[RT_COLS], key[RT_ROWS];
        for (int32_t i = 0; i < RT_ROWS; ++i) row_of[i] = i;
        for (int32_t j = 0; j < RT_COLS; ++j) col_map[j] = j < RT_COLS - 8 ? j : -1;
        shuffle(&state, row_of, RT_ROWS);
        shuffle(&state, col_map, RT_COLS);
        const int32_t rows = RT_ROWS - 10, cols = RT_COLS - 8;
        SpCsr out;
        CHECK(sp_matrix_to_csr(&A, &T, row_of, rows, col_map, cols, false, &out,
                               NULL) == SP_OK);
        for (int32_t r = 0; r < rows; ++r)
            CHECK(emitted(&out, r, row_of[r], dense, RT_COLS, col_map, 0));
        sp_csr_destroy(&out);
        for (int32_t t = 0; t < rows; ++t) key[t] = 2 * t + 1;
        CHECK(sp_matrix_to_csr_keyed(&A, &T, row_of, key, rows, 2 * rows + 1,
                                     col_map, cols, &out, NULL) == SP_OK);
        for (int32_t t = 0; t < rows; ++t)
            CHECK(emitted(&out, key[t], row_of[t], dense, RT_COLS, col_map, 0) &&
                  out.row_start[key[t]] == out.row_start[key[t] - 1]);
        CHECK(out.row_start[2 * rows + 1] == out.row_start[2 * rows]);
        sp_csr_destroy(&out);
        /* Q's rows renumbered as its columns: output row r is row perm[r]. */
        int32_t perm[RT_COLS], map[RT_COLS];
        for (int32_t j = 0; j < RT_COLS; ++j) perm[j] = j;
        shuffle(&state, perm, RT_COLS);
        for (int32_t r = 0; r < RT_COLS; ++r) map[perm[r]] = r;
        CHECK(sp_matrix_to_csr(&Q, &Q, perm, RT_COLS, map, RT_COLS, true, &out,
                               NULL) == SP_OK);
        for (int32_t r = 0; r < RT_COLS; ++r)
            CHECK(emitted(&out, r, perm[r], sym, RT_COLS, map, r));
        sp_csr_destroy(&out);
        sp_matrix_destroy(&A);
        sp_matrix_destroy(&T);
        sp_matrix_destroy(&Q);
    }
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(construction, failures);
    RUN(copies, failures);
    RUN(transpose, failures);
    RUN(symmetric, failures);
    RUN(editing, failures);
    RUN(output, failures);
    RUN(build_round_trip, failures);
    RUN(wide_lines, failures);
    RUN(emit_orders, failures);
    RUN(random_pair, failures);
    RUN(random_symmetric, failures);
    RUN(multiples, failures);
    return failures != 0;
}
