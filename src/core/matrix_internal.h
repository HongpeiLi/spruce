/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* What matrix.c and its versions on a pool, matrix_pool.c, share: the room policy,
 * the allocation of storage and output, the copy of an input row and of a row to
 * output, and the versions on a pool that matrix.c hands its work to when it is
 * given one (design §6.6, §12.7). Not for other modules. */

#ifndef SP_MATRIX_INTERNAL_H
#define SP_MATRIX_INTERNAL_H

#include "matrix.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Room given to a row of `length` entries: the entries plus half again, at least
 * two. */
static inline int64_t room_for(int64_t length)
{
    return length + 2 + length / 2;
}

static inline void *allocate(int64_t count, size_t size)
{
    if (count < 0 || (uint64_t) count > SIZE_MAX / size) return NULL;
    return malloc((size_t) (count > 0 ? count : 1) * size);
}

/* Zeros from calloc: pages that nothing writes are never touched. */
static inline void *allocate_zeroed(int64_t count, size_t size)
{
    if (count < 0) return NULL;
    return calloc((size_t) (count > 0 ? count : 1), size);
}

static inline void free_storage(SpMatrix *A)
{
    free(A->col);
    free(A->val);
    free(A->twin);
    A->col = NULL;
    A->val = NULL;
    A->twin = NULL;
}

/* Storage for `room` entries plus a quarter for rows that move. */
static inline SpStatus allocate_storage(SpMatrix *A, int64_t room)
{
    const int64_t capacity = room + room / 4 + 16;
    A->col = allocate(capacity, sizeof(int32_t));
    A->val = allocate(capacity, sizeof(double));
    A->twin = allocate(capacity, sizeof(int32_t));
    if (!A->col || !A->val || !A->twin)
    {
        free_storage(A);
        return SP_NO_MEMORY;
    }
    A->capacity = capacity;
    A->used = 0;
    return SP_OK;
}

/* Row i's length: start[i + 1] if `counted`, else start[i + 1] - start[i]. */
static inline int64_t row_length(const int64_t *start, int32_t i, bool counted)
{
    return counted ? start[i + 1] : start[i + 1] - start[i];
}

/* Sorts entries by column: insertion sort for short rows, merge sort otherwise. */
static inline void sort_entries(int32_t *col, double *val, int64_t n,
                                int32_t *tmp_col, double *tmp_val)
{
    if (n <= 16)
    {
        for (int64_t k = 1; k < n; ++k)
        {
            const int32_t c = col[k];
            const double v = val[k];
            int64_t p = k;
            for (; p > 0 && col[p - 1] > c; --p)
            {
                col[p] = col[p - 1];
                val[p] = val[p - 1];
            }
            col[p] = c;
            val[p] = v;
        }
        return;
    }
    const int64_t half = n / 2;
    sort_entries(col, val, half, tmp_col, tmp_val);
    sort_entries(col + half, val + half, n - half, tmp_col, tmp_val);
    int64_t a = 0, b = half, k = 0;
    while (a < half && b < n)
    {
        const bool left = col[a] <= col[b];
        tmp_col[k] = left ? col[a] : col[b];
        tmp_val[k++] = left ? val[a++] : val[b++];
    }
    for (; a < half; ++a, ++k)
    {
        tmp_col[k] = col[a];
        tmp_val[k] = val[a];
    }
    for (; b < n; ++b, ++k)
    {
        tmp_col[k] = col[b];
        tmp_val[k] = val[b];
    }
    memcpy(col, tmp_col, (size_t) n * sizeof(int32_t));
    memcpy(val, tmp_val, (size_t) n * sizeof(double));
}

/* Copies the `length` entries of an input row to col_out and val_out without its
 * explicit zeros. Entries already in increasing column order are copied as they
 * are; only the others are sorted, in the output, with the scratch of the longest
 * row. Returns the number of entries kept, or -1 for a column outside [0, cols), a
 * nonfinite value or a duplicate column. */
static inline int64_t copy_row(const int32_t *col, const double *val, int64_t length,
                               int32_t cols, int32_t *col_out, double *val_out,
                               int32_t *tmp_col, double *tmp_val)
{
    int64_t kept = 0;
    int32_t last = -1;
    bool increasing = true;
    for (int64_t k = 0; k < length; ++k)
    {
        if (col[k] < 0 || col[k] >= cols || !isfinite(val[k])) return -1;
        if (val[k] == 0.0) continue;
        increasing = increasing && last < col[k];
        last = col[k];
        col_out[kept] = col[k];
        val_out[kept++] = val[k];
    }
    if (increasing) return kept;
    sort_entries(col_out, val_out, kept, tmp_col, tmp_val);
    for (int64_t k = 1; k < kept; ++k)
        if (col_out[k] == col_out[k - 1]) return -1;
    return kept;
}

/* Room for `nnz` entries of a CSR matrix with `rows` rows. */
static inline SpStatus allocate_csr(SpCsr *out, int32_t rows, int32_t cols,
                                    int64_t nnz)
{
    *out = (SpCsr) {rows, cols, 0, NULL, NULL, NULL};
    out->row_start = allocate((int64_t) rows + 1, sizeof(int64_t));
    out->col = allocate(nnz, sizeof(int32_t));
    out->val = allocate(nnz, sizeof(double));
    if (out->row_start && out->col && out->val) return SP_OK;
    sp_csr_destroy(out);
    return SP_NO_MEMORY;
}

/* An offset that leaves its row identically zero: +0, not -0, which the output must
 * give back. */
static inline bool zero_offset(double offset)
{
    return offset == 0.0 && !signbit(offset);
}

/* Row i of A into `out` from place `at` on, its columns renumbered and those below
 * `least` dropped; returns the place after it, and whether it came out in column
 * order. */
static inline int64_t row_to_csr(const SpMatrix *A, int32_t i,
                                 const int32_t *col_map, int32_t least, SpCsr *out,
                                 int64_t at, bool *sorted)
{
    const int64_t first = at;
    const SpSpan span = A->span[i];
    bool in_order = true;
    for (int64_t p = span.start; p < span.end; ++p)
    {
        const int32_t j = col_map[A->col[p]];
        if (j < least) continue;
        in_order = in_order && (at == first || out->col[at - 1] < j);
        out->col[at] = j;
        out->val[at++] = A->val[p];
    }
    *sorted = in_order;
    return at;
}

/* The comparisons that sorting n entries takes, about: n log2 n. */
static inline int64_t sort_work(int64_t n)
{
    int64_t levels = 0;
    for (int64_t k = 1; k < n; k *= 2) ++levels;
    return n * levels;
}

/* ---- On a pool (matrix_pool.c) ------------------------------------------- */

/* sp_csr_copy (offset NULL) and sp_csr_copy_keyed on a pool, their arguments
 * checked as they check them first. */
SpStatus sp_csr_copy_on(SpCsr *out, int32_t **key, double **offset_out, int32_t rows,
                        int32_t cols, const int64_t *row_start, const int32_t *col,
                        const double *val, const double *offset, SpPool *pool);

/* sp_matrix_build on a pool, for a matrix with rows. */
SpStatus sp_matrix_build_on(SpMatrix *A, SpMatrix *T, const SpCsr *csr,
                            SpPool *pool);

/* sp_matrix_from_upper on a pool, for n > 0. */
SpStatus sp_matrix_from_upper_on(SpMatrix *Q, int32_t n, const int64_t *row_start,
                                 const int32_t *col, const double *val,
                                 SpPool *pool);

/* sp_matrix_to_csr and sp_matrix_to_csr_keyed on a pool. */
SpStatus sp_matrix_rows_to_csr_on(const SpMatrix *A, const SpMatrix *T,
                                  const int32_t *row_of, const int32_t *key,
                                  int32_t count, int32_t rows,
                                  const int32_t *col_map, int32_t cols, bool upper,
                                  SpCsr *out, SpPool *pool);

#endif
