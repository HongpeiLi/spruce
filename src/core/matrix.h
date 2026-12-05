/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Sparse matrix with room to grow (design §6.1).
 *
 * Row i holds its entries in col[start, end) and val[start, end), sorted by column,
 * without duplicates or zeros; it may grow in place up to `limit`. A row that
 * outgrows its room moves to the end of the storage, and the storage is repacked
 * when the end is reached. Positions are therefore not stable across calls that may
 * grow a row: re-read a row's span after any such call. */

#ifndef PF_MATRIX_H
#define PF_MATRIX_H

#include "status.h"
#include <stdbool.h>
#include <stdint.h>

typedef struct
{
    int64_t start, end, limit;
} PfSpan;

typedef struct
{
    int32_t rows, cols;
    int64_t nnz; /* live entries */
    int64_t
        used; /* storage handed out to rows, including slack and abandoned room */
    int64_t capacity; /* storage allocated */
    PfSpan *span;     /* [rows] */
    int32_t *col;     /* [capacity] */
    double *val;      /* [capacity] */
} PfMatrix;

/* Compressed sparse rows, tightly packed: the input and output format. */
typedef struct
{
    int32_t rows, cols;
    int64_t nnz;
    int64_t *row_start; /* [rows + 1] */
    int32_t *col;
    double *val;
} PfCsr;

/* ---- Lifetime ----------------------------------------------------------- */

/* Copies a CSR matrix. Rows may be unsorted; explicit zeros are dropped. Returns
 * PF_INVALID for out-of-range or duplicate columns and for nonfinite values. Rows
 * in increasing column order are copied as they are; only the others are sorted. */
PfStatus pf_matrix_from_csr(PfMatrix *A, int32_t rows, int32_t cols,
                            const int64_t *row_start, const int32_t *col,
                            const double *val);

/* The same copy into tightly packed CSR. */
PfStatus pf_csr_copy(PfCsr *out, int32_t rows, int32_t cols,
                     const int64_t *row_start, const int32_t *col,
                     const double *val);

/* T = A' with the same room policy. */
PfStatus pf_matrix_transpose(const PfMatrix *A, PfMatrix *T);

void pf_matrix_destroy(PfMatrix *A);

/* ---- Reading ------------------------------------------------------------ */

static inline int64_t pf_matrix_len(const PfMatrix *A, int32_t row)
{
    return A->span[row].end - A->span[row].start;
}

static inline const int32_t *pf_matrix_cols(const PfMatrix *A, int32_t row)
{
    return A->col + A->span[row].start;
}

static inline const double *pf_matrix_vals(const PfMatrix *A, int32_t row)
{
    return A->val + A->span[row].start;
}

/* Position of (row, col) in the storage, or -1. */
int64_t pf_matrix_find(const PfMatrix *A, int32_t row, int32_t col);

/* Value at (row, col); zero when absent. */
double pf_matrix_get(const PfMatrix *A, int32_t row, int32_t col);

/* Offset, from the start of the row, of the first entry at offset `from` or later
 * whose column is >= col; the row's length when there is none. Offsets survive the
 * moves of a row, positions do not. A caller visiting columns in increasing order
 * passes the previous answer as `from`. */
int64_t pf_matrix_search(const PfMatrix *A, int32_t row, int64_t from, int32_t col);

/* ---- Writing ------------------------------------------------------------ */

/* Ensures that `row` can hold `length` entries without moving again. */
PfStatus pf_matrix_reserve(PfMatrix *A, int32_t row, int64_t length);

/* Sets a nonzero entry, inserting it if absent. */
PfStatus pf_matrix_set(PfMatrix *A, int32_t row, int32_t col, double value);

/* Removes an entry; returns whether it was present. */
bool pf_matrix_remove(PfMatrix *A, int32_t row, int32_t col);

/* The same at an offset from pf_matrix_search, which saves the search: insertion of
 * a nonzero entry that belongs at `offset`, and removal of the entry there. */
PfStatus pf_matrix_insert_at(PfMatrix *A, int32_t row, int64_t offset, int32_t col,
                             double value);
void pf_matrix_remove_at(PfMatrix *A, int32_t row, int64_t offset);

/* Replaces the content of a row by sorted, duplicate-free, nonzero entries. */
PfStatus pf_matrix_replace_row(PfMatrix *A, int32_t row, int64_t length,
                               const int32_t *cols, const double *vals);

void pf_matrix_clear_row(PfMatrix *A, int32_t row);

/* Removes from a row every entry whose column is marked; returns how many it
 * removed. */
int64_t pf_matrix_drop_marked(PfMatrix *A, int32_t row, const uint8_t *marked);

/* Appends empty rows; returns the index of the first. */
PfStatus pf_matrix_add_rows(PfMatrix *A, int32_t count, int32_t *first);

/* ---- Output ------------------------------------------------------------- */

/* Packs rows of A into CSR in one pass: output row r is row row_of[r] of A (the
 * rows distinct), and column j becomes col_map[j], -1 dropping it. The column map
 * keeps the order of the columns, so the output rows stay sorted. */
PfStatus pf_matrix_to_csr(const PfMatrix *A, const int32_t *row_of, int32_t rows,
                          const int32_t *col_map, int32_t cols, PfCsr *out);

void pf_csr_destroy(PfCsr *csr);

/* ---- Checking ----------------------------------------------------------- */

/* Verifies the storage invariants; used by tests and debug builds. */
bool pf_matrix_check(const PfMatrix *A);

#endif
