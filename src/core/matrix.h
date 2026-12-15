/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Sparse matrix with room to grow, and twins (design §6.1).
 *
 * Row i holds its entries in col[start, end) and val[start, end), in no particular
 * order, without duplicates or zeros; it may grow in place up to `limit`. A row
 * that outgrows its room moves to the end of the storage. When the end is reached
 * the storage grows, by half at least, or, once the room that rows left behind
 * exceeds the room they hold, is repacked: every row laid out again with the room
 * of its length.
 *
 * Every entry of A is stored twice, in A and in A', and each copy knows where the
 * other, its twin, lies: twin[p] is the offset of the twin from the start of the
 * crossing line. Q, a full symmetric pattern, is its own twin matrix:
 * the twin of (i, j) is (j, i), and a diagonal entry is its own twin. Offsets
 * survive the moves of lines and the repacks of the storage. An entry leaves its
 * row, and its twin the crossing line, in constant time, the last entry of each
 * line taking the vacated place; an entry joins at the end of both lines.
 * Positions and offsets are therefore not stable across calls that write: re-read
 * a row's span after any of them. */

#ifndef PF_MATRIX_H
#define PF_MATRIX_H

#include "numerics.h"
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
    int32_t spans;    /* spans allocated by pf_matrix_add_rows; 0: rows */
    int32_t *col;     /* [capacity] */
    double *val;      /* [capacity] */
    int32_t *twin;    /* [capacity]: offset of each entry's twin in its line */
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
 * in increasing column order are copied as they are; only the others are sorted.
 * The twins are set by pf_matrix_transpose. */
PfStatus pf_matrix_from_csr(PfMatrix *A, int32_t rows, int32_t cols,
                            const int64_t *row_start, const int32_t *col,
                            const double *val);

/* The same copy into tightly packed CSR. */
PfStatus pf_csr_copy(PfCsr *out, int32_t rows, int32_t cols,
                     const int64_t *row_start, const int32_t *col,
                     const double *val);

/* The rows of a CSR matrix with an offset each that are not identically zero: those
 * that hold an entry, explicit zeros apart, or whose offset is not +0 (design §6.1,
 * rows of G; a -0 is kept, for the output to give it back). They are copied as
 * pf_csr_copy copies rows, in order, `out` holding them alone; key[t] is the input
 * row of output row t and offset_out[t] its offset. Every row and offset is
 * validated as pf_csr_copy validates them, the offsets finite; one pass over the row
 * starts and offsets, and the rest in the rows kept. */
PfStatus pf_csr_copy_keyed(PfCsr *out, int32_t **key, double **offset_out,
                           int32_t rows, int32_t cols, const int64_t *row_start,
                           const int32_t *col, const double *val,
                           const double *offset);

/* T = A' with the same room policy; A and T become each other's twin matrices.
 * The rows of A are in increasing column order, as pf_matrix_from_csr leaves them.
 * One pass counts the entries of each column, one places every entry's twin, and a
 * sequential pass over T links the twins of T: its lines list their rows in
 * increasing order. When T has more lines than entries, the twins of T are linked
 * by a pass over the entries instead. */
PfStatus pf_matrix_transpose(PfMatrix *A, PfMatrix *T);

/* A from a CSR matrix as pf_csr_copy leaves it (validated, each row in increasing
 * column order, no duplicates, finite nonzero values), and T = A': one count pass
 * over the columns, one pass over the rows that copies each into its room and
 * places its twins, and the linking of the twins of T of pf_matrix_transpose; the
 * matrices pf_matrix_from_csr and pf_matrix_transpose make. Nothing is validated
 * again. */
PfStatus pf_matrix_build(PfMatrix *A, PfMatrix *T, const PfCsr *csr);

/* The full symmetric pattern of an n x n matrix from its upper triangle (CSR,
 * validated), its own twin matrix. */
PfStatus pf_matrix_from_upper(PfMatrix *Q, int32_t n, const int64_t *row_start,
                              const int32_t *col, const double *val);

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

/* Position in M of entry (row, col), or -1: found by scanning the shorter of row
 * `row` of M and line `col` of its twin matrix T. */
int64_t pf_matrix_find(const PfMatrix *M, const PfMatrix *T, int32_t row,
                       int32_t col);

/* ---- Writing ------------------------------------------------------------ */

/* T is the twin matrix of M throughout: A' for A, A for A', Q for Q. */

/* Ensures that `row` can hold `length` entries without moving again: the last line
 * of the storage grows in place, another moves to the end with the room of
 * `length` (design §6.1). */
PfStatus pf_matrix_reserve(PfMatrix *M, int32_t row, int64_t length);

/* Appends the nonzero entry (row, col), absent from M, to its row, and its twin to
 * line `col` of T. */
PfStatus pf_matrix_insert(PfMatrix *M, PfMatrix *T, int32_t row, int32_t col,
                          double value);

/* Removes the entry at position p of row `row` of M, and its twin. */
void pf_matrix_remove(PfMatrix *M, PfMatrix *T, int32_t row, int64_t p);

/* Removes the twin of the entry at position p of M from T, and leaves the entry,
 * for a row of M that goes as a whole: pf_matrix_clear_row follows. */
void pf_matrix_remove_twin(PfMatrix *M, PfMatrix *T, int64_t p);

/* Empties a row whose entries' twins are gone. */
void pf_matrix_clear_row(PfMatrix *A, int32_t row);

/* Sets the value of the entry at position p of M and of its twin. */
static inline void pf_matrix_update(PfMatrix *M, PfMatrix *T, int64_t p,
                                    double value)
{
    M->val[p] = value;
    T->val[T->span[M->col[p]].start + M->twin[p]] = value;
}

/* Appends empty rows to M, and as many columns to T; returns the index of the
 * first. The spans at least double when they grow, so that rows appended one at a
 * time cost amortized constant time. */
PfStatus pf_matrix_add_rows(PfMatrix *M, PfMatrix *T, int32_t count, int32_t *first);

/* ---- Scattering --------------------------------------------------------- */

/* A position map over the columns of a matrix holds, for each column of the row
 * scattered into it, the column's offset in that row, and -1 elsewhere. A row is
 * scattered, used and gathered back, so that the map is all -1 between uses. */
static inline void pf_matrix_scatter(const PfMatrix *A, int32_t row, int32_t *map)
{
    const int32_t *cols = pf_matrix_cols(A, row);
    for (int64_t k = 0; k < pf_matrix_len(A, row); ++k) map[cols[k]] = (int32_t) k;
}

static inline void pf_matrix_gather(const PfMatrix *A, int32_t row, int32_t *map)
{
    const int32_t *cols = pf_matrix_cols(A, row);
    for (int64_t k = 0; k < pf_matrix_len(A, row); ++k) map[cols[k]] = -1;
}

/* Whether row i of A is `ratio` times row p, which is scattered into `map`: the
 * same columns, and every pair of coefficients passes pf_proportional. */
bool pf_matrix_multiple_of_scattered(const PfMatrix *A, int32_t i, int32_t p,
                                     double ratio, const int32_t *map,
                                     const PfNumerics *nm);

/* The same with row p not scattered and a map that is all -1, as it is again on
 * return. */
bool pf_matrix_multiple(const PfMatrix *A, int32_t i, int32_t p, double ratio,
                        int32_t *map, const PfNumerics *nm);

/* ---- Output ------------------------------------------------------------- */

/* Packs rows of A into CSR: output row r is row row_of[r] of A (the rows
 * distinct), column j becomes col_map[j], -1 dropping it (one to one on the columns
 * kept), and each output row is sorted by its new columns. With `upper`, output row
 * r keeps only the columns from r on: the upper triangle of a symmetric matrix
 * whose rows are renumbered as its columns. T is the twin matrix of A. One pass
 * copies the rows; those it leaves unsorted are sorted, or written again in one
 * sweep over the lines of T, whichever takes less work: the output is the same. */
PfStatus pf_matrix_to_csr(const PfMatrix *A, const PfMatrix *T,
                          const int32_t *row_of, int32_t rows,
                          const int32_t *col_map, int32_t cols, bool upper,
                          PfCsr *out);

/* The same for `rows` output rows of which only `count` hold a row of A: output
 * row key[t] is row row_of[t] of A, the keys increasing, and every other output
 * row is empty (design §6.6: the coordinates of the affine cones, of which only
 * those with a row of G have entries). */
PfStatus pf_matrix_to_csr_keyed(const PfMatrix *A, const PfMatrix *T,
                                const int32_t *row_of, const int32_t *key,
                                int32_t count, int32_t rows, const int32_t *col_map,
                                int32_t cols, PfCsr *out);

void pf_csr_destroy(PfCsr *csr);

/* ---- Checking ----------------------------------------------------------- */

/* Verifies the storage invariants; used by tests and debug builds. */
bool pf_matrix_check(const PfMatrix *A);

/* Whether every entry of M has its twin in T: the entry at offset k of row i, in
 * column c, is held again at offset twin of line c of T, with column i, the same
 * value, and k as its twin. With as many entries in T as in M, the twins then pair
 * the entries of the two matrices one to one. */
bool pf_matrix_twins(const PfMatrix *M, const PfMatrix *T);

#endif
