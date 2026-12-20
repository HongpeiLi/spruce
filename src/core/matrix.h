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

#ifndef SP_MATRIX_H
#define SP_MATRIX_H

#include "numerics.h"
#include "pool.h"
#include "status.h"
#include "vec.h"
#include <stdbool.h>
#include <stdint.h>

typedef struct
{
    int64_t start, end, limit;
} SpSpan;

typedef struct
{
    int32_t rows, cols;
    int64_t nnz; /* live entries */
    int64_t
        used; /* storage handed out to rows, including slack and abandoned room */
    int64_t capacity; /* storage allocated */
    int64_t held;     /* room the rows hold: the sum of limit - start */
    SpSpan *span;     /* [rows]; an empty row may hold no room, at any start */
    int32_t spans;    /* spans allocated by sp_matrix_add_rows; 0: rows */
    int32_t *col;     /* [capacity] */
    double *val;      /* [capacity] */
    int32_t *twin;    /* [capacity]: offset of each entry's twin in its line */
} SpMatrix;

/* Compressed sparse rows, tightly packed: the input and output format. */
typedef struct
{
    int32_t rows, cols;
    int64_t nnz;
    int64_t *row_start; /* [rows + 1] */
    int32_t *col;
    double *val;
} SpCsr;

/* ---- Lifetime ----------------------------------------------------------- */

/* Copies a CSR matrix. Rows may be unsorted; explicit zeros are dropped. Returns
 * SP_INVALID for out-of-range or duplicate columns and for nonfinite values. Rows
 * in increasing column order are copied as they are; only the others are sorted.
 * The twins are set by sp_matrix_transpose. */
SpStatus sp_matrix_from_csr(SpMatrix *A, int32_t rows, int32_t cols,
                            const int64_t *row_start, const int32_t *col,
                            const double *val);

/* The same copy into tightly packed CSR. On a pool (NULL: on the caller), parts of
 * the rows are copied each from where its input entries start, and, when explicit
 * zeros were dropped, moved down in the order of the parts (design §12.7). */
SpStatus sp_csr_copy(SpCsr *out, int32_t rows, int32_t cols,
                     const int64_t *row_start, const int32_t *col, const double *val,
                     SpPool *pool);

/* The rows of a CSR matrix with an offset each that are not identically zero: those
 * that hold an entry, explicit zeros apart, or whose offset is not +0 (design §6.1,
 * rows of G; a -0 is kept, for the output to give it back). They are copied as
 * sp_csr_copy copies rows, in order, `out` holding them alone; key[t] is the input
 * row of output row t and offset_out[t] its offset. Every row and offset is
 * validated as sp_csr_copy validates them, the offsets finite; one pass over the row
 * starts and offsets, and the rest in the rows kept. On a pool as sp_csr_copy, the
 * rows kept moved down with their entries. */
SpStatus sp_csr_copy_keyed(SpCsr *out, int32_t **key, double **offset_out,
                           int32_t rows, int32_t cols, const int64_t *row_start,
                           const int32_t *col, const double *val,
                           const double *offset, SpPool *pool);

/* T = A' with the same room policy; A and T become each other's twin matrices.
 * The rows of A are in increasing column order, as sp_matrix_from_csr leaves them.
 * One pass counts the entries of each column, one places every entry's twin, and a
 * sequential pass over T links the twins of T: its lines list their rows in
 * increasing order. When T has more lines than entries, the twins of T are linked
 * by a pass over the entries instead. */
SpStatus sp_matrix_transpose(SpMatrix *A, SpMatrix *T);

/* A from a CSR matrix as sp_csr_copy leaves it (validated, each row in increasing
 * column order, no duplicates, finite nonzero values), and T = A': one count pass
 * over the columns, one pass over the rows that copies each into its room and
 * places its twins, and the linking of the twins of T of sp_matrix_transpose; the
 * matrices sp_matrix_from_csr and sp_matrix_transpose make. Nothing is validated
 * again.
 *
 * On a pool (NULL: on the caller), the rows are cut into parts, each of which
 * counts its entries per column; the counts, put together in the order of the
 * parts, give each part the place of its first entry in every line of T, so that
 * the parts then place their rows and twins in T where the rows taken in order put
 * them (design §6.6, §12.7). The parts are as many as such counts can be had for
 * twice the entries and rows; both matrices are laid out in parts. */
SpStatus sp_matrix_build(SpMatrix *A, SpMatrix *T, const SpCsr *csr, SpPool *pool);

/* The full symmetric pattern of an n x n matrix from its upper triangle (CSR,
 * validated), its own twin matrix: row i holds the entries (i, r), r < i, in the
 * order of r, then its upper triangle as given. On a pool as sp_matrix_build, the
 * entries off the diagonal counted per part and column. */
SpStatus sp_matrix_from_upper(SpMatrix *Q, int32_t n, const int64_t *row_start,
                              const int32_t *col, const double *val, SpPool *pool);

void sp_matrix_destroy(SpMatrix *A);

/* ---- Reading ------------------------------------------------------------ */

static inline int64_t sp_matrix_len(const SpMatrix *A, int32_t row)
{
    return A->span[row].end - A->span[row].start;
}

static inline const int32_t *sp_matrix_cols(const SpMatrix *A, int32_t row)
{
    return A->col + A->span[row].start;
}

static inline const double *sp_matrix_vals(const SpMatrix *A, int32_t row)
{
    return A->val + A->span[row].start;
}

/* Position in M of entry (row, col), or -1: found by scanning the shorter of row
 * `row` of M and line `col` of its twin matrix T. */
int64_t sp_matrix_find(const SpMatrix *M, const SpMatrix *T, int32_t row,
                       int32_t col);

/* ---- Writing ------------------------------------------------------------ */

/* T is the twin matrix of M throughout: A' for A, A for A', Q for Q. */

/* Ensures that `row` can hold `length` entries without moving again: the last line
 * of the storage grows in place, another moves to the end with the room of
 * `length` (design §6.1). */
SpStatus sp_matrix_reserve(SpMatrix *M, int32_t row, int64_t length);

/* Ensures that each line lines[k] of M, k < count, can take more[k] entries more
 * without moving again, as sp_matrix_reserve would one by one, except that the
 * storage makes room at its end once, before any line moves, for all of them: were
 * it laid out again for one line (design §6.1), which gives every line the room of
 * its length, it would take the room of the lines reserved before. The lines are
 * distinct; a line with more[k] = 0 is left as it is. */
SpStatus sp_matrix_reserve_lines(SpMatrix *M, int64_t count, const int32_t *lines,
                                 const int32_t *more);

/* Appends the nonzero entry (row, col), absent from M, to its row, and its twin to
 * line `col` of T. */
SpStatus sp_matrix_insert(SpMatrix *M, SpMatrix *T, int32_t row, int32_t col,
                          double value);

/* sp_matrix_insert into lines that have the room (sp_matrix_reserve,
 * sp_matrix_reserve_lines): row `row` of M, and line `col` of T unless the entry
 * is its own twin (a diagonal entry of Q). */
static inline void sp_matrix_append(SpMatrix *M, SpMatrix *T, int32_t row,
                                    int32_t col, double value)
{
    const bool own = M == T && row == col;
    const int64_t p = M->span[row].end++;
    const int64_t q = own ? p : T->span[col].end++;
    M->col[p] = col;
    M->val[p] = value;
    M->twin[p] = (int32_t) (q - T->span[col].start);
    T->col[q] = row;
    T->val[q] = value;
    T->twin[q] = (int32_t) (p - M->span[row].start);
    ++M->nnz;
    T->nnz += !own;
}

/* Removes the entry at position p of row `row` of M, and its twin. */
void sp_matrix_remove(SpMatrix *M, SpMatrix *T, int32_t row, int64_t p);

/* Removes the twin of the entry at position p of M from T, and leaves the entry,
 * for a row of M that goes as a whole: sp_matrix_clear_row follows. */
void sp_matrix_remove_twin(SpMatrix *M, SpMatrix *T, int64_t p);

/* Empties a row whose entries' twins are gone. */
void sp_matrix_clear_row(SpMatrix *A, int32_t row);

/* Sets the value of the entry at position p of M and of its twin. */
static inline void sp_matrix_update(SpMatrix *M, SpMatrix *T, int64_t p,
                                    double value)
{
    M->val[p] = value;
    T->val[T->span[M->col[p]].start + M->twin[p]] = value;
}

/* Appends empty rows to M, and as many columns to T; returns the index of the
 * first. The spans at least double when they grow, so that rows appended one at a
 * time cost amortized constant time. */
SpStatus sp_matrix_add_rows(SpMatrix *M, SpMatrix *T, int32_t count, int32_t *first);

/* ---- Scattering --------------------------------------------------------- */

/* A position map over the columns of a matrix holds, for each column of the row
 * scattered into it, the column's offset in that row, and -1 elsewhere. A row is
 * scattered, used and gathered back, so that the map is all -1 between uses. */
static inline void sp_matrix_scatter(const SpMatrix *A, int32_t row, int32_t *map)
{
    const int32_t *cols = sp_matrix_cols(A, row);
    for (int64_t k = 0; k < sp_matrix_len(A, row); ++k) map[cols[k]] = (int32_t) k;
}

static inline void sp_matrix_gather(const SpMatrix *A, int32_t row, int32_t *map)
{
    const int32_t *cols = sp_matrix_cols(A, row);
    for (int64_t k = 0; k < sp_matrix_len(A, row); ++k) map[cols[k]] = -1;
}

/* Whether row i of A is `ratio` times row p, which is scattered into `map`: the
 * same columns, and every pair of coefficients passes sp_proportional. */
bool sp_matrix_multiple_of_scattered(const SpMatrix *A, int32_t i, int32_t p,
                                     double ratio, const int32_t *map,
                                     const SpNumerics *nm);

/* The same with row p not scattered and a map that is all -1, as it is again on
 * return. */
bool sp_matrix_multiple(const SpMatrix *A, int32_t i, int32_t p, double ratio,
                        int32_t *map, const SpNumerics *nm);

/* ---- Planned combinations ----------------------------------------------- */

/* A combination, row `target` of M += scale * a source row, is planned before it is
 * written (design §6.5). The plan reads the target and the source and records what
 * the combination changes, in the order it changes it; the write then makes those
 * changes and nothing else, with the room of the target and of the lines of T its
 * new entries join reserved once. A substitution plans its combinations in its
 * precondition, which counts their fill from the plan, and writes them when it
 * commits.
 *
 * The order is that of a combination written entry by entry: the source's entries
 * in their order, each found in the target, which changes in place, loses the entry
 * when its sum cancels (sp_combine: the row's last entry takes its place, and the
 * twin leaves its line of T the same way), or gains it at its end and its twin at
 * the end of its line of T. Every line therefore holds its entries in the order a
 * combination entry by entry leaves them, and the rules, which read lines in that
 * order, find what they found before. */

/* The source of a combination: its entries (cols, vals), of which column `skip`,
 * if it holds it, is left out; and column `zero`, whose entry of the target becomes
 * 0, at its place among the source's entries if the source holds it, after them
 * otherwise (the column a substitution eliminates). -1 for neither. */
typedef struct
{
    const int32_t *cols;
    const double *vals;
    int64_t len;
    int32_t skip, zero;
} SpSource;

/* The magnitudes a combination leaves in its target: the smallest nonzero entry it
 * writes, and at least the largest entry of the target afterwards (the larger of
 * the largest it writes and the largest the target held). */
typedef struct
{
    double smallest, largest;
} SpWritten;

/* One change of an entry of the target: column `col` goes from `old` to `value`
 * (0: absent); `at` is the entry's offset in the target before the first change of
 * the target, -1 for an entry it gains. */
typedef struct
{
    int32_t col, at;
    double old, value;
} SpEdit;

/* A planned target: its edits, and the most entries it holds while they are
 * made. */
typedef struct
{
    int32_t row;
    int64_t first, count;
    int64_t peak;
} SpPlannedRow;

/* The combinations of one source into rows of one matrix: the planned targets, in
 * order, their edits, and the lines of T that gain entries (`cross`), each with the
 * number it gains (`more`). The source is read when the first target is planned,
 * into a copy of its own (writes between targets may move the source's row), and
 * from the first pass over a target to sp_combination_end, `map`, a position map
 * over the columns, holds the place of each of its columns among its entries: a
 * plan without targets reads nothing of the source, and one that finds its entries
 * through the shorter lines writes nothing to the map. The arrays grow as needed
 * and are kept for the next plan. */
typedef struct
{
    SpPlannedRow *rows;
    int64_t n_rows, rows_capacity;
    SpEdit *edits;
    int64_t n_edits, edits_capacity;
    SpSource source;
    int32_t *map; /* map[col] = the column's place in the source, while scattered */
    /* whether the copy and the scratch below hold the source (measured), and
     * whether `map` holds it (scattered) */
    bool measured, scattered;
    int64_t reach; /* sum of the lengths of the source's lines of T, once measured */
    /* per entry of the source: its column and value (the copy), its line in `cross`
     * (-1: none yet), its entry's offset in the target being planned (-1: none),
     * and the length of its line of T */
    int32_t *cols;
    double *vals;
    int32_t *slot, *found, *line_len;
    int64_t cols_capacity, vals_capacity, slot_capacity, found_capacity,
        line_len_capacity;
    SpIntVec cross, more;
    SpIntVec tails; /* scratch of the write: lines that moved within the target */
} SpCombinationPlan;

/* Opens a plan of the combinations of `source` into rows of a matrix, forgetting
 * the last plan. `map`, a position map over the columns that is all -1, holds the
 * source from the first pass over a target until sp_combination_end. */
void sp_combination_begin(SpCombinationPlan *plan, const SpSource *source,
                          int32_t *map);

/* Plans one combination into row `target` of M, T its twin matrix, the plan open:
 * appends the target and its edits, and sets *fill to the change of the target's
 * length. The target's entries in the source's columns are found in one pass over
 * the target through the map, or through the shorter of the target and each column
 * (sp_matrix_find): `way` > 0 the pass, 0 the shorter lines, < 0 the pass when the
 * finds would scan more than twice the target (a read through the map costs more
 * than one of a scan, which also stops at the entry it finds). With `written`, also
 * the magnitudes the combination leaves, from the pass or from one more over the
 * target. M is only read; nothing changes M or T between the plan and the writes
 * but the writes. */
SpStatus sp_combination_plan(SpCombinationPlan *plan, const SpMatrix *M,
                             const SpMatrix *T, int32_t target, double scale,
                             int way, const SpNumerics *nm, SpWritten *written,
                             int64_t *fill);

/* Gathers the source out of the map, all -1 again. More targets may be planned
 * after it, the map taking the source again for a pass. */
void sp_combination_end(SpCombinationPlan *plan);

/* Forgets the targets planned and their edits, the source kept, so that each
 * target may be written as soon as it is planned (sp_ws_combine_next). */
void sp_combination_clear(SpCombinationPlan *plan);

/* Reserves, once, the room the planned targets' new entries take in the lines of
 * T (sp_matrix_reserve_lines). */
SpStatus sp_combination_reserve(SpMatrix *T, const SpCombinationPlan *plan);

/* Writes planned target k into M and its twins into T, the room of the lines of T
 * reserved (sp_combination_reserve): reserves the target's room for its peak, then
 * makes its edits in order. An edit finds its entry at the offset the plan read,
 * unless an earlier removal moved the entry, the target's last, into the vacated
 * place; `moved`, a map over the columns that is all -1, as it is again on return,
 * holds those offsets meanwhile. Nothing is written when room cannot be had. */
SpStatus sp_combination_write(SpMatrix *M, SpMatrix *T, SpCombinationPlan *plan,
                              int64_t k, int32_t *moved);

void sp_combination_free(SpCombinationPlan *plan);

/* ---- Output ------------------------------------------------------------- */

/* Packs rows of A into CSR: output row r is row row_of[r] of A (the rows
 * distinct), column j becomes col_map[j], -1 dropping it (one to one on the columns
 * kept), and each output row is sorted by its new columns. With `upper`, output row
 * r keeps only the columns from r on: the upper triangle of a symmetric matrix
 * whose rows are renumbered as its columns. T is the twin matrix of A. One pass
 * copies the rows; those it leaves unsorted are sorted, or written again in one
 * sweep over the lines of T, whichever takes less work: the output is the same.
 *
 * On a pool (NULL: on the caller), the row starts come first, from the lengths of
 * the rows (counted entry by entry with `upper`), and parts of the rows are then
 * copied each to its place; the unsorted rows are sorted in parts, or swept in parts
 * of the output columns, each part of which counts what it writes to each row first
 * (design §6.6, §12.7). */
SpStatus sp_matrix_to_csr(const SpMatrix *A, const SpMatrix *T,
                          const int32_t *row_of, int32_t rows,
                          const int32_t *col_map, int32_t cols, bool upper,
                          SpCsr *out, SpPool *pool);

/* The same for `rows` output rows of which only `count` hold a row of A: output
 * row key[t] is row row_of[t] of A, the keys increasing, and every other output
 * row is empty (design §6.6: the coordinates of the affine cones, of which only
 * those with a row of G have entries). */
SpStatus sp_matrix_to_csr_keyed(const SpMatrix *A, const SpMatrix *T,
                                const int32_t *row_of, const int32_t *key,
                                int32_t count, int32_t rows, const int32_t *col_map,
                                int32_t cols, SpCsr *out, SpPool *pool);

void sp_csr_destroy(SpCsr *csr);

/* ---- Checking ----------------------------------------------------------- */

/* Verifies the storage invariants; used by tests and debug builds. */
bool sp_matrix_check(const SpMatrix *A);

/* Whether every entry of M has its twin in T: the entry at offset k of row i, in
 * column c, is held again at offset twin of line c of T, with column i, the same
 * value, and k as its twin. With as many entries in T as in M, the twins then pair
 * the entries of the two matrices one to one. */
bool sp_matrix_twins(const SpMatrix *M, const SpMatrix *T);

#endif
