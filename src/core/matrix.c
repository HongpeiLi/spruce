/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "matrix.h"
#include "bits.h"
#include "matrix_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Empty rows with their room, row i for row_length(start, i, counted) entries. */
static PfStatus lay_out(PfMatrix *A, int32_t rows, int32_t cols,
                        const int64_t *start, bool counted)
{
    memset(A, 0, sizeof(*A));
    A->rows = rows;
    A->cols = cols;
    A->span = allocate(rows, sizeof(PfSpan));
    int64_t room = 0;
    for (int32_t i = 0; i < rows; ++i)
        room += room_for(row_length(start, i, counted));
    if (!A->span || allocate_storage(A, room) != PF_OK)
    {
        pf_matrix_destroy(A);
        return PF_NO_MEMORY;
    }
    for (int32_t i = 0; i < rows; ++i)
    {
        A->span[i].start = A->span[i].end = A->used;
        A->used += room_for(row_length(start, i, counted));
        A->span[i].limit = A->used;
    }
    A->held = A->used;
    return PF_OK;
}

/* A matrix with more rows than entries (A' of a model whose cone coordinates are
 * columns), laid out from the row of each of its `count` entries (`row`): the rows
 * with entries in row order, each with its room, found from a bit per row rather
 * than a pass over the rows; the others hold no room and keep the zero spans
 * calloc gives them, pages nothing touches (design §6.1). */
static PfStatus lay_out_entries(PfMatrix *A, int32_t rows, int32_t cols,
                                const int32_t *row, int64_t count)
{
    memset(A, 0, sizeof(*A));
    A->rows = rows;
    A->cols = cols;
    const int64_t words = ((int64_t) rows + 63) / 64;
    A->span = allocate_zeroed(rows, sizeof(PfSpan));
    uint64_t *marked = allocate_zeroed(words, sizeof(uint64_t));
    int64_t room = 0;
    if (A->span && marked)
    {
        /* each row's length counted in its limit */
        for (int64_t k = 0; k < count; ++k)
        {
            ++A->span[row[k]].limit;
            marked[row[k] >> 6] |= (uint64_t) 1 << (row[k] & 63);
        }
        for (int64_t w = 0; w < words; ++w)
            for (uint64_t bits = marked[w]; bits; bits &= bits - 1)
                room += room_for(A->span[w << 6 | pf_lowest_bit(bits)].limit);
    }
    if (!A->span || !marked || allocate_storage(A, room) != PF_OK)
    {
        free(marked);
        pf_matrix_destroy(A);
        return PF_NO_MEMORY;
    }
    for (int64_t w = 0; w < words; ++w)
        for (uint64_t bits = marked[w]; bits; bits &= bits - 1)
        {
            PfSpan *span = &A->span[w << 6 | pf_lowest_bit(bits)];
            const int64_t length = span->limit;
            span->start = span->end = A->used;
            A->used += room_for(length);
            span->limit = A->used;
        }
    A->held = A->used;
    free(marked);
    return PF_OK;
}

/* ---- Twins -------------------------------------------------------------- */

/* Whether an entry of row `row` in column `col` is its own twin: a diagonal entry
 * of Q. */
static bool own_twin(const PfMatrix *M, const PfMatrix *T, int32_t row, int32_t col)
{
    return M == T && row == col;
}

/* Moves the entry at `from` of row `row` to `to`, in the same row, and tells its
 * twin the new offset. */
static void move_entry(PfMatrix *M, PfMatrix *T, int32_t row, int64_t from,
                       int64_t to)
{
    const int32_t line = M->col[from];
    const int32_t offset = (int32_t) (to - M->span[row].start);
    M->col[to] = line;
    M->val[to] = M->val[from];
    M->twin[to] = own_twin(M, T, row, line) ? offset : M->twin[from];
    T->twin[T->span[line].start + M->twin[to]] = offset;
}

/* Takes the entry at p out of row `row`; the row's last entry takes its place. */
static void take_out(PfMatrix *M, PfMatrix *T, int32_t row, int64_t p)
{
    const int64_t last = --M->span[row].end;
    if (p != last) move_entry(M, T, row, last, p);
    --M->nnz;
}

/* Copies the entries of a row to `at`, twins included: offsets within the row do
 * not change. */
static void copy_row_to(PfMatrix *to, int64_t at, const PfMatrix *from, PfSpan span)
{
    const size_t count = (size_t) (span.end - span.start);
    memmove(to->col + at, from->col + span.start, count * sizeof(int32_t));
    memmove(to->val + at, from->val + span.start, count * sizeof(double));
    memmove(to->twin + at, from->twin + span.start, count * sizeof(int32_t));
}

/* The room a row is laid out again with: its length's, but none for an empty row
 * that holds none (a line of an A' laid out from its entries, a generated row),
 * which stays as it was. */
static inline int64_t relaid_room(PfSpan span)
{
    const int64_t length = span.end - span.start;
    return length == 0 && span.limit == span.start ? 0 : room_for(length);
}

/* Lays the rows out again in row order, each with fresh room, leaving at least
 * `extra` entries free at the end. */
static PfStatus repack(PfMatrix *A, int64_t extra)
{
    int64_t room = extra;
    for (int32_t i = 0; i < A->rows; ++i) room += relaid_room(A->span[i]);
    PfMatrix next = *A;
    if (allocate_storage(&next, room) != PF_OK) return PF_NO_MEMORY;
    for (int32_t i = 0; i < A->rows; ++i)
    {
        PfSpan *span = &next.span[i];
        const int64_t length = span->end - span->start, given = relaid_room(*span);
        copy_row_to(&next, next.used, A, *span);
        span->start = next.used;
        span->end = next.used + length;
        span->limit = next.used + given;
        next.used = span->limit;
    }
    next.held = next.used;
    free_storage(A);
    *A = next;
    return PF_OK;
}

/* The storage grown to `capacity` entries, its lines where they are. */
static PfStatus grow_storage(PfMatrix *A, int64_t capacity)
{
    if ((uint64_t) capacity > SIZE_MAX / sizeof(double)) return PF_NO_MEMORY;
    int32_t *col = realloc(A->col, (size_t) capacity * sizeof(int32_t));
    if (!col) return PF_NO_MEMORY;
    A->col = col;
    double *val = realloc(A->val, (size_t) capacity * sizeof(double));
    if (!val) return PF_NO_MEMORY;
    A->val = val;
    int32_t *twin = realloc(A->twin, (size_t) capacity * sizeof(int32_t));
    if (!twin) return PF_NO_MEMORY;
    A->twin = twin;
    A->capacity = capacity;
    return PF_OK;
}

/* make_room (below) when the storage lacks the room. */
static PfStatus make_room_at_end(PfMatrix *A, int64_t extra, int64_t relaid)
{
    if (A->used - A->held > A->held) return repack(A, relaid);
    const int64_t capacity = A->capacity + A->capacity / 2 + 16;
    return grow_storage(A, capacity > A->used + extra ? capacity : A->used + extra);
}

/* Room for `extra` more entries at the end of the storage. A line that moves
 * leaves its room behind; once the room left behind exceeds the room the lines
 * hold (`held`, kept as lines take room, so that the decision reads no span), the
 * storage is laid out again (repack), with `relaid` entries free at its end, and
 * otherwise it grows by half at least, the lines staying where they are. Moving
 * entries and growing lines thus cost amortized constant time per entry, as in the
 * pool of slices (support.c), but for repack's pass over the spans, and the storage
 * stays within a constant factor of the room its lines hold. */
static inline PfStatus make_room(PfMatrix *A, int64_t extra, int64_t relaid)
{
    return A->used + extra <= A->capacity ? PF_OK
                                          : make_room_at_end(A, extra, relaid);
}

PfStatus pf_matrix_reserve(PfMatrix *A, int32_t row, int64_t length)
{
    PfSpan *span = &A->span[row];
    if (span->limit - span->start >= length) return PF_OK;
    const int64_t room = room_for(length);
    if (span->limit != A->used || span->start + room > A->capacity)
    {
        if (make_room(A, room, room) != PF_OK) return PF_NO_MEMORY;
        span = &A->span[row];
        if (span->limit - span->start >= length) return PF_OK;
    }
    /* The last row in the storage grows in place; another moves to the end. */
    A->held += room - (span->limit - span->start);
    if (span->limit == A->used)
    {
        span->limit = span->start + room;
        A->used = span->limit;
        return PF_OK;
    }
    const int64_t count = span->end - span->start;
    copy_row_to(A, A->used, A, *span);
    span->start = A->used;
    span->end = A->used + count;
    span->limit = A->used + room;
    A->used = span->limit;
    return PF_OK;
}

PfStatus pf_matrix_reserve_lines(PfMatrix *M, int64_t count, const int32_t *lines,
                                 const int32_t *more)
{
    /* The room the lines that lack it take at the end, and the room all of them
     * would take there: after the storage is laid out again, which gives a line only
     * the room of its length, any of them may lack it. */
    int64_t lacking = 0, all = 0;
    for (int64_t k = 0; k < count; ++k)
    {
        if (more[k] <= 0) continue;
        const PfSpan *span = &M->span[lines[k]];
        const int64_t length = span->end - span->start + more[k];
        all += room_for(length);
        if (span->limit - span->start < length) lacking += room_for(length);
    }
    if (lacking == 0) return PF_OK;
    if (make_room(M, lacking, all) != PF_OK) return PF_NO_MEMORY;
    /* Each line now grows or moves within the room at the end. */
    for (int64_t k = 0; k < count; ++k)
        if (more[k] > 0 &&
            pf_matrix_reserve(M, lines[k], pf_matrix_len(M, lines[k]) + more[k]) !=
                PF_OK)
            return PF_NO_MEMORY;
    return PF_OK;
}

PfStatus pf_matrix_insert(PfMatrix *M, PfMatrix *T, int32_t row, int32_t col,
                          double value)
{
    if (value == 0.0 || !isfinite(value) || col < 0 || col >= M->cols)
        return PF_INVALID;
    if (pf_matrix_reserve(M, row, pf_matrix_len(M, row) + 1) != PF_OK ||
        pf_matrix_reserve(T, col, pf_matrix_len(T, col) + 1) != PF_OK)
        return PF_NO_MEMORY;
    pf_matrix_append(M, T, row, col, value);
    return PF_OK;
}

void pf_matrix_remove_twin(PfMatrix *M, PfMatrix *T, int64_t p)
{
    const int32_t line = M->col[p];
    take_out(T, M, line, T->span[line].start + M->twin[p]);
}

void pf_matrix_remove(PfMatrix *M, PfMatrix *T, int32_t row, int64_t p)
{
    if (!own_twin(M, T, row, M->col[p])) pf_matrix_remove_twin(M, T, p);
    take_out(M, T, row, p);
}

void pf_matrix_clear_row(PfMatrix *A, int32_t row)
{
    A->nnz -= pf_matrix_len(A, row);
    A->span[row].end = A->span[row].start;
}

PfStatus pf_matrix_add_rows(PfMatrix *M, PfMatrix *T, int32_t count, int32_t *first)
{
    if (count < 0 || M->rows > INT32_MAX - count || T->cols > INT32_MAX - count)
        return PF_INVALID;
    const int32_t rows = M->rows + count;
    if (rows > (M->spans > M->rows ? M->spans : M->rows))
    {
        int64_t spans = 2 * (int64_t) M->rows;
        if (spans < rows) spans = rows;
        if (spans > INT32_MAX) spans = INT32_MAX;
        PfSpan *span = realloc(M->span, (size_t) spans * sizeof(PfSpan));
        if (!span) return PF_NO_MEMORY;
        M->span = span;
        M->spans = (int32_t) spans;
    }
    for (int32_t k = 0; k < count; ++k)
        M->span[M->rows + k] = (PfSpan) {M->used, M->used, M->used};
    if (first) *first = M->rows;
    M->rows += count;
    T->cols += count;
    return PF_OK;
}

/* ---- Construction ------------------------------------------------------- */

/* Validates the row starts of a CSR matrix and measures its rows: the longest, and
 * the room they take in a PfMatrix. */
static bool measure_rows(int32_t rows, int32_t cols, const int64_t *row_start,
                         const int32_t *col, const double *val, int64_t *longest,
                         int64_t *room)
{
    if (rows < 0 || cols < 0 || !row_start || row_start[0] != 0) return false;
    *longest = *room = 0;
    for (int32_t i = 0; i < rows; ++i)
    {
        const int64_t length = row_start[i + 1] - row_start[i];
        if (length < 0) return false;
        *room += room_for(length);
        *longest = length > *longest ? length : *longest;
    }
    return row_start[rows] == 0 || (col && val);
}

PfStatus pf_matrix_from_csr(PfMatrix *A, int32_t rows, int32_t cols,
                            const int64_t *row_start, const int32_t *col,
                            const double *val)
{
    memset(A, 0, sizeof(*A));
    int64_t longest, room;
    if (!measure_rows(rows, cols, row_start, col, val, &longest, &room))
        return PF_INVALID;
    A->rows = rows;
    A->cols = cols;
    A->span = allocate(rows, sizeof(PfSpan));
    int32_t *tmp_col = allocate(longest, sizeof(int32_t));
    double *tmp_val = allocate(longest, sizeof(double));
    PfStatus status = PF_NO_MEMORY;
    if (!A->span || !tmp_col || !tmp_val || allocate_storage(A, room) != PF_OK)
        goto done;
    status = PF_INVALID;
    for (int32_t i = 0; i < rows; ++i)
    {
        const int64_t p = row_start[i], at = A->used;
        const int64_t length = copy_row(col + p, val + p, row_start[i + 1] - p, cols,
                                        A->col + at, A->val + at, tmp_col, tmp_val);
        if (length < 0) goto done;
        A->span[i] = (PfSpan) {at, at + length, at + room_for(length)};
        A->used = A->span[i].limit;
        A->nnz += length;
    }
    A->held = A->used;
    status = PF_OK;
done:
    free(tmp_col);
    free(tmp_val);
    if (status != PF_OK) pf_matrix_destroy(A);
    return status;
}

PfStatus pf_csr_copy(PfCsr *out, int32_t rows, int32_t cols,
                     const int64_t *row_start, const int32_t *col, const double *val,
                     PfPool *pool)
{
    memset(out, 0, sizeof(*out));
    if (pool && rows > 0 && cols >= 0 && row_start && row_start[0] == 0)
        return row_start[rows] != 0 && (!col || !val)
                   ? PF_INVALID
                   : pf_csr_copy_on(out, NULL, NULL, rows, cols, row_start, col, val,
                                    NULL, pool);
    int64_t longest, room;
    if (!measure_rows(rows, cols, row_start, col, val, &longest, &room))
        return PF_INVALID;
    int32_t *tmp_col = allocate(longest, sizeof(int32_t));
    double *tmp_val = allocate(longest, sizeof(double));
    PfStatus status = PF_NO_MEMORY;
    if (!tmp_col || !tmp_val ||
        allocate_csr(out, rows, cols, row_start[rows]) != PF_OK)
        goto done;
    status = PF_INVALID;
    out->row_start[0] = 0;
    for (int32_t i = 0; i < rows; ++i)
    {
        const int64_t p = row_start[i], at = out->row_start[i];
        const int64_t length =
            copy_row(col + p, val + p, row_start[i + 1] - p, cols, out->col + at,
                     out->val + at, tmp_col, tmp_val);
        if (length < 0) goto done;
        out->row_start[i + 1] = at + length;
    }
    out->nnz = out->row_start[rows];
    status = PF_OK;
done:
    free(tmp_col);
    free(tmp_val);
    if (status != PF_OK) pf_csr_destroy(out);
    return status;
}

PfStatus pf_csr_copy_keyed(PfCsr *out, int32_t **key, double **offset_out,
                           int32_t rows, int32_t cols, const int64_t *row_start,
                           const int32_t *col, const double *val,
                           const double *offset, PfPool *pool)
{
    memset(out, 0, sizeof(*out));
    *key = NULL;
    *offset_out = NULL;
    if (rows < 0 || cols < 0 || !row_start || row_start[0] != 0 || !offset ||
        (row_start[rows] > 0 && (!col || !val)))
        return PF_INVALID;
    if (pool && rows > 0)
        return pf_csr_copy_on(out, key, offset_out, rows, cols, row_start, col, val,
                              offset, pool);
    int32_t *tmp_col = NULL;
    double *tmp_val = NULL;
    PfStatus status = PF_INVALID;
    /* The rows kept, found in one pass; a row of explicit zeros is kept here and
     * dropped once its copy is empty, unless its offset keeps it. The rows with an
     * entry are at most the entries: room for them, and more as offsets ask. */
    int32_t kept = 0, capacity = 0;
    int64_t longest = 0;
    for (int32_t i = 0; i < rows; ++i)
    {
        const int64_t length = row_start[i + 1] - row_start[i];
        if (length < 0 || !isfinite(offset[i])) goto done;
        if (length == 0 && zero_offset(offset[i])) continue;
        if (kept == capacity)
        {
            const int64_t room =
                capacity > 0 ? 2 * (int64_t) capacity : 1024 + row_start[rows];
            capacity = (int32_t) (room < rows ? room : rows);
            int32_t *grown = realloc(*key, (size_t) capacity * sizeof(int32_t));
            status = PF_NO_MEMORY;
            if (!grown) goto done;
            status = PF_INVALID;
            *key = grown;
        }
        (*key)[kept++] = i;
        longest = length > longest ? length : longest;
    }
    tmp_col = allocate(longest, sizeof(int32_t));
    tmp_val = allocate(longest, sizeof(double));
    *offset_out = allocate(kept, sizeof(double));
    status = PF_NO_MEMORY;
    if (!tmp_col || !tmp_val || !*offset_out ||
        allocate_csr(out, kept, cols, row_start[rows]) != PF_OK)
        goto done;
    status = PF_INVALID;
    int32_t *in = *key, t = 0;
    double *kept_offset = *offset_out;
    int64_t *start = out->row_start, at = start[0] = 0;
    for (int32_t s = 0; s < kept; ++s)
    {
        const int32_t i = in[s];
        const int64_t p = row_start[i];
        const int64_t length =
            copy_row(col + p, val + p, row_start[i + 1] - p, cols, out->col + at,
                     out->val + at, tmp_col, tmp_val);
        if (length < 0) goto done;
        if (length == 0 && zero_offset(offset[i])) continue;
        in[t] = i;
        kept_offset[t] = offset[i];
        at += length;
        start[++t] = at;
    }
    out->rows = t;
    out->nnz = at;
    status = PF_OK;
done:
    free(tmp_col);
    free(tmp_val);
    if (status != PF_OK)
    {
        pf_csr_destroy(out);
        free(*key);
        free(*offset_out);
        *key = NULL;
        *offset_out = NULL;
    }
    return status;
}

/* Zero counts for `lines` lines: the entries of line c are counted into
 * start[c + 1], as lay_out takes them when `counted`. */
static int64_t *line_starts(int32_t lines)
{
    return calloc((size_t) lines + 1, sizeof(int64_t));
}

/* Appends the twin of every entry of row i of A to its line of T, and tells the
 * entry where it lies. Rows placed in increasing order leave every line of T in
 * increasing row order. */
static inline void place_row(PfMatrix *A, PfMatrix *T, int32_t i)
{
    const PfSpan row = A->span[i];
    for (int64_t p = row.start; p < row.end; ++p)
    {
        PfSpan *line = &T->span[A->col[p]];
        const int64_t q = line->end++;
        T->col[q] = i;
        T->val[q] = A->val[p];
        A->twin[p] = (int32_t) (q - line->start);
    }
}

/* The twins of T, once every row of A, each in increasing column order, is placed:
 * the lines of T in order meet the entries of each row of A in order, the order of
 * its columns, so that one sequential pass over T counts them out. (Setting them as
 * the rows are placed adds a third scattered store per entry, which costs more on
 * wide rows than this pass does.) When T has more lines than entries, as when the
 * coordinates of a large cone are columns, a pass over the entries of A, each
 * telling its twin where it lies, costs less than visiting every line. */
static PfStatus link_twins(const PfMatrix *A, PfMatrix *T)
{
    if (T->rows > A->nnz)
    {
        for (int32_t i = 0; i < A->rows; ++i)
            for (int64_t p = A->span[i].start; p < A->span[i].end; ++p)
                T->twin[T->span[A->col[p]].start + A->twin[p]] =
                    (int32_t) (p - A->span[i].start);
        return PF_OK;
    }
    int32_t *cursor = calloc((size_t) (A->rows > 0 ? A->rows : 1), sizeof(int32_t));
    if (!cursor) return PF_NO_MEMORY;
    for (int32_t c = 0; c < T->rows; ++c)
        for (int64_t q = T->span[c].start; q < T->span[c].end; ++q)
            T->twin[q] = cursor[T->col[q]]++;
    free(cursor);
    return PF_OK;
}

/* T laid out as pf_matrix_build lays it out: from its entries when it has more
 * lines than entries, else from the count of each line. */
static PfStatus lay_out_transpose(const PfMatrix *A, PfMatrix *T)
{
    const bool wide = A->cols > A->nnz;
    int64_t *start = wide ? NULL : line_starts(A->cols);
    int32_t *line = wide ? allocate(A->nnz, sizeof(int32_t)) : NULL;
    if (!start && !line)
    {
        memset(T, 0, sizeof(*T));
        return PF_NO_MEMORY;
    }
    int64_t k = 0;
    for (int32_t i = 0; i < A->rows; ++i)
        for (int64_t p = A->span[i].start; p < A->span[i].end; ++p)
        {
            if (wide)
                line[k++] = A->col[p];
            else
                ++start[A->col[p] + 1];
        }
    const PfStatus status = wide ? lay_out_entries(T, A->cols, A->rows, line, k)
                                 : lay_out(T, A->cols, A->rows, start, true);
    free(start);
    free(line);
    return status;
}

PfStatus pf_matrix_transpose(PfMatrix *A, PfMatrix *T)
{
    const PfStatus status = lay_out_transpose(A, T);
    if (status != PF_OK) return status;
    for (int32_t i = 0; i < A->rows; ++i) place_row(A, T, i);
    T->nnz = A->nnz;
    if (link_twins(A, T) == PF_OK) return PF_OK;
    pf_matrix_destroy(T);
    return PF_NO_MEMORY;
}

PfStatus pf_matrix_build(PfMatrix *A, PfMatrix *T, const PfCsr *csr, PfPool *pool)
{
    /* T with more lines than entries (A' of a model whose cone coordinates are
     * columns) is laid out from the entries, on one thread: the work is theirs. */
    const bool wide = csr->cols > csr->nnz;
    if (pool && csr->rows > 0 && !wide) return pf_matrix_build_on(A, T, csr, pool);
    memset(T, 0, sizeof(*T));
    int64_t *start = NULL;
    if (!wide)
    {
        start = line_starts(csr->cols);
        if (!start)
        {
            memset(A, 0, sizeof(*A));
            return PF_NO_MEMORY;
        }
        for (int64_t k = 0; k < csr->nnz; ++k) ++start[csr->col[k] + 1];
    }
    PfStatus status = lay_out(A, csr->rows, csr->cols, csr->row_start, false);
    if (status == PF_OK)
        status = wide ? lay_out_entries(T, csr->cols, csr->rows, csr->col, csr->nnz)
                      : lay_out(T, csr->cols, csr->rows, start, true);
    free(start);
    if (status != PF_OK)
    {
        pf_matrix_destroy(A);
        return status;
    }
    /* Row by row: the row into its room, and its entries' twins into their lines;
     * then the twins of T. */
    for (int32_t i = 0; i < csr->rows; ++i)
    {
        const int64_t from = csr->row_start[i];
        const int64_t length = csr->row_start[i + 1] - from;
        if (length == 0) continue;
        PfSpan *row = &A->span[i];
        row->end = row->start + length;
        memcpy(A->col + row->start, csr->col + from,
               (size_t) length * sizeof(int32_t));
        memcpy(A->val + row->start, csr->val + from,
               (size_t) length * sizeof(double));
        place_row(A, T, i);
    }
    A->nnz = T->nnz = csr->nnz;
    if (link_twins(A, T) == PF_OK) return PF_OK;
    pf_matrix_destroy(A);
    pf_matrix_destroy(T);
    return PF_NO_MEMORY;
}

PfStatus pf_matrix_from_upper(PfMatrix *Q, int32_t n, const int64_t *row_start,
                              const int32_t *col, const double *val, PfPool *pool)
{
    if (pool && n > 0)
        return pf_matrix_from_upper_on(Q, n, row_start, col, val, pool);
    int64_t *start = line_starts(n);
    if (!start)
    {
        memset(Q, 0, sizeof(*Q));
        return PF_NO_MEMORY;
    }
    for (int32_t i = 0; i < n; ++i)
        for (int64_t k = row_start[i]; k < row_start[i + 1]; ++k)
        {
            ++start[i + 1];
            start[col[k] + 1] += col[k] != i;
        }
    const PfStatus status = lay_out(Q, n, n, start, true);
    free(start);
    if (status != PF_OK) return status;
    /* Rows taken in order fill every row in increasing column order. */
    for (int32_t i = 0; i < n; ++i)
        for (int64_t k = row_start[i]; k < row_start[i + 1]; ++k)
        {
            const int32_t j = col[k];
            const int64_t p = Q->span[i].end++;
            const int64_t q = j == i ? p : Q->span[j].end++;
            Q->col[p] = j;
            Q->val[p] = val[k];
            Q->twin[p] = (int32_t) (q - Q->span[j].start);
            Q->col[q] = i;
            Q->val[q] = val[k];
            Q->twin[q] = (int32_t) (p - Q->span[i].start);
            Q->nnz += j == i ? 1 : 2;
        }
    return PF_OK;
}

void pf_matrix_destroy(PfMatrix *A)
{
    free(A->span);
    free_storage(A);
    memset(A, 0, sizeof(*A));
}

/* ---- Reading ------------------------------------------------------------ */

int64_t pf_matrix_find(const PfMatrix *M, const PfMatrix *T, int32_t row,
                       int32_t col)
{
    const PfSpan r = M->span[row], c = T->span[col];
    if (r.end - r.start <= c.end - c.start)
    {
        for (int64_t p = r.start; p < r.end; ++p)
            if (M->col[p] == col) return p;
        return -1;
    }
    for (int64_t q = c.start; q < c.end; ++q)
        if (T->col[q] == row) return r.start + T->twin[q];
    return -1;
}

bool pf_matrix_multiple_of_scattered(const PfMatrix *A, int32_t i, int32_t p,
                                     double ratio, const int32_t *map,
                                     const PfNumerics *nm)
{
    const int64_t len = pf_matrix_len(A, i);
    if (len != pf_matrix_len(A, p) || ratio == 0.0 || !pf_finite(ratio))
        return false;
    const int32_t *ci = pf_matrix_cols(A, i);
    const double *vi = pf_matrix_vals(A, i), *vp = pf_matrix_vals(A, p);
    for (int64_t k = 0; k < len; ++k)
    {
        const int32_t at = map[ci[k]];
        if (at < 0 || !pf_proportional(vi[k], ratio, vp[at], nm)) return false;
    }
    return true;
}

bool pf_matrix_multiple(const PfMatrix *A, int32_t i, int32_t p, double ratio,
                        int32_t *map, const PfNumerics *nm)
{
    if (pf_matrix_len(A, i) != pf_matrix_len(A, p)) return false;
    pf_matrix_scatter(A, p, map);
    const bool multiple = pf_matrix_multiple_of_scattered(A, i, p, ratio, map, nm);
    pf_matrix_gather(A, p, map);
    return multiple;
}

/* ---- Planned combinations ----------------------------------------------- */

void pf_combination_begin(PfCombinationPlan *plan, const PfSource *source,
                          int32_t *map)
{
    plan->n_rows = plan->n_edits = 0;
    plan->cross.count = plan->more.count = 0;
    plan->source = *source;
    plan->map = map;
    plan->measured = plan->scattered = false;
    plan->reach = 0;
}

/* Before the first target is planned: the source copied, room for the scratch of
 * its entries, and the lengths of its lines of T. */
static PfStatus measure_source(PfCombinationPlan *plan, const PfMatrix *T)
{
    PfSource *source = &plan->source;
    const int64_t len = source->len;
    /* At most one edit per entry of the source, and one for `zero` after them. */
    if (pf_grow((void **) &plan->cols, &plan->cols_capacity, len, sizeof(int32_t)) !=
            PF_OK ||
        pf_grow((void **) &plan->vals, &plan->vals_capacity, len, sizeof(double)) !=
            PF_OK ||
        pf_grow((void **) &plan->slot, &plan->slot_capacity, len, sizeof(int32_t)) !=
            PF_OK ||
        pf_grow((void **) &plan->found, &plan->found_capacity, len,
                sizeof(int32_t)) != PF_OK ||
        pf_grow((void **) &plan->line_len, &plan->line_len_capacity, len,
                sizeof(int32_t)) != PF_OK ||
        pf_int_reserve(&plan->tails, len + 1) != PF_OK ||
        pf_int_reserve(&plan->cross, len) != PF_OK ||
        pf_int_reserve(&plan->more, len) != PF_OK)
        return PF_NO_MEMORY;
    if (len > 0)
    {
        memcpy(plan->cols, source->cols, (size_t) len * sizeof(int32_t));
        memcpy(plan->vals, source->vals, (size_t) len * sizeof(double));
    }
    source->cols = plan->cols;
    source->vals = plan->vals;
    for (int64_t q = 0; q < len; ++q)
    {
        const int32_t col = source->cols[q];
        plan->slot[q] = plan->found[q] = -1;
        plan->line_len[q] =
            col == source->skip ? 0 : (int32_t) pf_matrix_len(T, col);
        plan->reach += plan->line_len[q];
    }
    plan->measured = true;
    return PF_OK;
}

/* Before the first pass over a target: the source into the map. */
static void scatter_source(PfCombinationPlan *plan)
{
    const PfSource *source = &plan->source;
    for (int64_t q = 0; q < source->len; ++q)
        if (source->cols[q] != source->skip)
            plan->map[source->cols[q]] = (int32_t) q;
    plan->scattered = true;
}

void pf_combination_end(PfCombinationPlan *plan)
{
    if (!plan->scattered) return;
    const PfSource *source = &plan->source;
    for (int64_t q = 0; q < source->len; ++q) plan->map[source->cols[q]] = -1;
    plan->scattered = false;
}

void pf_combination_clear(PfCombinationPlan *plan)
{
    plan->n_rows = plan->n_edits = 0;
    if (plan->cross.count == 0) return;
    for (int64_t q = 0; q < plan->source.len; ++q) plan->slot[q] = -1;
    plan->cross.count = plan->more.count = 0;
}

void pf_combination_free(PfCombinationPlan *plan)
{
    free(plan->rows);
    free(plan->edits);
    free(plan->cols);
    free(plan->vals);
    free(plan->slot);
    free(plan->found);
    free(plan->line_len);
    pf_int_free(&plan->cross);
    pf_int_free(&plan->more);
    pf_int_free(&plan->tails);
    memset(plan, 0, sizeof(*plan));
}

/* One pass over the target: the offset of each column of the source in it (found),
 * and of `zero` when the source lacks it; with `written`, its largest entry.
 * Returns the offset of `zero`, -1 when absent or in the source. */
static int64_t scan_target(PfCombinationPlan *plan, const PfMatrix *M,
                           int32_t target, PfWritten *written)
{
    const PfSpan span = M->span[target];
    const int32_t *cols = M->col + span.start, *map = plan->map;
    const int32_t zero = plan->source.zero;
    int64_t zero_at = -1;
    for (int64_t k = 0; k < span.end - span.start; ++k)
    {
        const int32_t q = map[cols[k]];
        if (q >= 0)
            plan->found[q] = (int32_t) k;
        else if (cols[k] == zero)
            zero_at = k;
    }
    if (written)
        for (int64_t k = span.start; k < span.end; ++k)
            written->largest = pf_max(written->largest, fabs(M->val[k]));
    return zero_at;
}

/* Whether one pass over a target of `length` entries reads less than finding its
 * entries in the source's columns, each through the shorter of the target and the
 * column: when the finds would scan more than twice the target, as for a position
 * map over the target (pf_ws_combine_with), whose reads cost more than a scan's. */
static bool pass_reads_less(const PfCombinationPlan *plan, int64_t length)
{
    const int64_t budget = 2 * length;
    if (plan->reach <= budget) return false;
    int64_t scans = 0;
    for (int64_t q = 0; q < plan->source.len && scans <= budget; ++q)
        scans += plan->line_len[q] < length ? plan->line_len[q] : length;
    return scans > budget;
}

/* The offset of column `col` in the target, -1 when absent, through the shorter of
 * the target and the column. */
static inline int64_t find_in(const PfMatrix *M, const PfMatrix *T, int32_t target,
                              int32_t col)
{
    const int64_t p = pf_matrix_find(M, T, target, col);
    return p < 0 ? -1 : p - M->span[target].start;
}

PfStatus pf_combination_plan(PfCombinationPlan *plan, const PfMatrix *M,
                             const PfMatrix *T, int32_t target, double scale,
                             int way, const PfNumerics *nm, PfWritten *written,
                             int64_t *fill)
{
    *fill = 0;
    const PfSource *source = &plan->source;
    const int64_t length = pf_matrix_len(M, target);
    if ((!plan->measured && measure_source(plan, T) != PF_OK) ||
        pf_grow((void **) &plan->rows, &plan->rows_capacity, plan->n_rows + 1,
                sizeof(PfPlannedRow)) != PF_OK ||
        pf_grow((void **) &plan->edits, &plan->edits_capacity,
                plan->n_edits + source->len + 1, sizeof(PfEdit)) != PF_OK)
        return PF_NO_MEMORY;
    const bool pass = way > 0 || (way < 0 && pass_reads_less(plan, length));
    if (pass && !plan->scattered) scatter_source(plan);
    const int64_t zero_at = pass ? scan_target(plan, M, target, written) : -2;
    const double *vals = M->val + M->span[target].start;
    PfPlannedRow *row = &plan->rows[plan->n_rows++];
    *row = (PfPlannedRow){target, plan->n_edits, 0, length};
    PfEdit *edit = plan->edits + plan->n_edits;
    int64_t count = 0, now = length; /* the target's length as the edits are made */
    bool zeroed = false;
    for (int64_t q = 0; q < source->len; ++q)
    {
        const int32_t col = source->cols[q];
        if (col == source->skip) continue;
        int64_t at;
        if (pass)
        {
            at = plan->found[q];
            plan->found[q] = -1;
        }
        else
            at = find_in(M, T, target, col);
        const double old = at >= 0 ? vals[at] : 0.0;
        const bool zero = col == source->zero;
        zeroed = zeroed || zero;
        const double value =
            zero ? 0.0 : pf_combine(old, scale, source->vals[q], nm);
        if (written && value != 0.0 && value != old)
        {
            written->smallest = pf_min(written->smallest, fabs(value));
            written->largest = pf_max(written->largest, fabs(value));
        }
        if (value == old) continue;
        edit[count++] = (PfEdit){col, (int32_t) at, old, value};
        if (old != 0.0 && value != 0.0) continue;
        if (value == 0.0)
        {
            --now;
            continue;
        }
        row->peak = ++now > row->peak ? now : row->peak;
        /* a new entry: its line of T gains one */
        if (plan->slot[q] < 0)
        {
            plan->slot[q] = (int32_t) plan->cross.count;
            plan->cross.data[plan->cross.count++] = col;
            plan->more.data[plan->more.count++] = 0;
        }
        ++plan->more.data[plan->slot[q]];
    }
    if (source->zero >= 0 && !zeroed)
    {
        const int64_t at = pass ? zero_at : find_in(M, T, target, source->zero);
        if (at >= 0)
        {
            edit[count++] = (PfEdit){source->zero, (int32_t) at, vals[at], 0.0};
            --now;
        }
    }
    for (int64_t k = 0; written && !pass && k < length; ++k)
        written->largest = pf_max(written->largest, fabs(vals[k]));
    row->count = count;
    plan->n_edits += count;
    *fill = now - length;
    return PF_OK;
}

PfStatus pf_combination_reserve(PfMatrix *T, const PfCombinationPlan *plan)
{
    return pf_matrix_reserve_lines(T, plan->cross.count, plan->cross.data,
                                   plan->more.data);
}

PfStatus pf_combination_write(PfMatrix *M, PfMatrix *T, PfCombinationPlan *plan,
                              int64_t k, int32_t *moved)
{
    const PfPlannedRow row = plan->rows[k];
    if (pf_matrix_reserve(M, row.row, row.peak) != PF_OK) return PF_NO_MEMORY;
    const PfEdit *edit = plan->edits + row.first;
    int32_t *tails = plan->tails.data; /* room for every removal: one per edit */
    int64_t n_tails = 0;
    for (int64_t e = 0; e < row.count; ++e)
    {
        const int32_t col = edit[e].col;
        int64_t at = edit[e].at;
        if (at >= 0 && n_tails > 0 && moved[col] >= 0) at = moved[col];
        const int64_t start = M->span[row.row].start;
        if (edit[e].value == 0.0)
        {
            /* The last entry takes the vacated place. */
            const int64_t last = M->span[row.row].end - 1 - start;
            if (at != last)
            {
                const int32_t tail = M->col[start + last];
                if (moved[tail] < 0) tails[n_tails++] = tail;
                moved[tail] = (int32_t) at;
            }
            pf_matrix_remove(M, T, row.row, start + at);
        }
        else if (at >= 0)
            pf_matrix_update(M, T, start + at, edit[e].value);
        else
            pf_matrix_append(M, T, row.row, col, edit[e].value);
    }
    for (int64_t t = 0; t < n_tails; ++t) moved[tails[t]] = -1;
    return PF_OK;
}

/* ---- Output ------------------------------------------------------------- */

/* The output rows that came out of column order, which `unsorted` lists by their
 * index t in row_of, each sorted on its own. */
static PfStatus sort_rows(const int32_t *key, const int32_t *unsorted, int32_t count,
                          int64_t longest, PfCsr *out)
{
    int32_t *tmp_col = allocate(longest, sizeof(int32_t));
    double *tmp_val = allocate(longest, sizeof(double));
    const PfStatus status = tmp_col && tmp_val ? PF_OK : PF_NO_MEMORY;
    for (int32_t u = 0; status == PF_OK && u < count; ++u)
    {
        const int32_t r = key ? key[unsorted[u]] : unsorted[u];
        const int64_t first = out->row_start[r];
        sort_entries(out->col + first, out->val + first,
                     out->row_start[r + 1] - first, tmp_col, tmp_val);
    }
    free(tmp_col);
    free(tmp_val);
    return status;
}

/* The same rows written again in one sweep over the lines of T, the twin matrix of
 * A, in the order of their output columns: line j of T holds the entries of column
 * j, so that each row meets its entries in increasing output column, and every one
 * of them once. The rows hold the same entries as the copy left them, sorted. */
static PfStatus sweep_rows(const PfMatrix *A, const PfMatrix *T,
                           const int32_t *row_of, const int32_t *key,
                           const int32_t *unsorted, int32_t count,
                           const int32_t *col_map, int32_t cols, bool upper,
                           PfCsr *out)
{
    int32_t *slot = allocate(A->rows, sizeof(int32_t)); /* of each row of A, or -1 */
    int32_t *line = allocate(cols, sizeof(int32_t));    /* of each output column */
    int64_t *next = allocate(count, sizeof(int64_t));   /* where each slot writes */
    int32_t *least = allocate(count, sizeof(int32_t));  /* its first column kept */
    const PfStatus status = slot && line && next && least ? PF_OK : PF_NO_MEMORY;
    if (status == PF_OK)
    {
        for (int32_t i = 0; i < A->rows; ++i) slot[i] = -1;
        for (int32_t c = 0; c < cols; ++c) line[c] = -1;
        for (int32_t j = 0; j < T->rows; ++j)
            if (col_map[j] >= 0) line[col_map[j]] = j;
        for (int32_t u = 0; u < count; ++u)
        {
            const int32_t r = key ? key[unsorted[u]] : unsorted[u];
            slot[row_of[unsorted[u]]] = u;
            next[u] = out->row_start[r];
            least[u] = upper ? r : 0;
        }
        for (int32_t c = 0; c < cols; ++c)
        {
            const int32_t j = line[c];
            if (j < 0) continue;
            for (int64_t q = T->span[j].start; q < T->span[j].end; ++q)
            {
                const int32_t u = slot[T->col[q]];
                if (u < 0 || c < least[u]) continue;
                out->col[next[u]] = c;
                out->val[next[u]++] = T->val[q];
            }
        }
    }
    free(slot);
    free(line);
    free(next);
    free(least);
    return status;
}

/* The row starts of keyed output, once the rows are copied: output row key[t] ends
 * at ends[t], and the rows between are empty. Written apart from the copy, as one
 * stream of stores: interleaved with it, as when every coordinate of a large cone
 * has its row, each copied row's reads waited behind the stores (maxG60 in LMI
 * form: 24.5M row starts for 7,000 rows, 3.8 ms against 1.8 ms apart). */
static void spread_starts(const int32_t *key, const int64_t *ends, int32_t count,
                          int32_t rows, int64_t *row_start)
{
    int64_t end = 0;
    int32_t r = 0; /* the output rows written */
    for (int32_t t = 0; t < count; ++t)
    {
        for (; r < key[t]; ++r) row_start[r + 1] = end;
        end = ends[t];
        row_start[++r] = end;
    }
    for (; r < rows; ++r) row_start[r + 1] = end;
}

/* Output rows: row key[t] (t itself without keys) of the `rows` is row row_of[t] of
 * A, the others empty. One pass copies the rows as they lie; the rows it leaves out
 * of column order are then sorted one by one, or written again in one sweep over T
 * when that is less work. */
static PfStatus rows_to_csr(const PfMatrix *A, const PfMatrix *T,
                            const int32_t *row_of, const int32_t *key, int32_t count,
                            int32_t rows, const int32_t *col_map, int32_t cols,
                            bool upper, PfCsr *out, PfPool *pool)
{
    if (pool)
        return pf_matrix_rows_to_csr_on(A, T, row_of, key, count, rows, col_map,
                                        cols, upper, out, pool);
    PfStatus status = allocate_csr(out, rows, cols, A->nnz);
    if (status != PF_OK) return status;
    int32_t *unsorted = allocate(count, sizeof(int32_t));
    /* where each row ends: its row start, without keys */
    int64_t *ends = key ? allocate(count, sizeof(int64_t)) : out->row_start + 1;
    if (!unsorted || !ends)
    {
        free(unsorted);
        if (key) free(ends);
        pf_csr_destroy(out);
        return PF_NO_MEMORY;
    }
    int64_t at = 0, longest = 0, work = 0;
    int32_t n_unsorted = 0;
    out->row_start[0] = 0;
    for (int32_t t = 0; t < count; ++t)
    {
        const int32_t to = key ? key[t] : t; /* its output row */
        const int64_t first = at;
        bool sorted;
        at = row_to_csr(A, row_of[t], col_map, upper ? to : 0, out, at, &sorted);
        ends[t] = at;
        if (sorted) continue;
        unsorted[n_unsorted++] = t;
        longest = at - first > longest ? at - first : longest;
        work += sort_work(at - first);
    }
    out->nnz = at;
    if (key)
    {
        spread_starts(key, ends, count, rows, out->row_start);
        free(ends);
    }
    const int64_t sweep = T->nnz + T->rows + A->rows + cols;
    if (n_unsorted > 0)
        status = work > sweep ? sweep_rows(A, T, row_of, key, unsorted, n_unsorted,
                                           col_map, cols, upper, out)
                              : sort_rows(key, unsorted, n_unsorted, longest, out);
    free(unsorted);
    if (status != PF_OK) pf_csr_destroy(out);
    return status;
}

PfStatus pf_matrix_to_csr(const PfMatrix *A, const PfMatrix *T,
                          const int32_t *row_of, int32_t rows,
                          const int32_t *col_map, int32_t cols, bool upper,
                          PfCsr *out, PfPool *pool)
{
    return rows_to_csr(A, T, row_of, NULL, rows, rows, col_map, cols, upper, out,
                       pool);
}

PfStatus pf_matrix_to_csr_keyed(const PfMatrix *A, const PfMatrix *T,
                                const int32_t *row_of, const int32_t *key,
                                int32_t count, int32_t rows, const int32_t *col_map,
                                int32_t cols, PfCsr *out, PfPool *pool)
{
    return rows_to_csr(A, T, row_of, key, count, rows, col_map, cols, false, out,
                       pool);
}

void pf_csr_destroy(PfCsr *csr)
{
    free(csr->row_start);
    free(csr->col);
    free(csr->val);
    memset(csr, 0, sizeof(*csr));
}

/* ---- Checking ----------------------------------------------------------- */

static int compare_spans(const void *a, const void *b)
{
    const PfSpan *x = a, *y = b;
    return (x->start > y->start) - (x->start < y->start);
}

bool pf_matrix_check(const PfMatrix *A)
{
    if (A->used > A->capacity) return false;
    int64_t nnz = 0;
    PfSpan *spans = allocate(A->rows, sizeof(PfSpan));
    /* 1 + the last row seen holding each column: a duplicate meets its own row. */
    int32_t *seen = calloc((size_t) (A->cols > 0 ? A->cols : 1), sizeof(int32_t));
    bool ok = spans && seen;
    int32_t owned = 0;
    int64_t held = 0;
    for (int32_t i = 0; i < A->rows && ok; ++i)
    {
        const PfSpan s = A->span[i];
        held += s.limit - s.start;
        ok = 0 <= s.start && s.start <= s.end && s.end <= s.limit &&
             s.limit <= A->used;
        for (int64_t p = s.start; p < s.end && ok; ++p)
        {
            const int32_t c = A->col[p];
            ok = c >= 0 && c < A->cols && seen[c] != i + 1 && A->val[p] != 0.0 &&
                 isfinite(A->val[p]);
            if (ok) seen[c] = i + 1;
        }
        nnz += s.end - s.start;
        if (s.limit > s.start) spans[owned++] = s;
    }
    /* Rooms of different rows do not overlap. */
    if (ok) qsort(spans, (size_t) owned, sizeof(PfSpan), compare_spans);
    for (int32_t k = 1; k < owned && ok; ++k)
        ok = spans[k - 1].limit <= spans[k].start;
    free(spans);
    free(seen);
    return ok && nnz == A->nnz && held == A->held;
}

bool pf_matrix_twins(const PfMatrix *M, const PfMatrix *T)
{
    if (M->nnz != T->nnz || M->rows != T->cols || M->cols != T->rows) return false;
    for (int32_t i = 0; i < M->rows; ++i)
        for (int64_t p = M->span[i].start; p < M->span[i].end; ++p)
        {
            const int32_t c = M->col[p];
            if (c < 0 || c >= T->rows || M->twin[p] < 0) return false;
            const int64_t q = T->span[c].start + M->twin[p];
            if (q >= T->span[c].end || T->col[q] != i || T->val[q] != M->val[p] ||
                T->twin[q] != p - M->span[i].start)
                return false;
        }
    return true;
}
