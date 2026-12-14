/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "matrix.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Room given to a row of `length` entries: the entries plus half again, at least
 * two. */
static int64_t room_for(int64_t length)
{
    return length + 2 + length / 2;
}

static void *allocate(int64_t count, size_t size)
{
    if (count < 0 || (uint64_t) count > SIZE_MAX / size) return NULL;
    return malloc((size_t) (count > 0 ? count : 1) * size);
}

static void free_storage(PfMatrix *A)
{
    free(A->col);
    free(A->val);
    free(A->twin);
    A->col = NULL;
    A->val = NULL;
    A->twin = NULL;
}

/* Storage for `room` entries plus a quarter for rows that move. */
static PfStatus allocate_storage(PfMatrix *A, int64_t room)
{
    const int64_t capacity = room + room / 4 + 16;
    A->col = allocate(capacity, sizeof(int32_t));
    A->val = allocate(capacity, sizeof(double));
    A->twin = allocate(capacity, sizeof(int32_t));
    if (!A->col || !A->val || !A->twin)
    {
        free_storage(A);
        return PF_NO_MEMORY;
    }
    A->capacity = capacity;
    A->used = 0;
    return PF_OK;
}

/* Empty rows of the given lengths, each with its room. */
static PfStatus lay_out(PfMatrix *A, int32_t rows, int32_t cols,
                        const int64_t *length)
{
    memset(A, 0, sizeof(*A));
    A->rows = rows;
    A->cols = cols;
    A->span = allocate(rows, sizeof(PfSpan));
    int64_t room = 0;
    for (int32_t i = 0; i < rows; ++i) room += room_for(length[i]);
    if (!A->span || allocate_storage(A, room) != PF_OK)
    {
        pf_matrix_destroy(A);
        return PF_NO_MEMORY;
    }
    for (int32_t i = 0; i < rows; ++i)
    {
        A->span[i] = (PfSpan) {A->used, A->used, A->used + room_for(length[i])};
        A->used = A->span[i].limit;
    }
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

/* Lays the rows out again in row order, each with fresh room, leaving at least
 * `extra` entries free at the end. */
static PfStatus repack(PfMatrix *A, int64_t extra)
{
    int64_t room = extra;
    for (int32_t i = 0; i < A->rows; ++i) room += room_for(pf_matrix_len(A, i));
    PfMatrix next = *A;
    if (allocate_storage(&next, room) != PF_OK) return PF_NO_MEMORY;
    for (int32_t i = 0; i < A->rows; ++i)
    {
        PfSpan *span = &next.span[i];
        const int64_t length = span->end - span->start;
        copy_row_to(&next, next.used, A, *span);
        span->start = next.used;
        span->end = next.used + length;
        span->limit = next.used + room_for(length);
        next.used = span->limit;
    }
    free_storage(A);
    *A = next;
    return PF_OK;
}

PfStatus pf_matrix_reserve(PfMatrix *A, int32_t row, int64_t length)
{
    PfSpan *span = &A->span[row];
    if (span->limit - span->start >= length) return PF_OK;
    const int64_t room = room_for(length);
    /* The last row in the storage grows in place. */
    if (span->limit == A->used && span->start + room <= A->capacity)
    {
        span->limit = span->start + room;
        A->used = span->limit;
        return PF_OK;
    }
    if (A->used + room > A->capacity)
    {
        if (repack(A, room) != PF_OK) return PF_NO_MEMORY;
        span = &A->span[row];
        if (span->limit - span->start >= length) return PF_OK;
    }
    const int64_t count = span->end - span->start;
    copy_row_to(A, A->used, A, *span);
    span->start = A->used;
    span->end = A->used + count;
    span->limit = A->used + room;
    A->used = span->limit;
    return PF_OK;
}

PfStatus pf_matrix_insert(PfMatrix *M, PfMatrix *T, int32_t row, int32_t col,
                          double value)
{
    if (value == 0.0 || !isfinite(value) || col < 0 || col >= M->cols)
        return PF_INVALID;
    const bool own = own_twin(M, T, row, col); /* one entry */
    if (pf_matrix_reserve(M, row, pf_matrix_len(M, row) + 1) != PF_OK ||
        pf_matrix_reserve(T, col, pf_matrix_len(T, col) + 1) != PF_OK)
        return PF_NO_MEMORY;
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

/* Sorts entries by column: insertion sort for short rows, merge sort otherwise. */
static void sort_entries(int32_t *col, double *val, int64_t n, int32_t *tmp_col,
                         double *tmp_val)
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
    status = PF_OK;
done:
    free(tmp_col);
    free(tmp_val);
    if (status != PF_OK) pf_matrix_destroy(A);
    return status;
}

/* Room for `nnz` entries of a CSR matrix with `rows` rows. */
static PfStatus allocate_csr(PfCsr *out, int32_t rows, int32_t cols, int64_t nnz)
{
    *out = (PfCsr) {rows, cols, 0, NULL, NULL, NULL};
    out->row_start = allocate((int64_t) rows + 1, sizeof(int64_t));
    out->col = allocate(nnz, sizeof(int32_t));
    out->val = allocate(nnz, sizeof(double));
    if (out->row_start && out->col && out->val) return PF_OK;
    pf_csr_destroy(out);
    return PF_NO_MEMORY;
}

PfStatus pf_csr_copy(PfCsr *out, int32_t rows, int32_t cols,
                     const int64_t *row_start, const int32_t *col, const double *val)
{
    memset(out, 0, sizeof(*out));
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

/* An offset that leaves its row identically zero: +0, not -0, which the output must
 * give back. */
static bool zero_offset(double offset)
{
    return offset == 0.0 && !signbit(offset);
}

PfStatus pf_csr_copy_keyed(PfCsr *out, int32_t **key, double **offset_out,
                           int32_t rows, int32_t cols, const int64_t *row_start,
                           const int32_t *col, const double *val,
                           const double *offset)
{
    memset(out, 0, sizeof(*out));
    *key = NULL;
    *offset_out = NULL;
    if (rows < 0 || cols < 0 || !row_start || row_start[0] != 0 || !offset ||
        (row_start[rows] > 0 && (!col || !val)))
        return PF_INVALID;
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

PfStatus pf_matrix_transpose(PfMatrix *A, PfMatrix *T)
{
    int64_t *count = calloc((size_t) (A->cols > 0 ? A->cols : 1), sizeof(int64_t));
    if (!count)
    {
        memset(T, 0, sizeof(*T));
        return PF_NO_MEMORY;
    }
    for (int32_t i = 0; i < A->rows; ++i)
        for (int64_t p = A->span[i].start; p < A->span[i].end; ++p)
            ++count[A->col[p]];
    const PfStatus status = lay_out(T, A->cols, A->rows, count);
    free(count);
    if (status != PF_OK) return status;
    /* Per row of A: its entries whose twins are set. */
    int32_t *cursor = calloc((size_t) (A->rows > 0 ? A->rows : 1), sizeof(int32_t));
    if (!cursor)
    {
        pf_matrix_destroy(T);
        return PF_NO_MEMORY;
    }
    /* Rows of A in increasing order fill the rows of T in increasing order. */
    for (int32_t i = 0; i < A->rows; ++i)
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
    /* The rows of T in order meet the entries of each row of A in order, the
     * order of its columns: the twins of T come in one sequential pass. */
    for (int32_t c = 0; c < T->rows; ++c)
        for (int64_t q = T->span[c].start; q < T->span[c].end; ++q)
            T->twin[q] = cursor[T->col[q]]++;
    free(cursor);
    T->nnz = A->nnz;
    return PF_OK;
}

PfStatus pf_matrix_from_upper(PfMatrix *Q, int32_t n, const int64_t *row_start,
                              const int32_t *col, const double *val)
{
    int64_t *length = calloc((size_t) (n > 0 ? n : 1), sizeof(int64_t));
    if (!length)
    {
        memset(Q, 0, sizeof(*Q));
        return PF_NO_MEMORY;
    }
    for (int32_t i = 0; i < n; ++i)
        for (int64_t k = row_start[i]; k < row_start[i + 1]; ++k)
        {
            ++length[i];
            length[col[k]] += col[k] != i;
        }
    const PfStatus status = lay_out(Q, n, n, length);
    free(length);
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

/* ---- Output ------------------------------------------------------------- */

/* Room for `rows` output rows holding the rows row_of[0 .. count) of A, whose live
 * entries bound the output so that one pass fills it, and for sorting the longest;
 * NULL buffers when memory runs out. */
static PfStatus begin_csr(const PfMatrix *A, const int32_t *row_of, int32_t count,
                          int32_t rows, int32_t cols, PfCsr *out, int32_t **tmp_col,
                          double **tmp_val)
{
    int64_t longest = 0;
    for (int32_t t = 0; t < count; ++t)
        if (pf_matrix_len(A, row_of[t]) > longest)
            longest = pf_matrix_len(A, row_of[t]);
    *tmp_col = allocate(longest, sizeof(int32_t));
    *tmp_val = allocate(longest, sizeof(double));
    if (!*tmp_col || !*tmp_val) return PF_NO_MEMORY;
    const PfStatus status = allocate_csr(out, rows, cols, A->nnz);
    if (status == PF_OK) out->row_start[0] = 0;
    return status;
}

/* Row i of A into `out` from place `at` on, its columns renumbered, those below
 * `least` dropped, sorted; returns the place after it. */
static int64_t row_to_csr(const PfMatrix *A, int32_t i, const int32_t *col_map,
                          int32_t least, PfCsr *out, int64_t at, int32_t *tmp_col,
                          double *tmp_val)
{
    const int64_t first = at;
    const PfSpan span = A->span[i];
    bool sorted = true;
    for (int64_t p = span.start; p < span.end; ++p)
    {
        const int32_t j = col_map[A->col[p]];
        if (j < least) continue;
        sorted = sorted && (at == first || out->col[at - 1] < j);
        out->col[at] = j;
        out->val[at++] = A->val[p];
    }
    if (!sorted)
        sort_entries(out->col + first, out->val + first, at - first, tmp_col,
                     tmp_val);
    return at;
}

PfStatus pf_matrix_to_csr(const PfMatrix *A, const int32_t *row_of, int32_t rows,
                          const int32_t *col_map, int32_t cols, bool upper,
                          PfCsr *out)
{
    int32_t *tmp_col;
    double *tmp_val;
    PfStatus status =
        begin_csr(A, row_of, rows, rows, cols, out, &tmp_col, &tmp_val);
    int64_t at = 0;
    for (int32_t r = 0; status == PF_OK && r < rows; ++r)
    {
        at = row_to_csr(A, row_of[r], col_map, upper ? r : 0, out, at, tmp_col,
                        tmp_val);
        out->row_start[r + 1] = at;
    }
    if (status == PF_OK) out->nnz = at;
    free(tmp_col);
    free(tmp_val);
    return status;
}

PfStatus pf_matrix_to_csr_keyed(const PfMatrix *A, const int32_t *row_of,
                                const int32_t *key, int32_t count, int32_t rows,
                                const int32_t *col_map, int32_t cols, PfCsr *out)
{
    int32_t *tmp_col;
    double *tmp_val;
    PfStatus status =
        begin_csr(A, row_of, count, rows, cols, out, &tmp_col, &tmp_val);
    int64_t at = 0;
    int32_t r = 0; /* the output rows written */
    for (int32_t t = 0; status == PF_OK && t < count; ++t)
    {
        for (; r < key[t]; ++r) out->row_start[r + 1] = at;
        at = row_to_csr(A, row_of[t], col_map, 0, out, at, tmp_col, tmp_val);
        out->row_start[++r] = at;
    }
    for (; status == PF_OK && r < rows; ++r) out->row_start[r + 1] = at;
    if (status == PF_OK) out->nnz = at;
    free(tmp_col);
    free(tmp_val);
    return status;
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
    for (int32_t i = 0; i < A->rows && ok; ++i)
    {
        const PfSpan s = A->span[i];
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
    return ok && nnz == A->nnz;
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
