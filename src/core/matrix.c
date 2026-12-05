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
    A->col = NULL;
    A->val = NULL;
}

/* Storage for `room` entries plus a quarter for rows that move. */
static PfStatus allocate_storage(PfMatrix *A, int64_t room)
{
    const int64_t capacity = room + room / 4 + 16;
    A->col = allocate(capacity, sizeof(int32_t));
    A->val = allocate(capacity, sizeof(double));
    if (!A->col || !A->val)
    {
        free_storage(A);
        return PF_NO_MEMORY;
    }
    A->capacity = capacity;
    A->used = 0;
    return PF_OK;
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
        const int64_t length = pf_matrix_len(A, i);
        PfSpan *span = &next.span[i];
        memcpy(next.col + next.used, A->col + span->start,
               (size_t) length * sizeof(int32_t));
        memcpy(next.val + next.used, A->val + span->start,
               (size_t) length * sizeof(double));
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
    memcpy(A->col + A->used, A->col + span->start, (size_t) count * sizeof(int32_t));
    memcpy(A->val + A->used, A->val + span->start, (size_t) count * sizeof(double));
    span->start = A->used;
    span->end = A->used + count;
    span->limit = A->used + room;
    A->used = span->limit;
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
static int64_t copy_row(const int32_t *col, const double *val, int64_t length,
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

PfStatus pf_matrix_transpose(const PfMatrix *A, PfMatrix *T)
{
    memset(T, 0, sizeof(*T));
    T->rows = A->cols;
    T->cols = A->rows;
    T->span = allocate(T->rows, sizeof(PfSpan));
    int64_t *count = calloc((size_t) (A->cols > 0 ? A->cols : 1), sizeof(int64_t));
    PfStatus status = PF_NO_MEMORY;
    if (!T->span || !count) goto done;
    for (int32_t i = 0; i < A->rows; ++i)
        for (int64_t p = A->span[i].start; p < A->span[i].end; ++p)
            ++count[A->col[p]];
    int64_t room = 0;
    for (int32_t j = 0; j < A->cols; ++j) room += room_for(count[j]);
    if (allocate_storage(T, room) != PF_OK) goto done;
    for (int32_t j = 0; j < T->rows; ++j)
    {
        T->span[j].start = T->span[j].end = T->used;
        T->span[j].limit = T->used + room_for(count[j]);
        T->used = T->span[j].limit;
    }
    /* Rows of A in increasing order keep the rows of T sorted. */
    for (int32_t i = 0; i < A->rows; ++i)
        for (int64_t p = A->span[i].start; p < A->span[i].end; ++p)
        {
            PfSpan *span = &T->span[A->col[p]];
            T->col[span->end] = i;
            T->val[span->end++] = A->val[p];
        }
    T->nnz = A->nnz;
    status = PF_OK;
done:
    free(count);
    if (status != PF_OK) pf_matrix_destroy(T);
    return status;
}

void pf_matrix_destroy(PfMatrix *A)
{
    free(A->span);
    free_storage(A);
    memset(A, 0, sizeof(*A));
}

/* ---- Reading ------------------------------------------------------------ */

/* First position from `lo` to the end of the row whose column is >= col. */
static int64_t lower_bound(const PfMatrix *A, int32_t row, int64_t lo, int32_t col)
{
    int64_t hi = A->span[row].end;
    while (lo < hi)
    {
        const int64_t mid = lo + (hi - lo) / 2;
        if (A->col[mid] < col)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

int64_t pf_matrix_find(const PfMatrix *A, int32_t row, int32_t col)
{
    const int64_t p = lower_bound(A, row, A->span[row].start, col);
    return p < A->span[row].end && A->col[p] == col ? p : -1;
}

int64_t pf_matrix_search(const PfMatrix *A, int32_t row, int64_t from, int32_t col)
{
    const int64_t start = A->span[row].start;
    return lower_bound(A, row, start + from, col) - start;
}

double pf_matrix_get(const PfMatrix *A, int32_t row, int32_t col)
{
    const int64_t p = pf_matrix_find(A, row, col);
    return p < 0 ? 0.0 : A->val[p];
}

/* ---- Writing ------------------------------------------------------------ */

PfStatus pf_matrix_insert_at(PfMatrix *A, int32_t row, int64_t offset, int32_t col,
                             double value)
{
    if (value == 0.0 || !isfinite(value) || col < 0 || col >= A->cols)
        return PF_INVALID;
    if (pf_matrix_reserve(A, row, pf_matrix_len(A, row) + 1) != PF_OK)
        return PF_NO_MEMORY;
    PfSpan *span = &A->span[row];
    const int64_t p = span->start + offset;
    const size_t tail = (size_t) (span->end - p);
    memmove(A->col + p + 1, A->col + p, tail * sizeof(int32_t));
    memmove(A->val + p + 1, A->val + p, tail * sizeof(double));
    A->col[p] = col;
    A->val[p] = value;
    ++span->end;
    ++A->nnz;
    return PF_OK;
}

void pf_matrix_remove_at(PfMatrix *A, int32_t row, int64_t offset)
{
    PfSpan *span = &A->span[row];
    const int64_t p = span->start + offset;
    const size_t tail = (size_t) (span->end - p - 1);
    memmove(A->col + p, A->col + p + 1, tail * sizeof(int32_t));
    memmove(A->val + p, A->val + p + 1, tail * sizeof(double));
    --span->end;
    --A->nnz;
}

PfStatus pf_matrix_set(PfMatrix *A, int32_t row, int32_t col, double value)
{
    if (value == 0.0 || !isfinite(value) || col < 0 || col >= A->cols)
        return PF_INVALID;
    const int64_t p = lower_bound(A, row, A->span[row].start, col);
    if (p < A->span[row].end && A->col[p] == col)
    {
        A->val[p] = value;
        return PF_OK;
    }
    return pf_matrix_insert_at(A, row, p - A->span[row].start, col, value);
}

bool pf_matrix_remove(PfMatrix *A, int32_t row, int32_t col)
{
    const int64_t p = pf_matrix_find(A, row, col);
    if (p < 0) return false;
    pf_matrix_remove_at(A, row, p - A->span[row].start);
    return true;
}

PfStatus pf_matrix_replace_row(PfMatrix *A, int32_t row, int64_t length,
                               const int32_t *cols, const double *vals)
{
    if (pf_matrix_reserve(A, row, length) != PF_OK) return PF_NO_MEMORY;
    PfSpan *span = &A->span[row];
    A->nnz += length - (span->end - span->start);
    /* An emptied row may come with null arrays, which memmove must not see. */
    if (length > 0)
    {
        memmove(A->col + span->start, cols, (size_t) length * sizeof(int32_t));
        memmove(A->val + span->start, vals, (size_t) length * sizeof(double));
    }
    span->end = span->start + length;
    return PF_OK;
}

void pf_matrix_clear_row(PfMatrix *A, int32_t row)
{
    A->nnz -= pf_matrix_len(A, row);
    A->span[row].end = A->span[row].start;
}

int64_t pf_matrix_drop_marked(PfMatrix *A, int32_t row, const uint8_t *marked)
{
    PfSpan *span = &A->span[row];
    int64_t kept = span->start;
    for (int64_t p = span->start; p < span->end; ++p)
        if (!marked[A->col[p]])
        {
            A->col[kept] = A->col[p];
            A->val[kept++] = A->val[p];
        }
    const int64_t dropped = span->end - kept;
    span->end = kept;
    A->nnz -= dropped;
    return dropped;
}

PfStatus pf_matrix_add_rows(PfMatrix *A, int32_t count, int32_t *first)
{
    if (count < 0 || A->rows > INT32_MAX - count) return PF_INVALID;
    PfSpan *span =
        realloc(A->span, (size_t) (A->rows + count > 0 ? A->rows + count : 1) *
                             sizeof(PfSpan));
    if (!span) return PF_NO_MEMORY;
    A->span = span;
    for (int32_t k = 0; k < count; ++k)
        span[A->rows + k] = (PfSpan) {A->used, A->used, A->used};
    if (first) *first = A->rows;
    A->rows += count;
    return PF_OK;
}

/* ---- Output ------------------------------------------------------------- */

PfStatus pf_matrix_to_csr(const PfMatrix *A, const int32_t *row_of, int32_t rows,
                          const int32_t *col_map, int32_t cols, PfCsr *out)
{
    /* The live entries bound the output, so one pass fills it. */
    if (allocate_csr(out, rows, cols, A->nnz) != PF_OK) return PF_NO_MEMORY;
    int64_t at = out->row_start[0] = 0;
    for (int32_t r = 0; r < rows; ++r)
    {
        const PfSpan span = A->span[row_of[r]];
        for (int64_t p = span.start; p < span.end; ++p)
        {
            const int32_t j = col_map[A->col[p]];
            if (j < 0) continue;
            out->col[at] = j;
            out->val[at++] = A->val[p];
        }
        out->row_start[r + 1] = at;
    }
    out->nnz = at;
    return PF_OK;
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
    if (!spans) return false;
    bool ok = true;
    int32_t owned = 0;
    for (int32_t i = 0; i < A->rows && ok; ++i)
    {
        const PfSpan s = A->span[i];
        ok = 0 <= s.start && s.start <= s.end && s.end <= s.limit &&
             s.limit <= A->used;
        for (int64_t p = s.start; p < s.end && ok; ++p)
            ok = A->col[p] >= 0 && A->col[p] < A->cols && A->val[p] != 0.0 &&
                 isfinite(A->val[p]) && (p == s.start || A->col[p - 1] < A->col[p]);
        nnz += s.end - s.start;
        if (s.limit > s.start) spans[owned++] = s;
    }
    /* Rooms of different rows do not overlap. */
    qsort(spans, (size_t) owned, sizeof(PfSpan), compare_spans);
    for (int32_t k = 1; k < owned && ok; ++k)
        ok = spans[k - 1].limit <= spans[k].start;
    free(spans);
    return ok && nnz == A->nnz;
}
