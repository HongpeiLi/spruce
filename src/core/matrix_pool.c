/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The construction, the copy and the output on a pool. Each writes what its serial
 * version writes, bit for bit, whatever the parts and the workers: a part writes
 * only its own rows, and the places in other lines that the counts of the parts
 * before it leave to it; those places, the row starts and the room come from integer
 * counts put together in the order of the parts. No value is computed, only
 * moved. */

#include "matrix_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* The parts a loop that counts per line may cut its items into: one per worker, and
 * no more than such counts, parts times lines, can be had for twice the work. */
static int32_t count_parts(const SpPool *pool, int64_t work, int64_t lines)
{
    const int64_t workers = sp_pool_workers(pool);
    const int64_t parts = lines > 0 ? 2 * work / lines : workers;
    return (int32_t) (parts < 1 ? 1 : parts > workers ? workers : parts);
}

typedef struct
{
    SpMatrix *A;
    const int64_t *start;
    bool counted, filled;
    int64_t room[SP_POOL_MOST_PARTS]; /* per part: its room, then where it starts */
} LayOut;

static void lay_out_room(void *context, int64_t begin, int64_t end, int32_t part,
                         int32_t worker)
{
    (void) worker;
    LayOut *lay = context;
    int64_t room = 0;
    for (int64_t i = begin; i < end; ++i)
        room += room_for(row_length(lay->start, (int32_t) i, lay->counted));
    lay->room[part] = room;
}

static void lay_out_spans(void *context, int64_t begin, int64_t end, int32_t part,
                          int32_t worker)
{
    (void) worker;
    LayOut *lay = context;
    SpSpan *span = lay->A->span;
    int64_t at = lay->room[part];
    for (int64_t i = begin; i < end; ++i)
    {
        const int64_t length = row_length(lay->start, (int32_t) i, lay->counted);
        span[i].start = at;
        span[i].end = lay->filled ? at + length : at;
        at += room_for(length);
        span[i].limit = at;
    }
}

/* lay_out in parts: the room of each part, then its spans from where the parts
 * before it end. With `filled`, each row ends at its length, the entries to be
 * placed by the caller. */
static SpStatus lay_out_on(SpMatrix *A, int32_t rows, int32_t cols,
                           const int64_t *start, bool counted, bool filled,
                           SpPool *pool)
{
    memset(A, 0, sizeof(*A));
    A->rows = rows;
    A->cols = cols;
    A->span = allocate(rows, sizeof(SpSpan));
    if (!A->span) return SP_NO_MEMORY;
    SpRanges ranges;
    sp_pool_ranges(pool, &ranges, rows, NULL, NULL, 0);
    LayOut lay = {.A = A, .start = start, .counted = counted, .filled = filled};
    sp_pool_for(pool, &ranges, lay_out_room, &lay);
    const int64_t room = sp_pool_offsets(lay.room, ranges.parts);
    if (allocate_storage(A, room) != SP_OK)
    {
        sp_matrix_destroy(A);
        return SP_NO_MEMORY;
    }
    sp_pool_for(pool, &ranges, lay_out_spans, &lay);
    A->used = A->held = room;
    return SP_OK;
}

/* ---- The build on a pool ---- */

typedef struct
{
    SpMatrix *A, *T;
    const SpCsr *csr;
    int32_t parts;
    /* [parts * cols]: per part, its entries in each column, then the place of its
     * first entry in the column's line of T, which grows as the part places */
    int32_t *next;
    int64_t *length; /* [cols + 1]: length[c + 1], the entries of column c */
} Build;

static void build_count(void *context, int64_t begin, int64_t end, int32_t part,
                        int32_t worker)
{
    (void) worker;
    const Build *b = context;
    const SpCsr *csr = b->csr;
    int32_t *count = b->next + (int64_t) part * csr->cols;
    memset(count, 0, (size_t) csr->cols * sizeof(int32_t));
    for (int64_t k = csr->row_start[begin]; k < csr->row_start[end]; ++k)
        ++count[csr->col[k]];
}

static void build_scan(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) part;
    (void) worker;
    const Build *b = context;
    const int64_t cols = b->csr->cols;
    for (int64_t c = begin; c < end; ++c)
    {
        int32_t at = 0;
        for (int32_t t = 0; t < b->parts; ++t)
        {
            int32_t *count = &b->next[t * cols + c];
            const int32_t here = *count;
            *count = at;
            at += here;
        }
        b->length[c + 1] = at;
    }
}

/* A part's rows into their room, and each entry's twin to its place in its line
 * of T: after the entries of the parts before, and of the part's rows before. */
static void build_place(void *context, int64_t begin, int64_t end, int32_t part,
                        int32_t worker)
{
    (void) worker;
    const Build *b = context;
    SpMatrix *A = b->A, *T = b->T;
    const SpCsr *csr = b->csr;
    int32_t *next = b->next + (int64_t) part * csr->cols;
    for (int64_t i = begin; i < end; ++i)
    {
        const int64_t from = csr->row_start[i], at = A->span[i].start;
        const int64_t length = csr->row_start[i + 1] - from;
        for (int64_t k = 0; k < length; ++k)
        {
            const int32_t c = csr->col[from + k];
            const double v = csr->val[from + k];
            const int32_t offset = next[c]++;
            const int64_t q = T->span[c].start + offset;
            A->col[at + k] = c;
            A->val[at + k] = v;
            A->twin[at + k] = offset;
            T->col[q] = (int32_t) i;
            T->val[q] = v;
            T->twin[q] = (int32_t) k;
        }
    }
}

/* sp_matrix_build on a pool. A line of T lists its rows in increasing order, as
 * when the rows are placed in order, and the twin of an entry of T is the entry's
 * offset in its row, which the sequential pass of link_twins counts out of rows in
 * increasing column order: the same storage. */
SpStatus sp_matrix_build_on(SpMatrix *A, SpMatrix *T, const SpCsr *csr, SpPool *pool)
{
    memset(A, 0, sizeof(*A));
    memset(T, 0, sizeof(*T));
    SpRanges rows, lines;
    sp_pool_ranges(pool, &rows, csr->rows, sp_pool_starts, csr->row_start,
                   count_parts(pool, csr->nnz + csr->rows, csr->cols));
    sp_pool_ranges(pool, &lines, csr->cols, NULL, NULL, 0);
    Build b = {A,
               T,
               csr,
               rows.parts,
               allocate((int64_t) rows.parts * csr->cols, sizeof(int32_t)),
               allocate((int64_t) csr->cols + 1, sizeof(int64_t))};
    SpStatus status = b.next && b.length ? SP_OK : SP_NO_MEMORY;
    if (status == SP_OK)
    {
        sp_pool_for(pool, &rows, build_count, &b);
        sp_pool_for(pool, &lines, build_scan, &b);
        status =
            lay_out_on(A, csr->rows, csr->cols, csr->row_start, false, true, pool);
    }
    if (status == SP_OK)
        status = lay_out_on(T, csr->cols, csr->rows, b.length, true, true, pool);
    if (status == SP_OK)
    {
        sp_pool_for(pool, &rows, build_place, &b);
        A->nnz = T->nnz = csr->nnz;
    }
    free(b.next);
    free(b.length);
    if (status != SP_OK)
    {
        sp_matrix_destroy(A);
        sp_matrix_destroy(T);
    }
    return status;
}

/* ---- The transpose on a pool ---- */

typedef struct
{
    Build places; /* its counts, of the rows of csr */
    /* per part of the columns: its entries, then where its first goes */
    int64_t entries[SP_POOL_MOST_PARTS];
    int64_t *start; /* [cols + 1], the places' length */
    int32_t *row;
    double *val;
} Transpose;

static void transpose_scan(void *context, int64_t begin, int64_t end, int32_t part,
                           int32_t worker)
{
    Transpose *t = context;
    build_scan(&t->places, begin, end, part, worker);
    int64_t entries = 0;
    for (int64_t c = begin; c < end; ++c) entries += t->start[c + 1];
    t->entries[part] = entries;
}

static void transpose_start(void *context, int64_t begin, int64_t end, int32_t part,
                            int32_t worker)
{
    (void) worker;
    Transpose *t = context;
    int64_t at = t->entries[part];
    for (int64_t c = begin; c < end; ++c)
    {
        at += t->start[c + 1];
        t->start[c + 1] = at;
    }
}

static void transpose_place(void *context, int64_t begin, int64_t end, int32_t part,
                            int32_t worker)
{
    (void) worker;
    const Transpose *t = context;
    const SpCsr *csr = t->places.csr;
    int32_t *next = t->places.next + (int64_t) part * csr->cols;
    for (int64_t i = begin; i < end; ++i)
        for (int64_t k = csr->row_start[i]; k < csr->row_start[i + 1]; ++k)
        {
            const int32_t c = csr->col[k];
            const int64_t q = t->start[c] + next[c]++;
            t->row[q] = (int32_t) i;
            t->val[q] = csr->val[k];
        }
}

/* The counts of sp_matrix_build_on, and the entries placed by them; without a pool
 * there is one part. */
SpStatus sp_csr_transpose(const SpCsr *csr, int64_t *start, int32_t *row,
                          double *val, SpPool *pool)
{
    SpRanges rows, lines;
    sp_pool_ranges(pool, &rows, csr->rows, sp_pool_starts, csr->row_start,
                   count_parts(pool, csr->nnz + csr->rows, csr->cols));
    sp_pool_ranges(pool, &lines, csr->cols, NULL, NULL, 0);
    int32_t *next = allocate((int64_t) rows.parts * csr->cols, sizeof(int32_t));
    if (!next) return SP_NO_MEMORY;
    Transpose t = {.places = {NULL, NULL, csr, rows.parts, next, start},
                   .start = start,
                   .row = row,
                   .val = val};
    start[0] = 0;
    sp_pool_for(pool, &rows, build_count, &t.places);
    sp_pool_for(pool, &lines, transpose_scan, &t);
    sp_pool_offsets(t.entries, lines.parts);
    sp_pool_for(pool, &lines, transpose_start, &t);
    sp_pool_for(pool, &rows, transpose_place, &t);
    free(next);
    return SP_OK;
}

/* ---- The full pattern of Q on a pool ---- */

typedef struct
{
    SpMatrix *Q;
    int32_t n;
    const int64_t *row_start;
    const int32_t *col;
    const double *val;
    int32_t parts;
    /* [parts * n] with entries off the diagonal, else NULL: per part, its entries
     * above the diagonal in each column, then the place of its first in the row of
     * that column, which grows as the part places */
    int32_t *next;
    int64_t *length;                    /* [n + 1]: length[i + 1], row i's entries */
    int64_t strict[SP_POOL_MOST_PARTS]; /* per part: its entries off the diagonal */
} Upper;

static void upper_strict(void *context, int64_t begin, int64_t end, int32_t part,
                         int32_t worker)
{
    (void) worker;
    Upper *u = context;
    int64_t strict = 0;
    for (int64_t i = begin; i < end; ++i)
        for (int64_t k = u->row_start[i]; k < u->row_start[i + 1]; ++k)
            strict += u->col[k] != i;
    u->strict[part] = strict;
}

static void upper_count(void *context, int64_t begin, int64_t end, int32_t part,
                        int32_t worker)
{
    (void) worker;
    const Upper *u = context;
    int32_t *count = u->next + (int64_t) part * u->n;
    memset(count, 0, (size_t) u->n * sizeof(int32_t));
    for (int64_t i = begin; i < end; ++i)
        for (int64_t k = u->row_start[i]; k < u->row_start[i + 1]; ++k)
            if (u->col[k] != i) ++count[u->col[k]];
}

/* Row i holds its entries (i, r), r < i, the entries above the diagonal in column
 * i, and then its upper triangle. */
static void upper_scan(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) part;
    (void) worker;
    const Upper *u = context;
    for (int64_t i = begin; i < end; ++i)
    {
        int32_t at = 0;
        for (int32_t t = 0; u->next && t < u->parts; ++t)
        {
            int32_t *count = &u->next[t * (int64_t) u->n + i];
            const int32_t here = *count;
            *count = at;
            at += here;
        }
        u->length[i + 1] = at + (u->row_start[i + 1] - u->row_start[i]);
    }
}

static void upper_place(void *context, int64_t begin, int64_t end, int32_t part,
                        int32_t worker)
{
    (void) worker;
    const Upper *u = context;
    SpMatrix *Q = u->Q;
    int32_t *next = u->next ? u->next + (int64_t) part * u->n : NULL;
    for (int64_t i = begin; i < end; ++i)
    {
        const int64_t from = u->row_start[i];
        const int64_t length = u->row_start[i + 1] - from;
        const SpSpan row = Q->span[i];
        const int64_t lower = row.end - row.start - length;
        for (int64_t k = 0; k < length; ++k)
        {
            const int32_t j = u->col[from + k];
            const double v = u->val[from + k];
            const int64_t p = row.start + lower + k;
            Q->col[p] = j;
            Q->val[p] = v;
            Q->twin[p] = (int32_t) (lower + k);
            if (j == i) continue;
            const int32_t offset = next[j]++;
            const int64_t q = Q->span[j].start + offset;
            Q->col[q] = (int32_t) i;
            Q->val[q] = v;
            Q->twin[q] = (int32_t) (lower + k);
            Q->twin[p] = offset;
        }
    }
}

/* sp_matrix_from_upper on a pool: the rows taken in order put the entries (i, r),
 * r < i, into row i in the order of r, before its upper triangle, which the counts
 * per part give each part its places for. The counts are made only when the upper
 * triangle holds an entry off the diagonal. */
SpStatus sp_matrix_from_upper_on(SpMatrix *Q, int32_t n, const int64_t *row_start,
                                 const int32_t *col, const double *val, SpPool *pool)
{
    memset(Q, 0, sizeof(*Q));
    Upper *u = calloc(1, sizeof(Upper));
    if (!u) return SP_NO_MEMORY;
    *u = (Upper) {.Q = Q, .n = n, .row_start = row_start, .col = col, .val = val};
    SpRanges rows, lines;
    sp_pool_ranges(pool, &rows, n, sp_pool_starts, row_start, 0);
    sp_pool_for(pool, &rows, upper_strict, u);
    const int64_t strict = sp_pool_offsets(u->strict, rows.parts);
    if (strict > 0)
        sp_pool_ranges(pool, &rows, n, sp_pool_starts, row_start,
                       count_parts(pool, row_start[n] + n, n));
    sp_pool_ranges(pool, &lines, n, NULL, NULL, 0);
    u->parts = rows.parts;
    u->length = allocate((int64_t) n + 1, sizeof(int64_t));
    if (strict > 0) u->next = allocate((int64_t) rows.parts * n, sizeof(int32_t));
    SpStatus status = u->length && (strict == 0 || u->next) ? SP_OK : SP_NO_MEMORY;
    if (status == SP_OK)
    {
        if (strict > 0) sp_pool_for(pool, &rows, upper_count, u);
        sp_pool_for(pool, &lines, upper_scan, u);
        status = lay_out_on(Q, n, n, u->length, true, true, pool);
    }
    if (status == SP_OK)
    {
        sp_pool_for(pool, &rows, upper_place, u);
        Q->nnz = row_start[n] + strict;
    }
    free(u->next);
    free(u->length);
    free(u);
    return status;
}

/* ---- The copy on a pool ---- */

/* Row starts not validated yet: each held within [0, entries], so that a cut by
 * them is merely uneven when they are out of order. */
typedef struct
{
    const int64_t *row_start;
    int64_t entries;
} Starts;

static int64_t clamped_starts(const void *data, int64_t i)
{
    const Starts *s = data;
    const int64_t at = s->row_start[i];
    return (at < 0 ? 0 : at > s->entries ? s->entries : at) + i;
}

typedef struct
{
    SpCsr *out;
    int32_t *key;       /* keyed: the input row of each output row */
    double *offset_out; /* keyed: its offset */
    int32_t cols;
    const int64_t *row_start;
    const int32_t *col;
    const double *val;
    const double *offset; /* keyed: per input row; NULL copies every row */
    /* per part: its rows that may be kept (all without keys), then where its first
     * goes; the rows and entries it kept; its longest row; how it went */
    int64_t first[SP_POOL_MOST_PARTS], kept[SP_POOL_MOST_PARTS];
    int64_t entries[SP_POOL_MOST_PARTS], longest[SP_POOL_MOST_PARTS];
    SpStatus status[SP_POOL_MOST_PARTS];
} Copy;

/* A part's row starts and offsets validated, as sp_csr_copy and sp_csr_copy_keyed
 * validate them, and its rows that may be kept counted. */
static void copy_measure(void *context, int64_t begin, int64_t end, int32_t part,
                         int32_t worker)
{
    (void) worker;
    Copy *c = context;
    int64_t kept = 0, longest = 0;
    SpStatus status = SP_OK;
    for (int64_t i = begin; i < end; ++i)
    {
        const int64_t length = c->row_start[i + 1] - c->row_start[i];
        if (length < 0 || (c->offset && !isfinite(c->offset[i])))
        {
            status = SP_INVALID;
            break;
        }
        if (c->offset && length == 0 && zero_offset(c->offset[i])) continue;
        ++kept;
        longest = length > longest ? length : longest;
    }
    c->first[part] = kept;
    c->longest[part] = longest;
    c->status[part] = status;
}

/* A part's rows copied from where its input entries start, and, with keys, from
 * where its first row goes; a row of explicit zeros whose offset is +0 is dropped
 * once copied, as sp_csr_copy_keyed drops it. */
static void copy_rows(void *context, int64_t begin, int64_t end, int32_t part,
                      int32_t worker)
{
    (void) worker;
    Copy *c = context;
    SpCsr *out = c->out;
    int32_t *tmp_col = allocate(c->longest[part], sizeof(int32_t));
    double *tmp_val = allocate(c->longest[part], sizeof(double));
    int64_t at = c->row_start[begin], t = c->first[part];
    SpStatus status = tmp_col && tmp_val ? SP_OK : SP_NO_MEMORY;
    for (int64_t i = begin; status == SP_OK && i < end; ++i)
    {
        const int64_t p = c->row_start[i];
        const int64_t length =
            copy_row(c->col + p, c->val + p, c->row_start[i + 1] - p, c->cols,
                     out->col + at, out->val + at, tmp_col, tmp_val);
        if (length < 0)
        {
            status = SP_INVALID;
            break;
        }
        if (c->offset)
        {
            if (length == 0 && zero_offset(c->offset[i])) continue;
            c->key[t] = (int32_t) i;
            c->offset_out[t] = c->offset[i];
        }
        at += length;
        out->row_start[++t] = at;
    }
    c->kept[part] = t - c->first[part];
    c->entries[part] = at - c->row_start[begin];
    c->status[part] = status;
    free(tmp_col);
    free(tmp_val);
}

/* The parts' rows and entries moved down, in the order of the parts, to follow each
 * other: needed when a part dropped explicit zeros or rows. */
static void copy_close_up(Copy *c, const SpRanges *ranges)
{
    SpCsr *out = c->out;
    int64_t at = 0, t = 0; /* the entries and rows placed */
    for (int32_t k = 0; k < ranges->parts; ++k)
    {
        const int64_t from = c->row_start[ranges->bound[k]], first = c->first[k];
        const int64_t down = from - at;
        if (down > 0 || first > t)
        {
            memmove(out->col + at, out->col + from,
                    (size_t) c->entries[k] * sizeof(int32_t));
            memmove(out->val + at, out->val + from,
                    (size_t) c->entries[k] * sizeof(double));
            for (int64_t r = 0; r < c->kept[k]; ++r)
                out->row_start[t + r + 1] = out->row_start[first + r + 1] - down;
            if (c->offset)
            {
                memmove(c->key + t, c->key + first,
                        (size_t) c->kept[k] * sizeof(int32_t));
                memmove(c->offset_out + t, c->offset_out + first,
                        (size_t) c->kept[k] * sizeof(double));
            }
        }
        at += c->entries[k];
        t += c->kept[k];
    }
    out->rows = (int32_t) t;
    out->nnz = at;
}

/* The first failure in the order of the parts. */
static SpStatus copy_status(const Copy *c, int32_t parts)
{
    for (int32_t k = 0; k < parts; ++k)
        if (c->status[k] != SP_OK) return c->status[k];
    return SP_OK;
}

/* sp_csr_copy (offset NULL) and sp_csr_copy_keyed on a pool: the row starts and
 * offsets validated in parts, which count the rows they may keep; then each part
 * copies its rows from where its input entries start, its output rows from where
 * the rows the parts before it may keep end, and the parts close up in order. */
SpStatus sp_csr_copy_on(SpCsr *out, int32_t **key, double **offset_out, int32_t rows,
                        int32_t cols, const int64_t *row_start, const int32_t *col,
                        const double *val, const double *offset, SpPool *pool)
{
    memset(out, 0, sizeof(*out));
    const int64_t entries = row_start[rows];
    Copy *c = calloc(1, sizeof(Copy));
    if (!c) return SP_NO_MEMORY;
    *c = (Copy) {.out = out,
                 .cols = cols,
                 .row_start = row_start,
                 .col = col,
                 .val = val,
                 .offset = offset};
    const Starts starts = {row_start, entries < 0 ? 0 : entries};
    SpRanges ranges;
    sp_pool_ranges(pool, &ranges, rows, clamped_starts, &starts, 0);
    sp_pool_for(pool, &ranges, copy_measure, c);
    SpStatus status = copy_status(c, ranges.parts);
    const int64_t kept = sp_pool_offsets(c->first, ranges.parts);
    if (status == SP_OK)
    {
        status = allocate_csr(out, (int32_t) kept, cols, entries);
        if (offset)
        {
            *key = c->key = allocate(kept, sizeof(int32_t));
            *offset_out = c->offset_out = allocate(kept, sizeof(double));
            if (!c->key || !c->offset_out) status = SP_NO_MEMORY;
        }
    }
    if (status == SP_OK)
    {
        out->row_start[0] = 0;
        sp_pool_for(pool, &ranges, copy_rows, c);
        status = copy_status(c, ranges.parts);
    }
    if (status == SP_OK) copy_close_up(c, &ranges);
    free(c);
    if (status != SP_OK)
    {
        sp_csr_destroy(out);
        if (offset)
        {
            free(*key);
            free(*offset_out);
            *key = NULL;
            *offset_out = NULL;
        }
    }
    return status;
}

/* ---- The output on a pool ---- */

typedef struct
{
    const SpMatrix *A, *T;
    const int32_t *row_of, *key;
    int32_t count, rows;
    const int32_t *col_map;
    int32_t cols;
    bool upper;
    SpCsr *out;
    int64_t *ends;     /* [count]: the length of output row t, then where it ends */
    int32_t *unsorted; /* [count]: per part, its unsorted rows from its first on */
    /* per part: its entries, then where its first row starts (and sum[parts]
     * where the last ends); where its rows end once copied; its unsorted rows, the
     * longest and the work of sorting them */
    int64_t sum[SP_POOL_MOST_PARTS + 1], end[SP_POOL_MOST_PARTS];
    int64_t n_unsorted[SP_POOL_MOST_PARTS], longest[SP_POOL_MOST_PARTS],
        work[SP_POOL_MOST_PARTS];
} Emit;

/* The output row of t. */
static inline int32_t emit_row(const Emit *e, int64_t t)
{
    return e->key ? e->key[t] : (int32_t) t;
}

/* The lengths of a part's output rows: their rows' lengths, or, with `upper`,
 * their entries in columns from their output row on. */
static void emit_lengths(void *context, int64_t begin, int64_t end, int32_t part,
                         int32_t worker)
{
    (void) worker;
    Emit *e = context;
    int64_t sum = 0;
    for (int64_t t = begin; t < end; ++t)
    {
        const SpSpan span = e->A->span[e->row_of[t]];
        int64_t length = span.end - span.start;
        if (e->upper)
        {
            const int32_t least = emit_row(e, t);
            length = 0;
            for (int64_t p = span.start; p < span.end; ++p)
                length += e->col_map[e->A->col[p]] >= least;
        }
        e->ends[t] = length;
        sum += length;
    }
    e->sum[part] = sum;
}

static void emit_ends(void *context, int64_t begin, int64_t end, int32_t part,
                      int32_t worker)
{
    (void) worker;
    Emit *e = context;
    int64_t at = e->sum[part];
    for (int64_t t = begin; t < end; ++t) e->ends[t] = at += e->ends[t];
}

/* Where output row t starts, by the lengths: the weight of the rows before it. */
static int64_t emit_weight(const void *data, int64_t t)
{
    const Emit *e = data;
    return (t > 0 ? e->ends[t - 1] : 0) + t;
}

/* A part's rows copied from where its first starts, each after the one before,
 * and its rows out of column order listed. A row that loses an entry to a column
 * dropped (col_map -1) ends before its length: the part then ends early, and the
 * parts close up after. */
static void emit_copy(void *context, int64_t begin, int64_t end, int32_t part,
                      int32_t worker)
{
    (void) worker;
    Emit *e = context;
    int64_t at = e->sum[part], longest = 0, work = 0, n_unsorted = 0;
    for (int64_t t = begin; t < end; ++t)
    {
        const int64_t first = at;
        bool sorted;
        at = row_to_csr(e->A, e->row_of[t], e->col_map,
                        e->upper ? emit_row(e, t) : 0, e->out, at, &sorted);
        e->ends[t] = at;
        if (sorted) continue;
        e->unsorted[begin + n_unsorted++] = (int32_t) t;
        longest = at - first > longest ? at - first : longest;
        work += sort_work(at - first);
    }
    e->end[part] = at;
    e->n_unsorted[part] = n_unsorted;
    e->longest[part] = longest;
    e->work[part] = work;
}

/* The entries of the parts moved down to follow each other, in the order of the
 * parts, when a row lost entries. */
static void emit_close_up(Emit *e, const SpRanges *ranges)
{
    int64_t at = 0;
    for (int32_t k = 0; k < ranges->parts; ++k)
    {
        const int64_t from = e->sum[k], kept = e->end[k] - from, down = from - at;
        if (down > 0)
        {
            memmove(e->out->col + at, e->out->col + from,
                    (size_t) kept * sizeof(int32_t));
            memmove(e->out->val + at, e->out->val + from,
                    (size_t) kept * sizeof(double));
            for (int64_t t = ranges->bound[k]; t < ranges->bound[k + 1]; ++t)
                e->ends[t] -= down;
        }
        at += kept;
    }
}

/* Keyed output: the starts of the output rows in [begin, end), the rows without a
 * row of A empty. */
static void emit_spread(void *context, int64_t begin, int64_t end, int32_t part,
                        int32_t worker)
{
    (void) part;
    (void) worker;
    const Emit *e = context;
    int64_t lo = 0, hi = e->count; /* the first t whose row is begin or after */
    while (lo < hi)
    {
        const int64_t mid = lo + (hi - lo) / 2;
        if (e->key[mid] < begin)
            lo = mid + 1;
        else
            hi = mid;
    }
    int64_t t = lo, at = t > 0 ? e->ends[t - 1] : 0;
    for (int64_t r = begin; r < end; ++r)
    {
        if (t < e->count && e->key[t] == r) at = e->ends[t++];
        e->out->row_start[r + 1] = at;
    }
}

/* ---- Sorting and sweeping on a pool ---- */

typedef struct
{
    const Emit *e;
    int32_t n_unsorted;
    int64_t longest;
    int64_t *length; /* [n_unsorted + 1]: the entries of the unsorted rows before */
    SpStatus status[SP_POOL_MOST_PARTS];
} Sort;

static void sort_part(void *context, int64_t begin, int64_t end, int32_t part,
                      int32_t worker)
{
    (void) worker;
    Sort *s = context;
    const Emit *e = s->e;
    int32_t *tmp_col = allocate(s->longest, sizeof(int32_t));
    double *tmp_val = allocate(s->longest, sizeof(double));
    s->status[part] = tmp_col && tmp_val ? SP_OK : SP_NO_MEMORY;
    for (int64_t u = begin; s->status[part] == SP_OK && u < end; ++u)
    {
        const int32_t r = emit_row(e, e->unsorted[u]);
        const int64_t first = e->out->row_start[r];
        sort_entries(e->out->col + first, e->out->val + first,
                     e->out->row_start[r + 1] - first, tmp_col, tmp_val);
    }
    free(tmp_col);
    free(tmp_val);
}

/* sort_rows on a pool: the rows sorted in parts of about equal entries. */
static SpStatus sort_on(const Emit *e, int32_t n_unsorted, int64_t longest,
                        SpPool *pool)
{
    Sort *s = calloc(1, sizeof(Sort));
    if (!s) return SP_NO_MEMORY;
    s->e = e;
    s->n_unsorted = n_unsorted;
    s->longest = longest;
    s->length = allocate((int64_t) n_unsorted + 1, sizeof(int64_t));
    SpStatus status = s->length ? SP_OK : SP_NO_MEMORY;
    if (status == SP_OK)
    {
        s->length[0] = 0;
        for (int32_t u = 0; u < n_unsorted; ++u)
        {
            const int32_t r = emit_row(e, e->unsorted[u]);
            s->length[u + 1] =
                s->length[u] + e->out->row_start[r + 1] - e->out->row_start[r];
        }
        SpRanges ranges;
        sp_pool_ranges(pool, &ranges, n_unsorted, sp_pool_starts, s->length, 0);
        sp_pool_for(pool, &ranges, sort_part, s);
        for (int32_t k = 0; k < ranges.parts && status == SP_OK; ++k)
            status = s->status[k];
    }
    free(s->length);
    free(s);
    return status;
}

typedef struct
{
    const Emit *e;
    int32_t n_unsorted;
    int32_t *slot;   /* [A->rows]: of each row of A, or -1 */
    int32_t *line;   /* [cols]: the line of T of each output column, or -1 */
    int32_t *least;  /* [n_unsorted]: the first column each slot keeps */
    int64_t *weight; /* [cols + 1]: the entries of the output columns before */
    int32_t parts;
    /* [parts * n_unsorted]: per part of the columns, its entries of each slot,
     * then where it writes the next */
    int64_t *next;
    int64_t sum[SP_POOL_MOST_PARTS];
} Sweep;

static void sweep_lines(void *context, int64_t begin, int64_t end, int32_t part,
                        int32_t worker)
{
    (void) part;
    (void) worker;
    const Sweep *s = context;
    for (int64_t j = begin; j < end; ++j)
        if (s->e->col_map[j] >= 0) s->line[s->e->col_map[j]] = (int32_t) j;
}

static void sweep_slots(void *context, int64_t begin, int64_t end, int32_t part,
                        int32_t worker)
{
    (void) part;
    (void) worker;
    const Sweep *s = context;
    const Emit *e = s->e;
    for (int64_t u = begin; u < end; ++u)
    {
        const int32_t t = e->unsorted[u];
        s->slot[e->row_of[t]] = (int32_t) u;
        s->least[u] = e->upper ? emit_row(e, t) : 0;
    }
}

/* The entries of a part of the output columns, then their prefix. */
static void sweep_weigh(void *context, int64_t begin, int64_t end, int32_t part,
                        int32_t worker)
{
    (void) worker;
    Sweep *s = context;
    int64_t sum = 0;
    for (int64_t c = begin; c < end; ++c)
    {
        const int32_t j = s->line[c];
        sum += j < 0 ? 0 : sp_matrix_len(s->e->T, j);
    }
    s->sum[part] = sum;
}

static void sweep_prefix(void *context, int64_t begin, int64_t end, int32_t part,
                         int32_t worker)
{
    (void) worker;
    Sweep *s = context;
    int64_t at = s->sum[part];
    for (int64_t c = begin; c < end; ++c)
    {
        const int32_t j = s->line[c];
        s->weight[c] = at;
        at += j < 0 ? 0 : sp_matrix_len(s->e->T, j);
    }
    if (end == s->e->cols) s->weight[end] = at;
}

/* Counts (write false) or writes the entries of a part's output columns into their
 * rows, in increasing column. */
static void sweep_part(Sweep *s, int64_t begin, int64_t end, int32_t part,
                       bool write)
{
    const Emit *e = s->e;
    const SpMatrix *T = e->T;
    int64_t *next = s->next + (int64_t) part * s->n_unsorted;
    if (!write) memset(next, 0, (size_t) s->n_unsorted * sizeof(int64_t));
    for (int64_t c = begin; c < end; ++c)
    {
        const int32_t j = s->line[c];
        if (j < 0) continue;
        for (int64_t q = T->span[j].start; q < T->span[j].end; ++q)
        {
            const int32_t u = s->slot[T->col[q]];
            if (u < 0 || c < s->least[u]) continue;
            if (!write)
            {
                ++next[u];
                continue;
            }
            e->out->col[next[u]] = (int32_t) c;
            e->out->val[next[u]++] = T->val[q];
        }
    }
}

static void sweep_count(void *context, int64_t begin, int64_t end, int32_t part,
                        int32_t worker)
{
    (void) worker;
    sweep_part(context, begin, end, part, false);
}

static void sweep_write(void *context, int64_t begin, int64_t end, int32_t part,
                        int32_t worker)
{
    (void) worker;
    sweep_part(context, begin, end, part, true);
}

/* Per slot, the parts' counts become where each part writes: after the parts of
 * the columns before it. */
static void sweep_scan(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) part;
    (void) worker;
    const Sweep *s = context;
    const Emit *e = s->e;
    for (int64_t u = begin; u < end; ++u)
    {
        int64_t at = e->out->row_start[emit_row(e, e->unsorted[u])];
        for (int32_t k = 0; k < s->parts; ++k)
        {
            int64_t *next = &s->next[k * (int64_t) s->n_unsorted + u];
            const int64_t here = *next;
            *next = at;
            at += here;
        }
    }
}

/* sweep_rows on a pool: the output columns cut into parts of about equal entries,
 * each of which counts what it writes to each unsorted row; the counts, put
 * together in the order of the parts, tell each part where it writes, so that each
 * row meets its entries in increasing column, as in one sweep. */
static SpStatus sweep_on(const Emit *e, int32_t n_unsorted, SpPool *pool)
{
    Sweep *s = calloc(1, sizeof(Sweep));
    if (!s) return SP_NO_MEMORY;
    *s = (Sweep) {.e = e, .n_unsorted = n_unsorted};
    s->slot = allocate(e->A->rows, sizeof(int32_t));
    s->line = allocate(e->cols, sizeof(int32_t));
    s->least = allocate(n_unsorted, sizeof(int32_t));
    s->weight = allocate((int64_t) e->cols + 1, sizeof(int64_t));
    SpStatus status =
        s->slot && s->line && s->least && s->weight ? SP_OK : SP_NO_MEMORY;
    SpRanges lines, cols, slots, parts;
    if (status == SP_OK)
    {
        sp_pool_fill(pool, s->slot, -1, e->A->rows);
        sp_pool_fill(pool, s->line, -1, e->cols);
        sp_pool_ranges(pool, &lines, e->T->rows, NULL, NULL, 0);
        sp_pool_for(pool, &lines, sweep_lines, s);
        sp_pool_ranges(pool, &slots, n_unsorted, NULL, NULL, 0);
        sp_pool_for(pool, &slots, sweep_slots, s);
        sp_pool_ranges(pool, &cols, e->cols, NULL, NULL, 0);
        sp_pool_for(pool, &cols, sweep_weigh, s);
        sp_pool_offsets(s->sum, cols.parts);
        sp_pool_for(pool, &cols, sweep_prefix, s);
        sp_pool_ranges(pool, &parts, e->cols, sp_pool_starts, s->weight,
                       count_parts(pool, e->T->nnz + e->cols, n_unsorted));
        s->parts = parts.parts;
        s->next = allocate((int64_t) parts.parts * n_unsorted, sizeof(int64_t));
        if (!s->next) status = SP_NO_MEMORY;
    }
    if (status == SP_OK)
    {
        sp_pool_for(pool, &parts, sweep_count, s);
        sp_pool_for(pool, &slots, sweep_scan, s);
        sp_pool_for(pool, &parts, sweep_write, s);
    }
    free(s->slot);
    free(s->line);
    free(s->least);
    free(s->weight);
    free(s->next);
    free(s);
    return status;
}

/* rows_to_csr on a pool. The lengths of the output rows, in parts, give the row
 * starts; parts of the rows, cut by their entries, copy their rows from there and
 * list their unsorted rows, which, put together in the order of the parts, are the
 * rows the copy in order lists. Those are sorted in parts, or swept in parts, by
 * the same choice. */
SpStatus sp_matrix_rows_to_csr_on(const SpMatrix *A, const SpMatrix *T,
                                  const int32_t *row_of, const int32_t *key,
                                  int32_t count, int32_t rows,
                                  const int32_t *col_map, int32_t cols, bool upper,
                                  SpCsr *out, SpPool *pool)
{
    SpStatus status = allocate_csr(out, rows, cols, A->nnz);
    if (status != SP_OK) return status;
    Emit *e = calloc(1, sizeof(Emit));
    if (!e)
    {
        sp_csr_destroy(out);
        return SP_NO_MEMORY;
    }
    *e = (Emit) {.A = A,
                 .T = T,
                 .row_of = row_of,
                 .key = key,
                 .count = count,
                 .rows = rows,
                 .col_map = col_map,
                 .cols = cols,
                 .upper = upper,
                 .out = out};
    e->ends = key ? allocate(count, sizeof(int64_t)) : out->row_start + 1;
    e->unsorted = allocate(count, sizeof(int32_t));
    if (!e->ends || !e->unsorted) status = SP_NO_MEMORY;
    int64_t work = 0, longest = 0;
    int32_t n_unsorted = 0;
    if (status == SP_OK)
    {
        out->row_start[0] = 0;
        SpRanges ranges;
        sp_pool_ranges(pool, &ranges, count, NULL, NULL, 0);
        sp_pool_for(pool, &ranges, emit_lengths, e);
        sp_pool_offsets(e->sum, ranges.parts);
        sp_pool_for(pool, &ranges, emit_ends, e);
        sp_pool_ranges(pool, &ranges, count, emit_weight, e, 0);
        for (int32_t k = 0; k <= ranges.parts; ++k)
            e->sum[k] = ranges.bound[k] > 0 ? e->ends[ranges.bound[k] - 1] : 0;
        sp_pool_for(pool, &ranges, emit_copy, e);
        bool short_rows = false;
        for (int32_t k = 0; k < ranges.parts; ++k)
            short_rows = short_rows || e->end[k] != e->sum[k + 1];
        if (short_rows) emit_close_up(e, &ranges);
        out->nnz = count > 0 ? e->ends[count - 1] : 0;
        for (int32_t k = 0; k < ranges.parts; ++k)
        {
            memmove(e->unsorted + n_unsorted, e->unsorted + ranges.bound[k],
                    (size_t) e->n_unsorted[k] * sizeof(int32_t));
            n_unsorted += (int32_t) e->n_unsorted[k];
            work += e->work[k];
            longest = e->longest[k] > longest ? e->longest[k] : longest;
        }
        if (key)
        {
            sp_pool_ranges(pool, &ranges, rows, NULL, NULL, 0);
            sp_pool_for(pool, &ranges, emit_spread, e);
        }
    }
    const int64_t sweep = T->nnz + T->rows + A->rows + cols;
    if (status == SP_OK && n_unsorted > 0)
        status = work > sweep ? sweep_on(e, n_unsorted, pool)
                              : sort_on(e, n_unsorted, longest, pool);
    if (key) free(e->ends);
    free(e->unsorted);
    free(e);
    if (status != SP_OK) sp_csr_destroy(out);
    return status;
}
