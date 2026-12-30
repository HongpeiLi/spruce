/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The maintenance of A when lines join (sp_ws_fold): columns that take one value and
 * rows that say the same leave one of each class.
 *
 * A fold may take all but a thousandth of the entries with it, and taking them out
 * one by one, each from two lines, would then be most of its cost. A and A' are
 * instead laid out anew from the rows that stay, whose entries alone are read. The
 * passes run on the workspace's pool, each part of the rows and of the columns
 * writing what is its own; the changes are reported in order after them. */

#include "maintain.h"

#include <stdlib.h>
#include <string.h>

/* What a worker folds rows with: per column 1 + its place in the row being folded,
 * 0 elsewhere, and the sums of the row's entries by place. */
typedef struct
{
    int32_t *place;
    SpAcc *sum;
} Scratch;

typedef struct
{
    SpWorkspace *ws;
    const int32_t *col_to, *row_to;
    /* The rows that stay, unsorted. Part k writes its rows one after the other from
     * begin[k] on, the entries of the rows before it, and leaves count[k]. */
    SpCsr A;
    int64_t begin[SP_POOL_MOST_PARTS], count[SP_POOL_MOST_PARTS];
    int32_t longest;  /* of the rows that stay */
    uint8_t *altered; /* per row: a column of it joined another */
    uint8_t *joined;  /* per column: another joined it */
    SpSpan *before;   /* the lines of A' as they were */
    Scratch *scratch; /* [workers] */
    int32_t workers;
    bool failed[SP_POOL_MOST_PARTS];
} Folded;

static void folded_free(Folded *f)
{
    sp_csr_destroy(&f->A);
    free(f->altered);
    free(f->joined);
    free(f->before);
    for (int32_t w = 0; f->scratch && w < f->workers; ++w)
    {
        free(f->scratch[w].place);
        free(f->scratch[w].sum);
    }
    free(f->scratch);
}

static bool stays(const Folded *f, int32_t i)
{
    return sp_ws_row_live(f->ws, i) && f->row_to[i] == i;
}

/* Room for the rows that stay, whose starts are, until they are written, the entries
 * they hold now. */
static bool folded_init(Folded *f)
{
    const SpWorkspace *ws = f->ws;
    int64_t *start = malloc(((size_t) ws->m + 1) * sizeof(int64_t));
    f->A = (SpCsr) {ws->m, ws->n, 0, start, NULL, NULL};
    if (!start) return false;
    start[0] = 0;
    for (int32_t i = 0; i < ws->m; ++i)
    {
        const int64_t length = stays(f, i) ? sp_ws_row_len(ws, i) : 0;
        start[i + 1] = start[i] + length;
        f->longest = length > f->longest ? (int32_t) length : f->longest;
    }
    const size_t room = (size_t) (start[ws->m] > 0 ? start[ws->m] : 1);
    f->A.col = malloc(room * sizeof(int32_t));
    f->A.val = malloc(room * sizeof(double));
    f->altered = calloc((size_t) ws->m + 1, 1);
    f->joined = calloc((size_t) ws->n + 1, 1);
    f->workers = sp_pool_workers(ws->pool);
    f->scratch = calloc((size_t) f->workers, sizeof(Scratch));
    return f->A.col && f->A.val && f->altered && f->joined && f->scratch;
}

/* The scratch of a worker, made when it first folds a row. */
static Scratch *scratch_of(Folded *f, int32_t worker)
{
    Scratch *s = &f->scratch[worker];
    if (!s->place) s->place = calloc((size_t) f->ws->n + 1, sizeof(int32_t));
    if (!s->sum) s->sum = malloc(((size_t) f->longest + 1) * sizeof(SpAcc));
    return s->place && s->sum ? s : NULL;
}

/* Writes row i from entry `at` on: the sum of its entries in the columns that join
 * column j as its entry in j, in the order it first meets them, left out when it
 * cancels. Returns their number. */
static int32_t fold_row(const Folded *f, Scratch *s, int32_t i, int64_t at)
{
    const SpWorkspace *ws = f->ws;
    const int32_t *cols = sp_matrix_cols(&ws->A, i);
    const double *vals = sp_matrix_vals(&ws->A, i);
    const int64_t length = sp_ws_row_len(ws, i);
    int32_t *col = f->A.col + at;
    double *val = f->A.val + at;
    int32_t count = 0, kept = 0;
    for (int64_t k = 0; k < length; ++k)
    {
        const int32_t j = f->col_to[cols[k]];
        if (!s->place[j])
        {
            col[count] = j;
            s->sum[count] = sp_acc(0.0);
            s->place[j] = ++count;
        }
        sp_acc_add(&s->sum[s->place[j] - 1], vals[k]);
    }
    for (int32_t p = 0; p < count; ++p)
    {
        const double value = sp_acc_value(&s->sum[p], &ws->nm);
        s->place[col[p]] = 0;
        if (value == 0.0) continue;
        col[kept] = col[p];
        val[kept++] = value;
    }
    return kept;
}

static void fold_part(void *context, int64_t begin, int64_t end, int32_t part,
                      int32_t worker)
{
    Folded *f = context;
    const SpWorkspace *ws = f->ws;
    f->begin[part] = f->A.row_start[begin];
    int64_t at = f->begin[part];
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t i = (int32_t) k;
        const int64_t length = stays(f, i) ? sp_ws_row_len(ws, i) : 0;
        const int32_t *cols = sp_matrix_cols(&ws->A, i);
        bool altered = false;
        for (int64_t p = 0; p < length; ++p)
            altered |= f->col_to[cols[p]] != cols[p];
        f->A.row_start[k] = at;
        f->altered[i] = altered;
        if (altered)
        {
            Scratch *s = scratch_of(f, worker);
            f->failed[part] |= !s;
            at += s ? fold_row(f, s, i, at) : 0;
            continue;
        }
        memcpy(f->A.col + at, cols, (size_t) length * sizeof(int32_t));
        memcpy(f->A.val + at, sp_matrix_vals(&ws->A, i),
               (size_t) length * sizeof(double));
        at += length;
    }
    f->count[part] = at - f->begin[part];
}

/* The weight of the rows before i, from where they start in `row_start`. */
static int64_t rows_weight(const void *data, int64_t i)
{
    return ((const int64_t *) data)[i] + 4 * i;
}

/* The rows that stay, folded in parts, and the parts' entries moved down to follow
 * one another. */
static bool fold_rows(Folded *f)
{
    SpCsr *A = &f->A;
    SpRanges ranges;
    sp_pool_ranges(f->ws->pool, &ranges, A->rows, rows_weight, A->row_start, 0);
    sp_pool_for(f->ws->pool, &ranges, fold_part, f);
    bool ok = true;
    for (int32_t p = 0; p < ranges.parts; ++p)
    {
        const int64_t down = f->begin[p] - A->nnz;
        ok = ok && !f->failed[p];
        if (ranges.bound[p] == ranges.bound[p + 1]) continue;
        memmove(A->col + A->nnz, A->col + f->begin[p],
                (size_t) f->count[p] * sizeof(int32_t));
        memmove(A->val + A->nnz, A->val + f->begin[p],
                (size_t) f->count[p] * sizeof(double));
        for (int64_t i = ranges.bound[p]; i < ranges.bound[p + 1]; ++i)
            A->row_start[i] -= down;
        A->nnz += f->count[p];
    }
    A->row_start[A->rows] = A->nnz;
    return ok;
}

/* A and A' from the rows that stay; the lines of A' as they were stay in `before`,
 * which tells the columns' lengths. */
static SpStatus rebuild(Folded *f)
{
    SpWorkspace *ws = f->ws;
    SpCsr sorted;
    SpStatus status = sp_csr_copy(&sorted, f->A.rows, f->A.cols, f->A.row_start,
                                  f->A.col, f->A.val, ws->pool);
    if (status != SP_OK) return status;
    f->before = ws->AT.span;
    ws->AT.span = NULL;
    sp_matrix_destroy(&ws->A);
    sp_matrix_destroy(&ws->AT);
    status = sp_matrix_build(&ws->A, &ws->AT, &sorted, ws->pool);
    sp_csr_destroy(&sorted);
    return status;
}

/* The activities and cone entries of the rows that changed. */
static void activity_part(void *context, int64_t begin, int64_t end, int32_t part,
                          int32_t worker)
{
    (void) part;
    (void) worker;
    const Folded *f = context;
    SpWorkspace *ws = f->ws;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t i = (int32_t) k;
        if (!f->altered[i]) continue;
        ws->act[i] = sp_activity_exact(ws, i);
        if (ws->cone_entries)
            ws->cone_entries[i] = sp_cone_entries_exact(ws, false, i);
    }
}

/* The rows that joined another leave; those that changed are looked at again. */
static void refresh_rows(Folded *f)
{
    SpWorkspace *ws = f->ws;
    SpRanges ranges;
    sp_pool_ranges(ws->pool, &ranges, ws->m, rows_weight, f->A.row_start, 0);
    sp_pool_for(ws->pool, &ranges, activity_part, f);
    for (int32_t i = 0; i < ws->m; ++i)
    {
        if (!sp_ws_row_live(ws, i)) continue;
        if (f->row_to[i] != i)
        {
            ws->row_tag[i] |= SP_ROW_INACTIVE;
            memset(&ws->act[i], 0, sizeof(SpActivity));
            if (ws->cone_entries) ws->cone_entries[i] = (SpConeEntries) {0, 0};
            --ws->live_rows;
            sp_changes_emit(&ws->changes, SP_ROW_REMOVED, i);
        }
        else if (f->altered[i])
        {
            sp_row_rewritten(ws, i);
            sp_coefs_changed(ws, i);
            sp_changes_emit(&ws->changes, SP_ROW_SIZE, i);
            sp_changes_emit(&ws->changes, SP_ROW_ACTIVITY, i);
        }
    }
}

/* Whether the entries of column j changed: it joined another or another joined it,
 * or it lost a row. */
static bool column_changed(const Folded *f, int32_t j)
{
    return f->joined[j] || f->col_to[j] != j ||
           f->before[j].end - f->before[j].start != sp_matrix_len(&f->ws->AT, j);
}

static void lock_part(void *context, int64_t begin, int64_t end, int32_t part,
                      int32_t worker)
{
    (void) part;
    (void) worker;
    const Folded *f = context;
    SpWorkspace *ws = f->ws;
    for (int64_t k = begin; k < end; ++k)
    {
        const int32_t j = (int32_t) k;
        if (!column_changed(f, j)) continue;
        const int32_t *rows = sp_matrix_cols(&ws->AT, j);
        const double *vals = sp_matrix_vals(&ws->AT, j);
        SpLocks locks = {0, 0};
        for (int64_t p = 0; p < sp_matrix_len(&ws->AT, j); ++p)
            sp_lock_update(&locks, vals[p], ws->row_tag[rows[p]], +1);
        ws->locks[j] = locks;
    }
}

/* The locks of the columns whose entries changed, reported. */
static void refresh_cols(Folded *f)
{
    SpWorkspace *ws = f->ws;
    SpRanges ranges;
    sp_pool_ranges(ws->pool, &ranges, ws->n, NULL, NULL, 0);
    sp_pool_for(ws->pool, &ranges, lock_part, f);
    for (int32_t j = 0; j < ws->n; ++j)
        if (column_changed(f, j))
        {
            sp_changes_emit(&ws->changes, SP_COL_SIZE, j);
            sp_changes_emit(&ws->changes, SP_COL_LOCKS, j);
        }
}

void sp_ws_fold(SpWorkspace *ws, const int32_t *col_to, const int32_t *row_to)
{
    Folded *f = calloc(1, sizeof(Folded));
    if (!f)
    {
        ws->failed = SP_NO_MEMORY;
        return;
    }
    f->ws = ws;
    f->col_to = col_to;
    f->row_to = row_to;
    const bool folded = folded_init(f) && fold_rows(f);
    const SpStatus status = folded ? rebuild(f) : SP_NO_MEMORY;
    if (status == SP_OK)
    {
        for (int32_t j = 0; j < ws->n; ++j)
            if (col_to[j] != j) f->joined[col_to[j]] = 1;
        refresh_rows(f);
        refresh_cols(f);
    }
    else
        ws->failed = status;
    folded_free(f);
    free(f);
}
