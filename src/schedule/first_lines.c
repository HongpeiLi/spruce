/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "first_lines.h"
#include "rule.h"

#include <stdlib.h>

SpStatus sp_first_rows(SpFirstLines *lines, const SpWorkspace *ws)
{
    SpIntVec *rows = &lines->rows;
    int64_t kept = 0;
    for (int64_t k = 0; k < rows->count; ++k)
        if (sp_ws_row_live(ws, rows->data[k])) rows->data[kept++] = rows->data[k];
    rows->count = kept;
    for (int32_t i = lines->rows_seen; i < ws->m; ++i)
        if (sp_ws_row_live(ws, i) && sp_int_push(rows, i) != SP_OK)
            return SP_NO_MEMORY;
    lines->rows_seen = ws->m;
    return SP_OK;
}

/* The tag bits of an empty coordinate of a direct cone: in the cone, live, in no
 * term of Q, R or G. */
#define SP_EMPTY_COORDINATE_BITS                                                    \
    (SP_COL_IN_CONE | SP_COL_IN_Q | SP_COL_IN_R | SP_COL_IN_G | SP_COL_INACTIVE)

/* Every live column but the empty coordinates. With direct cones, the columns with
 * an entry in A are marked from the rows, a bit each, and the tags are read 64 at a
 * time: a stretch of empty coordinates costs its tags. */
static SpStatus make_cols(SpFirstLines *lines, SpWorkspace *ws)
{
    SpIntVec *cols = &lines->cols;
    const int64_t n = ws->n;
    uint64_t *in_a = NULL; /* per column: an entry in A */
    if (ws->cones.col_cone)
    {
        in_a = calloc((size_t) (n + 63) / 64 + 1, sizeof(uint64_t));
        if (!in_a) return SP_NO_MEMORY;
        for (int32_t i = 0; i < ws->m; ++i)
        {
            if (!sp_ws_row_live(ws, i)) continue;
            const int32_t *row = sp_matrix_cols(&ws->A, i);
            for (int64_t q = 0; q < sp_ws_row_len(ws, i); ++q)
                in_a[row[q] >> 6] |= (uint64_t) 1 << (row[q] & 63);
        }
    }
    SpStatus status = SP_OK;
    bool left_out = false;
    for (int64_t w = 0; w < n && status == SP_OK; w += 64)
    {
        const int64_t end = w + 64 < n ? w + 64 : n;
        if (in_a && in_a[w >> 6] == 0)
        {
            unsigned other = 0; /* a column that is not an empty coordinate */
            for (int64_t j = w; j < end; ++j)
                other |=
                    (ws->col_tag[j] & SP_EMPTY_COORDINATE_BITS) ^ SP_COL_IN_CONE;
            if (other == 0)
            {
                left_out = true;
                continue;
            }
        }
        for (int64_t j = w; j < end && status == SP_OK; ++j)
        {
            const SpColTag tag = ws->col_tag[j];
            if (!sp_col_active(tag)) continue;
            if (in_a && (tag & SP_EMPTY_COORDINATE_BITS) == SP_COL_IN_CONE &&
                !((in_a[j >> 6] >> (j & 63)) & 1))
            {
                left_out = true;
                continue;
            }
            status = sp_int_push(cols, (int32_t) j);
        }
    }
    free(in_a);
    lines->cols_made = true;
    if (status == SP_OK && left_out)
    {
        lines->releases =
            sp_changes_subscribe(&ws->changes, SP_CHANGE(SP_COL_RELEASED));
        lines->watching = lines->releases >= 0;
        if (!lines->watching) status = SP_NO_MEMORY;
    }
    return status;
}

/* Whether the increasing list `ids` holds `id`. */
static bool holds(const SpIntVec *ids, int32_t id)
{
    int64_t lo = 0, hi = ids->count;
    while (lo < hi)
    {
        const int64_t mid = lo + (hi - lo) / 2;
        if (ids->data[mid] < id)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < ids->count && ids->data[lo] == id;
}

SpStatus sp_first_cols(SpFirstLines *lines, SpWorkspace *ws)
{
    if (!lines->cols_made) return make_cols(lines, ws);
    SpIntVec *cols = &lines->cols, *joining = &lines->taken_cols;
    int64_t kept = 0;
    for (int64_t k = 0; k < cols->count; ++k)
        if (sp_ws_col_live(ws, cols->data[k])) cols->data[kept++] = cols->data[k];
    cols->count = kept;
    if (!lines->watching) return SP_OK;
    sp_changes_take(&ws->changes, lines->releases, &lines->taken_rows, joining);
    int64_t count = 0;
    for (int64_t k = 0; k < joining->count; ++k)
    {
        const int32_t j = joining->data[k];
        if (sp_ws_col_live(ws, j) && !holds(cols, j)) joining->data[count++] = j;
    }
    joining->count = count;
    if (count == 0) return SP_OK;
    if (sp_sort_ids(joining, ws->n) != SP_OK ||
        sp_int_reserve(cols, cols->count + joining->count) != SP_OK)
        return SP_NO_MEMORY;
    /* merged from the back */
    int64_t a = cols->count - 1, b = joining->count - 1;
    for (int64_t to = cols->count + joining->count - 1; b >= 0; --to)
        cols->data[to] = a >= 0 && cols->data[a] > joining->data[b]
                             ? cols->data[a--]
                             : joining->data[b--];
    cols->count += joining->count;
    return SP_OK;
}

void sp_first_lines_free(SpFirstLines *lines)
{
    sp_int_free(&lines->rows);
    sp_int_free(&lines->cols);
    sp_int_free(&lines->taken_rows);
    sp_int_free(&lines->taken_cols);
}
