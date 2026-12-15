/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "first_lines.h"
#include "rule.h"

#include <stdlib.h>

PfStatus pf_first_rows(PfFirstLines *lines, const PfWorkspace *ws)
{
    PfIntVec *rows = &lines->rows;
    int64_t kept = 0;
    for (int64_t k = 0; k < rows->count; ++k)
        if (pf_ws_row_live(ws, rows->data[k])) rows->data[kept++] = rows->data[k];
    rows->count = kept;
    for (int32_t i = lines->rows_seen; i < ws->m; ++i)
        if (pf_ws_row_live(ws, i) && pf_int_push(rows, i) != PF_OK)
            return PF_NO_MEMORY;
    lines->rows_seen = ws->m;
    return PF_OK;
}

/* The tag bits of an empty coordinate of a direct cone: in the cone, live, in no
 * term of Q, R or G. */
#define PF_EMPTY_COORDINATE_BITS                                                    \
    (PF_COL_IN_CONE | PF_COL_IN_Q | PF_COL_IN_R | PF_COL_IN_G | PF_COL_INACTIVE)

/* Every live column but the empty coordinates. With direct cones, the columns with
 * an entry in A are marked from the rows, a bit each, and the tags are read 64 at a
 * time: a stretch of empty coordinates costs its tags. */
static PfStatus make_cols(PfFirstLines *lines, PfWorkspace *ws)
{
    PfIntVec *cols = &lines->cols;
    const int64_t n = ws->n;
    uint64_t *in_a = NULL; /* per column: an entry in A */
    if (ws->cones.col_cone)
    {
        in_a = calloc((size_t) (n + 63) / 64 + 1, sizeof(uint64_t));
        if (!in_a) return PF_NO_MEMORY;
        for (int32_t i = 0; i < ws->m; ++i)
        {
            if (!pf_ws_row_live(ws, i)) continue;
            const int32_t *row = pf_matrix_cols(&ws->A, i);
            for (int64_t q = 0; q < pf_ws_row_len(ws, i); ++q)
                in_a[row[q] >> 6] |= (uint64_t) 1 << (row[q] & 63);
        }
    }
    PfStatus status = PF_OK;
    bool left_out = false;
    for (int64_t w = 0; w < n && status == PF_OK; w += 64)
    {
        const int64_t end = w + 64 < n ? w + 64 : n;
        if (in_a && in_a[w >> 6] == 0)
        {
            unsigned other = 0; /* a column that is not an empty coordinate */
            for (int64_t j = w; j < end; ++j)
                other |=
                    (ws->col_tag[j] & PF_EMPTY_COORDINATE_BITS) ^ PF_COL_IN_CONE;
            if (other == 0)
            {
                left_out = true;
                continue;
            }
        }
        for (int64_t j = w; j < end && status == PF_OK; ++j)
        {
            const PfColTag tag = ws->col_tag[j];
            if (!pf_col_active(tag)) continue;
            if (in_a && (tag & PF_EMPTY_COORDINATE_BITS) == PF_COL_IN_CONE &&
                !((in_a[j >> 6] >> (j & 63)) & 1))
            {
                left_out = true;
                continue;
            }
            status = pf_int_push(cols, (int32_t) j);
        }
    }
    free(in_a);
    lines->cols_made = true;
    if (status == PF_OK && left_out)
    {
        lines->releases =
            pf_changes_subscribe(&ws->changes, PF_CHANGE(PF_COL_RELEASED));
        lines->watching = lines->releases >= 0;
        if (!lines->watching) status = PF_NO_MEMORY;
    }
    return status;
}

/* Whether the increasing list `ids` holds `id`. */
static bool holds(const PfIntVec *ids, int32_t id)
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

PfStatus pf_first_cols(PfFirstLines *lines, PfWorkspace *ws)
{
    if (!lines->cols_made) return make_cols(lines, ws);
    PfIntVec *cols = &lines->cols, *joining = &lines->taken_cols;
    int64_t kept = 0;
    for (int64_t k = 0; k < cols->count; ++k)
        if (pf_ws_col_live(ws, cols->data[k])) cols->data[kept++] = cols->data[k];
    cols->count = kept;
    if (!lines->watching) return PF_OK;
    pf_changes_take(&ws->changes, lines->releases, &lines->taken_rows, joining);
    int64_t count = 0;
    for (int64_t k = 0; k < joining->count; ++k)
    {
        const int32_t j = joining->data[k];
        if (pf_ws_col_live(ws, j) && !holds(cols, j)) joining->data[count++] = j;
    }
    joining->count = count;
    if (count == 0) return PF_OK;
    if (pf_sort_ids(joining, ws->n) != PF_OK ||
        pf_int_reserve(cols, cols->count + joining->count) != PF_OK)
        return PF_NO_MEMORY;
    /* merged from the back */
    int64_t a = cols->count - 1, b = joining->count - 1;
    for (int64_t to = cols->count + joining->count - 1; b >= 0; --to)
        cols->data[to] = a >= 0 && cols->data[a] > joining->data[b]
                             ? cols->data[a--]
                             : joining->data[b--];
    cols->count += joining->count;
    return PF_OK;
}

void pf_first_lines_free(PfFirstLines *lines)
{
    pf_int_free(&lines->rows);
    pf_int_free(&lines->cols);
    pf_int_free(&lines->taken_rows);
    pf_int_free(&lines->taken_cols);
}
