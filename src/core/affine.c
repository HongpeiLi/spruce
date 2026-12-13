/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The maintenance of G (design §6.5, §7): substitution and fixing of its columns,
 * and the rows that leave it.
 *
 * A substitution x_j = e_0 + e'x combines its row into each row t of G that holds
 * x_j, G_t += g_tj e' and h_t += g_tj e_0, as a combination of rows of A combines
 * the row into the other rows of x_j: the same lookups (a position map over the
 * target, or the shorter of the target and each column, whichever costs less), the
 * same cancellation (pf_combine), and x_j leaves the target. Counting the change of
 * nnz(G) walks the same entries with the same arithmetic, so the count is exact.
 * The activities of the rows of G are those of g_r'x over the bounds, h apart; they
 * are updated per entry and recomputed as those of A are. */

#include "maintain.h"

#include <assert.h>
#include <string.h>

void pf_affine_col_changed(PfWorkspace *ws, int32_t j)
{
    if (pf_matrix_len(&ws->GT, j) > 0)
        ws->col_tag[j] |= PF_COL_IN_G;
    else
        ws->col_tag[j] &= (PfColTag) ~PF_COL_IN_G;
    pf_changes_emit(&ws->changes, PF_COL_LOCKS, j);
}

/* Entry (t, col) of G, at offset k of row t (-1: absent), becomes `value`; either
 * may be zero. G, G', the activity of row t (unreported) and the tag of the column
 * follow, and the column is reported. `map`, unless NULL, holds row t scattered and
 * follows it. Returns whether the entry changed. */
static bool set_entry(PfWorkspace *ws, int32_t t, int32_t col, int64_t k,
                      double value, int32_t *map)
{
    PfMatrix *G = &ws->G;
    const int64_t p = G->span[t].start + k;
    const double old = k >= 0 ? G->val[p] : 0.0;
    if (old == value) return false;
    if (value == 0.0)
    {
        if (map)
        {
            map[G->col[G->span[t].end - 1]] = (int32_t) k;
            map[col] = -1;
        }
        pf_matrix_remove(G, &ws->GT, t, p);
    }
    else if (k >= 0)
        pf_matrix_update(G, &ws->GT, p, value);
    else if (pf_matrix_insert(G, &ws->GT, t, col, value) != PF_OK)
    {
        ws->failed = PF_NO_MEMORY;
        return false;
    }
    else if (map)
        map[col] = (int32_t) (pf_matrix_len(G, t) - 1);
    const double lo = ws->col_lo[col], hi = ws->col_hi[col];
    const PfColTag tag = ws->col_tag[col];
    if (old != 0.0)
        pf_activity_add(&ws->g_act[t], pf_contribution(old, lo, hi, tag), -1);
    if (value != 0.0)
        pf_activity_add(&ws->g_act[t], pf_contribution(value, lo, hi, tag), +1);
    pf_cone_entry_add(ws, true, t, col, tag, (value != 0.0) - (old != 0.0));
    pf_affine_col_changed(ws, col);
    return true;
}

/* Whether a position map finds the entries of row t of G more cheaply than the
 * shorter of the row and each column of e (pf_ws_combine_rows' choice). */
static bool by_map(const PfWorkspace *ws, int32_t t, const PfSubstitution *u)
{
    const int64_t lt = pf_matrix_len(&ws->G, t), budget = 2 * lt;
    int64_t scans = 0;
    for (int64_t s = 0; s < u->ne && scans <= budget; ++s)
    {
        const int64_t lc = pf_matrix_len(&ws->GT, u->col_e[s]);
        scans += lc < lt ? lc : lt;
    }
    return scans > budget;
}

/* The offset of column col in row t of G, -1 when absent: through `map`, row t
 * scattered, or through the shorter of the row and the column. */
static int64_t offset_of(const PfWorkspace *ws, const int32_t *map, int32_t t,
                         int32_t col)
{
    if (map) return map[col];
    const int64_t p = pf_matrix_find(&ws->G, &ws->GT, t, col);
    return p < 0 ? -1 : p - ws->G.span[t].start;
}

static double entry_at(const PfWorkspace *ws, int32_t t, int64_t k)
{
    return k >= 0 ? ws->G.val[ws->G.span[t].start + k] : 0.0;
}

/* Row t of G += scale * e's row, x_j leaving it. */
static void combine(PfWorkspace *ws, const PfSubstitution *u, int32_t t,
                    double scale)
{
    int32_t *map = by_map(ws, t, u) ? ws->scatter : NULL;
    if (map) pf_matrix_scatter(&ws->G, t, map);
    int64_t updates = 0;
    for (int64_t s = 0; s < u->ne && !ws->failed; ++s)
    {
        const int32_t col = u->col_e[s];
        if (col == u->j) continue;
        const int64_t k = offset_of(ws, map, t, col);
        const double value = pf_combine(entry_at(ws, t, k), scale, u->a[s], &ws->nm);
        updates += set_entry(ws, t, col, k, value, map);
    }
    updates += set_entry(ws, t, u->j, offset_of(ws, map, t, u->j), 0.0, map);
    if (map) pf_matrix_gather(&ws->G, t, map);
    pf_affine_coefs_changed(ws, t);
    pf_affine_activity_changed(ws, t, updates);
}

void pf_ws_update_affine(PfWorkspace *ws, const PfSubstitution *u)
{
    if (ws->G.rows == 0) return;
    const double e0 = u->rhs / u->pivot;
    for (int64_t p = 0; p < u->ng && !ws->failed; ++p)
    {
        const int32_t t = u->row_g[p];
        combine(ws, u, t, -u->g[p] / u->pivot);
        if (e0 != 0.0) ws->h[t] = pf_combine(ws->h[t], u->g[p], e0, &ws->nm);
    }
}

/* The change of the length of row t of G that combine() would make; with `tiny` >
 * 0, false when it would write an entry below `tiny` times the largest entry of the
 * row, those it writes included. */
static bool count_row(PfWorkspace *ws, const PfSubstitution *u, int32_t t,
                      double scale, double tiny, int64_t *fill)
{
    int32_t *map = by_map(ws, t, u) ? ws->scatter : NULL;
    if (map) pf_matrix_scatter(&ws->G, t, map);
    double smallest = PF_INF, largest = 0.0;
    for (int64_t s = 0; s < u->ne; ++s)
    {
        const int32_t col = u->col_e[s];
        if (col == u->j) continue;
        const double old = entry_at(ws, t, offset_of(ws, map, t, col));
        const double value = pf_combine(old, scale, u->a[s], &ws->nm);
        *fill += (value != 0.0) - (old != 0.0);
        if (value != 0.0 && value != old)
        {
            smallest = pf_min(smallest, fabs(value));
            largest = pf_max(largest, fabs(value));
        }
    }
    *fill -= entry_at(ws, t, offset_of(ws, map, t, u->j)) != 0.0;
    if (map) pf_matrix_gather(&ws->G, t, map);
    if (!(tiny > 0.0)) return true;
    const double *vals = pf_matrix_vals(&ws->G, t);
    for (int64_t k = 0; k < pf_matrix_len(&ws->G, t); ++k)
        largest = pf_max(largest, fabs(vals[k]));
    return !(smallest < tiny * largest);
}

int64_t pf_ws_affine_fill(PfWorkspace *ws, const PfSubstitution *u, double tiny)
{
    if (ws->G.rows == 0) return 0;
    int64_t fill = 0;
    for (int64_t p = 0; p < u->ng; ++p)
        if (!count_row(ws, u, u->row_g[p], -u->g[p] / u->pivot, tiny, &fill))
            return INT64_MAX;
    return fill;
}

void pf_ws_fold_affine(PfWorkspace *ws, int32_t j, double value)
{
    if (ws->GT.rows == 0 || value == 0.0) return;
    const int32_t *rows = pf_matrix_cols(&ws->GT, j);
    const double *g = pf_matrix_vals(&ws->GT, j);
    for (int64_t p = 0; p < pf_matrix_len(&ws->GT, j); ++p)
        ws->h[rows[p]] = pf_combine(ws->h[rows[p]], value, g[p], &ws->nm);
}

/* ---- Rows that leave G -------------------------------------------------- */

/* Row r leaves G, its entries leaving their columns, and its cone, whose slot it
 * leaves empty; it keeps its index, inactive and tagged `why`. */
static void leave(PfWorkspace *ws, int32_t r, PfAffineTag why)
{
    const PfSpan span = ws->G.span[r];
    for (int64_t p = span.start; p < span.end; ++p)
    {
        const int32_t j = ws->G.col[p];
        pf_matrix_remove_twin(&ws->G, &ws->GT, p);
        pf_affine_col_changed(ws, j);
    }
    pf_matrix_clear_row(&ws->G, r);
    ws->g_tag[r] |= (PfAffineTag) (PF_AFF_INACTIVE | why);
    memset(&ws->g_act[r], 0, sizeof(PfActivity));
    if (ws->g_cone_entries) ws->g_cone_entries[r] = (PfConeEntries){0, 0};
    --ws->live_g_rows;
    PfCones *cones = &ws->cones;
    const int32_t k = pf_cone_of_row(cones, r);
    if (k >= 0)
    {
        cones->slot[cones->cone[k].first + cones->row_slot[r]] = -1;
        cones->row_cone[r] = cones->row_slot[r] = -1;
    }
    pf_changes_emit(&ws->changes, PF_AFFINE_REMOVED, r);
}

int32_t pf_ws_move_affine(PfWorkspace *ws, int32_t r, PfAffineMove kind)
{
    /* -h_r, without the sign of a zero */
    const double side = ws->h[r] == 0.0 ? 0.0 : -ws->h[r];
    const double lo = kind == PF_AFFINE_AT_MOST ? -PF_INF : side;
    const double hi = kind == PF_AFFINE_AT_LEAST ? PF_INF : side;
    /* G's storage stays put while A grows. */
    const int32_t i =
        pf_ws_add_row(ws, lo, hi, pf_matrix_len(&ws->G, r),
                      pf_matrix_cols(&ws->G, r), pf_matrix_vals(&ws->G, r));
    if (i < 0) return -1;
    leave(ws, r, PF_AFF_MOVED);
    return i;
}

void pf_ws_remove_affine(PfWorkspace *ws, int32_t r)
{
    assert(pf_matrix_len(&ws->G, r) == 0);
    leave(ws, r, 0);
}
