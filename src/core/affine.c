/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The maintenance of G: substitution and fixing of its columns, and the rows that
 * leave it.
 *
 * A substitution x_j = e_0 + e'x combines its row into each row t of G that holds
 * x_j, G_t += g_tj e' and h_t += g_tj e_0, as a combination of rows of A combines
 * the row into the other rows of x_j: planned, then written (sp_combination_plan,
 * matrix.h), with the same lookups (a position map over the target, or the shorter
 * of the target and each column, whichever costs less) and the same cancellation
 * (sp_combine); x_j leaves the target after the entries of e. The change of nnz(G)
 * is counted from the plan, which the write then makes, so the count is exact.
 * The activities of the rows of G are those of g_r'x over the bounds, h apart; they
 * are updated per entry and recomputed as those of A are. */

#include "maintain.h"

#include <assert.h>
#include <string.h>

void sp_affine_col_changed(SpWorkspace *ws, int32_t j)
{
    if (sp_matrix_len(&ws->GT, j) > 0)
        ws->col_tag[j] |= SP_COL_IN_G;
    else
        ws->col_tag[j] &= (SpColTag) ~SP_COL_IN_G;
    sp_changes_emit(&ws->changes, SP_COL_LOCKS, j);
}

/* Entry (t, col) of G changed from `old` to `value`, either of which may be zero:
 * the activity of row t (unreported), the cone entries and the tag of the column
 * follow, and the column is reported. */
static void entry_changed(SpWorkspace *ws, int32_t t, int32_t col, double old,
                          double value)
{
    const double lo = ws->col_lo[col], hi = ws->col_hi[col];
    const SpColTag tag = ws->col_tag[col];
    if (old != 0.0)
        sp_activity_add(&ws->g_act[t], sp_contribution(old, lo, hi, tag), -1);
    if (value != 0.0)
    {
        sp_activity_add(&ws->g_act[t], sp_contribution(value, lo, hi, tag), +1);
        sp_activity_raise(&ws->g_act[t], value);
    }
    sp_cone_entry_add(ws, true, t, col, tag, (value != 0.0) - (old != 0.0));
    sp_affine_col_changed(ws, col);
}

/* Plans the combination of each row t of G that holds x_j with e's row, x_j leaving
 * it after the entries of e (ws->affine_plan): the change of nnz(G), or INT64_MAX
 * when `tiny` > 0 and a row would receive an entry below `tiny` times the largest
 * of the row, those it receives included, or when memory runs out. */
static int64_t plan_rows(SpWorkspace *ws, const SpSubstitution *u, double tiny)
{
    SpCombinationPlan *plan = &ws->affine_plan;
    const SpSource source = {u->col_e, u->a, u->ne, u->j, u->j};
    sp_combination_begin(plan, &source, ws->scatter);
    int64_t fill = 0;
    for (int64_t p = 0; p < u->ng && fill != INT64_MAX; ++p)
    {
        SpWritten written = {SP_INF, 0.0, false};
        int64_t change;
        if (sp_combination_plan(plan, &ws->G, &ws->GT, u->row_g[p],
                                -u->g[p] / u->pivot, -1, &ws->nm,
                                tiny > 0.0 ? &written : NULL, &change) != SP_OK)
        {
            ws->failed = SP_NO_MEMORY;
            fill = INT64_MAX;
        }
        else if (tiny > 0.0 &&
                 !sp_large_enough(&ws->G, u->row_g[p], &ws->g_act[u->row_g[p]],
                                  &written, tiny))
            fill = INT64_MAX;
        else
            fill += change;
    }
    sp_combination_end(plan);
    return fill;
}

void sp_ws_update_affine(SpWorkspace *ws, const SpSubstitution *u, bool planned)
{
    if (ws->G.rows == 0) return;
    if (!planned && plan_rows(ws, u, 0.0) == INT64_MAX) return;
    SpCombinationPlan *plan = &ws->affine_plan;
    if (sp_combination_reserve(&ws->GT, plan) != SP_OK)
    {
        ws->failed = SP_NO_MEMORY;
        return;
    }
    const double e0 = u->rhs / u->pivot;
    for (int64_t p = 0; p < u->ng && !ws->failed; ++p)
    {
        const SpPlannedRow row = plan->rows[p];
        const int32_t t = row.row;
        assert(t == u->row_g[p]);
        if (sp_combination_write(&ws->G, &ws->GT, plan, p, ws->scatter) != SP_OK)
        {
            ws->failed = SP_NO_MEMORY;
            return;
        }
        const SpEdit *edit = plan->edits + row.first;
        for (int64_t e = 0; e < row.count; ++e)
            entry_changed(ws, t, edit[e].col, edit[e].old, edit[e].value);
        sp_affine_coefs_changed(ws, t);
        sp_affine_activity_changed(ws, t, row.count);
        if (e0 != 0.0) ws->h[t] = sp_combine(ws->h[t], u->g[p], e0, &ws->nm);
    }
}

int64_t sp_ws_affine_fill(SpWorkspace *ws, const SpSubstitution *u, double tiny)
{
    if (ws->G.rows == 0) return 0;
    return plan_rows(ws, u, tiny);
}

void sp_ws_fold_affine(SpWorkspace *ws, int32_t j, double value)
{
    if (ws->GT.rows == 0 || value == 0.0) return;
    const int32_t *rows = sp_matrix_cols(&ws->GT, j);
    const double *g = sp_matrix_vals(&ws->GT, j);
    for (int64_t p = 0; p < sp_matrix_len(&ws->GT, j); ++p)
        ws->h[rows[p]] = sp_combine(ws->h[rows[p]], value, g[p], &ws->nm);
}

/* ---- Rows that leave G -------------------------------------------------- */

/* Row r leaves G, its entries leaving their columns, and its cone, whose list keeps
 * it until the restriction that follows; it keeps its index, inactive and tagged
 * `why`. */
static void leave(SpWorkspace *ws, int32_t r, SpAffineTag why)
{
    const SpSpan span = ws->G.span[r];
    for (int64_t p = span.start; p < span.end; ++p)
    {
        const int32_t j = ws->G.col[p];
        sp_matrix_remove_twin(&ws->G, &ws->GT, p);
        sp_affine_col_changed(ws, j);
    }
    sp_matrix_clear_row(&ws->G, r);
    ws->g_tag[r] |= (SpAffineTag) (SP_AFF_INACTIVE | why);
    memset(&ws->g_act[r], 0, sizeof(SpActivity));
    if (ws->g_cone_entries) ws->g_cone_entries[r] = (SpConeEntries) {0, 0};
    --ws->live_g_rows;
    ws->cones.row_cone[r] = ws->cones.row_slot[r] = -1;
    sp_changes_emit(&ws->changes, SP_AFFINE_REMOVED, r);
}

int32_t sp_ws_move_affine(SpWorkspace *ws, int32_t r, SpAffineMove kind)
{
    /* -h_r, without the sign of a zero; 0 for a coordinate without a row of G */
    const double side = r < 0 || ws->h[r] == 0.0 ? 0.0 : -ws->h[r];
    const double lo = kind == SP_AFFINE_AT_MOST ? -SP_INF : side;
    const double hi = kind == SP_AFFINE_AT_LEAST ? SP_INF : side;
    if (r < 0) return sp_ws_add_row(ws, lo, hi, 0, NULL, NULL);
    /* G's storage stays put while A grows. */
    const int32_t i =
        sp_ws_add_row(ws, lo, hi, sp_matrix_len(&ws->G, r),
                      sp_matrix_cols(&ws->G, r), sp_matrix_vals(&ws->G, r));
    if (i < 0) return -1;
    leave(ws, r, SP_AFF_MOVED);
    return i;
}

void sp_ws_remove_affine(SpWorkspace *ws, int32_t r)
{
    assert(sp_matrix_len(&ws->G, r) == 0);
    leave(ws, r, 0);
}
