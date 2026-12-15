/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The maintenance of G (design §6.5, §7): substitution and fixing of its columns,
 * and the rows that leave it.
 *
 * A substitution x_j = e_0 + e'x combines its row into each row t of G that holds
 * x_j, G_t += g_tj e' and h_t += g_tj e_0, as a combination of rows of A combines
 * the row into the other rows of x_j: planned, then written (pf_combination_plan,
 * matrix.h), with the same lookups (a position map over the target, or the shorter
 * of the target and each column, whichever costs less) and the same cancellation
 * (pf_combine); x_j leaves the target after the entries of e. The change of nnz(G)
 * is counted from the plan, which the write then makes, so the count is exact.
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

/* Entry (t, col) of G changed from `old` to `value`, either of which may be zero:
 * the activity of row t (unreported), the cone entries and the tag of the column
 * follow, and the column is reported. */
static void entry_changed(PfWorkspace *ws, int32_t t, int32_t col, double old,
                          double value)
{
    const double lo = ws->col_lo[col], hi = ws->col_hi[col];
    const PfColTag tag = ws->col_tag[col];
    if (old != 0.0)
        pf_activity_add(&ws->g_act[t], pf_contribution(old, lo, hi, tag), -1);
    if (value != 0.0)
        pf_activity_add(&ws->g_act[t], pf_contribution(value, lo, hi, tag), +1);
    pf_cone_entry_add(ws, true, t, col, tag, (value != 0.0) - (old != 0.0));
    pf_affine_col_changed(ws, col);
}

/* Plans the combination of each row t of G that holds x_j with e's row, x_j leaving
 * it after the entries of e (ws->affine_plan): the change of nnz(G), or INT64_MAX
 * when `tiny` > 0 and a row would receive an entry below `tiny` times the largest
 * of the row, those it receives included, or when memory runs out. */
static int64_t plan_rows(PfWorkspace *ws, const PfSubstitution *u, double tiny)
{
    PfCombinationPlan *plan = &ws->affine_plan;
    const PfSource source = {u->col_e, u->a, u->ne, u->j, u->j};
    if (pf_combination_begin(plan, &ws->GT, &source, ws->scatter) != PF_OK)
    {
        ws->failed = PF_NO_MEMORY;
        return INT64_MAX;
    }
    int64_t fill = 0;
    for (int64_t p = 0; p < u->ng && fill != INT64_MAX; ++p)
    {
        PfWritten written = {PF_INF, 0.0};
        int64_t change;
        if (pf_combination_plan(plan, &ws->G, &ws->GT, u->row_g[p],
                                -u->g[p] / u->pivot, -1, &ws->nm,
                                tiny > 0.0 ? &written : NULL, &change) != PF_OK)
        {
            ws->failed = PF_NO_MEMORY;
            fill = INT64_MAX;
        }
        else if (written.smallest < tiny * written.largest)
            fill = INT64_MAX;
        else
            fill += change;
    }
    pf_combination_end(plan);
    return fill;
}

void pf_ws_update_affine(PfWorkspace *ws, const PfSubstitution *u, bool planned)
{
    if (ws->G.rows == 0) return;
    if (!planned && plan_rows(ws, u, 0.0) == INT64_MAX) return;
    PfCombinationPlan *plan = &ws->affine_plan;
    if (pf_combination_reserve(&ws->GT, plan) != PF_OK)
    {
        ws->failed = PF_NO_MEMORY;
        return;
    }
    const double e0 = u->rhs / u->pivot;
    for (int64_t p = 0; p < u->ng && !ws->failed; ++p)
    {
        const PfPlannedRow row = plan->rows[p];
        const int32_t t = row.row;
        assert(t == u->row_g[p]);
        if (pf_combination_write(&ws->G, &ws->GT, plan, p, ws->scatter) != PF_OK)
        {
            ws->failed = PF_NO_MEMORY;
            return;
        }
        const PfEdit *edit = plan->edits + row.first;
        for (int64_t e = 0; e < row.count; ++e)
            entry_changed(ws, t, edit[e].col, edit[e].old, edit[e].value);
        pf_affine_coefs_changed(ws, t);
        pf_affine_activity_changed(ws, t, row.count);
        if (e0 != 0.0) ws->h[t] = pf_combine(ws->h[t], u->g[p], e0, &ws->nm);
    }
}

int64_t pf_ws_affine_fill(PfWorkspace *ws, const PfSubstitution *u, double tiny)
{
    if (ws->G.rows == 0) return 0;
    return plan_rows(ws, u, tiny);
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

/* Row r leaves G, its entries leaving their columns, and its cone, whose list keeps
 * it until the restriction that follows; it keeps its index, inactive and tagged
 * `why`. */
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
    ws->cones.row_cone[r] = ws->cones.row_slot[r] = -1;
    pf_changes_emit(&ws->changes, PF_AFFINE_REMOVED, r);
}

int32_t pf_ws_move_affine(PfWorkspace *ws, int32_t r, PfAffineMove kind)
{
    /* -h_r, without the sign of a zero; 0 for a coordinate without a row of G */
    const double side = r < 0 || ws->h[r] == 0.0 ? 0.0 : -ws->h[r];
    const double lo = kind == PF_AFFINE_AT_MOST ? -PF_INF : side;
    const double hi = kind == PF_AFFINE_AT_LEAST ? PF_INF : side;
    if (r < 0) return pf_ws_add_row(ws, lo, hi, 0, NULL, NULL);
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
