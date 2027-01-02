/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The maintenance functions of the workspace: the only code that changes its state.
 * Each one changes one line, a row or a column, in one pass over it: an entry it
 * removes leaves the crossing line through its twin in constant time, an entry it
 * adds joins the end of both lines, and each activity it affects is updated once.
 * Each leaves A and A' consistent, activities and locks current, and every change
 * reported to the subscribers. */

#include "maintain.h"

#include <stdlib.h>
#include <string.h>

/* ---- Activities --------------------------------------------------------- */

SpActivity sp_line_activity(const SpWorkspace *ws, const SpMatrix *M, int32_t i)
{
    SpActivity act = {0.0, 0.0, 0, 0, 0, 0.0f};
    SpAcc min = sp_acc(0.0), max = sp_acc(0.0);
    const int32_t *cols = sp_matrix_cols(M, i);
    const double *vals = sp_matrix_vals(M, i);
    for (int64_t k = 0; k < sp_matrix_len(M, i); ++k)
    {
        const int32_t j = cols[k];
        const SpContribution part =
            sp_contribution(vals[k], ws->col_lo[j], ws->col_hi[j], ws->col_tag[j]);
        if (part.min_inf)
            ++act.inf_min;
        else
            sp_acc_add(&min, part.min);
        if (part.max_inf)
            ++act.inf_max;
        else
            sp_acc_add(&max, part.max);
    }
    act.min = min.sum + min.compensation;
    act.max = max.sum + max.compensation;
    return act;
}

void sp_ws_refresh_activity(SpWorkspace *ws, int32_t i)
{
    ws->act[i] = sp_activity_exact(ws, i);
}

void sp_ws_refresh_affine_activity(SpWorkspace *ws, int32_t r)
{
    ws->g_act[r] = sp_affine_activity_exact(ws, r);
}

/* The incremental updates after which an activity is recomputed exactly: as many
 * as its line has entries, and at least nm.activity_refresh. An update is the
 * change of one entry's contribution. */
static int64_t refresh_after(const SpWorkspace *ws, int64_t length)
{
    return length > ws->nm.activity_refresh ? length : ws->nm.activity_refresh;
}

/* Called once per row after incremental updates of `updates` entries: bounds the
 * drift and reports the change. A row is recomputed after refresh_after updates,
 * so the recomputation costs a constant per update even on a dense row that every
 * column touches, and the drift stays within a small multiple of the rounding of
 * one recomputation. */
static void activity_changed(SpWorkspace *ws, int32_t i, int64_t updates)
{
    const int64_t length = sp_matrix_len(&ws->A, i);
    const int64_t total = ws->act[i].updates + updates;
    if (total >= refresh_after(ws, length))
        sp_ws_refresh_activity(ws, i);
    else
        ws->act[i].updates = (int32_t) total;
    sp_changes_emit(&ws->changes, SP_ROW_ACTIVITY, i);
}

void sp_affine_activity_changed(SpWorkspace *ws, int32_t r, int64_t updates)
{
    const int64_t length = sp_matrix_len(&ws->G, r);
    const int64_t total = ws->g_act[r].updates + updates;
    if (total >= refresh_after(ws, length))
        sp_ws_refresh_affine_activity(ws, r);
    else
        ws->g_act[r].updates = (int32_t) total;
    sp_changes_emit(&ws->changes, SP_AFFINE_ACTIVITY, r);
}

double sp_ws_min_activity_without(const SpWorkspace *ws, int32_t i, int32_t j,
                                  double a)
{
    const SpContribution part =
        sp_contribution(a, ws->col_lo[j], ws->col_hi[j], ws->col_tag[j]);
    const SpActivity *act = &ws->act[i];
    if (act->inf_min - part.min_inf > 0) return -SP_INF;
    return part.min_inf ? act->min : act->min - part.min;
}

double sp_ws_max_activity_without(const SpWorkspace *ws, int32_t i, int32_t j,
                                  double a)
{
    const SpContribution part =
        sp_contribution(a, ws->col_lo[j], ws->col_hi[j], ws->col_tag[j]);
    const SpActivity *act = &ws->act[i];
    if (act->inf_max - part.max_inf > 0) return SP_INF;
    return part.max_inf ? act->max : act->max - part.max;
}

/* ---- Bounds, sides, costs ----------------------------------------------- */

void sp_ws_set_bounds(SpWorkspace *ws, int32_t j, double lo, double hi)
{
    const double old_lo = ws->col_lo[j], old_hi = ws->col_hi[j];
    const SpColTag tag = ws->col_tag[j];
    const SpColTag new_tag =
        (SpColTag) ((tag & ~SP_BOUND_TAGS) | sp_col_bound_tags(lo, hi, &ws->nm));
    /* Stored first, so that an activity recomputed exactly sees the new bounds. */
    ws->col_lo[j] = lo;
    ws->col_hi[j] = hi;
    ws->col_tag[j] = new_tag;
    const int32_t *rows = sp_matrix_cols(&ws->AT, j);
    const double *vals = sp_matrix_vals(&ws->AT, j);
    for (int64_t k = 0; k < sp_matrix_len(&ws->AT, j); ++k)
    {
        SpActivity *act = &ws->act[rows[k]];
        sp_activity_add(act, sp_contribution(vals[k], old_lo, old_hi, tag), -1);
        sp_activity_add(act, sp_contribution(vals[k], lo, hi, new_tag), +1);
        activity_changed(ws, rows[k], 1);
    }
    for (int64_t k = 0; k < sp_ws_col_affine_len(ws, j); ++k)
    {
        const int32_t r = sp_matrix_cols(&ws->GT, j)[k];
        const double g = sp_matrix_vals(&ws->GT, j)[k];
        sp_activity_add(&ws->g_act[r], sp_contribution(g, old_lo, old_hi, tag), -1);
        sp_activity_add(&ws->g_act[r], sp_contribution(g, lo, hi, new_tag), +1);
        sp_affine_activity_changed(ws, r, 1);
    }
    sp_changes_emit(&ws->changes, SP_COL_BOUNDS, j);
}

void sp_ws_set_bound(SpWorkspace *ws, int32_t j, SpSide side, double value)
{
    sp_ws_set_bounds(ws, j, side == SP_LOWER ? value : ws->col_lo[j],
                     side == SP_UPPER ? value : ws->col_hi[j]);
}

void sp_ws_set_sides(SpWorkspace *ws, int32_t i, double lo, double hi)
{
    const SpRowTag tag = ws->row_tag[i];
    const bool moved = lo != ws->row_lo[i] || hi != ws->row_hi[i];
    const SpRowTag new_tag =
        (SpRowTag) ((tag & ~SP_SIDE_TAGS) | sp_row_tags(lo, hi) |
                    (moved ? SP_ROW_REWRITTEN : 0));
    ws->row_lo[i] = lo;
    ws->row_hi[i] = hi;
    ws->row_tag[i] = new_tag;
    if ((tag ^ new_tag) & (SP_ROW_LOWER_INF | SP_ROW_UPPER_INF))
    {
        const int32_t *cols = sp_matrix_cols(&ws->A, i);
        const double *vals = sp_matrix_vals(&ws->A, i);
        for (int64_t k = 0; k < sp_matrix_len(&ws->A, i); ++k)
        {
            sp_lock_update(&ws->locks[cols[k]], vals[k], tag, -1);
            sp_lock_update(&ws->locks[cols[k]], vals[k], new_tag, +1);
            sp_changes_emit(&ws->changes, SP_COL_LOCKS, cols[k]);
        }
    }
    sp_changes_emit(&ws->changes, SP_ROW_SIDES, i);
}

void sp_ws_set_side(SpWorkspace *ws, int32_t i, SpSide side, double value)
{
    sp_ws_set_sides(ws, i, side == SP_LOWER ? value : ws->row_lo[i],
                    side == SP_UPPER ? value : ws->row_hi[i]);
}

/* A free row has nothing to move and reports nothing. */
void sp_ws_shift_sides(SpWorkspace *ws, int32_t i, double delta)
{
    const double lo = ws->row_lo[i], hi = ws->row_hi[i];
    if (!sp_finite(lo) && !sp_finite(hi)) return;
    sp_ws_set_sides(ws, i, sp_finite(lo) ? lo + delta : lo,
                    sp_finite(hi) ? hi + delta : hi);
}

void sp_ws_add_cost(SpWorkspace *ws, int32_t j, double delta)
{
    ws->c[j] = sp_combine(ws->c[j], 1.0, delta, &ws->nm);
    sp_changes_emit(&ws->changes, SP_COL_COST, j);
}

/* ---- Coefficients ------------------------------------------------------- */

/* Entry (i, col) changed from `old` to `value`, either of which may be zero: the
 * activity of row i (unreported) and the locks and cone entries of the column
 * follow, and the column is reported. */
static void entry_changed(SpWorkspace *ws, int32_t i, int32_t col, double old,
                          double value)
{
    const double lo = ws->col_lo[col], hi = ws->col_hi[col];
    const SpColTag tag = ws->col_tag[col];
    if (old != 0.0)
    {
        sp_activity_add(&ws->act[i], sp_contribution(old, lo, hi, tag), -1);
        sp_lock_update(&ws->locks[col], old, ws->row_tag[i], -1);
    }
    if (value != 0.0)
    {
        sp_activity_add(&ws->act[i], sp_contribution(value, lo, hi, tag), +1);
        sp_activity_raise(&ws->act[i], value);
        sp_lock_update(&ws->locks[col], value, ws->row_tag[i], +1);
    }
    sp_cone_entry_add(ws, false, i, col, tag, (value != 0.0) - (old != 0.0));
    sp_changes_emit(&ws->changes, SP_COL_LOCKS, col);
    if ((old == 0.0) != (value == 0.0))
        sp_changes_emit(&ws->changes, SP_COL_SIZE, col);
}

void sp_ws_set_coef(SpWorkspace *ws, int32_t i, int32_t j, double value)
{
    SpMatrix *A = &ws->A;
    const int64_t p = sp_matrix_find(A, &ws->AT, i, j);
    const double old = p < 0 ? 0.0 : A->val[p];
    if (old == value) return;
    if (value == 0.0)
        sp_matrix_remove(A, &ws->AT, i, p);
    else if (p >= 0)
        sp_matrix_update(A, &ws->AT, p, value);
    else if (sp_matrix_insert(A, &ws->AT, i, j, value) != SP_OK)
    {
        ws->failed = SP_NO_MEMORY;
        return;
    }
    entry_changed(ws, i, j, old, value);
    activity_changed(ws, i, 1);
    sp_row_rewritten(ws, i);
    sp_coefs_changed(ws, i);
    if ((old == 0.0) != (value == 0.0))
        sp_changes_emit(&ws->changes, SP_ROW_SIZE, i);
}

/* ---- Combinations of rows ----------------------------------------------- */

/* Opens ws->rows_plan for combinations with row `source`, `eliminate` leaving the
 * targets (-1: none). */
static bool open_plan(SpWorkspace *ws, int32_t source, int32_t eliminate)
{
    const SpSource s = {sp_matrix_cols(&ws->A, source),
                        sp_matrix_vals(&ws->A, source), sp_ws_row_len(ws, source),
                        -1, eliminate};
    if (ws->failed) return false;
    sp_combination_begin(&ws->rows_plan, &s, ws->scatter);
    return true;
}

bool sp_large_enough(const SpMatrix *M, int32_t i, SpActivity *act,
                     const SpWritten *written, double tiny)
{
    double largest = written->largest;
    if (!written->whole)
    {
        if (act->top > 0.0f && written->smallest >= tiny * sp_max(largest, act->top))
            return true;
        const double held = sp_matrix_largest(M, i);
        act->top = sp_float_up(held);
        largest = sp_max(largest, held);
    }
    return !(written->smallest < tiny * largest);
}

int64_t sp_ws_plan_rows(SpWorkspace *ws, int32_t source, int32_t eliminate,
                        double pivot, int64_t count, const int32_t *rows,
                        const double *a, int32_t except, double tiny)
{
    if (!open_plan(ws, source, eliminate)) return INT64_MAX;
    int64_t fill = 0;
    for (int64_t p = 0; p < count && fill != INT64_MAX; ++p)
    {
        if (rows[p] == except) continue;
        SpWritten written = {SP_INF, 0.0, false};
        int64_t change;
        if (sp_combination_plan(&ws->rows_plan, &ws->A, &ws->AT, rows[p],
                                -a[p] / pivot, -1, &ws->nm,
                                tiny > 0.0 ? &written : NULL, &change) != SP_OK)
        {
            ws->failed = SP_NO_MEMORY;
            fill = INT64_MAX;
        }
        else if (tiny > 0.0 && !sp_large_enough(&ws->A, rows[p], &ws->act[rows[p]],
                                                &written, tiny))
            fill = INT64_MAX;
        else
            fill += change;
    }
    sp_combination_end(&ws->rows_plan);
    return fill;
}

void sp_ws_reserve_rows(SpWorkspace *ws)
{
    if (!ws->failed && sp_combination_reserve(&ws->AT, &ws->rows_plan) != SP_OK)
        ws->failed = SP_NO_MEMORY;
}

void sp_ws_write_combination(SpWorkspace *ws, int64_t k)
{
    SpCombinationPlan *plan = &ws->rows_plan;
    if (ws->failed) return;
    if (sp_combination_write(&ws->A, &ws->AT, plan, k, ws->scatter) != SP_OK)
    {
        ws->failed = SP_NO_MEMORY;
        return;
    }
    const SpPlannedRow row = plan->rows[k];
    const SpEdit *edit = plan->edits + row.first;
    for (int64_t e = 0; e < row.count; ++e)
        entry_changed(ws, row.row, edit[e].col, edit[e].old, edit[e].value);
    if (row.count > 0) sp_row_rewritten(ws, row.row);
    sp_coefs_changed(ws, row.row);
    sp_changes_emit(&ws->changes, SP_ROW_SIZE, row.row);
    activity_changed(ws, row.row, row.count);
}

void sp_ws_open_rows(SpWorkspace *ws, int32_t source, int32_t eliminate)
{
    open_plan(ws, source, eliminate);
}

void sp_ws_open_vector(SpWorkspace *ws, int64_t len, const int32_t *cols,
                       const double *vals, int32_t eliminate)
{
    const SpSource s = {cols, vals, len, -1, eliminate};
    if (!ws->failed) sp_combination_begin(&ws->rows_plan, &s, ws->scatter);
}

/* target += scale * the source of the open plan, planned with the target's entries
 * found as `way` says (sp_combination_plan), then written, and forgotten. */
static void combine_next(SpWorkspace *ws, int32_t target, double scale, int way)
{
    SpCombinationPlan *plan = &ws->rows_plan;
    if (ws->failed) return;
    int64_t fill;
    const SpStatus status = sp_combination_plan(plan, &ws->A, &ws->AT, target, scale,
                                                way, &ws->nm, NULL, &fill);
    sp_combination_end(plan);
    if (status != SP_OK)
    {
        ws->failed = SP_NO_MEMORY;
        return;
    }
    sp_ws_reserve_rows(ws);
    sp_ws_write_combination(ws, 0);
    sp_combination_clear(plan);
}

void sp_ws_combine_next(SpWorkspace *ws, int32_t target, double scale)
{
    combine_next(ws, target, scale, -1);
}

void sp_ws_combine_with(SpWorkspace *ws, int32_t target, double scale,
                        int32_t source, int32_t eliminate, bool by_map)
{
    if (open_plan(ws, source, eliminate))
        combine_next(ws, target, scale, by_map ? 1 : 0);
}

void sp_ws_combine_rows(SpWorkspace *ws, int32_t target, double scale,
                        int32_t source, int32_t eliminate)
{
    if (open_plan(ws, source, eliminate)) combine_next(ws, target, scale, -1);
}

/* ---- Removal ------------------------------------------------------------ */

/* Q loses the row and the column of column j. Each partner's quadratic terms change
 * (a change of locks); one left without them becomes linear. */
static void remove_from_q(SpWorkspace *ws, int32_t j)
{
    if (ws->Q.rows == 0) return;
    const SpSpan span = ws->Q.span[j];
    for (int64_t p = span.start; p < span.end; ++p)
    {
        const int32_t partner = ws->Q.col[p];
        if (partner == j) continue;
        sp_matrix_remove_twin(&ws->Q, &ws->Q, p);
        if (sp_matrix_len(&ws->Q, partner) == 0)
            ws->col_tag[partner] &= (SpColTag) ~SP_COL_IN_Q;
        sp_changes_emit(&ws->changes, SP_COL_LOCKS, partner);
    }
    sp_matrix_clear_row(&ws->Q, j);
}

/* R loses column j. Its rows are not watched, and the other columns keep their
 * terms. */
static void remove_from_factor(SpWorkspace *ws, int32_t j)
{
    if (ws->R.rows == 0) return;
    const SpSpan span = ws->RT.span[j];
    for (int64_t q = span.start; q < span.end; ++q)
        sp_matrix_remove_twin(&ws->RT, &ws->R, q);
    sp_matrix_clear_row(&ws->RT, j);
}

/* G loses column j: its entries leave the activities of their rows, with the
 * current bounds of x_j, and the rows are reported. */
static void remove_from_affine(SpWorkspace *ws, int32_t j, double lo, double hi,
                               SpColTag tag)
{
    if (ws->GT.rows == 0) return;
    const SpSpan span = ws->GT.span[j];
    for (int64_t q = span.start; q < span.end; ++q)
    {
        const int32_t r = ws->GT.col[q];
        sp_activity_add(&ws->g_act[r], sp_contribution(ws->GT.val[q], lo, hi, tag),
                        -1);
        sp_matrix_remove_twin(&ws->GT, &ws->G, q);
        sp_affine_activity_changed(ws, r, 1);
        sp_affine_coefs_changed(ws, r);
    }
    sp_matrix_clear_row(&ws->GT, j);
}

void sp_ws_remove_col(SpWorkspace *ws, int32_t j, SpColTag why)
{
    if (!sp_ws_col_live(ws, j)) return;
    const double lo = ws->col_lo[j], hi = ws->col_hi[j];
    const SpColTag tag = ws->col_tag[j];
    if (tag & SP_COL_IN_CONE) sp_cone_entries_col(ws, j, -1);
    const SpSpan span = ws->AT.span[j];
    for (int64_t q = span.start; q < span.end; ++q)
    {
        const int32_t i = ws->AT.col[q];
        sp_activity_add(&ws->act[i], sp_contribution(ws->AT.val[q], lo, hi, tag),
                        -1);
        sp_matrix_remove_twin(&ws->AT, &ws->A, q);
        activity_changed(ws, i, 1);
        sp_changes_emit(&ws->changes, SP_ROW_SIZE, i);
        sp_row_rewritten(ws, i);
        sp_coefs_changed(ws, i);
    }
    remove_from_q(ws, j);
    remove_from_factor(ws, j);
    remove_from_affine(ws, j, lo, hi, tag);
    sp_matrix_clear_row(&ws->AT, j);
    ws->col_tag[j] |= why;
    --ws->live_cols;
    sp_changes_emit(&ws->changes, SP_COL_REMOVED, j);
}

void sp_ws_remove_row(SpWorkspace *ws, int32_t i)
{
    if (!sp_ws_row_live(ws, i)) return;
    const SpSpan span = ws->A.span[i];
    for (int64_t p = span.start; p < span.end; ++p)
    {
        const int32_t j = ws->A.col[p];
        sp_lock_update(&ws->locks[j], ws->A.val[p], ws->row_tag[i], -1);
        sp_matrix_remove_twin(&ws->A, &ws->AT, p);
        sp_changes_emit(&ws->changes, SP_COL_SIZE, j);
        sp_changes_emit(&ws->changes, SP_COL_LOCKS, j);
    }
    sp_matrix_clear_row(&ws->A, i);
    ws->row_tag[i] |= SP_ROW_INACTIVE;
    memset(&ws->act[i], 0, sizeof(SpActivity));
    if (ws->cone_entries) ws->cone_entries[i] = (SpConeEntries) {0, 0};
    --ws->live_rows;
    sp_changes_emit(&ws->changes, SP_ROW_REMOVED, i);
}

/* ---- Generated rows ----------------------------------------------------- */

/* Room for row ws->m in the row vectors and in the position map, which covers the
 * rows as well as the columns and the rows of G. The room doubles; a realloc that
 * fails leaves its vector as it was. */
static bool room_for_row(SpWorkspace *ws)
{
    if (ws->m < ws->row_capacity) return true;
    if (ws->m == INT32_MAX) return false;
    int64_t want = ws->m < 512 ? 1024 : 2 * (int64_t) ws->m;
    if (want > INT32_MAX) want = INT32_MAX;
    const size_t rows = (size_t) want;
    double *lo = realloc(ws->row_lo, rows * sizeof(double));
    if (lo) ws->row_lo = lo;
    double *hi = realloc(ws->row_hi, rows * sizeof(double));
    if (hi) ws->row_hi = hi;
    SpRowTag *tag = realloc(ws->row_tag, rows * sizeof(SpRowTag));
    if (tag) ws->row_tag = tag;
    SpActivity *act = realloc(ws->act, rows * sizeof(SpActivity));
    if (act) ws->act = act;
    uint32_t *epoch = realloc(ws->epoch, rows * sizeof(uint32_t));
    if (epoch) ws->epoch = epoch;
    if (!lo || !hi || !tag || !act || !epoch) return false;
    if (ws->cone_entries)
    {
        SpConeEntries *count =
            realloc(ws->cone_entries, rows * sizeof(SpConeEntries));
        if (!count) return false;
        ws->cone_entries = count;
    }
    if ((int32_t) want > ws->scatter_lines)
    {
        int32_t *scatter = realloc(ws->scatter, rows * sizeof(int32_t));
        if (!scatter) return false;
        for (int32_t k = ws->scatter_lines; k < (int32_t) want; ++k) scatter[k] = -1;
        ws->scatter = scatter;
        ws->scatter_lines = (int32_t) want;
    }
    ws->row_capacity = (int32_t) want;
    return true;
}

int32_t sp_ws_add_row(SpWorkspace *ws, double lo, double hi, int64_t len,
                      const int32_t *cols, const double *vals)
{
    int32_t i = -1;
    if (!room_for_row(ws) || sp_matrix_add_rows(&ws->A, &ws->AT, 1, &i) != SP_OK)
    {
        ws->failed = SP_NO_MEMORY;
        return -1;
    }
    ws->m = i + 1;
    ++ws->live_rows;
    ws->row_lo[i] = lo;
    ws->row_hi[i] = hi;
    ws->row_tag[i] = (SpRowTag) (sp_row_tags(lo, hi) | SP_ROW_GENERATED);
    if (sp_matrix_reserve(&ws->A, i, len) != SP_OK) ws->failed = SP_NO_MEMORY;
    for (int64_t k = 0; k < len && !ws->failed; ++k)
    {
        if (sp_matrix_insert(&ws->A, &ws->AT, i, cols[k], vals[k]) != SP_OK)
        {
            ws->failed = SP_NO_MEMORY;
            break;
        }
        sp_lock_update(&ws->locks[cols[k]], vals[k], ws->row_tag[i], +1);
        sp_changes_emit(&ws->changes, SP_COL_SIZE, cols[k]);
        sp_changes_emit(&ws->changes, SP_COL_LOCKS, cols[k]);
    }
    ws->act[i] = sp_activity_exact(ws, i);
    if (ws->cone_entries) ws->cone_entries[i] = sp_cone_entries_exact(ws, false, i);
    ws->epoch[i] = 0;
    sp_changes_emit(&ws->changes, SP_ROW_SIZE, i);
    sp_coefs_changed(ws, i);
    sp_changes_emit(&ws->changes, SP_ROW_SIDES, i);
    sp_changes_emit(&ws->changes, SP_ROW_ACTIVITY, i);
    return i;
}
