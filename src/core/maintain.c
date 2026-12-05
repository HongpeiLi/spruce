/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The maintenance functions of the workspace: the only code that changes its state.
 * Each one leaves A and A' consistent, activities and locks current, and the change
 * stream complete. */

#include "maintain.h"

#include <string.h>

/* ---- Activities --------------------------------------------------------- */

PfActivity pf_activity_exact(const PfWorkspace *ws, int32_t i)
{
    PfActivity act = {0.0, 0.0, 0, 0, 0};
    PfAcc min = pf_acc(0.0), max = pf_acc(0.0);
    const int32_t *cols = pf_matrix_cols(&ws->A, i);
    const double *vals = pf_matrix_vals(&ws->A, i);
    for (int64_t k = 0; k < pf_matrix_len(&ws->A, i); ++k)
    {
        const int32_t j = cols[k];
        const PfContribution part =
            pf_contribution(vals[k], ws->col_lo[j], ws->col_hi[j], ws->col_tag[j]);
        if (part.min_inf)
            ++act.inf_min;
        else
            pf_acc_add(&min, part.min);
        if (part.max_inf)
            ++act.inf_max;
        else
            pf_acc_add(&max, part.max);
    }
    act.min = min.sum + min.compensation;
    act.max = max.sum + max.compensation;
    return act;
}

void pf_ws_refresh_activity(PfWorkspace *ws, int32_t i)
{
    ws->act[i] = pf_activity_exact(ws, i);
}

static void activity_add(PfActivity *act, PfContribution part, int32_t sign)
{
    if (part.min_inf)
        act->inf_min += sign;
    else
        act->min += sign * part.min;
    if (part.max_inf)
        act->inf_max += sign;
    else
        act->max += sign * part.max;
}

/* Called once per row after incremental updates: bounds the drift and reports the
 * change. */
static void activity_changed(PfWorkspace *ws, int32_t i)
{
    if (++ws->act[i].updates >= PF_ACTIVITY_REFRESH) pf_ws_refresh_activity(ws, i);
    pf_changes_emit(&ws->changes, PF_ROW_ACTIVITY, i);
}

double pf_ws_min_activity_without(const PfWorkspace *ws, int32_t i, int32_t j,
                                  double a)
{
    const PfContribution part =
        pf_contribution(a, ws->col_lo[j], ws->col_hi[j], ws->col_tag[j]);
    const PfActivity *act = &ws->act[i];
    if (act->inf_min - part.min_inf > 0) return -PF_INF;
    return part.min_inf ? act->min : act->min - part.min;
}

double pf_ws_max_activity_without(const PfWorkspace *ws, int32_t i, int32_t j,
                                  double a)
{
    const PfContribution part =
        pf_contribution(a, ws->col_lo[j], ws->col_hi[j], ws->col_tag[j]);
    const PfActivity *act = &ws->act[i];
    if (act->inf_max - part.max_inf > 0) return PF_INF;
    return part.max_inf ? act->max : act->max - part.max;
}

/* ---- Bounds, sides, costs ----------------------------------------------- */

void pf_ws_set_bound(PfWorkspace *ws, int32_t j, PfSide side, double value)
{
    const double lo = ws->col_lo[j], hi = ws->col_hi[j];
    const double new_lo = side == PF_LOWER ? value : lo;
    const double new_hi = side == PF_UPPER ? value : hi;
    const PfColTag tag = ws->col_tag[j];
    const PfColTag new_tag = (PfColTag) ((tag & ~PF_BOUND_TAGS) |
                                         pf_col_bound_tags(new_lo, new_hi, &ws->nm));
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *vals = pf_matrix_vals(&ws->AT, j);
    for (int64_t k = 0; k < pf_matrix_len(&ws->AT, j); ++k)
    {
        PfActivity *act = &ws->act[rows[k]];
        activity_add(act, pf_contribution(vals[k], lo, hi, tag), -1);
        activity_add(act, pf_contribution(vals[k], new_lo, new_hi, new_tag), +1);
    }
    ws->col_lo[j] = new_lo;
    ws->col_hi[j] = new_hi;
    ws->col_tag[j] = new_tag;
    for (int64_t k = 0; k < pf_matrix_len(&ws->AT, j); ++k)
        activity_changed(ws, rows[k]);
    pf_changes_emit(&ws->changes, PF_COL_BOUNDS, j);
}

void pf_ws_set_side(PfWorkspace *ws, int32_t i, PfSide side, double value)
{
    if (side == PF_LOWER)
        ws->row_lo[i] = value;
    else
        ws->row_hi[i] = value;
    const PfRowTag tag = ws->row_tag[i];
    const PfRowTag new_tag = (PfRowTag) ((tag & ~PF_SIDE_TAGS) |
                                         pf_row_tags(ws->row_lo[i], ws->row_hi[i]));
    ws->row_tag[i] = new_tag;
    if ((tag ^ new_tag) & (PF_ROW_LOWER_INF | PF_ROW_UPPER_INF))
    {
        const int32_t *cols = pf_matrix_cols(&ws->A, i);
        const double *vals = pf_matrix_vals(&ws->A, i);
        for (int64_t k = 0; k < pf_matrix_len(&ws->A, i); ++k)
        {
            pf_lock_update(&ws->locks[cols[k]], vals[k], tag, -1);
            pf_lock_update(&ws->locks[cols[k]], vals[k], new_tag, +1);
            pf_changes_emit(&ws->changes, PF_COL_LOCKS, cols[k]);
        }
    }
    pf_changes_emit(&ws->changes, PF_ROW_SIDES, i);
}

void pf_ws_add_cost(PfWorkspace *ws, int32_t j, double delta)
{
    ws->c[j] = pf_combine(ws->c[j], 1.0, delta, &ws->nm);
    pf_changes_emit(&ws->changes, PF_COL_COST, j);
}

/* ---- Coefficients ------------------------------------------------------- */

void pf_ws_set_coef(PfWorkspace *ws, int32_t i, int32_t j, double value)
{
    const double old = pf_matrix_get(&ws->A, i, j);
    if (old == value) return;
    const double lo = ws->col_lo[j], hi = ws->col_hi[j];
    const PfColTag tag = ws->col_tag[j];
    if (old != 0.0)
    {
        activity_add(&ws->act[i], pf_contribution(old, lo, hi, tag), -1);
        pf_lock_update(&ws->locks[j], old, ws->row_tag[i], -1);
    }
    if (value != 0.0)
    {
        activity_add(&ws->act[i], pf_contribution(value, lo, hi, tag), +1);
        pf_lock_update(&ws->locks[j], value, ws->row_tag[i], +1);
        if (pf_matrix_set(&ws->A, i, j, value) != PF_OK ||
            pf_matrix_set(&ws->AT, j, i, value) != PF_OK)
            ws->failed = PF_NO_MEMORY;
    }
    else
    {
        pf_matrix_remove(&ws->A, i, j);
        pf_matrix_remove(&ws->AT, j, i);
    }
    activity_changed(ws, i);
    pf_changes_emit(&ws->changes, PF_ROW_COEFS, i);
    pf_changes_emit(&ws->changes, PF_COL_LOCKS, j);
    if ((old == 0.0) != (value == 0.0))
    {
        pf_changes_emit(&ws->changes, PF_ROW_SIZE, i);
        pf_changes_emit(&ws->changes, PF_COL_SIZE, j);
    }
}

/* Sources up to this length may be combined entry by entry (see by_entry). */
#define PF_COMBINE_BY_ENTRY 32

/* Entry (target, col) went from `old` to `new_value`, either of them possibly zero:
 * the locks and A' follow, and the column is reported. */
static void column_changed(PfWorkspace *ws, int32_t target, int32_t col, double old,
                           double new_value)
{
    if (old != 0.0) pf_lock_update(&ws->locks[col], old, ws->row_tag[target], -1);
    if (new_value != 0.0)
    {
        pf_lock_update(&ws->locks[col], new_value, ws->row_tag[target], +1);
        if (pf_matrix_set(&ws->AT, col, target, new_value) != PF_OK)
            ws->failed = PF_NO_MEMORY;
    }
    else
        pf_matrix_remove(&ws->AT, col, target);
    pf_changes_emit(&ws->changes, PF_COL_LOCKS, col);
    if ((old == 0.0) != (new_value == 0.0))
        pf_changes_emit(&ws->changes, PF_COL_SIZE, col);
}

/* Entry (target, col) += scale * added, or zero for the eliminated column. The
 * search for it starts at offset `from` of the target; returns where the search for
 * the next, larger column starts. */
static int64_t combine_entry(PfWorkspace *ws, int32_t target, int32_t col,
                             double added, double scale, bool eliminated,
                             int64_t from)
{
    PfMatrix *A = &ws->A;
    const int64_t offset = pf_matrix_search(A, target, from, col);
    const int64_t p = A->span[target].start + offset;
    const bool present = p < A->span[target].end && A->col[p] == col;
    const double old = present ? A->val[p] : 0.0;
    const double new_value =
        eliminated ? 0.0 : pf_combine(old, scale, added, &ws->nm);
    if (old == new_value) return offset + present;
    if (new_value == 0.0)
        pf_matrix_remove_at(A, target, offset);
    else if (present)
        A->val[p] = new_value;
    else if (pf_matrix_insert_at(A, target, offset, col, new_value) != PF_OK)
    {
        ws->failed = PF_NO_MEMORY;
        return offset;
    }
    const double lo = ws->col_lo[col], hi = ws->col_hi[col];
    const PfColTag tag = ws->col_tag[col];
    if (old != 0.0)
        activity_add(&ws->act[target], pf_contribution(old, lo, hi, tag), -1);
    if (new_value != 0.0)
        activity_add(&ws->act[target], pf_contribution(new_value, lo, hi, tag), +1);
    column_changed(ws, target, col, old, new_value);
    return new_value == 0.0 ? offset : offset + 1;
}

void pf_ws_combine_by_entry(PfWorkspace *ws, int32_t target, double scale,
                            int32_t source, int32_t eliminate)
{
    const PfMatrix *A = &ws->A;
    const int64_t ls = pf_matrix_len(A, source);
    /* The eliminated column goes even when the source lacks it. It is visited in
     * its place among the source's columns, so that the columns reach the change
     * stream in the order of the merge. */
    bool lone = eliminate >= 0 && pf_matrix_find(A, source, eliminate) < 0;
    int64_t from = 0;
    for (int64_t q = 0; q < ls || lone;)
    {
        /* Read through the span: an insertion into the target may move the
         * storage. */
        const int64_t at = A->span[source].start + q;
        if (lone && (q == ls || eliminate < A->col[at]))
        {
            from = combine_entry(ws, target, eliminate, 0.0, scale, true, from);
            lone = false;
            continue;
        }
        const int32_t col = A->col[at];
        from = combine_entry(ws, target, col, A->val[at], scale, col == eliminate,
                             from);
        ++q;
    }
    pf_changes_emit(&ws->changes, PF_ROW_COEFS, target);
    pf_changes_emit(&ws->changes, PF_ROW_SIZE, target);
    activity_changed(ws, target);
}

/* One entry of the merged row, before and after. */
static void merge_entry(PfWorkspace *ws, int32_t target, int32_t col, double old,
                        double new_value)
{
    if (new_value != 0.0)
    {
        ws->merge_cols.data[ws->merge_cols.count++] = col;
        ws->merge_vals.data[ws->merge_vals.count++] = new_value;
    }
    if (old != new_value) column_changed(ws, target, col, old, new_value);
}

void pf_ws_combine_by_merge(PfWorkspace *ws, int32_t target, double scale,
                            int32_t source, int32_t eliminate)
{
    PfIntVec *cols = &ws->merge_cols;
    PfDblVec *vals = &ws->merge_vals;
    const int64_t lt = pf_matrix_len(&ws->A, target),
                  ls = pf_matrix_len(&ws->A, source);
    /* Room for the longest merged row up front: the loop below then cannot fail. */
    if (pf_int_reserve(cols, lt + ls) != PF_OK ||
        pf_dbl_reserve(vals, lt + ls) != PF_OK)
    {
        ws->failed = PF_NO_MEMORY;
        return;
    }
    cols->count = vals->count = 0;
    const int32_t *ct = pf_matrix_cols(&ws->A, target),
                  *cs = pf_matrix_cols(&ws->A, source);
    const double *vt = pf_matrix_vals(&ws->A, target),
                 *vs = pf_matrix_vals(&ws->A, source);
    int64_t p = 0, q = 0;
    while (p < lt || q < ls)
    {
        const int32_t col = q == ls || (p < lt && ct[p] < cs[q]) ? ct[p] : cs[q];
        const double old = p < lt && ct[p] == col ? vt[p++] : 0.0;
        const double added = q < ls && cs[q] == col ? vs[q++] : 0.0;
        const double combined =
            col == eliminate ? 0.0 : pf_combine(old, scale, added, &ws->nm);
        merge_entry(ws, target, col, old, combined);
    }
    if (pf_matrix_replace_row(&ws->A, target, cols->count, cols->data, vals->data) !=
        PF_OK)
        ws->failed = PF_NO_MEMORY;
    pf_ws_refresh_activity(ws, target);
    pf_changes_emit(&ws->changes, PF_ROW_COEFS, target);
    pf_changes_emit(&ws->changes, PF_ROW_SIZE, target);
    pf_changes_emit(&ws->changes, PF_ROW_ACTIVITY, target);
}

/* Whether combining entry by entry pays. Only the source's columns can change, and
 * a changed entry costs the same either way (A', locks, change stream). Entry by
 * entry adds a binary search of the target per source entry, and a bulk move of the
 * target's tail per entry gained or lost; the merge adds a step and an exact
 * activity term per target entry. Measured on rows that gain and lose entries as in
 * a substitution, the two break even near lt = 2 ls, and entry by entry is ahead
 * beyond (3x at ls = 2, lt = 64). Only the bulk moves grow with ls * lt; with up to
 * 32 source entries, entry by entry stays under a quarter of the merge on long
 * targets (measured to 65536 entries), so the cap keeps it ahead at any length. */
static bool by_entry(int64_t ls, int64_t lt)
{
    return ls <= PF_COMBINE_BY_ENTRY && 2 * ls <= lt;
}

void pf_ws_combine_rows(PfWorkspace *ws, int32_t target, double scale,
                        int32_t source, int32_t eliminate)
{
    if (source != target &&
        by_entry(pf_matrix_len(&ws->A, source), pf_matrix_len(&ws->A, target)))
        pf_ws_combine_by_entry(ws, target, scale, source, eliminate);
    else
        pf_ws_combine_by_merge(ws, target, scale, source, eliminate);
}

/* ---- Removal ------------------------------------------------------------ */

/* Q loses the rows and columns of marked columns; a column left without quadratic
 * terms becomes eligible for the linear rules. */
static void remove_from_q(PfWorkspace *ws, const int32_t *cols, int32_t count)
{
    if (ws->Q.rows == 0) return;
    for (int32_t c = 0; c < count; ++c)
    {
        const int32_t j = cols[c];
        const int32_t *partners = pf_matrix_cols(&ws->Q, j);
        for (int64_t k = 0; k < pf_matrix_len(&ws->Q, j); ++k)
        {
            const int32_t partner = partners[k];
            if (ws->mark_col[partner]) continue;
            pf_matrix_remove(&ws->Q, partner, j);
            if (pf_matrix_len(&ws->Q, partner) == 0)
            {
                ws->col_tag[partner] &= (PfColTag) ~PF_COL_IN_Q;
                pf_changes_emit(&ws->changes, PF_COL_LOCKS, partner);
            }
        }
        pf_matrix_clear_row(&ws->Q, j);
    }
}

void pf_ws_remove_cols(PfWorkspace *ws, const int32_t *cols, int32_t count,
                       PfColTag why)
{
    PfIntVec rows = {0};
    for (int32_t c = 0; c < count; ++c)
    {
        const int32_t j = cols[c];
        if (ws->mark_col[j] || !pf_ws_col_live(ws, j)) continue;
        ws->mark_col[j] = 1;
        const int32_t *ids = pf_matrix_cols(&ws->AT, j);
        const double *vals = pf_matrix_vals(&ws->AT, j);
        for (int64_t k = 0; k < pf_matrix_len(&ws->AT, j); ++k)
        {
            const int32_t i = ids[k];
            activity_add(&ws->act[i],
                         pf_contribution(vals[k], ws->col_lo[j], ws->col_hi[j],
                                         ws->col_tag[j]),
                         -1);
            if (!ws->mark_row[i])
            {
                ws->mark_row[i] = 1;
                if (pf_int_push(&rows, i) != PF_OK) ws->failed = PF_NO_MEMORY;
            }
        }
    }
    for (int64_t k = 0; k < rows.count; ++k)
    {
        const int32_t i = rows.data[k];
        pf_matrix_drop_marked(&ws->A, i, ws->mark_col);
        ws->mark_row[i] = 0;
        activity_changed(ws, i);
        pf_changes_emit(&ws->changes, PF_ROW_SIZE, i);
        pf_changes_emit(&ws->changes, PF_ROW_COEFS, i);
    }
    remove_from_q(ws, cols, count);
    for (int32_t c = 0; c < count; ++c)
    {
        const int32_t j = cols[c];
        if (!ws->mark_col[j]) continue;
        ws->mark_col[j] = 0;
        pf_matrix_clear_row(&ws->AT, j);
        ws->col_tag[j] |= why;
        --ws->live_cols;
        pf_changes_emit(&ws->changes, PF_COL_REMOVED, j);
    }
    pf_int_free(&rows);
}

void pf_ws_remove_rows(PfWorkspace *ws, const int32_t *rows, int32_t count)
{
    PfIntVec cols = {0};
    for (int32_t r = 0; r < count; ++r)
    {
        const int32_t i = rows[r];
        if (ws->mark_row[i] || !pf_ws_row_live(ws, i)) continue;
        ws->mark_row[i] = 1;
        const int32_t *ids = pf_matrix_cols(&ws->A, i);
        const double *vals = pf_matrix_vals(&ws->A, i);
        for (int64_t k = 0; k < pf_matrix_len(&ws->A, i); ++k)
        {
            const int32_t j = ids[k];
            pf_lock_update(&ws->locks[j], vals[k], ws->row_tag[i], -1);
            if (!ws->mark_col[j])
            {
                ws->mark_col[j] = 1;
                if (pf_int_push(&cols, j) != PF_OK) ws->failed = PF_NO_MEMORY;
            }
        }
    }
    for (int64_t k = 0; k < cols.count; ++k)
    {
        const int32_t j = cols.data[k];
        /* A single row is found by a search, not by a scan of the column. */
        if (count == 1)
            pf_matrix_remove(&ws->AT, j, rows[0]);
        else
            pf_matrix_drop_marked(&ws->AT, j, ws->mark_row);
        ws->mark_col[j] = 0;
        pf_changes_emit(&ws->changes, PF_COL_SIZE, j);
        pf_changes_emit(&ws->changes, PF_COL_LOCKS, j);
    }
    for (int32_t r = 0; r < count; ++r)
    {
        const int32_t i = rows[r];
        if (!ws->mark_row[i]) continue;
        ws->mark_row[i] = 0;
        pf_matrix_clear_row(&ws->A, i);
        ws->row_tag[i] |= PF_ROW_INACTIVE;
        memset(&ws->act[i], 0, sizeof(PfActivity));
        --ws->live_rows;
        pf_changes_emit(&ws->changes, PF_ROW_REMOVED, i);
    }
    pf_int_free(&cols);
}
