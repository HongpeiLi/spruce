/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The maintenance functions of the workspace: the only code that changes its state
 * (design §6.5). Each one changes one line, a row or a column, in one pass over it:
 * an entry it removes leaves the crossing line through its twin in constant time,
 * an entry it adds joins the end of both lines, and each activity it affects is
 * updated once. Each leaves A and A' consistent, activities and locks current, and
 * every change reported to the subscribers. */

#include "maintain.h"

#include <stdlib.h>
#include <string.h>

/* ---- Activities --------------------------------------------------------- */

PfActivity pf_line_activity(const PfWorkspace *ws, const PfMatrix *M, int32_t i)
{
    PfActivity act = {0.0, 0.0, 0, 0, 0};
    PfAcc min = pf_acc(0.0), max = pf_acc(0.0);
    const int32_t *cols = pf_matrix_cols(M, i);
    const double *vals = pf_matrix_vals(M, i);
    for (int64_t k = 0; k < pf_matrix_len(M, i); ++k)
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

void pf_ws_refresh_affine_activity(PfWorkspace *ws, int32_t r)
{
    ws->g_act[r] = pf_affine_activity_exact(ws, r);
}

/* Called once per row after incremental updates of `updates` entries: bounds the
 * drift and reports the change. A row is recomputed after as many updates as it
 * has entries (at least PF_ACTIVITY_REFRESH), so the recomputation costs a
 * constant per update even on a dense row that every column touches, and the
 * drift stays within a small multiple of the rounding of one recomputation. */
static void activity_changed(PfWorkspace *ws, int32_t i, int64_t updates)
{
    const int64_t length = pf_matrix_len(&ws->A, i);
    const int64_t total = ws->act[i].updates + updates;
    if (total >= (length > PF_ACTIVITY_REFRESH ? length : PF_ACTIVITY_REFRESH))
        pf_ws_refresh_activity(ws, i);
    else
        ws->act[i].updates = (int32_t) total;
    pf_changes_emit(&ws->changes, PF_ROW_ACTIVITY, i);
}

void pf_affine_activity_changed(PfWorkspace *ws, int32_t r, int64_t updates)
{
    const int64_t length = pf_matrix_len(&ws->G, r);
    const int64_t total = ws->g_act[r].updates + updates;
    if (total >= (length > PF_ACTIVITY_REFRESH ? length : PF_ACTIVITY_REFRESH))
        pf_ws_refresh_affine_activity(ws, r);
    else
        ws->g_act[r].updates = (int32_t) total;
    pf_changes_emit(&ws->changes, PF_AFFINE_ACTIVITY, r);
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

void pf_ws_set_bounds(PfWorkspace *ws, int32_t j, double lo, double hi)
{
    const double old_lo = ws->col_lo[j], old_hi = ws->col_hi[j];
    const PfColTag tag = ws->col_tag[j];
    const PfColTag new_tag =
        (PfColTag) ((tag & ~PF_BOUND_TAGS) | pf_col_bound_tags(lo, hi, &ws->nm));
    /* Stored first, so that an activity recomputed exactly sees the new bounds. */
    ws->col_lo[j] = lo;
    ws->col_hi[j] = hi;
    ws->col_tag[j] = new_tag;
    const int32_t *rows = pf_matrix_cols(&ws->AT, j);
    const double *vals = pf_matrix_vals(&ws->AT, j);
    for (int64_t k = 0; k < pf_matrix_len(&ws->AT, j); ++k)
    {
        PfActivity *act = &ws->act[rows[k]];
        pf_activity_add(act, pf_contribution(vals[k], old_lo, old_hi, tag), -1);
        pf_activity_add(act, pf_contribution(vals[k], lo, hi, new_tag), +1);
        activity_changed(ws, rows[k], 1);
    }
    for (int64_t k = 0; k < pf_ws_col_affine_len(ws, j); ++k)
    {
        const int32_t r = pf_matrix_cols(&ws->GT, j)[k];
        const double g = pf_matrix_vals(&ws->GT, j)[k];
        pf_activity_add(&ws->g_act[r], pf_contribution(g, old_lo, old_hi, tag), -1);
        pf_activity_add(&ws->g_act[r], pf_contribution(g, lo, hi, new_tag), +1);
        pf_affine_activity_changed(ws, r, 1);
    }
    pf_changes_emit(&ws->changes, PF_COL_BOUNDS, j);
}

void pf_ws_set_bound(PfWorkspace *ws, int32_t j, PfSide side, double value)
{
    pf_ws_set_bounds(ws, j, side == PF_LOWER ? value : ws->col_lo[j],
                     side == PF_UPPER ? value : ws->col_hi[j]);
}

void pf_ws_set_sides(PfWorkspace *ws, int32_t i, double lo, double hi)
{
    const PfRowTag tag = ws->row_tag[i];
    const PfRowTag new_tag =
        (PfRowTag) ((tag & ~PF_SIDE_TAGS) | pf_row_tags(lo, hi));
    ws->row_lo[i] = lo;
    ws->row_hi[i] = hi;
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

void pf_ws_set_side(PfWorkspace *ws, int32_t i, PfSide side, double value)
{
    pf_ws_set_sides(ws, i, side == PF_LOWER ? value : ws->row_lo[i],
                    side == PF_UPPER ? value : ws->row_hi[i]);
}

/* A free row has nothing to move and reports nothing. */
void pf_ws_shift_sides(PfWorkspace *ws, int32_t i, double delta)
{
    const double lo = ws->row_lo[i], hi = ws->row_hi[i];
    if (!pf_finite(lo) && !pf_finite(hi)) return;
    pf_ws_set_sides(ws, i, pf_finite(lo) ? lo + delta : lo,
                    pf_finite(hi) ? hi + delta : hi);
}

void pf_ws_add_cost(PfWorkspace *ws, int32_t j, double delta)
{
    ws->c[j] = pf_combine(ws->c[j], 1.0, delta, &ws->nm);
    pf_changes_emit(&ws->changes, PF_COL_COST, j);
}

/* ---- Coefficients ------------------------------------------------------- */

/* Entry (i, col), at offset k of row i (-1: absent), becomes `value`; either of the
 * two values may be zero. A, A', the activity of row i (unreported) and the locks
 * of the column follow, and the column is reported. `map`, unless NULL, holds row
 * i scattered and follows it: the row's last entry takes the place of a removed
 * one, and an added one comes last. Returns whether the entry changed. */
static bool set_entry(PfWorkspace *ws, int32_t i, int32_t col, int64_t k,
                      double value, int32_t *map)
{
    PfMatrix *A = &ws->A;
    const int64_t p = A->span[i].start + k;
    const double old = k >= 0 ? A->val[p] : 0.0;
    if (old == value) return false;
    if (value == 0.0)
    {
        if (map)
        {
            map[A->col[A->span[i].end - 1]] = (int32_t) k;
            map[col] = -1;
        }
        pf_matrix_remove(A, &ws->AT, i, p);
    }
    else if (k >= 0)
        pf_matrix_update(A, &ws->AT, p, value);
    else if (pf_matrix_insert(A, &ws->AT, i, col, value) != PF_OK)
    {
        ws->failed = PF_NO_MEMORY;
        return false;
    }
    else if (map)
        map[col] = (int32_t) (pf_matrix_len(A, i) - 1);
    const double lo = ws->col_lo[col], hi = ws->col_hi[col];
    const PfColTag tag = ws->col_tag[col];
    if (old != 0.0)
    {
        pf_activity_add(&ws->act[i], pf_contribution(old, lo, hi, tag), -1);
        pf_lock_update(&ws->locks[col], old, ws->row_tag[i], -1);
    }
    if (value != 0.0)
    {
        pf_activity_add(&ws->act[i], pf_contribution(value, lo, hi, tag), +1);
        pf_lock_update(&ws->locks[col], value, ws->row_tag[i], +1);
    }
    pf_cone_entry_add(ws, false, i, col, tag, (value != 0.0) - (old != 0.0));
    pf_changes_emit(&ws->changes, PF_COL_LOCKS, col);
    if ((old == 0.0) != (value == 0.0))
        pf_changes_emit(&ws->changes, PF_COL_SIZE, col);
    return true;
}

void pf_ws_set_coef(PfWorkspace *ws, int32_t i, int32_t j, double value)
{
    const int64_t p = pf_matrix_find(&ws->A, &ws->AT, i, j);
    const double old = p < 0 ? 0.0 : ws->A.val[p];
    if (!set_entry(ws, i, j, p < 0 ? -1 : p - ws->A.span[i].start, value, NULL))
        return;
    activity_changed(ws, i, 1);
    pf_coefs_changed(ws, i);
    if ((old == 0.0) != (value == 0.0))
        pf_changes_emit(&ws->changes, PF_ROW_SIZE, i);
}

/* A combination into row `target`, which finds the target's entries through `map`,
 * the target scattered, or without one through the shorter of the target and each
 * column. */
typedef struct
{
    PfWorkspace *ws;
    int32_t target;
    double scale;
    int32_t *map;
    int64_t updates; /* entries changed */
} Combination;

/* Entry (target, col) += scale * added, or zero for the eliminated column. */
static void combine_entry(Combination *c, int32_t col, double added, bool eliminated)
{
    PfWorkspace *ws = c->ws;
    int64_t k;
    if (c->map)
        k = c->map[col];
    else
    {
        const int64_t p = pf_matrix_find(&ws->A, &ws->AT, c->target, col);
        k = p < 0 ? -1 : p - ws->A.span[c->target].start;
    }
    const double old = k >= 0 ? ws->A.val[ws->A.span[c->target].start + k] : 0.0;
    const double value =
        eliminated ? 0.0 : pf_combine(old, c->scale, added, &ws->nm);
    c->updates += set_entry(ws, c->target, col, k, value, c->map);
}

void pf_ws_combine_with(PfWorkspace *ws, int32_t target, double scale,
                        int32_t source, int32_t eliminate, bool by_map)
{
    Combination c = {ws, target, scale, by_map ? ws->scatter : NULL, 0};
    if (c.map) pf_matrix_scatter(&ws->A, target, c.map);
    bool eliminated = false;
    for (int64_t q = 0; q < pf_ws_row_len(ws, source); ++q)
    {
        /* Through the span: an insertion into the target may repack the storage. */
        const int64_t at = ws->A.span[source].start + q;
        const int32_t col = ws->A.col[at];
        eliminated = eliminated || col == eliminate;
        combine_entry(&c, col, ws->A.val[at], col == eliminate);
    }
    /* The eliminated column goes even when the source lacks it. */
    if (eliminate >= 0 && !eliminated) combine_entry(&c, eliminate, 0.0, true);
    if (c.map) pf_matrix_gather(&ws->A, target, c.map);
    pf_coefs_changed(ws, target);
    pf_changes_emit(&ws->changes, PF_ROW_SIZE, target);
    activity_changed(ws, target, c.updates);
}

/* Whether a position map finds the target's entries more cheaply: scattering the
 * target and gathering it back cost a pass over it each, while finding the entry
 * of a column otherwise scans the shorter of the target and the column. */
static bool by_map(const PfWorkspace *ws, int32_t target, int32_t source)
{
    const int64_t lt = pf_ws_row_len(ws, target), budget = 2 * lt;
    const int32_t *cols = pf_matrix_cols(&ws->A, source);
    int64_t scans = 0;
    for (int64_t k = 0; k < pf_ws_row_len(ws, source) && scans <= budget; ++k)
    {
        const int64_t lc = pf_ws_col_len(ws, cols[k]);
        scans += lc < lt ? lc : lt;
    }
    return scans > budget;
}

void pf_ws_combine_rows(PfWorkspace *ws, int32_t target, double scale,
                        int32_t source, int32_t eliminate)
{
    pf_ws_combine_with(ws, target, scale, source, eliminate,
                       by_map(ws, target, source));
}

/* The entry of column `col` in the target, as combine_entry finds it. */
static double target_entry(const Combination *c, int32_t col)
{
    const PfWorkspace *ws = c->ws;
    if (c->map)
    {
        const int32_t k = c->map[col];
        return k >= 0 ? ws->A.val[ws->A.span[c->target].start + k] : 0.0;
    }
    return pf_ws_coef(ws, c->target, col);
}

int64_t pf_ws_combine_fill(PfWorkspace *ws, int32_t target, double scale,
                           int32_t source, int32_t eliminate, PfWritten *written)
{
    Combination c = {ws, target, scale,
                     by_map(ws, target, source) ? ws->scatter : NULL, 0};
    if (c.map) pf_matrix_scatter(&ws->A, target, c.map);
    const int32_t *cols = pf_matrix_cols(&ws->A, source);
    const double *vals = pf_matrix_vals(&ws->A, source);
    int64_t fill = 0;
    bool eliminated = false;
    for (int64_t q = 0; q < pf_ws_row_len(ws, source); ++q)
    {
        const double old = target_entry(&c, cols[q]);
        const double value =
            cols[q] == eliminate ? 0.0 : pf_combine(old, scale, vals[q], &ws->nm);
        eliminated = eliminated || cols[q] == eliminate;
        fill += (value != 0.0) - (old != 0.0);
        if (written && value != 0.0 && value != old)
        {
            written->smallest = pf_min(written->smallest, fabs(value));
            written->largest = pf_max(written->largest, fabs(value));
        }
    }
    if (eliminate >= 0 && !eliminated) fill -= target_entry(&c, eliminate) != 0.0;
    if (c.map) pf_matrix_gather(&ws->A, target, c.map);
    const double *vals_t = pf_matrix_vals(&ws->A, target);
    for (int64_t k = 0; written && k < pf_ws_row_len(ws, target); ++k)
        written->largest = pf_max(written->largest, fabs(vals_t[k]));
    return fill;
}

/* ---- Removal ------------------------------------------------------------ */

/* Q loses the row and the column of column j. Each partner's quadratic terms change
 * (a change of locks, design §6.3); one left without them becomes linear. */
static void remove_from_q(PfWorkspace *ws, int32_t j)
{
    if (ws->Q.rows == 0) return;
    const PfSpan span = ws->Q.span[j];
    for (int64_t p = span.start; p < span.end; ++p)
    {
        const int32_t partner = ws->Q.col[p];
        if (partner == j) continue;
        pf_matrix_remove_twin(&ws->Q, &ws->Q, p);
        if (pf_matrix_len(&ws->Q, partner) == 0)
            ws->col_tag[partner] &= (PfColTag) ~PF_COL_IN_Q;
        pf_changes_emit(&ws->changes, PF_COL_LOCKS, partner);
    }
    pf_matrix_clear_row(&ws->Q, j);
}

/* R loses column j. Its rows are not watched, and the other columns keep their
 * terms. */
static void remove_from_factor(PfWorkspace *ws, int32_t j)
{
    if (ws->R.rows == 0) return;
    const PfSpan span = ws->RT.span[j];
    for (int64_t q = span.start; q < span.end; ++q)
        pf_matrix_remove_twin(&ws->RT, &ws->R, q);
    pf_matrix_clear_row(&ws->RT, j);
}

/* G loses column j: its entries leave the activities of their rows, with the
 * current bounds of x_j, and the rows are reported. */
static void remove_from_affine(PfWorkspace *ws, int32_t j, double lo, double hi,
                               PfColTag tag)
{
    if (ws->GT.rows == 0) return;
    const PfSpan span = ws->GT.span[j];
    for (int64_t q = span.start; q < span.end; ++q)
    {
        const int32_t r = ws->GT.col[q];
        pf_activity_add(&ws->g_act[r], pf_contribution(ws->GT.val[q], lo, hi, tag),
                        -1);
        pf_matrix_remove_twin(&ws->GT, &ws->G, q);
        pf_affine_activity_changed(ws, r, 1);
        pf_affine_coefs_changed(ws, r);
    }
    pf_matrix_clear_row(&ws->GT, j);
}

void pf_ws_remove_col(PfWorkspace *ws, int32_t j, PfColTag why)
{
    if (!pf_ws_col_live(ws, j)) return;
    const double lo = ws->col_lo[j], hi = ws->col_hi[j];
    const PfColTag tag = ws->col_tag[j];
    if (tag & PF_COL_IN_CONE) pf_cone_entries_col(ws, j, -1);
    const PfSpan span = ws->AT.span[j];
    for (int64_t q = span.start; q < span.end; ++q)
    {
        const int32_t i = ws->AT.col[q];
        pf_activity_add(&ws->act[i], pf_contribution(ws->AT.val[q], lo, hi, tag),
                        -1);
        pf_matrix_remove_twin(&ws->AT, &ws->A, q);
        activity_changed(ws, i, 1);
        pf_changes_emit(&ws->changes, PF_ROW_SIZE, i);
        pf_coefs_changed(ws, i);
    }
    remove_from_q(ws, j);
    remove_from_factor(ws, j);
    remove_from_affine(ws, j, lo, hi, tag);
    pf_matrix_clear_row(&ws->AT, j);
    ws->col_tag[j] |= why;
    --ws->live_cols;
    pf_changes_emit(&ws->changes, PF_COL_REMOVED, j);
}

void pf_ws_remove_row(PfWorkspace *ws, int32_t i)
{
    if (!pf_ws_row_live(ws, i)) return;
    const PfSpan span = ws->A.span[i];
    for (int64_t p = span.start; p < span.end; ++p)
    {
        const int32_t j = ws->A.col[p];
        pf_lock_update(&ws->locks[j], ws->A.val[p], ws->row_tag[i], -1);
        pf_matrix_remove_twin(&ws->A, &ws->AT, p);
        pf_changes_emit(&ws->changes, PF_COL_SIZE, j);
        pf_changes_emit(&ws->changes, PF_COL_LOCKS, j);
    }
    pf_matrix_clear_row(&ws->A, i);
    ws->row_tag[i] |= PF_ROW_INACTIVE;
    memset(&ws->act[i], 0, sizeof(PfActivity));
    if (ws->cone_entries) ws->cone_entries[i] = (PfConeEntries){0, 0};
    --ws->live_rows;
    pf_changes_emit(&ws->changes, PF_ROW_REMOVED, i);
}

/* ---- Generated rows ----------------------------------------------------- */

/* Room for row ws->m in the row vectors and in the position map, which covers the
 * rows as well as the columns and the rows of G. The room doubles; a realloc that
 * fails leaves its vector as it was. */
static bool room_for_row(PfWorkspace *ws)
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
    PfRowTag *tag = realloc(ws->row_tag, rows * sizeof(PfRowTag));
    if (tag) ws->row_tag = tag;
    PfActivity *act = realloc(ws->act, rows * sizeof(PfActivity));
    if (act) ws->act = act;
    uint32_t *epoch = realloc(ws->epoch, rows * sizeof(uint32_t));
    if (epoch) ws->epoch = epoch;
    if (!lo || !hi || !tag || !act || !epoch) return false;
    if (ws->cone_entries)
    {
        PfConeEntries *count =
            realloc(ws->cone_entries, rows * sizeof(PfConeEntries));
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

int32_t pf_ws_add_row(PfWorkspace *ws, double lo, double hi, int64_t len,
                      const int32_t *cols, const double *vals)
{
    int32_t i = -1;
    if (!room_for_row(ws) || pf_matrix_add_rows(&ws->A, &ws->AT, 1, &i) != PF_OK)
    {
        ws->failed = PF_NO_MEMORY;
        return -1;
    }
    ws->m = i + 1;
    ++ws->live_rows;
    ws->row_lo[i] = lo;
    ws->row_hi[i] = hi;
    ws->row_tag[i] = (PfRowTag) (pf_row_tags(lo, hi) | PF_ROW_GENERATED);
    if (pf_matrix_reserve(&ws->A, i, len) != PF_OK) ws->failed = PF_NO_MEMORY;
    for (int64_t k = 0; k < len && !ws->failed; ++k)
    {
        if (pf_matrix_insert(&ws->A, &ws->AT, i, cols[k], vals[k]) != PF_OK)
        {
            ws->failed = PF_NO_MEMORY;
            break;
        }
        pf_lock_update(&ws->locks[cols[k]], vals[k], ws->row_tag[i], +1);
        pf_changes_emit(&ws->changes, PF_COL_SIZE, cols[k]);
        pf_changes_emit(&ws->changes, PF_COL_LOCKS, cols[k]);
    }
    ws->act[i] = pf_activity_exact(ws, i);
    if (ws->cone_entries) ws->cone_entries[i] = pf_cone_entries_exact(ws, false, i);
    ws->epoch[i] = 0;
    pf_changes_emit(&ws->changes, PF_ROW_SIZE, i);
    pf_coefs_changed(ws, i);
    pf_changes_emit(&ws->changes, PF_ROW_SIDES, i);
    pf_changes_emit(&ws->changes, PF_ROW_ACTIVITY, i);
    return i;
}
