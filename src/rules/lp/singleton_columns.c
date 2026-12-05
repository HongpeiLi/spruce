/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Singleton columns (PSLP's StonCols): linear columns with one entry.
 *
 * In an equality row the column is substituted through the row (pf_substitute): the
 * row keeps the column's finite bounds as sides, moves them to the other column of a
 * doubleton, or disappears when the column is free. When the column is implied free
 * from one side (the row and the bounds of its other columns imply that bound), the
 * activity of what is left of the row implies the side that bound becomes, and the
 * same plan relaxes it; a row whose two sides are implied is dropped. This is PSLP's
 * equality-to-inequality and deleted-row outcome. One column per row: after the
 * first substitution the row is gone or no longer an equality.
 *
 * Skipped: singleton columns in inequality rows. When such a column is implied free,
 * PSLP makes the row an equality at the side the column's cost pushes it to and then
 * substitutes; that keeps an optimum by a dual argument no primitive accepts yet.
 * The cases without such an argument (a column whose cost and locks let it move to a
 * bound or to infinity) belong to dual fixing.
 *
 * Candidates: columns whose size changed or that became linear (a column that leaves
 * Q reports a change of locks), and rows whose sides or coefficients changed (a row
 * becomes an equality, or loses the largest entry, which pivots are measured by). */

#include "schedule/rule.h"

#include <stdlib.h>

static bool enabled(const PfOptions *o)
{
    return o->rule_singleton_columns != 0.0;
}

static bool is_equality(const PfWorkspace *ws, int32_t i)
{
    return pf_ws_row_live(ws, i) && (ws->row_tag[i] & PF_ROW_EQ) &&
           pf_finite(ws->row_lo[i]);
}

/* What is left of equality row i once its singleton column x_j, with coefficient a,
 * is substituted: the sides b - a u_j and b - a l_j, and whether the activity of the
 * other columns implies each of them (an infinite side counts as implied). */
typedef struct
{
    double lo, hi;
    bool lower_implied, upper_implied;
} Remainder;

static Remainder remainder_of(const PfWorkspace *ws, int32_t i, int32_t j, double a)
{
    const double b = ws->row_lo[i], l = ws->col_lo[j], u = ws->col_hi[j];
    const double at_lower = pf_finite(l) ? b - a * l : (a > 0.0 ? PF_INF : -PF_INF);
    const double at_upper = pf_finite(u) ? b - a * u : (a > 0.0 ? -PF_INF : PF_INF);
    Remainder r;
    r.lo = a > 0.0 ? at_upper : at_lower;
    r.hi = a > 0.0 ? at_lower : at_upper;
    r.lower_implied = !pf_finite(r.lo) ||
                      pf_ge(pf_ws_min_activity_without(ws, i, j, a), r.lo, &ws->nm);
    r.upper_implied = !pf_finite(r.hi) ||
                      pf_le(pf_ws_max_activity_without(ws, i, j, a), r.hi, &ws->nm);
    return r;
}

static int sides_left(const Remainder *r)
{
    return !r->lower_implied + !r->upper_implied;
}

/* The singleton column of equality row i to substitute, or -1: among the linear
 * ones whose pivot pf_substitute accepts, the one that leaves the fewest sides, then
 * the one with the largest pivot. */
static int32_t choose(const PfWorkspace *ws, int32_t i, Remainder *best)
{
    const int64_t len = pf_ws_row_len(ws, i);
    const int32_t *cols = pf_matrix_cols(&ws->A, i);
    const double *vals = pf_matrix_vals(&ws->A, i);
    double largest = 0.0, pivot = 0.0;
    for (int64_t p = 0; p < len; ++p) largest = fmax(largest, fabs(vals[p]));
    int32_t chosen = -1;
    for (int64_t p = 0; p < len; ++p)
    {
        const int32_t j = cols[p];
        if (pf_ws_col_len(ws, j) != 1 || !pf_col_linear(ws->col_tag[j]) ||
            fabs(vals[p]) < ws->nm.pivot * largest)
            continue;
        const Remainder r = remainder_of(ws, i, j, vals[p]);
        const int left = sides_left(&r),
                  best_left = chosen < 0 ? 3 : sides_left(best);
        if (left > best_left || (left == best_left && fabs(vals[p]) <= pivot))
            continue;
        chosen = j;
        pivot = fabs(vals[p]);
        *best = r;
    }
    return chosen;
}

/* Whether row i outlives the substitution of x_j (pf_substitute's SUB_KEPT). */
static bool row_stays(const PfWorkspace *ws, int32_t i, int32_t j)
{
    if (!pf_finite(ws->col_lo[j]) && !pf_finite(ws->col_hi[j])) return false;
    if (pf_ws_row_len(ws, i) > 2) return true;
    const int32_t *cols = pf_matrix_cols(&ws->A, i);
    return ws->col_tag[cols[0] == j ? cols[1] : cols[0]] & PF_COL_IN_CONE;
}

static void plan_row(const PfContext *ctx, int32_t i)
{
    const PfWorkspace *ws = ctx->ws;
    if (!is_equality(ws, i) || pf_ws_row_len(ws, i) < 2) return;
    Remainder r;
    const int32_t j = choose(ws, i, &r);
    if (j < 0) return;
    const bool stays = row_stays(ws, i, j);
    pf_plan_begin(ctx->plans);
    pf_plan_substitute(ctx->plans, j, i);
    if (stays && r.lower_implied && r.upper_implied)
        pf_plan_drop_row(ctx->plans, i, PF_DROP_REDUNDANT, -1, 0.0);
    else if (stays && pf_finite(r.lo) && r.lower_implied)
        pf_plan_side(ctx->plans, i, PF_LOWER, -PF_INF, -1, 0.0);
    else if (stays && pf_finite(r.hi) && r.upper_implied)
        pf_plan_side(ctx->plans, i, PF_UPPER, PF_INF, -1, 0.0);
    pf_plan_end(ctx->plans);
}

static int compare_ids(const void *a, const void *b)
{
    const int32_t x = *(const int32_t *) a, y = *(const int32_t *) b;
    return (x > y) - (x < y);
}

/* The rows to look at, each once: those of the candidate singleton columns and the
 * candidate rows. */
static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    PfIntVec rows = {0};
    if (pf_int_reserve(&rows, ctx->n_rows + ctx->n_cols) != PF_OK)
    {
        ctx->plans->failed = true;
        return;
    }
    for (int64_t k = 0; k < ctx->n_cols; ++k)
    {
        const int32_t j = ctx->cols[k];
        if (pf_ws_col_live(ws, j) && pf_ws_col_len(ws, j) == 1)
            rows.data[rows.count++] = pf_matrix_cols(&ws->AT, j)[0];
    }
    for (int64_t k = 0; k < ctx->n_rows; ++k) rows.data[rows.count++] = ctx->rows[k];
    if (rows.count > 1)
        qsort(rows.data, (size_t) rows.count, sizeof(int32_t), compare_ids);
    for (int64_t k = 0; k < rows.count; ++k)
        if (k == 0 || rows.data[k] != rows.data[k - 1]) plan_row(ctx, rows.data[k]);
    pf_int_free(&rows);
}

const PfRule pf_rule_singleton_columns = {
    "singleton_columns", PF_FAST,
    PF_CHANGE(PF_COL_SIZE) | PF_CHANGE(PF_COL_LOCKS) | PF_CHANGE(PF_ROW_SIDES) |
        PF_CHANGE(PF_ROW_COEFS),
    enabled, find};
