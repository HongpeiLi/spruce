/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Singleton columns of inequality rows (PSLP's free column singletons and its
 * equality-to-inequality case for column singletons).
 *
 * A linear column with one entry, in an inequality row, whose cost settles a side of
 * the row: the cost pushes the row toward one side, and the row meets that side
 * before the bound of the column that way, because the row implies that bound or
 * the bound is infinite. Some optimum then has the row at that side, and
 * sp_substitute eliminates the column through it; the row keeps, as one side, the
 * bound of the column that it does not imply, or goes. With a zero cost either side
 * serves whose bound the row implies. Columns whose cost and locks let them move to
 * a bound or to infinity belong to dual fixing.
 *
 * Every column of a row that qualifies gets a plan; the commit checks the later ones
 * against what the earlier ones left of the row.
 *
 * Candidates: columns whose size, cost or locks changed (a column that leaves Q
 * reports a change of locks), and rows whose sides, coefficients or activity changed
 * (the activity decides whether the row implies a bound of its column). */

#include "schedule/rule.h"

static bool enabled(const SpOptions *o)
{
    return o->rule_singleton_inequalities != 0.0;
}

/* The singleton columns of inequality row i whose pivot sp_substitute accepts and
 * whose cost settles a side. */
static void plan_row(const SpContext *ctx, int32_t i)
{
    const SpWorkspace *ws = ctx->ws;
    if (!sp_ws_row_live(ws, i) || (ws->row_tag[i] & SP_ROW_EQ)) return;
    const int64_t len = sp_ws_row_len(ws, i);
    const int32_t *cols = sp_matrix_cols(&ws->A, i);
    const double *vals = sp_matrix_vals(&ws->A, i);
    double largest = 0.0;
    for (int64_t p = 0; p < len; ++p) largest = sp_max(largest, fabs(vals[p]));
    for (int64_t p = 0; p < len && len >= 2; ++p)
        if (sp_ws_col_len(ws, cols[p]) == 1 &&
            (fabs(vals[p]) >= ws->nm.pivot * largest ||
             (sp_unreceived_singleton(ws, cols[p]) &&
              sp_unreceived_pivot(ws, cols[p], vals[p], largest))) &&
            sp_substitute_settles_side(ws, cols[p], i))
            sp_plan_substitute(ctx->plans, cols[p], i, 0);
}

static void find(const SpContext *ctx)
{
    SpIntVec rows = {0};
    if (sp_rows_of_singletons(ctx, &rows) != SP_OK) ctx->plans->failed = true;
    for (int64_t k = 0; k < rows.count; ++k) plan_row(ctx, rows.data[k]);
    sp_int_free(&rows);
}

const SpRule sp_rule_singleton_inequalities = {
    "singleton_inequalities", SP_FAST,
    SP_CHANGE(SP_COL_SIZE) | SP_CHANGE(SP_COL_COST) | SP_CHANGE(SP_COL_LOCKS) |
        SP_CHANGE(SP_ROW_SIDES) | SP_CHANGE(SP_ROW_COEFS) |
        SP_CHANGE(SP_ROW_ACTIVITY),
    enabled, find};
