/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The trivial rules (PSLP's trivial explorers): columns with coinciding bounds,
 * empty rows, empty columns, and singleton rows. They run to a fixed point before
 * every level. */

#include "schedule/rule.h"

/* ---- Fixed columns ------------------------------------------------------ */

/* A column whose bounds coincide up to rounding (sp_closed). Bounds that agree only
 * within tolerance leave the column as it is: fixing it at either end would cut the
 * problem by the gap, which a row of small coefficients turns into a large move of
 * its other columns (design §11). */

static bool fixed_columns_enabled(const SpOptions *o)
{
    return o->rule_fixed_columns != 0.0;
}

static void find_fixed_columns(const SpContext *ctx)
{
    const SpWorkspace *ws = ctx->ws;
    for (int64_t k = 0; k < ctx->n_cols; ++k)
    {
        const int32_t j = ctx->cols[k];
        if (sp_ws_col_live(ws, j) &&
            sp_closed(ws->col_lo[j], ws->col_hi[j], &ws->nm))
            sp_plan_fix(ctx->plans, j, ws->col_lo[j], SP_FIX_BOUNDS);
    }
}

const SpRule sp_rule_fixed_columns = {"fixed_columns", SP_TRIVIAL,
                                      SP_CHANGE(SP_COL_BOUNDS),
                                      fixed_columns_enabled, find_fixed_columns};

/* ---- Empty rows --------------------------------------------------------- */

static bool empty_rows_enabled(const SpOptions *o)
{
    return o->rule_empty_rows != 0.0;
}

static void find_empty_rows(const SpContext *ctx)
{
    const SpWorkspace *ws = ctx->ws;
    for (int64_t k = 0; k < ctx->n_rows; ++k)
    {
        const int32_t i = ctx->rows[k];
        if (sp_ws_row_live(ws, i) && sp_ws_row_len(ws, i) == 0)
            sp_plan_drop_row(ctx->plans, i, SP_DROP_EMPTY, NULL);
    }
}

const SpRule sp_rule_empty_rows = {"empty_rows", SP_TRIVIAL, SP_CHANGE(SP_ROW_SIZE),
                                   empty_rows_enabled, find_empty_rows};

/* ---- Empty columns ------------------------------------------------------ */

/* Columns in no row whose objective term is their own (sp_empty_column): a change
 * of size or of quadratic terms (reported as locks) can make one. */

static bool empty_columns_enabled(const SpOptions *o)
{
    return o->rule_empty_columns != 0.0;
}

static void find_empty_columns(const SpContext *ctx)
{
    const SpWorkspace *ws = ctx->ws;
    for (int64_t k = 0; k < ctx->n_cols; ++k)
    {
        const int32_t j = ctx->cols[k];
        if (sp_ws_col_live(ws, j) && sp_empty_column(ws, j))
            sp_plan_fix(ctx->plans, j, 0.0, SP_FIX_EMPTY); /* fix picks the value */
    }
}

const SpRule sp_rule_empty_columns = {
    "empty_columns", SP_TRIVIAL, SP_CHANGE(SP_COL_SIZE) | SP_CHANGE(SP_COL_LOCKS),
    empty_columns_enabled, find_empty_columns};

/* ---- Singleton rows ----------------------------------------------------- */

static bool singleton_rows_enabled(const SpOptions *o)
{
    return o->rule_singleton_rows != 0.0;
}

/* lo <= a x_j <= hi becomes bounds on x_j; the row is then redundant. */
static void find_singleton_rows(const SpContext *ctx)
{
    const SpWorkspace *ws = ctx->ws;
    for (int64_t k = 0; k < ctx->n_rows; ++k)
    {
        const int32_t i = ctx->rows[k];
        if (!sp_ws_row_live(ws, i) || sp_ws_row_len(ws, i) != 1) continue;
        const int32_t j = sp_matrix_cols(&ws->A, i)[0];
        const double a = sp_matrix_vals(&ws->A, i)[0];
        const double from_lo = ws->row_lo[i] / a, from_hi = ws->row_hi[i] / a;
        const double lower = a > 0.0 ? from_lo : from_hi;
        const double upper = a > 0.0 ? from_hi : from_lo;
        sp_plan_begin(ctx->plans);
        if (sp_finite(lower) && lower > ws->col_lo[j])
            sp_plan_bound(ctx->plans, j, SP_LOWER, lower, i);
        if (sp_finite(upper) && upper < ws->col_hi[j])
            sp_plan_bound(ctx->plans, j, SP_UPPER, upper, i);
        sp_plan_drop_row(ctx->plans, i, SP_DROP_REDUNDANT, NULL);
        sp_plan_end(ctx->plans);
    }
}

/* A coordinate that leaves a cone becomes a column a bound may take; its rows are
 * reported as changed in their coefficients (design §6.5). Without cones every
 * change of coefficients comes with one of size, so nothing else changes. */
const SpRule sp_rule_singleton_rows = {
    "singleton_rows", SP_TRIVIAL,
    SP_CHANGE(SP_ROW_SIZE) | SP_CHANGE(SP_ROW_SIDES) | SP_CHANGE(SP_ROW_COEFS),
    singleton_rows_enabled, find_singleton_rows};
