/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The trivial rules (PSLP's trivial explorers): columns with coinciding bounds,
 * empty rows, empty columns, and singleton rows. They run to a fixed point before
 * every level. */

#include "schedule/rule.h"

/* ---- Fixed columns ------------------------------------------------------ */

/* A column whose bounds coincide up to rounding (pf_closed). Bounds that agree only
 * within tolerance leave the column as it is: fixing it at either end would cut the
 * problem by the gap, which a row of small coefficients turns into a large move of
 * its other columns (design §11). */

static bool fixed_columns_enabled(const PfOptions *o)
{
    return o->rule_fixed_columns != 0.0;
}

static void find_fixed_columns(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    for (int64_t k = 0; k < ctx->n_cols; ++k)
    {
        const int32_t j = ctx->cols[k];
        if (pf_ws_col_live(ws, j) &&
            pf_closed(ws->col_lo[j], ws->col_hi[j], &ws->nm))
            pf_plan_fix(ctx->plans, j, ws->col_lo[j], PF_FIX_BOUNDS);
    }
}

const PfRule pf_rule_fixed_columns = {"fixed_columns", PF_TRIVIAL,
                                      PF_CHANGE(PF_COL_BOUNDS),
                                      fixed_columns_enabled, find_fixed_columns};

/* ---- Empty rows --------------------------------------------------------- */

static bool empty_rows_enabled(const PfOptions *o)
{
    return o->rule_empty_rows != 0.0;
}

static void find_empty_rows(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    for (int64_t k = 0; k < ctx->n_rows; ++k)
    {
        const int32_t i = ctx->rows[k];
        if (pf_ws_row_live(ws, i) && pf_ws_row_len(ws, i) == 0)
            pf_plan_drop_row(ctx->plans, i, PF_DROP_EMPTY, NULL);
    }
}

const PfRule pf_rule_empty_rows = {"empty_rows", PF_TRIVIAL, PF_CHANGE(PF_ROW_SIZE),
                                   empty_rows_enabled, find_empty_rows};

/* ---- Empty columns ------------------------------------------------------ */

/* Columns in no row whose objective term is their own (pf_empty_column): a change
 * of size or of quadratic terms (reported as locks) can make one. */

static bool empty_columns_enabled(const PfOptions *o)
{
    return o->rule_empty_columns != 0.0;
}

static void find_empty_columns(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    for (int64_t k = 0; k < ctx->n_cols; ++k)
    {
        const int32_t j = ctx->cols[k];
        if (pf_ws_col_live(ws, j) && pf_empty_column(ws, j))
            pf_plan_fix(ctx->plans, j, 0.0, PF_FIX_EMPTY); /* fix picks the value */
    }
}

const PfRule pf_rule_empty_columns = {
    "empty_columns", PF_TRIVIAL, PF_CHANGE(PF_COL_SIZE) | PF_CHANGE(PF_COL_LOCKS),
    empty_columns_enabled, find_empty_columns};

/* ---- Singleton rows ----------------------------------------------------- */

static bool singleton_rows_enabled(const PfOptions *o)
{
    return o->rule_singleton_rows != 0.0;
}

/* lo <= a x_j <= hi becomes bounds on x_j; the row is then redundant. */
static void find_singleton_rows(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    for (int64_t k = 0; k < ctx->n_rows; ++k)
    {
        const int32_t i = ctx->rows[k];
        if (!pf_ws_row_live(ws, i) || pf_ws_row_len(ws, i) != 1) continue;
        const int32_t j = pf_matrix_cols(&ws->A, i)[0];
        const double a = pf_matrix_vals(&ws->A, i)[0];
        const double from_lo = ws->row_lo[i] / a, from_hi = ws->row_hi[i] / a;
        const double lower = a > 0.0 ? from_lo : from_hi;
        const double upper = a > 0.0 ? from_hi : from_lo;
        pf_plan_begin(ctx->plans);
        if (pf_finite(lower) && lower > ws->col_lo[j])
            pf_plan_bound(ctx->plans, j, PF_LOWER, lower, i);
        if (pf_finite(upper) && upper < ws->col_hi[j])
            pf_plan_bound(ctx->plans, j, PF_UPPER, upper, i);
        pf_plan_drop_row(ctx->plans, i, PF_DROP_REDUNDANT, NULL);
        pf_plan_end(ctx->plans);
    }
}

/* A coordinate that leaves a cone becomes a column a bound may take; its rows are
 * reported as changed in their coefficients (design §6.5). Without cones every
 * change of coefficients comes with one of size, so nothing else changes. */
const PfRule pf_rule_singleton_rows = {
    "singleton_rows", PF_TRIVIAL,
    PF_CHANGE(PF_ROW_SIZE) | PF_CHANGE(PF_ROW_SIDES) | PF_CHANGE(PF_ROW_COEFS),
    singleton_rows_enabled, find_singleton_rows};
