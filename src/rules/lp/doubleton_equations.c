/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Doubleton equations: equality rows a_p x_p + a_q x_q = b; and doubleton
 * inequalities, which one of their columns makes such equations (sp_settle).
 *
 * One of the columns is substituted through the row (sp_substitute): its bounds move
 * to the other column and the row disappears. The eliminated column must be
 * substitutable and pass the pivot and growth tests of the primitive. Among those,
 * the column with fewer entries goes: its fill is its entries in rows without the
 * other column, and since the rows the two columns share count for both, the shorter
 * column always fills less (a singleton column fills nothing). Ties go to the larger
 * pivot, then to the lower column, whatever the order of the row's entries. A column
 * of Q takes its quadratic terms to the other column, with a fill limit of zero: if
 * the primitive refuses it, a second plan offers the other column, which a committed
 * first plan leaves without its row.
 *
 * Along a chain x_1 <= x_2 <= ..., where each x_k is at least many other columns,
 * the inequalities leave the column that took in those before it and take the next
 * one, which is short; projecting the first one out instead would write all its rows
 * again at every link.
 *
 * Candidates: rows whose size, sides or coefficients changed. A doubleton whose two
 * columns are not substitutable is tried again when the row changes. For
 * inequalities also the row that alone stops a column one way, when its locks or its
 * cost changed; the bounds of the other column, by which the row may imply one of
 * this column, are not watched: every change of them would bring back all the rows
 * of a long column. */

#include "schedule/rule.h"

static bool enabled(const SpOptions *o)
{
    return o->rule_doubleton_equations != 0.0;
}

/* Whether sp_substitute accepts x_j, with coefficient a, against the other
 * coefficient of the row; the pivot test holds for singleton columns too. */
static bool eligible(const SpWorkspace *ws, int32_t j, double a, double other)
{
    const double largest = sp_max(fabs(a), fabs(other));
    return sp_col_substitutable(ws->col_tag[j]) &&
           fabs(a) >= ws->nm.pivot * largest &&
           sp_substitution_pivot(ws, j, a, largest, fabs(other));
}

/* Proposes one of the two columns of row i, an equation or, with `settles` a column
 * of it, an inequality that this column makes one. */
static void propose(const SpContext *ctx, int32_t i, int32_t settles)
{
    const SpWorkspace *ws = ctx->ws;
    const int32_t *cols = sp_matrix_cols(&ws->A, i);
    const double *vals = sp_matrix_vals(&ws->A, i);
    const bool first_ok = eligible(ws, cols[0], vals[0], vals[1]);
    const bool second_ok = eligible(ws, cols[1], vals[1], vals[0]);
    if (!first_ok && !second_ok) return;
    const int64_t first_len = sp_ws_col_len(ws, cols[0]);
    const int64_t second_len = sp_ws_col_len(ws, cols[1]);
    const double first_pivot = fabs(vals[0]), second_pivot = fabs(vals[1]);
    const bool first =
        first_ok && (!second_ok || first_len < second_len ||
                     (first_len == second_len &&
                      (first_pivot > second_pivot ||
                       (first_pivot == second_pivot && cols[0] < cols[1]))));
    const int32_t j = first ? cols[0] : cols[1];
    sp_plan_begin(ctx->plans);
    if (settles >= 0) sp_plan_settle(ctx->plans, i, settles);
    sp_plan_substitute(ctx->plans, j, i, 0);
    sp_plan_end(ctx->plans);
    if ((ws->col_tag[j] & SP_COL_IN_Q) && (first ? second_ok : first_ok))
        sp_plan_substitute(ctx->plans, first ? cols[1] : cols[0], i, 0);
}

static bool doubleton(const SpWorkspace *ws, int32_t i)
{
    return sp_ws_row_live(ws, i) && sp_ws_row_len(ws, i) == 2;
}

static void find(const SpContext *ctx)
{
    const SpWorkspace *ws = ctx->ws;
    for (int64_t k = 0; k < ctx->n_rows; ++k)
    {
        const int32_t i = ctx->rows[k];
        if (doubleton(ws, i) && (ws->row_tag[i] & SP_ROW_EQ) &&
            sp_finite(ws->row_lo[i]))
            propose(ctx, i, -1);
    }
}

/* ---- Inequalities ------------------------------------------------------- */

/* The row that alone stops x_j from rising (up) or falling; -1 when none does. */
static int32_t only_lock(const SpWorkspace *ws, int32_t j, bool up)
{
    if ((up ? ws->locks[j].up : ws->locks[j].down) != 1) return -1;
    const int32_t *rows = sp_matrix_cols(&ws->AT, j);
    const double *vals = sp_matrix_vals(&ws->AT, j);
    int64_t k = 0;
    while (!sp_finite(up == (vals[k] > 0.0) ? ws->row_hi[rows[k]]
                                            : ws->row_lo[rows[k]]))
        ++k;
    return rows[k];
}

/* The candidate rows, each once: every row when the columns outnumber them; a first
 * run has every row. */
static SpStatus candidates(const SpContext *ctx, SpIntVec *rows)
{
    const SpWorkspace *ws = ctx->ws;
    const bool every = !ctx->first && ctx->n_cols >= ws->live_rows;
    const int64_t n_rows = every ? ws->m : ctx->n_rows;
    const int64_t n_cols = every || ctx->first ? 0 : ctx->n_cols;
    if (sp_int_reserve(rows, n_rows + 2 * n_cols) != SP_OK) return SP_NO_MEMORY;
    for (int64_t k = 0; k < n_rows; ++k)
    {
        const int32_t i = every ? (int32_t) k : ctx->rows[k];
        if (doubleton(ws, i)) rows->data[rows->count++] = i;
    }
    for (int64_t k = 0; k < n_cols; ++k)
        for (int up = 0; up < 2 && sp_ws_col_live(ws, ctx->cols[k]); ++up)
        {
            const int32_t i = only_lock(ws, ctx->cols[k], up != 0);
            if (i >= 0 && doubleton(ws, i)) rows->data[rows->count++] = i;
        }
    return sp_sort_ids(rows, ws->m);
}

static void find_inequalities(const SpContext *ctx)
{
    const SpWorkspace *ws = ctx->ws;
    SpIntVec rows = {0};
    if (candidates(ctx, &rows) != SP_OK) ctx->plans->failed = true;
    for (int64_t k = 0; k < rows.count && !ctx->plans->failed; ++k)
    {
        const int32_t *cols = sp_matrix_cols(&ws->A, rows.data[k]);
        const double *vals = sp_matrix_vals(&ws->A, rows.data[k]);
        SpSide side;
        for (int q = 0; q < 2; ++q)
            if (sp_settled_side(ws, rows.data[k], cols[q], vals[q], &side))
            {
                propose(ctx, rows.data[k], cols[q]);
                break;
            }
    }
    sp_int_free(&rows);
}

static bool enabled_inequalities(const SpOptions *o)
{
    return o->rule_doubleton_inequalities != 0.0;
}

const SpRule sp_rule_doubleton_equations = {
    "doubleton_equations", SP_FAST,
    SP_CHANGE(SP_ROW_SIZE) | SP_CHANGE(SP_ROW_SIDES) | SP_CHANGE(SP_ROW_COEFS),
    enabled, find};

const SpRule sp_rule_doubleton_inequalities = {
    "doubleton_inequalities", SP_FAST,
    SP_CHANGE(SP_ROW_SIZE) | SP_CHANGE(SP_ROW_SIDES) | SP_CHANGE(SP_ROW_COEFS) |
        SP_CHANGE(SP_COL_COST) | SP_CHANGE(SP_COL_LOCKS),
    enabled_inequalities, find_inequalities};
