/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Singleton columns (PSLP's StonCols): substitutable columns with one entry.
 *
 * In an equality row the column is substituted through the row (sp_substitute): the
 * row keeps the column's finite bounds as sides, moves them to the other column of a
 * doubleton, or disappears when the column is free. A column of Q or R takes its
 * row into them (design §7); the fill limit is zero (design §8), so a column of Q
 * goes only where its row's columns already share most of their quadratic terms,
 * and the columns outside the quadratic terms, which always go, come first. When the
 * column is implied free from one side (the row and the bounds of its other columns
 * imply that bound), the activity of what is left of the row implies the side that
 * bound becomes, and the same plan relaxes it; a row whose two sides are implied is
 * dropped. This is PSLP's equality-to-inequality and deleted-row outcome. One column
 * per row: after the first substitution the row is gone or no longer an equality.
 *
 * Left to elimination: a column outside Q, R and G with a finite bound whose pivot
 * is below nm.pivot of its row (sp_clipped_singleton). sp_substitute takes it, since
 * only the objective receives its row and what it takes keeps the objective's
 * scale, but what it leaves is a bound row of which x_j was a small part, and the
 * equality may serve better as the pivot row of one of the columns that hold the
 * row's weight; elimination proposes it as a bound row, which waits for the free
 * pivots (db-shear-wall lost 568 nonzeros, and QSHARE1B 4, when this rule took
 * them at once).
 *
 * Skipped: singleton columns in inequality rows. When such a column is implied free,
 * PSLP makes the row an equality at the side the column's cost pushes it to and then
 * substitutes; that keeps an optimum by a dual argument no primitive accepts yet.
 * The cases without such an argument (a column whose cost and locks let it move to a
 * bound or to infinity) belong to dual fixing.
 *
 * Candidates: columns whose size or quadratic terms changed (reported as a change of
 * locks), and rows whose sides or coefficients changed (a row becomes an equality,
 * or loses the largest entry, which pivots are measured by). */

#include "schedule/rule.h"

static bool enabled(const SpOptions *o)
{
    return o->rule_singleton_columns != 0.0;
}

static bool is_equality(const SpWorkspace *ws, int32_t i)
{
    return sp_ws_row_live(ws, i) && (ws->row_tag[i] & SP_ROW_EQ) &&
           sp_finite(ws->row_lo[i]);
}

/* What is left of equality row i once its singleton column x_j, with coefficient a,
 * is substituted: the sides b - a u_j and b - a l_j, and whether the activity of the
 * other columns implies each of them (an infinite side counts as implied). */
typedef struct
{
    double lo, hi;
    bool lower_implied, upper_implied;
} Remainder;

static Remainder remainder_of(const SpWorkspace *ws, int32_t i, int32_t j, double a)
{
    const double b = ws->row_lo[i], l = ws->col_lo[j], u = ws->col_hi[j];
    const double at_lower = sp_finite(l) ? b - a * l : (a > 0.0 ? SP_INF : -SP_INF);
    const double at_upper = sp_finite(u) ? b - a * u : (a > 0.0 ? -SP_INF : SP_INF);
    Remainder r;
    r.lo = a > 0.0 ? at_upper : at_lower;
    r.hi = a > 0.0 ? at_lower : at_upper;
    r.lower_implied = !sp_finite(r.lo) ||
                      sp_ge(sp_ws_min_activity_without(ws, i, j, a), r.lo, &ws->nm);
    r.upper_implied = !sp_finite(r.hi) ||
                      sp_le(sp_ws_max_activity_without(ws, i, j, a), r.hi, &ws->nm);
    return r;
}

static int sides_left(const Remainder *r)
{
    return !r->lower_implied + !r->upper_implied;
}

/* A candidate's place in the choice: fewer sides left first, then a column outside
 * the quadratic terms, then the larger pivot, then the lower column. */
typedef struct
{
    int left, quadratic;
    double pivot;
    int32_t j;
} Rank;

static bool before(Rank a, Rank b)
{
    if (a.left != b.left) return a.left < b.left;
    if (a.quadratic != b.quadratic) return a.quadratic < b.quadratic;
    if (a.pivot != b.pivot) return a.pivot > b.pivot;
    return a.j < b.j;
}

/* The singleton column of equality row i to substitute, or -1: the first by Rank
 * among the substitutable ones whose pivot sp_substitute accepts, outside Q if
 * `outside_q`. A column with a bound whose pivot is below nm.pivot of the row is
 * elimination's, a bound row that waits (sp_clipped_singleton). */
static int32_t choose(const SpWorkspace *ws, int32_t i, bool outside_q,
                      Remainder *best)
{
    const int64_t len = sp_ws_row_len(ws, i);
    const int32_t *cols = sp_matrix_cols(&ws->A, i);
    const double *vals = sp_matrix_vals(&ws->A, i);
    double largest = 0.0, sum = 0.0;
    for (int64_t p = 0; p < len; ++p)
    {
        largest = sp_max(largest, fabs(vals[p]));
        sum += fabs(vals[p]);
    }
    Rank chosen = {3, 1, 0.0, -1};
    for (int64_t p = 0; p < len; ++p)
    {
        const int32_t j = cols[p];
        if (sp_ws_col_len(ws, j) != 1 || !sp_col_substitutable(ws->col_tag[j]) ||
            (outside_q && (ws->col_tag[j] & SP_COL_IN_Q)) ||
            !sp_substitution_pivot(ws, j, vals[p], largest, sum - fabs(vals[p])) ||
            sp_clipped_singleton(ws, j, vals[p], largest))
            continue;
        const Remainder r = remainder_of(ws, i, j, vals[p]);
        const Rank rank = {sides_left(&r), sp_col_quadratic(ws->col_tag[j]),
                           fabs(vals[p]), j};
        if (chosen.j >= 0 && !before(rank, chosen)) continue;
        chosen = rank;
        *best = r;
    }
    return chosen.j;
}

/* Whether row i outlives the substitution of x_j (sp_substitute's SUB_KEPT). */
static bool row_stays(const SpWorkspace *ws, int32_t i, int32_t j)
{
    if (!sp_finite(ws->col_lo[j]) && !sp_finite(ws->col_hi[j])) return false;
    if (sp_ws_row_len(ws, i) > 2) return true;
    const int32_t *cols = sp_matrix_cols(&ws->A, i);
    return ws->col_tag[cols[0] == j ? cols[1] : cols[0]] & SP_COL_IN_CONE;
}

/* Substitutes x_j through row i and relaxes or drops what is left of the row as
 * far as the remainder r allows. */
static void plan_substitution(const SpContext *ctx, int32_t i, int32_t j,
                              const Remainder *r)
{
    const bool stays = row_stays(ctx->ws, i, j);
    sp_plan_begin(ctx->plans);
    sp_plan_substitute(ctx->plans, j, i, 0);
    if (stays && r->lower_implied && r->upper_implied)
        sp_plan_drop_row(ctx->plans, i, SP_DROP_REDUNDANT, NULL);
    else if (stays && sp_finite(r->lo) && r->lower_implied)
        sp_plan_side(ctx->plans, i, SP_LOWER, -SP_INF, -1, 0.0);
    else if (stays && sp_finite(r->hi) && r->upper_implied)
        sp_plan_side(ctx->plans, i, SP_UPPER, SP_INF, -1, 0.0);
    sp_plan_end(ctx->plans);
}

/* The chosen column, and, when it is in Q, whose fill may refuse it, the best
 * column outside Q in a second plan: a committed first plan leaves the row gone or
 * no longer an equality, which the second finds. */
static void plan_row(const SpContext *ctx, int32_t i)
{
    const SpWorkspace *ws = ctx->ws;
    if (!is_equality(ws, i) || sp_ws_row_len(ws, i) < 2) return;
    Remainder r;
    const int32_t j = choose(ws, i, false, &r);
    if (j < 0) return;
    plan_substitution(ctx, i, j, &r);
    if (!(ws->col_tag[j] & SP_COL_IN_Q)) return;
    const int32_t k = choose(ws, i, true, &r);
    if (k >= 0) plan_substitution(ctx, i, k, &r);
}

static void find(const SpContext *ctx)
{
    SpIntVec rows = {0};
    if (sp_rows_of_singletons(ctx, &rows) != SP_OK) ctx->plans->failed = true;
    for (int64_t k = 0; k < rows.count; ++k) plan_row(ctx, rows.data[k]);
    sp_int_free(&rows);
}

const SpRule sp_rule_singleton_columns = {
    "singleton_columns", SP_FAST,
    SP_CHANGE(SP_COL_SIZE) | SP_CHANGE(SP_COL_LOCKS) | SP_CHANGE(SP_ROW_SIDES) |
        SP_CHANGE(SP_ROW_COEFS),
    enabled, find};
