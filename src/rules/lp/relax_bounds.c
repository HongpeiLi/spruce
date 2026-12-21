/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Redundant bounds, for interior-point solvers, which pay for every finite bound: a
 * bound that a row implies, given the bounds of the row's other columns, is removed.
 *
 * Removals interact: a removed bound leaves its column's rows with an infinite
 * activity on one side, and those rows can then no longer prove bounds of their
 * other columns. The rule only orders the candidates; sp_relax_bounds takes them in
 * that order, proves each removal against the workspace as the removals before it
 * left it, and commits it. To remove many bounds, columns are visited shortest
 * first, so that a removal takes the fewest rows out of play; the primitive proves a
 * bound by the shortest row that implies it and keeps the bounds a proof reads, so
 * that each removed bound is implied by one row and bounds of the reduced problem
 * and tolerances do not compound along chains of removals.
 *
 * A fixed column keeps its bounds, and singleton rows, which the trivial rules turn
 * into bounds, prove nothing. One run costs O(nnz + m + n). A row with cone entries
 * proves on its extent (support.h): its cone entries count as infinite in the
 * activities, and its slices are asked for only when they are all the infinite
 * contributions left on the side the bound needs. Supports are facts about the
 * cones, so no removal can take them from a proof. */

#include "schedule/rule.h"

#include <stdlib.h>

static bool relaxable(const SpWorkspace *ws, int32_t j)
{
    const double lo = ws->col_lo[j], hi = ws->col_hi[j];
    return sp_ws_col_live(ws, j) && !(ws->col_tag[j] & SP_COL_IN_CONE) &&
           sp_ws_col_len(ws, j) > 0 && (sp_finite(lo) || sp_finite(hi)) &&
           !sp_closed(lo, hi, &ws->nm);
}

static bool enabled(const SpOptions *o)
{
    return o->relax_bounds != 0.0;
}

/* The relaxable candidates, shortest first and in increasing order on ties: the
 * candidates in increasing order (sorted, unless they come so, as on the first
 * run), then a stable counting sort by length, over the lengths up to the longest
 * candidate's. Returns their number, in *order, which the caller frees, or -1
 * without memory. The run so costs the columns it is given, not the rows. */
static int64_t shortest_first(const SpContext *ctx, int32_t **order)
{
    const SpWorkspace *ws = ctx->ws;
    SpIntVec relax = {0};
    *order = NULL;
    if (sp_int_reserve(&relax, ctx->n_cols) != SP_OK) return -1;
    bool increasing = true;
    int64_t longest = 0;
    for (int64_t k = 0; k < ctx->n_cols; ++k)
    {
        const int32_t j = ctx->cols[k];
        if (!relaxable(ws, j)) continue;
        increasing =
            increasing && (relax.count == 0 || relax.data[relax.count - 1] < j);
        relax.data[relax.count++] = j;
        if (sp_ws_col_len(ws, j) > longest) longest = sp_ws_col_len(ws, j);
    }
    if (!increasing && sp_sort_ids(&relax, ws->n) != SP_OK)
    {
        sp_int_free(&relax);
        return -1;
    }
    const int64_t count = relax.count;
    int64_t *start =
        count > 0 ? calloc((size_t) longest + 2, sizeof(int64_t)) : NULL;
    *order = count > 0 ? malloc((size_t) count * sizeof(int32_t)) : NULL;
    if (count > 0 && (!start || !*order))
    {
        free(start);
        free(*order);
        *order = NULL;
        sp_int_free(&relax);
        return -1;
    }
    for (int64_t k = 0; k < count; ++k)
        ++start[sp_ws_col_len(ws, relax.data[k]) + 1];
    for (int64_t len = 0; count > 0 && len <= longest; ++len)
        start[len + 1] += start[len];
    for (int64_t k = 0; k < count; ++k)
    {
        const int32_t j = relax.data[k];
        (*order)[start[sp_ws_col_len(ws, j)]++] = j;
    }
    free(start);
    sp_int_free(&relax);
    return count;
}

static void find(const SpContext *ctx)
{
    int32_t *order;
    const int64_t count = shortest_first(ctx, &order);
    if (count < 0) ctx->plans->failed = true;
    if (count > 0) sp_plan_relax_bounds(ctx->plans, count, order);
    free(order);
}

const SpRule sp_rule_relax_bounds = {"relax_bounds", SP_FINAL,
                                     SP_CHANGE(SP_COL_BOUNDS), enabled, find};
