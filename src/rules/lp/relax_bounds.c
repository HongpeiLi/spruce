/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Redundant bounds (PSLP's remove_redundant_bounds), for interior-point solvers,
 * which pay for every finite bound: a bound that a row implies, given the bounds of
 * the row's other columns, is removed.
 *
 * Removals interact: a removed bound leaves its column's rows with an infinite
 * activity on one side, and those rows can then no longer prove bounds of their
 * other columns. The rule only orders the candidates; pf_relax_bounds takes them in
 * that order and proves each removal against the workspace as the removals before it
 * left it, then commits it, so the activities are computed once, by the primitive
 * that guarantees the removals (design §7, §8). The choices aim at removing many
 * bounds:
 *
 *   - columns are visited shortest first, as PSLP does: a removal there takes the
 *     fewest rows out of play;
 *   - among the rows that imply a bound, the primitive takes the shortest;
 *   - the bounds a proof reads are needed and stay, which the primitive keeps. Each
 *     removed bound is then implied by one row and bounds of the reduced problem,
 *     so tolerances do not compound along chains of removals.
 *
 * A fixed column keeps its bounds, and singleton rows, which the trivial rules turn
 * into bounds, prove nothing. One run costs O(nnz + m + n): a counting sort of the
 * columns by length, then, in the primitive, one scan of each column for both of
 * its bounds.
 *
 * A row with cone entries proves on its extent (design §6.8): its cone entries,
 * never relaxed, count as infinite in the activities, and the slices of the row
 * are asked for only when they are all the infinite contributions left on the side
 * the bound needs; supported that way, they contribute zero. Supports are facts
 * about the cones, so no removal can take them from a proof, and an extent cannot
 * come from the bound it removes. */

#include "schedule/rule.h"

#include <stdlib.h>

static bool relaxable(const PfWorkspace *ws, int32_t j)
{
    const double lo = ws->col_lo[j], hi = ws->col_hi[j];
    return pf_ws_col_live(ws, j) && !(ws->col_tag[j] & PF_COL_IN_CONE) &&
           pf_ws_col_len(ws, j) > 0 && (pf_finite(lo) || pf_finite(hi)) &&
           !pf_closed(lo, hi, &ws->nm);
}

static bool enabled(const PfOptions *o)
{
    return o->relax_bounds != 0.0;
}

/* The relaxable candidates, shortest first and in increasing order on ties: the
 * candidates in increasing order (sorted, unless they come so, as on the first
 * run), then a stable counting sort by length, over the lengths up to the longest
 * candidate's. Returns their number, in *order, which the caller frees, or -1
 * without memory. The run so costs the columns it is given, not the rows. */
static int64_t shortest_first(const PfContext *ctx, int32_t **order)
{
    const PfWorkspace *ws = ctx->ws;
    PfIntVec relax = {0};
    *order = NULL;
    if (pf_int_reserve(&relax, ctx->n_cols) != PF_OK) return -1;
    bool increasing = true;
    int64_t longest = 0;
    for (int64_t k = 0; k < ctx->n_cols; ++k)
    {
        const int32_t j = ctx->cols[k];
        if (!relaxable(ws, j)) continue;
        increasing =
            increasing && (relax.count == 0 || relax.data[relax.count - 1] < j);
        relax.data[relax.count++] = j;
        if (pf_ws_col_len(ws, j) > longest) longest = pf_ws_col_len(ws, j);
    }
    if (!increasing && pf_sort_ids(&relax, ws->n) != PF_OK)
    {
        pf_int_free(&relax);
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
        pf_int_free(&relax);
        return -1;
    }
    for (int64_t k = 0; k < count; ++k)
        ++start[pf_ws_col_len(ws, relax.data[k]) + 1];
    for (int64_t len = 0; count > 0 && len <= longest; ++len)
        start[len + 1] += start[len];
    for (int64_t k = 0; k < count; ++k)
    {
        const int32_t j = relax.data[k];
        (*order)[start[pf_ws_col_len(ws, j)]++] = j;
    }
    free(start);
    pf_int_free(&relax);
    return count;
}

static void find(const PfContext *ctx)
{
    int32_t *order;
    const int64_t count = shortest_first(ctx, &order);
    if (count < 0) ctx->plans->failed = true;
    if (count > 0) pf_plan_relax_bounds(ctx->plans, count, order);
    free(order);
}

const PfRule pf_rule_relax_bounds = {"relax_bounds", PF_FINAL,
                                     PF_CHANGE(PF_COL_BOUNDS), enabled, find};
