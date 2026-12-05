/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Parallel columns (PSLP's parallel-column explorer). Columns that are multiples of
 * each other in A and in the cost act on the problem only through one combination:
 * for column k = scale * column j, x_j + scale * x_k. The first column of each group
 * stays and absorbs the others, one merge(j, k, scale) plan each.
 *
 * The groups come from the parallel-rows machinery applied to A' (parallel.h), with
 * the cost as one more coefficient, so that the costs must follow the same ratio as
 * the columns. Only linear columns take part: a quadratic term, a cone or an affine
 * cone sees the two columns separately.
 *
 * Not done: when two columns are parallel in A but their costs are not
 * proportional, PSLP fixes one of them at a bound if the other is unbounded in the
 * direction the costs favour. That fixing is justified by the objective through a
 * second column, which no primitive can check today (fix accepts coinciding bounds,
 * free dual moves and empty columns); it needs a fix reason with a column proof.
 *
 * Candidates are the columns whose entries, cost or linearity changed: entries
 * through PF_COL_SIZE and PF_COL_LOCKS, which every change of a coefficient emits,
 * linearity through PF_COL_LOCKS when a column leaves Q. Bounds do not matter. */

#include "parallel.h"
#include "schedule/rule.h"

static bool enabled(const PfOptions *o)
{
    return o->rule_parallel_columns != 0.0;
}

static bool column_eligible(const PfWorkspace *ws, int32_t j)
{
    return pf_ws_col_live(ws, j) && pf_col_linear(ws->col_tag[j]) &&
           pf_ws_col_len(ws, j) > 0;
}

/* The leader stays. The grouping compared every member with it exactly as pf_merge
 * compares the columns, with this ratio, entries and cost alike. */
static void propose(const PfContext *ctx, const int32_t *cols, int64_t size)
{
    const PfWorkspace *ws = ctx->ws;
    const int32_t keep = cols[0];
    for (int64_t t = 1; t < size; ++t)
    {
        const int32_t drop = cols[t];
        const double scale =
            pf_matrix_vals(&ws->AT, drop)[0] / pf_matrix_vals(&ws->AT, keep)[0];
        pf_plan_merge(ctx->plans, keep, drop, scale);
    }
}

static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    uint8_t *mark = calloc((size_t) (ws->n > 0 ? ws->n : 1), 1);
    PfIntVec cols = {0};
    PfParallelGroups groups = {0};
    PfStatus status = mark ? PF_OK : PF_NO_MEMORY;
    if (status == PF_OK)
        status = pf_parallel_lines(ws, &ws->AT, &ws->A, ctx->cols, ctx->n_cols,
                                   column_eligible, mark, &cols);
    if (status == PF_OK)
        status = pf_parallel_groups(&ws->AT, ws->c, cols.data, cols.count, &ws->nm,
                                    &groups);
    /* Groups without a candidate were seen, unchanged, on an earlier run. */
    for (int64_t g = 0; status == PF_OK && g < groups.count; ++g)
    {
        const int32_t *members = groups.member + groups.start[g];
        const int64_t size = groups.start[g + 1] - groups.start[g];
        for (int64_t t = 0; t < size; ++t)
            if (mark[members[t]] == PF_PARALLEL_CANDIDATE)
            {
                propose(ctx, members, size);
                break;
            }
    }
    if (status != PF_OK) ctx->plans->failed = true;
    pf_parallel_groups_free(&groups);
    pf_int_free(&cols);
    free(mark);
}

const PfRule pf_rule_parallel_columns = {
    "parallel_columns", PF_MEDIUM,
    PF_CHANGE(PF_COL_SIZE) | PF_CHANGE(PF_COL_LOCKS) | PF_CHANGE(PF_COL_COST),
    enabled, find};
