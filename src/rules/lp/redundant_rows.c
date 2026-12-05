/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Redundant rows and sides (PSLP's check_activities): a row whose activity over the
 * bounds lies within its sides is dropped, a single side the activity implies is
 * relaxed to infinity, and a row whose activity cannot meet a side proves the
 * problem infeasible. Work is constant per candidate row: the activities are
 * maintained.
 *
 * An equality row is only dropped as a whole. Relaxing one of its sides would turn
 * it into an inequality, which most solvers give a slack; and when the activity
 * implies one side, the row forces its columns to their bounds, which propagation
 * proposes. */

#include "schedule/rule.h"

static bool enabled(const PfOptions *o)
{
    return o->rule_redundant_rows != 0.0;
}

static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    const PfNumerics *nm = &ws->nm;
    for (int64_t k = 0; k < ctx->n_rows; ++k)
    {
        const int32_t i = ctx->rows[k];
        if (!pf_ws_row_live(ws, i)) continue;
        const double lo = ws->row_lo[i], hi = ws->row_hi[i];
        const double min = pf_ws_min_activity(ws, i),
                     max = pf_ws_max_activity(ws, i);
        if (pf_gt(min, hi, nm) || pf_lt(max, lo, nm))
        {
            pf_plan_infeasible_row(ctx->plans, i);
            return; /* its commit ends the presolve */
        }
        const bool lower = !pf_finite(lo) || pf_ge(min, lo, nm);
        const bool upper = !pf_finite(hi) || pf_le(max, hi, nm);
        if (lower && upper)
            pf_plan_drop_row(ctx->plans, i, PF_DROP_REDUNDANT, -1, 0.0);
        else if (ws->row_tag[i] & PF_ROW_EQ)
            continue;
        else if (lower && pf_finite(lo))
            pf_plan_side(ctx->plans, i, PF_LOWER, -PF_INF, -1, 0.0);
        else if (upper && pf_finite(hi))
            pf_plan_side(ctx->plans, i, PF_UPPER, PF_INF, -1, 0.0);
    }
}

const PfRule pf_rule_redundant_rows = {
    "redundant_rows", PF_MEDIUM,
    PF_CHANGE(PF_ROW_ACTIVITY) | PF_CHANGE(PF_ROW_SIDES), enabled, find};
