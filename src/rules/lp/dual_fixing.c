/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Dual fixing (PSLP's simple dual fix). When no row stops a linear column from
 * moving in a direction its cost does not oppose (c_j >= 0 and no down-lock, or
 * c_j <= 0 and no up-lock), some optimal solution has it at the end of that
 * direction:
 *   - a finite bound there: x_j is fixed at it;
 *   - an infinite bound and a cost that improves along the way: the problem is
 *     unbounded if it is feasible;
 *   - an infinite bound and zero cost: x_j moves to infinity, and its rows, which it
 *     can then always satisfy, go with it.
 * A zero cost opposes neither direction; the lower one is tried first, as in PSLP.
 * Empty columns are left to the empty-column rule. */

#include "schedule/rule.h"

static bool enabled(const PfOptions *o)
{
    return o->rule_dual_fixing != 0.0;
}

/* The step for column j, which only its bound stops from moving towards `side`. */
static void propose(const PfContext *ctx, int32_t j, PfSide side)
{
    const PfWorkspace *ws = ctx->ws;
    const double bound = side == PF_LOWER ? ws->col_lo[j] : ws->col_hi[j];
    const bool improving = side == PF_LOWER ? ws->c[j] > 0.0 : ws->c[j] < 0.0;
    if (pf_finite(bound))
        pf_plan_fix(ctx->plans, j, bound, PF_FIX_DUAL);
    else if (improving)
        pf_plan_unbounded_column(ctx->plans, j);
    else
        pf_plan_fix_at_infinity(ctx->plans, j, side);
}

static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    for (int64_t k = 0; k < ctx->n_cols; ++k)
    {
        const int32_t j = ctx->cols[k];
        if (!pf_ws_col_live(ws, j) || !pf_col_linear(ws->col_tag[j]) ||
            pf_ws_col_len(ws, j) == 0)
            continue;
        const double c = ws->c[j];
        if (c >= 0.0 && ws->locks[j].down == 0)
            propose(ctx, j, PF_LOWER);
        else if (c <= 0.0 && ws->locks[j].up == 0)
            propose(ctx, j, PF_UPPER);
    }
}

/* A column becomes a candidate when its cost or its locks change; leaving Q and
 * gaining entries are reported as lock changes too. Its bounds only choose which
 * step a candidate gets, never whether it gets one, so they are not watched. */
const PfRule pf_rule_dual_fixing = {"dual_fixing", PF_TRIVIAL,
                                    PF_CHANGE(PF_COL_COST) | PF_CHANGE(PF_COL_LOCKS),
                                    enabled, find};
