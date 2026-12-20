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
 * proposes.
 *
 * A row with cone entries is judged on its extent (design §6.8), whose slices the
 * rule asks for only when they can decide: for a side whose box part, the activity
 * without the cone entries, is finite and, its slices supported, would imply that
 * side or miss the other one. An equality row with a cone entry is never asked
 * about: a slice supported both ways is zero, the cones being full-dimensional, so
 * its extent cannot lie within both sides. The candidates include the rows whose
 * coefficients changed, which is how a change of their slices (a cone restricted
 * or split) reaches the rule; without cones each such row is also reported, in the
 * same step, as changed in its activity. */

#include "schedule/rule.h"

static bool enabled(const SpOptions *o)
{
    return o->rule_redundant_rows != 0.0;
}

/* The extreme extent of row i, with `entries` cone entries, toward `toward`, when
 * its box part is finite and the slices could decide with it: that box part either
 * implies the side of `toward` (the lower side for the least extent) or misses the
 * other side. Infinite otherwise, without asking. */
static double extent_if_deciding(const SpWorkspace *ws, int32_t i, SpSide toward,
                                 int32_t entries)
{
    const SpActivity *act = &ws->act[i];
    const SpNumerics *nm = &ws->nm;
    const bool lower = toward == SP_LOWER;
    const double none = lower ? -SP_INF : SP_INF;
    if ((lower ? act->inf_min : act->inf_max) != entries) return none;
    const double box = lower ? act->min : act->max;
    const double own = lower ? ws->row_lo[i] : ws->row_hi[i];
    const double opposite = lower ? ws->row_hi[i] : ws->row_lo[i];
    const bool implies =
        sp_finite(own) && (lower ? sp_ge(box, own, nm) : sp_le(box, own, nm));
    const bool misses = sp_finite(opposite) && (lower ? sp_gt(box, opposite, nm)
                                                      : sp_lt(box, opposite, nm));
    if (!implies && !misses) return none;
    return lower ? sp_extent_min(ws, i) : sp_extent_max(ws, i);
}

static void find(const SpContext *ctx)
{
    const SpWorkspace *ws = ctx->ws;
    const SpNumerics *nm = &ws->nm;
    for (int64_t k = 0; k < ctx->n_rows; ++k)
    {
        const int32_t i = ctx->rows[k];
        if (!sp_ws_row_live(ws, i)) continue;
        const double lo = ws->row_lo[i], hi = ws->row_hi[i];
        double min = sp_ws_min_activity(ws, i), max = sp_ws_max_activity(ws, i);
        /* A cone entry is infinite both ways in the activity: such an equality row
         * is never asked about, nor does its activity settle anything. */
        const bool both = ws->act[i].inf_min > 0 && ws->act[i].inf_max > 0;
        if (both && (ws->row_tag[i] & SP_ROW_EQ) && sp_finite(lo)) continue;
        /* The box part is finite on a side when the cone entries are all its
         * infinite contributions. */
        const int32_t entries =
            ws->support && both ? sp_support_entries(ws, false, i) : 0;
        if (entries > 0)
        {
            min = extent_if_deciding(ws, i, SP_LOWER, entries);
            max = extent_if_deciding(ws, i, SP_UPPER, entries);
        }
        if (sp_gt(min, hi, nm) || sp_lt(max, lo, nm))
        {
            sp_plan_infeasible_row(ctx->plans, i);
            return; /* its commit ends the presolve */
        }
        const bool lower = !sp_finite(lo) || sp_ge(min, lo, nm);
        const bool upper = !sp_finite(hi) || sp_le(max, hi, nm);
        if (lower && upper)
            sp_plan_drop_row(ctx->plans, i, SP_DROP_REDUNDANT, NULL);
        else if (ws->row_tag[i] & SP_ROW_EQ)
            continue;
        else if (lower && sp_finite(lo))
            sp_plan_side(ctx->plans, i, SP_LOWER, -SP_INF, -1, 0.0);
        else if (upper && sp_finite(hi))
            sp_plan_side(ctx->plans, i, SP_UPPER, SP_INF, -1, 0.0);
    }
}

const SpRule sp_rule_redundant_rows = {
    "redundant_rows", SP_MEDIUM,
    SP_CHANGE(SP_ROW_ACTIVITY) | SP_CHANGE(SP_ROW_SIDES) | SP_CHANGE(SP_ROW_COEFS),
    enabled, find};
