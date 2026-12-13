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

static bool enabled(const PfOptions *o)
{
    return o->rule_redundant_rows != 0.0;
}

/* The extreme extent of row i, with `entries` cone entries, toward `toward`, when
 * its box part is finite and the slices could decide with it: that box part either
 * implies the side of `toward` (the lower side for the least extent) or misses the
 * other side. Infinite otherwise, without asking. */
static double extent_if_deciding(const PfWorkspace *ws, int32_t i, PfSide toward,
                                 int32_t entries)
{
    const PfActivity *act = &ws->act[i];
    const PfNumerics *nm = &ws->nm;
    const bool lower = toward == PF_LOWER;
    const double none = lower ? -PF_INF : PF_INF;
    if ((lower ? act->inf_min : act->inf_max) != entries) return none;
    const double box = lower ? act->min : act->max;
    const double own = lower ? ws->row_lo[i] : ws->row_hi[i];
    const double opposite = lower ? ws->row_hi[i] : ws->row_lo[i];
    const bool implies =
        pf_finite(own) && (lower ? pf_ge(box, own, nm) : pf_le(box, own, nm));
    const bool misses = pf_finite(opposite) && (lower ? pf_gt(box, opposite, nm)
                                                      : pf_lt(box, opposite, nm));
    if (!implies && !misses) return none;
    return lower ? pf_extent_min(ws, i) : pf_extent_max(ws, i);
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
        double min = pf_ws_min_activity(ws, i), max = pf_ws_max_activity(ws, i);
        /* A cone entry is infinite both ways in the activity: such an equality row
         * is never asked about, nor does its activity settle anything. */
        const bool both = ws->act[i].inf_min > 0 && ws->act[i].inf_max > 0;
        if (both && (ws->row_tag[i] & PF_ROW_EQ) && pf_finite(lo)) continue;
        /* The box part is finite on a side when the cone entries are all its
         * infinite contributions: at least as many as the fewer side has. */
        const int32_t least = ws->act[i].inf_min < ws->act[i].inf_max
                                  ? ws->act[i].inf_min
                                  : ws->act[i].inf_max;
        const int32_t entries =
            ws->support && both ? pf_support_entries(ws, false, i, least) : 0;
        if (entries > 0)
        {
            min = extent_if_deciding(ws, i, PF_LOWER, entries);
            max = extent_if_deciding(ws, i, PF_UPPER, entries);
        }
        if (pf_gt(min, hi, nm) || pf_lt(max, lo, nm))
        {
            pf_plan_infeasible_row(ctx->plans, i);
            return; /* its commit ends the presolve */
        }
        const bool lower = !pf_finite(lo) || pf_ge(min, lo, nm);
        const bool upper = !pf_finite(hi) || pf_le(max, hi, nm);
        if (lower && upper)
            pf_plan_drop_row(ctx->plans, i, PF_DROP_REDUNDANT, NULL);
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
    PF_CHANGE(PF_ROW_ACTIVITY) | PF_CHANGE(PF_ROW_SIDES) | PF_CHANGE(PF_ROW_COEFS),
    enabled, find};
