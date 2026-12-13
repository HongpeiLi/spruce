/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Empty cones and coordinates (design §8, TRIVIAL). A coordinate of a direct cone
 * is empty when its column has no entry in A, Q, R or G, read from the lengths of
 * its lines (pf_column_empty). Empty coordinates of cost exactly 0 that form SOC or
 * RSOC tail coordinates, POW z, or a PSD index with every coordinate of its row and
 * column project out: restrict_cone (EMPTY). When every coordinate of a cone is
 * empty the cost c_K decides: certified in K*, the cone goes at x_K = 0 (EMPTY);
 * certified outside, a direction of K with c'x < 0 proves the problem unbounded if
 * it is feasible (pf_prove_unbounded_cone). One plan per cone.
 *
 * Candidates: the coordinates whose size, cost or terms (reported as locks) changed;
 * a cone is examined only when one of them is empty, so the work is a few lengths
 * per candidate and the cone's coordinates when one became empty. */

#include "primitives/coordinates.h"
#include "schedule/rule.h"

#include <stdlib.h>

static bool enabled(const PfOptions *o)
{
    return o->rule_empty_cones != 0.0;
}

typedef struct
{
    PfRuleState base;
    PfConeSet cones;
} State;

static void release(PfRuleState *state)
{
    State *s = (State *) state;
    pf_cone_set_free(&s->cones);
    free(s);
}

static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    if (!*ctx->state)
    {
        State *made = calloc(1, sizeof(State));
        if (!made)
        {
            ctx->plans->failed = true;
            return;
        }
        made->base.release = release;
        *ctx->state = &made->base;
    }
    PfConeSet *cones = &((State *) *ctx->state)->cones;
    for (int64_t t = 0; t < ctx->n_cols; ++t)
    {
        const int32_t j = ctx->cols[t];
        const int32_t k = pf_cone_of_col(&ws->cones, j);
        if (k < 0 || pf_cone_set_has(cones, k) || !pf_ws_col_live(ws, j) ||
            !pf_column_empty(ws, j))
            continue;
        if (!pf_cone_set_add(cones, ws->cones.count, k))
        {
            ctx->plans->failed = true;
            break;
        }
    }
    for (int64_t t = 0; t < cones->list.count; ++t)
    {
        const int32_t k = cones->list.data[t];
        const PfEmptyKind kind = pf_cone_empty(ws, k, NULL);
        if (kind == PF_EMPTY_UNBOUNDED)
            pf_plan_unbounded_cone(ctx->plans, k);
        else if (kind != PF_EMPTY_NONE)
        {
            const PfConeProof proof = {PF_RESTRICT_EMPTY, -1, PF_LOWER, 0, NULL};
            pf_plan_restrict_cone(ctx->plans, k, &proof);
        }
    }
    pf_cone_set_clear(cones);
}

const PfRule pf_rule_empty_cones = {"empty_cones", PF_TRIVIAL,
                                    PF_CHANGE(PF_COL_SIZE) | PF_CHANGE(PF_COL_COST) |
                                        PF_CHANGE(PF_COL_LOCKS),
                                    enabled, find};
