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

static int compare_ids(const void *a, const void *b)
{
    const int32_t x = *(const int32_t *) a, y = *(const int32_t *) b;
    return (x > y) - (x < y);
}

static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    PfIntVec cones = {0};
    for (int64_t t = 0; t < ctx->n_cols; ++t)
    {
        const int32_t j = ctx->cols[t];
        const int32_t k = pf_cone_of_col(&ws->cones, j);
        if (k < 0 || !pf_ws_col_live(ws, j) || !pf_column_empty(ws, j)) continue;
        if (pf_int_push(&cones, k) != PF_OK)
        {
            ctx->plans->failed = true;
            break;
        }
    }
    if (cones.count > 1)
        qsort(cones.data, (size_t) cones.count, sizeof(int32_t), compare_ids);
    for (int64_t t = 0; t < cones.count; ++t)
    {
        const int32_t k = cones.data[t];
        if (t > 0 && k == cones.data[t - 1]) continue;
        const PfEmptyKind kind = pf_cone_empty(ws, k, NULL);
        if (kind == PF_EMPTY_UNBOUNDED)
            pf_plan_unbounded_cone(ctx->plans, k);
        else if (kind != PF_EMPTY_NONE)
        {
            const PfConeProof proof = {PF_RESTRICT_EMPTY, -1, PF_LOWER, 0, NULL};
            pf_plan_restrict_cone(ctx->plans, k, &proof);
        }
    }
    pf_int_free(&cones);
}

const PfRule pf_rule_empty_cones = {"empty_cones", PF_TRIVIAL,
                                    PF_CHANGE(PF_COL_SIZE) | PF_CHANGE(PF_COL_COST) |
                                        PF_CHANGE(PF_COL_LOCKS),
                                    enabled, find};
