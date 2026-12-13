/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* PSD block splitting (design §8, EXHAUSTIVE). Per PSD cone, a union-find over its
 * matrix indices, an edge per off-diagonal coordinate that is not structurally zero
 * (pf_psd_blocks: a row of G identically zero, or a column held at 0 by a row of one
 * entry with sides exactly 0); two components or more give split_cone. A
 * coordinate is tested only when it would join two components, and the search stops
 * once the indices are one component. It runs at EXHAUSTIVE rather than FINAL: a
 * block of order one becomes a box column or a row of A, which the LP rules take on
 * the next pass.
 *
 * Candidates: PSD cones whose coordinates changed, the cones of the columns of rows
 * of one entry whose sides or size changed, and the cones of rows of G whose entries
 * or h changed and that are now empty. */

#include "primitives/coordinates.h"
#include "schedule/rule.h"

#include <stdlib.h>

static bool enabled(const PfOptions *o)
{
    return o->rule_psd_split != 0.0;
}

static int compare_ids(const void *a, const void *b)
{
    const int32_t x = *(const int32_t *) a, y = *(const int32_t *) b;
    return (x > y) - (x < y);
}

static bool push_psd(const PfWorkspace *ws, PfIntVec *cones, int32_t k)
{
    if (k < 0 || !ws->cones.cone[k].live || ws->cones.cone[k].type != PREFOS_PSD ||
        ws->cones.cone[k].order < 2)
        return true;
    return pf_int_push(cones, k) == PF_OK;
}

static bool gather(const PfContext *ctx, PfIntVec *cones)
{
    const PfWorkspace *ws = ctx->ws;
    bool ok = true;
    for (int64_t t = 0; ok && t < ctx->n_cones; ++t)
        ok = push_psd(ws, cones, ctx->cones[t]);
    for (int64_t t = 0; ok && t < ctx->n_rows; ++t)
    {
        const int32_t i = ctx->rows[t];
        if (pf_ws_row_live(ws, i) && pf_ws_row_len(ws, i) == 1)
            ok = push_psd(ws, cones,
                          pf_cone_of_col(&ws->cones, pf_matrix_cols(&ws->A, i)[0]));
    }
    for (int64_t t = 0; ok && t < ctx->n_affine_rows; ++t)
    {
        const int32_t r = ctx->affine_rows[t];
        if (pf_ws_affine_live(ws, r) && pf_ws_affine_len(ws, r) == 0)
            ok = push_psd(ws, cones, pf_cone_of_row(&ws->cones, r));
    }
    return ok;
}

static void find(const PfContext *ctx)
{
    const PfWorkspace *ws = ctx->ws;
    PfIntVec cones = {0}, block = {0};
    if (!gather(ctx, &cones))
    {
        ctx->plans->failed = true;
        pf_int_free(&cones);
        return;
    }
    if (cones.count > 1)
        qsort(cones.data, (size_t) cones.count, sizeof(int32_t), compare_ids);
    for (int64_t t = 0; t < cones.count; ++t)
    {
        const int32_t k = cones.data[t];
        if (t > 0 && k == cones.data[t - 1]) continue;
        if (pf_int_reserve(&block, ws->cones.cone[k].order) != PF_OK)
        {
            ctx->plans->failed = true;
            break;
        }
        if (pf_psd_blocks(ws, k, block.data) >= 2) pf_plan_split_cone(ctx->plans, k);
    }
    pf_int_free(&cones);
    pf_int_free(&block);
}

const PfRule pf_rule_psd_split = {
    "psd_split", PF_EXHAUSTIVE,
    PF_CHANGE(PF_CONE_COORDS) | PF_CHANGE(PF_ROW_SIDES) | PF_CHANGE(PF_ROW_SIZE) |
        PF_CHANGE(PF_AFFINE_COEFS),
    enabled, find};
