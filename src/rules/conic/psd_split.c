/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* PSD block splitting (design §8, EXHAUSTIVE). Per PSD cone, a union-find over its
 * matrix indices, an edge per off-diagonal coordinate that is not structurally zero
 * (sp_psd_blocks: a coordinate of G without a row of G or with one identically zero,
 * or a column held at 0 by a row of one entry with sides exactly 0); two components
 * or more give split_cone. A column is tested only when it would join two
 * components, an affine cone walks its rows of G alone (design §6.7), and the search
 * stops once the indices are one component. It runs at EXHAUSTIVE rather than FINAL:
 * a block of order one becomes a box column or a row of A, which the LP rules take
 * on the next pass.
 *
 * Candidates: PSD cones whose coordinates changed, the cones of the columns of rows
 * of one entry whose sides or size changed, and the cones of rows of G whose entries
 * or h changed and that are now empty; each cone once, by a mark. */

#include "primitives/coordinates.h"
#include "schedule/rule.h"

#include <stdlib.h>

static bool enabled(const SpOptions *o)
{
    return o->rule_psd_split != 0.0;
}

typedef struct
{
    SpRuleState base;
    SpConeSet cones;
    SpIntVec block;
} State;

static void release(SpRuleState *state)
{
    State *s = (State *) state;
    sp_cone_set_free(&s->cones);
    sp_int_free(&s->block);
    free(s);
}

static State *state_of(const SpContext *ctx)
{
    if (!*ctx->state)
    {
        State *s = calloc(1, sizeof(State));
        if (!s) return NULL;
        s->base.release = release;
        *ctx->state = &s->base;
    }
    return (State *) *ctx->state;
}

static bool add_psd(const SpWorkspace *ws, SpConeSet *set, int32_t k)
{
    if (k < 0 || !ws->cones.cone[k].live || ws->cones.cone[k].type != SPRUCE_PSD ||
        ws->cones.cone[k].order < 2)
        return true;
    return sp_cone_set_add(set, ws->cones.count, k);
}

static bool gather(const SpContext *ctx, SpConeSet *set)
{
    const SpWorkspace *ws = ctx->ws;
    bool ok = true;
    for (int64_t t = 0; ok && t < ctx->n_cones; ++t)
        ok = add_psd(ws, set, ctx->cones[t]);
    for (int64_t t = 0; ok && t < ctx->n_rows; ++t)
    {
        const int32_t i = ctx->rows[t];
        if (sp_ws_row_live(ws, i) && sp_ws_row_len(ws, i) == 1)
            ok = add_psd(ws, set,
                         sp_cone_of_col(&ws->cones, sp_matrix_cols(&ws->A, i)[0]));
    }
    for (int64_t t = 0; ok && t < ctx->n_affine_rows; ++t)
    {
        const int32_t r = ctx->affine_rows[t];
        const int32_t k = sp_cone_of_row(&ws->cones, r);
        if (k >= 0 && !sp_cone_set_has(set, k) && sp_ws_affine_live(ws, r) &&
            sp_ws_affine_len(ws, r) == 0)
            ok = add_psd(ws, set, k);
    }
    return ok;
}

static void find(const SpContext *ctx)
{
    const SpWorkspace *ws = ctx->ws;
    State *s = state_of(ctx);
    if (!s || !gather(ctx, &s->cones))
    {
        ctx->plans->failed = true;
        if (s) sp_cone_set_clear(&s->cones);
        return;
    }
    for (int64_t t = 0; t < s->cones.list.count; ++t)
    {
        const int32_t k = s->cones.list.data[t];
        if (sp_int_reserve(&s->block, ws->cones.cone[k].order) != SP_OK)
        {
            ctx->plans->failed = true;
            break;
        }
        if (sp_psd_blocks(ws, k, s->block.data) >= 2)
            sp_plan_split_cone(ctx->plans, k);
    }
    sp_cone_set_clear(&s->cones);
}

const SpRule sp_rule_psd_split = {
    "psd_split", SP_EXHAUSTIVE,
    SP_CHANGE(SP_CONE_COORDS) | SP_CHANGE(SP_ROW_SIDES) | SP_CHANGE(SP_ROW_SIZE) |
        SP_CHANGE(SP_AFFINE_COEFS),
    enabled, find};
