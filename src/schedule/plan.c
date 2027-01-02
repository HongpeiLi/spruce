/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "plan.h"

#include <string.h>

void sp_plan_begin(SpPlans *plans)
{
    if (sp_grow((void **) &plans->plans, &plans->plan_capacity, plans->n_plans + 1,
                sizeof(SpPlan)) != SP_OK)
    {
        plans->failed = true;
        return;
    }
    plans->plans[plans->n_plans] = (SpPlan) {plans->n_steps, 0};
    plans->open = true;
}

void sp_plan_end(SpPlans *plans)
{
    if (!plans->open) return;
    SpPlan *plan = &plans->plans[plans->n_plans];
    plan->count = plans->n_steps - plan->first;
    plans->n_plans += plan->count > 0;
    plans->open = false;
}

static void add(SpPlans *plans, SpStep step)
{
    const bool alone = !plans->open;
    if (alone) sp_plan_begin(plans);
    if (plans->failed || sp_grow((void **) &plans->steps, &plans->step_capacity,
                                 plans->n_steps + 1, sizeof(SpStep)) != SP_OK)
    {
        plans->failed = true;
        return;
    }
    plans->steps[plans->n_steps++] = step;
    if (alone) sp_plan_end(plans);
}

void sp_plan_fix(SpPlans *plans, int32_t j, double value, SpFixReason why)
{
    add(plans, (SpStep) {SP_STEP_FIX, j, (int32_t) why, 0, value, 0.0, 0});
}

void sp_plan_bound(SpPlans *plans, int32_t j, SpSide side, double value,
                   int32_t proof)
{
    add(plans, (SpStep) {SP_STEP_BOUND, j, (int32_t) side, proof, value, 0.0, 0});
}

void sp_plan_side(SpPlans *plans, int32_t i, SpSide side, double value,
                  int32_t proof, double ratio)
{
    add(plans, (SpStep) {SP_STEP_SIDE, i, (int32_t) side, proof, value, ratio, 0});
}

void sp_plan_settle(SpPlans *plans, int32_t i, int32_t j)
{
    add(plans, (SpStep){SP_STEP_SETTLE, i, j, 0, 0.0, 0.0, 0});
}

void sp_plan_drop_row(SpPlans *plans, int32_t i, SpDropReason why,
                      const SpCombination *proof)
{
    const int32_t count = proof ? proof->count : 0;
    const int64_t data = plans->payload_idx.count;
    if (sp_int_reserve(&plans->payload_idx, data + count) != SP_OK ||
        sp_dbl_reserve(&plans->payload_val, data + count) != SP_OK)
    {
        plans->failed = true;
        return;
    }
    for (int32_t k = 0; k < count; ++k)
    {
        plans->payload_idx.data[data + k] = proof->row[k];
        plans->payload_val.data[data + k] = proof->weight[k];
    }
    plans->payload_idx.count = plans->payload_val.count = data + count;
    add(plans, (SpStep) {SP_STEP_DROP_ROW, i, (int32_t) why, count, 0.0, 0.0, data});
}

void sp_plan_substitute(SpPlans *plans, int32_t j, int32_t row, int32_t fill_limit)
{
    add(plans, (SpStep) {SP_STEP_SUBSTITUTE, j, row, fill_limit, 0.0, 0.0, 0});
}

void sp_plan_eliminate(SpPlans *plans, int32_t j, int32_t row, int32_t fill_limit)
{
    add(plans, (SpStep) {SP_STEP_ELIMINATE, j, row, fill_limit, 0.0, 0.0, 0});
}

void sp_plan_eliminate_block(SpPlans *plans, int32_t count, const int32_t *cols,
                             const int32_t *rows, int32_t fill_limit)
{
    const int64_t data = plans->payload_idx.count, end = data + 2 * (int64_t) count;
    if (sp_int_reserve(&plans->payload_idx, end) != SP_OK ||
        sp_dbl_reserve(&plans->payload_val, end) != SP_OK)
    {
        plans->failed = true;
        return;
    }
    for (int32_t k = 0; k < count; ++k)
    {
        plans->payload_idx.data[data + k] = cols[k];
        plans->payload_idx.data[data + count + k] = rows[k];
    }
    for (int64_t k = data; k < end; ++k) plans->payload_val.data[k] = 0.0;
    plans->payload_idx.count = plans->payload_val.count = end;
    add(plans,
        (SpStep) {SP_STEP_ELIMINATE_BLOCK, count, fill_limit, 0, 0.0, 0.0, data});
}

void sp_plan_relax_bounds(SpPlans *plans, int64_t count, const int32_t *cols)
{
    const int64_t data = plans->payload_idx.count, end = data + count;
    if (count > INT32_MAX || sp_int_reserve(&plans->payload_idx, end) != SP_OK ||
        sp_dbl_reserve(&plans->payload_val, end) != SP_OK)
    {
        plans->failed = true;
        return;
    }
    memcpy(plans->payload_idx.data + data, cols, (size_t) count * sizeof(int32_t));
    for (int64_t k = data; k < end; ++k) plans->payload_val.data[k] = 0.0;
    plans->payload_idx.count = plans->payload_val.count = end;
    add(plans,
        (SpStep) {SP_STEP_RELAX_BOUNDS, (int32_t) count, 0, 0, 0.0, 0.0, data});
}

void sp_plan_merge(SpPlans *plans, int32_t keep, int32_t drop, double scale)
{
    add(plans, (SpStep) {SP_STEP_MERGE, keep, drop, 0, scale, 0.0, 0});
}

void sp_plan_fix_at_infinity(SpPlans *plans, int32_t j, SpSide side)
{
    add(plans,
        (SpStep) {SP_STEP_FIX_AT_INFINITY, j, (int32_t) side, 0, 0.0, 0.0, 0});
}

void sp_plan_infeasible_row(SpPlans *plans, int32_t i)
{
    add(plans, (SpStep) {SP_STEP_INFEASIBLE_ROW, i, 0, 0, 0.0, 0.0, 0});
}

void sp_plan_unbounded_column(SpPlans *plans, int32_t j)
{
    add(plans, (SpStep) {SP_STEP_UNBOUNDED_COLUMN, j, 0, 0, 0.0, 0.0, 0});
}

void sp_plan_project(SpPlans *plans, int32_t j, int64_t max_fill, int32_t max_rows,
                     int32_t max_pairs)
{
    add(plans, (SpStep) {SP_STEP_PROJECT, j, max_rows, max_pairs, (double) max_fill,
                         0.0, 0});
}

void sp_plan_restrict_cone(SpPlans *plans, int32_t k, const SpConeProof *proof)
{
    const int32_t count = proof->count;
    const int64_t data = plans->payload_idx.count;
    if (sp_int_reserve(&plans->payload_idx, data + count) != SP_OK ||
        sp_dbl_reserve(&plans->payload_val, data + count) != SP_OK)
    {
        plans->failed = true;
        return;
    }
    for (int32_t t = 0; t < count; ++t)
    {
        plans->payload_idx.data[data + t] = proof->rows[t];
        plans->payload_val.data[data + t] = 0.0;
    }
    plans->payload_idx.count = plans->payload_val.count = data + count;
    /* the form and the side share b; the list is c entries from data */
    add(plans, (SpStep) {SP_STEP_RESTRICT_CONE, k,
                         (int32_t) proof->form | (int32_t) proof->side << 8, count,
                         (double) proof->row, 0.0, data});
}

void sp_plan_split_cone(SpPlans *plans, int32_t k)
{
    add(plans, (SpStep) {SP_STEP_SPLIT_CONE, k, 0, 0, 0.0, 0.0, 0});
}

void sp_plan_restrict_kernel(SpPlans *plans, int32_t k, int32_t row, SpSide side,
                             int32_t pivot, int64_t fill_limit)
{
    add(plans, (SpStep) {SP_STEP_RESTRICT_KERNEL, k, row, pivot, (double) fill_limit,
                         (double) side, 0});
}

void sp_plan_merge_indices(SpPlans *plans, int32_t k, int32_t tree, int32_t extra,
                           const int32_t *rows, bool input_rows)
{
    const int64_t data = plans->payload_idx.count;
    const int64_t end = data + 3 * ((int64_t) tree + extra);
    if (sp_int_reserve(&plans->payload_idx, end) != SP_OK ||
        sp_dbl_reserve(&plans->payload_val, end) != SP_OK)
    {
        plans->failed = true;
        return;
    }
    for (int64_t k3 = data; k3 < end; ++k3)
    {
        plans->payload_idx.data[k3] = rows[k3 - data];
        plans->payload_val.data[k3] = 0.0;
    }
    plans->payload_idx.count = plans->payload_val.count = end;
    add(plans, (SpStep) {SP_STEP_MERGE_INDICES, k, extra, tree,
                         input_rows ? 1.0 : 0.0, 0.0, data});
}

/* The payload holds the three in turn, each its starts, then its members. */
void sp_plan_fold(SpPlans *plans, const SpClasses *rows, const SpClasses *cols,
                  const SpClasses *cones)
{
    const SpClasses *classes[3] = {rows, cols, cones};
    const int64_t data = plans->payload_idx.count;
    int64_t end = data;
    for (int k = 0; k < 3; ++k)
        end +=
            classes[k]->count + 1 + (int64_t) classes[k]->start[classes[k]->count];
    if (sp_int_reserve(&plans->payload_idx, end) != SP_OK ||
        sp_dbl_reserve(&plans->payload_val, end) != SP_OK)
    {
        plans->failed = true;
        return;
    }
    int32_t *to = plans->payload_idx.data + data;
    for (int k = 0; k < 3; ++k)
    {
        const size_t starts = (size_t) classes[k]->count + 1;
        const size_t members = (size_t) classes[k]->start[classes[k]->count];
        memcpy(to, classes[k]->start, starts * sizeof(int32_t));
        memcpy(to + starts, classes[k]->member, members * sizeof(int32_t));
        to += starts + members;
    }
    for (int64_t k = data; k < end; ++k) plans->payload_val.data[k] = 0.0;
    plans->payload_idx.count = plans->payload_val.count = end;
    add(plans, (SpStep) {SP_STEP_FOLD, rows->count, cols->count, cones->count, 0.0,
                         0.0, data});
}

/* The classes sp_plan_fold put in the payload, and their primitive. */
static SpStatus fold(SpWorkspace *ws, const SpPlans *plans, const SpStep *s)
{
    const int32_t counts[3] = {s->a, s->b, s->c};
    const int32_t *from = plans->payload_idx.data + s->data;
    SpClasses classes[3];
    for (int k = 0; k < 3; ++k)
    {
        classes[k] = (SpClasses) {counts[k], from, from + counts[k] + 1};
        from += counts[k] + 1 + from[counts[k]];
    }
    return sp_fold(ws, &classes[0], &classes[1], &classes[2]);
}

void sp_plan_unbounded_cone(SpPlans *plans, int32_t k)
{
    add(plans, (SpStep) {SP_STEP_UNBOUNDED_CONE, k, 0, 0, 0.0, 0.0, 0});
}

void sp_plan_infeasible_affine(SpPlans *plans, int32_t r)
{
    add(plans, (SpStep) {SP_STEP_INFEASIBLE_AFFINE, r, 0, 0, 0.0, 0.0, 0});
}

void sp_plans_clear(SpPlans *plans)
{
    plans->n_steps = plans->n_plans = 0;
    plans->payload_idx.count = plans->payload_val.count = 0;
    plans->open = plans->failed = false;
}

void sp_plans_free(SpPlans *plans)
{
    free(plans->steps);
    free(plans->plans);
    sp_int_free(&plans->payload_idx);
    sp_dbl_free(&plans->payload_val);
    memset(plans, 0, sizeof(*plans));
}

/* The combination a drop_row step carries in the payload, or none. */
static SpCombination combination(const SpPlans *plans, const SpStep *s)
{
    if (s->c == 0) return (SpCombination) {0, NULL, NULL};
    return (SpCombination) {s->c, plans->payload_idx.data + s->data,
                            plans->payload_val.data + s->data};
}

SpStatus sp_step_apply(SpWorkspace *ws, const SpPlans *plans, int64_t step)
{
    const SpStep *s = &plans->steps[step];
    switch ((SpStepKind) s->kind)
    {
        case SP_STEP_FIX:
            return sp_fix(ws, s->a, s->x, (SpFixReason) s->b);
        case SP_STEP_BOUND:
            return sp_bound(ws, s->a, (SpSide) s->b, s->x, s->c);
        case SP_STEP_SIDE:
            return sp_side(ws, s->a, (SpSide) s->b, s->x, s->c, s->y);
        case SP_STEP_DROP_ROW:
        {
            const SpCombination proof = combination(plans, s);
            return sp_drop_row(ws, s->a, (SpDropReason) s->b,
                               proof.count > 0 ? &proof : NULL);
        }
        case SP_STEP_SUBSTITUTE:
            return sp_substitute(ws, s->a, s->b, s->c);
        case SP_STEP_MERGE:
            return sp_merge(ws, s->a, s->b, s->x);
        case SP_STEP_FIX_AT_INFINITY:
            return sp_fix_at_infinity(ws, s->a, (SpSide) s->b);
        case SP_STEP_INFEASIBLE_ROW:
            return sp_prove_infeasible_row(ws, s->a);
        case SP_STEP_UNBOUNDED_COLUMN:
            return sp_prove_unbounded_column(ws, s->a);
        case SP_STEP_PROJECT:
            return sp_project(ws, s->a, (int64_t) s->x, s->b, s->c);
        case SP_STEP_ELIMINATE:
            return sp_eliminate(ws, s->a, s->b, s->c);
        case SP_STEP_ELIMINATE_BLOCK:
        {
            const int32_t *cols = plans->payload_idx.data + s->data;
            return sp_eliminate_block(ws, s->a, cols, cols + s->a, s->b);
        }
        case SP_STEP_RESTRICT_CONE:
        {
            const SpConeProof proof = {
                (SpRestrictForm) (s->b & 0xff), (int32_t) s->x, (SpSide) (s->b >> 8),
                s->c, s->c > 0 ? plans->payload_idx.data + s->data : NULL};
            return sp_restrict_cone(ws, s->a, &proof);
        }
        case SP_STEP_SPLIT_CONE:
            return sp_split_cone(ws, s->a);
        case SP_STEP_UNBOUNDED_CONE:
            return sp_prove_unbounded_cone(ws, s->a);
        case SP_STEP_INFEASIBLE_AFFINE:
            return sp_prove_infeasible_affine(ws, s->a);
        case SP_STEP_RELAX_BOUNDS:
            return sp_relax_bounds(ws, s->a, plans->payload_idx.data + s->data);
        case SP_STEP_RESTRICT_KERNEL:
            return sp_restrict_kernel(ws, s->a, s->b, (SpSide) s->y, s->c,
                                      (int64_t) s->x);
        case SP_STEP_MERGE_INDICES:
            return sp_merge_indices(ws, s->a, s->c, s->b,
                                    plans->payload_idx.data + s->data, s->x != 0.0);
        case SP_STEP_FOLD:
            return fold(ws, plans, s);
        case SP_STEP_SETTLE:
            return sp_settle(ws, s->a, s->b);
    }
    return SP_REJECTED;
}
