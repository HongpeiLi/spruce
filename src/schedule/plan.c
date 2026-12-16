/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "plan.h"

#include <string.h>

void pf_plan_begin(PfPlans *plans)
{
    if (pf_grow((void **) &plans->plans, &plans->plan_capacity, plans->n_plans + 1,
                sizeof(PfPlan)) != PF_OK)
    {
        plans->failed = true;
        return;
    }
    plans->plans[plans->n_plans] = (PfPlan) {plans->n_steps, 0};
    plans->open = true;
}

void pf_plan_end(PfPlans *plans)
{
    if (!plans->open) return;
    PfPlan *plan = &plans->plans[plans->n_plans];
    plan->count = plans->n_steps - plan->first;
    plans->n_plans += plan->count > 0;
    plans->open = false;
}

static void add(PfPlans *plans, PfStep step)
{
    const bool alone = !plans->open;
    if (alone) pf_plan_begin(plans);
    if (plans->failed || pf_grow((void **) &plans->steps, &plans->step_capacity,
                                 plans->n_steps + 1, sizeof(PfStep)) != PF_OK)
    {
        plans->failed = true;
        return;
    }
    plans->steps[plans->n_steps++] = step;
    if (alone) pf_plan_end(plans);
}

void pf_plan_fix(PfPlans *plans, int32_t j, double value, PfFixReason why)
{
    add(plans, (PfStep) {PF_STEP_FIX, j, (int32_t) why, 0, value, 0.0, 0});
}

void pf_plan_bound(PfPlans *plans, int32_t j, PfSide side, double value,
                   int32_t proof)
{
    add(plans, (PfStep) {PF_STEP_BOUND, j, (int32_t) side, proof, value, 0.0, 0});
}

void pf_plan_side(PfPlans *plans, int32_t i, PfSide side, double value,
                  int32_t proof, double ratio)
{
    add(plans, (PfStep) {PF_STEP_SIDE, i, (int32_t) side, proof, value, ratio, 0});
}

void pf_plan_drop_row(PfPlans *plans, int32_t i, PfDropReason why,
                      const PfCombination *proof)
{
    const int32_t count = proof ? proof->count : 0;
    const int64_t data = plans->payload_idx.count;
    if (pf_int_reserve(&plans->payload_idx, data + count) != PF_OK ||
        pf_dbl_reserve(&plans->payload_val, data + count) != PF_OK)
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
    add(plans, (PfStep) {PF_STEP_DROP_ROW, i, (int32_t) why, count, 0.0, 0.0, data});
}

void pf_plan_substitute(PfPlans *plans, int32_t j, int32_t row, int32_t fill_limit)
{
    add(plans, (PfStep) {PF_STEP_SUBSTITUTE, j, row, fill_limit, 0.0, 0.0, 0});
}

void pf_plan_eliminate(PfPlans *plans, int32_t j, int32_t row, int32_t fill_limit)
{
    add(plans, (PfStep) {PF_STEP_ELIMINATE, j, row, fill_limit, 0.0, 0.0, 0});
}

void pf_plan_eliminate_block(PfPlans *plans, int32_t count, const int32_t *cols,
                             const int32_t *rows, int32_t fill_limit)
{
    const int64_t data = plans->payload_idx.count, end = data + 2 * (int64_t) count;
    if (pf_int_reserve(&plans->payload_idx, end) != PF_OK ||
        pf_dbl_reserve(&plans->payload_val, end) != PF_OK)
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
        (PfStep) {PF_STEP_ELIMINATE_BLOCK, count, fill_limit, 0, 0.0, 0.0, data});
}

void pf_plan_relax_bounds(PfPlans *plans, int64_t count, const int32_t *cols)
{
    const int64_t data = plans->payload_idx.count, end = data + count;
    if (count > INT32_MAX || pf_int_reserve(&plans->payload_idx, end) != PF_OK ||
        pf_dbl_reserve(&plans->payload_val, end) != PF_OK)
    {
        plans->failed = true;
        return;
    }
    memcpy(plans->payload_idx.data + data, cols, (size_t) count * sizeof(int32_t));
    for (int64_t k = data; k < end; ++k) plans->payload_val.data[k] = 0.0;
    plans->payload_idx.count = plans->payload_val.count = end;
    add(plans,
        (PfStep){PF_STEP_RELAX_BOUNDS, (int32_t) count, 0, 0, 0.0, 0.0, data});
}

void pf_plan_merge(PfPlans *plans, int32_t keep, int32_t drop, double scale)
{
    add(plans, (PfStep) {PF_STEP_MERGE, keep, drop, 0, scale, 0.0, 0});
}

void pf_plan_fix_at_infinity(PfPlans *plans, int32_t j, PfSide side)
{
    add(plans, (PfStep) {PF_STEP_FIX_AT_INFINITY, j, (int32_t) side, 0, 0.0, 0.0, 0});
}

void pf_plan_infeasible_row(PfPlans *plans, int32_t i)
{
    add(plans, (PfStep) {PF_STEP_INFEASIBLE_ROW, i, 0, 0, 0.0, 0.0, 0});
}

void pf_plan_unbounded_column(PfPlans *plans, int32_t j)
{
    add(plans, (PfStep) {PF_STEP_UNBOUNDED_COLUMN, j, 0, 0, 0.0, 0.0, 0});
}

void pf_plan_project(PfPlans *plans, int32_t j, int64_t max_fill, int32_t max_rows,
                     int32_t max_pairs)
{
    add(plans, (PfStep) {PF_STEP_PROJECT, j, max_rows, max_pairs, (double) max_fill,
                         0.0, 0});
}

void pf_plan_restrict_cone(PfPlans *plans, int32_t k, const PfConeProof *proof)
{
    const int32_t count = proof->count;
    const int64_t data = plans->payload_idx.count;
    if (pf_int_reserve(&plans->payload_idx, data + count) != PF_OK ||
        pf_dbl_reserve(&plans->payload_val, data + count) != PF_OK)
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
    add(plans, (PfStep){PF_STEP_RESTRICT_CONE, k,
                        (int32_t) proof->form | (int32_t) proof->side << 8, count,
                        (double) proof->row, 0.0, data});
}

void pf_plan_split_cone(PfPlans *plans, int32_t k)
{
    add(plans, (PfStep){PF_STEP_SPLIT_CONE, k, 0, 0, 0.0, 0.0, 0});
}

void pf_plan_unbounded_cone(PfPlans *plans, int32_t k)
{
    add(plans, (PfStep){PF_STEP_UNBOUNDED_CONE, k, 0, 0, 0.0, 0.0, 0});
}

void pf_plan_infeasible_affine(PfPlans *plans, int32_t r)
{
    add(plans, (PfStep){PF_STEP_INFEASIBLE_AFFINE, r, 0, 0, 0.0, 0.0, 0});
}

void pf_plans_clear(PfPlans *plans)
{
    plans->n_steps = plans->n_plans = 0;
    plans->payload_idx.count = plans->payload_val.count = 0;
    plans->open = plans->failed = false;
}

void pf_plans_free(PfPlans *plans)
{
    free(plans->steps);
    free(plans->plans);
    pf_int_free(&plans->payload_idx);
    pf_dbl_free(&plans->payload_val);
    memset(plans, 0, sizeof(*plans));
}

/* The combination a drop_row step carries in the payload, or none. */
static PfCombination combination(const PfPlans *plans, const PfStep *s)
{
    if (s->c == 0) return (PfCombination) {0, NULL, NULL};
    return (PfCombination) {s->c, plans->payload_idx.data + s->data,
                            plans->payload_val.data + s->data};
}

PfStatus pf_step_apply(PfWorkspace *ws, const PfPlans *plans, int64_t step)
{
    const PfStep *s = &plans->steps[step];
    switch ((PfStepKind) s->kind)
    {
        case PF_STEP_FIX:
            return pf_fix(ws, s->a, s->x, (PfFixReason) s->b);
        case PF_STEP_BOUND:
            return pf_bound(ws, s->a, (PfSide) s->b, s->x, s->c);
        case PF_STEP_SIDE:
            return pf_side(ws, s->a, (PfSide) s->b, s->x, s->c, s->y);
        case PF_STEP_DROP_ROW:
        {
            const PfCombination proof = combination(plans, s);
            return pf_drop_row(ws, s->a, (PfDropReason) s->b,
                               proof.count > 0 ? &proof : NULL);
        }
        case PF_STEP_SUBSTITUTE:
            return pf_substitute(ws, s->a, s->b, s->c);
        case PF_STEP_MERGE:
            return pf_merge(ws, s->a, s->b, s->x);
        case PF_STEP_FIX_AT_INFINITY:
            return pf_fix_at_infinity(ws, s->a, (PfSide) s->b);
        case PF_STEP_INFEASIBLE_ROW:
            return pf_prove_infeasible_row(ws, s->a);
        case PF_STEP_UNBOUNDED_COLUMN:
            return pf_prove_unbounded_column(ws, s->a);
        case PF_STEP_PROJECT:
            return pf_project(ws, s->a, (int64_t) s->x, s->b, s->c);
        case PF_STEP_ELIMINATE:
            return pf_eliminate(ws, s->a, s->b, s->c);
        case PF_STEP_ELIMINATE_BLOCK:
        {
            const int32_t *cols = plans->payload_idx.data + s->data;
            return pf_eliminate_block(ws, s->a, cols, cols + s->a, s->b);
        }
        case PF_STEP_RESTRICT_CONE:
        {
            const PfConeProof proof = {
                (PfRestrictForm) (s->b & 0xff), (int32_t) s->x, (PfSide) (s->b >> 8),
                s->c, s->c > 0 ? plans->payload_idx.data + s->data : NULL};
            return pf_restrict_cone(ws, s->a, &proof);
        }
        case PF_STEP_SPLIT_CONE:
            return pf_split_cone(ws, s->a);
        case PF_STEP_UNBOUNDED_CONE:
            return pf_prove_unbounded_cone(ws, s->a);
        case PF_STEP_INFEASIBLE_AFFINE:
            return pf_prove_infeasible_affine(ws, s->a);
        case PF_STEP_RELAX_BOUNDS:
            return pf_relax_bounds(ws, s->a, plans->payload_idx.data + s->data);
    }
    return PF_REJECTED;
}
