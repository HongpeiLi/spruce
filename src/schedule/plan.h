/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Plans (design §8): what a rule proposes. A plan is a short sequence of primitive
 * calls, applied in order by the committer; the first rejected step ends the plan.
 * Because every primitive checks its own precondition and is an equivalence on its
 * own, a plan that ends early still leaves a valid problem. */

#ifndef PF_PLAN_H
#define PF_PLAN_H

#include "core/vec.h"
#include "primitives/primitives.h"

typedef enum
{
    PF_STEP_FIX,
    PF_STEP_BOUND,
    PF_STEP_SIDE,
    PF_STEP_DROP_ROW,
    PF_STEP_SUBSTITUTE,
    PF_STEP_MERGE,
    PF_STEP_FIX_AT_INFINITY,
    PF_STEP_INFEASIBLE_ROW,
    PF_STEP_UNBOUNDED_COLUMN,
    PF_STEP_PROJECT,
    PF_STEP_ELIMINATE,
    PF_STEP_ELIMINATE_BLOCK,
    PF_STEP_RESTRICT_CONE,
    PF_STEP_SPLIT_CONE,
    PF_STEP_UNBOUNDED_CONE,
    PF_STEP_INFEASIBLE_AFFINE,
    PF_STEP_RELAX_BOUNDS
} PfStepKind;

/* The arguments of one primitive call; see the pf_plan_* helpers for their meaning.
 * A step with data of variable length, such as the rows and weights of a
 * combination, holds it in the payload of its plans: c entries from `data` on. */
typedef struct
{
    uint8_t kind;
    int32_t a, b, c;
    double x, y;
    int64_t data;
} PfStep;

typedef struct
{
    int64_t first, count;
} PfPlan;

typedef struct
{
    PfStep *steps;
    int64_t n_steps, step_capacity;
    PfPlan *plans;
    int64_t n_plans, plan_capacity;
    /* The payload: (index, value) pairs that steps refer to, owned by the plans
     * and cleared with them. */
    PfIntVec payload_idx;
    PfDblVec payload_val;
    bool open, failed;
} PfPlans;

/* Steps between begin and end form one plan; a step outside is a plan of its own. */
void pf_plan_begin(PfPlans *plans);
void pf_plan_end(PfPlans *plans);

void pf_plan_fix(PfPlans *plans, int32_t j, double value, PfFixReason why);
void pf_plan_bound(PfPlans *plans, int32_t j, PfSide side, double value,
                   int32_t proof);
void pf_plan_side(PfPlans *plans, int32_t i, PfSide side, double value,
                  int32_t proof, double ratio);
/* The rows and weights of `proof`, if any, are copied into the payload. */
void pf_plan_drop_row(PfPlans *plans, int32_t i, PfDropReason why,
                      const PfCombination *proof);
/* fill_limit: the most nnz(A) + nnz(upper triangle of Q) may grow (design §8). */
void pf_plan_substitute(PfPlans *plans, int32_t j, int32_t row, int32_t fill_limit);
/* pf_eliminate: pf_substitute that leaves nothing of the row. */
void pf_plan_eliminate(PfPlans *plans, int32_t j, int32_t row, int32_t fill_limit);
/* pf_eliminate_block: columns cols[k] through rows rows[k], k < count, copied into
 * the payload (the columns, then the rows). */
void pf_plan_eliminate_block(PfPlans *plans, int32_t count, const int32_t *cols,
                             const int32_t *rows, int32_t fill_limit);
/* pf_relax_bounds: the columns cols[k], k < count, in the order to visit them,
 * copied into the payload. */
void pf_plan_relax_bounds(PfPlans *plans, int64_t count, const int32_t *cols);
void pf_plan_merge(PfPlans *plans, int32_t keep, int32_t drop, double scale);
void pf_plan_fix_at_infinity(PfPlans *plans, int32_t j, PfSide side);
void pf_plan_infeasible_row(PfPlans *plans, int32_t i);
void pf_plan_unbounded_column(PfPlans *plans, int32_t j);
/* The limits of pf_project: change of nnz(A), rows added, pairs combined. */
void pf_plan_project(PfPlans *plans, int32_t j, int64_t max_fill, int32_t max_rows,
                     int32_t max_pairs);

/* pf_restrict_cone: the rows of the proof's list, if any, are copied into the
 * payload. */
void pf_plan_restrict_cone(PfPlans *plans, int32_t k, const PfConeProof *proof);
void pf_plan_split_cone(PfPlans *plans, int32_t k);
void pf_plan_unbounded_cone(PfPlans *plans, int32_t k);
void pf_plan_infeasible_affine(PfPlans *plans, int32_t r);

void pf_plans_clear(PfPlans *plans);
void pf_plans_free(PfPlans *plans);

/* Applies step s of the plans through its primitive. */
PfStatus pf_step_apply(PfWorkspace *ws, const PfPlans *plans, int64_t s);

#endif
