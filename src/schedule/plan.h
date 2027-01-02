/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Plans: what a rule proposes. A plan is a short sequence of primitive calls,
 * applied in order by the committer; the first rejected step ends the plan. Because
 * every primitive checks its own precondition and is an equivalence on its own, a
 * plan that ends early still leaves a valid problem. */

#ifndef SP_PLAN_H
#define SP_PLAN_H

#include "core/vec.h"
#include "primitives/primitives.h"

typedef enum
{
    SP_STEP_FIX,
    SP_STEP_BOUND,
    SP_STEP_SIDE,
    SP_STEP_DROP_ROW,
    SP_STEP_SUBSTITUTE,
    SP_STEP_MERGE,
    SP_STEP_FIX_AT_INFINITY,
    SP_STEP_INFEASIBLE_ROW,
    SP_STEP_UNBOUNDED_COLUMN,
    SP_STEP_PROJECT,
    SP_STEP_ELIMINATE,
    SP_STEP_ELIMINATE_BLOCK,
    SP_STEP_RESTRICT_CONE,
    SP_STEP_SPLIT_CONE,
    SP_STEP_UNBOUNDED_CONE,
    SP_STEP_INFEASIBLE_AFFINE,
    SP_STEP_RELAX_BOUNDS,
    SP_STEP_RESTRICT_KERNEL,
    SP_STEP_MERGE_INDICES,
    SP_STEP_FOLD,
    SP_STEP_SETTLE
} SpStepKind;

/* The arguments of one primitive call; see the sp_plan_* helpers for their meaning.
 * A step with data of variable length, such as the rows and weights of a
 * combination, holds it in the payload of its plans: c entries from `data` on. */
typedef struct
{
    uint8_t kind;
    int32_t a, b, c;
    double x, y;
    int64_t data;
} SpStep;

typedef struct
{
    int64_t first, count;
} SpPlan;

typedef struct
{
    SpStep *steps;
    int64_t n_steps, step_capacity;
    SpPlan *plans;
    int64_t n_plans, plan_capacity;
    /* The payload: (index, value) pairs that steps refer to, owned by the plans
     * and cleared with them. */
    SpIntVec payload_idx;
    SpDblVec payload_val;
    bool open, failed;
} SpPlans;

/* Steps between begin and end form one plan; a step outside is a plan of its own. */
void sp_plan_begin(SpPlans *plans);
void sp_plan_end(SpPlans *plans);

void sp_plan_fix(SpPlans *plans, int32_t j, double value, SpFixReason why);
void sp_plan_bound(SpPlans *plans, int32_t j, SpSide side, double value,
                   int32_t proof);
void sp_plan_side(SpPlans *plans, int32_t i, SpSide side, double value,
                  int32_t proof, double ratio);
/* sp_settle: row i becomes an equation at the side to which x_j brings it. */
void sp_plan_settle(SpPlans *plans, int32_t i, int32_t j);
/* The rows and weights of `proof`, if any, are copied into the payload. */
void sp_plan_drop_row(SpPlans *plans, int32_t i, SpDropReason why,
                      const SpCombination *proof);
/* fill_limit: the most nnz(A) + nnz(upper triangle of Q) + nnz(G) may grow. */
void sp_plan_substitute(SpPlans *plans, int32_t j, int32_t row, int32_t fill_limit);
/* sp_eliminate: sp_substitute that leaves nothing of the row. */
void sp_plan_eliminate(SpPlans *plans, int32_t j, int32_t row, int32_t fill_limit);
/* sp_eliminate_block: columns cols[k] through rows rows[k], k < count, copied into
 * the payload (the columns, then the rows). */
void sp_plan_eliminate_block(SpPlans *plans, int32_t count, const int32_t *cols,
                             const int32_t *rows, int32_t fill_limit);
/* sp_relax_bounds: the columns cols[k], k < count, in the order to visit them,
 * copied into the payload. */
void sp_plan_relax_bounds(SpPlans *plans, int64_t count, const int32_t *cols);
void sp_plan_merge(SpPlans *plans, int32_t keep, int32_t drop, double scale);
void sp_plan_fix_at_infinity(SpPlans *plans, int32_t j, SpSide side);
void sp_plan_infeasible_row(SpPlans *plans, int32_t i);
void sp_plan_unbounded_column(SpPlans *plans, int32_t j);
/* The limits of sp_project: change of nnz(A), rows added, pairs combined. */
void sp_plan_project(SpPlans *plans, int32_t j, int64_t max_fill, int32_t max_rows,
                     int32_t max_pairs);

/* sp_restrict_cone: the rows of the proof's list, if any, are copied into the
 * payload. */
void sp_plan_restrict_cone(SpPlans *plans, int32_t k, const SpConeProof *proof);
void sp_plan_split_cone(SpPlans *plans, int32_t k);
/* sp_restrict_kernel: cone k, the proof row and its side, the pivot column, and the
 * fill limit. */
void sp_plan_restrict_kernel(SpPlans *plans, int32_t k, int32_t row, SpSide side,
                             int32_t pivot, int64_t fill_limit);
/* sp_merge_indices: cone k and the three rows of each of `tree` pairs of its forest
 * and `extra` pairs of proof terms after them, copied into the payload; whether its
 * rows must be the input's. */
void sp_plan_merge_indices(SpPlans *plans, int32_t k, int32_t tree, int32_t extra,
                           const int32_t *rows, bool input_rows);
/* sp_fold: the classes of rows, of columns and of cones, copied into the payload. */
void sp_plan_fold(SpPlans *plans, const SpClasses *rows, const SpClasses *cols,
                  const SpClasses *cones);
void sp_plan_unbounded_cone(SpPlans *plans, int32_t k);
void sp_plan_infeasible_affine(SpPlans *plans, int32_t r);

void sp_plans_clear(SpPlans *plans);
void sp_plans_free(SpPlans *plans);

/* Applies step s of the plans through its primitive. */
SpStatus sp_step_apply(SpWorkspace *ws, const SpPlans *plans, int64_t s);

#endif
