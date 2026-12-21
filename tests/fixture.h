/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* What the tests of primitives and rules on a workspace share: a workspace built
 * from a small problem, a rule run once and committed as the schedule commits, and
 * the recovery of a point of the reduced problem onto the original problem. */

#ifndef SP_TEST_FIXTURE_H
#define SP_TEST_FIXTURE_H

#include "primitives/primitives.h"
#include "recover/recover.h"
#include "schedule/rule.h"
#include "support.h"
#include "test.h"

#include <stdlib.h>

/* Rows of the workspace, generated ones included. */
#define FIXTURE_ROWS 64

typedef struct
{
    TestProblem t;
    SpModel model;
    SpTape tape;
    SpWorkspace *ws;
    /* the point being recovered, in the workspace's numbering */
    double x[T_MAX], y[FIXTURE_ROWS], z[T_MAX];
    double
        w[T_MAX]; /* the factor point D(Rx + h) of the reduced x, when R has rows */
    bool factor;
    double reduced_kkt; /* of the placed primal-dual point, on the reduced problem */
} Fixture;

static inline int open_fixture(Fixture *f)
{
    const SpNumerics nm = sp_numerics_default();
    memset(&f->tape, 0, sizeof(f->tape));
    CHECK(sp_model_copy(&f->model, &f->t.p) == SP_OK);
    CHECK(sp_ws_create(&f->ws, &f->model, &nm, &f->tape) == SP_OK);
    return 0;
}

static inline void close_fixture(Fixture *f)
{
    sp_ws_destroy(f->ws);
    sp_tape_free(&f->tape);
    sp_model_free(&f->model);
}

/* ---- Running rules ------------------------------------------------------ */

typedef struct
{
    SpStatus status; /* the first status other than SP_OK and SP_REJECTED */
    int64_t plans, steps, rejected;
} Outcome;

/* Runs a rule once on the given candidates and commits its plans in order, the
 * first rejected step ending its plan, as the schedule does. */
static inline Outcome run_on(Fixture *f, const SpRule *rule, const int32_t *rows,
                             int64_t n_rows, const int32_t *cols, int64_t n_cols)
{
    SpOptions options;
    sp_options_preset(&options, SPRUCE_PRESET_IPM);
    SpPlans plans = {0};
    const SpContext ctx = {f->ws, &options, rows, cols, n_rows, n_cols, &plans};
    rule->find(&ctx);
    Outcome out = {plans.failed ? SP_NO_MEMORY : SP_OK, plans.n_plans, 0, 0};
    for (int64_t p = 0; p < plans.n_plans && out.status == SP_OK; ++p)
        for (int64_t s = 0; s < plans.plans[p].count; ++s)
        {
            const SpStatus status =
                sp_step_apply(f->ws, &plans, plans.plans[p].first + s);
            if (status == SP_REJECTED)
            {
                ++out.rejected;
                break;
            }
            if (status != SP_OK)
            {
                out.status = status;
                break;
            }
            ++out.steps;
        }
    sp_plans_free(&plans);
    return out;
}

/* Every live row and column is a candidate, as on a rule's first run. */
static inline Outcome run_rule(Fixture *f, const SpRule *rule)
{
    int32_t rows[T_MAX], cols[T_MAX];
    int64_t n_rows = 0, n_cols = 0;
    for (int32_t i = 0; i < f->ws->m; ++i)
        if (sp_ws_row_live(f->ws, i)) rows[n_rows++] = i;
    for (int32_t j = 0; j < f->ws->n; ++j)
        if (sp_ws_col_live(f->ws, j)) cols[n_cols++] = j;
    return run_on(f, rule, rows, n_rows, cols, n_cols);
}

/* ---- Recovering --------------------------------------------------------- */

/* Places a point of the reduced problem, in reduced numbering, at its workspace
 * indices; any of the vectors may be NULL. A primal-dual point's KKT violation on
 * the reduced problem goes to reduced_kkt, and the factor point of x to w. */
static inline bool place(Fixture *f, const double *x, const double *y,
                         const double *z)
{
    SpModel reduced;
    int32_t *col_of, *row_of;
    if (sp_ws_emit(f->ws, &reduced, &col_of, &row_of) != SP_OK) return false;
    SpruceProblem view;
    SpruceCone cones[1];
    sp_model_view(&reduced, &view, cones);
    f->reduced_kkt = x && y && z ? test_kkt(&view, x, y, z) : 0.0;
    f->factor = x && reduced.R.rows > 0;
    if (f->factor) sp_factor_point(&reduced.R, f->model.D, f->ws->h_R, x, f->w);
    memset(f->x, 0, sizeof(f->x));
    memset(f->y, 0, sizeof(f->y));
    memset(f->z, 0, sizeof(f->z));
    for (int32_t k = 0; k < reduced.n; ++k)
    {
        if (x) f->x[col_of[k]] = x[k];
        if (z) f->z[col_of[k]] = z[k];
    }
    for (int32_t r = 0; y && r < reduced.m; ++r) f->y[row_of[r]] = y[r];
    sp_model_free(&reduced);
    free(col_of);
    free(row_of);
    return true;
}

/* Replays the tape on the placed point and derives z on the original problem. */
static inline SpStatus replay_placed(Fixture *f, SpruceRecovery kind)
{
    SpRecoverState state = {.kind = kind,
                            .tolerance = 1e-9,
                            .x = f->x,
                            .y = f->y,
                            .z = f->z,
                            .w = kind == SPRUCE_PRIMAL_DUAL && f->factor ? f->w
                                                                         : NULL};
    const SpStatus status = sp_replay(&f->tape, &state, false);
    if (kind == SPRUCE_PRIMAL_DUAL || kind == SPRUCE_FARKAS)
        sp_derive_z(&f->model, kind, f->x, f->y, NULL, f->z);
    return status;
}

static inline SpStatus replay(Fixture *f, SpruceRecovery kind, const double *x,
                              const double *y, const double *z)
{
    return place(f, x, y, z) ? replay_placed(f, kind) : SP_NO_MEMORY;
}

/* The measures of a primal-dual point by spruce_evaluate, which shares no code with
 * recovery; infinite when the point cannot be measured. */
static inline SpruceResiduals audit(const SpruceProblem *p, const double *x,
                                    const double *y, const double *z)
{
    SpruceResiduals r;
    const SprucePointView view = {x, y, z, NULL};
    if (spruce_evaluate(p, SPRUCE_PRIMAL_DUAL, &view, &r) != SPRUCE_OK)
        r.primal_residual = r.dual_residual = r.dual_cone_residual =
            r.complementarity = INFINITY;
    return r;
}

static inline double worst(const SpruceResiduals *r)
{
    return fmax(fmax(r->primal_residual, r->dual_residual),
                fmax(r->dual_cone_residual, r->complementarity));
}

/* Recovers a primal-dual point and returns its KKT violation on the original. */
static inline double recover(Fixture *f, const double *x, const double *y,
                             const double *z)
{
    return replay(f, SPRUCE_PRIMAL_DUAL, x, y, z) == SP_OK
               ? test_kkt(&f->t.p, f->x, f->y, f->z)
               : INFINITY;
}

#endif
