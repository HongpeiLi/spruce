/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* What the parallel tests share: a workspace built from a small problem, a rule
 * run once and committed as the schedule commits, and the recovery of a reduced
 * point onto the original problem. */

#ifndef PF_TEST_PARALLEL_FIXTURE_H
#define PF_TEST_PARALLEL_FIXTURE_H

#include "primitives/primitives.h"
#include "recover/recover.h"
#include "schedule/rule.h"
#include "support.h"
#include "test.h"

#include <stdlib.h>

extern const PfRule pf_rule_parallel_rows, pf_rule_parallel_columns;

typedef struct
{
    TestProblem t;
    PfModel model;
    PfTape tape;
    PfWorkspace *ws;
    double x[T_MAX], y[T_MAX], z[T_MAX];
} Fixture;

static inline int open_fixture(Fixture *f)
{
    const PfNumerics nm = pf_numerics_default();
    memset(&f->tape, 0, sizeof(f->tape));
    CHECK(pf_model_copy(&f->model, &f->t.p) == PF_OK);
    CHECK(pf_ws_create(&f->ws, &f->model, &nm, &f->tape) == PF_OK);
    return 0;
}

static inline void close_fixture(Fixture *f)
{
    pf_ws_destroy(f->ws);
    pf_tape_free(&f->tape);
    pf_model_free(&f->model);
}

/* ---- Running rules ------------------------------------------------------ */

typedef struct
{
    PfStatus status; /* the first status other than PF_OK and PF_REJECTED */
    int64_t plans, steps, rejected;
} Outcome;

/* Runs a rule once on the given candidates and commits its plans in order, the
 * first rejected step ending its plan, as the schedule does. */
static inline Outcome run_on(Fixture *f, const PfRule *rule, const int32_t *rows,
                             int64_t n_rows, const int32_t *cols, int64_t n_cols)
{
    PfOptions options;
    pf_options_preset(&options, PREFOS_PRESET_IPM);
    PfPlans plans = {0};
    const PfContext ctx = {f->ws, &options, rows, cols, n_rows, n_cols, &plans};
    rule->find(&ctx);
    Outcome out = {plans.failed ? PF_NO_MEMORY : PF_OK, plans.n_plans, 0, 0};
    for (int64_t p = 0; p < plans.n_plans && out.status == PF_OK; ++p)
        for (int64_t s = 0; s < plans.plans[p].count; ++s)
        {
            const PfStatus status =
                pf_step_apply(f->ws, &plans.steps[plans.plans[p].first + s]);
            if (status == PF_REJECTED)
            {
                ++out.rejected;
                break;
            }
            if (status != PF_OK)
            {
                out.status = status;
                break;
            }
            ++out.steps;
        }
    pf_plans_free(&plans);
    return out;
}

/* Every live row and column is a candidate, as on a rule's first run. */
static inline Outcome run_rule(Fixture *f, const PfRule *rule)
{
    int32_t rows[T_MAX], cols[T_MAX];
    int64_t n_rows = 0, n_cols = 0;
    for (int32_t i = 0; i < f->ws->m; ++i)
        if (pf_ws_row_live(f->ws, i)) rows[n_rows++] = i;
    for (int32_t j = 0; j < f->ws->n; ++j)
        if (pf_ws_col_live(f->ws, j)) cols[n_cols++] = j;
    return run_on(f, rule, rows, n_rows, cols, n_cols);
}

/* ---- Recovering --------------------------------------------------------- */

/* Places a point of the current workspace, in reduced numbering, into the
 * workspace's numbering; any of the vectors may be NULL. */
static inline bool scatter(Fixture *f, const double *x, const double *y,
                           const double *z)
{
    PfModel reduced;
    int32_t *col_of, *row_of;
    if (pf_ws_emit(f->ws, &reduced, &col_of, &row_of) != PF_OK) return false;
    memset(f->x, 0, sizeof(f->x));
    memset(f->y, 0, sizeof(f->y));
    memset(f->z, 0, sizeof(f->z));
    for (int32_t k = 0; k < reduced.n; ++k)
    {
        if (x) f->x[col_of[k]] = x[k];
        if (z) f->z[col_of[k]] = z[k];
    }
    for (int32_t r = 0; y && r < reduced.m; ++r) f->y[row_of[r]] = y[r];
    pf_model_free(&reduced);
    free(col_of);
    free(row_of);
    return true;
}

static inline PfStatus replay(Fixture *f, PreFOSRecovery kind)
{
    PfRecoverState state = {kind, 1e-9, f->x, f->y, f->z};
    const PfStatus status = pf_replay(&f->tape, &state, false);
    if (kind == PREFOS_PRIMAL_DUAL || kind == PREFOS_FARKAS)
        pf_derive_z(&f->model, kind, f->x, f->y, NULL, f->z);
    return status;
}

/* Recovers a primal-dual point and returns its KKT violation on the original. */
static inline double recover(Fixture *f, const double *x, const double *y,
                             const double *z)
{
    if (!scatter(f, x, y, z) || replay(f, PREFOS_PRIMAL_DUAL) != PF_OK)
        return INFINITY;
    return test_kkt(&f->t.p, f->x, f->y, f->z);
}

#endif
