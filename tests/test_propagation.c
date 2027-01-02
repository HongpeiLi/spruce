/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Activity propagation, redundant rows and sides, and redundant bounds: each rule on
 * a workspace, then end to end through the public interface, where the reduced
 * problem is solved by hand and the recovered point must satisfy the KKT conditions
 * of the original problem. */

#include "core/maintain.h"
#include "recover/recover.h"
#include "schedule/rule.h"
#include "support.h"
#include "test.h"

#include <stdlib.h>

extern const SpRule sp_rule_propagation, sp_rule_redundant_rows,
    sp_rule_relax_bounds;

typedef struct
{
    TestProblem t;
    SpModel model;
    SpTape tape;
    SpWorkspace *ws;
    SpOptions options;
    SpPlans plans;
} Fixture;

static int open_fixture(Fixture *f, SprucePreset preset)
{
    memset(&f->tape, 0, sizeof(f->tape));
    memset(&f->plans, 0, sizeof(f->plans));
    sp_options_preset(&f->options, preset);
    const SpNumerics nm = sp_options_numerics(&f->options);
    CHECK(sp_model_copy(&f->model, &f->t.p) == SP_OK);
    CHECK(sp_ws_create(&f->ws, &f->model, &nm, &f->tape) == SP_OK);
    return 0;
}

static void close_fixture(Fixture *f)
{
    sp_plans_free(&f->plans);
    sp_ws_destroy(f->ws);
    sp_tape_free(&f->tape);
    sp_model_free(&f->model);
}

/* Runs a rule with every live row and column a candidate, and commits its plans as
 * the schedule does. The candidates come last index first, so that a result that
 * depends on their order shows. */
static SpStatus apply_rule(Fixture *f, const SpRule *rule)
{
    int32_t rows[T_MAX], cols[T_MAX];
    int64_t n_rows = 0, n_cols = 0;
    for (int32_t i = f->ws->m - 1; i >= 0; --i)
        if (sp_ws_row_live(f->ws, i)) rows[n_rows++] = i;
    for (int32_t j = f->ws->n - 1; j >= 0; --j)
        if (sp_ws_col_live(f->ws, j)) cols[n_cols++] = j;
    sp_plans_clear(&f->plans);
    const SpContext ctx = {f->ws,  &f->options, rows,     cols,
                           n_rows, n_cols,      &f->plans};
    rule->find(&ctx);
    if (f->plans.failed) return SP_NO_MEMORY;
    for (int64_t p = 0; p < f->plans.n_plans; ++p)
        for (int64_t s = 0; s < f->plans.plans[p].count; ++s)
        {
            const SpStatus status =
                sp_step_apply(f->ws, &f->plans, f->plans.plans[p].first + s);
            if (status == SP_REJECTED) break;
            if (status != SP_OK) return status;
        }
    return SP_OK;
}

/* The proof row of record r, a bound record. */
static int32_t proof_of(const Fixture *f, int64_t r)
{
    const SpRecord record = sp_tape_record(&f->tape, r);
    return record.kind == SP_REC_BOUND ? record.idx[2] : -2;
}

/* Options for the public interface with the rules of other files switched off, so
 * that the reduced problems depend on the rules under test. */
static SpruceOptions *options_for(SprucePreset preset)
{
    SpruceOptions *o = spruce_options_create(preset);
    const char *others[] = {"rule_dual_fixing",
                            "rule_singleton_columns",
                            "rule_singleton_inequalities",
                            "rule_doubleton_equations",
                            "rule_doubleton_inequalities",
                            "rule_parallel_rows",
                            "rule_parallel_columns",
                            "rule_projection"};
    for (size_t k = 0; o && k < sizeof(others) / sizeof(others[0]); ++k)
        if (spruce_options_set(o, others[k], 0.0) != SPRUCE_OK)
        {
            spruce_options_free(o);
            return NULL;
        }
    return o;
}

static SpruceStatus presolve(const TestProblem *t, SpruceOptions *o,
                             SprucePresolver **p)
{
    SpruceStatus status = o ? spruce_create(&t->p, o, p) : SPRUCE_NO_MEMORY;
    spruce_options_free(o);
    return status == SPRUCE_OK ? spruce_presolve(*p) : status;
}

/* Recovers a primal-dual point of the original problem from a solution of the
 * reduced one and returns its KKT violation. */
static double round_trip(const SprucePresolver *p, const SpruceProblem *original,
                         const double *x, const double *y, const double *z,
                         double *ox, double *oy, double *oz)
{
    const SpruceRequest request = {SPRUCE_PRIMAL_DUAL, false, 1e-9};
    const SprucePointView view = {x, y, z, NULL};
    SprucePoint point = {ox, oy, oz, NULL};
    if (spruce_recover(p, &request, &view, &point) != SPRUCE_OK) return INFINITY;
    return test_kkt(original, ox, oy, oz);
}

/* ---- Propagation -------------------------------------------------------- */

/* A chain whose rows come in the reverse order of the propagation:
 *   r0: x2 - x3 >= 0,  r1: x1 - x2 >= 0,  r2: x0 + x1 <= 4,
 *   x0 in [1, 10], x1, x2, x3 in [0, 10],  min -x3. */
static void chain_problem(TestProblem *t)
{
    const double A[] = {0, 0, 1, -1, 0, 1, -1, 0, 1, 1, 0, 0};
    const double rl[] = {0, 0, -INFINITY}, ru[] = {INFINITY, INFINITY, 4};
    const double cl[] = {1, 0, 0, 0}, cu[] = {10, 10, 10, 10}, c[] = {0, 0, 0, -1};
    test_problem(t, 3, 4, A, rl, ru, cl, cu, c);
}

/* One call follows the chain through three waves, one proposal per bound, each
 * proved by the row it comes from, in an order the committer can verify. */
static int chain(void)
{
    Fixture f;
    chain_problem(&f.t);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(apply_rule(&f, &sp_rule_propagation) == SP_OK);
    CHECK(sp_ws_check(f.ws) && f.plans.n_plans == 4 && f.tape.count == 4);
    CHECK(f.ws->col_hi[0] == 4.0 && f.ws->col_hi[1] == 3.0);
    CHECK(f.ws->col_hi[2] == 3.0 && f.ws->col_hi[3] == 3.0);
    CHECK(proof_of(&f, 0) == 2 && proof_of(&f, 1) == 2);
    CHECK(proof_of(&f, 2) == 1 && proof_of(&f, 3) == 0);
    /* Nothing is left to derive. */
    const int64_t records = f.tape.count;
    CHECK(apply_rule(&f, &sp_rule_propagation) == SP_OK);
    CHECK(f.plans.n_plans == 0 && f.tape.count == records);
    close_fixture(&f);
    return 0;
}

/* The optimum sits at the propagated bound x3 <= 3. The reduced solution puts the
 * whole multiplier on that bound; recovery must carry it back along the chain, to
 * r0, then through the bound of x2 to r1 and the bound of x1 to r2. */
static int chain_recovery(void)
{
    TestProblem t;
    chain_problem(&t);
    SprucePresolver *p = NULL;
    CHECK(presolve(&t, options_for(SPRUCE_PRESET_FIRST_ORDER), &p) == SPRUCE_OK);
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r && r->n == 4 && r->A.rows == 3);
    CHECK(r->col_upper[0] == 4.0 && r->col_upper[1] == 3.0 &&
          r->col_upper[2] == 3.0 && r->col_upper[3] == 3.0);
    const double x[] = {1, 3, 3, 3}, y[] = {0, 0, 0}, z[] = {0, 0, 0, 1};
    double ox[4], oy[3], oz[4];
    CHECK(round_trip(p, &t.p, x, y, z, ox, oy, oz) < 1e-12);
    CHECK(oy[0] == -1.0 && oy[1] == -1.0 && oy[2] == 1.0);
    CHECK(oz[0] == -1.0 && oz[3] == 0.0);
    spruce_free(p);
    return 0;
}

/* r0: x0 + x1 <= 4, x0 in [1, 10], x1 in [0, inf), min -x1. Propagation implies
 * x0 <= 4 and x1 <= 3; the second bound is new. */
static void exposure_problem(TestProblem *t)
{
    const double A[] = {1, 1};
    const double rl[] = {-INFINITY}, ru[] = {4};
    const double cl[] = {1, 0}, cu[] = {10, INFINITY}, c[] = {0, -1};
    test_problem(t, 1, 2, A, rl, ru, cl, cu, c);
}

static int exposure(void)
{
    TestProblem t;
    exposure_problem(&t);
    SprucePresolver *p = NULL;
    /* First order: every implied bound. */
    CHECK(presolve(&t, options_for(SPRUCE_PRESET_FIRST_ORDER), &p) == SPRUCE_OK);
    CHECK(spruce_reduced(p)->col_upper[0] == 4.0 &&
          spruce_reduced(p)->col_upper[1] == 3.0);
    /* The optimum x1 = 3 sits at the new bound; its multiplier moves to r0. */
    const double x[] = {1, 3}, y[] = {0}, z[] = {0, 1};
    double ox[2], oy[1], oz[2];
    CHECK(round_trip(p, &t.p, x, y, z, ox, oy, oz) < 1e-12);
    CHECK(oy[0] == 1.0 && oz[0] == -1.0 && oz[1] == 0.0);
    spruce_free(p);
    /* Interior point without bound relaxation: finite bounds tighten, the infinite
     * one stays. The same with the switch set on the first-order preset. */
    SpruceOptions *o = options_for(SPRUCE_PRESET_IPM);
    CHECK(o && spruce_options_set(o, "relax_bounds", 0.0) == SPRUCE_OK);
    CHECK(presolve(&t, o, &p) == SPRUCE_OK);
    CHECK(spruce_reduced(p)->col_upper[0] == 4.0 &&
          isinf(spruce_reduced(p)->col_upper[1]));
    spruce_free(p);
    o = options_for(SPRUCE_PRESET_FIRST_ORDER);
    CHECK(o && spruce_options_set(o, "expose_new_bounds", 0.0) == SPRUCE_OK);
    CHECK(presolve(&t, o, &p) == SPRUCE_OK);
    CHECK(spruce_reduced(p)->col_upper[0] == 4.0 &&
          isinf(spruce_reduced(p)->col_upper[1]));
    spruce_free(p);
    /* The interior-point preset also removes x0 <= 4 at the end, which r0 implies.
     * The multiplier of the optimum then belongs to r0 already. */
    CHECK(presolve(&t, options_for(SPRUCE_PRESET_IPM), &p) == SPRUCE_OK);
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r->n == 2 && isinf(r->col_upper[0]) && isinf(r->col_upper[1]));
    CHECK(r->col_lower[0] == 1.0 && r->col_lower[1] == 0.0);
    const double y2[] = {1}, z2[] = {-1, 0};
    CHECK(round_trip(p, &t.p, x, y2, z2, ox, oy, oz) < 1e-12);
    spruce_free(p);
    return 0;
}

/* r0: x0 + x1 <= row_hi, x0 in [2, inf), x1 in [0, 5], min -x0 + x1. */
static void forcing_problem(TestProblem *t, double row_hi)
{
    const double A[] = {1, 1};
    const double rl[] = {-INFINITY}, ru[] = {row_hi};
    const double cl[] = {2, 0}, cu[] = {INFINITY, 5}, c[] = {-1, 1};
    test_problem(t, 1, 2, A, rl, ru, cl, cu, c);
}

/* With row_hi = 2, r0 forces both columns to their lower bounds; x0 <= 2 fixes x0,
 * so even the interior-point preset sets it, and the presolve removes everything.
 * With row_hi = 3, x0 <= 3 would be a new bound, and only x1 <= 1 is set. */
static int fixing(void)
{
    Fixture f;
    forcing_problem(&f.t, 2.0);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(apply_rule(&f, &sp_rule_propagation) == SP_OK);
    CHECK(f.ws->col_hi[0] == 2.0 && f.ws->col_hi[1] == 0.0 && f.tape.count == 2);
    close_fixture(&f);
    forcing_problem(&f.t, 3.0);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(apply_rule(&f, &sp_rule_propagation) == SP_OK);
    CHECK(isinf(f.ws->col_hi[0]) && f.ws->col_hi[1] == 1.0 && f.tape.count == 1);
    close_fixture(&f);
    TestProblem t;
    forcing_problem(&t, 2.0);
    SprucePresolver *p = NULL;
    CHECK(presolve(&t, options_for(SPRUCE_PRESET_IPM), &p) == SPRUCE_OK);
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r && r->n == 0 && r->A.rows == 0 && r->c0 == -2.0);
    /* x0 = 2 is pushed up by its cost: the normal of x0 <= 2 belongs to r0. */
    double ox[2], oy[1], oz[2];
    CHECK(round_trip(p, &t.p, NULL, NULL, NULL, ox, oy, oz) < 1e-12);
    CHECK(ox[0] == 2.0 && ox[1] == 0.0 && oy[0] == 1.0);
    CHECK(oz[0] == 0.0 && oz[1] == -2.0);
    spruce_free(p);
    return 0;
}

/* A row that meets its side within its tolerance but implies bounds past the other
 * bounds of its columns proves no infeasibility. Past them within a column's
 * tolerance, the column closes; further past, through a small coefficient, the
 * excess is the row's tolerance divided by the coefficient, which bounds nothing:
 *   1e-6 x0 + x1 <= 1, x0 in [0, 5], x1 in [1 + 1e-8, 5]. */
static int tolerance_fix(void)
{
    Fixture f;
    const double A[] = {1e-6, 1};
    const double rl[] = {-INFINITY}, ru[] = {1};
    const double cl[] = {0, 1 + 1e-8}, cu[] = {5, 5}, c[] = {0, 0};
    test_problem(&f.t, 1, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f, SPRUCE_PRESET_FIRST_ORDER) == 0);
    CHECK(apply_rule(&f, &sp_rule_propagation) == SP_OK);
    CHECK(f.ws->col_hi[0] == 5.0 && f.ws->col_hi[1] == f.ws->col_lo[1]);
    CHECK(sp_ws_check(f.ws));
    close_fixture(&f);
    return 0;
}

/* Two rows bound x0; one call proposes only the tighter bound:
 *   r0: x0 + x2 <= 6,  r1: x0 + x1 <= 4,  x in [0, 10].
 * With row_hi = 4 in both rows, the first row is the proof. */
static int dedupe(void)
{
    Fixture f;
    const double A[] = {1, 0, 1, 1, 1, 0};
    const double rl[] = {-INFINITY, -INFINITY}, ru[] = {6, 4};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {0, 0, 0};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f, SPRUCE_PRESET_FIRST_ORDER) == 0);
    CHECK(apply_rule(&f, &sp_rule_propagation) == SP_OK);
    CHECK(f.plans.n_plans == 3 && f.tape.count == 3);
    CHECK(f.ws->col_hi[0] == 4.0 && f.ws->col_hi[1] == 4.0 &&
          f.ws->col_hi[2] == 6.0);
    for (int64_t r = 0; r < f.tape.count; ++r)
    {
        const SpRecord record = sp_tape_record(&f.tape, r);
        CHECK(record.idx[0] != 0 || (record.val[0] == 4.0 && record.idx[2] == 1));
    }
    close_fixture(&f);
    const double tie[] = {4, 4};
    test_problem(&f.t, 2, 3, A, rl, tie, cl, cu, c);
    CHECK(open_fixture(&f, SPRUCE_PRESET_FIRST_ORDER) == 0);
    CHECK(apply_rule(&f, &sp_rule_propagation) == SP_OK && f.tape.count == 3);
    for (int64_t r = 0; r < f.tape.count; ++r)
        CHECK(sp_tape_record(&f.tape, r).idx[0] != 0 || proof_of(&f, r) == 0);
    close_fixture(&f);
    return 0;
}

/* Bounds too large to use, columns of cones, and the switch of the rule:
 *   r0: x0 + x1 <= 4,  r1: x2 + 1e-12 x3 <= 1e4,
 *   x0 in [1, 10], x1 in [0, 1e20], x2 in [0, 1], x3 in [0, inf). */
static int limits(void)
{
    TestProblem t;
    const double A[] = {1, 1, 0, 0, 0, 0, 1, 1e-12};
    const double rl[] = {-INFINITY, -INFINITY}, ru[] = {4, 1e4};
    const double cl[] = {1, 0, 0, 0}, cu[] = {10, 1e20, 1, INFINITY};
    const double c[] = {0, 0, 0, 0};
    test_problem(&t, 2, 4, A, rl, ru, cl, cu, c);
    SprucePresolver *p = NULL;
    /* A huge bound tightens to a usable one; x3 <= 1e16 is too large to propose. */
    CHECK(presolve(&t, options_for(SPRUCE_PRESET_FIRST_ORDER), &p) == SPRUCE_OK);
    CHECK(spruce_reduced(p)->col_upper[1] == 3.0 &&
          isinf(spruce_reduced(p)->col_upper[3]));
    spruce_free(p);
    /* A huge bound counts as infinite for the interior-point preset. */
    SpruceOptions *o = options_for(SPRUCE_PRESET_IPM);
    CHECK(o && spruce_options_set(o, "relax_bounds", 0.0) == SPRUCE_OK);
    CHECK(presolve(&t, o, &p) == SPRUCE_OK);
    CHECK(spruce_reduced(p)->col_upper[0] == 4.0 &&
          spruce_reduced(p)->col_upper[1] == 1e20);
    spruce_free(p);
    o = options_for(SPRUCE_PRESET_FIRST_ORDER);
    CHECK(o && spruce_options_set(o, "rule_propagation", 0.0) == SPRUCE_OK);
    CHECK(presolve(&t, o, &p) == SPRUCE_OK);
    CHECK(spruce_reduced(p)->col_upper[0] == 10.0);
    spruce_free(p);
    /* x1 in a second-order cone with x2 (both free): r0 would bound x1 only. */
    t.col_lo[1] = t.col_lo[2] = -INFINITY;
    t.col_hi[1] = t.col_hi[2] = INFINITY;
    const int32_t members[] = {2, 1};
    const SpruceCone soc = {SPRUCE_SOC, 2, 0, 0.0, members};
    t.p.n_cones = 1;
    t.p.cones = &soc;
    CHECK(presolve(&t, options_for(SPRUCE_PRESET_FIRST_ORDER), &p) == SPRUCE_OK);
    CHECK(isinf(spruce_reduced(p)->col_upper[1]) &&
          spruce_reduced(p)->col_upper[0] == 10.0);
    spruce_free(p);
    return 0;
}

/* A cycle that converges geometrically, x0 <= x1 / 2 and x1 <= x0 + 1 from
 * x in [0, 100]: the presolve ends, with bounds that keep the limit x <= (1, 2). */
static int cycle(void)
{
    TestProblem t;
    const double A[] = {1, -0.5, -1, 1};
    const double rl[] = {-INFINITY, -INFINITY}, ru[] = {0, 1};
    const double cl[] = {0, 0}, cu[] = {100, 100}, c[] = {-1, -1};
    test_problem(&t, 2, 2, A, rl, ru, cl, cu, c);
    SprucePresolver *p = NULL;
    CHECK(presolve(&t, options_for(SPRUCE_PRESET_FIRST_ORDER), &p) == SPRUCE_OK);
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r->col_upper[0] < 100.0 && r->col_upper[1] < 100.0);
    CHECK(r->col_upper[0] >= 1.0 && r->col_upper[1] >= 2.0);
    /* The optimum (1, 2), where both rows hold with y = (4, 3). */
    const double x[] = {1, 2}, y[] = {4, 3}, z[] = {0, 0};
    double ox[2], oy[2], oz[2];
    CHECK(round_trip(p, &t.p, x, y, z, ox, oy, oz) < 1e-12);
    spruce_free(p);
    return 0;
}

/* ---- Infeasibility ------------------------------------------------------ */

/* r0 implies x <= (1, 1), and then r1 cannot reach 3:
 *   r0: x0 + x1 <= 1,  r1: x0 + x1 >= 3,  x in [0, 10]. */
static void unreachable_problem(TestProblem *t)
{
    const double A[] = {1, 1, 1, 1};
    const double rl[] = {-INFINITY, 3}, ru[] = {1, INFINITY};
    const double cl[] = {0, 0}, cu[] = {10, 10}, c[] = {0, 0};
    test_problem(t, 2, 2, A, rl, ru, cl, cu, c);
}

/* x0 + x1 >= 5 with x in [0, 2]. */
static void infeasible_row_problem(TestProblem *t)
{
    const double A[] = {1, 1};
    const double rl[] = {5}, ru[] = {INFINITY};
    const double cl[] = {0, 0}, cu[] = {2, 2}, c[] = {0, 0};
    test_problem(t, 1, 2, A, rl, ru, cl, cu, c);
}

static int infeasibility(void)
{
    TestProblem t;
    SprucePresolver *p = NULL;
    unreachable_problem(&t);
    CHECK(presolve(&t, options_for(SPRUCE_PRESET_IPM), &p) == SPRUCE_INFEASIBLE);
    CHECK(spruce_reduced(p) == NULL);
    spruce_free(p);
    Fixture f;
    unreachable_problem(&f.t);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(apply_rule(&f, &sp_rule_propagation) == SP_INFEASIBLE);
    close_fixture(&f);
    /* x0 <= 1 from r0 and x0 >= 2 from r1 cross:
     *   r0: x0 + x1 <= 1,  r1: x0 - x2 >= 2,  x0 in [-10, 10], x1, x2 in [0, 10]. */
    const double B[] = {1, 1, 0, 1, 0, -1};
    const double bl[] = {-INFINITY, 2}, bu[] = {1, INFINITY};
    const double dl[] = {-10, 0, 0}, du[] = {10, 10, 10}, d[] = {0, 0, 0};
    test_problem(&t, 2, 3, B, bl, bu, dl, du, d);
    CHECK(presolve(&t, options_for(SPRUCE_PRESET_IPM), &p) == SPRUCE_INFEASIBLE);
    spruce_free(p);
    /* Without propagation, the redundant-row rule sees x0 + x1 >= 5 > 4. */
    infeasible_row_problem(&t);
    SpruceOptions *o = options_for(SPRUCE_PRESET_IPM);
    CHECK(o && spruce_options_set(o, "rule_propagation", 0.0) == SPRUCE_OK);
    CHECK(presolve(&t, o, &p) == SPRUCE_INFEASIBLE);
    spruce_free(p);
    infeasible_row_problem(&f.t);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(apply_rule(&f, &sp_rule_redundant_rows) == SP_INFEASIBLE);
    close_fixture(&f);
    return 0;
}

/* ---- Redundant rows and sides ------------------------------------------- */

/*   r0: x0 + x1 <= 10         redundant: dropped
 *   r1: -10 <= x0 - x1 <= 1   lower side redundant: relaxed
 *   r2: x0 + x1 = 3           kept
 *   r3: x0 + x1 = 0           forcing equality: kept whole
 *   r4: x0 - x1 free          dropped
 *   x in [0, 2]. */
static int redundant_rows(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, -1, 1, 1, 1, 1, 1, -1};
    const double rl[] = {-INFINITY, -10, 3, 0, -INFINITY};
    const double ru[] = {10, 1, 3, 0, INFINITY};
    const double cl[] = {0, 0}, cu[] = {2, 2}, c[] = {0, 0};
    test_problem(&f.t, 5, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(apply_rule(&f, &sp_rule_redundant_rows) == SP_OK);
    CHECK(sp_ws_check(f.ws) && f.tape.count == 3 && f.ws->live_rows == 3);
    CHECK(!sp_ws_row_live(f.ws, 0) && !sp_ws_row_live(f.ws, 4));
    CHECK(isinf(f.ws->row_lo[1]) && f.ws->row_hi[1] == 1.0);
    CHECK(f.ws->row_lo[2] == 3.0 && f.ws->row_hi[2] == 3.0);
    CHECK(f.ws->row_lo[3] == 0.0 && f.ws->row_hi[3] == 0.0);
    CHECK(apply_rule(&f, &sp_rule_redundant_rows) == SP_OK && f.plans.n_plans == 0);
    close_fixture(&f);
    return 0;
}

/* min -x0 - x1  s.t.  r0: x0 + x1 <= 10,  r1: -10 <= x0 - 2 x1 <= 1,  x in [0, 2].
 * The reduced problem keeps r1 as x0 - 2 x1 <= 1, inactive at the optimum (2, 2). */
static int redundant_recovery(void)
{
    TestProblem t;
    const double A[] = {1, 1, 1, -2};
    const double rl[] = {-INFINITY, -10}, ru[] = {10, 1};
    const double cl[] = {0, 0}, cu[] = {2, 2}, c[] = {-1, -1};
    test_problem(&t, 2, 2, A, rl, ru, cl, cu, c);
    SprucePresolver *p = NULL;
    CHECK(presolve(&t, options_for(SPRUCE_PRESET_FIRST_ORDER), &p) == SPRUCE_OK);
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r->n == 2 && r->A.rows == 1 && isinf(r->row_lower[0]) &&
          r->row_upper[0] == 1.0);
    const double x[] = {2, 2}, y[] = {0}, z[] = {1, 1};
    double ox[2], oy[2], oz[2];
    CHECK(round_trip(p, &t.p, x, y, z, ox, oy, oz) < 1e-12);
    CHECK(oy[0] == 0.0 && oy[1] == 0.0);
    spruce_free(p);
    return 0;
}

/* ---- Redundant bounds --------------------------------------------------- */

/*   r0: x0 + x1 <= 1   x0, x1 in [0, 1]            both upper bounds go
 *   r1: x2 + x3 <= 1   x2 in [0, 0.5], x3 in [0, 2]  x2 <= 0.5 is needed
 *   r2: x4 + x5 <= 1   x4 in [1, 1], x5 in [0, 3]    x4 is fixed
 *   r3: x6 - x7 <= 0,  r4: x7 - x6 <= 0,  x6, x7 in [0, 1]: x6 = x7, so the bounds
 *   of one of them go, and those of the other stay. */
static int relax_bounds(void)
{
    Fixture f;
    double A[5 * 8] = {0};
    const int32_t at[][3] = {{0, 0, 1}, {0, 1, 1}, {1, 2, 1}, {1, 3, 1},
                             {2, 4, 1}, {2, 5, 1}, {3, 6, 1}, {3, 7, -1},
                             {4, 7, 1}, {4, 6, -1}};
    for (size_t k = 0; k < sizeof(at) / sizeof(at[0]); ++k)
        A[at[k][0] * 8 + at[k][1]] = at[k][2];
    const double rl[] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    const double ru[] = {1, 1, 1, 0, 0};
    const double cl[] = {0, 0, 0, 0, 1, 0, 0, 0}, cu[] = {1, 1, 0.5, 2, 1, 3, 1, 1};
    const double c[] = {0, 0, 0, 0, 0, 0, 0, 0};
    test_problem(&f.t, 5, 8, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(apply_rule(&f, &sp_rule_relax_bounds) == SP_OK);
    CHECK(sp_ws_check(f.ws) && f.plans.n_plans == 1 && f.tape.count == 6);
    const double inf = INFINITY;
    const double lo[] = {0, 0, 0, 0, 1, 0, -inf, 0};
    const double hi[] = {inf, inf, 0.5, inf, 1, inf, inf, 1};
    for (int32_t j = 0; j < 8; ++j)
        CHECK(f.ws->col_lo[j] == lo[j] && f.ws->col_hi[j] == hi[j]);
    close_fixture(&f);
    return 0;
}

/* A bound a planned proof uses stays, even if another row implies it:
 *   r0: x0 + x1 <= 1,  r1: x1 - x2 >= 0,  x in [0, 1].
 * x0 <= 1 goes through r0 and x1 >= 0, and x2 <= 1 through r1 and x1 <= 1. r0
 * implies x1 <= 1 and r1 implies x1 >= 0, but both are needed: the bounds of x1
 * stay. Among two rows that imply x0 <= 1, the shorter is the proof:
 *   r0: x0 + x1 + x2 <= 1,  r1: x0 + x3 <= 1,  x in [0, 1].
 * And a removed bound proves nothing afterwards. */
static int relax_needed(void)
{
    Fixture f;
    const double A[] = {1, 1, 0, 0, 1, -1};
    const double rl[] = {-INFINITY, 0}, ru[] = {1, INFINITY};
    const double cl[] = {0, 0, 0}, cu[] = {1, 1, 1}, c[] = {0, 0, 0};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(apply_rule(&f, &sp_rule_relax_bounds) == SP_OK);
    CHECK(sp_ws_check(f.ws) && f.tape.count == 2);
    CHECK(isinf(f.ws->col_hi[0]) && isinf(f.ws->col_hi[2]));
    CHECK(f.ws->col_lo[1] == 0.0 && f.ws->col_hi[1] == 1.0);
    close_fixture(&f);
    const double B[] = {1, 1, 1, 0, 1, 0, 0, 1};
    const double bl[] = {-INFINITY, -INFINITY}, bu[] = {1, 1};
    const double dl[] = {0, 0, 0, 0}, du[] = {1, 1, 1, 1}, d[] = {0, 0, 0, 0};
    test_problem(&f.t, 2, 4, B, bl, bu, dl, du, d);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(apply_rule(&f, &sp_rule_relax_bounds) == SP_OK);
    CHECK(sp_ws_check(f.ws) && f.tape.count == 4);
    for (int32_t j = 0; j < 4; ++j) CHECK(isinf(f.ws->col_hi[j]));
    CHECK(sp_tape_record(&f.tape, 3).idx[0] == 0 && proof_of(&f, 3) == 1);
    close_fixture(&f);
    /* Once x1 <= 1 goes, r1 no longer implies x2 <= 1, and no plan claims it:
     *   r0: x0 + x1 <= 1,  r1: x2 - x1 <= 0,  r2: x2 + x3 <= 5,  x in [0, 1]. */
    const double C[] = {1, 1, 0, 0, 0, -1, 1, 0, 0, 0, 1, 1};
    const double el[] = {-INFINITY, -INFINITY, -INFINITY}, eu[] = {1, 0, 5};
    test_problem(&f.t, 3, 4, C, el, eu, dl, du, d);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(apply_rule(&f, &sp_rule_relax_bounds) == SP_OK);
    CHECK(sp_ws_check(f.ws) && f.plans.n_plans == 1 && f.tape.count == 2);
    CHECK(isinf(f.ws->col_hi[0]) && isinf(f.ws->col_hi[1]) &&
          f.ws->col_hi[2] == 1.0);
    close_fixture(&f);
    return 0;
}

/* Columns are visited shortest first, whatever their indices:
 *   r0: x0 - x1 <= 0,  r1: x1 - x0 <= 0,  r2: x0 + x2 <= 5,  x in [0, 1].
 * x0 = x1, so the bounds of one of them go. x1, with two entries, comes before x0,
 * with three: the bounds of x1 go, through r1 and r0, and those of x0 stay. */
static int relax_shortest_first(void)
{
    Fixture f;
    const double A[] = {1, -1, 0, -1, 1, 0, 1, 0, 1};
    const double rl[] = {-INFINITY, -INFINITY, -INFINITY}, ru[] = {0, 0, 5};
    const double cl[] = {0, 0, 0}, cu[] = {1, 1, 1}, c[] = {0, 0, 0};
    test_problem(&f.t, 3, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(apply_rule(&f, &sp_rule_relax_bounds) == SP_OK);
    CHECK(sp_ws_check(f.ws) && f.plans.n_plans == 1 && f.tape.count == 2);
    CHECK(isinf(f.ws->col_lo[1]) && isinf(f.ws->col_hi[1]));
    CHECK(f.ws->col_lo[0] == 0.0 && f.ws->col_hi[0] == 1.0);
    CHECK(f.ws->col_lo[2] == 0.0 && f.ws->col_hi[2] == 1.0);
    CHECK(proof_of(&f, 0) == 1 && proof_of(&f, 1) == 0);
    close_fixture(&f);
    return 0;
}

/* min -x1  s.t.  x0 + x1 <= 1,  x in [0, 1]: the interior-point preset removes
 * both upper bounds, although x1 <= 1 is active at the optimum (0, 1). */
static int relax_recovery(void)
{
    TestProblem t;
    const double A[] = {1, 1};
    const double rl[] = {-INFINITY}, ru[] = {1};
    const double cl[] = {0, 0}, cu[] = {1, 1}, c[] = {0, -1};
    test_problem(&t, 1, 2, A, rl, ru, cl, cu, c);
    SprucePresolver *p = NULL;
    CHECK(presolve(&t, options_for(SPRUCE_PRESET_IPM), &p) == SPRUCE_OK);
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r->n == 2 && isinf(r->col_upper[0]) && isinf(r->col_upper[1]));
    CHECK(r->col_lower[0] == 0.0 && r->col_lower[1] == 0.0);
    const double x[] = {0, 1}, y[] = {1}, z[] = {-1, 0};
    double ox[2], oy[1], oz[2];
    CHECK(round_trip(p, &t.p, x, y, z, ox, oy, oz) < 1e-12);
    spruce_free(p);
    /* The first-order preset keeps the bounds. */
    CHECK(presolve(&t, options_for(SPRUCE_PRESET_FIRST_ORDER), &p) == SPRUCE_OK);
    CHECK(spruce_reduced(p)->col_upper[0] == 1.0 &&
          spruce_reduced(p)->col_upper[1] == 1.0);
    spruce_free(p);
    return 0;
}

/* ---- The batch of relaxations (sp_relax_bounds) ---------------------------- */

/* Each bound record of the tape from `first` on relaxed a bound to infinity that its
 * proof row, live and unchanged, still implies over the bounds the workspace holds
 * now: one row implies each relaxed bound over bounds of the reduced problem. */
static int proofs_hold(const Fixture *f, int64_t first)
{
    for (int64_t r = first; r < f->tape.count; ++r)
    {
        const SpRecord rec = sp_tape_record(&f->tape, r);
        CHECK(rec.kind == SP_REC_BOUND && rec.len == 3 && isinf(rec.val[0]));
        const int32_t j = rec.idx[0], i = rec.idx[2];
        const SpSide side = (SpSide) rec.idx[1];
        const double previous = rec.val[1], a = rec.val[2];
        CHECK(sp_finite(previous) && sp_ws_row_live(f->ws, i));
        CHECK(sp_ws_coef(f->ws, i, j) == a);
        const double v = sp_implied_bound(f->ws, i, j, a, side);
        CHECK(side == SP_UPPER ? sp_le(v, previous, &f->ws->nm)
                               : sp_ge(v, previous, &f->ws->nm));
    }
    return 0;
}

/* The plan names columns; the primitive proves what it relaxes. A wrong plan is
 * refused, with nothing changed:
 *   r0: x0 + x1 <= 1,  r1: x2 + x3 <= 10,  r2: x3 - x0 <= 1,
 *   x0, x1 in [0, 1],  x2 in [0, 5],  x3 in [2, 2].
 * r1 implies x2 <= 8, not x2 <= 5; r2 implies x3 <= 2, but x3 is fixed and keeps its
 * bounds; -1 and 4 are no columns. */
static int relax_refused(void)
{
    Fixture f;
    const double A[] = {1, 1, 0, 0, 0, 0, 1, 1, -1, 0, 0, 1};
    const double rl[] = {-INFINITY, -INFINITY, -INFINITY}, ru[] = {1, 10, 1};
    const double cl[] = {0, 0, 0, 2}, cu[] = {1, 1, 5, 2}, c[] = {0, 0, 0, 0};
    test_problem(&f.t, 3, 4, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    const int32_t wrong[] = {2, 3, -1, 4, 2};
    CHECK(sp_relax_bounds(f.ws, 5, wrong) == SP_REJECTED);
    CHECK(f.tape.count == 0 && f.ws->col_hi[2] == 5.0);
    CHECK(f.ws->col_lo[3] == 2.0 && f.ws->col_hi[3] == 2.0);
    /* A plan made before an earlier commit of the round took its proof away: the
     * rule plans x0 and x1, whose upper bounds r0 implies; x1 then loses its lower
     * bound, which r0 needs for x0 <= 1. The step refuses x0 <= 1 and relaxes
     * x1 <= 1, which r0 still implies through x0 >= 0. */
    sp_plans_clear(&f.plans);
    const int32_t cols[] = {0, 1, 2, 3};
    const SpContext ctx = {f.ws, &f.options, NULL, cols, 0, 4, &f.plans};
    sp_rule_relax_bounds.find(&ctx);
    CHECK(f.plans.n_plans == 1 && f.plans.n_steps == 1);
    sp_ws_set_bound(f.ws, 1, SP_LOWER, -INFINITY);
    CHECK(sp_step_apply(f.ws, &f.plans, 0) == SP_OK);
    CHECK(sp_ws_check(f.ws) && f.tape.count == 1);
    CHECK(f.ws->col_hi[0] == 1.0 && isinf(f.ws->col_hi[1]));
    CHECK(sp_tape_record(&f.tape, 0).idx[0] == 1 && proof_of(&f, 0) == 0);
    CHECK(proofs_hold(&f, 0) == 0);
    /* With x0's lower bound gone as well, nothing is left to relax. */
    sp_ws_set_bound(f.ws, 0, SP_LOWER, -INFINITY);
    CHECK(sp_step_apply(f.ws, &f.plans, 0) == SP_REJECTED && f.tape.count == 1);
    close_fixture(&f);
    return 0;
}

/* Chains, along which the order of the plan decides what goes:
 *   r0: x0 - x1 <= 0,  r1: x1 - x2 <= 0,  r2: x2 - x3 <= 0,  x in [0, 1].
 * In increasing order: x0 <= 1 goes through r0, which reads x1 <= 1, so that x1 <= 1
 * stays although r1 implies it; x1 >= 0 goes through r0 (x0 >= 0 stays); x2 >= 0,
 * which r1 implied through x1 >= 0, has lost its proof; x2 <= 1 and x3 >= 0 go
 * through r2, which reads x3 <= 1 and x2 >= 0. Starting from x1, both its bounds go
 * (through r1 and r0), which takes the proofs of x0 <= 1 and x2 >= 0 and keeps x2 <=
 * 1 and x0 >= 0, which they read; x3 >= 0 goes through r2. */
static int relax_chain(void)
{
    Fixture f;
    const double A[] = {1, -1, 0, 0, 0, 1, -1, 0, 0, 0, 1, -1};
    const double rl[] = {-INFINITY, -INFINITY, -INFINITY}, ru[] = {0, 0, 0};
    const double cl[] = {0, 0, 0, 0}, cu[] = {1, 1, 1, 1}, c[] = {0, 0, 0, 0};
    const double inf = INFINITY;
    test_problem(&f.t, 3, 4, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    const int32_t up[] = {0, 1, 2, 3};
    CHECK(sp_relax_bounds(f.ws, 4, up) == SP_OK && sp_ws_check(f.ws));
    const double lo_up[] = {0, -inf, 0, -inf}, hi_up[] = {inf, 1, inf, 1};
    for (int32_t j = 0; j < 4; ++j)
        CHECK(f.ws->col_lo[j] == lo_up[j] && f.ws->col_hi[j] == hi_up[j]);
    CHECK(f.tape.count == 4 && proofs_hold(&f, 0) == 0);
    CHECK(proof_of(&f, 0) == 0 && proof_of(&f, 1) == 0);
    CHECK(proof_of(&f, 2) == 2 && proof_of(&f, 3) == 2);
    /* What is left has no proof: a second batch relaxes nothing. */
    CHECK(sp_relax_bounds(f.ws, 4, up) == SP_REJECTED && f.tape.count == 4);
    close_fixture(&f);
    test_problem(&f.t, 3, 4, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    const int32_t from_x1[] = {1, 0, 2, 3};
    CHECK(sp_relax_bounds(f.ws, 4, from_x1) == SP_OK && sp_ws_check(f.ws));
    const double lo_x1[] = {0, -inf, 0, -inf}, hi_x1[] = {1, inf, 1, 1};
    for (int32_t j = 0; j < 4; ++j)
        CHECK(f.ws->col_lo[j] == lo_x1[j] && f.ws->col_hi[j] == hi_x1[j]);
    CHECK(f.tape.count == 3 && proofs_hold(&f, 0) == 0);
    CHECK(proof_of(&f, 0) == 1 && proof_of(&f, 1) == 0 && proof_of(&f, 2) == 2);
    close_fixture(&f);
    return 0;
}

/* A reference for relax_bounds' batch: the removals planned one column at a time,
 * against a copy of the activities that counts the planned removals as infinite,
 * the shortest proof row first, the bounds a planned proof reads needed; each plan
 * then committed through sp_bound. Without cones, and with fewer updates of a row
 * than nm.activity_refresh, the batch makes the same removals with the same proofs,
 * in the same order, and writes the same records. */
typedef struct
{
    const SpWorkspace *ws;
    SpActivity act[T_MAX];
    uint8_t removed[T_MAX], needed[T_MAX];
    int32_t proved[2 * T_MAX];
} Reference;

static SpContribution reference_part(const Reference *r, int32_t j, double a,
                                     uint8_t removed)
{
    const SpWorkspace *ws = r->ws;
    SpColTag tag = ws->col_tag[j];
    if (removed & 1u) tag |= SP_COL_LOWER_INF;
    if (removed & 2u) tag |= SP_COL_UPPER_INF;
    return sp_contribution(a, ws->col_lo[j], ws->col_hi[j], tag);
}

static double reference_implied(const Reference *r, int32_t i, int32_t j, double a,
                                SpSide side)
{
    const SpWorkspace *ws = r->ws;
    const bool from_hi = (side == SP_UPPER) == (a > 0.0);
    const double row_side = from_hi ? ws->row_hi[i] : ws->row_lo[i];
    const SpContribution own = reference_part(r, j, a, r->removed[j]);
    const SpActivity *act = &r->act[i];
    const bool infinite =
        from_hi ? act->inf_min - own.min_inf > 0 : act->inf_max - own.max_inf > 0;
    if (!sp_finite(row_side) || infinite)
        return side == SP_UPPER ? INFINITY : -INFINITY;
    const double rest = from_hi ? act->min - (own.min_inf ? 0.0 : own.min)
                                : act->max - (own.max_inf ? 0.0 : own.max);
    return (row_side - rest) / a;
}

static void reference_need(Reference *r, int32_t i, int32_t j, bool least)
{
    const SpWorkspace *ws = r->ws;
    int32_t *state = &r->proved[2 * i + (least ? 0 : 1)];
    const int32_t *cols = sp_matrix_cols(&ws->A, i);
    const double *vals = sp_matrix_vals(&ws->A, i);
    for (int64_t k = 0; k < sp_ws_row_len(ws, i); ++k)
        if ((*state == 0 && cols[k] != j) ||
            (*state > 0 && cols[k] == *state - 1 && *state - 1 != j))
            r->needed[cols[k]] |=
                (uint8_t) (1u << ((vals[k] > 0.0) == least ? SP_LOWER : SP_UPPER));
    if (*state == 0)
        *state = j + 1;
    else if (*state > 0 && *state - 1 != j)
        *state = -1;
}

/* Plans each removal on its own and commits each plan through sp_bound. */
static int reference_relax(Fixture *f, int64_t count, const int32_t *order)
{
    Reference r = {f->ws, {{0}}, {0}, {0}, {0}};
    const SpWorkspace *ws = f->ws;
    memcpy(r.act, ws->act, (size_t) ws->m * sizeof(SpActivity));
    int32_t col[2 * T_MAX], row[2 * T_MAX];
    SpSide sides[2 * T_MAX];
    int32_t plans = 0;
    for (int64_t k = 0; k < count; ++k)
    {
        const int32_t j = order[k];
        const double bound[2] = {ws->col_lo[j], ws->col_hi[j]};
        int32_t best[2] = {-1, -1};
        int64_t best_len[2] = {0, 0};
        double best_a[2] = {0, 0};
        const int32_t *rows = sp_matrix_cols(&ws->AT, j);
        const double *vals = sp_matrix_vals(&ws->AT, j);
        for (int64_t p = 0; p < sp_ws_col_len(ws, j); ++p)
            for (int s = SP_LOWER; s <= SP_UPPER; ++s)
            {
                const int32_t i = rows[p];
                const int64_t len = sp_ws_row_len(ws, i);
                if (len < 2 || !sp_finite(bound[s]) || (r.needed[j] & (1u << s)) ||
                    (best[s] >= 0 &&
                     (len > best_len[s] || (len == best_len[s] && i > best[s]))))
                    continue;
                const double v = reference_implied(&r, i, j, vals[p], (SpSide) s);
                if (s == SP_UPPER ? sp_le(v, bound[s], &ws->nm)
                                  : sp_ge(v, bound[s], &ws->nm))
                    best[s] = i, best_len[s] = len, best_a[s] = vals[p];
            }
        for (int s = SP_UPPER; s >= SP_LOWER; --s)
        {
            if (best[s] < 0) continue;
            col[plans] = j, row[plans] = best[s], sides[plans++] = (SpSide) s;
            reference_need(&r, best[s], j, (s == SP_UPPER) == (best_a[s] > 0.0));
            const uint8_t before = r.removed[j],
                          after = before | (uint8_t) (1u << s);
            r.removed[j] = after;
            for (int64_t p = 0; p < sp_ws_col_len(ws, j); ++p)
            {
                SpActivity *act = &r.act[rows[p]];
                sp_activity_add(act, reference_part(&r, j, vals[p], before), -1);
                sp_activity_add(act, reference_part(&r, j, vals[p], after), +1);
            }
        }
    }
    for (int32_t p = 0; p < plans; ++p)
        CHECK(sp_bound(f->ws, col[p], sides[p],
                       sides[p] == SP_UPPER ? INFINITY : -INFINITY,
                       row[p]) == SP_OK);
    return 0;
}

static uint64_t lcg(uint64_t *state)
{
    *state = *state * 6364136223846793005ull + 1442695040888963407ull;
    return *state >> 33;
}

/* Random problems of up to 8 rows and columns: the rule and its batch against the
 * reference, record for record; and every relaxed bound still implied by its proof
 * row over the final bounds. */
static int relax_random(void)
{
    static const double coefs[] = {1, -1, 2, -2, 0.5, -3, 0.25};
    static const double lows[] = {0, -1, -0.5, -INFINITY},
                        highs[] = {1, 2, 0.5, INFINITY};
    static const double row_highs[] = {0, 1, 2, 3, INFINITY},
                        row_lows[] = {-1, -3, 0};
    uint64_t seed = 12345;
    int64_t relaxed = 0, kept = 0;
    for (int trial = 0; trial < 3000; ++trial)
    {
        const int32_t m = 2 + (int32_t) (lcg(&seed) % 7),
                      n = 2 + (int32_t) (lcg(&seed) % 7);
        double A[T_MAX * T_MAX], rl[T_MAX], ru[T_MAX], cl[T_MAX], cu[T_MAX],
            c[T_MAX];
        for (int32_t i = 0; i < m; ++i)
        {
            for (int32_t j = 0; j < n; ++j)
                A[i * n + j] = lcg(&seed) % 2 ? coefs[lcg(&seed) % 7] : 0.0;
            ru[i] = row_highs[lcg(&seed) % 5];
            rl[i] = lcg(&seed) % 3 ? -INFINITY : row_lows[lcg(&seed) % 3];
            if (rl[i] > ru[i]) rl[i] = ru[i];
        }
        for (int32_t j = 0; j < n; ++j)
        {
            cl[j] = lows[lcg(&seed) % 4], cu[j] = highs[lcg(&seed) % 4], c[j] = 0.0;
            if (lcg(&seed) % 8 == 0) cl[j] = cu[j] = 1.0;
        }
        Fixture ref, f;
        test_problem(&ref.t, m, n, A, rl, ru, cl, cu, c);
        test_problem(&f.t, m, n, A, rl, ru, cl, cu, c);
        CHECK(open_fixture(&ref, SPRUCE_PRESET_IPM) == 0);
        CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
        CHECK(apply_rule(&f, &sp_rule_relax_bounds) == SP_OK && sp_ws_check(f.ws));
        if (f.plans.n_steps > 0)
        {
            const SpStep *step = &f.plans.steps[0];
            CHECK(f.plans.n_steps == 1 && step->kind == SP_STEP_RELAX_BOUNDS);
            CHECK(reference_relax(&ref, step->a,
                                  f.plans.payload_idx.data + step->data) == 0);
        }
        CHECK(ref.tape.count == f.tape.count && proofs_hold(&f, 0) == 0);
        for (int64_t r = 0; r < f.tape.count; ++r)
        {
            const SpRecord a = sp_tape_record(&ref.tape, r),
                           b = sp_tape_record(&f.tape, r);
            CHECK(a.kind == b.kind && a.len == b.len);
            for (int64_t k = 0; k < a.len; ++k)
                CHECK(a.idx[k] == b.idx[k] && a.val[k] == b.val[k]);
        }
        for (int32_t j = 0; j < n; ++j)
        {
            CHECK(f.ws->col_lo[j] == ref.ws->col_lo[j]);
            CHECK(f.ws->col_hi[j] == ref.ws->col_hi[j]);
            kept += sp_finite(f.ws->col_lo[j]) + sp_finite(f.ws->col_hi[j]);
        }
        relaxed += f.tape.count;
        close_fixture(&ref);
        close_fixture(&f);
    }
    CHECK(relaxed > 2000 && kept > 2000);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(chain, failures);
    RUN(chain_recovery, failures);
    RUN(exposure, failures);
    RUN(fixing, failures);
    RUN(tolerance_fix, failures);
    RUN(dedupe, failures);
    RUN(limits, failures);
    RUN(cycle, failures);
    RUN(infeasibility, failures);
    RUN(redundant_rows, failures);
    RUN(redundant_recovery, failures);
    RUN(relax_bounds, failures);
    RUN(relax_needed, failures);
    RUN(relax_shortest_first, failures);
    RUN(relax_recovery, failures);
    RUN(relax_refused, failures);
    RUN(relax_chain, failures);
    RUN(relax_random, failures);
    return failures != 0;
}
