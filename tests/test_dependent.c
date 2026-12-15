/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Dependent equality rows: the rule on problems small enough to check its proofs by
 * hand, the primitive's own checks, recovery of primal-dual points, certificates
 * and rays, random dependent systems through the public interface, and the plan
 * payload that carries the proofs. */

#include "certificates.h"
#include "parallel_fixture.h"

extern const PfRule pf_rule_dependent_rows;

/* ---- Running the rule ---------------------------------------------------- */

/* Runs the rule with every live row a candidate, as on its first run, and keeps its
 * plans for inspection. */
static void propose(Fixture *f, PfPlans *plans)
{
    PfOptions options;
    pf_options_preset(&options, PREFOS_PRESET_IPM);
    int32_t rows[T_MAX];
    int64_t n_rows = 0;
    for (int32_t i = 0; i < f->ws->m; ++i)
        if (pf_ws_row_live(f->ws, i)) rows[n_rows++] = i;
    const PfContext ctx = {f->ws, &options, rows, NULL, n_rows, 0, plans};
    pf_rule_dependent_rows.find(&ctx);
}

/* Whether step s drops row `row` with the proof (rows[k], weights[k]), k < count,
 * in this order, the weights exact up to rounding. */
static bool drops(const PfPlans *plans, int64_t s, int32_t row, int32_t count,
                  const int32_t *rows, const double *weights)
{
    const PfStep *step = &plans->steps[s];
    if (step->kind != PF_STEP_DROP_ROW || step->a != row ||
        step->b != PF_DROP_DEPENDENT || step->c != count)
        return false;
    for (int32_t k = 0; k < count; ++k)
        if (plans->payload_idx.data[step->data + k] != rows[k] ||
            fabs(plans->payload_val.data[step->data + k] - weights[k]) >
                1e-14 * fabs(weights[k]))
            return false;
    return true;
}

/* Applies every step of the plans as the schedule does. */
static int commit(Fixture *f, const PfPlans *plans, PfStatus expect)
{
    for (int64_t s = 0; s < plans->n_steps; ++s)
        CHECK(pf_step_apply(f->ws, plans, s) == expect);
    CHECK(pf_ws_check(f->ws));
    return 0;
}

/* ---- Hand cases ---------------------------------------------------------- */

/*   min x0 + 2 x1 + 3 x2 + x3
 *   row 0:  x0 + x1 + x2      = 3
 *   row 1:  x1 + x3           = 1     (x3 is its own: peeled)
 *   row 2:  x0 + x1 + x2      = 3     (row 0 again)
 *   row 3:  x0 - x1           = 0,      x in [0, 10].
 * Row 2 goes with the proof (row 0, 1); row 1 has weight zero in every vanishing
 * combination and never enters the elimination. */
static int duplicated_row(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, -1, 0, 0};
    const double rl[] = {3, 1, 3, 0}, ru[] = {3, 1, 3, 0};
    const double cl[] = {0, 0, 0, 0}, cu[] = {10, 10, 10, 10}, c[] = {1, 2, 3, 1};
    test_problem(&f.t, 4, 4, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    PfPlans plans = {0};
    propose(&f, &plans);
    CHECK(!plans.failed && plans.n_plans == 1);
    CHECK(drops(&plans, 0, 2, 1, (int32_t[]) {0}, (double[]) {1.0}));
    CHECK(commit(&f, &plans, PF_OK) == 0);
    pf_plans_free(&plans);
    CHECK(f.ws->live_rows == 3 && !pf_ws_row_live(f.ws, 2) && f.tape.count == 1);
    /* Reduced rows 0, 1, 3: x0 = x1 = t, x2 = 3 - 2t, x3 = 1 - t cost 10 - 4t, so
     * t = 1: x = (1, 1, 1, 0), y = (-3, 3, 2) and z3 = -4 at the lower bound. */
    const double x[] = {1, 1, 1, 0}, y[] = {-3, 3, 2}, z[] = {0, 0, 0, -4};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.y[2] == 0.0 && f.y[0] == -3.0);
    close_fixture(&f);
    return 0;
}

/*   min x0 + x1 + x2
 *   row 0:  x0 + x1         = 2
 *   row 1:       x1 + x2    = 3
 *   row 2:  x0 + 2x1 + x2   = 5      (row 0 + row 1),   x in [0, 10]. */
static int sum_of_rows(void)
{
    Fixture f;
    const double A[] = {1, 1, 0, 0, 1, 1, 1, 2, 1};
    const double rl[] = {2, 3, 5}, ru[] = {2, 3, 5};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {1, 1, 1};
    test_problem(&f.t, 3, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    PfPlans plans = {0};
    propose(&f, &plans);
    CHECK(!plans.failed && plans.n_plans == 1);
    CHECK(drops(&plans, 0, 2, 2, (int32_t[]) {1, 0}, (double[]) {1.0, 1.0}));
    CHECK(commit(&f, &plans, PF_OK) == 0);
    pf_plans_free(&plans);
    /* Reduced: x = (0, 2, 1), y = (0, -1), z0 = -1 at the lower bound of x0. The
     * inverse sets the multiplier of row 2 to zero, whatever it held. */
    const double x[] = {0, 2, 1}, y[] = {0, -1}, z[] = {-1, 0, 0};
    CHECK(scatter(&f, x, y, z));
    f.y[2] = 7.0;
    CHECK(replay(&f, PREFOS_PRIMAL_DUAL) == PF_OK && f.y[2] == 0.0);
    CHECK(test_kkt(&f.t.p, f.x, f.y, f.z) < 1e-12);
    close_fixture(&f);
    return 0;
}

/*   min x0 + x1 + x3
 *   row 0:  x0 - x1               = 0
 *   row 1:  x0      + x2          = 1
 *   row 2:            x2 + x3     = 2
 *   row 3:       x1 + 2x2 + x3    = 3     (row 1 - row 0 + row 2),   x in [0, 10].
 * Row 1 is reduced by row 0 before it joins the basis, as x1 + x2: the proof of
 * row 3 reaches row 0 through that elimination, with weight -1. */
static int chain(void)
{
    Fixture f;
    const double A[] = {1, -1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 2, 1};
    const double rl[] = {0, 1, 2, 3}, ru[] = {0, 1, 2, 3};
    const double cl[] = {0, 0, 0, 0}, cu[] = {10, 10, 10, 10}, c[] = {1, 1, 0, 1};
    test_problem(&f.t, 4, 4, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    PfPlans plans = {0};
    propose(&f, &plans);
    CHECK(!plans.failed && plans.n_plans == 1);
    CHECK(drops(&plans, 0, 3, 3, (int32_t[]) {2, 1, 0}, (double[]) {1, 1, -1}));
    CHECK(commit(&f, &plans, PF_OK) == 0);
    pf_plans_free(&plans);
    /* Reduced: x = (0, 0, 1, 1), y = (0, 1, -1), z = (-2, -1, 0, 0). */
    const double x[] = {0, 0, 1, 1}, y[] = {0, 1, -1}, z[] = {-2, -1, 0, 0};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.y[3] == 0.0);
    close_fixture(&f);
    return 0;
}

/* Two components, interleaved in model order, each with a dependent row:
 *   row 0:  x0 + x1             = 2
 *   row 1:            x2 - x3   = 1
 *   row 2: 2x0 + 2x1            = 4      (2 row 0)
 *   row 3:            x2 + x3   = 3
 *   row 4:           3x2 - x3   = 5      (2 row 1 + row 3)
 * min x0 + 2 x1 + x2,  x in [0, 10]. */
static int two_components(void)
{
    Fixture f;
    const double A[] = {1, 1, 0, 0, 0, 0, 1, -1, 2, 2,
                        0, 0, 0, 0, 1, 1, 0, 0,  3, -1};
    const double rl[] = {2, 1, 4, 3, 5}, ru[] = {2, 1, 4, 3, 5};
    const double cl[] = {0, 0, 0, 0}, cu[] = {10, 10, 10, 10}, c[] = {1, 2, 1, 0};
    test_problem(&f.t, 5, 4, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    PfPlans plans = {0};
    propose(&f, &plans);
    CHECK(!plans.failed && plans.n_plans == 2);
    CHECK(drops(&plans, 0, 2, 1, (int32_t[]) {0}, (double[]) {2.0}));
    CHECK(drops(&plans, 1, 4, 2, (int32_t[]) {3, 1}, (double[]) {1.0, 2.0}));
    CHECK(commit(&f, &plans, PF_OK) == 0);
    pf_plans_free(&plans);
    CHECK(f.ws->live_rows == 3 && f.tape.count == 2);
    /* Reduced rows 0, 1, 3: x = (2, 0, 2, 1); y0 = -1 and z1 = -1 for x0 + 2 x1;
     * x2 - x3 = 1, x2 + x3 = 3 with costs (1, 0): y1 = y3 = -1/2. */
    const double x[] = {2, 0, 2, 1}, y[] = {-1, -0.5, -0.5}, z[] = {0, -1, 0, 0};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.y[2] == 0.0 && f.y[4] == 0.0);
    close_fixture(&f);
    return 0;
}

/* Peeling in a cascade, the rows that peel between those that remain:
 *   row 0:  x4 + x5             = 1     (x5 is its own)
 *   row 1:  x0 + x1             = 1
 *   row 2:  x3 + x4             = 1     (x4 is its own once row 0 is peeled)
 *   row 3:  x1 + x2             = 1
 *   row 4:  x2 + x3             = 1     (x3 is its own once row 2 is peeled)
 *   row 5:  x0 + 2x1 + x2       = 2     (row 1 + row 3),   x in [0, 10].
 * Rows 1, 3 and 5 remain, and row 5 goes with the proof (3, 1). Without row 5 the
 * rows form a path, every row peels, and the rule plans nothing. */
static int peeling_cascade(void)
{
    const double A[] = {0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0,
                        0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 2, 1, 0, 0, 0};
    const double side[] = {1, 1, 1, 1, 1, 2};
    const double cl[] = {0, 0, 0, 0, 0, 0}, cu[] = {10, 10, 10, 10, 10, 10};
    const double c[] = {1, 1, 1, 1, 1, 1};
    for (int32_t m = 6; m >= 5; --m)
    {
        Fixture f;
        test_problem(&f.t, m, 6, A, side, side, cl, cu, c);
        CHECK(open_fixture(&f) == 0);
        PfPlans plans = {0};
        propose(&f, &plans);
        CHECK(!plans.failed && plans.n_plans == (m == 6));
        if (m == 6)
        {
            CHECK(drops(&plans, 0, 5, 2, (int32_t[]){3, 1}, (double[]){1, 1}));
            CHECK(commit(&f, &plans, PF_OK) == 0);
        }
        pf_plans_free(&plans);
        close_fixture(&f);
    }
    return 0;
}

/*   row 0:  x0 + x1             = 1
 *   row 1:  x0 + 1.0001 x1      = 1.00005
 *   row 2:       x1             = 0.5
 * Row 2 = 1e4 (row 1 - row 0): the weights are too large, and row 2 stays, until
 * the limit allows them. */
static int large_weights(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 1.0001, 0, 1};
    const double rl[] = {1, 1.00005, 0.5}, ru[] = {1, 1.00005, 0.5};
    const double cl[] = {0, 0}, cu[] = {10, 10}, c[] = {1, 1};
    test_problem(&f.t, 3, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    PfPlans plans = {0};
    propose(&f, &plans);
    CHECK(!plans.failed && plans.n_plans == 1 && plans.steps[0].a == 2);
    CHECK(plans.steps[0].c == 2 && fabs(plans.payload_val.data[0]) > 9.99e3);
    CHECK(commit(&f, &plans, PF_REJECTED) == 0);
    CHECK(f.ws->live_rows == 3 && f.tape.count == 0);
    f.ws->nm.weight = 1e5;
    CHECK(commit(&f, &plans, PF_OK) == 0);
    pf_plans_free(&plans);
    CHECK(f.ws->live_rows == 2 && f.tape.count == 1);
    close_fixture(&f);
    return 0;
}

/* Threshold pivoting: x0, in the fewest rows, has a coefficient of 1e-13 in row 0,
 * which would scale its basis row by 1e13. The pivot is x2, and row 4 = row 0 +
 * row 1 goes with exact weights.
 *   row 0:  1e-13 x0 + x1 + x2        = 2 + 1e-13
 *   row 1:        x0 + x1      + x3   = 3
 *   row 2:             x1 + x2 + x3   = 3
 *   row 3:             x1 - x2 + x3   = 1
 *   row 4:  (1 + 1e-13) x0 + 2x1 + x2 + x3 = 5 + 1e-13 */
static int threshold_pivoting(void)
{
    Fixture f;
    const double A[] = {1e-13, 1, 1, 0, 1,  1, 0,         1, 0, 1,
                        1,     1, 0, 1, -1, 1, 1 + 1e-13, 2, 1, 1};
    const double rl[] = {2 + 1e-13, 3, 3, 1, 5 + 1e-13};
    const double cl[] = {0, 0, 0, 0}, cu[] = {10, 10, 10, 10}, c[] = {1, 1, 1, 1};
    test_problem(&f.t, 5, 4, A, rl, rl, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    PfPlans plans = {0};
    propose(&f, &plans);
    CHECK(!plans.failed && plans.n_plans == 1);
    CHECK(drops(&plans, 0, 4, 2, (int32_t[]) {1, 0}, (double[]) {1, 1}));
    pf_plans_free(&plans);
    close_fixture(&f);
    return 0;
}

/* Row 2 = row 0 + row 1 in its coefficients; its right-hand side agrees within
 * the tolerance, or disagrees, and the row stays. */
static int inconsistent(void)
{
    const double A[] = {1, 1, 0, 0, 1, 1, 1, 2, 1};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {1, 1, 1};
    const double sides[] = {5.0 + 1e-12, 5.001};
    for (int k = 0; k < 2; ++k)
    {
        Fixture f;
        const double rl[] = {2, 3, sides[k]}, ru[] = {2, 3, sides[k]};
        test_problem(&f.t, 3, 3, A, rl, ru, cl, cu, c);
        CHECK(open_fixture(&f) == 0);
        const Outcome out = run_rule(&f, &pf_rule_dependent_rows);
        CHECK(out.status == PF_OK && out.plans == 1);
        CHECK(out.steps == (k == 0) && out.rejected == (k == 1));
        CHECK(pf_ws_row_live(f.ws, 2) == (k == 1) && pf_ws_check(f.ws));
        close_fixture(&f);
    }
    return 0;
}

/* Every precondition of drop_row(DEPENDENT) that can fail, with the workspace
 * unchanged.
 *   row 0:       x0 + x1        = 1
 *   row 1:            x1 + x2   = 2
 *   row 2:       x0 + 2x1 + x2  = 3      (row 0 + row 1)
 *   row 3:  2 <=      x1 + x2  <= 5      (row 0 + row 3 has the coefficients and,
 *                                         at the lower side, the side of row 2) */
static int rejections(void)
{
    Fixture f;
    const double A[] = {1, 1, 0, 0, 1, 1, 1, 2, 1, 0, 1, 1};
    const double rl[] = {1, 2, 3, 2}, ru[] = {1, 2, 3, 5};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {1, 1, 1};
    test_problem(&f.t, 4, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const int64_t nnz = f.ws->A.nnz;
    const int32_t rows[] = {0, 1}, self[] = {0, 2}, inequality[] = {0, 3};
    const int32_t outside[] = {0, 7}, negative[] = {-1, 1};
    const double ones[] = {1, 1}, three[] = {3}, wrong[] = {1, 1.001};
    const double nan[] = {1, NAN};
    const PfCombination cases[] = {
        {0, rows, ones},       /* no rows */
        {1, rows, three},      /* 3 row 0: the sides agree, the coefficients not */
        {2, rows, wrong},      /* the sides disagree */
        {2, self, ones},       /* the row itself */
        {2, inequality, ones}, /* an inequality in the proof */
        {2, outside, ones},    /* no such row */
        {2, negative, ones},   {2, rows, nan},
    };
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); ++k)
        CHECK(pf_drop_row(f.ws, 2, PF_DROP_DEPENDENT, &cases[k]) == PF_REJECTED);
    CHECK(pf_drop_row(f.ws, 2, PF_DROP_DEPENDENT, NULL) == PF_REJECTED);
    CHECK(pf_drop_row(f.ws, 2, PF_DROP_PARALLEL, &cases[0]) == PF_REJECTED);
    CHECK(f.tape.count == 0 && f.ws->A.nnz == nnz && pf_ws_check(f.ws));
    /* Once row 2 is gone, neither it nor a proof through it can be dropped: row 0
     * = row 2 - row 1. */
    const PfCombination proof = {2, rows, ones};
    const PfCombination through = {2, (int32_t[]) {2, 1}, (double[]) {1, -1}};
    CHECK(pf_drop_row(f.ws, 2, PF_DROP_DEPENDENT, &proof) == PF_OK);
    CHECK(pf_drop_row(f.ws, 2, PF_DROP_DEPENDENT, &proof) == PF_REJECTED);
    CHECK(pf_drop_row(f.ws, 0, PF_DROP_DEPENDENT, &through) == PF_REJECTED);
    CHECK(f.tape.count == 1 && pf_ws_check(f.ws));
    close_fixture(&f);
    return 0;
}

/* An inequality implied by equalities may go the same way: row 2 holds
 * row 0 + row 1 = 3 within [2, 4], and not within [3.5, 4]. */
static int inequality_implied(void)
{
    const double A[] = {1, 1, 0, 0, 1, 1, 1, 2, 1};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {1, 1, 1};
    const PfCombination proof = {2, (int32_t[]) {0, 1}, (double[]) {1, 1}};
    const double lower[] = {2.0, 3.5};
    for (int k = 0; k < 2; ++k)
    {
        Fixture f;
        const double rl[] = {1, 2, lower[k]}, ru[] = {1, 2, 4};
        test_problem(&f.t, 3, 3, A, rl, ru, cl, cu, c);
        CHECK(open_fixture(&f) == 0);
        CHECK(pf_drop_row(f.ws, 2, PF_DROP_DEPENDENT, &proof) ==
              (k == 0 ? PF_OK : PF_REJECTED));
        CHECK(pf_ws_check(f.ws) && f.ws->live_rows == 3 - (k == 0));
        close_fixture(&f);
    }
    return 0;
}

/* ---- Certificates and rays ----------------------------------------------- */

/* Rows 0 and 1 are one equality twice; the bounds make it infeasible:
 * x0 + x1 = 1 with x >= 2. A certificate of the reduced problem holds for the
 * original with y1 = 0. */
static int farkas_round_trip(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 1};
    const double rl[] = {1, 1}, ru[] = {1, 1};
    const double cl[] = {2, 2}, cu[] = {INFINITY, INFINITY}, c[] = {1, 1};
    test_problem(&f.t, 2, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const Outcome out = run_rule(&f, &pf_rule_dependent_rows);
    CHECK(out.status == PF_OK && out.steps == 1 && !pf_ws_row_live(f.ws, 1));
    /* y0 = 1 at the side 1 and z = (-1, -1) at the bounds 2: 1 - 4 < 0. */
    const double y[] = {1}, z[] = {-1, -1};
    CHECK(scatter(&f, NULL, y, z) && replay(&f, PREFOS_FARKAS) == PF_OK);
    CHECK(f.y[0] == 1.0 && f.y[1] == 0.0);
    CHECK(test_farkas_residual(&f.t.p, f.y, f.z) == 0.0);
    CHECK(test_support(&f.t.p, f.y, f.z) == -3.0);
    close_fixture(&f);
    return 0;
}

/* min -x0 - x1 s.t. x0 - x1 = 0 twice, x >= 0: the ray (1, 1) of the reduced
 * problem meets the dropped row as well. */
static int ray_round_trip(void)
{
    Fixture f;
    const double A[] = {1, -1, 1, -1};
    const double rl[] = {0, 0}, ru[] = {0, 0};
    const double cl[] = {0, 0}, cu[] = {INFINITY, INFINITY}, c[] = {-1, -1};
    test_problem(&f.t, 2, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const Outcome out = run_rule(&f, &pf_rule_dependent_rows);
    CHECK(out.status == PF_OK && out.steps == 1);
    const double d[] = {1, 1};
    CHECK(scatter(&f, d, NULL, NULL) && replay(&f, PREFOS_RAY) == PF_OK);
    double slope = 0.0;
    CHECK(test_ray(&f.t.p, f.x, &slope) == 0.0 && slope == -2.0);
    close_fixture(&f);
    return 0;
}

/* ---- The plan payload ---------------------------------------------------- */

/* Steps with proofs of every size, between steps without: each finds its own
 * rows and weights, a clear empties the payload, and applying a step hands its
 * proof to the primitive. */
static int payload(void)
{
    PfPlans plans = {0};
    const int32_t three[] = {4, 5, 6}, one[] = {9};
    const double w3[] = {0.5, -1, 2}, w1[] = {3};
    pf_plan_fix(&plans, 0, 1.0, PF_FIX_BOUNDS);
    pf_plan_drop_row(&plans, 7, PF_DROP_DEPENDENT, &(PfCombination) {3, three, w3});
    pf_plan_drop_row(&plans, 8, PF_DROP_REDUNDANT, NULL);
    pf_plan_begin(&plans);
    pf_plan_bound(&plans, 1, PF_UPPER, 2.0, 3);
    pf_plan_drop_row(&plans, 2, PF_DROP_PARALLEL, &(PfCombination) {1, one, w1});
    pf_plan_end(&plans);
    CHECK(!plans.failed && plans.n_plans == 4 && plans.n_steps == 5);
    CHECK(plans.payload_idx.count == 4 && plans.payload_val.count == 4);
    const PfStep *s = plans.steps;
    CHECK(s[1].c == 3 && s[1].data == 0 && s[2].c == 0 && s[4].c == 1);
    CHECK(s[4].data == 3 && plans.payload_idx.data[3] == 9);
    for (int k = 0; k < 3; ++k)
        CHECK(plans.payload_idx.data[k] == three[k] &&
              plans.payload_val.data[k] == w3[k]);
    pf_plans_clear(&plans);
    CHECK(plans.n_steps == 0 && plans.payload_idx.count == 0 &&
          plans.payload_val.count == 0);
    /* Through pf_step_apply: row 1 = 2 row 0 by a parallel proof, row 2 = row 0 +
     * row 1 by a dependent one, after a step that carries nothing. */
    Fixture f;
    const double A[] = {1, 1, 2, 2, 3, 3};
    const double rl[] = {1, 2, 3}, ru[] = {1, 2, 3};
    const double cl[] = {0, 0}, cu[] = {10, 10}, c[] = {1, 1};
    test_problem(&f.t, 3, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    pf_plan_drop_row(&plans, 0, PF_DROP_REDUNDANT, NULL);
    pf_plan_drop_row(&plans, 2, PF_DROP_DEPENDENT,
                     &(PfCombination) {2, (int32_t[]) {0, 1}, (double[]) {1, 1}});
    pf_plan_drop_row(&plans, 1, PF_DROP_PARALLEL,
                     &(PfCombination) {1, (int32_t[]) {0}, (double[]) {2}});
    CHECK(!plans.failed && plans.payload_idx.count == 3);
    CHECK(pf_step_apply(f.ws, &plans, 0) == PF_REJECTED);
    CHECK(pf_step_apply(f.ws, &plans, 1) == PF_OK);
    CHECK(pf_step_apply(f.ws, &plans, 2) == PF_OK);
    CHECK(f.ws->live_rows == 1 && pf_ws_check(f.ws));
    pf_plans_free(&plans);
    close_fixture(&f);
    return 0;
}

/* ---- Random dependent systems -------------------------------------------- */

enum
{
    R_COLS = 50,
    R_ROWS = 48,
    R_PER_ROW = 6,
    R_NNZ = R_ROWS * R_COLS
};

typedef struct
{
    int64_t start[R_ROWS + 1];
    int32_t col[R_NNZ];
    double val[R_NNZ], dense[R_ROWS][R_COLS];
    double lo[R_ROWS], hi[R_ROWS], cl[R_COLS], cu[R_COLS], c[R_COLS], x[R_COLS];
    bool dependent[R_ROWS], perturbed[R_ROWS];
    PreFOSProblem p;
} Random;

static uint64_t next_random(uint64_t *state)
{
    *state = *state * 6364136223846793005ull + 1442695040888963407ull;
    return *state >> 33;
}

static double uniform(uint64_t *state, double lo, double hi)
{
    return lo + (hi - lo) * (double) next_random(state) / 2147483648.0;
}

/* Rows in model order: every fourth row from the fourth on is s * sum_k w_k row k
 * over two or three earlier independent rows, w_k in {1, -1, 2, -0.5} and s a
 * scale in [0.01, 100]; the others have R_PER_ROW random entries, scaled by a
 * factor in [0.001, 1000]: with `level`, all of the factor's magnitude. Sides are
 * A x for a point x inside the bounds; with `perturb`, every other dependent row's
 * side moves by 1e-3 relative. */
static void random_system(Random *r, uint64_t seed, bool perturb, bool level)
{
    memset(r, 0, sizeof(*r));
    uint64_t s = seed;
    int32_t independent[R_ROWS], n_independent = 0, n_dependent = 0;
    for (int32_t j = 0; j < R_COLS; ++j)
    {
        r->x[j] = uniform(&s, 1, 2);
        r->cl[j] = 0.0, r->cu[j] = 10.0, r->c[j] = uniform(&s, -1, 1);
    }
    static const double weights[] = {1, -1, 2, -0.5};
    for (int32_t i = 0; i < R_ROWS; ++i)
    {
        r->dependent[i] = i % 4 == 3;
        if (r->dependent[i])
        {
            const double scale = pow(10.0, uniform(&s, -2, 2));
            const int32_t terms = 2 + (int32_t) (next_random(&s) % 2);
            const int32_t first = (int32_t) (next_random(&s) % n_independent);
            for (int32_t t = 0; t < terms; ++t) /* distinct rows: no cancellation */
            {
                const int32_t k = independent[(first + t) % n_independent];
                const double w = scale * weights[next_random(&s) % 4];
                for (int32_t j = 0; j < R_COLS; ++j)
                    r->dense[i][j] += w * r->dense[k][j];
            }
            r->perturbed[i] = perturb && n_dependent++ % 2 == 1;
        }
        else
        {
            const double scale = pow(10.0, uniform(&s, -3, 3));
            for (int32_t t = 0; t < R_PER_ROW; ++t)
            {
                /* Drawn in the order clang evaluated the expression they were. */
                const double u = uniform(&s, 1, 2);
                const double sign = next_random(&s) % 2 ? 1 : -1;
                r->dense[i][next_random(&s) % R_COLS] =
                    scale * (level ? 1.0 : u) * sign;
            }
            independent[n_independent++] = i;
        }
        double side = 0.0;
        for (int32_t j = 0; j < R_COLS; ++j) side += r->dense[i][j] * r->x[j];
        if (r->perturbed[i]) side += 1e-3 * (1.0 + fabs(side));
        r->lo[i] = r->hi[i] = side;
    }
    r->start[0] = 0;
    for (int32_t i = 0; i < R_ROWS; ++i)
    {
        r->start[i + 1] = r->start[i];
        for (int32_t j = 0; j < R_COLS; ++j)
            if (r->dense[i][j] != 0.0)
            {
                r->col[r->start[i + 1]] = j;
                r->val[r->start[i + 1]++] = r->dense[i][j];
            }
    }
    r->p.n = R_COLS;
    r->p.A =
        (PreFOSSparse) {R_ROWS, R_COLS, r->start[R_ROWS], r->start, r->col, r->val};
    r->p.row_lower = r->lo, r->p.row_upper = r->hi;
    r->p.col_lower = r->cl, r->p.col_upper = r->cu, r->p.c = r->c;
}

/* The IPM preset with every rule but this one switched off. */
static PreFOSOptions *dependent_alone(void)
{
    static const char *const others[] = {"rule_fixed_columns",
                                         "rule_empty_rows",
                                         "rule_empty_columns",
                                         "rule_singleton_rows",
                                         "rule_singleton_columns",
                                         "rule_singleton_inequalities",
                                         "rule_doubleton_equations",
                                         "rule_dual_fixing",
                                         "rule_propagation",
                                         "rule_redundant_rows",
                                         "rule_parallel_rows",
                                         "rule_parallel_columns",
                                         "relax_bounds",
                                         "rule_projection",
                                         "rule_elimination"};
    PreFOSOptions *o = prefos_options_create(PREFOS_PRESET_IPM);
    for (size_t k = 0; o && k < sizeof(others) / sizeof(others[0]); ++k)
        if (prefos_options_set(o, others[k], 0.0) != PREFOS_OK)
        {
            prefos_options_free(o);
            return NULL;
        }
    return o;
}

/* Presolves a random system: exactly the dependent rows go, but those whose side
 * was moved, which drop_row rejects. The point x of the reduced problem meets every
 * row of the original, and the dropped rows recover y = 0. */
static int random_case(uint64_t seed, bool perturb)
{
    static Random r;
    random_system(&r, seed, perturb, false);
    PreFOSOptions *o = dependent_alone();
    PreFOSPresolver *p = NULL;
    CHECK(o && prefos_create(&r.p, o, &p) == PREFOS_OK);
    prefos_options_free(o);
    CHECK(prefos_presolve(p) == PREFOS_OK);
    int32_t dropped = 0, rejected = 0;
    for (int32_t i = 0; i < R_ROWS; ++i)
    {
        dropped += r.dependent[i] && !r.perturbed[i];
        rejected += r.perturbed[i];
    }
    double steps = -1.0, rejections = -1.0;
    CHECK(prefos_stat(p, "dependent_rows.steps", &steps) == PREFOS_OK);
    CHECK(prefos_stat(p, "dependent_rows.rejected", &rejections) == PREFOS_OK);
    CHECK(steps == dropped && rejections == rejected);
    const PreFOSProblem *reduced = prefos_reduced(p);
    CHECK(reduced->n == R_COLS && reduced->A.rows == R_ROWS - dropped);
    const int32_t *columns, *rows;
    CHECK(prefos_reduced_indices(p, &columns, &rows) == PREFOS_OK);
    bool kept[R_ROWS] = {false};
    for (int32_t k = 0; k < reduced->A.rows; ++k) kept[rows[k]] = true;
    for (int32_t i = 0; i < R_ROWS; ++i)
        CHECK(kept[i] == (!r.dependent[i] || r.perturbed[i]));
    double xr[R_COLS], yr[R_ROWS], zr[R_COLS], x[R_COLS], y[R_ROWS], z[R_COLS];
    for (int32_t k = 0; k < R_COLS; ++k) xr[k] = r.x[columns[k]], zr[k] = 0.0;
    for (int32_t k = 0; k < reduced->A.rows; ++k) yr[k] = 1.0 + k;
    const PreFOSRequest request = {PREFOS_PRIMAL_DUAL, 0, 1e-9};
    const PreFOSPointView view = {xr, yr, zr, NULL};
    PreFOSPoint original = {x, y, z, NULL};
    CHECK(prefos_recover(p, &request, &view, &original) == PREFOS_OK);
    for (int32_t i = 0; i < R_ROWS; ++i)
    {
        double ax = 0.0, terms = 0.0;
        for (int32_t j = 0; j < R_COLS; ++j)
        {
            ax += r.dense[i][j] * x[j];
            terms += fabs(r.dense[i][j] * x[j]);
        }
        if (!r.perturbed[i]) CHECK(fabs(ax - r.lo[i]) <= 1e-12 * (1.0 + terms));
        CHECK(kept[i] ? y[i] != 0.0 : y[i] == 0.0);
    }
    prefos_free(p);
    return 0;
}

static int random_systems(void)
{
    for (uint64_t seed = 1; seed <= 8; ++seed)
    {
        CHECK(random_case(seed, false) == 0);
        CHECK(random_case(seed, true) == 0);
    }
    return 0;
}

/* ---- Entry order and numbering ------------------------------------------- */

/* Reverses the entries of every row of A in place; twice restores them. */
static void reverse_rows(PfMatrix *A)
{
    for (int32_t i = 0; i < A->rows; ++i)
        for (int64_t p = A->span[i].start, q = A->span[i].end - 1; p < q; ++p, --q)
        {
            const int32_t col = A->col[p], twin = A->twin[p];
            const double val = A->val[p];
            A->col[p] = A->col[q], A->twin[p] = A->twin[q], A->val[p] = A->val[q];
            A->col[q] = col, A->twin[q] = twin, A->val[q] = val;
        }
}

/* The rule's plans on problem p, every row a candidate, in a workspace of its own
 * whose rows hold their entries in increasing column order or, `reversed`, in
 * decreasing order. */
static int plans_of(const PreFOSProblem *p, bool reversed, PfPlans *plans)
{
    const PfNumerics nm = pf_numerics_default();
    PfModel model;
    PfTape tape = {0};
    PfWorkspace *ws = NULL;
    CHECK(pf_model_copy(&model, p) == PF_OK);
    CHECK(pf_ws_create(&ws, &model, &nm, &tape) == PF_OK);
    int32_t *rows = malloc((size_t) ws->m * sizeof(int32_t));
    CHECK(rows);
    for (int32_t i = 0; i < ws->m; ++i) rows[i] = i;
    PfOptions options;
    pf_options_preset(&options, PREFOS_PRESET_IPM);
    const PfContext ctx = {ws, &options, rows, NULL, ws->m, 0, plans};
    if (reversed) reverse_rows(&ws->A);
    pf_rule_dependent_rows.find(&ctx);
    if (reversed) reverse_rows(&ws->A);
    CHECK(!plans->failed && pf_ws_check(ws));
    free(rows);
    pf_ws_destroy(ws);
    pf_tape_free(&tape);
    pf_model_free(&model);
    return 0;
}

/* Whether two runs planned the same steps with the same proofs, bit for bit. */
static bool same_plans(const PfPlans *a, const PfPlans *b)
{
    if (a->n_plans != b->n_plans || a->n_steps != b->n_steps ||
        a->payload_idx.count != b->payload_idx.count)
        return false;
    for (int64_t s = 0; s < a->n_steps; ++s)
    {
        const PfStep *p = &a->steps[s], *q = &b->steps[s];
        if (p->kind != q->kind || p->a != q->a || p->b != q->b || p->c != q->c ||
            p->data != q->data)
            return false;
    }
    for (int64_t k = 0; k < a->payload_idx.count; ++k)
        if (a->payload_idx.data[k] != b->payload_idx.data[k] ||
            memcmp(&a->payload_val.data[k], &b->payload_val.data[k],
                   sizeof(double)) != 0)
            return false;
    return true;
}

/* The plans depend on the problem, not on the order of the entries in its rows:
 * random systems, and systems whose independent rows hold entries of one magnitude,
 * where pivots tie often, give the same plans forwards and backwards, weights bit
 * for bit. A copy that numbered its columns as the rows first hold them, pivots
 * tying on that number, fails here. */
static int entry_order(void)
{
    static Random r;
    for (uint64_t seed = 1; seed <= 8; ++seed)
        for (int level = 0; level < 2; ++level)
        {
            random_system(&r, seed, false, level);
            PfPlans forwards = {0}, backwards = {0};
            CHECK(plans_of(&r.p, false, &forwards) == 0);
            CHECK(plans_of(&r.p, true, &backwards) == 0);
            CHECK(forwards.n_plans == R_ROWS / 4);
            CHECK(same_plans(&forwards, &backwards));
            pf_plans_free(&forwards);
            pf_plans_free(&backwards);
        }
    return 0;
}

/* The rows of two_components on columns a million apart, the first rows holding the
 * last columns, and a row that peels holding column 0: the rule reads only the
 * columns the rows hold, numbers them in the copy in the workspace's order, which is
 * not the order the rows first hold them in, and plans as on the small problem. */
static int distant_columns(void)
{
    enum
    {
        N = 1 << 20
    };
    const int32_t x0 = N - 1, x1 = N / 2, x2 = 7, x3 = 3;
    int64_t start[] = {0, 2, 4, 6, 8, 10, 12};
    int32_t col[] = {x1, x0, x3, x2, x1, x0, x3, x2, x3, x2, 0, x2};
    double val[] = {1, 1, -1, 1, 2, 2, 1, 1, -1, 3, 1, 1};
    double side[] = {2, 1, 4, 3, 5, 1};
    double *lo = malloc(N * sizeof(double)), *hi = malloc(N * sizeof(double));
    double *c = calloc(N, sizeof(double));
    CHECK(lo && hi && c);
    for (int32_t j = 0; j < N; ++j) lo[j] = 0.0, hi[j] = 10.0;
    PreFOSProblem p = {0};
    p.n = N;
    p.A = (PreFOSSparse){6, N, 12, start, col, val};
    p.row_lower = p.row_upper = side;
    p.col_lower = lo, p.col_upper = hi, p.c = c;
    PfPlans plans = {0};
    CHECK(plans_of(&p, false, &plans) == 0);
    CHECK(plans.n_plans == 2);
    CHECK(drops(&plans, 0, 2, 1, (int32_t[]){0}, (double[]){2.0}));
    CHECK(drops(&plans, 1, 4, 2, (int32_t[]){3, 1}, (double[]){1.0, 2.0}));
    pf_plans_free(&plans);
    free(lo), free(hi), free(c);
    return 0;
}

/* A dense block of k random rows and a last row that is the sum of the first two.
 * Reducing the block costs about k^3 / 3 against a budget of 128 k^2, so a block
 * of 40 rows finds the last row dependent and one of 480 rows stops before it. */
static int budget_case(int32_t k, double expect)
{
    const int32_t m = k + 1;
    int64_t *start = malloc((size_t) (m + 1) * sizeof(int64_t));
    int32_t *col = malloc((size_t) m * (size_t) k * sizeof(int32_t));
    double *val = malloc((size_t) m * (size_t) k * sizeof(double));
    double *side = malloc((size_t) m * sizeof(double));
    double *lo = malloc((size_t) k * sizeof(double)),
           *hi = malloc((size_t) k * sizeof(double));
    double *c = malloc((size_t) k * sizeof(double));
    CHECK(start && col && val && side && lo && hi && c);
    uint64_t s = 7;
    start[0] = 0;
    for (int32_t i = 0; i < m; ++i)
    {
        side[i] = 0.0;
        for (int32_t j = 0; j < k; ++j)
        {
            const int64_t p = (int64_t) i * k + j;
            col[p] = j;
            val[p] = i < k ? uniform(&s, 1, 2) : val[j] + val[k + j];
            side[i] += val[p];
        }
        start[i + 1] = start[i] + k;
    }
    for (int32_t j = 0; j < k; ++j) lo[j] = 0.0, hi[j] = 10.0, c[j] = 1.0;
    PreFOSProblem problem = {0};
    problem.n = k;
    problem.A = (PreFOSSparse) {m, k, start[m], start, col, val};
    problem.row_lower = problem.row_upper = side;
    problem.col_lower = lo, problem.col_upper = hi, problem.c = c;
    PreFOSOptions *o = dependent_alone();
    PreFOSPresolver *p = NULL;
    CHECK(o && prefos_create(&problem, o, &p) == PREFOS_OK);
    prefos_options_free(o);
    double steps = -1.0, rows = -1.0;
    CHECK(prefos_presolve(p) == PREFOS_OK);
    CHECK(prefos_stat(p, "dependent_rows.steps", &steps) == PREFOS_OK);
    CHECK(prefos_stat(p, "reduced_rows", &rows) == PREFOS_OK);
    CHECK(steps == expect && rows == m - expect);
    prefos_free(p);
    free(start), free(col), free(val), free(side), free(lo), free(hi), free(c);
    return 0;
}

static int budget(void)
{
    CHECK(budget_case(40, 1.0) == 0);
    CHECK(budget_case(480, 0.0) == 0);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(duplicated_row, failures);
    RUN(sum_of_rows, failures);
    RUN(chain, failures);
    RUN(two_components, failures);
    RUN(peeling_cascade, failures);
    RUN(large_weights, failures);
    RUN(threshold_pivoting, failures);
    RUN(inconsistent, failures);
    RUN(rejections, failures);
    RUN(inequality_implied, failures);
    RUN(farkas_round_trip, failures);
    RUN(ray_round_trip, failures);
    RUN(payload, failures);
    RUN(random_systems, failures);
    RUN(entry_order, failures);
    RUN(distant_columns, failures);
    RUN(budget, failures);
    return failures != 0;
}
