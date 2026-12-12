/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The eliminate primitive and the elimination rule (design §8, EXHAUSTIVE).
 * Primitive: what it takes beyond substitute (an equality that implies both bounds
 * of x_j, a pivot against its column), every refusal leaving the workspace as it
 * was, and stale plans that reject themselves at commit. Rule: the screening of
 * candidates, implied freeness, the Markowitz order, the fill count, one plan per
 * row and column, and batches of disjoint footprints. Planted LPs and QPs: free and
 * implied-free columns eliminated, a planted KKT point of the reduced problem,
 * recovered and audited on the original by prefos_evaluate, exact and perturbed.
 * Through the public interface: a problem that elimination opens up. */

#include "primitives/primitives.h"
#include "recover/recover.h"
#include "schedule/rule.h"
#include "support.h"
#include "test.h"

#include <stdlib.h>

/* No limit on fill. */
#define ANY 1000

typedef struct
{
    TestProblem t;
    PfModel model;
    PfTape tape;
    PfWorkspace *ws;
    double x[T_MAX], y[T_MAX], z[T_MAX];
} Fixture;

static int open_fixture(Fixture *f)
{
    const PfNumerics nm = pf_numerics_default();
    memset(&f->tape, 0, sizeof(f->tape));
    CHECK(pf_model_copy(&f->model, &f->t.p) == PF_OK);
    CHECK(pf_ws_create(&f->ws, &f->model, &nm, &f->tape) == PF_OK);
    return 0;
}

static void close_fixture(Fixture *f)
{
    pf_ws_destroy(f->ws);
    pf_tape_free(&f->tape);
    pf_model_free(&f->model);
}

/* What a rejected primitive must leave as it was. */
typedef struct
{
    int64_t records, nnz, q, size;
    int32_t rows, cols;
} Snapshot;

static Snapshot snapshot(const Fixture *f)
{
    const Snapshot s = {f->tape.count, f->ws->A.nnz,     f->ws->Q.nnz,
                        f->tape.size,  f->ws->live_rows, f->ws->live_cols};
    return s;
}

static bool unchanged(const Fixture *f, Snapshot s)
{
    const Snapshot now = snapshot(f);
    return pf_ws_check(f->ws) && now.records == s.records && now.nnz == s.nnz &&
           now.q == s.q && now.size == s.size && now.rows == s.rows &&
           now.cols == s.cols;
}

/* ---- The primitive ------------------------------------------------------ */

/* x0 = x1 + x2 through row 0, x1, x2, x3 in [0, 1]: row 0 implies x0 in [0, 2].
 *   row 0: x0 - x1 - x2 = 0,  row 1: x0 + x3 <= t.
 * The bounds of x0, and t, case by case:
 *   [0, 2], t = 3        implied by row 0: the row goes, row 1 becomes
 *                        x1 + x2 + x3 <= 3
 *   [0, 1.5], t = 3      x0 <= 1.5 is implied by neither row
 *   [0.5, 2], t = 3      nor is x0 >= 0.5
 *   free, t = 3          nothing to imply
 *   [0, 1.5], t = 1.5    row 1 implies x0 <= 1.5, row 0 x0 >= 0
 * pf_eliminate refuses what is not implied, which pf_substitute does, keeping row
 * 0 as the bound. */
static int implied_bounds(void)
{
    const double A[] = {1, -1, -1, 0, 1, 0, 0, 1};
    const double c[] = {0, 0, 0, 0};
    const double lows[] = {0, 0, 0.5, -INFINITY, 0};
    const double highs[] = {2, 1.5, 2, INFINITY, 1.5};
    const double sides[] = {3, 3, 3, 3, 1.5};
    for (int k = 0; k < 5; ++k)
    {
        Fixture f;
        const double cl[] = {lows[k], 0, 0, 0}, cu[] = {highs[k], 1, 1, 1};
        const double rl[] = {0, -INFINITY}, ru[] = {0, sides[k]};
        test_problem(&f.t, 2, 4, A, rl, ru, cl, cu, c);
        CHECK(open_fixture(&f) == 0);
        const Snapshot before = snapshot(&f);
        const bool implied = k == 0 || k == 3 || k == 4;
        CHECK(pf_implied_free(f.ws, 0) == implied);
        CHECK(pf_eliminate(f.ws, 0, 0, 0) == (implied ? PF_OK : PF_REJECTED));
        if (implied)
        {
            CHECK(pf_ws_check(f.ws) && !pf_ws_row_live(f.ws, 0) &&
                  !pf_ws_col_live(f.ws, 0));
            CHECK(pf_ws_row_len(f.ws, 1) == 3 && pf_ws_coef(f.ws, 1, 1) == 1.0 &&
                  pf_ws_coef(f.ws, 1, 2) == 1.0 && f.ws->row_hi[1] == sides[k]);
            CHECK(f.ws->A.nnz == before.nnz - 2);
        }
        else
        {
            CHECK(unchanged(&f, before));
            CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && pf_ws_row_live(f.ws, 0));
        }
        close_fixture(&f);
    }
    return 0;
}

/* Each precondition, refused with nothing changed. Columns are free unless said.
 *   row 0: x0 + x1 + x2 = 1          x0 in row 1 with 200: the column pivot
 *   row 1: 200 x0 + x3 <= 4
 *   row 2: 0.001 x4 + x5 + x6 = 0    x4: the row pivot
 *   row 3: x4 + x7 <= 1
 *   row 4: x7 + 40 x8 + 40 x9 = 0    x7: growth 80 into row 3
 *   row 5: x1 + x3 + x5 >= -1        an inequality
 * pf_substitute, which tests no column pivot, accepts x0 where pf_eliminate does
 * not. */
static int refusals(void)
{
    Fixture f;
    double A[6 * 10] = {0};
    A[0 * 10 + 0] = A[0 * 10 + 1] = A[0 * 10 + 2] = 1;
    A[1 * 10 + 0] = 200, A[1 * 10 + 3] = 1;
    A[2 * 10 + 4] = 0.001, A[2 * 10 + 5] = A[2 * 10 + 6] = 1;
    A[3 * 10 + 4] = A[3 * 10 + 7] = 1;
    A[4 * 10 + 7] = 1, A[4 * 10 + 8] = A[4 * 10 + 9] = 40;
    A[5 * 10 + 1] = A[5 * 10 + 3] = A[5 * 10 + 5] = 1;
    const double rl[] = {1, -INFINITY, 0, -INFINITY, 0, -1};
    const double ru[] = {1, 4, 0, 1, 0, INFINITY};
    double cl[10], cu[10], c[10] = {0};
    for (int32_t j = 0; j < 10; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
    test_problem(&f.t, 6, 10, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const Snapshot before = snapshot(&f);
    CHECK(pf_eliminate(f.ws, 0, 0, ANY) == PF_REJECTED); /* column pivot */
    CHECK(pf_eliminate(f.ws, 4, 2, ANY) == PF_REJECTED); /* row pivot */
    CHECK(pf_eliminate(f.ws, 7, 4, ANY) == PF_REJECTED); /* growth */
    CHECK(pf_eliminate(f.ws, 1, 5, ANY) == PF_REJECTED); /* an inequality */
    CHECK(pf_eliminate(f.ws, 3, 0, ANY) == PF_REJECTED); /* x3 is not in row 0 */
    CHECK(pf_eliminate(f.ws, -1, 0, ANY) == PF_REJECTED);
    CHECK(pf_eliminate(f.ws, 0, 9, ANY) == PF_REJECTED);
    CHECK(unchanged(&f, before));
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && pf_ws_check(f.ws));
    close_fixture(&f);
    return 0;
}

/* No rewritten entry below nm.tiny times the largest of its row: x0 = -x1 -
 * 1e-7 x2 would give row 1 the entry -1e-7 of x2 beside the 1 of x1 and x3, which
 * pf_eliminate refuses and pf_substitute, outside elimination chains, does not. */
static int tiny_entries(void)
{
    Fixture f;
    const double A[] = {1, 1, 1e-7, 0, 1, 0, 0, 1};
    const double rl[] = {0, -INFINITY}, ru[] = {0, 1};
    const double cl[] = {-INFINITY, 0, 0, 0}, cu[] = {INFINITY, 1, 1, 1};
    const double c[] = {0, 0, 0, 0};
    test_problem(&f.t, 2, 4, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const Snapshot before = snapshot(&f);
    CHECK(pf_eliminate(f.ws, 0, 0, ANY) == PF_REJECTED && unchanged(&f, before));
    f.ws->nm.tiny = 1e-8;
    CHECK(pf_eliminate(f.ws, 0, 0, ANY) == PF_OK && pf_ws_check(f.ws));
    CHECK(pf_ws_coef(f.ws, 1, 2) == -1e-7);
    close_fixture(&f);
    return 0;
}

/* Fill in A. x0 is free, in row 0 with x1 to x3 and in rows 1 to 3 with one other
 * column each, x4 to x6: each of rows 1 to 3 gains x1 to x3 and loses x0, +2, and
 * row 0 goes, -4: +2 in all, which the limit decides. */
static int fill_in_a(void)
{
    Fixture f;
    double A[4 * 7] = {0};
    A[0 * 7 + 0] = A[0 * 7 + 1] = A[0 * 7 + 2] = A[0 * 7 + 3] = 1;
    for (int32_t i = 1; i <= 3; ++i) A[i * 7 + 0] = 1, A[i * 7 + 3 + i] = (double) i;
    const double rl[] = {1, -INFINITY, -INFINITY, -INFINITY}, ru[] = {1, 2, 3, 4};
    double cl[7], cu[7], c[7] = {0};
    for (int32_t j = 0; j < 7; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
    test_problem(&f.t, 4, 7, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const Snapshot before = snapshot(&f);
    CHECK(pf_eliminate(f.ws, 0, 0, 0) == PF_REJECTED && unchanged(&f, before));
    CHECK(pf_eliminate(f.ws, 0, 0, 1) == PF_REJECTED && unchanged(&f, before));
    CHECK(pf_eliminate(f.ws, 0, 0, 2) == PF_OK && pf_ws_check(f.ws));
    CHECK(f.ws->A.nnz == before.nnz + 2);
    close_fixture(&f);
    return 0;
}

/* Fill in Q and the Hessian. x0, a singleton column with Q_00 = 1, is free in
 * row 0 with x1 to x5, which have Q_kk = 1: x0 = -(x1 + ... + x5) adds the ten
 * pairs of e e' to Q and changes its diagonal, +10, against the 6 entries of row 0
 * and Q_00: +3. x6 = -8 x7 - x1 would spread the Hessian by (1 + 8)^2 = 81 > 64. */
static int fill_in_q(void)
{
    Fixture f;
    double A[2 * 8] = {0};
    for (int32_t k = 0; k <= 5; ++k) A[0 * 8 + k] = 1;
    A[1 * 8 + 6] = 1, A[1 * 8 + 7] = 8, A[1 * 8 + 1] = 1;
    const double rl[] = {0, 0}, ru[] = {0, 0};
    double cl[8], cu[8], c[8] = {0};
    for (int32_t j = 0; j < 8; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
    test_problem(&f.t, 2, 8, A, rl, ru, cl, cu, c);
    double Q[64] = {0};
    for (int32_t k = 0; k < 8; ++k) Q[k * 8 + k] = 1;
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    const Snapshot before = snapshot(&f);
    CHECK(pf_eliminate(f.ws, 6, 1, ANY) == PF_REJECTED && unchanged(&f, before));
    CHECK(pf_eliminate(f.ws, 0, 0, 2) == PF_REJECTED && unchanged(&f, before));
    CHECK(pf_eliminate(f.ws, 0, 0, 3) == PF_OK && pf_ws_check(f.ws));
    CHECK(pf_ws_quad(f.ws, 1, 2) == 1.0 && pf_ws_quad(f.ws, 1, 1) == 2.0);
    close_fixture(&f);
    return 0;
}

/* Plans that an earlier plan of the run made stale reject themselves when they
 * commit, and leave the workspace as it was:
 *   row 0: x0 + x1 + x2 = 0         x0, x1 free
 *   row 1: x0 + x3 + x4 = 0
 *   row 2: x2 + x5 + x6 = 0         x5 in [-2, 0], implied by row 2
 *   row 3: x1 - x3 + x4 + x7 = 0    x7 free
 * The other columns lie in [0, 1]. The plans: (x0, row 0); (x0, row 1), whose
 * column is gone after the first; (x2, row 0), whose row is gone; (x1, row 3),
 * which still holds. Between them, x2 is substituted through row 1, which gives
 * row 2 the free x1 and leaves x5 no longer implied free. */
static int stale_plans(void)
{
    Fixture f;
    double A[4 * 8] = {0};
    A[0 * 8 + 0] = A[0 * 8 + 1] = A[0 * 8 + 2] = 1;
    A[1 * 8 + 0] = A[1 * 8 + 3] = A[1 * 8 + 4] = 1;
    A[2 * 8 + 2] = A[2 * 8 + 5] = A[2 * 8 + 6] = 1;
    A[3 * 8 + 1] = 1, A[3 * 8 + 3] = -1, A[3 * 8 + 4] = A[3 * 8 + 7] = 1;
    const double rl[] = {0, 0, 0, 0}, ru[] = {0, 0, 0, 0};
    const double cl[] = {-INFINITY, -INFINITY, 0, 0, 0, -2, 0, -INFINITY};
    const double cu[] = {INFINITY, INFINITY, 1, 1, 1, 0, 1, INFINITY};
    const double c[8] = {0};
    test_problem(&f.t, 4, 8, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_implied_free(f.ws, 5));
    PfPlans plans = {0};
    pf_plan_eliminate(&plans, 0, 0, ANY);
    pf_plan_eliminate(&plans, 0, 1, ANY);
    pf_plan_eliminate(&plans, 2, 0, ANY);
    pf_plan_eliminate(&plans, 1, 3, ANY);
    CHECK(!plans.failed && plans.n_plans == 4);
    CHECK(pf_step_apply(f.ws, &plans, 0) == PF_OK && pf_ws_check(f.ws));
    const Snapshot before = snapshot(&f);
    CHECK(pf_step_apply(f.ws, &plans, 1) == PF_REJECTED); /* x0 is gone */
    CHECK(pf_step_apply(f.ws, &plans, 2) == PF_REJECTED); /* row 0 is gone */
    CHECK(unchanged(&f, before));
    /* Row 1 is now -x1 - x2 + x3 + x4 = 0: x2 is not implied free (x1 is free),
     * and substituting it makes row 2 -x1 + x3 + x4 + x5 + x6 = 0. */
    CHECK(pf_eliminate(f.ws, 2, 1, ANY) == PF_REJECTED && unchanged(&f, before));
    CHECK(pf_substitute(f.ws, 2, 1, ANY) == PF_OK && pf_ws_check(f.ws));
    const Snapshot after = snapshot(&f);
    CHECK(!pf_implied_free(f.ws, 5));
    CHECK(pf_eliminate(f.ws, 5, 2, ANY) == PF_REJECTED && unchanged(&f, after));
    CHECK(pf_step_apply(f.ws, &plans, 3) == PF_OK && pf_ws_check(f.ws));
    pf_plans_free(&plans);
    close_fixture(&f);
    return 0;
}

/* ---- The rule ----------------------------------------------------------- */

extern const PfRule pf_rule_elimination;

/* The pairs the rule proposes on its first run, in order, as (column, row). */
static int64_t proposed(const Fixture *f, int32_t *cols, int32_t *rows)
{
    PfOptions options;
    pf_options_preset(&options, PREFOS_PRESET_IPM);
    int32_t all_rows[T_MAX], all_cols[T_MAX];
    for (int32_t i = 0; i < f->ws->m; ++i) all_rows[i] = i;
    for (int32_t j = 0; j < f->ws->n; ++j) all_cols[j] = j;
    PfPlans plans = {0};
    const PfContext ctx = {f->ws,    &options, all_rows, all_cols,
                           f->ws->m, f->ws->n, &plans};
    pf_rule_elimination.find(&ctx);
    int64_t count = 0;
    for (int64_t s = 0; s < plans.n_steps; ++s)
        if (plans.steps[s].kind == PF_STEP_ELIMINATE)
        {
            cols[count] = plans.steps[s].a;
            rows[count++] = plans.steps[s].b;
        }
    pf_plans_free(&plans);
    return count;
}

/* The screen and the batches. Free columns unless said; x2, x6, x11 in [0, 1],
 * x5 in [-3, 3].
 *   row 0: x0 + x1 + x2 = 1      (x0, 0) and (x1, 0): Markowitz (3-1)(2-1) = 2
 *   row 1: x0 + x3 + x8 <= 5
 *   row 2: x4 + x5 + x6 = 0      (x4, 2): (2)(3-1) = 4
 *   row 3: x4 + x7 <= 1
 *   row 4: x4 - x7 + 200 x10 <= 1
 *   row 5: x8 + x9 + x3 = 0      (x3, 5), (x8, 5), (x9, 5): 2
 *   row 6: x10 + x11 + x7 = 0    (x7, 6): 4; x10 has pivot 1 against 200
 *   row 7: x1 + x9 = 2           two entries: the doubleton rule's
 * In Markowitz order, ties by row and column: (x0, 0), then (x3, 5), whose column
 * holds row 1, in the footprint of (x0, 0): batch 2. (x4, 2) is independent:
 * batch 1. (x7, 6) shares rows 3 and 4 with it: batch 2. One plan per row: (x1,
 * 0), (x8, 5) and (x9, 5) are left out. */
static int rule_screen(void)
{
    Fixture f;
    double A[8 * 12] = {0};
    A[0 * 12 + 0] = A[0 * 12 + 1] = A[0 * 12 + 2] = 1;
    A[1 * 12 + 0] = A[1 * 12 + 3] = A[1 * 12 + 8] = 1;
    A[2 * 12 + 4] = A[2 * 12 + 5] = A[2 * 12 + 6] = 1;
    A[3 * 12 + 4] = A[3 * 12 + 7] = 1;
    A[4 * 12 + 4] = 1, A[4 * 12 + 7] = -1, A[4 * 12 + 10] = 200;
    A[5 * 12 + 8] = A[5 * 12 + 9] = A[5 * 12 + 3] = 1;
    A[6 * 12 + 10] = A[6 * 12 + 11] = A[6 * 12 + 7] = 1;
    A[7 * 12 + 1] = A[7 * 12 + 9] = 1;
    const double rl[] = {1, -INFINITY, 0, -INFINITY, -INFINITY, 0, 0, 2};
    const double ru[] = {1, 5, 0, 1, 1, 0, 0, 2};
    double cl[12], cu[12], c[12] = {0};
    for (int32_t j = 0; j < 12; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
    cl[2] = cl[6] = cl[11] = 0, cu[2] = cu[6] = cu[11] = 1;
    cl[5] = -3, cu[5] = 3;
    test_problem(&f.t, 8, 12, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    int32_t cols[T_MAX], rows[T_MAX];
    CHECK(proposed(&f, cols, rows) == 4);
    CHECK(cols[0] == 0 && rows[0] == 0);
    CHECK(cols[1] == 4 && rows[1] == 2);
    CHECK(cols[2] == 3 && rows[2] == 5);
    CHECK(cols[3] == 7 && rows[3] == 6);
    close_fixture(&f);
    return 0;
}

/* Q in the order, and the fill count. Free x0, x3, x6, x7; the others in [0, 1].
 *   row 0: x0 + x1 + x2 = 1            (x0, 0): Markowitz 2
 *   row 1: 2 x3 + x4 + x5 = 1          (x3, 1): 2 + 2 |Q_3| = 4
 *   row 2: x6 + x7 + x8 + x9 = 0       (x6, 2): 9, (x7, 2): 12
 *   row 3: x0 + x3 + x11 <= 3
 *   rows 4 to 6: x6 with x10 or x11    lack x7, x8, x9: +2 each, so +2 in all
 *   rows 7 to 10: x7 + x8 + x9 (+ x10)  share x8, x9, which cancel
 * (x3, 1) shares row 3 with (x0, 0): batch 2. (x6, 2) would grow the problem and
 * is passed over, which leaves row 2 to (x7, 2). */
static int rule_order(void)
{
    Fixture f;
    double A[11 * 12] = {0};
    A[0 * 12 + 0] = A[0 * 12 + 1] = A[0 * 12 + 2] = 1;
    A[1 * 12 + 3] = 2, A[1 * 12 + 4] = A[1 * 12 + 5] = 1;
    A[2 * 12 + 6] = A[2 * 12 + 7] = A[2 * 12 + 8] = A[2 * 12 + 9] = 1;
    A[3 * 12 + 0] = A[3 * 12 + 3] = A[3 * 12 + 11] = 1;
    A[4 * 12 + 6] = A[4 * 12 + 10] = 1;
    A[5 * 12 + 6] = 1, A[5 * 12 + 10] = -1;
    A[6 * 12 + 6] = A[6 * 12 + 11] = 1;
    for (int32_t i = 7; i <= 10; ++i)
        A[i * 12 + 7] = A[i * 12 + 8] = A[i * 12 + 9] = 1;
    A[7 * 12 + 10] = 1;
    double rl[11], ru[11], cl[12], cu[12], c[12] = {0};
    for (int32_t i = 0; i < 11; ++i) rl[i] = -INFINITY, ru[i] = 3;
    rl[0] = ru[0] = rl[1] = ru[1] = 1, rl[2] = ru[2] = 0;
    for (int32_t j = 0; j < 12; ++j) cl[j] = 0, cu[j] = 1;
    cl[0] = cl[3] = cl[6] = cl[7] = -INFINITY;
    cu[0] = cu[3] = cu[6] = cu[7] = INFINITY;
    test_problem(&f.t, 11, 12, A, rl, ru, cl, cu, c);
    double Q[144] = {0};
    Q[3 * 12 + 3] = 1;
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    int32_t cols[T_MAX], rows[T_MAX];
    CHECK(proposed(&f, cols, rows) == 3);
    CHECK(cols[0] == 0 && rows[0] == 0);
    CHECK(cols[1] == 7 && rows[1] == 2);
    CHECK(cols[2] == 3 && rows[2] == 1);
    /* The primitive agrees: (x6, 2) grows the problem by 2. */
    const Snapshot before = snapshot(&f);
    CHECK(pf_eliminate(f.ws, 6, 2, 1) == PF_REJECTED && unchanged(&f, before));
    CHECK(pf_eliminate(f.ws, 6, 2, 2) == PF_OK);
    close_fixture(&f);
    return 0;
}

/* ---- Planted problems --------------------------------------------------- */

static uint64_t next_random(uint64_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return *s;
}

static double uniform(uint64_t *s, double lo, double hi)
{
    return lo + (hi - lo) * (double) (next_random(s) >> 11) * 0x1.0p-53;
}

static double sign(uint64_t *s)
{
    return next_random(s) % 2 ? 1.0 : -1.0;
}

/* The planted problem: n = 9 columns, m = 7 rows. Rows 0 to 2 are equalities, each
 * with a pivot column j_r = 6 + r that no other pivot row holds and that also lies
 * in some of rows 3 to 6, inequalities tight or slack at x*. A pivot column is
 * free, or bounded by the interval its row implies, widened at random on each
 * side (so implied); the others lie in [-5, 5], column 0 at its lower bound. With
 * `quadratic`, Q has a random diagonal and a few couplings, the pivot columns
 * included. */
static void planted_problem(TestProblem *t, uint64_t *seed, bool quadratic,
                            double *xs)
{
    enum
    {
        M = 7,
        N = 9
    };
    double A[M * N] = {0}, rl[M], ru[M], cl[N], cu[N], c[N] = {0};
    for (int32_t k = 0; k < N; ++k)
    {
        xs[k] = uniform(seed, -1.0, 1.0);
        cl[k] = k == 0 ? xs[k] : -5.0;
        cu[k] = 5.0;
    }
    for (int32_t i = 0; i < M; ++i)
    {
        for (int32_t k = 0; k < 6; ++k)
            if (next_random(seed) % 2 || (i < 3 && k == i))
                A[i * N + k] = uniform(seed, 0.5, 2.0) * sign(seed);
        if (i < 3) A[i * N + 6 + i] = uniform(seed, 0.5, 2.0) * sign(seed);
        for (int32_t r = 0; i >= 3 && r < 3; ++r)
            if (next_random(seed) % 2 || i == 3 + r)
                A[i * N + 6 + r] = uniform(seed, 0.5, 2.0) * sign(seed);
    }
    for (int32_t r = 0; r < 3; ++r) /* the interval row r implies for x_j */
    {
        const int32_t j = 6 + r;
        double lo = 0.0, hi = 0.0;
        for (int32_t k = 0; k < 6; ++k)
        {
            const double e = -A[r * N + k] / A[r * N + j];
            lo += e * (e > 0.0 ? cl[k] : cu[k]);
            hi += e * (e > 0.0 ? cu[k] : cl[k]);
        }
        double v = 0.0;
        for (int32_t k = 0; k < 6; ++k) v -= A[r * N + k] / A[r * N + j] * xs[k];
        xs[j] = v; /* row r has zero right-hand side */
        const bool bounded = next_random(seed) % 3 != 0;
        cl[j] = bounded ? lo - uniform(seed, 0.1, 1.0) : -INFINITY;
        cu[j] = bounded ? hi + uniform(seed, 0.1, 1.0) : INFINITY;
    }
    for (int32_t i = 0; i < M; ++i)
    {
        double v = 0.0;
        for (int32_t k = 0; k < N; ++k) v += A[i * N + k] * xs[k];
        if (i < 3)
            rl[i] = ru[i] = v;
        else if (next_random(seed) % 2)
            rl[i] = -INFINITY, ru[i] = v; /* tight */
        else
            rl[i] = v - 1.0, ru[i] = v + 1.0; /* slack */
    }
    test_problem(t, M, N, A, rl, ru, cl, cu, c);
    if (!quadratic) return;
    double Q[N * N] = {0};
    for (int32_t k = 0; k < N; ++k) Q[k * N + k] = uniform(seed, 1.0, 2.0);
    for (int32_t r = 0; r < 3; ++r) /* x_j with one other column */
    {
        const int32_t k = (int32_t) (next_random(seed) % 6), j = 6 + r;
        Q[k * N + j] = Q[j * N + k] = 0.25 * sign(seed);
    }
    test_quadratic(t, Q);
}

/* Residuals of a point on a problem, through prefos_evaluate. */
static PreFOSResiduals audit(const PreFOSProblem *p, const double *x,
                             const double *y, const double *z)
{
    PreFOSResiduals r;
    const PreFOSPointView view = {x, y, z, NULL};
    if (prefos_evaluate(p, PREFOS_PRIMAL_DUAL, &view, &r) != PREFOS_OK)
        r.primal_residual = r.dual_residual = r.complementarity = INFINITY;
    return r;
}

static double worst(const PreFOSResiduals *r)
{
    return fmax(fmax(r->primal_residual, r->dual_residual),
                fmax(r->dual_cone_residual, r->complementarity));
}

/* Eliminates the pivot columns of the planted problem, each through its row. */
static int eliminate_all(Fixture *f)
{
    for (int32_t r = 0; r < 3; ++r)
        CHECK(pf_eliminate(f->ws, 6 + r, r, ANY) == PF_OK && pf_ws_check(f->ws));
    return 0;
}

/* The gradient of the reduced objective at x without its costs: Q x. */
static void reduced_curvature(const PfModel *reduced, const double *x, double *g)
{
    for (int32_t k = 0; k < reduced->n; ++k) g[k] = 0.0;
    for (int32_t i = 0; i < reduced->Q.rows; ++i)
        for (int64_t q = reduced->Q.row_start[i]; q < reduced->Q.row_start[i + 1];
             ++q)
        {
            const int32_t j = reduced->Q.col[q];
            g[i] += reduced->Q.val[q] * x[j];
            if (j != i) g[j] += reduced->Q.val[q] * x[i];
        }
}

/* The reduced problem gets a KKT point: x* without the pivot columns, multipliers
 * of random size on the reduced rows tight at it, a normal on column 0, and the
 * costs that make it stationary. Elimination adds to the costs of the reduced
 * problem a part that does not depend on them (from Q, with the pivot columns of
 * zero cost), found by a first pass with zero costs; the original costs are the
 * planted ones less that part. The recovered point must pass the audit exactly;
 * perturbed by `noise`, no worse than a small multiple of the reduced point's own
 * residuals. */
static int planted_case(uint64_t seed, bool quadratic, double noise, double *ratio)
{
    Fixture f;
    double xs[T_MAX], shift[T_MAX];
    planted_problem(&f.t, &seed, quadratic, xs);
    CHECK(open_fixture(&f) == 0 && eliminate_all(&f) == 0);
    PfModel reduced;
    int32_t *col_of, *row_of;
    CHECK(pf_ws_emit(f.ws, &reduced, &col_of, &row_of) == PF_OK);
    for (int32_t k = 0; k < reduced.n; ++k) shift[k] = reduced.c[k];
    CHECK(reduced.n == 6 && col_of[0] == 0);
    pf_model_free(&reduced);
    free(col_of);
    free(row_of);
    close_fixture(&f);
    double x[T_MAX], y[T_MAX] = {0}, z[T_MAX] = {0}, g[T_MAX];
    for (int32_t k = 0; k < 6; ++k) x[k] = xs[k];
    CHECK(open_fixture(&f) == 0 && eliminate_all(&f) == 0);
    CHECK(pf_ws_emit(f.ws, &reduced, &col_of, &row_of) == PF_OK);
    for (int32_t r = 0; r < reduced.m; ++r)
    {
        double v = 0.0;
        for (int64_t q = reduced.A.row_start[r]; q < reduced.A.row_start[r + 1]; ++q)
            v += reduced.A.val[q] * x[reduced.A.col[q]];
        const double hi = reduced.row_hi[r];
        if (isfinite(hi) && fabs(v - hi) <= 1e-12 * (1.0 + fabs(hi)))
            y[r] = uniform(&seed, 0.5, 1.5);
    }
    z[0] = -uniform(&seed, 0.5, 1.5);
    reduced_curvature(&reduced, x, g);
    for (int32_t k = 0; k < reduced.n; ++k) reduced.c[k] = -z[k] - g[k];
    for (int32_t r = 0; r < reduced.m; ++r)
        for (int64_t q = reduced.A.row_start[r]; q < reduced.A.row_start[r + 1]; ++q)
            reduced.c[reduced.A.col[q]] -= reduced.A.val[q] * y[r];
    close_fixture(&f);
    for (int32_t k = 0; k < reduced.n; ++k)
        f.t.c[col_of[k]] = reduced.c[k] - shift[k];
    CHECK(open_fixture(&f) == 0 && eliminate_all(&f) == 0);
    for (int32_t k = 0; noise > 0.0 && k < reduced.n; ++k)
        x[k] += noise * uniform(&seed, -1.0, 1.0);
    for (int32_t r = 0; noise > 0.0 && r < reduced.m; ++r)
        y[r] += noise * uniform(&seed, -1.0, 1.0);
    double zd[T_MAX];
    pf_derive_z(&reduced, PREFOS_PRIMAL_DUAL, x, y, NULL, zd);
    PreFOSProblem view;
    PreFOSCone cones[1];
    pf_model_view(&reduced, &view, cones);
    const PreFOSResiduals before = audit(&view, x, y, zd);
    double xo[T_MAX] = {0}, yo[T_MAX] = {0}, zo[T_MAX] = {0};
    for (int32_t k = 0; k < reduced.n; ++k) xo[col_of[k]] = x[k];
    for (int32_t r = 0; r < reduced.m; ++r) yo[row_of[r]] = y[r];
    PfRecoverState state = {PREFOS_PRIMAL_DUAL, 1e-9, xo, yo, zo, NULL};
    CHECK(pf_replay(&f.tape, &state, false) == PF_OK);
    pf_derive_z(&f.model, PREFOS_PRIMAL_DUAL, xo, yo, NULL, zo);
    const PreFOSResiduals after = audit(&f.t.p, xo, yo, zo);
    *ratio = noise > 0.0 ? worst(&after) / fmax(worst(&before), 1e-300) : 0.0;
    if (getenv("PF_TEST_VERBOSE"))
        printf("  seed %llu %s noise %g: before %.3g after %.3g\n",
               (unsigned long long) seed, quadratic ? "QP" : "LP", noise,
               worst(&before), worst(&after));
    if (noise > 0.0)
        CHECK(worst(&after) <= 8.0 * worst(&before) + 1e-15);
    else
        CHECK(worst(&before) < 1e-12 && worst(&after) < 1e-11);
    pf_model_free(&reduced);
    free(col_of);
    free(row_of);
    close_fixture(&f);
    return 0;
}

static int planted(void)
{
    double ratio, largest = 0.0;
    for (uint64_t seed = 1; seed <= 200; ++seed)
        for (int quadratic = 0; quadratic < 2; ++quadratic)
        {
            const uint64_t s = seed * 0x9E3779B97F4A7C15ull;
            CHECK(planted_case(s, quadratic, 0.0, &ratio) == 0);
            CHECK(planted_case(s, quadratic, 1e-7, &ratio) == 0);
            largest = fmax(largest, ratio);
        }
    printf("  planted: perturbed residuals grow at most %.2fx\n", largest);
    return 0;
}

/* ---- Through the public interface --------------------------------------- */

/* The rows of x0, free, are two equalities and an inequality; every column is in
 * two rows or more, so no FAST rule starts. Elimination of x0 through row 0 makes
 * row 1 a doubleton, and the other rules finish:
 *   min x1 + x2 + x3  s.t.  x0 + x1 + x2 = 2,  x0 + x2 - x3 = 1,
 *                           x0 + x1 + x3 <= 4,  x1, x2, x3 in [0, 3]. */
static int through_api(void)
{
    const double A[] = {1, 1, 1, 0, 1, 0, 1, -1, 1, 1, 0, 1};
    const double rl[] = {2, 1, -INFINITY}, ru[] = {2, 1, 4};
    const double cl[] = {-INFINITY, 0, 0, 0}, cu[] = {INFINITY, 3, 3, 3};
    const double c[] = {0, 1, 1, 1};
    TestProblem t;
    test_problem(&t, 3, 4, A, rl, ru, cl, cu, c);
    for (int preset = 0; preset < 2; ++preset)
    {
        PreFOSOptions *o = prefos_options_create(preset ? PREFOS_PRESET_FIRST_ORDER
                                                        : PREFOS_PRESET_IPM);
        PreFOSPresolver *p = NULL;
        CHECK(o && prefos_create(&t.p, o, &p) == PREFOS_OK);
        CHECK(prefos_presolve(p) == PREFOS_OK);
        double steps = 0.0;
        CHECK(prefos_stat(p, "elimination.steps", &steps) == PREFOS_OK &&
              steps >= 1);
        const PreFOSProblem *r = prefos_reduced(p);
        CHECK(r && r->A.rows == 0);
        double xr[T_MAX], zr[T_MAX];
        for (int32_t k = 0; k < r->n; ++k)
        {
            xr[k] = r->c[k] >= 0.0 ? r->col_lower[k] : r->col_upper[k];
            zr[k] = -r->c[k];
        }
        double x[T_MAX], y[T_MAX], z[T_MAX];
        const PreFOSRequest request = {PREFOS_PRIMAL_DUAL, false, 1e-9};
        const PreFOSPointView view = {xr, NULL, zr, NULL};
        PreFOSPoint out = {x, y, z, NULL};
        CHECK(prefos_recover(p, &request, &view, &out) == PREFOS_OK);
        const PreFOSResiduals res = audit(&t.p, x, y, z);
        CHECK(worst(&res) < 1e-12);
        CHECK(test_kkt(&t.p, x, y, z) < 1e-12);
        prefos_free(p);
        prefos_options_free(o);
    }
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(implied_bounds, failures);
    RUN(refusals, failures);
    RUN(tiny_entries, failures);
    RUN(fill_in_a, failures);
    RUN(fill_in_q, failures);
    RUN(stale_plans, failures);
    RUN(rule_screen, failures);
    RUN(rule_order, failures);
    RUN(planted, failures);
    RUN(through_api, failures);
    return failures != 0;
}
