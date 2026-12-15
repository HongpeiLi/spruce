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
 *   [0, 1.5], t = 3      x0 <= 1.5 is implied by neither row: row 0 stays as the
 *                        bound row -x1 - x2 >= -1.5, without the implied x0 >= 0
 *   [0.5, 2], t = 3      nor is x0 >= 0.5: -x1 - x2 <= -0.5
 *   free, t = 3          nothing to imply
 *   [0, 1.5], t = 1.5    row 1 implies x0 <= 1.5, row 0 x0 >= 0
 * Row 1 gains x1 and x2 and loses x0 (+1), which the row going (-3) or x0 leaving
 * row 0 (-1) pays for. */
static int bound_rows(void)
{
    const double A[] = {1, -1, -1, 0, 1, 0, 0, 1};
    const double c[] = {0, 0, 0, 0};
    const double lows[] = {0, 0, 0.5, -INFINITY, 0};
    const double highs[] = {2, 1.5, 2, INFINITY, 1.5};
    const double sides[] = {3, 3, 3, 3, 1.5};
    const double kept_lo[] = {0, -1.5, -INFINITY, 0, 0};
    const double kept_hi[] = {0, INFINITY, -0.5, 0, 0};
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
        CHECK(pf_eliminate(f.ws, 0, 0, 0) == PF_OK && pf_ws_check(f.ws));
        CHECK(!pf_ws_col_live(f.ws, 0) && pf_ws_row_live(f.ws, 0) == !implied);
        CHECK(pf_ws_row_len(f.ws, 1) == 3 && pf_ws_coef(f.ws, 1, 1) == 1.0 &&
              pf_ws_coef(f.ws, 1, 2) == 1.0 && f.ws->row_hi[1] == sides[k]);
        CHECK(f.ws->A.nnz == before.nnz - (implied ? 2 : 0));
        CHECK(implied ||
              (f.ws->row_lo[0] == kept_lo[k] && f.ws->row_hi[0] == kept_hi[k] &&
               pf_ws_row_len(f.ws, 0) == 2));
        close_fixture(&f);
    }
    return 0;
}

/* The bounds that the rows imply, side by side:
 *   row 0: x0 - x1 = 0        x0 in [0, 4], x1 in [1, 3]: x0 in [1, 3], both
 *   row 1: x2 + x3 <= 2       x2 in [0, 2], x3 in [0, 1]: x2 <= 2 by row 1, x2 >= 0
 *   row 2: x2 - x3 >= 0       by row 2; x3 neither
 *   row 3: x4 + x5 <= 1       x4, x5 in [0, 1]: x4 <= 1 and x5 <= 1, not >= 0
 *   row 4: -2 x6 + x7 >= -10  x6 <= 5, x7 in [-1, 0]: x6 <= 5, and no lower bound
 * The others' bounds are not implied. pf_implied_free, which reads the upper side
 * only once the lower one is implied, says what both sides say. Once x3 lies in
 * [-1, 1], rows 1 and 2 imply neither bound of x2. */
static int implied_sides(void)
{
    Fixture f;
    double A[5 * 8] = {0};
    A[0 * 8 + 0] = 1, A[0 * 8 + 1] = -1;
    A[1 * 8 + 2] = A[1 * 8 + 3] = 1;
    A[2 * 8 + 2] = 1, A[2 * 8 + 3] = -1;
    A[3 * 8 + 4] = A[3 * 8 + 5] = 1;
    A[4 * 8 + 6] = -2, A[4 * 8 + 7] = 1;
    const double rl[] = {0, -INFINITY, 0, -INFINITY, -10};
    const double ru[] = {0, 2, INFINITY, 1, INFINITY};
    const double cl[] = {0, 1, 0, 0, 0, 0, -INFINITY, -1};
    const double cu[] = {4, 3, 2, 1, 1, 1, 5, 0};
    double c[8] = {0};
    test_problem(&f.t, 5, 8, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const bool lowers[] = {true, false, true, false, false, false, true, false};
    const bool uppers[] = {true, false, true, false, true, true, true, false};
    for (int32_t j = 0; j < 8; ++j)
    {
        bool lower, upper;
        pf_implied_sides(f.ws, j, &lower, &upper);
        CHECK(lower == lowers[j] && upper == uppers[j]);
        CHECK(pf_implied_free(f.ws, j) == (lower && upper));
    }
    pf_ws_set_bounds(f.ws, 3, -1, 1);
    bool lower, upper;
    pf_implied_sides(f.ws, 2, &lower, &upper);
    CHECK(!lower && !upper && !pf_implied_free(f.ws, 2));
    close_fixture(&f);
    return 0;
}

/* The kept row in the count. x0 in [0, 1.5], rows 1 and 2 imply nothing of it:
 *   row 0: x0 - x1 - x2 = 0,  row 1: x0 + x3 <= 3,  row 2: x0 - x3 >= -3.
 * Rows 1 and 2 each gain x1, x2 and lose x0, +2, against x0's entry in row 0,
 * which stays: refused at limit 0, accepted at 1. With x0 in [0, 2] the row goes
 * and pays for it. */
static int bound_row_fill(void)
{
    const double A[] = {1, -1, -1, 0, 1, 0, 0, 1, 1, 0, 0, -1};
    const double rl[] = {0, -INFINITY, -3}, ru[] = {0, 3, INFINITY};
    const double c[] = {0, 0, 0, 0};
    for (int k = 0; k < 2; ++k)
    {
        Fixture f;
        const double cl[] = {0, 0, 0, 0}, cu[] = {k ? 2.0 : 1.5, 1, 1, 1};
        test_problem(&f.t, 3, 4, A, rl, ru, cl, cu, c);
        CHECK(open_fixture(&f) == 0);
        const Snapshot before = snapshot(&f);
        if (k == 0)
        {
            CHECK(pf_eliminate(f.ws, 0, 0, 0) == PF_REJECTED &&
                  unchanged(&f, before));
            CHECK(pf_eliminate(f.ws, 0, 0, 1) == PF_OK && pf_ws_row_live(f.ws, 0));
        }
        else
            CHECK(pf_eliminate(f.ws, 0, 0, 0) == PF_OK && !pf_ws_row_live(f.ws, 0));
        CHECK(pf_ws_check(f.ws));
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
 *   row 2: x2 + x5 + x6 = 0
 *   row 3: x1 - x3 + x4 + x7 = 0    x7 free
 * The other columns lie in [0, 1]. The plans: (x0, row 0); (x0, row 1), whose
 * column is gone after the first; (x2, row 0), whose row is gone; (x3, row 1),
 * whose row is no longer an equality once x2, not implied free, is eliminated
 * through it and leaves it a bound row; (x1, row 3), which still holds. */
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
    PfPlans plans = {0};
    pf_plan_eliminate(&plans, 0, 0, ANY);
    pf_plan_eliminate(&plans, 0, 1, ANY);
    pf_plan_eliminate(&plans, 2, 0, ANY);
    pf_plan_eliminate(&plans, 3, 1, ANY);
    pf_plan_eliminate(&plans, 1, 3, ANY);
    CHECK(!plans.failed && plans.n_plans == 5);
    CHECK(pf_step_apply(f.ws, &plans, 0) == PF_OK && pf_ws_check(f.ws));
    Snapshot before = snapshot(&f);
    CHECK(pf_step_apply(f.ws, &plans, 1) == PF_REJECTED); /* x0 is gone */
    CHECK(pf_step_apply(f.ws, &plans, 2) == PF_REJECTED); /* row 0 is gone */
    CHECK(unchanged(&f, before));
    /* Row 1 is now -x1 - x2 + x3 + x4 = 0; x2 is not implied free (x1 is free). */
    CHECK(!pf_implied_free(f.ws, 2));
    CHECK(pf_eliminate(f.ws, 2, 1, ANY) == PF_OK && pf_ws_check(f.ws));
    CHECK(pf_ws_row_live(f.ws, 1) && !(f.ws->row_tag[1] & PF_ROW_EQ));
    before = snapshot(&f);
    CHECK(pf_step_apply(f.ws, &plans, 3) == PF_REJECTED && unchanged(&f, before));
    CHECK(pf_step_apply(f.ws, &plans, 4) == PF_OK && pf_ws_check(f.ws));
    pf_plans_free(&plans);
    close_fixture(&f);
    return 0;
}

/* ---- The rule ----------------------------------------------------------- */

extern const PfRule pf_rule_elimination;

/* The pairs the rule proposes in one run, in order, as (column, row), with the memo
 * given (one byte per column), the state given (or none kept), the rows given as
 * altered, and every line a candidate or, with `none`, none. */
static int64_t run_rule_with(const Fixture *f, uint8_t *memo, PfRuleState **state,
                             const int32_t *altered, int64_t n_altered, bool none,
                             int32_t *cols, int32_t *rows)
{
    PfOptions options;
    pf_options_preset(&options, PREFOS_PRESET_IPM);
    int32_t all_rows[T_MAX], all_cols[T_MAX];
    for (int32_t i = 0; i < f->ws->m; ++i) all_rows[i] = i;
    for (int32_t j = 0; j < f->ws->n; ++j) all_cols[j] = j;
    PfPlans plans = {0};
    uint8_t *held = memo;
    const PfContext ctx = {f->ws,
                           &options,
                           all_rows,
                           all_cols,
                           none ? 0 : f->ws->m,
                           none ? 0 : f->ws->n,
                           &plans,
                           altered,
                           NULL,
                           n_altered,
                           0,
                           &held,
                           state};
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

static int64_t run_rule(const Fixture *f, uint8_t *memo, const int32_t *altered,
                        int64_t n_altered, int32_t *cols, int32_t *rows)
{
    return run_rule_with(f, memo, NULL, altered, n_altered, false, cols, rows);
}

static int64_t proposed(const Fixture *f, int32_t *cols, int32_t *rows)
{
    uint8_t memo[T_MAX] = {0};
    return run_rule(f, memo, NULL, 0, cols, rows);
}

/* The screen and the batches. Free columns unless said.
 *   row 0: x0 + x1 + x2 = 1      (x0, 0), Markowitz (3-1)(2-1) = 2; (x2, 0)
 *   row 1: x0 + x3 + x4 <= 5     the other row of x0 and of x3
 *   row 2: x3 + x5 + x6 = 0      (x3, 2), (x5, 2), (x6, 2): 2
 *   row 3: x5 + x6 <= 2
 *   row 4: x7 + x2 + x8 = 0      (x2, 4), (x7, 4), (x8, 4): 2
 *   row 5: x7 - x8 <= 1
 *   row 6: x9 + x10 + x11 = 0    (x9, 6): 2, x9 in [0, 1] not implied free, so
 *                                its row would stay: it waits for a run without
 *                                free pivots; x10 has pivot 1 against 200 in its
 *                                column
 *   row 7: x9 + 200 x10 <= 1
 * In order: (x0, 0); (x2, 4), whose rows and columns meet those of (x0, 0): batch
 * 2; (x3, 2), whose row 1 is (x0, 0)'s: batch 2; rows 2 and 4 are then taken. A run
 * that screens nothing then proposes no free pivot and takes the waiting (x9, 6),
 * row 7 gaining x11 and losing x9. Without a state kept, it is not remembered. */
static int rule_screen(void)
{
    Fixture f;
    double A[8 * 12] = {0};
    A[0 * 12 + 0] = A[0 * 12 + 1] = A[0 * 12 + 2] = 1;
    A[1 * 12 + 0] = A[1 * 12 + 3] = A[1 * 12 + 4] = 1;
    A[2 * 12 + 3] = A[2 * 12 + 5] = A[2 * 12 + 6] = 1;
    A[3 * 12 + 5] = A[3 * 12 + 6] = 1;
    A[4 * 12 + 7] = A[4 * 12 + 2] = A[4 * 12 + 8] = 1;
    A[5 * 12 + 7] = 1, A[5 * 12 + 8] = -1;
    A[6 * 12 + 9] = A[6 * 12 + 10] = A[6 * 12 + 11] = 1;
    A[7 * 12 + 9] = 1, A[7 * 12 + 10] = 200;
    const double rl[] = {1, -INFINITY, 0, -INFINITY, 0, -INFINITY, 0, -INFINITY};
    const double ru[] = {1, 5, 0, 2, 0, 1, 0, 1};
    double cl[12], cu[12], c[12] = {0};
    for (int32_t j = 0; j < 12; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
    cl[9] = 0, cu[9] = 1;
    test_problem(&f.t, 8, 12, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    int32_t cols[T_MAX], rows[T_MAX];
    CHECK(proposed(&f, cols, rows) == 3);
    CHECK(cols[0] == 0 && rows[0] == 0);
    CHECK(cols[1] == 2 && rows[1] == 4);
    CHECK(cols[2] == 3 && rows[2] == 2);
    uint8_t memo[T_MAX] = {0};
    PfRuleState *state = NULL;
    CHECK(run_rule_with(&f, memo, &state, NULL, 0, false, cols, rows) == 3);
    CHECK(state != NULL);
    CHECK(run_rule_with(&f, memo, &state, NULL, 0, true, cols, rows) == 1);
    CHECK(cols[0] == 9 && rows[0] == 6);
    CHECK(run_rule_with(&f, memo, &state, NULL, 0, true, cols, rows) == 0);
    CHECK(run_rule_with(&f, memo, NULL, NULL, 0, true, cols, rows) == 0);
    state->release(state);
    close_fixture(&f);
    return 0;
}

/* The pairs of one run with the memo and state given, every column a candidate as
 * on a first run (`first`) or not, or none (`none`). */
static int64_t run_first(const Fixture *f, uint8_t **memo, PfRuleState **state,
                         bool first, bool none, int32_t *cols, int32_t *rows)
{
    PfOptions options;
    pf_options_preset(&options, PREFOS_PRESET_IPM);
    int32_t all_rows[T_MAX], all_cols[T_MAX];
    for (int32_t i = 0; i < f->ws->m; ++i) all_rows[i] = i;
    for (int32_t j = 0; j < f->ws->n; ++j) all_cols[j] = j;
    PfPlans plans = {0};
    const PfContext ctx = {.ws = f->ws,
                           .options = &options,
                           .rows = all_rows,
                           .cols = all_cols,
                           .n_rows = none ? 0 : f->ws->m,
                           .n_cols = none ? 0 : f->ws->n,
                           .plans = &plans,
                           .memo = memo,
                           .state = state,
                           .first = first};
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

/* rule_screen's problem. A first run, handed the columns in increasing order,
 * screens them as handed and finds the pairs a run handed every line finds. A run
 * with no column to screen and no state makes neither its state nor its memo. */
static int rule_first_run(void)
{
    Fixture f;
    double A[8 * 12] = {0};
    A[0 * 12 + 0] = A[0 * 12 + 1] = A[0 * 12 + 2] = 1;
    A[1 * 12 + 0] = A[1 * 12 + 3] = A[1 * 12 + 4] = 1;
    A[2 * 12 + 3] = A[2 * 12 + 5] = A[2 * 12 + 6] = 1;
    A[3 * 12 + 5] = A[3 * 12 + 6] = 1;
    A[4 * 12 + 7] = A[4 * 12 + 2] = A[4 * 12 + 8] = 1;
    A[5 * 12 + 7] = 1, A[5 * 12 + 8] = -1;
    A[6 * 12 + 9] = A[6 * 12 + 10] = A[6 * 12 + 11] = 1;
    A[7 * 12 + 9] = 1, A[7 * 12 + 10] = 200;
    const double rl[] = {1, -INFINITY, 0, -INFINITY, 0, -INFINITY, 0, -INFINITY};
    const double ru[] = {1, 5, 0, 2, 0, 1, 0, 1};
    double cl[12], cu[12], c[12] = {0};
    for (int32_t j = 0; j < 12; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
    cl[9] = 0, cu[9] = 1;
    test_problem(&f.t, 8, 12, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    int32_t cols[T_MAX], rows[T_MAX], first_cols[T_MAX], first_rows[T_MAX];
    uint8_t *memo = NULL;
    PfRuleState *state = NULL;
    CHECK(run_first(&f, &memo, &state, false, true, cols, rows) == 0);
    CHECK(memo == NULL && state == NULL);
    CHECK(run_first(&f, &memo, &state, true, false, first_cols, first_rows) == 3);
    CHECK(memo != NULL && state != NULL);
    uint8_t *other = NULL;
    CHECK(run_first(&f, &other, NULL, false, false, cols, rows) == 3);
    for (int t = 0; t < 3; ++t)
        CHECK(cols[t] == first_cols[t] && rows[t] == first_rows[t]);
    CHECK(run_first(&f, &memo, &state, false, true, cols, rows) == 1);
    CHECK(cols[0] == 9 && rows[0] == 6);
    state->release(state);
    free(memo);
    free(other);
    close_fixture(&f);
    return 0;
}

/* Q in the order: the rows are alike, x0 is in Q and x3 is not, so (x3, 2) comes
 * first, Markowitz 2 against 2 + 2 |Q_0| = 4.
 *   row 0: x0 + x1 + x2 = 1,  row 1: x0 + x5 <= 3,
 *   row 2: 2 x3 + x4 + x6 = 1,  row 3: x3 + x7 <= 3. */
static int rule_order(void)
{
    Fixture f;
    double A[4 * 8] = {0};
    A[0 * 8 + 0] = A[0 * 8 + 1] = A[0 * 8 + 2] = 1;
    A[1 * 8 + 0] = A[1 * 8 + 5] = 1;
    A[2 * 8 + 3] = 2, A[2 * 8 + 4] = A[2 * 8 + 6] = 1;
    A[3 * 8 + 3] = A[3 * 8 + 7] = 1;
    const double rl[] = {1, -INFINITY, 1, -INFINITY}, ru[] = {1, 3, 1, 3};
    double cl[8], cu[8], c[8] = {0};
    for (int32_t j = 0; j < 8; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
    test_problem(&f.t, 4, 8, A, rl, ru, cl, cu, c);
    double Q[64] = {0};
    Q[0] = 1;
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    int32_t cols[T_MAX], rows[T_MAX];
    CHECK(proposed(&f, cols, rows) == 2);
    CHECK(cols[0] == 3 && rows[0] == 2);
    CHECK(cols[1] == 0 && rows[1] == 0);
    close_fixture(&f);
    return 0;
}

/* The memo. x0 and x1 are free, x5 in [0, 1] is not implied free, the others lie
 * in [0, 1]:
 *   row 0: x0 + x1 + x2 + x3 = 0      (x0, 0) and (x1, 0): Markowitz 9
 *   rows 1 to 3: x0 + x4 <= 3         each gains x1, x2, x3, loses x0: +6 > 4
 *   rows 4 to 6: x1 + x2 + x3 <= 3    x2, x3 cancel: (x1, 0) does
 *   row 7: x5 + x6 + x7 + x9 = 0      (x5, 7): Markowitz 3, its row kept
 *   row 8: x5 + x8 <= 3               gains x6, x7, x9, loses x5: +2 > 1, < 4
 * (x0, 0) grows the problem even with its row removed: x0 is remembered REFUSED;
 * (x1, 0) is taken, and the bound rows wait. A second run, with x1 called REFUSED
 * though it would do, skips x0 and x1 and finds no free pivot: then (x5, 7) grows
 * the problem with its row kept, not removed, so x5 is remembered BOUNDED, and
 * (x2, 0) is taken, which keeps its row. Once a row of x1 is altered, x1 comes
 * first again. Once x5 is free, it is counted again and goes. */
static int rule_memo(void)
{
    Fixture f;
    double A[9 * 10] = {0};
    A[0 * 10 + 0] = A[0 * 10 + 1] = A[0 * 10 + 2] = A[0 * 10 + 3] = 1;
    for (int32_t i = 1; i <= 3; ++i) A[i * 10 + 0] = A[i * 10 + 4] = 1;
    for (int32_t i = 4; i <= 6; ++i)
        A[i * 10 + 1] = A[i * 10 + 2] = A[i * 10 + 3] = 1;
    A[7 * 10 + 5] = A[7 * 10 + 6] = A[7 * 10 + 7] = A[7 * 10 + 9] = 1;
    A[8 * 10 + 5] = A[8 * 10 + 8] = 1;
    double rl[9], ru[9], cl[10], cu[10], c[10] = {0};
    for (int32_t i = 0; i < 9; ++i) rl[i] = -INFINITY, ru[i] = 3;
    rl[0] = ru[0] = rl[7] = ru[7] = 0;
    for (int32_t j = 0; j < 10; ++j) cl[j] = 0, cu[j] = 1;
    cl[0] = cl[1] = -INFINITY, cu[0] = cu[1] = INFINITY;
    test_problem(&f.t, 9, 10, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_implied_free(f.ws, 0) && !pf_implied_free(f.ws, 5));
    uint8_t memo[T_MAX] = {0};
    int32_t cols[T_MAX], rows[T_MAX];
    CHECK(run_rule(&f, memo, NULL, 0, cols, rows) == 1 && cols[0] == 1);
    CHECK(memo[0] == 1 && memo[1] == 0 && memo[5] == 0); /* REFUSED */
    memo[1] = 1;
    CHECK(run_rule(&f, memo, NULL, 0, cols, rows) == 1 && cols[0] == 2);
    CHECK(memo[5] == 2); /* BOUNDED */
    const int32_t altered[] = {4};
    CHECK(run_rule(&f, memo, altered, 1, cols, rows) == 1 && cols[0] == 1);
    CHECK(memo[0] == 1 && memo[1] == 0 && memo[5] == 2);
    pf_ws_set_bounds(f.ws, 5, -INFINITY, INFINITY);
    CHECK(run_rule(&f, memo, NULL, 0, cols, rows) == 2 && cols[0] == 5 &&
          rows[0] == 7 && cols[1] == 1);
    close_fixture(&f);
    return 0;
}

/* Loose pivots follow. x0 is free and in Q; its rows:
 *   row 0: x0 + x1 + x2 + x3 = 0          (x0, 0): Markowitz 3 * 6 + 3 = 21
 *   row 1: x0 + 9 x4 + x5 = 1             (x0, 1): 2 * 6 + 2 = 14, but its pivot is
 * a row 2: x0 + 9 x6 + x7 = 1               ninth of its row's largest entry: spread
 *   rows 3 to 6: x0 + x1 + x2 + x3 <= 5      10, admitted at hessian_growth >= 100
 * (x0, 1) and (x0, 2) add x4, x5 (x6, x7) to the six other rows: +5 > 3, refused.
 * (x0, 0) cancels rows 3 to 6 and adds x1, x2, x3 to rows 1 and 2: -1, taken.
 * x1, x2, x3 lie in [0, 1], not implied free: their pairs wait. With
 * hessian_growth 400 the loose pairs come after (x0, 0), which goes; ranked with it
 * by count, they took both of x0's places and x0 stayed. The same with row 0 last,
 * the loose rows found before it. */
static int rule_loose(void)
{
    for (int last = 0; last < 2; ++last)
    {
        const int32_t tight = last ? 2 : 0, one = last ? 0 : 1, two = last ? 1 : 2;
        Fixture f;
        double A[7 * 8] = {0};
        for (int32_t k = 0; k < 4; ++k) A[tight * 8 + k] = 1;
        A[one * 8 + 0] = 1, A[one * 8 + 4] = 9, A[one * 8 + 5] = 1;
        A[two * 8 + 0] = 1, A[two * 8 + 6] = 9, A[two * 8 + 7] = 1;
        for (int32_t i = 3; i < 7; ++i)
            for (int32_t k = 0; k < 4; ++k) A[i * 8 + k] = 1;
        double rl[7], ru[7], cl[8], cu[8], c[8] = {0};
        for (int32_t i = 0; i < 7; ++i) rl[i] = -INFINITY, ru[i] = 5;
        rl[tight] = ru[tight] = 0;
        rl[one] = ru[one] = rl[two] = ru[two] = 1;
        for (int32_t j = 0; j < 8; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
        for (int32_t j = 1; j <= 3; ++j)
            cl[j] = 0, cu[j] = 1; /* their bound rows wait */
        test_problem(&f.t, 7, 8, A, rl, ru, cl, cu, c);
        double Q[64] = {0};
        Q[0] = 1;
        test_quadratic(&f.t, Q);
        CHECK(open_fixture(&f) == 0);
        int32_t cols[T_MAX], rows[T_MAX];
        f.ws->nm.hessian_growth = 64.0; /* the loose pivots are not admitted */
        CHECK(proposed(&f, cols, rows) == 1 && cols[0] == 0 && rows[0] == tight);
        f.ws->nm.hessian_growth = 400.0;
        CHECK(proposed(&f, cols, rows) == 1 && cols[0] == 0 && rows[0] == tight);
        close_fixture(&f);
    }
    return 0;
}

/* A loose pivot after a refused one. x0 is free and in Q, x1 to x5 lie in [0, 1]
 * and their pairs wait:
 *   row 0: x0 + x1 + x2 + x3 = 0      (x0, 0): rows 1 to 5 gain x1, x2, x3, +10,
 *                                     row 0 goes, -4, Q_0 becomes 3 by 3, +5
 *   row 1: x0 + 9 x4 + x5 = 1         (x0, 1), loose: row 0 gains x4, x5, +1, rows
 *   rows 2 to 5: x0 + x4 + x5 <= 5    2 to 5 lose x0 and x5, -8, row 1 goes, -3, Q_0
 *                                     becomes Q over x4, x5, +2
 * (x0, 0), first, is refused, and the loose (x0, 1) follows it in the same run. The
 * same with row 1 first, found before row 0. Without loose pivots, none of x0. */
static int rule_loose_follows(void)
{
    for (int first = 0; first < 2; ++first)
    {
        const int32_t tight = first ? 1 : 0, loose = first ? 0 : 1;
        Fixture f;
        double A[6 * 6] = {0};
        for (int32_t k = 0; k < 4; ++k) A[tight * 6 + k] = 1;
        A[loose * 6 + 0] = 1, A[loose * 6 + 4] = 9, A[loose * 6 + 5] = 1;
        for (int32_t i = 2; i < 6; ++i)
            A[i * 6 + 0] = A[i * 6 + 4] = A[i * 6 + 5] = 1;
        double rl[6], ru[6], cl[6], cu[6], c[6] = {0};
        for (int32_t i = 0; i < 6; ++i) rl[i] = -INFINITY, ru[i] = 5;
        rl[tight] = ru[tight] = 0;
        rl[loose] = ru[loose] = 1;
        for (int32_t j = 0; j < 6; ++j) cl[j] = 0, cu[j] = 1;
        cl[0] = -INFINITY, cu[0] = INFINITY;
        test_problem(&f.t, 6, 6, A, rl, ru, cl, cu, c);
        double Q[36] = {0};
        Q[0] = 1;
        test_quadratic(&f.t, Q);
        CHECK(open_fixture(&f) == 0);
        int32_t cols[T_MAX], rows[T_MAX];
        f.ws->nm.hessian_growth = 400.0;
        CHECK(proposed(&f, cols, rows) == 1 && cols[0] == 0 && rows[0] == loose);
        f.ws->nm.hessian_growth = 64.0;
        const int64_t count = proposed(&f, cols, rows);
        for (int64_t k = 0; k < count; ++k) CHECK(cols[k] != 0);
        close_fixture(&f);
    }
    return 0;
}

/* Ties within a column. x0 is free, x1 to x8 lie in [0, 1] and their pairs wait:
 *   row 0: x0 + x1 + x2 + x3 = 0      (x0, 0): Markowitz 3 * 4 = 12
 *   row 1: x0 + x4 + x5 + x6 = 0      (x0, 1): 12, tied with (x0, 0)
 *   row 2: x0 + x7 + x8 = 0           (x0, 2): 2 * 4 = 8, first
 *   rows 3, 4: x0 + x1 + ... + x6 <= 5
 * (x0, 2) adds x7, x8 to the four other rows, +4, and row 2 goes, -3: refused.
 * (x0, 0) and (x0, 1) cancel three columns of rows 3 and 4 and go: either does.
 * x0 keeps two pairs: (x0, 2), and of the tied ones the one that the tie with the
 * row of (x0, 2) left in place, (x0, 1) (keep_best), which follows the refusal. */
static int rule_ties(void)
{
    Fixture f;
    double A[5 * 9] = {0};
    A[0 * 9 + 0] = A[0 * 9 + 1] = A[0 * 9 + 2] = A[0 * 9 + 3] = 1;
    A[1 * 9 + 0] = A[1 * 9 + 4] = A[1 * 9 + 5] = A[1 * 9 + 6] = 1;
    A[2 * 9 + 0] = A[2 * 9 + 7] = A[2 * 9 + 8] = 1;
    for (int32_t i = 3; i < 5; ++i)
        for (int32_t k = 0; k < 7; ++k) A[i * 9 + k] = 1;
    const double rl[] = {0, 0, 0, -INFINITY, -INFINITY}, ru[] = {0, 0, 0, 5, 5};
    double cl[9], cu[9], c[9] = {0};
    for (int32_t j = 0; j < 9; ++j) cl[j] = 0, cu[j] = 1;
    cl[0] = -INFINITY, cu[0] = INFINITY;
    test_problem(&f.t, 5, 9, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    int32_t cols[T_MAX], rows[T_MAX];
    CHECK(proposed(&f, cols, rows) == 1 && cols[0] == 0 && rows[0] == 1);
    close_fixture(&f);
    return 0;
}

/* ---- Elimination with fill (interior point) ----------------------------- */

extern const PfRule pf_rule_elimination_with_fill;

/* The memo's bits: refused by elimination (row removed), and with the allowance. */
enum
{
    REFUSED = 1,
    REFUSED_WITH_FILL = 4
};

/* The plans of one run of `rule` (elimination or the rule with fill), under the
 * interior-point preset with `rate` (elimination_fill) and `budget`
 * (elimination_fill_budget), with the memo and state given (or none kept), every
 * line a candidate or, with `none`, none: their columns, rows and fill limits; the
 * plans stay in *plans. */
static int64_t run_shared(const PfRule *rule, const Fixture *f, double rate,
                          double budget, uint8_t *memo, PfRuleState **state,
                          bool none, PfPlans *plans, int32_t *cols, int32_t *rows,
                          int32_t *limits)
{
    PfOptions options;
    pf_options_preset(&options, PREFOS_PRESET_IPM);
    options.elimination_fill = rate;
    options.elimination_fill_budget = budget;
    int32_t all_rows[T_MAX], all_cols[T_MAX];
    for (int32_t i = 0; i < f->ws->m; ++i) all_rows[i] = i;
    for (int32_t j = 0; j < f->ws->n; ++j) all_cols[j] = j;
    *plans = (PfPlans){0};
    uint8_t *held = memo;
    const PfContext ctx = {.ws = f->ws,
                           .options = &options,
                           .rows = all_rows,
                           .cols = all_cols,
                           .n_rows = none ? 0 : f->ws->m,
                           .n_cols = none ? 0 : f->ws->n,
                           .plans = plans,
                           .memo = &held,
                           .state = state};
    rule->find(&ctx);
    int64_t count = 0;
    for (int64_t s = 0; s < plans->n_steps; ++s)
        if (plans->steps[s].kind == PF_STEP_ELIMINATE)
        {
            cols[count] = plans->steps[s].a;
            rows[count] = plans->steps[s].b;
            limits[count++] = plans->steps[s].c;
        }
    return count;
}

/* One run of the rule with fill without a state kept, every line a candidate: it
 * screens them as elimination does and proposes elimination's free pivots, or, when
 * there are none, the pairs of the columns that earn the allowance, with it. */
static int64_t run_fill(const Fixture *f, double rate, double budget, uint8_t *memo,
                        PfPlans *plans, int32_t *cols, int32_t *rows,
                        int32_t *limits)
{
    return run_shared(&pf_rule_elimination_with_fill, f, rate, budget, memo, NULL,
                      false, plans, cols, rows, limits);
}

/* `copies` times, on columns 5k to 5k + 4 and rows 4k to 4k + 3: x_5k free and
 *   row 4k:          x_5k + p x_5k+1 + x_5k+2 + x_5k+3 = 1
 *   rows 4k+1..4k+3: x_5k + w x_5k+4 <= 3
 * the others in [0, 1]. Eliminating x_5k through row 4k copies x_5k+1..x_5k+3
 * into the three other rows (+6) and removes row 4k (-4): it grows the problem by
 * 2, which a rate of 1/2 (2 for the row of 4) pays for. */
static void fill_problem(TestProblem *t, int copies, double p, double w)
{
    double A[T_MAX * T_MAX] = {0}, rl[T_MAX], ru[T_MAX], cl[T_MAX], cu[T_MAX],
                     c[T_MAX] = {0};
    const int32_t m = 4 * copies, n = 5 * copies;
    for (int k = 0; k < copies; ++k)
    {
        const int32_t i = 4 * k, j = 5 * k;
        A[i * n + j] = 1, A[i * n + j + 1] = p,
                  A[i * n + j + 2] = A[i * n + j + 3] = 1;
        rl[i] = ru[i] = 1;
        for (int32_t r = i + 1; r < i + 4; ++r)
        {
            A[r * n + j] = 1, A[r * n + j + 4] = w;
            rl[r] = -INFINITY, ru[r] = 3;
        }
        cl[j] = -INFINITY, cu[j] = INFINITY;
        for (int32_t q = j + 1; q < j + 5; ++q) cl[q] = 0, cu[q] = 1;
    }
    test_problem(t, m, n, A, rl, ru, cl, cu, c);
}

/* A pair that grows the problem by 2 removes a free column and its row: refused
 * by elimination, proposed with fill limit 2 by the rule with fill once the
 * allowance (rate times the row's 4 entries) covers it; the primitive takes it,
 * nnz(A) grows by exactly 2. Below the allowance at any budget, the refusal is a
 * fact about the coefficients: the memo keeps it, without the allowance and with
 * it. Only the interior-point preset runs the rule. */
static int fill_accepted(void)
{
    Fixture f;
    fill_problem(&f.t, 1, 1.0, 1.0);
    CHECK(open_fixture(&f) == 0);
    int32_t cols[T_MAX], rows[T_MAX], limits[T_MAX];
    CHECK(proposed(&f, cols, rows) == 0);
    uint8_t memo[T_MAX] = {0};
    PfPlans plans;
    CHECK(run_fill(&f, 0.25, 1.0, memo, &plans, cols, rows, limits) == 0);
    pf_plans_free(&plans);
    CHECK(memo[0] == (REFUSED | REFUSED_WITH_FILL));
    memset(memo, 0, sizeof(memo));
    CHECK(run_fill(&f, 0.5, 1.0, memo, &plans, cols, rows, limits) == 1);
    CHECK(cols[0] == 0 && rows[0] == 0 && limits[0] == 2);
    const int64_t nnz = f.ws->A.nnz;
    CHECK(pf_step_apply(f.ws, &plans, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(f.ws->A.nnz == nnz + 2 && !pf_ws_row_live(f.ws, 0) &&
          !pf_ws_col_live(f.ws, 0));
    pf_plans_free(&plans);
    PfOptions options;
    pf_options_preset(&options, PREFOS_PRESET_IPM);
    CHECK(pf_rule_elimination_with_fill.enabled(&options) &&
          options.elimination_fill > 0);
    pf_options_preset(&options, PREFOS_PRESET_FIRST_ORDER);
    CHECK(!pf_rule_elimination_with_fill.enabled(&options) &&
          options.elimination_fill == 0.0);
    close_fixture(&f);
    return 0;
}

/* The budget: two copies, 20 entries, each pair growing the problem by 2. With
 * room for 3 the first pair takes 2 and the second, refused for the budget alone,
 * is remembered refused by elimination only: with room for both, both go. */
static int fill_budget(void)
{
    Fixture f;
    fill_problem(&f.t, 2, 1.0, 1.0);
    CHECK(open_fixture(&f) == 0);
    int32_t cols[T_MAX], rows[T_MAX], limits[T_MAX];
    uint8_t memo[T_MAX] = {0};
    PfPlans plans;
    CHECK(run_fill(&f, 1.0, 3.0 / 20.0, memo, &plans, cols, rows, limits) == 1);
    CHECK(cols[0] == 0 && limits[0] == 2 && memo[5] == REFUSED);
    pf_plans_free(&plans);
    CHECK(run_fill(&f, 1.0, 4.0 / 20.0, memo, &plans, cols, rows, limits) == 2);
    CHECK(cols[0] == 0 && cols[1] == 5 && limits[0] == 2 && limits[1] == 2);
    pf_plans_free(&plans);
    close_fixture(&f);
    return 0;
}

/* The pivot guards hold whatever the allowance: a pivot below nm.pivot of its row
 * (p = 200), substitution coefficients beyond nm.growth (p = 70: 72 > 64), and an
 * entry written below nm.pivot of its row's largest (w = 200: the copies, of size
 * 1, join rows whose largest is 200), which elimination without fill admits down
 * to nm.tiny. x0 is remembered refused with the allowance, and no other column is
 * proposed. */
static int fill_guards(void)
{
    const double p[] = {200, 70, 1}, w[] = {1, 1, 200};
    for (int k = 0; k < 3; ++k)
    {
        Fixture f;
        fill_problem(&f.t, 1, p[k], w[k]);
        CHECK(open_fixture(&f) == 0);
        int32_t cols[T_MAX], rows[T_MAX], limits[T_MAX];
        uint8_t memo[T_MAX] = {0};
        PfPlans plans;
        const int64_t n =
            run_fill(&f, 1000.0, 1.0, memo, &plans, cols, rows, limits);
        for (int64_t t = 0; t < n; ++t) CHECK(cols[t] != 0 && limits[t] == 0);
        CHECK(memo[0] == (REFUSED | REFUSED_WITH_FILL));
        pf_plans_free(&plans);
        close_fixture(&f);
    }
    return 0;
}

/* Only a column free in the input earns the allowance: with bounds [-100, 100],
 * which row 0 implies (x0 in [-2, 1]), x0 is implied free and the pair the same,
 * but the rule with fill counts it as elimination does, at any rate, and the memo
 * refuses it without the allowance alone; without them it proposes the pair
 * (fill_accepted). */
static int fill_free_only(void)
{
    Fixture f;
    fill_problem(&f.t, 1, 1.0, 1.0);
    f.t.col_lo[0] = -100, f.t.col_hi[0] = 100;
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_implied_free(f.ws, 0));
    int32_t cols[T_MAX], rows[T_MAX], limits[T_MAX];
    uint8_t memo[T_MAX] = {0};
    PfPlans plans;
    CHECK(run_fill(&f, 1000.0, 1.0, memo, &plans, cols, rows, limits) == 0);
    CHECK(memo[0] == REFUSED);
    pf_plans_free(&plans);
    close_fixture(&f);
    return 0;
}

/* Fill in Q: x0 also has Q_00 = 1, and the substitution writes the clique of x1,
 * x2, x3 into Q: its upper triangle goes from 1 entry to 6 (9 in the workspace's
 * full pattern). An allowance that covers A (+2) but not Q refuses the pair through
 * Q, which the memo does not follow (elimination's refusal, through A, it keeps);
 * one that covers both proposes it with the fill of both, 7, as its limit, and the
 * primitive agrees at commit. */
static int fill_q(void)
{
    Fixture f;
    fill_problem(&f.t, 1, 1.0, 1.0);
    double Q[25] = {0};
    Q[0] = 1;
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    int32_t cols[T_MAX], rows[T_MAX], limits[T_MAX];
    uint8_t memo[T_MAX] = {0};
    PfPlans plans;
    CHECK(run_fill(&f, 0.5, 1.0, memo, &plans, cols, rows, limits) == 0);
    CHECK(memo[0] == REFUSED);
    pf_plans_free(&plans);
    CHECK(run_fill(&f, 4.0, 1.0, memo, &plans, cols, rows, limits) == 1);
    const int64_t a = f.ws->A.nnz, q = f.ws->Q.nnz;
    CHECK(cols[0] == 0 && limits[0] == 7);
    CHECK(pf_step_apply(f.ws, &plans, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(f.ws->A.nnz == a + 2 && q == 1 && f.ws->Q.nnz == 9);
    pf_plans_free(&plans);
    close_fixture(&f);
    return 0;
}

/* A count through the columns of row i (by_columns): x0 free in five equalities,
 *   row 0:     x0 + x1 + x2 = 1
 *   row 1..4:  x0 + x_2r+1 + x_2r+2 = 1
 * the others in [0, 1]. Every row is read when the pairs of x0 are screened; then
 * the columns of row 0 (2 entries) read less than its other rows (12), and the
 * count goes through them. Each other row gains x1 and x2 and loses x0 (+4), row 0
 * goes (-3): the pair grows the problem by 1, its fill limit, which the commit
 * confirms. */
static int fill_through_columns(void)
{
    Fixture f;
    double A[5 * 11] = {0}, rl[5], ru[5], cl[11], cu[11], c[11] = {0};
    A[0] = A[1] = A[2] = 1;
    for (int32_t r = 1; r < 5; ++r)
        A[r * 11] = A[r * 11 + 2 * r + 1] = A[r * 11 + 2 * r + 2] = 1;
    for (int32_t r = 0; r < 5; ++r) rl[r] = ru[r] = 1;
    cl[0] = -INFINITY, cu[0] = INFINITY;
    for (int32_t q = 1; q < 11; ++q) cl[q] = 0, cu[q] = 1;
    test_problem(&f.t, 5, 11, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    int32_t cols[T_MAX], rows[T_MAX], limits[T_MAX];
    uint8_t memo[T_MAX] = {0};
    PfPlans plans;
    CHECK(run_fill(&f, 0.25, 1.0, memo, &plans, cols, rows, limits) == 0);
    pf_plans_free(&plans);
    memset(memo, 0, sizeof(memo));
    CHECK(run_fill(&f, 0.5, 1.0, memo, &plans, cols, rows, limits) == 1);
    CHECK(cols[0] == 0 && rows[0] == 0 && limits[0] == 1);
    const int64_t nnz = f.ws->A.nnz;
    CHECK(pf_step_apply(f.ws, &plans, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(f.ws->A.nnz == nnz + 1 && !pf_ws_row_live(f.ws, 0));
    pf_plans_free(&plans);
    close_fixture(&f);
    return 0;
}

/* One elimination state for both rates (design §8, *Elimination with fill*):
 * elimination's run refuses the pair of fill_accepted and keeps it for the run with
 * fill, its state marking work at STALLED; that run, with no candidate, proposes it
 * with the allowance, from elimination's screen and count, and leaves no work. A
 * column screened again keeps its pairs once: two runs of elimination leave one
 * pair. A column the memo refuses with the allowance keeps none. */
static int fill_shared(void)
{
    Fixture f;
    fill_problem(&f.t, 1, 1.0, 1.0);
    CHECK(open_fixture(&f) == 0);
    int32_t cols[T_MAX], rows[T_MAX], limits[T_MAX];
    uint8_t memo[T_MAX] = {0};
    PfRuleState *state = NULL;
    PfPlans plans;
    const uint32_t stalled = PF_LEVEL_BIT(pf_rule_elimination_with_fill.level);
    CHECK(pf_rule_elimination_with_fill.level == PF_STALLED);
    for (int runs = 1; runs <= 2; ++runs)
    {
        for (int k = 0; k < runs; ++k)
        {
            CHECK(run_shared(&pf_rule_elimination, &f, 0.5, 1.0, memo, &state, false,
                             &plans, cols, rows, limits) == 0);
            pf_plans_free(&plans);
            CHECK(state != NULL && state->work == stalled && memo[0] == REFUSED);
        }
        CHECK(run_shared(&pf_rule_elimination_with_fill, &f, 0.5, 1.0, memo, &state,
                         true, &plans, cols, rows, limits) == 1);
        CHECK(cols[0] == 0 && rows[0] == 0 && limits[0] == 2 && state->work == 0);
        pf_plans_free(&plans);
        CHECK(run_shared(&pf_rule_elimination_with_fill, &f, 0.5, 1.0, memo, &state,
                         true, &plans, cols, rows, limits) == 0);
        pf_plans_free(&plans);
    }
    /* Refused with the allowance (rate 1/4), then screened by elimination: nothing
     * kept, no work. */
    CHECK(run_shared(&pf_rule_elimination, &f, 0.25, 1.0, memo, &state, false,
                     &plans, cols, rows, limits) == 0);
    pf_plans_free(&plans);
    CHECK(run_shared(&pf_rule_elimination_with_fill, &f, 0.25, 1.0, memo, &state,
                     true, &plans, cols, rows, limits) == 0);
    pf_plans_free(&plans);
    CHECK(memo[0] == (REFUSED | REFUSED_WITH_FILL) && state->work == 0);
    CHECK(run_shared(&pf_rule_elimination, &f, 0.5, 1.0, memo, &state, false, &plans,
                     cols, rows, limits) == 0);
    pf_plans_free(&plans);
    CHECK(state->work == 0);
    state->release(state);
    close_fixture(&f);
    return 0;
}

/* The run with fill takes elimination's free pivots first: x5 free in a row of 3
 * whose elimination shrinks the problem, it proposes that pair without fill and
 * leaves the pair kept with the allowance (fill_problem's block) to its next run,
 * which proposes it once x5 is gone. */
static int fill_after_free_pivots(void)
{
    Fixture f;
    double A[7 * 9] = {0}, rl[7], ru[7], cl[9], cu[9], c[9] = {0};
    /* Columns 0 to 4, rows 0 to 3: fill_problem's block; columns 5 to 8 and rows 4
     * to 6: x5 + x6 + x7 = 1 and x5 + x8 <= 5 twice. */
    A[0 * 9 + 0] = A[0 * 9 + 1] = A[0 * 9 + 2] = A[0 * 9 + 3] = 1;
    rl[0] = ru[0] = 1;
    for (int32_t r = 1; r < 4; ++r)
    {
        A[r * 9 + 0] = A[r * 9 + 4] = 1;
        rl[r] = -INFINITY, ru[r] = 3;
    }
    A[4 * 9 + 5] = A[4 * 9 + 6] = A[4 * 9 + 7] = 1;
    rl[4] = ru[4] = 1;
    for (int32_t r = 5; r < 7; ++r)
    {
        A[r * 9 + 5] = A[r * 9 + 8] = 1;
        rl[r] = -INFINITY, ru[r] = 5;
    }
    for (int32_t q = 0; q < 9; ++q) cl[q] = 0, cu[q] = 1;
    cl[0] = cl[5] = -INFINITY, cu[0] = cu[5] = INFINITY;
    test_problem(&f.t, 7, 9, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    int32_t cols[T_MAX], rows[T_MAX], limits[T_MAX];
    uint8_t memo[T_MAX] = {0};
    PfRuleState *state = NULL;
    PfPlans plans;
    CHECK(run_shared(&pf_rule_elimination_with_fill, &f, 0.5, 1.0, memo, &state,
                     false, &plans, cols, rows, limits) == 1);
    CHECK(cols[0] == 5 && rows[0] == 4 && limits[0] == 0 && state->work != 0);
    CHECK(pf_step_apply(f.ws, &plans, 0) == PF_OK && !pf_ws_col_live(f.ws, 5));
    pf_plans_free(&plans);
    CHECK(run_shared(&pf_rule_elimination_with_fill, &f, 0.5, 1.0, memo, &state,
                     true, &plans, cols, rows, limits) == 1);
    CHECK(cols[0] == 0 && rows[0] == 0 && limits[0] == 2 && state->work == 0);
    pf_plans_free(&plans);
    state->release(state);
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
 * free; or bounded by the interval its row implies, widened at random on each
 * side (so implied, and the row goes); or bounded closely around x*, or from x*,
 * so that the row stays as a bound row, slack or tight. The others lie in [-5, 5],
 * column 0 at its lower bound. With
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
        switch (next_random(seed) % 4)
        {
            case 0: /* free */
                cl[j] = -INFINITY, cu[j] = INFINITY;
                break;
            case 1: /* implied: the row goes */
                cl[j] = lo - uniform(seed, 0.1, 1.0);
                cu[j] = hi + uniform(seed, 0.1, 1.0);
                break;
            case 2: /* at its lower bound, not implied: a tight bound row */
                cl[j] = xs[j], cu[j] = xs[j] + uniform(seed, 0.1, 0.5);
                break;
            default: /* inside, not implied: a slack bound row */
                cl[j] = xs[j] - uniform(seed, 0.1, 0.5);
                cu[j] = xs[j] + uniform(seed, 0.1, 0.5);
                break;
        }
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

/* Through the schedule, the other rules off: elimination screens and counts the
 * pair of fill_accepted's x0 and refuses it; the run with fill, which then has no
 * candidate, runs at STALLED for the work the state holds and eliminates x0 under
 * the interior-point preset alone. */
static int fill_through_schedule(void)
{
    static const char *const off[] = {"rule_singleton_columns",
                                      "rule_singleton_inequalities",
                                      "rule_doubleton_equations",
                                      "rule_dual_fixing",
                                      "rule_propagation",
                                      "rule_redundant_rows",
                                      "rule_parallel_rows",
                                      "rule_parallel_columns",
                                      "rule_block_elimination",
                                      "rule_projection",
                                      "relax_bounds",
                                      "remove_dependent_rows"};
    TestProblem t;
    fill_problem(&t, 1, 1.0, 1.0);
    for (int preset = 0; preset < 2; ++preset)
    {
        PreFOSOptions *o = prefos_options_create(preset ? PREFOS_PRESET_FIRST_ORDER
                                                        : PREFOS_PRESET_IPM);
        CHECK(o != NULL);
        for (size_t k = 0; k < sizeof(off) / sizeof(off[0]); ++k)
            CHECK(prefos_options_set(o, off[k], 0.0) == PREFOS_OK);
        PreFOSPresolver *p = NULL;
        CHECK(prefos_create(&t.p, o, &p) == PREFOS_OK);
        CHECK(prefos_presolve(p) == PREFOS_OK);
        double steps = -1.0, fill = -1.0;
        CHECK(prefos_stat(p, "elimination.steps", &steps) == PREFOS_OK);
        CHECK(prefos_stat(p, "elimination_with_fill.steps", &fill) == PREFOS_OK);
        const PreFOSProblem *r = prefos_reduced(p);
        CHECK(steps == 0 && fill == (preset ? 0 : 1));
        CHECK(r && r->A.rows == (preset ? 4 : 3) && r->n == (preset ? 5 : 4));
        prefos_free(p);
        prefos_options_free(o);
    }
    return 0;
}

/* A chain at STALLED, the other rules off but redundant rows (MEDIUM), at rate 1/2:
 *   row 0:     x0 + x2 + x3 + x4 = 1           x0's pivot: +2, the allowance
 *   row 1:     x1 + 2 x2 + 3 x3 + 4 x4 = 2     x1's pivot
 *   rows 2, 3: x0 + k x1 + x5 <= 3 (k = 2, 3)  rows of both
 *   row 4:     x0 + x5 <= 3
 *   rows 5..8: x1 + w x5 <= 3 (w = 1, -1, 2, -2)
 *   row 9:     1000 (x2 + x3 + x4) <= 2000     no pivot for x2, x3, x4 in rows 0, 1
 * x0, x1 free, the others in [0, 1]. Eliminating x1 grows the problem by 8 at first,
 * beyond its allowance (2); once x0 is gone, rows 2 and 3 hold x2, x3, x4 already
 * and x1's elimination grows it by 2: the run with fill commits twice, one link of
 * the chain enabling the next. MEDIUM runs once for the chain, after it, as for a
 * chain of EXHAUSTIVE links (design §9); before it ran after each link. */
static int fill_chain(void)
{
    static const char *const off[] = {
        "rule_singleton_columns",   "rule_singleton_inequalities",
        "rule_doubleton_equations", "rule_dual_fixing",
        "rule_propagation",         "rule_parallel_rows",
        "rule_parallel_columns",    "rule_block_elimination",
        "rule_projection",          "relax_bounds",
        "remove_dependent_rows"};
    double A[10 * 6] = {0};
    A[0 * 6 + 0] = A[0 * 6 + 2] = A[0 * 6 + 3] = A[0 * 6 + 4] = 1;
    A[1 * 6 + 1] = 1, A[1 * 6 + 2] = 2, A[1 * 6 + 3] = 3, A[1 * 6 + 4] = 4;
    for (int32_t r = 2; r < 4; ++r)
        A[r * 6 + 0] = 1, A[r * 6 + 1] = r, A[r * 6 + 5] = 1;
    A[4 * 6 + 0] = A[4 * 6 + 5] = 1;
    const double w[] = {1, -1, 2, -2};
    for (int32_t r = 5; r < 9; ++r) A[r * 6 + 1] = 1, A[r * 6 + 5] = w[r - 5];
    A[9 * 6 + 2] = A[9 * 6 + 3] = A[9 * 6 + 4] = 1000;
    double rl[10], ru[10], cl[6], cu[6], c[6] = {0};
    rl[0] = ru[0] = 1, rl[1] = ru[1] = 2;
    for (int32_t r = 2; r < 9; ++r) rl[r] = -INFINITY, ru[r] = 3;
    rl[9] = -INFINITY, ru[9] = 2000;
    for (int32_t q = 0; q < 6; ++q)
        cl[q] = q < 2 ? -INFINITY : 0, cu[q] = q < 2 ? INFINITY : 1;
    TestProblem t;
    test_problem(&t, 10, 6, A, rl, ru, cl, cu, c);
    PreFOSOptions *o = prefos_options_create(PREFOS_PRESET_IPM);
    CHECK(o != NULL);
    for (size_t k = 0; k < sizeof(off) / sizeof(off[0]); ++k)
        CHECK(prefos_options_set(o, off[k], 0.0) == PREFOS_OK);
    CHECK(prefos_options_set(o, "elimination_fill", 0.5) == PREFOS_OK);
    PreFOSPresolver *p = NULL;
    CHECK(prefos_create(&t.p, o, &p) == PREFOS_OK);
    CHECK(prefos_presolve(p) == PREFOS_OK);
    /* MEDIUM: the first cycle's, then once after the chain (it was 3) */
    double plain = -1.0, fill = -1.0, calls = -1.0, medium = -1.0;
    CHECK(prefos_stat(p, "elimination.steps", &plain) == PREFOS_OK);
    CHECK(prefos_stat(p, "elimination_with_fill.steps", &fill) == PREFOS_OK);
    CHECK(prefos_stat(p, "elimination_with_fill.calls", &calls) == PREFOS_OK);
    CHECK(prefos_stat(p, "redundant_rows.calls", &medium) == PREFOS_OK);
    CHECK(plain == 0 && fill == 2 && calls == 2 && medium == 2);
    prefos_free(p);
    prefos_options_free(o);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(bound_rows, failures);
    RUN(implied_sides, failures);
    RUN(bound_row_fill, failures);
    RUN(refusals, failures);
    RUN(tiny_entries, failures);
    RUN(fill_in_a, failures);
    RUN(fill_in_q, failures);
    RUN(stale_plans, failures);
    RUN(rule_screen, failures);
    RUN(rule_first_run, failures);
    RUN(rule_order, failures);
    RUN(rule_memo, failures);
    RUN(rule_loose, failures);
    RUN(rule_loose_follows, failures);
    RUN(rule_ties, failures);
    RUN(fill_accepted, failures);
    RUN(fill_budget, failures);
    RUN(fill_guards, failures);
    RUN(fill_free_only, failures);
    RUN(fill_q, failures);
    RUN(fill_through_columns, failures);
    RUN(fill_shared, failures);
    RUN(fill_after_free_pivots, failures);
    RUN(planted, failures);
    RUN(through_api, failures);
    RUN(fill_through_schedule, failures);
    RUN(fill_chain, failures);
    return failures != 0;
}
