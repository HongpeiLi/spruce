/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Block elimination (design §8): the primitive pf_eliminate_block and the rule
 * that proposes it. Primitive: its refusals (dependent members, a positive change,
 * the Hessian bounds in Q and in R, tiny entries, a member that is not admitted),
 * each leaving the workspace as it was; the exact count of the composition,
 * cancellations included; a block like DPKLO1's that no single step takes and the
 * block does. Rule: one block per component, independence, components of one left
 * alone, a growing union left out. Planted LPs and QPs, with Q or a factor term
 * whose D has both signs: a planted KKT point of the reduced problem, recovered
 * and audited on the original by prefos_evaluate, exact and perturbed. Through the
 * public interface: a block that only the block rule takes. */

#include "options/options.h"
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

/* nnz(A) + nnz(upper triangle of Q). */
static int64_t size_of(const PfWorkspace *ws)
{
    int64_t diagonal = 0;
    for (int32_t j = 0; j < ws->Q.rows; ++j) diagonal += pf_ws_quad(ws, j, j) != 0.0;
    return ws->A.nnz + (ws->Q.nnz + diagonal) / 2;
}

/* What a rejected primitive must leave as it was. */
typedef struct
{
    int64_t records, size, tape;
    int32_t rows, cols;
} Snapshot;

static Snapshot snapshot(const Fixture *f)
{
    const Snapshot s = {f->tape.count, size_of(f->ws), f->tape.size,
                        f->ws->live_rows, f->ws->live_cols};
    return s;
}

static bool unchanged(const Fixture *f, Snapshot s)
{
    const Snapshot now = snapshot(f);
    bool scratch = true; /* the position map is clear between uses */
    for (int32_t k = 0; k < f->ws->n || k < f->ws->m; ++k)
        scratch = scratch && f->ws->scatter[k] == -1;
    return scratch && pf_ws_check(f->ws) && now.records == s.records &&
           now.size == s.size && now.tape == s.tape && now.rows == s.rows &&
           now.cols == s.cols;
}

static PfStatus block(Fixture *f, int32_t count, const int32_t *cols,
                      const int32_t *rows, int64_t limit)
{
    return pf_eliminate_block(f->ws, count, cols, rows, limit);
}

static void free_columns(double *cl, double *cu, int32_t n)
{
    for (int32_t j = 0; j < n; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
}

/* ---- Refusals ----------------------------------------------------------- */

/* Dependent members. Every column is free with Q_jj = 1:
 *   row 0: x0 + x2 + x3 = 1
 *   row 1: x1 + x3 + x4 = 0
 *   row 2: x0 + x1 + x5 <= 3     holds two pivots: (x0, 0) with (x1, 1)
 *   row 3: x6 + x0 + x7 = 2      holds x0: (x0, 0) with (x6, 3)
 * (x1, 1) with (x6, 3) is independent, unless Q joins x1 and x6. */
static void dependent_problem(TestProblem *t, bool coupled)
{
    double A[4 * 8] = {0};
    A[0 * 8 + 0] = A[0 * 8 + 2] = A[0 * 8 + 3] = 1;
    A[1 * 8 + 1] = A[1 * 8 + 3] = A[1 * 8 + 4] = 1;
    A[2 * 8 + 0] = A[2 * 8 + 1] = A[2 * 8 + 5] = 1;
    A[3 * 8 + 6] = A[3 * 8 + 0] = A[3 * 8 + 7] = 1;
    const double rl[] = {1, 0, -INFINITY, 2}, ru[] = {1, 0, 3, 2};
    double cl[8], cu[8], c[8] = {0};
    free_columns(cl, cu, 8);
    test_problem(t, 4, 8, A, rl, ru, cl, cu, c);
    double Q[64] = {0};
    for (int32_t k = 0; k < 8; ++k) Q[k * 8 + k] = 1;
    if (coupled) Q[1 * 8 + 6] = Q[6 * 8 + 1] = 0.5;
    test_quadratic(t, Q);
}

static int dependent_members(void)
{
    Fixture f;
    dependent_problem(&f.t, false);
    CHECK(open_fixture(&f) == 0);
    const Snapshot before = snapshot(&f);
    const int32_t third_cols[] = {0, 1}, third_rows[] = {0, 1};
    const int32_t inside_cols[] = {0, 6}, inside_rows[] = {0, 3};
    const int32_t twice_cols[] = {1, 1}, twice_rows[] = {1, 1};
    const int32_t row_cols[] = {2, 0}, row_rows[] = {0, 0};
    const int32_t ineq_cols[] = {5, 1}, ineq_rows[] = {2, 1};
    CHECK(block(&f, 2, third_cols, third_rows, ANY) == PF_REJECTED);
    CHECK(block(&f, 2, inside_cols, inside_rows, ANY) == PF_REJECTED);
    CHECK(block(&f, 2, twice_cols, twice_rows, ANY) == PF_REJECTED);
    CHECK(block(&f, 2, row_cols, row_rows, ANY) == PF_REJECTED);
    CHECK(block(&f, 2, ineq_cols, ineq_rows, ANY) == PF_REJECTED);
    CHECK(block(&f, 0, third_cols, third_rows, ANY) == PF_REJECTED);
    CHECK(unchanged(&f, before));
    /* Each member alone is admitted. */
    CHECK(pf_eliminate(f.ws, 0, 0, ANY) == PF_OK && pf_ws_check(f.ws));
    close_fixture(&f);

    const int32_t cols[] = {1, 6}, rows[] = {1, 3};
    dependent_problem(&f.t, true);
    CHECK(open_fixture(&f) == 0);
    const Snapshot coupled = snapshot(&f);
    CHECK(block(&f, 2, cols, rows, ANY) == PF_REJECTED && unchanged(&f, coupled));
    close_fixture(&f);
    dependent_problem(&f.t, false);
    CHECK(open_fixture(&f) == 0);
    CHECK(block(&f, 2, cols, rows, ANY) == PF_OK && pf_ws_check(f.ws));
    CHECK(f.tape.count == 2 && !pf_ws_row_live(f.ws, 1) && !pf_ws_row_live(f.ws, 3));
    CHECK(!pf_ws_col_live(f.ws, 1) && !pf_ws_col_live(f.ws, 6));
    close_fixture(&f);
    return 0;
}

/* The Hessian bound in Q. Free pivots x0 to x2 with Q_jj = 1, each in a row
 *   x_r + 5 x3 + x4 = r,
 * e = (-5, -1): one step spreads the Hessian by (1 + 5)^2 = 36 <= 64. Q_33 gains
 * 25 per member: two make 50, within 64 times the largest entry of Q read (1);
 * three make 75, beyond. */
static void spread_problem(TestProblem *t)
{
    double A[3 * 5] = {0};
    for (int32_t r = 0; r < 3; ++r)
        A[r * 5 + r] = 1, A[r * 5 + 3] = 5, A[r * 5 + 4] = 1;
    const double rl[] = {0, 1, 2}, ru[] = {0, 1, 2};
    double cl[5], cu[5], c[5] = {0};
    free_columns(cl, cu, 5);
    test_problem(t, 3, 5, A, rl, ru, cl, cu, c);
    double Q[25] = {0};
    for (int32_t r = 0; r < 3; ++r) Q[r * 5 + r] = 1;
    test_quadratic(t, Q);
}

static int hessian_bound(void)
{
    Fixture f;
    const int32_t cols[] = {0, 1, 2}, rows[] = {0, 1, 2};
    spread_problem(&f.t);
    CHECK(open_fixture(&f) == 0);
    const Snapshot before = snapshot(&f);
    CHECK(block(&f, 3, cols, rows, ANY) == PF_REJECTED && unchanged(&f, before));
    CHECK(block(&f, 2, cols, rows, ANY) == PF_OK && pf_ws_check(f.ws));
    CHECK(pf_ws_quad(f.ws, 3, 3) == 50.0);
    /* One step at a time, the third one is measured against the 50 it finds. */
    CHECK(pf_eliminate(f.ws, 2, 2, ANY) == PF_OK && pf_ws_quad(f.ws, 3, 3) == 75.0);
    close_fixture(&f);
    return 0;
}

/* hessian_growth, a preset option: 400 for interior point, 64 for first order;
 * the sum of substitution coefficients stays within growth, 64, in both. A free
 * pivot x0 with Q_00 = 1 in x0 + 12 x1 + x2 = 0 spreads the Hessian by (1 + 12)^2
 * = 169: refused at 64, taken at 400. In x0 + 40 x1 + 40 x2 = 0 its coefficients
 * sum to 80 > growth, refused whatever hessian_growth. The block of three in
 * spread_problem reaches 75 times the largest entry it combines. */
static void pivot_problem(TestProblem *t, double a1, double a2)
{
    const double A[] = {1, a1, a2};
    const double rl[] = {0}, ru[] = {0};
    double cl[3], cu[3], c[3] = {0};
    free_columns(cl, cu, 3);
    test_problem(t, 1, 3, A, rl, ru, cl, cu, c);
    const double Q[9] = {1, 0, 0, 0, 0, 0, 0, 0, 0};
    test_quadratic(t, Q);
}

static int hessian_option(void)
{
    for (int preset = 0; preset < 2; ++preset)
    {
        PfOptions options;
        pf_options_preset(&options,
                          preset ? PREFOS_PRESET_FIRST_ORDER : PREFOS_PRESET_IPM);
        const PfNumerics nm = pf_options_numerics(&options);
        CHECK(nm.hessian_growth == (preset ? 64.0 : 400.0) && nm.growth == 64.0);
        PreFOSOptions *o = prefos_options_create(preset ? PREFOS_PRESET_FIRST_ORDER
                                                        : PREFOS_PRESET_IPM);
        double value = 0.0;
        CHECK(o && prefos_options_get(o, "hessian_growth", &value) == PREFOS_OK &&
              value == nm.hessian_growth);
        prefos_options_free(o);
    }
    const double limits[] = {64.0, 400.0, 1e6};
    for (int k = 0; k < 3; ++k)
    {
        Fixture f;
        pivot_problem(&f.t, 12, 1);
        CHECK(open_fixture(&f) == 0);
        f.ws->nm.hessian_growth = limits[k];
        CHECK(pf_eliminate(f.ws, 0, 0, ANY) == (k == 0 ? PF_REJECTED : PF_OK));
        close_fixture(&f);
        pivot_problem(&f.t, 40, 40);
        CHECK(open_fixture(&f) == 0);
        f.ws->nm.hessian_growth = limits[k];
        CHECK(pf_eliminate(f.ws, 0, 0, ANY) == PF_REJECTED);
        close_fixture(&f);
    }
    Fixture f;
    const int32_t cols[] = {0, 1, 2}, rows[] = {0, 1, 2};
    spread_problem(&f.t);
    CHECK(open_fixture(&f) == 0);
    f.ws->nm.hessian_growth = 74.0;
    const Snapshot before = snapshot(&f);
    CHECK(block(&f, 3, cols, rows, ANY) == PF_REJECTED && unchanged(&f, before));
    f.ws->nm.hessian_growth = 75.0;
    CHECK(block(&f, 3, cols, rows, ANY) == PF_OK && pf_ws_quad(f.ws, 3, 3) == 75.0);
    close_fixture(&f);
    return 0;
}

/* The Hessian bound in R. Free pivots x0, x1, each in a row x_r + 4 x2 + x_{3+r}
 * = 0, so e = (-4, -1): one step spreads the Hessian by 25. With both pivots in
 * R, s_2 = 1 + 4 + 4 = 9 and 81 > 64; with x1 outside R, s_2 = 5, and row 0 of R,
 * x0 + x3, becomes -4 x2 (x3 cancels). D of either sign decides the same. */
static void factor_problem(TestProblem *t, bool both, double d)
{
    double A[2 * 5] = {0};
    for (int32_t r = 0; r < 2; ++r)
        A[r * 5 + r] = 1, A[r * 5 + 2] = 4, A[r * 5 + 3 + r] = 1;
    const double rl[] = {0, 0}, ru[] = {0, 0};
    double cl[5], cu[5], c[5] = {0};
    free_columns(cl, cu, 5);
    test_problem(t, 2, 5, A, rl, ru, cl, cu, c);
    double R[2 * 5] = {0};
    R[0 * 5 + 0] = 1, R[0 * 5 + 3] = 1;
    R[1 * 5 + 4] = 2;
    if (both) R[0 * 5 + 1] = 1;
    const double D[] = {d, 1};
    test_factor(t, 2, R, D);
}

static int factor_bound(void)
{
    const int32_t cols[] = {0, 1}, rows[] = {0, 1};
    for (int sign = 0; sign < 2; ++sign)
    {
        const double d = sign ? -1.0 : 1.0;
        Fixture f;
        factor_problem(&f.t, true, d);
        CHECK(open_fixture(&f) == 0);
        const Snapshot before = snapshot(&f);
        CHECK(block(&f, 2, cols, rows, ANY) == PF_REJECTED && unchanged(&f, before));
        CHECK(pf_eliminate(f.ws, 0, 0, ANY) == PF_OK); /* one step at a time */
        close_fixture(&f);
        factor_problem(&f.t, false, d);
        CHECK(open_fixture(&f) == 0);
        CHECK(block(&f, 2, cols, rows, ANY) == PF_OK && pf_ws_check(f.ws));
        CHECK(f.ws->R.nnz == 2 && pf_matrix_len(&f.ws->R, 0) == 1);
        close_fixture(&f);
    }
    return 0;
}

/* Tiny entries. Members (x0, 0) and (x1, 1), x1 also in row 2, where x1 = -x3 -
 * 1e-7 x4 would leave -1e-7 beside entries of 1: the whole block is refused, and
 * accepted with nm.tiny below 1e-7.
 *   row 0: x0 + x2 + x3 = 1
 *   row 1: x1 + x3 + 1e-7 x4 = 0
 *   row 2: x1 + x5 <= 1 */
static int tiny_entries(void)
{
    Fixture f;
    double A[3 * 6] = {0};
    A[0 * 6 + 0] = A[0 * 6 + 2] = A[0 * 6 + 3] = 1;
    A[1 * 6 + 1] = A[1 * 6 + 3] = 1, A[1 * 6 + 4] = 1e-7;
    A[2 * 6 + 1] = A[2 * 6 + 5] = 1;
    const double rl[] = {1, 0, -INFINITY}, ru[] = {1, 0, 1};
    double cl[6], cu[6], c[6] = {0};
    free_columns(cl, cu, 6);
    test_problem(&f.t, 3, 6, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const int32_t cols[] = {0, 1}, rows[] = {0, 1};
    const Snapshot before = snapshot(&f);
    CHECK(block(&f, 2, cols, rows, ANY) == PF_REJECTED && unchanged(&f, before));
    f.ws->nm.tiny = 1e-8;
    CHECK(block(&f, 2, cols, rows, ANY) == PF_OK && pf_ws_check(f.ws));
    CHECK(pf_ws_coef(f.ws, 2, 4) == -1e-7);
    close_fixture(&f);
    return 0;
}

/* ---- The count ---------------------------------------------------------- */

/* Pivots x0, x1 with Q_jj = 1; rows x0 + x2 + x3 = 1 and x1 + x2 + s x3 = 2.
 * s = -1: member 0 adds (1, 1, 1) to (Q_22, Q_23, Q_33), member 1 (1, -1, 1); Q_23
 * cancels, so the block changes the size by -6 (rows) - 2 (Q_jj) + 2, where the
 * union of the patterns would say +3.
 * s = 1 with Q_22 = Q_33 = 4, Q_23 = -2: the members add 1 each to Q_23, which
 * cancels an entry Q held: -6 - 2 - 1. */
static void count_problem(TestProblem *t, double s)
{
    double A[2 * 4] = {0};
    A[0 * 4 + 0] = A[0 * 4 + 2] = A[0 * 4 + 3] = 1;
    A[1 * 4 + 1] = A[1 * 4 + 2] = 1, A[1 * 4 + 3] = s;
    const double rl[] = {1, 2}, ru[] = {1, 2};
    double cl[4], cu[4], c[4] = {0};
    free_columns(cl, cu, 4);
    test_problem(t, 2, 4, A, rl, ru, cl, cu, c);
    double Q[16] = {0};
    Q[0] = Q[5] = 1;
    if (s > 0.0) Q[2 * 4 + 2] = Q[3 * 4 + 3] = 4, Q[2 * 4 + 3] = Q[3 * 4 + 2] = -2;
    test_quadratic(t, Q);
}

static int exact_count(void)
{
    const int32_t cols[] = {0, 1}, rows[] = {0, 1};
    const double scale[] = {-1, 1};
    const int64_t change[] = {-6, -9};
    for (int k = 0; k < 2; ++k)
    {
        Fixture f;
        count_problem(&f.t, scale[k]);
        CHECK(open_fixture(&f) == 0);
        const Snapshot before = snapshot(&f);
        CHECK(block(&f, 2, cols, rows, change[k] - 1) == PF_REJECTED);
        CHECK(unchanged(&f, before));
        CHECK(block(&f, 2, cols, rows, change[k]) == PF_OK && pf_ws_check(f.ws));
        CHECK(size_of(f.ws) == before.size + change[k]);
        CHECK(pf_ws_quad(f.ws, 2, 3) == 0.0 && f.ws->Q.nnz == 2);
        CHECK(pf_ws_quad(f.ws, 2, 2) == (k ? 6.0 : 2.0));
        close_fixture(&f);
    }
    return 0;
}

/* DPKLO1 in small: free pivots x0 to x3 with Q_jj = 1, each in a row with the
 * four columns x4 to x7, which lie in [-10, 10]:
 *   x_r + s sum_k a_rk x_{4+k} = b_r,  s = 1/200.
 * One step removes the row and Q_jj, 6 entries, and adds the clique of x4 to x7,
 * 10: +4, whichever comes first. The four together remove 24 and add 10. The
 * scale s makes x4 to x7 no pivots: in every row the other entries sum to more
 * than growth times theirs, so elimination, with or without a bound row, leaves
 * them to the block. */
static const double dpk_a[4][4] = {
    {1, 1, 1, 1}, {1, -1, 2, 0.5}, {2, 1, -1, 1}, {-1, 0.5, 0.5, 2}};

static void dpklo_problem(TestProblem *t, const double *x, const double *y)
{
    double A[4 * 8] = {0}, b[4], cl[8], cu[8], c[8];
    for (int32_t r = 0; r < 4; ++r)
    {
        A[r * 8 + r] = 1;
        for (int32_t k = 0; k < 4; ++k) A[r * 8 + 4 + k] = dpk_a[r][k] / 200.0;
        b[r] = 0.0;
        for (int32_t k = 0; k < 8; ++k) b[r] += A[r * 8 + k] * x[k];
    }
    /* Costs that make (x, y) stationary with z = 0: c = -(Q x + A'y). */
    for (int32_t j = 0; j < 8; ++j)
    {
        cl[j] = j < 4 ? -INFINITY : -10.0;
        cu[j] = j < 4 ? INFINITY : 10.0;
        c[j] = j < 4 ? -x[j] : 0.0;
        for (int32_t r = 0; r < 4; ++r) c[j] -= A[r * 8 + j] * y[r];
    }
    test_problem(t, 4, 8, A, b, b, cl, cu, c);
    double Q[64] = {0};
    for (int32_t r = 0; r < 4; ++r) Q[r * 8 + r] = 1;
    test_quadratic(t, Q);
}

static const double dpk_x[8] = {0.5, -1, 2, 0.25, 1, -2, 3, 0.5};
static const double dpk_y[4] = {1, -0.5, 2, -1};

static int no_single_step(void)
{
    Fixture f;
    dpklo_problem(&f.t, dpk_x, dpk_y);
    CHECK(open_fixture(&f) == 0);
    const Snapshot before = snapshot(&f);
    for (int32_t r = 0; r < 4; ++r)
    {
        CHECK(pf_eliminate(f.ws, r, r, 0) == PF_REJECTED);
        CHECK(pf_substitute(f.ws, r, r, 0) == PF_REJECTED);
        CHECK(pf_eliminate(f.ws, r, r, 4) == PF_OK); /* +4, then back */
        close_fixture(&f);
        CHECK(open_fixture(&f) == 0);
    }
    const int32_t cols[] = {0, 1, 2, 3}, rows[] = {0, 1, 2, 3};
    CHECK(block(&f, 4, cols, rows, -15) == PF_REJECTED && unchanged(&f, before));
    CHECK(block(&f, 4, cols, rows, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(size_of(f.ws) == before.size - 14 && f.ws->live_rows == 0);
    CHECK(f.ws->Q.nnz == 16 && f.tape.count == 4);
    close_fixture(&f);
    return 0;
}

/* ---- The rule ----------------------------------------------------------- */

extern const PfRule pf_rule_block_elimination;

/* The blocks the rule proposes on its first run: their members, in order, as
 * (column, row), and the number of members of each; -1 if a block allows the
 * problem anything but to shrink. */
static int64_t proposed(const Fixture *f, int32_t *cols, int32_t *rows,
                        int32_t *sizes)
{
    PfOptions options;
    pf_options_preset(&options, PREFOS_PRESET_IPM);
    int32_t all_rows[T_MAX], all_cols[T_MAX];
    for (int32_t i = 0; i < f->ws->m; ++i) all_rows[i] = i;
    for (int32_t j = 0; j < f->ws->n; ++j) all_cols[j] = j;
    PfPlans plans = {0};
    const PfContext ctx = {f->ws,    &options, all_rows, all_cols,
                           f->ws->m, f->ws->n, &plans};
    pf_rule_block_elimination.find(&ctx);
    int64_t blocks = 0, members = 0;
    bool loose = false;
    for (int64_t s = 0; s < plans.n_steps; ++s)
    {
        const PfStep *step = &plans.steps[s];
        if (step->kind != PF_STEP_ELIMINATE_BLOCK) continue;
        loose = loose || step->b != -1;
        const int32_t *payload = plans.payload_idx.data + step->data;
        for (int32_t k = 0; k < step->a; ++k)
        {
            cols[members] = payload[k];
            rows[members++] = payload[step->a + k];
        }
        sizes[blocks++] = step->a;
    }
    const bool failed = plans.failed;
    pf_plans_free(&plans);
    return failed || loose ? -1 : blocks;
}

/* The DPKLO1 block in small is proposed whole, with limit -1. */
static int rule_block(void)
{
    Fixture f;
    dpklo_problem(&f.t, dpk_x, dpk_y);
    CHECK(open_fixture(&f) == 0);
    int32_t cols[T_MAX], rows[T_MAX], sizes[T_MAX];
    CHECK(proposed(&f, cols, rows, sizes) == 1 && sizes[0] == 4);
    for (int32_t k = 0; k < 4; ++k) CHECK(cols[k] == k && rows[k] == k);
    close_fixture(&f);
    return 0;
}

/* What the rule leaves out. Free columns, Q_jj = 1 on the pivots x0 to x2:
 *   row 0: x0 + x3 + x4 + x5 = 1    alone, +1: the clique of (x3, x4, x5), 6,
 *   row 1: x1 + x5 + x6 + x7 = 0    against the row and Q_jj, 5; together +1,
 *                                   since they share only (x5, x5)
 *   row 2: x2 + x8 + x9 = 0         alone, -1: a component of one, left to the
 *                                   singleton columns
 * With x3 to x7 in Q already as a full clique, the updates add nothing and the
 * block of x0 and x1 is proposed: -10. */
static void left_out_problem(TestProblem *t, bool clique)
{
    double A[3 * 10] = {0};
    A[0 * 10 + 0] = A[0 * 10 + 3] = A[0 * 10 + 4] = A[0 * 10 + 5] = 1;
    A[1 * 10 + 1] = A[1 * 10 + 5] = A[1 * 10 + 6] = A[1 * 10 + 7] = 1;
    A[2 * 10 + 2] = A[2 * 10 + 8] = A[2 * 10 + 9] = 1;
    const double rl[] = {1, 0, 0}, ru[] = {1, 0, 0};
    double cl[10], cu[10], c[10] = {0};
    free_columns(cl, cu, 10);
    test_problem(t, 3, 10, A, rl, ru, cl, cu, c);
    double Q[100] = {0};
    Q[0] = Q[11] = Q[22] = 1;
    for (int32_t i = 3; clique && i < 8; ++i)
        for (int32_t j = 3; j < 8; ++j) Q[i * 10 + j] = i == j ? 4.0 : 0.5;
    test_quadratic(t, Q);
}

static int rule_left_out(void)
{
    int32_t cols[T_MAX], rows[T_MAX], sizes[T_MAX];
    Fixture f;
    left_out_problem(&f.t, false);
    CHECK(open_fixture(&f) == 0);
    CHECK(proposed(&f, cols, rows, sizes) == 0);
    const int32_t pair_cols[] = {0, 1}, pair_rows[] = {0, 1};
    const Snapshot grows = snapshot(&f);
    CHECK(block(&f, 2, pair_cols, pair_rows, 0) == PF_REJECTED);
    CHECK(unchanged(&f, grows));
    close_fixture(&f);
    left_out_problem(&f.t, true);
    CHECK(open_fixture(&f) == 0);
    CHECK(proposed(&f, cols, rows, sizes) == 1 && sizes[0] == 2);
    CHECK(cols[0] == 0 && cols[1] == 1 && rows[0] == 0 && rows[1] == 1);
    const Snapshot before = snapshot(&f);
    CHECK(block(&f, 2, cols, rows, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(size_of(f.ws) == before.size - 10);
    close_fixture(&f);
    return 0;
}

/* Blocks that leave the size as it was are not proposed. Free columns, Q_jj = 1
 * on the pivots x0, x1:
 *   row 0: x0 + x2 + x3 + x4 = 1
 *   row 1: x1 + x3 + x4 + x5 = 0
 *   row 2: x0 + 2 x2 + x6 <= 1      gains x3 and x4 and loses x0: +1
 * The rows and Q_jj go, -10, row 2 gains 1, and the cliques of (x2, x3, x4) and
 * (x3, x4, x5) share three entries: 6 + 6 - 3 = 9. In all 0. */
static int rule_strict(void)
{
    Fixture f;
    double A[3 * 7] = {0};
    A[0 * 7 + 0] = A[0 * 7 + 2] = A[0 * 7 + 3] = A[0 * 7 + 4] = 1;
    A[1 * 7 + 1] = A[1 * 7 + 3] = A[1 * 7 + 4] = A[1 * 7 + 5] = 1;
    A[2 * 7 + 0] = A[2 * 7 + 6] = 1, A[2 * 7 + 2] = 2;
    const double rl[] = {1, 0, -INFINITY}, ru[] = {1, 0, 1};
    double cl[7], cu[7], c[7] = {0};
    free_columns(cl, cu, 7);
    test_problem(&f.t, 3, 7, A, rl, ru, cl, cu, c);
    double Q[49] = {0};
    Q[0] = Q[8] = 1;
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    int32_t cols[T_MAX], rows[T_MAX], sizes[T_MAX];
    CHECK(proposed(&f, cols, rows, sizes) == 0);
    const int32_t pair_cols[] = {0, 1}, pair_rows[] = {0, 1};
    const Snapshot before = snapshot(&f);
    CHECK(block(&f, 2, pair_cols, pair_rows, -1) == PF_REJECTED);
    CHECK(unchanged(&f, before));
    CHECK(block(&f, 2, pair_cols, pair_rows, 0) == PF_OK);
    CHECK(size_of(f.ws) == before.size);
    close_fixture(&f);
    return 0;
}

/* Independence in the rule: x0 in the row of x1, both free with Q_jj = 1 and in
 * the clique below, so that either alone would join a block:
 *   row 0: x0 + x2 + x3 = 0
 *   row 1: x1 + x0 + x2 = 0       (x1, 1) holds x0, taken first: left out
 *   row 2: x4 + x2 + x3 = 0       (x4, 2) joins x0 */
static int rule_independent(void)
{
    Fixture f;
    double A[3 * 5] = {0};
    A[0 * 5 + 0] = A[0 * 5 + 2] = A[0 * 5 + 3] = 1;
    A[1 * 5 + 1] = A[1 * 5 + 0] = A[1 * 5 + 2] = 1;
    A[2 * 5 + 4] = A[2 * 5 + 2] = A[2 * 5 + 3] = 1;
    const double rl[] = {0, 0, 0}, ru[] = {0, 0, 0};
    double cl[5], cu[5], c[5] = {0};
    free_columns(cl, cu, 5);
    test_problem(&f.t, 3, 5, A, rl, ru, cl, cu, c);
    double Q[25] = {0};
    Q[0] = Q[6] = Q[24] = 1;
    Q[2 * 5 + 2] = Q[3 * 5 + 3] = 2, Q[2 * 5 + 3] = Q[3 * 5 + 2] = 1;
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    int32_t cols[T_MAX], rows[T_MAX], sizes[T_MAX];
    /* x0's best row is row 0 (shorter than none, the first of equal length). */
    CHECK(proposed(&f, cols, rows, sizes) == 1 && sizes[0] == 2);
    CHECK(cols[0] == 0 && rows[0] == 0 && cols[1] == 4 && rows[1] == 2);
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

enum Form
{
    FORM_LP,
    FORM_Q,     /* Q with couplings of the pivots to other columns */
    FORM_FACTOR /* Q = I, R'DR with D of both signs, two pivots in a row of R */
};

/* The planted problem: n = 10 columns, m = 7 rows. Rows 0 to 2 are equalities,
 * the members, with pivot column 7 + r, which lies in row r and in row 3 + r, an
 * inequality tight or slack at x*, and in no other row. Columns 0 to 6 lie in
 * [-5, 5], column 0 at its lower bound; a pivot is free, or bounded by the
 * interval its row implies widened at random. Pivots have zero cost. */
static void planted_problem(TestProblem *t, uint64_t *seed, enum Form form,
                            double *xs)
{
    enum
    {
        M = 7,
        N = 10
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
        for (int32_t k = 0; k < 7; ++k)
            if (next_random(seed) % 2 || (i < 3 && (k == i || k == i + 3)))
                A[i * N + k] = uniform(seed, 0.5, 1.0) * sign(seed);
        if (i < 6) A[i * N + 7 + i % 3] = uniform(seed, 1.5, 2.0) * sign(seed);
    }
    for (int32_t r = 0; r < 3; ++r) /* the interval row r implies for x_j */
    {
        const int32_t j = 7 + r;
        double lo = 0.0, hi = 0.0, v = 0.0;
        for (int32_t k = 0; k < 7; ++k)
        {
            const double e = -A[r * N + k] / A[r * N + j];
            lo += e * (e > 0.0 ? cl[k] : cu[k]);
            hi += e * (e > 0.0 ? cu[k] : cl[k]);
            v += e * xs[k];
        }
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
    if (form == FORM_LP) return;
    double Q[N * N] = {0};
    for (int32_t k = 0; k < N; ++k) Q[k * N + k] = uniform(seed, 1.0, 2.0);
    for (int32_t r = 0; form == FORM_Q && r < 3; ++r) /* x_j with one other column */
    {
        const int32_t k = (int32_t) (next_random(seed) % 7), j = 7 + r;
        Q[k * N + j] = Q[j * N + k] = 0.25 * sign(seed);
    }
    test_quadratic(t, Q);
    if (form != FORM_FACTOR) return;
    double R[3 * N] = {0};
    for (int32_t f = 0; f < 3; ++f)
        for (int32_t k = 0; k < 7; ++k)
            if (next_random(seed) % 3 == 0) R[f * N + k] = uniform(seed, 0.5, 1.0);
    R[0 * N + 7] = R[0 * N + 8] = 1; /* two pivots in one row of R */
    R[2 * N + 9] = -1;
    const double D[] = {1, -0.5, -2}; /* both signs */
    test_factor(t, 3, R, D);
}

/* Residuals of a point on a problem, through prefos_evaluate. */
static double audit(const PreFOSProblem *p, const double *x, const double *y,
                    const double *z)
{
    PreFOSResiduals r;
    const PreFOSPointView view = {x, y, z, NULL};
    if (prefos_evaluate(p, PREFOS_PRIMAL_DUAL, &view, &r) != PREFOS_OK)
        return INFINITY;
    return fmax(fmax(r.primal_residual, r.dual_residual),
                fmax(r.dual_cone_residual, r.complementarity));
}

/* Eliminates the three members of the planted problem as one block. */
static int eliminate_block(Fixture *f)
{
    const int32_t cols[] = {7, 8, 9}, rows[] = {0, 1, 2};
    CHECK(block(f, 3, cols, rows, ANY) == PF_OK && pf_ws_check(f->ws));
    CHECK(f->tape.count == 3 && f->ws->live_cols == 7);
    return 0;
}

/* The gradient of the reduced objective at x without its costs: Q x + R'D(R x),
 * the offsets of R being folded into the costs. */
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
    for (int32_t t = 0; t < reduced->R.rows; ++t)
    {
        double rx = 0.0;
        for (int64_t q = reduced->R.row_start[t]; q < reduced->R.row_start[t + 1];
             ++q)
            rx += reduced->R.val[q] * x[reduced->R.col[q]];
        for (int64_t q = reduced->R.row_start[t]; q < reduced->R.row_start[t + 1];
             ++q)
            g[reduced->R.col[q]] += reduced->R.val[q] * reduced->D[t] * rx;
    }
}

/* The reduced problem gets a KKT point: x* without the pivots, multipliers of
 * random size on the reduced rows tight at it, a normal on column 0, and the costs
 * that make it stationary. The block adds to the reduced costs a part that does
 * not depend on the costs (the pivots have none), found by a first pass with zero
 * costs; the original costs are the planted ones less that part. The recovered
 * point must pass the audit exactly; perturbed by `noise`, no worse than a small
 * multiple of the reduced point's own residuals. */
static int planted_case(uint64_t seed, enum Form form, double noise, double *ratio)
{
    Fixture f;
    double xs[T_MAX], shift[T_MAX];
    planted_problem(&f.t, &seed, form, xs);
    CHECK(open_fixture(&f) == 0 && eliminate_block(&f) == 0);
    PfModel reduced;
    int32_t *col_of, *row_of;
    CHECK(pf_ws_emit(f.ws, &reduced, &col_of, &row_of) == PF_OK);
    for (int32_t k = 0; k < reduced.n; ++k) shift[k] = reduced.c[k];
    CHECK(reduced.n == 7 && reduced.m == 4 && col_of[0] == 0);
    pf_model_free(&reduced);
    free(col_of);
    free(row_of);
    close_fixture(&f);
    double x[T_MAX], y[T_MAX] = {0}, z[T_MAX] = {0}, g[T_MAX];
    for (int32_t k = 0; k < 7; ++k) x[k] = xs[k];
    CHECK(open_fixture(&f) == 0 && eliminate_block(&f) == 0);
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
    CHECK(open_fixture(&f) == 0 && eliminate_block(&f) == 0);
    for (int32_t k = 0; noise > 0.0 && k < reduced.n; ++k)
        x[k] += noise * uniform(&seed, -1.0, 1.0);
    for (int32_t r = 0; noise > 0.0 && r < reduced.m; ++r)
        y[r] += noise * uniform(&seed, -1.0, 1.0);
    double zd[T_MAX], w[T_MAX];
    pf_derive_z(&reduced, PREFOS_PRIMAL_DUAL, x, y, NULL, zd);
    PreFOSProblem view;
    PreFOSCone cones[1];
    pf_model_view(&reduced, &view, cones);
    const double before = audit(&view, x, y, zd);
    double xo[T_MAX] = {0}, yo[T_MAX] = {0}, zo[T_MAX] = {0};
    for (int32_t k = 0; k < reduced.n; ++k) xo[col_of[k]] = x[k];
    for (int32_t r = 0; r < reduced.m; ++r) yo[row_of[r]] = y[r];
    if (reduced.R.rows > 0) pf_factor_point(&reduced.R, f.model.D, f.ws->h_R, x, w);
    PfRecoverState state = {PREFOS_PRIMAL_DUAL,           1e-9, xo, yo, zo,
                            reduced.R.rows > 0 ? w : NULL};
    CHECK(pf_replay(&f.tape, &state, false) == PF_OK);
    pf_derive_z(&f.model, PREFOS_PRIMAL_DUAL, xo, yo, NULL, zo);
    const double after = audit(&f.t.p, xo, yo, zo);
    *ratio = noise > 0.0 ? after / fmax(before, 1e-300) : 0.0;
    if (getenv("PF_TEST_VERBOSE"))
        printf("  seed %llu form %d noise %g: before %.3g after %.3g\n",
               (unsigned long long) seed, (int) form, noise, before, after);
    if (noise > 0.0)
        CHECK(after <= 8.0 * before + 1e-15);
    else
        CHECK(before < 1e-12 && after < 1e-11);
    pf_model_free(&reduced);
    free(col_of);
    free(row_of);
    close_fixture(&f);
    return 0;
}

static int planted(void)
{
    double ratio, largest = 0.0;
    for (uint64_t seed = 1; seed <= 100; ++seed)
        for (int form = FORM_LP; form <= FORM_FACTOR; ++form)
        {
            const uint64_t s = seed * 0x9E3779B97F4A7C15ull;
            CHECK(planted_case(s, (enum Form) form, 0.0, &ratio) == 0);
            CHECK(planted_case(s, (enum Form) form, 1e-7, &ratio) == 0);
            largest = fmax(largest, ratio);
        }
    printf("  planted: perturbed residuals grow at most %.2fx\n", largest);
    return 0;
}

/* ---- Through the public interface --------------------------------------- */

/* The DPKLO1 block in small through prefos_presolve: x4 to x7 are no pivots, so
 * elimination leaves them; one step of a pivot grows the problem, so the singleton
 * columns leave the pivots; the block takes all four rows. The reduced problem is x4
 * to x7 under Q = sum_r e_r e_r', whose minimizer inside the bounds is the planted
 * point; recovered, it passes the audit. */
static int through_api(void)
{
    TestProblem t;
    dpklo_problem(&t, dpk_x, dpk_y);
    for (int preset = 0; preset < 2; ++preset)
    {
        PreFOSOptions *o = prefos_options_create(preset ? PREFOS_PRESET_FIRST_ORDER
                                                        : PREFOS_PRESET_IPM);
        PreFOSPresolver *p = NULL;
        CHECK(o && prefos_create(&t.p, o, &p) == PREFOS_OK);
        CHECK(prefos_presolve(p) == PREFOS_OK);
        double steps = 0.0;
        CHECK(prefos_stat(p, "block_elimination.steps", &steps) == PREFOS_OK &&
              steps == 1);
        const PreFOSProblem *r = prefos_reduced(p);
        CHECK(r && r->A.rows == 0 && r->n == 4 && r->Q.nnz == 10);
        double xr[T_MAX], zr[T_MAX] = {0};
        for (int32_t k = 0; k < r->n; ++k) xr[k] = dpk_x[4 + k];
        double x[T_MAX], y[T_MAX], z[T_MAX];
        const PreFOSRequest request = {PREFOS_PRIMAL_DUAL, false, 1e-9};
        const PreFOSPointView view = {xr, NULL, zr, NULL};
        PreFOSPoint out = {x, y, z, NULL};
        CHECK(prefos_recover(p, &request, &view, &out) == PREFOS_OK);
        CHECK(audit(&t.p, x, y, z) < 1e-12);
        CHECK(test_kkt(&t.p, x, y, z) < 1e-12);
        for (int32_t k = 0; k < 8; ++k) CHECK(fabs(x[k] - dpk_x[k]) < 1e-12);
        for (int32_t r4 = 0; r4 < 4; ++r4) CHECK(fabs(y[r4] - dpk_y[r4]) < 1e-12);
        prefos_free(p);
        prefos_options_free(o);
    }
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(dependent_members, failures);
    RUN(hessian_bound, failures);
    RUN(hessian_option, failures);
    RUN(factor_bound, failures);
    RUN(tiny_entries, failures);
    RUN(exact_count, failures);
    RUN(no_single_step, failures);
    RUN(rule_block, failures);
    RUN(rule_left_out, failures);
    RUN(rule_strict, failures);
    RUN(rule_independent, failures);
    RUN(planted, failures);
    RUN(through_api, failures);
    return failures != 0;
}
