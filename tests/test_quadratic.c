/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Substitution in the quadratic terms (design §7): the update of Q, its fill count
 * against the limit, cancellations, and recovery through the gradient of the
 * substituted column. */

#include "primitives/primitives.h"
#include "recover/recover.h"
#include "support.h"
#include "test.h"

#include <stdlib.h>

/* ---- Fixture ------------------------------------------------------------ */

typedef struct
{
    TestProblem t;
    SpModel model;
    SpTape tape;
    SpWorkspace *ws;
    double x[T_MAX], y[T_MAX], z[T_MAX];
} Fixture;

static int open_fixture(Fixture *f)
{
    const SpNumerics nm = sp_numerics_default();
    memset(&f->tape, 0, sizeof(f->tape));
    CHECK(sp_model_copy(&f->model, &f->t.p) == SP_OK);
    CHECK(sp_ws_create(&f->ws, &f->model, &nm, &f->tape) == SP_OK);
    return 0;
}

static void close_fixture(Fixture *f)
{
    sp_ws_destroy(f->ws);
    sp_tape_free(&f->tape);
    sp_model_free(&f->model);
}

/* Places a primal-dual point of the current workspace, in reduced numbering, at its
 * workspace indices, replays the tape, with w = D(Rx + h_R) from the reduced point,
 * and derives z; returns the KKT violation of the recovered point on the original
 * problem. */
static double recover(Fixture *f, const double *x, const double *y, const double *z)
{
    SpModel reduced;
    int32_t *col_of, *row_of;
    if (sp_ws_emit(f->ws, &reduced, &col_of, &row_of) != SP_OK) return INFINITY;
    memset(f->x, 0, sizeof(f->x));
    memset(f->y, 0, sizeof(f->y));
    memset(f->z, 0, sizeof(f->z));
    for (int32_t k = 0; k < reduced.n; ++k)
    {
        f->x[col_of[k]] = x[k];
        f->z[col_of[k]] = z[k];
    }
    for (int32_t r = 0; r < reduced.m; ++r) f->y[row_of[r]] = y[r];
    double w[T_MAX];
    if (reduced.R.rows > 0)
        sp_factor_point(&reduced.R, f->model.D, f->ws->h_R, x, w);
    SpRecoverState state = {SPRUCE_PRIMAL_DUAL,           1e-9, f->x, f->y, f->z,
                            reduced.R.rows > 0 ? w : NULL};
    const SpStatus status = sp_replay(&f->tape, &state, false);
    sp_derive_z(&f->model, SPRUCE_PRIMAL_DUAL, f->x, f->y, NULL, f->z);
    sp_model_free(&reduced);
    free(col_of);
    free(row_of);
    return status == SP_OK ? test_kkt(&f->t.p, f->x, f->y, f->z) : INFINITY;
}

/* nnz(A) + nnz(upper triangle of Q): what a fill limit bounds. */
static int64_t size_of(const SpWorkspace *ws)
{
    int64_t diagonal = 0;
    for (int32_t j = 0; j < ws->Q.rows; ++j) diagonal += sp_ws_quad(ws, j, j) != 0.0;
    return ws->A.nnz + (ws->Q.nnz + diagonal) / 2;
}

/* ---- HS51 by hand ------------------------------------------------------- */

/* Maros-Meszaros HS51, which the doubleton and singleton substitutions close:
 *   min (x0 - x1)^2 + (x1 + x2 - 2)^2 + (x3 - 1)^2 + (x4 - 1)^2
 *   s.t. x0 + 3 x1 = 4,  x2 + x3 - 2 x4 = 0,  x1 - x4 = 0,  x free.
 * Q has (0,0) 2, (0,1) -2, (1,1) 4, (1,2) 2, (2,2) 2, (3,3) 2, (4,4) 2; c = (0, -4,
 * -4, -2, -2), c0 = 6. The optimum is x = 1, with zero multipliers; the costs are
 * shifted by A'y for y = (1, -2, 0.5) so that the multipliers are not trivial. */
static void hs51(TestProblem *t)
{
    const double A[] = {1, 3, 0, 0, 0, 0, 0, 1, 1, -2, 0, 1, 0, 0, -1};
    const double rl[] = {4, 0, 0}, ru[] = {4, 0, 0};
    const double cl[] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    const double cu[] = {INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
    /* c - A'y for y = (1, -2, 0.5) */
    const double c[] = {0 - 1, -4 - 3 - 0.5, -4 + 2, -2 + 2, -2 - 4 + 0.5};
    test_problem(t, 3, 5, A, rl, ru, cl, cu, c);
    const double Q[] = {2, -2, 0, 0, 0, -2, 4, 2, 0, 0, 0, 2, 2,
                        0, 0,  0, 0, 0, 2,  0, 0, 0, 0, 0, 2};
    test_quadratic(t, Q);
    t->p.c0 = 6.0;
}

static int hs51_by_hand(void)
{
    Fixture f;
    hs51(&f.t);
    CHECK(open_fixture(&f) == 0);
    SpWorkspace *ws = f.ws;
    /* x0 = 4 - 3 x1: Q11 += 2 (-3)(-2) + 2 (-3)^2 = 30, c1 += (c0 + 2 * 4)(-3) + 4
     * (-2), c0 += c0 * 4 + 2 * 4^2 / 2. Q loses (0,0) and (0,1), A the row. */
    int64_t size = size_of(ws);
    CHECK(sp_substitute(ws, 0, 0, 0) == SP_OK && sp_ws_check(ws));
    CHECK(size_of(ws) == size - 4 && sp_ws_quad(ws, 1, 1) == 34.0);
    CHECK(ws->c[1] == -7.5 + (-1.0 + 8.0) * -3.0 - 8.0 &&
          ws->c0 == 6.0 - 4.0 + 16.0);
    /* x1 = x4: Q44 += 34, Q24 = 2 is new, Q loses (1,1) and (1,2). */
    size = size_of(ws);
    CHECK(sp_substitute(ws, 1, 2, 0) == SP_OK && sp_ws_check(ws));
    CHECK(size_of(ws) == size - 3 && sp_ws_quad(ws, 4, 4) == 36.0);
    CHECK(sp_ws_quad(ws, 2, 4) == 2.0 && sp_ws_quad(ws, 4, 2) == 2.0);
    /* x3 = 2 x4 - x2: the block of e = (-1, 2) over (x2, x4) times Q33 = 2. */
    size = size_of(ws);
    CHECK(sp_substitute(ws, 3, 1, 0) == SP_OK && sp_ws_check(ws));
    CHECK(size_of(ws) == size - 4 && ws->live_rows == 0 && ws->live_cols == 2);
    CHECK(sp_ws_quad(ws, 2, 2) == 4.0 && sp_ws_quad(ws, 2, 4) == -2.0 &&
          sp_ws_quad(ws, 4, 4) == 44.0);
    /* Reduced: min [x2 x4] [[4, -2], [-2, 44]] [x2 x4]' / 2 + c'x: at x = 1 the
     * gradient vanishes. */
    CHECK(fabs(4.0 - 2.0 + ws->c[2]) < 1e-12 &&
          fabs(-2.0 + 44.0 + ws->c[4]) < 1e-12);
    const double x[] = {1, 1}, none[] = {0, 0};
    CHECK(recover(&f, x, none, none) < 1e-12);
    for (int32_t j = 0; j < 5; ++j) CHECK(fabs(f.x[j] - 1.0) < 1e-12);
    CHECK(fabs(f.y[0] - 1.0) < 1e-12 && fabs(f.y[1] + 2.0) < 1e-12 &&
          fabs(f.y[2] - 0.5) < 1e-12);
    close_fixture(&f);
    return 0;
}

/* ---- Fill --------------------------------------------------------------- */

/* A bounded singleton column with a diagonal term: x0 + x1 + x2 = 1, x2 in [0, 5],
 * Q22 = 1. Its row stays (one entry less), and Q gains the block of e = (-1, -1)
 * over (x0, x1), three entries for the one it loses: fill +1. */
static int fill_limit(void)
{
    Fixture f;
    const double A[] = {1, 1, 1};
    const double rl[] = {1}, ru[] = {1};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 5}, c[] = {1, 1, 1};
    test_problem(&f.t, 1, 3, A, rl, ru, cl, cu, c);
    const double Q[9] = {[8] = 1.0};
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    const int64_t size = size_of(f.ws), records = f.tape.count;
    CHECK(sp_substitute(f.ws, 2, 0, 0) == SP_REJECTED && sp_ws_check(f.ws));
    CHECK(size_of(f.ws) == size && f.tape.count == records && f.ws->live_cols == 3);
    CHECK(sp_substitute(f.ws, 2, 0, 1) == SP_OK && sp_ws_check(f.ws));
    CHECK(size_of(f.ws) == size + 1 && f.ws->Q.nnz == 4);
    CHECK(sp_ws_quad(f.ws, 0, 1) == 1.0 && sp_ws_quad(f.ws, 1, 1) == 1.0);
    CHECK((f.ws->col_tag[0] & SP_COL_IN_Q) && !sp_col_linear(f.ws->col_tag[1]));
    /* e_0 = 1: c_k += (1 + 1 * 1)(-1) = -2 for k = 0, 1; c0 += 1 + 1/2. */
    CHECK(f.ws->c[0] == -1.0 && f.ws->c[1] == -1.0 && f.ws->c0 == 1.5);
    close_fixture(&f);
    return 0;
}

/* The reduced Hessian T'HT grows by up to (1 + max |a_k / a_j|)^2: x0 + 8 x1 = 1
 * with x0 in Q would multiply Q00 by 64 into Q11 (81 > growth) and is refused; x1,
 * whose substitution coefficient is 1/8, goes. Without Q, x0, a singleton column,
 * would pass: no other row receives the row. */
static int hessian_growth(void)
{
    Fixture f;
    const double A[] = {1, 8};
    const double rl[] = {1}, ru[] = {1};
    const double cl[] = {-INFINITY, -INFINITY}, cu[] = {INFINITY, INFINITY};
    const double c[] = {0, 1};
    test_problem(&f.t, 1, 2, A, rl, ru, cl, cu, c);
    const double Q[] = {1, 0, 0, 0};
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    CHECK(sp_substitute(f.ws, 0, 0, INT32_MAX) == SP_REJECTED && f.tape.count == 0);
    CHECK(sp_substitute(f.ws, 1, 0, 0) == SP_OK && sp_ws_check(f.ws));
    CHECK(sp_ws_quad(f.ws, 0, 0) == 1.0 && f.ws->c[0] == -0.125);
    close_fixture(&f);
    return 0;
}

/* A deterministic generator for the exactness test. */
static uint64_t next(uint64_t *state)
{
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    return *state;
}

static double pick(uint64_t *state, const double *values, int count)
{
    return values[next(state) % (uint64_t) count];
}

/* A random problem of 8 columns and 5 equality rows, with Q = F'F for a sparse F of
 * 4 rows: some pairs of columns share a term, some do not, and some entries of Q
 * cancel under a substitution. */
static void random_problem(TestProblem *t, uint64_t seed)
{
    enum
    {
        M = 5,
        N = 8,
        F_ROWS = 4
    };
    static const double values[] = {1, -1, 2, -2, 0.5};
    uint64_t state = seed * 2654435761u + 1;
    double A[M * N] = {0}, F[F_ROWS * N] = {0}, Q[N * N] = {0};
    for (int k = 0; k < M * N; ++k)
        if (next(&state) % 3 == 0) A[k] = pick(&state, values, 5);
    for (int k = 0; k < F_ROWS * N; ++k)
        if (next(&state) % 3 == 0) F[k] = pick(&state, values, 4);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            for (int r = 0; r < F_ROWS; ++r)
                Q[i * N + j] += F[r * N + i] * F[r * N + j];
    double rl[M], ru[M], cl[N], cu[N], c[N];
    for (int i = 0; i < M; ++i) rl[i] = ru[i] = (double) (next(&state) % 5);
    for (int j = 0; j < N; ++j)
    {
        const bool bounded = next(&state) % 2 == 0;
        cl[j] = bounded ? -10.0 : -INFINITY;
        cu[j] = bounded ? 10.0 : INFINITY;
        c[j] = pick(&state, values, 5);
    }
    test_problem(t, M, N, A, rl, ru, cl, cu, c);
    test_quadratic(t, Q);
}

/* The fill a substitution reports is the change it makes: on random problems, every
 * substitution the primitive accepts without a limit changes nnz(A) + nnz(upper Q)
 * by d, and on a fresh copy the limit d - 1 refuses it and leaves the workspace as
 * it was, while d accepts it. */
static int fill_exact(void)
{
    int tried = 0, grew = 0, shrank = 0;
    for (uint64_t seed = 1; seed <= 40; ++seed)
        for (int32_t j = 0; j < 8; ++j)
            for (int32_t row = 0; row < 5; ++row)
            {
                Fixture f;
                random_problem(&f.t, seed);
                CHECK(open_fixture(&f) == 0);
                const int64_t before = size_of(f.ws);
                const SpStatus status = sp_substitute(f.ws, j, row, INT32_MAX);
                const int64_t fill = size_of(f.ws) - before;
                CHECK(sp_ws_check(f.ws));
                close_fixture(&f);
                if (status != SP_OK) continue;
                ++tried;
                grew += fill > 0;
                shrank += fill < 0;
                random_problem(&f.t, seed);
                CHECK(open_fixture(&f) == 0);
                CHECK(sp_substitute(f.ws, j, row, (int32_t) fill - 1) ==
                      SP_REJECTED);
                CHECK(size_of(f.ws) == before && f.tape.count == 0 &&
                      sp_ws_check(f.ws));
                CHECK(sp_substitute(f.ws, j, row, (int32_t) fill) == SP_OK);
                CHECK(size_of(f.ws) == before + fill && sp_ws_check(f.ws));
                close_fixture(&f);
            }
    CHECK(tried > 400 && grew > 50 && shrank > 200);
    return 0;
}

/* ---- Cancellation and changes ------------------------------------------- */

/*   min (x0 - x1)^2 + x2  s.t.  x0 - x1 = 0,  x1 + x2 >= 1,  x2 >= 0.
 * Substituting x0 = x1 cancels Q11 = 2 - 2 - 2 + 2 exactly: x1 leaves Q, becomes
 * linear, and is reported as a change of locks. */
static int cancellation(void)
{
    Fixture f;
    const double A[] = {1, -1, 0, 0, 1, 1};
    const double rl[] = {0, 1}, ru[] = {0, INFINITY};
    const double cl[] = {-INFINITY, -INFINITY, 0}, cu[] = {INFINITY, INFINITY, 10};
    const double c[] = {0, 0, 1};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    const double Q[] = {2, -2, 0, -2, 2, 0, 0, 0, 0};
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    const int32_t locks =
        sp_changes_subscribe(&f.ws->changes, SP_CHANGE(SP_COL_LOCKS));
    CHECK(locks >= 0 && !sp_col_linear(f.ws->col_tag[1]));
    SpIntVec rows = {0}, cols = {0};
    sp_changes_take(&f.ws->changes, locks, &rows, &cols);
    CHECK(sp_substitute(f.ws, 0, 0, 0) == SP_OK && sp_ws_check(f.ws));
    CHECK(f.ws->Q.nnz == 0 && sp_col_linear(f.ws->col_tag[1]));
    sp_changes_take(&f.ws->changes, locks, &rows, &cols);
    bool reported = false;
    for (int64_t k = 0; k < cols.count; ++k)
        reported = reported || cols.data[k] == 1;
    CHECK(reported);
    sp_int_free(&rows);
    sp_int_free(&cols);
    /* Reduced: min x2 s.t. x1 + x2 >= 1, x2 >= 0, with x1 free and costless: x =
     * (1, 0), y = 0, z = (0, -1). */
    const double x[] = {1, 0}, y[] = {0}, z[] = {0, -1};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.x[0] == 1.0);
    close_fixture(&f);
    return 0;
}

/* The dual inverse takes y of the row from the stationarity of x_j with its
 * gradient c_j + Q_jj x_j + q'x. A bounded doubleton whose row moves the bounds:
 *   min x0^2 + x0 x1 + x1^2 - 3 x0  s.t.  x0 - x1 = 1,  x0 in [0, 1.5], x1 free.
 * x0 = 1 + x1: Q11 = 2 + 2 + 2 = 6, c1 = (-3 + 2)(1) + 1 = 0, c0 = -3 + 1, x1 in
 * [-1, 0.5]. Reduced: min 3 x1^2 - 2 over [-1, 0.5]: x1 = 0, z = 0; then x0 = 1, and
 * the row's y = -(g_0) = -(-3 + 2 + 0) = 1. */
static int gradient_dual(void)
{
    Fixture f;
    const double A[] = {1, -1};
    const double rl[] = {1}, ru[] = {1};
    const double cl[] = {0, -INFINITY}, cu[] = {1.5, INFINITY}, c[] = {-3, 0};
    test_problem(&f.t, 1, 2, A, rl, ru, cl, cu, c);
    const double Q[] = {2, 1, 1, 2};
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    CHECK(sp_substitute(f.ws, 0, 0, 0) == SP_OK && sp_ws_check(f.ws));
    CHECK(sp_ws_quad(f.ws, 1, 1) == 6.0 && f.ws->c[1] == 0.0 && f.ws->c0 == -2.0);
    CHECK(f.ws->col_lo[1] == -1.0 && f.ws->col_hi[1] == 0.5);
    const double x[] = {0}, y[] = {0}, z[] = {0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.x[0] == 1.0 && f.y[0] == 1.0);
    close_fixture(&f);
    return 0;
}

/* ---- Through the presolver -------------------------------------------- */

/* Solves M v = r in place for an n x n row-major M, with partial pivoting; false if
 * M is singular. */
static bool dense_solve(int n, double *M, double *r)
{
    for (int k = 0; k < n; ++k)
    {
        int best = k;
        for (int i = k + 1; i < n; ++i)
            if (fabs(M[i * n + k]) > fabs(M[best * n + k])) best = i;
        if (fabs(M[best * n + k]) < 1e-12) return false;
        for (int j = 0; j < n; ++j)
        {
            const double t = M[k * n + j];
            M[k * n + j] = M[best * n + j];
            M[best * n + j] = t;
        }
        const double t = r[k];
        r[k] = r[best];
        r[best] = t;
        for (int i = k + 1; i < n; ++i)
        {
            const double f = M[i * n + k] / M[k * n + k];
            for (int j = k; j < n; ++j) M[i * n + j] -= f * M[k * n + j];
            r[i] -= f * r[k];
        }
    }
    for (int k = n - 1; k >= 0; --k)
    {
        for (int j = k + 1; j < n; ++j) r[k] -= M[k * n + j] * r[j];
        r[k] /= M[k * n + k];
    }
    return true;
}

/* The KKT point of a reduced problem whose rows are equalities and whose columns
 * are free: [H A'; A 0] (x, y) = (-c, b), with H = Q + R'DR. */
static bool solve_reduced(const SpruceProblem *p, double *x, double *y)
{
    enum
    {
        K = 2 * T_MAX
    };
    const int n = p->n, m = p->A.rows, size = n + m;
    double M[K * K] = {0}, r[K] = {0};
    if (size > K) return false;
    for (int32_t i = 0; i < p->Q.rows; ++i)
        for (int64_t k = p->Q.row_start[i]; k < p->Q.row_start[i + 1]; ++k)
        {
            const int32_t j = p->Q.col[k];
            M[i * size + j] += p->Q.val[k];
            if (j != i) M[j * size + i] += p->Q.val[k];
        }
    for (int32_t t = 0; t < p->R.rows; ++t)
        for (int64_t a = p->R.row_start[t]; a < p->R.row_start[t + 1]; ++a)
            for (int64_t b = p->R.row_start[t]; b < p->R.row_start[t + 1]; ++b)
                M[p->R.col[a] * size + p->R.col[b]] +=
                    p->R.val[a] * p->D[t] * p->R.val[b];
    for (int32_t i = 0; i < m; ++i)
    {
        if (p->row_lower[i] != p->row_upper[i]) return false;
        for (int64_t k = p->A.row_start[i]; k < p->A.row_start[i + 1]; ++k)
        {
            M[(n + i) * size + p->A.col[k]] = p->A.val[k];
            M[p->A.col[k] * size + n + i] = p->A.val[k];
        }
        r[n + i] = p->row_lower[i];
    }
    for (int32_t j = 0; j < n; ++j)
    {
        if (isfinite(p->col_lower[j]) || isfinite(p->col_upper[j])) return false;
        r[j] = -p->c[j];
    }
    if (!dense_solve(size, M, r)) return false;
    memcpy(x, r, (size_t) n * sizeof(double));
    memcpy(y, r + n, (size_t) m * sizeof(double));
    return true;
}

/* Presolves, solves the reduced problem (equality rows, free columns), recovers a
 * primal-dual point and measures it on the original problem with the library's
 * own evaluation. Returns the largest measure, or infinity. */
static double presolve_and_recover(const SpruceProblem *problem, SprucePreset preset,
                                   double *x, int32_t *reduced_cols)
{
    SpruceOptions *o = spruce_options_create(preset);
    SprucePresolver *p = NULL;
    double worst = INFINITY;
    if (!o || spruce_create(problem, o, &p) != SPRUCE_OK ||
        spruce_presolve(p) != SPRUCE_OK)
        goto done;
    const SpruceProblem *reduced = spruce_reduced(p);
    double xr[T_MAX], yr[T_MAX], zr[T_MAX] = {0};
    if (!solve_reduced(reduced, xr, yr)) goto done;
    *reduced_cols = reduced->n;
    double y[T_MAX], z[T_MAX];
    const SprucePointView view = {xr, yr, zr, NULL};
    SprucePoint original = {x, y, z, NULL};
    const SpruceRequest request = {SPRUCE_PRIMAL_DUAL, 0, 1e-9};
    if (spruce_recover(p, &request, &view, &original) != SPRUCE_OK) goto done;
    const SprucePointView point = {x, y, z, NULL};
    SpruceResiduals res;
    if (spruce_evaluate(problem, SPRUCE_PRIMAL_DUAL, &point, &res) != SPRUCE_OK)
        goto done;
    worst = fmax(fmax(res.primal_residual, res.dual_residual),
                 fmax(res.dual_cone_residual, res.complementarity));
    worst = fmax(worst, res.objective_gap);
done:
    spruce_free(p);
    spruce_options_free(o);
    return worst;
}

/* HS51 through the rules: the doubleton and singleton substitutions leave two
 * columns, no row, and three entries of Q, as PreFOS v1 does. */
static int hs51_presolved(void)
{
    TestProblem t;
    hs51(&t);
    for (int preset = 0; preset < 2; ++preset)
    {
        SpruceOptions *o = spruce_options_create((SprucePreset) preset);
        SprucePresolver *p = NULL;
        CHECK(spruce_create(&t.p, o, &p) == SPRUCE_OK);
        spruce_options_free(o);
        CHECK(spruce_presolve(p) == SPRUCE_OK);
        const SpruceProblem *reduced = spruce_reduced(p);
        CHECK(reduced->n == 2 && reduced->A.rows == 0 && reduced->Q.nnz == 3);
        spruce_free(p);
        double x[T_MAX];
        int32_t cols = -1;
        CHECK(presolve_and_recover(&t.p, (SprucePreset) preset, x, &cols) < 1e-9);
        for (int32_t j = 0; j < 5; ++j) CHECK(fabs(x[j] - 1.0) < 1e-9);
    }
    return 0;
}

enum PlantedForm
{
    PLANTED_Q,          /* Q = H */
    PLANTED_FACTOR,     /* Q = I, R = F, D > 0 */
    PLANTED_INDEFINITE, /* Q = sI, R = F, D of both signs */
};

/* Random QPs with a planted KKT point: 10 free columns, a positive definite Hessian
 * H = Q + F'DF, and 6 equality rows, two of them doubletons. In the Q form, Q = H is
 * dense, so every substitution finds its pairs of Q present and the limit of zero
 * holds; in the factor form, R = F carries the substitutions and h_R their
 * constants, and Q = I refuses the substitutions whose e e' block would fill it.
 * With D of both signs, Q = sI and s exceeds by one the Gershgorin bound of F'|D-|F,
 * so H stays positive definite. The reduced problem keeps equality rows and free
 * columns, solved by a dense KKT system, and the recovered point must be the
 * planted one. */
static void planted(TestProblem *t, uint64_t seed, enum PlantedForm form,
                    double *x_star)
{
    enum
    {
        M = 6,
        N = 10,
        F_ROWS = 5
    };
    static const double values[] = {1, -1, 2, -2, 0.5, -0.5, 3};
    uint64_t state = seed * 0x9e3779b97f4a7c15u + 7;
    double A[M * N] = {0}, F[N * N] = {0}, Q[N * N] = {0}, y[M], b[M];
    for (int i = 0; i < M; ++i)
    {
        const int width = i < 2 ? 2 : 3 + (int) (next(&state) % 2);
        for (int k = 0; k < width; ++k)
            A[i * N + (int) (next(&state) % N)] = pick(&state, values, 7);
    }
    for (int k = 0; k < N * N; ++k)
        if (next(&state) % 4 == 0) F[k] = pick(&state, values, 6);
    /* H = sI + F'DF: in Q, or as Q = sI and the factor term R = F (its first F_ROWS
     * rows), D. */
    static const double positive[F_ROWS] = {1, 2, 0.5, 1, 3};
    static const double mixed[F_ROWS] = {1, -0.5, 0.5, -2, 3};
    const bool factor = form != PLANTED_Q;
    const double *D = form == PLANTED_INDEFINITE ? mixed : positive;
    const int f_rows = factor ? F_ROWS : N;
    double s = 1.0, H[N * N] = {0};
    for (int i = 0; i < N && form == PLANTED_INDEFINITE; ++i)
    {
        double row = 0.0;
        for (int j = 0; j < N; ++j)
        {
            double entry = 0.0;
            for (int r = 0; r < F_ROWS; ++r)
                if (D[r] < 0.0) entry -= F[r * N + i] * D[r] * F[r * N + j];
            row += fabs(entry);
        }
        s = row + 1.0 > s ? row + 1.0 : s;
    }
    for (int i = 0; i < N; ++i)
    {
        Q[i * N + i] = H[i * N + i] = s;
        for (int j = 0; j < N; ++j)
            for (int r = 0; r < f_rows; ++r)
                H[i * N + j] += F[r * N + i] * (factor ? D[r] : 1.0) * F[r * N + j];
    }
    if (!factor) memcpy(Q, H, sizeof(H));
    double cl[N], cu[N], c[N];
    for (int j = 0; j < N; ++j)
    {
        x_star[j] = pick(&state, values, 7);
        cl[j] = -INFINITY;
        cu[j] = INFINITY;
    }
    for (int i = 0; i < M; ++i)
    {
        y[i] = pick(&state, values, 7);
        b[i] = 0.0;
        for (int j = 0; j < N; ++j) b[i] += A[i * N + j] * x_star[j];
    }
    for (int j = 0; j < N; ++j)
    {
        c[j] = 0.0;
        for (int k = 0; k < N; ++k) c[j] -= H[j * N + k] * x_star[k];
        for (int i = 0; i < M; ++i) c[j] -= A[i * N + j] * y[i];
    }
    test_problem(t, M, N, A, b, b, cl, cu, c);
    test_quadratic(t, Q);
    if (factor) test_factor(t, F_ROWS, F, D);
}

static int planted_qps(void)
{
    int reduced = 0;
    for (uint64_t seed = 1; seed <= 30; ++seed)
        for (int preset = 0; preset < 2; ++preset)
        {
            TestProblem t;
            double x_star[T_MAX], x[T_MAX];
            planted(&t, seed, PLANTED_Q, x_star);
            int32_t cols = -1;
            CHECK(presolve_and_recover(&t.p, (SprucePreset) preset, x, &cols) <
                  1e-9);
            for (int32_t j = 0; j < t.p.n; ++j) CHECK(fabs(x[j] - x_star[j]) < 1e-8);
            reduced += cols < t.p.n;
        }
    CHECK(reduced >= 40);
    return 0;
}

/* Columns in no row with only a diagonal term go to the minimizer of q x^2 / 2 + c x
 * over their bounds: x0 to -c / q = 2 inside [0, 5], x1 to its bound 0 (-c / q =
 * -5). x2 >= 1 is a singleton row. Everything goes; c0 = (4 - 8) + 0 + 1. */
static int empty_quadratic(void)
{
    TestProblem t;
    const double A[] = {0, 0, 1};
    const double rl[] = {1}, ru[] = {INFINITY};
    const double cl[] = {0, 0, 0}, cu[] = {5, 3, 10}, c[] = {-4, 10, 1};
    test_problem(&t, 1, 3, A, rl, ru, cl, cu, c);
    const double Q[] = {2, 0, 0, 0, 2, 0, 0, 0, 0};
    test_quadratic(&t, Q);
    SprucePresolver *p = NULL;
    CHECK(spruce_create(&t.p, NULL, &p) == SPRUCE_OK);
    CHECK(spruce_presolve(p) == SPRUCE_OK);
    const SpruceProblem *reduced = spruce_reduced(p);
    CHECK(reduced->n == 0 && reduced->A.rows == 0 && reduced->c0 == -3.0);
    double x[3], y[1], z[3];
    const SprucePointView none = {NULL, NULL, NULL, NULL};
    SprucePoint original = {x, y, z, NULL};
    const SpruceRequest request = {SPRUCE_PRIMAL_DUAL, 0, 1e-9};
    CHECK(spruce_recover(p, &request, &none, &original) == SPRUCE_OK);
    CHECK(x[0] == 2.0 && x[1] == 0.0 && x[2] == 1.0);
    CHECK(z[0] == 0.0 && z[1] == -10.0 && test_kkt(&t.p, x, y, z) == 0.0);
    spruce_free(p);
    return 0;
}

/* ---- The factor term ---------------------------------------------------- */

/*   min (Rx)'D(Rx) / 2 + x0 + x1 + x2,  R = [1 1 0; 0 1 2],  D = (2, 1),
 * x0, x2 free, x1 = 3. Fixing x1 puts 3 r = (3, 3) into h_R; emission folds it:
 * c += R'D h = (6, 6) over x0, x2, c0 += 3 + (2 * 9 + 9) / 2. Reduced: min x0^2 +
 * 2 x2^2 + 7 x0 + 7 x2 + 16.5, at x0 = -3.5, x2 = -1.75. */
static int factor_offset(void)
{
    Fixture f;
    const double A[] = {1, 0, 1};
    const double rl[] = {-INFINITY}, ru[] = {INFINITY};
    const double cl[] = {-INFINITY, 3, -INFINITY}, cu[] = {INFINITY, 3, INFINITY};
    const double c[] = {1, 1, 1};
    test_problem(&f.t, 1, 3, A, rl, ru, cl, cu, c);
    const double R[] = {1, 1, 0, 0, 1, 2}, D[] = {2, 1};
    test_factor(&f.t, 2, R, D);
    CHECK(open_fixture(&f) == 0);
    CHECK((f.ws->col_tag[1] & SP_COL_IN_R) && !sp_col_linear(f.ws->col_tag[0]));
    CHECK(sp_fix(f.ws, 1, 3.0, SP_FIX_BOUNDS) == SP_OK && sp_ws_check(f.ws));
    CHECK(f.ws->h_R[0] == 3.0 && f.ws->h_R[1] == 3.0 && f.ws->R.nnz == 2);
    SpModel reduced;
    int32_t *col_of, *row_of;
    CHECK(sp_ws_emit(f.ws, &reduced, &col_of, &row_of) == SP_OK);
    CHECK(reduced.n == 2 && reduced.R.rows == 2 && reduced.R.nnz == 2);
    CHECK(reduced.R.val[0] == 1.0 && reduced.R.col[1] == 1 &&
          reduced.R.val[1] == 2.0);
    CHECK(reduced.c[0] == 7.0 && reduced.c[1] == 7.0 && reduced.c0 == 16.5);
    CHECK(reduced.D[0] == 2.0 && reduced.D[1] == 1.0);
    sp_model_free(&reduced);
    free(col_of);
    free(row_of);
    /* The free row is kept; its multiplier is zero. z1 = -(1 + r'w), with w = D(Rx
     * + h) = (2 (-3.5 + 3), -3.5 + 3) = (-1, -0.5). */
    const double x[] = {-3.5, -1.75}, y[] = {0}, z[] = {0, 0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.x[1] == 3.0 && f.z[1] == 0.5);
    close_fixture(&f);
    return 0;
}

/* Substitution through a column of R: x0 - x1 = 1 with R = [1 0 1; 2 1 0], D = 1,
 * x free, c = (0, 0, 1). x0 = 1 + x1: R += r e' with r = (1, 2), e = (1 over x1):
 * R = [1 1; 3 0] over (x1, x2), h_R = e_0 r = (1, 2). The fill limit of zero holds:
 * A loses the row; R, which grows by one entry, does not count. Reduced: min ((x1 +
 * x2 + 1)^2 + (3 x1 + 2)^2) / 2 + x2, at x1 = -5/9, x2 = -13/9. */
static int factor_substitution(void)
{
    Fixture f;
    const double A[] = {1, -1, 0};
    const double rl[] = {1}, ru[] = {1};
    const double cl[] = {-INFINITY, -INFINITY, -INFINITY};
    const double cu[] = {INFINITY, INFINITY, INFINITY}, c[] = {0, 0, 1};
    test_problem(&f.t, 1, 3, A, rl, ru, cl, cu, c);
    const double R[] = {1, 0, 1, 2, 1, 0}, D[] = {1, 1};
    test_factor(&f.t, 2, R, D);
    CHECK(open_fixture(&f) == 0);
    CHECK(sp_substitute(f.ws, 0, 0, 0) == SP_OK && sp_ws_check(f.ws));
    CHECK(f.ws->R.nnz == 3 && f.ws->h_R[0] == 1.0 && f.ws->h_R[1] == 2.0);
    const SpMatrix *Rw = &f.ws->R;
    CHECK(sp_matrix_find(Rw, &f.ws->RT, 0, 1) >= 0 && sp_matrix_len(Rw, 1) == 1);
    CHECK(Rw->val[sp_matrix_find(Rw, &f.ws->RT, 1, 1)] == 3.0);
    CHECK((f.ws->col_tag[1] & SP_COL_IN_R) && f.ws->c0 == 0.0);
    const double x[] = {-5.0 / 9.0, -13.0 / 9.0}, none[] = {0, 0};
    CHECK(recover(&f, x, none, none) < 1e-12);
    CHECK(fabs(f.x[0] - 4.0 / 9.0) < 1e-15 && fabs(f.y[0] - 1.0 / 3.0) < 1e-12);
    close_fixture(&f);
    return 0;
}

/* The columns EXHAUSTIVE elimination removes from a problem. */
static double elimination_steps(const SpruceProblem *problem, SprucePreset preset)
{
    SpruceOptions *o = spruce_options_create(preset);
    SprucePresolver *p = NULL;
    double steps = -1.0;
    if (o && spruce_create(problem, o, &p) == SPRUCE_OK &&
        spruce_presolve(p) == SPRUCE_OK)
        spruce_stat(p, "elimination.steps", &steps);
    spruce_free(p);
    spruce_options_free(o);
    return steps;
}

static int planted_factor(enum PlantedForm form)
{
    int reduced = 0;
    double eliminated = 0.0;
    for (uint64_t seed = 1; seed <= 30; ++seed)
        for (int preset = 0; preset < 2; ++preset)
        {
            TestProblem t;
            double x_star[T_MAX], x[T_MAX];
            planted(&t, seed, form, x_star);
            int32_t cols = -1;
            CHECK(presolve_and_recover(&t.p, (SprucePreset) preset, x, &cols) <
                  1e-9);
            for (int32_t j = 0; j < t.p.n; ++j) CHECK(fabs(x[j] - x_star[j]) < 1e-8);
            reduced += cols < t.p.n;
            const double steps = elimination_steps(&t.p, (SprucePreset) preset);
            CHECK(steps >= 0.0);
            eliminated += steps;
        }
    CHECK(reduced >= 40);
    if (getenv("SP_TEST_VERBOSE"))
        printf("  planted form %d: %g eliminations\n", (int) form, eliminated);
    CHECK(eliminated > 0.0); /* the Q + R'DR form reaches EXHAUSTIVE elimination */
    return 0;
}

static int planted_factor_qps(void)
{
    return planted_factor(PLANTED_FACTOR);
}

/* D of both signs: no reduction reads its sign. */
static int planted_indefinite_qps(void)
{
    return planted_factor(PLANTED_INDEFINITE);
}

int main(void)
{
    int failures = 0;
    RUN(hs51_by_hand, failures);
    RUN(fill_limit, failures);
    RUN(hessian_growth, failures);
    RUN(fill_exact, failures);
    RUN(cancellation, failures);
    RUN(gradient_dual, failures);
    RUN(hs51_presolved, failures);
    RUN(planted_qps, failures);
    RUN(empty_quadratic, failures);
    RUN(factor_offset, failures);
    RUN(factor_substitution, failures);
    RUN(planted_factor_qps, failures);
    RUN(planted_indefinite_qps, failures);
    return failures != 0;
}
