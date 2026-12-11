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

/* Places a primal-dual point of the current workspace, in reduced numbering, at its
 * workspace indices, replays the tape and derives z; returns the KKT violation of
 * the recovered point on the original problem. */
static double recover(Fixture *f, const double *x, const double *y, const double *z)
{
    PfModel reduced;
    int32_t *col_of, *row_of;
    if (pf_ws_emit(f->ws, &reduced, &col_of, &row_of) != PF_OK) return INFINITY;
    memset(f->x, 0, sizeof(f->x));
    memset(f->y, 0, sizeof(f->y));
    memset(f->z, 0, sizeof(f->z));
    for (int32_t k = 0; k < reduced.n; ++k)
    {
        f->x[col_of[k]] = x[k];
        f->z[col_of[k]] = z[k];
    }
    for (int32_t r = 0; r < reduced.m; ++r) f->y[row_of[r]] = y[r];
    PfRecoverState state = {PREFOS_PRIMAL_DUAL, 1e-9, f->x, f->y, f->z};
    const PfStatus status = pf_replay(&f->tape, &state, false);
    pf_derive_z(&f->model, PREFOS_PRIMAL_DUAL, f->x, f->y, NULL, f->z);
    pf_model_free(&reduced);
    free(col_of);
    free(row_of);
    return status == PF_OK ? test_kkt(&f->t.p, f->x, f->y, f->z) : INFINITY;
}

/* nnz(A) + nnz(upper triangle of Q): what a fill limit bounds. */
static int64_t size_of(const PfWorkspace *ws)
{
    int64_t diagonal = 0;
    for (int32_t j = 0; j < ws->Q.rows; ++j) diagonal += pf_ws_quad(ws, j, j) != 0.0;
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
    PfWorkspace *ws = f.ws;
    /* x0 = 4 - 3 x1: Q11 += 2 (-3)(-2) + 2 (-3)^2 = 30, c1 += (c0 + 2 * 4)(-3) + 4
     * (-2), c0 += c0 * 4 + 2 * 4^2 / 2. Q loses (0,0) and (0,1), A the row. */
    int64_t size = size_of(ws);
    CHECK(pf_substitute(ws, 0, 0, 0) == PF_OK && pf_ws_check(ws));
    CHECK(size_of(ws) == size - 4 && pf_ws_quad(ws, 1, 1) == 34.0);
    CHECK(ws->c[1] == -7.5 + (-1.0 + 8.0) * -3.0 - 8.0 &&
          ws->c0 == 6.0 - 4.0 + 16.0);
    /* x1 = x4: Q44 += 34, Q24 = 2 is new, Q loses (1,1) and (1,2). */
    size = size_of(ws);
    CHECK(pf_substitute(ws, 1, 2, 0) == PF_OK && pf_ws_check(ws));
    CHECK(size_of(ws) == size - 3 && pf_ws_quad(ws, 4, 4) == 36.0);
    CHECK(pf_ws_quad(ws, 2, 4) == 2.0 && pf_ws_quad(ws, 4, 2) == 2.0);
    /* x3 = 2 x4 - x2: the block of e = (-1, 2) over (x2, x4) times Q33 = 2. */
    size = size_of(ws);
    CHECK(pf_substitute(ws, 3, 1, 0) == PF_OK && pf_ws_check(ws));
    CHECK(size_of(ws) == size - 4 && ws->live_rows == 0 && ws->live_cols == 2);
    CHECK(pf_ws_quad(ws, 2, 2) == 4.0 && pf_ws_quad(ws, 2, 4) == -2.0 &&
          pf_ws_quad(ws, 4, 4) == 44.0);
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
    CHECK(pf_substitute(f.ws, 2, 0, 0) == PF_REJECTED && pf_ws_check(f.ws));
    CHECK(size_of(f.ws) == size && f.tape.count == records && f.ws->live_cols == 3);
    CHECK(pf_substitute(f.ws, 2, 0, 1) == PF_OK && pf_ws_check(f.ws));
    CHECK(size_of(f.ws) == size + 1 && f.ws->Q.nnz == 4);
    CHECK(pf_ws_quad(f.ws, 0, 1) == 1.0 && pf_ws_quad(f.ws, 1, 1) == 1.0);
    CHECK((f.ws->col_tag[0] & PF_COL_IN_Q) && !pf_col_linear(f.ws->col_tag[1]));
    /* e_0 = 1: c_k += (1 + 1 * 1)(-1) = -2 for k = 0, 1; c0 += 1 + 1/2. */
    CHECK(f.ws->c[0] == -1.0 && f.ws->c[1] == -1.0 && f.ws->c0 == 1.5);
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
                const PfStatus status = pf_substitute(f.ws, j, row, INT32_MAX);
                const int64_t fill = size_of(f.ws) - before;
                CHECK(pf_ws_check(f.ws));
                close_fixture(&f);
                if (status != PF_OK) continue;
                ++tried;
                grew += fill > 0;
                shrank += fill < 0;
                random_problem(&f.t, seed);
                CHECK(open_fixture(&f) == 0);
                CHECK(pf_substitute(f.ws, j, row, (int32_t) fill - 1) ==
                      PF_REJECTED);
                CHECK(size_of(f.ws) == before && f.tape.count == 0 &&
                      pf_ws_check(f.ws));
                CHECK(pf_substitute(f.ws, j, row, (int32_t) fill) == PF_OK);
                CHECK(size_of(f.ws) == before + fill && pf_ws_check(f.ws));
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
        pf_changes_subscribe(&f.ws->changes, PF_CHANGE(PF_COL_LOCKS));
    CHECK(locks >= 0 && !pf_col_linear(f.ws->col_tag[1]));
    PfIntVec rows = {0}, cols = {0};
    pf_changes_take(&f.ws->changes, locks, &rows, &cols);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(f.ws->Q.nnz == 0 && pf_col_linear(f.ws->col_tag[1]));
    pf_changes_take(&f.ws->changes, locks, &rows, &cols);
    bool reported = false;
    for (int64_t k = 0; k < cols.count; ++k)
        reported = reported || cols.data[k] == 1;
    CHECK(reported);
    pf_int_free(&rows);
    pf_int_free(&cols);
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
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(pf_ws_quad(f.ws, 1, 1) == 6.0 && f.ws->c[1] == 0.0 && f.ws->c0 == -2.0);
    CHECK(f.ws->col_lo[1] == -1.0 && f.ws->col_hi[1] == 0.5);
    const double x[] = {0}, y[] = {0}, z[] = {0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.x[0] == 1.0 && f.y[0] == 1.0);
    close_fixture(&f);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(hs51_by_hand, failures);
    RUN(fill_limit, failures);
    RUN(fill_exact, failures);
    RUN(cancellation, failures);
    RUN(gradient_dual, failures);
    return failures != 0;
}
