/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The project primitive and the projection rule. Hand cases: the projection is
 * applied, the reduced problem is solved by hand (the hand solution is checked on
 * the reduced problem), and the recovered point must satisfy the KKT or certificate
 * conditions of the original problem. Planted cases: random problems whose reduced
 * problem gets a planted KKT point, exact and perturbed, audited on the original
 * problem by prefos_evaluate. Rejections must leave the workspace as it was. */

#include "certificates.h"
#include "primitives/primitives.h"
#include "recover/recover.h"
#include "schedule/rule.h"
#include "test.h"

#include <stdlib.h>

/* Rows of the workspace, generated ones included. */
#define ROWS 64

/* No limit on fill, rows or pairs: for the cases that test the inverse. */
#define ANY 1000

typedef struct
{
    TestProblem t;
    PfModel model;
    PfTape tape;
    PfWorkspace *ws;
    double x[T_MAX], y[ROWS], z[T_MAX];
    double reduced_kkt; /* of the hand solution on the reduced problem */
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

/* Places a point of the reduced problem, in reduced numbering, at its workspace
 * indices, replays the tape and derives z on the original problem. The KKT
 * violation of a primal-dual point on the reduced problem goes to reduced_kkt. */
static PfStatus replay(Fixture *f, PreFOSRecovery kind, const double *x,
                       const double *y, const double *z)
{
    PfModel reduced;
    int32_t *col_of, *row_of;
    if (pf_ws_emit(f->ws, &reduced, &col_of, &row_of) != PF_OK) return PF_NO_MEMORY;
    PreFOSProblem view;
    PreFOSCone cones[1];
    pf_model_view(&reduced, &view, cones);
    f->reduced_kkt = kind == PREFOS_PRIMAL_DUAL ? test_kkt(&view, x, y, z) : 0.0;
    memset(f->x, 0, sizeof(f->x));
    memset(f->y, 0, sizeof(f->y));
    memset(f->z, 0, sizeof(f->z));
    for (int32_t k = 0; k < reduced.n; ++k)
    {
        if (x) f->x[col_of[k]] = x[k];
        if (z) f->z[col_of[k]] = z[k];
    }
    for (int32_t r = 0; y && r < reduced.m; ++r) f->y[row_of[r]] = y[r];
    PfRecoverState state = {kind, 1e-9, f->x, f->y, f->z};
    const PfStatus status = pf_replay(&f->tape, &state, false);
    if (kind == PREFOS_PRIMAL_DUAL || kind == PREFOS_FARKAS)
        pf_derive_z(&f->model, kind, f->x, f->y, NULL, f->z);
    pf_model_free(&reduced);
    free(col_of);
    free(row_of);
    return status;
}

static double recover(Fixture *f, const double *x, const double *y, const double *z)
{
    return replay(f, PREFOS_PRIMAL_DUAL, x, y, z) == PF_OK
               ? test_kkt(&f->t.p, f->x, f->y, f->z)
               : INFINITY;
}

typedef struct
{
    int64_t records, nnz, size;
    int32_t rows, cols, m;
} Snapshot;

static Snapshot snapshot(const Fixture *f)
{
    const Snapshot s = {f->tape.count,    f->ws->A.nnz,     f->tape.size,
                        f->ws->live_rows, f->ws->live_cols, f->ws->m};
    return s;
}

static bool unchanged(const Fixture *f, Snapshot s)
{
    const Snapshot now = snapshot(f);
    return pf_ws_check(f->ws) && now.records == s.records && now.nnz == s.nnz &&
           now.size == s.size && now.rows == s.rows && now.cols == s.cols &&
           now.m == s.m;
}

/* Entry k of row i of the workspace, by column: the coefficient of column c. */
static double coef(const Fixture *f, int32_t i, int32_t c)
{
    return pf_ws_coef(f->ws, i, c);
}

/* ---- Hand cases --------------------------------------------------------- */

/* x2 free, bounded above by row 0 and below by row 1: one generated row.
 *   min -x0 - 2 x1  s.t.  x0 + x2 <= 4,  x1 - x2 <= 1,  x0, x1 in [0, 10]. */
static int two_rows(void)
{
    Fixture f;
    const double A[] = {1, 0, 1, 0, 1, -1};
    const double rl[] = {-INFINITY, -INFINITY}, ru[] = {4, 1};
    const double cl[] = {0, 0, -INFINITY}, cu[] = {10, 10, INFINITY};
    const double c[] = {-1, -2, 0};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_project(f.ws, 2, 0, 0, 1) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->m == 3 && f.ws->live_rows == 1);
    CHECK(!pf_ws_row_live(f.ws, 0) && !pf_ws_row_live(f.ws, 1) &&
          !pf_ws_col_live(f.ws, 2));
    CHECK((f.ws->row_tag[2] & PF_ROW_GENERATED) && pf_ws_row_len(f.ws, 2) == 2);
    CHECK(coef(&f, 2, 0) == 1.0 && coef(&f, 2, 1) == 1.0);
    CHECK(f.ws->row_lo[2] == -INFINITY && f.ws->row_hi[2] == 5.0);
    CHECK(f.ws->A.nnz == 2 && f.tape.count == 1 && f.tape.kind[0] == PF_REC_PROJECT);
    /* Reduced: x0 + x1 <= 5: x = (0, 5), y = 2, z = (-1, 0). */
    const double x[] = {0, 5}, y[] = {2}, z[] = {-1, 0};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(f.x[2] == 4.0 && f.y[0] == 2.0 && f.y[1] == 2.0 && f.z[2] == 0.0);
    /* Primal alone: the point of [4, 4] nearest zero. */
    CHECK(replay(&f, PREFOS_PRIMAL, x, NULL, NULL) == PF_OK && f.x[2] == 4.0);
    /* A reduced point 1e-7 outside the generated row crosses the interval, [4 +
     * 1e-7, 4]; x2 balances the two rows. */
    const double off[] = {0, 5 + 1e-7};
    CHECK(replay(&f, PREFOS_PRIMAL, off, NULL, NULL) == PF_OK);
    CHECK(fabs(f.x[2] - (4.0 + 0.5e-7)) < 1e-14);
    close_fixture(&f);
    return 0;
}

/* Two ranged rows make one ranged row: both orientations of the pair.
 *   min -x0 + x1  s.t.  1 <= x0 + x2 <= 3,  -2 <= x1 + 2 x2 <= 2,
 *   x0, x1 in [0, 10], x2 free.
 * The pivot is row 1, the larger coefficient: g = row 0 - row 1 / 2. */
static int ranged_rows(void)
{
    Fixture f;
    const double A[] = {1, 0, 1, 0, 1, 2};
    const double rl[] = {1, -2}, ru[] = {3, 2};
    const double cl[] = {0, 0, -INFINITY}, cu[] = {10, 10, INFINITY};
    const double c[] = {-1, 1, 0};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_project(f.ws, 2, 0, 0, 1) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->m == 3 && f.ws->live_rows == 1);
    CHECK(coef(&f, 2, 0) == 1.0 && coef(&f, 2, 1) == -0.5);
    CHECK(f.ws->row_lo[2] == 0.0 && f.ws->row_hi[2] == 4.0);
    /* Reduced: 0 <= x0 - x1 / 2 <= 4: x = (4, 0) at the upper side. */
    const double x[] = {4, 0}, y[] = {1}, z[] = {0, -0.5};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(f.x[2] == -1.0 && f.y[0] == 1.0 && f.y[1] == -0.5);
    close_fixture(&f);
    return 0;
}

/* The bounds of x2 pair as a row of one entry; a generated row the bounds imply
 * is left out.
 *   min x0 - 2 x1  s.t.  x0 + x2 >= 2,  x1 + x2 <= 4,  x0, x1 in [0, 10],
 *   x2 in [0, 3].
 * Pairs: (row 0, row 1): x0 - x1 >= -2; (row 0, box): x0 >= -1, implied by x0 >=
 * 0; (row 1, box): x1 <= 4. */
static int bounds_as_rows(void)
{
    Fixture f;
    const double A[] = {1, 0, 1, 0, 1, 1};
    const double rl[] = {2, -INFINITY}, ru[] = {INFINITY, 4};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 3}, c[] = {1, -2, 0};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    /* Three pairs; two rows kept for two removed, 3 entries for 4. */
    CHECK(pf_project(f.ws, 2, 0, 0, 2) == PF_REJECTED);
    CHECK(pf_project(f.ws, 2, 0, 0, 3) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->m == 4 && f.ws->live_rows == 2);
    CHECK(f.ws->A.nnz == 3);
    CHECK(coef(&f, 2, 0) == 1.0 && coef(&f, 2, 1) == -1.0);
    CHECK(f.ws->row_lo[2] == -2.0 && f.ws->row_hi[2] == INFINITY);
    CHECK(pf_ws_row_len(f.ws, 3) == 1 && coef(&f, 3, 1) == 1.0);
    CHECK(f.ws->row_lo[3] == -INFINITY && f.ws->row_hi[3] == 4.0);
    /* Reduced: x = (2, 4), y = (-1, 1), z = 0. x2 recovers at its lower bound,
     * where its normal -1 sits. */
    const double x[] = {2, 4}, y[] = {-1, 1}, z[] = {0, 0};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(f.x[2] == 0.0 && f.y[0] == -1.0 && f.y[1] == 2.0 && f.z[2] == -1.0);
    close_fixture(&f);
    return 0;
}

/* The fill is counted exactly, after cancellation, against the limit.
 * x5 free in row 0 (above), rows 1 and 2 (below):
 *   row 0: x0 + x1 + x2 + x3 + x5 <= 1        5 entries
 *   row 1: x4 - x5 <= 0                         2
 *   row 2: -x0 + x4 - x5 <= 5                   3
 * g1 = row 0 + row 1: x0 + x1 + x2 + x3 + x4 <= 1          5 entries
 * g2 = row 0 + row 2: x1 + x2 + x3 + x4 <= 6, x0 cancels   4
 * 10 entries removed, 9 generated: fill -1. */
static int fill_counting(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, -1, -1, 0, 0, 0, 1, -1};
    const double rl[] = {-INFINITY, -INFINITY, -INFINITY}, ru[] = {1, 0, 5};
    const double cl[] = {0, 0, 0, 0, 0, -INFINITY};
    const double cu[] = {9, 9, 9, 9, 9, INFINITY}, c[] = {0, 0, 0, 0, 0, 0};
    test_problem(&f.t, 3, 6, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const Snapshot before = snapshot(&f);
    CHECK(pf_project(f.ws, 5, -2, 0, 2) == PF_REJECTED && unchanged(&f, before));
    CHECK(pf_project(f.ws, 5, -1, 0, 2) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->A.nnz == 9 && f.ws->live_rows == 2);
    CHECK(pf_ws_row_len(f.ws, 3) == 5 && pf_ws_row_len(f.ws, 4) == 4);
    CHECK(coef(&f, 4, 0) == 0.0 && f.ws->row_hi[4] == 6.0);
    close_fixture(&f);
    return 0;
}

/* More pairs than rows: rows 0 to 2 bound x3 above, rows 3 and 4 below, six
 * generated rows for five removed. The interior-point limit rejects it; one more
 * row is allowed with max_rows = 1. Rows x0 + x3 <= b, x1 - x3 <= d. */
static int row_limit(void)
{
    Fixture f;
    const double A[] = {1, 0, 0, 1, 1, 0,  0, 1, 1, 0,
                        0, 1, 0, 1, 0, -1, 0, 1, 0, -1};
    const double rl[] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    const double ru[] = {1, 2, 3, 0, 1};
    const double cl[] = {0, 0, 0, -INFINITY}, cu[] = {9, 9, 9, INFINITY};
    const double c[] = {0, 0, 0, 0};
    test_problem(&f.t, 5, 4, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const Snapshot before = snapshot(&f);
    CHECK(pf_project(f.ws, 3, ANY, 0, ANY) == PF_REJECTED && unchanged(&f, before));
    CHECK(pf_project(f.ws, 3, ANY, 1, 5) == PF_REJECTED && unchanged(&f, before));
    CHECK(pf_project(f.ws, 3, ANY, 1, 6) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->live_rows == 6 && f.ws->m == 11);
    close_fixture(&f);
    return 0;
}

/* Two rows whose combination cancels completely: an empty row whose sides hold
 * zero is left out; one whose sides do not is kept, and proves infeasibility. */
static int empty_rows(void)
{
    for (int infeasible = 0; infeasible <= 1; ++infeasible)
    {
        Fixture f;
        const double A[] = {1, 1, -1, -1, 1, 0};
        const double rl[] = {-INFINITY, -INFINITY, -INFINITY};
        const double ru[] = {3, infeasible ? -5 : -1, 4};
        const double cl[] = {0, -INFINITY}, cu[] = {9, INFINITY}, c[] = {0, 0};
        test_problem(&f.t, 3, 2, A, rl, ru, cl, cu, c);
        CHECK(open_fixture(&f) == 0);
        CHECK(pf_project(f.ws, 1, 0, 0, 1) == PF_OK && pf_ws_check(f.ws));
        CHECK(f.ws->live_rows == 1 + infeasible && f.ws->m == 3 + infeasible);
        if (infeasible)
            CHECK(pf_drop_row(f.ws, 3, PF_DROP_EMPTY, NULL) == PF_INFEASIBLE);
        close_fixture(&f);
    }
    return 0;
}

/* Every precondition; a rejection changes nothing.
 *   x0 + x2 = 1,  x1 - x2 - x3 <= 4,  x1 in Q, x3 with a cost. */
static int rejections(void)
{
    Fixture f;
    const double A[] = {1, 0, 1, 0, 0, 1, -1, -1};
    const double rl[] = {1, -INFINITY}, ru[] = {1, 4};
    const double cl[] = {0, 0, -INFINITY, -INFINITY};
    const double cu[] = {9, 9, INFINITY, INFINITY}, c[] = {0, 0, 0, 1};
    const double Q[16] = {[5] = 1.0};
    test_problem(&f.t, 2, 4, A, rl, ru, cl, cu, c);
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    const Snapshot before = snapshot(&f);
    /* x0 and x2 in an equality row, x1 in Q, x3 with a cost. */
    for (int32_t j = 0; j < 4; ++j)
        CHECK(pf_project(f.ws, j, ANY, ANY, ANY) == PF_REJECTED &&
              unchanged(&f, before));
    CHECK(pf_project(f.ws, -1, ANY, ANY, ANY) == PF_REJECTED);
    CHECK(pf_project(f.ws, 4, ANY, ANY, ANY) == PF_REJECTED);
    /* A cost within nm.zero counts as zero; a negative row limit refuses. x3 bounds
     * itself on one side only: its row goes, and no row comes. */
    f.ws->c[3] = 1e-14;
    CHECK(pf_project(f.ws, 3, ANY, -1, ANY) == PF_REJECTED && unchanged(&f, before));
    CHECK(pf_project(f.ws, 3, 0, 0, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(f.ws->live_rows == 1 && f.ws->m == 2 && !pf_ws_col_live(f.ws, 3));
    CHECK(pf_project(f.ws, 3, ANY, ANY, ANY) == PF_REJECTED); /* removed */
    close_fixture(&f);
    return 0;
}

/* The reduced problem is infeasible: its Farkas certificate maps back.
 *   x0 + x2 <= 1,  x1 - x2 <= 0,  x0, x1 in [1, 2]:  g = x0 + x1 <= 1. */
static int farkas(void)
{
    Fixture f;
    const double A[] = {1, 0, 1, 0, 1, -1};
    const double rl[] = {-INFINITY, -INFINITY}, ru[] = {1, 0};
    const double cl[] = {1, 1, -INFINITY}, cu[] = {2, 2, INFINITY}, c[] = {0, 0, 0};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_project(f.ws, 2, 0, 0, 1) == PF_OK);
    const double y[] = {1}, z[] = {-1, -1};
    CHECK(replay(&f, PREFOS_FARKAS, NULL, y, z) == PF_OK);
    CHECK(test_farkas_residual(&f.t.p, f.y, f.z) < 1e-12);
    CHECK(test_support(&f.t.p, f.y, f.z) < -0.5 && f.y[0] == 1.0 && f.y[1] == 1.0);
    close_fixture(&f);
    return 0;
}

/* The reduced problem is unbounded: its ray maps back.
 *   min -x0  s.t.  x0 - x2 <= 0,  x2 - x1 <= 0,  x0, x1 >= 0:  g = x0 - x1 <= 0.
 */
static int ray(void)
{
    Fixture f;
    const double A[] = {1, 0, -1, 0, -1, 1};
    const double rl[] = {-INFINITY, -INFINITY}, ru[] = {0, 0};
    const double cl[] = {0, 0, -INFINITY}, cu[] = {INFINITY, INFINITY, INFINITY};
    const double c[] = {-1, 0, 0};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_project(f.ws, 2, 0, 0, 1) == PF_OK);
    const double d[] = {1, 1};
    double slope;
    CHECK(replay(&f, PREFOS_RAY, d, NULL, NULL) == PF_OK && f.x[2] == 1.0);
    CHECK(test_ray(&f.t.p, f.x, &slope) < 1e-12 && slope < -0.5);
    close_fixture(&f);
    return 0;
}

/* A generated row taken by a later projection: the multipliers pass through both.
 *   x0 + x3 <= 2,  x4 - x3 <= 0,  x1 - x4 <= 1:  project x3, then x4. */
static int chained(void)
{
    Fixture f;
    const double A[] = {1, 0, 0, 1, 0, 0, 0, 0, -1, 1, 0, 1, 0, 0, -1};
    const double rl[] = {-INFINITY, -INFINITY, -INFINITY}, ru[] = {2, 0, 1};
    const double cl[] = {0, 0, 0, -INFINITY, -INFINITY};
    const double cu[] = {9, 9, 9, INFINITY, INFINITY}, c[] = {-1, -2, 0, 0, 0};
    test_problem(&f.t, 3, 5, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_project(f.ws, 3, 0, 0, 1) == PF_OK); /* row 3: x0 + x4 <= 2 */
    CHECK(pf_project(f.ws, 4, 0, 0, 1) == PF_OK); /* row 4: x0 + x1 <= 3 */
    CHECK(pf_ws_check(f.ws) && f.ws->live_rows == 1 && pf_ws_row_live(f.ws, 4));
    /* Reduced: x0 + x1 <= 3 over [0, 9]^3 (x2 empty): x = (0, 3, 0), y = 2. */
    const double x[] = {0, 3, 0}, y[] = {2}, z[] = {-1, 0, 0};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(f.y[0] == 2.0 && f.y[1] == 2.0 && f.y[2] == 2.0);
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

/* m rows over n columns; column n - 1, of zero cost, is in rows 0 to m - 2 and
 * projected. Every row is an inequality, tight or slack at the planted point x*. */
static void planted_problem(Fixture *f, uint64_t *seed, int32_t m, int32_t n,
                            double *xs)
{
    double A[T_MAX * T_MAX] = {0}, rl[T_MAX], ru[T_MAX], cl[T_MAX], cu[T_MAX],
                     c[T_MAX] = {0};
    const int32_t j = n - 1;
    for (int32_t k = 0; k < n; ++k)
    {
        xs[k] = uniform(seed, -1.0, 1.0);
        cl[k] = k == 0 ? xs[k] : -5.0; /* column 0 sits at its lower bound */
        cu[k] = 5.0;
    }
    const uint64_t box = next_random(seed) % 3; /* free, one bound, two */
    cl[j] = box == 0 ? -INFINITY : xs[j] - uniform(seed, 0.0, 2.0);
    cu[j] = box == 2 ? xs[j] + uniform(seed, 0.0, 2.0) : INFINITY;
    for (int32_t i = 0; i < m; ++i)
    {
        for (int32_t k = 0; k < j; ++k)
            if (next_random(seed) % 2)
                A[i * n + k] =
                    uniform(seed, 0.5, 2.0) * (next_random(seed) % 2 ? 1 : -1);
        if (i < m - 1)
            A[i * n + j] =
                uniform(seed, 0.5, 2.0) * (next_random(seed) % 2 ? 1 : -1);
        double v = 0.0;
        for (int32_t k = 0; k < n; ++k) v += A[i * n + k] * xs[k];
        switch (next_random(seed) % 6)
        {
            case 0:
                rl[i] = -INFINITY, ru[i] = v;
                break;
            case 1:
                rl[i] = v, ru[i] = INFINITY;
                break;
            case 2:
                rl[i] = v - 1.0, ru[i] = v;
                break;
            case 3:
                rl[i] = v, ru[i] = v + 1.0;
                break;
            case 4:
                rl[i] = v - 1.0, ru[i] = v + 2.0;
                break;
            default:
                rl[i] = -INFINITY, ru[i] = v + 1.0;
                break;
        }
    }
    test_problem(&f->t, m, n, A, rl, ru, cl, cu, c);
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

/* The reduced problem gets a KKT point: x* without x_j, multipliers of random size
 * on the reduced rows tight at it, a normal on column 0, and the costs that make
 * it stationary, which become the costs of the original problem. The recovered
 * point must pass the audit exactly; perturbed by `noise`, no worse than a small
 * multiple of the reduced point's own residuals. */
static int planted_case(uint64_t seed, double noise, double *ratio)
{
    Fixture f;
    double xs[T_MAX];
    const int32_t m = 6, n = 6;
    planted_problem(&f, &seed, m, n, xs);
    CHECK(open_fixture(&f) == 0);
    const PfStatus projected = pf_project(f.ws, n - 1, ANY, ANY, ANY);
    CHECK(projected == PF_OK && pf_ws_check(f.ws));
    PfModel reduced;
    int32_t *col_of, *row_of;
    CHECK(pf_ws_emit(f.ws, &reduced, &col_of, &row_of) == PF_OK);
    double x[T_MAX], y[ROWS] = {0}, z[T_MAX] = {0};
    for (int32_t k = 0; k < reduced.n; ++k) x[k] = xs[col_of[k]];
    for (int32_t r = 0; r < reduced.m; ++r)
    {
        double v = 0.0;
        for (int64_t q = reduced.A.row_start[r]; q < reduced.A.row_start[r + 1]; ++q)
            v += reduced.A.val[q] * x[reduced.A.col[q]];
        const double lo = reduced.row_lo[r], hi = reduced.row_hi[r];
        if (isfinite(hi) && fabs(v - hi) <= 1e-12 * (1.0 + fabs(hi)) &&
            next_random(&seed) % 4)
            y[r] = uniform(&seed, 0.5, 1.5);
        else if (isfinite(lo) && fabs(v - lo) <= 1e-12 * (1.0 + fabs(lo)) &&
                 next_random(&seed) % 4)
            y[r] = -uniform(&seed, 0.5, 1.5);
    }
    z[0] = -uniform(&seed, 0.5, 1.5); /* column 0 is reduced column 0 */
    CHECK(col_of[0] == 0);
    for (int32_t k = 0; k < reduced.n; ++k) reduced.c[k] = -z[k];
    for (int32_t r = 0; r < reduced.m; ++r)
        for (int64_t q = reduced.A.row_start[r]; q < reduced.A.row_start[r + 1]; ++q)
            reduced.c[reduced.A.col[q]] -= reduced.A.val[q] * y[r];
    for (int32_t k = 0; k < reduced.n; ++k)
        f.t.c[col_of[k]] = f.model.c[col_of[k]] = reduced.c[k];
    for (int32_t k = 0; noise > 0.0 && k < reduced.n; ++k)
        x[k] += noise * uniform(&seed, -1.0, 1.0);
    for (int32_t r = 0; noise > 0.0 && r < reduced.m; ++r)
        y[r] += noise * uniform(&seed, -1.0, 1.0);
    /* Recovery derives z from stationarity, which turns the stationarity error of
     * a perturbed point into normals; the reduced point is audited the same way. */
    double zd[T_MAX];
    pf_derive_z(&reduced, PREFOS_PRIMAL_DUAL, x, y, NULL, zd);
    PreFOSProblem view;
    PreFOSCone cones[1];
    pf_model_view(&reduced, &view, cones);
    const PreFOSResiduals before = audit(&view, x, y, zd);
    pf_model_free(&reduced);
    free(col_of);
    free(row_of);
    CHECK(replay(&f, PREFOS_PRIMAL_DUAL, x, y, z) == PF_OK);
    const PreFOSResiduals after = audit(&f.t.p, f.x, f.y, f.z);
    *ratio = noise > 0.0 ? worst(&after) / fmax(worst(&before), 1e-300) : 0.0;
    if (getenv("PF_TEST_VERBOSE"))
        printf("  seed %llu noise %g: before %.3g (p %.3g d %.3g c %.3g) after %.3g "
               "(p %.3g d %.3g k %.3g c %.3g)\n",
               (unsigned long long) seed, noise, worst(&before),
               before.primal_residual, before.dual_residual, before.complementarity,
               worst(&after), after.primal_residual, after.dual_residual,
               after.dual_cone_residual, after.complementarity);
    if (noise > 0.0)
        CHECK(worst(&after) <= 2.0 * worst(&before) + 1e-15);
    else
        CHECK(worst(&before) < 1e-12 && worst(&after) < 1e-12);
    close_fixture(&f);
    return 0;
}

static int planted(void)
{
    double ratio, largest = 0.0;
    for (uint64_t seed = 1; seed <= 200; ++seed)
    {
        CHECK(planted_case(seed * 0x9E3779B97F4A7C15ull, 0.0, &ratio) == 0);
        CHECK(planted_case(seed * 0x9E3779B97F4A7C15ull, 1e-7, &ratio) == 0);
        largest = fmax(largest, ratio);
    }
    printf("  planted: perturbed residuals grow at most %.2fx\n", largest);
    return 0;
}

/* ---- The rule's screening ----------------------------------------------- */

extern const PfRule pf_rule_projection;

/* The columns the rule proposes on its first run, in order, under a preset. */
static int64_t proposed(Fixture *f, PreFOSPreset preset, int32_t *cols)
{
    PfOptions options;
    pf_options_preset(&options, preset);
    int32_t rows[T_MAX], all[T_MAX];
    int64_t n_rows = 0, n_cols = 0, count = 0;
    for (int32_t i = 0; i < f->ws->m; ++i) rows[n_rows++] = i;
    for (int32_t j = 0; j < f->ws->n; ++j) all[n_cols++] = j;
    PfPlans plans = {0};
    const PfContext ctx = {f->ws, &options, rows, all, n_rows, n_cols, &plans};
    pf_rule_projection.find(&ctx);
    for (int64_t s = 0; s < plans.n_steps; ++s)
        if (plans.steps[s].kind == PF_STEP_PROJECT) cols[count++] = plans.steps[s].a;
    pf_plans_free(&plans);
    return count;
}

/* Three zero-cost free columns; the others have a cost.
 *   x9:  row 0 holds x0..x8 and x9 (above), rows 1, 2 hold x0, x1 and -x9 (below):
 *        the long row would be copied into both pairs; its rows differ by 16
 *        entries, more than the 14 removed, so x9 is left out.
 *   x10: rows 3 (above) and 4 (below): one pair, E = -2.
 *   x11: rows 5 to 7 above, 8 and 9 below: six pairs for five rows, E = 2; only
 *        the first-order preset may add the row. */
static int rule_screen(void)
{
    Fixture f;
    double A[10 * 12] = {0};
    for (int32_t k = 0; k <= 9; ++k) A[0 * 12 + k] = 1.0;
    A[1 * 12 + 0] = 1, A[1 * 12 + 9] = -1;
    A[2 * 12 + 1] = 1, A[2 * 12 + 9] = -1;
    A[3 * 12 + 2] = 1, A[3 * 12 + 10] = 1;
    A[4 * 12 + 3] = 1, A[4 * 12 + 10] = -1;
    for (int32_t i = 5; i <= 7; ++i) A[i * 12 + 4] = 1, A[i * 12 + 11] = 1;
    for (int32_t i = 8; i <= 9; ++i) A[i * 12 + 5] = 1, A[i * 12 + 11] = -1;
    double rl[10], ru[10], cl[12], cu[12], c[12];
    for (int32_t i = 0; i < 10; ++i) rl[i] = -INFINITY, ru[i] = 1.0 + i;
    for (int32_t j = 0; j < 12; ++j)
    {
        cl[j] = j < 9 ? 0.0 : -INFINITY;
        cu[j] = j < 9 ? 1.0 : INFINITY;
        c[j] = j < 9 ? 1.0 : 0.0;
    }
    test_problem(&f.t, 10, 12, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    int32_t cols[T_MAX];
    CHECK(proposed(&f, PREFOS_PRESET_IPM, cols) == 1 && cols[0] == 10);
    CHECK(proposed(&f, PREFOS_PRESET_FIRST_ORDER, cols) == 2 && cols[0] == 10 &&
          cols[1] == 11);
    /* x9 is left out by the screen only: the primitive rejects it on its count. */
    CHECK(pf_project(f.ws, 9, 0, ANY, ANY) == PF_REJECTED);
    close_fixture(&f);
    return 0;
}

/* ---- The rule, through the public interface ----------------------------- */

/* x2, free and of zero cost, links two inequality rows; no other rule removes it.
 *   min -x0 + x1  s.t.  x0 - x2 <= 0,  x2 - x1 <= 0,  x0, x1 in [0, 10].
 * Projection leaves x0 - x1 <= 0, which the singleton columns finish; the optimum
 * is 0. Both presets, through the public interface. */
static int rule_through_api(void)
{
    const double A[] = {1, 0, -1, 0, -1, 1};
    const double rl[] = {-INFINITY, -INFINITY}, ru[] = {0, 0};
    const double cl[] = {0, 0, -INFINITY}, cu[] = {10, 10, INFINITY};
    const double c[] = {-1, 1, 0};
    TestProblem t;
    test_problem(&t, 2, 3, A, rl, ru, cl, cu, c);
    for (int preset = 0; preset < 2; ++preset)
    {
        PreFOSOptions *o = prefos_options_create(preset ? PREFOS_PRESET_FIRST_ORDER
                                                        : PREFOS_PRESET_IPM);
        PreFOSPresolver *p = NULL;
        CHECK(o && prefos_create(&t.p, o, &p) == PREFOS_OK);
        CHECK(prefos_presolve(p) == PREFOS_OK);
        double steps = 0.0;
        /* The first-order preset exposes bounds on x2 and lets singleton columns
         * finish without projection. */
        CHECK(prefos_stat(p, "projection.steps", &steps) == PREFOS_OK &&
              (preset || steps >= 1));
        const PreFOSProblem *r = prefos_reduced(p);
        CHECK(r && r->A.rows == 0);
        /* The reduced problem has no rows: each column at its best bound. */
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
        CHECK(worst(&res) < 1e-12 && fabs(res.primal_objective) < 1e-12);
        prefos_free(p);
        prefos_options_free(o);
    }
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(two_rows, failures);
    RUN(ranged_rows, failures);
    RUN(bounds_as_rows, failures);
    RUN(fill_counting, failures);
    RUN(row_limit, failures);
    RUN(empty_rows, failures);
    RUN(rejections, failures);
    RUN(farkas, failures);
    RUN(ray, failures);
    RUN(chained, failures);
    RUN(planted, failures);
    RUN(rule_screen, failures);
    RUN(rule_through_api, failures);
    return failures != 0;
}
