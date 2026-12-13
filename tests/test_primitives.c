/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Each primitive applied by hand, then inverted: the reduced problem is solved by
 * hand and the recovered point must satisfy the KKT conditions of the original
 * problem. */

#include "primitives/primitives.h"
#include "recover/recover.h"
#include "support.h"
#include "test.h"

#include <stdlib.h>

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

/* Recovers a primal-dual point of the original problem from one of the current
 * workspace, given in reduced numbering, and returns its KKT violation. */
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

/* drop_row(i, PARALLEL): row i is `ratio` times row p. */
static PfStatus drop_parallel(PfWorkspace *ws, int32_t i, int32_t p, double ratio)
{
    return pf_drop_row(ws, i, PF_DROP_PARALLEL, &(PfCombination) {1, &p, &ratio});
}

/* min 2 x0 + x1  s.t.  x0 + x1 >= 3,  x0 - x1 <= 1,  x0 in [1, 1],  x1 in [0, 10].
 */
static int fix_column(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, -1};
    const double rl[] = {3, -INFINITY}, ru[] = {INFINITY, 1};
    const double cl[] = {1, 0}, cu[] = {1, 10}, c[] = {2, 1};
    test_problem(&f.t, 2, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_fix(f.ws, 1, 3.0, PF_FIX_BOUNDS) == PF_REJECTED); /* bounds differ */
    CHECK(pf_fix(f.ws, 0, 1.0, PF_FIX_BOUNDS) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->row_lo[0] == 2.0 && f.ws->row_hi[1] == 0.0);
    CHECK(f.ws->c0 == 2.0 && f.tape.count == 1);
    /* Reduced: min x1 s.t. x1 >= 2, -x1 <= 0: x1 = 2 with y0 = -1. */
    const double x[] = {2}, y[] = {-1, 0}, z[] = {0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.x[0] == 1.0 && f.y[0] == -1.0 && f.z[0] == -1.0);
    close_fixture(&f);
    return 0;
}

/* Bounds that coincide up to rounding: the column is fixed between them. Its value
 * leaves the sides, and its bounds as they are leave the activities, exactly here
 * since the numbers are binary fractions. x0 in [1, 1 + 2^-47] is fixed at
 * 1 + 2^-48 in min x1  s.t.  2 x0 + x1 >= 1,  x0 - x1 <= 3,  x1 in [0, 10]. Bounds
 * that agree only within tolerance, [1, 1 + 2^-40], are not fixed (design §11). */
static int fix_between_bounds(void)
{
    Fixture f;
    const double apart = 1.0 + 0x1p-40, hi = 1.0 + 0x1p-47, v = 1.0 + 0x1p-48;
    const double A[] = {2, 1, 1, -1};
    const double rl[] = {1, -INFINITY}, ru[] = {INFINITY, 3};
    const double cl[] = {1, 0}, cu[] = {apart, 10}, c[] = {0, 1};
    test_problem(&f.t, 2, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_fix(f.ws, 0, v, PF_FIX_BOUNDS) == PF_REJECTED && f.tape.count == 0);
    close_fixture(&f);
    const double close[] = {hi, 10};
    test_problem(&f.t, 2, 2, A, rl, ru, cl, close, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(f.ws->act[0].min == 2.0 && f.ws->act[0].max == 2.0 * hi + 10.0);
    CHECK(pf_fix(f.ws, 0, v, PF_FIX_BOUNDS) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->row_lo[0] == 1.0 - 2.0 * v &&
          f.ws->row_hi[1] == 3.0 - v);
    CHECK(f.ws->act[0].min == 0.0 && f.ws->act[0].max == 10.0);
    CHECK(f.ws->act[1].min == -10.0 && f.ws->act[1].max == 0.0);
    CHECK(f.tape.count == 1 && pf_tape_record(&f.tape, 0).len == 5);
    /* Reduced: min x1 s.t. x1 >= 1 - 2v, -x1 <= 3 - v: x1 = 0, z1 = -1. */
    const double x[] = {0}, y[] = {0, 0}, z[] = {-1};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.x[0] == v && f.z[0] == 0.0);
    close_fixture(&f);
    return 0;
}

/* A fix takes infinite and huge bounds out of the activities: x0 and x2 go freely
 * to their lower bounds.
 * min x0 + x1 + x2  s.t.  x0 + x1 + x2 <= 4,  x0 >= 0,  x1 in [0, 2],
 * x2 in [0, 1e20]. */
static int fix_unbounded_column(void)
{
    Fixture f;
    const double A[] = {1, 1, 1};
    const double rl[] = {-INFINITY}, ru[] = {4};
    const double cl[] = {0, 0, 0}, cu[] = {INFINITY, 2, 1e20}, c[] = {1, 1, 1};
    test_problem(&f.t, 1, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(f.ws->act[0].inf_max == 2 && f.ws->locks[0].down == 0);
    CHECK(pf_fix(f.ws, 0, 0.0, PF_FIX_DUAL) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->act[0].inf_max == 1);
    CHECK(pf_fix(f.ws, 2, 0.0, PF_FIX_DUAL) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->act[0].inf_max == 0 &&
          f.ws->act[0].max == 2.0 && f.ws->act[0].min == 0.0);
    CHECK(f.ws->row_hi[0] == 4.0 && f.ws->c0 == 0.0 && f.ws->live_cols == 1);
    /* Reduced: min x1 s.t. x1 <= 4, x1 in [0, 2]: x1 = 0, z1 = -1. */
    const double x[] = {0}, y[] = {0}, z[] = {-1};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.z[0] == -1.0 && f.z[2] == -1.0);
    close_fixture(&f);
    return 0;
}

/* A singleton row becomes a bound; its multiplier returns through the bound's
 * record. min -x0 - x1  s.t.  x0 <= 2 (row 0),  x0 + x1 <= 3 (row 1),  x in [0, 10].
 */
static int singleton_row(void)
{
    Fixture f;
    const double A[] = {1, 0, 1, 1};
    const double rl[] = {-INFINITY, -INFINITY}, ru[] = {2, 3};
    const double cl[] = {0, 0}, cu[] = {10, 10}, c[] = {-2, -1};
    test_problem(&f.t, 2, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_bound(f.ws, 0, PF_UPPER, 1.0, 0) == PF_REJECTED); /* not implied */
    CHECK(pf_drop_row(f.ws, 0, PF_DROP_REDUNDANT, NULL) == PF_REJECTED);
    CHECK(pf_bound(f.ws, 0, PF_UPPER, 2.0, 0) == PF_OK);
    CHECK(pf_drop_row(f.ws, 0, PF_DROP_REDUNDANT, NULL) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->live_rows == 1 && f.ws->col_hi[0] == 2.0);
    /* Reduced: min -2x0 - x1 s.t. x0 + x1 <= 3, x0 <= 2: x = (2, 1), y1 = 1, z0 = 1.
     */
    const double x[] = {2, 1}, y[] = {1}, z[] = {1, 0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.y[0] == 1.0 && f.y[1] == 1.0 && f.z[0] == 0.0);
    close_fixture(&f);
    return 0;
}

/* Parallel rows: row 0 takes the tighter side of row 1, then row 1 is dropped.
 * min -x0 - 2 x1  s.t.  x0 + x1 <= 4,  2 x0 + 2 x1 <= 6,  x in [0, 10]. */
static int parallel_rows(void)
{
    Fixture f;
    const double A[] = {1, 1, 2, 2};
    const double rl[] = {-INFINITY, -INFINITY}, ru[] = {4, 6};
    const double cl[] = {0, 0}, cu[] = {10, 10}, c[] = {-1, -2};
    test_problem(&f.t, 2, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_side(f.ws, 0, PF_UPPER, 2.5, 1, 0.5) ==
          PF_REJECTED); /* tighter than implied */
    CHECK(pf_side(f.ws, 0, PF_UPPER, 3.0, 1, 0.5) == PF_OK);
    CHECK(drop_parallel(f.ws, 1, 0, 2.0) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->live_rows == 1);
    /* Reduced: min -x0 - 2x1 s.t. x0 + x1 <= 3: x = (0, 3), y0 = 2, z0 = -1. */
    const double x[] = {0, 3}, y[] = {2}, z[] = {-1, 0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.y[0] == 0.0 && f.y[1] == 1.0);
    close_fixture(&f);
    return 0;
}

/* Removes entry (i, j) and puts it back: it comes last in its row and its column. */
static void move_last(PfWorkspace *ws, int32_t i, int32_t j)
{
    const double a = pf_ws_coef(ws, i, j);
    pf_ws_set_coef(ws, i, j, 0.0);
    pf_ws_set_coef(ws, i, j, a);
}

/* Lines whose entries maintenance left out of order: side, drop_row and merge
 * compare them through a position map, which accepts multiples whatever the order
 * of their entries, rejects the rest, and comes back clean (pf_ws_check).
 *   min x0 + 2 x1
 *   row 0:   x0 + 2 x1 + 3 x2 <= 6
 *   row 1:  2x0 + 4 x1 + 6 x2 <= 10     (2 x row 0, entries reversed)
 *   row 2:  2x0 + 4 x1 + 7 x2 <= 10     (not a multiple)
 *   x in [0, 10]. Without row 1, column 1 is 2 x column 0, in A and in the cost. */
static int unsorted_lines(void)
{
    Fixture f;
    const double A[] = {1, 2, 3, 2, 4, 6, 2, 4, 7};
    const double rl[] = {-INFINITY, -INFINITY, -INFINITY}, ru[] = {6, 10, 10};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {1, 2, 0};
    test_problem(&f.t, 3, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    move_last(f.ws, 1, 0);
    move_last(f.ws, 2, 0);
    const int32_t *row1 = pf_matrix_cols(&f.ws->A, 1);
    CHECK(pf_ws_check(f.ws) && row1[0] == 2 && row1[1] == 1 && row1[2] == 0);
    CHECK(pf_side(f.ws, 0, PF_UPPER, 5.0, 2, 0.5) == PF_REJECTED);
    CHECK(pf_side(f.ws, 0, PF_UPPER, 5.0, 1, 0.25) == PF_REJECTED);
    CHECK(pf_side(f.ws, 0, PF_UPPER, 5.0, 1, 0.5) == PF_OK);
    CHECK(drop_parallel(f.ws, 2, 0, 2.0) == PF_REJECTED);
    CHECK(drop_parallel(f.ws, 1, 0, 2.0) == PF_OK);
    move_last(f.ws, 0, 1); /* column 1 holds rows 2, 0 */
    CHECK(pf_matrix_cols(&f.ws->AT, 1)[0] == 2 &&
          pf_matrix_cols(&f.ws->AT, 0)[0] == 0);
    CHECK(pf_merge(f.ws, 0, 1, 3.0) == PF_REJECTED);
    CHECK(pf_merge(f.ws, 0, 2, 3.0) == PF_REJECTED);
    CHECK(pf_merge(f.ws, 0, 1, 2.0) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->live_rows == 2 && f.ws->live_cols == 2);
    CHECK(f.ws->col_hi[0] == 30.0 && f.ws->row_hi[0] == 5.0);
    /* Reduced: min v s.t. v + 3 x2 <= 5, 2 v + 7 x2 <= 10: v = x2 = 0, z_v = -1. */
    const double x[] = {0, 0}, y[] = {0, 0}, z[] = {-1, 0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    close_fixture(&f);
    return 0;
}

/* A redundant side and a bound implied by a row are removed.
 * min x0 + x1  s.t.  -10 <= x0 + x1 <= 5,  x0 in [0, 2],  x1 in [0, 2]. */
static int relaxations(void)
{
    Fixture f;
    const double A[] = {1, 1};
    const double rl[] = {-10}, ru[] = {5};
    const double cl[] = {0, 0}, cu[] = {2, 2}, c[] = {1, 1};
    test_problem(&f.t, 1, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_side(f.ws, 0, PF_UPPER, INFINITY, -1, 0.0) ==
          PF_OK); /* max activity 4 <= 5 */
    CHECK(pf_side(f.ws, 0, PF_LOWER, -INFINITY, -1, 0.0) == PF_OK);
    CHECK(pf_drop_row(f.ws, 0, PF_DROP_REDUNDANT, NULL) == PF_OK);
    CHECK(pf_ws_check(f.ws));
    const double x[] = {0, 0}, y[] = {0}, z[] = {-1, -1};
    CHECK(recover(&f, x, y, z) < 1e-12);
    close_fixture(&f);
    return 0;
}

/* Fixing a column of Q moves its coupling into the costs of its partners.
 * min ½(x0² + 2 x0 x1 + 2 x1²) - x1  s.t.  x0 in [1, 1],  x1 in [-5, 5]. */
static int quadratic_fix(void)
{
    Fixture f;
    const double A[] = {0, 0};
    const double rl[] = {-INFINITY}, ru[] = {INFINITY};
    const double cl[] = {1, -5}, cu[] = {1, 5}, c[] = {0, -1};
    test_problem(&f.t, 1, 2, A, rl, ru, cl, cu, c);
    const double Q[] = {1, 1, 1, 2};
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_fix(f.ws, 0, 1.0, PF_FIX_BOUNDS) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->c[1] == 0.0 && f.ws->c0 == 0.5);
    /* Reduced: min x1² + 0 x1: x1 = 0. */
    const double x[] = {0}, y[] = {0}, z[] = {0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.z[0] == -1.0); /* gradient of column 0 at (1, 0) is 1 */
    close_fixture(&f);
    return 0;
}

/* A dual fix may take either bound when they coincide, and refuses a huge one.
 * min -x0 + x1  s.t.  x0 + x1 <= 4,  x0 in [2, 2],  x1 in [1e16, 2e16]. */
static int dual_fix_bounds(void)
{
    Fixture f;
    const double A[] = {1, 1};
    const double rl[] = {-INFINITY}, ru[] = {4};
    const double cl[] = {2, 1e16}, cu[] = {2, 2e16}, c[] = {-1, 1};
    test_problem(&f.t, 1, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    /* The row blocks x0 upwards, where its cost points. */
    CHECK(f.ws->locks[0].up == 1);
    CHECK(pf_fix(f.ws, 0, 2.0, PF_FIX_DUAL) == PF_REJECTED);
    CHECK(pf_fix(f.ws, 0, 2.0, PF_FIX_BOUNDS) == PF_OK);
    /* Nothing blocks x1 downwards, but its lower bound is huge. */
    CHECK(f.ws->locks[1].down == 0);
    CHECK(pf_fix(f.ws, 1, 1e16, PF_FIX_DUAL) == PF_REJECTED);
    close_fixture(&f);

    /* Coinciding bounds and a cost preferring the upper one. */
    const double cl2[] = {3, 0}, cu2[] = {3, 1}, c2[] = {-1, 0};
    const double A2[] = {-1, 1}, rl2[] = {-INFINITY}, ru2[] = {5};
    test_problem(&f.t, 1, 2, A2, rl2, ru2, cl2, cu2, c2);
    CHECK(open_fixture(&f) == 0);
    CHECK(f.ws->locks[0].up == 0);
    CHECK(pf_fix(f.ws, 0, 3.0, PF_FIX_DUAL) == PF_OK);
    close_fixture(&f);
    return 0;
}

static int infeasibility(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 0};
    const double rl[] = {5, -INFINITY}, ru[] = {INFINITY, 1};
    const double cl[] = {0, 0}, cu[] = {2, 2}, c[] = {0, 0};
    test_problem(&f.t, 2, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_prove_infeasible_row(f.ws, 0) == PF_INFEASIBLE); /* x0 + x1 <= 4 < 5 */
    CHECK(pf_prove_infeasible_row(f.ws, 1) == PF_REJECTED);
    CHECK(pf_bound(f.ws, 0, PF_UPPER, 1.0, 1) == PF_OK);
    CHECK(pf_bound(f.ws, 0, PF_LOWER, 3.5, 0) ==
          PF_REJECTED); /* row 0 implies only 3 */
    CHECK(pf_bound(f.ws, 1, PF_LOWER, 4.0, 0) == PF_INFEASIBLE);
    close_fixture(&f);
    return 0;
}

/* A bound past the other bound of its column is judged at the scale of its proof
 * row and at that of the column. x in [1, 2]; at x = 1, row 1 (1e-3 x1 <= 0.999e-3)
 * is violated by 1e-6, beyond its tolerance: infeasible. Row 0 (1e-6 x0 <=
 * 0.9999e-6) is violated by 1e-10, within its tolerance, but implies x0 <= 0.9999,
 * past 1 by more than x0's tolerance: the row's tolerance divided by a small
 * coefficient, which bounds nothing. Row 2 implies x2 <= 1 - 5e-8, within x2's
 * tolerance: x2 closes at 1. Row 3 implies x3 <= 1 + 5e-8, short of 1: the bound
 * is set as it is and x3 stays open (design §11). */
static int scaled_crossing(void)
{
    Fixture f;
    const double A[] = {1e-6, 0, 0, 0, 0, 1e-3, 0, 0, 0, 0, 1e-6, 0, 0, 0, 0, 1};
    const double rl[] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    const double ru[] = {0.9999e-6, 0.999e-3, 1e-6 - 5e-14, 1 + 5e-8};
    const double cl[] = {1, 1, 1, 1}, cu[] = {2, 2, 2, 2}, c[] = {1, 1, 1, 1};
    test_problem(&f.t, 4, 4, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_bound(f.ws, 1, PF_UPPER, 0.999, 1) == PF_INFEASIBLE);
    CHECK(f.tape.count == 0 && f.ws->col_hi[1] == 2.0 && pf_ws_check(f.ws));
    CHECK(pf_bound(f.ws, 0, PF_UPPER, 0.9999, 0) == PF_REJECTED);
    CHECK(f.tape.count == 0 && f.ws->col_hi[0] == 2.0 && pf_ws_check(f.ws));
    CHECK(pf_bound(f.ws, 2, PF_UPPER, (1e-6 - 5e-14) / 1e-6, 2) == PF_OK);
    CHECK(f.ws->col_lo[2] == 1.0 && f.ws->col_hi[2] == 1.0 && pf_ws_check(f.ws));
    CHECK(pf_bound(f.ws, 3, PF_UPPER, 1 + 5e-8, 3) == PF_OK);
    CHECK(f.ws->col_lo[3] == 1.0 && f.ws->col_hi[3] == 1 + 5e-8 &&
          pf_ws_check(f.ws));
    close_fixture(&f);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(fix_column, failures);
    RUN(fix_between_bounds, failures);
    RUN(fix_unbounded_column, failures);
    RUN(singleton_row, failures);
    RUN(parallel_rows, failures);
    RUN(unsorted_lines, failures);
    RUN(relaxations, failures);
    RUN(quadratic_fix, failures);
    RUN(dual_fix_bounds, failures);
    RUN(infeasibility, failures);
    RUN(scaled_crossing, failures);
    return failures != 0;
}
