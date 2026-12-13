/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The substitute primitive, case by case: each case is applied by hand, the reduced
 * problem is solved by hand (the hand solution is checked on the reduced problem),
 * and the recovered point must satisfy the KKT or certificate conditions of the
 * original problem. Rejections must leave the workspace as it was. */

#include "certificates.h"
#include "primitives/primitives.h"
#include "recover/recover.h"
#include "test.h"

#include <stdlib.h>

/* ---- Primitive fixture -------------------------------------------------- */

typedef struct
{
    TestProblem t;
    PfModel model;
    PfTape tape;
    PfWorkspace *ws;
    double x[T_MAX], y[T_MAX], z[T_MAX];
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

/* Places a point of the current workspace, in reduced numbering, at its workspace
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

/* The KKT violation on the original problem of the point recovered from (x, y, z).
 */
static double recover(Fixture *f, const double *x, const double *y, const double *z)
{
    return replay(f, PREFOS_PRIMAL_DUAL, x, y, z) == PF_OK
               ? test_kkt(&f->t.p, f->x, f->y, f->z)
               : INFINITY;
}

/* What a rejected primitive must leave as it was. */
typedef struct
{
    int64_t records, nnz, size;
    int32_t rows, cols;
} Snapshot;

static Snapshot snapshot(const Fixture *f)
{
    const Snapshot s = {f->tape.count, f->ws->A.nnz, f->tape.size, f->ws->live_rows,
                        f->ws->live_cols};
    return s;
}

static bool unchanged(const Fixture *f, Snapshot s)
{
    const Snapshot now = snapshot(f);
    return pf_ws_check(f->ws) && now.records == s.records && now.nnz == s.nnz &&
           now.size == s.size && now.rows == s.rows && now.cols == s.cols;
}

/* ---- The primitive: free and bounded singleton columns ------------------ */

/* x2 is free and only in row 0, which disappears with it.
 *   min x0 + 2 x1 + x2  s.t.  x0 + x1 + 2 x2 = 4,  x0 - x1 <= 1,
 *   x0, x1 in [0, 10], x2 free. */
static int free_singleton(void)
{
    Fixture f;
    const double A[] = {1, 1, 2, 1, -1, 0};
    const double rl[] = {4, -INFINITY}, ru[] = {4, 1};
    const double cl[] = {0, 0, -INFINITY}, cu[] = {10, 10, INFINITY};
    const double c[] = {1, 2, 1};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 2, 0, 0) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->live_rows == 1 && f.ws->live_cols == 2);
    CHECK(!pf_ws_row_live(f.ws, 0) && (f.ws->col_tag[2] & PF_COL_SUBSTITUTED));
    CHECK(f.ws->c[0] == 0.5 && f.ws->c[1] == 1.5 && f.ws->c0 == 2.0);
    CHECK(f.tape.count == 1 && f.tape.kind[0] == PF_REC_SUBSTITUTE);
    /* Reduced: min 0.5 x0 + 1.5 x1 + 2 s.t. x0 - x1 <= 1: x = 0, z = -c. */
    const double x[] = {0, 0}, y[] = {0}, z[] = {-0.5, -1.5};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(f.x[2] == 2.0 && f.y[0] == -0.5 && f.z[2] == 0.0);
    close_fixture(&f);
    return 0;
}

/* A bounded singleton column leaves its row as an inequality, and in the optimum
 * x2 sits at the bound the active side came from.
 *   min x0 + 2 x1  s.t.  x0 + x1 + x2 = 4,  x in [0, 10] x [0, 10] x [0, 3]. */
static int singleton_at_bound(void)
{
    Fixture f;
    const double A[] = {1, 1, 1};
    const double rl[] = {4}, ru[] = {4};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 3}, c[] = {1, 2, 0};
    test_problem(&f.t, 1, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 2, 0, 0) == PF_OK);
    CHECK(pf_ws_check(f.ws) && pf_ws_row_live(f.ws, 0) &&
          pf_ws_row_len(f.ws, 0) == 2);
    CHECK(f.ws->row_lo[0] == 1.0 && f.ws->row_hi[0] == 4.0);
    CHECK(!(f.ws->row_tag[0] & PF_ROW_EQ) && f.ws->c0 == 0.0);
    /* Reduced: min x0 + 2 x1 s.t. 1 <= x0 + x1 <= 4: x = (1, 0) on the lower side,
     * which came from x2 <= 3. */
    const double x[] = {1, 0}, y[] = {-1}, z[] = {0, -1};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(f.x[2] == 3.0 && f.y[0] == -1.0 && f.z[2] == 1.0);
    close_fixture(&f);
    return 0;
}

/* The same row with a cost on x2 and a second row that keeps the first inactive:
 * x2 ends strictly inside its bounds.
 *   min x0 + 2 x1 - 0.5 x2  s.t.  x0 + x1 + x2 = 4,  x0 >= 2. */
static int singleton_inside(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 1, 0, 0};
    const double rl[] = {4, 2}, ru[] = {4, INFINITY};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 3}, c[] = {1, 2, -0.5};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 2, 0, 0) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->c[0] == 1.5 && f.ws->c[1] == 2.5);
    CHECK(f.ws->c0 == -2.0);
    /* Reduced: min 1.5 x0 + 2.5 x1 - 2 s.t. 1 <= x0 + x1 <= 4, x0 >= 2:
     * x = (2, 0) with row 0 inactive. */
    const double x[] = {2, 0}, y[] = {0, -1.5}, z[] = {0, -2.5};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(f.x[2] == 2.0 && f.y[0] == 0.5 && f.z[2] == 0.0);
    close_fixture(&f);
    return 0;
}

/* A negative pivot swaps the sides the bounds become.
 *   min x0 + 2 x1  s.t.  x0 + x1 - x2 = 1,  x2 in [0, 3]. */
static int singleton_negative_pivot(void)
{
    Fixture f;
    const double A[] = {1, 1, -1};
    const double rl[] = {1}, ru[] = {1};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 3}, c[] = {1, 2, 0};
    test_problem(&f.t, 1, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 2, 0, 0) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->row_lo[0] == 1.0 && f.ws->row_hi[0] == 4.0);
    /* The reduced problem is that of singleton_at_bound; x2 = x0 + x1 - 1 = 0. */
    const double x[] = {1, 0}, y[] = {-1}, z[] = {0, -1};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(f.x[2] == 0.0 && f.y[0] == -1.0 && f.z[2] == -1.0);
    close_fixture(&f);
    return 0;
}

/* ---- The primitive: doubletons ------------------------------------------ */

/* Problem D:  s (2 x0 - x1) = 2 s,  x0 + x2 <= 3,  x0 in [0, 3], x1 in [l1, u1],
 * x2 in [0, 5],  min x0 + c1 x1 - x2. Substituting x0 = (2 + x1) / 2 bounds x1 by
 * [-2, 4] and leaves 0.5 x1 + x2 <= 2 with costs (c1 + 0.5, -1) and c0 = 1. */
typedef struct
{
    double l1, u1, c1;   /* data of x1 */
    double lower, upper; /* bounds of x1 after the substitution */
    double x[2], y[1], z[2];
    double x0, y0; /* recovered values for s = 1; y0 changes sign with s */
} DoubletonCase;

static int doubleton_case(const DoubletonCase *d, double s)
{
    Fixture f;
    const double A[] = {2 * s, -s, 0, 1, 0, 1};
    const double rl[] = {2 * s, -INFINITY}, ru[] = {2 * s, 3};
    const double cl[] = {0, d->l1, 0}, cu[] = {3, d->u1, 5}, c[] = {1, d->c1, -1};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK);
    CHECK(pf_ws_check(f.ws) && !pf_ws_row_live(f.ws, 0) && f.ws->live_cols == 2);
    CHECK(f.ws->col_lo[1] == d->lower && f.ws->col_hi[1] == d->upper);
    CHECK(pf_ws_coef(f.ws, 1, 1) == 0.5 && pf_ws_coef(f.ws, 1, 2) == 1.0);
    CHECK(f.ws->row_hi[1] == 2.0 && f.ws->c[1] == d->c1 + 0.5 && f.ws->c0 == 1.0);
    CHECK(recover(&f, d->x, d->y, d->z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(f.x[0] == d->x0 && f.y[0] == s * d->y0);
    close_fixture(&f);
    return 0;
}

static int doubleton_bounds(void)
{
    static const DoubletonCase cases[] = {
        /* Both bounds of x1 come from x0; x1 ends on the upper one, x0 at 3. */
        {-10, 10, -2.5, -2, 4, {4, 0}, {2}, {1, -1}, 3, -2.5},
        /* x1's own upper bound is tighter: it holds the normal, x0 is inside. */
        {-10, 3, -2.5, -2, 3, {3, 0.5}, {1}, {1.5, 0}, 2.5, -1},
        /* x1 ends on the lower bound that came from x0, x0 at 0. */
        {-10, 10, 1.5, -2, 4, {-2, 3}, {1}, {-2.5, 0}, 0, 1.5},
        /* x1's own bounds are both tighter: nothing moves. */
        {-1, 1, -2.5, -1, 1, {1, 1.5}, {1}, {1.5, 0}, 1.5, -1},
    };
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); ++k)
    {
        CHECK(doubleton_case(&cases[k], 1.0) == 0);
        CHECK(doubleton_case(&cases[k], -1.0) == 0);
    }
    return 0;
}

/* x0 leaves three rows; row 0 keeps the bounds of x0 as sides.
 *   min -x0 + x1 + 2 x2 + x3  s.t.  x0 + x1 + x2 + x3 = 6,  2 x0 + x1 <= 8,
 *   x0 - x3 >= 0,  x0 in [0, 4], x1, x2, x3 in [0, 10]. */
static int several_rows(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 1, 2, 1, 0, 0, 1, 0, 0, -1};
    const double rl[] = {6, -INFINITY, 0}, ru[] = {6, 8, INFINITY};
    const double cl[] = {0, 0, 0, 0}, cu[] = {4, 10, 10, 10}, c[] = {-1, 1, 2, 1};
    test_problem(&f.t, 3, 4, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    /* Rows 1 and 2 gain two columns each and lose x0, row 0 loses x0: nnz(A) grows
     * by one, which a fill limit of zero refuses. */
    const Snapshot before = snapshot(&f);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_REJECTED && unchanged(&f, before));
    CHECK(pf_substitute(f.ws, 0, 0, 1) == PF_OK);
    CHECK(f.ws->A.nnz == 9);
    CHECK(pf_ws_check(f.ws) && f.ws->live_rows == 3 && f.ws->live_cols == 3);
    CHECK(f.ws->row_lo[0] == 2.0 && f.ws->row_hi[0] == 6.0);
    /* row 1 - 2 row 0: -x1 - 2 x2 - 2 x3 <= -4;  row 2 - row 0: -x1 - x2 - 2 x3 >=
     * -6 */
    CHECK(pf_ws_coef(f.ws, 1, 1) == -1.0 && pf_ws_coef(f.ws, 1, 2) == -2.0);
    CHECK(pf_ws_coef(f.ws, 1, 3) == -2.0 && f.ws->row_hi[1] == -4.0);
    CHECK(pf_ws_coef(f.ws, 2, 1) == -1.0 && pf_ws_coef(f.ws, 2, 2) == -1.0);
    CHECK(pf_ws_coef(f.ws, 2, 3) == -2.0 && f.ws->row_lo[2] == -6.0);
    CHECK(f.ws->c[1] == 2.0 && f.ws->c[2] == 3.0 && f.ws->c[3] == 2.0);
    CHECK(f.ws->c0 == -6.0 && pf_ws_col_len(f.ws, 1) == 3);
    /* Reduced: min 2 x1 + 3 x2 + 2 x3 - 6: x = (0, 0, 2) with row 0 on its lower
     * side (from x0 <= 4) and row 1 on its upper side. */
    const double x[] = {0, 0, 2}, y[] = {-1, 0.5, 0}, z[] = {-0.5, -1, 0};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(f.x[0] == 4.0 && f.y[0] == -1.0 && f.z[0] == 1.0);
    close_fixture(&f);
    return 0;
}

/* A row that is a multiple of the substitution row loses every entry; what is left
 * is an empty row with a shifted side.
 *   min x0 + 2 x1  s.t.  x0 + x1 = 2,  2 x0 + 2 x1 <= 5,  x0, x1 in [0, 10]. */
static int row_emptied(void)
{
    Fixture f;
    const double A[] = {1, 1, 2, 2};
    const double rl[] = {2, -INFINITY}, ru[] = {2, 5};
    const double cl[] = {0, 0}, cu[] = {10, 10}, c[] = {1, 2};
    test_problem(&f.t, 2, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(pf_ws_row_live(f.ws, 1) && pf_ws_row_len(f.ws, 1) == 0);
    CHECK(f.ws->row_hi[1] == 1.0 && f.ws->col_hi[1] == 2.0 && f.ws->c[1] == 1.0);
    /* Reduced: min x1 + 2 s.t. 0 <= 1 (an empty row), x1 in [0, 2]: x1 = 0. */
    const double x[] = {0}, y[] = {0}, z[] = {-1};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(f.x[0] == 2.0 && f.y[0] == -1.0);
    close_fixture(&f);
    return 0;
}

/* Earlier records read the z that the undo leaves. Row 1 first tightens x2 <= 2,
 * then x2 leaves row 0, whose lower side becomes 4 - 2. In the optimum that side is
 * active, so the undo must put z2 > 0 on the tightened bound for the bound's own
 * undo to move it to row 1.
 *   min x0 + 2 x1 - x2  s.t.  x0 + x1 + x2 = 4,  x2 + x3 <= 3,
 *   x0, x1, x2 in [0, 10], x3 in [1, 5]. */
static int bound_before_kept(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 0, 0, 0, 1, 1};
    const double rl[] = {4, -INFINITY}, ru[] = {4, 3};
    const double cl[] = {0, 0, 0, 1}, cu[] = {10, 10, 10, 5}, c[] = {1, 2, -1, 0};
    test_problem(&f.t, 2, 4, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_bound(f.ws, 2, PF_UPPER, 2.0, 1) == PF_OK);
    CHECK(pf_substitute(f.ws, 2, 0, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(f.ws->row_lo[0] == 2.0 && f.ws->row_hi[1] == -1.0);
    /* Reduced: min 2 x0 + 3 x1 - 4 s.t. 2 <= x0 + x1 <= 4, -x0 - x1 + x3 <= -1. */
    const double x[] = {2, 0, 1}, y[] = {-1.5, 0.5}, z[] = {0, -1, -0.5};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(f.x[2] == 2.0 && f.y[0] == -1.0 && f.y[1] == 2.0 && f.z[2] == 0.0);
    close_fixture(&f);
    return 0;
}

/* The same with a doubleton: row 1 tightens x1 <= 3, then x0 moves its bounds to
 * x1. A normal of x1 on its own bound must stay there for the bound's undo, which
 * moves it to row 1; one on a bound that came from x0 goes to row 0 and must leave
 * nothing behind, even where the moved bound replaced the tightened one.
 *   min c1 x1  s.t.  x0 + x1 = 4,  x1 + x2 <= 6,  x0 in [l0, 2], x1 in [0, 10],
 *   x2 in [3, 5]. */
typedef struct
{
    double l0, c1;       /* data */
    double lower, upper; /* bounds of x1 after the substitution */
    double x[2], z[2];   /* reduced solution; row 1 has multiplier 0 */
    double y0, y1;       /* recovered multipliers */
} BoundCase;

static int bound_before_moved(void)
{
    static const BoundCase cases[] = {
        /* x0 moves [2, 4]; x1 ends on its own (tightened) upper bound 3. */
        {0, -1, 2, 3, {3, 3}, {1, 0}, 0, 1},
        /* x1 ends on the lower bound 2 that came from x0. */
        {0, 1, 2, 3, {2, 3.5}, {-1, 0}, -1, 0},
        /* x0 in [1.5, 2] moves [2, 2.5]; 2.5 replaces the tightened bound 3. */
        {1.5, -1, 2, 2.5, {2.5, 3.2}, {1, 0}, 1, 0},
    };
    const double A[] = {1, 1, 0, 0, 1, 1};
    const double rl[] = {4, -INFINITY}, ru[] = {4, 6};
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); ++k)
    {
        const BoundCase *b = &cases[k];
        Fixture f;
        const double cl[] = {b->l0, 0, 3}, cu[] = {2, 10, 5}, c[] = {0, b->c1, 0};
        test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
        CHECK(open_fixture(&f) == 0);
        CHECK(pf_bound(f.ws, 1, PF_UPPER, 3.0, 1) == PF_OK);
        CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && pf_ws_check(f.ws));
        CHECK(f.ws->col_lo[1] == b->lower && f.ws->col_hi[1] == b->upper);
        /* Reduced: min c1 x1 s.t. x1 + x2 <= 6, x1 in [lower, upper]. */
        const double y[] = {0};
        CHECK(recover(&f, b->x, y, b->z) < 1e-12 && f.reduced_kkt < 1e-12);
        CHECK(f.y[0] == b->y0 && f.y[1] == b->y1);
        close_fixture(&f);
    }
    return 0;
}

/* A member of a cone keeps free bounds, so the doubleton row stays as a singleton
 * row. x0 + x1 = 1, x0 in [0, 1], (x1, x2) in a second-order cone. */
static int cone_partner(void)
{
    Fixture f;
    const double A[] = {1, 1, 0};
    const double rl[] = {1}, ru[] = {1};
    const double cl[] = {0, -INFINITY, -INFINITY}, cu[] = {1, INFINITY, INFINITY};
    const double c[] = {1, 0, 0};
    test_problem(&f.t, 1, 3, A, rl, ru, cl, cu, c);
    const int32_t members[] = {1, 2};
    const PreFOSCone soc = {PREFOS_SOC, 2, 0, 0.0, members};
    f.t.p.n_cones = 1;
    f.t.p.cones = &soc;
    CHECK(open_fixture(&f) == 0);
    const Snapshot before = snapshot(&f);
    CHECK(pf_substitute(f.ws, 1, 0, 0) == PF_REJECTED && unchanged(&f, before));
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(pf_ws_row_live(f.ws, 0) && pf_ws_row_len(f.ws, 0) == 1);
    CHECK(f.ws->row_lo[0] == 0.0 && f.ws->row_hi[0] == 1.0);
    CHECK(isinf(f.ws->col_lo[1]) && isinf(f.ws->col_hi[1]) && f.ws->c[1] == -1.0);
    close_fixture(&f);
    return 0;
}

/* ---- The primitive: certificates ---------------------------------------- */

/* The bound that x0 moves to x1 makes the reduced problem infeasible.
 *   x0 + x1 = 4,  x1 >= 5,  x0, x1 in [0, 10]. */
static int farkas_moved(void)
{
    Fixture f;
    const double A[] = {1, 1, 0, 1};
    const double rl[] = {4, 5}, ru[] = {4, INFINITY};
    const double cl[] = {0, 0}, cu[] = {10, 10}, c[] = {1, 1};
    test_problem(&f.t, 2, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->col_lo[1] == 0.0 && f.ws->col_hi[1] == 4.0);
    /* Reduced: x1 >= 5 and x1 <= 4: y = -1 on the row, z = 1 on the moved bound. */
    const double y[] = {-1}, z[] = {1};
    CHECK(replay(&f, PREFOS_FARKAS, NULL, y, z) == PF_OK);
    CHECK(test_farkas_residual(&f.t.p, f.y, f.z) < 1e-12);
    CHECK(test_support(&f.t.p, f.y, f.z) < -0.5 && f.y[0] == 1.0);
    close_fixture(&f);
    return 0;
}

/* The sides that a bounded singleton column leaves carry the certificate.
 *   x0 + x1 + x2 = 2,  x0 + x1 >= 3,  x2 in [0, 1]. */
static int farkas_kept(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 1, 1, 0};
    const double rl[] = {2, 3}, ru[] = {2, INFINITY};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 1}, c[] = {1, -1, 2};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 2, 0, 0) == PF_OK);
    /* Reduced: 1 <= x0 + x1 <= 2 and x0 + x1 >= 3. */
    const double y[] = {1, -1}, z[] = {0, 0};
    CHECK(replay(&f, PREFOS_FARKAS, NULL, y, z) == PF_OK);
    CHECK(test_farkas_residual(&f.t.p, f.y, f.z) < 1e-12);
    CHECK(test_support(&f.t.p, f.y, f.z) < -0.5 && f.z[2] == -1.0);
    close_fixture(&f);
    return 0;
}

/* A free column leaves two other rows.
 *   x0 - x1 = 0,  x0 + x2 >= 4,  x0 <= 1,  x0 free, x1 in [0, 10], x2 in [0, 2]. */
static int farkas_dropped(void)
{
    Fixture f;
    const double A[] = {1, -1, 0, 1, 0, 1, 1, 0, 0};
    const double rl[] = {0, 4, -INFINITY}, ru[] = {0, INFINITY, 1};
    const double cl[] = {-INFINITY, 0, 0}, cu[] = {INFINITY, 10, 2}, c[] = {3, 0, 0};
    test_problem(&f.t, 3, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK);
    CHECK(pf_ws_check(f.ws) && !pf_ws_row_live(f.ws, 0));
    CHECK(pf_ws_coef(f.ws, 1, 1) == 1.0 && pf_ws_coef(f.ws, 2, 1) == 1.0);
    /* Reduced: x1 + x2 >= 4, x1 <= 1, x2 <= 2. */
    const double y[] = {-1, 1}, z[] = {0, 1};
    CHECK(replay(&f, PREFOS_FARKAS, NULL, y, z) == PF_OK);
    CHECK(test_farkas_residual(&f.t.p, f.y, f.z) < 1e-12);
    CHECK(test_support(&f.t.p, f.y, f.z) < -0.5);
    close_fixture(&f);
    return 0;
}

/* Rays through the three outcomes of the row. */
static int rays(void)
{
    Fixture f;
    double slope = 0.0;
    /* Dropped: min -x0 s.t. x0 - x1 = 0, x0 >= 0, x1 free; the ray d0 = 1. */
    const double A1[] = {1, -1};
    const double rl1[] = {0}, ru1[] = {0}, cl1[] = {0, -INFINITY};
    const double cu1[] = {INFINITY, INFINITY}, c1[] = {-1, 0};
    test_problem(&f.t, 1, 2, A1, rl1, ru1, cl1, cu1, c1);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 1, 0, 0) == PF_OK);
    const double d1[] = {1};
    CHECK(replay(&f, PREFOS_RAY, d1, NULL, NULL) == PF_OK && f.x[1] == 1.0);
    CHECK(test_ray(&f.t.p, f.x, &slope) < 1e-12 && slope < -0.5);
    close_fixture(&f);
    /* Kept: min -x0 - x1 s.t. x0 - x1 + x2 = 0, x2 in [0, 1]; the ray (1, 1). */
    const double A2[] = {1, -1, 1};
    const double cl2[] = {0, 0, 0}, cu2[] = {INFINITY, INFINITY, 1};
    const double c2[] = {-1, -1, 0};
    test_problem(&f.t, 1, 3, A2, rl1, ru1, cl2, cu2, c2);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 2, 0, 0) == PF_OK);
    const double d2[] = {1, 1};
    CHECK(replay(&f, PREFOS_RAY, d2, NULL, NULL) == PF_OK && f.x[2] == 0.0);
    CHECK(test_ray(&f.t.p, f.x, &slope) < 1e-12 && slope < -1.5);
    close_fixture(&f);
    /* Moved: min -x2 s.t. x0 + x1 = 2, x0 - x2 <= 1, x0, x2 >= 0, x1 free: x1 <= 2
     * after the substitution; the ray (-1, 1) in (x1, x2). */
    const double A3[] = {1, 1, 0, 1, 0, -1};
    const double rl3[] = {2, -INFINITY}, ru3[] = {2, 1};
    const double cl3[] = {0, -INFINITY, 0}, cu3[] = {INFINITY, INFINITY, INFINITY};
    const double c3[] = {0, 0, -1};
    test_problem(&f.t, 2, 3, A3, rl3, ru3, cl3, cu3, c3);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && f.ws->col_hi[1] == 2.0);
    const double d3[] = {-1, 1};
    CHECK(replay(&f, PREFOS_RAY, d3, NULL, NULL) == PF_OK && f.x[0] == 1.0);
    CHECK(test_ray(&f.t.p, f.x, &slope) < 1e-12 && slope < -0.5);
    close_fixture(&f);
    return 0;
}

/* ---- The primitive: inequality rows ------------------------------------- */

/* The cost of x2 pushes the row to its lower side, which it meets before x2 >= -10;
 * x2 <= 3 is left on the row as s = x0 + x1 >= -2.
 *   min x0 + x1 + 2 x2  s.t.  1 <= x0 + x1 + x2 <= 5,
 *   x0, x1 in [0, 2], x2 in [-10, 3]. */
static int inequality_kept(void)
{
    Fixture f;
    const double A[] = {1, 1, 1};
    const double rl[] = {1}, ru[] = {5}, cl[] = {0, 0, -10}, cu[] = {2, 2, 3};
    const double c[] = {1, 1, 2};
    test_problem(&f.t, 1, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute_settles_side(f.ws, 2, 0));
    CHECK(pf_substitute(f.ws, 2, 0, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(f.ws->live_rows == 1 && f.ws->row_lo[0] == -2.0 &&
          f.ws->row_hi[0] > 1e300);
    CHECK(f.ws->c[0] == -1.0 && f.ws->c[1] == -1.0 && f.ws->c0 == 2.0);
    /* Reduced: min -x0 - x1 + 2 s.t. x0 + x1 >= -2: x = (2, 2), z = (1, 1). */
    const double x[] = {2, 2}, y[] = {0}, z[] = {1, 1};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(f.x[2] == -3.0 && f.y[0] == -2.0 && f.z[2] == 0.0);
    close_fixture(&f);
    return 0;
}

/* The row implies both bounds of x1, and its cost pushes -x1 up: the row goes at
 * its upper side, x1 = x0 - 3.
 *   min x1  s.t.  -2 <= x0 - x1 <= 3,  x0 in [0, 1], x1 in [-5, 5]. */
static int inequality_dropped(void)
{
    Fixture f;
    const double A[] = {1, -1};
    const double rl[] = {-2}, ru[] = {3}, cl[] = {0, -5}, cu[] = {1, 5};
    const double c[] = {0, 1};
    test_problem(&f.t, 1, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 1, 0, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(!pf_ws_row_live(f.ws, 0) && f.ws->c[0] == 1.0 && f.ws->c0 == -3.0);
    /* Reduced: min x0 - 3: x0 = 0, z0 = -1. */
    const double x[] = {0}, y[] = {0}, z[] = {-1};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(f.x[1] == -3.0 && f.y[0] == 1.0);
    close_fixture(&f);
    return 0;
}

/* Without a cost, x0 can take the row to its upper side, which it meets before x0
 * <= 10; x0 >= 0 moves to x1 as x1 <= 4, where the optimum puts x1.
 *   min -x1  s.t.  x0 + x1 <= 4,  x0 in [0, 10], x1 in [1, 5]. */
static int inequality_moved(void)
{
    Fixture f;
    const double A[] = {1, 1};
    const double rl[] = {-INFINITY}, ru[] = {4}, cl[] = {0, 1}, cu[] = {10, 5};
    const double c[] = {0, -1};
    test_problem(&f.t, 1, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(!pf_ws_row_live(f.ws, 0) && f.ws->col_lo[1] == 1.0 &&
          f.ws->col_hi[1] == 4.0);
    /* Reduced: min -x1, x1 in [1, 4]: x1 = 4 with z1 = 1 on the moved bound. */
    const double x[] = {4}, y[] = {0}, z[] = {1};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(f.x[0] == 0.0 && f.y[0] == 1.0 && f.z[0] == -1.0 && f.z[1] == 0.0);
    close_fixture(&f);
    return 0;
}

/* Certificates through an inequality row: x0 <= 4 - x1 moves to x1 <= 4, which
 * contradicts x1 >= 5; and an improving ray of min -x0 s.t. x0 <= x1. */
static int inequality_certificates(void)
{
    Fixture f;
    const double A[] = {1, 1, 0, 1};
    const double rl[] = {-INFINITY, 5}, ru[] = {4, INFINITY};
    const double cl[] = {0, 0}, cu[] = {10, 10}, c[] = {0, 0};
    test_problem(&f.t, 2, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && f.ws->col_hi[1] == 4.0);
    /* Reduced: x1 >= 5 and x1 <= 4: y = -1 on the row, z = 1 on the moved bound. */
    const double y[] = {-1}, z[] = {1};
    CHECK(replay(&f, PREFOS_FARKAS, NULL, y, z) == PF_OK);
    CHECK(test_farkas_residual(&f.t.p, f.y, f.z) < 1e-12);
    CHECK(test_support(&f.t.p, f.y, f.z) < -0.5 && f.y[0] == 1.0);
    close_fixture(&f);
    const double A2[] = {1, -1};
    const double rl2[] = {-INFINITY}, ru2[] = {0}, cl2[] = {0, 0};
    const double cu2[] = {INFINITY, INFINITY}, c2[] = {-1, 0};
    test_problem(&f.t, 1, 2, A2, rl2, ru2, cl2, cu2, c2);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && f.ws->c[1] == -1.0);
    /* Reduced: min -x1, x1 >= 0: the ray d1 = 1. */
    const double d[] = {1};
    double slope = 0.0;
    CHECK(replay(&f, PREFOS_RAY, d, NULL, NULL) == PF_OK && f.x[0] == 1.0);
    CHECK(test_ray(&f.t.p, f.x, &slope) < 1e-12 && slope < -0.5);
    close_fixture(&f);
    return 0;
}

/* A free singleton column leaves nothing of its row, so its small pivot is not
 * tested; recovery computes x0 from the row.
 *   min 0.001 x0  s.t.  0.001 x0 + x1 + x2 = 1,  x1 + x2 <= 5,
 *   x0 free, x1, x2 in [0, 10]. */
static int free_small_pivot(void)
{
    Fixture f;
    const double A[] = {0.001, 1, 1, 0, 1, 1};
    const double rl[] = {1, -INFINITY}, ru[] = {1, 5};
    const double cl[] = {-INFINITY, 0, 0}, cu[] = {INFINITY, 10, 10};
    const double c[] = {0.001, 0, 0};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && !pf_ws_row_live(f.ws, 0));
    CHECK(f.ws->c[1] == -1.0 && f.ws->c[2] == -1.0 && f.ws->c0 == 1.0);
    /* Reduced: min -x1 - x2 + 1 s.t. x1 + x2 <= 5: x = (5, 0), y = 1. */
    const double x[] = {5, 0}, y[] = {1}, z[] = {0, 0};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(fabs(f.x[0] + 4000.0) < 1e-9 && f.y[0] == -1.0);
    close_fixture(&f);
    /* The same column in an inequality row, pushed to its lower side. */
    const double rl2[] = {1, -INFINITY}, ru2[] = {3, 5};
    test_problem(&f.t, 2, 3, A, rl2, ru2, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && !pf_ws_row_live(f.ws, 0));
    close_fixture(&f);
    return 0;
}

/*   row 0: x0 + x1 + x2 + x4 <= 4,   row 1: x1 + x3 >= 1,
 *   x0, x1 in [0, 1], x2 in [0, 5], x3 in [0.5, 10], x4 >= 0 with a quadratic term,
 *   c = (-1, 0, 1, 0, -1). */
static int inequality_rejections(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 0, 1, 0, 1, 0, 1, 0};
    const double rl[] = {-INFINITY, 1}, ru[] = {4, INFINITY};
    const double cl[] = {0, 0, 0, 0.5, 0}, cu[] = {1, 1, 5, 10, INFINITY};
    const double c[] = {-1, 0, 1, 0, -1};
    test_problem(&f.t, 2, 5, A, rl, ru, cl, cu, c);
    const double Q[25] = {[24] = 1.0};
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    const Snapshot before = snapshot(&f);
    CHECK(pf_substitute(f.ws, 2, 0, 0) == PF_REJECTED); /* pushed to the side -inf */
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_REJECTED); /* implies only x0 <= 4 */
    CHECK(pf_substitute(f.ws, 1, 0, 0) == PF_REJECTED); /* x1 is in two rows */
    CHECK(pf_substitute(f.ws, 3, 1, 0) == PF_REJECTED); /* x3 >= 0.5 not implied */
    CHECK(pf_substitute(f.ws, 4, 0, 0) == PF_REJECTED); /* x4 is quadratic */
    CHECK(unchanged(&f, before));
    for (int32_t j = 0; j < 5; ++j)
        CHECK(!pf_substitute_settles_side(f.ws, j, j == 3 ? 1 : 0));
    /* Pushed up instead, x2 reaches the upper side before x2 <= 5. */
    pf_ws_add_cost(f.ws, 2, -2.0);
    CHECK(pf_substitute_settles_side(f.ws, 2, 0));
    CHECK(pf_substitute(f.ws, 2, 0, 0) == PF_OK && pf_ws_check(f.ws));
    close_fixture(&f);
    return 0;
}

/* ---- The primitive: rejections ------------------------------------------ */

/*   row 0: x0 + x1 + x2 = 3        row 2: 0.001 x0 + x1 + x3 = 1
 *   row 1: x0 + x1 <= 4            row 3: x3 = 2
 *   x2 has a quadratic term. */
static int rejections(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 0, 1, 1, 0, 0, 0.001, 1, 0, 1, 0, 0, 0, 1};
    const double rl[] = {3, -INFINITY, 1, 2}, ru[] = {3, 4, 1, 2};
    const double cl[] = {0, 0, 0, 0}, cu[] = {10, 10, 10, 10}, c[] = {0, 0, 0, 0};
    test_problem(&f.t, 4, 4, A, rl, ru, cl, cu, c);
    const double Q[16] = {[10] = 1.0};
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    Snapshot before = snapshot(&f);
    CHECK(pf_substitute(f.ws, 0, 1, 0) == PF_REJECTED); /* not an equality */
    CHECK(pf_substitute(f.ws, 3, 0, 0) == PF_REJECTED); /* x3 is not in row 0 */
    CHECK(pf_substitute(f.ws, 0, 2, 0) == PF_REJECTED); /* pivot 0.001 against 1 */
    CHECK(pf_substitute(f.ws, 2, 0, 0) == PF_REJECTED); /* Q gains 3, loses 1 */
    CHECK(pf_substitute(f.ws, 3, 3, 0) ==
          PF_REJECTED); /* nothing to substitute in */
    CHECK(pf_substitute(f.ws, -1, 0, 0) == PF_REJECTED);
    CHECK(pf_substitute(f.ws, 0, 7, 0) == PF_REJECTED);
    CHECK(unchanged(&f, before));
    CHECK(pf_substitute(f.ws, 1, 2, 0) == PF_OK && pf_ws_check(f.ws));
    before = snapshot(&f);
    CHECK(pf_substitute(f.ws, 1, 2, 0) == PF_REJECTED); /* x1 is gone */
    CHECK(pf_substitute(f.ws, 3, 2, 0) == PF_REJECTED); /* row 2 is an inequality */
    CHECK(unchanged(&f, before));
    close_fixture(&f);
    /* x0 + 100 x1 = 1, x0 + x1 <= 5: x0 passes the pivot test, but the other row
     * would receive 100 times x1. x1 is a fine pivot. */
    const double A2[] = {1, 100, 1, 1};
    const double rl2[] = {1, -INFINITY}, ru2[] = {1, 5};
    test_problem(&f.t, 2, 2, A2, rl2, ru2, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    before = snapshot(&f);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_REJECTED && unchanged(&f, before));
    CHECK(pf_substitute(f.ws, 1, 0, 0) == PF_OK && pf_ws_check(f.ws));
    close_fixture(&f);
    /* A singleton column has no other rows to grow: the same pivot is accepted. */
    const double A3[] = {1, 100, 100, 0, 1, 1};
    test_problem(&f.t, 2, 3, A3, rl2, ru2, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && pf_ws_check(f.ws));
    close_fixture(&f);
    /* With nothing to grow, nothing tests 0.001 against 1 (clipped_pivot). */
    const double A4[] = {0.001, 1, 1, 0, 1, 1};
    test_problem(&f.t, 2, 3, A4, rl2, ru2, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && pf_ws_check(f.ws));
    close_fixture(&f);
    return 0;
}

/* A bounded singleton column whose pivot is far below its row's largest entry
 * (SDPLIB arch: a slack of coefficient 1 in rows up to 6,930): nothing receives the
 * row, so the substitution only moves the bound of x0 into a side and the cost
 * into the objective; the record keeps the bounds of x0, and recovery clips x0
 * into them.
 *   min -2^-10 x0 + x1 - 2 x2  s.t.  x0 + 1024 x1 + 1024 x2 = 2,  x1 + x2 <= 5,
 *   x0 >= 0, x1, x2 in [0, 10]. */
static int clipped_pivot(void)
{
    Fixture f;
    const double A[] = {1, 1024, 1024, 0, 1, 1};
    const double rl[] = {2, -INFINITY}, ru[] = {2, 5};
    const double cl[] = {0, 0, 0}, cu[] = {INFINITY, 10, 10};
    const double c[] = {-0x1p-10, 1, -2};
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(pf_ws_row_live(f.ws, 0) && f.ws->row_lo[0] == -INFINITY &&
          f.ws->row_hi[0] == 2.0);
    CHECK(f.ws->c[1] == 2.0 && f.ws->c[2] == -1.0 && f.ws->c0 == -0x1p-9);
    /* the record: 6 entries, the bounds of x0, the row's other 2 entries */
    CHECK(f.tape.count == 1 && pf_tape_record(&f.tape, 0).len == 10);
    /* Reduced: min 2 x1 - x2 - 2^-9 s.t. 1024 (x1 + x2) <= 2, x1 + x2 <= 5:
     * x = (0, 2^-9), y = (2^-10, 0); x0 = 0 at its bound, y0 = y' - c0 / a0. */
    const double x[] = {0, 0x1p-9}, y[] = {0x1p-10, 0}, z[] = {-3, 0};
    CHECK(recover(&f, x, y, z) < 1e-12 && f.reduced_kkt < 1e-12);
    CHECK(f.x[0] == 0.0 && f.y[0] == 0x1p-9 && f.z[0] == -0x1p-10);
    /* A reduced point beyond the side by 2^-10 would put x0 at -2^-10: it is
     * clipped to 0, and row 0 misses its side by the same 2^-10. */
    const double beyond[] = {0, 0x1p-9 + 0x1p-20};
    CHECK(replay(&f, PREFOS_PRIMAL, beyond, NULL, NULL) == PF_OK);
    CHECK(f.x[0] == 0.0 && f.x[0] + 1024.0 * (f.x[1] + f.x[2]) - 2.0 == 0x1p-10);
    close_fixture(&f);
    /* A pivot the test accepts keeps the record of before: x0 is not clipped. */
    const double A2[] = {1, 1, 1, 0, 1, 1};
    test_problem(&f.t, 2, 3, A2, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK);
    CHECK(f.tape.count == 1 && pf_tape_record(&f.tape, 0).len == 8);
    const double beyond2[] = {0, 2.5};
    CHECK(replay(&f, PREFOS_PRIMAL, beyond2, NULL, NULL) == PF_OK && f.x[0] == -0.5);
    close_fixture(&f);
    /* A ray: min -x1 s.t. x0 - 1024 x1 - 1024 x2 = 0, x >= 0; reduced, -1024 (x1
     * + x2) <= 0 and the ray d = (1, 0), which recovers d0 = 1024. */
    const double A3[] = {1, -1024, -1024}, rl3[] = {0}, ru3[] = {0};
    const double cu3[] = {INFINITY, INFINITY, INFINITY}, c3[] = {0, -1, 0};
    test_problem(&f.t, 1, 3, A3, rl3, ru3, cl, cu3, c3);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK);
    const double d[] = {1, 0};
    double slope = 0.0;
    CHECK(replay(&f, PREFOS_RAY, d, NULL, NULL) == PF_OK && f.x[0] == 1024.0);
    CHECK(test_ray(&f.t.p, f.x, &slope) < 1e-12 && slope < -0.5);
    close_fixture(&f);
    /* Of x0 - 1024 x1 = 0, x0 in [0, 1], x1 takes the bounds of x0, scaled by
     * 2^-10, and the row goes (SUB_MOVED); x0 is clipped all the same. */
    const double cu4[] = {1, INFINITY};
    test_problem(&f.t, 1, 2, A3, rl3, ru3, cl, cu4, c3);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && !pf_ws_row_live(f.ws, 0));
    CHECK(f.ws->col_lo[1] == 0.0 && f.ws->col_hi[1] == 0x1p-10);
    const double beyond4[] = {0x1p-10 + 0x1p-30};
    CHECK(replay(&f, PREFOS_PRIMAL, beyond4, NULL, NULL) == PF_OK && f.x[0] == 1.0);
    close_fixture(&f);
    return 0;
}

/* What the objective takes from a pivot below nm.pivot of its row, of a column with
 * a bound, stays within growth times the objective's scale, its largest input cost
 * (pf_unreceived_pivot):
 *   min x0 + x1 - 2 x2  s.t.  2^-30 x0 + x1 + x2 = 1,  x1 + x2 <= 5,
 *   x0 >= 0, x1, x2 in [0, 10].
 * Substituting x0 would put entries of 2^30 into an objective of 2, and into the
 * multiplier of row 0: refused, and so in the inequality row 1 <= 2^-30 x0 + x1 +
 * x2 <= 3 with the cost -1, which settles its upper side. A cost of zero writes
 * nothing, and the same pivot passes; so does a free x0, whose multiplier every dual
 * solution has. */
static int objective_scale(void)
{
    Fixture f;
    const double A[] = {0x1p-30, 1, 1, 0, 1, 1};
    const double rl[] = {1, -INFINITY}, ru[] = {1, 5}, ru2[] = {3, 5};
    const double cl[] = {0, 0, 0}, cl2[] = {-INFINITY, 0, 0};
    const double cu[] = {INFINITY, 10, 10};
    const double c[] = {1, 1, -2}, c2[] = {-1, 1, -2}, c3[] = {0, 1, -2};
    for (int k = 0; k < 2; ++k)
    {
        test_problem(&f.t, 2, 3, A, rl, k ? ru2 : ru, cl, cu, k ? c2 : c);
        CHECK(open_fixture(&f) == 0);
        CHECK(f.ws->cost_scale == 2.0 &&
              (k == 0 || pf_substitute_settles_side(f.ws, 0, 0)));
        CHECK(!pf_substitution_pivot(f.ws, 0, 0x1p-30, 1.0, 2.0) &&
              !pf_clipped_singleton(f.ws, 0, 0x1p-30, 1.0));
        const Snapshot before = snapshot(&f);
        CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_REJECTED && unchanged(&f, before));
        close_fixture(&f);
    }
    /* A pure slack: the row keeps the bound of x0, x1 + x2 <= 1, the objective is as
     * it was, and the record keeps the bounds of x0 to clip it (10 entries). */
    test_problem(&f.t, 2, 3, A, rl, ru, cl, cu, c3);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_clipped_singleton(f.ws, 0, 0x1p-30, 1.0));
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(f.ws->row_lo[0] == -INFINITY && f.ws->row_hi[0] == 1.0);
    CHECK(f.ws->c[1] == 1.0 && f.ws->c[2] == -2.0 && f.ws->c0 == 0.0);
    CHECK(f.tape.count == 1 && pf_tape_record(&f.tape, 0).len == 10);
    close_fixture(&f);
    /* A free x0: y0 = -2^30 and z0 = 0 in every dual solution, and the objective
     * takes the reduced costs it leaves. */
    test_problem(&f.t, 2, 3, A, rl, ru, cl2, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && !pf_ws_row_live(f.ws, 0));
    CHECK(f.ws->c[1] == 1.0 - 0x1p30 && f.ws->c[2] == -2.0 - 0x1p30 &&
          f.ws->c0 == 0x1p30);
    close_fixture(&f);
    return 0;
}

/* Bounds moved from x0 cross those of x1: x0 + x1 = 10, x0 in [0, 2], x1 in [0, u].
 */
static int infeasible_transfer(void)
{
    Fixture f;
    const double A[] = {1, 1};
    const double rl[] = {10}, ru[] = {10};
    const double cl[] = {0, 0}, cu[] = {2, 5}, c[] = {0, 0};
    test_problem(&f.t, 1, 2, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    const Snapshot before = snapshot(&f);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_INFEASIBLE && unchanged(&f, before));
    close_fixture(&f);
    /* Within tolerance the moved lower bound 8 closes x1 at its upper bound. */
    const double cu2[] = {2, 8 - 1e-9};
    test_problem(&f.t, 1, 2, A, rl, ru, cl, cu2, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(f.ws->col_lo[1] == 8 - 1e-9 && f.ws->col_hi[1] == 8 - 1e-9);
    close_fixture(&f);
    /* Further apart, the row decides (design §11): x0 + 1e-9 x1 = 10 with x0 in
     * [0, 10 - 5e-8] moves x1 into [50, 1e10], far past its bounds [0, 10], yet the
     * row is met within its tolerance at x0 = 10 - 5e-8, x1 = 10. The excess is that
     * tolerance divided by 1e-9, and the substitution is refused. */
    const double A3[] = {1, 1e-9}, cu3[] = {10 - 5e-8, 10};
    test_problem(&f.t, 1, 2, A3, rl, ru, cl, cu3, c);
    CHECK(open_fixture(&f) == 0);
    const Snapshot same = snapshot(&f);
    CHECK(pf_substitute(f.ws, 0, 0, 0) == PF_REJECTED && unchanged(&f, same));
    close_fixture(&f);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(free_singleton, failures);
    RUN(inequality_kept, failures);
    RUN(inequality_dropped, failures);
    RUN(inequality_moved, failures);
    RUN(inequality_certificates, failures);
    RUN(inequality_rejections, failures);
    RUN(free_small_pivot, failures);
    RUN(singleton_at_bound, failures);
    RUN(singleton_inside, failures);
    RUN(singleton_negative_pivot, failures);
    RUN(doubleton_bounds, failures);
    RUN(several_rows, failures);
    RUN(row_emptied, failures);
    RUN(bound_before_kept, failures);
    RUN(bound_before_moved, failures);
    RUN(cone_partner, failures);
    RUN(farkas_moved, failures);
    RUN(farkas_kept, failures);
    RUN(farkas_dropped, failures);
    RUN(rays, failures);
    RUN(rejections, failures);
    RUN(clipped_pivot, failures);
    RUN(objective_scale, failures);
    RUN(infeasible_transfer, failures);
    return failures != 0;
}
