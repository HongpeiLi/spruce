/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* fix, substitute, eliminate and eliminate_block over the columns of G, and the
 * affine orthants (restrict_cone, ORTHANT), round trip (design §7, §10): each case
 * is applied, a point of the reduced problem is given by hand and checked on the
 * reduced problem, and the recovered point must pass the original problem's
 * measures, by prefos_evaluate, which shares no code with recovery: PRIMAL,
 * PRIMAL_DUAL with the multipliers of G, FARKAS and RAY. The counts of G's change,
 * its growth and tiny-entry guards, and the independence of blocks over rows of G
 * are checked against the commits. */

#include "core/maintain.h"
#include "primitives/primitives.h"
#include "recover/recover.h"
#include "support.h"
#include "test.h"

#include <stdlib.h>

#define C_MAX 16
#define EXACT 1e-12

typedef struct
{
    int64_t a_start[C_MAX + 1], g_start[C_MAX + 1], q_start[C_MAX + 1];
    int32_t a_col[C_MAX * C_MAX], g_col[C_MAX * C_MAX], q_col[C_MAX * C_MAX];
    double a_val[C_MAX * C_MAX], g_val[C_MAX * C_MAX], q_val[C_MAX * C_MAX];
    double row_lo[C_MAX], row_hi[C_MAX], col_lo[C_MAX], col_hi[C_MAX], c[C_MAX];
    double h[C_MAX];
    PreFOSCone affine[8];
    PreFOSProblem p;
} Conic;

static void conic_linear(Conic *t, int32_t m, int32_t n, const double *A,
                         const double *rl, const double *ru, const double *cl,
                         const double *cu, const double *c)
{
    memset(t, 0, sizeof(*t));
    test_csr(m, n, A, t->a_start, t->a_col, t->a_val);
    memcpy(t->row_lo, rl, (size_t) m * sizeof(double));
    memcpy(t->row_hi, ru, (size_t) m * sizeof(double));
    memcpy(t->col_lo, cl, (size_t) n * sizeof(double));
    memcpy(t->col_hi, cu, (size_t) n * sizeof(double));
    memcpy(t->c, c, (size_t) n * sizeof(double));
    t->p.n = n;
    t->p.A = (PreFOSSparse){m, n, t->a_start[m], t->a_start, t->a_col, t->a_val};
    t->p.row_lower = t->row_lo;
    t->p.row_upper = t->row_hi;
    t->p.col_lower = t->col_lo;
    t->p.col_upper = t->col_hi;
    t->p.c = t->c;
}

static void conic_affine(Conic *t, int32_t rows, const double *G, const double *h,
                         int32_t count, const PreFOSCone *affine)
{
    const int32_t n = t->p.n;
    test_csr(rows, n, G, t->g_start, t->g_col, t->g_val);
    memcpy(t->h, h, (size_t) rows * sizeof(double));
    memcpy(t->affine, affine, (size_t) count * sizeof(PreFOSCone));
    t->p.G =
        (PreFOSSparse){rows, n, t->g_start[rows], t->g_start, t->g_col, t->g_val};
    t->p.h = t->h;
    t->p.n_affine = count;
    t->p.affine = t->affine;
}

/* Adds x'Qx / 2, Q given densely by its upper triangle. */
static void conic_quadratic(Conic *t, const double *Q)
{
    const int32_t n = t->p.n;
    double upper[C_MAX * C_MAX] = {0};
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = i; j < n; ++j) upper[i * n + j] = Q[i * n + j];
    test_csr(n, n, upper, t->q_start, t->q_col, t->q_val);
    t->p.Q = (PreFOSSparse){n, n, t->q_start[n], t->q_start, t->q_col, t->q_val};
}

static PreFOSCone cone(PreFOSConeType type, int32_t dim)
{
    PreFOSCone k;
    memset(&k, 0, sizeof(k));
    k.type = type;
    k.dim = dim;
    return k;
}

/* ---- Fixture ------------------------------------------------------------ */

typedef struct
{
    Conic t;
    PfModel model;
    PfTape tape;
    PfWorkspace *ws;
    /* the recovered point, in the input's numbering (y over every workspace row) */
    double x[C_MAX], y[4 * C_MAX], z[C_MAX], affine_z[C_MAX];
    PreFOSResiduals reduced, original; /* the measures of both points */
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

/* A point of the reduced problem, in its own numbering. */
typedef struct
{
    const double *x, *y, *z, *affine_z;
} Point;

/* Measures the point on the reduced problem, places it at its workspace indices,
 * replays the tape, derives z on the input and measures the recovered point on the
 * input. */
static PfStatus replay(Fixture *f, PreFOSRecovery kind, Point in)
{
    PfModel reduced;
    int32_t *col_of, *row_of, *affine_of, g;
    if (pf_ws_emit(f->ws, &reduced, &col_of, &row_of) != PF_OK) return PF_NO_MEMORY;
    if (pf_ws_affine_map(f->ws, &affine_of, &g) != PF_OK) return PF_NO_MEMORY;
    PreFOSProblem view;
    PreFOSCone cones[16];
    pf_model_view(&reduced, &view, cones);
    const PreFOSPointView point = {in.x, in.y, in.z, in.affine_z};
    if (prefos_evaluate(&view, kind, &point, &f->reduced) != PREFOS_OK)
        return PF_INVALID;
    memset(f->x, 0, sizeof(f->x));
    memset(f->y, 0, sizeof(f->y));
    memset(f->z, 0, sizeof(f->z));
    memset(f->affine_z, 0, sizeof(f->affine_z));
    for (int32_t k = 0; k < reduced.n; ++k)
    {
        if (in.x) f->x[col_of[k]] = in.x[k];
        if (in.z) f->z[col_of[k]] = in.z[k];
    }
    for (int32_t r = 0; in.y && r < reduced.m; ++r) f->y[row_of[r]] = in.y[r];
    for (int32_t r = 0; in.affine_z && r < g; ++r)
        f->affine_z[affine_of[r]] = in.affine_z[r];
    PfRecoverState state = {.kind = kind,
                            .tolerance = 1e-9,
                            .x = f->x,
                            .y = f->y,
                            .z = f->z,
                            .affine_z = f->affine_z};
    PfStatus status = pf_replay(&f->tape, &state, false);
    if (kind == PREFOS_PRIMAL_DUAL || kind == PREFOS_FARKAS)
        pf_derive_z(&f->model, kind, f->x, f->y, f->affine_z, f->z);
    const PreFOSPointView out = {f->x, f->y, f->z, f->affine_z};
    if (status == PF_OK &&
        prefos_evaluate(&f->t.p, kind, &out, &f->original) != PREFOS_OK)
        status = PF_INVALID;
    pf_model_free(&reduced);
    free(col_of);
    free(row_of);
    free(affine_of);
    return status;
}

/* Whether the measures of a kind vanish: a solution, or a certificate. */
static bool passes(PreFOSRecovery kind, const PreFOSResiduals *r)
{
    switch (kind)
    {
        case PREFOS_PRIMAL:
            return r->primal_residual <= EXACT;
        case PREFOS_PRIMAL_DUAL:
            return r->primal_residual <= EXACT && r->dual_residual <= EXACT &&
                   r->dual_cone_residual <= EXACT && r->complementarity <= EXACT &&
                   r->objective_gap <= EXACT;
        case PREFOS_FARKAS:
            return r->dual_residual <= EXACT && r->dual_cone_residual <= EXACT &&
                   r->certificate_value < -1e-3;
        case PREFOS_RAY:
            return r->primal_residual <= EXACT && r->dual_residual <= EXACT &&
                   r->certificate_value < -1e-3;
    }
    return false;
}

/* The reduced point passes on the reduced problem, and the recovered one on the
 * input. */
static bool round_trip(Fixture *f, PreFOSRecovery kind, Point in)
{
    return replay(f, kind, in) == PF_OK && passes(kind, &f->reduced) &&
           passes(kind, &f->original);
}

/* What a rejected primitive must leave as it was. */
typedef struct
{
    int64_t records, nnz, g_nnz, size;
    int32_t rows, cols;
} Snapshot;

static Snapshot snapshot(const Fixture *f)
{
    const Snapshot s = {f->tape.count, f->ws->A.nnz,     f->ws->G.nnz,
                        f->tape.size,  f->ws->live_rows, f->ws->live_cols};
    return s;
}

static bool unchanged(const Fixture *f, Snapshot s)
{
    const Snapshot now = snapshot(f);
    return pf_ws_check(f->ws) && memcmp(&now, &s, sizeof(s)) == 0;
}

/* ---- fix: h += v g ------------------------------------------------------ */

typedef enum
{
    OPTIMAL,
    INFEASIBLE,
    UNBOUNDED
} Case;

/* Three columns, x2 in [1, 1]; the SOC (x0 + 2, x1 - x2, x2 + 1); one row:
 *   OPTIMAL     min x0 - x2  s.t.  x0 + x1 + x2 <= 5:  x = (0, 1, 1)
 *   INFEASIBLE  x0 <= -5, while x0 + 2 >= 0
 *   UNBOUNDED   min -x1  s.t.  x0 + x1 + x2 >= 0:  the ray (1, 1, 0) */
static void fix_model(Conic *t, Case kind)
{
    const double rows[3][3] = {{1, 1, 1}, {1, 0, 0}, {1, 1, 1}};
    const double rl[3] = {-INFINITY, -INFINITY, 0}, ru[3] = {5, -5, INFINITY};
    const double cost[3][3] = {{1, 0, -1}, {0, 0, 0}, {0, -1, 0}};
    const double cl[] = {-INFINITY, -INFINITY, 1}, cu[] = {INFINITY, INFINITY, 1};
    conic_linear(t, 1, 3, rows[kind], &rl[kind], &ru[kind], cl, cu, cost[kind]);
    const double G[] = {1, 0, 0, 0, 1, -1, 0, 0, 1}, h[] = {2, 0, 1};
    const PreFOSCone soc = cone(PREFOS_SOC, 3);
    conic_affine(t, 3, G, h, 1, &soc);
}

static int fix_column_of_g(void)
{
    for (Case kind = OPTIMAL; kind <= UNBOUNDED; ++kind)
    {
        Fixture f;
        fix_model(&f.t, kind);
        CHECK(open_fixture(&f) == 0);
        CHECK(pf_fix(f.ws, 2, 1.0, PF_FIX_BOUNDS) == PF_OK && pf_ws_check(f.ws));
        CHECK(f.ws->h[0] == 2.0 && f.ws->h[1] == -1.0 && f.ws->h[2] == 2.0);
        CHECK(f.ws->G.nnz == 2 && pf_ws_col_affine_len(f.ws, 2) == 0);
        if (kind == OPTIMAL)
        {
            const double x[] = {0, 1}, y[] = {0}, z[] = {0, 0}, az[] = {-1, 0, 1};
            CHECK(round_trip(&f, PREFOS_PRIMAL, (Point){x, NULL, NULL, NULL}));
            CHECK(f.x[2] == 1.0 && f.original.primal_objective == -1.0);
            CHECK(round_trip(&f, PREFOS_PRIMAL_DUAL, (Point){x, y, z, az}));
            CHECK(f.z[2] == 0.0 && f.affine_z[2] == 1.0);
        }
        else if (kind == INFEASIBLE)
        {
            const double y[] = {2}, z[] = {0, 0}, az[] = {-2, 0, -1};
            CHECK(round_trip(&f, PREFOS_FARKAS, (Point){NULL, y, z, az}));
            CHECK(f.z[2] == 1.0); /* g'affine_z moves to the bound of x2 */
        }
        else
        {
            const double d[] = {1, 1};
            CHECK(round_trip(&f, PREFOS_RAY, (Point){d, NULL, NULL, NULL}));
            CHECK(f.x[2] == 0.0);
        }
        close_fixture(&f);
    }
    return 0;
}

/* ---- substitute: G += g e', h += e_0 g ---------------------------------- */

/* Three columns, x0 and x2 free (x2 in [-5, 5] when `bounded`), x1 in [0, 10] (in
 * [0, inf) for UNBOUNDED); the SOC (x0 + 2, x1 - x2, x2 + 1); x1 + x2 = 2:
 *   OPTIMAL     min x0 - x1 / 2 - 3 x2 / 2:  x = (0, 1, 1), y = 1/2,
 *               affine_z = (-1, 0, 1)
 *   INFEASIBLE  with x0 <= -5
 *   UNBOUNDED   min -x0:  the ray (3, 1, -1) */
static void sub_model(Conic *t, Case kind, bool bounded)
{
    const int32_t m = kind == INFEASIBLE ? 2 : 1;
    const double A[] = {0, 1, 1, 1, 0, 0};
    const double rl[] = {2, -INFINITY}, ru[] = {2, -5};
    const double cost[3][3] = {{1, -0.5, -1.5}, {0, 0, 0}, {-1, 0, 0}};
    const double cl[] = {-INFINITY, 0, bounded ? -5 : -INFINITY};
    const double cu[] = {INFINITY, kind == UNBOUNDED ? INFINITY : 10,
                         bounded ? 5 : INFINITY};
    conic_linear(t, m, 3, A, rl, ru, cl, cu, cost[kind]);
    const double G[] = {1, 0, 0, 0, 1, -1, 0, 0, 1}, h[] = {2, 0, 1};
    const PreFOSCone soc = cone(PREFOS_SOC, 3);
    conic_affine(t, 3, G, h, 1, &soc);
}

typedef PfStatus (*Substitution)(PfWorkspace *, int32_t, int32_t, int32_t);

static int substitute_case(Substitution substitute, Case kind, bool bounded)
{
    Fixture f;
    sub_model(&f.t, kind, bounded);
    CHECK(open_fixture(&f) == 0);
    CHECK(substitute(f.ws, 2, 0, 0) == PF_OK && pf_ws_check(f.ws));
    /* x2 = 2 - x1: G becomes (x0 + 2, 2 x1 - 2, -x1 + 3), one entry fewer. */
    CHECK(f.ws->G.nnz == 3 && f.ws->h[1] == -2.0 && f.ws->h[2] == 3.0);
    CHECK(pf_ws_affine_len(f.ws, 2) == 1 &&
          f.ws->G.val[f.ws->G.span[2].start] == -1.0);
    CHECK(!pf_ws_row_live(f.ws, 0) && pf_ws_col_affine_len(f.ws, 2) == 0);
    /* Bounded, x2's bounds move to x1: 2 - x1 in [-5, 5] leaves x1 in [0, 7]. */
    CHECK(f.ws->col_hi[1] == (kind == UNBOUNDED ? INFINITY : bounded ? 7.0 : 10.0));
    if (kind == OPTIMAL)
    {
        const double x[] = {0, 1}, z[] = {0, 0}, az[] = {-1, 0, 1};
        CHECK(round_trip(&f, PREFOS_PRIMAL, (Point){x, NULL, NULL, NULL}));
        CHECK(f.x[2] == 1.0 && f.original.primal_objective == -2.0);
        CHECK(round_trip(&f, PREFOS_PRIMAL_DUAL, (Point){x, NULL, z, az}));
        CHECK(fabs(f.y[0] - 0.5) <= EXACT && f.z[2] == 0.0);
    }
    else if (kind == INFEASIBLE)
    {
        const double y[] = {2}, z[] = {0, -1}, az[] = {-2, 0, -1};
        CHECK(round_trip(&f, PREFOS_FARKAS, (Point){NULL, y, z, az}));
        CHECK(f.y[0] == 1.0 && f.y[1] == 2.0);
    }
    else
    {
        const double d[] = {3, 1};
        CHECK(round_trip(&f, PREFOS_RAY, (Point){d, NULL, NULL, NULL}));
        CHECK(f.x[2] == -1.0);
    }
    close_fixture(&f);
    return 0;
}

static int substitute_column_of_g(void)
{
    for (Case kind = OPTIMAL; kind <= UNBOUNDED; ++kind)
    {
        CHECK(substitute_case(pf_substitute, kind, false) == 0);
        CHECK(substitute_case(pf_eliminate, kind, false) == 0);
    }
    CHECK(substitute_case(pf_substitute, OPTIMAL, true) == 0);
    CHECK(substitute_case(pf_substitute, INFEASIBLE, true) == 0);
    return 0;
}

/* ---- restrict_cone, ORTHANT -------------------------------------------- */

/* Two free columns; a nonnegative cone (x0 + x1 - 1, x0 - x1 + 1) and an RSOC of
 * dimension 2, an orthant, (x0, x1):
 *   OPTIMAL     min x0 + 2 x1:  x = (1, 0), affine_z = (-1, 0, 0, -1)
 *   INFEASIBLE  with x0 + x1 <= 1/2
 *   UNBOUNDED   min -x0:  the ray (1, 0) */
static void orthant_model(Conic *t, Case kind)
{
    const int32_t m = kind == INFEASIBLE ? 1 : 0;
    const double A[] = {1, 1}, rl[] = {-INFINITY}, ru[] = {0.5};
    const double cost[3][2] = {{1, 2}, {0, 0}, {-1, 0}};
    const double cl[] = {-INFINITY, -INFINITY}, cu[] = {INFINITY, INFINITY};
    conic_linear(t, m, 2, A, rl, ru, cl, cu, cost[kind]);
    const double G[] = {1, 1, 1, -1, 1, 0, 0, 1}, h[] = {-1, 1, 0, 0};
    const PreFOSCone affine[] = {cone(PREFOS_NONNEGATIVE, 2), cone(PREFOS_RSOC, 2)};
    conic_affine(t, 4, G, h, 2, affine);
}

static int orthant_round_trip(void)
{
    for (Case kind = OPTIMAL; kind <= UNBOUNDED; ++kind)
    {
        Fixture f;
        orthant_model(&f.t, kind);
        CHECK(open_fixture(&f) == 0);
        const int32_t m = f.ws->m;
        CHECK(pf_restrict_orthants(f.ws) == PF_OK && pf_ws_check(f.ws));
        CHECK(f.ws->m == m + 4 && f.ws->live_g_rows == 0 && f.ws->cones.live == 0);
        CHECK(f.ws->row_lo[m] == 1.0 && f.ws->row_lo[m + 1] == -1.0);
        if (kind == OPTIMAL)
        {
            const double x[] = {1, 0}, y[] = {-1, 0, 0, -1}, z[] = {0, 0};
            CHECK(round_trip(&f, PREFOS_PRIMAL, (Point){x, NULL, NULL, NULL}));
            CHECK(round_trip(&f, PREFOS_PRIMAL_DUAL, (Point){x, y, z, NULL}));
            CHECK(f.affine_z[0] == -1.0 && f.affine_z[3] == -1.0);
            CHECK(f.affine_z[1] == 0.0 && f.original.primal_objective == 1.0);
        }
        else if (kind == INFEASIBLE)
        {
            const double y[] = {1, -1, 0, 0, 0}, z[] = {0, 0};
            CHECK(round_trip(&f, PREFOS_FARKAS, (Point){NULL, y, z, NULL}));
            CHECK(f.affine_z[0] == -1.0 && f.y[0] == 1.0);
        }
        else
        {
            const double d[] = {1, 0};
            CHECK(round_trip(&f, PREFOS_RAY, (Point){d, NULL, NULL, NULL}));
        }
        close_fixture(&f);
    }
    return 0;
}

/* ORTHANT first, as the build does, then a fix and a substitution of columns of G
 * in the cone that stays: the records invert in turn. */
static int orthant_then_substitute(void)
{
    Fixture f;
    /* sub_model's OPTIMAL case with x3 in [0, 0] and the nonnegative cone (x0 + x1
     * + x3 + 1) after the SOC: x3 is a column of G that fixes. */
    const double G[] = {1, 0, 0, 0, 0, 1, -1, 0, 0, 0, 1, 0, 1, 1, 0, 1};
    const double h[] = {2, 0, 1, 1};
    const PreFOSCone affine[] = {cone(PREFOS_SOC, 3), cone(PREFOS_NONNEGATIVE, 1)};
    double A[] = {0, 1, 1, 0};
    const double rl[] = {2}, ru[] = {2}, c[] = {1, -0.5, -1.5, 0};
    const double cl[] = {-INFINITY, 0, -INFINITY, 0},
                 cu[] = {INFINITY, 10, INFINITY, 0};
    conic_linear(&f.t, 1, 4, A, rl, ru, cl, cu, c);
    conic_affine(&f.t, 4, G, h, 2, affine);
    CHECK(open_fixture(&f) == 0);
    CHECK(pf_restrict_orthants(f.ws) == PF_OK);
    CHECK(pf_fix(f.ws, 3, 0.0, PF_FIX_BOUNDS) == PF_OK);
    CHECK(pf_substitute(f.ws, 2, 0, 0) == PF_OK && pf_ws_check(f.ws));
    /* Reduced: the SOC as before, and the row x0 + x1 >= -1 (slack at x). */
    const double x[] = {0, 1}, y[] = {0}, z[] = {0, 0}, az[] = {-1, 0, 1};
    CHECK(round_trip(&f, PREFOS_PRIMAL_DUAL, (Point){x, y, z, az}));
    CHECK(f.x[2] == 1.0 && f.x[3] == 0.0 && f.affine_z[3] == 0.0);
    CHECK(fabs(f.y[0] - 0.5) <= EXACT);
    close_fixture(&f);
    return 0;
}

/* ---- Fill, growth and tiny entries over G ------------------------------- */

/* x2 = 1 - x1 - x3 through x1 + x2 + x3 = 1 into `rows` rows of G, each x2 + x4,
 * the first x2 + x1 + x4, in which x1 cancels: each row gains x1 and x3 and loses
 * x2, the first loses x1 instead of gaining it. */
static void fill_model(Conic *t, int32_t rows)
{
    const double A[] = {0, 1, 1, 1, 0}, rl[] = {1}, ru[] = {1}, c[5] = {0};
    double cl[5], cu[5];
    for (int32_t j = 0; j < 5; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
    conic_linear(t, 1, 5, A, rl, ru, cl, cu, c);
    double G[8 * 5] = {0}, h[8] = {0};
    for (int32_t r = 0; r < rows; ++r) G[r * 5 + 2] = 1, G[r * 5 + 4] = 1;
    G[1] = 1;
    const PreFOSCone nonnegative = cone(PREFOS_NONNEGATIVE, rows);
    /* Not an orthant for the purpose: the cone is used as a store of rows of G. */
    conic_affine(t, rows, G, h, 1, &nonnegative);
}

static int fill_counts_g(void)
{
    /* Four rows: G grows by 4 - 2 = 2 and A shrinks by 3, a change of -1. Five
     * rows: +3 - 3 = 0. Six rows: +1, beyond a limit of 0. */
    for (int32_t rows = 4; rows <= 6; ++rows)
    {
        Fixture f;
        fill_model(&f.t, rows);
        CHECK(open_fixture(&f) == 0);
        const int64_t before = f.ws->A.nnz + f.ws->G.nnz;
        const Snapshot s = snapshot(&f);
        const PfStatus status = pf_substitute(f.ws, 2, 0, 0);
        if (rows == 6)
        {
            CHECK(status == PF_REJECTED && unchanged(&f, s));
            CHECK(pf_substitute(f.ws, 2, 0, 1) == PF_OK);
        }
        else
            CHECK(status == PF_OK);
        CHECK(pf_ws_check(f.ws));
        CHECK(f.ws->A.nnz + f.ws->G.nnz - before == rows - 5);
        CHECK(pf_matrix_find(&f.ws->G, &f.ws->GT, 0, 1) < 0); /* cancelled */
        close_fixture(&f);
    }
    return 0;
}

/* A singleton column of G is not an unreceived singleton: G receives its row, whose
 * coefficients must sum to at most growth times the pivot. */
static int growth_in_g(void)
{
    for (int in_g = 0; in_g <= 1; ++in_g)
    {
        Fixture f;
        const double A[] = {1, 1, 0.02}, rl[] = {1}, ru[] = {1}, c[3] = {0};
        const double cl[] = {0, 0, -INFINITY}, cu[] = {1, 1, INFINITY};
        conic_linear(&f.t, 1, 3, A, rl, ru, cl, cu, c);
        const double G[] = {0, 0, 1, 1, 0, 0}, h[] = {0, 0};
        const PreFOSCone soc = cone(PREFOS_SOC, 2);
        conic_affine(&f.t, 2, G, h, 1, &soc);
        if (!in_g) /* the SOC (x0, 0), x2 in no row of G */
        {
            const double G0[] = {1, 0, 0, 0, 0, 0};
            conic_affine(&f.t, 2, G0, h, 1, &soc);
        }
        CHECK(open_fixture(&f) == 0);
        CHECK(pf_unreceived_singleton(f.ws, 2) == !in_g);
        const Snapshot s = snapshot(&f);
        const PfStatus status = pf_substitute(f.ws, 2, 0, 1);
        CHECK(in_g ? status == PF_REJECTED && unchanged(&f, s) : status == PF_OK);
        close_fixture(&f);
    }
    return 0;
}

/* pf_eliminate refuses to write into a row of G an entry below tiny times its
 * largest; pf_substitute, which has no such guard for rows of A either, takes it. */
static int tiny_in_g(void)
{
    for (int eliminate = 0; eliminate <= 1; ++eliminate)
    {
        Fixture f;
        const double A[] = {0, 1, 1, 1e-4, 0}, rl[] = {0}, ru[] = {0}, c[5] = {0};
        double cl[5], cu[5];
        for (int32_t j = 0; j < 5; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
        conic_linear(&f.t, 1, 5, A, rl, ru, cl, cu, c);
        const double G[] = {1, 0, 0, 0, 0, 0, 0, 1, 0, 1000}, h[] = {0, 0};
        const PreFOSCone soc = cone(PREFOS_SOC, 2);
        conic_affine(&f.t, 2, G, h, 1, &soc);
        CHECK(open_fixture(&f) == 0);
        const Snapshot s = snapshot(&f);
        if (eliminate)
            CHECK(pf_eliminate(f.ws, 2, 0, 10) == PF_REJECTED && unchanged(&f, s));
        else
            CHECK(pf_substitute(f.ws, 2, 0, 10) == PF_OK && pf_ws_check(f.ws));
        close_fixture(&f);
    }
    return 0;
}

/* ---- eliminate_block over G --------------------------------------------- */

/* x0 and x1 in Q, eliminated through x0 + x2 + x3 = 0 and x1 + x4 + x5 = 0; rows of
 * G x0 + x6 and x1 + x7, or, `shared`, one row x0 + x1. */
static void block_model(Conic *t, bool shared)
{
    double A[2 * 8] = {0};
    A[0] = 1, A[2] = 1, A[3] = 1;
    A[8 + 1] = 1, A[8 + 4] = 1, A[8 + 5] = 1;
    const double rl[] = {0, 0}, ru[] = {0, 0}, c[8] = {0};
    double cl[8], cu[8];
    for (int32_t j = 0; j < 8; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
    conic_linear(t, 2, 8, A, rl, ru, cl, cu, c);
    double Q[8 * 8] = {0};
    Q[0] = 1, Q[9] = 1;
    conic_quadratic(t, Q);
    double G[3 * 8] = {0};
    G[0] = 1, G[6] = 1, G[8 + 1] = 1, G[8 + 7] = 1, G[16 + 2] = 1;
    if (shared) G[6] = 0, G[1] = 1, G[8 + 1] = 0;
    const double h[] = {1, 0, 0};
    const PreFOSCone soc = cone(PREFOS_SOC, 3);
    conic_affine(t, 3, G, h, 1, &soc);
}

static int block_over_g(void)
{
    const int32_t cols[] = {0, 1}, rows[] = {0, 1};
    for (int shared = 0; shared <= 1; ++shared)
    {
        Fixture f;
        block_model(&f.t, shared);
        CHECK(open_fixture(&f) == 0);
        const Snapshot s = snapshot(&f);
        const int64_t g = f.ws->G.nnz;
        const PfStatus status = pf_eliminate_block(f.ws, 2, cols, rows, 100);
        if (shared)
            CHECK(status == PF_REJECTED && unchanged(&f, s));
        else
        {
            /* Each row of G loses its pivot column and gains two. */
            CHECK(status == PF_OK && pf_ws_check(f.ws) && f.ws->G.nnz == g + 2);
            CHECK(f.tape.count == 2 && f.ws->live_rows == 0);
            CHECK(pf_ws_col_affine_len(f.ws, 2) == 2 && f.ws->h[0] == 1.0);
        }
        close_fixture(&f);
    }
    /* A limit below the block's change refuses it, G counted: A loses 6, Q gains
     * 4 (each member's e e' takes 3 entries and its diagonal goes) and G gains 2,
     * no change; without G the block would shrink the problem by 2. */
    Fixture f;
    block_model(&f.t, false);
    CHECK(open_fixture(&f) == 0);
    const Snapshot s = snapshot(&f);
    CHECK(pf_eliminate_block(f.ws, 2, cols, rows, -1) == PF_REJECTED &&
          unchanged(&f, s));
    CHECK(pf_eliminate_block(f.ws, 2, cols, rows, 0) == PF_OK);
    close_fixture(&f);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(fix_column_of_g, failures);
    RUN(substitute_column_of_g, failures);
    RUN(orthant_round_trip, failures);
    RUN(orthant_then_substitute, failures);
    RUN(fill_counts_g, failures);
    RUN(growth_in_g, failures);
    RUN(tiny_in_g, failures);
    RUN(block_over_g, failures);
    return failures != 0;
}
