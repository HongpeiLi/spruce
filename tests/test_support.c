/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Support and extent (design §6.8) and what reads them: the support cache, filled
 * at a row's coefficient epoch and tested again only where the epoch moved
 * (counted); the extents; the rules that ask for slices only when they can decide;
 * and the primitives that prove on extents and on (k, e_r): drop_row REDUNDANT,
 * side, bound with a row of A or of G. Each case that changes the problem is
 * applied, a point of the reduced problem is given by hand, and the recovered point
 * must pass the original problem's measures by spruce_evaluate, which shares no
 * code with recovery and checks -z_K in K* and -affine_z in K_G*. */

#include "core/maintain.h"
#include "recover/recover.h"
#include "schedule/rule.h"
#include "support.h"
#include "test.h"

#include <stdlib.h>

#define C_MAX 16
#define EXACT 1e-12

extern const SpRule sp_rule_propagation, sp_rule_redundant_rows,
    sp_rule_relax_bounds;

/* A problem with cones, built from dense data. */
typedef struct
{
    int64_t a_start[C_MAX + 1], g_start[C_MAX + 1];
    int32_t a_col[C_MAX * C_MAX], g_col[C_MAX * C_MAX], index[C_MAX];
    double a_val[C_MAX * C_MAX], g_val[C_MAX * C_MAX];
    double row_lo[C_MAX], row_hi[C_MAX], col_lo[C_MAX], col_hi[C_MAX], c[C_MAX];
    double h[C_MAX];
    SpruceCone cones[8], affine[8];
    SpruceProblem p;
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
    t->p.A = (SpruceSparse){m, n, t->a_start[m], t->a_start, t->a_col, t->a_val};
    t->p.row_lower = t->row_lo;
    t->p.row_upper = t->row_hi;
    t->p.col_lower = t->col_lo;
    t->p.col_upper = t->col_hi;
    t->p.c = t->c;
}

/* Direct cones over the columns of `index`, cone after cone. */
static void conic_direct(Conic *t, int32_t count, const SpruceCone *cones,
                         const int32_t *index)
{
    int32_t at = 0;
    for (int32_t k = 0; k < count; ++k)
    {
        t->cones[k] = cones[k];
        t->cones[k].index = t->index + at;
        memcpy(t->index + at, index + at, (size_t) cones[k].dim * sizeof(int32_t));
        at += cones[k].dim;
    }
    t->p.n_cones = count;
    t->p.cones = t->cones;
}

/* Affine cones over the `rows` rows of G (dense, rows x n) and h. */
static void conic_affine(Conic *t, int32_t rows, const double *G, const double *h,
                         int32_t count, const SpruceCone *affine)
{
    const int32_t n = t->p.n;
    test_csr(rows, n, G, t->g_start, t->g_col, t->g_val);
    memcpy(t->h, h, (size_t) rows * sizeof(double));
    memcpy(t->affine, affine, (size_t) count * sizeof(SpruceCone));
    t->p.G =
        (SpruceSparse){rows, n, t->g_start[rows], t->g_start, t->g_col, t->g_val};
    t->p.h = t->h;
    t->p.n_affine = count;
    t->p.affine = t->affine;
}

static SpruceCone cone(SpruceConeType type, int32_t dim, int32_t order)
{
    SpruceCone k;
    memset(&k, 0, sizeof(k));
    k.type = type;
    k.dim = dim;
    k.order = order;
    return k;
}

/* ---- Fixture ------------------------------------------------------------ */

typedef struct
{
    Conic t;
    SpModel model;
    SpTape tape;
    SpWorkspace *ws;
    SpOptions options;
    SpPlans plans;
    /* the recovered point, in the input's numbering (y over every workspace row) */
    double x[C_MAX], y[4 * C_MAX], z[C_MAX], affine_z[C_MAX];
    SpruceResiduals reduced, original; /* the measures of both points */
} Fixture;

static int open_fixture(Fixture *f, SprucePreset preset)
{
    memset(&f->tape, 0, sizeof(f->tape));
    memset(&f->plans, 0, sizeof(f->plans));
    sp_options_preset(&f->options, preset);
    const SpNumerics nm = sp_options_numerics(&f->options);
    CHECK(sp_model_copy(&f->model, &f->t.p) == SP_OK);
    CHECK(sp_ws_create(&f->ws, &f->model, &nm, &f->tape) == SP_OK);
    CHECK(sp_restrict_orthants(f->ws) == SP_OK);
    return 0;
}

static void close_fixture(Fixture *f)
{
    sp_plans_free(&f->plans);
    sp_ws_destroy(f->ws);
    sp_tape_free(&f->tape);
    sp_model_free(&f->model);
}

static int64_t tests_of(const Fixture *f)
{
    return sp_support_stats(f->ws).tests;
}

/* Runs a rule with every live row, column, cone and row of G a candidate, and
 * commits its plans as the schedule does. */
static SpStatus apply_rule(Fixture *f, const SpRule *rule)
{
    const SpWorkspace *ws = f->ws;
    int32_t rows[C_MAX], cols[C_MAX], cones[C_MAX], affine[C_MAX];
    int64_t n_rows = 0, n_cols = 0, n_cones = 0, n_affine = 0;
    for (int32_t i = 0; i < ws->m; ++i)
        if (sp_ws_row_live(ws, i)) rows[n_rows++] = i;
    for (int32_t j = 0; j < ws->n; ++j)
        if (sp_ws_col_live(ws, j)) cols[n_cols++] = j;
    for (int32_t k = 0; k < ws->cones.count; ++k)
        if (ws->cones.cone[k].live) cones[n_cones++] = k;
    for (int32_t r = 0; r < ws->G.rows; ++r)
        if (sp_ws_affine_live(ws, r)) affine[n_affine++] = r;
    sp_plans_clear(&f->plans);
    SpContext ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.ws = ws;
    ctx.options = &f->options;
    ctx.rows = rows, ctx.n_rows = n_rows;
    ctx.cols = cols, ctx.n_cols = n_cols;
    ctx.cones = cones, ctx.n_cones = n_cones;
    ctx.affine_rows = affine, ctx.n_affine_rows = n_affine;
    ctx.plans = &f->plans;
    rule->find(&ctx);
    if (f->plans.failed) return SP_NO_MEMORY;
    for (int64_t p = 0; p < f->plans.n_plans; ++p)
        for (int64_t s = 0; s < f->plans.plans[p].count; ++s)
        {
            const SpStatus status =
                sp_step_apply(f->ws, &f->plans, f->plans.plans[p].first + s);
            if (status == SP_REJECTED) break;
            if (status != SP_OK) return status;
            if (!sp_ws_check(f->ws)) return SP_INVALID;
        }
    return SP_OK;
}

/* A point of the reduced problem, in its own numbering. */
typedef struct
{
    const double *x, *y, *z, *affine_z;
} Point;

/* Measures the point on the reduced problem, places it at its workspace indices,
 * replays the tape, derives z on the input and measures the recovered point on the
 * input. */
static SpStatus replay(Fixture *f, SpruceRecovery kind, Point in)
{
    SpModel reduced;
    int32_t *col_of, *row_of, *affine_of, g;
    if (sp_ws_emit(f->ws, &reduced, &col_of, &row_of) != SP_OK) return SP_NO_MEMORY;
    if (sp_ws_affine_map(f->ws, &affine_of, &g) != SP_OK) return SP_NO_MEMORY;
    SpruceProblem view;
    SpruceCone cones[16];
    sp_model_view(&reduced, &view, cones);
    const SprucePointView point = {in.x, in.y, in.z, in.affine_z};
    SpStatus status = spruce_evaluate(&view, kind, &point, &f->reduced) == SPRUCE_OK
                          ? SP_OK
                          : SP_INVALID;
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
    SpRecoverState state = {.kind = kind,
                            .tolerance = 1e-9,
                            .x = f->x,
                            .y = f->y,
                            .z = f->z,
                            .affine_z = f->affine_z};
    if (status == SP_OK) status = sp_replay(&f->tape, &state, false);
    if (kind == SPRUCE_PRIMAL_DUAL || kind == SPRUCE_FARKAS)
        sp_derive_z(&f->model, kind, f->x, f->y, f->affine_z, f->z);
    const SprucePointView out = {f->x, f->y, f->z, f->affine_z};
    if (status == SP_OK &&
        spruce_evaluate(&f->t.p, kind, &out, &f->original) != SPRUCE_OK)
        status = SP_INVALID;
    sp_model_free(&reduced);
    free(col_of);
    free(row_of);
    free(affine_of);
    return status;
}

/* Whether the measures of a kind vanish: a solution, or a certificate. */
static bool passes(SpruceRecovery kind, const SpruceResiduals *r)
{
    switch (kind)
    {
        case SPRUCE_PRIMAL:
            return r->primal_residual <= EXACT;
        case SPRUCE_PRIMAL_DUAL:
            return r->primal_residual <= EXACT && r->dual_residual <= EXACT &&
                   r->dual_cone_residual <= EXACT && r->complementarity <= EXACT &&
                   r->objective_gap <= EXACT;
        case SPRUCE_FARKAS:
            return r->dual_residual <= EXACT && r->dual_cone_residual <= EXACT &&
                   r->certificate_value < -1e-3;
        case SPRUCE_RAY:
            return r->primal_residual <= EXACT && r->dual_residual <= EXACT &&
                   r->certificate_value < -1e-3;
    }
    return false;
}

/* The reduced point passes on the reduced problem, and the recovered one on the
 * input. */
static bool round_trip(Fixture *f, SpruceRecovery kind, Point in)
{
    return replay(f, kind, in) == SP_OK && passes(kind, &f->reduced) &&
           passes(kind, &f->original);
}

/* ---- The cache ------------------------------------------------------------ */

/* Ten columns: a direct PSD cone of order 3 (x0 .. x5: X00, X10, X11, X20, X21,
 * X22), a direct SOC (x6, x7, x8), x9 in [0, 1]. Rows:
 *   r0: X00 + X11 + x9 <= 4        a diagonal slice on indices {0, 1}: below
 *   r1: x1 + x6 + x9 = 1           X10 alone (neither way) and the SOC's t (below,
 *                                  interior) */
static void cache_model(Conic *t)
{
    double A[2 * 10] = {0};
    A[0] = 1, A[2] = 1, A[9] = 1;
    A[10 + 1] = 1, A[10 + 6] = 1, A[10 + 9] = 1;
    const double rl[] = {-INFINITY, 1}, ru[] = {4, 1};
    double cl[10], cu[10], c[10] = {0};
    for (int32_t j = 0; j < 10; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
    cl[9] = 0, cu[9] = 1;
    conic_linear(t, 2, 10, A, rl, ru, cl, cu, c);
    const SpruceCone direct[] = {cone(SPRUCE_PSD, 6, 3), cone(SPRUCE_SOC, 3, 0)};
    const int32_t index[] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    conic_direct(t, 2, direct, index);
}

/* A row is tested once per epoch, counted per slice: again only after a change of
 * its coefficients or of the cone membership of one of its columns. */
static int cache_epochs(void)
{
    Fixture f;
    cache_model(&f.t);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    SpWorkspace *ws = f.ws;
    CHECK(ws->support != NULL);
    CHECK(sp_support_entries(ws, false, 0) == 2 &&
          sp_support_entries(ws, false, 1) == 2);
    CHECK(tests_of(&f) == 0); /* counting tests nothing */
    const SpSliceInfo *s;
    CHECK(sp_support_slices(ws, false, 0, false, &s) == 1 && tests_of(&f) == 1);
    CHECK(s[0].cone == 0 && s[0].len == 2 && s[0].flags == SP_SUPPORT_BELOW);
    CHECK(sp_support_slices(ws, false, 0, false, &s) == 1 && tests_of(&f) == 1);
    CHECK(sp_support_slices(ws, false, 1, false, &s) == 2 && tests_of(&f) == 3);
    CHECK(s[0].cone == 0 && s[0].flags == 0);
    CHECK(s[1].cone == 1 && s[1].flags == (SP_SUPPORT_BELOW | SP_SUPPORT_INTERIOR));
    /* A coefficient of a box column moves row 0's epoch only. */
    sp_ws_set_coef(ws, 0, 9, 2.0);
    CHECK(sp_support_slices(ws, false, 1, false, &s) == 2 && tests_of(&f) == 3);
    CHECK(sp_support_slices(ws, false, 0, false, &s) == 1 && tests_of(&f) == 4);
    CHECK(sp_support_stats(ws).fills == 3);
    /* The SOC restricted to itself: its rows' slices count as changed. */
    const int32_t keep[] = {0, 1, 2};
    sp_ws_cone_restrict(ws, 1, 3, keep);
    CHECK(sp_support_slices(ws, false, 0, false, &s) == 1 && tests_of(&f) == 4);
    /* A question is settled by the first slice that answers it: X10 is supported
     * neither way, and the SOC's slice waits. */
    CHECK(!sp_support_supported(ws, false, 1, SP_LOWER) && tests_of(&f) == 5);
    CHECK(!sp_support_supported(ws, false, 1, SP_UPPER) && tests_of(&f) == 5);
    CHECK(sp_support_slices(ws, false, 1, false, &s) == 2 && tests_of(&f) == 6);
    CHECK(sp_support_stats(ws).fills == 4);
    /* Faces are classified on demand, once, and are no support test. */
    CHECK(sp_support_slices(ws, false, 0, true, &s) == 1);
    CHECK(s[0].flags == ((uint32_t) SP_SUPPORT_BELOW | (uint32_t) SP_SUPPORT_FACE) &&
          tests_of(&f) == 6);
    CHECK(sp_support_slices(ws, false, 1, true, &s) == 2);
    CHECK(s[0].flags == 0 && (s[1].flags & SP_SUPPORT_FACE) && tests_of(&f) == 6);
    close_fixture(&f);
    return 0;
}

/* A row whose nonzero cone entries all weigh zero in the probe is refuted both ways
 * without a grouping or a test, once a question is asked: before, nothing is known,
 * as of a row whose slices wait for one. Rows of cache_model with row 0 now X10 +
 * X21 + x9: off the diagonal only. */
static int cache_screen(void)
{
    Fixture f;
    cache_model(&f.t);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    SpWorkspace *ws = f.ws;
    sp_ws_set_coef(ws, 0, 0, 0.0);
    sp_ws_set_coef(ws, 0, 2, 0.0);
    sp_ws_set_coef(ws, 0, 1, 1.0);
    sp_ws_set_coef(ws, 0, 4, -2.0);
    const unsigned both = (1u << SP_LOWER) | (1u << SP_UPPER);
    CHECK(sp_support_entries(ws, false, 0) == 2 &&
          sp_support_refuted(ws, false, 0) == 0);
    CHECK(!sp_support_supported(ws, false, 0, SP_UPPER));
    CHECK(sp_support_refuted(ws, false, 0) == both);
    CHECK(!sp_support_supported(ws, false, 0, SP_LOWER));
    CHECK(tests_of(&f) == 0 && sp_support_stats(ws).fills == 0);
    /* Asked for every slice, the row is grouped and tested: the same answer. */
    const SpSliceInfo *s;
    CHECK(sp_support_slices(ws, false, 0, false, &s) == 1 && s[0].flags == 0);
    CHECK(tests_of(&f) == 1 && sp_support_stats(ws).fills == 1);
    /* Row 1 holds the SOC's t, which weighs one: its slices are tested in order. */
    CHECK(!sp_support_supported(ws, false, 1, SP_LOWER) && tests_of(&f) == 2);
    CHECK(sp_support_refuted(ws, false, 1) == both);
    close_fixture(&f);
    return 0;
}

/* The extent replaces each cone entry by its slice: zero where supported. */
static int extents(void)
{
    Fixture f;
    cache_model(&f.t);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    const SpWorkspace *ws = f.ws;
    CHECK(ws->act[0].inf_min == 2 && ws->act[0].inf_max == 2); /* the activity */
    CHECK(sp_extent_min(ws, 0) == 0.0 && sp_extent_max(ws, 0) == INFINITY);
    CHECK(sp_extent_min_without(ws, 0, 9, 1.0) == 0.0);
    CHECK(sp_extent_min(ws, 1) == -INFINITY); /* X10 is free both ways */
    CHECK(sp_support_covers(ws, false, 0, 2, SP_LOWER));
    CHECK(!sp_support_covers(ws, false, 0, 2, SP_UPPER));
    CHECK(!sp_support_covers(ws, false, 0, 1, SP_LOWER)); /* a box infinity */
    /* x9's bound 0 is not implied by row 0; x9 <= 4 is, but x9 <= 1 is tighter. */
    CHECK(sp_implied_bound(ws, 0, 9, 1.0, SP_UPPER) == 4.0);
    close_fixture(&f);
    return 0;
}

/* ---- Redundant rows and sides on extents ---------------------------------- */

/* A direct PSD cone of order 2 (x0 = X00, x1 = sqrt 2 X10, x2 = X11), x3 in [0, 1]:
 *   r0: X00 + X11 + x3 >= -1           redundant: its extent is at least 0
 *   r1: X00 = 1                        an equality with a cone entry
 *   r2: X00 + X11 - x3 in [-5, 10]     its lower side is implied
 * min X11 + x3: X = diag(1, 0), x3 = 0, every multiplier of a row zero. */
static void redundant_model(Conic *t)
{
    const double A[] = {1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, -1};
    const double rl[] = {-1, 1, -5}, ru[] = {INFINITY, 1, 10};
    const double cl[] = {-INFINITY, -INFINITY, -INFINITY, 0};
    const double cu[] = {INFINITY, INFINITY, INFINITY, 1};
    const double c[] = {0, 0, 1, 1};
    conic_linear(t, 3, 4, A, rl, ru, cl, cu, c);
    const SpruceCone psd = cone(SPRUCE_PSD, 3, 2);
    const int32_t index[] = {0, 1, 2};
    conic_direct(t, 1, &psd, index);
}

static int redundant_rows(void)
{
    Fixture f;
    redundant_model(&f.t);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(apply_rule(&f, &sp_rule_redundant_rows) == SP_OK);
    CHECK(!sp_ws_row_live(f.ws, 0) && sp_ws_row_live(f.ws, 1));
    CHECK(f.ws->row_lo[2] == -INFINITY && f.ws->row_hi[2] == 10.0);
    /* Rows 0 and 2 were asked, one slice each; row 1, an equality, never. */
    CHECK(tests_of(&f) == 2 && sp_support_stats(f.ws).fills == 2);
    const double x[] = {1, 0, 0, 0}, y[] = {0, 0}, z[] = {0, 0, -1, -1};
    CHECK(round_trip(&f, SPRUCE_PRIMAL_DUAL, (Point){x, y, z, NULL}));
    CHECK(f.y[0] == 0.0 && f.y[2] == 0.0);
    CHECK(round_trip(&f, SPRUCE_PRIMAL, (Point){x, NULL, NULL, NULL}));
    close_fixture(&f);
    return 0;
}

/* The primitives check the extent themselves: a side or a row the extent does not
 * imply is refused. */
static int primitives_check(void)
{
    Fixture f;
    redundant_model(&f.t);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    SpWorkspace *ws = f.ws;
    CHECK(sp_drop_row(ws, 1, SP_DROP_REDUNDANT, NULL) == SP_REJECTED);
    CHECK(sp_side(ws, 2, SP_UPPER, INFINITY, -1, 0.0) == SP_REJECTED);
    CHECK(sp_prove_infeasible_row(ws, 0) == SP_REJECTED);
    CHECK(sp_side(ws, 2, SP_LOWER, -INFINITY, -1, 0.0) == SP_OK);
    CHECK(sp_drop_row(ws, 0, SP_DROP_REDUNDANT, NULL) == SP_OK);
    /* X00 + X11 <= -1 cannot be met: its extent is at least 0. */
    sp_ws_set_sides(ws, 1, -INFINITY, -1.0);
    sp_ws_set_coef(ws, 1, 2, 1.0);
    CHECK(sp_prove_infeasible_row(ws, 1) == SP_INFEASIBLE);
    close_fixture(&f);
    return 0;
}

/* ---- Bounds through supports ------------------------------------------------ */

/* A direct SOC (x0 = t, x1, x2), x3 in [0, 5]: r0: x3 + t <= 2, min -x3:
 *   OPTIMAL     x3 = 2, t = 0: the bound x3 <= 2 holds the normal, which moves to
 *               r0, and t's cone multiplier takes it (-z_K = e_t)
 *   INFEASIBLE  with r1: x3 >= 3 */
static void bound_model(Conic *t, bool infeasible)
{
    const double A[] = {1, 0, 0, 1, 0, 0, 0, 1};
    const double rl[] = {-INFINITY, 3}, ru[] = {2, INFINITY};
    const double cl[] = {-INFINITY, -INFINITY, -INFINITY, 0};
    const double cu[] = {INFINITY, INFINITY, INFINITY, 5};
    const double c[] = {0, 0, 0, infeasible ? 0 : -1};
    conic_linear(t, infeasible ? 2 : 1, 4, A, rl, ru, cl, cu, c);
    const SpruceCone soc = cone(SPRUCE_SOC, 3, 0);
    const int32_t index[] = {0, 1, 2};
    conic_direct(t, 1, &soc, index);
}

static int bound_through_support(void)
{
    Fixture f;
    bound_model(&f.t, false);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(apply_rule(&f, &sp_rule_propagation) == SP_OK);
    CHECK(f.ws->col_hi[3] == 2.0 && f.tape.count == 1);
    CHECK(sp_tape_record(&f.tape, 0).idx[2] == 0); /* proved by r0 */
    const double x[] = {0, 0, 0, 2}, y[] = {0}, z[] = {0, 0, 0, 1};
    CHECK(round_trip(&f, SPRUCE_PRIMAL_DUAL, (Point){x, y, z, NULL}));
    CHECK(fabs(f.y[0] - 1.0) <= EXACT && fabs(f.z[0] + 1.0) <= EXACT);
    CHECK(f.z[3] == 0.0);
    close_fixture(&f);

    bound_model(&f.t, true);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(sp_bound(f.ws, 3, SP_UPPER, 2.0, 0) == SP_OK);
    const double fy[] = {0, -1}, fz[] = {0, 0, 0, 1};
    CHECK(round_trip(&f, SPRUCE_FARKAS, (Point){NULL, fy, fz, NULL}));
    CHECK(fabs(f.y[0] - 1.0) <= EXACT && fabs(f.z[0] + 1.0) <= EXACT);
    close_fixture(&f);
    /* With x3 >= 3 as a bound, propagation proves r0 cannot be met. */
    bound_model(&f.t, false);
    f.t.col_lo[3] = 3.0;
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(apply_rule(&f, &sp_rule_propagation) == SP_INFEASIBLE);
    close_fixture(&f);
    return 0;
}

/* Propagation asks only when the slices can decide: two free columns in a row, or
 * one that the interior-point preset would not bound, leave its slices untested. */
static int propagation_asks(void)
{
    for (int preset = 0; preset < 2; ++preset)
    {
        Fixture f;
        /* SOC (x0, x1, x2), x3 and x4 free: r0: t + x3 + x4 <= 2, r1: t + x3 <= 2 */
        const double A[] = {1, 0, 0, 1, 1, 1, 0, 0, 1, 0};
        const double rl[] = {-INFINITY, -INFINITY}, ru[] = {2, 2};
        const double cl[] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
        const double cu[] = {INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
        const double c[] = {0, 0, 0, 0, 0};
        conic_linear(&f.t, 2, 5, A, rl, ru, cl, cu, c);
        const SpruceCone soc = cone(SPRUCE_SOC, 3, 0);
        const int32_t index[] = {0, 1, 2};
        conic_direct(&f.t, 1, &soc, index);
        CHECK(open_fixture(&f, preset ? SPRUCE_PRESET_FIRST_ORDER
                                      : SPRUCE_PRESET_IPM) == 0);
        CHECK(apply_rule(&f, &sp_rule_propagation) == SP_OK);
        if (preset == 0)
            CHECK(tests_of(&f) == 0 && f.ws->col_hi[3] == INFINITY);
        else /* r1 only, which exposes x3 <= 2 */
            CHECK(tests_of(&f) == 1 && f.ws->col_hi[3] == 2.0);
        close_fixture(&f);
    }
    return 0;
}

/* ---- (k, e_r): rows of G ------------------------------------------------------ */

/* x0 in [-5, 5], x1, x2 free; the affine SOC (x0 + 1, x1, x2); r0: x1 + x2 <= 100:
 *   OPTIMAL     min x0: x0 = -1, the bound x0 >= -1 proved by (k, e_0), whose
 *               normal moves to affine_z_0
 *   INFEASIBLE  with r1: x0 <= -2 */
static void affine_model(Conic *t, bool infeasible)
{
    const double A[] = {0, 1, 1, 1, 0, 0};
    const double rl[] = {-INFINITY, -INFINITY}, ru[] = {100, -2};
    const double cl[] = {-5, -INFINITY, -INFINITY}, cu[] = {5, INFINITY, INFINITY};
    const double c[] = {infeasible ? 0 : 1, 0, 0};
    conic_linear(t, infeasible ? 2 : 1, 3, A, rl, ru, cl, cu, c);
    const double G[] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, h[] = {1, 0, 0};
    const SpruceCone soc = cone(SPRUCE_SOC, 3, 0);
    conic_affine(t, 3, G, h, 1, &soc);
}

static int affine_unit_proof(void)
{
    Fixture f;
    affine_model(&f.t, false);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(f.ws->support == NULL); /* no direct cone */
    CHECK(sp_support_unit(f.ws, 0) && !sp_support_unit(f.ws, 1));
    CHECK(sp_bound(f.ws, 0, SP_LOWER, -1.0, sp_affine_proof(1)) == SP_REJECTED);
    CHECK(sp_bound(f.ws, 0, SP_LOWER, -0.5, sp_affine_proof(0)) == SP_REJECTED);
    CHECK(apply_rule(&f, &sp_rule_propagation) == SP_OK);
    CHECK(f.ws->col_lo[0] == -1.0 && f.tape.count == 1);
    CHECK(sp_tape_record(&f.tape, 0).idx[2] == sp_affine_proof(0));
    const double x[] = {-1, 0, 0}, y[] = {0}, z[] = {-1, 0, 0}, az[] = {0, 0, 0};
    CHECK(round_trip(&f, SPRUCE_PRIMAL_DUAL, (Point){x, y, z, az}));
    CHECK(fabs(f.affine_z[0] + 1.0) <= EXACT && f.z[0] == 0.0);
    close_fixture(&f);

    affine_model(&f.t, true);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(sp_bound(f.ws, 0, SP_LOWER, -1.0, sp_affine_proof(0)) == SP_OK);
    CHECK(sp_prove_infeasible_row(f.ws, sp_affine_proof(0)) == SP_REJECTED);
    const double fy[] = {0, 1}, fz[] = {-1, 0, 0}, faz[] = {0, 0, 0};
    CHECK(round_trip(&f, SPRUCE_FARKAS, (Point){NULL, fy, fz, faz}));
    CHECK(fabs(f.affine_z[0] + 1.0) <= EXACT);
    close_fixture(&f);
    return 0;
}

/* x0 <= -2 as a bound: the extent of g_0 cannot reach -h_0. */
static int affine_infeasible(void)
{
    Fixture f;
    affine_model(&f.t, false);
    f.t.col_hi[0] = -2.0;
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(sp_prove_infeasible_row(f.ws, sp_affine_proof(0)) == SP_INFEASIBLE);
    CHECK(sp_prove_infeasible_row(f.ws, sp_affine_proof(1)) == SP_REJECTED);
    CHECK(apply_rule(&f, &sp_rule_propagation) == SP_INFEASIBLE);
    close_fixture(&f);
    return 0;
}

/* ---- Implied bounds and redundant bounds ------------------------------------ */

/* Two direct PSD cones of order 2 (x0 .. x2, x3 .. x5), s = x6 >= 0:
 *   r0: -X00 - Y00 + s = 0        s = X00 + Y00 >= 0: its bound is implied
 *   r1: X11 + Y11 = 1
 * min s. With `x` 1, r0 holds X01 in place of X00. */
static void implied_model_at(Conic *t, int32_t x)
{
    double A[2 * 7] = {0};
    A[x] = -1, A[3] = -1, A[6] = 1;
    A[7 + 2] = 1, A[7 + 5] = 1;
    const double rl[] = {0, 1}, ru[] = {0, 1};
    double cl[7], cu[7], c[7] = {0, 0, 0, 0, 0, 0, 1};
    for (int32_t j = 0; j < 7; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
    cl[6] = 0;
    conic_linear(t, 2, 7, A, rl, ru, cl, cu, c);
    const SpruceCone psd[] = {cone(SPRUCE_PSD, 3, 2), cone(SPRUCE_PSD, 3, 2)};
    const int32_t index[] = {0, 1, 2, 3, 4, 5};
    conic_direct(t, 2, psd, index);
}

static void implied_model(Conic *t)
{
    implied_model_at(t, 0);
}

static int implied_bounds(void)
{
    Fixture f;
    implied_model(&f.t);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    bool lower, upper;
    sp_implied_sides(f.ws, 6, &lower, &upper);
    CHECK(lower && upper && sp_implied_free(f.ws, 6));
    CHECK(apply_rule(&f, &sp_rule_relax_bounds) == SP_OK);
    CHECK(f.ws->col_lo[6] == -INFINITY && f.tape.count == 1);
    close_fixture(&f);
    return 0;
}

/* The batch of relaxations proves through extents: s >= 0 goes through r0, whose
 * slices are supported (s = X00 + Y00), and stays when r0 holds X01, of either sign,
 * in place of X00; a cone coordinate in the plan is no candidate. */
static int relax_extents(void)
{
    Fixture f;
    const int32_t cols[] = {0, 6, 6};
    implied_model_at(&f.t, 0);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(sp_relax_bounds(f.ws, 3, cols) == SP_OK && sp_ws_check(f.ws));
    CHECK(f.ws->col_lo[6] == -INFINITY && f.tape.count == 1 && tests_of(&f) >= 1);
    const SpRecord r = sp_tape_record(&f.tape, 0);
    CHECK(r.kind == SP_REC_BOUND && r.idx[0] == 6 && r.idx[1] == SP_LOWER);
    CHECK(r.idx[2] == 0 && r.val[1] == 0.0 && r.val[2] == 1.0);
    close_fixture(&f);
    implied_model_at(&f.t, 1);
    CHECK(open_fixture(&f, SPRUCE_PRESET_IPM) == 0);
    CHECK(sp_relax_bounds(f.ws, 3, cols) == SP_REJECTED);
    CHECK(f.ws->col_lo[6] == 0.0 && f.tape.count == 0 && tests_of(&f) >= 1);
    close_fixture(&f);
    return 0;
}

/* SDPLIB's truss1 in small, end to end: s is substituted through r0, whose bound
 * row -X00 - Y00 <= 0 the extent then drops (v1's redundant row). */
static int end_to_end(void)
{
    Conic t;
    implied_model(&t);
    SprucePresolver *p = NULL;
    CHECK(spruce_create(&t.p, NULL, &p) == SPRUCE_OK);
    CHECK(spruce_presolve(p) == SPRUCE_OK);
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r && r->A.rows == 1 && r->n == 6 && r->A.nnz == 2);
    double tests;
    CHECK(spruce_stat(p, "support_tests", &tests) == SPRUCE_OK && tests >= 1.0);
    /* min X00 + Y00 s.t. X11 + Y11 = 1: X = diag(0, 1), Y = 0, y = 0. */
    const double x[] = {0, 0, 1, 0, 0, 0}, y[] = {0}, z[] = {-1, 0, 0, -1, 0, 0};
    double ox[7], oy[2], oz[7];
    const SpruceRequest request = {SPRUCE_PRIMAL_DUAL, false, 1e-9};
    const SprucePointView in = {x, y, z, NULL};
    SprucePoint out = {ox, oy, oz, NULL};
    CHECK(spruce_recover(p, &request, &in, &out) == SPRUCE_OK);
    SpruceResiduals res;
    const SprucePointView point = {ox, oy, oz, NULL};
    CHECK(spruce_evaluate(&t.p, SPRUCE_PRIMAL_DUAL, &point, &res) == SPRUCE_OK);
    CHECK(passes(SPRUCE_PRIMAL_DUAL, &res) && ox[6] == 0.0);
    spruce_free(p);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(cache_epochs, failures);
    RUN(cache_screen, failures);
    RUN(extents, failures);
    RUN(redundant_rows, failures);
    RUN(primitives_check, failures);
    RUN(bound_through_support, failures);
    RUN(propagation_asks, failures);
    RUN(affine_unit_proof, failures);
    RUN(affine_infeasible, failures);
    RUN(implied_bounds, failures);
    RUN(relax_extents, failures);
    RUN(end_to_end, failures);
    return failures != 0;
}
