/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Cones and G in the workspace (design §6.5 to §6.7): the cone tables, G and G' with
 * h, activities and tags, the coefficient epochs, the change kinds of cones and rows
 * of G, the membership functions, the moves of rows of G to A, the affine orthants
 * at the build (restrict_cone, ORTHANT), the emission and the size statistics. */

#include "core/maintain.h"
#include "primitives/primitives.h"
#include "support.h"
#include "test.h"

#include <stdlib.h>

#define C_MAX 16

/* A problem with cones, built from dense data. */
typedef struct
{
    int64_t a_start[C_MAX + 1], g_start[C_MAX + 1];
    int32_t a_col[C_MAX * C_MAX], g_col[C_MAX * C_MAX], index[C_MAX];
    double a_val[C_MAX * C_MAX], g_val[C_MAX * C_MAX];
    double row_lo[C_MAX], row_hi[C_MAX], col_lo[C_MAX], col_hi[C_MAX], c[C_MAX];
    double h[C_MAX];
    PreFOSCone cones[8], affine[8];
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

/* Direct cones over the columns of `index`, cone after cone. */
static void conic_direct(Conic *t, int32_t count, const PreFOSCone *cones,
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

static PreFOSCone cone(PreFOSConeType type, int32_t dim, int32_t order)
{
    PreFOSCone k;
    memset(&k, 0, sizeof(k));
    k.type = type;
    k.dim = dim;
    k.order = order;
    return k;
}

typedef struct
{
    Conic t;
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

/* ---- The model ---------------------------------------------------------- */

/* Ten columns:
 *   direct SOC (x0, x1, x2); direct SOC of dimension 1 (x3), an orthant, x3 >= 0;
 *   direct PSD of order 2 (x4, x5, x6); x7 in [0, 4], x8 in [-1, 1], x9 free.
 * Affine cones over ten rows of G:
 *   SOC        g0 = x7 + 1,  g1 = x8 - x0,  g2 = x9
 *   NONNEG     g3 = x7 + x8 - 2,  g4 = x9 + x4
 *   RSOC (2)   g5 = x8,  g6 = x9 + 3                     an orthant
 *   PSD (2)    g7 = x7,  g8 = x8 + x9,  g9 = x7 - 1
 * Rows: x0 + x7 + x8 = 1;  x1 + x4 + x9 <= 5;  x7 - x9 >= -2. */
static void model(Conic *t)
{
    double A[3 * 10] = {0};
    A[0] = 1, A[7] = 1, A[8] = 1;
    A[10 + 1] = 1, A[10 + 4] = 1, A[10 + 9] = 1;
    A[20 + 7] = 1, A[20 + 9] = -1;
    const double rl[] = {1, -INFINITY, -2}, ru[] = {1, 5, INFINITY};
    double cl[10], cu[10], c[10] = {0};
    for (int32_t j = 0; j < 10; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
    cl[7] = 0, cu[7] = 4, cl[8] = -1, cu[8] = 1;
    conic_linear(t, 3, 10, A, rl, ru, cl, cu, c);
    const PreFOSCone direct[] = {cone(PREFOS_SOC, 3, 0), cone(PREFOS_SOC, 1, 0),
                                 cone(PREFOS_PSD, 3, 2)};
    const int32_t index[] = {0, 1, 2, 3, 4, 5, 6};
    conic_direct(t, 3, direct, index);
    double G[10 * 10] = {0};
    G[0 * 10 + 7] = 1;
    G[1 * 10 + 8] = 1, G[1 * 10 + 0] = -1;
    G[2 * 10 + 9] = 1;
    G[3 * 10 + 7] = 1, G[3 * 10 + 8] = 1;
    G[4 * 10 + 9] = 1, G[4 * 10 + 4] = 1;
    G[5 * 10 + 8] = 1;
    G[6 * 10 + 9] = 1;
    G[7 * 10 + 7] = 1;
    G[8 * 10 + 8] = 1, G[8 * 10 + 9] = 1;
    G[9 * 10 + 7] = 1;
    const double h[] = {1, 0, 0, -2, 0, 0, 3, 0, 0, -1};
    const PreFOSCone affine[] = {cone(PREFOS_SOC, 3, 0),
                                 cone(PREFOS_NONNEGATIVE, 2, 0),
                                 cone(PREFOS_RSOC, 2, 0), cone(PREFOS_PSD, 3, 2)};
    conic_affine(t, 10, G, h, 4, affine);
}

static bool coords_are(const PfWorkspace *ws, int32_t k, const int32_t *want,
                       int32_t dim)
{
    const PfConeInfo *c = &ws->cones.cone[k];
    return c->live && c->dim == dim &&
           memcmp(pf_cone_coords(&ws->cones, k), want,
                  (size_t) dim * sizeof(int32_t)) == 0;
}

/* The cone tables, G and its tags and activities as the build leaves them. */
static int build(void)
{
    Fixture f;
    model(&f.t);
    CHECK(open_fixture(&f) == 0);
    const PfWorkspace *ws = f.ws;
    /* The orthant of dimension 1 is a bound. */
    CHECK(f.model.n_cones == 2 && f.model.col_lo[3] == 0.0 &&
          isinf(f.model.col_hi[3]));
    CHECK(!(ws->col_tag[3] & PF_COL_IN_CONE) && pf_cone_of_col(&ws->cones, 3) < 0);
    CHECK(ws->cones.count == 6 && ws->cones.live == 6);
    const int32_t soc[] = {0, 1, 2}, psd[] = {4, 5, 6};
    CHECK(coords_are(ws, 0, soc, 3) && !ws->cones.cone[0].affine);
    CHECK(coords_are(ws, 1, psd, 3) && ws->cones.cone[1].order == 2);
    const int32_t a0[] = {0, 1, 2}, a1[] = {3, 4}, a2[] = {5, 6}, a3[] = {7, 8, 9};
    CHECK(coords_are(ws, 2, a0, 3) && ws->cones.cone[2].affine);
    CHECK(coords_are(ws, 3, a1, 2) && coords_are(ws, 4, a2, 2));
    CHECK(coords_are(ws, 5, a3, 3) && ws->cones.cone[5].type == PREFOS_PSD);
    CHECK(pf_cone_of_row(&ws->cones, 8) == 5 && ws->cones.row_slot[8] == 1);
    CHECK(pf_cone_of_col(&ws->cones, 5) == 1 && ws->cones.col_slot[5] == 1);
    for (int32_t j = 0; j < 10; ++j)
    {
        const bool direct = j <= 6 && j != 3, in_g = j == 0 || j == 4 || j >= 7;
        CHECK(((ws->col_tag[j] & PF_COL_IN_CONE) != 0) == direct);
        CHECK(((ws->col_tag[j] & PF_COL_IN_G) != 0) == in_g);
    }
    /* G and G' with twins; h; activities of g_r'x over the bounds. */
    CHECK(ws->G.rows == 10 && ws->GT.rows == 10 && ws->G.nnz == 14);
    CHECK(ws->live_g_rows == 10 && ws->h[6] == 3.0 && ws->h[9] == -1.0);
    CHECK(pf_ws_col_affine_len(ws, 9) == 4 && pf_ws_affine_len(ws, 8) == 2);
    CHECK(ws->g_act[0].min == 0.0 && ws->g_act[0].max == 4.0);
    CHECK(ws->g_act[3].min == -1.0 && ws->g_act[3].max == 5.0);
    CHECK(ws->g_act[1].inf_min == 1 && ws->g_act[1].inf_max == 1);
    CHECK(ws->epoch[0] == 0 && ws->g_epoch[0] == 0);
    CHECK(pf_ws_check(ws));
    close_fixture(&f);
    return 0;
}

/* The affine orthants move to A at the build, one record each; the emission keeps
 * the other cones in index order, G's rows by cone and slot, and h. */
static int orthants(void)
{
    Fixture f;
    model(&f.t);
    CHECK(open_fixture(&f) == 0);
    PfWorkspace *ws = f.ws;
    CHECK(pf_restrict_orthants(ws) == PF_OK && pf_ws_check(ws));
    CHECK(ws->cones.live == 4 && !ws->cones.cone[3].live && !ws->cones.cone[4].live);
    CHECK(f.tape.count == 2 && f.tape.kind[0] == PF_REC_RESTRICT_CONE &&
          f.tape.kind[1] == PF_REC_RESTRICT_CONE);
    CHECK(ws->m == 7 && ws->live_rows == 7 && ws->live_g_rows == 6);
    for (int32_t r = 3; r <= 6; ++r)
    {
        CHECK(!pf_ws_affine_live(ws, r) && (ws->g_tag[r] & PF_AFF_MOVED));
        CHECK(pf_cone_of_row(&ws->cones, r) < 0 && pf_ws_affine_len(ws, r) == 0);
        CHECK(ws->row_tag[r] & PF_ROW_GENERATED);
        CHECK(isinf(ws->row_hi[r]) && ws->row_lo[r] == -f.t.h[r]);
    }
    CHECK(!signbit(ws->row_lo[4]) && pf_ws_coef(ws, 4, 4) == 1.0 &&
          pf_ws_coef(ws, 4, 9) == 1.0 && pf_ws_row_len(ws, 6) == 1);
    /* x8 left G rows 3 and 5 but is still in rows 1 and 8. */
    CHECK(pf_ws_col_affine_len(ws, 8) == 2 && (ws->col_tag[8] & PF_COL_IN_G));
    PfModel out;
    int32_t *col_of, *row_of, *affine_of, g;
    CHECK(pf_ws_emit(ws, &out, &col_of, &row_of) == PF_OK);
    CHECK(pf_ws_affine_map(ws, &affine_of, &g) == PF_OK && g == 6);
    const int32_t rows[] = {0, 1, 2, 7, 8, 9};
    CHECK(memcmp(affine_of, rows, sizeof(rows)) == 0);
    CHECK(out.m == 7 && out.n == 10 && out.n_cones == 2 && out.n_affine == 2);
    CHECK(out.cones[0].type == PREFOS_SOC && out.cones[0].dim == 3 &&
          out.cones[1].type == PREFOS_PSD && out.cones[1].order == 2 &&
          out.cones[1].index[2] == 6);
    CHECK(out.affine[0].type == PREFOS_SOC && out.affine[1].type == PREFOS_PSD &&
          out.affine[1].dim == 3 && out.G.rows == 6 && out.G.nnz == 8);
    CHECK(out.h[0] == 1.0 && out.h[5] == -1.0 && out.col_lo[3] == 0.0);
    /* Row 4 of the reduced G is g8 = x8 + x9, sorted. */
    CHECK(out.G.row_start[4] == 5 && out.G.col[5] == 8 && out.G.col[6] == 9);
    pf_model_free(&out);
    free(col_of);
    free(row_of);
    free(affine_of);
    close_fixture(&f);
    return 0;
}

/* Bounds move the activities of the rows of G; a fixed column of G leaves its value
 * in h and its entries out of the rows, whose epochs advance. */
static int bounds_and_fixing(void)
{
    Fixture f;
    model(&f.t);
    CHECK(open_fixture(&f) == 0);
    PfWorkspace *ws = f.ws;
    pf_ws_set_bounds(ws, 7, 1.0, 2.0);
    CHECK(ws->g_act[0].min == 1.0 && ws->g_act[0].max == 2.0 && pf_ws_check(ws));
    pf_ws_set_bounds(ws, 9, 2.0, 2.0);
    CHECK(pf_ws_check(ws) && ws->g_act[2].min == 2.0);
    const uint32_t before = ws->g_epoch[8];
    CHECK(pf_fix(ws, 9, 2.0, PF_FIX_BOUNDS) == PF_OK && pf_ws_check(ws));
    CHECK(ws->h[2] == 2.0 && ws->h[4] == 2.0 && ws->h[6] == 5.0 && ws->h[8] == 2.0);
    CHECK(pf_ws_affine_len(ws, 2) == 0 && pf_ws_affine_len(ws, 8) == 1);
    CHECK(ws->g_epoch[8] > before && ws->g_act[8].min == -1.0);
    CHECK(ws->G.nnz == 10);
    /* A coordinate of a direct cone is never fixed; a column of G is. */
    CHECK(pf_fix(ws, 0, 0.0, PF_FIX_EMPTY) == PF_REJECTED);
    pf_ws_set_bounds(ws, 7, 1.0, 1.0);
    CHECK(pf_fix(ws, 7, 1.0, PF_FIX_BOUNDS) == PF_OK);
    CHECK(pf_ws_affine_len(ws, 7) == 0 && ws->h[7] == 1.0 && ws->h[9] == 0.0);
    close_fixture(&f);
    return 0;
}

/* Every change of a row's coefficients advances its epoch, and so does a change of
 * the cone membership of one of its columns. */
static int epochs(void)
{
    Fixture f;
    model(&f.t);
    CHECK(open_fixture(&f) == 0);
    PfWorkspace *ws = f.ws;
    pf_ws_set_coef(ws, 1, 9, 2.0);
    CHECK(ws->epoch[1] == 1 && ws->epoch[0] == 0 && ws->epoch[2] == 0);
    pf_ws_combine_rows(ws, 2, 1.0, 0, -1);
    CHECK(ws->epoch[2] == 1 && ws->epoch[0] == 0);
    /* SOC (x0, x1, x2) loses its tail x2: the rows holding x0 or x1, in A and G. */
    const int32_t keep[] = {0, 1};
    pf_ws_cone_restrict(ws, 0, 0, 2, keep);
    CHECK(ws->epoch[0] == 1 && ws->epoch[1] == 2 && ws->epoch[2] == 2);
    CHECK(ws->g_epoch[1] == 1 && ws->g_epoch[0] == 0);
    close_fixture(&f);
    return 0;
}

static bool listed(const PfIntVec *v, const int32_t *ids, int64_t count)
{
    if (v->count != count) return false;
    for (int64_t k = 0; k < count; ++k)
        if (v->data[k] != ids[k]) return false;
    return true;
}

/* The direct SOC restricted to its first two slots: x2 leaves, its tag cleared
 * before any bound is set, and the cone and x2 are reported. */
static int restrict_direct(void)
{
    Fixture f;
    model(&f.t);
    CHECK(open_fixture(&f) == 0);
    PfWorkspace *ws = f.ws;
    const int32_t coords =
        pf_changes_subscribe(&ws->changes, PF_CHANGE(PF_CONE_COORDS));
    const int32_t locks =
        pf_changes_subscribe(&ws->changes, PF_CHANGE(PF_COL_LOCKS));
    const int32_t keep[] = {1, 0}; /* reordered: x1 first */
    pf_ws_cone_restrict(ws, 0, 0, 2, keep);
    CHECK(!(ws->col_tag[2] & PF_COL_IN_CONE) && pf_cone_of_col(&ws->cones, 2) < 0);
    const int32_t now[] = {1, 0};
    CHECK(coords_are(ws, 0, now, 2) && ws->cones.col_slot[1] == 0 &&
          ws->cones.col_slot[0] == 1);
    pf_ws_set_bounds(ws, 2, 0.0, 0.0);
    CHECK(pf_ws_check(ws));
    PfIntVec rows = {0}, cols = {0}, cones = {0}, affine = {0};
    pf_changes_take_conic(&ws->changes, coords, &cones, &affine);
    const int32_t zero = 0, two = 2;
    CHECK(listed(&cones, &zero, 1) && affine.count == 0);
    pf_changes_take(&ws->changes, locks, &rows, &cols);
    CHECK(listed(&cols, &two, 1));
    /* Restricted to nothing, the cone goes; its coordinates take bounds after. */
    pf_ws_cone_restrict(ws, 0, 0, 0, NULL);
    CHECK(!ws->cones.cone[0].live && ws->cones.live == 5);
    pf_ws_set_bounds(ws, 0, 0.0, 0.0);
    pf_ws_set_bounds(ws, 1, 0.0, 0.0);
    CHECK(pf_ws_check(ws) && !(ws->col_tag[0] & PF_COL_IN_CONE));
    pf_int_free(&rows);
    pf_int_free(&cols);
    pf_int_free(&cones);
    pf_int_free(&affine);
    close_fixture(&f);
    return 0;
}

/* A PSD cone of order 4 over x0..x9 splits into the blocks {0, 1} and {2, 3},
 * appended after the others; the cross coordinates leave. */
static int split_direct(void)
{
    Fixture f;
    double A[1 * 12] = {1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0};
    const double rl[] = {1}, ru[] = {1};
    double cl[12], cu[12], c[12] = {0};
    for (int32_t j = 0; j < 12; ++j) cl[j] = -INFINITY, cu[j] = INFINITY;
    conic_linear(&f.t, 1, 12, A, rl, ru, cl, cu, c);
    const PreFOSCone direct[] = {cone(PREFOS_SOC, 2, 0), cone(PREFOS_PSD, 10, 4)};
    const int32_t index[] = {10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    conic_direct(&f.t, 2, direct, index);
    CHECK(open_fixture(&f) == 0);
    PfWorkspace *ws = f.ws;
    /* slots: X00 0, X10 1, X11 2, X20 3, X21 4, X22 5, X30 6, X31 7, X32 8, X33 9 */
    const int32_t order[] = {2, 2}, start[] = {0, 3, 6}, keep[] = {0, 1, 2, 5, 8, 9};
    const int32_t first = pf_ws_cone_split(ws, 1, 2, order, start, keep);
    CHECK(first == 2 && ws->cones.count == 4 && ws->cones.live == 3);
    CHECK(!ws->cones.cone[1].live && ws->cones.cone[2].order == 2);
    const int32_t b0[] = {0, 1, 2}, b1[] = {5, 8, 9};
    CHECK(coords_are(ws, 2, b0, 3) && coords_are(ws, 3, b1, 3));
    for (int32_t j = 3; j <= 7; ++j)
    {
        const bool cross = j != 5;
        CHECK(((ws->col_tag[j] & PF_COL_IN_CONE) == 0) == cross);
        if (cross) pf_ws_set_bounds(ws, j, 0.0, 0.0);
    }
    CHECK(pf_ws_check(ws));
    PfModel out;
    int32_t *col_of, *row_of;
    CHECK(pf_ws_emit(ws, &out, &col_of, &row_of) == PF_OK);
    CHECK(out.n_cones == 3 && out.cones[0].type == PREFOS_SOC &&
          out.cones[1].index[2] == 2 && out.cones[2].index[1] == 8);
    pf_model_free(&out);
    free(col_of);
    free(row_of);
    close_fixture(&f);
    return 0;
}

/* Rows of G leave for A, as an equality or an inequality either way, or, empty, by
 * themselves; the restriction of their cone follows. The shapes are the table's
 * only: which coordinates a face keeps is restrict_cone's to prove. */
static int affine_moves(void)
{
    Fixture f;
    model(&f.t);
    CHECK(open_fixture(&f) == 0);
    PfWorkspace *ws = f.ws;
    const int32_t removed =
        pf_changes_subscribe(&ws->changes, PF_CHANGE(PF_AFFINE_REMOVED));
    const int32_t i = pf_ws_move_affine(ws, 2, PF_AFFINE_EQUAL);
    CHECK(i == 3 && ws->row_lo[3] == 0.0 && ws->row_hi[3] == 0.0 &&
          !signbit(ws->row_lo[3]) && (ws->row_tag[3] & PF_ROW_EQ));
    CHECK(ws->cones.slot[ws->cones.cone[2].first + 2] == -1);
    const int32_t keep[] = {0, 1};
    pf_ws_cone_restrict(ws, 2, 0, 2, keep);
    CHECK(ws->cones.cone[2].dim == 2 && pf_ws_check(ws));
    CHECK(pf_ws_move_affine(ws, 6, PF_AFFINE_AT_MOST) == 4 &&
          ws->row_hi[4] == -3.0 && isinf(ws->row_lo[4]) && ws->row_lo[4] < 0);
    CHECK(pf_ws_move_affine(ws, 5, PF_AFFINE_AT_LEAST) == 5);
    pf_ws_cone_restrict(ws, 4, 0, 0, NULL);
    CHECK(!ws->cones.cone[4].live && pf_ws_check(ws));
    /* g7 = x7 empties once x7 is fixed, and leaves by itself; with g8 moved, the
     * PSD cone keeps X11. */
    pf_ws_set_bounds(ws, 7, 1.0, 1.0);
    CHECK(pf_fix(ws, 7, 1.0, PF_FIX_BOUNDS) == PF_OK &&
          pf_ws_affine_len(ws, 7) == 0);
    pf_ws_remove_affine(ws, 7);
    CHECK(!pf_ws_affine_live(ws, 7) && !(ws->g_tag[7] & PF_AFF_MOVED));
    CHECK(pf_ws_move_affine(ws, 8, PF_AFFINE_EQUAL) == 6);
    const int32_t keep7[] = {2};
    pf_ws_cone_restrict(ws, 5, 1, 1, keep7);
    CHECK(ws->cones.cone[5].order == 1 && ws->cones.row_slot[9] == 0);
    CHECK(ws->live_g_rows == 5 && pf_ws_check(ws));
    PfIntVec rows = {0}, cols = {0}, cones = {0}, affine = {0};
    pf_changes_take_conic(&ws->changes, removed, &cones, &affine);
    const int32_t left[] = {2, 6, 5, 7, 8};
    CHECK(listed(&affine, left, 5) && cones.count == 0);
    pf_int_free(&rows);
    pf_int_free(&cols);
    pf_int_free(&cones);
    pf_int_free(&affine);
    close_fixture(&f);
    return 0;
}

/* What the subscribers to the kinds of rows of G and cones receive. */
static int reports(void)
{
    Fixture f;
    model(&f.t);
    CHECK(open_fixture(&f) == 0);
    PfWorkspace *ws = f.ws;
    int32_t s[PF_CHANGE_KINDS];
    for (int32_t kind = PF_FIRST_CONE_CHANGE; kind < PF_CHANGE_KINDS; ++kind)
        s[kind] = pf_changes_subscribe(&ws->changes, PF_CHANGE(kind));
    CHECK(pf_restrict_orthants(ws) == PF_OK);
    PfIntVec cones = {0}, affine = {0};
    pf_changes_take_conic(&ws->changes, s[PF_CONE_REMOVED], &cones, &affine);
    const int32_t gone[] = {3, 4}, moved[] = {3, 4, 5, 6};
    CHECK(listed(&cones, gone, 2));
    pf_changes_take_conic(&ws->changes, s[PF_AFFINE_REMOVED], &cones, &affine);
    CHECK(listed(&affine, moved, 4));
    pf_changes_take_conic(&ws->changes, s[PF_AFFINE_ACTIVITY], &cones, &affine);
    pf_changes_take_conic(&ws->changes, s[PF_AFFINE_COEFS], &cones, &affine);
    pf_ws_set_bounds(ws, 8, 0.0, 1.0);
    pf_changes_take_conic(&ws->changes, s[PF_AFFINE_ACTIVITY], &cones, &affine);
    const int32_t of8[] = {1, 8};
    CHECK(listed(&affine, of8, 2) && cones.count == 0);
    pf_ws_set_bounds(ws, 9, 1.0, 1.0);
    CHECK(pf_fix(ws, 9, 1.0, PF_FIX_BOUNDS) == PF_OK);
    pf_changes_take_conic(&ws->changes, s[PF_AFFINE_COEFS], &cones, &affine);
    const int32_t of9[] = {2, 8};
    CHECK(listed(&affine, of9, 2));
    pf_changes_take_conic(&ws->changes, s[PF_CONE_COORDS], &cones, &affine);
    CHECK(cones.count == 0);
    pf_int_free(&cones);
    pf_int_free(&affine);
    close_fixture(&f);
    return 0;
}

/* The check of invariant 6 catches a coordinate with a finite bound, a slot that
 * disagrees with its table, and a row of G outside every cone. */
static int invariant_six(void)
{
    Fixture f;
    model(&f.t);
    CHECK(open_fixture(&f) == 0);
    PfWorkspace *ws = f.ws;
    CHECK(pf_ws_check(ws));
    ws->col_lo[1] = 0.0;
    CHECK(!pf_ws_check(ws));
    ws->col_lo[1] = -INFINITY;
    ws->cones.row_slot[1] = 2;
    CHECK(!pf_ws_check(ws));
    ws->cones.row_slot[1] = 1;
    ws->cones.row_cone[1] = -1;
    CHECK(!pf_ws_check(ws));
    ws->cones.row_cone[1] = 2;
    ws->col_tag[9] &= (PfColTag) ~PF_COL_IN_G;
    CHECK(!pf_ws_check(ws));
    ws->col_tag[9] |= PF_COL_IN_G;
    CHECK(pf_ws_check(ws));
    close_fixture(&f);
    return 0;
}

/* The size statistics through the API, for the input and the reduced problem. */
static int statistics(void)
{
    Conic t;
    model(&t);
    /* As built the model is infeasible: x0, the t of an SOC, is nonnegative, x7 +
     * x8 >= 2 by an orthant row, and x0 + x7 + x8 = 1, which the extent of the row
     * proves (design §6.8). With the side 3 it is feasible. */
    t.row_lo[0] = t.row_hi[0] = 3.0;
    PreFOSPresolver *p = NULL;
    CHECK(prefos_create(&t.p, NULL, &p) == PREFOS_OK);
    CHECK(prefos_presolve(p) == PREFOS_OK);
    double v;
    CHECK(prefos_stat(p, "cones", &v) == PREFOS_OK && v == 2.0);
    CHECK(prefos_stat(p, "cone_dimension", &v) == PREFOS_OK && v == 6.0);
    CHECK(prefos_stat(p, "affine_cones", &v) == PREFOS_OK && v == 4.0);
    CHECK(prefos_stat(p, "affine_dimension", &v) == PREFOS_OK && v == 10.0);
    CHECK(prefos_stat(p, "affine_nonzeros", &v) == PREFOS_OK && v == 14.0);
    CHECK(prefos_stat(p, "psd_order", &v) == PREFOS_OK && v == 4.0);
    CHECK(prefos_stat(p, "psd_max_order", &v) == PREFOS_OK && v == 2.0);
    CHECK(prefos_stat(p, "quadratic_nonzeros", &v) == PREFOS_OK && v == 0.0);
    const PreFOSProblem *r = prefos_reduced(p);
    CHECK(r != NULL);
    CHECK(prefos_stat(p, "reduced_affine_cones", &v) == PREFOS_OK &&
          v == (double) r->n_affine && v <= 2.0);
    CHECK(prefos_stat(p, "reduced_affine_dimension", &v) == PREFOS_OK &&
          v == (double) r->G.rows);
    CHECK(prefos_stat(p, "reduced_affine_nonzeros", &v) == PREFOS_OK &&
          v == (double) r->G.nnz);
    CHECK(prefos_stat(p, "reduced_cones", &v) == PREFOS_OK &&
          v == (double) r->n_cones);
    for (int32_t k = 0; k < r->n_affine; ++k)
        CHECK(!pf_cone_orthant(r->affine[k].type, r->affine[k].dim));
    CHECK(prefos_stat(p, "reduced_psd_unknown", &v) == PREFOS_INVALID);
    prefos_free(p);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(build, failures);
    RUN(orthants, failures);
    RUN(bounds_and_fixing, failures);
    RUN(epochs, failures);
    RUN(restrict_direct, failures);
    RUN(split_direct, failures);
    RUN(affine_moves, failures);
    RUN(reports, failures);
    RUN(invariant_six, failures);
    RUN(statistics, failures);
    return failures != 0;
}
