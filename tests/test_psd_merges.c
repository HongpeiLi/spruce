/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Merges of PSD indices (merge_indices, the restrict_kernel record): rows X_ii = a,
 * X_jj = b and X_ij = c with c^2 = ab merge j into i. The planted points lie on the
 * face exactly: X = V Y V' with dyadic ratios and Y, so that every fixed value and
 * minor is exact but for the sqrt 2 of the off-diagonal rows; S spans the kernel
 * directions and the null vector of Y, complementary. The proof rows' multipliers
 * carry 4 u_e u_e' of each pair; the reduced point moves them onto the root's row,
 * which the reduced problem cannot tell apart, so that the replay must repair.
 * Cases: a = b, a != b with either sign, a group of three (one pair off the tree),
 * two groups, a chain without the pair of its ends; groups whose pairs off the tree
 * are proof terms too (of three, of four, a chain with its ends' pair); a merge and
 * a kernel face, and a merge and a coordinate face, either way round, with and
 * without face normals; each in PRIMAL, PRIMAL_DUAL, FARKAS and RAY, measured on
 * the input with spruce_evaluate: the rows, Xk = 0 for the kernel directions, the
 * dual cone within the tolerance and the least eigenvalue of S. Then the geometry's
 * minor test, consistency test and repair, the refusals (of the forest's pairs and
 * of the terms off it, and of rows that are not the input's when only those may
 * merge), the rule's plans (terms, inconsistent cycles, the cap on terms) and the
 * rule through the presolver: both presets, the switch, a chain, inconsistent signs
 * (infeasible), minors off by more than the rounding, an index that may not leave,
 * a chain of two merges (the second refused with input rows alone), and recovery
 * through parallel rows with and without the terms. */

#include "conic_fixture.h"
#include "primitives/coordinates.h"
#include "schedule/rule.h"
#include "verify/eigen.h"

#include <math.h>

#define R2 1.4142135623730951
#define M_TOL 1e-9 /* the recovery's tolerance */
#define N_MAX 6
#define PAIRS 6

static int32_t slot_of(int32_t i, int32_t j)
{
    return sp_geometry_psd_slot(i, j);
}

static int32_t diagonal(int32_t i)
{
    return slot_of(i, i);
}

/* ---- The cases ---------------------------------------------------------- */

typedef struct
{
    const char *name;
    int32_t n;
    int32_t root[N_MAX];    /* per index: its root, itself when kept */
    double ratio[N_MAX];    /* per index: row i of X over its root's */
    int32_t pairs, tree;    /* pairs with rows; the first `tree` are the merge's */
    int32_t pair[PAIRS][2]; /* (parent, child), parents first */
    double v[PAIRS];        /* the row of X_ij: (sqrt2 v) slot = 2 v X_ij */
    int32_t pivot;          /* a kernel face's pivot, -1 none */
    double u[N_MAX];        /* its u, |u_j| = 1 on its support, kept indices */
    int32_t zero;           /* an index a row X_zz <= 0 holds at zero, -1 none */
    int32_t single;         /* a kept index in no group and off u: the ray's */
    int32_t extra;          /* pairs after the tree's the merge takes as terms */
} MergeCase;

static const MergeCase cases[] = {
    {"a = b", 3, {0, 0, 2}, {1, 1, 1}, 1, 1, {{0, 1}}, {1}, -1, {0}, -1, 2},
    {"a != b, negative",
     3,
     {0, 1, 1},
     {1, 1, -2},
     1,
     1,
     {{1, 2}},
     {0.5},
     -1,
     {0},
     -1,
     0},
    {"a != b, positive",
     4,
     {0, 1, 1, 3},
     {1, 1, 0.5, 1},
     1,
     1,
     {{1, 2}},
     {2},
     -1,
     {0},
     -1,
     3},
    {"group of three",
     4,
     {0, 1, 1, 1},
     {1, 1, -1, 2},
     3,
     2,
     {{1, 2}, {1, 3}, {2, 3}},
     {1, 1, 1},
     -1,
     {0},
     -1,
     0},
    {"two groups",
     6,
     {0, 1, 0, 1, 1, 5},
     {1, 1, 2, -1, 0.5, 1},
     3,
     3,
     {{0, 2}, {1, 3}, {1, 4}},
     {1, 1, 0.5},
     -1,
     {0},
     -1,
     5},
    {"chain",
     4,
     {0, 0, 0, 3},
     {1, -1, -2, 1},
     2,
     2,
     {{0, 1}, {1, 2}},
     {1, 1},
     -1,
     {0},
     -1,
     3},
    {"merge and kernel",
     5,
     {0, 0, 2, 3, 4},
     {1, -2, 1, 1, 1},
     1,
     1,
     {{0, 1}},
     {1},
     3,
     {1, 0, 1, -1, 0},
     -1,
     4},
    {"merge and zero",
     5,
     {0, 0, 2, 3, 4},
     {1, 1, 1, 1, 1},
     1,
     1,
     {{0, 1}},
     {1},
     -1,
     {0},
     2,
     4},
    {"group of three, every pair",
     4,
     {0, 1, 1, 1},
     {1, 1, -1, 2},
     3,
     2,
     {{1, 2}, {1, 3}, {2, 3}},
     {1, 1, 1},
     -1,
     {0},
     -1,
     0,
     1},
    {"group of four, every pair",
     5,
     {0, 0, 0, 0, 4},
     {1, -1, 2, 0.5, 1},
     6,
     3,
     {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}},
     {1, 0.5, 2, 1, 1, 0.25},
     -1,
     {0},
     -1,
     4,
     3},
    {"chain with its ends' pair",
     4,
     {0, 0, 0, 3},
     {1, -1, -2, 1},
     3,
     2,
     {{0, 1}, {1, 2}, {0, 2}},
     {1, 1, 0.5},
     -1,
     {0},
     -1,
     3,
     1},
};

#define N_CASES ((int32_t) (sizeof(cases) / sizeof(cases[0])))

/* Whether index i leaves the cone on the face: a child, the kernel pivot, or the
 * zero index. */
static bool leaves(const MergeCase *c, int32_t i)
{
    return c->root[i] != i || i == c->pivot || i == c->zero;
}

/* V: row i of X over the kept indices (n x n, kept columns only). */
static void face_basis(const MergeCase *c, double *V)
{
    const int32_t n = c->n;
    for (int32_t q = 0; q < n * n; ++q) V[q] = 0.0;
    for (int32_t i = 0; i < n; ++i)
    {
        if (i == c->zero) continue;
        if (i == c->pivot)
        {
            for (int32_t j = 0; j < n; ++j)
                if (j != i && c->u[j] != 0.0) V[i * n + j] = -c->u[j] / c->u[i];
            continue;
        }
        V[i * n + c->root[i]] = c->ratio[i];
    }
}

/* The kernel direction of a leaving index: e_p - Σ_j V_pj e_j. */
static void direction(const MergeCase *c, const double *V, int32_t p, double *k)
{
    for (int32_t j = 0; j < c->n; ++j) k[j] = j == p ? 1.0 : -V[p * c->n + j];
}

/* svec of the symmetric n x n M (row-major). */
static void to_svec(int32_t n, const double *M, double *v)
{
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j <= i; ++j)
            v[slot_of(i, j)] = i == j ? M[i * n + j] : R2 * M[i * n + j];
}

static void from_svec(int32_t n, const double *v, double *M)
{
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j <= i; ++j)
            M[i * n + j] = M[j * n + i] =
                i == j ? v[slot_of(i, j)] : v[slot_of(i, j)] / R2;
}

/* X = V Y V' with Y = m I - J + Σ (x + 1) / 4 (e_x - e_x+1)(e_x - e_x+1)' over the
 * m kept indices: dyadic, of rank m - 1, Y1 = 0. S = Σ_p (1 + p / 4) k_p k_p' + 1/2
 * ww' over the leaving p, w the kept indices' sum: Xk_p = 0 and Xw = V Y 1 = 0. */
static void plant(const MergeCase *c, double *X, double *S)
{
    const int32_t n = c->n;
    double V[N_MAX * N_MAX], Y[N_MAX * N_MAX] = {0};
    face_basis(c, V);
    int32_t kept[N_MAX], m = 0;
    for (int32_t i = 0; i < n; ++i)
        if (!leaves(c, i)) kept[m++] = i;
    for (int32_t x = 0; x < m; ++x)
        for (int32_t y = 0; y < m; ++y) Y[x * m + y] = (x == y ? m : 0.0) - 1.0;
    for (int32_t x = 0; x + 1 < m; ++x)
    {
        const double w = 0.25 * (x + 1);
        Y[x * m + x] += w;
        Y[(x + 1) * m + x + 1] += w;
        Y[x * m + x + 1] -= w;
        Y[(x + 1) * m + x] -= w;
    }
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j < n; ++j)
        {
            double s = 0.0;
            for (int32_t a = 0; a < m; ++a)
                for (int32_t b = 0; b < m; ++b)
                    s += V[i * n + kept[a]] * Y[a * m + b] * V[j * n + kept[b]];
            X[i * n + j] = s;
        }
    for (int32_t q = 0; q < n * n; ++q) S[q] = 0.0;
    for (int32_t p = 0; p < n; ++p)
    {
        if (!leaves(c, p)) continue;
        double k[N_MAX];
        direction(c, V, p, k);
        for (int32_t i = 0; i < n; ++i)
            for (int32_t j = 0; j < n; ++j)
                S[i * n + j] += (1.0 + 0.25 * p) * k[i] * k[j];
    }
    for (int32_t a = 0; a < m; ++a)
        for (int32_t b = 0; b < m; ++b) S[kept[a] * n + kept[b]] += 0.5;
}

/* Where the columns and rows of a case lie: the cone's slots, then a free column;
 * the rows of the diagonals in pairs, of the pairs, of the kernel face, of the zero,
 * and the link or certificate row. */
typedef struct
{
    int32_t dim, f, cols;
    int32_t diag[N_MAX]; /* per index: its row, or -1 */
    int32_t pair[PAIRS], kernel, zero, last, rows;
} Layout;

static Layout layout(const MergeCase *c, SpruceRecovery kind)
{
    Layout l;
    l.dim = c->n * (c->n + 1) / 2;
    l.f = l.dim;
    l.cols = l.dim + 1;
    int32_t r = 0;
    for (int32_t i = 0; i < c->n; ++i)
    {
        l.diag[i] = -1;
        for (int32_t e = 0; e < c->pairs && l.diag[i] < 0; ++e)
            if (c->pair[e][0] == i || c->pair[e][1] == i) l.diag[i] = r++;
    }
    for (int32_t e = 0; e < c->pairs; ++e) l.pair[e] = r++;
    l.kernel = c->pivot >= 0 ? r++ : -1;
    l.zero = c->zero >= 0 ? r++ : -1;
    l.last = kind == SPRUCE_RAY ? -1 : r++;
    l.rows = r;
    return l;
}

static double link_weight(int32_t s)
{
    return 0.5 + 0.25 * (s % 5) - 0.1 * (s % 3);
}

/* The planted model of a case (see the top). */
static void merge_model(Conic *t, const MergeCase *c, SpruceRecovery kind, Point *p)
{
    const Layout l = layout(c, kind);
    const int32_t n = c->n, cols = l.cols;
    double X[N_MAX * N_MAX], S[N_MAX * N_MAX], xv[C_MAX], sv[C_MAX];
    plant(c, X, S);
    to_svec(n, X, xv);
    to_svec(n, S, sv);
    memset(p, 0, sizeof(*p));
    double A[C_MAX * C_MAX] = {0}, rl[C_MAX], ru[C_MAX];
    for (int32_t i = 0; i < n; ++i)
    {
        const int32_t r = l.diag[i];
        if (r < 0) continue;
        A[r * cols + diagonal(i)] = 1.0;
        rl[r] = ru[r] = X[i * n + i];
    }
    for (int32_t e = 0; e < c->pairs; ++e)
    {
        const int32_t r = l.pair[e], i = c->pair[e][0], j = c->pair[e][1];
        A[r * cols + slot_of(i, j)] = R2 * c->v[e];
        rl[r] = ru[r] = 2.0 * c->v[e] * X[i * n + j];
    }
    /* the rows of each pair of the merge, its tree's and its terms', carry 4 u_e
     * u_e', u_e = r_j e_i - r_i e_j */
    for (int32_t e = 0; kind != SPRUCE_RAY && e < c->tree + c->extra; ++e)
    {
        const int32_t i = c->pair[e][0], j = c->pair[e][1];
        const double ri = c->ratio[i], rj = c->ratio[j];
        p->y[l.diag[i]] += 4.0 * rj * rj;
        p->y[l.diag[j]] += 4.0 * ri * ri;
        p->y[l.pair[e]] += -R2 * 4.0 * ri * rj / (R2 * c->v[e]);
    }
    if (l.kernel >= 0)
    {
        const int32_t r = l.kernel;
        for (int32_t i = 0; i < n; ++i)
            for (int32_t j = 0; j <= i; ++j)
                A[r * cols + slot_of(i, j)] =
                    (i == j ? 1.0 : R2) * c->u[i] * c->u[j];
        rl[r] = -INFINITY;
        ru[r] = 0.0;
        p->y[r] = kind == SPRUCE_RAY ? 0.0 : 0.8;
    }
    if (l.zero >= 0)
    {
        A[l.zero * cols + diagonal(c->zero)] = 1.0;
        rl[l.zero] = -INFINITY, ru[l.zero] = 0.0;
        p->y[l.zero] = kind == SPRUCE_RAY ? 0.0 : 5.0;
    }
    for (int32_t s = 0; s < l.dim; ++s) p->z[s] = kind == SPRUCE_RAY ? 0.0 : -sv[s];
    if (kind == SPRUCE_FARKAS)
    {
        /* v = Σ y_r a_r - S on the cone: A'y = S with y_last = -1 */
        const int32_t r = l.last;
        for (int32_t s = 0; s < l.dim; ++s)
        {
            double v = -sv[s];
            for (int32_t q = 0; q < r; ++q) v += p->y[q] * A[q * cols + s];
            A[r * cols + s] = v;
        }
        rl[r] = 1.0, ru[r] = INFINITY;
        p->y[r] = -1.0;
    }
    else if (kind == SPRUCE_RAY)
    {
        /* the direction e_s e_s' of an index in no group, and x_f */
        p->x[diagonal(c->single)] = 1.0;
        p->x[l.f] = 1.0;
    }
    else
    {
        for (int32_t s = 0; s < l.dim; ++s) p->x[s] = xv[s];
        p->x[l.f] = 0.3;
        const int32_t r = l.last;
        double rhs = p->x[l.f];
        for (int32_t s = 0; s < l.dim; ++s)
        {
            A[r * cols + s] = link_weight(s);
            rhs += link_weight(s) * xv[s];
        }
        A[r * cols + l.f] = 1.0;
        rl[r] = ru[r] = rhs;
        p->y[r] = 0.7;
    }
    conic_init(t, l.rows, cols, A, rl, ru);
    const SpruceCone cone = conic_cone(SPRUCE_PSD, l.dim, n, 0.0);
    int32_t index[C_MAX];
    for (int32_t s = 0; s < l.dim; ++s) index[s] = s;
    conic_direct(t, 1, &cone, index);
    if (kind == SPRUCE_PRIMAL_DUAL || kind == SPRUCE_PRIMAL) conic_plant_costs(t, p);
    if (kind == SPRUCE_RAY) t->c[l.f] = -1.0;
}

/* ---- Round trips -------------------------------------------------------- */

static double least_eigenvalue(const Fixture *f, int32_t n)
{
    double S[N_MAX * N_MAX], w[N_MAX], minus[C_MAX];
    for (int32_t s = 0; s < n * (n + 1) / 2; ++s) minus[s] = -f->out.z[s];
    from_svec(n, minus, S);
    sp_verify_eigenvalues(n, S, w);
    double least = w[0];
    for (int32_t i = 1; i < n; ++i) least = fmin(least, w[i]);
    return least;
}

/* max over the kernel directions k of |Xk| / max(1, max |X|). */
static double kernel_residual(const Fixture *f, const MergeCase *c)
{
    const int32_t n = c->n;
    double X[N_MAX * N_MAX], V[N_MAX * N_MAX], top = 1.0, worst = 0.0;
    from_svec(n, f->out.x, X);
    face_basis(c, V);
    for (int32_t q = 0; q < n * n; ++q) top = fmax(top, fabs(X[q]));
    for (int32_t p = 0; p < n; ++p)
    {
        if (!leaves(c, p)) continue;
        double k[N_MAX];
        direction(c, V, p, k);
        for (int32_t i = 0; i < n; ++i)
        {
            double s = 0.0;
            for (int32_t j = 0; j < n; ++j) s += X[i * n + j] * k[j];
            worst = fmax(worst, fabs(s));
        }
    }
    return worst / top;
}

static SpStatus replay_tracked(Fixture *f, const Reduced *r, SpruceRecovery kind,
                               const Point *in, bool face_normals)
{
    memset(&f->out, 0, sizeof(f->out));
    for (int32_t k = 0; k < r->model.n; ++k)
    {
        f->out.x[r->col_of[k]] = in->x[k];
        f->out.z[r->col_of[k]] = in->z[k];
    }
    for (int32_t k = 0; k < r->model.m; ++k) f->out.y[r->row_of[k]] = in->y[k];
    uint8_t zero_on_face[C_MAX] = {0};
    SpRecoverState state = {.kind = kind,
                            .tolerance = M_TOL,
                            .x = f->out.x,
                            .y = f->out.y,
                            .z = f->out.z,
                            .affine_z = f->out.az,
                            .zero_on_face = face_normals ? zero_on_face : NULL};
    const SpStatus status = sp_replay(&f->tape, &state, face_normals);
    f->failed = state.failed;
    if (status != SP_OK || state.failed) return status;
    if (kind == SPRUCE_PRIMAL_DUAL || kind == SPRUCE_FARKAS)
        sp_derive_z(&f->model, kind, f->out.x, f->out.y, f->out.az, f->out.z);
    const SprucePointView view = {f->out.x, f->out.y, f->out.z, f->out.az};
    return spruce_evaluate(&f->t.p, kind, &view, &f->original) == SPRUCE_OK
               ? SP_OK
               : SP_INVALID;
}

/* The one entry of reduced row k, or false. */
static bool single_entry(const Reduced *r, int32_t k, int32_t *col, double *a)
{
    const SpCsr *A = &r->model.A;
    if (k < 0 || A->row_start[k + 1] - A->row_start[k] != 1) return false;
    *col = A->col[A->row_start[k]];
    *a = A->val[A->row_start[k]];
    return true;
}

/* The multipliers of the rows of a merged child (its diagonal and its pair) onto its
 * root's diagonal row, of which the reduced problem holds them as multiples: the
 * reduced point keeps its stationarity, and the replay meets S without the pairs'
 * terms. */
static void to_roots(const MergeCase *c, const Layout *l, const Reduced *r,
                     Point *in)
{
    for (int32_t e = 0; e < c->tree + c->extra; ++e)
    {
        const int32_t child = c->pair[e][1], root = c->root[child];
        const int32_t kr = reduced_row(r, l->diag[root]);
        /* a child's diagonal once, through its tree pair; every pair's own row */
        const int32_t moved[2] = {e < c->tree ? l->diag[child] : -1, l->pair[e]};
        int32_t col_r = -1, col_q = -1;
        double a_r = 0.0, a_q = 0.0;
        if (!single_entry(r, kr, &col_r, &a_r)) continue;
        for (int32_t x = 0; x < 2; ++x)
        {
            if (moved[x] < 0) continue;
            const int32_t kq = reduced_row(r, moved[x]);
            if (!single_entry(r, kq, &col_q, &a_q) || col_q != col_r) continue;
            in->y[kr] += in->y[kq] * (a_q / a_r);
            in->y[kq] = 0.0;
        }
    }
}

static int merge_trip(Fixture *f, const MergeCase *c, SpruceRecovery kind,
                      const Point *planted, bool normals)
{
    CHECK(point_passes(&f->t.p, kind, planted, &f->original));
    Reduced r;
    CHECK(reduced_open(f, &r) == SP_OK);
    Point in;
    restrict_point(f, &r, planted, &in);
    const Layout l = layout(c, kind);
    /* the row X_gg = b of each child took the cost of X_gg: its multiplier gives it
     * back */
    for (int32_t e = 0; kind == SPRUCE_PRIMAL_DUAL && e < c->tree; ++e)
    {
        const int32_t child = c->pair[e][1], k = reduced_row(&r, l.diag[child]);
        if (k >= 0) in.y[k] += f->t.c[diagonal(child)];
    }
    to_roots(c, &l, &r, &in);
    const int32_t zero_row = l.zero >= 0 ? reduced_row(&r, l.zero) : -1;
    if (zero_row >= 0) in.y[zero_row] = 0.0;
    if (kind == SPRUCE_PRIMAL_DUAL || kind == SPRUCE_FARKAS)
        restationary(&r, &in, kind == SPRUCE_PRIMAL_DUAL);
    const bool reduced_ok = point_passes(&r.view, kind, &in, &f->reduced);
    const SpStatus status = replay_tracked(f, &r, kind, &in, normals);
    reduced_close(&r);
    CHECK(reduced_ok);
    CHECK(status == SP_OK && !f->failed);
    SpruceResiduals *o = &f->original;
    if (normals && c->zero >= 0)
    {
        int32_t zero[N_MAX];
        for (int32_t i = 0; i < c->n; ++i) zero[i] = slot_of(c->zero, i);
        for (int32_t a = 0; a < c->n; ++a)
            for (int32_t b = a + 1; b < c->n; ++b)
                if (zero[b] < zero[a])
                {
                    const int32_t s = zero[a];
                    zero[a] = zero[b], zero[b] = s;
                }
        const SpruceFace face = {0, 0, c->n, zero};
        const SprucePointView view = {f->out.x, f->out.y, f->out.z, f->out.az};
        CHECK(spruce_evaluate_faces(&f->t.p, kind, &view, 1, &face, o) == SPRUCE_OK);
    }
    const double tight = 1e-10;
    switch (kind)
    {
        case SPRUCE_PRIMAL:
        case SPRUCE_RAY:
            CHECK(o->primal_residual <= tight);
            CHECK(kernel_residual(f, c) <= 1e-14);
            if (kind == SPRUCE_RAY) CHECK(o->certificate_value < -1e-3);
            break;
        case SPRUCE_PRIMAL_DUAL:
            CHECK(o->primal_residual <= tight && o->dual_residual <= tight);
            CHECK(o->complementarity <= tight && o->objective_gap <= tight);
            CHECK(o->dual_cone_residual <= M_TOL);
            CHECK(kernel_residual(f, c) <= 1e-14);
            break;
        case SPRUCE_FARKAS:
            CHECK(o->dual_residual <= tight && o->dual_cone_residual <= M_TOL);
            CHECK(o->certificate_value < -1e-3);
            break;
    }
    if (kind == SPRUCE_PRIMAL_DUAL || kind == SPRUCE_FARKAS)
    {
        /* S >= -tolerance I itself, where no coordinate face is composed; the
         * repair moved the pair rows, whose multipliers the reduced point zeroed */
        if (c->zero < 0) CHECK(least_eigenvalue(f, c->n) >= -M_TOL);
        for (int32_t e = 0; e < c->tree + c->extra; ++e)
        {
            const double y = f->out.y[l.pair[e]];
            CHECK(y != 0.0 && fabs(y) < 1e6);
        }
    }
    return 0;
}

typedef enum
{
    STEP_MERGE,
    STEP_KERNEL,
    STEP_ZERO /* restrict_cone EXPOSED by the row X_zz <= 0 */
} Step;

static int32_t cone_of(const Fixture *f, int32_t j)
{
    return sp_cone_of_col(&f->ws->cones, j);
}

/* The merge's rows: per pair, the tree's and then its terms', the rows of X_ij and
 * of the parent's and the child's diagonals. */
static void merge_rows(const MergeCase *c, const Layout *l, int32_t *rows)
{
    for (int32_t e = 0; e < c->tree + c->extra; ++e)
    {
        rows[3 * e] = l->pair[e];
        rows[3 * e + 1] = l->diag[c->pair[e][0]];
        rows[3 * e + 2] = l->diag[c->pair[e][1]];
    }
}

static SpStatus apply_step(Fixture *f, const MergeCase *c, SpruceRecovery kind,
                           Step step)
{
    const Layout l = layout(c, kind);
    if (step == STEP_ZERO)
    {
        const int32_t k = cone_of(f, diagonal(c->zero));
        const SpConeProof proof = {SP_RESTRICT_EXPOSED, l.zero, SP_UPPER, 0, NULL};
        return k < 0 ? SP_REJECTED : sp_restrict_cone(f->ws, k, &proof);
    }
    if (step == STEP_KERNEL)
    {
        const int32_t pivot = diagonal(c->pivot);
        return sp_restrict_kernel(f->ws, cone_of(f, pivot), l.kernel, SP_UPPER,
                                  pivot, INT32_MAX);
    }
    int32_t rows[3 * PAIRS];
    merge_rows(c, &l, rows);
    return sp_merge_indices(f->ws, cone_of(f, diagonal(c->pair[0][0])), c->tree,
                            c->extra, rows, false);
}

static int compose(const MergeCase *c, SpruceRecovery kind, const Step *steps,
                   int32_t count, bool normals)
{
    Fixture f;
    Point planted;
    merge_model(&f.t, c, kind, &planted);
    CHECK(fixture_open(&f) == 0);
    for (int32_t s = 0; s < count; ++s)
    {
        CHECK(apply_step(&f, c, kind, steps[s]) == SP_OK);
        CHECK(sp_ws_check(f.ws));
    }
    CHECK(merge_trip(&f, c, kind, &planted, normals) == 0);
    fixture_close(&f);
    return 0;
}

static const SpruceRecovery kinds[] = {SPRUCE_PRIMAL, SPRUCE_PRIMAL_DUAL,
                                       SPRUCE_FARKAS, SPRUCE_RAY};

/* Each case: the merge, and with a kernel or coordinate face either way round. */
static int test_cases(void)
{
    for (int32_t q = 0; q < N_CASES; ++q)
    {
        const MergeCase *c = &cases[q];
        Step orders[2][2] = {{STEP_MERGE, STEP_MERGE}, {STEP_MERGE, STEP_MERGE}};
        int32_t n_orders = 1, length = 1;
        if (c->pivot >= 0 || c->zero >= 0)
        {
            const Step other = c->pivot >= 0 ? STEP_KERNEL : STEP_ZERO;
            orders[0][1] = other;
            orders[1][0] = other;
            n_orders = length = 2;
        }
        for (int32_t k = 0; k < 4; ++k)
            for (int32_t o = 0; o < n_orders; ++o)
                for (int normals = 0; normals < (c->zero >= 0 ? 2 : 1); ++normals)
                    if (compose(c, kinds[k], orders[o], length, normals != 0) != 0)
                    {
                        fprintf(stderr, "  case %s, kind %d, order %d, normals %d\n",
                                c->name, (int) kinds[k], (int) o, normals);
                        return 1;
                    }
    }
    return 0;
}

/* What a merge leaves: the children's rows and columns gone, the order less, every
 * row kept, the children's rows now multiples of the root's; one record. */
static int test_forward(void)
{
    const MergeCase *c = &cases[3]; /* group of three: 2 and 3 into 1 */
    Fixture f;
    Point planted;
    merge_model(&f.t, c, SPRUCE_PRIMAL_DUAL, &planted);
    CHECK(fixture_open(&f) == 0);
    const Layout l = layout(c, SPRUCE_PRIMAL_DUAL);
    const int32_t rows = f.ws->m;
    CHECK(apply_step(&f, c, SPRUCE_PRIMAL_DUAL, STEP_MERGE) == SP_OK);
    CHECK(sp_ws_check(f.ws));
    CHECK(f.ws->cones.cone[0].live && f.ws->cones.cone[0].order == 2);
    for (int32_t i = 0; i < 4; ++i)
    {
        CHECK(!sp_ws_col_live(f.ws, slot_of(2, i)));
        CHECK(!sp_ws_col_live(f.ws, slot_of(3, i)));
    }
    CHECK(f.ws->m == rows);
    for (int32_t i = 1; i <= 3; ++i)
    {
        CHECK(sp_ws_row_len(f.ws, l.diag[i]) == 1);
        CHECK(sp_matrix_cols(&f.ws->A, l.diag[i])[0] == diagonal(1));
    }
    /* the pair off the tree, (2, 3): slot (2, 3) = sqrt2 r_2 r_3 slot (1, 1) */
    CHECK(sp_ws_row_len(f.ws, l.pair[2]) == 1);
    CHECK(sp_matrix_cols(&f.ws->A, l.pair[2])[0] == diagonal(1));
    CHECK(fabs(sp_matrix_vals(&f.ws->A, l.pair[2])[0] + 4.0) <= 1e-15);
    CHECK(f.tape.count == 1);
    const SpRecord record = sp_tape_record(&f.tape, 0);
    CHECK(record.kind == SP_REC_RESTRICT_KERNEL);
    CHECK(sp_record_capabilities(&record) ==
          (SP_CAN_PRIMAL | SP_CAN_RAY | SP_CAN_REPAIR));
    fixture_close(&f);
    return 0;
}

/* ---- Refusals ----------------------------------------------------------- */

/* The case's model, then `alter`; the merge of `rows` (count pairs) must reject with
 * nothing changed. */
static int refused(const MergeCase *c, int32_t count, const int32_t *rows,
                   void (*alter)(Fixture *f, const Layout *l))
{
    Fixture f;
    Point planted;
    merge_model(&f.t, c, SPRUCE_PRIMAL_DUAL, &planted);
    CHECK(fixture_open(&f) == 0);
    const Layout l = layout(c, SPRUCE_PRIMAL_DUAL);
    if (alter) alter(&f, &l);
    const int64_t nnz = f.ws->A.nnz, records = f.tape.count;
    CHECK(sp_merge_indices(f.ws, 0, count, 0, rows, false) == SP_REJECTED);
    CHECK(f.ws->A.nnz == nnz && f.tape.count == records);
    CHECK(f.ws->cones.cone[0].order == c->n);
    fixture_close(&f);
    return 0;
}

/* The first pair's row off by a relative 1e-12, past the rounding of sqrt 2: c^2 <
 * ab, a positive definite minor; and c^2 > ab, a negative one. */
static void minor_below(Fixture *f, const Layout *l)
{
    const double v = f->ws->row_lo[l->pair[0]] * (1.0 - 1e-12);
    sp_ws_set_sides(f->ws, l->pair[0], v, v);
}

static void minor_above(Fixture *f, const Layout *l)
{
    const double v = f->ws->row_lo[l->pair[0]] * (1.0 + 1e-12);
    sp_ws_set_sides(f->ws, l->pair[0], v, v);
}

/* The parent's diagonal fixed at 0: the coordinate faces' */
static void diagonal_zero(Fixture *f, const Layout *l)
{
    sp_ws_set_sides(f->ws, l->diag[0], 0.0, 0.0);
}

/* An inequality in place of the child's equality */
static void child_inequality(Fixture *f, const Layout *l)
{
    sp_ws_set_sides(f->ws, l->diag[1], -INFINITY, f->ws->row_hi[l->diag[1]]);
}

/* Diagonals far apart with their product kept (X_01 = 1.25 of the case): ab = c^2
 * holds, but b / a overflows */
static void ratio_overflows(Fixture *f, const Layout *l)
{
    sp_ws_set_sides(f->ws, l->diag[0], 1.5625e-160, 1.5625e-160);
    sp_ws_set_sides(f->ws, l->diag[1], 1e160, 1e160);
}

static int test_refusals(void)
{
    const MergeCase *c = &cases[0]; /* 1 into 0, order 3 */
    const Layout l = layout(c, SPRUCE_PRIMAL_DUAL);
    const int32_t good[3] = {l.pair[0], l.diag[0], l.diag[1]};
    CHECK(refused(c, 1, good, minor_below) == 0);
    CHECK(refused(c, 1, good, minor_above) == 0);
    CHECK(refused(c, 1, good, diagonal_zero) == 0);
    CHECK(refused(c, 1, good, child_inequality) == 0);
    CHECK(refused(c, 1, good, ratio_overflows) == 0);
    /* a diagonal twice, a pair row as a diagonal, no pair, a row out of range */
    const int32_t twice_diagonal[3] = {l.pair[0], l.diag[1], l.diag[1]};
    CHECK(refused(c, 1, twice_diagonal, NULL) == 0);
    const int32_t pair_as_diagonal[3] = {l.pair[0], l.pair[0], l.diag[1]};
    CHECK(refused(c, 1, pair_as_diagonal, NULL) == 0);
    CHECK(refused(c, 0, good, NULL) == 0);
    const int32_t outside[3] = {l.pair[0], l.diag[0], 99};
    CHECK(refused(c, 1, outside, NULL) == 0);
    /* no forest: a child twice (in the group of three, 3 under 1 and again under 2),
     * a root that becomes a child */
    const MergeCase *g = &cases[3];
    const Layout lg = layout(g, SPRUCE_PRIMAL_DUAL);
    const int32_t twice[6] = {lg.pair[1], lg.diag[1], lg.diag[3],
                              lg.pair[2], lg.diag[2], lg.diag[3]};
    CHECK(refused(g, 2, twice, NULL) == 0);
    const int32_t root_later[6] = {lg.pair[2], lg.diag[2], lg.diag[3],
                                   lg.pair[0], lg.diag[1], lg.diag[2]};
    CHECK(refused(g, 2, root_later, NULL) == 0);
    /* the good list merges */
    Fixture f;
    Point planted;
    merge_model(&f.t, c, SPRUCE_PRIMAL_DUAL, &planted);
    CHECK(fixture_open(&f) == 0);
    CHECK(sp_merge_indices(f.ws, 0, 1, 0, good, false) == SP_OK);
    CHECK(sp_ws_check(f.ws));
    fixture_close(&f);
    return 0;
}

/* A row X_ij = v (svec coefficient sqrt 2 off the diagonal, 1 on it), appended: a
 * generated row, which no input holds. */
static int32_t add_fixing(Fixture *f, int32_t i, int32_t j, double v)
{
    const int32_t col = slot_of(i, j);
    const double a = i == j ? 1.0 : R2, side = i == j ? v : 2.0 * v;
    return sp_ws_add_row(f->ws, side, side, 1, &col, &a);
}

/* The merge of a case with `extra` term rows given after its tree's must reject with
 * nothing changed; `alter` may change the model and the term rows first. */
static int terms_refused(const MergeCase *c, int32_t extra, int32_t *rows,
                         void (*alter)(Fixture *f, const Layout *l, int32_t *rows),
                         bool input_rows)
{
    Fixture f;
    Point planted;
    merge_model(&f.t, c, SPRUCE_PRIMAL_DUAL, &planted);
    CHECK(fixture_open(&f) == 0);
    const Layout l = layout(c, SPRUCE_PRIMAL_DUAL);
    if (alter) alter(&f, &l, rows);
    const int64_t nnz = f.ws->A.nnz, records = f.tape.count;
    CHECK(sp_merge_indices(f.ws, 0, c->tree, extra, rows, input_rows) ==
          SP_REJECTED);
    CHECK(f.ws->A.nnz == nnz && f.tape.count == records);
    CHECK(f.ws->cones.cone[0].order == c->n);
    fixture_close(&f);
    return 0;
}

/* group of three, every pair: the term (2, 3) with its sign flipped */
static void term_sign(Fixture *f, const Layout *l, int32_t *rows)
{
    (void) rows;
    const double v = -f->ws->row_lo[l->pair[2]];
    sp_ws_set_sides(f->ws, l->pair[2], v, v);
}

/* two groups ({0, 2} and {1, 3, 4}): a singular pair (2, 3) across them, with
 * rows of its own */
static void term_across(Fixture *f, const Layout *l, int32_t *rows)
{
    (void) l;
    rows[9] = add_fixing(f, 2, 3, -2.0);
    rows[10] = add_fixing(f, 2, 2, 4.0);
    rows[11] = add_fixing(f, 3, 3, 1.0);
}

/* a = b (1 into 0): a singular pair (0, 2), X_22 = X_02 = X_00, of an index
 * outside the forest */
static void term_outside(Fixture *f, const Layout *l, int32_t *rows)
{
    const double a = f->ws->row_lo[l->diag[0]];
    rows[3] = add_fixing(f, 0, 2, a);
    rows[4] = l->diag[0];
    rows[5] = add_fixing(f, 2, 2, a);
}

/* group of three, every pair: the term's X_ij row is the link row, of many entries
 */
static void term_wide(Fixture *f, const Layout *l, int32_t *rows)
{
    (void) f;
    rows[6] = l->last;
}

/* the first pair's row written over with its own value moved and back: no longer
 * the input's */
static void rewritten(Fixture *f, const Layout *l, int32_t *rows)
{
    (void) rows;
    const double v = f->ws->row_lo[l->pair[0]];
    sp_ws_set_sides(f->ws, l->pair[0], 2.0 * v, 2.0 * v);
    sp_ws_set_sides(f->ws, l->pair[0], v, v);
}

static int test_term_refusals(void)
{
    const MergeCase *g = &cases[8]; /* group of three, every pair */
    const Layout lg = layout(g, SPRUCE_PRIMAL_DUAL);
    int32_t rows[3 * PAIRS];
    merge_rows(g, &lg, rows);
    CHECK(terms_refused(g, 1, rows, term_sign, false) == 0);
    merge_rows(g, &lg, rows);
    CHECK(terms_refused(g, 1, rows, term_wide, false) == 0);
    CHECK(terms_refused(g, -1, rows, NULL, false) == 0);
    const MergeCase *two = &cases[4];
    const Layout lt = layout(two, SPRUCE_PRIMAL_DUAL);
    merge_rows(two, &lt, rows);
    CHECK(terms_refused(two, 1, rows, term_across, false) == 0);
    const MergeCase *ab = &cases[0];
    const Layout la = layout(ab, SPRUCE_PRIMAL_DUAL);
    merge_rows(ab, &la, rows);
    CHECK(terms_refused(ab, 1, rows, term_outside, false) == 0);
    /* rows of the input alone: a row written over refuses; untouched, the merge and
     * its term go, and without the requirement the written row goes too */
    merge_rows(g, &lg, rows);
    CHECK(terms_refused(g, 1, rows, rewritten, true) == 0);
    for (int pass = 0; pass < 2; ++pass)
    {
        Fixture f;
        Point planted;
        merge_model(&f.t, g, SPRUCE_PRIMAL_DUAL, &planted);
        CHECK(fixture_open(&f) == 0);
        if (pass == 1) rewritten(&f, &lg, rows);
        CHECK(sp_ws_input_row(f.ws, lg.pair[0]) == (pass == 0));
        CHECK(sp_merge_indices(f.ws, 0, g->tree, 1, rows, pass == 0) == SP_OK);
        CHECK(sp_ws_check(f.ws));
        const SpRecord record = sp_tape_record(&f.tape, 0);
        CHECK(record.idx[5] == 3); /* terms: the tree's two and (2, 3) */
        fixture_close(&f);
    }
    return 0;
}

/* A leaving column in Q, in G or in R refuses; with root and child the other way
 * round, which keeps that column, the merge goes. */
static int test_quadratic_and_affine(void)
{
    const MergeCase *c = &cases[0]; /* 1 into 0; flipped: 0 into 1 */
    const MergeCase flipped = {"flipped", 3,   {1, 1, 2}, {1, 1, 1}, 1,  1,
                               {{1, 0}},  {1}, -1,        {0},       -1, 2};
    for (int which = 0; which < 3; ++which)
        for (int flip = 0; flip < 2; ++flip)
        {
            const MergeCase *m = flip ? &flipped : c;
            Fixture f;
            Point planted;
            merge_model(&f.t, m, SPRUCE_PRIMAL_DUAL, &planted);
            const int32_t n = f.t.p.n, leaving = slot_of(1, 2);
            const int64_t r_start[2] = {0, 1};
            const int32_t r_col[1] = {leaving};
            const double r_val[1] = {1.0}, weight[1] = {2.0};
            if (which == 0)
            {
                double Qd[C_MAX * C_MAX] = {0};
                Qd[leaving * n + leaving] = 1.0;
                conic_quadratic(&f.t, Qd);
            }
            else if (which == 2)
            {
                f.t.p.R = (SpruceSparse) {1, n, 1, r_start, r_col, r_val};
                f.t.p.D = weight;
            }
            else
            {
                double G[C_MAX] = {0}, h[1] = {1.0};
                G[leaving] = 1.0;
                const SpruceCone orthant[1] = {
                    conic_cone(SPRUCE_NONNEGATIVE, 1, 0, 0.0)};
                conic_affine(&f.t, 1, G, h, 1, orthant);
            }
            CHECK(fixture_open(&f) == 0);
            const Layout l = layout(m, SPRUCE_PRIMAL_DUAL);
            int32_t rows[3];
            merge_rows(m, &l, rows);
            const int64_t records = f.tape.count;
            const SpStatus status = sp_merge_indices(f.ws, 0, 1, 0, rows, false);
            CHECK(status == (flip ? SP_OK : SP_REJECTED));
            CHECK(flip ||
                  (f.tape.count == records && f.ws->cones.cone[0].order == 3));
            CHECK(sp_ws_check(f.ws));
            fixture_close(&f);
        }
    return 0;
}

/* An affine PSD cone is no direct cone: refused. */
static int test_affine_cone(void)
{
    /* x free, G x + h in PSD(2), and a row x = 1 */
    Conic t;
    const double A[1] = {1.0}, rl[1] = {1.0}, ru[1] = {1.0};
    conic_init(&t, 1, 1, A, rl, ru);
    const double G[3] = {1.0, R2, 1.0}, h[3] = {0.0, 0.0, 0.0};
    const SpruceCone psd[1] = {conic_cone(SPRUCE_PSD, 3, 2, 0.0)};
    conic_affine(&t, 3, G, h, 1, psd);
    Fixture f;
    f.t = t;
    f.t.p.A.row_start = f.t.a_start, f.t.p.A.col = f.t.a_col,
    f.t.p.A.val = f.t.a_val;
    f.t.p.row_lower = f.t.row_lo, f.t.p.row_upper = f.t.row_hi;
    f.t.p.col_lower = f.t.col_lo, f.t.p.col_upper = f.t.col_hi, f.t.p.c = f.t.c;
    f.t.p.G.row_start = f.t.g_start, f.t.p.G.col = f.t.g_col,
    f.t.p.G.val = f.t.g_val;
    f.t.p.h = f.t.h, f.t.p.affine = f.t.affine;
    CHECK(fixture_open(&f) == 0);
    const int32_t rows[3] = {0, 0, 0};
    CHECK(sp_merge_indices(f.ws, 0, 1, 0, rows, false) == SP_REJECTED);
    fixture_close(&f);
    return 0;
}

/* ---- Geometry ----------------------------------------------------------- */

/* The minor test: exact up to the sqrt 2 of a row 2 v X_ij = rhs and the test's
 * own roundings, and no looser. */
static int test_minor(void)
{
    CHECK(sp_geometry_singular_minor(1.0, 1.0, 2.0 / R2));
    CHECK(sp_geometry_singular_minor(1.0, 4.0, -4.0 / R2));
    CHECK(sp_geometry_singular_minor(0.25, 9.0, 2.0 * 1.5 / R2));
    CHECK(sp_geometry_singular_minor(1.0, 1.0, R2));
    double s = R2;
    for (int k = 0; k < 4; ++k) s = nextafter(s, 2.0);
    CHECK(sp_geometry_singular_minor(1.0, 1.0, s));
    CHECK(!sp_geometry_singular_minor(1.0, 1.0, R2 * (1.0 + 1e-14)));
    CHECK(!sp_geometry_singular_minor(1.0, 1.0, R2 * (1.0 - 1e-14)));
    CHECK(!sp_geometry_singular_minor(1.0, 1.0, R2 * (1.0 + 1e-9)));
    CHECK(!sp_geometry_singular_minor(0.0, 1.0, 0.0));
    CHECK(!sp_geometry_singular_minor(-1.0, -1.0, R2));
    CHECK(!sp_geometry_singular_minor(1e-200, 1e-200, 1e-200 * R2));
    CHECK(!sp_geometry_singular_minor(1.0, 1.0, INFINITY));
    return 0;
}

/* The ratio of a pair and the test of a pair off the tree against the tree's
 * ratios: sign, magnitude within the path's allowance, finite weights. */
static int test_consistent(void)
{
    CHECK(sp_geometry_merge_ratio(1.0, 4.0, -R2) == -2.0);
    CHECK(sp_geometry_merge_ratio(4.0, 1.0, R2) == 0.5);
    /* r_i = -1, r_j = 2 under one root: X_jj / X_ii = 4, X_ij < 0 */
    CHECK(sp_geometry_merge_consistent(-1.0, 2.0, 1.0, 4.0, -2.0 * R2, 2));
    CHECK(!sp_geometry_merge_consistent(-1.0, 2.0, 1.0, 4.0, 2.0 * R2, 2));
    CHECK(!sp_geometry_merge_consistent(-1.0, 2.0, 1.0, 4.0 * (1.0 + 1e-12),
                                        -2.0 * R2, 2));
    CHECK(!sp_geometry_merge_consistent(-1.0, 2.0, 1.0, 4.0, -2.0 * R2, 0));
    /* within kernel_sqrt2_ulps ulps per pair of the path, and not beyond */
    double r = 2.0;
    for (int k = 0; k < 7; ++k) r = nextafter(r, 3.0);
    CHECK(sp_geometry_merge_consistent(1.0, r, 1.0, 4.0, 2.0 * R2, 2));
    CHECK(!sp_geometry_merge_consistent(1.0, r, 1.0, 4.0, 2.0 * R2, 1));
    CHECK(!sp_geometry_merge_consistent(1.0, INFINITY, 1.0, 4.0, R2, 2));
    CHECK(!sp_geometry_merge_consistent(0.0, 1.0, 1.0, 4.0, R2, 2));
    CHECK(!sp_geometry_merge_consistent(1e200, 1e200, 1.0, 1.0, R2, 2));
    return 0;
}

/* The repair of two leaving indices against its definition: P = {1, 3}, X_1 = 2
 * X_0 and X_3 = -X_2; S + λL + eps I has its least eigenvalue 0 within rounding. */
static int test_repair(void)
{
    const int32_t n = 4;
    const SpConeShape shape = {SPRUCE_PSD, 10, n, 0.0};
    const double k1[4] = {-2, 1, 0, 0}, k3[4] = {0, 0, 1, 1};
    double M[16] = {2,    0.3, -0.2, 0.1, 0.3, 1, 0.1, 0,
                    -0.2, 0.1, 1.5,  0.2, 0.1, 0, 0.2, 0.8};
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j < n; ++j)
            M[i * n + j] -= 0.9 * k1[i] * k1[j] + 0.7 * k3[i] * k3[j] +
                            0.3 * (k1[i] * k3[j] + k3[i] * k1[j]);
    double S[10];
    to_svec(n, M, S);
    const int32_t rows[4] = {0, 1, 2, 3};
    const int32_t leaving[2] = {1, 3}, start[3] = {0, 1, 2}, kept[2] = {0, 2};
    const double t[2] = {2, -1};
    /* u_e = r_j e_i - r_i e_j: (2, -1) on (0, 1), (-1, -1) on (2, 3) */
    const int32_t term_start[3] = {0, 2, 4}, term_index[4] = {0, 1, 2, 3};
    const double term_u[4] = {2, -1, -1, -1}, w[2] = {0.2, 0.5};
    const SpKernelFace face = {n, 2,          leaving,    start,  kept, t,
                               2, term_start, term_index, term_u, w};
    int32_t ints[64];
    double doubles[64], lambda = 0.0;
    const SpGeometryWork work = {ints, doubles};
    const SpGeometrySize size = sp_geometry_kernel_repair_work(&face, n);
    CHECK(size.ints <= 64 && size.doubles <= 64);
    const double eps = 1e-6;
    CHECK(sp_geometry_kernel_repair(&shape, &face, n, rows, S, eps, &lambda, NULL,
                                    work));
    CHECK(lambda > 0.0);
    double L[16] = {0}, a[16], ev[4];
    for (int32_t e = 0; e < 2; ++e)
        for (int32_t x = term_start[e]; x < term_start[e + 1]; ++x)
            for (int32_t y = term_start[e]; y < term_start[e + 1]; ++y)
                L[term_index[x] * n + term_index[y]] += w[e] * term_u[x] * term_u[y];
    for (int32_t q = 0; q < 16; ++q) a[q] = M[q] + lambda * L[q];
    sp_verify_eigenvalues(n, a, ev);
    double least = ev[0];
    for (int32_t i = 1; i < n; ++i) least = fmin(least, ev[i]);
    CHECK(fabs(least + eps) <= 1e-12);
    /* a smaller λ leaves it below */
    for (int32_t q = 0; q < 16; ++q) a[q] = M[q] + 0.999 * lambda * L[q];
    sp_verify_eigenvalues(n, a, ev);
    least = ev[0];
    for (int32_t i = 1; i < n; ++i) least = fmin(least, ev[i]);
    CHECK(least < -eps);
    /* a V'SV that is not positive definite past eps fails */
    for (int32_t i = 0; i < n; ++i) M[i * n + i] -= 5.0;
    to_svec(n, M, S);
    CHECK(!sp_geometry_kernel_repair(&shape, &face, n, rows, S, eps, &lambda, NULL,
                                     work));
    return 0;
}

/* The coupling: X_1 = X_0 on an order 3, S as parallel rows leave it (every
 * multiplier on the root's row), coupled to the kernel direction outside the range
 * of V'SV. λ alone grows like 1 / eps; with eta C_0, C_0 = u e_0' + e_0 u', a small
 * λ meets S + eta C_0 + λL >= -eps I. */
static int test_coupling(void)
{
    const int32_t n = 3;
    const SpConeShape shape = {SPRUCE_PSD, 6, n, 0.0};
    const double M[9] = {-5, 2.75, 0.5, 2.75, 0, 0, 0.5, 0, 0.5};
    double S[6];
    to_svec(n, M, S);
    const int32_t rows[3] = {0, 1, 2}, leaving[1] = {1}, start[2] = {0, 1};
    const int32_t kept[1] = {0}, term_start[2] = {0, 2}, term_index[2] = {0, 1};
    const int32_t couple[1] = {0};
    const double t[1] = {1}, u[2] = {1, -1}, w[1] = {0.5};
    SpKernelFace face = {n, 1,          leaving,    start, kept, t,
                         1, term_start, term_index, u,     w,    NULL};
    int32_t ints[64];
    double doubles[64], lambda = 0.0, eta[1] = {0.0};
    const SpGeometryWork work = {ints, doubles};
    double scalar[2];
    const double tolerances[2] = {1e-4, 1e-8};
    for (int32_t k = 0; k < 2; ++k)
    {
        CHECK(sp_geometry_kernel_repair(&shape, &face, n, rows, S, tolerances[k],
                                        &scalar[k], NULL, work));
        CHECK(scalar[k] * tolerances[k] > 1.0);
    }
    CHECK(scalar[1] > 1e3 * scalar[0]);
    face.couple = couple;
    const SpGeometrySize size = sp_geometry_kernel_repair_work(&face, n);
    CHECK(size.ints <= 64 && size.doubles <= 64);
    const double eps = 1e-8;
    CHECK(sp_geometry_kernel_repair(&shape, &face, n, rows, S, eps, &lambda, eta,
                                    work));
    CHECK(lambda < 10.0 && eta[0] != 0.0);
    double a[9], ev[3];
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j < n; ++j)
            a[i * n + j] =
                M[i * n + j] +
                lambda * w[0] * (i < 2 ? u[i] : 0.0) * (j < 2 ? u[j] : 0.0) +
                eta[0] * ((i < 2 ? u[i] : 0.0) * (j == 0) +
                          (i == 0) * (j < 2 ? u[j] : 0.0));
    sp_verify_eigenvalues(n, a, ev);
    CHECK(fmin(ev[0], fmin(ev[1], ev[2])) >= -eps * (1.0 + 1e-6));
    return 0;
}

/* ---- The rule, through the presolver ------------------------------------ */

/* Order 6, X_ii = 1, a cost on every slot; pairs X_ij = sign (2 X_ij = 2 sign):
 * {0, 1, 2} with every pair and {3, 4} with sign -1 (index 5 alone), unless
 * `variant` says: 1 drops the pair (0, 2) (a chain), 2 makes X_02 = -1
 * (inconsistent signs), 3 puts X_34 off by 1e-9 below, 4 by 1e-9 above, 5 adds
 * X_11^2 to the objective (index 1 may not leave), 6 makes {3, 4, 5} a group with
 * every pair too (X_35 = -1, X_45 = 1). */
typedef struct
{
    int64_t start[16];
    int32_t col[16];
    double val[16], lo[15], hi[15], cl[21], cu[21], c[21];
    int64_t q_start[22];
    int32_t q_col[1], index[21];
    double q_val[1];
    SpruceCone cone;
    SpruceProblem p;
} Cancer;

static void cancer(Cancer *g, int variant)
{
    memset(g, 0, sizeof(*g));
    const int32_t pairs[6][2] = {{1, 0}, {2, 0}, {2, 1}, {4, 3}, {5, 3}, {5, 4}};
    int64_t e = 0;
    int32_t r = 0;
    for (int32_t i = 0; i < 6; ++i, ++r)
    {
        g->start[r] = e;
        g->col[e] = slot_of(i, i);
        g->val[e++] = 1.0;
        g->lo[r] = g->hi[r] = 1.0;
    }
    for (int32_t q = 0; q < (variant == 6 ? 6 : 4); ++q)
    {
        if (variant == 1 && q == 1) continue;
        double side = q == 3 || q == 4 ? -2.0 : 2.0;
        if (variant == 2 && q == 1) side = -2.0;
        if (variant == 3 && q == 3) side *= 1.0 - 1e-9;
        if (variant == 4 && q == 3) side *= 1.0 + 1e-9;
        g->start[r] = e;
        g->col[e] = slot_of(pairs[q][0], pairs[q][1]);
        g->val[e++] = R2;
        g->lo[r] = g->hi[r] = side;
        ++r;
    }
    g->start[r] = e;
    for (int32_t s = 0; s < 21; ++s)
    {
        int32_t i, j;
        sp_geometry_psd_pair(s, &i, &j);
        g->cl[s] = -INFINITY, g->cu[s] = INFINITY;
        g->c[s] = (i == j ? -1.0 : R2) * (0.1 * (i + 1) + 0.05 * (j + 2) * (i - j));
        g->index[s] = s;
    }
    g->cone = (SpruceCone) {SPRUCE_PSD, 21, 6, 0.0, g->index};
    g->p.n = 21;
    g->p.A = (SpruceSparse) {r, 21, e, g->start, g->col, g->val};
    g->p.row_lower = g->lo;
    g->p.row_upper = g->hi;
    g->p.col_lower = g->cl;
    g->p.col_upper = g->cu;
    g->p.c = g->c;
    g->p.n_cones = 1;
    g->p.cones = &g->cone;
    if (variant == 5)
    {
        for (int32_t s = 0; s <= 21; ++s) g->q_start[s] = s > diagonal(1) ? 1 : 0;
        g->q_col[0] = diagonal(1);
        g->q_val[0] = 1.0;
        g->p.Q = (SpruceSparse) {21, 21, 1, g->q_start, g->q_col, g->q_val};
    }
}

static int presolve_cancer(SprucePreset preset, int variant, double rule,
                           double proper, SpruceStatus *status, int32_t *order,
                           int32_t *rows, double *steps)
{
    Cancer g;
    cancer(&g, variant);
    SpruceOptions *o = spruce_options_create(preset);
    CHECK(o != NULL);
    if (rule >= 0.0)
        CHECK(spruce_options_set(o, "rule_psd_merges", rule) == SPRUCE_OK);
    if (proper >= 0.0)
        CHECK(spruce_options_set(o, "proper_faces", proper) == SPRUCE_OK);
    SprucePresolver *p = NULL;
    CHECK(spruce_create(&g.p, o, &p) == SPRUCE_OK);
    spruce_options_free(o);
    *status = spruce_presolve(p);
    *order = -1, *rows = -1, *steps = -1.0;
    if (*status == SPRUCE_OK)
    {
        const SpruceProblem *r = spruce_reduced(p);
        CHECK(r != NULL);
        *rows = r->A.rows;
        *order = 0;
        for (int32_t k = 0; k < r->n_cones; ++k)
            if (r->cones[k].type == SPRUCE_PSD && r->cones[k].order > *order)
                *order = r->cones[k].order;
        CHECK(spruce_stat(p, "psd_merges.steps", steps) == SPRUCE_OK);
        double faces = -1.0;
        CHECK(spruce_stat(p, "faces", &faces) == SPRUCE_OK && faces == 0.0);
    }
    spruce_free(p);
    return 0;
}

static int test_rule(void)
{
    const struct
    {
        SprucePreset preset;
        int variant;
        double rule, proper;
        SpruceStatus status;
        int32_t order, rows;
        double steps;
    } runs[] = {
        /* both presets: {0, 1, 2} and {3, 4} merge, 3 diagonal rows left */
        {SPRUCE_PRESET_IPM, 0, -1.0, -1.0, SPRUCE_OK, 3, 3, 1.0},
        {SPRUCE_PRESET_FIRST_ORDER, 0, -1.0, -1.0, SPRUCE_OK, 3, 3, 1.0},
        /* the switch, and proper_faces 0 */
        {SPRUCE_PRESET_IPM, 0, 0.0, -1.0, SPRUCE_OK, 6, 10, 0.0},
        {SPRUCE_PRESET_FIRST_ORDER, 0, 0.0, -1.0, SPRUCE_OK, 6, 10, 0.0},
        {SPRUCE_PRESET_IPM, 0, -1.0, 0.0, SPRUCE_OK, 6, 10, 0.0},
        /* a chain 0 - 1 - 2 without X_02 */
        {SPRUCE_PRESET_IPM, 1, -1.0, -1.0, SPRUCE_OK, 3, 3, 1.0},
        /* X_01 = X_12 = 1, X_02 = -1: parallel rows of the root's, opposite sides */
        {SPRUCE_PRESET_IPM, 2, -1.0, -1.0, SPRUCE_INFEASIBLE, -1, -1, -1.0},
        /* X_34 off by 1e-9 either way: {3, 4} stays */
        {SPRUCE_PRESET_IPM, 3, -1.0, -1.0, SPRUCE_OK, 4, 5, 1.0},
        {SPRUCE_PRESET_IPM, 4, -1.0, -1.0, SPRUCE_OK, 4, 5, 1.0},
        /* X_11 in Q: 1 is the root, 0 and 2 merge into it */
        {SPRUCE_PRESET_IPM, 5, -1.0, -1.0, SPRUCE_OK, 3, 3, 1.0},
    };
    for (size_t q = 0; q < sizeof(runs) / sizeof(runs[0]); ++q)
    {
        SpruceStatus status;
        int32_t order, rows;
        double steps;
        CHECK(presolve_cancer(runs[q].preset, runs[q].variant, runs[q].rule,
                              runs[q].proper, &status, &order, &rows, &steps) == 0);
        if (status != runs[q].status || order != runs[q].order ||
            rows != runs[q].rows || steps != runs[q].steps)
        {
            fprintf(stderr, "  run %d: status %d order %d rows %d steps %g\n",
                    (int) q, (int) status, (int) order, (int) rows, steps);
            return 1;
        }
    }
    return 0;
}

extern const SpRule sp_rule_psd_merges;

/* The rule's one plan on the model above (every row a candidate), applied: its
 * tree's pairs, its terms off the trees, and the terms of its record. */
static int plan_of(int variant, SprucePreset preset, double cap, int32_t *tree,
                   int32_t *extra, int32_t *terms)
{
    Cancer g;
    cancer(&g, variant);
    SpModel model;
    SpTape tape;
    SpWorkspace *ws = NULL;
    const SpNumerics nm = sp_numerics_default();
    memset(&tape, 0, sizeof(tape));
    CHECK(sp_model_copy(&model, &g.p) == SP_OK);
    CHECK(sp_ws_create(&ws, &model, &nm, &tape) == SP_OK);
    SpOptions options;
    sp_options_preset(&options, preset);
    if (cap >= 0.0) options.psd_merge_terms = cap;
    int32_t rows[16];
    int64_t n_rows = 0;
    for (int32_t i = 0; i < ws->m; ++i) rows[n_rows++] = i;
    SpPlans plans = {0};
    const SpContext ctx = {ws, &options, rows, NULL, n_rows, 0, &plans};
    sp_rule_psd_merges.find(&ctx);
    CHECK(!plans.failed && plans.n_plans == 1 && plans.n_steps == 1);
    *tree = plans.steps[0].c;
    *extra = plans.steps[0].b;
    CHECK(sp_step_apply(ws, &plans, 0) == SP_OK);
    CHECK(sp_ws_check(ws) && tape.count == 1);
    *terms = sp_tape_record(&tape, 0).idx[5];
    sp_plans_free(&plans);
    sp_ws_destroy(ws);
    sp_tape_free(&tape);
    sp_model_free(&model);
    return 0;
}

/* The terms off the trees: the consistent pair of a group, none of an inconsistent
 * cycle, and the cap: whole groups while they fit, the trees' pairs always. */
static int test_plans(void)
{
    const struct
    {
        int variant;
        SprucePreset preset;
        double cap;
        int32_t tree, extra;
    } runs[] = {
        {0, SPRUCE_PRESET_IPM, -1.0, 3, 1},
        {0, SPRUCE_PRESET_FIRST_ORDER, -1.0, 3, 1},
        {0, SPRUCE_PRESET_IPM, 0.0, 3, 0},
        {2, SPRUCE_PRESET_IPM, -1.0, 3, 0},
        {6, SPRUCE_PRESET_IPM, -1.0, 4, 2},
        {6, SPRUCE_PRESET_IPM, 1.0, 4, 1},
        {6, SPRUCE_PRESET_IPM, 1.5, 4, 1},
        {6, SPRUCE_PRESET_IPM, 2.0, 4, 2},
        {6, SPRUCE_PRESET_FIRST_ORDER, 0.0, 4, 0},
    };
    for (size_t q = 0; q < sizeof(runs) / sizeof(runs[0]); ++q)
    {
        int32_t tree = -1, extra = -1, terms = -1;
        CHECK(plan_of(runs[q].variant, runs[q].preset, runs[q].cap, &tree, &extra,
                      &terms) == 0);
        if (tree != runs[q].tree || extra != runs[q].extra || terms != tree + extra)
        {
            fprintf(stderr, "  run %d: tree %d extra %d terms %d\n", (int) q,
                    (int) tree, (int) extra, (int) terms);
            return 1;
        }
    }
    return 0;
}

/* Order 3, X_ii = 1, X_01 = 1 and X_02 + X_12 = 2, a cost on every slot: after 1
 * merges into 0 the second row reads 2 X_02 = 2, and (0, 2) merges in turn: a chain
 * of two merges, the second on a row the first wrote. With input rows alone (the
 * first-order preset) it stops after the first. */
typedef struct
{
    int64_t start[6];
    int32_t col[6], index[6];
    double val[6], lo[5], hi[5], cl[6], cu[6], c[6];
    SpruceCone cone;
    SpruceProblem p;
} Chain;

static void chain(Chain *g)
{
    memset(g, 0, sizeof(*g));
    int64_t e = 0;
    for (int32_t i = 0; i < 3; ++i)
    {
        g->start[i] = e;
        g->col[e] = slot_of(i, i);
        g->val[e++] = 1.0;
        g->lo[i] = g->hi[i] = 1.0;
    }
    g->start[3] = e;
    g->col[e] = slot_of(0, 1);
    g->val[e++] = R2;
    g->lo[3] = g->hi[3] = 2.0;
    g->start[4] = e;
    g->col[e] = slot_of(0, 2);
    g->val[e++] = R2;
    g->col[e] = slot_of(1, 2);
    g->val[e++] = R2;
    g->lo[4] = g->hi[4] = 4.0;
    g->start[5] = e;
    for (int32_t s = 0; s < 6; ++s)
    {
        int32_t i, j;
        sp_geometry_psd_pair(s, &i, &j);
        g->cl[s] = -INFINITY, g->cu[s] = INFINITY;
        g->c[s] = (i == j ? 1.0 + 0.25 * i : R2 * (0.5 - 0.125 * (i + j)));
        g->index[s] = s;
    }
    g->cone = (SpruceCone) {SPRUCE_PSD, 6, 3, 0.0, g->index};
    g->p.n = 6;
    g->p.A = (SpruceSparse) {5, 6, e, g->start, g->col, g->val};
    g->p.row_lower = g->lo;
    g->p.row_upper = g->hi;
    g->p.col_lower = g->cl;
    g->p.col_upper = g->cu;
    g->p.c = g->c;
    g->p.n_cones = 1;
    g->p.cones = &g->cone;
}

/* Both presets and the option either way: the merges, the order left; for two
 * merges, the reduced point X_00 = 1 lifted (PRIMAL) and a dual point recovered
 * (PRIMAL_DUAL, y of the reduced row taking the column's cost): rows exact, X = 11',
 * S >= -tolerance. */
static int test_chain(void)
{
    const struct
    {
        SprucePreset preset;
        double input_rows;
        double steps;
        int32_t order;
    } runs[] = {
        {SPRUCE_PRESET_IPM, -1.0, 2.0, 0},
        {SPRUCE_PRESET_FIRST_ORDER, -1.0, 1.0, 2},
        {SPRUCE_PRESET_IPM, 1.0, 1.0, 2},
        {SPRUCE_PRESET_FIRST_ORDER, 0.0, 2.0, 0},
    };
    for (size_t q = 0; q < sizeof(runs) / sizeof(runs[0]); ++q)
    {
        Chain g;
        chain(&g);
        SpruceOptions *o = spruce_options_create(runs[q].preset);
        if (runs[q].input_rows >= 0.0)
            CHECK(spruce_options_set(o, "psd_merge_input_rows",
                                     runs[q].input_rows) == SPRUCE_OK);
        SprucePresolver *p = NULL;
        CHECK(spruce_create(&g.p, o, &p) == SPRUCE_OK);
        spruce_options_free(o);
        CHECK(spruce_presolve(p) == SPRUCE_OK);
        const SpruceProblem *r = spruce_reduced(p);
        double steps = -1.0;
        CHECK(spruce_stat(p, "psd_merges.steps", &steps) == SPRUCE_OK);
        int32_t order = 0;
        for (int32_t k = 0; k < r->n_cones; ++k)
            if (r->cones[k].type == SPRUCE_PSD) order = r->cones[k].order;
        if (steps != runs[q].steps || order != runs[q].order)
        {
            fprintf(stderr, "  run %d: steps %g order %d\n", (int) q, steps,
                    (int) order);
            return 1;
        }
        if (order == 0)
        {
            /* X_00 alone, x >= 0 and fixed at 1 by one row, or fixed outright */
            if (r->n != 0 || r->A.rows != 0)
                fprintf(stderr, "  reduced: %d columns, %d rows\n", (int) r->n,
                        (int) r->A.rows);
            CHECK(r->n == 0 && r->A.rows == 0);
            double x[1] = {0.0}, y[1] = {0.0}, z[1] = {0.0};
            const SprucePointView in = {x, y, z, NULL};
            double X[6], Y[5], Z[6];
            SprucePoint out = {X, Y, Z, NULL};
            for (int kind = 0; kind < 2; ++kind)
            {
                SpruceRequest request;
                memset(&request, 0, sizeof(request));
                request.kind = kind == 0 ? SPRUCE_PRIMAL : SPRUCE_PRIMAL_DUAL;
                request.tolerance = M_TOL;
                CHECK(spruce_recover(p, &request, &in, &out) == SPRUCE_OK);
                for (int32_t s = 0; s < 6; ++s)
                {
                    int32_t i, j;
                    sp_geometry_psd_pair(s, &i, &j);
                    CHECK(fabs(X[s] - (i == j ? 1.0 : R2)) <= 1e-15);
                }
                SpruceResiduals res;
                const SprucePointView view = {X, Y, Z, NULL};
                CHECK(spruce_evaluate(&g.p, request.kind, &view, &res) == SPRUCE_OK);
                CHECK(res.primal_residual <= 1e-14);
                if (kind == 0) continue;
                CHECK(res.dual_residual <= 1e-12 && res.dual_cone_residual <= M_TOL);
                double minus[6], M[9], w[3];
                for (int32_t s = 0; s < 6; ++s) minus[s] = -Z[s];
                from_svec(3, minus, M);
                sp_verify_eigenvalues(3, M, w);
                CHECK(fmin(w[0], fmin(w[1], w[2])) >= -M_TOL);
            }
        }
        spruce_free(p);
    }
    return 0;
}

/* Through the presolver and parallel rows: the reduced problem of the model above
 * (variant 0, and variant 6 with both groups' terms), a point of it lifted (PRIMAL)
 * and a dual feasible point recovered (PRIMAL_DUAL: y_k = 4 on the reduced rows),
 * in both presets, with the terms off the trees and without (psd_merge_terms 0);
 * the rows hold, the merged rows of X are multiples, and S >= -tolerance after the
 * repair. */
static int through_presolve(int variant, SprucePreset preset, double cap)
{
    Cancer g;
    cancer(&g, variant);
    SpruceOptions *o = spruce_options_create(preset);
    if (cap >= 0.0)
        CHECK(spruce_options_set(o, "psd_merge_terms", cap) == SPRUCE_OK);
    SprucePresolver *p = NULL;
    CHECK(spruce_create(&g.p, o, &p) == SPRUCE_OK);
    spruce_options_free(o);
    CHECK(spruce_presolve(p) == SPRUCE_OK);
    const SpruceProblem *r = spruce_reduced(p);
    if (variant == 6)
    {
        /* {0, 1, 2} and {3, 4, 5}: an order of two */
        CHECK(r->n == 3 && r->A.rows == 2 && r->n_cones == 1 &&
              r->cones[0].order == 2);
        spruce_free(p);
        return 0;
    }
    CHECK(r->n == 6 && r->A.rows == 3 && r->n_cones == 1 && r->cones[0].order == 3);
    /* the reduced X: 1 on the diagonal, 1/2 off it */
    double x[6], y[3], z[6];
    for (int32_t s = 0; s < 6; ++s)
    {
        int32_t i, j;
        sp_geometry_psd_pair(s, &i, &j);
        x[r->cones[0].index[s]] = i == j ? 1.0 : R2 * 0.5;
    }
    for (int32_t k = 0; k < 3; ++k) y[k] = 4.0;
    for (int32_t j = 0; j < 6; ++j)
    {
        double s = r->c[j];
        for (int32_t k = 0; k < 3; ++k)
            for (int64_t e = r->A.row_start[k]; e < r->A.row_start[k + 1]; ++e)
                if (r->A.col[e] == j) s += r->A.val[e] * y[k];
        z[j] = -s;
    }
    const SprucePointView in = {x, y, z, NULL};
    double X[21], Y[11], Z[21];
    SprucePoint out = {X, Y, Z, NULL};
    for (int kind = 0; kind < 2; ++kind)
    {
        SpruceRequest request;
        memset(&request, 0, sizeof(request));
        request.kind = kind == 0 ? SPRUCE_PRIMAL : SPRUCE_PRIMAL_DUAL;
        request.tolerance = M_TOL;
        CHECK(spruce_recover(p, &request, &in, &out) == SPRUCE_OK);
        for (int32_t k = 0; k < g.p.A.rows; ++k)
        {
            double a = 0.0;
            for (int64_t e = g.p.A.row_start[k]; e < g.p.A.row_start[k + 1]; ++e)
                a += g.p.A.val[e] * X[g.p.A.col[e]];
            CHECK(fabs(a - g.lo[k]) <= 1e-14);
        }
        /* X_1 = X_0 = X_2, X_4 = -X_3 */
        double M[36];
        from_svec(6, X, M);
        for (int32_t j = 0; j < 6; ++j)
        {
            CHECK(fabs(M[6 + j] - M[j]) <= 1e-15 && fabs(M[12 + j] - M[j]) <= 1e-15);
            CHECK(fabs(M[24 + j] + M[18 + j]) <= 1e-15);
        }
        if (kind == 0) continue;
        double minus[21], w[6];
        for (int32_t s = 0; s < 21; ++s) minus[s] = -Z[s];
        from_svec(6, minus, M);
        sp_verify_eigenvalues(6, M, w);
        double least = w[0];
        for (int32_t i = 1; i < 6; ++i) least = fmin(least, w[i]);
        CHECK(least >= -M_TOL);
        SpruceResiduals res;
        const SprucePointView view = {X, Y, Z, NULL};
        CHECK(spruce_evaluate(&g.p, SPRUCE_PRIMAL_DUAL, &view, &res) == SPRUCE_OK);
        CHECK(res.primal_residual <= 1e-14 && res.dual_residual <= 1e-12);
        CHECK(res.dual_cone_residual <= M_TOL);
    }
    spruce_free(p);
    return 0;
}

static int test_through_presolve(void)
{
    const double caps[2] = {-1.0, 0.0};
    for (int k = 0; k < 2; ++k)
    {
        CHECK(through_presolve(0, SPRUCE_PRESET_IPM, caps[k]) == 0);
        CHECK(through_presolve(0, SPRUCE_PRESET_FIRST_ORDER, caps[k]) == 0);
        CHECK(through_presolve(6, SPRUCE_PRESET_IPM, caps[k]) == 0);
    }
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(test_minor, failures);
    RUN(test_consistent, failures);
    RUN(test_repair, failures);
    RUN(test_coupling, failures);
    RUN(test_forward, failures);
    RUN(test_cases, failures);
    RUN(test_refusals, failures);
    RUN(test_term_refusals, failures);
    RUN(test_quadratic_and_affine, failures);
    RUN(test_affine_cone, failures);
    RUN(test_rule, failures);
    RUN(test_plans, failures);
    RUN(test_chain, failures);
    RUN(test_through_presolve, failures);
    return failures != 0;
}
