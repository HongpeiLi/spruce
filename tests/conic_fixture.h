/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Conic problems for the round trips of restrict_cone and split_cone (design §7,
 * §10). A problem is built from dense data with a planted point: a primal-dual
 * solution, a Farkas certificate or a ray, from which the costs follow by
 * stationarity, so that the point is exact by construction. After a primitive, the
 * planted point restricted to the reduced problem is a point of the same kind there
 * (a face keeps the multipliers of what it keeps); the test may move the multiplier
 * of a proof row, measures the reduced point, replays the tape, derives z on the
 * input and measures the recovered point, with prefos_evaluate, which shares no
 * code with recovery. */

#ifndef PF_TEST_CONIC_FIXTURE_H
#define PF_TEST_CONIC_FIXTURE_H

#include "core/maintain.h"
#include "primitives/primitives.h"
#include "recover/recover.h"
#include "support.h"
#include "test.h"

#include <stdlib.h>

#define C_MAX 24
#define C_TOL 1e-10

typedef struct
{
    int64_t a_start[C_MAX + 1], g_start[C_MAX + 1], q_start[C_MAX + 1];
    int32_t a_col[C_MAX * C_MAX], g_col[C_MAX * C_MAX], q_col[C_MAX * C_MAX];
    int32_t index[C_MAX];
    double a_val[C_MAX * C_MAX], g_val[C_MAX * C_MAX], q_val[C_MAX * C_MAX];
    double row_lo[C_MAX], row_hi[C_MAX], col_lo[C_MAX], col_hi[C_MAX], c[C_MAX];
    double h[C_MAX];
    PreFOSCone cones[8], affine[8];
    PreFOSProblem p;
    /* dense copies, for the planted point */
    double A[C_MAX * C_MAX], G[C_MAX * C_MAX], Q[C_MAX * C_MAX];
} Conic;

/* A point of a problem in its own numbering. */
typedef struct
{
    double x[C_MAX], y[4 * C_MAX], z[C_MAX], az[C_MAX];
} Point;

static inline PreFOSCone conic_cone(PreFOSConeType type, int32_t dim, int32_t order,
                                    double alpha)
{
    PreFOSCone k;
    memset(&k, 0, sizeof(k));
    k.type = type;
    k.dim = dim;
    k.order = order;
    k.alpha = alpha;
    return k;
}

/* m rows and n columns, A dense row-major, every column free; costs zero. */
static inline void conic_init(Conic *t, int32_t m, int32_t n, const double *A,
                              const double *rl, const double *ru)
{
    memset(t, 0, sizeof(*t));
    if (m > 0) memcpy(t->A, A, (size_t) (m * n) * sizeof(double));
    test_csr(m, n, t->A, t->a_start, t->a_col, t->a_val);
    if (m > 0)
    {
        memcpy(t->row_lo, rl, (size_t) m * sizeof(double));
        memcpy(t->row_hi, ru, (size_t) m * sizeof(double));
    }
    for (int32_t j = 0; j < n; ++j)
        t->col_lo[j] = -INFINITY, t->col_hi[j] = INFINITY;
    t->p.n = n;
    t->p.A = (PreFOSSparse){m, n, t->a_start[m], t->a_start, t->a_col, t->a_val};
    t->p.row_lower = t->row_lo;
    t->p.row_upper = t->row_hi;
    t->p.col_lower = t->col_lo;
    t->p.col_upper = t->col_hi;
    t->p.c = t->c;
}

/* Direct cones over the columns of `index`, cone after cone. */
static inline void conic_direct(Conic *t, int32_t count, const PreFOSCone *cones,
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
static inline void conic_affine(Conic *t, int32_t rows, const double *G,
                                const double *h, int32_t count,
                                const PreFOSCone *affine)
{
    const int32_t n = t->p.n;
    memcpy(t->G, G, (size_t) (rows * n) * sizeof(double));
    test_csr(rows, n, t->G, t->g_start, t->g_col, t->g_val);
    memcpy(t->h, h, (size_t) rows * sizeof(double));
    memcpy(t->affine, affine, (size_t) count * sizeof(PreFOSCone));
    t->p.G =
        (PreFOSSparse){rows, n, t->g_start[rows], t->g_start, t->g_col, t->g_val};
    t->p.h = t->h;
    t->p.n_affine = count;
    t->p.affine = t->affine;
}

/* Adds x'Qx / 2, Q dense and symmetric (its upper triangle is stored). */
static inline void conic_quadratic(Conic *t, const double *Q)
{
    const int32_t n = t->p.n;
    double upper[C_MAX * C_MAX] = {0};
    memcpy(t->Q, Q, (size_t) (n * n) * sizeof(double));
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = i; j < n; ++j) upper[i * n + j] = Q[i * n + j];
    test_csr(n, n, upper, t->q_start, t->q_col, t->q_val);
    t->p.Q = (PreFOSSparse){n, n, t->q_start[n], t->q_start, t->q_col, t->q_val};
}

/* The costs that make the planted (x, y, z, affine_z) stationary: c = -(Qx + A'y +
 * z + G'affine_z); with `farkas`, the costs are left alone. */
static inline void conic_plant_costs(Conic *t, const Point *p)
{
    const int32_t n = t->p.n, m = t->p.A.rows, g = t->p.G.rows;
    for (int32_t j = 0; j < n; ++j)
    {
        double s = p->z[j];
        for (int32_t k = 0; t->p.Q.rows > 0 && k < n; ++k)
            s += t->Q[j * n + k] * p->x[k];
        for (int32_t i = 0; i < m; ++i) s += t->A[i * n + j] * p->y[i];
        for (int32_t r = 0; r < g; ++r) s += t->G[r * n + j] * p->az[r];
        t->c[j] = -s;
    }
}

/* ---- Fixture ------------------------------------------------------------ */

typedef struct
{
    Conic t;
    PfModel model;
    PfTape tape;
    PfWorkspace *ws;
    Point out;                         /* the recovered point, input numbering */
    PreFOSResiduals reduced, original; /* the measures of both points */
    bool failed;                       /* the replay's repair failed */
} Fixture;

static inline int fixture_open(Fixture *f)
{
    const PfNumerics nm = pf_numerics_default();
    memset(&f->tape, 0, sizeof(f->tape));
    CHECK(pf_model_copy(&f->model, &f->t.p) == PF_OK);
    CHECK(pf_ws_create(&f->ws, &f->model, &nm, &f->tape) == PF_OK);
    return 0;
}

static inline void fixture_close(Fixture *f)
{
    pf_ws_destroy(f->ws);
    pf_tape_free(&f->tape);
    pf_model_free(&f->model);
}

/* The coordinate of G of the input that generated row i of the workspace came
 * from: the one whose row of G has the same entries and the side -h_r, and has left
 * G; -1 for none (a coordinate without a row of G, moved as 0 >= 0). */
static inline int32_t origin_of(const Fixture *f, int32_t i)
{
    const PfWorkspace *ws = f->ws;
    const int32_t n = f->t.p.n;
    double dense[C_MAX] = {0};
    for (int64_t p = 0; p < pf_ws_row_len(ws, i); ++p)
        dense[pf_matrix_cols(&ws->A, i)[p]] = pf_matrix_vals(&ws->A, i)[p];
    const double side = pf_finite(ws->row_lo[i]) ? ws->row_lo[i] : ws->row_hi[i];
    for (int32_t t = 0; t < ws->G.rows; ++t)
    {
        const int32_t r = ws->g_coord[t];
        if (pf_ws_affine_live(ws, t) || !(ws->g_tag[t] & PF_AFF_MOVED) ||
            side != (f->t.h[r] == 0.0 ? 0.0 : -f->t.h[r]))
            continue;
        bool same = true;
        for (int32_t j = 0; j < n && same; ++j) same = dense[j] == f->t.G[r * n + j];
        if (same) return r;
    }
    return -1;
}

/* The reduced problem and the maps of its indices. */
typedef struct
{
    PfModel model;
    PreFOSProblem view;
    PreFOSCone cones[16];
    int32_t *col_of, *row_of, *affine_of, g;
} Reduced;

static inline PfStatus reduced_open(const Fixture *f, Reduced *r)
{
    if (pf_ws_emit(f->ws, &r->model, &r->col_of, &r->row_of) != PF_OK)
        return PF_NO_MEMORY;
    if (pf_ws_affine_map(f->ws, &r->affine_of, &r->g) != PF_OK) return PF_NO_MEMORY;
    pf_model_view(&r->model, &r->view, r->cones);
    return PF_OK;
}

static inline void reduced_close(Reduced *r)
{
    pf_model_free(&r->model);
    free(r->col_of);
    free(r->row_of);
    free(r->affine_of);
}

/* The planted point of the input restricted to the reduced problem: a column keeps
 * x and z, a row its y, a row of G its affine_z, and a row of A moved from G the
 * affine_z of its row of G. */
static inline void restrict_point(const Fixture *f, const Reduced *r,
                                  const Point *in, Point *out)
{
    memset(out, 0, sizeof(*out));
    for (int32_t k = 0; k < r->model.n; ++k)
    {
        out->x[k] = in->x[r->col_of[k]];
        out->z[k] = in->z[r->col_of[k]];
    }
    for (int32_t k = 0; k < r->model.m; ++k)
    {
        const int32_t i = r->row_of[k];
        if (i < f->t.p.A.rows)
            out->y[k] = in->y[i];
        else
        {
            const int32_t g = origin_of(f, i);
            out->y[k] = g >= 0 ? in->az[g] : 0.0;
        }
    }
    for (int32_t k = 0; k < r->g; ++k) out->az[k] = in->az[r->affine_of[k]];
}

/* z = -(c + Qx + A'y + G'affine_z) on the reduced problem: the normals of its
 * columns after a multiplier moved (gradient), or z = -(A'y + G'affine_z) (none). */
static inline void restationary(const Reduced *r, Point *p, bool gradient)
{
    const PfModel *m = &r->model;
    for (int32_t j = 0; j < m->n; ++j) p->z[j] = gradient ? m->c[j] : 0.0;
    for (int32_t i = 0; gradient && i < m->Q.rows; ++i)
        for (int64_t k = m->Q.row_start[i]; k < m->Q.row_start[i + 1]; ++k)
        {
            const int32_t j = m->Q.col[k];
            p->z[i] += m->Q.val[k] * p->x[j];
            if (j != i) p->z[j] += m->Q.val[k] * p->x[i];
        }
    for (int32_t i = 0; i < m->A.rows; ++i)
        for (int64_t k = m->A.row_start[i]; k < m->A.row_start[i + 1]; ++k)
            p->z[m->A.col[k]] += m->A.val[k] * p->y[i];
    for (int32_t i = 0; i < m->G.rows; ++i)
        for (int64_t k = m->G.row_start[i]; k < m->G.row_start[i + 1]; ++k)
            p->z[m->G.col[k]] += m->G.val[k] * p->az[i];
    for (int32_t j = 0; j < m->n; ++j) p->z[j] = -p->z[j];
}

/* The reduced row of workspace row i, -1 when it left. */
static inline int32_t reduced_row(const Reduced *r, int32_t i)
{
    for (int32_t k = 0; k < r->model.m; ++k)
        if (r->row_of[k] == i) return k;
    return -1;
}

/* Places a reduced point at its workspace indices, replays the tape and derives z
 * on the input. */
static inline PfStatus replay_point(Fixture *f, const Reduced *r,
                                    PreFOSRecovery kind, const Point *in,
                                    bool face_normals)
{
    memset(&f->out, 0, sizeof(f->out));
    for (int32_t k = 0; k < r->model.n; ++k)
    {
        f->out.x[r->col_of[k]] = in->x[k];
        f->out.z[r->col_of[k]] = in->z[k];
    }
    for (int32_t k = 0; k < r->model.m; ++k) f->out.y[r->row_of[k]] = in->y[k];
    for (int32_t k = 0; k < r->g; ++k) f->out.az[r->affine_of[k]] = in->az[k];
    PfRecoverState state = {.kind = kind,
                            .tolerance = 1e-9,
                            .x = f->out.x,
                            .y = f->out.y,
                            .z = f->out.z,
                            .affine_z = f->out.az};
    const PfStatus status = pf_replay(&f->tape, &state, face_normals);
    f->failed = state.failed;
    if (status != PF_OK || state.failed) return status;
    if (kind == PREFOS_PRIMAL_DUAL || kind == PREFOS_FARKAS)
        pf_derive_z(&f->model, kind, f->out.x, f->out.y, f->out.az, f->out.z);
    const PreFOSPointView view = {f->out.x, f->out.y, f->out.z, f->out.az};
    return prefos_evaluate(&f->t.p, kind, &view, &f->original) == PREFOS_OK
               ? PF_OK
               : PF_INVALID;
}

/* Whether the measures of a kind vanish: a solution, or a certificate. */
static inline bool conic_passes(PreFOSRecovery kind, const PreFOSResiduals *r)
{
    switch (kind)
    {
        case PREFOS_PRIMAL:
            return r->primal_residual <= C_TOL;
        case PREFOS_PRIMAL_DUAL:
            return r->primal_residual <= C_TOL && r->dual_residual <= C_TOL &&
                   r->dual_cone_residual <= C_TOL && r->complementarity <= C_TOL &&
                   r->objective_gap <= C_TOL;
        case PREFOS_FARKAS:
            return r->dual_residual <= C_TOL && r->dual_cone_residual <= C_TOL &&
                   r->certificate_value < -1e-3;
        case PREFOS_RAY:
            return r->primal_residual <= C_TOL && r->dual_residual <= C_TOL &&
                   r->certificate_value < -1e-3;
    }
    return false;
}

static inline bool point_passes(const PreFOSProblem *p, PreFOSRecovery kind,
                                const Point *q, PreFOSResiduals *r)
{
    const PreFOSPointView view = {q->x, q->y, q->z, q->az};
    return prefos_evaluate(p, kind, &view, r) == PREFOS_OK && conic_passes(kind, r);
}

/* The planted point passes on the input (a check of the test), its restriction on
 * the reduced problem, after `move` (a workspace row whose multiplier becomes 0, z
 * following by stationarity; -1: none), and the recovered point on the input.
 * Returns 0 when all pass; *failed tells a failed repair. */
static inline int round_trip(Fixture *f, PreFOSRecovery kind, const Point *planted,
                             int32_t move, bool face_normals)
{
    CHECK(point_passes(&f->t.p, kind, planted, &f->original));
    Reduced r;
    CHECK(reduced_open(f, &r) == PF_OK);
    Point in;
    restrict_point(f, &r, planted, &in);
    const int32_t k = move >= 0 ? reduced_row(&r, move) : -1;
    if (k >= 0)
    {
        in.y[k] = 0.0;
        if (kind == PREFOS_PRIMAL_DUAL || kind == PREFOS_FARKAS)
            restationary(&r, &in, kind == PREFOS_PRIMAL_DUAL);
    }
    const bool reduced_ok = point_passes(&r.view, kind, &in, &f->reduced);
    const PfStatus status = replay_point(f, &r, kind, &in, face_normals);
    reduced_close(&r);
    CHECK(reduced_ok);
    CHECK(status == PF_OK);
    if (f->failed) return 0;
    CHECK(conic_passes(kind, &f->original) || face_normals);
    return 0;
}

#endif
