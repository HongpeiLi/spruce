/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* restrict_kernel round trips: a row <d uu', X> <= 0 (or = 0) reduces a PSD cone to
 * the face Xu = 0, of one order less. Planted points of each kind (a primal-dual
 * solution, a Farkas certificate, a ray) on the face, restricted to the reduced
 * problem, are replayed and measured on the input with spruce_evaluate: Xu = 0 to
 * rounding, the rows, and the dual cone within the request's tolerance after the
 * repair, whose λ moves the proof row's multiplier. Cases: u all ones, u of mixed
 * signs, a support smaller than the order, a proof row with a box column, a cost of
 * X_pp that a row X_pp = v moves into the constant, an order of two; two kernel
 * faces of one cone; a kernel face and a coordinate face of one cone in either
 * order, with and without face normals; a kernel face and a split. Then each
 * refusal, the geometry's pattern test and repair, and the rule through the
 * presolver in both presets. */

#include "conic_fixture.h"
#include "primitives/coordinates.h"
#include "verify/eigen.h"

#include <math.h>

#define R2 1.4142135623730951
#define K_TOL 1e-9 /* the recovery's tolerance (replay_point) */
#define N_MAX 6

/* ---- Dense helpers ------------------------------------------------------ */

static int32_t slot_of(int32_t i, int32_t j)
{
    return sp_geometry_psd_slot(i, j);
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

/* An orthonormal basis q_0 .. q_{n-1} (Q[k * N_MAX + i]) whose first `lead` vectors
 * span the rows of `vectors` (each N_MAX long), by Gram-Schmidt on them and then on
 * the unit vectors. */
static void basis(int32_t n, int32_t lead, const double (*vectors)[N_MAX], double *Q)
{
    int32_t k = 0;
    for (int32_t c = 0; c < lead + n && k < n; ++c)
    {
        double v[N_MAX] = {0};
        for (int32_t i = 0; i < n; ++i)
            v[i] = c < lead ? vectors[c][i] : (double) (i == c - lead);
        for (int pass = 0; pass < 2; ++pass)
            for (int32_t q = 0; q < k; ++q)
            {
                double dot = 0.0;
                for (int32_t i = 0; i < n; ++i) dot += Q[q * N_MAX + i] * v[i];
                for (int32_t i = 0; i < n; ++i) v[i] -= dot * Q[q * N_MAX + i];
            }
        double norm = 0.0;
        for (int32_t i = 0; i < n; ++i) norm += v[i] * v[i];
        norm = sqrt(norm);
        if (norm < 1e-6) continue;
        for (int32_t i = 0; i < n; ++i) Q[k * N_MAX + i] = v[i] / norm;
        ++k;
    }
}

/* M = Σ_{k in [from, to)} w_k q_k q_k', w_k = 1 + k / 2. */
static void spectral(int32_t n, const double *Q, int32_t from, int32_t to, double *M)
{
    for (int32_t t = 0; t < n * n; ++t) M[t] = 0.0;
    for (int32_t k = from; k < to; ++k)
        for (int32_t i = 0; i < n; ++i)
            for (int32_t j = 0; j < n; ++j)
                M[i * n + j] +=
                    (1.0 + 0.5 * k) * Q[k * N_MAX + i] * Q[k * N_MAX + j];
}

/* ---- The cases ---------------------------------------------------------- */

typedef struct
{
    const char *name;
    int32_t n;          /* the order */
    int32_t faces;      /* kernel rows, 1 or 2 */
    double u[2][N_MAX]; /* their u */
    double d[2];        /* their weights */
    int32_t pivot[2];   /* the pivot index of each */
    int32_t zero;       /* an index a row X_jj <= 0 holds at zero; -1: none */
    bool box;           /* the first proof row holds a box column in [0, 2] */
    int32_t fix;        /* an index whose diagonal a row X_jj = v fixes; -1 */
    bool equality;      /* the first proof row is = 0 rather than <= 0 */
} KernelCase;

static const KernelCase cases[] = {
    {"all ones", 4, 1, {{1, 1, 1, 1}}, {1}, {2}, -1, false, -1, true},
    {"mixed signs", 4, 1, {{1, -1, -1, 1}}, {2}, {0}, -1, false, -1, false},
    {"support below the order",
     5,
     1,
     {{0, 1, 0, -1, 1}},
     {0.5},
     {3},
     -1,
     false,
     -1,
     true},
    {"box column", 4, 1, {{1, 1, -1, 0}}, {1}, {1}, -1, true, -1, false},
    {"cost of the pivot moved", 4, 1, {{1, 1, 1, 1}}, {1}, {2}, -1, false, 2, true},
    {"order two", 2, 1, {{1, -1}}, {1}, {1}, -1, false, -1, true},
    {"two kernel faces",
     6,
     2,
     {{1, 1, 1, 0, 0, 0}, {0, 0, 0, 1, -1, 1}},
     {1, 1},
     {0, 4},
     -1,
     false,
     -1,
     true},
};

#define N_CASES ((int32_t) (sizeof(cases) / sizeof(cases[0])))

/* Where the columns and rows of a case lie. */
typedef struct
{
    int32_t n, dim, b, f, cols;        /* cone slots 0 .. dim - 1, box b, free f */
    int32_t proof[2], zero, fix, last; /* rows; last: the link or certificate row */
    int32_t rows;
} Layout;

static Layout layout(const KernelCase *c, SpruceRecovery kind)
{
    Layout l;
    l.n = c->n;
    l.dim = c->n * (c->n + 1) / 2;
    l.b = c->box ? l.dim : -1;
    l.f = l.dim + (c->box ? 1 : 0);
    l.cols = l.f + 1;
    int32_t r = 0;
    for (int32_t k = 0; k < 2; ++k) l.proof[k] = k < c->faces ? r++ : -1;
    l.zero = c->zero >= 0 ? r++ : -1;
    l.fix = c->fix >= 0 && kind != SPRUCE_RAY ? r++ : -1;
    l.last = kind == SPRUCE_RAY ? -1 : r++;
    l.rows = r;
    return l;
}

static double link_weight(int32_t s)
{
    return 0.5 + 0.25 * (s % 5) - 0.1 * (s % 3);
}

/* The planted model of a case. The cone's X lies on the face: X = Σ w_k q_k q_k'
 * over a basis whose lead vectors are the u's (and e_zero), each left out; S, in K*,
 * complementary, on the lead vectors and one more. PRIMAL_DUAL: the proof rows, the
 * zero and fixing rows, and l'x + x_f = rhs; FARKAS: the same rows and v'x >= 1, v
 * = Σ y_r a_r - S, which no point of the face meets; RAY: the proof and zero rows
 * and the cost -1 on x_f. */
static void kernel_model(Conic *t, const KernelCase *c, SpruceRecovery kind,
                         Point *p, double X[N_MAX * N_MAX])
{
    const Layout l = layout(c, kind);
    const int32_t n = c->n, cols = l.cols;
    double lead[3][N_MAX] = {{0}};
    int32_t leads = 0;
    for (int32_t k = 0; k < c->faces; ++k, ++leads)
        for (int32_t i = 0; i < n; ++i) lead[leads][i] = c->u[k][i];
    if (c->zero >= 0) lead[leads++][c->zero] = 1.0;
    double Q[N_MAX * N_MAX], S[N_MAX * N_MAX], sv[C_MAX], xv[C_MAX];
    basis(n, leads, lead, Q);
    /* X on q_leads .. q_{n-2}, S on the lead vectors and q_{n-1} */
    spectral(n, Q, leads, n - 1 > leads ? n - 1 : leads, X);
    double S1[N_MAX * N_MAX];
    spectral(n, Q, 0, leads, S);
    spectral(n, Q, n - 1 > leads ? n - 1 : n, n, S1);
    for (int32_t q = 0; q < n * n; ++q) S[q] += S1[q];
    to_svec(n, X, xv);
    to_svec(n, S, sv);
    memset(p, 0, sizeof(*p));
    double A[C_MAX * C_MAX] = {0}, rl[C_MAX], ru[C_MAX];
    const double y_proof[2] = {0.8, 0.6}, y_zero = 5.0, y_fix = 0.3, y_link = 0.7;
    for (int32_t k = 0; k < c->faces; ++k)
    {
        const int32_t r = l.proof[k];
        for (int32_t i = 0; i < n; ++i)
            for (int32_t j = 0; j <= i; ++j)
                A[r * cols + slot_of(i, j)] =
                    (i == j ? 1.0 : R2) * c->d[k] * c->u[k][i] * c->u[k][j];
        rl[r] = k == 0 && c->equality ? 0.0 : -INFINITY;
        ru[r] = 0.0;
        p->y[r] = y_proof[k];
    }
    if (l.b >= 0) A[l.proof[0] * cols + l.b] = 1.0;
    if (l.zero >= 0)
    {
        A[l.zero * cols + slot_of(c->zero, c->zero)] = 1.0;
        rl[l.zero] = -INFINITY, ru[l.zero] = 0.0;
        p->y[l.zero] = y_zero;
    }
    if (l.fix >= 0)
    {
        A[l.fix * cols + slot_of(c->fix, c->fix)] = 1.0;
        rl[l.fix] = ru[l.fix] =
            kind == SPRUCE_FARKAS ? 0.0 : xv[slot_of(c->fix, c->fix)];
        p->y[l.fix] = kind == SPRUCE_FARKAS ? 0.0 : y_fix;
    }
    for (int32_t s = 0; s < l.dim; ++s) p->z[s] = -sv[s];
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
        if (l.b >= 0) p->z[l.b] = -p->y[l.proof[0]];
    }
    else
    {
        for (int32_t s = 0; s < l.dim; ++s) p->x[s] = xv[s];
        p->x[l.f] = kind == SPRUCE_RAY ? 1.0 : 0.3;
        if (l.b >= 0) p->z[l.b] = -1.0;
        if (l.last >= 0)
        {
            const int32_t r = l.last;
            double rhs = p->x[l.f];
            for (int32_t s = 0; s < l.dim; ++s)
            {
                A[r * cols + s] = link_weight(s);
                rhs += link_weight(s) * xv[s];
            }
            A[r * cols + l.f] = 1.0;
            rl[r] = ru[r] = rhs;
            p->y[r] = y_link;
        }
    }
    conic_init(t, l.rows, cols, A, rl, ru);
    if (l.b >= 0) t->col_lo[l.b] = 0.0, t->col_hi[l.b] = 2.0;
    const SpruceCone cone = conic_cone(SPRUCE_PSD, l.dim, n, 0.0);
    int32_t index[C_MAX];
    for (int32_t s = 0; s < l.dim; ++s) index[s] = s;
    conic_direct(t, 1, &cone, index);
    if (kind == SPRUCE_PRIMAL_DUAL || kind == SPRUCE_PRIMAL) conic_plant_costs(t, p);
    if (kind == SPRUCE_RAY) t->c[l.f] = -1.0;
}

/* The column of diagonal X_ii of the input (the cone is columns 0 .. dim - 1). */
static int32_t diagonal(int32_t i)
{
    return slot_of(i, i);
}

/* ---- Round trips -------------------------------------------------------- */

/* The least eigenvalue of -z on the cone (the recovered multiplier S). */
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

/* max |Xu| / max |X| of the recovered cone part. */
static double kernel_residual(const Fixture *f, int32_t n, const double *u)
{
    double X[N_MAX * N_MAX], top = 0.0, worst = 0.0;
    from_svec(n, f->out.x, X);
    for (int32_t q = 0; q < n * n; ++q) top = fmax(top, fabs(X[q]));
    for (int32_t i = 0; i < n; ++i)
    {
        double s = 0.0;
        for (int32_t j = 0; j < n; ++j) s += X[i * n + j] * u[j];
        worst = fmax(worst, fabs(s));
    }
    return worst / fmax(top, 1.0);
}

/* replay_point with the columns zero on faces tracked for face normals, as
 * spruce_recover tracks them. */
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
                            .tolerance = K_TOL,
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

/* The planted point restricted to the reduced problem, z from the reduced
 * stationarity (the reduced cone's multiplier is V'SV, not S restricted), replayed
 * and measured on the input: with face normals against the faces of `zero` (the
 * slots of index zero's row), with spruce_evaluate_faces. The multiplier of the row
 * X_jj <= 0 is put at 0 in the reduced point, which forces the repair of its face
 * (or, with face normals, leaves its normal outside K*). */
static int kernel_trip(Fixture *f, const KernelCase *c, SpruceRecovery kind,
                       const Point *planted, bool normals)
{
    CHECK(point_passes(&f->t.p, kind, planted, &f->original));
    Reduced r;
    CHECK(reduced_open(f, &r) == SP_OK);
    Point in;
    restrict_point(f, &r, planted, &in);
    /* the row X_pp = v took the cost of X_pp: its multiplier gives it back */
    const Layout l = layout(c, kind);
    const int32_t fixed = l.fix >= 0 ? reduced_row(&r, l.fix) : -1;
    if (kind == SPRUCE_PRIMAL_DUAL && fixed >= 0 && c->fix == c->pivot[0])
        in.y[fixed] += f->t.c[diagonal(c->fix)];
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
        /* the slots of the row, increasing */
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
    /* the rows and the face; the dual cone within the tolerance after the repair */
    const double tight = 1e-10;
    switch (kind)
    {
        case SPRUCE_PRIMAL:
        case SPRUCE_RAY:
            CHECK(o->primal_residual <= tight);
            for (int32_t k = 0; k < c->faces; ++k)
                CHECK(kernel_residual(f, c->n, c->u[k]) <= 1e-14);
            if (kind == SPRUCE_RAY) CHECK(o->certificate_value < -1e-3);
            break;
        case SPRUCE_PRIMAL_DUAL:
            CHECK(o->primal_residual <= tight && o->dual_residual <= tight);
            CHECK(o->complementarity <= tight && o->objective_gap <= tight);
            CHECK(o->dual_cone_residual <= K_TOL);
            for (int32_t k = 0; k < c->faces; ++k)
                CHECK(kernel_residual(f, c->n, c->u[k]) <= 1e-14);
            break;
        case SPRUCE_FARKAS:
            CHECK(o->dual_residual <= tight && o->dual_cone_residual <= K_TOL);
            CHECK(o->certificate_value < -1e-3);
            break;
    }
    /* S >= -tolerance I itself, where no coordinate face is composed */
    if ((kind == SPRUCE_PRIMAL_DUAL || kind == SPRUCE_FARKAS) && c->zero < 0)
        CHECK(least_eigenvalue(f, c->n) >= -K_TOL);
    /* the repair moved each proof row's multiplier, no further than planted */
    for (int32_t k = 0; kind != SPRUCE_PRIMAL && kind != SPRUCE_RAY && k < c->faces;
         ++k)
    {
        const double y = f->out.y[l.proof[k]], planted_y = planted->y[l.proof[k]];
        CHECK(y > 0.0 && y <= planted_y * (1.0 + 1e-6) + 1e-9);
    }
    return 0;
}

/* The steps of a composition, in order. */
typedef enum
{
    STEP_KERNEL0,
    STEP_KERNEL1,
    STEP_ZERO, /* restrict_cone EXPOSED by the row X_jj <= 0 */
    STEP_SPLIT
} Step;

/* The cone of the workspace that holds input column j (-1: none). */
static int32_t cone_of(const Fixture *f, int32_t j)
{
    return sp_cone_of_col(&f->ws->cones, j);
}

static SpStatus apply_step(Fixture *f, const KernelCase *c, SpruceRecovery kind,
                           Step step)
{
    const Layout l = layout(c, kind);
    if (step == STEP_ZERO)
    {
        const int32_t k = cone_of(f, diagonal(c->zero));
        const SpConeProof proof = {SP_RESTRICT_EXPOSED, l.zero, SP_UPPER, 0, NULL};
        return k < 0 ? SP_REJECTED : sp_restrict_cone(f->ws, k, &proof);
    }
    if (step == STEP_SPLIT) return sp_split_cone(f->ws, cone_of(f, diagonal(0)));
    const int32_t face = step == STEP_KERNEL0 ? 0 : 1;
    const int32_t pivot = diagonal(c->pivot[face]);
    return sp_restrict_kernel(f->ws, cone_of(f, pivot), l.proof[face], SP_UPPER,
                              pivot, INT32_MAX);
}

/* A case's steps applied, then its round trip. */
static int compose(const KernelCase *c, SpruceRecovery kind, const Step *steps,
                   int32_t count, bool normals)
{
    Fixture f;
    Point planted;
    double X[N_MAX * N_MAX];
    kernel_model(&f.t, c, kind, &planted, X);
    CHECK(fixture_open(&f) == 0);
    for (int32_t s = 0; s < count; ++s)
    {
        CHECK(apply_step(&f, c, kind, steps[s]) == SP_OK);
        CHECK(sp_ws_check(f.ws));
    }
    CHECK(kernel_trip(&f, c, kind, &planted, normals) == 0);
    fixture_close(&f);
    return 0;
}

static const SpruceRecovery kinds[] = {SPRUCE_PRIMAL, SPRUCE_PRIMAL_DUAL,
                                       SPRUCE_FARKAS, SPRUCE_RAY};

/* Each case alone (its kernel rows in order), in every kind. */
static int test_cases(void)
{
    const Step both[] = {STEP_KERNEL0, STEP_KERNEL1};
    for (int32_t q = 0; q < N_CASES; ++q)
        for (int32_t k = 0; k < 4; ++k)
            if (compose(&cases[q], kinds[k], both, cases[q].faces, false) != 0)
            {
                fprintf(stderr, "  case %s, kind %d\n", cases[q].name,
                        (int) kinds[k]);
                return 1;
            }
    return 0;
}

/* What a kernel face leaves: the order less one, the proof row's slice gone, the
 * row gone when nothing else is left of it, and the columns of row and column p. */
static int test_forward(void)
{
    const KernelCase *c = &cases[0]; /* all ones, order 4, = 0, pivot 2 */
    Fixture f;
    Point planted;
    double X[N_MAX * N_MAX];
    kernel_model(&f.t, c, SPRUCE_PRIMAL_DUAL, &planted, X);
    CHECK(fixture_open(&f) == 0);
    const int64_t before = f.ws->A.nnz;
    CHECK(sp_restrict_kernel(f.ws, 0, 0, SP_UPPER, diagonal(2), INT32_MAX) == SP_OK);
    CHECK(sp_ws_check(f.ws));
    CHECK(f.ws->cones.cone[0].live && f.ws->cones.cone[0].order == 3);
    CHECK(!sp_ws_row_live(f.ws, 0));
    for (int32_t i = 0; i < 4; ++i) CHECK(!sp_ws_col_live(f.ws, slot_of(i, 2)));
    /* the link row loses the four slots of row 2 and keeps its six others */
    CHECK(f.ws->A.nnz == before - 10 - 4);
    CHECK(f.tape.count == 1 && sp_record_ops(SP_REC_RESTRICT_KERNEL) != NULL);
    const SpRecord record = sp_tape_record(&f.tape, 0);
    CHECK(sp_record_capabilities(&record) ==
          (SP_CAN_PRIMAL | SP_CAN_RAY | SP_CAN_REPAIR));
    fixture_close(&f);
    return 0;
}

/* The cost of X_pp moves into the constant through the row X_pp = v: the cost does
 * not spread over the pairs of S \ p. */
static int test_moved_cost(void)
{
    const KernelCase *c = &cases[4];
    Fixture f;
    Point planted;
    double X[N_MAX * N_MAX];
    kernel_model(&f.t, c, SPRUCE_PRIMAL_DUAL, &planted, X);
    const int32_t pp = diagonal(2);
    CHECK(f.t.c[pp] != 0.0);
    CHECK(fixture_open(&f) == 0);
    CHECK(sp_restrict_kernel(f.ws, 0, 0, SP_UPPER, pp, INT32_MAX) == SP_OK);
    const Layout l = layout(c, SPRUCE_PRIMAL_DUAL);
    CHECK(f.ws->c0 == f.t.c[pp] * f.t.row_lo[l.fix]);
    /* the fixing row now holds every kept slot of S \ p */
    CHECK(sp_ws_row_len(f.ws, l.fix) == 6);
    fixture_close(&f);
    return 0;
}

/* Compositions: two kernel faces either way round; a kernel face and a coordinate
 * face either way round, with and without face normals; a kernel face and a split
 * either way round. */
static const KernelCase with_zero = {
    "kernel and zero", 5, 1, {{1, 1, 0, -1, 1}}, {1}, {0}, 2, false, -1, true};

/* Order 5, blocks {0, 1, 2} and {3, 4} once the cross coordinates are held at 0. */
static int split_case(SpruceRecovery kind, bool kernel_first)
{
    const KernelCase c = {
        "kernel and split", 5, 1, {{1, -1, 1, 0, 0}}, {1}, {1}, -1, false, -1, true};
    Fixture f;
    Point planted;
    double X[N_MAX * N_MAX];
    kernel_model(&f.t, &c, kind, &planted, X);
    /* rows X_ij = 0 on the cross pairs: the planted X and S are block diagonal
     * already when their basis keeps the blocks; plant them so */
    {
        const Layout l = layout(&c, kind);
        double A[C_MAX * C_MAX] = {0}, rl[C_MAX], ru[C_MAX];
        const int32_t cols = l.cols, extra = 6, rows = l.rows + extra;
        for (int32_t r = 0; r < l.rows; ++r)
        {
            for (int32_t j = 0; j < cols; ++j) A[r * cols + j] = f.t.A[r * cols + j];
            rl[r] = f.t.row_lo[r], ru[r] = f.t.row_hi[r];
        }
        int32_t r = l.rows;
        for (int32_t i = 3; i < 5; ++i)
            for (int32_t j = 0; j < 3; ++j, ++r)
            {
                A[r * cols + slot_of(i, j)] = 1.0;
                rl[r] = ru[r] = 0.0;
            }
        Point p = planted;
        /* cross entries of X are zero by the block structure the case keeps; their
         * multipliers move to the rows that hold them */
        for (int32_t i = 3; i < 5; ++i)
            for (int32_t j = 0; j < 3; ++j)
            {
                const int32_t s = slot_of(i, j), q = l.rows + (i - 3) * 3 + j;
                p.y[q] = p.z[s];
                p.z[s] = 0.0;
                CHECK(fabs(p.x[s]) <= 1e-15);
                p.x[s] = 0.0;
            }
        double costs[C_MAX];
        memcpy(costs, f.t.c, sizeof(costs));
        double lo[C_MAX], hi[C_MAX];
        memcpy(lo, f.t.col_lo, sizeof(lo));
        memcpy(hi, f.t.col_hi, sizeof(hi));
        conic_init(&f.t, rows, cols, A, rl, ru);
        memcpy(f.t.c, costs, sizeof(costs));
        memcpy(f.t.col_lo, lo, sizeof(lo));
        memcpy(f.t.col_hi, hi, sizeof(hi));
        const SpruceCone cone = conic_cone(SPRUCE_PSD, l.dim, c.n, 0.0);
        int32_t index[C_MAX];
        for (int32_t s = 0; s < l.dim; ++s) index[s] = s;
        conic_direct(&f.t, 1, &cone, index);
        planted = p;
    }
    CHECK(fixture_open(&f) == 0);
    const Step order[2][2] = {{STEP_KERNEL0, STEP_SPLIT},
                              {STEP_SPLIT, STEP_KERNEL0}};
    for (int32_t s = 0; s < 2; ++s)
    {
        CHECK(apply_step(&f, &c, kind, order[kernel_first ? 0 : 1][s]) == SP_OK);
        CHECK(sp_ws_check(f.ws));
    }
    CHECK(kernel_trip(&f, &c, kind, &planted, false) == 0);
    fixture_close(&f);
    return 0;
}

static int test_compositions(void)
{
    const Step two[2][2] = {{STEP_KERNEL0, STEP_KERNEL1},
                            {STEP_KERNEL1, STEP_KERNEL0}};
    const Step zero[2][2] = {{STEP_KERNEL0, STEP_ZERO}, {STEP_ZERO, STEP_KERNEL0}};
    for (int32_t k = 0; k < 4; ++k)
        for (int32_t o = 0; o < 2; ++o)
        {
            CHECK(compose(&cases[6], kinds[k], two[o], 2, false) == 0);
            for (int normals = 0; normals < 2; ++normals)
            {
                if (compose(&with_zero, kinds[k], zero[o], 2, normals != 0) != 0)
                {
                    fprintf(stderr,
                            "  kernel and zero: kind %d, order %d, normals %d\n",
                            (int) kinds[k], (int) o, normals);
                    return 1;
                }
            }
            if (split_case(kinds[k], o == 0) != 0)
            {
                fprintf(stderr, "  kernel and split: kind %d, order %d\n",
                        (int) kinds[k], (int) o);
                return 1;
            }
        }
    return 0;
}

/* ---- Refusals ----------------------------------------------------------- */

/* A case's model, the workspace open; then `refuse` must reject with nothing
 * changed. */
static int refused(const KernelCase *c, int32_t row, int32_t pivot, int64_t limit,
                   void (*alter)(Fixture *f))
{
    Fixture f;
    Point planted;
    double X[N_MAX * N_MAX];
    kernel_model(&f.t, c, SPRUCE_PRIMAL_DUAL, &planted, X);
    CHECK(fixture_open(&f) == 0);
    if (alter) alter(&f);
    const int64_t nnz = f.ws->A.nnz, records = f.tape.count;
    CHECK(sp_restrict_kernel(f.ws, 0, row, SP_UPPER, pivot, limit) == SP_REJECTED);
    CHECK(f.ws->A.nnz == nnz && f.tape.count == records);
    /* a cone column with a bound fails the workspace's own check */
    CHECK(f.ws->cones.cone[0].order == c->n && (alter || sp_ws_check(f.ws)));
    fixture_close(&f);
    return 0;
}

static void bound_a_leaving_column(Fixture *f)
{
    sp_ws_set_bound(f->ws, slot_of(0, 2), SP_UPPER, 5.0);
}

static void side_not_zero(Fixture *f)
{
    sp_ws_set_sides(f->ws, 0, -INFINITY, 1e-300);
}

static int test_refusals(void)
{
    const KernelCase *c = &cases[0];
    /* the pivot: no diagonal, or outside S */
    CHECK(refused(c, 0, slot_of(1, 0), INT32_MAX, NULL) == 0);
    CHECK(refused(&cases[2], 0, diagonal(0), INT32_MAX, NULL) == 0);
    /* not the proof: another row, a side not exactly 0 */
    const Layout l = layout(c, SPRUCE_PRIMAL_DUAL);
    CHECK(refused(c, l.last, diagonal(2), INT32_MAX, NULL) == 0);
    CHECK(refused(c, 0, diagonal(2), INT32_MAX, side_not_zero) == 0);
    /* a leaving column with a finite bound */
    CHECK(refused(c, 0, diagonal(2), INT32_MAX, bound_a_leaving_column) == 0);
    /* the fill limit, at its bound: the proof row's ten entries go, and the link row
     * and the cost lose the four leaving columns and gain nothing (they hold every
     * slot): a change of -18 */
    CHECK(refused(c, 0, diagonal(2), -19, NULL) == 0);
    Fixture f;
    Point planted;
    double X[N_MAX * N_MAX];
    kernel_model(&f.t, c, SPRUCE_PRIMAL_DUAL, &planted, X);
    CHECK(fixture_open(&f) == 0);
    CHECK(sp_restrict_kernel(f.ws, 0, 0, SP_UPPER, diagonal(2), -18) == SP_OK);
    fixture_close(&f);
    return 0;
}

/* Proof rows that are no kernel pattern: an off-diagonal off sqrt 2 by more than the
 * rounding, unequal diagonals, signs of no rank-one pattern, a missing pair, a
 * support of one index; and slices of a quadratic or affine use. */
static int test_patterns(void)
{
    const SpConeShape shape = {SPRUCE_PSD, 6, 3, 0.0};
    int32_t index[4], map[4], m;
    double t[4], d;
    const int32_t slots[6] = {0, 1, 2,
                              3, 4, 5}; /* (0,0) (1,0) (1,1) (2,0) (2,1) (2,2) */
    const double good[6] = {2, 2 * R2, 2, -2 * R2, -2 * R2, 2};
    SpSlice s = {6, slots, good};
    CHECK(sp_geometry_kernel(&shape, s, 1.0, index, t, &m, &d, map));
    CHECK(m == 3 && d == 2.0 && t[0] == 1.0 && t[1] == 1.0 && t[2] == -1.0);
    CHECK(!sp_geometry_kernel(&shape, s, -1.0, index, t, &m, &d, map));
    /* within a few ulps of sqrt 2 d, and not beyond */
    double v[6];
    memcpy(v, good, sizeof(v));
    v[1] = nextafter(nextafter(v[1], 0.0), 0.0);
    s.val = v;
    CHECK(sp_geometry_kernel(&shape, s, 1.0, index, t, &m, &d, map));
    v[1] = 2 * R2 * (1.0 + 1e-12);
    CHECK(!sp_geometry_kernel(&shape, s, 1.0, index, t, &m, &d, map));
    memcpy(v, good, sizeof(v));
    v[2] = 2.0 * (1.0 + 1e-15); /* diagonals differ */
    CHECK(!sp_geometry_kernel(&shape, s, 1.0, index, t, &m, &d, map));
    memcpy(v, good, sizeof(v));
    v[4] = 2 * R2; /* t_1 t_2 = +1 against t_1 = 1, t_2 = -1 */
    CHECK(!sp_geometry_kernel(&shape, s, 1.0, index, t, &m, &d, map));
    s.n = 5; /* (2,2) missing: two diagonals, three pairs */
    s.val = good;
    CHECK(!sp_geometry_kernel(&shape, s, 1.0, index, t, &m, &d, map));
    const int32_t one_slot[1] = {2};
    const double one_val[1] = {1.0};
    const SpSlice single = {1, one_slot, one_val};
    CHECK(!sp_geometry_kernel(&shape, single, 1.0, index, t, &m, &d, map));
    return 0;
}

/* A leaving column in Q, in G or in R: the expressions would have to rewrite them.
 */
static int test_quadratic_and_affine(void)
{
    const KernelCase *c = &cases[0];
    for (int which = 0; which < 3; ++which)
    {
        Fixture f;
        Point planted;
        double X[N_MAX * N_MAX];
        kernel_model(&f.t, c, SPRUCE_PRIMAL_DUAL, &planted, X);
        const int32_t n = f.t.p.n, leaving = slot_of(3, 2);
        /* the factor term (r'x)' D (r'x) / 2 with r = e_leaving */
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
        const int64_t records = f.tape.count;
        CHECK(sp_restrict_kernel(f.ws, 0, 0, SP_UPPER, diagonal(2), INT32_MAX) ==
              SP_REJECTED);
        CHECK(f.tape.count == records && f.ws->cones.cone[0].order == 4);
        /* the same with a pivot whose row and column avoid that column... none:
         * slot (3, 2) lies in row 2 and row 3; pivot 0 avoids both */
        CHECK(sp_restrict_kernel(f.ws, 0, 0, SP_UPPER, diagonal(0), INT32_MAX) ==
              SP_OK);
        CHECK(sp_ws_check(f.ws));
        fixture_close(&f);
    }
    return 0;
}

/* The proof row's other slices: an SOC slice supported toward the side passes, one
 * that is not refuses, and a kernel pattern on another PSD cone passes, for either
 * cone in turn. Columns: PSD of order 3 (0 .. 5), SOC (6 .. 8), PSD of order 2 (9 ..
 * 11), a free column 12; the one row is <= 0. */
static int other_slices(const double soc[3], bool second, SpStatus expected)
{
    Conic t;
    double A[13] = {0};
    for (int32_t i = 0; i < 3; ++i)
        for (int32_t j = 0; j <= i; ++j) A[slot_of(i, j)] = i == j ? 1.0 : R2;
    for (int32_t q = 0; q < 3; ++q) A[6 + q] = soc[q];
    if (second) A[9] = 1.0, A[10] = R2, A[11] = 1.0;
    const double rl[1] = {-INFINITY}, ru[1] = {0.0};
    conic_init(&t, 1, 13, A, rl, ru);
    const SpruceCone cones[3] = {conic_cone(SPRUCE_PSD, 6, 3, 0.0),
                                 conic_cone(SPRUCE_SOC, 3, 0, 0.0),
                                 conic_cone(SPRUCE_PSD, 3, 2, 0.0)};
    int32_t index[12];
    for (int32_t s = 0; s < 12; ++s) index[s] = s;
    conic_direct(&t, 3, cones, index);
    Fixture f;
    f.t = t;
    Conic *c = &f.t;
    c->p.A.row_start = c->a_start, c->p.A.col = c->a_col, c->p.A.val = c->a_val;
    c->p.row_lower = c->row_lo, c->p.row_upper = c->row_hi;
    c->p.col_lower = c->col_lo, c->p.col_upper = c->col_hi, c->p.c = c->c;
    c->p.cones = c->cones;
    for (int32_t k = 0, at = 0; k < 3; at += c->cones[k].dim, ++k)
        c->cones[k].index = c->index + at;
    CHECK(fixture_open(&f) == 0);
    CHECK(sp_restrict_kernel(f.ws, 0, 0, SP_UPPER, 0, INT32_MAX) == expected);
    CHECK(sp_ws_check(f.ws));
    if (second && expected == SP_OK)
    {
        /* the second cone's pattern, the first's slice gone */
        CHECK(sp_restrict_kernel(f.ws, 2, 0, SP_UPPER, 11, INT32_MAX) == SP_OK);
        CHECK(sp_ws_check(f.ws) && f.ws->cones.cone[2].live == false);
        CHECK(f.ws->col_lo[9] == 0.0 && sp_ws_row_len(f.ws, 0) == 1);
    }
    fixture_close(&f);
    return 0;
}

static int test_other_slices(void)
{
    const double supported[3] = {1.0, 0.0, 0.0}, refused_soc[3] = {0.0, 1.0, 0.0};
    CHECK(other_slices(supported, false, SP_OK) == 0);
    CHECK(other_slices(refused_soc, false, SP_REJECTED) == 0);
    CHECK(other_slices(supported, true, SP_OK) == 0);
    return 0;
}

/* An affine PSD cone is no direct cone: refused. */
static int test_affine_cone(void)
{
    /* x free, G x + h in PSD(2): the cone is affine, and row 0 is x <= 0 */
    Conic t;
    const double A[1] = {1.0}, rl[1] = {-INFINITY}, ru[1] = {0.0};
    conic_init(&t, 1, 1, A, rl, ru);
    const double G[3] = {1.0, 0.0, 1.0}, h[3] = {1.0, R2, 1.0};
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
    CHECK(sp_restrict_kernel(f.ws, 0, 0, SP_UPPER, 0, INT32_MAX) == SP_REJECTED);
    fixture_close(&f);
    return 0;
}

/* The repair's closed form against its definition: S + λ d uu' + eps I has its
 * least eigenvalue 0 within rounding, and none for a smaller λ. */
static int test_repair(void)
{
    const int32_t n = 4;
    const SpConeShape shape = {SPRUCE_PSD, 10, n, 0.0};
    /* S: PSD on u^⊥ (V'SV >= 0), negative along u */
    double M[16] = {2,    0.3, -0.2, 0.1, 0.3, 1, 0.1, 0,
                    -0.2, 0.1, 1.5,  0.2, 0.1, 0, 0.2, 0.8};
    const double u[4] = {1, -1, 1, 1};
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j < n; ++j) M[i * n + j] -= 0.9 * u[i] * u[j];
    double S[10];
    to_svec(n, M, S);
    const int32_t rows[4] = {0, 1, 2, 3};
    /* P = {2}: row 2 of X is -Σ_{j != 2} (u_j / u_2) X_j.; one term 0.5 uu' */
    const int32_t leaving[1] = {2}, start[2] = {0, 3}, kept[3] = {0, 1, 3};
    const double t[3] = {-1, 1, -1}, w[1] = {0.5};
    const int32_t term_start[2] = {0, 4}, term_index[4] = {0, 1, 2, 3};
    const SpKernelFace face = {n, 1,          leaving,    start, kept, t,
                               1, term_start, term_index, u,     w};
    int32_t ints[64];
    double doubles[64], lambda;
    const SpGeometryWork work = {ints, doubles};
    const double eps = 1e-6;
    const SpGeometrySize size = sp_geometry_kernel_repair_work(&face, n);
    CHECK(size.ints <= 64 && size.doubles <= 64);
    CHECK(sp_geometry_kernel_repair(&shape, &face, n, rows, S, eps, &lambda, NULL,
                                    work));
    CHECK(lambda > 0.0);
    /* the least eigenvalue of S + λ d uu' by bisection on Cholesky's success */
    double lo = -10.0, hi = 10.0;
    for (int k = 0; k < 200; ++k)
    {
        const double mid = 0.5 * (lo + hi);
        double a[16];
        for (int32_t i = 0; i < n; ++i)
            for (int32_t j = 0; j < n; ++j)
                a[i * n + j] =
                    M[i * n + j] + lambda * 0.5 * u[i] * u[j] - (i == j ? mid : 0.0);
        bool ok = true;
        for (int32_t j = 0; j < n && ok; ++j)
        {
            double s = a[j * n + j];
            for (int32_t k2 = 0; k2 < j; ++k2) s -= a[j * n + k2] * a[j * n + k2];
            if (!(s > 0.0))
            {
                ok = false;
                break;
            }
            s = sqrt(s);
            a[j * n + j] = s;
            for (int32_t i = j + 1; i < n; ++i)
            {
                double t = a[i * n + j];
                for (int32_t k2 = 0; k2 < j; ++k2)
                    t -= a[i * n + k2] * a[j * n + k2];
                a[i * n + j] = t / s;
            }
        }
        if (ok)
            lo = mid;
        else
            hi = mid;
    }
    CHECK(fabs(lo + eps) <= 1e-12);
    /* a V'SV that is not positive definite past eps fails */
    for (int32_t i = 0; i < n; ++i) M[i * n + i] -= 3.0;
    to_svec(n, M, S);
    CHECK(!sp_geometry_kernel_repair(&shape, &face, n, rows, S, eps, &lambda, NULL,
                                     work));
    return 0;
}

/* ---- The rule, through the presolver ------------------------------------ */

/* A graph partition model of order 5: <ee', X> = 0, X_ii = 1, the cost on the
 * edges of a path 0-1-2-3 (index 4 alone). */
typedef struct
{
    int64_t start[7];
    int32_t col[32];
    double val[32], lo[6], hi[6], cl[15], cu[15], c[15];
    int32_t index[15];
    SpruceCone cone;
    SpruceProblem p;
} Partition;

static void partition(Partition *g)
{
    memset(g, 0, sizeof(*g));
    int64_t e = 0;
    g->start[0] = 0;
    for (int32_t s = 0; s < 15; ++s)
    {
        int32_t i, j;
        sp_geometry_psd_pair(s, &i, &j);
        g->col[e] = s;
        g->val[e++] = i == j ? 1.0 : R2;
    }
    g->start[1] = e;
    for (int32_t i = 0; i < 5; ++i)
    {
        g->col[e] = slot_of(i, i);
        g->val[e++] = 1.0;
        g->start[i + 2] = e;
        g->lo[i + 1] = g->hi[i + 1] = 1.0;
    }
    for (int32_t s = 0; s < 15; ++s) g->cl[s] = -INFINITY, g->cu[s] = INFINITY;
    for (int32_t i = 0; i < 3; ++i)
    {
        g->c[slot_of(i + 1, i)] = 0.25 * R2;
        g->c[slot_of(i, i)] -= 0.25;
        g->c[slot_of(i + 1, i + 1)] -= 0.25;
    }
    for (int32_t s = 0; s < 15; ++s) g->index[s] = s;
    g->cone = (SpruceCone) {SPRUCE_PSD, 15, 5, 0.0, g->index};
    g->p.n = 15;
    g->p.A = (SpruceSparse) {6, 15, e, g->start, g->col, g->val};
    g->p.row_lower = g->lo;
    g->p.row_upper = g->hi;
    g->p.col_lower = g->cl;
    g->p.col_upper = g->cu;
    g->p.c = g->c;
    g->p.n_cones = 1;
    g->p.cones = &g->cone;
}

static int presolve_partition(SprucePreset preset, double rule, double proper,
                              double *steps, int32_t *order, int32_t *rows)
{
    Partition g;
    partition(&g);
    SpruceOptions *o = spruce_options_create(preset);
    CHECK(o != NULL);
    if (rule >= 0.0)
        CHECK(spruce_options_set(o, "rule_kernel_faces", rule) == SPRUCE_OK);
    if (proper >= 0.0)
        CHECK(spruce_options_set(o, "proper_faces", proper) == SPRUCE_OK);
    SprucePresolver *p = NULL;
    CHECK(spruce_create(&g.p, o, &p) == SPRUCE_OK);
    spruce_options_free(o);
    CHECK(spruce_presolve(p) == SPRUCE_OK);
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r != NULL);
    *rows = r->A.rows;
    *order = r->n_cones > 0 ? r->cones[0].order : 0;
    CHECK(spruce_stat(p, "kernel_faces.steps", steps) == SPRUCE_OK);
    double faces = -1.0, records = -1.0;
    CHECK(spruce_stat(p, "faces", &faces) == SPRUCE_OK && faces == 0.0);
    CHECK(spruce_stat(p, "restrict_kernel.records", &records) == SPRUCE_OK);
    CHECK(records == *steps);
    int32_t count = -1;
    const SpruceFace *list = NULL;
    CHECK(spruce_faces(p, &count, &list) == SPRUCE_OK && count == 0);
    spruce_free(p);
    return 0;
}

static int test_rule(void)
{
    double steps;
    int32_t order, rows;
    /* the presets, the switch, and proper_faces 0, which takes no face to repair */
    const struct
    {
        SprucePreset preset;
        double rule, proper;
        bool taken;
    } runs[] = {{SPRUCE_PRESET_IPM, -1.0, -1.0, true},
                {SPRUCE_PRESET_FIRST_ORDER, -1.0, -1.0, false},
                {SPRUCE_PRESET_IPM, 0.0, -1.0, false},
                {SPRUCE_PRESET_FIRST_ORDER, 1.0, -1.0, true},
                {SPRUCE_PRESET_IPM, -1.0, 0.0, false}};
    for (size_t q = 0; q < sizeof(runs) / sizeof(runs[0]); ++q)
    {
        CHECK(presolve_partition(runs[q].preset, runs[q].rule, runs[q].proper,
                                 &steps, &order, &rows) == 0);
        CHECK(steps == (runs[q].taken ? 1.0 : 0.0));
        CHECK(order == (runs[q].taken ? 4 : 5) && rows == (runs[q].taken ? 5 : 6));
    }
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(test_patterns, failures);
    RUN(test_repair, failures);
    RUN(test_forward, failures);
    RUN(test_cases, failures);
    RUN(test_moved_cost, failures);
    RUN(test_compositions, failures);
    RUN(test_refusals, failures);
    RUN(test_quadratic_and_affine, failures);
    RUN(test_other_slices, failures);
    RUN(test_affine_cone, failures);
    RUN(test_rule, failures);
    return failures != 0;
}
