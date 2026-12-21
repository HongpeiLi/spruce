/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* restrict_cone round trips: every coordinate face of each cone type (SpFaceKind),
 * direct (EXPOSED, from a forcing row) and affine (STRUCTURAL, from zero rows of G),
 * in PRIMAL, PRIMAL_DUAL, FARKAS and RAY; the repair, which the tests force by
 * moving the multiplier of the proof to zero in the reduced point, succeeding,
 * failing, and skipped for face normals; several rows that expose faces of one cone
 * together, their intersection (a collapse from faces that are proper one by one);
 * SECTION and EMPTY for their cone types, direct and affine; and the preconditions
 * that reject. */

#include "conic_fixture.h"
#include "primitives/coordinates.h"

#define R2 1.4142135623730951

/* ---- Faces -------------------------------------------------------------- */

/* A face: σ over the cone's slots (1 on the slots of the zero rows of G for the
 * affine form; the direct form's proof row is 2σ), a planted point x of the cone on
 * the face, a multiplier S in K* complementary to it, and the planted multiplier of
 * the proof. */
typedef struct
{
    const char *name;
    SpruceConeType type;
    int32_t dim, order;
    double alpha;
    double sigma[10], x[10], S[10], y;
    SpFaceKind face;
    bool affine; /* σ is a sum of unit vectors in K*: STRUCTURAL applies */
} FaceCase;

static const FaceCase faces[] = {
    {"soc collapse",
     SPRUCE_SOC,
     3,
     0,
     0,
     {1, 0, 0},
     {0, 0, 0},
     {2, 1, -1},
     3,
     SP_FACE_COLLAPSE,
     true},
    {"rsoc collapse",
     SPRUCE_RSOC,
     4,
     0,
     0,
     {1, 1, 0, 0},
     {0},
     {1, 2, 0.5, -0.5},
     2,
     SP_FACE_COLLAPSE,
     true},
    {"rsoc u",
     SPRUCE_RSOC,
     4,
     0,
     0,
     {1, 0, 0, 0},
     {0},
     {1, 2, 0.5, 0},
     2,
     SP_FACE_RSOC_U,
     true},
    {"rsoc u, v > 0",
     SPRUCE_RSOC,
     4,
     0,
     0,
     {1, 0, 0, 0},
     {0, 1.5, 0, 0},
     {1, 0, 0, 0},
     2,
     SP_FACE_RSOC_U,
     true},
    {"rsoc v",
     SPRUCE_RSOC,
     4,
     0,
     0,
     {0, 1, 0, 0},
     {0},
     {2, 1, 0.5, 0.5},
     2,
     SP_FACE_RSOC_V,
     true},
    {"psd collapse",
     SPRUCE_PSD,
     6,
     3,
     0,
     {1, 0, 1, 0, 0, 1},
     {0},
     {2, 0.5 * R2, 1.5, 0.3 * R2, -0.2 * R2, 1},
     3,
     SP_FACE_COLLAPSE,
     true},
    {"psd one zero diagonal",
     SPRUCE_PSD,
     6,
     3,
     0,
     {0, 0, 1, 0, 0, 0},
     {1, 0, 0, R2, 0, 1},
     {2, R2, 1, -2 * R2, -R2, 2},
     2,
     SP_FACE_PSD,
     true},
    {"psd two zero diagonals",
     SPRUCE_PSD,
     6,
     3,
     0,
     {1, 0, 0, 0, 0, 1},
     {0, 0, 1.5, 0, 0, 0},
     {1, 0, 0, 0.5 * R2, 0, 1},
     2,
     SP_FACE_PSD,
     true},
    {"exp collapse",
     SPRUCE_EXP,
     3,
     0,
     0,
     {-1, 0, 1},
     {0},
     {-1, 0.5, 2},
     2,
     SP_FACE_COLLAPSE,
     false},
    {"exp y",
     SPRUCE_EXP,
     3,
     0,
     0,
     {0, 1, 0},
     {0},
     {-1, 0.5, 2},
     2,
     SP_FACE_EXP_Y,
     true},
    {"exp yz",
     SPRUCE_EXP,
     3,
     0,
     0,
     {0, 1, 1},
     {-1, 0, 0},
     {0, 1, 2},
     2,
     SP_FACE_EXP_YZ,
     true},
    {"exp z",
     SPRUCE_EXP,
     3,
     0,
     0,
     {0, 0, 1},
     {-1, 0, 0},
     {0, 1, 2},
     2,
     SP_FACE_EXP_YZ,
     true},
    {"pow collapse",
     SPRUCE_POW,
     3,
     0,
     0.35,
     {1, 1, 0},
     {0},
     {1, 1, 0.3},
     2,
     SP_FACE_COLLAPSE,
     true},
    {"pow x",
     SPRUCE_POW,
     3,
     0,
     0.35,
     {1, 0, 0},
     {0},
     {1, 1, 0.3},
     2,
     SP_FACE_POW_X,
     true},
    {"pow y",
     SPRUCE_POW,
     3,
     0,
     0.35,
     {0, 1, 0},
     {1.5, 0, 0},
     {0, 1, 0},
     2,
     SP_FACE_POW_Y,
     true},
};

#define N_FACES ((int32_t) (sizeof(faces) / sizeof(faces[0])))

static double link_weight(int32_t s)
{
    return 0.5 + 0.25 * s;
}

/* Direct: the cone's coordinates 0 .. dim - 1, a box column b in [0, 2] and a free
 * column f. PRIMAL_DUAL: the proof row 2σ'x + x_b <= 0, which forces x_b = 0 and
 * x in K ∩ σ^⊥, and a row l'x + x_f = rhs; FARKAS: the proof row and u'x >= 1 with
 * u = 2yσ - S, which no point of the face meets; RAY: the proof row and the cost -1
 * on x_f. */
static void face_direct_model(Conic *t, const FaceCase *c, SpruceRecovery kind,
                              Point *p)
{
    const int32_t d = c->dim, n = d + 2, b = d, f = d + 1;
    double A[2 * C_MAX] = {0}, rl[2] = {-INFINITY, 0}, ru[2] = {0, 0};
    memset(p, 0, sizeof(*p));
    for (int32_t s = 0; s < d; ++s) A[s] = 2.0 * c->sigma[s];
    A[b] = 1.0;
    const int32_t m = kind == SPRUCE_RAY ? 1 : 2;
    if (kind == SPRUCE_FARKAS)
    {
        for (int32_t s = 0; s < d; ++s)
            A[n + s] = 2.0 * c->y * c->sigma[s] - c->S[s];
        rl[1] = 1.0, ru[1] = INFINITY;
        p->y[0] = c->y, p->y[1] = -1.0;
        for (int32_t s = 0; s < d; ++s) p->z[s] = -c->S[s];
        p->z[b] = -c->y;
    }
    else
    {
        double rhs = 0.3;
        for (int32_t s = 0; s < d; ++s)
        {
            A[n + s] = link_weight(s);
            rhs += link_weight(s) * c->x[s];
            p->x[s] = c->x[s];
        }
        A[n + f] = 1.0;
        rl[1] = ru[1] = rhs;
        p->x[f] = kind == SPRUCE_RAY ? 1.0 : 0.3;
        p->y[0] = c->y, p->y[1] = 0.7;
        for (int32_t s = 0; s < d; ++s) p->z[s] = -c->S[s];
        p->z[b] = -(c->y + 1.0);
    }
    conic_init(t, m, n, A, rl, ru);
    t->col_lo[b] = 0.0, t->col_hi[b] = 2.0;
    const SpruceCone cone = conic_cone(c->type, d, c->order, c->alpha);
    int32_t index[C_MAX];
    for (int32_t s = 0; s < d; ++s) index[s] = s;
    conic_direct(t, 1, &cone, index);
    if (kind == SPRUCE_PRIMAL_DUAL || kind == SPRUCE_PRIMAL) conic_plant_costs(t, p);
    if (kind == SPRUCE_RAY) t->c[f] = -1.0;
}

/* Affine: a column w_s per slot off σ, the rows of G g_s = w_s + h_s (h_s = 0.5 but
 * for FARKAS) and empty rows of h exactly 0 at σ's slots, and a free column f.
 * PRIMAL_DUAL: l'w + x_f = rhs; FARKAS: -S'w >= 1; RAY: the cost -1 on x_f. Returns
 * the zero rows, written to `rows`. */
static int32_t face_affine_model(Conic *t, const FaceCase *c, SpruceRecovery kind,
                                 Point *p, int32_t *rows)
{
    const int32_t d = c->dim;
    int32_t w[C_MAX], n = 0, zero = 0;
    for (int32_t s = 0; s < d; ++s)
    {
        w[s] = c->sigma[s] != 0.0 ? -1 : n++;
        if (w[s] < 0) rows[zero++] = s;
    }
    const int32_t f = n++;
    const double h0 = kind == SPRUCE_FARKAS ? 0.0 : 0.5;
    double A[C_MAX] = {0}, G[C_MAX * C_MAX] = {0}, h[C_MAX] = {0};
    double rl[1] = {1.0}, ru[1] = {INFINITY};
    memset(p, 0, sizeof(*p));
    double rhs = 0.3;
    for (int32_t s = 0; s < d; ++s)
    {
        p->az[s] = -c->S[s];
        if (w[s] < 0) continue;
        G[s * n + w[s]] = 1.0;
        h[s] = h0;
        p->x[w[s]] = c->x[s] - (kind == SPRUCE_RAY ? 0.0 : h0);
        A[w[s]] = kind == SPRUCE_FARKAS ? -c->S[s] : link_weight(s);
        rhs += link_weight(s) * p->x[w[s]];
    }
    if (kind == SPRUCE_FARKAS)
        p->y[0] = -1.0;
    else
    {
        A[f] = 1.0;
        rl[0] = ru[0] = rhs;
        p->y[0] = 0.7;
        p->x[f] = kind == SPRUCE_RAY ? 1.0 : 0.3;
    }
    conic_init(t, kind == SPRUCE_RAY ? 0 : 1, n, A, rl, ru);
    const SpruceCone cone = conic_cone(c->type, d, c->order, c->alpha);
    conic_affine(t, d, G, h, 1, &cone);
    if (kind == SPRUCE_PRIMAL_DUAL || kind == SPRUCE_PRIMAL) conic_plant_costs(t, p);
    if (kind == SPRUCE_RAY) t->c[f] = -1.0;
    return zero;
}

/* The face's record declares what it supports: a collapse every recovery exactly,
 * a proper face standard multipliers only through the repair. */
static bool declares(const Fixture *f, SpFaceKind face)
{
    const SpRecord record = sp_tape_record(&f->tape, f->tape.count - 1);
    const unsigned have = sp_record_capabilities(&record);
    if (face == SP_FACE_COLLAPSE)
        return have == (SP_CAN_PRIMAL | SP_CAN_DUAL | SP_CAN_FARKAS | SP_CAN_RAY);
    return have == (SP_CAN_PRIMAL | SP_CAN_RAY | SP_CAN_FACE_DUAL | SP_CAN_REPAIR);
}

/* What the face leaves of the cone: the coordinates its roles keep. */
static int32_t kept_coordinates(const FaceCase *c)
{
    const SpConeShape shape = {c->type, c->dim, c->order, c->alpha};
    int32_t index[16], ints[64];
    double doubles[64];
    const SpSlice sigma = {c->dim, NULL, c->sigma};
    const SpFace face = sp_geometry_face(&shape, sigma, 1.0, index,
                                         (SpGeometryWork) {ints, doubles});
    uint8_t role[16];
    for (int32_t s = 0; s < c->dim; ++s)
        role[s] = (uint8_t) sp_geometry_role(&shape, &face, index, s);
    int32_t order;
    return sp_settle_roles(&shape, role, &order);
}

/* One face, direct: `move` puts the multiplier of the proof row at 0 in the reduced
 * point, which the repair must restore (or not, with face normals). */
static int face_direct(const FaceCase *c, SpruceRecovery kind, bool move,
                       bool normals)
{
    Fixture f;
    Point planted;
    face_direct_model(&f.t, c, kind, &planted);
    CHECK(fixture_open(&f) == 0);
    const SpConeProof proof = {SP_RESTRICT_EXPOSED, 0, SP_UPPER, 0, NULL};
    CHECK(sp_restrict_cone(f.ws, 0, &proof) == SP_OK && sp_ws_check(f.ws));
    CHECK(declares(&f, c->face));
    const int32_t kept = kept_coordinates(c);
    CHECK(kept == 0 ? !f.ws->cones.cone[0].live : f.ws->cones.cone[0].dim == kept);
    CHECK(round_trip(&f, kind, &planted, move ? 0 : -1, normals) == 0);
    CHECK(!f.failed);
    if (move && kind != SPRUCE_RAY)
    {
        /* the repair puts the multiplier back, but on a proper face with face
         * normals; and only as far as needed */
        const bool skipped = normals && c->face != SP_FACE_COLLAPSE;
        CHECK(skipped ? f.out.y[0] == 0.0 : f.out.y[0] > 0.0);
        CHECK(f.out.y[0] <= c->y * (1.0 + 1e-6) + 1e-9);
    }
    fixture_close(&f);
    return 0;
}

static int face_affine(const FaceCase *c, SpruceRecovery kind)
{
    Fixture f;
    Point planted;
    int32_t rows[C_MAX];
    const int32_t zero = face_affine_model(&f.t, c, kind, &planted, rows);
    CHECK(fixture_open(&f) == 0);
    /* the zero coordinates, named by their slots, have no row of G */
    CHECK(f.ws->G.rows == c->dim - zero);
    for (int32_t t = 0; t < zero; ++t)
        CHECK(sp_cone_row_at(&f.ws->cones, 0, rows[t], NULL) < 0);
    const SpConeProof proof = {SP_RESTRICT_STRUCTURAL, -1, SP_LOWER, zero, rows};
    CHECK(sp_restrict_cone(f.ws, 0, &proof) == SP_OK && sp_ws_check(f.ws));
    CHECK(declares(&f, c->face));
    CHECK(round_trip(&f, kind, &planted, -1, false) == 0);
    CHECK(!f.failed);
    fixture_close(&f);
    return 0;
}

static int every_face(void)
{
    const SpruceRecovery kinds[] = {SPRUCE_PRIMAL, SPRUCE_PRIMAL_DUAL, SPRUCE_FARKAS,
                                    SPRUCE_RAY};
    for (int32_t k = 0; k < N_FACES; ++k)
    {
        const FaceCase *c = &faces[k];
        for (int32_t t = 0; t < 4; ++t)
            if (face_direct(c, kinds[t], false, false) != 0 ||
                (c->affine && face_affine(c, kinds[t]) != 0))
            {
                fprintf(stderr, "  face %s, recovery %d\n", c->name, (int) kinds[t]);
                return 1;
            }
        /* the repair, and the face normals that skip it */
        if (face_direct(c, SPRUCE_PRIMAL_DUAL, true, false) != 0 ||
            face_direct(c, SPRUCE_FARKAS, true, false) != 0 ||
            face_direct(c, SPRUCE_PRIMAL_DUAL, true, true) != 0)
        {
            fprintf(stderr, "  face %s, repaired\n", c->name);
            return 1;
        }
    }
    return 0;
}

/* ---- The repair that fails ---------------------------------------------- */

/* min x1 over (u, v, x1, x2) in RSOC, u <= 0 and v = 1: u = 0 forces x1 = 0, and no
 * multiplier attains it (S = (s_u, 0, 1, 0) needs 2 s_u s_v >= 1 with s_v = 0, as v
 * > 0). The reduced point is optimal; its repair fails, and face normals return the
 * face's. */
static int repair_fails(void)
{
    Fixture f;
    const double A[] = {1, 0, 0, 0, 0, 1, 0, 0};
    const double rl[] = {-INFINITY, 1}, ru[] = {0, 1};
    conic_init(&f.t, 2, 4, A, rl, ru);
    f.t.c[2] = 1.0;
    const SpruceCone cone = conic_cone(SPRUCE_RSOC, 4, 0, 0);
    const int32_t index[] = {0, 1, 2, 3};
    conic_direct(&f.t, 1, &cone, index);
    CHECK(fixture_open(&f) == 0);
    const SpConeProof proof = {SP_RESTRICT_EXPOSED, 0, SP_UPPER, 0, NULL};
    CHECK(sp_restrict_cone(f.ws, 0, &proof) == SP_OK && sp_ws_check(f.ws));
    /* the reduced problem: v >= 0, v = 1, the empty row 0 <= 0 */
    CHECK(f.ws->live_cols == 1 && f.ws->col_lo[1] == 0.0 &&
          !f.ws->cones.cone[0].live);
    Reduced r;
    CHECK(reduced_open(&f, &r) == SP_OK);
    Point in;
    memset(&in, 0, sizeof(in));
    in.x[0] = 1.0;
    CHECK(point_passes(&r.view, SPRUCE_PRIMAL_DUAL, &in, &f.reduced));
    CHECK(replay_point(&f, &r, SPRUCE_PRIMAL_DUAL, &in, false) == SP_OK && f.failed);
    CHECK(replay_point(&f, &r, SPRUCE_PRIMAL_DUAL, &in, true) == SP_OK && !f.failed);
    CHECK(f.out.x[1] == 1.0 && f.out.x[2] == 0.0 && f.out.y[0] == 0.0);
    CHECK(f.original.primal_residual <= C_TOL && f.original.dual_residual <= C_TOL);
    CHECK(f.original.dual_cone_residual > 1e-3); /* a normal to the face */
    CHECK(replay_point(&f, &r, SPRUCE_PRIMAL, &in, false) == SP_OK && !f.failed);
    reduced_close(&r);
    fixture_close(&f);
    return 0;
}

/* The PSD repair needs the couplings S_JI in the range of S_JJ: on the face X11 = 0
 * of PSD order 2 with X00 = 1, S = [[0, 1], [1, 0]] has none. */
static int psd_repair_fails(void)
{
    Fixture f;
    const double A[] = {0, 0, 1, 1, 0, 0};
    const double rl[] = {-INFINITY, 1}, ru[] = {0, 1};
    conic_init(&f.t, 2, 3, A, rl, ru);
    f.t.c[1] = R2; /* S_10 = 1 */
    const SpruceCone cone = conic_cone(SPRUCE_PSD, 3, 2, 0);
    const int32_t index[] = {0, 1, 2};
    conic_direct(&f.t, 1, &cone, index);
    CHECK(fixture_open(&f) == 0);
    const SpConeProof proof = {SP_RESTRICT_EXPOSED, 0, SP_UPPER, 0, NULL};
    CHECK(sp_restrict_cone(f.ws, 0, &proof) == SP_OK && sp_ws_check(f.ws));
    CHECK(!f.ws->cones.cone[0].live && f.ws->col_lo[0] == 0.0);
    Reduced r;
    CHECK(reduced_open(&f, &r) == SP_OK);
    Point in;
    memset(&in, 0, sizeof(in));
    in.x[0] = 1.0; /* X00 = 1 through the row X00 = 1, whose y is 0: S_00 = 0 */
    CHECK(point_passes(&r.view, SPRUCE_PRIMAL_DUAL, &in, &f.reduced));
    CHECK(replay_point(&f, &r, SPRUCE_PRIMAL_DUAL, &in, false) == SP_OK && f.failed);
    CHECK(replay_point(&f, &r, SPRUCE_PRIMAL_DUAL, &in, true) == SP_OK && !f.failed);
    reduced_close(&r);
    fixture_close(&f);
    return 0;
}

/* ---- Rows together ------------------------------------------------------- */

/* Rows σ_r'x <= 0 that each expose a face of one cone, with planted multipliers
 * y_r; together they expose the intersection, a collapse when the faces alone are
 * proper (PSD diagonals, RSOC u and v, POW x and y). */
typedef struct
{
    const char *name;
    SpruceConeType type;
    int32_t dim, order;
    double alpha;
    int32_t rows;
    double sigma[3][6], y[3], x[6], S[6];
    SpFaceKind face;
    int32_t kept;
} RowsCase;

static const RowsCase rows_cases[] = {
    {"psd diagonals",
     SPRUCE_PSD,
     6,
     3,
     0,
     3,
     {{1, 0, 0, 0, 0, 0}, {0, 0, 1, 0, 0, 0}, {0, 0, 0, 0, 0, 1}},
     {3, 2, 1},
     {0},
     {2, 0.5 * R2, 1.5, 0.3 * R2, -0.2 * R2, 1},
     SP_FACE_COLLAPSE,
     0},
    {"psd two diagonals",
     SPRUCE_PSD,
     6,
     3,
     0,
     2,
     {{1, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 1}},
     {2, 1},
     {0, 0, 1.5, 0, 0, 0},
     {1, 0, 0, 0.5 * R2, 0, 1},
     SP_FACE_PSD,
     0},
    {"rsoc u and v",
     SPRUCE_RSOC,
     4,
     0,
     0,
     2,
     {{1, 0, 0, 0}, {0, 1, 0, 0}},
     {2, 1},
     {0},
     {1, 2, 0.5, -0.5},
     SP_FACE_COLLAPSE,
     0},
    {"exp y and z",
     SPRUCE_EXP,
     3,
     0,
     0,
     2,
     {{0, 1, 0}, {0, 0, 1}},
     {2, 1},
     {-1, 0, 0},
     {0, 1, 2},
     SP_FACE_EXP_YZ,
     0},
    {"pow x and y",
     SPRUCE_POW,
     3,
     0,
     0.35,
     2,
     {{1, 0, 0}, {0, 1, 0}},
     {1, 1},
     {0},
     {1, 1, 0.3},
     SP_FACE_COLLAPSE,
     0},
};

#define N_ROWS_CASES ((int32_t) (sizeof(rows_cases) / sizeof(rows_cases[0])))

/* The cone's coordinates 0 .. dim - 1 and a free column f. The rows σ_r'x <= 0;
 * PRIMAL_DUAL a row l'x + x_f = rhs; FARKAS u'x >= 1 with u = Σ y_r σ_r - S; RAY
 * the cost -1 on x_f. */
static void rows_model(Conic *t, const RowsCase *c, SpruceRecovery kind, Point *p)
{
    const int32_t d = c->dim, n = d + 1, f = d, P = c->rows;
    double A[4 * C_MAX] = {0}, rl[4], ru[4];
    memset(p, 0, sizeof(*p));
    for (int32_t r = 0; r < P; ++r)
    {
        for (int32_t s = 0; s < d; ++s) A[r * n + s] = c->sigma[r][s];
        rl[r] = -INFINITY, ru[r] = 0.0;
        p->y[r] = c->y[r];
    }
    for (int32_t s = 0; s < d; ++s) p->z[s] = -c->S[s];
    if (kind == SPRUCE_FARKAS)
    {
        for (int32_t s = 0; s < d; ++s)
        {
            A[P * n + s] = -c->S[s];
            for (int32_t r = 0; r < P; ++r) A[P * n + s] += c->y[r] * c->sigma[r][s];
        }
        rl[P] = 1.0, ru[P] = INFINITY;
        p->y[P] = -1.0;
    }
    else if (kind != SPRUCE_RAY)
    {
        double rhs = 0.3;
        for (int32_t s = 0; s < d; ++s)
        {
            A[P * n + s] = link_weight(s);
            rhs += link_weight(s) * c->x[s];
        }
        A[P * n + f] = 1.0;
        rl[P] = ru[P] = rhs;
        p->y[P] = 0.7;
    }
    for (int32_t s = 0; s < d; ++s) p->x[s] = kind == SPRUCE_FARKAS ? 0.0 : c->x[s];
    p->x[f] = kind == SPRUCE_RAY ? 1.0 : kind == SPRUCE_FARKAS ? 0.0 : 0.3;
    conic_init(t, kind == SPRUCE_RAY ? P : P + 1, n, A, rl, ru);
    const SpruceCone cone = conic_cone(c->type, d, c->order, c->alpha);
    int32_t index[C_MAX];
    for (int32_t s = 0; s < d; ++s) index[s] = s;
    conic_direct(t, 1, &cone, index);
    if (kind == SPRUCE_PRIMAL_DUAL || kind == SPRUCE_PRIMAL) conic_plant_costs(t, p);
    if (kind == SPRUCE_RAY) t->c[f] = -1.0;
}

static int rows_case(const RowsCase *c, SpruceRecovery kind, bool move)
{
    Fixture f;
    Point planted;
    rows_model(&f.t, c, kind, &planted);
    CHECK(fixture_open(&f) == 0);
    int32_t entries[3];
    for (int32_t r = 0; r < c->rows; ++r) entries[r] = sp_exposed_entry(r, SP_UPPER);
    const SpConeProof proof = {SP_RESTRICT_EXPOSED, -1, SP_UPPER, c->rows, entries};
    CHECK(sp_exposed_face(f.ws, 0, &proof) == c->face);
    CHECK(sp_restrict_cone(f.ws, 0, &proof) == SP_OK && sp_ws_check(f.ws));
    CHECK(declares(&f, c->face));
    CHECK(c->kept == 0 ? !f.ws->cones.cone[0].live
                       : f.ws->cones.cone[0].dim == c->kept);
    CHECK(round_trip(&f, kind, &planted, move ? 0 : -1, false) == 0);
    CHECK(!f.failed);
    /* the repair raises every proof row by λ, the moved one from 0 */
    if (move) CHECK(f.out.y[0] > 0.0 && f.out.y[1] > c->y[1] - 1e-12);
    fixture_close(&f);
    return 0;
}

static int rows_together(void)
{
    const SpruceRecovery kinds[] = {SPRUCE_PRIMAL, SPRUCE_PRIMAL_DUAL, SPRUCE_FARKAS,
                                    SPRUCE_RAY};
    for (int32_t k = 0; k < N_ROWS_CASES; ++k)
    {
        const RowsCase *c = &rows_cases[k];
        for (int32_t t = 0; t < 4; ++t)
            if (rows_case(c, kinds[t], false) != 0)
            {
                fprintf(stderr, "  rows %s, recovery %d\n", c->name, (int) kinds[t]);
                return 1;
            }
        if (rows_case(c, SPRUCE_PRIMAL_DUAL, true) != 0 ||
            rows_case(c, SPRUCE_FARKAS, true) != 0)
        {
            fprintf(stderr, "  rows %s, repaired\n", c->name);
            return 1;
        }
    }
    /* a row twice, a row off the cone, a row whose side is not 0: rejected */
    Fixture f;
    Point planted;
    rows_model(&f.t, &rows_cases[0], SPRUCE_PRIMAL_DUAL, &planted);
    CHECK(fixture_open(&f) == 0);
    const int32_t twice[] = {0, 0}, off[] = {0, 3}, lower[] = {0, -2};
    const int32_t *lists[] = {twice, off, lower};
    for (int32_t t = 0; t < 3; ++t)
    {
        const SpConeProof proof = {SP_RESTRICT_EXPOSED, -1, SP_UPPER, 2, lists[t]};
        CHECK(sp_exposed_face(f.ws, 0, &proof) == SP_FACE_NONE);
        CHECK(sp_restrict_cone(f.ws, 0, &proof) == SP_REJECTED);
        CHECK(f.tape.count == 0 && f.ws->cones.cone[0].dim == 6 &&
              sp_ws_check(f.ws));
    }
    fixture_close(&f);
    return 0;
}

/* ---- Preconditions ------------------------------------------------------- */

/* EXPOSED needs a side exactly 0, box columns at bounds exactly 0, every slice
 * supported toward the side, and a coordinate face on cone k; otherwise nothing
 * changes. */
static int exposed_rejects(void)
{
    /* columns: SOC (0, 1, 2), SOC (3, 4, 5), box 6 in [0, 1] */
    const double rows[][7] = {
        {1, 0, 0, 0, 0, 0, 1},  /* t + x6 <= 1e-300 */
        {0, 1, 0, 0, 0, 0, 0},  /* x1: not in K* */
        {1, 0, 0, -1, 0, 0, 0}, /* t - t': the second slice unsupported */
        {1, 0, 0, 0, 0, 0, -1}, /* -x6 at its upper bound 1 */
        {0, 0, 0, 1, 1, 0, 0},  /* an SOC ray: no coordinate face */
    };
    const double sides[][2] = {{-INFINITY, 1e-300},
                               {-INFINITY, 0},
                               {-INFINITY, 0},
                               {-INFINITY, 0},
                               {-INFINITY, 0}};
    for (int32_t t = 0; t < 5; ++t)
    {
        Fixture f;
        conic_init(&f.t, 1, 7, rows[t], &sides[t][0], &sides[t][1]);
        f.t.col_lo[6] = 0.0, f.t.col_hi[6] = 1.0;
        const SpruceCone cones[] = {conic_cone(SPRUCE_SOC, 3, 0, 0),
                                    conic_cone(SPRUCE_SOC, 3, 0, 0)};
        const int32_t index[] = {0, 1, 2, 3, 4, 5};
        conic_direct(&f.t, 2, cones, index);
        CHECK(fixture_open(&f) == 0);
        const int32_t k = t == 4 ? 1 : 0;
        const SpConeProof proof = {SP_RESTRICT_EXPOSED, 0, SP_UPPER, 0, NULL};
        CHECK(sp_restrict_cone(f.ws, k, &proof) == SP_REJECTED);
        CHECK(f.tape.count == 0 && f.ws->cones.cone[k].dim == 3 &&
              sp_ws_check(f.ws));
        const SpConeProof lower = {SP_RESTRICT_EXPOSED, 0, SP_LOWER, 0, NULL};
        CHECK(sp_restrict_cone(f.ws, k, &lower) == SP_REJECTED);
        fixture_close(&f);
    }
    return 0;
}

/* A forcing row over two cones, -t - t' >= 0, exposes both from its lower side,
 * one restriction each. */
static int two_cones(void)
{
    Fixture f;
    const double A[] = {-1, 0, 0, -1, 0, 0};
    const double rl[] = {0}, ru[] = {INFINITY};
    conic_init(&f.t, 1, 6, A, rl, ru);
    const SpruceCone cones[] = {conic_cone(SPRUCE_SOC, 3, 0, 0),
                                conic_cone(SPRUCE_SOC, 3, 0, 0)};
    const int32_t index[] = {0, 1, 2, 3, 4, 5};
    conic_direct(&f.t, 2, cones, index);
    CHECK(fixture_open(&f) == 0);
    const SpConeProof proof = {SP_RESTRICT_EXPOSED, 0, SP_LOWER, 0, NULL};
    CHECK(sp_restrict_cone(f.ws, 1, &proof) == SP_OK && sp_ws_check(f.ws));
    CHECK(sp_ws_row_len(f.ws, 0) == 1 && f.ws->live_cols == 3);
    CHECK(sp_restrict_cone(f.ws, 0, &proof) == SP_OK && sp_ws_check(f.ws));
    CHECK(sp_ws_row_len(f.ws, 0) == 0 && f.ws->live_cols == 0 &&
          f.ws->cones.live == 0);
    fixture_close(&f);
    return 0;
}

/* ---- Sections ------------------------------------------------------------ */

typedef struct
{
    const char *name;
    SpruceConeType type;
    int32_t dim;
    double alpha;
    int32_t slot;      /* the coordinate held at zero */
    double x[4], S[4]; /* planted, x_slot = 0 */
    int32_t kept;      /* coordinates left in the cone */
} SectionCase;

static const SectionCase sections[] = {
    {"soc tail", SPRUCE_SOC, 3, 0, 2, {0, 0, 0}, {1, -0.5, 0.4}, 2},
    {"soc tail, x inside", SPRUCE_SOC, 3, 0, 2, {2, 1, 0}, {0, 0, 0}, 2},
    {"soc to orthant", SPRUCE_SOC, 2, 0, 1, {0, 0}, {1, 0.5}, 0},
    {"rsoc tail", SPRUCE_RSOC, 4, 0, 3, {0, 0, 0, 0}, {0.5, 1, -0.5, 0.3}, 3},
    {"rsoc to orthant", SPRUCE_RSOC, 3, 0, 2, {0, 0, 0}, {1, 2, 1}, 0},
    {"pow z", SPRUCE_POW, 3, 0.35, 2, {0, 0, 0}, {1, 1, 0.3}, 0},
};

/* Direct: the row 2 x_slot = 0 and l'x + x_f = rhs; affine: the rows of G g_s = w_s
 * + 0.5 off the slot, an empty row of h 0 at it, and l'w + x_f = rhs. */
static int section_case(const SectionCase *c, bool affine, SpruceRecovery kind)
{
    Fixture f;
    Point p;
    memset(&p, 0, sizeof(p));
    const int32_t d = c->dim;
    double rhs = 0.3;
    if (!affine)
    {
        const int32_t n = d + 1;
        double A[2 * C_MAX] = {0};
        A[c->slot] = 2.0;
        for (int32_t s = 0; s < d; ++s)
        {
            A[n + s] = link_weight(s);
            rhs += link_weight(s) * c->x[s];
            p.x[s] = c->x[s];
            p.z[s] = -c->S[s];
        }
        A[n + d] = 1.0;
        const double rl[] = {0, rhs}, ru[] = {0, rhs};
        conic_init(&f.t, 2, n, A, rl, ru);
        const SpruceCone cone = conic_cone(c->type, d, 0, c->alpha);
        const int32_t index[] = {0, 1, 2, 3};
        conic_direct(&f.t, 1, &cone, index);
        p.x[d] = 0.3, p.y[0] = 1.25, p.y[1] = 0.7;
    }
    else
    {
        double A[C_MAX] = {0}, G[C_MAX * C_MAX] = {0}, h[C_MAX] = {0};
        const int32_t n = d;
        for (int32_t s = 0, w = 0; s < d; ++s)
        {
            p.az[s] = -c->S[s];
            if (s == c->slot) continue;
            G[s * n + w] = 1.0, h[s] = 0.5;
            p.x[w] = c->x[s] - 0.5;
            A[w] = link_weight(s);
            rhs += link_weight(s) * p.x[w++];
        }
        A[n - 1] = 1.0;
        const double rl[] = {rhs}, ru[] = {rhs};
        conic_init(&f.t, 1, n, A, rl, ru);
        const SpruceCone cone = conic_cone(c->type, d, 0, c->alpha);
        conic_affine(&f.t, d, G, h, 1, &cone);
        p.x[n - 1] = 0.3, p.y[0] = 0.7;
    }
    conic_plant_costs(&f.t, &p);
    CHECK(fixture_open(&f) == 0);
    const SpConeProof proof = {SP_RESTRICT_SECTION, affine ? c->slot : 0, SP_LOWER,
                               0, NULL};
    CHECK(sp_restrict_cone(f.ws, 0, &proof) == SP_OK && sp_ws_check(f.ws));
    CHECK(c->kept == 0 ? !f.ws->cones.cone[0].live
                       : f.ws->cones.cone[0].dim == c->kept);
    if (!affine) CHECK(!sp_ws_row_live(f.ws, 0) && !sp_ws_col_live(f.ws, c->slot));
    const SpRecord record = sp_tape_record(&f.tape, 0);
    CHECK(sp_record_capabilities(&record) ==
          (SP_CAN_PRIMAL | SP_CAN_DUAL | SP_CAN_FARKAS | SP_CAN_RAY));
    CHECK(round_trip(&f, kind, &p, -1, false) == 0 && !f.failed);
    if (kind == SPRUCE_PRIMAL_DUAL)
        CHECK(fabs(affine ? f.out.az[c->slot] : f.out.z[c->slot]) <= 1e-12);
    fixture_close(&f);
    return 0;
}

static int every_section(void)
{
    const int32_t count = (int32_t) (sizeof(sections) / sizeof(sections[0]));
    for (int32_t k = 0; k < count; ++k)
        for (int32_t affine = 0; affine < 2; ++affine)
            for (int32_t t = 0; t < 2; ++t)
                if (section_case(&sections[k], affine,
                                 t ? SPRUCE_PRIMAL_DUAL : SPRUCE_PRIMAL) != 0)
                {
                    fprintf(stderr, "  section %s (%s)\n", sections[k].name,
                            affine ? "affine" : "direct");
                    return 1;
                }
    return 0;
}

/* A section refuses a coordinate whose zero section is not a cone (SOC t), a row
 * with a side not exactly 0, the same coordinate twice, and a row of G with h_r !=
 * 0; STRUCTURAL on t collapses the cone, moving that row to A as 0 = -h_r. */
static int section_rejects(void)
{
    Fixture f;
    const double A[] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double rl[] = {0, 0, 0}, ru[] = {0, 1e-300, 0};
    conic_init(&f.t, 3, 3, A, rl, ru);
    const SpruceCone cone = conic_cone(SPRUCE_SOC, 3, 0, 0);
    const int32_t index[] = {0, 1, 2};
    conic_direct(&f.t, 1, &cone, index);
    CHECK(fixture_open(&f) == 0);
    for (int32_t i = 0; i < 2; ++i)
    {
        const SpConeProof proof = {SP_RESTRICT_SECTION, i, SP_LOWER, 0, NULL};
        CHECK(sp_restrict_cone(f.ws, 0, &proof) == SP_REJECTED);
    }
    const int32_t both[] = {2, 2};
    const SpConeProof twice = {SP_RESTRICT_SECTION, -1, SP_LOWER, 2, both};
    CHECK(sp_restrict_cone(f.ws, 0, &twice) == SP_REJECTED && f.tape.count == 0);
    fixture_close(&f);

    const double G[9] = {0};
    const double h[] = {0, 1e-300, 0};
    conic_init(&f.t, 0, 3, NULL, NULL, NULL);
    conic_affine(&f.t, 3, G, h, 1, &cone);
    CHECK(fixture_open(&f) == 0);
    const SpConeProof first = {SP_RESTRICT_SECTION, 1, SP_LOWER, 0, NULL};
    CHECK(sp_restrict_cone(f.ws, 0, &first) == SP_REJECTED);
    const SpConeProof t0 = {SP_RESTRICT_SECTION, 0, SP_LOWER, 0, NULL};
    CHECK(sp_restrict_cone(f.ws, 0, &t0) == SP_REJECTED && f.tape.count == 0);
    const SpConeProof collapse = {SP_RESTRICT_STRUCTURAL, 0, SP_LOWER, 0, NULL};
    CHECK(sp_restrict_cone(f.ws, 0, &collapse) == SP_OK && sp_ws_check(f.ws));
    CHECK(f.ws->m == 1 && f.ws->row_lo[0] == -1e-300 && sp_ws_row_len(f.ws, 0) == 0);
    fixture_close(&f);
    return 0;
}

/* ---- Empty coordinates --------------------------------------------------- */

typedef struct
{
    const char *name;
    SpruceConeType type;
    int32_t dim, order;
    double alpha;
    bool empty[6]; /* coordinates in no row, of cost 0 */
    double x[6], S[6];
    int32_t kept;
} EmptyCase;

static const EmptyCase empties[] = {
    {"soc tail", SPRUCE_SOC, 3, 0, 0, {0, 0, 1}, {1, 1, 0}, {1, -1, 0}, 2},
    {"rsoc tail",
     SPRUCE_RSOC,
     4,
     0,
     0,
     {0, 0, 0, 1},
     {1, 0.5, 1, 0},
     {0.5, 1, -1, 0},
     3},
    {"rsoc to orthant", SPRUCE_RSOC, 3, 0, 0, {0, 0, 1}, {1, 2, 0}, {0, 0, 0}, 0},
    {"psd index",
     SPRUCE_PSD,
     6,
     3,
     0,
     {0, 0, 0, 1, 1, 1},
     {1, 0.5 * R2, 1, 0, 0, 0},
     {0},
     3},
    {"psd to orthant", SPRUCE_PSD, 3, 2, 0, {0, 1, 1}, {2, 0, 0}, {0}, 0},
    {"pow z", SPRUCE_POW, 3, 0, 0.35, {0, 0, 1}, {1, 2, 0}, {0, 0, 0}, 0},
};

/* The coordinates that are not empty in l'x + x_f = rhs, the planted point there. */
static int empty_case(const EmptyCase *c, SpruceRecovery kind)
{
    Fixture f;
    Point p;
    memset(&p, 0, sizeof(p));
    const int32_t d = c->dim, n = d + 1;
    double A[C_MAX] = {0}, rhs = 0.3;
    for (int32_t s = 0; s < d; ++s)
    {
        p.x[s] = c->x[s];
        p.z[s] = -c->S[s];
        if (c->empty[s]) continue;
        A[s] = link_weight(s);
        rhs += link_weight(s) * c->x[s];
    }
    A[d] = 1.0;
    p.x[d] = 0.3, p.y[0] = 0.7;
    const double rl[] = {rhs}, ru[] = {rhs};
    conic_init(&f.t, 1, n, A, rl, ru);
    const SpruceCone cone = conic_cone(c->type, d, c->order, c->alpha);
    const int32_t index[] = {0, 1, 2, 3, 4, 5};
    conic_direct(&f.t, 1, &cone, index);
    conic_plant_costs(&f.t, &p);
    CHECK(fixture_open(&f) == 0);
    const SpConeProof proof = {SP_RESTRICT_EMPTY, -1, SP_LOWER, 0, NULL};
    CHECK(sp_restrict_cone(f.ws, 0, &proof) == SP_OK && sp_ws_check(f.ws));
    CHECK(c->kept == 0 ? !f.ws->cones.cone[0].live
                       : f.ws->cones.cone[0].dim == c->kept);
    for (int32_t s = 0; s < d; ++s) CHECK(sp_ws_col_live(f.ws, s) == !c->empty[s]);
    CHECK(round_trip(&f, kind, &p, -1, false) == 0 && !f.failed);
    for (int32_t s = 0; s < d; ++s)
        if (c->empty[s]) CHECK(f.out.x[s] == 0.0);
    fixture_close(&f);
    return 0;
}

/* The whole cone: every coordinate empty, its cost in K* (EMPTY, at 0, on the
 * boundary of K* too) or certified outside it (unbounded if feasible). */
static int empty_cones(void)
{
    const int32_t count = (int32_t) (sizeof(empties) / sizeof(empties[0]));
    for (int32_t k = 0; k < count; ++k)
        for (int32_t t = 0; t < 2; ++t)
            if (empty_case(&empties[k], t ? SPRUCE_PRIMAL_DUAL : SPRUCE_PRIMAL) != 0)
            {
                fprintf(stderr, "  empty %s\n", empties[k].name);
                return 1;
            }
    const double costs[][3] = {{1, 0.5, -0.5}, {0, 1, 0}, {1, 1, 0}};
    for (int32_t t = 0; t < 3; ++t)
    {
        Fixture f;
        conic_init(&f.t, 0, 3, NULL, NULL, NULL);
        memcpy(f.t.c, costs[t], sizeof(costs[t]));
        const SpruceCone cone = conic_cone(SPRUCE_SOC, 3, 0, 0);
        const int32_t index[] = {0, 1, 2};
        conic_direct(&f.t, 1, &cone, index);
        CHECK(fixture_open(&f) == 0);
        const SpConeProof proof = {SP_RESTRICT_EMPTY, -1, SP_LOWER, 0, NULL};
        if (t == 1)
        {
            CHECK(sp_prove_unbounded_cone(f.ws, 0) == SP_UNBOUNDED);
            CHECK(sp_restrict_cone(f.ws, 0, &proof) == SP_REJECTED);
        }
        else
        {
            CHECK(sp_prove_unbounded_cone(f.ws, 0) == SP_REJECTED);
            CHECK(sp_restrict_cone(f.ws, 0, &proof) == SP_OK &&
                  f.ws->live_cols == 0);
            Point p;
            memset(&p, 0, sizeof(p));
            for (int32_t s = 0; s < 3; ++s) p.z[s] = -costs[t][s];
            CHECK(round_trip(&f, SPRUCE_PRIMAL_DUAL, &p, -1, false) == 0 &&
                  !f.failed);
        }
        fixture_close(&f);
    }
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(every_face, failures);
    RUN(repair_fails, failures);
    RUN(psd_repair_fails, failures);
    RUN(rows_together, failures);
    RUN(exposed_rejects, failures);
    RUN(two_cones, failures);
    RUN(every_section, failures);
    RUN(section_rejects, failures);
    RUN(empty_cones, failures);
    return failures != 0;
}
