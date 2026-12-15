/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* split_cone round trips (design §7): PSD cones, direct (cross coordinates held at
 * zero by rows of one entry) and affine (identically zero rows of G), into blocks of
 * order two or more and orthant coordinates, in PRIMAL, PRIMAL_DUAL, FARKAS and RAY;
 * what does not split. And the conic rules end to end through the public API: the
 * faces a forcing row exposes, with standard multipliers by the repair or
 * PREFOS_NUMERICAL where none exists, empty cones, zero affine coordinates and
 * splits. */

#include "conic_fixture.h"
#include "schedule/first_lines.h"
#include "schedule/rule.h"

#define R2 1.4142135623730951

extern const PfRule pf_rule_empty_cones;

/* ---- split_cone ---------------------------------------------------------- */

/* PSD order 4, slots X00 0, X10 1, X11 2, X20 3, X21 4, X22 5, X30 6, X31 7, X32 8,
 * X33 9. A split case: the cross slots held at zero, and a planted X and S,
 * block-diagonal on the blocks. */
typedef struct
{
    const char *name;
    int32_t order;
    bool cross[10];
    double x[10], S[10];
    int32_t blocks; /* cones after the split */
    int32_t dim;    /* their coordinates */
} SplitCase;

static const SplitCase splits[] = {
    /* {0, 2} and {1}: X11 an orthant coordinate */
    {"order 3, a block and a scalar",
     3,
     {0, 1, 0, 0, 1, 0},
     {1, 0, 2, R2, 0, 1},
     {1, 0, 0, -R2, 0, 1},
     1,
     3},
    /* {0, 1} and {2, 3} */
    {"order 4, two blocks",
     4,
     {0, 0, 0, 1, 1, 0, 1, 1, 0, 0},
     {1, R2, 1, 0, 0, 2, 0, 0, R2, 1},
     {1, -R2, 1, 0, 0, 0, 0, 0, 0, 0},
     2,
     6},
    /* {0} and {1}: the cone goes */
    {"order 2, scalars", 2, {0, 1, 0}, {1, 0, 2}, {0, 0, 0}, 0, 0},
};

static double link_weight(int32_t s)
{
    return 0.5 + 0.25 * s;
}

/* Direct: the cone's coordinates and a free column f; a row 2 x_s = 0 per cross
 * slot, then (PRIMAL_DUAL, PRIMAL) l'x + x_f = rhs, (FARKAS) the trace of the
 * first block <= -1, (RAY) the cost -1 on x_f. Affine: a column w_s per slot off
 * the cross ones, g_s = w_s + 0.5 (FARKAS 0), empty rows of h 0 at the cross ones,
 * and the same last row over the w. */
static void split_model(Conic *t, const SplitCase *c, bool affine,
                        PreFOSRecovery kind, Point *p)
{
    const int32_t d = c->order * (c->order + 1) / 2;
    int32_t w[10], n = 0, m = 0;
    for (int32_t s = 0; s < d; ++s) w[s] = affine && c->cross[s] ? -1 : n++;
    const int32_t f = n++;
    double A[C_MAX * C_MAX] = {0}, rl[C_MAX], ru[C_MAX];
    memset(p, 0, sizeof(*p));
    for (int32_t s = 0; !affine && s < d; ++s)
        if (c->cross[s])
        {
            A[m * n + s] = 2.0;
            rl[m] = ru[m] = 0.0;
            p->y[m++] = kind == PREFOS_FARKAS ? 0.0 : 0.3 + 0.2 * s;
        }
    const double h0 = kind == PREFOS_FARKAS || !affine ? 0.0 : 0.5;
    double rhs = 0.3;
    for (int32_t s = 0; s < d; ++s)
    {
        if (w[s] < 0) continue;
        p->x[w[s]] = c->x[s] - (kind == PREFOS_RAY ? 0.0 : h0);
        rhs += link_weight(s) * p->x[w[s]];
    }
    if (kind == PREFOS_FARKAS)
    {
        /* X00 + X11 (or X00 + X22: the first block's diagonal) <= -1 */
        A[m * n + w[0]] = 1.0;
        A[m * n + w[c->cross[1] ? 5 : 2]] = 1.0;
        rl[m] = -INFINITY, ru[m] = -1.0;
        p->y[m++] = 1.0;
        memset(p->x, 0, sizeof(p->x));
    }
    else if (kind != PREFOS_RAY)
    {
        for (int32_t s = 0; s < d; ++s)
            if (w[s] >= 0) A[m * n + w[s]] = link_weight(s);
        A[m * n + f] = 1.0;
        rl[m] = ru[m] = rhs;
        p->y[m++] = 0.7;
        p->x[f] = 0.3;
    }
    else
        p->x[f] = 1.0;
    conic_init(t, m, n, A, rl, ru);
    const PreFOSCone cone = conic_cone(PREFOS_PSD, d, c->order, 0);
    if (affine)
    {
        double G[C_MAX * C_MAX] = {0}, h[C_MAX] = {0};
        for (int32_t s = 0; s < d; ++s)
        {
            if (w[s] >= 0) G[s * n + w[s]] = 1.0, h[s] = h0;
            p->az[s] = kind == PREFOS_FARKAS ? 0.0 : -c->S[s];
        }
        if (kind == PREFOS_FARKAS)
        {
            p->az[0] = -1.0;
            p->az[c->cross[1] ? 5 : 2] = -1.0;
        }
        conic_affine(t, d, G, h, 1, &cone);
    }
    else
    {
        int32_t index[10];
        for (int32_t s = 0; s < d; ++s)
        {
            index[s] = s;
            p->z[s] = kind == PREFOS_FARKAS ? 0.0 : -c->S[s];
        }
        if (kind == PREFOS_FARKAS)
        {
            p->z[0] = -1.0;
            p->z[c->cross[1] ? 5 : 2] = -1.0;
        }
        conic_direct(t, 1, &cone, index);
    }
    if (kind == PREFOS_PRIMAL_DUAL || kind == PREFOS_PRIMAL) conic_plant_costs(t, p);
    if (kind == PREFOS_RAY) t->c[f] = -1.0;
}

static int split_case(const SplitCase *c, bool affine, PreFOSRecovery kind)
{
    Fixture f;
    Point planted;
    split_model(&f.t, c, affine, kind, &planted);
    CHECK(fixture_open(&f) == 0);
    CHECK(pf_split_cone(f.ws, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(!f.ws->cones.cone[0].live && f.ws->cones.live == c->blocks);
    int32_t dim = 0;
    for (int32_t k = 0; k < f.ws->cones.count; ++k)
        if (f.ws->cones.cone[k].live) dim += f.ws->cones.cone[k].dim;
    CHECK(dim == c->dim);
    CHECK(round_trip(&f, kind, &planted, -1, false) == 0 && !f.failed);
    fixture_close(&f);
    return 0;
}

static int every_split(void)
{
    const PreFOSRecovery kinds[] = {PREFOS_PRIMAL, PREFOS_PRIMAL_DUAL, PREFOS_FARKAS,
                                    PREFOS_RAY};
    const int32_t count = (int32_t) (sizeof(splits) / sizeof(splits[0]));
    for (int32_t k = 0; k < count; ++k)
        for (int32_t affine = 0; affine < 2; ++affine)
            for (int32_t t = 0; t < 4; ++t)
                if ((kinds[t] != PREFOS_FARKAS || splits[k].order > 2) &&
                    split_case(&splits[k], affine, kinds[t]) != 0)
                {
                    fprintf(stderr, "  split %s (%s), recovery %d\n", splits[k].name,
                            affine ? "affine" : "direct", (int) kinds[t]);
                    return 1;
                }
    return 0;
}

/* What does not split: a connected cone; an off-diagonal coordinate in no row (a
 * PSD completion, not a block diagonal); a row of one entry with a side not exactly
 * 0; a row of G with h_r != 0; a cone of another type. */
static int no_split(void)
{
    for (int32_t t = 0; t < 3; ++t)
    {
        Fixture f;
        /* X10 = 0 on rows of one entry; t = 1: X10 in no row; t = 2: side 1e-300 */
        const double A[] = {0, 1, 0};
        const double rl[] = {0}, ru[] = {t == 2 ? 1e-300 : 0.0};
        conic_init(&f.t, t == 1 ? 0 : 1, 3, A, rl, ru);
        const PreFOSCone cone = conic_cone(PREFOS_PSD, 3, 2, 0);
        const int32_t index[] = {0, 1, 2};
        conic_direct(&f.t, 1, &cone, index);
        CHECK(fixture_open(&f) == 0);
        CHECK((pf_split_cone(f.ws, 0) == PF_OK) == (t == 0));
        CHECK(pf_ws_check(f.ws) && f.tape.count == (t == 0));
        fixture_close(&f);
    }
    Fixture f;
    const double G[9] = {0}, h[] = {0, 1e-300, 0};
    conic_init(&f.t, 0, 3, NULL, NULL, NULL);
    const PreFOSCone psd = conic_cone(PREFOS_PSD, 3, 2, 0);
    conic_affine(&f.t, 3, G, h, 1, &psd);
    CHECK(fixture_open(&f) == 0);
    CHECK(pf_split_cone(f.ws, 0) == PF_REJECTED && f.tape.count == 0);
    fixture_close(&f);
    const PreFOSCone soc = conic_cone(PREFOS_SOC, 3, 0, 0);
    conic_init(&f.t, 0, 3, NULL, NULL, NULL);
    conic_affine(&f.t, 3, G, (const double[]){0, 0, 0}, 1, &soc);
    CHECK(fixture_open(&f) == 0);
    CHECK(pf_split_cone(f.ws, 0) == PF_REJECTED);
    fixture_close(&f);
    return 0;
}

/* ---- The rules, through the public API ------------------------------------ */

/* Recovers the empty reduced point of a presolver that removed everything. */
static PreFOSStatus recover_empty(PreFOSPresolver *p, PreFOSRecovery kind,
                                  int face_normals, Point *out)
{
    const PreFOSRequest request = {kind, face_normals, 1e-9};
    const PreFOSPointView in = {NULL, NULL, NULL, NULL};
    PreFOSPoint point = {out->x, out->y, out->z, out->az};
    memset(out, 0, sizeof(*out));
    return prefos_recover(p, &request, &in, &point);
}

/* min X00 - X11 over PSD order 2 with X11 <= 0: the row exposes X11 = 0 (X10 = 0),
 * X00 >= 0 is fixed at 0 by its cost. The reduced problem is empty; the standard
 * multipliers come back through the repair, y = 1. */
static int faces_rule(void)
{
    Conic t;
    const double A[] = {0, 0, 1}, rl[] = {-INFINITY}, ru[] = {0};
    conic_init(&t, 1, 3, A, rl, ru);
    t.c[0] = 1.0, t.c[2] = -1.0;
    const PreFOSCone cone = conic_cone(PREFOS_PSD, 3, 2, 0);
    const int32_t index[] = {0, 1, 2};
    conic_direct(&t, 1, &cone, index);
    PreFOSPresolver *p = NULL;
    CHECK(prefos_create(&t.p, NULL, &p) == PREFOS_OK);
    CHECK(prefos_presolve(p) == PREFOS_OK);
    double v;
    CHECK(prefos_stat(p, "cone_faces.steps", &v) == PREFOS_OK && v == 1.0);
    CHECK(prefos_stat(p, "reduced_columns", &v) == PREFOS_OK && v == 0.0);
    CHECK(prefos_stat(p, "reduced_cones", &v) == PREFOS_OK && v == 0.0);
    Point out;
    CHECK(recover_empty(p, PREFOS_PRIMAL_DUAL, 0, &out) == PREFOS_OK);
    CHECK(fabs(out.y[0] - 1.0) <= 1e-12);
    PreFOSResiduals r;
    CHECK(point_passes(&t.p, PREFOS_PRIMAL_DUAL, &out, &r));
    /* face normals: the normal of the face, y = 0 */
    CHECK(recover_empty(p, PREFOS_PRIMAL_DUAL, 1, &out) == PREFOS_OK &&
          out.y[0] == 0.0);
    /* the face list names X10 and X11, not X00, which left as an orthant; the
     * face-aware audit passes the face normals that the plain one fails */
    int32_t count;
    const PreFOSFace *faces;
    CHECK(prefos_faces(p, &count, &faces) == PREFOS_OK && count == 1);
    CHECK(faces[0].affine == 0 && faces[0].cone == 0 && faces[0].n_zero == 2 &&
          faces[0].zero[0] == 1 && faces[0].zero[1] == 2);
    const PreFOSPointView view = {out.x, out.y, out.z, out.az};
    CHECK(prefos_evaluate(&t.p, PREFOS_PRIMAL_DUAL, &view, &r) == PREFOS_OK &&
          r.dual_cone_residual > 1e-3);
    CHECK(prefos_evaluate_faces(&t.p, PREFOS_PRIMAL_DUAL, &view, count, faces, &r) ==
              PREFOS_OK &&
          conic_passes(PREFOS_PRIMAL_DUAL, &r));
    prefos_free(p);
    /* proper_faces 0 keeps the face */
    PreFOSOptions *o = prefos_options_create(PREFOS_PRESET_IPM);
    CHECK(prefos_options_set(o, "proper_faces", 0.0) == PREFOS_OK);
    CHECK(prefos_create(&t.p, o, &p) == PREFOS_OK &&
          prefos_presolve(p) == PREFOS_OK);
    CHECK(prefos_stat(p, "reduced_cones", &v) == PREFOS_OK && v == 1.0);
    prefos_free(p);
    prefos_options_free(o);
    return 0;
}

/* The diagonal rows X_ii <= 0 of a PSD cone of order 3, each a proper face alone,
 * plan one restriction together: a collapse, whose multipliers recover exactly
 * (one by one, the last face's repair can fail where this one cannot). */
static int faces_together(void)
{
    Conic t;
    double A[4 * 7] = {0};
    const double rl[] = {-INFINITY, -INFINITY, -INFINITY, 1};
    const double ru[] = {0, 0, 0, 1};
    const int32_t diagonal[] = {0, 2, 5};
    for (int32_t r = 0; r < 3; ++r) A[r * 7 + diagonal[r]] = 1.0;
    for (int32_t s = 0; s < 7; ++s) A[3 * 7 + s] = s == 6 ? 1.0 : 0.5;
    conic_init(&t, 4, 7, A, rl, ru);
    for (int32_t s = 0; s < 6; ++s) t.c[s] = s == 1 || s == 4 ? R2 : -1.0;
    const PreFOSCone cone = conic_cone(PREFOS_PSD, 6, 3, 0);
    const int32_t index[] = {0, 1, 2, 3, 4, 5};
    conic_direct(&t, 1, &cone, index);
    PreFOSPresolver *p = NULL;
    CHECK(prefos_create(&t.p, NULL, &p) == PREFOS_OK);
    CHECK(prefos_presolve(p) == PREFOS_OK);
    double v;
    CHECK(prefos_stat(p, "cone_faces.steps", &v) == PREFOS_OK && v == 1.0);
    CHECK(prefos_stat(p, "reduced_cones", &v) == PREFOS_OK && v == 0.0);
    CHECK(prefos_stat(p, "reduced_columns", &v) == PREFOS_OK && v == 0.0);
    Point out;
    CHECK(recover_empty(p, PREFOS_PRIMAL_DUAL, 0, &out) == PREFOS_OK);
    PreFOSResiduals r;
    CHECK(point_passes(&t.p, PREFOS_PRIMAL_DUAL, &out, &r));
    int32_t count;
    const PreFOSFace *faces;
    CHECK(prefos_faces(p, &count, &faces) == PREFOS_OK && count == 0);
    prefos_free(p);
    return 0;
}

/* min x1 over RSOC (u, v, x1, x2), u <= 0, v = 1: no multiplier is attained; a
 * standard request returns PREFOS_NUMERICAL, primal and face normals succeed. */
static int numerical(void)
{
    Conic t;
    const double A[] = {1, 0, 0, 0, 0, 1, 0, 0};
    const double rl[] = {-INFINITY, 1}, ru[] = {0, 1};
    conic_init(&t, 2, 4, A, rl, ru);
    t.c[2] = 1.0;
    const PreFOSCone cone = conic_cone(PREFOS_RSOC, 4, 0, 0);
    const int32_t index[] = {0, 1, 2, 3};
    conic_direct(&t, 1, &cone, index);
    PreFOSPresolver *p = NULL;
    CHECK(prefos_create(&t.p, NULL, &p) == PREFOS_OK);
    CHECK(prefos_presolve(p) == PREFOS_OK);
    double v;
    CHECK(prefos_stat(p, "reduced_columns", &v) == PREFOS_OK && v == 0.0);
    Point out;
    CHECK(recover_empty(p, PREFOS_PRIMAL_DUAL, 0, &out) == PREFOS_NUMERICAL);
    CHECK(recover_empty(p, PREFOS_PRIMAL, 0, &out) == PREFOS_OK);
    CHECK(out.x[1] == 1.0 && out.x[0] == 0.0 && out.x[2] == 0.0);
    CHECK(recover_empty(p, PREFOS_PRIMAL_DUAL, 1, &out) == PREFOS_OK);
    int32_t count;
    const PreFOSFace *faces;
    CHECK(prefos_faces(p, &count, &faces) == PREFOS_OK && count == 1 &&
          faces[0].n_zero == 2 && faces[0].zero[0] == 0 && faces[0].zero[1] == 2);
    prefos_free(p);
    return 0;
}

/* Empty cones: an SOC in no row whose cost lies in K* goes at 0; one whose cost
 * does not proves the problem unbounded if feasible. */
static int empty_cones_rule(void)
{
    const double costs[][3] = {{1, 0.5, 0}, {0, 1, 0}};
    for (int32_t t = 0; t < 2; ++t)
    {
        Conic c;
        conic_init(&c, 0, 3, NULL, NULL, NULL);
        memcpy(c.c, costs[t], sizeof(costs[t]));
        const PreFOSCone cone = conic_cone(PREFOS_SOC, 3, 0, 0);
        const int32_t index[] = {0, 1, 2};
        conic_direct(&c, 1, &cone, index);
        PreFOSPresolver *p = NULL;
        CHECK(prefos_create(&c.p, NULL, &p) == PREFOS_OK);
        CHECK(prefos_presolve(p) ==
              (t == 0 ? PREFOS_OK : PREFOS_UNBOUNDED_OR_INFEASIBLE));
        if (t == 0)
        {
            Point out;
            PreFOSResiduals r;
            CHECK(recover_empty(p, PREFOS_PRIMAL_DUAL, 0, &out) == PREFOS_OK);
            CHECK(point_passes(&c.p, PREFOS_PRIMAL_DUAL, &out, &r));
        }
        prefos_free(p);
    }
    return 0;
}

/* Zero affine coordinates: G = (0, x0 + 1, x1) in an SOC, the t row identically
 * zero: the cone collapses and its other rows become x0 = -1, x1 = 0. With h_t =
 * -1 instead, t is the constant -1: infeasible. */
static int zero_affine_rule(void)
{
    for (int32_t t = 0; t < 2; ++t)
    {
        Conic c;
        conic_init(&c, 0, 2, NULL, NULL, NULL);
        c.c[0] = 1.0;
        const double G[] = {0, 0, 1, 0, 0, 1}, h[] = {t == 0 ? 0.0 : -1.0, 1, 0};
        const PreFOSCone cone = conic_cone(PREFOS_SOC, 3, 0, 0);
        conic_affine(&c, 3, G, h, 1, &cone);
        PreFOSPresolver *p = NULL;
        CHECK(prefos_create(&c.p, NULL, &p) == PREFOS_OK);
        CHECK(prefos_presolve(p) == (t == 0 ? PREFOS_OK : PREFOS_INFEASIBLE));
        if (t == 0)
        {
            double v;
            CHECK(prefos_stat(p, "zero_affine.steps", &v) == PREFOS_OK && v == 1.0);
            CHECK(prefos_stat(p, "reduced_affine_dimension", &v) == PREFOS_OK &&
                  v == 0.0);
            int32_t count = -1;
            const PreFOSFace *faces;
            CHECK(prefos_faces(p, &count, &faces) == PREFOS_OK && count == 0);
            Point out;
            PreFOSResiduals r;
            CHECK(recover_empty(p, PREFOS_PRIMAL_DUAL, 0, &out) == PREFOS_OK);
            CHECK(out.x[0] == -1.0 && out.x[1] == 0.0);
            CHECK(point_passes(&c.p, PREFOS_PRIMAL_DUAL, &out, &r));
        }
        prefos_free(p);
    }
    return 0;
}

/* The split rule: the affine PSD of order 4 with zero cross rows splits into two
 * blocks of order 2; v1's affine PSD decomposition case (four columns, diagonal
 * rows x_i, h of X10 and X32 at 1/4). */
static int split_rule(void)
{
    Conic c;
    conic_init(&c, 0, 4, NULL, NULL, NULL);
    for (int32_t j = 0; j < 4; ++j) c.c[j] = 1.0;
    double G[10 * 4] = {0}, h[10] = {0};
    G[0 * 4 + 0] = 1, G[2 * 4 + 1] = 1, G[5 * 4 + 2] = 1, G[9 * 4 + 3] = 1;
    h[1] = h[8] = 0.25 * R2;
    const PreFOSCone cone = conic_cone(PREFOS_PSD, 10, 4, 0);
    conic_affine(&c, 10, G, h, 1, &cone);
    double Q[16] = {0};
    for (int32_t j = 0; j < 4; ++j) Q[j * 4 + j] = 1.0;
    conic_quadratic(&c, Q);
    PreFOSPresolver *p = NULL;
    CHECK(prefos_create(&c.p, NULL, &p) == PREFOS_OK);
    CHECK(prefos_presolve(p) == PREFOS_OK);
    double v;
    CHECK(prefos_stat(p, "psd_split.steps", &v) == PREFOS_OK && v == 1.0);
    CHECK(prefos_stat(p, "reduced_affine_cones", &v) == PREFOS_OK && v == 2.0);
    CHECK(prefos_stat(p, "reduced_affine_dimension", &v) == PREFOS_OK && v == 6.0);
    prefos_free(p);
    return 0;
}

/* Nothing conic runs on an LP: the rules are skipped, and statistics read 0. */
static int lp_untouched(void)
{
    Conic c;
    const double A[] = {1, 1}, rl[] = {0}, ru[] = {0};
    conic_init(&c, 1, 2, A, rl, ru);
    c.col_lo[0] = c.col_lo[1] = 0.0;
    PreFOSPresolver *p = NULL;
    CHECK(prefos_create(&c.p, NULL, &p) == PREFOS_OK);
    CHECK(prefos_presolve(p) == PREFOS_OK);
    const char *keys[] = {"empty_cones.calls", "zero_affine.calls",
                          "cone_faces.calls", "psd_split.calls"};
    for (int32_t k = 0; k < 4; ++k)
    {
        double v;
        CHECK(prefos_stat(p, keys[k], &v) == PREFOS_OK && v == 0.0);
    }
    prefos_free(p);
    return 0;
}

/* ---- First runs ---------------------------------------------------------- */

static bool listed_ids(const PfIntVec *v, const int32_t *ids, int64_t count)
{
    if (v->count != count) return false;
    for (int64_t k = 0; k < count; ++k)
        if (v->data[k] != ids[k]) return false;
    return true;
}

/* The lines of first runs (design §9). PSD order 2 on x0..x2 (X00, X10, X11), x3
 * and x4 free:
 *   row 0:  x0 + x3 = 1        row 1:  2 x1 = 0
 * X11 is an empty coordinate, left out; x4, empty but in no cone, is not. The split
 * makes X00 and X11 orthant coordinates and takes X10 with row 1: X11 is released
 * and joins, X10 and row 1 leave. */
static int first_lines(void)
{
    Fixture f;
    const double A[] = {1, 0, 0, 1, 0, 0, 2, 0, 0, 0}, rl[] = {1, 0}, ru[] = {1, 0};
    conic_init(&f.t, 2, 5, A, rl, ru);
    const PreFOSCone cone = conic_cone(PREFOS_PSD, 3, 2, 0);
    const int32_t index[] = {0, 1, 2};
    conic_direct(&f.t, 1, &cone, index);
    CHECK(fixture_open(&f) == 0);
    PfFirstLines lines;
    memset(&lines, 0, sizeof(lines));
    CHECK(pf_first_rows(&lines, f.ws) == PF_OK &&
          pf_first_cols(&lines, f.ws) == PF_OK);
    const int32_t rows[] = {0, 1}, cols[] = {0, 1, 3, 4};
    CHECK(listed_ids(&lines.rows, rows, 2) && listed_ids(&lines.cols, cols, 4));
    CHECK(pf_split_cone(f.ws, 0) == PF_OK && pf_ws_check(f.ws));
    CHECK(!f.ws->cones.cone[0].live && !pf_ws_col_live(f.ws, 1));
    CHECK(pf_first_rows(&lines, f.ws) == PF_OK &&
          pf_first_cols(&lines, f.ws) == PF_OK);
    const int32_t rows_after[] = {0}, cols_after[] = {0, 2, 3, 4};
    CHECK(listed_ids(&lines.rows, rows_after, 1) &&
          listed_ids(&lines.cols, cols_after, 4));
    CHECK(pf_first_cols(&lines, f.ws) == PF_OK &&
          listed_ids(&lines.cols, cols_after, 4));
    pf_first_lines_free(&lines);
    fixture_close(&f);
    return 0;
}

/* The steps empty_cones proposes, as (kind, cone), on the given candidates. */
static int64_t empty_cone_steps(Fixture *f, bool first, const int32_t *cols,
                                int64_t n_cols, const int32_t *cones,
                                int64_t n_cones, int32_t *steps)
{
    PfOptions options;
    pf_options_preset(&options, PREFOS_PRESET_IPM);
    PfPlans plans = {0};
    PfRuleState *state = NULL;
    const PfContext ctx = {.ws = f->ws,
                           .options = &options,
                           .cols = cols,
                           .n_cols = n_cols,
                           .plans = &plans,
                           .state = &state,
                           .cones = cones,
                           .n_cones = n_cones,
                           .first = first};
    pf_rule_empty_cones.find(&ctx);
    int64_t count = plans.failed ? -1 : plans.n_steps;
    for (int64_t s = 0; s < count; ++s)
    {
        steps[2 * s] = (int32_t) plans.steps[s].kind;
        steps[2 * s + 1] = plans.steps[s].a;
    }
    if (state) state->release(state);
    pf_plans_free(&plans);
    return count;
}

/* The first run of empty_cones reads the cones, not the empty coordinates left out
 * of its columns, and proposes what candidates in increasing order would, in their
 * order: cone 1 (an empty SOC tail, x2) before cone 0 (all of x4..x6 empty, its
 * cost in K*), then nothing for cone 2, whose coordinates are all in a row.
 *   row 0:  x0 + x1 + x3 + x7 + x8 + x9 = 1 */
static int empty_cones_first(void)
{
    Fixture f;
    double A[10] = {0};
    A[0] = A[1] = A[3] = A[7] = A[8] = A[9] = 1;
    const double rl[] = {1}, ru[] = {1};
    conic_init(&f.t, 1, 10, A, rl, ru);
    f.t.c[4] = 1.0, f.t.c[5] = 0.5;
    const PreFOSCone cones[] = {conic_cone(PREFOS_SOC, 3, 0, 0),
                                conic_cone(PREFOS_SOC, 3, 0, 0),
                                conic_cone(PREFOS_SOC, 3, 0, 0)};
    const int32_t index[] = {4, 5, 6, 0, 1, 2, 7, 8, 9};
    conic_direct(&f.t, 3, cones, index);
    CHECK(fixture_open(&f) == 0);
    PfFirstLines lines;
    memset(&lines, 0, sizeof(lines));
    CHECK(pf_first_cols(&lines, f.ws) == PF_OK);
    const int32_t handed[] = {0, 1, 3, 7, 8, 9};
    CHECK(listed_ids(&lines.cols, handed, 6));
    const int32_t every[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, all_cones[] = {0, 1, 2};
    int32_t first[8], later[8];
    const int64_t count = empty_cone_steps(&f, true, lines.cols.data,
                                           lines.cols.count, all_cones, 3, first);
    CHECK(count == 2 && empty_cone_steps(&f, false, every, 10, NULL, 0, later) == 2);
    CHECK(memcmp(first, later, sizeof(int32_t) * 4) == 0);
    CHECK(first[0] == PF_STEP_RESTRICT_CONE && first[1] == 1);
    CHECK(first[2] == PF_STEP_RESTRICT_CONE && first[3] == 0);
    pf_first_lines_free(&lines);
    fixture_close(&f);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(every_split, failures);
    RUN(no_split, failures);
    RUN(faces_rule, failures);
    RUN(faces_together, failures);
    RUN(numerical, failures);
    RUN(empty_cones_rule, failures);
    RUN(zero_affine_rule, failures);
    RUN(split_rule, failures);
    RUN(lp_untouched, failures);
    RUN(first_lines, failures);
    RUN(empty_cones_first, failures);
    return failures != 0;
}
