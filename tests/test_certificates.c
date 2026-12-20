/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Certificates, rays and faces through the public API (design §10, §14).
 *
 * - FARKAS and RAY through cones and their multipliers, end to end: hand models
 *   with direct and affine cones go through spruce_presolve with a few rules (the
 *   others switched off, so that the reduced problem is known), a certificate or
 *   ray of the reduced problem is written by hand in its numbering, found through
 *   spruce_reduced_indices and spruce_reduced_affine_indices, and the recovered
 *   one must pass spruce_evaluate on the input and the checks of certificates.h,
 *   with the support value or the slope it had.
 * - The face list: records of restrict_cone built by hand on the part every form
 *   shares are placed in the input's cones, and normals of their faces pass
 *   spruce_evaluate_faces where they fail spruce_evaluate.
 * - The statistics of design §13 and the map of the rows of G. */

#include "certificates.h"
#include "core/model.h"
#include "core/workspace.h"
#include "primitives/tape.h"
#include "recover/faces.h"
#include "test.h"

#include <stdlib.h>

#define EXACT 1e-12

/* ---- Problems with cones ------------------------------------------------------ */

typedef struct
{
    int64_t a_start[T_MAX + 1], g_start[T_MAX + 1];
    int32_t a_col[T_MAX * T_MAX], g_col[T_MAX * T_MAX];
    double a_val[T_MAX * T_MAX], g_val[T_MAX * T_MAX];
    double row_lo[T_MAX], row_hi[T_MAX], col_lo[T_MAX], col_hi[T_MAX], c[T_MAX];
    double h[T_MAX];
    int32_t index[T_MAX];
    SpruceCone cones[4], affine[4];
    SpruceProblem p;
} Model;

static void model_linear(Model *t, int32_t m, int32_t n, const double *A,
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

static void model_affine(Model *t, int32_t rows, const double *G, const double *h,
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

/* Direct cones over consecutive columns from `first` on, in the order given. */
static void model_direct(Model *t, int32_t first, int32_t count,
                         const SpruceCone *cones)
{
    for (int32_t j = 0; j < T_MAX; ++j) t->index[j] = j;
    memcpy(t->cones, cones, (size_t) count * sizeof(SpruceCone));
    for (int32_t k = 0, at = first; k < count; at += t->cones[k++].dim)
        t->cones[k].index = t->index + at;
    t->p.n_cones = count;
    t->p.cones = t->cones;
}

static SpruceCone cone(SpruceConeType type, int32_t dim, int32_t order, double alpha)
{
    SpruceCone k;
    memset(&k, 0, sizeof(k));
    k.type = type;
    k.dim = dim;
    k.order = order;
    k.alpha = alpha;
    return k;
}

/* ---- Presolve with chosen rules -------------------------------------------------
 */

/* Every rule switch of design §13, the conic ones included where the library has
 * them: all are switched off but those a case names, so that the reduced problem is
 * the one the case writes its certificate for. */
static const char *const rule_switches[] = {
    "rule_fixed_columns",       "rule_empty_rows",
    "rule_empty_columns",       "rule_singleton_rows",
    "rule_singleton_columns",   "rule_singleton_inequalities",
    "rule_doubleton_equations", "rule_dual_fixing",
    "rule_propagation",         "rule_redundant_rows",
    "rule_parallel_rows",       "rule_parallel_columns",
    "rule_elimination",         "rule_block_elimination",
    "rule_projection",          "rule_empty_cones",
    "rule_zero_affine",         "rule_cone_faces",
    "rule_cone_envelopes",      "rule_psd_split",
    "remove_dependent_rows",    "relax_bounds",
    "expose_new_bounds"};

static SprucePresolver *presolve_with(const SpruceProblem *problem,
                                      const char *rule_a, const char *rule_b)
{
    SpruceOptions *options = spruce_options_create(SPRUCE_PRESET_IPM);
    SprucePresolver *presolver = NULL;
    if (!options) return NULL;
    for (size_t k = 0; k < sizeof(rule_switches) / sizeof(rule_switches[0]); ++k)
        spruce_options_set(options, rule_switches[k],
                           0.0); /* absent keys: no rule */
    const bool chosen =
        (!rule_a || spruce_options_set(options, rule_a, 1.0) == SPRUCE_OK) &&
        (!rule_b || spruce_options_set(options, rule_b, 1.0) == SPRUCE_OK);
    if (chosen && spruce_create(problem, options, &presolver) == SPRUCE_OK &&
        spruce_presolve(presolver) != SPRUCE_OK)
    {
        spruce_free(presolver);
        presolver = NULL;
    }
    spruce_options_free(options);
    return chosen ? presolver : NULL;
}

/* The reduced problem and where its lines come from. */
typedef struct
{
    const SpruceProblem *p;
    const int32_t *cols, *rows, *affine_rows;
} Reduced;

static int reduced_of(SprucePresolver *presolver, Reduced *r)
{
    r->p = spruce_reduced(presolver);
    CHECK(r->p != NULL);
    CHECK(spruce_reduced_indices(presolver, &r->cols, &r->rows) == SPRUCE_OK);
    CHECK(spruce_reduced_affine_indices(presolver, &r->affine_rows) == SPRUCE_OK);
    return 0;
}

/* The reduced index of input column, row or row of G `x` (-1 for the generated
 * rows of A), or -2 when no reduced line comes from it. */
static int32_t find(const int32_t *map, int32_t count, int32_t x)
{
    for (int32_t k = 0; k < count; ++k)
        if (map[k] == x) return k;
    return -2;
}

/* The certificate of the reduced problem passes there, and the recovered one passes
 * on the input, by spruce_evaluate and by certificates.h, with the same support
 * value. */
static int farkas_round_trip(const Model *t, SprucePresolver *presolver,
                             const Reduced *r, const double *y, const double *z,
                             const double *affine_z, double expected_support)
{
    SpruceResiduals measures;
    const SprucePointView reduced = {NULL, y, z, affine_z};
    CHECK(spruce_evaluate(r->p, SPRUCE_FARKAS, &reduced, &measures) == SPRUCE_OK);
    CHECK(measures.dual_residual <= EXACT && measures.dual_cone_residual <= EXACT);
    CHECK(measures.certificate_value < -1e-3);
    CHECK(fabs(test_conic_support(r->p, y, z, affine_z) - expected_support) <=
          EXACT);

    double oy[T_MAX], oz[T_MAX], oaz[T_MAX];
    const SpruceRequest request = {SPRUCE_FARKAS, 0, 1e-9};
    SprucePoint out = {NULL, oy, oz, oaz};
    CHECK(spruce_recover(presolver, &request, &reduced, &out) == SPRUCE_OK);
    const SprucePointView original = {NULL, oy, oz, oaz};
    CHECK(spruce_evaluate(&t->p, SPRUCE_FARKAS, &original, &measures) == SPRUCE_OK);
    CHECK(measures.dual_residual <= EXACT && measures.dual_cone_residual <= EXACT);
    CHECK(measures.certificate_value < -1e-3);
    CHECK(test_conic_farkas_residual(&t->p, oy, oz, oaz) <= EXACT);
    CHECK(test_dual_cones(&t->p, oz, oaz, EXACT));
    CHECK(fabs(test_conic_support(&t->p, oy, oz, oaz) - expected_support) <= 1e-10);
    /* face normals change nothing without faces */
    double fy[T_MAX], fz[T_MAX], faz[T_MAX];
    const SpruceRequest faces = {SPRUCE_FARKAS, 1, 1e-9};
    SprucePoint face_out = {NULL, fy, fz, faz};
    CHECK(spruce_recover(presolver, &faces, &reduced, &face_out) == SPRUCE_OK);
    CHECK(memcmp(fy, oy, (size_t) t->p.A.rows * sizeof(double)) == 0);
    CHECK(memcmp(fz, oz, (size_t) t->p.n * sizeof(double)) == 0);
    CHECK(memcmp(faz, oaz, (size_t) t->p.G.rows * sizeof(double)) == 0);
    return 0;
}

/* The ray of the reduced problem passes there, and the recovered one, which must be
 * `expected`, passes on the input with the same slope. */
static int ray_round_trip(const Model *t, SprucePresolver *presolver,
                          const Reduced *r, const double *d, const double *expected)
{
    SpruceResiduals measures;
    double slope_reduced, slope;
    const SprucePointView reduced = {d, NULL, NULL, NULL};
    CHECK(spruce_evaluate(r->p, SPRUCE_RAY, &reduced, &measures) == SPRUCE_OK);
    CHECK(measures.primal_residual <= EXACT && measures.dual_residual <= EXACT);
    CHECK(measures.certificate_value < -1e-3);
    CHECK(test_conic_ray(r->p, d, EXACT, &slope_reduced) <= EXACT);

    double x[T_MAX];
    const SpruceRequest request = {SPRUCE_RAY, 0, 1e-9};
    SprucePoint out = {x, NULL, NULL, NULL};
    CHECK(spruce_recover(presolver, &request, &reduced, &out) == SPRUCE_OK);
    for (int32_t j = 0; j < t->p.n; ++j) CHECK(fabs(x[j] - expected[j]) <= EXACT);
    const SprucePointView original = {x, NULL, NULL, NULL};
    CHECK(spruce_evaluate(&t->p, SPRUCE_RAY, &original, &measures) == SPRUCE_OK);
    CHECK(measures.primal_residual <= EXACT && measures.dual_residual <= EXACT);
    CHECK(measures.certificate_value < -1e-3);
    CHECK(test_conic_ray(&t->p, x, EXACT, &slope) <= EXACT);
    CHECK(fabs(slope - slope_reduced) <= EXACT);
    return 0;
}

/* ---- FARKAS --------------------------------------------------------------------
 */

/* An affine SOC (x3; x2; x1), x3 fixed at 2, x2 = x0 by a doubleton equation, and
 * the orthant x1 - 1 >= 0, which the build moves to A: ||(x0, x1)|| <= 2 meets x0 +
 * x1 >= 5 nowhere. Reduced: a survivor a of {x0, x2} and x1; rows x0 + x1 >= 5 and
 * the generated x1 >= 1; the SOC (2; a; x1). Certificate: y = -1 on the first row,
 * affine_z = (-1.5, 1, 1), support -5 + 3 = -2. Recovery gives x3 its normal 1.5
 * (support +3 on its bounds), r0 its multiplier, and the orthant row of G y = 0. */
static int farkas_soc_affine(void)
{
    const double inf = INFINITY;
    const double A[] = {-1, 0, 1, 0,  /* x2 - x0 = 0 */
                        1,  1, 0, 0}; /* x0 + x1 >= 5 */
    const double rl[] = {0, 5}, ru[] = {0, inf};
    const double cl[] = {-inf, -inf, -inf, 2}, cu[] = {inf, inf, inf, 2};
    const double c[] = {0, 0, 0, 0};
    const double G[] = {0, 0, 0, 1,  /* t = x3 */
                        0, 0, 1, 0,  /* x2 */
                        0, 1, 0, 0,  /* x1 */
                        0, 1, 0, 0}; /* x1 - 1 >= 0 */
    const double h[] = {0, 0, 0, -1};
    const SpruceCone affine[] = {cone(SPRUCE_SOC, 3, 0, 0),
                                 cone(SPRUCE_NONNEGATIVE, 1, 0, 0)};
    Model t;
    model_linear(&t, 2, 4, A, rl, ru, cl, cu, c);
    model_affine(&t, 4, G, h, 2, affine);
    SprucePresolver *presolver =
        presolve_with(&t.p, "rule_fixed_columns", "rule_doubleton_equations");
    CHECK(presolver != NULL);
    Reduced r;
    CHECK(reduced_of(presolver, &r) == 0);
    CHECK(r.p->n == 2 && r.p->A.rows == 2 && r.p->G.rows == 3 && r.p->n_affine == 1);
    const int32_t a =
        find(r.cols, 2, 0) >= 0 ? find(r.cols, 2, 0) : find(r.cols, 2, 2);
    const int32_t x1 = find(r.cols, 2, 1), row = find(r.rows, 2, 1);
    const int32_t moved = find(r.rows, 2, -1);
    CHECK(a >= 0 && x1 >= 0 && row >= 0 && moved >= 0);
    for (int32_t g = 0; g < 3; ++g) CHECK(r.affine_rows[g] == g);
    CHECK(r.p->h[0] == 2.0 && r.p->h[1] == 0.0 && r.p->h[2] == 0.0);
    double y[2] = {0}, z[2] = {0};
    const double affine_z[] = {-1.5, 1.0, 1.0};
    y[row] = -1.0;
    CHECK(farkas_round_trip(&t, presolver, &r, y, z, affine_z, -2.0) == 0);
    /* the orthant row's multiplier is its row's, 0 */
    double oy[T_MAX], oz[T_MAX], oaz[T_MAX];
    const SpruceRequest request = {SPRUCE_FARKAS, 0, 1e-9};
    const SprucePointView in = {NULL, y, z, affine_z};
    SprucePoint out = {NULL, oy, oz, oaz};
    CHECK(spruce_recover(presolver, &request, &in, &out) == SPRUCE_OK);
    CHECK(oaz[0] == -1.5 && oaz[2] == 1.0 && oaz[3] == 0.0 && oz[3] == 1.5);
    /* the statistics of the presolve (design §13) */
    double value;
    CHECK(spruce_stat(presolver, "restrict_cone.records", &value) == SPRUCE_OK &&
          value == 1.0);
    CHECK(spruce_stat(presolver, "fix.records", &value) == SPRUCE_OK &&
          value == 1.0);
    CHECK(spruce_stat(presolver, "substitute.records", &value) == SPRUCE_OK &&
          value == 1.0);
    CHECK(spruce_stat(presolver, "faces", &value) == SPRUCE_OK && value == 0.0);
    CHECK(spruce_stat(presolver, "doubleton_equations.nonzeros", &value) ==
              SPRUCE_OK &&
          value == 2.0);
    CHECK(spruce_stat(presolver, "fixed_columns.nonzeros", &value) == SPRUCE_OK &&
          value == 1.0);
    CHECK(spruce_stat(presolver, "affine_dimension", &value) == SPRUCE_OK &&
          value == 4);
    CHECK(spruce_stat(presolver, "reduced_affine_dimension", &value) == SPRUCE_OK &&
          value == 3);
    CHECK(spruce_stat(presolver, "flip.records", &value) == SPRUCE_INVALID);
    CHECK(spruce_stat(presolver, "fix.calls", &value) == SPRUCE_INVALID);
    int32_t count = -1;
    const SpruceFace *faces = NULL;
    CHECK(spruce_faces(presolver, &count, &faces) == SPRUCE_OK && count == 0);
    spruce_free(presolver);
    return 0;
}

/* A direct PSD cone of order 2, (X00, sqrt2 X10, X11) in columns 0 to 2, with X00 +
 * w + x4 = 0, w = X11, and x4 fixed at 1: trace X = -1. Once x4 is fixed both rows
 * are doubleton equations of w, which pivots (a coordinate of a direct cone never
 * does) through either. Reduced: the cone and a (X00 + X11) = -a, a = 1 or -1;
 * certificate y = 1 / a, -z_K = (1, 0, 1), the identity, support -1. */
static int farkas_psd_direct(void)
{
    const double inf = INFINITY;
    const double A[] = {1, 0, 0,  1, 1,  /* X00 + w + x4 = 0 */
                        0, 0, -1, 1, 0}; /* w - X11 = 0 */
    const double rl[] = {0, 0}, ru[] = {0, 0};
    const double cl[] = {-inf, -inf, -inf, -inf, 1}, cu[] = {inf, inf, inf, inf, 1};
    const double c[] = {0, 0, 0, 0, 0};
    const SpruceCone direct[] = {cone(SPRUCE_PSD, 3, 2, 0)};
    Model t;
    model_linear(&t, 2, 5, A, rl, ru, cl, cu, c);
    model_direct(&t, 0, 1, direct);
    SprucePresolver *presolver =
        presolve_with(&t.p, "rule_fixed_columns", "rule_doubleton_equations");
    CHECK(presolver != NULL);
    Reduced r;
    CHECK(reduced_of(presolver, &r) == 0);
    CHECK(r.p->n == 3 && r.p->A.rows == 1 && r.p->n_cones == 1);
    for (int32_t j = 0; j < 3; ++j) CHECK(r.cols[j] == j);
    const double a = r.p->A.val[0];
    CHECK(r.p->A.row_start[1] == 2 && r.p->A.col[0] == 0 && r.p->A.col[1] == 2);
    CHECK(fabs(a) == 1.0 && r.p->A.val[1] == a);
    CHECK(r.p->row_lower[0] == -a && r.p->row_upper[0] == -a);
    const double y[] = {1.0 / a}, z[] = {-1.0, 0.0, -1.0};
    CHECK(farkas_round_trip(&t, presolver, &r, y, z, NULL, -1.0) == 0);
    spruce_free(presolver);
    return 0;
}

/* An affine exponential cone (x0; x2; x1), x2 fixed at 1, with x0 >= 1 and x1 <= 2,
 * which singleton rows turn into bounds of the columns of G: z = x1 >= e^x0 >= e
 * meets x1 <= 2 nowhere. Reduced: x0 in [1, inf), x1 in (-inf, 2], the cone (x0; 1;
 * x1). Certificate: -affine_z = s = (-1, log 2 - 1, 0.505) in K_exp* (-s_x
 * exp(s_y / s_x - 1) = 0.5), z = (-1, 0.505), support 0.01 + log 2 - 1. Recovery
 * moves the bound normals to the rows. */
static int farkas_exp_affine(void)
{
    const double inf = INFINITY;
    const double A[] = {1, 0, 0,  /* x0 >= 1 */
                        0, 1, 0}; /* x1 <= 2 */
    const double rl[] = {1, -inf}, ru[] = {inf, 2};
    const double cl[] = {-inf, -inf, 1}, cu[] = {inf, inf, 1};
    const double c[] = {0, 0, 0};
    const double G[] = {1, 0, 0, 0, 0, 1, 0, 1, 0};
    const double h[] = {0, 0, 0};
    const SpruceCone affine[] = {cone(SPRUCE_EXP, 3, 0, 0)};
    Model t;
    model_linear(&t, 2, 3, A, rl, ru, cl, cu, c);
    model_affine(&t, 3, G, h, 1, affine);
    SprucePresolver *presolver =
        presolve_with(&t.p, "rule_fixed_columns", "rule_singleton_rows");
    CHECK(presolver != NULL);
    Reduced r;
    CHECK(reduced_of(presolver, &r) == 0);
    CHECK(r.p->n == 2 && r.p->A.rows == 0 && r.p->G.rows == 3);
    CHECK(r.cols[0] == 0 && r.cols[1] == 1 && r.p->col_lower[0] == 1.0 &&
          r.p->col_upper[1] == 2.0 && r.p->h[1] == 1.0);
    const double sy = log(2.0) - 1.0;
    const double affine_z[] = {1.0, -sy, -0.505}, z[] = {-1.0, 0.505};
    CHECK(farkas_round_trip(&t, presolver, &r, NULL, z, affine_z, 0.01 + sy) == 0);
    spruce_free(presolver);
    return 0;
}

/* ---- RAY ------------------------------------------------------------------------
 */

/* An affine SOC (2 x0 + x2; x3; x1), x2 fixed at 1 and x3 = x1 by a doubleton
 * equation, minimizing -x0 - x1. Reduced: x0 and a survivor s of {x1, x3}, the cone
 * (2 x0 + 1; s; s); the ray (1, 1) has G d = (2, 1, 1) and slope -2. Recovery: the
 * fixed column moves 0, the substituted one as its survivor. */
static int ray_soc_affine(void)
{
    const double inf = INFINITY;
    const double A[] = {0, -1, 0, 1}; /* x3 - x1 = 0 */
    const double rl[] = {0}, ru[] = {0};
    const double cl[] = {-inf, -inf, 1, -inf}, cu[] = {inf, inf, 1, inf};
    const double c[] = {-1, -1, 0, 0};
    const double G[] = {2, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0};
    const double h[] = {0, 0, 0};
    const SpruceCone affine[] = {cone(SPRUCE_SOC, 3, 0, 0)};
    Model t;
    model_linear(&t, 1, 4, A, rl, ru, cl, cu, c);
    model_affine(&t, 3, G, h, 1, affine);
    SprucePresolver *presolver =
        presolve_with(&t.p, "rule_fixed_columns", "rule_doubleton_equations");
    CHECK(presolver != NULL);
    Reduced r;
    CHECK(reduced_of(presolver, &r) == 0);
    CHECK(r.p->n == 2 && r.p->A.rows == 0 && r.p->G.rows == 3 && r.p->h[0] == 1.0);
    CHECK(find(r.cols, 2, 0) >= 0);
    const double d[] = {1.0, 1.0}, expected[] = {1.0, 1.0, 0.0, 1.0};
    CHECK(ray_round_trip(&t, presolver, &r, d, expected) == 0);
    spruce_free(presolver);
    return 0;
}

/* A direct PSD cone of order 2 with w = X00 (w pivots) and X00 = X11, minimizing
 * -sqrt2 X10: the ray X = [[1, 1], [1, 1]], svec (1, sqrt 2, 1), slope -2, takes w
 * = 1 back. */
static int ray_psd_direct(void)
{
    const double inf = INFINITY, r2 = sqrt(2.0);
    const double A[] = {-1, 0, 0,  1,  /* w - X00 = 0 */
                        1,  0, -1, 0}; /* X00 - X11 = 0 */
    const double rl[] = {0, 0}, ru[] = {0, 0};
    const double cl[] = {-inf, -inf, -inf, -inf}, cu[] = {inf, inf, inf, inf};
    const double c[] = {0, -r2, 0, 0};
    const SpruceCone direct[] = {cone(SPRUCE_PSD, 3, 2, 0)};
    Model t;
    model_linear(&t, 2, 4, A, rl, ru, cl, cu, c);
    model_direct(&t, 0, 1, direct);
    SprucePresolver *presolver =
        presolve_with(&t.p, "rule_doubleton_equations", NULL);
    CHECK(presolver != NULL);
    Reduced r;
    CHECK(reduced_of(presolver, &r) == 0);
    CHECK(r.p->n == 3 && r.p->A.rows == 1 && r.p->n_cones == 1);
    const double d[] = {1.0, r2, 1.0}, expected[] = {1.0, r2, 1.0, 1.0};
    CHECK(ray_round_trip(&t, presolver, &r, d, expected) == 0);
    spruce_free(presolver);
    return 0;
}

/* An affine power cone (x0 + x2; x1; x3), alpha 0.3, x2 fixed at 3, x3 = x0 by a
 * doubleton equation, minimizing -x0 - x1: the ray (1, 2) of the survivor and x1
 * has G d = (1, 2, 1), 2^0.7 > 1, slope -3. */
static int ray_pow_affine(void)
{
    const double inf = INFINITY;
    const double A[] = {-1, 0, 0, 1}; /* x3 - x0 = 0 */
    const double rl[] = {0}, ru[] = {0};
    const double cl[] = {-inf, -inf, 3, -inf}, cu[] = {inf, inf, 3, inf};
    const double c[] = {-1, -1, 0, 0};
    const double G[] = {1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1};
    const double h[] = {0, 0, 0};
    const SpruceCone affine[] = {cone(SPRUCE_POW, 3, 0, 0.3)};
    Model t;
    model_linear(&t, 1, 4, A, rl, ru, cl, cu, c);
    model_affine(&t, 3, G, h, 1, affine);
    SprucePresolver *presolver =
        presolve_with(&t.p, "rule_fixed_columns", "rule_doubleton_equations");
    CHECK(presolver != NULL);
    Reduced r;
    CHECK(reduced_of(presolver, &r) == 0);
    CHECK(r.p->n == 2 && r.p->A.rows == 0 && r.p->h[0] == 3.0);
    const int32_t x1 = find(r.cols, 2, 1);
    CHECK(x1 >= 0);
    double d[2];
    d[x1] = 2.0;
    d[1 - x1] = 1.0;
    const double expected[] = {1.0, 2.0, 0.0, 1.0};
    CHECK(ray_round_trip(&t, presolver, &r, d, expected) == 0);
    spruce_free(presolver);
    return 0;
}

/* ---- Faces ----------------------------------------------------------------------
 */

/* Columns: 0 a nonnegative direct cone (a bound for the copy, so that the input's
 * cone numbers differ from the model's), 1 to 6 a PSD cone of order 3, 7 to 9 an
 * RSOC, 10 and 11 free; rows of G: 0 to 2 an exponential cone, 3 to 5 a power cone,
 * on columns 10 and 11. Each column has a row of its own, x_j = 0, whose free
 * multiplier takes what stationarity leaves, so that any cone multipliers make a
 * point with A'y + z + G'affine_z = 0. */
static void face_model(Model *t)
{
    const double inf = INFINITY;
    double A[12 * 12] = {0}, rl[12] = {0}, ru[12] = {0}, cl[12], cu[12], c[12] = {0};
    for (int32_t i = 0; i < 12; ++i) A[i * 12 + i] = 1.0;
    for (int32_t j = 0; j < 12; ++j) cl[j] = -inf, cu[j] = inf;
    model_linear(t, 12, 12, A, rl, ru, cl, cu, c);
    double G[6 * 12] = {0}, h[6] = {0};
    G[0 * 12 + 10] = G[1 * 12 + 11] = G[2 * 12 + 10] = 1.0;
    G[3 * 12 + 11] = G[4 * 12 + 10] = G[5 * 12 + 11] = 1.0;
    const SpruceCone affine[] = {cone(SPRUCE_EXP, 3, 0, 0),
                                 cone(SPRUCE_POW, 3, 0, 0.4)};
    model_affine(t, 6, G, h, 2, affine);
    const SpruceCone direct[] = {cone(SPRUCE_NONNEGATIVE, 1, 0, 0),
                                 cone(SPRUCE_PSD, 6, 3, 0),
                                 cone(SPRUCE_RSOC, 3, 0, 0)};
    model_direct(t, 0, 3, direct);
}

/* A record of restrict_cone with the part every form shares (faces.h): cone k of
 * the workspace before the change, the columns of a direct cone, or the base
 * (`base` >= 0) and index map of an affine one, those in Z marked 1. The forms' own
 * entries follow; one stands for them here. */
static void cone_record(SpTape *tape, int32_t k, SpRestrictForm form,
                        SpruceConeType type, int32_t order, int32_t dim,
                        int32_t base, int32_t base_coord, const int32_t *map,
                        const char *zero)
{
    sp_tape_begin(tape, SP_REC_RESTRICT_CONE);
    sp_tape_push(tape, k, 0.0);
    sp_tape_push(tape, (int32_t) form, 0.0);
    sp_tape_push(tape, (int32_t) type, base >= 0 ? 1.0 : 0.0);
    sp_tape_push(tape, order, 0.0);
    sp_tape_push(tape, dim, 0.0);
    if (base >= 0) sp_tape_push(tape, base, (double) base_coord);
    const int32_t entries = base >= 0 && type == SPRUCE_PSD ? order : dim;
    for (int32_t e = 0; e < entries; ++e)
        sp_tape_push(tape, map[e], zero[e] == 'Z' ? 1.0 : 0.0);
    sp_tape_push(tape, 7, 0.0);
    sp_tape_end(tape);
}

static void face_record(SpTape *tape, int32_t k, SpRestrictForm form,
                        SpruceConeType type, int32_t order, int32_t dim,
                        const int32_t *coords, const char *zero)
{
    cone_record(tape, k, form, type, order, dim, -1, 0, coords, zero);
}

/* The faces of the model, read from hand records: PSD index 0, then index 2 of what
 * is left (union: I = {0, 2}); RSOC u = 0; EXP y = 0; POW x = 0. */
static int face_list(const Model *t, SpFaceList *list)
{
    SpModel model;
    SpTape tape = {0};
    SpWorkspace *ws = NULL;
    const SpNumerics nm = sp_numerics_default();
    CHECK(sp_model_copy(&model, &t->p) == SP_OK);
    CHECK(model.n_cones == 2 && sp_ws_create(&ws, &model, &nm, &tape) == SP_OK);
    int32_t direct_of[3];
    sp_faces_direct_of(&t->p, direct_of);
    CHECK(direct_of[0] == 1 && direct_of[1] == 2);
    SpFaceMap map;
    CHECK(sp_face_map_create(&map, &model, direct_of, &ws->cones) == SP_OK);
    CHECK(map.cones == 4 && !map.affine[0] && !map.affine[1] && map.affine[2]);
    SpTape records = {0};
    const int32_t psd[] = {1, 2, 3, 4, 5, 6}, rest[] = {3, 5, 6}, rsoc[] = {7, 8, 9};
    const int32_t slots[] = {0, 1, 2}; /* each affine cone's index map */
    face_record(&records, 0, SP_RESTRICT_EXPOSED, SPRUCE_PSD, 3, 6, psd, "ZZ-Z--");
    face_record(&records, 0, SP_RESTRICT_EXPOSED, SPRUCE_PSD, 2, 3, rest, "-ZZ");
    face_record(&records, 1, SP_RESTRICT_EXPOSED, SPRUCE_RSOC, 0, 3, rsoc, "Z-Z");
    cone_record(&records, 2, SP_RESTRICT_STRUCTURAL, SPRUCE_EXP, 0, 3, 0, 0, slots,
                "-Z-");
    cone_record(&records, 3, SP_RESTRICT_EXPOSED, SPRUCE_POW, 0, 3, 1, 3, slots,
                "Z-Z");
    CHECK(!records.failed);
    SpFaceBuilder builder = {0};
    for (int64_t r = records.count - 1; r >= 0; --r) /* any order */
    {
        const SpRecord record = sp_tape_record(&records, r);
        CHECK(sp_faces_add(&builder, &record, &map) == SP_OK);
    }
    /* a record of another kind, or a cone the map does not know, is refused */
    sp_tape_begin(&records, SP_REC_FIX);
    sp_tape_push(&records, 0, 0.0);
    sp_tape_end(&records);
    face_record(&records, 9, SP_RESTRICT_EXPOSED, SPRUCE_SOC, 0, 1, rsoc, "Z");
    const SpRecord fix = sp_tape_record(&records, 5),
                   unknown = sp_tape_record(&records, 6);
    CHECK(sp_faces_add(&builder, &fix, &map) == SP_INVALID);
    CHECK(sp_faces_add(&builder, &unknown, &map) == SP_INVALID);
    CHECK(sp_faces_finish(&builder, list) == SP_OK);
    /* ORTHANT is no face: a tape of the build's records lists none */
    SpFaceList none;
    CHECK(!sp_tape_has_face(&tape) && sp_faces_collect(&tape, &map, &none) == SP_OK);
    CHECK(none.count == 0);
    sp_faces_free(&none);
    sp_face_map_free(&map);
    sp_tape_free(&records);
    sp_ws_destroy(ws);
    sp_tape_free(&tape);
    sp_model_free(&model);
    return 0;
}

static int list_is(const SpruceFace *f, int32_t affine, int32_t cone_index,
                   int32_t n, const int32_t *zero)
{
    CHECK(f->affine == affine && f->cone == cone_index && f->n_zero == n);
    for (int32_t s = 0; s < n; ++s) CHECK(f->zero[s] == zero[s]);
    return 0;
}

/* -z on the cones of face_model: S with S_JJ = 2 on J = {1} and negative
 * eigenvalues elsewhere; RSOC (-3, 2, 5), s_v >= 0 only; EXP (-1, -10, 0.5), whose
 * -u exp(v/u - 1) = e^9 exceeds w; POW (-2, 1, 7). Each lies in the dual of its
 * face, none in the dual cone. */
static void face_point(double *y, double *z, double *affine_z)
{
    const double r2 = sqrt(2.0);
    const double S[] = {-5, 7 * r2, 2, 3 * r2, 1 * r2, -4}, R[] = {-3, 2, 5};
    const double E[] = {-1, -10, 0.5}, P[] = {-2, 1, 7};
    memset(z, 0, 12 * sizeof(double));
    for (int32_t k = 0; k < 6; ++k) z[1 + k] = -S[k];
    for (int32_t k = 0; k < 3; ++k) z[7 + k] = -R[k];
    for (int32_t k = 0; k < 3; ++k) affine_z[k] = -E[k], affine_z[3 + k] = -P[k];
    /* stationarity: the rows x_j = 0 take -z_j, and on the free columns of G what
     * G'affine_z gives them */
    for (int32_t i = 0; i < 10; ++i) y[i] = -z[i];
    y[10] = -(affine_z[0] + affine_z[2] + affine_z[4]);
    y[11] = -(affine_z[1] + affine_z[3] + affine_z[5]);
}

static double face_residual(const Model *t, const SpFaceList *list, const double *y,
                            const double *z, const double *affine_z)
{
    SpruceResiduals r;
    const SprucePointView point = {NULL, y, z, affine_z};
    if (spruce_evaluate_faces(&t->p, SPRUCE_FARKAS, &point, list ? list->count : 0,
                              list ? list->faces : NULL, &r) != SPRUCE_OK)
        return NAN;
    return r.dual_cone_residual;
}

/* Face normals pass the face-aware audit and fail the plain one; a normal outside a
 * face's dual fails both. */
static int face_audit(void)
{
    Model t;
    face_model(&t);
    SpFaceList list;
    CHECK(face_list(&t, &list) == 0);
    CHECK(list.count == 4);
    const int32_t psd[] = {0, 1, 3, 4, 5}, uv[] = {0, 2}, y_axis[] = {1};
    CHECK(list_is(&list.faces[0], 0, 1, 5, psd) == 0);
    CHECK(list_is(&list.faces[1], 0, 2, 2, uv) == 0);
    CHECK(list_is(&list.faces[2], 1, 0, 1, y_axis) == 0);
    CHECK(list_is(&list.faces[3], 1, 1, 2, uv) == 0);

    double y[12], z[12], affine_z[6];
    face_point(y, z, affine_z);
    SpruceResiduals r;
    const SprucePointView point = {NULL, y, z, affine_z};
    CHECK(spruce_evaluate(&t.p, SPRUCE_FARKAS, &point, &r) == SPRUCE_OK);
    CHECK(r.dual_residual <= EXACT && r.dual_cone_residual > 1e-3);
    CHECK(face_residual(&t, &list, y, z, affine_z) <= EXACT);
    CHECK(face_residual(&t, NULL, y, z, affine_z) > 1e-3);

    /* each face's dual still binds: S_JJ, s_v, EXP s_x, POW s_y */
    const int32_t at[] = {3, 8}, row_at[] = {0, 4};
    for (int k = 0; k < 2; ++k)
    {
        const double keep = z[at[k]];
        z[at[k]] = 1.0; /* -z = -1, and the row takes it */
        y[at[k]] = -1.0;
        CHECK(face_residual(&t, &list, y, z, affine_z) >= 1e-3);
        y[at[k]] = -keep;
        z[at[k]] = keep;
    }
    for (int k = 0; k < 2; ++k)
    {
        const double keep = affine_z[row_at[k]];
        affine_z[row_at[k]] = k == 0 ? -1.0 : 1.0; /* EXP s_x = 1, POW s_y = -1 */
        const int32_t free_row = row_at[k] % 2 == 0 ? 10 : 11;
        y[free_row] -= affine_z[row_at[k]] - keep;
        CHECK(face_residual(&t, &list, y, z, affine_z) >= 1e-3);
        y[free_row] += affine_z[row_at[k]] - keep;
        affine_z[row_at[k]] = keep;
    }
    /* the first PSD face alone leaves J = {1, 2}, whose block [[2, 1], [1, -4]] is
     * not PSD */
    SpruceFace first = list.faces[0];
    first.n_zero = 3;
    const int32_t index0[] = {0, 1, 3};
    first.zero = index0;
    const SprucePointView view = {NULL, y, z, affine_z};
    CHECK(spruce_evaluate_faces(&t.p, SPRUCE_FARKAS, &view, 1, &first, &r) ==
          SPRUCE_OK);
    CHECK(r.dual_residual <= EXACT && r.dual_cone_residual > 1e-3);
    /* two faces of one cone count as their union; without the PSD face its cone is
     * measured whole */
    SpruceFace halves[5] = {first, first, list.faces[1], list.faces[2],
                            list.faces[3]};
    const int32_t index2[] = {3, 4, 5};
    halves[1].zero = index2;
    CHECK(spruce_evaluate_faces(&t.p, SPRUCE_FARKAS, &view, 5, halves, &r) ==
          SPRUCE_OK);
    CHECK(r.dual_cone_residual <= EXACT);
    CHECK(spruce_evaluate_faces(&t.p, SPRUCE_FARKAS, &view, 3, list.faces + 1, &r) ==
          SPRUCE_OK);
    CHECK(r.dual_cone_residual > 1e-3);
    /* faces must name cones of the problem and slots within them */
    SpruceFace bad = list.faces[1];
    bad.cone = 3;
    CHECK(spruce_evaluate_faces(&t.p, SPRUCE_FARKAS, &view, 1, &bad, &r) ==
          SPRUCE_INVALID);
    bad = list.faces[2];
    const int32_t beyond[] = {3};
    bad.zero = beyond;
    CHECK(spruce_evaluate_faces(&t.p, SPRUCE_FARKAS, &view, 1, &bad, &r) ==
          SPRUCE_INVALID);
    CHECK(spruce_evaluate_faces(&t.p, SPRUCE_FARKAS, &view, 1, NULL, &r) ==
          SPRUCE_INVALID);
    sp_faces_free(&list);
    return 0;
}

/* ---- Recovery without cones ----------------------------------------------------
 */

/* An LP gives FARKAS what it gave before: no row of G in or out. */
static int lp_certificate(void)
{
    const double inf = INFINITY;
    const double A[] = {1, 1, 1, -1}; /* x0 + x1 >= 3, x0 - x1 = 0 */
    const double rl[] = {3, 0}, ru[] = {inf, 0}, cl[] = {0, 0}, cu[] = {1, 1};
    const double c[] = {1, 1};
    Model t;
    model_linear(&t, 2, 2, A, rl, ru, cl, cu, c);
    SprucePresolver *presolver =
        presolve_with(&t.p, "rule_doubleton_equations", NULL);
    CHECK(presolver != NULL);
    Reduced r;
    CHECK(reduced_of(presolver, &r) == 0);
    CHECK(r.p->n == 1 && r.p->A.rows == 1 && r.p->G.rows == 0);
    /* reduced: 2 x >= 3 over [0, 1]: y = -1, z = 2 */
    const double y[] = {-1.0}, z[] = {2.0};
    CHECK(r.p->A.val[0] == 2.0);
    CHECK(farkas_round_trip(&t, presolver, &r, y, z, NULL, -1.0) == 0);
    spruce_free(presolver);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(farkas_soc_affine, failures);
    RUN(farkas_psd_direct, failures);
    RUN(farkas_exp_affine, failures);
    RUN(ray_soc_affine, failures);
    RUN(ray_psd_direct, failures);
    RUN(ray_pow_affine, failures);
    RUN(face_audit, failures);
    RUN(lp_certificate, failures);
    return failures != 0;
}
