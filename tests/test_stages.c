/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Stages in a row (api/stage.h): each takes the problem that the one before it left,
 * and a point of what the last one left goes back through all of them. Random linear
 * programs with a planted solution are reduced by two stages with rules of their
 * own, what is left is solved by enumeration (tiny_lp.h), and the recovered point
 * must solve the input. Hand problems do the same for certificates, rays, cones and
 * the factor of a quadratic objective, and a chain of one is the public presolver.
 */

#include "api/stage.h"
#include "certificates.h"
#include "conic_problem.h"
#include "recover/recover.h"
#include "test.h"
#include "tiny_lp.h"

#include <stdlib.h>

enum
{
    STAGES = 2
};

/* ---- Two stages --------------------------------------------------------- */

typedef struct
{
    SpModel model[STAGES + 1]; /* the input, and what each stage left */
    SpStage stage[STAGES];
    SpruceProblem left; /* the last model, as a caller sees it */
    SpruceCone cones[C_MAX];
} Chain;

static void close_chain(Chain *c)
{
    for (int s = 0; s < STAGES; ++s) sp_stage_free(&c->stage[s]);
    for (int s = 0; s <= STAGES; ++s) sp_model_free(&c->model[s]);
}

/* Gives what a stage left the form of an input (sp_stage_run). */
static SpStatus as_input(SpModel *model)
{
    SpruceProblem view;
    SpruceCone cones[C_MAX];
    SpModel copy = {0};
    sp_model_view(model, &view, cones);
    const SpStatus status = sp_model_copy(&copy, &view);
    sp_model_free(model);
    *model = copy;
    return status;
}

/* Runs the stages with options of their own; SP_OK when each left a problem. */
static SpStatus open_chain(Chain *c, const SpruceProblem *p,
                           const SpOptions options[STAGES])
{
    int32_t same[C_MAX];
    for (int32_t k = 0; k < C_MAX; ++k) same[k] = k;
    memset(c, 0, sizeof(*c));
    SpStatus status = sp_model_copy(&c->model[0], p);
    for (int s = 0; s < STAGES && status == SP_OK; ++s)
    {
        SpScheduleStats stats = {0};
        status = sp_stage_run(&c->stage[s], &c->model[s], same, &options[s], 0, NULL,
                              &stats, &c->model[s + 1]);
        sp_schedule_stats_free(&stats);
        if (status == SP_OK && s + 1 < STAGES && c->model[s + 1].n_affine > 0)
            status = as_input(&c->model[s + 1]);
    }
    if (status == SP_OK) sp_model_view(&c->model[STAGES], &c->left, c->cones);
    return status;
}

/* Takes a point of what the chain left back to the input: every vector of the
 * request, z settled as the presolver settles it. */
static SpruceStatus recover_chain(const Chain *c, SpruceRecovery kind,
                                  const SprucePointView *in, SpPoint *out)
{
    const SpruceRequest request = {kind, false, 1e-9};
    const SpruceStatus status =
        sp_stages_recover(c->stage, STAGES, &request, in, out);
    double work[2 * C_MAX];
    if (status == SPRUCE_OK && kind != SPRUCE_PRIMAL && kind != SPRUCE_RAY)
        sp_return_z(&c->model[0], kind, 1e-9, out->x, out->y, out->affine_z, out->z,
                    work);
    return status;
}

/* ---- Options ------------------------------------------------------------ */

/* The rules that reduce a linear program. */
static const char *const rules[] = {
    "rule_fixed_columns",       "rule_empty_rows",
    "rule_empty_columns",       "rule_singleton_rows",
    "rule_singleton_columns",   "rule_singleton_inequalities",
    "rule_doubleton_equations", "rule_doubleton_inequalities",
    "rule_dual_fixing",         "rule_propagation",
    "rule_redundant_rows",      "rule_parallel_rows",
    "rule_parallel_columns",    "rule_elimination",
    "rule_projection",          "rule_folding",
    "remove_dependent_rows",    "relax_bounds",
    "expose_new_bounds"};

enum
{
    RULES = sizeof(rules) / sizeof(rules[0])
};

/* The preset with rule k switched on when bit k of `on` is set, off otherwise. */
static SpOptions options_with(SprucePreset preset, uint64_t on)
{
    SpruceOptions *o = spruce_options_create(preset);
    SpOptions values = {0};
    if (!o) return values;
    for (int k = 0; k < RULES; ++k)
        spruce_options_set(o, rules[k], (double) (on >> k & 1));
    values = o->values;
    spruce_options_free(o);
    return values;
}

/* The bit of a rule by name. */
static uint64_t bit(const char *name)
{
    for (int k = 0; k < RULES; ++k)
        if (strcmp(rules[k], name) == 0) return (uint64_t) 1 << k;
    return 0;
}

/* ---- Random linear programs --------------------------------------------- */

static uint64_t next_random(uint64_t *s)
{
    *s ^= *s << 13, *s ^= *s >> 7, *s ^= *s << 17;
    return *s * 0x2545F4914F6CDD1DULL;
}

static int32_t below(uint64_t *s, int32_t n)
{
    return (int32_t) ((next_random(s) >> 33) % (uint64_t) n);
}

/* A value v in an interval of a random kind, and a multiplier that fits: an
 * equation (only for rows), an active side, or sides away from v. */
static double plant_side(uint64_t *s, double v, bool row, double *lo, double *hi)
{
    const double push = below(s, 3) == 0 ? 0.0 : 0.5 * (1 + below(s, 5));
    *lo = -INFINITY, *hi = INFINITY;
    switch (below(s, row ? 6 : 5))
    {
        case 0: /* free, or nearly */
            if (row) *lo = v - 1 - below(s, 3);
            return 0.0;
        case 1:
            *hi = v;
            if (below(s, 2)) *lo = v - 1 - below(s, 4);
            return push;
        case 2:
            *lo = v;
            if (below(s, 2)) *hi = v + 1 + below(s, 4);
            return -push;
        case 3:
        case 4:
            *lo = v - below(s, 3) - 1, *hi = v + below(s, 3) + 1;
            return 0.0;
        default:
            *lo = *hi = v;
            return below(s, 2) ? push : -push;
    }
}

enum
{
    COLS = 9,
    ROWS = 8
};

/* Short rows of small whole numbers, a point x and multipliers that make it
 * optimal: c = -(A'y + z). */
static void planted_lp(TestProblem *t, uint64_t *s, double *optimum)
{
    double A[ROWS * COLS] = {0}, x[COLS], c[COLS];
    double rl[ROWS], ru[ROWS], cl[COLS], cu[COLS];
    for (int32_t j = 0; j < COLS; ++j)
    {
        x[j] = below(s, 7) - 3;
        c[j] = -plant_side(s, x[j], false, &cl[j], &cu[j]);
    }
    for (int32_t i = 0; i < ROWS; ++i)
    {
        static const double values[] = {1, 1, 1, -1, -1, 2, -2, 3};
        for (int32_t k = 1 + below(s, 4); k > 0; --k)
            A[i * COLS + below(s, COLS)] = values[below(s, 8)];
        double v = 0.0;
        for (int32_t j = 0; j < COLS; ++j) v += A[i * COLS + j] * x[j];
        const double y = plant_side(s, v, true, &rl[i], &ru[i]);
        for (int32_t j = 0; j < COLS; ++j) c[j] -= y * A[i * COLS + j];
    }
    *optimum = 0.0;
    for (int32_t j = 0; j < COLS; ++j) *optimum += c[j] * x[j];
    test_problem(t, ROWS, COLS, A, rl, ru, cl, cu, c);
}

static double objective(const SpruceProblem *p, const double *x)
{
    double value = p->c0;
    for (int32_t j = 0; j < p->n; ++j) value += p->c[j] * x[j];
    return value;
}

/* The solution (x, y, z) of the reduced problem goes back to one of the input, with
 * its multipliers and without. */
static int lp_round_trip(const TestProblem *t, const Chain *c, const double *x,
                         const double *y, const double *z, double optimum)
{
    CHECK(fabs(objective(&c->left, x) - optimum) <= 1e-8);
    const SprucePointView in = {x, y, z, NULL}, primal = {x, NULL, NULL, NULL};
    SpPoint out;
    CHECK(recover_chain(c, SPRUCE_PRIMAL_DUAL, &in, &out) == SPRUCE_OK);
    const double kkt = test_kkt(&t->p, out.x, out.y, out.z);
    const double gap = fabs(objective(&t->p, out.x) - optimum);
    sp_point_free(&out);
    CHECK(kkt <= 1e-8 && gap <= 1e-8);
    CHECK(recover_chain(c, SPRUCE_PRIMAL, &primal, &out) == SPRUCE_OK);
    const bool feasible = tiny_feasible(&t->p, out.x);
    const double value = objective(&t->p, out.x);
    sp_point_free(&out);
    CHECK(feasible && fabs(value - optimum) <= 1e-8);
    return 0;
}

/* Each stage switches every rule on or off at random. Most programs are left with
 * few enough columns to solve and have a vertex, many after both stages reduced
 * something. */
static int random_programs(void)
{
    uint64_t s = 20270101;
    int solved = 0, both = 0, emptied = 0;
    for (int k = 0; k < 1500; ++k)
    {
        TestProblem t;
        double optimum;
        planted_lp(&t, &s, &optimum);
        const SpOptions options[STAGES] = {
            options_with(k % 2 ? SPRUCE_PRESET_IPM : SPRUCE_PRESET_FIRST_ORDER,
                         next_random(&s)),
            options_with(k % 3 ? SPRUCE_PRESET_IPM : SPRUCE_PRESET_FIRST_ORDER,
                         next_random(&s) | next_random(&s))};
        Chain c;
        const SpStatus status = open_chain(&c, &t.p, options);
        int failed = status != SP_OK;
        double x[TINY_COLS + 1], y[T_MAX + 1], z[TINY_COLS + 1];
        if (!failed && tiny_solve(&c.left, x, y, z))
        {
            failed = lp_round_trip(&t, &c, x, y, z, optimum);
            solved += !failed;
            emptied += c.left.n == 0;
            both += c.stage[0].tape.count > 0 && c.stage[1].tape.count > 0;
        }
        close_chain(&c);
        if (failed) fprintf(stderr, "  program %d, status %d\n", k, (int) status);
        CHECK(!failed);
    }
    printf("     %d solved, %d after both stages, %d left empty\n", solved, both,
           emptied);
    CHECK(solved >= 1000 && both >= 600 && emptied <= solved / 2);
    return 0;
}

/* ---- Hand problems ------------------------------------------------------ */

/* An affine SOC (x3; x2; x1), x3 fixed at 2, x2 = x0 by an equation of two columns,
 * and the orthant x1 - 1 >= 0, which the first stage moves to a row of its own:
 * ||(x0, x1)|| <= 2 meets x0 + x1 >= 5 nowhere. The first stage takes x3, the second
 * x2 (or x0). Certificate: y = -1 on the row, affine_z = (-1.5, 1, 1), support -5
 * + 3. */
static int farkas_through_cones(void)
{
    const double inf = INFINITY;
    const double A[] = {-1, 0, 1, 0, 1, 1, 0, 0};
    const double rl[] = {0, 5}, ru[] = {0, inf};
    const double cl[] = {-inf, -inf, -inf, 2}, cu[] = {inf, inf, inf, 2};
    const double c[] = {0, 0, 0, 0};
    const double G[] = {0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0};
    const double h[] = {0, 0, 0, -1};
    const SpruceCone affine[] = {conic_cone(SPRUCE_SOC, 3, 0, 0),
                                 conic_cone(SPRUCE_NONNEGATIVE, 1, 0, 0)};
    Conic t;
    conic_linear(&t, 2, 4, A, rl, ru, cl, cu, c);
    conic_affine(&t, 4, G, h, 2, affine);
    const SpOptions options[STAGES] = {
        options_with(SPRUCE_PRESET_IPM, bit("rule_fixed_columns")),
        options_with(SPRUCE_PRESET_IPM, bit("rule_doubleton_equations"))};
    Chain chain;
    CHECK(open_chain(&chain, &t.p, options) == SP_OK);
    CHECK(chain.stage[0].records[SP_REC_FIX] == 1 &&
          chain.stage[1].records[SP_REC_SUBSTITUTE] == 1);
    CHECK(chain.left.n == 2 && chain.left.A.rows == 2 && chain.left.G.rows == 3);
    /* the lines left, by the numbers of the input */
    const int32_t a = sp_stages_col(chain.stage, STAGES, 0);
    CHECK((a == 0 || a == 2 || a == 1) &&
          sp_stages_col(chain.stage, STAGES, 1) != a);
    const int32_t first = sp_stages_row(chain.stage, STAGES, 0) == 1 ? 0 : 1;
    CHECK(sp_stages_row(chain.stage, STAGES, first) == 1);
    CHECK(sp_stages_row(chain.stage, STAGES, 1 - first) == -1);
    double y[2] = {0}, z[2] = {0};
    const double affine_z[] = {-1.5, 1, 1};
    y[first] = -1;
    CHECK(test_conic_farkas_residual(&chain.left, y, z, affine_z) < 1e-12);
    const SprucePointView in = {NULL, y, z, affine_z};
    SpPoint out;
    CHECK(recover_chain(&chain, SPRUCE_FARKAS, &in, &out) == SPRUCE_OK);
    CHECK(test_conic_farkas_residual(&t.p, out.y, out.z, out.affine_z) < 1e-12);
    CHECK(test_dual_cones(&t.p, out.z, out.affine_z, 1e-12));
    CHECK(fabs(test_conic_support(&t.p, out.y, out.z, out.affine_z) + 2) < 1e-12);
    CHECK(out.affine_z[0] == -1.5 && out.affine_z[3] == 0 && out.z[3] == 1.5);
    sp_point_free(&out);
    close_chain(&chain);
    return 0;
}

/* min -x0 + x3  s.t.  x0 = x1,  x1 - x2 <= 3,  x3 = 2,  x2 free: unbounded along x0
 * = x1 = x2. The first stage substitutes x0 or x1, the second fixes x3. */
static int ray_through_stages(void)
{
    const double inf = INFINITY;
    const double A[] = {1, -1, 0, 0, 0, 1, -1, 0};
    const double rl[] = {0, -inf}, ru[] = {0, 3};
    const double cl[] = {0, 0, -inf, 2}, cu[] = {inf, inf, inf, 2};
    const double c[] = {-1, 0, 0, 1};
    TestProblem t;
    test_problem(&t, 2, 4, A, rl, ru, cl, cu, c);
    const SpOptions options[STAGES] = {
        options_with(SPRUCE_PRESET_IPM, bit("rule_doubleton_equations")),
        options_with(SPRUCE_PRESET_IPM, bit("rule_fixed_columns"))};
    Chain chain;
    CHECK(open_chain(&chain, &t.p, options) == SP_OK);
    CHECK(chain.left.n == 2 && chain.left.A.rows == 1);
    const double d[] = {1, 1};
    double slope;
    CHECK(test_ray(&chain.left, d, &slope) == 0.0 && slope == -1.0);
    const SprucePointView in = {d, NULL, NULL, NULL};
    SpPoint out;
    CHECK(recover_chain(&chain, SPRUCE_RAY, &in, &out) == SPRUCE_OK);
    CHECK(test_ray(&t.p, out.x, &slope) == 0.0 && slope == -1.0);
    CHECK(out.x[0] == 1 && out.x[1] == 1 && out.x[2] == 1 && out.x[3] == 0);
    sp_point_free(&out);
    close_chain(&chain);
    return 0;
}

/* min (x0 + x1 + x2)^2 / 2 + (x1 - 1)^2 up to a constant, x0 = 2 by its bounds and
 * x2 = 2 x3 by an equation, x1 and x3 free, with a cost of 3 on x3. The first stage
 * fixes x0, which leaves an offset under the square; the second substitutes x2. At
 * the solution the square's gradient is w = -3/2, x1 = 1 + 3/4, and x0 + x1 + x2 =
 * -3/2. */
static int factor_through_stages(void)
{
    const double inf = INFINITY;
    const double A[] = {0, 0, 1, -2};
    const double rl[] = {0}, ru[] = {0};
    const double cl[] = {2, -inf, -inf, -inf}, cu[] = {2, inf, inf, inf};
    const double c[] = {0, -2, 0, 3};
    const double R[] = {1, 1, 1, 0}, D[] = {1};
    const double Q[] = {0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    TestProblem t;
    test_problem(&t, 1, 4, A, rl, ru, cl, cu, c);
    test_quadratic(&t, Q);
    test_factor(&t, 1, R, D);
    const SpOptions options[STAGES] = {
        options_with(SPRUCE_PRESET_IPM, bit("rule_fixed_columns")),
        options_with(SPRUCE_PRESET_IPM, bit("rule_doubleton_equations"))};
    Chain chain;
    CHECK(open_chain(&chain, &t.p, options) == SP_OK);
    CHECK(chain.stage[0].records[SP_REC_FIX] == 1 &&
          chain.stage[1].records[SP_REC_SUBSTITUTE] == 1);
    CHECK(chain.left.n == 2 && chain.left.A.rows == 0 && chain.left.R.rows == 1);
    /* x1, and the one of x2 and x3 that stayed */
    const double solution[] = {2, 1.75, -5.25, -2.625};
    double x[2], z[2] = {0};
    for (int32_t k = 0; k < 2; ++k)
        x[k] = solution[sp_stages_col(chain.stage, STAGES, k)];
    const SprucePointView in = {x, NULL, z, NULL};
    SpPoint out;
    CHECK(recover_chain(&chain, SPRUCE_PRIMAL_DUAL, &in, &out) == SPRUCE_OK);
    CHECK(test_kkt(&chain.left, x, z, z) < 1e-12);
    CHECK(test_kkt(&t.p, out.x, out.y, out.z) < 1e-12);
    for (int32_t j = 0; j < 4; ++j) CHECK(fabs(out.x[j] - solution[j]) < 1e-12);
    CHECK(fabs(out.z[0] - 1.5) < 1e-12);
    sp_point_free(&out);
    close_chain(&chain);
    return 0;
}

/* One stage is the public presolver: the same problem and maps, and the same
 * recovered point, bit for bit. */
static int chain_of_one(void)
{
    uint64_t s = 7;
    for (int k = 0; k < 100; ++k)
    {
        TestProblem t;
        double optimum;
        planted_lp(&t, &s, &optimum);
        SpOptions options;
        sp_options_preset(&options, SPRUCE_PRESET_IPM);
        SpModel input = {0}, left = {0};
        SpStage stage = {0};
        SpScheduleStats stats = {0};
        SprucePresolver *p = NULL;
        CHECK(sp_model_copy(&input, &t.p) == SP_OK);
        CHECK(sp_stage_run(&stage, &input, NULL, &options, 0, NULL, &stats, &left) ==
              SP_OK);
        CHECK(spruce_create(&t.p, NULL, &p) == SPRUCE_OK &&
              spruce_presolve(p) == SPRUCE_OK);
        const SpruceProblem *r = spruce_reduced(p);
        const int32_t *cols, *rows;
        CHECK(spruce_reduced_indices(p, &cols, &rows) == SPRUCE_OK);
        CHECK(r->n == left.n && r->A.rows == left.m && r->A.nnz == left.A.nnz);
        for (int32_t j = 0; j < left.n; ++j)
            CHECK(cols[j] == sp_stages_col(&stage, 1, j));
        for (int32_t i = 0; i < left.m; ++i)
            CHECK(rows[i] == sp_stages_row(&stage, 1, i));
        double x[T_MAX + 1] = {0}, y[T_MAX + 1] = {0}, z[T_MAX + 1] = {0};
        for (int32_t j = 0; j < left.n; ++j) x[j] = j + 0.25, z[j] = 0.5 - j;
        for (int32_t i = 0; i < left.m; ++i) y[i] = 1.5 - i;
        const SpruceRequest request = {SPRUCE_PRIMAL_DUAL, false, 1e-9};
        const SprucePointView in = {x, y, z, NULL};
        double ox[COLS], oy[ROWS], oz[COLS], work[2 * COLS];
        SprucePoint out = {ox, oy, oz, NULL};
        SpPoint point;
        CHECK(spruce_recover(p, &request, &in, &out) == SPRUCE_OK);
        CHECK(sp_stages_recover(&stage, 1, &request, &in, &point) == SPRUCE_OK);
        sp_return_z(&input, SPRUCE_PRIMAL_DUAL, 1e-9, point.x, point.y, NULL,
                    point.z, work);
        CHECK(memcmp(ox, point.x, sizeof(ox)) == 0 &&
              memcmp(oy, point.y, sizeof(oy)) == 0 &&
              memcmp(oz, point.z, sizeof(oz)) == 0);
        sp_point_free(&point);
        spruce_free(p);
        sp_stage_free(&stage);
        sp_schedule_stats_free(&stats);
        sp_model_free(&left);
        sp_model_free(&input);
    }
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(random_programs, failures);
    RUN(farkas_through_cones, failures);
    RUN(ray_through_stages, failures);
    RUN(factor_through_stages, failures);
    RUN(chain_of_one, failures);
    return failures != 0;
}
