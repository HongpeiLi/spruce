/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Exact free stationarity in recovery: the least-norm change of the reduced y on
 * equality rows that makes the free columns' stationarity exact. The problems are
 * presolved with every rule off (but fixed columns where a test needs an offset of
 * R), so that the reduced problem is the input, F is known and the correction can be
 * checked by hand. */

#include "support.h"
#include "test.h"

#include <spruce/spruce.h>

#include <stdlib.h>

static const char *const RULES[] = {"rule_fixed_columns",
                                    "rule_empty_rows",
                                    "rule_empty_columns",
                                    "rule_singleton_rows",
                                    "rule_singleton_columns",
                                    "rule_singleton_inequalities",
                                    "rule_doubleton_equations",
                                    "rule_doubleton_inequalities",
                                    "rule_dual_fixing",
                                    "rule_propagation",
                                    "rule_redundant_rows",
                                    "rule_parallel_rows",
                                    "rule_parallel_columns",
                                    "rule_elimination",
                                    "rule_block_elimination",
                                    "rule_projection",
                                    "rule_empty_cones",
                                    "rule_zero_affine",
                                    "rule_cone_faces",
                                    "rule_psd_split",
                                    "rule_kernel_faces",
                                    "remove_dependent_rows",
                                    "relax_bounds"};

/* A presolver of `problem` with every rule off, or all but fixed columns. */
static SprucePresolver *bare(const SpruceProblem *problem, int fixed_columns)
{
    SpruceOptions *o = spruce_options_create(SPRUCE_PRESET_IPM);
    SprucePresolver *p = NULL;
    if (!o) return NULL;
    for (size_t k = 0; k < sizeof(RULES) / sizeof(RULES[0]); ++k)
        spruce_options_set(o, RULES[k], 0.0);
    if (fixed_columns) spruce_options_set(o, "rule_fixed_columns", 1.0);
    if (spruce_create(problem, o, &p) != SPRUCE_OK) p = NULL;
    spruce_options_free(o);
    if (p && spruce_presolve(p) != SPRUCE_OK)
    {
        spruce_free(p);
        p = NULL;
    }
    return p;
}

typedef struct
{
    double x[T_MAX], y[T_MAX], z[T_MAX];
    SpruceFreeReport report;
    SpruceStatus status;
} Recovered;

static Recovered recover(const SprucePresolver *p, SpruceRecovery kind, int on,
                         double tolerance, const double *x, const double *y,
                         const double *z)
{
    Recovered r;
    memset(&r, 0xAB, sizeof(r)); /* every output entry must be written */
    SpruceRequest request = {kind, 0, tolerance, on, &r.report};
    const SprucePointView in = {x, y, z, NULL};
    SprucePoint out = {kind == SPRUCE_FARKAS ? NULL : r.x, r.y, r.z, NULL};
    if (kind == SPRUCE_FARKAS) memset(r.x, 0, sizeof(r.x));
    r.status = spruce_recover(p, &request, &in, &out);
    return r;
}

static bool same(const Recovered *a, const Recovered *b, int32_t n, int32_t m)
{
    return a->status == b->status &&
           memcmp(a->x, b->x, (size_t) n * sizeof(double)) == 0 &&
           memcmp(a->y, b->y, (size_t) m * sizeof(double)) == 0 &&
           memcmp(a->z, b->z, (size_t) n * sizeof(double)) == 0;
}

static bool near(double a, double b, double tolerance)
{
    return fabs(a - b) <= tolerance * (1.0 + fabs(b));
}

/* min c'x  s.t.  x0 + x2 = 2.5,  x1 + x3 = 1.5,  x0 + x1 + x2 + x3 = 4,  x0, x1
 * free, x2, x3 >= 0. F = {0, 1}, E = every row, A_F = [1 0; 0 1; 1 1]. */
static void lp(TestProblem *t, int bounded)
{
    const double A[] = {1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1};
    const double b[] = {2.5, 1.5, 4};
    const double cl[] = {bounded ? -10 : -INFINITY, bounded ? -10 : -INFINITY, 0, 0};
    const double cu[] = {bounded ? 10 : INFINITY, bounded ? 10 : INFINITY, INFINITY,
                         INFINITY};
    const double c[] = {1, -2, 3, 1};
    test_problem(t, 3, 4, A, b, b, cl, cu, c);
}

static const double LP_X[] = {0.5, -1.5, 2, 3}, LP_Y[] = {0.3, -0.7, 0.2};
/* z of the bounded columns from stationarity, z of the free ones 0 */
static const double LP_Z[] = {0, 0, -3.5, -0.5};

/* r_F = (1.5, -2.5); dy = A_F w with (A_F'A_F) w = -r_F: w = (-11/6, 13/6),
 * dy = (-11/6, 13/6, 1/3). The bounded columns' normals move by -A'dy = (1.5,
 * -2.5), relative 1.5 / 3.5 and 2.5 / 1: move 2.5. */
static int lp_exact(void)
{
    TestProblem t;
    lp(&t, 0);
    SprucePresolver *p = bare(&t.p, 0);
    CHECK(p && spruce_reduced(p)->n == 4 && spruce_reduced(p)->A.rows == 3);
    const Recovered off = recover(p, SPRUCE_PRIMAL_DUAL, 0, 10.0, LP_X, LP_Y, LP_Z);
    const Recovered on = recover(p, SPRUCE_PRIMAL_DUAL, 1, 10.0, LP_X, LP_Y, LP_Z);
    const Recovered plain = recover(p, SPRUCE_PRIMAL_DUAL, 0, 0.1, LP_X, LP_Y, LP_Z);
    CHECK(off.status == SPRUCE_OK && on.status == SPRUCE_OK);
    /* r_F stays in stationarity within the tolerance, and goes into z beyond it */
    CHECK(off.z[0] == 0.0 && off.z[1] == 0.0);
    CHECK(near(plain.z[0], -1.5, 1e-15) && near(plain.z[1], 2.5, 1e-15));
    const double dy[] = {-11.0 / 6.0, 13.0 / 6.0, 1.0 / 3.0};
    for (int i = 0; i < 3; ++i) CHECK(near(on.y[i], LP_Y[i] + dy[i], 1e-14));
    CHECK(fabs(on.z[0]) <= 1e-15 && fabs(on.z[1]) <= 1e-15);
    CHECK(near(on.z[2], -2.0, 1e-14) && near(on.z[3], -3.0, 1e-14));
    for (int j = 0; j < 4; ++j) CHECK(on.x[j] == LP_X[j]);
    const SpruceFreeReport *r = &on.report;
    CHECK(r->columns == 2 && r->rows == 3 && r->applied && !r->refused);
    CHECK(r->iterations >= 1 && r->iterations <= 3);
    CHECK(near(r->residual, 2.5, 1e-15) && r->residual_after <= 1e-15);
    CHECK(near(r->step, 13.0 / 6.0, 1e-14) && near(r->move, 2.5, 1e-14));
    /* the request alone changes nothing without the flag */
    CHECK(off.report.applied == (int32_t) 0xABABABAB);
    spruce_free(p);
    return 0;
}

/* Two reports alike but for their time. */
static bool same_report(const SpruceFreeReport *a, const SpruceFreeReport *b)
{
    return a->columns == b->columns && a->rows == b->rows &&
           a->iterations == b->iterations && a->applied == b->applied &&
           a->refused == b->refused && a->residual == b->residual &&
           a->residual_after == b->residual_after && a->step == b->step &&
           a->move == b->move;
}

/* The same with the reduced problem released, before any recovery or after one,
 * twice, and presolved again: a request reads the system the release kept, which
 * the next presolve drops, and recovers what it would from the reduced problem. */
static int lp_released(void)
{
    TestProblem t;
    lp(&t, 0);
    SprucePresolver *held = bare(&t.p, 0), *p = bare(&t.p, 0);
    CHECK(held && p);
    const Recovered reference =
        recover(held, SPRUCE_PRIMAL_DUAL, 1, 10.0, LP_X, LP_Y, LP_Z);
    CHECK(reference.status == SPRUCE_OK && reference.report.applied);
    spruce_release_reduced(p);
    CHECK(spruce_reduced(p) == NULL);
    const Recovered first =
        recover(p, SPRUCE_PRIMAL_DUAL, 1, 10.0, LP_X, LP_Y, LP_Z);
    CHECK(same(&reference, &first, 4, 3));
    CHECK(same_report(&reference.report, &first.report));
    spruce_release_reduced(p);
    const Recovered again =
        recover(p, SPRUCE_PRIMAL_DUAL, 1, 10.0, LP_X, LP_Y, LP_Z);
    CHECK(same(&reference, &again, 4, 3));
    CHECK(spruce_presolve(p) == SPRUCE_OK && spruce_reduced(p) != NULL);
    const Recovered presolved =
        recover(p, SPRUCE_PRIMAL_DUAL, 1, 10.0, LP_X, LP_Y, LP_Z);
    CHECK(same(&reference, &presolved, 4, 3));
    spruce_release_reduced(held);
    const Recovered after =
        recover(held, SPRUCE_PRIMAL_DUAL, 1, 10.0, LP_X, LP_Y, LP_Z);
    CHECK(same(&reference, &after, 4, 3));
    spruce_free(held);
    spruce_free(p);
    return 0;
}

/* A move beyond the tolerance (2.5 > 1) refuses the change: the point is the one
 * recovered without the flag. FARKAS ignores the flag. */
static int lp_refused_and_farkas(void)
{
    TestProblem t;
    lp(&t, 0);
    SprucePresolver *p = bare(&t.p, 0);
    CHECK(p);
    const Recovered off = recover(p, SPRUCE_PRIMAL_DUAL, 0, 1.0, LP_X, LP_Y, LP_Z);
    const Recovered on = recover(p, SPRUCE_PRIMAL_DUAL, 1, 1.0, LP_X, LP_Y, LP_Z);
    CHECK(on.status == SPRUCE_OK && same(&off, &on, 4, 3));
    CHECK(on.report.refused && !on.report.applied &&
          near(on.report.move, 2.5, 1e-14));
    CHECK(near(on.report.residual, 2.5, 1e-15) && on.report.residual_after <= 1e-15);
    const Recovered farkas_off = recover(p, SPRUCE_FARKAS, 0, 1.0, NULL, LP_Y, LP_Z);
    const Recovered farkas_on = recover(p, SPRUCE_FARKAS, 1, 1.0, NULL, LP_Y, LP_Z);
    CHECK(farkas_on.status == SPRUCE_OK && same(&farkas_off, &farkas_on, 4, 3));
    const SpruceFreeReport zero = {0};
    CHECK(memcmp(&farkas_on.report, &zero, sizeof(zero)) == 0);
    spruce_free(p);
    return 0;
}

/* No free column (x0, x1 boxed): nothing to do, the point is recovered as without
 * the flag. */
static int no_free_columns(void)
{
    TestProblem t;
    lp(&t, 1);
    SprucePresolver *p = bare(&t.p, 0);
    CHECK(p);
    const Recovered off = recover(p, SPRUCE_PRIMAL_DUAL, 0, 10.0, LP_X, LP_Y, LP_Z);
    const Recovered on = recover(p, SPRUCE_PRIMAL_DUAL, 1, 10.0, LP_X, LP_Y, LP_Z);
    CHECK(on.status == SPRUCE_OK && same(&off, &on, 4, 3));
    const SpruceFreeReport zero = {0};
    CHECK(memcmp(&on.report, &zero, sizeof(zero)) == 0);
    spruce_free(p);
    return 0;
}

/* A free column in an inequality row only, x0 + x1 >= 1, with r_F = 1 - 0.5. Where
 * x leaves the row a slack of 0.5, y of the row is complementary to it and stays:
 * there is no row to move. Where x meets the row, y moves like a bounded column's
 * normal: dy = -0.5, and y_0 = -1 keeps its sign; the move is 0.5 / max(1, 0.5) of
 * y_0 and 0.5 / max(1, 0.6) of z_1. */
static int inequality_rows(void)
{
    TestProblem t;
    const double A[] = {1, 1, 0, 1};
    const double rl[] = {1, 2}, ru[] = {INFINITY, 2};
    const double cl[] = {-INFINITY, 0}, cu[] = {INFINITY, INFINITY}, c[] = {1, 1};
    test_problem(&t, 2, 2, A, rl, ru, cl, cu, c);
    SprucePresolver *p = bare(&t.p, 0);
    CHECK(p);
    const double slack[] = {-0.5, 2}, y[] = {-0.5, 0.1}, z[] = {0, -0.6};
    const Recovered off = recover(p, SPRUCE_PRIMAL_DUAL, 0, 0.1, slack, y, z);
    const Recovered on = recover(p, SPRUCE_PRIMAL_DUAL, 1, 0.1, slack, y, z);
    CHECK(on.status == SPRUCE_OK && same(&off, &on, 2, 2));
    CHECK(on.report.columns == 1 && on.report.rows == 0 && !on.report.applied);
    CHECK(on.report.residual == 0.5 && on.report.residual_after == 0.5);
    const double met[] = {-1, 2 + 1e-9};
    const Recovered at = recover(p, SPRUCE_PRIMAL_DUAL, 1, 1e-8, met, y, z);
    CHECK(at.status == SPRUCE_OK && at.report.rows == 1 && at.report.refused);
    const Recovered moved = recover(p, SPRUCE_PRIMAL_DUAL, 1, 0.5, met, y, z);
    CHECK(moved.status == SPRUCE_OK && moved.report.applied);
    CHECK(moved.y[0] == -1.0 && moved.report.move == 0.5);
    CHECK(moved.report.residual_after == 0.0 && moved.z[0] == 0.0);
    spruce_free(p);
    return 0;
}

/* Two copies of one free column with costs 1 and 3: A_F = [a a], a = (1, 2), has
 * rank 1 and r_F = (1, 3) lies outside the range of A_F'. The least-norm
 * least-squares dy = -a (1 + 3) / (2 |a|^2) = (-0.4, -0.8) leaves (-1, 1). */
static int rank_deficient(void)
{
    TestProblem t;
    const double A[] = {1, 1, 1, 2, 2, -1};
    const double b[] = {1, 0};
    const double cl[] = {-INFINITY, -INFINITY, 0},
                 cu[] = {INFINITY, INFINITY, INFINITY};
    const double c[] = {1, 3, 0};
    test_problem(&t, 2, 3, A, b, b, cl, cu, c);
    SprucePresolver *p = bare(&t.p, 0);
    CHECK(p && spruce_reduced(p)->n == 3);
    const double x[] = {0.1, 0.2, 0.7}, y[] = {0, 0}, z[] = {0, 0, 0};
    const Recovered on = recover(p, SPRUCE_PRIMAL_DUAL, 1, 1.0, x, y, z);
    CHECK(on.status == SPRUCE_OK && on.report.applied);
    CHECK(near(on.y[0], -0.4, 1e-14) && near(on.y[1], -0.8, 1e-14));
    /* what A_F cannot reach, (-1, 1), is within the tolerance at its scale (3 and
     * 5): it stays in stationarity, z_F as the correction set it */
    CHECK(on.z[0] == 0.0 && on.z[1] == 0.0);
    CHECK(on.report.residual == 3.0 && near(on.report.residual_after, 1.0, 1e-14));
    CHECK(near(on.report.move, 0.4, 1e-14)); /* z_2 moves by -(dy0 - dy1) */
    CHECK(on.report.iterations <= 2);
    spruce_free(p);
    return 0;
}

/* A QP with Q coupling free and bounded columns, R with a negative weight and an
 * offset h_R (x4 is fixed, and the reduced c holds R'D h_R): the free columns of
 * the input are stationary after recovery, as the input's own gradient says.
 *   min ½ x'Qx + ½ (Rx)'D(Rx) + c'x  s.t.  x0 + x1 + x2 + x4 = 3,
 *   -x0 + x1 + x3 = 1,  x0 + x3 <= 10,  x0, x1 free, x2, x3 >= 0, x4 = 2. */
static int qp_exact(void)
{
    TestProblem t;
    const double A[] = {1, 1, 1, 0, 1, -1, 1, 0, 1, 0, 1, 0, 0, 1, 0};
    const double rl[] = {3, 1, -INFINITY}, ru[] = {3, 1, 10};
    const double cl[] = {-INFINITY, -INFINITY, 0, 0, 2};
    const double cu[] = {INFINITY, INFINITY, INFINITY, INFINITY, 2};
    const double c[] = {1, -1, 0.5, 2, 1};
    test_problem(&t, 3, 5, A, rl, ru, cl, cu, c);
    const double Q[25] = {2, 0, 1, 0,    0, 0, 1, 0, -0.5, 0, 1, 0, 0,
                          0, 0, 0, -0.5, 0, 0, 0, 0, 0,    0, 0, 0};
    test_quadratic(&t, Q);
    const double R[] = {1, 0, 0, 1, 1, 0, 1, 1, 0, 0}, D[] = {-1.5, 0.8};
    test_factor(&t, 2, R, D);
    SprucePresolver *p = bare(&t.p, 1);
    CHECK(p && spruce_reduced(p)->n == 4 && spruce_reduced(p)->R.rows == 2);
    CHECK(spruce_reduced(p)->c[0] == 1.0 - 3.0); /* c + R'D h_R, h_R = (2, 0) */
    const double x[] = {0.3, 0.9, 0.2, 0.4}, y[] = {0.7, -1.1, 0.25};
    const double z[] = {0, 0, -0.3, -0.1};
    const Recovered off = recover(p, SPRUCE_PRIMAL_DUAL, 0, 0.5, x, y, z);
    const Recovered on = recover(p, SPRUCE_PRIMAL_DUAL, 1, 0.5, x, y, z);
    const Recovered plain = recover(p, SPRUCE_PRIMAL_DUAL, 0, 1e-9, x, y, z);
    CHECK(off.status == SPRUCE_OK && on.status == SPRUCE_OK && on.report.applied);
    CHECK(on.report.columns == 2 && on.report.rows == 2);
    CHECK(fabs(plain.z[0]) > 0.1 || fabs(plain.z[1]) > 0.1); /* r_F, beyond 1e-9 */
    CHECK(fabs(on.z[0]) <= 1e-14 && fabs(on.z[1]) <= 1e-14);
    CHECK(on.report.residual_after <= 1e-14);
    CHECK(on.y[2] == off.y[2]); /* x leaves the inequality row slack: y stays */
    for (int j = 0; j < 5; ++j) CHECK(on.x[j] == off.x[j]);
    /* released before recovering: the kept system holds Q's and R's parts */
    spruce_release_reduced(p);
    const Recovered released = recover(p, SPRUCE_PRIMAL_DUAL, 1, 0.5, x, y, z);
    CHECK(same(&on, &released, 5, 3) && same_report(&on.report, &released.report));
    spruce_free(p);
    return 0;
}

/* A cone's normal moves as a slice: x0 free, (x1, x2, x3) in SOC, x0 + x1 = 1,
 * x0 + x2 = 0, at y = (2, -0.5): r_F = 2.5, dy = (-1.25, -1.25), dz_K = (1.25,
 * 1.25, 0), and the move is ||dz_K|| / max(1, max |z_K|) = 1.25 sqrt 2 / 2. */
static int cone_move(void)
{
    TestProblem t;
    const double A[] = {1, 1, 0, 0, 1, 0, 1, 0};
    const double b[] = {1, 0};
    const double cl[] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    const double cu[] = {INFINITY, INFINITY, INFINITY, INFINITY};
    const double c[] = {1, 0, 0, 0};
    test_problem(&t, 2, 4, A, b, b, cl, cu, c);
    const int32_t members[] = {1, 2, 3};
    const SpruceCone soc = {SPRUCE_SOC, 3, 0, 0.0, members};
    t.p.n_cones = 1;
    t.p.cones = &soc;
    SprucePresolver *p = bare(&t.p, 0);
    CHECK(p && spruce_reduced(p)->n == 4 && spruce_reduced(p)->n_cones == 1);
    const double x[] = {0.5, 0.5, -0.5, 0.1}, y[] = {2, -0.5}, z[] = {0, -2, 0.5, 0};
    const Recovered on = recover(p, SPRUCE_PRIMAL_DUAL, 1, 1.0, x, y, z);
    CHECK(on.status == SPRUCE_OK && on.report.applied);
    CHECK(near(on.report.move, 1.25 * sqrt(2.0) / 2.0, 1e-14));
    CHECK(near(on.y[0], 0.75, 1e-14) && near(on.y[1], -1.75, 1e-14));
    CHECK(fabs(on.z[0]) <= 1e-15 && near(on.z[1], -0.75, 1e-14));
    CHECK(near(on.z[2], 1.75, 1e-14) && on.z[3] == 0.0);
    spruce_free(p);
    return 0;
}

/* Where a column's stationarity residual goes: with an empty tape, the boxed x0 and
 * x1 inside their bounds miss stationarity by 1e-9 and 1e-4 at y. At the tolerance
 * 1e-7 x0 keeps the z it was given, 0, and its residual, at the scale of its terms
 * (|c0| + |y0| + |y2| = 2.4); x1's residual, beyond it, goes into z1 (and so x2's
 * and x3's, 1e-9 and 1e-4 with their bounds active). At the tolerance 0 every
 * residual goes into z, and a Farkas certificate's z is derived whatever the
 * tolerance. */
static int residual_placement(void)
{
    TestProblem t;
    lp(&t, 1);
    SprucePresolver *p = bare(&t.p, 0);
    CHECK(p);
    const double y[] = {-1.2 + 1e-9, 1.8 + 1e-4, 0.2}, z[] = {0, 0, -2, -3};
    const Recovered kept = recover(p, SPRUCE_PRIMAL_DUAL, 0, 1e-7, LP_X, y, z);
    const Recovered derived = recover(p, SPRUCE_PRIMAL_DUAL, 0, 0.0, LP_X, y, z);
    CHECK(kept.status == SPRUCE_OK && derived.status == SPRUCE_OK);
    CHECK(kept.z[0] == 0.0 && near(kept.z[1], -1e-4, 1e-9));
    CHECK(near(derived.z[0], -1e-9, 1e-6) && derived.z[1] == kept.z[1]);
    CHECK(kept.z[2] == -2.0 && near(kept.z[3], -3.0 - 1e-4, 1e-9)); /* x2 as x0 */
    for (int i = 0; i < 3; ++i) CHECK(kept.y[i] == y[i] && derived.y[i] == y[i]);
    const Recovered farkas = recover(p, SPRUCE_FARKAS, 0, 1e-7, NULL, y, z);
    const Recovered farkas0 = recover(p, SPRUCE_FARKAS, 0, 0.0, NULL, y, z);
    CHECK(farkas.status == SPRUCE_OK && same(&farkas, &farkas0, 4, 3));
    CHECK(near(farkas.z[0], 1.0, 1e-8)); /* -(y0 + y2) */
    spruce_free(p);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(lp_exact, failures);
    RUN(lp_released, failures);
    RUN(lp_refused_and_farkas, failures);
    RUN(no_free_columns, failures);
    RUN(inequality_rows, failures);
    RUN(rank_deficient, failures);
    RUN(qp_exact, failures);
    RUN(cone_move, failures);
    RUN(residual_placement, failures);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
