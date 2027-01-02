/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The elimination rules, singleton columns and doubleton rows, through the
 * public interface: the reduced problem is checked and solved by hand, and the
 * recovered point must satisfy the KKT or certificate conditions of the original
 * problem. The rules of other modules are switched off where they could change the
 * reduced problem; the test of a problem solved completely runs every rule. */

#include "certificates.h"
#include "conic_problem.h"
#include "test.h"

#include <spruce/spruce.h>

/* ---- The rules through the public interface ----------------------------- */

/* Options under which only the trivial rules and the elimination rules change the
 * problem, so that the reduced problems are those solved here. */
static SpruceOptions *elimination_alone(void)
{
    static const char *const others[] = {"rule_dual_fixing",
                                         "rule_propagation",
                                         "rule_redundant_rows",
                                         "rule_parallel_rows",
                                         "rule_parallel_columns",
                                         "relax_bounds",
                                         "rule_singleton_inequalities",
                                         "rule_doubleton_inequalities",
                                         "rule_projection"};
    SpruceOptions *o = spruce_options_create(SPRUCE_PRESET_IPM);
    for (size_t k = 0; o && k < sizeof(others) / sizeof(others[0]); ++k)
        if (spruce_options_set(o, others[k], 0.0) != SPRUCE_OK)
        {
            spruce_options_free(o);
            return NULL;
        }
    return o;
}

static SprucePresolver *presolve(const TestProblem *t, bool alone)
{
    SpruceOptions *o = alone ? elimination_alone() : NULL;
    SprucePresolver *p = NULL;
    if ((alone && !o) || spruce_create(&t->p, o, &p) != SPRUCE_OK ||
        spruce_presolve(p) != SPRUCE_OK)
    {
        spruce_free(p);
        p = NULL;
    }
    spruce_options_free(o);
    return p;
}

/* Recovers a primal-dual point of t from one of the reduced problem; returns the KKT
 * violation of the hand solution on the reduced problem and of the result on t. */
static double recover_api(const SprucePresolver *p, const TestProblem *t,
                          const double *xr, const double *yr, const double *zr,
                          double *x, double *y, double *z)
{
    const SpruceRequest request = {SPRUCE_PRIMAL_DUAL, false, 1e-9};
    const SprucePointView view = {xr, yr, zr, NULL};
    SprucePoint original = {x, y, z, NULL};
    if (spruce_recover(p, &request, &view, &original) != SPRUCE_OK) return INFINITY;
    return fmax(test_kkt(spruce_reduced(p), xr, yr, zr), test_kkt(&t->p, x, y, z));
}

/* Two singleton columns in equality rows; the free one takes its row along.
 *   min x0 + 2 x1 + x2 + x3  s.t.  x0 + x1 + x2 = 4,  x0 - x1 + x3 = 1,
 *   x0, x1 in [0, 10], x2 >= 0, x3 free. */
static int rule_singleton_columns(void)
{
    TestProblem t;
    const double A[] = {1, 1, 1, 0, 1, -1, 0, 1};
    const double rl[] = {4, 1}, ru[] = {4, 1};
    const double cl[] = {0, 0, 0, -INFINITY}, cu[] = {10, 10, INFINITY, INFINITY};
    const double c[] = {1, 2, 1, 1};
    test_problem(&t, 2, 4, A, rl, ru, cl, cu, c);
    SprucePresolver *p = presolve(&t, true);
    CHECK(p != NULL);
    const SpruceProblem *r = spruce_reduced(p);
    /* Reduced: min -x0 + 2 x1 + 5 s.t. x0 + x1 <= 4. */
    CHECK(r->n == 2 && r->A.rows == 1 && r->A.nnz == 2 && r->c0 == 5.0);
    CHECK(r->c[0] == -1.0 && r->c[1] == 2.0);
    CHECK(isinf(r->row_lower[0]) && r->row_upper[0] == 4.0);
    const double xr[] = {4, 0}, yr[] = {1}, zr[] = {0, -3};
    double x[4], y[2], z[4];
    CHECK(recover_api(p, &t, xr, yr, zr, x, y, z) < 1e-12);
    CHECK(x[2] == 0.0 && x[3] == -3.0 && y[0] == 0.0 && y[1] == -1.0);
    spruce_free(p);
    /* The same columns in inequality rows stay. */
    const double rl2[] = {-INFINITY, -INFINITY};
    test_problem(&t, 2, 4, A, rl2, ru, cl, cu, c);
    p = presolve(&t, true);
    CHECK(p && spruce_reduced(p)->n == 4 && spruce_reduced(p)->A.nnz == 6);
    spruce_free(p);
    return 0;
}

/* The problem of rule_singleton_columns, with the singleton columns of
 * inequalities: in x0 + x1 <= 4, which the substitutions leave, the cost of x0
 * pushes the row to its upper side, which it meets before x0 <= 10. x0 goes with the
 * row, x1 <= 4 moves to x1, and the cost of x1 fixes it at 0: nothing is left. */
static int rule_singleton_inequalities(void)
{
    TestProblem t;
    const double A[] = {1, 1, 1, 0, 1, -1, 0, 1};
    const double rl[] = {4, 1}, ru[] = {4, 1};
    const double cl[] = {0, 0, 0, -INFINITY}, cu[] = {10, 10, INFINITY, INFINITY};
    const double c[] = {1, 2, 1, 1};
    test_problem(&t, 2, 4, A, rl, ru, cl, cu, c);
    SpruceOptions *o = elimination_alone();
    SprucePresolver *p = NULL;
    CHECK(o &&
          spruce_options_set(o, "rule_singleton_inequalities", 1.0) == SPRUCE_OK);
    const SpruceStatus created = spruce_create(&t.p, o, &p);
    spruce_options_free(o);
    CHECK(created == SPRUCE_OK && spruce_presolve(p) == SPRUCE_OK);
    double steps = 0.0;
    CHECK(spruce_stat(p, "singleton_inequalities.steps", &steps) == SPRUCE_OK &&
          steps == 1.0);
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r->n == 0 && r->A.rows == 0 && r->c0 == 1.0);
    const double none[1] = {0};
    double x[4], y[2], z[4];
    CHECK(recover_api(p, &t, none, none, none, x, y, z) < 1e-12);
    CHECK(x[0] == 4.0 && x[1] == 0.0 && x[2] == 0.0 && x[3] == -3.0);
    CHECK(y[0] == 0.0 && y[1] == -1.0);
    spruce_free(p);
    return 0;
}

/* A singleton column implied free by its row: after the substitution the row's
 * remaining sides are implied too. x0 + x1 + x2 = 4, x0 + x1 >= 1, x2 in [0, u2],
 * x0, x1 in [0, u], min x0 + 2 x1 + x2. */
static int rule_implied_free(void)
{
    TestProblem t;
    const double A[] = {1, 1, 1, 1, 1, 0};
    const double rl[] = {4, 1}, ru[] = {4, INFINITY}, cl[] = {0, 0, 0};
    const double c[] = {1, 2, 1};
    double x[3], y[2], z[3];
    /* x0, x1 <= 1: x2 >= 2 > 0 always, the row goes. */
    const double cu[] = {1, 1, INFINITY};
    test_problem(&t, 2, 3, A, rl, ru, cl, cu, c);
    SprucePresolver *p = presolve(&t, true);
    CHECK(p != NULL);
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r->n == 2 && r->A.rows == 1 && r->c0 == 4.0);
    CHECK(r->c[0] == 0.0 && r->c[1] == 1.0 && r->row_lower[0] == 1.0);
    const double xr[] = {1, 0}, yr[] = {-0.5}, zr[] = {0.5, -0.5};
    CHECK(recover_api(p, &t, xr, yr, zr, x, y, z) < 1e-12);
    CHECK(x[2] == 3.0 && y[0] == -1.0);
    spruce_free(p);
    /* x0, x1 <= 3, x2 <= 10: x2 <= 10 is implied, x2 >= 0 is not; the row keeps
     * x0 + x1 <= 4 only. */
    const double cu2[] = {3, 3, 10};
    test_problem(&t, 2, 3, A, rl, ru, cl, cu2, c);
    p = presolve(&t, true);
    CHECK(p != NULL);
    r = spruce_reduced(p);
    CHECK(r->n == 2 && r->A.rows == 2 && isinf(r->row_lower[0]));
    CHECK(r->row_upper[0] == 4.0);
    const double xr2[] = {2, 0}, yr2[] = {0, 0}, zr2[] = {0, -1};
    CHECK(recover_api(p, &t, xr2, yr2, zr2, x, y, z) < 1e-12);
    CHECK(x[2] == 2.0 && y[0] == -1.0);
    spruce_free(p);
    return 0;
}

/* Of two singleton columns in a row, the free one goes and the row with it; the
 * other is left empty and fixed.
 *   min x0 + x1 + x2 + x3  s.t.  x0 + x1 + x2 = 4,  x0 + x3 <= 3,
 *   x0 in [0, 10], x1 in [0, 1], x2 free, x3 in [0, 1]. */
static int rule_prefers_free(void)
{
    TestProblem t;
    const double A[] = {1, 1, 1, 0, 1, 0, 0, 1};
    const double rl[] = {4, -INFINITY}, ru[] = {4, 3};
    const double cl[] = {0, 0, -INFINITY, 0}, cu[] = {10, 1, INFINITY, 1};
    const double c[] = {1, 1, 1, 1};
    test_problem(&t, 2, 4, A, rl, ru, cl, cu, c);
    SprucePresolver *p = presolve(&t, true);
    CHECK(p != NULL);
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r->n == 2 && r->A.rows == 1 && r->c[0] == 0.0 && r->c[1] == 1.0);
    const double xr[] = {1, 0}, yr[] = {0}, zr[] = {0, -1};
    double x[4], y[2], z[4];
    CHECK(recover_api(p, &t, xr, yr, zr, x, y, z) < 1e-12);
    CHECK(x[1] == 0.0 && x[2] == 3.0 && y[0] == -1.0);
    spruce_free(p);
    return 0;
}

/* A quadratic singleton column is substituted where nnz(A) + nnz(Q) does not grow:
 *   min ½ x0² + x1 + x2  s.t.  x0 + x1 + x2 = 4,  x2 + x3 <= 3,
 *   x0 in [l0, u0], x1, x2 in [0, 10], x3 in [0, 1].
 * Free, x0 takes row 0 along (A loses 3 entries) and gives Q the block of e = (-1,
 * -1) over (x1, x2) for its diagonal (Q gains 2): fill -1. Bounded, x0 would leave
 * row 0 behind with one entry less: fill +1, refused, and x1 goes instead. */
static int rule_singleton_quadratic(void)
{
    TestProblem t;
    const double A[] = {1, 1, 1, 0, 0, 0, 1, 1};
    const double rl[] = {4, -INFINITY}, ru[] = {4, 3};
    const double cl[] = {-INFINITY, 0, 0, 0}, cu[] = {INFINITY, 10, 10, 1};
    const double c[] = {0, 1, 1, 0};
    test_problem(&t, 2, 4, A, rl, ru, cl, cu, c);
    const double Q[16] = {[0] = 1.0};
    test_quadratic(&t, Q);
    SprucePresolver *p = presolve(&t, true);
    CHECK(p != NULL);
    const SpruceProblem *r = spruce_reduced(p);
    /* Reduced: min ½ (x1 + x2)² - 3 x1 - 3 x2 + 8 s.t. x2 + x3 <= 3. */
    CHECK(r->n == 3 && r->A.rows == 1 && r->Q.nnz == 3 && r->c0 == 8.0);
    CHECK(r->c[0] == -3.0 && r->c[1] == -3.0 && r->c[2] == 0.0);
    const double xr[] = {3, 0, 0}, yr[] = {0}, zr[] = {0, 0, 0};
    double x[4], y[2], z[4];
    CHECK(recover_api(p, &t, xr, yr, zr, x, y, z) < 1e-12);
    CHECK(x[0] == 1.0 && y[0] == -1.0);
    spruce_free(p);
    t.col_lo[0] = -10;
    t.col_hi[0] = 10;
    p = presolve(&t, true);
    CHECK(p != NULL);
    r = spruce_reduced(p);
    /* Reduced: min ½ x0² - x0 + 4 s.t. -6 <= x0 + x2 <= 4, x2 + x3 <= 3. */
    CHECK(r->n == 3 && r->A.rows == 2 && r->c[0] == -1.0 && r->c[1] == 0.0);
    CHECK(r->row_lower[0] == -6.0 && r->row_upper[0] == 4.0);
    const double xb[] = {1, 1, 0.5}, yb[] = {0, 0};
    CHECK(recover_api(p, &t, xb, yb, zr, x, y, z) < 1e-12);
    CHECK(x[1] == 2.0 && y[0] == -1.0);
    spruce_free(p);
    return 0;
}

/* x0 becomes a singleton column only when the doubleton row 1 goes with x3; row 0,
 * where x0 is left, does not change, so the rule finds it through the column.
 *   min x0 + x1 + 2 x2 + x3  s.t.  x0 + x1 + x2 = 6,  x0 - x3 = 1,  x1 + x2 >= 1,
 *   x0 in [0, 20], x1, x2, x3 in [0, 10]. */
static int rule_singleton_cascade(void)
{
    TestProblem t;
    const double A[] = {1, 1, 1, 0, 1, 0, 0, -1, 0, 1, 1, 0};
    const double rl[] = {6, 1, 1}, ru[] = {6, 1, INFINITY};
    const double cl[] = {0, 0, 0, 0}, cu[] = {20, 10, 10, 10}, c[] = {1, 1, 2, 1};
    test_problem(&t, 3, 4, A, rl, ru, cl, cu, c);
    SprucePresolver *p = presolve(&t, true);
    CHECK(p != NULL);
    const SpruceProblem *r = spruce_reduced(p);
    /* x3 goes first, moving x0 into [1, 11]; then x0 goes, and row 0 keeps
     * x1 + x2 <= 5 (its lower side -5 is implied). Reduced: min -x1 + 11. */
    CHECK(r->n == 2 && r->A.rows == 2 && r->c0 == 11.0);
    CHECK(r->c[0] == -1.0 && r->c[1] == 0.0);
    CHECK(isinf(r->row_lower[0]) && r->row_upper[0] == 5.0);
    const double xr[] = {5, 0}, yr[] = {1, 0}, zr[] = {0, -1};
    double x[4], y[3], z[4];
    CHECK(recover_api(p, &t, xr, yr, zr, x, y, z) < 1e-12);
    CHECK(x[0] == 1.0 && x[3] == 0.0 && y[0] == -1.0 && y[1] == 0.0);
    spruce_free(p);
    return 0;
}

/* x0 - 2 x1 = 0 is a doubleton; x0 has fewer entries and goes, bounding x1 by 2.
 *   min -x0 + x1 + x2  s.t.  x0 - 2 x1 = 0,  x0 + x1 + x2 <= 6,  x1 + x2 >= 1,
 *   x0 in [0, 4], x1, x2 in [0, 10]. */
static int rule_doubleton_equations(void)
{
    TestProblem t;
    const double A[] = {1, -2, 0, 1, 1, 1, 0, 1, 1};
    const double rl[] = {0, -INFINITY, 1}, ru[] = {0, 6, INFINITY};
    const double cl[] = {0, 0, 0}, cu[] = {4, 10, 10}, c[] = {-1, 1, 1};
    test_problem(&t, 3, 3, A, rl, ru, cl, cu, c);
    SprucePresolver *p = presolve(&t, true);
    CHECK(p != NULL);
    const SpruceProblem *r = spruce_reduced(p);
    /* Reduced: min -x1 + x2 s.t. 3 x1 + x2 <= 6, x1 + x2 >= 1, x1 in [0, 2]. */
    CHECK(r->n == 2 && r->A.rows == 2 && r->A.nnz == 4 && r->col_upper[0] == 2.0);
    CHECK(r->c[0] == -1.0 && r->A.val[0] == 3.0 && r->row_upper[0] == 6.0);
    const double xr[] = {2, 0}, yr[] = {0, 0}, zr[] = {1, -1};
    double x[3], y[3], z[3];
    CHECK(recover_api(p, &t, xr, yr, zr, x, y, z) < 1e-12);
    CHECK(x[0] == 4.0 && y[0] == 0.5);
    spruce_free(p);
    /* As an inequality the row stays. */
    const double rl2[] = {-INFINITY, -INFINITY, 1};
    test_problem(&t, 3, 3, A, rl2, ru, cl, cu, c);
    p = presolve(&t, true);
    CHECK(p && spruce_reduced(p)->n == 3 && spruce_reduced(p)->A.rows == 3);
    spruce_free(p);
    return 0;
}

/* In x0 - x1 = 0 the shorter column x0 has a quadratic term, so the linear x1 goes
 * and x0 takes its bounds.
 *   min ½ x0² - 5 x0  s.t.  x0 - x1 = 0,  x1 + x2 <= 4,  x1 - x2 >= -2,
 *   x0 free, x1, x2 in [0, 10]. */
static int rule_doubleton_quadratic(void)
{
    TestProblem t;
    const double A[] = {1, -1, 0, 0, 1, 1, 0, 1, -1};
    const double rl[] = {0, -INFINITY, -2}, ru[] = {0, 4, INFINITY};
    const double cl[] = {-INFINITY, 0, 0}, cu[] = {INFINITY, 10, 10};
    const double c[] = {-5, 0, 0};
    test_problem(&t, 3, 3, A, rl, ru, cl, cu, c);
    const double Q[9] = {[0] = 1.0};
    test_quadratic(&t, Q);
    SprucePresolver *p = presolve(&t, true);
    CHECK(p != NULL);
    const SpruceProblem *r = spruce_reduced(p);
    /* Reduced: min ½ x0² - 5 x0 s.t. x0 + x2 <= 4, x0 - x2 >= -2, x0 in [0, 10]. */
    CHECK(r->n == 2 && r->A.rows == 2 && r->Q.nnz == 1);
    CHECK(r->col_lower[0] == 0.0 && r->col_upper[0] == 10.0);
    const double xr[] = {4, 0}, yr[] = {1, 0}, zr[] = {0, -1};
    double x[3], y[3], z[3];
    CHECK(recover_api(p, &t, xr, yr, zr, x, y, z) < 1e-12);
    CHECK(x[1] == 4.0 && y[0] == 1.0);
    spruce_free(p);
    return 0;
}

/* Two doubletons collapse completely, with every rule on.
 *   min x0 + x1 + x2  s.t.  x0 + x1 = 2,  x1 - x2 = 0,
 *   x0 in [0, 5], x1 in [0, 1], x2 in [0.5, 3]: x = (1.5, 0.5, 0.5). */
static int rule_chain_solved(void)
{
    TestProblem t;
    const double A[] = {1, 1, 0, 0, 1, -1};
    const double rl[] = {2, 0}, ru[] = {2, 0};
    const double cl[] = {0, 0, 0.5}, cu[] = {5, 1, 3}, c[] = {1, 1, 1};
    test_problem(&t, 2, 3, A, rl, ru, cl, cu, c);
    SprucePresolver *p = presolve(&t, false);
    CHECK(p != NULL);
    CHECK(spruce_reduced(p)->n == 0 && spruce_reduced(p)->A.rows == 0);
    CHECK(fabs(spruce_reduced(p)->c0 - 2.5) < 1e-12);
    const SpruceRequest request = {SPRUCE_PRIMAL_DUAL, false, 1e-9};
    const SprucePointView none = {NULL, NULL, NULL, NULL};
    double x[3], y[2], z[3];
    SprucePoint original = {x, y, z, NULL};
    CHECK(spruce_recover(p, &request, &none, &original) == SPRUCE_OK);
    CHECK(test_kkt(&t.p, x, y, z) < 1e-12);
    CHECK(fabs(x[0] - 1.5) < 1e-12 && fabs(x[1] - 0.5) < 1e-12 &&
          fabs(x[2] - 0.5) < 1e-12);
    spruce_free(p);
    /* x0 + x1 = 10 with x0 <= 2 and x1 <= 5 cannot hold. */
    const double A2[] = {1, 1};
    const double rl2[] = {10}, cl2[] = {0, 0}, cu2[] = {2, 5}, c2[] = {0, 0};
    test_problem(&t, 1, 2, A2, rl2, rl2, cl2, cu2, c2);
    CHECK(spruce_create(&t.p, NULL, &p) == SPRUCE_OK);
    CHECK(spruce_presolve(p) == SPRUCE_INFEASIBLE);
    spruce_free(p);
    return 0;
}

/* Certificates of reduced problems map back through the rules.
 * Farkas: x0 - x1 = 0, x0 + x2 >= 3, x1 + x2 <= 1, x in [0, 10]^3; the doubleton
 * leaves x1 + x2 >= 3 and x1 + x2 <= 1.
 * Ray: min -x0 s.t. x0 - x1 = 0, x0 - x2 >= 0, x0 >= 0, x1 free, x2 in [0, 1]. */
static int rule_certificates(void)
{
    TestProblem t;
    const double A[] = {1, -1, 0, 1, 0, 1, 0, 1, 1};
    const double rl[] = {0, 3, -INFINITY}, ru[] = {0, INFINITY, 1};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {1, 1, 1};
    test_problem(&t, 3, 3, A, rl, ru, cl, cu, c);
    SprucePresolver *p = presolve(&t, true);
    CHECK(p && spruce_reduced(p)->n == 2 && spruce_reduced(p)->A.rows == 2);
    const double yr[] = {-1, 1}, zr[] = {0, 0};
    const SprucePointView view = {NULL, yr, zr, NULL};
    double x[3], y[3], z[3];
    SprucePoint original = {x, y, z, NULL};
    const SpruceRequest farkas = {SPRUCE_FARKAS, false, 1e-9};
    CHECK(spruce_recover(p, &farkas, &view, &original) == SPRUCE_OK);
    CHECK(test_farkas_residual(&t.p, y, z) < 1e-12 &&
          test_support(&t.p, y, z) < -1.5);
    CHECK(y[0] == 1.0);
    spruce_free(p);
    const double A2[] = {1, -1, 0, 1, 0, -1};
    const double rl2[] = {0, 0}, ru2[] = {0, INFINITY};
    const double cl2[] = {0, -INFINITY, 0}, cu2[] = {INFINITY, INFINITY, 1};
    const double c2[] = {-1, 0, 0};
    test_problem(&t, 2, 3, A2, rl2, ru2, cl2, cu2, c2);
    p = presolve(&t, true);
    CHECK(p && spruce_reduced(p)->n == 2 && spruce_reduced(p)->A.rows == 1);
    double slope = 0.0;
    const double dr[] = {1, 0};
    CHECK(test_ray(spruce_reduced(p), dr, &slope) == 0.0 && slope < 0.0);
    const SprucePointView direction = {dr, NULL, NULL, NULL};
    const SpruceRequest ray = {SPRUCE_RAY, false, 1e-9};
    CHECK(spruce_recover(p, &ray, &direction, &original) == SPRUCE_OK);
    CHECK(test_ray(&t.p, x, &slope) < 1e-12 && slope < -0.5 && x[1] == 1.0);
    spruce_free(p);
    return 0;
}

/* A slack of coefficient 1 in a row of cone coordinates up to 1024: only
 * sp_unreceived_singleton admits the pivot, so the singleton columns leave it to
 * elimination, whose bound row moves x0 >= 0 into the side, and the cost of x0 into
 * the objective.
 *   min -2^-10 x0 + x1  s.t.  x0 + 1024 x1 + 1024 x2 = 2,  x0 >= 0,
 *   (x1, x2, x3) in the second-order cone. */
static int rule_clipped_singleton(void)
{
    TestProblem t;
    const double A[] = {1, 1024, 1024, 0};
    const double rl[] = {2}, ru[] = {2};
    const double cl[] = {0, -INFINITY, -INFINITY, -INFINITY};
    const double cu[] = {INFINITY, INFINITY, INFINITY, INFINITY};
    const double c[] = {-0x1p-10, 1, 0, 0};
    test_problem(&t, 1, 4, A, rl, ru, cl, cu, c);
    static const int32_t members[] = {1, 2, 3};
    const SpruceCone soc = {SPRUCE_SOC, 3, 0, 0.0, members};
    t.p.n_cones = 1;
    t.p.cones = &soc;
    SprucePresolver *p = presolve(&t, true);
    CHECK(p != NULL);
    double steps = 0.0, singletons = 0.0;
    CHECK(spruce_stat(p, "elimination.steps", &steps) == SPRUCE_OK && steps == 1.0);
    CHECK(spruce_stat(p, "singleton_columns.steps", &singletons) == SPRUCE_OK &&
          singletons == 0.0);
    /* Reduced, the empty x3 projected out of the cone: min 2 x1 + x2 - 2^-9 s.t.
     * 1024 (x1 + x2) <= 2, x1 >= |x2|, solved by x = 0 with the row slack: x0 = 2
     * and y0 = -c0 / a0 = 2^-10. */
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r->n == 2 && r->A.rows == 1 && r->A.nnz == 2 && r->c0 == -0x1p-9);
    CHECK(isinf(r->row_lower[0]) && r->row_upper[0] == 2.0);
    CHECK(r->c[0] == 2.0 && r->c[1] == 1.0);
    const double xr[] = {0, 0}, yr[] = {0}, zr[] = {-2, -1};
    const SpruceRequest request = {SPRUCE_PRIMAL_DUAL, false, 1e-9};
    const SprucePointView view = {xr, yr, zr, NULL};
    double x[4], y[1], z[4];
    SprucePoint original = {x, y, z, NULL};
    CHECK(spruce_recover(p, &request, &view, &original) == SPRUCE_OK);
    CHECK(x[0] == 2.0 && x[1] == 0.0 && y[0] == 0x1p-10 && z[0] == 0.0);
    CHECK(z[1] == -2.0 && z[2] == -1.0 && z[3] == 0.0);
    spruce_free(p);
    return 0;
}

/* Pairs of a column that tie on the key are compared by count. The free x0 is in
 * three rows of three, its other columns coordinates of a cone, which nothing
 * removes:
 *   min x1  s.t.  x0 + x1 + x2 = 1,  x0 + x3 + x4 = 2,  x0 + x3 + x5 = 3,
 *   x0 free, x1 >= |(x2, x3, x4, x5)|.
 * Its pairs on rows 0 and 1 tie, and row 0 comes first. Through it x0 would leave
 * the other rows four entries each; through row 1, which shares x3 with row 2, it
 * leaves x1 + x2 - x3 - x4 = -1 and x5 - x4 = 1. */
static int rule_tied_pivots(void)
{
    TestProblem t;
    const double A[] = {1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1};
    const double rl[] = {1, 2, 3}, ru[] = {1, 2, 3};
    const double cl[] = {-INFINITY, -INFINITY, -INFINITY,
                         -INFINITY, -INFINITY, -INFINITY};
    const double cu[] = {INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
    const double c[] = {0, 1, 0, 0, 0, 0};
    test_problem(&t, 3, 6, A, rl, ru, cl, cu, c);
    static const int32_t members[] = {1, 2, 3, 4, 5};
    const SpruceCone soc = {SPRUCE_SOC, 5, 0, 0.0, members};
    t.p.n_cones = 1;
    t.p.cones = &soc;
    SprucePresolver *p = presolve(&t, true);
    CHECK(p != NULL);
    double steps = 0.0;
    CHECK(spruce_stat(p, "elimination.steps", &steps) == SPRUCE_OK && steps == 1.0);
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r->n == 5 && r->A.rows == 2 && r->A.nnz == 6);
    CHECK(r->row_lower[0] == -1.0 && r->row_upper[0] == -1.0);
    CHECK(r->row_lower[1] == 1.0 && r->row_upper[1] == 1.0);
    /* A point of the reduced problem, on the cone's boundary; x0 = 2 - x3 - x4. */
    const double xr[] = {3, -2, 2, 0, 1};
    const SpruceRequest request = {SPRUCE_PRIMAL, false, 1e-9};
    const SprucePointView view = {xr, NULL, NULL, NULL};
    double x[6];
    SprucePoint original = {x, NULL, NULL, NULL};
    CHECK(spruce_recover(p, &request, &view, &original) == SPRUCE_OK);
    CHECK(x[0] == 0.0 && x[1] == 3.0 && x[2] == -2.0 && x[5] == 1.0);
    spruce_free(p);
    return 0;
}

/* Elimination adds no entries to the rows of cones. x0, free, is in the rows
 * x0 + x1 + x2 = 1 and x0 + x3 + x4 = 2 and in one row of a second-order cone whose
 * others are x1, ..., x4. Alone in its row of G, x0 would save one entry, three of A
 * less one that joins A and one that joins G, and it stays; in the row
 * x0 + x1 + 2 x2 + x3 it cancels x1 and goes through the first row. */
static int rule_cone_rows(void)
{
    for (int cancels = 0; cancels <= 1; ++cancels)
    {
        Conic t;
        const double A[] = {1, 1, 1, 0, 0, 1, 0, 0, 1, 1}, b[] = {1, 2};
        conic_init(&t, 2, 5, A, b, b);
        double G[5 * 5] = {0};
        const double h[5] = {0};
        for (int32_t j = 0; j < 5; ++j) G[6 * j] = 1;
        if (cancels) G[1] = 1, G[2] = 2, G[3] = 1;
        const SpruceCone soc = conic_cone(SPRUCE_SOC, 5, 0, 0);
        conic_affine(&t, 5, G, h, 1, &soc);
        SpruceOptions *o = elimination_alone();
        CHECK(o && spruce_options_set(o, "rule_singleton_columns", 0) == SPRUCE_OK &&
              spruce_options_set(o, "rule_folding", 0) == SPRUCE_OK);
        SprucePresolver *p = NULL;
        const SpruceStatus created = spruce_create(&t.p, o, &p);
        spruce_options_free(o);
        CHECK(created == SPRUCE_OK && spruce_presolve(p) == SPRUCE_OK);
        double steps = -1.0, rejected = -1.0;
        CHECK(spruce_stat(p, "elimination.steps", &steps) == SPRUCE_OK &&
              spruce_stat(p, "elimination.rejected", &rejected) == SPRUCE_OK);
        CHECK(steps == cancels && rejected == 0.0);
        const SpruceProblem *r = spruce_reduced(p);
        CHECK(r->n == 5 - cancels && r->A.rows == 2 - cancels);
        CHECK(r->G.nnz == (cancels ? 6 : 5) && r->h[0] == cancels);
        spruce_free(p);
    }
    return 0;
}

/* ---- Doubleton inequalities ---------------------------------------------- */

/* Only the trivial rules, doubleton equations and doubleton inequalities. */
static SprucePresolver *presolve_doubletons(const TestProblem *t)
{
    SpruceOptions *o = elimination_alone();
    SprucePresolver *p = NULL;
    if (!o || spruce_options_set(o, "rule_doubleton_inequalities", 1) != SPRUCE_OK ||
        spruce_options_set(o, "rule_singleton_columns", 0) != SPRUCE_OK ||
        spruce_options_set(o, "rule_folding", 0) != SPRUCE_OK ||
        spruce_create(&t->p, o, &p) != SPRUCE_OK || spruce_presolve(p) != SPRUCE_OK)
    {
        spruce_free(p);
        p = NULL;
    }
    spruce_options_free(o);
    return p;
}

static double doubleton_steps(const SprucePresolver *p)
{
    double steps = -1.0;
    return spruce_stat(p, "doubleton_inequalities.steps", &steps) == SPRUCE_OK
               ? steps
               : -1.0;
}

/* A chain x0 <= x1 <= x2, each at least one of the w:
 *   min 1.5 x2 - w0 - w1 + w2  s.t.  w0 <= x0 <= x1 <= x2,  w1 <= x1,
 *   w0 + w1 + w2 <= 5,  x >= 0,  w0, w1 in [0, 3],  w2 in [0, 1].
 * Nothing but w0 stops x0 from falling, and nothing but x2 stops x1 from rising: x0
 * = w0 and x2 = x1, which takes the cost. The optimum has w0 = w1 = x1 = 2.5. */
static int rule_doubleton_inequalities(void)
{
    TestProblem t;
    const double A[] = {-1, 0, 0, 1, 0,  0, 1, -1, 0, 0, 0, 0, 0, 1, -1,
                        0,  0, 0, 0, -1, 0, 0, 1,  0, 0, 0, 0, 1, 1, 1};
    const double rl[] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    const double ru[] = {0, 0, 0, 0, 5};
    const double cl[] = {0, 0, 0, 0, 0, 0};
    const double cu[] = {INFINITY, INFINITY, INFINITY, 3, 3, 1};
    const double c[] = {0, 0, 1.5, -1, -1, 1};
    test_problem(&t, 5, 6, A, rl, ru, cl, cu, c);
    SprucePresolver *p = presolve_doubletons(&t);
    CHECK(p && doubleton_steps(p) == 4.0); /* two rows settled, two columns gone */
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r->n == 4 && r->A.rows == 3 && r->A.nnz == 7 && r->c[0] == 1.5);
    const double xr[] = {2.5, 2.5, 2.5, 0}, yr[] = {0.75, 0.75, 0.25};
    const double zr[] = {0, 0, 0, -1.25};
    double x[6], y[5], z[6];
    CHECK(recover_api(p, &t, xr, yr, zr, x, y, z) < 1e-12);
    CHECK(x[0] == 2.5 && x[2] == 2.5 && y[2] == 1.5);
    spruce_free(p);
    return 0;
}

/* The bound of the column that settles the row:
 *   min c0 x0 + c1 x1 + x2 + x3  s.t.  a0 x0 - x1 <= s,  x0 + x2 + x3 >= 1,
 *   x0 in [0, u0],  x1 in [0, 4],  x2, x3 in [0, 1],  c1 = -1/4.
 * With u0 = 4, a0 = 1 and s = 0 the row implies it; x1 goes, and the normal of x0 at
 * the bound the two share belongs to x1, or the multiplier of the row would be
 * negative. With s = 2e-8 the row implies it only within tolerance, and x0 settles
 * nothing; nor with u0 = 3, nor with a cost that holds x0 down, nor with a0 below
 * nm.pivot of the row, by which the multiplier of the row would take what is left of
 * the stationarity of x0 a thousand times over. */
static int rule_doubleton_bounds(void)
{
    static const struct
    {
        double a0, s, u0, c0, steps;
    } cases[] = {{1, 0, 4, 0, 2},           {1, 2e-8, 4, 0, 0},
                 {1, 0, 3, 0, 0},           {1, 0, 4, 1, 0},
                 {1e-2, 0, INFINITY, 0, 2}, {1e-3, 0, INFINITY, 0, 0}};
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); ++k)
    {
        TestProblem t;
        const double A[] = {cases[k].a0, -1, 0, 0, 1, 0, 1, 1};
        const double rl[] = {-INFINITY, 1}, ru[] = {cases[k].s, INFINITY};
        const double cl[] = {0, 0, 0, 0}, cu[] = {cases[k].u0, 4, 1, 1};
        const double c[] = {cases[k].c0, -0.25, 1, 1};
        test_problem(&t, 2, 4, A, rl, ru, cl, cu, c);
        SprucePresolver *p = presolve_doubletons(&t);
        CHECK(p && doubleton_steps(p) == cases[k].steps);
        if (k == 0)
        {
            CHECK(spruce_reduced(p)->n == 3);
            const double xr[] = {4, 0, 0}, yr[] = {0}, zr[] = {0.25, -1, -1};
            double x[4], y[2], z[4];
            CHECK(recover_api(p, &t, xr, yr, zr, x, y, z) < 1e-12);
            CHECK(x[1] == 4.0 && y[0] == 0.0 && z[0] == 0.0 && z[1] == 0.25);
        }
        spruce_free(p);
    }
    return 0;
}

/* The chain min sum x_k  s.t.  -s <= x_k - x_{k+1} <= 0,  x >= 0, with s = 1e-8, as
 * some models write equations. Each row implies x_k >= 0 but for s; if that were
 * enough for x_k = x_{k+1} - s, the recovered x0 would lie below its bound by s a
 * link. It is not: the chain goes from its other end, where x_{k+1} = x_k. */
static int rule_doubleton_chain(void)
{
    TestProblem t;
    double A[(T_MAX - 1) * T_MAX] = {0}, rl[T_MAX - 1], ru[T_MAX - 1];
    double cl[T_MAX], cu[T_MAX], c[T_MAX], x[T_MAX];
    for (int32_t k = 0; k < T_MAX; ++k) cl[k] = 0, cu[k] = INFINITY, c[k] = 1;
    for (int32_t i = 0; i < T_MAX - 1; ++i)
    {
        A[i * T_MAX + i] = 1, A[i * T_MAX + i + 1] = -1;
        rl[i] = -1e-8, ru[i] = 0;
    }
    test_problem(&t, T_MAX - 1, T_MAX, A, rl, ru, cl, cu, c);
    SprucePresolver *p = presolve_doubletons(&t);
    CHECK(p && spruce_reduced(p)->n == 0);
    const double none[1] = {0};
    const SpruceRequest request = {SPRUCE_PRIMAL, false, 1e-9};
    const SprucePointView view = {none, NULL, NULL, NULL};
    SprucePoint original = {x, NULL, NULL, NULL};
    CHECK(spruce_recover(p, &request, &view, &original) == SPRUCE_OK);
    for (int32_t k = 0; k < T_MAX; ++k) CHECK(x[k] == 0.0);
    spruce_free(p);
    return 0;
}

/* rule_certificates with x0 <= x1 in place of x0 = x1, and no cost on x0, which lets
 * it rise to x1. */
static int rule_doubleton_certificates(void)
{
    TestProblem t;
    const double A[] = {1, -1, 0, 1, 0, 1, 0, 1, 1};
    const double rl[] = {-INFINITY, 3, -INFINITY}, ru[] = {0, INFINITY, 1};
    const double cl[] = {0, 0, 0}, cu[] = {10, 10, 10}, c[] = {0, 1, 1};
    test_problem(&t, 3, 3, A, rl, ru, cl, cu, c);
    SprucePresolver *p = presolve_doubletons(&t);
    CHECK(p && spruce_reduced(p)->n == 2 && spruce_reduced(p)->A.rows == 2);
    const double yr[] = {-1, 1}, zr[] = {0, 0};
    const SprucePointView view = {NULL, yr, zr, NULL};
    double x[3], y[3], z[3];
    SprucePoint original = {x, y, z, NULL};
    const SpruceRequest farkas = {SPRUCE_FARKAS, false, 1e-9};
    CHECK(spruce_recover(p, &farkas, &view, &original) == SPRUCE_OK);
    CHECK(test_farkas_residual(&t.p, y, z) < 1e-12 &&
          test_support(&t.p, y, z) < -1.5 && y[0] == 1.0);
    spruce_free(p);
    const double A2[] = {1, -1, 0, 1, 0, -1};
    const double rl2[] = {-INFINITY, 0}, ru2[] = {0, INFINITY};
    const double cl2[] = {0, -INFINITY, 0}, cu2[] = {INFINITY, INFINITY, 1};
    const double c2[] = {-1, 0, 0};
    test_problem(&t, 2, 3, A2, rl2, ru2, cl2, cu2, c2);
    p = presolve_doubletons(&t);
    CHECK(p && spruce_reduced(p)->n == 2 && spruce_reduced(p)->A.rows == 1);
    double slope = 0.0;
    const double dr[] = {1, 0};
    CHECK(test_ray(spruce_reduced(p), dr, &slope) == 0.0 && slope < 0.0);
    const SprucePointView direction = {dr, NULL, NULL, NULL};
    const SpruceRequest ray = {SPRUCE_RAY, false, 1e-9};
    CHECK(spruce_recover(p, &ray, &direction, &original) == SPRUCE_OK);
    CHECK(test_ray(&t.p, x, &slope) < 1e-12 && slope < -0.5 && x[1] == 1.0);
    spruce_free(p);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(rule_singleton_columns, failures);
    RUN(rule_singleton_inequalities, failures);
    RUN(rule_implied_free, failures);
    RUN(rule_prefers_free, failures);
    RUN(rule_singleton_quadratic, failures);
    RUN(rule_singleton_cascade, failures);
    RUN(rule_doubleton_equations, failures);
    RUN(rule_doubleton_quadratic, failures);
    RUN(rule_chain_solved, failures);
    RUN(rule_certificates, failures);
    RUN(rule_clipped_singleton, failures);
    RUN(rule_tied_pivots, failures);
    RUN(rule_doubleton_inequalities, failures);
    RUN(rule_doubleton_bounds, failures);
    RUN(rule_doubleton_chain, failures);
    RUN(rule_doubleton_certificates, failures);
    RUN(rule_cone_rows, failures);
    return failures != 0;
}
