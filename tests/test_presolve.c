/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The public interface end to end: presolve, read the reduced problem, recover. */

#include "support.h"
#include "test.h"

#include <PreFOS/PreFOS.h>

/* The trivial rules solve this problem completely:
 *   min x0 + 2 x1 - x2  s.t.  x0 = 2,  x1 >= 1,  x0 + x1 <= 10,
 *   x0 in [0, 10], x1 in [0, inf), x2 in [0, 5].
 * Solution x = (2, 1, 5), y = (-1, -2, 0), z = (0, 0, 1). */
static int solved_by_presolve(void)
{
    TestProblem t;
    const double A[] = {1, 0, 0, 0, 1, 0, 1, 1, 0};
    const double rl[] = {2, 1, -INFINITY}, ru[] = {2, INFINITY, 10};
    const double cl[] = {0, 0, 0}, cu[] = {10, INFINITY, 5}, c[] = {1, 2, -1};
    test_problem(&t, 3, 3, A, rl, ru, cl, cu, c);
    PreFOSPresolver *p = NULL;
    CHECK(prefos_create(&t.p, NULL, &p) == PREFOS_OK);
    CHECK(prefos_presolve(p) == PREFOS_OK);
    const PreFOSProblem *reduced = prefos_reduced(p);
    CHECK(reduced && reduced->n == 0 && reduced->A.rows == 0 &&
          reduced->c0 == 0.0 - 1.0);
    double x[3], y[3], z[3];
    const PreFOSRequest request = {PREFOS_PRIMAL_DUAL, 0, 1e-9};
    const PreFOSPointView none = {NULL, NULL, NULL, NULL};
    PreFOSPoint original = {x, y, z, NULL};
    CHECK(prefos_recover(p, &request, &none, &original) == PREFOS_OK);
    double value = 0.0;
    CHECK(prefos_stat(p, "reduced_columns", &value) == PREFOS_OK && value == 0.0);
    CHECK(prefos_stat(p, "singleton_rows.steps", &value) == PREFOS_OK &&
          value >= 4.0);
    CHECK(prefos_stat(p, "no_such.calls", &value) == PREFOS_INVALID);
    CHECK(x[0] == 2.0 && x[1] == 1.0 && x[2] == 5.0);
    CHECK(y[0] == -1.0 && y[1] == -2.0 && y[2] == 0.0);
    CHECK(z[0] == 0.0 && z[1] == 0.0 && z[2] == 1.0);
    CHECK(test_kkt(&t.p, x, y, z) == 0.0);
    prefos_free(p);
    return 0;
}

/* A core the trivial rules cannot touch, plus columns and rows they remove:
 *   min -x0 - x1 + x2 + 3 x3  s.t.  x0 + 2 x1 <= 4,  3 x0 + x1 <= 6,  x2 = 1,  x3 >=
 * 0.5, x0, x1 >= 0, x2 free, x3 in [0, 9]. The reduced problem is the core: x =
 * (1.6, 1.2) with y = (0.4, 0.2). */
static int reduced_core(void)
{
    TestProblem t;
    const double A[] = {1, 2, 0, 0, 3, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    const double rl[] = {-INFINITY, -INFINITY, 1, 0.5}, ru[] = {4, 6, 1, INFINITY};
    const double cl[] = {0, 0, -INFINITY, 0},
                 cu[] = {INFINITY, INFINITY, INFINITY, 9};
    const double c[] = {-1, -1, 1, 3};
    test_problem(&t, 4, 4, A, rl, ru, cl, cu, c);
    PreFOSPresolver *p = NULL;
    CHECK(prefos_create(&t.p, NULL, &p) == PREFOS_OK);
    CHECK(prefos_presolve(p) == PREFOS_OK);
    const PreFOSProblem *reduced = prefos_reduced(p);
    CHECK(reduced && reduced->n == 2 && reduced->A.rows == 2 && reduced->A.nnz == 4);
    CHECK(reduced->c0 == 1.0 + 1.5); /* x2 = 1 and x3 = 0.5 */
    const double xr[] = {1.6, 1.2}, yr[] = {0.4, 0.2}, zr[] = {0.0, 0.0};
    const PreFOSPointView view = {xr, yr, zr, NULL};
    double x[4], y[4], z[4];
    PreFOSPoint original = {x, y, z, NULL};
    const PreFOSRequest request = {PREFOS_PRIMAL_DUAL, 0, 1e-9};
    CHECK(prefos_recover(p, &request, &view, &original) == PREFOS_OK);
    CHECK(test_kkt(&t.p, x, y, z) < 1e-12);
    CHECK(x[2] == 1.0 && x[3] == 0.5 && y[2] == -1.0 && y[3] == -3.0);
    const int32_t *columns = NULL, *rows = NULL;
    CHECK(prefos_reduced_indices(p, &columns, &rows) == PREFOS_OK);
    CHECK(columns[0] == 0 && columns[1] == 1 && rows[0] == 0 && rows[1] == 1);
    CHECK(prefos_version() == PREFOS_VERSION);
    prefos_release_reduced(p);
    CHECK(prefos_reduced(p) == NULL);
    CHECK(prefos_recover(p, &request, &view, &original) == PREFOS_OK);
    prefos_free(p);
    return 0;
}

/* The core of this problem is infeasible; the presolve keeps it, and a Farkas
 * certificate of the reduced problem maps back:  x0 + x1 >= 3,  x0 + x1 <= 1,  x2
 * = 4. The two rows are parallel, and so are the columns of x0 and x1; the parallel
 * rules, which would prove the infeasibility, are off. */
static int farkas(void)
{
    TestProblem t;
    const double A[] = {1, 1, 0, 1, 1, 0, 0, 0, 1};
    const double rl[] = {3, -INFINITY, 4}, ru[] = {INFINITY, 1, 4};
    const double cl[] = {0, 0, -INFINITY}, cu[] = {INFINITY, INFINITY, INFINITY};
    const double c[] = {1, 1, 1};
    test_problem(&t, 3, 3, A, rl, ru, cl, cu, c);
    PreFOSPresolver *p = NULL;
    PreFOSOptions *o = prefos_options_create(PREFOS_PRESET_IPM);
    CHECK(o && prefos_options_set(o, "rule_parallel_rows", 0.0) == PREFOS_OK);
    CHECK(prefos_options_set(o, "rule_parallel_columns", 0.0) == PREFOS_OK);
    CHECK(prefos_create(&t.p, o, &p) == PREFOS_OK);
    prefos_options_free(o);
    CHECK(prefos_presolve(p) == PREFOS_OK);
    CHECK(prefos_reduced(p)->n == 2 && prefos_reduced(p)->A.rows == 2);
    const double yr[] = {-1.0, 1.0}, zr[] = {0.0, 0.0};
    const PreFOSPointView view = {NULL, yr, zr, NULL};
    double y[3], z[3];
    PreFOSPoint original = {NULL, y, z, NULL};
    const PreFOSRequest request = {PREFOS_FARKAS, 0, 1e-9};
    CHECK(prefos_recover(p, &request, &view, &original) == PREFOS_OK);
    /* A'y + z = 0, and the support value -3 + 1 = -2 < 0 proves infeasibility. */
    CHECK(y[0] == -1.0 && y[1] == 1.0 && y[2] == 0.0);
    CHECK(z[0] == 0.0 && z[1] == 0.0 && z[2] == 0.0);
    prefos_free(p);
    return 0;
}

static int statuses(void)
{
    TestProblem t;
    PreFOSPresolver *p = NULL;
    /* The singleton row x0 >= 3 crosses the bound x0 <= 2. */
    const double A[] = {1, 0};
    const double rl[] = {3}, ru[] = {INFINITY};
    const double cl[] = {0, 0}, cu[] = {2, 1}, c[] = {0, -1};
    test_problem(&t, 1, 2, A, rl, ru, cl, cu, c);
    CHECK(prefos_create(&t.p, NULL, &p) == PREFOS_OK);
    CHECK(prefos_presolve(p) == PREFOS_INFEASIBLE); /* x0 >= 3 > 2 */
    CHECK(prefos_reduced(p) == NULL);
    prefos_free(p);
    /* A badly scaled singleton row that x0 = 1 meets within its tolerance: 1e-6 x0
     * <= 0.9999e-6 implies x0 <= 0.9999 < 1, which fixes x0 at 1. */
    const double As[] = {1e-6, 0}, rls[] = {-INFINITY}, rus[] = {0.9999e-6};
    const double cls[] = {1, 0}, cus[] = {2, 1}, cs[] = {1, -1};
    test_problem(&t, 1, 2, As, rls, rus, cls, cus, cs);
    CHECK(prefos_create(&t.p, NULL, &p) == PREFOS_OK);
    CHECK(prefos_presolve(p) == PREFOS_OK);
    double columns = -1.0;
    CHECK(prefos_stat(p, "reduced_columns", &columns) == PREFOS_OK &&
          columns == 0.0);
    prefos_free(p);
    /* An empty column whose cost improves without limit. */
    const double rl2[] = {0}, cu2[] = {2, INFINITY};
    test_problem(&t, 1, 2, A, rl2, ru, cl, cu2, c);
    CHECK(prefos_create(&t.p, NULL, &p) == PREFOS_OK);
    CHECK(prefos_presolve(p) == PREFOS_UNBOUNDED_OR_INFEASIBLE);
    prefos_free(p);
    CHECK(prefos_create(NULL, NULL, &p) == PREFOS_INVALID && p == NULL);
    return 0;
}

/* MEDIUM leaves work to FAST even when it removes few nonzeros: dropping the
 * parallel row p leaves x0 and x1 as singleton columns of r, and the cost of x0
 * settles the side of r. The block w only adds nonzeros that nothing removes, so
 * that the cycle stays under the 5% of PSLP's rule.
 *   r: x0 + x1 <= 4,  p: 2 x0 + 2 x1 <= 10,  min -x0 - 2 x1,  x0, x1 in [0, 10];
 *   sum_k (1 + i k) w_k <= 100 (1 + 4 i), i < 10,  min -sum w,  w in [0, 100]^5. */
static int cleanup_after_medium(void)
{
    enum
    {
        M = 12,
        N = 7
    };
    double A[M * N] = {0}, rl[M], ru[M], cl[N], cu[N], c[N];
    A[0] = A[1] = 1.0;
    A[N] = A[N + 1] = 2.0;
    ru[0] = 4.0;
    ru[1] = 10.0;
    for (int i = 0; i < 10; ++i)
    {
        for (int k = 0; k < 5; ++k) A[(2 + i) * N + 2 + k] = 1.0 + i * k;
        ru[2 + i] = 100.0 * (1 + 4 * i);
    }
    for (int i = 0; i < M; ++i) rl[i] = -INFINITY;
    for (int j = 0; j < N; ++j)
    {
        cl[j] = 0.0;
        cu[j] = j < 2 ? 10.0 : 100.0;
        c[j] = -1.0;
    }
    c[1] = -2.0;
    TestProblem t;
    test_problem(&t, M, N, A, rl, ru, cl, cu, c);
    PreFOSPresolver *p = NULL;
    CHECK(prefos_create(&t.p, NULL, &p) == PREFOS_OK);
    CHECK(prefos_presolve(p) == PREFOS_OK);
    double steps = 0.0;
    CHECK(prefos_stat(p, "singleton_inequalities.steps", &steps) == PREFOS_OK &&
          steps >= 1.0);
    CHECK(prefos_reduced(p)->n == 5 && prefos_reduced(p)->A.rows == 10);
    prefos_free(p);
    return 0;
}

/* Presolves t in both presets, with doubleton equations and without, and checks
 * that each solves it at `optimum` with a recovered point that meets its KKT
 * conditions to `kkt`. */
static int solved_at(const TestProblem *t, double optimum, double kkt)
{
    for (int k = 0; k < 4; ++k)
    {
        PreFOSOptions *o = prefos_options_create(k < 2 ? PREFOS_PRESET_IPM
                                                       : PREFOS_PRESET_FIRST_ORDER);
        CHECK(o &&
              prefos_options_set(o, "rule_doubleton_equations", k % 2) == PREFOS_OK);
        PreFOSPresolver *p = NULL;
        CHECK(prefos_create(&t->p, o, &p) == PREFOS_OK);
        prefos_options_free(o);
        CHECK(prefos_presolve(p) == PREFOS_OK);
        const PreFOSProblem *reduced = prefos_reduced(p);
        CHECK(reduced && reduced->n == 0 && fabs(reduced->c0 - optimum) <= 1e-12);
        double x[T_MAX], y[T_MAX], z[T_MAX], objective = 0.0;
        const PreFOSRequest request = {PREFOS_PRIMAL_DUAL, 0, 1e-9};
        const PreFOSPointView none = {NULL, NULL, NULL, NULL};
        PreFOSPoint original = {x, y, z, NULL};
        CHECK(prefos_recover(p, &request, &none, &original) == PREFOS_OK);
        for (int32_t j = 0; j < t->p.n; ++j) objective += t->p.c[j] * x[j];
        CHECK(fabs(objective - optimum) <= 1e-12 && test_kkt(&t->p, x, y, z) <= kkt);
        prefos_free(p);
    }
    return 0;
}

/* Bounds read off a row through a tiny coefficient (design §11):
 *   min -x1  s.t.  -x0 + 4.78e-12 x1 + 1e-12 x2 = 0,  x0 + x1 + x2 <= 20,
 *   x0 - x1 + x2 >= -20,  x0 in [-4, 2], x1 in [1, 10.4], x2 in [0, 1].
 * The first row confines x0 to [4.78e-12, 5.07e-11], whose ends agree within
 * tolerance. Fixing x0 at either end fixes x1 = x0 / 4.78e-12 with it, an error of
 * 1e-11 in x0 becoming one of order 1 in x1: at the lower end the optimum is -1.
 * The optimum is -10.4, at x1 = 10.4. */
static int tiny_coefficient(void)
{
    TestProblem t;
    const double A[] = {-1, 4.78e-12, 1e-12, 1, 1, 1, 1, -1, 1};
    const double rl[] = {0, -INFINITY, -20}, ru[] = {0, 20, INFINITY};
    const double cl[] = {-4, 1, 0}, cu[] = {2, 10.4, 1}, c[] = {0, -1, 0};
    test_problem(&t, 3, 3, A, rl, ru, cl, cu, c);
    return solved_at(&t, -10.4, 1e-10);
}

/* The same through a chain of rows t_i = a_i y_i, as db-plate-yield-line has them:
 *   min -y0  s.t.  -t_i + a_i y_i = 0 (i < 3),  y0 + y1 + y2 = 4.707,
 *   t0 + t1 + t2 <= 1,  t in [-1, 1]^3,  y in [-5.2, 5.2]^3,
 * with a = (4.78e-12, 1e-12, 3e-10). Row i confines t_i to [-5.2 a_i, 5.2 a_i];
 * closing it at an end fixed y_i at -5.2 or 5.2, where the sum cannot be met, and
 * the problem was found infeasible. The optimum is -5.2. Without doubletons, row i
 * is then dropped as met within tolerance by every point of the bounds, so the
 * recovered t_i meets it to 10.4 a_i, 3.1e-9, only. */
static int tiny_coefficient_chain(void)
{
    enum
    {
        M = 5,
        N = 6
    };
    const double a[] = {4.78e-12, 1e-12, 3e-10};
    double A[M * N] = {0}, rl[M], ru[M], cl[N], cu[N], c[N] = {0};
    for (int i = 0; i < 3; ++i)
    {
        A[i * N + i] = -1.0;
        A[i * N + 3 + i] = a[i];
        A[3 * N + 3 + i] = 1.0;
        A[4 * N + i] = 1.0;
        rl[i] = ru[i] = 0.0;
        cl[i] = -1.0;
        cu[i] = 1.0;
        cl[3 + i] = -5.2;
        cu[3 + i] = 5.2;
    }
    rl[3] = ru[3] = 4.707;
    rl[4] = -INFINITY;
    ru[4] = 1.0;
    c[3] = -1.0;
    TestProblem t;
    test_problem(&t, M, N, A, rl, ru, cl, cu, c);
    return solved_at(&t, -5.2, 1e-8);
}

static int options(void)
{
    PreFOSOptions *o = prefos_options_create(PREFOS_PRESET_FIRST_ORDER);
    double value = 0.0;
    CHECK(o && prefos_options_get(o, "feasibility_tolerance", &value) == PREFOS_OK);
    CHECK(value == 1e-6);
    CHECK(prefos_options_get(o, "expose_new_bounds", &value) == PREFOS_OK &&
          value == 1.0);
    CHECK(prefos_options_set(o, "rule_singleton_rows", 0.0) == PREFOS_OK);
    CHECK(prefos_options_set(o, "rule_singleton_rows", 2.0) == PREFOS_INVALID);
    CHECK(prefos_options_set(o, "no_such_option", 1.0) == PREFOS_INVALID);
    prefos_options_free(o);
    o = prefos_options_create(PREFOS_PRESET_IPM);
    CHECK(prefos_options_get(o, "feasibility_tolerance", &value) == PREFOS_OK &&
          value == 1e-7);
    prefos_options_free(o);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(solved_by_presolve, failures);
    RUN(reduced_core, failures);
    RUN(farkas, failures);
    RUN(statuses, failures);
    RUN(cleanup_after_medium, failures);
    RUN(tiny_coefficient, failures);
    RUN(tiny_coefficient_chain, failures);
    RUN(options, failures);
    return failures != 0;
}
