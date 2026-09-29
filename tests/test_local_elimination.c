/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include <PreFOS/LocalElimination.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition)                                                            \
    do                                                                              \
    {                                                                               \
        if (!(condition))                                                           \
        {                                                                           \
            fprintf(stderr, "check failed at %s:%d: %s\n", __FILE__, __LINE__,      \
                    #condition);                                                    \
            return 1;                                                               \
        }                                                                           \
    } while (0)

static PreFOSSettings quiet_settings(void)
{
    PreFOSSettings settings = prefos_strict_settings();
    settings.remove_empty_rows = settings.remove_redundant_rows = 0;
    settings.free_column_substitution = settings.linear_propagation = 0;
    settings.cone_propagation = settings.cone_aware_row_activity = 0;
    settings.affine_cone_coordinate_aggregation = 0;
    settings.remove_empty_columns = settings.singleton_column_reduction = 0;
    settings.bounded_doubleton_substitution = settings.dual_fixing = 0;
    settings.parallel_column_reduction = settings.remove_redundant_bounds = 0;
    return settings;
}

static int empty_and_settings(void)
{
    PreFOSProblemData model = {0};
    PreFOSPresolver *p = NULL;
    PreFOSLocalEliminationSettings settings =
        prefos_default_local_elimination_settings();
    CHECK(prefos_set_local_elimination_settings(NULL, &settings) ==
          PREFOS_STATUS_INVALID_ARGUMENT);
    CHECK(prefos_get_local_elimination_stats(NULL) == NULL);
    CHECK(prefos_create_presolver(&model, NULL, &p) == PREFOS_STATUS_OK);
    settings.min_relative_pivot = NAN;
    CHECK(prefos_set_local_elimination_settings(p, &settings) ==
          PREFOS_STATUS_INVALID_ARGUMENT);
    settings = prefos_default_local_elimination_settings();
    CHECK(prefos_set_local_elimination_settings(p, &settings) == PREFOS_STATUS_OK);
    CHECK(prefos_set_local_elimination_settings(p, NULL) == PREFOS_STATUS_OK);
    CHECK(prefos_set_local_elimination_settings(p, &settings) == PREFOS_STATUS_OK);
    CHECK(prefos_run_presolve(p) == PREFOS_STATUS_OK);
    CHECK(prefos_run_presolve(p) == PREFOS_STATUS_OK);
    CHECK(prefos_postsolve_primal(p, NULL, NULL) == PREFOS_STATUS_OK);
    CHECK(prefos_set_local_elimination_settings(p, NULL) ==
          PREFOS_STATUS_INVALID_ARGUMENT);
    prefos_free_presolver(p);
    return 0;
}

static int affine_objective_and_bounds(void)
{
    /* x + y = 1, 0 <= x <= .4, min .5*(x^2+y^2) + .5*(x+2y)^2.
     * At the solution x=.4, y=.6: y_eq=-3.8, z_x=1.8. */
    double av[] = {1, 1}, qv[] = {1, 1}, rv[] = {1, 1, 1};
    int ai[] = {1, 0}, ap[] = {0, 2}; /* deliberately unsorted */
    int qi[] = {0, 1}, qp[] = {0, 1, 2};
    int ri[] = {1, 0, 1}, rp[] = {0, 3}; /* legal duplicate R entries */
    double rhs[] = {1}, c[] = {0, 0}, d[] = {1};
    int boxes[] = {0, 1};
    double lower[] = {0, -INFINITY}, upper[] = {.4, INFINITY};
    PreFOSProblemData model = {0};
    PreFOSSettings native = quiet_settings();
    PreFOSPresolver *p = NULL;
    const PreFOSPresolvedProblem *reduced;
    PreFOSPostsolveKKTVerification verification;
    double x[] = {.6}, y[] = {1.8}, z[] = {0}, ox[2], oy[1], oz[2];
    model.n = 2;
    model.A = (PreFOSCsrMatrix){1, 2, 2, av, ai, ap};
    model.constraint_lower = model.constraint_upper = rhs;
    model.Q = (PreFOSCsrMatrix){2, 2, 2, qv, qi, qp};
    model.R = (PreFOSCsrMatrix){1, 2, 3, rv, ri, rp};
    model.D = d;
    model.c = c;
    model.n_box = 2;
    model.box_indices = boxes;
    model.box_lower = lower;
    model.box_upper = upper;
    CHECK(prefos_create_presolver(&model, &native, &p) == PREFOS_STATUS_OK);
    CHECK(prefos_run_presolve(p) == PREFOS_STATUS_REDUCED);
    CHECK(prefos_get_local_elimination_stats(p)->affine_eliminations == 1);
    reduced = prefos_get_reduced_problem(p);
    CHECK(reduced && reduced->n == 1);
    /* The native presolver may absorb the generated singleton into a box. */
    if (reduced->A.rows == 0)
    {
        z[0] = -1.8;
    }
    CHECK(prefos_postsolve_primal_dual(p, x, y, z, 1e-9, ox, oy, oz) ==
          PREFOS_STATUS_OK);
    CHECK(fabs(ox[0] - .4) < 1e-12 && fabs(ox[1] - .6) < 1e-12);
    CHECK(prefos_verify_postsolve_kkt(p, x, y, z, 1e-9, &verification) ==
          PREFOS_STATUS_OK);
    CHECK(verification.passed);
    prefos_free_presolver(p);
    return 0;
}

static int projection_recovery(int budget)
{
    /* x >= y, x <= 2y, y >= 1. x has no objective; min .5*y^2. */
    double av[] = {1, -1, -1, 2}, lower[] = {0, 0}, upper[] = {INFINITY, INFINITY};
    int ai[] = {0, 1, 0, 1}, ap[] = {0, 2, 4};
    double qv[] = {1}, c[] = {0, 0}, bl[] = {-INFINITY, 1},
           bu[] = {INFINITY, INFINITY};
    int qi[] = {1}, qp[] = {0, 0, 1}, boxes[] = {0, 1};
    PreFOSProblemData model = {0};
    PreFOSSettings native = quiet_settings();
    PreFOSLocalEliminationSettings local =
        prefos_default_local_elimination_settings();
    PreFOSPresolver *p = NULL;
    const PreFOSPresolvedProblem *r;
    double x[2] = {1, 1}, y[2] = {0, 0}, z[2] = {0, -1}, ox[2], oy[2], oz[2];
    PreFOSPostsolveKKTVerification verification;
    model.n = 2;
    model.A = (PreFOSCsrMatrix){2, 2, 4, av, ai, ap};
    model.constraint_lower = lower;
    model.constraint_upper = upper;
    model.Q = (PreFOSCsrMatrix){2, 2, 1, qv, qi, qp};
    model.R.cols = 2;
    model.c = c;
    model.n_box = 2;
    model.box_indices = boxes;
    model.box_lower = bl;
    model.box_upper = bu;
    local.affine_elimination = 0;
    if (budget) local.max_generated_rows = 0;
    CHECK(prefos_create_presolver(&model, &native, &p) == PREFOS_STATUS_OK);
    CHECK(prefos_set_local_elimination_settings(p, &local) == PREFOS_STATUS_OK);
    CHECK(prefos_run_presolve(p) <= PREFOS_STATUS_REDUCED);
    r = prefos_get_reduced_problem(p);
    CHECK(prefos_get_local_elimination_stats(p)->projected_variables ==
          (budget ? 0U : 1U));
    CHECK(r->n == (budget ? 2U : 1U));
    if (!budget) z[0] = -1;
    CHECK(prefos_postsolve_primal_dual(p, x, y, z, 1e-9, ox, oy, oz) ==
          PREFOS_STATUS_OK);
    CHECK(ox[0] >= ox[1] && ox[0] <= 2 * ox[1]);
    CHECK(prefos_verify_postsolve_kkt(p, x, y, z, 1e-9, &verification) ==
          PREFOS_STATUS_OK);
    CHECK(verification.passed);
    prefos_free_presolver(p);
    return 0;
}

static int projection_certificate(void)
{
    /* p >= q >= 1 and r >= p, r <= 0. Only p is eligible for projection. */
    double av[] = {1, -1, -1, 1}, bounds[] = {0, 0}, infs[] = {INFINITY, INFINITY};
    int ai[] = {0, 1, 0, 2}, ap[] = {0, 2, 4}, boxes[] = {0, 1, 2};
    double gv[] = {1, -1}, h[] = {-1, 0}, c[] = {0, 0, 0};
    int gi[] = {1, 2}, gp[] = {0, 1, 2};
    double bl[] = {-INFINITY, -INFINITY, -INFINITY},
           bu[] = {INFINITY, INFINITY, INFINITY};
    PreFOSAffineConeBlock cone = {PREFOS_CONE_NONNEGATIVE, 2, 0, 0};
    PreFOSProblemData model = {0};
    PreFOSPresolver *p = NULL;
    PreFOSSettings native = quiet_settings();
    PreFOSLocalEliminationSettings local =
        prefos_default_local_elimination_settings();
    PreFOSPostsolveInfeasibilityCertificateVerification check;
    double y[] = {-1}, z[] = {0, 0}, g[] = {-1, -1};
    local.affine_elimination = 0;
    model.n = 3;
    model.A = (PreFOSCsrMatrix){2, 3, 4, av, ai, ap};
    model.constraint_lower = bounds;
    model.constraint_upper = infs;
    model.Q.rows = model.Q.cols = model.R.cols = 3;
    model.c = c;
    model.n_box = 3;
    model.box_indices = boxes;
    model.box_lower = bl;
    model.box_upper = bu;
    model.affine_cone_matrix = (PreFOSCsrMatrix){2, 3, 2, gv, gi, gp};
    model.affine_cone_offset = h;
    model.n_affine_cones = 1;
    model.affine_cones = &cone;
    CHECK(prefos_create_presolver(&model, &native, &p) == PREFOS_STATUS_OK);
    CHECK(prefos_set_local_elimination_settings(p, &local) == PREFOS_STATUS_OK);
    CHECK(prefos_run_presolve(p) == PREFOS_STATUS_REDUCED);
    CHECK(prefos_get_local_elimination_stats(p)->projected_variables == 1);
    CHECK(prefos_get_reduced_problem(p)->A.rows == 1);
    CHECK(prefos_verify_postsolve_infeasibility_certificate(
              p, y, z, g, 1e-9, &check) == PREFOS_STATUS_OK);
    CHECK(check.passed);
    prefos_free_presolver(p);
    return 0;
}

static int projection_ray(void)
{
    double av[] = {1, -1, -1, 2}, lower[] = {3, -4}, upper[] = {INFINITY, INFINITY};
    int ai[] = {0, 1, 0, 1}, ap[] = {0, 2, 4}, boxes[] = {0, 1};
    double c[] = {0, -1}, bl[] = {-INFINITY, 0}, bu[] = {INFINITY, INFINITY};
    PreFOSProblemData model = {0};
    PreFOSPresolver *p = NULL;
    PreFOSSettings native = quiet_settings();
    PreFOSLocalEliminationSettings local =
        prefos_default_local_elimination_settings();
    PreFOSPostsolveUnboundedRayVerification check;
    double ray[] = {1}, recovered[2];
    model.n = 2;
    model.A = (PreFOSCsrMatrix){2, 2, 4, av, ai, ap};
    model.constraint_lower = lower;
    model.constraint_upper = upper;
    model.Q.rows = model.Q.cols = model.R.cols = 2;
    model.c = c;
    model.n_box = 2;
    model.box_indices = boxes;
    model.box_lower = bl;
    model.box_upper = bu;
    CHECK(prefos_create_presolver(&model, &native, &p) == PREFOS_STATUS_OK);
    CHECK(prefos_set_local_elimination_settings(p, &local) == PREFOS_STATUS_OK);
    CHECK(prefos_run_presolve(p) == PREFOS_STATUS_REDUCED);
    CHECK(prefos_get_local_elimination_stats(p)->projected_variables == 1);
    CHECK(prefos_postsolve_unbounded_ray(p, ray, 1e-9, recovered) ==
          PREFOS_STATUS_OK);
    CHECK(recovered[0] >= 1 && recovered[0] <= 2);
    CHECK(prefos_verify_postsolve_unbounded_ray(p, ray, 1e-9, &check) ==
          PREFOS_STATUS_OK);
    CHECK(check.passed);
    prefos_free_presolver(p);
    return 0;
}

static int zero_dimensional_recovery(void)
{
    double av[] = {1}, qv[] = {2}, rv[] = {2}, rhs[] = {3}, c[] = {-1}, d[] = {.5};
    int indices[] = {0}, rows[] = {0, 1};
    double lower[] = {-INFINITY}, upper[] = {INFINITY};
    double ox[1], oy[1], oz[1];
    PreFOSProblemData model = {0};
    PreFOSPresolver *p = NULL;
    PreFOSPostsolveKKTVerification check;
    model.n = 1;
    model.A = (PreFOSCsrMatrix){1, 1, 1, av, indices, rows};
    model.constraint_lower = model.constraint_upper = rhs;
    model.Q = (PreFOSCsrMatrix){1, 1, 1, qv, indices, rows};
    model.R = (PreFOSCsrMatrix){1, 1, 1, rv, indices, rows};
    model.c = c;
    model.D = d;
    model.n_box = 1;
    model.box_indices = indices;
    model.box_lower = lower;
    model.box_upper = upper;
    CHECK(prefos_create_presolver(&model, NULL, &p) == PREFOS_STATUS_OK);
    CHECK(prefos_run_presolve(p) == PREFOS_STATUS_REDUCED);
    CHECK(prefos_get_reduced_problem(p)->n == 0);
    CHECK(fabs(prefos_get_reduced_problem(p)->objective_offset - 15) < 1e-12);
    CHECK(prefos_postsolve_primal_dual(p, NULL, NULL, NULL, 1e-9, ox, oy, oz) ==
          PREFOS_STATUS_OK);
    CHECK(fabs(ox[0] - 3) < 1e-12 && fabs(oy[0] + 11) < 1e-12 && oz[0] == 0);
    CHECK(prefos_verify_postsolve_kkt(p, NULL, NULL, NULL, 1e-9, &check) ==
          PREFOS_STATUS_OK);
    CHECK(check.passed);
    prefos_free_presolver(p);
    return 0;
}

static int one_sided_and_infeasible(void)
{
    double av[] = {1}, lower[] = {1}, upper[] = {INFINITY}, c[] = {0};
    int indices[] = {0}, rows[] = {0, 1};
    double bl[] = {-INFINITY}, bu[] = {INFINITY}, x[1];
    PreFOSProblemData model = {0};
    PreFOSPresolver *p = NULL;
    PreFOSLocalEliminationSettings local =
        prefos_default_local_elimination_settings();
    local.max_row_growth = 2;
    model.n = 1;
    model.A = (PreFOSCsrMatrix){1, 1, 1, av, indices, rows};
    model.constraint_lower = lower;
    model.constraint_upper = upper;
    model.Q.rows = model.Q.cols = model.R.cols = 1;
    model.c = c;
    model.n_box = 1;
    model.box_indices = indices;
    model.box_lower = bl;
    model.box_upper = bu;
    CHECK(prefos_create_presolver(&model, NULL, &p) == PREFOS_STATUS_OK);
    CHECK(prefos_set_local_elimination_settings(p, &local) == PREFOS_STATUS_OK);
    CHECK(prefos_run_presolve(p) == PREFOS_STATUS_REDUCED);
    CHECK(prefos_get_local_elimination_stats(p)->projected_variables == 1);
    CHECK(prefos_postsolve_primal(p, NULL, x) == PREFOS_STATUS_OK && x[0] >= 1);
    prefos_free_presolver(p);
    bl[0] = bu[0] = 0;
    CHECK(prefos_create_presolver(&model, NULL, &p) == PREFOS_STATUS_OK);
    CHECK(prefos_set_local_elimination_settings(p, &local) == PREFOS_STATUS_OK);
    CHECK(prefos_run_presolve(p) == PREFOS_STATUS_PRIMAL_INFEASIBLE);
    CHECK(prefos_get_reduced_problem(p) == NULL);
    CHECK(prefos_run_presolve(p) == PREFOS_STATUS_PRIMAL_INFEASIBLE);
    prefos_free_presolver(p);
    return 0;
}

static int screened_models_use_native_recovery(void)
{
    /* No equalities. Test rejection by c, by Q (including c==0), and by R. */
    double av[] = {1, 1}, bounds[] = {-2}, upper[] = {2}, qv[] = {1, 1};
    int ai[] = {0, 1}, ap[] = {0, 2}, diagonal_rows[] = {0, 1, 2};
    double c[] = {.2, -.3}, bl[] = {-1, -1}, bu[] = {1, 1}, d[] = {1, 1};
    double x[] = {0, 0};
    PreFOSProblemData model = {0};
    PreFOSPrimalVerification check;
    int kind, repeat;
    model.n = 2;
    model.A = (PreFOSCsrMatrix){1, 2, 2, av, ai, ap};
    model.constraint_lower = bounds;
    model.constraint_upper = upper;
    model.c = c;
    model.n_box = 2;
    model.box_indices = ai;
    model.box_lower = bl;
    model.box_upper = bu;
    for (kind = 0; kind < 3; ++kind)
    {
        PreFOSPresolver *automatic = NULL, *disabled = NULL;
        model.Q = (PreFOSCsrMatrix){2, 2, 2, qv, ai, diagonal_rows};
        model.R = (PreFOSCsrMatrix){0, 2, 0, NULL, NULL, NULL};
        if (kind == 1) c[0] = c[1] = 0;
        if (kind == 2)
        {
            model.R = model.Q;
            model.D = d;
            model.Q = (PreFOSCsrMatrix){2, 2, 0, NULL, NULL, NULL};
        }
        CHECK(prefos_create_presolver(&model, NULL, &automatic) == PREFOS_STATUS_OK);
        CHECK(prefos_create_presolver(&model, NULL, &disabled) == PREFOS_STATUS_OK);
        CHECK(prefos_set_local_elimination_settings(disabled, NULL) ==
              PREFOS_STATUS_OK);
        for (repeat = 0; repeat < 2; ++repeat)
        {
            const PreFOSPresolvedProblem *a, *b;
            const PreFOSLocalEliminationStats *stats;
            CHECK(prefos_run_presolve(automatic) == prefos_run_presolve(disabled));
            a = prefos_get_reduced_problem(automatic);
            b = prefos_get_reduced_problem(disabled);
            CHECK(a && b && a->n == b->n && a->A.rows == b->A.rows &&
                  a->A.nnz == b->A.nnz && a->Q.nnz == b->Q.nnz &&
                  a->R.nnz == b->R.nnz);
            stats = prefos_get_local_elimination_stats(automatic);
            CHECK(stats->work > 0 && stats->affine_eliminations == 0 &&
                  stats->projected_variables == 0 && stats->log_nonzeros == 0);
            CHECK(prefos_verify_postsolve_primal(automatic, x, 1e-9, &check) ==
                  PREFOS_STATUS_OK);
            CHECK(check.passed);
        }
        prefos_free_presolver(automatic);
        prefos_free_presolver(disabled);
    }
    return 0;
}

int main(void)
{
    CHECK(empty_and_settings() == 0);
    CHECK(screened_models_use_native_recovery() == 0);
    CHECK(affine_objective_and_bounds() == 0);
    CHECK(projection_recovery(0) == 0);
    CHECK(projection_recovery(1) == 0);
    CHECK(projection_certificate() == 0);
    CHECK(projection_ray() == 0);
    CHECK(zero_dimensional_recovery() == 0);
    CHECK(one_sided_and_infeasible() == 0);
    return 0;
}
