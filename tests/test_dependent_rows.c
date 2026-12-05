/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include <PreFOS/DependentRows.h>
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

static int settings_validation(void)
{
    PreFOSProblemData model = {0};
    PreFOSPresolver *p = NULL;
    PreFOSDependentRowSettings settings = prefos_default_dependent_row_settings();
    size_t count = 7;
    CHECK(prefos_set_dependent_row_settings(NULL, &settings) ==
          PREFOS_STATUS_INVALID_ARGUMENT);
    CHECK(prefos_get_dependent_row_stats(NULL) == NULL);
    CHECK(prefos_get_dependent_row_kept_rows(NULL, &count) == NULL && count == 0);
    CHECK(prefos_create_presolver(&model, NULL, &p) == PREFOS_STATUS_OK);
    settings.pivot_threshold = 0.0;
    CHECK(prefos_set_dependent_row_settings(p, &settings) ==
          PREFOS_STATUS_INVALID_ARGUMENT);
    settings = prefos_default_dependent_row_settings();
    settings.relative_tolerance = NAN;
    CHECK(prefos_set_dependent_row_settings(p, &settings) ==
          PREFOS_STATUS_INVALID_ARGUMENT);
    settings = prefos_default_dependent_row_settings();
    CHECK(prefos_set_dependent_row_settings(p, &settings) == PREFOS_STATUS_OK);
    CHECK(prefos_run_presolve(p) == PREFOS_STATUS_OK);
    CHECK(prefos_get_dependent_row_stats(p)->removed_rows == 0);
    CHECK(prefos_set_dependent_row_settings(p, NULL) ==
          PREFOS_STATUS_INVALID_ARGUMENT);
    prefos_free_presolver(p);
    return 0;
}

/* x >= 0, min c'x subject to
 *   r0: x0 +  x1 +  x2      = 3
 *   r1:       x1 + 2x2 + x3 = 4
 *   r2: x0 + 2x1 + 3x2 + x3 = rhs2   (r0 + r1 when rhs2 = 7)
 *   r3: 2x0 + 2x1 + 2x2     = 6      (2 r0)
 *   r4: x0 - x3            >= -10
 * The solution is x = (3, 0, 0, 4) with duals y = (-1, -1, 0, 0, 0). */
typedef struct
{
    double av[15], lower[5], upper[5], c[4], bl[4], bu[4];
    int ai[15], ap[6], boxes[4];
    PreFOSProblemData model;
} SmallModel;

static void small_model(SmallModel *s, double rhs2, double perturbation)
{
    static const double av[] = {1, 1, 1, 1, 2, 1, 1, 2, 3, 1, 2, 2, 2, 1, -1};
    static const int ai[] = {0, 1, 2, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 0, 3};
    static const int ap[] = {0, 3, 6, 10, 13, 15};
    int j;
    memset(s, 0, sizeof(*s));
    memcpy(s->av, av, sizeof(av));
    memcpy(s->ai, ai, sizeof(ai));
    memcpy(s->ap, ap, sizeof(ap));
    s->av[8] += perturbation;
    s->lower[0] = s->upper[0] = 3;
    s->lower[1] = s->upper[1] = 4;
    s->lower[2] = s->upper[2] = rhs2;
    s->lower[3] = s->upper[3] = 6;
    s->lower[4] = -10;
    s->upper[4] = INFINITY;
    s->c[0] = 1, s->c[1] = 3, s->c[2] = 4, s->c[3] = 1;
    for (j = 0; j < 4; ++j)
    {
        s->boxes[j] = j;
        s->bl[j] = 0;
        s->bu[j] = INFINITY;
    }
    s->model.n = 4;
    s->model.A = (PreFOSCsrMatrix){5, 4, 15, s->av, s->ai, s->ap};
    s->model.constraint_lower = s->lower;
    s->model.constraint_upper = s->upper;
    s->model.Q.rows = s->model.Q.cols = 4;
    s->model.R.cols = 4;
    s->model.c = s->c;
    s->model.n_box = 4;
    s->model.box_indices = s->boxes;
    s->model.box_lower = s->bl;
    s->model.box_upper = s->bu;
}

static int run(const SmallModel *s, const PreFOSDependentRowSettings *dependent,
               PreFOSPresolver **p)
{
    PreFOSSettings native = quiet_settings();
    CHECK(prefos_create_presolver(&s->model, &native, p) == PREFOS_STATUS_OK);
    CHECK(prefos_set_local_elimination_settings(*p, NULL) == PREFOS_STATUS_OK);
    CHECK(prefos_set_dependent_row_settings(*p, dependent) == PREFOS_STATUS_OK);
    CHECK(prefos_run_presolve(*p) <= PREFOS_STATUS_REDUCED);
    return 0;
}

static int removes_consistent_rows(void)
{
    SmallModel s;
    PreFOSDependentRowSettings settings = prefos_default_dependent_row_settings();
    PreFOSPresolver *p = NULL;
    const PreFOSPresolvedProblem *r;
    const PreFOSDependentRowStats *stats;
    const int *kept;
    size_t count, pass;
    double x[] = {3, 0, 0, 4}, y[] = {-1, -1, 0}, z[] = {0, -1, -1, 0};
    double ox[4], oy[5], oz[4];
    PreFOSPostsolveKKTVerification verification;
    small_model(&s, 7, 0);
    CHECK(run(&s, &settings, &p) == 0);
    for (pass = 0; pass < 2; ++pass)
    {
        if (pass) CHECK(prefos_run_presolve(p) == PREFOS_STATUS_REDUCED);
        r = prefos_get_reduced_problem(p);
        stats = prefos_get_dependent_row_stats(p);
        CHECK(r && r->n == 4 && r->A.rows == 3 && r->A.nnz == 8);
        CHECK(stats->equality_rows == 4 && stats->removed_rows == 2 &&
              stats->inconsistent_rows == 0 && stats->unprocessed_rows == 0);
        CHECK(prefos_get_stats(p)->rows_reduced == 3);
        kept = prefos_get_dependent_row_kept_rows(p, &count);
        CHECK(kept && count == 3 && kept[0] == 0 && kept[1] == 1 && kept[2] == 4);
        CHECK(r->constraint_lower[2] == -10 && isinf(r->constraint_upper[2]));
    }
    CHECK(prefos_postsolve_primal_dual(p, x, y, z, 1e-9, ox, oy, oz) ==
          PREFOS_STATUS_OK);
    CHECK(fabs(ox[0] - 3) < 1e-12 && fabs(ox[3] - 4) < 1e-12);
    CHECK(oy[0] == -1 && oy[1] == -1 && oy[2] == 0 && oy[3] == 0 && oy[4] == 0);
    CHECK(prefos_verify_postsolve_kkt(p, x, y, z, 1e-9, &verification) ==
          PREFOS_STATUS_OK);
    CHECK(verification.passed);
    CHECK(prefos_verify_postsolve_full_kkt(p, x, y, z, NULL, 1e-9, &verification) ==
          PREFOS_STATUS_OK);
    CHECK(verification.passed);
    prefos_free_presolver(p);
    return 0;
}

static int keeps_inconsistent_rows(void)
{
    SmallModel s;
    PreFOSDependentRowSettings settings = prefos_default_dependent_row_settings();
    PreFOSPresolver *p = NULL;
    const PreFOSDependentRowStats *stats;
    small_model(&s, 8, 0);
    CHECK(run(&s, &settings, &p) == 0);
    stats = prefos_get_dependent_row_stats(p);
    CHECK(stats->removed_rows == 1 && stats->inconsistent_rows == 1);
    CHECK(prefos_get_reduced_problem(p)->A.rows == 4);
    prefos_free_presolver(p);
    return 0;
}

static int tolerance_and_disabled(void)
{
    SmallModel s;
    PreFOSDependentRowSettings settings = prefos_default_dependent_row_settings();
    PreFOSPresolver *p = NULL;
    size_t count;
    small_model(&s, 7, 1e-12);
    CHECK(run(&s, &settings, &p) == 0);
    CHECK(prefos_get_dependent_row_stats(p)->removed_rows == 2);
    prefos_free_presolver(p);
    settings.relative_tolerance = 1e-14;
    CHECK(run(&s, &settings, &p) == 0);
    CHECK(prefos_get_dependent_row_stats(p)->removed_rows == 1);
    CHECK(prefos_get_reduced_problem(p)->A.rows == 4);
    prefos_free_presolver(p);
    CHECK(run(&s, NULL, &p) == 0);
    CHECK(prefos_get_reduced_problem(p)->A.rows == 5);
    CHECK(prefos_get_dependent_row_kept_rows(p, &count) == NULL && count == 5);
    prefos_free_presolver(p);
    return 0;
}

int main(void)
{
    CHECK(settings_validation() == 0);
    CHECK(removes_consistent_rows() == 0);
    CHECK(keeps_inconsistent_rows() == 0);
    CHECK(tolerance_and_disabled() == 0);
    return 0;
}
