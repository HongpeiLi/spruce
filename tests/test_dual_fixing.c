/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Dual fixing: the rule through the public interface, and the primitive
 * fix_at_infinity and the proof of unboundedness applied by hand. Reduced problems
 * are solved by hand; recovered points must satisfy the KKT conditions of the
 * original problem, and recovered certificates and rays their own conditions. */

#include "primitives/primitives.h"
#include "recover/recover.h"
#include "schedule/plan.h"
#include "support.h"
#include "test.h"

#include <stdlib.h>

/* ---- Certificates ------------------------------------------------------- */

/* A multiplier may be positive only at a finite upper side or bound, and negative
 * only at a finite lower one. */
static double sign_violation(double v, double lo, double hi)
{
    return v > 0.0 && isinf(hi) ? v : v < 0.0 && isinf(lo) ? -v : 0.0;
}

static double support_term(double v, double lo, double hi)
{
    return v > 0.0 ? v * hi : v < 0.0 ? v * lo : 0.0;
}

/* The largest violation of a Farkas certificate (y, z) of p: A'y + z = 0 and the
 * signs. *value receives its support value, negative when it proves infeasibility.
 */
static double farkas_violation(const SpruceProblem *p, const double *y,
                               const double *z, double *value)
{
    double worst = 0.0, residual[T_MAX];
    *value = 0.0;
    for (int32_t j = 0; j < p->n; ++j) residual[j] = z[j];
    for (int32_t i = 0; i < p->A.rows; ++i)
    {
        for (int64_t k = p->A.row_start[i]; k < p->A.row_start[i + 1]; ++k)
            residual[p->A.col[k]] += p->A.val[k] * y[i];
        worst = fmax(worst, sign_violation(y[i], p->row_lower[i], p->row_upper[i]));
        *value += support_term(y[i], p->row_lower[i], p->row_upper[i]);
    }
    for (int32_t j = 0; j < p->n; ++j)
    {
        worst = fmax(worst, fabs(residual[j]));
        worst = fmax(worst, sign_violation(z[j], p->col_lower[j], p->col_upper[j]));
        *value += support_term(z[j], p->col_lower[j], p->col_upper[j]);
    }
    return worst;
}

/* How far v leaves the recession cone of [lo, hi]: v <= 0 when hi is finite, v >= 0
 * when lo is. */
static double recession_violation(double v, double lo, double hi)
{
    return fmax(isinf(hi) ? 0.0 : fmax(v, 0.0), isinf(lo) ? 0.0 : fmax(-v, 0.0));
}

/* The largest violation of a recession direction d of p, a linear problem: rows and
 * bounds. *slope receives c'd, negative when d proves unboundedness. */
static double ray_violation(const SpruceProblem *p, const double *d, double *slope)
{
    double worst = 0.0;
    *slope = 0.0;
    for (int32_t i = 0; i < p->A.rows; ++i)
    {
        double ad = 0.0;
        for (int64_t k = p->A.row_start[i]; k < p->A.row_start[i + 1]; ++k)
            ad += p->A.val[k] * d[p->A.col[k]];
        worst =
            fmax(worst, recession_violation(ad, p->row_lower[i], p->row_upper[i]));
    }
    for (int32_t j = 0; j < p->n; ++j)
    {
        worst =
            fmax(worst, recession_violation(d[j], p->col_lower[j], p->col_upper[j]));
        *slope += p->c[j] * d[j];
    }
    return worst;
}

/* ---- The rule, through the public interface ----------------------------- */

/* Only the trivial rules run, so that the other rules cannot change the reduced
 * problems these tests solve by hand. */
static SpruceOptions *trivial_options(void)
{
    static const char *const others[] = {
        "rule_singleton_columns", "rule_doubleton_equations",
        "rule_propagation",       "rule_redundant_rows",
        "rule_parallel_rows",     "rule_parallel_columns",
        "relax_bounds",           "remove_dependent_rows",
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

/* A presolver that has presolved t with the trivial rules, or NULL. */
static SprucePresolver *presolved(const TestProblem *t)
{
    SpruceOptions *o = trivial_options();
    SprucePresolver *p = NULL;
    const bool created = o && spruce_create(&t->p, o, &p) == SPRUCE_OK;
    spruce_options_free(o);
    if (created && spruce_presolve(p) == SPRUCE_OK) return p;
    spruce_free(p);
    return NULL;
}

/* Fixing at finite bounds in both directions and at zero cost:
 *   min x0 + x1 + 2 x2 - x3
 *   row 0:  x0 +   x1 + x2             <= 6
 *   row 1:  x0 + 2 x1      + x3        >= 3
 *   row 2:  x0                  - x4   >= -2
 *   x0, x1 in [0, 10], x2 in [1, 10], x3 in [0, 1], x4 in [-1, 5].
 * x2 goes down to 1, x3 up to 1 and x4 (cost zero) down to -1; row 2 becomes a
 * singleton the trivial rules drop. Reduced: min x0 + x1 + 1 s.t. x0 + x1 <= 5,
 * x0 + 2 x1 >= 2, solved by x = (0, 1), y = (0, -1/2), z = (-1/2, 0). */
static int fix_finite_bounds(void)
{
    TestProblem t;
    const double A[] = {1, 1, 1, 0, 0, 1, 2, 0, 1, 0, 1, 0, 0, 0, -1};
    const double rl[] = {-INFINITY, 3, -2}, ru[] = {6, INFINITY, INFINITY};
    const double cl[] = {0, 0, 1, 0, -1}, cu[] = {10, 10, 10, 1, 5};
    const double c[] = {1, 1, 2, -1, 0};
    test_problem(&t, 3, 5, A, rl, ru, cl, cu, c);
    SprucePresolver *p = presolved(&t);
    CHECK(p != NULL);
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r->n == 2 && r->A.rows == 2 && r->c0 == 1.0);
    CHECK(r->row_upper[0] == 5.0 && r->row_lower[1] == 2.0);
    const double xr[] = {0, 1}, yr[] = {0, -0.5}, zr[] = {-0.5, 0};
    const SprucePointView view = {xr, yr, zr, NULL};
    double x[5], y[3], z[5];
    SprucePoint original = {x, y, z, NULL};
    const SpruceRequest request = {SPRUCE_PRIMAL_DUAL, false, 1e-9};
    CHECK(spruce_recover(p, &request, &view, &original) == SPRUCE_OK);
    CHECK(test_kkt(&t.p, x, y, z) < 1e-12);
    CHECK(x[2] == 1.0 && x[3] == 1.0 && x[4] == -1.0);
    CHECK(z[2] == -2.0 && z[3] == 1.5 && z[4] == 0.0); /* normals of the bounds */
    spruce_free(p);
    return 0;
}

/* Two columns move to infinity, x2 down and x3 up; they share row 3:
 *   min x0 + 2 x1
 *   row 0:  x0 +   x1                >= 1
 *   row 1:  x0 +   x1 + x2           <= 4
 *   row 2:  x0        - x2           >= -1
 *   row 3:       2 x1 - x2 + x3      >= 2
 *   row 4:  x0             - x3      <= 5
 *   x0, x1 in [0, 10], x2 in (-inf, 3], x3 in [0, inf).
 * x2 takes rows 1-3, then x3 row 4. Reduced: min x0 + 2 x1 s.t. x0 + x1 >= 1,
 * solved by x = (1, 0), y = -1, z = (0, -1). Recovery: x3 = max(0, -(5 - 1)) = 0,
 * its opposite bound; x2 = min(3, 4 - 1, -(-1 - 1), -(2 - 0)) = -2, from row 3. */
static int fix_at_infinity_rule(void)
{
    TestProblem t;
    const double A[] = {1,  1, 0, 0, 1,  1, 1, 0, 1, 0,
                        -1, 0, 0, 2, -1, 1, 1, 0, 0, -1};
    const double rl[] = {1, -INFINITY, -1, 2, -INFINITY};
    const double ru[] = {INFINITY, 4, INFINITY, INFINITY, 5};
    const double cl[] = {0, 0, -INFINITY, 0}, cu[] = {10, 10, 3, INFINITY};
    const double c[] = {1, 2, 0, 0};
    test_problem(&t, 5, 4, A, rl, ru, cl, cu, c);
    SprucePresolver *p = presolved(&t);
    CHECK(p != NULL);
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r->n == 2 && r->A.rows == 1 && r->row_lower[0] == 1.0);
    const double xr[] = {1, 0}, yr[] = {-1}, zr[] = {0, -1};
    const SprucePointView view = {xr, yr, zr, NULL};
    double x[4], y[5], z[4];
    SprucePoint original = {x, y, z, NULL};
    const SpruceRequest request = {SPRUCE_PRIMAL_DUAL, false, 1e-9};
    CHECK(spruce_recover(p, &request, &view, &original) == SPRUCE_OK);
    CHECK(test_kkt(&t.p, x, y, z) < 1e-12);
    CHECK(x[2] == -2.0 && x[3] == 0.0);
    CHECK(y[1] == 0.0 && y[2] == 0.0 && y[3] == 0.0 && y[4] == 0.0);
    CHECK(z[2] == 0.0 && z[3] == 0.0);
    spruce_free(p);
    return 0;
}

/* A removal unlocks another column, which the rule sees again through its lock
 * watch:
 *   min x0 + x1 + 2 x3
 *   row 0:       x1 - x2        >= 0
 *   row 1:  x0 + x1      + x3   <= 4
 *   row 2:  x0           + x3   >= 1
 *   x0, x3 in [0, 10], x1 in [0, inf), x2 free.
 * x2 goes to -inf with row 0, the only row that stops x1 from going down; on the
 * next pass x1, still in row 1, goes down to 0. Reduced: x0 + x3 <= 4,
 * x0 + x3 >= 1, solved by x = (1, 0), y = (0, -1), z = (0, -1). */
static int cascade(void)
{
    TestProblem t;
    const double A[] = {0, 1, -1, 0, 1, 1, 0, 1, 1, 0, 0, 1};
    const double rl[] = {0, -INFINITY, 1}, ru[] = {INFINITY, 4, INFINITY};
    const double cl[] = {0, 0, -INFINITY, 0}, cu[] = {10, INFINITY, INFINITY, 10};
    const double c[] = {1, 1, 0, 2};
    test_problem(&t, 3, 4, A, rl, ru, cl, cu, c);
    SprucePresolver *p = presolved(&t);
    CHECK(p != NULL);
    CHECK(spruce_reduced(p)->n == 2 && spruce_reduced(p)->A.rows == 2);
    const double xr[] = {1, 0}, yr[] = {0, -1}, zr[] = {0, -1};
    const SprucePointView view = {xr, yr, zr, NULL};
    double x[4], y[3], z[4];
    SprucePoint original = {x, y, z, NULL};
    const SpruceRequest request = {SPRUCE_PRIMAL_DUAL, false, 1e-9};
    CHECK(spruce_recover(p, &request, &view, &original) == SPRUCE_OK);
    CHECK(test_kkt(&t.p, x, y, z) < 1e-12);
    CHECK(x[1] == 0.0 && x[2] == 0.0); /* x2 <= x1 */
    spruce_free(p);
    return 0;
}

/* An improving cost with nothing in the way, in either direction, through the
 * default options. */
static int unbounded(void)
{
    TestProblem t;
    SprucePresolver *p = NULL;
    /* min x0 - x1  s.t.  x0 + x1 >= 1,  x0 in [0, 5], x1 in [0, inf): x1 goes up. */
    const double A[] = {1, 1};
    const double rl[] = {1}, ru[] = {INFINITY};
    const double cl[] = {0, 0}, cu[] = {5, INFINITY}, c[] = {1, -1};
    test_problem(&t, 1, 2, A, rl, ru, cl, cu, c);
    CHECK(spruce_create(&t.p, NULL, &p) == SPRUCE_OK);
    CHECK(spruce_presolve(p) == SPRUCE_UNBOUNDED_OR_INFEASIBLE);
    CHECK(spruce_reduced(p) == NULL);
    spruce_free(p);
    /* min x1  s.t.  x0 - x1 >= 0,  x0 in [0, 1], x1 free: x1 goes down (x0 is fixed
     * at 1 on the way). */
    const double A2[] = {1, -1};
    const double rl2[] = {0}, cl2[] = {0, -INFINITY}, cu2[] = {1, INFINITY};
    const double c2[] = {0, 1};
    test_problem(&t, 1, 2, A2, rl2, ru, cl2, cu2, c2);
    CHECK(spruce_create(&t.p, NULL, &p) == SPRUCE_OK);
    CHECK(spruce_presolve(p) == SPRUCE_UNBOUNDED_OR_INFEASIBLE);
    spruce_free(p);
    return 0;
}

/* A column of Q is not linear: min ½ x0² + 5 x0 + x1 s.t. x0 + x1 <= 10, x0 free,
 * x1 in [0, 10]. Treated as linear, x0 would prove the problem unbounded. x1 goes
 * down to 0, the row becomes x0 <= 10, and x0, in no row and with its diagonal its
 * only quadratic term, goes to the minimizer -5 of ½ x0² + 5 x0. */
static int quadratic_skipped(void)
{
    TestProblem t;
    const double A[] = {1, 1};
    const double rl[] = {-INFINITY}, ru[] = {10};
    const double cl[] = {-INFINITY, 0}, cu[] = {INFINITY, 10}, c[] = {5, 1};
    test_problem(&t, 1, 2, A, rl, ru, cl, cu, c);
    const double Q[] = {1, 0, 0, 0};
    test_quadratic(&t, Q);
    SprucePresolver *p = presolved(&t);
    CHECK(p != NULL);
    const SpruceProblem *r = spruce_reduced(p);
    CHECK(r->n == 0 && r->c0 == -12.5);
    const SprucePointView view = {NULL, NULL, NULL, NULL};
    double x[2], y[1], z[2];
    SprucePoint original = {x, y, z, NULL};
    const SpruceRequest request = {SPRUCE_PRIMAL_DUAL, false, 1e-9};
    CHECK(spruce_recover(p, &request, &view, &original) == SPRUCE_OK);
    CHECK(test_kkt(&t.p, x, y, z) < 1e-12);
    CHECK(x[0] == -5.0 && x[1] == 0.0);
    spruce_free(p);
    return 0;
}

/* Locked columns and empty columns are not the rule's: x0 and x2 share an equality
 * row, and x1 is empty, which only the empty-column rule (off here) may fix. */
static int left_alone(void)
{
    TestProblem t;
    const double A[] = {1, 0, 1};
    const double rl[] = {2}, ru[] = {2};
    const double cl[] = {0, 0, 0}, cu[] = {5, 5, 5}, c[] = {1, 1, -1};
    test_problem(&t, 1, 3, A, rl, ru, cl, cu, c);
    SpruceOptions *o = trivial_options();
    SprucePresolver *p = NULL;
    CHECK(o && spruce_options_set(o, "rule_empty_columns", 0.0) == SPRUCE_OK);
    CHECK(spruce_create(&t.p, o, &p) == SPRUCE_OK);
    spruce_options_free(o);
    CHECK(spruce_presolve(p) == SPRUCE_OK);
    CHECK(spruce_reduced(p)->n == 3 && spruce_reduced(p)->A.rows == 1);
    spruce_free(p);
    return 0;
}

/* The core x0 + x1 >= 3, x0 + x1 <= 1 is infeasible; x2 goes to -inf with row 2
 * and x3 down to 2, after which row 3 becomes the bound x1 <= 4:
 *   row 2:  x0 - x2 >= 0,  row 3:  x1 + x3 <= 6,
 *   x0, x1 in [0, inf), x2 free, x3 in [2, 10], c = (1, 1, 0, 1).
 * The reduced certificate y = (-1, 1) maps back with zero multipliers on the
 * removed rows; its support value is -3 + 1 = -2. */
static int farkas_round_trip(void)
{
    TestProblem t;
    const double A[] = {1, 1, 0, 0, 1, 1, 0, 0, 1, 0, -1, 0, 0, 1, 0, 1};
    const double rl[] = {3, -INFINITY, 0, -INFINITY};
    const double ru[] = {INFINITY, 1, INFINITY, 6};
    const double cl[] = {0, 0, -INFINITY, 2},
                 cu[] = {INFINITY, INFINITY, INFINITY, 10};
    const double c[] = {1, 1, 0, 1};
    test_problem(&t, 4, 4, A, rl, ru, cl, cu, c);
    SprucePresolver *p = presolved(&t);
    CHECK(p != NULL);
    CHECK(spruce_reduced(p)->n == 2 && spruce_reduced(p)->A.rows == 2);
    const double yr[] = {-1, 1}, zr[] = {0, 0};
    const SprucePointView view = {NULL, yr, zr, NULL};
    double y[4], z[4], value;
    SprucePoint original = {NULL, y, z, NULL};
    const SpruceRequest request = {SPRUCE_FARKAS, false, 1e-9};
    CHECK(spruce_recover(p, &request, &view, &original) == SPRUCE_OK);
    CHECK(farkas_violation(&t.p, y, z, &value) < 1e-12 && value == -2.0);
    CHECK(y[2] == 0.0 && y[3] == 0.0 && z[2] == 0.0);
    spruce_free(p);
    return 0;
}

/* The core min -x0 - x1 s.t. x0 - x1 <= 1, -x0 + x1 <= 1, x0, x1 >= 0 is unbounded
 * along d = (1, 1), which the presolve does not prove. Around it:
 *   row 2:  x0 + x1 + x2 <= 5        x2 free, cost 0: goes to -inf with row 2
 *   row 3:  x0 + x3 >= 2             x3 in [0, 3], cost -1: goes up to 3, after
 *                                    which row 3 is dropped
 *   row 4:  -x0 - x1 + x4 <= 3       x4 <= 7, cost 0: goes to -inf with row 4
 * Recovery gives x2 the component min(0, -(1 + 1)) = -2, so that (Ad)_2 <= 0; x4
 * the component min(0, (0 + 2) / 1) = 0, which its finite upper bound requires;
 * and x3 the component 0. */
static int ray_round_trip(void)
{
    TestProblem t;
    const double A[] = {1, -1, 0, 0, 0, -1, 1, 0,  0,  0, 1, 1, 1,
                        0, 0,  1, 0, 0, 1,  0, -1, -1, 0, 0, 1};
    const double rl[] = {-INFINITY, -INFINITY, -INFINITY, 2, -INFINITY};
    const double ru[] = {1, 1, 5, INFINITY, 3};
    const double cl[] = {0, 0, -INFINITY, 0, -INFINITY};
    const double cu[] = {INFINITY, INFINITY, INFINITY, 3, 7};
    const double c[] = {-1, -1, 0, -1, 0};
    test_problem(&t, 5, 5, A, rl, ru, cl, cu, c);
    SprucePresolver *p = presolved(&t);
    CHECK(p != NULL);
    CHECK(spruce_reduced(p)->n == 2 && spruce_reduced(p)->A.rows == 2);
    const double dr[] = {1, 1};
    const SprucePointView view = {dr, NULL, NULL, NULL};
    double d[5], slope;
    SprucePoint original = {d, NULL, NULL, NULL};
    const SpruceRequest request = {SPRUCE_RAY, false, 1e-9};
    CHECK(spruce_recover(p, &request, &view, &original) == SPRUCE_OK);
    CHECK(ray_violation(&t.p, d, &slope) == 0.0 && slope == -2.0);
    CHECK(d[2] == -2.0 && d[3] == 0.0 && d[4] == 0.0);
    spruce_free(p);
    return 0;
}

/* ---- The primitive, by hand --------------------------------------------- */

typedef struct
{
    TestProblem t;
    PfModel model;
    PfTape tape;
    PfWorkspace *ws;
    double x[T_MAX], y[T_MAX], z[T_MAX];
} Fixture;

static int open_fixture(Fixture *f)
{
    const PfNumerics nm = pf_numerics_default();
    memset(&f->tape, 0, sizeof(f->tape));
    CHECK(pf_model_copy(&f->model, &f->t.p) == PF_OK);
    CHECK(pf_ws_create(&f->ws, &f->model, &nm, &f->tape) == PF_OK);
    return 0;
}

static void close_fixture(Fixture *f)
{
    pf_ws_destroy(f->ws);
    pf_tape_free(&f->tape);
    pf_model_free(&f->model);
}

/* Recovers a primal-dual point of the original problem from one of the current
 * workspace, given in reduced numbering, and returns its KKT violation. */
static double recover(Fixture *f, const double *x, const double *y, const double *z)
{
    PfModel reduced;
    int32_t *col_of, *row_of;
    if (pf_ws_emit(f->ws, &reduced, &col_of, &row_of) != PF_OK) return INFINITY;
    memset(f->x, 0, sizeof(f->x));
    memset(f->y, 0, sizeof(f->y));
    memset(f->z, 0, sizeof(f->z));
    for (int32_t k = 0; k < reduced.n; ++k)
    {
        f->x[col_of[k]] = x[k];
        f->z[col_of[k]] = z[k];
    }
    for (int32_t r = 0; r < reduced.m; ++r) f->y[row_of[r]] = y[r];
    PfRecoverState state = {SPRUCE_PRIMAL_DUAL, 1e-9, f->x, f->y, f->z};
    const PfStatus status = pf_replay(&f->tape, &state, false);
    pf_derive_z(&f->model, SPRUCE_PRIMAL_DUAL, f->x, f->y, NULL, f->z);
    pf_model_free(&reduced);
    free(col_of);
    free(row_of);
    return status == PF_OK ? test_kkt(&f->t.p, f->x, f->y, f->z) : INFINITY;
}

/*   row 0:  x0      + 2 x2         <= 8
 *   row 1:       x1 -   x2         >= -1
 *   row 2:              x2         <= 3
 *   row 3:  x0 + x1 +   x2         free
 *   row 4:  x0 + x1                >= 1
 *   row 5:  x0             +  x3   >= -5
 *   row 6:       x1        -  x3   <= 4
 *   min x0 + x1,  x0, x1 in [0, 10], x2 in (-inf, 7], x3 in [-2, inf).
 * x2 goes down with rows 0-3, x3 up with rows 5 and 6. Reduced: x0 + x1 >= 1,
 * solved by x = (0, 1), y = -1. Recovery: x3 = max(-2, -5 - 0, (4 - 1) / -1) = -2
 * (its opposite bound) and x2 = min(7, (8 - 0) / 2, (-1 - 1) / -1, 3) = 2 (row 1).
 */
static int fix_at_infinity_by_hand(void)
{
    Fixture f;
    const double A[] = {1, 0, 2, 0, 0, 1, -1, 0, 0, 0, 1, 0, 1, 1,
                        1, 0, 1, 1, 0, 0, 1,  0, 0, 1, 0, 1, 0, -1};
    const double rl[] = {-INFINITY, -1, -INFINITY, -INFINITY, 1, -5, -INFINITY};
    const double ru[] = {8, INFINITY, 3, INFINITY, INFINITY, INFINITY, 4};
    const double cl[] = {0, 0, -INFINITY, -2}, cu[] = {10, 10, 7, INFINITY};
    const double c[] = {1, 1, 0, 0};
    test_problem(&f.t, 7, 4, A, rl, ru, cl, cu, c);
    CHECK(open_fixture(&f) == 0);
    CHECK(f.ws->locks[2].down == 0 && f.ws->locks[2].up == 3);
    CHECK(pf_fix_at_infinity(f.ws, 2, PF_LOWER) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->live_rows == 3 && f.ws->live_cols == 3);
    /* (2, 7) (lower, 4 rows), then row 0: (0, 2) (1 other, side 8) (x0, 1), ... */
    PfRecord r = pf_tape_record(&f.tape, 0);
    CHECK(r.kind == PF_REC_FIX_AT_INFINITY && r.len == 14);
    CHECK(r.idx[0] == 2 && r.val[0] == 7.0 && r.idx[1] == PF_LOWER &&
          r.val[1] == 4.0);
    CHECK(r.idx[2] == 0 && r.val[2] == 2.0 && r.idx[3] == 1 && r.val[3] == 8.0);
    CHECK(r.idx[4] == 0 && r.val[4] == 1.0);
    CHECK(r.idx[5] == 1 && r.val[5] == -1.0 && r.idx[6] == 1 && r.val[6] == -1.0);
    CHECK(r.idx[10] == 3 && r.idx[11] == 2 && r.val[11] == INFINITY); /* free row */
    CHECK(pf_fix_at_infinity(f.ws, 3, PF_UPPER) == PF_OK);
    CHECK(pf_ws_check(f.ws) && f.ws->live_rows == 1 && f.ws->live_cols == 2);
    r = pf_tape_record(&f.tape, 1);
    CHECK(r.len == 8 && r.idx[0] == 3 && r.val[0] == -2.0 && r.idx[1] == PF_UPPER);
    /* Moving x3 up raises row 5 away from its lower side. */
    CHECK(r.idx[3] == 1 && r.val[3] == -5.0);
    const double x[] = {0, 1}, y[] = {-1}, z[] = {0, 0};
    CHECK(recover(&f, x, y, z) < 1e-12);
    CHECK(f.x[2] == 2.0 && f.x[3] == -2.0 && f.y[4] == -1.0);
    for (int32_t i = 0; i < 7; ++i) CHECK(i == 4 || f.y[i] == 0.0);
    close_fixture(&f);
    return 0;
}

/* Every precondition of fix_at_infinity and of the proof of unboundedness:
 *   row 0:  x0 + x1 + x2 + x3 + x4 + x6 + x7 + x8 <= 10
 *   row 1:  x1 + x5 >= -3
 *   x2, x7 >= 0, x5 = 5, the others free; c = (1, 0, 0, 0, 1, 0, -1, 1, 0);
 *   Q = diag(0, 0, 0, 1, 1, 0, 0, 0, 0).
 * Row 0 locks every column it holds upwards, row 1 locks x1 and x5 downwards. */
static int rejections(void)
{
    Fixture f;
    const double A[] = {1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    const double rl[] = {-INFINITY, -3}, ru[] = {10, INFINITY};
    const double cl[] = {-INFINITY, -INFINITY, 0, -INFINITY, -INFINITY,
                         5,         -INFINITY, 0, -INFINITY};
    const double cu[] = {INFINITY, INFINITY, INFINITY, INFINITY, INFINITY,
                         5,        INFINITY, INFINITY, INFINITY};
    const double c[] = {1, 0, 0, 0, 1, 0, -1, 1, 0};
    test_problem(&f.t, 2, 9, A, rl, ru, cl, cu, c);
    double Q[81] = {0};
    Q[3 * 9 + 3] = Q[4 * 9 + 4] = 1.0;
    test_quadratic(&f.t, Q);
    CHECK(open_fixture(&f) == 0);
    const int64_t nnz = f.ws->A.nnz;
    CHECK(pf_fix_at_infinity(f.ws, 0, PF_LOWER) == PF_REJECTED); /* cost */
    CHECK(pf_fix_at_infinity(f.ws, 1, PF_LOWER) == PF_REJECTED); /* row 1 */
    CHECK(pf_fix_at_infinity(f.ws, 1, PF_UPPER) == PF_REJECTED); /* row 0 */
    CHECK(pf_fix_at_infinity(f.ws, 2, PF_LOWER) == PF_REJECTED); /* bound 0 */
    CHECK(pf_fix_at_infinity(f.ws, 3, PF_LOWER) == PF_REJECTED); /* in Q */
    CHECK(pf_fix_at_infinity(f.ws, 5, PF_UPPER) == PF_REJECTED); /* bound 5 */
    CHECK(pf_fix_at_infinity(f.ws, -1, PF_LOWER) == PF_REJECTED);
    CHECK(pf_fix_at_infinity(f.ws, 9, PF_LOWER) == PF_REJECTED);
    CHECK(pf_fix_at_infinity(f.ws, 8, (PfSide) 2) == PF_REJECTED);
    CHECK(pf_prove_unbounded_column(f.ws, 0) == PF_UNBOUNDED);
    CHECK(pf_prove_unbounded_column(f.ws, 1) == PF_REJECTED); /* zero cost */
    CHECK(pf_prove_unbounded_column(f.ws, 4) == PF_REJECTED); /* in Q */
    CHECK(pf_prove_unbounded_column(f.ws, 6) == PF_REJECTED); /* row 0 */
    CHECK(pf_prove_unbounded_column(f.ws, 7) == PF_REJECTED); /* bound 0 */
    CHECK(pf_prove_unbounded_column(f.ws, -1) == PF_REJECTED);
    CHECK(pf_prove_unbounded_column(f.ws, 9) == PF_REJECTED);
    CHECK(f.tape.count == 0 && f.ws->A.nnz == nnz && pf_ws_check(f.ws));
    CHECK(f.ws->live_rows == 2 && f.ws->live_cols == 9);
    /* The proof as a plan step. */
    PfPlans plans = {0};
    pf_plan_unbounded_column(&plans, 0);
    pf_plan_unbounded_column(&plans, 6);
    CHECK(!plans.failed && plans.n_plans == 2);
    CHECK(pf_step_apply(f.ws, &plans, 0) == PF_UNBOUNDED);
    CHECK(pf_step_apply(f.ws, &plans, 1) == PF_REJECTED);
    pf_plans_free(&plans);
    /* x8 may go down, once: it takes row 0, and is gone afterwards. */
    CHECK(pf_fix_at_infinity(f.ws, 8, PF_UPPER) == PF_REJECTED); /* row 0 */
    CHECK(pf_fix_at_infinity(f.ws, 8, PF_LOWER) == PF_OK);
    CHECK(pf_fix_at_infinity(f.ws, 8, PF_LOWER) == PF_REJECTED);
    CHECK(f.tape.count == 1 && pf_ws_check(f.ws) && f.ws->live_rows == 1);
    close_fixture(&f);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(fix_finite_bounds, failures);
    RUN(fix_at_infinity_rule, failures);
    RUN(cascade, failures);
    RUN(unbounded, failures);
    RUN(quadratic_skipped, failures);
    RUN(left_alone, failures);
    RUN(farkas_round_trip, failures);
    RUN(ray_round_trip, failures);
    RUN(fix_at_infinity_by_hand, failures);
    RUN(rejections, failures);
    return failures != 0;
}
