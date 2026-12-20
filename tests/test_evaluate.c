/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "spruce/spruce.h"
#include "test.h"

#include <math.h>
#include <string.h>

#define SQRT2 1.41421356237309504880

static bool near(double value, double expected, double tolerance)
{
    return fabs(value - expected) <= tolerance * (1.0 + fabs(expected));
}

static SpruceSparse sparse_of(int32_t rows, int32_t cols, const int64_t *start,
                              const int32_t *col, const double *val)
{
    SpruceSparse s;
    s.rows = rows;
    s.cols = cols;
    s.nnz = start[rows];
    s.row_start = start;
    s.col = col;
    s.val = val;
    return s;
}

static SpruceProblem problem_of(int32_t n, const double *lower, const double *upper,
                                const double *c)
{
    SpruceProblem p;
    memset(&p, 0, sizeof(p));
    p.n = n;
    p.col_lower = lower;
    p.col_upper = upper;
    p.c = c;
    return p;
}

static SpruceCone cone_of(SpruceConeType type, int32_t dim, const int32_t *index)
{
    SpruceCone cone;
    memset(&cone, 0, sizeof(cone));
    cone.type = type;
    cone.dim = dim;
    cone.index = index;
    return cone;
}

static SpruceStatus measure(const SpruceProblem *p, SpruceRecovery kind,
                            const double *x, const double *y, const double *z,
                            const double *affine_z, SpruceResiduals *r)
{
    SprucePointView point;
    point.x = x;
    point.y = y;
    point.z = z;
    point.affine_z = affine_z;
    return spruce_evaluate(p, kind, &point, r);
}

/* Every measure reads as a failure. */
static bool failed(const SpruceResiduals *r)
{
    return isnan(r->primal_objective) && isnan(r->dual_objective) &&
           r->objective_gap == INFINITY && r->primal_residual == INFINITY &&
           r->dual_residual == INFINITY && r->dual_cone_residual == INFINITY &&
           r->complementarity == INFINITY && r->certificate_value == INFINITY;
}

/* ---- Linear programs
 * ---------------------------------------------------------------- */

/*   minimize    0.5 - 0.75 x1 - 1.25 x2 - x3
 *   subject to  x1 + x2 <= 3,  x1 + 3 x2 <= 5,  x1, x2 >= 0,  0 <= x3 <= 1
 * Optimum x = (2, 1, 1), y = (0.5, 0.25), z = (0, 0, 1), value -3.25; every number
 * is dyadic, so the measures of the optimum are exactly zero. */
static const int64_t lp_start[] = {0, 2, 4};
static const int32_t lp_col[] = {0, 1, 1, 0}; /* the second row is unsorted */
static const double lp_val[] = {1.0, 1.0, 3.0, 1.0};
static const double lp_row_lower[] = {-INFINITY, -INFINITY};
static const double lp_row_upper[] = {3.0, 5.0};
static const double lp_lower[] = {0.0, 0.0, 0.0};
static const double lp_upper[] = {INFINITY, INFINITY, 1.0};
static const double lp_c[] = {-0.75, -1.25, -1.0};

static SpruceProblem lp(void)
{
    SpruceProblem p = problem_of(3, lp_lower, lp_upper, lp_c);
    p.c0 = 0.5;
    p.A = sparse_of(2, 3, lp_start, lp_col, lp_val);
    p.row_lower = lp_row_lower;
    p.row_upper = lp_row_upper;
    return p;
}

static int lp_optimum(void)
{
    const SpruceProblem p = lp();
    const double x[] = {2.0, 1.0, 1.0}, y[] = {0.5, 0.25}, z[] = {0.0, 0.0, 1.0};
    SpruceResiduals r;
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x, y, z, NULL, &r) == SPRUCE_OK);
    CHECK(r.primal_objective == -3.25 && r.dual_objective == -3.25);
    CHECK(r.objective_gap == 0.0 && r.primal_residual == 0.0);
    CHECK(r.dual_residual == 0.0 && r.dual_cone_residual == 0.0);
    CHECK(r.complementarity == 0.0 && r.certificate_value == 0.0);
    CHECK(measure(&p, SPRUCE_PRIMAL, x, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(r.primal_objective == -3.25 && r.primal_residual == 0.0);
    CHECK(r.dual_objective == 0.0 && r.dual_residual == 0.0 &&
          r.objective_gap == 0.0);
    return 0;
}

static int lp_perturbed(void)
{
    const SpruceProblem p = lp();
    const double x[] = {2.0, 1.0, 1.0}, y[] = {0.5, 0.25}, z[] = {0.0, 0.0, 1.0};
    SpruceResiduals r;

    /* Both rows violated by 0.5, at activities 3.5 and 5.5. */
    const double x_out[] = {2.5, 1.0, 1.0};
    CHECK(measure(&p, SPRUCE_PRIMAL, x_out, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.primal_residual, 0.5 / 4.5, 1e-15));
    CHECK(r.primal_objective == -3.625);

    /* A negative normal at the infinite lower side of row 1: a dual cone violation
     * of 0.5, a stationarity residual (-1, -1, 0), and its support term skipped. */
    const double y_sign[] = {-0.5, 0.25};
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x, y_sign, z, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.dual_cone_residual, 0.25, 1e-15));
    CHECK(near(r.dual_residual, 1.0 / 2.25, 1e-15));
    CHECK(r.dual_objective == -1.75 && near(r.objective_gap, 0.25, 1e-15));
    CHECK(r.complementarity == 0.0 && r.primal_residual == 0.0);

    /* A normal at the lower bound of x1, which is not active: the product
     * 0.25 * 2 counts in complementarity. */
    const double z_slack[] = {-0.25, 0.0, 1.0};
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x, y, z_slack, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.complementarity, 0.5 / 4.25, 1e-15));
    CHECK(near(r.dual_residual, 0.25 / 2.25, 1e-15));
    CHECK(r.dual_cone_residual == 0.0 && r.objective_gap == 0.0);

    /* x3 off its upper bound while z3 > 0: complementarity and a gap of 0.5. */
    const double x_inner[] = {2.0, 1.0, 0.5};
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x_inner, y, z, NULL, &r) == SPRUCE_OK);
    CHECK(r.primal_objective == -2.75 && r.dual_objective == -3.25);
    CHECK(near(r.complementarity, 0.5 / 3.75, 1e-15));
    CHECK(near(r.objective_gap, 0.5 / 7.0, 1e-15));

    /* A positive normal at the infinite upper bound of x2. */
    const double z_sign[] = {0.0, 0.5, 1.0};
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x, y, z_sign, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.dual_cone_residual, 0.25, 1e-15));
    return 0;
}

/* A free row, a ranged row and a row with only a lower side, on one free column:
 * minimize -2 x with optimum x = 1 at the upper side of the ranged row. */
static int infinite_sides(void)
{
    const int64_t start[] = {0, 1, 2, 3};
    const int32_t col[] = {0, 0, 0};
    const double val[] = {1.0, 1.0, 1.0};
    const double row_lower[] = {-INFINITY, -1.0, 0.0};
    const double row_upper[] = {INFINITY, 1.0, INFINITY};
    const double lower[] = {-INFINITY}, upper[] = {INFINITY}, c[] = {-2.0};
    SpruceProblem p = problem_of(1, lower, upper, c);
    p.A = sparse_of(3, 1, start, col, val);
    p.row_lower = row_lower;
    p.row_upper = row_upper;
    const double x[] = {1.0}, y[] = {0.0, 2.0, 0.0}, z[] = {0.0};
    SpruceResiduals r;
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x, y, z, NULL, &r) == SPRUCE_OK);
    CHECK(r.primal_objective == -2.0 && r.dual_objective == -2.0);
    CHECK(r.primal_residual == 0.0 && r.dual_residual == 0.0);
    CHECK(r.dual_cone_residual == 0.0 && r.complementarity == 0.0);

    const double y_free[] = {0.5, 1.5, 0.0}; /* a normal on the free row */
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x, y_free, z, NULL, &r) == SPRUCE_OK);
    CHECK(r.dual_residual == 0.0 && near(r.dual_cone_residual, 0.2, 1e-15));

    /* A valid sign on the inactive lower side of the third row. */
    const double y_slack[] = {0.0, 2.5, -0.5};
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x, y_slack, z, NULL, &r) == SPRUCE_OK);
    CHECK(r.dual_cone_residual == 0.0 && near(r.complementarity, 0.5 / 3.0, 1e-15));
    CHECK(r.dual_objective == -2.5 && near(r.objective_gap, 0.5 / 5.5, 1e-15));

    const double x_far[] = {2.0};
    CHECK(measure(&p, SPRUCE_PRIMAL, x_far, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.primal_residual, 1.0 / 3.0, 1e-15));
    return 0;
}

/* ---- Quadratic program
 * -------------------------------------------------------------- */

/*   minimize    x'Qx / 2 + (Rx)'D(Rx) / 2 - 4.5 x1 - 5.5 x2   subject to x1 + x2 = 1
 * with Q = [2 1; 1 4] given by its upper triangle (row 0 unsorted), R = [1 1] and
 * D = 2, so H = [4 3; 3 6]. At x = (0.5, 0.5): Qx = (1.5, 2.5), R'D(Rx) = (2, 2),
 * the gradient is (-1, -1) and y = 1; x'Hx = 4, value -3, dual -2 - 1 = -3. */
static int quadratic(void)
{
    const int64_t q_start[] = {0, 2, 3}, r_start[] = {0, 2}, a_start[] = {0, 2};
    const int32_t q_col[] = {1, 0, 1}, r_col[] = {0, 1}, a_col[] = {1, 0};
    const double q_val[] = {1.0, 2.0, 4.0}, r_val[] = {1.0, 1.0},
                 a_val[] = {1.0, 1.0};
    const double D[] = {2.0}, sides[] = {1.0};
    const double lower[] = {-INFINITY, -INFINITY}, upper[] = {INFINITY, INFINITY};
    const double c[] = {-4.5, -5.5};
    SpruceProblem p = problem_of(2, lower, upper, c);
    p.Q = sparse_of(2, 2, q_start, q_col, q_val);
    p.R = sparse_of(1, 2, r_start, r_col, r_val);
    p.D = D;
    p.A = sparse_of(1, 2, a_start, a_col, a_val);
    p.row_lower = p.row_upper = sides;
    const double x[] = {0.5, 0.5}, y[] = {1.0}, z[] = {0.0, 0.0};
    SpruceResiduals r;
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x, y, z, NULL, &r) == SPRUCE_OK);
    CHECK(r.primal_objective == -3.0 && r.dual_objective == -3.0);
    CHECK(r.objective_gap == 0.0 && r.primal_residual == 0.0);
    CHECK(r.dual_residual == 0.0 && r.dual_cone_residual == 0.0);
    CHECK(r.complementarity == 0.0);

    /* Moving to x = (1, 0) keeps the row; the gradient becomes H x + c = (-0.5,
     * -2.5), so y = 1 leaves the stationarity residual (0.5, -1.5). */
    const double x_moved[] = {1.0, 0.0};
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x_moved, y, z, NULL, &r) == SPRUCE_OK);
    CHECK(r.primal_objective == -2.5 && r.dual_objective == -3.0);
    CHECK(near(r.dual_residual, 1.5 / 3.5, 1e-15));
    return 0;
}

/* ---- Certificates
 * ------------------------------------------------------------------- */

/* x1 + x2 <= 1 and x1 + x2 >= 3 over x >= 0. */
static int farkas(void)
{
    const int64_t start[] = {0, 2, 4};
    const int32_t col[] = {0, 1, 0, 1};
    const double val[] = {1.0, 1.0, 1.0, 1.0};
    const double row_lower[] = {-INFINITY, 3.0}, row_upper[] = {1.0, INFINITY};
    const double lower[] = {0.0, 0.0}, upper[] = {INFINITY, INFINITY};
    const double c[] = {1.0, 1.0};
    SpruceProblem p = problem_of(2, lower, upper, c);
    p.A = sparse_of(2, 2, start, col, val);
    p.row_lower = row_lower;
    p.row_upper = row_upper;
    SpruceResiduals r;

    /* A'y = 0 and V = 1 * 1 + (-1) * 3 = -2. Its length does not matter. */
    const double y[] = {1.0, -1.0}, z[] = {0.0, 0.0}, y_long[] = {1e3, -1e3};
    CHECK(measure(&p, SPRUCE_FARKAS, NULL, y, z, NULL, &r) == SPRUCE_OK);
    CHECK(r.certificate_value == -2.0 && r.dual_residual == 0.0);
    CHECK(r.dual_cone_residual == 0.0 && r.primal_residual == 0.0);
    CHECK(r.primal_objective == 0.0 && r.complementarity == 0.0);
    CHECK(measure(&p, SPRUCE_FARKAS, NULL, y_long, z, NULL, &r) == SPRUCE_OK);
    CHECK(r.certificate_value == -2.0 && r.dual_residual == 0.0);

    /* y = (1, 1), z = (-2, -2) balances, but y2 > 0 points to the infinite upper
     * side. Scaled to unit length: violation 1/3 over 1 + 2/3; V = 1/3. */
    const double y_bad[] = {1.0, 1.0}, z_bad[] = {-2.0, -2.0};
    CHECK(measure(&p, SPRUCE_FARKAS, NULL, y_bad, z_bad, NULL, &r) == SPRUCE_OK);
    CHECK(r.dual_residual == 0.0 && near(r.dual_cone_residual, 0.2, 1e-15));
    CHECK(near(r.certificate_value, 1.0 / 3.0, 1e-15));

    /* A short non-certificate cannot hide its residual behind its length. */
    const double y_short[] = {1e-12, 0.0};
    CHECK(measure(&p, SPRUCE_FARKAS, NULL, y_short, z, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.dual_residual, 0.5, 1e-15) &&
          near(r.certificate_value, 1.0, 1e-15));

    const double y_zero[] = {0.0, 0.0};
    CHECK(measure(&p, SPRUCE_FARKAS, NULL, y_zero, z, NULL, &r) == SPRUCE_OK);
    CHECK(r.certificate_value == 0.0 && r.dual_residual == 0.0);
    return 0;
}

/* x1 in [0, 1] and x1 >= 2: y = -1, z = 1 gives V = -2 + 1 = -1 at length 2. */
static int farkas_bounds(void)
{
    const int64_t start[] = {0, 1};
    const int32_t col[] = {0};
    const double val[] = {1.0}, row_lower[] = {2.0}, row_upper[] = {INFINITY};
    const double lower[] = {0.0}, upper[] = {1.0}, c[] = {0.0};
    SpruceProblem p = problem_of(1, lower, upper, c);
    p.A = sparse_of(1, 1, start, col, val);
    p.row_lower = row_lower;
    p.row_upper = row_upper;
    const double y[] = {-1.0}, z[] = {1.0};
    SpruceResiduals r;
    CHECK(measure(&p, SPRUCE_FARKAS, NULL, y, z, NULL, &r) == SPRUCE_OK);
    CHECK(r.certificate_value == -0.5 && r.dual_residual == 0.0);
    CHECK(r.dual_cone_residual == 0.0);
    return 0;
}

/* G x + h = (-1, x) in a second-order cone is empty; affine_z = (-1, 0) has
 * -affine_z in the cone, G'affine_z = 0 and V = -affine_z'h = -1. */
static int farkas_affine(void)
{
    const int64_t start[] = {0, 0, 1};
    const int32_t col[] = {0};
    const double val[] = {1.0}, h[] = {-1.0, 0.0};
    const double lower[] = {-INFINITY}, upper[] = {INFINITY}, c[] = {0.0};
    SpruceProblem p = problem_of(1, lower, upper, c);
    const SpruceCone soc = cone_of(SPRUCE_SOC, 2, NULL);
    p.G = sparse_of(2, 1, start, col, val);
    p.h = h;
    p.n_affine = 1;
    p.affine = &soc;
    const double z[] = {0.0}, affine_z[] = {-1.0, 0.0}, outside[] = {1.0, 0.0};
    SpruceResiduals r;
    CHECK(measure(&p, SPRUCE_FARKAS, NULL, NULL, z, affine_z, &r) == SPRUCE_OK);
    CHECK(r.certificate_value == -1.0 && r.dual_residual == 0.0);
    CHECK(r.dual_cone_residual == 0.0);
    /* -affine_z = (-1, 0) is one unit from the cone, over 1 + 1. */
    CHECK(measure(&p, SPRUCE_FARKAS, NULL, NULL, z, outside, &r) == SPRUCE_OK);
    CHECK(near(r.dual_cone_residual, 0.5, 1e-15) && r.certificate_value == 1.0);
    return 0;
}

/* minimize -x1 subject to x1 - x2 <= 1, x >= 0: d = (1, 1) is an improving ray. */
static int ray(void)
{
    const int64_t start[] = {0, 2};
    const int32_t col[] = {0, 1};
    const double val[] = {1.0, -1.0}, row_lower[] = {-INFINITY}, row_upper[] = {1.0};
    const double lower[] = {0.0, 0.0}, upper[] = {INFINITY, INFINITY};
    const double c[] = {-1.0, 0.0};
    SpruceProblem p = problem_of(2, lower, upper, c);
    p.A = sparse_of(1, 2, start, col, val);
    p.row_lower = row_lower;
    p.row_upper = row_upper;
    SpruceResiduals r;
    const double d[] = {1.0, 1.0}, d_long[] = {5e6, 5e6};
    CHECK(measure(&p, SPRUCE_RAY, d, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(r.certificate_value == -1.0 && r.primal_residual == 0.0);
    CHECK(r.dual_residual == 0.0 && r.dual_cone_residual == 0.0);
    CHECK(measure(&p, SPRUCE_RAY, d_long, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(r.certificate_value == -1.0 && r.primal_residual == 0.0);

    /* (1, 0) leaves the row: (A d)_1 = 1 against a magnitude of 1. */
    const double d_row[] = {1.0, 0.0}, d_bound[] = {-1.0, 0.0},
                 d_zero[] = {0.0, 0.0};
    CHECK(measure(&p, SPRUCE_RAY, d_row, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.primal_residual, 0.5, 1e-15) && r.certificate_value == -1.0);
    CHECK(measure(&p, SPRUCE_RAY, d_bound, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.primal_residual, 0.5, 1e-15) && r.certificate_value == 1.0);
    CHECK(measure(&p, SPRUCE_RAY, d_zero, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(r.certificate_value == 0.0 && r.primal_residual == 0.0);
    return 0;
}

/* H d = 0 is required: Q = diag(0, 1), and R = [1 -1] with D = 4. */
static int ray_curvature(void)
{
    const int64_t q_start[] = {0, 0, 1}, r_start[] = {0, 2};
    const int32_t q_col[] = {1}, r_col[] = {0, 1};
    const double q_val[] = {1.0}, r_val[] = {1.0, -1.0}, D[] = {4.0};
    const double lower[] = {-INFINITY, -INFINITY}, upper[] = {INFINITY, INFINITY};
    const double c[] = {-1.0, 0.0};
    SpruceProblem p = problem_of(2, lower, upper, c);
    p.Q = sparse_of(2, 2, q_start, q_col, q_val);
    SpruceResiduals r;
    const double flat[] = {1.0, 0.0}, curved[] = {1.0, 1.0};
    CHECK(measure(&p, SPRUCE_RAY, flat, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(r.dual_residual == 0.0 && r.certificate_value == -1.0);
    CHECK(measure(&p, SPRUCE_RAY, curved, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.dual_residual, 0.5, 1e-15));

    memset(&p.Q, 0, sizeof(p.Q));
    p.R = sparse_of(1, 2, r_start, r_col, r_val);
    p.D = D;
    /* R d = 0 along (1, 1); along (1, 0), H d = (4, -4) against magnitudes (4, 4).
     */
    CHECK(measure(&p, SPRUCE_RAY, curved, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(r.dual_residual == 0.0);
    CHECK(measure(&p, SPRUCE_RAY, flat, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.dual_residual, 0.8, 1e-15));
    return 0;
}

/* ---- Cones
 * -------------------------------------------------------------------------- */

/* minimize t subject to x1 = 3, x2 = 4, (t, x1, x2) in a second-order cone:
 * x = (5, 3, 4), y = (-0.6, -0.8), z = (-1, 0.6, 0.8), value 5. */
static const int64_t soc_start[] = {0, 1, 2};
static const int32_t soc_col[] = {1, 2};
static const double soc_val[] = {1.0, 1.0}, soc_sides[] = {3.0, 4.0};
static const double free_lower[] = {-INFINITY, -INFINITY, -INFINITY};
static const double free_upper[] = {INFINITY, INFINITY, INFINITY};
static const double soc_c[] = {1.0, 0.0, 0.0};
static const int32_t all3[] = {0, 1, 2};

static SpruceProblem soc_problem(void)
{
    SpruceProblem p = problem_of(3, free_lower, free_upper, soc_c);
    p.A = sparse_of(2, 3, soc_start, soc_col, soc_val);
    p.row_lower = p.row_upper = soc_sides;
    return p;
}

static int second_order(void)
{
    SpruceProblem p = soc_problem();
    const SpruceCone soc = cone_of(SPRUCE_SOC, 3, all3);
    p.n_cones = 1;
    p.cones = &soc;
    const double x[] = {5.0, 3.0, 4.0}, y[] = {-0.6, -0.8}, z[] = {-1.0, 0.6, 0.8};
    SpruceResiduals r;
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x, y, z, NULL, &r) == SPRUCE_OK);
    CHECK(r.primal_objective == 5.0 && near(r.dual_objective, 5.0, 1e-15));
    CHECK(r.primal_residual == 0.0 && r.dual_residual == 0.0);
    CHECK(r.dual_cone_residual <= 1e-15 && r.complementarity <= 1e-15);
    CHECK(r.objective_gap <= 1e-15);
    /* t = 4 leaves the cone by (5 - 4) / sqrt 2. */
    const double x_out[] = {4.0, 3.0, 4.0}, z_out[] = {-1.0, 1.2, 1.6};
    CHECK(measure(&p, SPRUCE_PRIMAL, x_out, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.primal_residual, (1.0 / SQRT2) / (1.0 + sqrt(41.0)), 1e-15));
    /* -z = (1, -1.2, -1.6) is (2 - 1) / sqrt 2 from the cone, over 1 + 1.6. */
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x, y, z_out, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.dual_cone_residual, (1.0 / SQRT2) / 2.6, 1e-15));
    return 0;
}

/* The same problem with the cone on G x + h, G = I and h = (1, 0, 0): the optimum
 * moves to x = (4, 3, 4) with value 4, and the dual objective gains affine_z'h. */
static int affine_second_order(void)
{
    SpruceProblem p = soc_problem();
    const int64_t start[] = {0, 1, 2, 3};
    const double ones[] = {1.0, 1.0, 1.0}, h[] = {1.0, 0.0, 0.0};
    const SpruceCone soc = cone_of(SPRUCE_SOC, 3, NULL);
    p.G = sparse_of(3, 3, start, all3, ones);
    p.h = h;
    p.n_affine = 1;
    p.affine = &soc;
    const double x[] = {4.0, 3.0, 4.0}, y[] = {-0.6, -0.8}, z[] = {0.0, 0.0, 0.0};
    const double affine_z[] = {-1.0, 0.6, 0.8};
    SpruceResiduals r;
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x, y, z, affine_z, &r) == SPRUCE_OK);
    CHECK(r.primal_objective == 4.0 && near(r.dual_objective, 4.0, 1e-15));
    CHECK(r.primal_residual == 0.0 && r.dual_residual == 0.0);
    CHECK(r.dual_cone_residual <= 1e-15 && r.complementarity <= 1e-15);
    const double x_out[] = {3.0, 3.0, 4.0};
    CHECK(measure(&p, SPRUCE_PRIMAL, x_out, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.primal_residual, (1.0 / SQRT2) / (1.0 + sqrt(41.0)), 1e-15));
    /* As a recession direction, d = (0, 3, 4) has G d = d outside the cone. */
    const double d[] = {0.0, 0.75, 1.0};
    p.A.rows = 0;
    CHECK(measure(&p, SPRUCE_RAY, d, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.primal_residual, (1.25 / SQRT2) / 2.25, 1e-15));
    return 0;
}

static int other_cones(void)
{
    SpruceProblem p = problem_of(3, free_lower, free_upper, soc_c);
    SpruceCone cone = cone_of(SPRUCE_EXP, 3, all3);
    p.n_cones = 1;
    p.cones = &cone;
    SpruceResiduals r;
    const double on[] = {0.0, 1.0, 1.0}, off[] = {1.0, 1.0, 1.0};
    const double z_in[] = {1.0, 0.0, -0.5}, z_out[] = {1.0, 0.0, -0.3};
    CHECK(measure(&p, SPRUCE_PRIMAL, on, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(r.primal_residual == 0.0);
    CHECK(measure(&p, SPRUCE_PRIMAL, off, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(r.primal_residual > 0.01 && r.primal_residual < 1.0);
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, on, NULL, z_in, NULL, &r) == SPRUCE_OK);
    CHECK(r.dual_cone_residual == 0.0);
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, on, NULL, z_out, NULL, &r) == SPRUCE_OK);
    CHECK(r.dual_cone_residual > 0.0);

    cone = cone_of(SPRUCE_POW, 3, all3);
    cone.alpha = 0.5;
    const double pz_in[] = {-0.5, -2.0, 2.0}, pz_out[] = {-0.5, -2.0, 2.5};
    const double member[] = {1.0, 4.0, -2.0};
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, member, NULL, pz_in, NULL, &r) ==
          SPRUCE_OK);
    CHECK(r.primal_residual == 0.0 && r.dual_cone_residual == 0.0);
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, member, NULL, pz_out, NULL, &r) ==
          SPRUCE_OK);
    CHECK(r.dual_cone_residual > 0.0);

    /* svec of [1 2; 2 1], eigenvalues 3 and -1. */
    cone = cone_of(SPRUCE_PSD, 3, all3);
    cone.order = 2;
    const double svec[] = {1.0, 2.0 * SQRT2, 1.0};
    CHECK(measure(&p, SPRUCE_PRIMAL, svec, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.primal_residual, 1.0 / (1.0 + sqrt(10.0)), 1e-14));
    return 0;
}

/* Several blocks: direct cones over permuted, interleaved columns, and affine
 * cones of three types on G = I, whose rows are read block after block. */
static int cone_blocks(void)
{
    const double lower[] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY,
                            -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    const double upper[] = {INFINITY, INFINITY, INFINITY, INFINITY,
                            INFINITY, INFINITY, INFINITY, INFINITY};
    const double c[8] = {0.0};
    const int32_t soc_index[] = {3, 0, 4}, rsoc_index[] = {5, 1, 2};
    SpruceProblem p = problem_of(6, lower, upper, c);
    SpruceCone cones[3];
    cones[0] = cone_of(SPRUCE_SOC, 3, soc_index);
    cones[1] = cone_of(SPRUCE_RSOC, 3, rsoc_index);
    p.n_cones = 2;
    p.cones = cones;
    /* (x3, x0, x4) = (5, 3, 4) is in the cone; (x5, x1, x2) = (1, 2, 3) is
     * sqrt 4.75 - 1.5 from the rotated cone. */
    const double x[] = {3.0, 2.0, 3.0, 5.0, 4.0, 1.0};
    SpruceResiduals r;
    CHECK(measure(&p, SPRUCE_PRIMAL, x, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.primal_residual, (sqrt(4.75) - 1.5) / (1.0 + sqrt(14.0)), 1e-14));

    const int64_t start[] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    const int32_t col[] = {0, 1, 2, 3, 4, 5, 6, 7};
    const double ones[] = {1, 1, 1, 1, 1, 1, 1, 1}, h[8] = {0.0};
    p = problem_of(8, lower, upper, c);
    cones[0] = cone_of(SPRUCE_NONNEGATIVE, 2, NULL);
    cones[1] = cone_of(SPRUCE_PSD, 3, NULL);
    cones[1].order = 2;
    cones[2] = cone_of(SPRUCE_EXP, 3, NULL);
    p.G = sparse_of(8, 8, start, col, ones);
    p.h = h;
    p.n_affine = 3;
    p.affine = cones;
    /* Blocks (1, -2), svec [1 2; 2 1] and (0, 1, 1): distances 2, 1 and 0. */
    const double v[] = {1.0, -2.0, 1.0, 2.0 * SQRT2, 1.0, 0.0, 1.0, 1.0};
    CHECK(measure(&p, SPRUCE_PRIMAL, v, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(near(r.primal_residual, 2.0 / (1.0 + sqrt(5.0)), 1e-15));
    /* <(1, 0), (-1, 0)> = -1 and <(1, 0, 0), (1, 0, 0)> = 1 must not cancel; the
     * second normal leaves the PSD cone by 1. */
    const double w[] = {1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0};
    const double z[8] = {0.0},
                 affine_z[] = {-1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, w, NULL, z, affine_z, &r) == SPRUCE_OK);
    CHECK(r.primal_residual == 0.0 && r.complementarity == 2.0);
    CHECK(near(r.dual_cone_residual, 0.5, 1e-15));
    return 0;
}

/* A nonnegative cone is a zero lower bound: its columns stay box columns, so a
 * positive normal at a finite upper bound is valid. */
static int nonnegative_cone(void)
{
    const double lower[] = {-INFINITY, -INFINITY}, upper[] = {INFINITY, 3.0};
    const double c[] = {1.0, -1.0};
    const int32_t index[] = {1, 0};
    SpruceProblem p = problem_of(2, lower, upper, c);
    const SpruceCone orthant = cone_of(SPRUCE_NONNEGATIVE, 2, index);
    p.n_cones = 1;
    p.cones = &orthant;
    SpruceResiduals r;
    const double x_out[] = {-1.0, 2.0};
    CHECK(measure(&p, SPRUCE_PRIMAL, x_out, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(r.primal_residual == 0.5);
    const double x[] = {0.0, 3.0}, z[] = {-1.0, 1.0}, z_sign[] = {1.0, 1.0};
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x, NULL, z, NULL, &r) == SPRUCE_OK);
    CHECK(r.primal_objective == -3.0 && r.dual_objective == -3.0);
    CHECK(r.dual_residual == 0.0 && r.dual_cone_residual == 0.0);
    CHECK(r.complementarity == 0.0 && r.primal_residual == 0.0);
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x, NULL, z_sign, NULL, &r) == SPRUCE_OK);
    CHECK(r.dual_cone_residual == 0.5);
    return 0;
}

/* ---- Inputs
 * ------------------------------------------------------------------------- */

static int invalid_point(void)
{
    const SpruceProblem p = lp();
    const double x[] = {2.0, 1.0, 1.0}, y[] = {0.5, 0.25}, z[] = {0.0, 0.0, 1.0};
    SprucePointView point;
    memset(&point, 0, sizeof(point));
    point.x = x;
    SpruceResiduals r;
    CHECK(spruce_evaluate(NULL, SPRUCE_PRIMAL, &point, &r) == SPRUCE_INVALID);
    CHECK(failed(&r));
    CHECK(spruce_evaluate(&p, SPRUCE_PRIMAL, NULL, &r) == SPRUCE_INVALID);
    CHECK(spruce_evaluate(&p, SPRUCE_PRIMAL, &point, NULL) == SPRUCE_INVALID);
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x, NULL, z, NULL, &r) == SPRUCE_INVALID);
    CHECK(failed(&r));
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x, y, NULL, NULL, &r) == SPRUCE_INVALID);
    CHECK(measure(&p, SPRUCE_FARKAS, x, y, NULL, NULL, &r) == SPRUCE_INVALID);
    CHECK(measure(&p, SPRUCE_RAY, NULL, y, z, NULL, &r) == SPRUCE_INVALID);
    CHECK(measure(&p, (SpruceRecovery) 9, x, y, z, NULL, &r) == SPRUCE_INVALID);

    /* A point with a NaN or an infinite entry fails every measure; entries the kind
     * does not read do not matter. */
    const double x_nan[] = {2.0, NAN, 1.0}, y_inf[] = {0.5, INFINITY};
    CHECK(measure(&p, SPRUCE_PRIMAL, x_nan, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(failed(&r));
    CHECK(measure(&p, SPRUCE_PRIMAL_DUAL, x, y_inf, z, NULL, &r) == SPRUCE_OK);
    CHECK(failed(&r));
    CHECK(measure(&p, SPRUCE_FARKAS, x_nan, y, z, NULL, &r) == SPRUCE_OK);
    CHECK(!failed(&r) && isfinite(r.certificate_value));
    /* Overflow cannot pass for a small residual. */
    const double x_huge[] = {1e308, 1e308, 1.0};
    CHECK(measure(&p, SPRUCE_PRIMAL, x_huge, NULL, NULL, NULL, &r) == SPRUCE_OK);
    CHECK(r.primal_residual == INFINITY);
    return 0;
}

static bool rejected(const SpruceProblem *p)
{
    const double x[] = {2.0, 1.0, 1.0, 0.0};
    SpruceResiduals r;
    return measure(p, SPRUCE_PRIMAL, x, NULL, NULL, NULL, &r) == SPRUCE_INVALID &&
           failed(&r);
}

static int invalid_problem(void)
{
    const SpruceProblem p = lp();
    SpruceProblem bad = p;
    bad.A.cols = 2;
    CHECK(rejected(&bad));
    bad = p;
    bad.n = -1;
    CHECK(rejected(&bad));
    const int64_t start[] = {0, 2, 4}, short_start[] = {0, 2, 3};
    const int32_t duplicate[] = {0, 0, 1, 2}, outside[] = {0, 3, 1, 2};
    bad.n = 3;
    bad.A = sparse_of(2, 3, start, duplicate, lp_val);
    CHECK(rejected(&bad));
    bad.A = sparse_of(2, 3, start, outside, lp_val);
    CHECK(rejected(&bad));
    bad.A = sparse_of(2, 3, short_start, lp_col, lp_val);
    bad.A.nnz = 4;
    CHECK(rejected(&bad));
    const double nan_val[] = {1.0, NAN, 3.0, 1.0};
    bad.A = sparse_of(2, 3, start, lp_col, nan_val);
    CHECK(rejected(&bad));

    /* Q below its diagonal, Q not square, R without D, D not finite; a negative D is
     * valid. */
    const int64_t q_start[] = {0, 0, 1, 1}, r_start[] = {0, 1};
    const int32_t q_col[] = {0}, r_col[] = {2};
    const double one[] = {1.0}, minus[] = {-1.0}, inf[] = {INFINITY};
    bad = p;
    bad.Q = sparse_of(3, 3, q_start, q_col, one);
    CHECK(rejected(&bad));
    bad.Q = sparse_of(1, 3, r_start, r_col, one);
    CHECK(rejected(&bad));
    bad = p;
    bad.R = sparse_of(1, 3, r_start, r_col, one);
    CHECK(rejected(&bad));
    bad.D = inf;
    CHECK(rejected(&bad));
    bad.D = minus;
    CHECK(!rejected(&bad));
    bad.D = one;
    CHECK(!rejected(&bad));

    /* G rows without cones or without h. */
    const SpruceCone soc = cone_of(SPRUCE_SOC, 1, NULL);
    bad = p;
    bad.G = sparse_of(1, 3, r_start, r_col, one);
    CHECK(rejected(&bad));
    bad.n_affine = 1;
    bad.affine = &soc;
    CHECK(rejected(&bad));
    bad.h = one;
    CHECK(!rejected(&bad));
    return 0;
}

static int invalid_cones(void)
{
    SpruceProblem p = problem_of(3, free_lower, free_upper, soc_c);
    const int32_t overlap[] = {0, 0, 1}, outside[] = {0, 1, 3};
    SpruceCone cones[2];
    cones[0] = cone_of(SPRUCE_SOC, 2, all3);
    cones[1] = cone_of(SPRUCE_SOC, 2, all3 + 1);
    p.n_cones = 2;
    p.cones = cones;
    CHECK(rejected(&p)); /* column 1 in both */
    cones[1] = cone_of(SPRUCE_SOC, 1, all3 + 2);
    CHECK(!rejected(&p));
    cones[0] = cone_of(SPRUCE_SOC, 2, overlap);
    CHECK(rejected(&p));
    cones[0] = cone_of(SPRUCE_SOC, 3, outside);
    p.n_cones = 1;
    CHECK(rejected(&p));
    cones[0] = cone_of(SPRUCE_POW, 3, all3);
    cones[0].alpha = 1.0;
    CHECK(rejected(&p));
    cones[0] = cone_of(SPRUCE_PSD, 3, all3);
    cones[0].order = 3;
    CHECK(rejected(&p));
    cones[0] = cone_of(SPRUCE_SOC, 3, NULL);
    CHECK(rejected(&p));
    p.cones = NULL;
    CHECK(rejected(&p));
    /* Members of a cone other than the orthant must be free. */
    const SpruceProblem lp_problem = lp();
    p = lp_problem;
    cones[0] = cone_of(SPRUCE_SOC, 3, all3);
    p.n_cones = 1;
    p.cones = cones;
    CHECK(rejected(&p));
    cones[0].type = SPRUCE_NONNEGATIVE;
    CHECK(!rejected(&p));
    return 0;
}

static int invalid_data(void)
{
    const SpruceProblem p = lp();
    SpruceProblem bad = p;
    const double c_nan[] = {1.0, NAN, 0.0};
    bad.c = c_nan;
    CHECK(rejected(&bad));
    bad = p;
    bad.c0 = INFINITY;
    CHECK(rejected(&bad));
    const double lower_plus[] = {INFINITY, -INFINITY},
                 upper_minus[] = {0.0, 0.0, -INFINITY};
    bad = p;
    bad.row_lower = lower_plus;
    CHECK(rejected(&bad));
    bad = p;
    bad.col_upper = upper_minus;
    CHECK(rejected(&bad));
    bad = p;
    bad.row_upper = NULL;
    CHECK(rejected(&bad));
    /* Crossed finite sides make an infeasible problem, not an invalid one. */
    const double crossed[] = {4.0, -INFINITY};
    bad = p;
    bad.row_lower = crossed;
    CHECK(!rejected(&bad));
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(lp_optimum, failures);
    RUN(lp_perturbed, failures);
    RUN(infinite_sides, failures);
    RUN(quadratic, failures);
    RUN(farkas, failures);
    RUN(farkas_bounds, failures);
    RUN(farkas_affine, failures);
    RUN(ray, failures);
    RUN(ray_curvature, failures);
    RUN(second_order, failures);
    RUN(affine_second_order, failures);
    RUN(other_cones, failures);
    RUN(cone_blocks, failures);
    RUN(nonnegative_cone, failures);
    RUN(invalid_point, failures);
    RUN(invalid_problem, failures);
    RUN(invalid_cones, failures);
    RUN(invalid_data, failures);
    return failures != 0;
}
