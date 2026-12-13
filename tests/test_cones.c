/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "test.h"
#include "verify/cones.h"
#include "verify/eigen.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define SQRT2 1.41421356237309504880
#define PI 3.14159265358979323846

static bool near(double value, double expected, double tolerance)
{
    return fabs(value - expected) <= tolerance * (1.0 + fabs(expected));
}

static PreFOSCone cone_of(PreFOSConeType type, int32_t dim)
{
    PreFOSCone cone;
    memset(&cone, 0, sizeof(cone));
    cone.type = type;
    cone.dim = dim;
    return cone;
}

static double distance(const PreFOSCone *cone, const double *v, bool dual)
{
    double work[2 * 64 * 64];
    return pf_verify_cone_distance(cone, v, dual, work);
}

static int compare_doubles(const void *a, const void *b)
{
    const double x = *(const double *) a, y = *(const double *) b;
    return (x > y) - (x < y);
}

/* X = H diag(lambda) H with the Householder reflection H = I - 2 u u' / u'u, whose
 * eigenvalues are lambda; stored dense, row-major. */
static void reflected(int32_t n, const double *lambda, const double *u, double *X)
{
    double uu = 0.0;
    for (int32_t i = 0; i < n; ++i) uu += u[i] * u[i];
    for (int32_t i = 0; i < n; ++i)
        for (int32_t j = 0; j < n; ++j)
        {
            double sum = 0.0;
            for (int32_t k = 0; k < n; ++k)
            {
                const double hik = (i == k) - 2.0 * u[i] * u[k] / uu;
                const double hjk = (j == k) - 2.0 * u[j] * u[k] / uu;
                sum += hik * lambda[k] * hjk;
            }
            X[i * n + j] = sum;
        }
}

static int eigenvalues(void)
{
    double a[9] = {2, 1, 0, 1, 2, 1, 0, 1, 2}, w[40];
    pf_verify_eigenvalues(3, a, w);
    qsort(w, 3, sizeof(double), compare_doubles);
    CHECK(near(w[0], 2.0 - SQRT2, 1e-14) && near(w[1], 2.0, 1e-14) &&
          near(w[2], 2.0 + SQRT2, 1e-14));

    /* A known spectrum with repeated and zero eigenvalues, hidden by a reflection.
     */
    enum
    {
        N = 40
    };
    static double X[N * N];
    double lambda[N], u[N];
    for (int32_t i = 0; i < N; ++i)
    {
        lambda[i] = i < 5 ? -1.0 : (double) (i % 7) - 2.0;
        u[i] = 1.0 + (double) ((i * 37) % 11);
    }
    reflected(N, lambda, u, X);
    pf_verify_eigenvalues(N, X, w);
    qsort(w, N, sizeof(double), compare_doubles);
    qsort(lambda, N, sizeof(double), compare_doubles);
    for (int32_t i = 0; i < N; ++i) CHECK(fabs(w[i] - lambda[i]) <= 1e-12);
    return 0;
}

static int orthant_and_second_order(void)
{
    const PreFOSCone orthant = cone_of(PREFOS_NONNEGATIVE, 4);
    const double v[] = {1.0, -2.0, 0.0, -2.0};
    CHECK(near(distance(&orthant, v, false), sqrt(8.0), 1e-15));
    CHECK(distance(&orthant, v, true) == distance(&orthant, v, false));

    const PreFOSCone soc = cone_of(PREFOS_SOC, 3), ray = cone_of(PREFOS_SOC, 1);
    const double inside[] = {5.0, 3.0, 4.0}, outside[] = {1.0, 3.0, 4.0};
    const double polar[] = {-5.0, 3.0, 4.0}, negative[] = {-1.0}, positive[] = {2.0};
    CHECK(distance(&soc, inside, false) == 0.0);
    CHECK(near(distance(&soc, outside, false), 2.0 * SQRT2, 1e-15));
    CHECK(near(distance(&soc, polar, false), 5.0 * SQRT2, 1e-15));
    CHECK(near(distance(&soc, outside, true), 2.0 * SQRT2, 1e-15)); /* self-dual */
    CHECK(distance(&ray, negative, false) == 1.0);
    CHECK(distance(&ray, positive, false) == 0.0);

    /* (u, v, x): ||x||^2 <= 2uv. (1, 2, 3) maps to t = 3/sqrt 2 and
     * r = ||(-1/sqrt 2, 3)|| = sqrt 9.5, so the distance is sqrt 4.75 - 1.5. */
    const PreFOSCone rsoc = cone_of(PREFOS_RSOC, 3), pair = cone_of(PREFOS_RSOC, 2);
    const double boundary[] = {1.0, 2.0, 2.0}, far[] = {1.0, 2.0, 3.0};
    const double apex[] = {0.0, 0.0, 1.0}, side[] = {-1.0, 2.0, 0.0};
    const double quadrant[] = {3.0, 0.0}, below[] = {-3.0, 4.0};
    CHECK(distance(&rsoc, boundary, false) <= 1e-15);
    CHECK(near(distance(&rsoc, far, false), sqrt(4.75) - 1.5, 1e-14));
    CHECK(near(distance(&rsoc, apex, false), 1.0 / SQRT2, 1e-15));
    CHECK(near(distance(&rsoc, side, false), 1.0, 1e-15));
    CHECK(near(distance(&rsoc, side, true), 1.0, 1e-15));
    CHECK(distance(&pair, quadrant, false) == 0.0);
    CHECK(near(distance(&pair, below, false), 3.0, 1e-15));
    return 0;
}

/* svec of a dense symmetric matrix: lower triangle row by row, off-diagonal
 * entries times sqrt 2. */
static void svec(int32_t n, const double *X, double *v)
{
    for (int32_t i = 0, k = 0; i < n; ++i)
        for (int32_t j = 0; j <= i; ++j, ++k)
            v[k] = X[i * n + j] * (i == j ? 1.0 : SQRT2);
}

static int semidefinite(void)
{
    PreFOSCone psd = cone_of(PREFOS_PSD, 3);
    psd.order = 2;
    const double indefinite[] = {1.0, 2.0 * SQRT2, 1.0}; /* eigenvalues 3, -1 */
    const double definite[] = {2.0, SQRT2, 2.0};         /* eigenvalues 3, 1 */
    CHECK(near(distance(&psd, indefinite, false), 1.0, 1e-14));
    CHECK(near(distance(&psd, indefinite, true), 1.0, 1e-14));
    CHECK(distance(&psd, definite, false) <= 1e-15);
    psd.order = 3;
    psd.dim = 6;
    const double diagonal[] = {-1.0, 0.0, 2.0, 0.0, 0.0, -3.0};
    CHECK(near(distance(&psd, diagonal, false), sqrt(10.0), 1e-15));
    psd.order = 0;
    psd.dim = 0;
    CHECK(distance(&psd, NULL, false) == 0.0);

    enum
    {
        N = 30
    };
    static double X[N * N], v[N * (N + 1) / 2];
    double lambda[N], u[N], expected = 0.0;
    for (int32_t i = 0; i < N; ++i)
    {
        lambda[i] = 0.25 * (double) ((i * 13) % 17) - 1.5;
        u[i] = (double) ((i * 7) % 5) - 2.0;
        if (lambda[i] < 0.0) expected += lambda[i] * lambda[i];
    }
    reflected(N, lambda, u, X);
    svec(N, X, v);
    psd.order = N;
    psd.dim = N * (N + 1) / 2;
    CHECK(near(distance(&psd, v, false), sqrt(expected), 1e-13));
    return 0;
}

/* ---- Exponential and power cones: brackets from sampled rays ------------------ */

/* Boundary generators of a cone and of its dual, by a parameter in [0, 1]. */
typedef void (*PfRayFn)(double s, double alpha, int side, double ray[3]);

/* K_exp: y (rho, 1, e^rho), plus the face {(x, 0, z): x <= 0, z >= 0}. */
static void exp_ray(double s, double alpha, int side, double ray[3])
{
    (void) alpha;
    if (side == 0)
    {
        const double rho = 80.0 * s - 40.0;
        ray[0] = rho;
        ray[1] = 1.0;
        ray[2] = exp(rho);
        return;
    }
    ray[0] = -cos(0.5 * PI * s);
    ray[1] = 0.0;
    ray[2] = sin(0.5 * PI * s);
}

/* K_exp*: (-1, v, e^(-v-1)), plus the face {(0, v, w): v, w >= 0}. */
static void exp_dual_ray(double s, double alpha, int side, double ray[3])
{
    (void) alpha;
    if (side == 0)
    {
        const double v = 80.0 * s - 40.0;
        ray[0] = -1.0;
        ray[1] = v;
        ray[2] = exp(-v - 1.0);
        return;
    }
    ray[0] = 0.0;
    ray[1] = cos(0.5 * PI * s);
    ray[2] = sin(0.5 * PI * s);
}

/* Parameters crowd at both ends, where the power cone boundary is steep. */
static double crowded(double t)
{
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t);
}

/* K_alpha: (s, 1 - s, +-s^alpha (1 - s)^(1 - alpha)). */
static void pow_ray(double t, double alpha, int side, double ray[3])
{
    const double s = crowded(t);
    ray[0] = s;
    ray[1] = 1.0 - s;
    ray[2] = (side ? -1.0 : 1.0) * pow(s, alpha) * pow(1.0 - s, 1.0 - alpha);
}

/* K_alpha* = diag(alpha, 1 - alpha, 1) K_alpha. */
static void pow_dual_ray(double t, double alpha, int side, double ray[3])
{
    pow_ray(t, alpha, side, ray);
    ray[0] *= alpha;
    ray[1] *= 1.0 - alpha;
}

enum
{
    SAMPLES = 40000,
    RAYS = 2 * (SAMPLES + 1)
};

/* Unit rays sampled from a boundary generator. */
static void sample(PfRayFn generator, double alpha, double (*rays)[3])
{
    for (int side = 0; side < 2; ++side)
        for (int k = 0; k <= SAMPLES; ++k)
        {
            double *ray = rays[side * (SAMPLES + 1) + k];
            generator((double) k / SAMPLES, alpha, side, ray);
            const double r =
                sqrt(ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]);
            for (int i = 0; i < 3; ++i) ray[i] /= r;
        }
}

/* Membership from the definitions in PreFOS.h, independent of the library. */
typedef bool (*PfMemberFn)(const double v[3], double alpha);

static bool exp_member(const double v[3], double alpha)
{
    (void) alpha;
    if (v[1] > 0.0) return v[1] * exp(v[0] / v[1]) <= v[2];
    return v[1] == 0.0 && v[0] <= 0.0 && v[2] >= 0.0;
}

static bool exp_dual_member(const double v[3], double alpha)
{
    (void) alpha;
    if (v[0] < 0.0) return -v[0] * exp(v[1] / v[0]) <= exp(1.0) * v[2];
    return v[0] == 0.0 && v[1] >= 0.0 && v[2] >= 0.0;
}

static bool pow_member(const double v[3], double alpha)
{
    return v[0] >= 0.0 && v[1] >= 0.0 &&
           pow(v[0], alpha) * pow(v[1], 1.0 - alpha) >= fabs(v[2]);
}

static bool pow_dual_member(const double v[3], double alpha)
{
    return v[0] >= 0.0 && v[1] >= 0.0 &&
           pow(v[0] / alpha, alpha) * pow(v[1] / (1.0 - alpha), 1.0 - alpha) >=
               fabs(v[2]);
}

/* dist(v, C) = max over unit k in C* of -<v, k>, attained on the boundary of C*
 * unless v lies in the polar cone -C*, where it is ||v||; and dist(v, C) is at most
 * the distance to the nearest sampled boundary ray of C, which is tight unless v
 * lies in C, where it is 0. */
static void bracket(const double v[3], double (*rays)[3], double (*dual)[3],
                    PfMemberFn in_cone, PfMemberFn in_dual, double alpha,
                    double *lower, double *upper)
{
    const double vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    double along = 0.0, against = 0.0, minus[3];
    for (int k = 0; k < RAYS; ++k)
    {
        along =
            fmax(along, v[0] * rays[k][0] + v[1] * rays[k][1] + v[2] * rays[k][2]);
        against = fmax(against,
                       -(v[0] * dual[k][0] + v[1] * dual[k][1] + v[2] * dual[k][2]));
    }
    for (int i = 0; i < 3; ++i) minus[i] = -v[i];
    *upper = in_cone(v, alpha) ? 0.0 : sqrt(fmax(vv - along * along, 0.0));
    *lower = in_dual(minus, alpha) ? sqrt(vv) : against;
}

static int check_brackets(const PreFOSCone *cone, PfRayFn generator,
                          PfRayFn dual_generator, PfMemberFn in_cone,
                          PfMemberFn in_dual)
{
    static double rays[RAYS][3], dual[RAYS][3];
    sample(generator, cone->alpha, rays);
    sample(dual_generator, cone->alpha, dual);
    const double grid[] = {-2.0, -0.5, 0.0, 0.7, 2.0};
    for (int a = 0; a < 125; ++a)
    {
        double v[3], lower, upper;
        v[0] = grid[a % 5];
        v[1] = grid[a / 5 % 5];
        v[2] = grid[a / 25];
        bracket(v, rays, dual, in_cone, in_dual, cone->alpha, &lower, &upper);
        const double primal = distance(cone, v, false);
        CHECK(lower - 1e-12 <= primal && primal <= upper + 1e-12);
        CHECK(upper - lower <= 1e-4);
        bracket(v, dual, rays, in_dual, in_cone, cone->alpha, &lower, &upper);
        const double to_dual = distance(cone, v, true);
        CHECK(lower - 1e-12 <= to_dual && to_dual <= upper + 1e-12);
        CHECK(upper - lower <= 1e-4);
    }
    return 0;
}

/* The projection satisfies the optimality conditions it was derived from. */
static int check_projection(const double v[3], const double p[3], bool in_cone)
{
    double w[3];
    for (int i = 0; i < 3; ++i) w[i] = p[i] - v[i];
    const double vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    CHECK(fabs(p[0] * w[0] + p[1] * w[1] + p[2] * w[2]) <= 1e-12 * (1.0 + vv));
    CHECK(in_cone);
    return 0;
}

static int exponential(void)
{
    const PreFOSCone cone = cone_of(PREFOS_EXP, 3);
    const double members[][3] = {
        {0, 1, 1}, {-1, 0, 0}, {1, 1, 3}, {-5, 1, 0.01}, {0, 0, 0}};
    for (int k = 0; k < 5; ++k) CHECK(distance(&cone, members[k], false) == 0.0);
    const double strangers[][3] = {{1, 1, 2}, {1, 0, 0}, {0, -1, 1}, {-1, 0, -1e-9}};
    for (int k = 0; k < 4; ++k) CHECK(distance(&cone, strangers[k], false) > 0.0);
    const double face[] = {-1, -1, 2}, corner[] = {-1, -1, -2};
    CHECK(near(distance(&cone, face, false), 1.0, 1e-15));
    CHECK(near(distance(&cone, corner, false), sqrt(5.0), 1e-15));

    /* Dual: -u exp(v / u) <= e w for u < 0, or u = 0 and v, w >= 0. */
    const double dual_members[][3] = {{-1, 0, 0.5}, {0, 1, 1}, {-1, 2, 0.05}};
    for (int k = 0; k < 3; ++k) CHECK(distance(&cone, dual_members[k], true) == 0.0);
    const double low[] = {-1, 0, 0.3}, positive[] = {1, 0, 0};
    CHECK(distance(&cone, low, true) > 0.0);
    CHECK(near(distance(&cone, positive, true), 1.0, 1e-15));

    const double points[][3] = {{1, 1, 2}, {3, -1, 0.5}, {-0.5, 2, -1}, {2, 0, 0}};
    for (int k = 0; k < 4; ++k)
    {
        double p[3], grown[3];
        pf_verify_project_exp(points[k], p);
        /* On the boundary up to roundoff: raising z puts it inside. */
        grown[0] = p[0];
        grown[1] = p[1];
        grown[2] = p[2] + 1e-12;
        CHECK(check_projection(points[k], p, pf_verify_in_exp(grown)) == 0);
    }
    return check_brackets(&cone, exp_ray, exp_dual_ray, exp_member, exp_dual_member);
}

static int power(void)
{
    PreFOSCone cone = cone_of(PREFOS_POW, 3);
    cone.alpha = 0.5;
    const double members[][3] = {{1, 4, 2}, {1, 1, 0.5}, {0, 3, 0}, {4, 1, -2}};
    for (int k = 0; k < 4; ++k) CHECK(distance(&cone, members[k], false) == 0.0);
    const double strangers[][3] = {{1, 1, 2}, {-1, 1, 0}, {1, -1e-12, 0}};
    for (int k = 0; k < 3; ++k) CHECK(distance(&cone, strangers[k], false) > 0.0);
    /* (0, 0, 1) projects onto (1/3, 1/3, 1/3); (-1, 1, 0) onto (0, 1, 0). */
    const double axis[] = {0, 0, 1}, side[] = {-1, 1, 0};
    CHECK(near(distance(&cone, axis, false), sqrt(2.0 / 3.0), 1e-14));
    CHECK(near(distance(&cone, side, false), 1.0, 1e-15));

    /* For alpha = 1/2 the dual cone is {2 sqrt(uv) >= |w|}. */
    const double dual_member[] = {0.5, 2, 2}, dual_stranger[] = {0.5, 2, 2.5};
    const double negative[] = {-1, 0, 0};
    CHECK(distance(&cone, dual_member, true) == 0.0);
    CHECK(distance(&cone, dual_stranger, true) > 0.0);
    CHECK(near(distance(&cone, negative, true), 1.0, 1e-15));

    const double alphas[] = {0.5, 0.3, 0.8};
    for (int a = 0; a < 3; ++a)
    {
        cone.alpha = alphas[a];
        const double v[] = {0.4, -2.0, 1.5};
        double p[3], shrunk[3];
        pf_verify_project_pow(v, cone.alpha, p);
        shrunk[0] = p[0];
        shrunk[1] = p[1];
        shrunk[2] = p[2] * (1.0 - 1e-12);
        CHECK(check_projection(v, p, pf_verify_in_pow(shrunk, cone.alpha)) == 0);
        if (check_brackets(&cone, pow_ray, pow_dual_ray, pow_member,
                           pow_dual_member))
            return 1;
    }
    return 0;
}

/* ---- Points far out of balance ------------------------------------------------ */

/* Membership in the exponential and power cones and their duals, from the
 * definitions in PreFOS.h in long double logarithms, which neither overflow nor
 * underflow at any double scale. */
typedef long double Wide;

static bool wide_exp(const double v[3], bool dual)
{
    if (dual)
    {
        if (v[0] == 0.0) return v[1] >= 0.0 && v[2] >= 0.0;
        return v[0] < 0.0 && v[2] > 0.0 &&
               logl(-(Wide) v[0]) + (Wide) v[1] / v[0] <= 1.0L + logl((Wide) v[2]);
    }
    if (v[1] == 0.0) return v[0] <= 0.0 && v[2] >= 0.0;
    return v[1] > 0.0 && v[2] > 0.0 &&
           (Wide) v[0] <= (Wide) v[1] * (logl((Wide) v[2]) - logl((Wide) v[1]));
}

static bool wide_pow(const double v[3], double alpha, bool dual)
{
    const Wide a = dual ? alpha : 1.0L, b = dual ? 1.0L - alpha : 1.0L;
    if (v[0] < 0.0 || v[1] < 0.0) return false;
    if (v[2] == 0.0) return true;
    if (v[0] == 0.0 || v[1] == 0.0) return false;
    return alpha * logl((Wide) v[0] / a) + (1.0L - alpha) * logl((Wide) v[1] / b) >=
           logl(fabsl((Wide) v[2]));
}

/* The distance from v to its clip onto the face of simple signs, an upper bound of
 * the distance to the cone: EXP (min(x, 0), 0, max(z, 0)), EXP* (0, max(v, 0),
 * max(w, 0)), POW and POW* (max(x, 0), max(y, 0), 0). */
static double face_bound(PreFOSConeType type, const double v[3], bool dual)
{
    double gap[3];
    if (type == PREFOS_EXP && !dual)
        gap[0] = fmax(v[0], 0.0), gap[1] = v[1], gap[2] = fmin(v[2], 0.0);
    else if (type == PREFOS_EXP)
        gap[0] = v[0], gap[1] = fmin(v[1], 0.0), gap[2] = fmin(v[2], 0.0);
    else
        gap[0] = fmin(v[0], 0.0), gap[1] = fmin(v[1], 0.0), gap[2] = v[2];
    return pf_verify_norm2(gap, 3);
}

/* Entries from 1e-120 to 1e120 in every combination: a point outside the cone (or
 * its dual) never reads as inside, one inside reads zero, and no distance exceeds
 * the clip onto the face of simple signs. Before the comparison of candidates by
 * their difference and the bounds by single moves, the dual distance of the
 * exponential cone read zero for about one point in ten of these, and that of the
 * power cone for some, wherever the projection fell far below the largest entry. */
static int exp_pow_balance(void)
{
    PreFOSCone exp_cone = cone_of(PREFOS_EXP, 3), pow_cone = cone_of(PREFOS_POW, 3);
    srand(7);
    for (int trial = 0; trial < 200000; ++trial)
    {
        double v[3];
        for (int i = 0; i < 3; ++i)
            v[i] = (2.0 * rand() / RAND_MAX - 1.0) * pow(10.0, rand() % 241 - 120);
        const bool dual = trial % 2 == 1;
        pow_cone.alpha = 0.05 + 0.9 * rand() / RAND_MAX;
        const PreFOSCone *cones[2] = {&exp_cone, &pow_cone};
        for (int k = 0; k < 2; ++k)
        {
            const bool member =
                k == 0 ? wide_exp(v, dual) : wide_pow(v, pow_cone.alpha, dual);
            const double d = distance(cones[k], v, dual);
            if (member) CHECK(d <= 1e-15 * pf_verify_norm2(v, 3));
            if (!member) CHECK(d > 0.0);
            CHECK(d <= face_bound(cones[k]->type, v, dual) * (1.0 + 1e-15));
        }
    }
    /* Raising w by 1.0862e-9 enters K_exp*, nearly orthogonally to its boundary
     * there; the projection at the scale of 1620 found the origin. */
    const double steep[] = {-67.9, 1620.0, 5.57e-110};
    CHECK(near(distance(&exp_cone, steep, true), 1.0862009707368591e-09, 1e-6));
    /* u > 0 must go: the distance is u, 1e-47 of the largest entry. */
    const double skewed[] = {4.9561859271285067e+32, -9.2915818650701924e-35,
                             6.6647708400454248e+79};
    CHECK(near(distance(&exp_cone, skewed, true), 4.9561859271285067e+32, 1e-12));
    return 0;
}

/* RSOC through the rotation rounds u - v by eps max(u, v): (1e8, 1e-8, 1.5) lies
 * 1.25e-9 outside, (1e8, 1e-8, 1.4) inside (2uv = 2), both hidden by that
 * rounding. */
static int rsoc_balance(void)
{
    const PreFOSCone rsoc = cone_of(PREFOS_RSOC, 3);
    const double outside[] = {1e8, 1e-8, 1.5}, inside[] = {1e8, 1e-8, 1.4};
    const double swapped[] = {1e-8, 1e8, 1.5}, deep[] = {1e-200, 1e200, 1.5};
    /* (r - t) / sqrt 2 = (||x||^2 - 2uv) / ((r + t) sqrt 2) */
    const double t = (1e8 + 1e-8) / SQRT2, s = (1e8 - 1e-8) / SQRT2;
    const double expected = 0.25 / ((sqrt(s * s + 2.25) + t) * SQRT2);
    CHECK(near(distance(&rsoc, outside, false), expected, 1e-14));
    CHECK(near(distance(&rsoc, outside, true), expected, 1e-14));
    CHECK(distance(&rsoc, inside, false) == 0.0);
    CHECK(near(distance(&rsoc, swapped, false), expected, 1e-14));
    CHECK(near(distance(&rsoc, deep, false), 0.25 / (2e200 / SQRT2 * SQRT2), 1e-14));
    /* the polar cone projects onto the origin; mixed signs keep their distance */
    const double polar[] = {-1e8, -1e-8, 1.4}, mixed[] = {1e8, -1e-8, 0.0};
    CHECK(near(distance(&rsoc, polar, false), pf_verify_norm2(polar, 3), 1e-15));
    CHECK(near(distance(&rsoc, mixed, false), 1e-8, 1e-14));
    return 0;
}

static int nonfinite_and_validity(void)
{
    const PreFOSCone soc = cone_of(PREFOS_SOC, 2);
    const double nan[] = {1.0, NAN}, inf[] = {INFINITY, 0.0};
    CHECK(isnan(distance(&soc, nan, false)) && isnan(distance(&soc, inf, true)));
    PreFOSCone cone = cone_of(PREFOS_POW, 3);
    CHECK(!pf_verify_cone_valid(&cone)); /* alpha = 0 */
    cone.alpha = 0.25;
    CHECK(pf_verify_cone_valid(&cone));
    cone = cone_of(PREFOS_PSD, 6);
    cone.order = 3;
    CHECK(pf_verify_cone_valid(&cone) && pf_verify_cone_work(&cone) == 12);
    cone.dim = 5;
    CHECK(!pf_verify_cone_valid(&cone));
    cone = cone_of(PREFOS_RSOC, 1);
    CHECK(!pf_verify_cone_valid(&cone));
    cone = cone_of(PREFOS_EXP, 4);
    CHECK(!pf_verify_cone_valid(&cone));
    cone = cone_of((PreFOSConeType) 17, 3);
    CHECK(!pf_verify_cone_valid(&cone));
    const double big[] = {1e300, -1e300, 1e300};
    CHECK(near(pf_verify_norm2(big, 3), sqrt(3.0) * 1e300, 1e-15));
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(eigenvalues, failures);
    RUN(orthant_and_second_order, failures);
    RUN(semidefinite, failures);
    RUN(exponential, failures);
    RUN(power, failures);
    RUN(exp_pow_balance, failures);
    RUN(rsoc_balance, failures);
    RUN(nonfinite_and_validity, failures);
    return failures != 0;
}
