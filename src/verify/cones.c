/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cones.h"
#include "eigen.h"

#include <math.h>

#define PF_VERIFY_SQRT1_2 0.70710678118654752440

/* Bisections stop at adjacent doubles; this many halvings reach them from any
 * bracket the projections use. */
#define PF_VERIFY_BISECTIONS 4096

/* Exponential-cone boundary rays with |rho| beyond this lie within 1e-100 of an edge
 * of the cone, where the projection onto the face {x <= 0, y = 0, z >= 0} or the
 * origin is exact to that order; the bisection therefore stays inside. */
#define PF_VERIFY_EXP_RANGE 1e100

double pf_verify_norm2(const double *v, int64_t n)
{
    double scale = 0.0;
    for (int64_t i = 0; i < n; ++i)
        if (fabs(v[i]) > scale || isnan(v[i])) scale = fabs(v[i]);
    if (!(scale > 0.0) || !isfinite(scale)) return scale;
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i)
    {
        const double t = v[i] / scale;
        sum += t * t;
    }
    return scale * sqrt(sum);
}

static double distance3(const double a[3], const double b[3])
{
    double d[3];
    for (int i = 0; i < 3; ++i) d[i] = a[i] - b[i];
    return pf_verify_norm2(d, 3);
}

/* Replaces best by candidate when the candidate is closer to v. */
static void keep_closer(const double v[3], const double candidate[3], double best[3],
                        double *distance)
{
    const double d = distance3(v, candidate);
    if (d < *distance)
    {
        *distance = d;
        for (int i = 0; i < 3; ++i) best[i] = candidate[i];
    }
}

/* ---- Self-dual cones: nonnegative, second-order, PSD
 * -------------------------------- */

static double nonnegative_distance(const double *v, int64_t n)
{
    double scale = 0.0;
    for (int64_t i = 0; i < n; ++i)
        if (-v[i] > scale) scale = -v[i];
    if (scale == 0.0) return 0.0;
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i)
        if (v[i] < 0.0)
        {
            const double t = v[i] / scale;
            sum += t * t;
        }
    return scale * sqrt(sum);
}

/* Distance from (t, x) with ||x|| = r to {||x|| <= t}: zero inside, ||(t, x)|| in
 * the polar cone (the projection is the origin), and otherwise the distance to the
 * projection ((t + r) / 2) (1, x / r), which is (r - t) / sqrt 2. */
static double soc_distance(double t, double r)
{
    if (r <= t) return 0.0;
    if (r <= -t) return hypot(t, r);
    return (r - t) * PF_VERIFY_SQRT1_2;
}

/* The rotation (u, v) -> ((u + v) / sqrt 2, (u - v) / sqrt 2) is orthogonal and maps
 * {||x||^2 <= 2uv, u, v >= 0} onto the second-order cone, since t^2 - s^2 = 2uv; it
 * therefore preserves distances. */
static double rsoc_distance(const double *v, int32_t dim)
{
    const double t = v[0] * PF_VERIFY_SQRT1_2 + v[1] * PF_VERIFY_SQRT1_2;
    const double s = v[0] * PF_VERIFY_SQRT1_2 - v[1] * PF_VERIFY_SQRT1_2;
    return soc_distance(t, hypot(s, pf_verify_norm2(v + 2, dim - 2)));
}

/* svec is an isometry onto the symmetric matrices with the Frobenius norm, and the
 * Frobenius projection onto the PSD cone clips the negative eigenvalues; the
 * distance is therefore the norm of the negative eigenvalues. */
static double psd_distance(const double *v, int32_t order, double *work)
{
    const int64_t dim = (int64_t) order * (order + 1) / 2;
    double scale = 0.0;
    for (int64_t k = 0; k < dim; ++k) scale = fmax(scale, fabs(v[k]));
    if (scale == 0.0) return 0.0;
    double *a = work, *w = work + (int64_t) order * order;
    int64_t k = 0;
    /* Lower triangle row by row; scaling by the largest entry keeps the rotations
     * clear of overflow and underflow. */
    for (int32_t i = 0; i < order; ++i)
        for (int32_t j = 0; j <= i; ++j, ++k)
        {
            const double x = v[k] / scale * (i == j ? 1.0 : PF_VERIFY_SQRT1_2);
            a[(int64_t) i * order + j] = a[(int64_t) j * order + i] = x;
        }
    pf_verify_eigenvalues(order, a, w);
    double sum = 0.0;
    for (int32_t i = 0; i < order; ++i)
        if (w[i] < 0.0) sum += w[i] * w[i];
    return scale * sqrt(sum);
}

/* ---- Exponential cone
 * --------------------------------------------------------------- */

bool pf_verify_in_exp(const double v[3])
{
    const double x = v[0], y = v[1], z = v[2];
    if (y > 0.0)
    {
        if (!(z > 0.0)) return false;
        /* y exp(x / y) <= z is x <= y log(z / y), which cannot overflow. */
        double ratio = log(z / y);
        if (!isfinite(ratio)) ratio = log(z) - log(y);
        return x <= y * ratio;
    }
    return y == 0.0 && x <= 0.0 && z >= 0.0;
}

bool pf_verify_in_exp_dual(const double v[3])
{
    /* For u < 0, -u exp(v / u) <= e w reads (-u) exp((u - v) / (-u)) <= w, so
     * (u, v, w) is in the dual cone exactly when (u - v, -u, w) is in the cone; the
     * closure {u = 0, v >= 0, w >= 0} maps onto the face {y = 0, x <= 0, z >= 0}. */
    double t[3];
    t[0] = v[0] - v[1];
    t[1] = -v[0];
    t[2] = v[2];
    return pf_verify_in_exp(t);
}

/* h(rho) exp(-|rho|) for v = (r0, s0, t0), where h is the projection equation of
 * Friberg (2023): v = y (rho, 1, e^rho) + mu (e^rho, (1 - rho) e^rho, -1), a point
 * of the curved boundary plus an outward normal there, exactly when h vanishes;
 * then y = a / q and mu = b exp(-rho) / q. The scaling keeps every term finite for
 * |rho| <= PF_VERIFY_EXP_RANGE and |v| <= 1. */
static double exp_equation(const double v[3], double rho)
{
    const double a = (rho - 1.0) * v[0] + v[1];
    const double b = v[0] - rho * v[1];
    const double q = rho * rho - rho + 1.0;
    if (rho >= 0.0)
    {
        const double e = exp(-rho);
        return a - b * e * e - q * e * v[2];
    }
    const double e = exp(rho);
    return a * e * e - b - q * e * v[2];
}

/* The boundary point y (rho, 1, e^rho), y = a / q, of the decomposition at rho. */
static bool exp_boundary_point(const double v[3], double rho, double p[3])
{
    const double y = ((rho - 1.0) * v[0] + v[1]) / (rho * rho - rho + 1.0);
    if (!(y > 0.0)) return false;
    const double e = exp(rho);
    p[0] = rho * y;
    p[1] = y;
    p[2] = isfinite(e) ? y * e : exp(log(y) + rho);
    return isfinite(p[0]) && isfinite(p[2]);
}

/* Projection of v (|v| <= 1) outside the cone and its polar with r0 > 0 or s0 > 0.
 * Every boundary point with y = 0 then fails the optimality conditions, so the
 * projection is y (rho, 1, e^rho) with y > 0, mu >= 0, which confines rho to
 * (1 - s0 / r0, inf) when r0 > 0 and to (-inf, r0 / s0] when s0 > 0. A root there
 * gives a point of the cone and a normal summing to v, so it is the projection and
 * unique; the equation is negative below it and positive above. Candidates that
 * always lie in the cone guard the extremes where the root leaves the range. */
static void exp_project_boundary(const double v[3], double p[3])
{
    const double range = PF_VERIFY_EXP_RANGE;
    double lo = v[0] > 0.0 ? 1.0 - v[1] / v[0] : -range;
    double hi = v[1] > 0.0 ? v[0] / v[1] : range;
    if (!(v[1] > 0.0)) /* the equation grows without bound as rho does */
        for (double step = 1.0;; step *= 2.0)
        {
            hi = lo + step;
            if (!(hi < range) || exp_equation(v, hi) > 0.0) break;
        }
    if (!(v[0] > 0.0)) /* and falls without bound as rho does */
        for (double step = 1.0;; step *= 2.0)
        {
            lo = hi - step;
            if (!(lo > -range) || exp_equation(v, lo) < 0.0) break;
        }
    lo = fmax(lo, -range);
    hi = fmin(hi, range);
    for (int k = 0; k < PF_VERIFY_BISECTIONS && lo < hi; ++k)
    {
        const double mid = lo + 0.5 * (hi - lo);
        if (mid <= lo || mid >= hi) break;
        if (exp_equation(v, mid) < 0.0)
            lo = mid;
        else
            hi = mid;
    }
    double distance = pf_verify_norm2(v, 3), candidate[3];
    p[0] = p[1] = p[2] = 0.0;
    candidate[0] = fmin(v[0], 0.0);
    candidate[1] = 0.0;
    candidate[2] = fmax(v[2], 0.0);
    keep_closer(v, candidate, p, &distance);
    if (lo <= hi)
    {
        if (exp_boundary_point(v, lo, candidate))
            keep_closer(v, candidate, p, &distance);
        if (exp_boundary_point(v, hi, candidate))
            keep_closer(v, candidate, p, &distance);
    }
}

void pf_verify_project_exp(const double v[3], double p[3])
{
    /* The projection is positively homogeneous: work at unit max norm. */
    const double scale = fmax(fabs(v[0]), fmax(fabs(v[1]), fabs(v[2])));
    double u[3], minus[3], q[3];
    for (int i = 0; i < 3; ++i)
    {
        u[i] = scale > 0.0 ? v[i] / scale : 0.0;
        minus[i] = -u[i];
    }
    if (pf_verify_in_exp(u))
        for (int i = 0; i < 3; ++i) q[i] = u[i];
    else if (pf_verify_in_exp_dual(minus)) /* u is in the polar cone */
        q[0] = q[1] = q[2] = 0.0;
    else if (u[0] <= 0.0 && u[1] <= 0.0)
    {
        /* Onto the face {x <= 0, y = 0, z >= 0}: u - q = (0, s0, min(t0, 0)) is
         * orthogonal to q and its negative lies in the dual cone. */
        q[0] = u[0];
        q[1] = 0.0;
        q[2] = fmax(u[2], 0.0);
    }
    else
        exp_project_boundary(u, q);
    for (int i = 0; i < 3; ++i) p[i] = scale * q[i];
}

/* ---- Power cone
 * --------------------------------------------------------------------- */

bool pf_verify_in_pow(const double v[3], double alpha)
{
    return v[0] >= 0.0 && v[1] >= 0.0 &&
           pow(v[0], alpha) * pow(v[1], 1.0 - alpha) >= fabs(v[2]);
}

bool pf_verify_in_pow_dual(const double v[3], double alpha)
{
    double t[3];
    t[0] = v[0] / alpha;
    t[1] = v[1] / (1.0 - alpha);
    t[2] = v[2];
    return pf_verify_in_pow(t, alpha);
}

/* The positive root of t^2 - b t - c = 0 for c >= 0, without cancellation. */
static double positive_root(double b, double c)
{
    const double d = sqrt(b * b + 4.0 * c);
    return b >= 0.0 ? 0.5 * (b + d) : 2.0 * c / (d - b);
}

/* Hien (2015): at a projection (x, y, +-r) onto the boundary x^a y^(1 - a) = r, the
 * stationarity conditions with multiplier |z0| - r make x and y the positive roots
 * of x^2 - x0 x - a r (|z0| - r) = 0 and y^2 - y0 y - (1 - a) r (|z0| - r) = 0. */
static void pow_boundary_point(const double v[3], double alpha, double r,
                               double p[3])
{
    const double c = r * (fabs(v[2]) - r);
    p[0] = positive_root(v[0], alpha * c);
    p[1] = positive_root(v[1], (1.0 - alpha) * c);
    p[2] = r;
}

static double pow_equation(const double v[3], double alpha, double r)
{
    double p[3];
    pow_boundary_point(v, alpha, r, p);
    return pow(p[0], alpha) * pow(p[1], 1.0 - alpha) - r;
}

/* Projection of v (|v| <= 1) outside the cone and its polar with z0 != 0. On
 * [0, |z0|] the equation is concave (x and y are concave in r and the weighted
 * geometric mean is concave and increasing), negative at |z0| and, for such v,
 * positive just above 0; its root is therefore unique and bisection finds it. */
static void pow_project_boundary(const double v[3], double alpha, double p[3])
{
    double lo = 0.0, hi = fabs(v[2]);
    for (int k = 0; k < PF_VERIFY_BISECTIONS; ++k)
    {
        const double mid = lo + 0.5 * (hi - lo);
        if (mid <= lo || mid >= hi) break;
        if (pow_equation(v, alpha, mid) > 0.0)
            lo = mid;
        else
            hi = mid;
    }
    double distance = pf_verify_norm2(v, 3), candidate[3];
    p[0] = p[1] = p[2] = 0.0;
    candidate[0] = fmax(v[0], 0.0);
    candidate[1] = fmax(v[1], 0.0);
    candidate[2] = 0.0;
    keep_closer(v, candidate, p, &distance);
    for (int end = 0; end < 2; ++end)
    {
        pow_boundary_point(v, alpha, end == 0 ? lo : hi, candidate);
        /* Clip |z| to the mean so that the candidate lies in the cone. */
        const double mean =
            pow(candidate[0], alpha) * pow(candidate[1], 1.0 - alpha);
        candidate[2] = copysign(fmin(candidate[2], mean), v[2]);
        keep_closer(v, candidate, p, &distance);
    }
}

void pf_verify_project_pow(const double v[3], double alpha, double p[3])
{
    const double scale = fmax(fabs(v[0]), fmax(fabs(v[1]), fabs(v[2])));
    double u[3], minus[3], q[3];
    for (int i = 0; i < 3; ++i)
    {
        u[i] = scale > 0.0 ? v[i] / scale : 0.0;
        minus[i] = -u[i];
    }
    if (pf_verify_in_pow(u, alpha))
        for (int i = 0; i < 3; ++i) q[i] = u[i];
    else if (pf_verify_in_pow_dual(minus, alpha)) /* u is in the polar cone */
        q[0] = q[1] = q[2] = 0.0;
    else if (u[2] == 0.0)
    {
        /* The cone meets z = 0 in the nonnegative quadrant. */
        q[0] = fmax(u[0], 0.0);
        q[1] = fmax(u[1], 0.0);
        q[2] = 0.0;
    }
    else
        pow_project_boundary(u, alpha, q);
    for (int i = 0; i < 3; ++i) p[i] = scale * q[i];
}

/* ---- Dispatch
 * ----------------------------------------------------------------------- */

bool pf_verify_cone_valid(const PreFOSCone *cone)
{
    switch (cone->type)
    {
        case PREFOS_NONNEGATIVE:
            return cone->dim >= 0;
        case PREFOS_SOC:
            return cone->dim >= 1;
        case PREFOS_RSOC:
            return cone->dim >= 2;
        case PREFOS_PSD:
            return cone->order >= 0 &&
                   (int64_t) cone->order * (cone->order + 1) / 2 == cone->dim;
        case PREFOS_EXP:
            return cone->dim == 3;
        case PREFOS_POW:
            return cone->dim == 3 && cone->alpha > 0.0 && cone->alpha < 1.0;
    }
    return false;
}

int64_t pf_verify_cone_work(const PreFOSCone *cone)
{
    if (cone->type != PREFOS_PSD) return 0;
    return (int64_t) cone->order * cone->order + cone->order;
}

double pf_verify_cone_distance(const PreFOSCone *cone, const double *v, bool dual,
                               double *work)
{
    for (int32_t i = 0; i < cone->dim; ++i)
        if (!isfinite(v[i])) return NAN;
    double p[3], minus[3];
    switch (cone->type)
    {
        /* The nonnegative, second-order and PSD cones are self-dual. */
        case PREFOS_NONNEGATIVE:
            return nonnegative_distance(v, cone->dim);
        case PREFOS_SOC:
            return soc_distance(v[0], pf_verify_norm2(v + 1, cone->dim - 1));
        case PREFOS_RSOC:
            return rsoc_distance(v, cone->dim);
        case PREFOS_PSD:
            return psd_distance(v, cone->order, work);
        case PREFOS_EXP:
            if (dual ? pf_verify_in_exp_dual(v) : pf_verify_in_exp(v)) return 0.0;
            if (!dual)
            {
                pf_verify_project_exp(v, p);
                return distance3(v, p);
            }
            for (int i = 0; i < 3; ++i) minus[i] = -v[i];
            pf_verify_project_exp(minus, p);
            return pf_verify_norm2(p, 3);
        case PREFOS_POW:
            if (dual ? pf_verify_in_pow_dual(v, cone->alpha)
                     : pf_verify_in_pow(v, cone->alpha))
                return 0.0;
            if (!dual)
            {
                pf_verify_project_pow(v, cone->alpha, p);
                return distance3(v, p);
            }
            for (int i = 0; i < 3; ++i) minus[i] = -v[i];
            pf_verify_project_pow(minus, cone->alpha, p);
            return pf_verify_norm2(p, 3);
    }
    return NAN;
}
