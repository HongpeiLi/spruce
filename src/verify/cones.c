/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cones.h"
#include "eigen.h"
#include "options/options.h"

#include <float.h>
#include <math.h>
#include <stddef.h>

#define SP_VERIFY_SQRT1_2 0.70710678118654752440

/* The limits of the projections are fixed values of options.def (sp_fixed).
 * Bisections stop at adjacent doubles; evaluate_bisections halvings reach them
 * from any bracket the projections use. Exponential-cone boundary rays with |rho|
 * beyond evaluate_exp_range (1e100) lie within 1e-100 of an edge of the cone, where
 * the projection onto the face {x <= 0, y = 0, z >= 0} or the origin is exact to
 * that order; the bisection therefore stays inside. */

double sp_verify_norm2(const double *v, int64_t n)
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
    return sp_verify_norm2(d, 3);
}

/* Whether a is closer to v than b: ||v - a||^2 - ||v - b||^2 = (a - b)'(a + b - 2v)
 * is negative. The difference is divided by the largest |a_i - b_i| instead of
 * comparing the two distances: when a and b are far smaller than v, as the
 * projections behind the dual distances of points far out of balance are, both
 * distances round to ||v|| and the squares of a and b to zero, and the comparison
 * would keep the origin for a point outside the cone. */
static bool closer(const double v[3], const double a[3], const double b[3])
{
    double scale = 0.0;
    for (int i = 0; i < 3; ++i) scale = fmax(scale, fabs(a[i] - b[i]));
    if (!(scale > 0.0)) return false;
    double sum = 0.0;
    for (int i = 0; i < 3; ++i)
        sum += (a[i] - b[i]) / scale * (a[i] + b[i] - 2.0 * v[i]);
    return sum < 0.0;
}

/* Replaces best by candidate when the candidate is closer to v. */
static void keep_closer(const double v[3], const double candidate[3], double best[3])
{
    if (!closer(v, candidate, best)) return;
    for (int i = 0; i < 3; ++i) best[i] = candidate[i];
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
    return (r - t) * SP_VERIFY_SQRT1_2;
}

/* The rotation (u, v) -> (t, s) = ((u + v) / sqrt 2, (u - v) / sqrt 2) is orthogonal
 * and maps {||x||^2 <= 2uv, u, v >= 0} onto the second-order cone, since t^2 - s^2 =
 * 2uv; it therefore preserves distances, and the distance of a point outside the
 * cone and its polar is (r - t) / sqrt 2 with r = ||(s, x)||. Computed so, r - t
 * cancels to the rounding of u, about eps max(u, v), which hides the distance when u
 * >> v: (1e8, 1e-8, 1.5) lies 1.25e-9 outside, below that rounding. With t >= 0 the
 * difference is taken instead as (r^2 - t^2) / (r + t) = (||x||^2 - 2uv) / (r + t),
 * whose numerator rounds by eps (||x||^2 + 2|uv|) only; membership and the polar
 * compare ||x||^2 with 2uv the same way. The entries are first scaled by a power of
 * two (exact), so that the products neither overflow nor underflow. */
static double rsoc_distance(const double *v, int32_t dim)
{
    double largest = 0.0;
    for (int32_t i = 0; i < dim; ++i) largest = fmax(largest, fabs(v[i]));
    if (!(largest > 0.0)) return 0.0;
    int exponent;
    frexp(largest, &exponent);
    const double u = ldexp(v[0], -exponent), w = ldexp(v[1], -exponent);
    double xx = 0.0;
    for (int32_t i = 2; i < dim; ++i)
    {
        const double x = ldexp(v[i], -exponent);
        xx += x * x;
    }
    const double uv = 2.0 * u * w;
    double distance;
    if (u >= 0.0 && w >= 0.0 && xx <= uv)
        distance = 0.0;
    else if (u <= 0.0 && w <= 0.0 && xx <= uv) /* the polar cone: the origin */
        distance = sp_verify_norm2(v, dim);
    else
    {
        const double t = (u + w) * SP_VERIFY_SQRT1_2;
        const double s = (u - w) * SP_VERIFY_SQRT1_2;
        const double r = sqrt(s * s + xx);
        distance = t >= 0.0 ? (xx - uv) / (r + t) * SP_VERIFY_SQRT1_2
                            : (r - t) * SP_VERIFY_SQRT1_2;
        distance = ldexp(distance, exponent);
    }
    return distance;
}

/* svec is an isometry onto the symmetric matrices with the Frobenius norm, and the
 * Frobenius projection onto the PSD cone clips the negative eigenvalues; the
 * distance is therefore the norm of the negative eigenvalues. With `zero`, the
 * matrix indices whose diagonal slot it marks are left out: the distance is that of
 * the principal submatrix on the others. */
static double psd_distance(const double *v, int32_t order, const unsigned char *zero,
                           double *work)
{
    double scale = 0.0;
    int32_t kept = 0;
    for (int32_t i = 0, k = 0; i < order; ++i)
    {
        const bool keep_i = !zero || !zero[k + i];
        kept += keep_i;
        for (int32_t j = 0; j <= i; ++j, ++k)
            if (keep_i && (!zero || !zero[(int64_t) j * (j + 1) / 2 + j]))
                scale = fmax(scale, fabs(v[k]));
    }
    if (scale == 0.0) return 0.0;
    double *a = work, *w = work + (int64_t) kept * kept;
    /* Lower triangle row by row; scaling by the largest entry keeps the rotations
     * clear of overflow and underflow. */
    for (int32_t i = 0, k = 0, row = 0; i < order; ++i)
    {
        const bool keep_i = !zero || !zero[k + i];
        for (int32_t j = 0, col = 0; j <= i; ++j, ++k)
        {
            if (!keep_i || (zero && zero[(int64_t) j * (j + 1) / 2 + j])) continue;
            const double x = v[k] / scale * (i == j ? 1.0 : SP_VERIFY_SQRT1_2);
            a[(int64_t) row * kept + col] = a[(int64_t) col * kept + row] = x;
            ++col;
        }
        row += keep_i;
    }
    sp_verify_eigenvalues(kept, a, w);
    double sum = 0.0;
    for (int32_t i = 0; i < kept; ++i)
        if (w[i] < 0.0) sum += w[i] * w[i];
    return scale * sqrt(sum);
}

/* ---- Exponential cone
 * --------------------------------------------------------------- */

bool sp_verify_in_exp(const double v[3])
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

bool sp_verify_in_exp_dual(const double v[3])
{
    /* For u < 0, -u exp(v / u) <= e w reads (-u) exp((u - v) / (-u)) <= w, so
     * (u, v, w) is in the dual cone exactly when (u - v, -u, w) is in the cone; the
     * closure {u = 0, v >= 0, w >= 0} maps onto the face {y = 0, x <= 0, z >= 0}. */
    double t[3];
    t[0] = v[0] - v[1];
    t[1] = -v[0];
    t[2] = v[2];
    return sp_verify_in_exp(t);
}

/* h(rho) exp(-|rho|) for v = (r0, s0, t0), where h is the projection equation of
 * Friberg (2023): v = y (rho, 1, e^rho) + mu (e^rho, (1 - rho) e^rho, -1), a point
 * of the curved boundary plus an outward normal there, exactly when h vanishes;
 * then y = a / q and mu = b exp(-rho) / q. The scaling keeps every term finite for
 * |rho| <= evaluate_exp_range and |v| <= 1. */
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
    const double range = sp_fixed.evaluate_exp_range;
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
    for (int k = 0; k < sp_fixed.evaluate_bisections && lo < hi; ++k)
    {
        const double mid = lo + 0.5 * (hi - lo);
        if (mid <= lo || mid >= hi) break;
        if (exp_equation(v, mid) < 0.0)
            lo = mid;
        else
            hi = mid;
    }
    double candidate[3];
    p[0] = p[1] = p[2] = 0.0;
    candidate[0] = fmin(v[0], 0.0);
    candidate[1] = 0.0;
    candidate[2] = fmax(v[2], 0.0);
    keep_closer(v, candidate, p);
    if (lo <= hi)
    {
        if (exp_boundary_point(v, lo, candidate)) keep_closer(v, candidate, p);
        if (exp_boundary_point(v, hi, candidate)) keep_closer(v, candidate, p);
    }
}

void sp_verify_project_exp(const double v[3], double p[3])
{
    /* The projection is positively homogeneous: work at unit max norm. */
    const double scale = fmax(fabs(v[0]), fmax(fabs(v[1]), fabs(v[2])));
    double u[3], minus[3], q[3];
    for (int i = 0; i < 3; ++i)
    {
        u[i] = scale > 0.0 ? v[i] / scale : 0.0;
        minus[i] = -u[i];
    }
    if (sp_verify_in_exp(u))
        for (int i = 0; i < 3; ++i) q[i] = u[i];
    else if (sp_verify_in_exp_dual(minus)) /* u is in the polar cone */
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

bool sp_verify_in_pow(const double v[3], double alpha)
{
    return v[0] >= 0.0 && v[1] >= 0.0 &&
           pow(v[0], alpha) * pow(v[1], 1.0 - alpha) >= fabs(v[2]);
}

bool sp_verify_in_pow_dual(const double v[3], double alpha)
{
    double t[3];
    t[0] = v[0] / alpha;
    t[1] = v[1] / (1.0 - alpha);
    t[2] = v[2];
    return sp_verify_in_pow(t, alpha);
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
    for (int k = 0; k < sp_fixed.evaluate_bisections; ++k)
    {
        const double mid = lo + 0.5 * (hi - lo);
        if (mid <= lo || mid >= hi) break;
        if (pow_equation(v, alpha, mid) > 0.0)
            lo = mid;
        else
            hi = mid;
    }
    double candidate[3];
    p[0] = p[1] = p[2] = 0.0;
    candidate[0] = fmax(v[0], 0.0);
    candidate[1] = fmax(v[1], 0.0);
    candidate[2] = 0.0;
    keep_closer(v, candidate, p);
    for (int end = 0; end < 2; ++end)
    {
        pow_boundary_point(v, alpha, end == 0 ? lo : hi, candidate);
        /* Clip |z| to the mean so that the candidate lies in the cone. */
        const double mean =
            pow(candidate[0], alpha) * pow(candidate[1], 1.0 - alpha);
        candidate[2] = copysign(fmin(candidate[2], mean), v[2]);
        keep_closer(v, candidate, p);
    }
}

void sp_verify_project_pow(const double v[3], double alpha, double p[3])
{
    const double scale = fmax(fabs(v[0]), fmax(fabs(v[1]), fabs(v[2])));
    double u[3], minus[3], q[3];
    for (int i = 0; i < 3; ++i)
    {
        u[i] = scale > 0.0 ? v[i] / scale : 0.0;
        minus[i] = -u[i];
    }
    if (sp_verify_in_pow(u, alpha))
        for (int i = 0; i < 3; ++i) q[i] = u[i];
    else if (sp_verify_in_pow_dual(minus, alpha)) /* u is in the polar cone */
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

/* ---- Upper bounds from simple points ----------------------------------------- */

/* The projections above work at the scale of the largest entry, so that a distance
 * far below it (1e-13 of it or less where the boundary is steep, much less where the
 * entries are far out of balance) can round to a projection onto the origin, and a
 * point outside the cone would read as inside. Points of the cone that move one
 * entry, or clip to the face of simple signs, are found in log space instead, at
 * every scale; their nearest distance bounds the true one from above and is positive
 * for every point the membership tests put outside. The dispatch takes the smaller
 * of it and the projection's. */

/* Keeps in *best the smaller of it and the distance to a point of the cone that
 * moves one entry from `from` to `to`, where `to` came through a logarithm of
 * magnitude `log_size`. When `to` does not lie beyond `from`, the point already lies
 * in the cone as far as this arithmetic tells, and the distance is at most its
 * rounding. */
static void keep_move(double from, double to, double log_size, double *best)
{
    const double rounding =
        8.0 * DBL_EPSILON * (fabs(from) + fabs(to)) * (1.0 + fabs(log_size));
    const double gap = fabs(to - from);
    if (isfinite(gap)) *best = fmin(*best, fmax(gap, rounding));
}

/* K_exp, for (x, y, z) outside it: (min(x, 0), 0, max(z, 0)); for y > 0 the point
 * with z raised to y exp(x / y), and for y, z > 0 the one with x lowered to y log(z
 * / y). */
static double exp_upper(const double v[3])
{
    const double x = v[0], y = v[1], z = v[2];
    double face[3] = {fmax(x, 0.0), y, fmin(z, 0.0)};
    double best = sp_verify_norm2(face, 3);
    if (y > 0.0)
    {
        const double log_z = log(y) + x / y;
        keep_move(z, fmax(z, exp(log_z)), log_z, &best);
    }
    if (y > 0.0 && z > 0.0)
    {
        const double log_ratio = log(z) - log(y);
        keep_move(x, fmin(x, y * log_ratio), log_ratio, &best);
    }
    return best;
}

/* K_exp* = {u < 0, -u exp(v / u - 1) <= w}, closed by {u = 0, v, w >= 0}, for (u, v,
 * w) outside it: (0, max(v, 0), max(w, 0)); for u < 0 the point with w raised to -u
 * exp(v / u - 1), and for u < 0 < w the one with v raised to u (1 + log(w / -u)). */
static double exp_dual_upper(const double v[3])
{
    const double u = v[0], s = v[1], w = v[2];
    double face[3] = {u, fmin(s, 0.0), fmin(w, 0.0)};
    double best = sp_verify_norm2(face, 3);
    if (u < 0.0)
    {
        const double log_w = log(-u) + s / u - 1.0;
        keep_move(w, fmax(w, exp(log_w)), log_w, &best);
    }
    if (u < 0.0 && w > 0.0)
    {
        const double log_ratio = log(w) - log(-u);
        keep_move(s, fmax(s, u * (1.0 + log_ratio)), log_ratio, &best);
    }
    return best;
}

/* {(x, y, z): (x / a)^alpha (y / b)^(1 - alpha) >= |z|, x, y >= 0}: the power cone
 * for a = b = 1, its dual for a = alpha, b = 1 - alpha. For a point outside it:
 * (max(x, 0), max(y, 0), 0); for x, y > 0 the point with |z| shrunk to the mean; for
 * y > 0, z != 0 the one with x raised to what |z| needs, and for x > 0 so with y. */
static double pow_upper(const double v[3], double alpha, double a, double b)
{
    const double x = v[0], y = v[1], z = fabs(v[2]);
    double face[3] = {fmin(x, 0.0), fmin(y, 0.0), z};
    double best = sp_verify_norm2(face, 3);
    if (x > 0.0 && y > 0.0)
    {
        const double log_mean = alpha * log(x / a) + (1.0 - alpha) * log(y / b);
        keep_move(z, fmin(z, exp(log_mean)), log_mean, &best);
    }
    if (y > 0.0 && z > 0.0)
    {
        const double log_x = (log(z) - (1.0 - alpha) * log(y / b)) / alpha;
        keep_move(x, fmax(x, a * exp(log_x)), log_x, &best);
    }
    if (x > 0.0 && z > 0.0)
    {
        const double log_y = (log(z) - alpha * log(x / a)) / (1.0 - alpha);
        keep_move(y, fmax(y, b * exp(log_y)), log_y, &best);
    }
    return best;
}

/* The smaller of a projection's distance and an upper bound: a positive distance,
 * since the bound is, for a point outside the cone. */
static double bounded(double projected, double upper)
{
    return projected > 0.0 ? fmin(projected, upper) : upper;
}

/* ---- Dispatch
 * ----------------------------------------------------------------------- */

bool sp_verify_cone_valid(const SpruceCone *cone)
{
    switch (cone->type)
    {
        case SPRUCE_NONNEGATIVE:
            return cone->dim >= 0;
        case SPRUCE_SOC:
            return cone->dim >= 1;
        case SPRUCE_RSOC:
            return cone->dim >= 2;
        case SPRUCE_PSD:
            return cone->order >= 0 &&
                   (int64_t) cone->order * (cone->order + 1) / 2 == cone->dim;
        case SPRUCE_EXP:
            return cone->dim == 3;
        case SPRUCE_POW:
            return cone->dim == 3 && cone->alpha > 0.0 && cone->alpha < 1.0;
    }
    return false;
}

int64_t sp_verify_cone_work(const SpruceCone *cone)
{
    if (cone->type == SPRUCE_RSOC) return cone->dim; /* a face's coordinates */
    if (cone->type != SPRUCE_PSD) return 0;
    return (int64_t) cone->order * cone->order + cone->order;
}

double sp_verify_cone_distance(const SpruceCone *cone, const double *v, bool dual,
                               double *work)
{
    for (int32_t i = 0; i < cone->dim; ++i)
        if (!isfinite(v[i])) return NAN;
    double p[3], minus[3];
    switch (cone->type)
    {
        /* The nonnegative, second-order and PSD cones are self-dual. */
        case SPRUCE_NONNEGATIVE:
            return nonnegative_distance(v, cone->dim);
        case SPRUCE_SOC:
            return soc_distance(v[0], sp_verify_norm2(v + 1, cone->dim - 1));
        case SPRUCE_RSOC:
            return rsoc_distance(v, cone->dim);
        case SPRUCE_PSD:
            return psd_distance(v, cone->order, NULL, work);
        case SPRUCE_EXP:
            if (dual ? sp_verify_in_exp_dual(v) : sp_verify_in_exp(v)) return 0.0;
            if (!dual)
            {
                sp_verify_project_exp(v, p);
                return bounded(distance3(v, p), exp_upper(v));
            }
            for (int i = 0; i < 3; ++i) minus[i] = -v[i];
            sp_verify_project_exp(minus, p);
            return bounded(sp_verify_norm2(p, 3), exp_dual_upper(v));
        case SPRUCE_POW:
            if (dual ? sp_verify_in_pow_dual(v, cone->alpha)
                     : sp_verify_in_pow(v, cone->alpha))
                return 0.0;
            if (!dual)
            {
                sp_verify_project_pow(v, cone->alpha, p);
                return bounded(distance3(v, p), pow_upper(v, cone->alpha, 1.0, 1.0));
            }
            for (int i = 0; i < 3; ++i) minus[i] = -v[i];
            sp_verify_project_pow(minus, cone->alpha, p);
            return bounded(
                sp_verify_norm2(p, 3),
                pow_upper(v, cone->alpha, cone->alpha, 1.0 - cone->alpha));
    }
    return NAN;
}

/* ---- Faces ------------------------------------------------------------------ */

/* The norm of the parts of v outside the given signs: entry k is held to s[k] v_k >=
 * 0 when s[k] is +1 or -1 and is free when it is 0. */
static double sign_distance(const double *v, const int *s, int32_t n)
{
    double gap[3] = {0.0, 0.0, 0.0};
    for (int32_t k = 0; k < n; ++k) gap[k] = fmin(s[k] * v[k], 0.0);
    return sp_verify_norm2(gap, n);
}

/* The face F = K ∩ {x_Z = 0} of the exponential and power cones and its dual on the
 * coordinates left: signs where F is an orthant there (EXP y = 0: x <= 0, z >= 0;
 * EXP z = 0: x <= 0, y = 0 with it; POW x = 0: y >= 0, z = 0 with it; POW z = 0: x,
 * y >= 0), every coordinate free where F is the origin. Returns false for the other
 * patterns (EXP x = 0 alone, none), whose face is measured against the whole dual
 * cone. */
static bool face_signs(SpruceConeType type, const unsigned char *zero, int s[3])
{
    const bool x = zero[0], y = zero[1], z = zero[2];
    s[0] = s[1] = s[2] = 0;
    if (type == SPRUCE_EXP)
    {
        if (!y && !z) return false;
        if (!x) s[0] = -1;
        if (y && !z) s[2] = 1;
        return true;
    }
    if (!x && !y && !z) return false;
    if (!x && !y) /* z = 0 alone: the quadrant */
        s[0] = s[1] = 1;
    else if (!x) /* y = 0: (x >= 0, 0, 0) */
        s[0] = 1;
    else if (!y) /* x = 0: (0, y >= 0, 0) */
        s[1] = 1;
    return true;
}

double sp_verify_face_distance(const SpruceCone *cone, const double *v,
                               const unsigned char *zero, double *work)
{
    for (int32_t i = 0; i < cone->dim; ++i)
        if (!isfinite(v[i])) return NAN;
    double block[3];
    int signs[3];
    switch (cone->type)
    {
        case SPRUCE_NONNEGATIVE:
        {
            double sum = 0.0, scale = 0.0;
            for (int32_t k = 0; k < cone->dim; ++k)
                if (!zero[k]) scale = fmax(scale, -v[k]);
            if (scale == 0.0) return 0.0;
            for (int32_t k = 0; k < cone->dim; ++k)
                if (!zero[k] && v[k] < 0.0) sum += (v[k] / scale) * (v[k] / scale);
            return scale * sqrt(sum);
        }
        case SPRUCE_SOC:
        {
            if (zero[0]) return 0.0; /* t = 0: the origin */
            double scale = 0.0, sum = 0.0;
            for (int32_t k = 1; k < cone->dim; ++k)
                if (!zero[k]) scale = fmax(scale, fabs(v[k]));
            for (int32_t k = 1; scale > 0.0 && k < cone->dim; ++k)
                if (!zero[k]) sum += (v[k] / scale) * (v[k] / scale);
            return soc_distance(v[0], scale * sqrt(sum));
        }
        case SPRUCE_RSOC:
        {
            if (zero[0] && zero[1]) return 0.0;
            if (zero[0]) return fmax(-v[1], 0.0); /* u = 0: (0, v >= 0, 0) */
            if (zero[1]) return fmax(-v[0], 0.0);
            double *kept = work;
            int32_t count = 0;
            for (int32_t k = 0; k < cone->dim; ++k)
                if (k < 2 || !zero[k]) kept[count++] = v[k];
            return rsoc_distance(kept, count);
        }
        case SPRUCE_PSD:
            return psd_distance(v, cone->order, zero, work);
        case SPRUCE_EXP:
        case SPRUCE_POW:
            if (!face_signs(cone->type, zero, signs))
                return sp_verify_cone_distance(cone, v, true, work);
            for (int k = 0; k < 3; ++k) block[k] = v[k];
            return sign_distance(block, signs, 3);
    }
    return NAN;
}
